import Foundation
import Haitaka

setbuf(stdout, nil)

var wavPath = ""
var weightsPath = ""
var dictPath = ""
var kanaLMPath = ""
/// Segmentation of long audio: each span is decoded on its own with silence added before and after it, as the model
/// was trained on single utterances (decoding several sentences in one pass lets earlier ones disturb later ones).
enum TranscribeDefaults {
    /// Longest span (seconds); longer speech is split at its quietest window. Spans follow `SpeechChunker`'s gap and
    /// hangover defaults: on streams, finer splits lose context (12-08, 27 five-minute parts of the live-commentary
    /// streams: one pass 37.6%, these spans 30.4%, splitting at 0.1 s gaps 31.9% kana CER).
    static let maxSegmentSeconds = 20.0
    /// Silence before each span (seconds): the model's state starts from silence as in training.
    static let leadSeconds = 0.4
    /// Silence after each span (seconds), as in evaluation: the lookahead reads silence past the last word.
    static let tailSeconds = 0.32
}
var chunkSeconds = TranscribeDefaults.maxSegmentSeconds
var kanaOutPath = ""
var maxSeconds = 0.0
var usePostProcess = true
var jointPath = ""
var charLMPaths: [String] = []
var threadCount = min(8, ProcessInfo.processInfo.activeProcessorCount)

var argIdx = 1
let args = CommandLine.arguments
while argIdx < args.count {
    let arg = args[argIdx]
    switch arg {
    case "-i", "--input":
        if (argIdx + 1) < args.count {
            wavPath = args[argIdx + 1]
            argIdx += 1
        }
    case "-w", "--weights":
        if (argIdx + 1) < args.count {
            weightsPath = args[argIdx + 1]
            argIdx += 1
        }
    case "-d", "--dictionary":
        if (argIdx + 1) < args.count {
            dictPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--kana-lm":
        if (argIdx + 1) < args.count {
            kanaLMPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--chunk-seconds":
        if (argIdx + 1) < args.count {
            if let v = Double(args[argIdx + 1]) {
                chunkSeconds = max(0.0, v)
            }
            argIdx += 1
        }
    case "--max-seconds":
        if (argIdx + 1) < args.count {
            if let v = Double(args[argIdx + 1]) {
                maxSeconds = max(0.0, v)
            }
            argIdx += 1
        }
    case "--kana-out":
        if (argIdx + 1) < args.count {
            kanaOutPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--joint":
        if (argIdx + 1) < args.count {
            jointPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--char-lm":
        if (argIdx + 1) < args.count {
            charLMPaths.append(args[argIdx + 1])
            argIdx += 1
        }
    case "--threads":
        if (argIdx + 1) < args.count {
            if let v = Int(args[argIdx + 1]) {
                threadCount = max(1, v)
            }
            argIdx += 1
        }
    case "--raw", "--no-postprocess":
        usePostProcess = false
    default:
        break
    }
    argIdx += 1
}

if wavPath.isEmpty || weightsPath.isEmpty {
    print("Usage: transcribe -i <audio.wav> -w <weights.safetensors> [--joint <charjoint dir> [--char-lm <text>]... [--threads N]] [-d <dictionary text>] [--kana-lm <kana text>] [--chunk-seconds N (0: one pass)] [--max-seconds N] [--kana-out <tsv>] [--raw]")
    exit(1)
}

/// Resident memory size in MB.
func residentMemoryMB() -> Double {
    var info = mach_task_basic_info()
    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) { infoPtr in
        infoPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), intPtr, &count)
        }
    }
    if result != KERN_SUCCESS {
        return 0.0
    }
    return Double(info.resident_size) / (1024.0 * 1024.0)
}

func report(_ label: String) {
    print(String(format: "  [memory] %@: %.0f MB", label, residentMemoryMB()))
}

print("==================================================")
print("=== Transcription ===")
print("==================================================")

let loadStart = CFAbsoluteTimeGetCurrent()
guard let wavData = SpeechDataset.loadWavFile(path: wavPath) else {
    print("Error: cannot read audio file: \(wavPath)")
    exit(1)
}
var pcm = SpeechDataset.resampleTo16k(pcmData: wavData.pcmData, sampleRate: wavData.sampleRate)
if 0.0 < maxSeconds {
    let limit = Int(maxSeconds * 16000.0)
    if limit < pcm.count {
        pcm = Array(pcm[0..<limit])
    }
}
let audioSeconds = Double(pcm.count) / 16000.0
print(String(format: "Audio: %.1f min (%.0f s), loaded in %.1f s",
             audioSeconds / 60.0, audioSeconds, CFAbsoluteTimeGetCurrent() - loadStart))
report("after audio load")

guard let weights = try? HawkWeights.load(from: URL(fileURLWithPath: weightsPath)), let kanaVocabulary = weights.vocabulary else {
    print("Error: cannot load weights (they must embed the kana vocabulary): \(weightsPath)")
    exit(1)
}
print("Acoustic model: Hawk, \(weights.numLayers) layers, width \(weights.modelDim), lookahead \(weights.lookaheadFrames * 40) ms, kana vocabulary \(kanaVocabulary.size) chars")

var kanaLanguageModel: KanaNgramLM? = nil
if kanaLMPath.isEmpty != true {
    guard let lm = KanaNgramLM(contentsOfFile: kanaLMPath, vocabulary: kanaVocabulary) else {
        print("Error: cannot read kana text: \(kanaLMPath)")
        exit(1)
    }
    kanaLanguageModel = lm
    print("Kana \(lm.order)-gram LM: \(kanaLMPath)")
}

let kanaKanjiDict = KanaKanjiDictionary()
if dictPath.isEmpty != true {
    guard let dictContent = try? String(contentsOfFile: dictPath, encoding: .utf8) else {
        print("Error: cannot read text: \(dictPath)")
        exit(1)
    }
    let lines = dictContent.components(separatedBy: "\n")
        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        .filter { $0.isEmpty != true }
    kanaKanjiDict.buildFromCorpus(rawTexts: lines)
    print("Kana-kanji dictionary: \(kanaKanjiDict.count) entries")
    report("after dictionary build")
} else {
    print("Kana-kanji dictionary: none (kana output only)")
}

// Split at VAD silences with --chunk-seconds as the per-segment cap (fixed-length cuts
// would split words). 0 disables splitting.
var segments: [(start: Int, count: Int)] = []
if chunkSeconds <= 0.0 {
    segments.append((start: 0, count: pcm.count))
} else {
    let chunkStart = CFAbsoluteTimeGetCurrent()
    let chunker = SpeechChunker(maxSegmentSeconds: Float(chunkSeconds))
    for span in chunker.chunk(pcm: pcm) {
        segments.append((start: span.start, count: span.end - span.start))
    }
    print(String(format: "VAD chunking: %.1f s", CFAbsoluteTimeGetCurrent() - chunkStart))
}
var chunkDescription = " (split at silence, at most \(Int(chunkSeconds)) s)"
if chunkSeconds <= 0.0 {
    chunkDescription = " (no split)"
}
print("Chunks: \(segments.count)" + chunkDescription)

let network = HawkNetwork(weights: weights)
let ctcDecoder = CTCDecoder(vocabulary: kanaVocabulary, languageModel: kanaLanguageModel)
report("after model load")

var kanaParts: [String] = []
var totalFrames = 0
var peakMemory = residentMemoryMB()

/// Features of a segment with the lead and tail silence (the gain from the span itself).
func segmentFeatures(_ pcm: [Float], _ seg: (start: Int, count: Int), split: Bool) -> [[Float]] {
    var segmentPCM = Array(pcm[seg.start..<(seg.start + seg.count)])
    var lead = 0
    if split {
        lead = Int(TranscribeDefaults.leadSeconds * 16000.0)
        segmentPCM = [Float](repeating: 0.0, count: lead) + segmentPCM + [Float](repeating: 0.0, count: Int(TranscribeDefaults.tailSeconds * 16000.0))
    }
    return SpeechDataset.extractFeaturesFromPCM(pcmData: segmentPCM, rmsSampleCount: seg.count, rmsOffset: lead)
}

// Characters straight from the sound (`kanatext charjoint`): segments decoded in parallel, longest first.
var jointTexts: [String]? = nil
if jointPath.isEmpty != true {
    guard let joint = try? CharJointNetwork(directory: jointPath) else {
        print("Error: cannot load the charjoint model: \(jointPath)")
        exit(1)
    }
    var charLM: KanaNgramLM? = nil
    if charLMPaths.isEmpty != true {
        let lmStart = CFAbsoluteTimeGetCurrent()
        charLM = CharJointNetwork.characterLM(paths: charLMPaths, vocabulary: joint.vocabulary)
        print(String(format: "Character %d-gram LM: %.1f s", KanaNgramLM.defaultOrder, CFAbsoluteTimeGetCurrent() - lmStart))
    }
    report("after charjoint load")
    final class Outputs: @unchecked Sendable {
        var texts: [String]
        var frames = 0
        var done = 0
        init(count: Int) {
            texts = [String](repeating: "", count: count)
        }
    }
    let outputs = Outputs(count: segments.count)
    let spans = segments
    let audio = pcm
    let split = 0.0 < chunkSeconds
    let workers = threadCount
    let acoustic = network
    let order = spans.indices.sorted { spans[$0].count > spans[$1].count }
    let lock = NSLock()
    var nextIndex = 0
    let jointStart = CFAbsoluteTimeGetCurrent()
    DispatchQueue.concurrentPerform(iterations: workers) { _ in
        while true {
            lock.lock()
            let k = nextIndex
            nextIndex += 1
            lock.unlock()
            if spans.count <= k {
                break
            }
            let index = order[k]
            let features = segmentFeatures(audio, spans[index], split: split)
            var text = ""
            if 0 < features.count {
                let listened = acoustic.listen(features: features)
                text = joint.transcribe(frames: listened.frames, count: listened.count, lm: charLM)
            }
            lock.lock()
            outputs.texts[index] = text
            outputs.frames += features.count
            outputs.done += 1
            let done = outputs.done
            lock.unlock()
            if done % 200 == 0 || done == spans.count {
                print(String(format: "  [%d/%d] %.1f s elapsed / memory %.0f MB", done, spans.count,
                             CFAbsoluteTimeGetCurrent() - jointStart, residentMemoryMB()))
            }
        }
    }
    let elapsed = CFAbsoluteTimeGetCurrent() - jointStart
    peakMemory = max(peakMemory, residentMemoryMB())
    totalFrames = outputs.frames
    jointTexts = outputs.texts
    print("")
    print("==================================================")
    print(String(format: "Text done: %.1f s on %d threads (audio %.0f s, RTF %.4f, %.0fx real time)",
                 elapsed, threadCount, audioSeconds, elapsed / audioSeconds, audioSeconds / elapsed))
    print(String(format: "  Peak memory: %.0f MB", peakMemory))
}

let inferStart = CFAbsoluteTimeGetCurrent()

var segIdx = 0
if jointTexts != nil {
    segIdx = segments.count
}
while segIdx < segments.count {
    let seg = segments[segIdx]
    var segmentPCM = Array(pcm[seg.start..<(seg.start + seg.count)])
    var lead = 0
    if 0.0 < chunkSeconds {
        lead = Int(TranscribeDefaults.leadSeconds * 16000.0)
        segmentPCM = [Float](repeating: 0.0, count: lead) + segmentPCM + [Float](repeating: 0.0, count: Int(TranscribeDefaults.tailSeconds * 16000.0))
    }
    // The gain comes from the span itself, not the added silence.
    let features = SpeechDataset.extractFeaturesFromPCM(pcmData: segmentPCM, rmsSampleCount: seg.count, rmsOffset: lead)
    totalFrames += features.count
    if 0 < features.count {
        kanaParts.append(ctcDecoder.decode(logProbs: network.logProbs(features: features)).text)
    } else {
        kanaParts.append("")
    }

    let mem = residentMemoryMB()
    if peakMemory < mem {
        peakMemory = mem
    }
    if (segIdx % 10) == 0 || segIdx == (segments.count - 1) {
        let done = Double(seg.start + seg.count) / 16000.0
        let elapsed = CFAbsoluteTimeGetCurrent() - inferStart
        print(String(format: "  [%d/%d] %.0f s processed / %.1f s elapsed / memory %.0f MB",
                     segIdx + 1, segments.count, done, elapsed, mem))
    }
    segIdx += 1
}

let inferElapsed = CFAbsoluteTimeGetCurrent() - inferStart
if let texts = jointTexts {
    kanaParts = texts
}
let kanaText = kanaParts.joined()
if kanaOutPath.isEmpty != true {
    var lines = ""
    for (idx, seg) in segments.enumerated() {
        lines += String(format: "%.2f\t%.2f\t", Double(seg.start) / 16000.0, Double(seg.start + seg.count) / 16000.0) + kanaParts[idx] + "\n"
    }
    try? lines.write(toFile: kanaOutPath, atomically: true, encoding: .utf8)
}
if jointTexts == nil {
    print("")
    print("==================================================")
    print(String(format: "Kana done: %.1f s (audio %.0f s, RTF %.4f, %.0fx real time)",
                 inferElapsed, audioSeconds, inferElapsed / audioSeconds, audioSeconds / inferElapsed))
    print("  Frames: \(totalFrames), kana chars: \(kanaText.count)")
    print(String(format: "  Peak memory: %.0f MB", peakMemory))
}

// Second stage: kana-to-kanji conversion, only when a dictionary is loaded.
if 0 < kanaText.count {
    var outputParts = kanaParts
    if 0 < kanaKanjiDict.count && jointTexts == nil {
        let stage2Start = CFAbsoluteTimeGetCurrent()
        let kanaDecoder = KanaKanjiDecoder(dictionary: kanaKanjiDict)
        var kanjiParts: [String] = []
        kanjiParts.reserveCapacity(kanaParts.count)
        for part in kanaParts {
            kanjiParts.append(kanaDecoder.decode(kanaText: part))
        }
        outputParts = kanjiParts
        let stage2Elapsed = CFAbsoluteTimeGetCurrent() - stage2Start
        let totalKanjiChars = kanjiParts.reduce(0) { $0 + $1.count }
        print(String(format: "Kanji done: %.1f s (%d chars)", stage2Elapsed, totalKanjiChars))
        let mem = residentMemoryMB()
        if peakMemory < mem {
            peakMemory = mem
        }
        print(String(format: "  Peak memory: %.0f MB", peakMemory))
        print("")
    }

    if usePostProcess {
        print("=== Formatted output (filler removal, ITN, paragraph timestamps) ===")
        let fillerFilter = FillerWordFilter()
        let normalizer = InverseTextNormalizer()
        var results: [TranscriptionResult] = []
        results.reserveCapacity(segments.count)
        for (idx, seg) in segments.enumerated() {
            let sSec = Float(seg.start) / 16000.0
            let eSec = Float(seg.start + seg.count) / 16000.0
            var text = outputParts[idx]
            text = fillerFilter.filter(text)
            text = normalizer.normalize(text)
            results.append(TranscriptionResult(text: text, startTimeSeconds: sSec, endTimeSeconds: eSec))
        }
        let paragraphs = ParagraphSegmenter.segment(results: results)
        for p in paragraphs {
            print(p.formattedLine)
        }
        print("==================================================")
    } else {
        if 0 < kanaKanjiDict.count {
            print("--- First 300 chars ---")
            print(String(outputParts.joined().prefix(300)))
        }
    }
}
print("")
print("--- First 200 kana chars ---")
print(String(kanaText.prefix(200)))
