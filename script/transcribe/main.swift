import Foundation
import Haitaka

setbuf(stdout, nil)

// transcribe: long audio to text on the CPU. The audio is split at silences; each span is decoded on its own (the
// acoustic model's listen frames, then `CharJointNetwork`: joint CTC/attention beam search with character n-gram
// fusion), spans in parallel, longest first.
//   transcribe -i <audio.wav> -m <model dir> [--threads N] [--chunk-seconds N (0: one pass)] [--max-seconds N]
//              [--text-out <tsv>] [--raw]
// The model directory holds acoustic.safetensors and a `kanatext charjoint` model (weights.safetensors,
// adapter_shape.json, decoder_shape.json, vocabulary.json); the character LM is built from its char_lm*.txt files.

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
    /// Spans decoded at once (the decoder is bound by memory bandwidth, so more threads than performance cores do not help).
    static let threads = 8
}

var wavPath = ""
var modelDir = ""
var chunkSeconds = TranscribeDefaults.maxSegmentSeconds
var textOutPath = ""
var maxSeconds = 0.0
var usePostProcess = true
var threadCount = min(TranscribeDefaults.threads, ProcessInfo.processInfo.activeProcessorCount)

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
    case "-m", "--model":
        if (argIdx + 1) < args.count {
            modelDir = args[argIdx + 1]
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
    case "--threads":
        if (argIdx + 1) < args.count {
            if let v = Int(args[argIdx + 1]) {
                threadCount = max(1, v)
            }
            argIdx += 1
        }
    case "--text-out":
        if (argIdx + 1) < args.count {
            textOutPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--raw", "--no-postprocess":
        usePostProcess = false
    default:
        break
    }
    argIdx += 1
}

if wavPath.isEmpty || modelDir.isEmpty {
    print("Usage: transcribe -i <audio.wav> -m <model dir> [--threads N] [--chunk-seconds N (0: one pass)] [--max-seconds N] [--text-out <tsv>] [--raw]")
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

/// Features of a span with the lead and tail silence (the gain from the span itself).
func segmentFeatures(_ pcm: [Float], _ seg: (start: Int, count: Int), split: Bool) -> [[Float]] {
    var segmentPCM = Array(pcm[seg.start..<(seg.start + seg.count)])
    var lead = 0
    if split {
        lead = Int(TranscribeDefaults.leadSeconds * 16000.0)
        segmentPCM = [Float](repeating: 0.0, count: lead) + segmentPCM + [Float](repeating: 0.0, count: Int(TranscribeDefaults.tailSeconds * 16000.0))
    }
    return SpeechDataset.extractFeaturesFromPCM(pcmData: segmentPCM, rmsSampleCount: seg.count, rmsOffset: lead)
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
print(String(format: "Audio: %.1f min (%.0f s), loaded in %.1f s", audioSeconds / 60.0, audioSeconds, CFAbsoluteTimeGetCurrent() - loadStart))
report("after audio load")

guard let weights = try? HawkWeights.load(from: URL(fileURLWithPath: modelDir + "/acoustic.safetensors")) else {
    print("Error: cannot load the acoustic model: \(modelDir)/acoustic.safetensors")
    exit(1)
}
print("Acoustic model: Hawk, \(weights.numLayers) layers, width \(weights.modelDim), lookahead \(weights.lookaheadFrames * 40) ms")
let network = HawkNetwork(weights: weights)
guard let joint = try? CharJointNetwork(directory: modelDir) else {
    print("Error: cannot load the text model: \(modelDir)")
    exit(1)
}
print("Text model: adapter \(joint.adapterShape.layers) layers, decoder \(joint.decoderShape.decoderLayers) layers, \(joint.vocabulary.output.count) characters")
let lmFiles = ((try? FileManager.default.contentsOfDirectory(atPath: modelDir)) ?? [])
    .filter { $0.hasPrefix("char_lm") && $0.hasSuffix(".txt") }.sorted().map { modelDir + "/" + $0 }
var charLM: KanaNgramLM? = nil
if lmFiles.isEmpty != true {
    let lmStart = CFAbsoluteTimeGetCurrent()
    charLM = CharJointNetwork.characterLM(paths: lmFiles, vocabulary: joint.vocabulary)
    print(String(format: "Character %d-gram LM from %d files: %.1f s", KanaNgramLM.defaultOrder, lmFiles.count, CFAbsoluteTimeGetCurrent() - lmStart))
}
report("after model load")

// Split at VAD silences with --chunk-seconds as the per-span cap (fixed-length cuts would split words). 0 disables splitting.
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

final class Outputs: @unchecked Sendable {
    var texts: [String]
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
let lm = charLM
let order = spans.indices.sorted { spans[$0].count > spans[$1].count }
let lock = NSLock()
var nextIndex = 0
var peakMemory = residentMemoryMB()
let inferStart = CFAbsoluteTimeGetCurrent()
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
            let listened = network.listen(features: features)
            text = joint.transcribe(frames: listened.frames, count: listened.count, lm: lm)
        }
        lock.lock()
        outputs.texts[index] = text
        outputs.done += 1
        let done = outputs.done
        lock.unlock()
        if done % 200 == 0 || done == spans.count {
            print(String(format: "  [%d/%d] %.1f s elapsed / memory %.0f MB", done, spans.count,
                         CFAbsoluteTimeGetCurrent() - inferStart, residentMemoryMB()))
        }
    }
}
let inferElapsed = CFAbsoluteTimeGetCurrent() - inferStart
peakMemory = max(peakMemory, residentMemoryMB())
let texts = outputs.texts
print("")
print("==================================================")
print(String(format: "Text done: %.1f s on %d threads (audio %.0f s, RTF %.4f, %.0fx real time)",
             inferElapsed, workers, audioSeconds, inferElapsed / audioSeconds, audioSeconds / inferElapsed))
print("  Characters: \(texts.reduce(0) { $0 + $1.count })")
print(String(format: "  Peak memory: %.0f MB", peakMemory))

if textOutPath.isEmpty != true {
    var lines = ""
    for (idx, seg) in segments.enumerated() {
        lines += String(format: "%.2f\t%.2f\t", Double(seg.start) / 16000.0, Double(seg.start + seg.count) / 16000.0) + texts[idx] + "\n"
    }
    try? lines.write(toFile: textOutPath, atomically: true, encoding: .utf8)
}

if usePostProcess {
    print("=== Formatted output (filler removal, ITN, paragraph timestamps) ===")
    let fillerFilter = FillerWordFilter()
    let normalizer = InverseTextNormalizer()
    var results: [TranscriptionResult] = []
    results.reserveCapacity(segments.count)
    for (idx, seg) in segments.enumerated() {
        var text = texts[idx]
        text = fillerFilter.filter(text)
        text = normalizer.normalize(text)
        results.append(TranscriptionResult(text: text, startTimeSeconds: Float(seg.start) / 16000.0, endTimeSeconds: Float(seg.start + seg.count) / 16000.0))
    }
    for p in ParagraphSegmenter.segment(results: results) {
        print(p.formattedLine)
    }
    print("==================================================")
} else {
    print("--- First 300 chars ---")
    print(String(texts.joined().prefix(300)))
}
