import Foundation
import Haitaka
import MLX
import MLXNN
import MLXOptimizers

// kanatext listen: the decoder that listens. The acoustic model (frozen, outside the trained module) runs on each
// batch; its CTC kana feeds the kana encoder and its frames (`MLXHawkNetwork.listenFrames`: middle and last layer,
// pooled over 2 frames, with sinusoidal positions) feed the `listen` cross-attention.
//   kanatext listen --acoustic <weights.safetensors> --init <kanatext dir> --mode kana|audio|both --out <dir>
//                   [-e epochs] [--english-dict <cmudict>] [--kana-lm <kana text>] [--noise-bank <jsonl>]
//                   [--eval <manifest.jsonl>]... [<train manifest.jsonl>]
// kana: the kanatext layers on recognized kana; audio: no kana, the decoder attends to the frames; both: kana and
// frames. With kana, an utterance is split into units at punctuation as in kanatext (each unit's text ends with eos
// and attends to its own kana; the decoder state runs on through the utterance). Training always reads the greedy
// CTC kana: the text is split into units, each converted to reference kana (--english-dict), and the unit boundaries
// are carried over to the recognized kana by edit-distance alignment (`listenAlignedUnits`); a unit whose recognized
// kana differs from its reference by more than `misalignedRate` keeps its reference kana for the decoder state but
// gets no loss. With both, a few kana are swapped for confusable ones (the acoustic model's kind of error), and the
// pretrained kanatext layers are frozen for `freezeEpochs`, then learn at `baseRateRatio` of the frame attention's
// rate. Evaluation reads kana from the CTC beam fused with the kana n-gram LM of --kana-lm (greedy without it); an
// utterance whose kana is only punctuation gets empty text. audio: one utterance is one unit. -e 0 only evaluates.
// Writes fileId, reference, output and CTC kana per utterance to <dir>/ep<N>/outputs_<eval name>.tsv.

enum ListenDefaults {
    static let epochs = 4
    static let lrMax: Float = 0.0005
    /// Warmup: a tenth of the steps, between 100 and 500.
    static func warmupSteps(total: Int) -> Int {
        return min(500, max(100, total / 10))
    }
    static let frameBudget = 32768
    static let maxBatch = 256
    static let workers = 8
    static let cacheLimitBytes = 8 << 30
    static let maxCharsPerFrame = 0.5
    /// Acoustic frames pooled per decoder frame (40 ms → 80 ms).
    static let framePool = 2
    /// Scale of the sinusoidal positions added to the pooled frames (unit RMS).
    static let positionScale: Float = 0.15
    /// With both: kana swapped for a confusable one.
    static let kanaSwapRate = 0.05
    /// A unit whose recognized kana is further than this from its reference (edit distance per reference kana) is
    /// misaligned (audio cut off, subtitle shifted): it gets no loss.
    static let misalignedRate = 0.65
    /// With both: epochs with the pretrained layers frozen, then their learning rate relative to the frame attention.
    static let freezeEpochs = 1
    static let baseRateRatio: Float = 0.1
    static let baseWeightDecay: Float = 0.01
    static let logEvery = 500
}

struct ListenSample {
    let path: String
    let fileId: String
    let text: String
    let frames: Int
}

nonisolated(unsafe) let listenLaugh = try! NSRegularExpression(pattern: "[(（][^()（）]{0,6}?笑[^()（）]{0,6}?[)）]")

/// The text the decoder learns to write: laugh annotations and ♪ dropped, runs of spaces collapsed.
func listenText(_ raw: String) -> String {
    let range = NSRange(raw.startIndex..., in: raw)
    let dropped = listenLaugh.stringByReplacingMatches(in: raw, range: range, withTemplate: "").replacingOccurrences(of: "♪", with: "")
    return dropped.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
}

func readListenSamples(_ path: String) -> [ListenSample] {
    var pairs: [(path: String, text: String)] = []
    for line in readLines(path) {
        guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              let p = obj["path"] as? String, let t = obj["text"] as? String else {
            continue
        }
        pairs.append((path: p, text: t))
    }
    let dataset = SpeechDataset.lazyFromManifest(pairs: pairs, workers: ListenDefaults.workers)
    return dataset.metaSamples.map { m in
        ListenSample(path: m.path, fileId: ((m.path as NSString).lastPathComponent as NSString).deletingPathExtension,
                     text: listenText(m.rawText), frames: m.frameCount)
    }
}

/// Utterances of similar length, at most `frameBudget` padded frames and `maxBatch` utterances per batch.
func listenBatches(_ samples: [ListenSample]) -> [[Int]] {
    let budget = ListenDefaults.frameBudget
    let rows = ListenDefaults.maxBatch
    let order = samples.indices.sorted { samples[$0].frames < samples[$1].frames }
    var batches: [[Int]] = []
    var current: [Int] = []
    for i in order {
        let width = roundUp(samples[i].frames)
        if current.isEmpty != true && (rows <= current.count || budget < width * (current.count + 1)) {
            batches.append(current)
            current = []
        }
        current.append(i)
    }
    if current.isEmpty != true {
        batches.append(current)
    }
    return batches
}

final class ListenFeatures: @unchecked Sendable {
    var items: [[[Float]]]
    init(count: Int) {
        items = [[[Float]]](repeating: [], count: count)
    }
}

func listenFeatures(_ samples: [ListenSample], _ indices: [Int], augmenter: FeatureAugmenter?) -> [[[Float]]] {
    let buffer = ListenFeatures(count: indices.count)
    let workers = max(1, min(ListenDefaults.workers, indices.count))
    DispatchQueue.concurrentPerform(iterations: workers) { worker in
        var i = worker
        while i < indices.count {
            let path = samples[indices[i]].path
            buffer.items[i] = autoreleasepool {
                SpeechDataset.loadFeatures(path: path, pcmTransform: augmenter?.pcmTransform).features
            }
            i += workers
        }
    }
    return buffer.items
}

/// Features [B, F, D] zero-padded to a multiple of 32 frames, with each row's frame count.
func listenPadded(_ batch: [[[Float]]]) -> (MLXArray, [Int]) {
    let counts = batch.map { $0.count }
    let width = roundUp(counts.max() ?? 1)
    let dim = StreamingFeatureFrontEnd.inputDim
    var flat = [Float](repeating: 0.0, count: batch.count * width * dim)
    var b = 0
    while b < batch.count {
        var t = 0
        while t < batch[b].count {
            let offset = (b * width + t) * dim
            var d = 0
            while d < dim {
                flat[offset + d] = batch[b][t][d]
                d += 1
            }
            t += 1
        }
        b += 1
    }
    return (MLXArray(flat, [batch.count, width, dim]), counts)
}

/// The acoustic model's normalized output frames, its CTC logits and the greedy CTC kana of each row.
/// Sinusoidal positions [1, frames, dim] (sin on even channels, cos on odd).
func listenPositions(frames: Int, dim: Int) -> MLXArray {
    var values = [Float](repeating: 0.0, count: frames * dim)
    var m = 0
    while m < frames {
        var k = 0
        while k < dim / 2 {
            let angle = Double(m) / pow(10000.0, Double(2 * k) / Double(dim))
            values[m * dim + 2 * k] = Float(sin(angle))
            values[m * dim + 2 * k + 1] = Float(cos(angle))
            k += 1
        }
        m += 1
    }
    return MLXArray(values, [1, frames, dim])
}

/// Frames for the decoder (pooled, with positions) and their counts per row, the CTC logits and the greedy CTC kana.
func listenAcoustic(_ acoustic: MLXHawkNetwork, _ kanaVocabulary: TextVocabulary, features: MLXArray, counts: [Int])
    -> (frames: MLXArray, frameCounts: [Int], logits: MLXArray, kana: [String]) {
    let (raw, logits) = acoustic.listenFrames(features, frameCounts: MLXArray(counts.map { Int32($0) }))
    let pool = ListenDefaults.framePool
    let pooledWidth = raw.dim(1) / pool
    var output = raw[0..., 0 ..< (pooledWidth * pool)].reshaped([raw.dim(0), pooledWidth, pool, raw.dim(2)]).mean(axis: 2)
    output = output + listenPositions(frames: pooledWidth, dim: raw.dim(2)) * ListenDefaults.positionScale
    let pooledCounts = counts.map { min(pooledWidth, max(1, ($0 + pool - 1) / pool)) }
    let best = argMax(logits, axis: -1)
    eval(output, logits, best)
    let width = features.dim(1)
    let ids = best.asArray(Int32.self)
    var kana: [String] = []
    var r = 0
    while r < counts.count {
        var s = ""
        var previous: Int32 = -1
        var t = 0
        while t < counts[r] {
            let id = ids[r * width + t]
            if id != previous && id != Int32(TextVocabulary.padId) {
                s.append(kanaVocabulary.char(for: Int(id)))
            }
            previous = id
            t += 1
        }
        kana.append(s)
        r += 1
    }
    return (output, pooledCounts, logits, kana)
}

final class ListenKana: @unchecked Sendable {
    var items: [String]
    init(count: Int) {
        items = [String](repeating: "", count: count)
    }
}

/// CTC beam search fused with the kana n-gram LM over each row's first `counts[r]` frames of `logits` [B, F, V].
func listenBeamKana(_ logits: MLXArray, counts: [Int], _ kanaVocabulary: TextVocabulary, _ lm: KanaNgramLM) -> [String] {
    let logp = logSoftmax(logits, axis: -1)
    eval(logp)
    let width = logits.dim(1)
    let v = logits.dim(2)
    let flat = logp.asArray(Float.self)
    let buffer = ListenKana(count: counts.count)
    let workers = max(1, min(ListenDefaults.workers, counts.count))
    DispatchQueue.concurrentPerform(iterations: workers) { worker in
        let decoder = CTCDecoder(vocabulary: kanaVocabulary, languageModel: lm)
        var r = worker
        while r < counts.count {
            let frames = (0..<counts[r]).map { t in Array(flat[((r * width + t) * v)..<((r * width + t + 1) * v)]) }
            buffer.items[r] = decoder.decode(logProbs: frames).text
            r += workers
        }
    }
    return buffer.items
}

/// Kana an acoustic model confuses with each other: voiced and unvoiced, small and large.
let listenConfusable: [[Character]] = [
    ["か", "が"], ["き", "ぎ"], ["く", "ぐ"], ["け", "げ"], ["こ", "ご"], ["さ", "ざ"], ["し", "じ"], ["す", "ず"], ["せ", "ぜ"],
    ["そ", "ぞ"], ["た", "だ"], ["ち", "ぢ", "じ"], ["つ", "づ", "ず", "っ"], ["て", "で"], ["と", "ど"], ["は", "ば", "ぱ"],
    ["ひ", "び", "ぴ"], ["ふ", "ぶ", "ぷ"], ["へ", "べ", "ぺ"], ["ほ", "ぼ", "ぽ"], ["や", "ゃ"], ["ゆ", "ゅ"], ["よ", "ょ"],
    ["あ", "ぁ"], ["い", "ぃ"], ["う", "ぅ", "ー"], ["え", "ぇ"], ["お", "ぉ", "ー"], ["ん", "む"],
]
/// The 50-sound rows, for swapping a kana with no confusable partner for one of its row (same consonant).
let listenRows: [[Character]] = [
    ["か", "き", "く", "け", "こ"], ["さ", "し", "す", "せ", "そ"], ["た", "ち", "つ", "て", "と"], ["な", "に", "ぬ", "ね", "の"],
    ["は", "ひ", "ふ", "へ", "ほ"], ["ま", "み", "む", "め", "も"], ["ら", "り", "る", "れ", "ろ"], ["わ", "を"],
    ["が", "ぎ", "ぐ", "げ", "ご"], ["ざ", "じ", "ず", "ぜ", "ぞ"], ["だ", "ぢ", "づ", "で", "ど"], ["ば", "び", "ぶ", "べ", "ぼ"],
    ["ぱ", "ぴ", "ぷ", "ぺ", "ぽ"], ["や", "ゆ", "よ"],
]

/// Swaps each kana with probability `rate` for a confusable kana (or one of its row). Returns the kana and the count.
func listenSwapped(_ kana: String, rate: Double, using rng: inout SplitMix64) -> (String, Int) {
    var out = ""
    var swapped = 0
    for c in kana {
        if rate <= Double.random(in: 0.0..<1.0, using: &rng) {
            out.append(c)
            continue
        }
        var choices: [Character] = []
        for group in listenConfusable where group.contains(c) {
            choices += group.filter { $0 != c }
        }
        if choices.isEmpty {
            for row in listenRows where row.contains(c) {
                choices += row.filter { $0 != c }
            }
        }
        if choices.isEmpty {
            out.append(c)
            continue
        }
        out.append(choices[Int.random(in: 0..<choices.count, using: &rng)])
        swapped += 1
    }
    return (out, swapped)
}

/// Kana that cannot start a unit (they belong to the kana before them).
let listenDependent: Set<Character> = ["ー", "っ", "ゃ", "ゅ", "ょ", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ", "ゎ"]

/// Edit distance between two kana arrays.
func listenDistance(_ a: [Character], _ b: [Character]) -> Int {
    var previous = Array(0...b.count)
    var i = 0
    while i < a.count {
        var current = [i + 1] + [Int](repeating: 0, count: b.count)
        var j = 0
        while j < b.count {
            var substitution = 1
            if a[i] == b[j] {
                substitution = 0
            }
            current[j + 1] = min(previous[j + 1] + 1, current[j] + 1, previous[j] + substitution)
            j += 1
        }
        previous = current
        i += 1
    }
    return previous[b.count]
}

/// The recognized kana cut into the reference's units. The reference units' letters are aligned with the recognized
/// letters (marks removed) by edit distance; each unit boundary goes to the aligned position, moved onto a nearby mark
/// of the recognized kana (an actual pause) within 2 kana, then past kana that cannot start a unit. Each unit gets
/// its reference end mark. Returns per unit the recognized kana, the reference kana and whether they align.
func listenAlignedUnits(recognized: String, referenceUnits: [String]) -> [(kana: String, reference: String, aligned: Bool)] {
    var letters: [Character] = []
    var pauses: [Int] = []
    for c in recognized {
        if KanaTextUnits.kanaMarks.contains(c) {
            pauses.append(letters.count)
            continue
        }
        letters.append(c)
    }
    var refLetters: [[Character]] = []
    var endMarks: [String] = []
    for unit in referenceUnits {
        var body = unit
        var mark = ""
        while let last = body.last, KanaTextUnits.kanaMarks.contains(last) {
            mark = String(last) + mark
            body.removeLast()
        }
        refLetters.append(Array(body.filter { KanaTextUnits.kanaMarks.contains($0) != true }))
        endMarks.append(mark)
    }
    let reference = refLetters.flatMap { $0 }
    // Alignment: position in the recognized letters reached at each reference prefix length.
    let n = reference.count
    let m = letters.count
    var dist = [[Int]](repeating: [Int](repeating: 0, count: m + 1), count: n + 1)
    var i = 0
    while i <= n {
        dist[i][0] = i
        i += 1
    }
    var j = 0
    while j <= m {
        dist[0][j] = j
        j += 1
    }
    i = 1
    while i <= n {
        j = 1
        while j <= m {
            var substitution = 1
            if reference[i - 1] == letters[j - 1] {
                substitution = 0
            }
            dist[i][j] = min(dist[i - 1][j] + 1, dist[i][j - 1] + 1, dist[i - 1][j - 1] + substitution)
            j += 1
        }
        i += 1
    }
    var reached = [Int](repeating: 0, count: n + 1)
    i = n
    j = m
    reached[n] = m
    while 0 < i {
        var substitution = 1
        if 0 < j && reference[i - 1] == letters[j - 1] {
            substitution = 0
        }
        if 0 < j && dist[i][j] == dist[i - 1][j - 1] + substitution {
            i -= 1
            j -= 1
            reached[i] = j
            continue
        }
        if dist[i][j] == dist[i - 1][j] + 1 {
            i -= 1
            reached[i] = j
            continue
        }
        j -= 1
    }
    var cuts: [Int] = []
    var end = 0
    var u = 0
    while u + 1 < refLetters.count {
        end += refLetters[u].count
        var c = reached[end]
        var bestPause = -1
        for p in pauses where abs(p - c) <= 2 && (bestPause < 0 || abs(p - c) < abs(bestPause - c)) {
            bestPause = p
        }
        if 0 <= bestPause {
            c = bestPause
        }
        while c < letters.count && listenDependent.contains(letters[c]) {
            c += 1
        }
        if let last = cuts.last {
            c = max(c, last)
        }
        cuts.append(min(c, letters.count))
        u += 1
    }
    var out: [(kana: String, reference: String, aligned: Bool)] = []
    var start = 0
    u = 0
    while u < refLetters.count {
        var stop = letters.count
        if u < cuts.count {
            stop = cuts[u]
        }
        let segment = Array(letters[start..<max(start, stop)])
        let ref = refLetters[u]
        let aligned = ref.isEmpty != true && segment.isEmpty != true
            && Double(listenDistance(segment, ref)) <= ListenDefaults.misalignedRate * Double(ref.count)
        out.append((kana: String(segment) + endMarks[u], reference: String(ref) + endMarks[u], aligned: aligned))
        start = max(start, stop)
        u += 1
    }
    return out
}

/// One utterance as kanatext units from its recognized kana (`listenAlignedUnits`). A misaligned unit reads its
/// reference kana and its target is padding (no loss). Returns the chunk and the aligned and total unit counts.
func listenAlignedChunk(recognized: String, referenceUnits: [String], text: String, swapRate: Double, _ vocabulary: KanaTextVocabulary,
                        using rng: inout SplitMix64) -> (Chunk, Int, Int, Int) {
    let textUnits = KanaTextUnits.splitText(text)
    let units = listenAlignedUnits(recognized: recognized, referenceUnits: referenceUnits)
    var chunk = Chunk()
    var aligned = 0
    var swappedTotal = 0
    var u = 0
    while u < units.count {
        var kana = units[u].reference
        if units[u].aligned {
            let (swapped, count) = listenSwapped(units[u].kana, rate: swapRate, using: &rng)
            kana = swapped
            swappedTotal += count
            aligned += 1
        }
        let before = chunk.target.count
        chunk.append(kana: kana, text: textUnits[u], vocabulary)
        if units[u].aligned != true {
            var k = before
            while k < chunk.target.count {
                chunk.target[k] = KanaTextVocabulary.pad
                k += 1
            }
        }
        u += 1
    }
    return (chunk, aligned, units.count, swappedTotal)
}

/// Greedy decoding of every sample. With kana, each utterance is decoded unit by unit (`MLXKanaTextModel.greedy`);
/// without, as one unit (`greedyUtterances`). Utterances whose CTC kana is only punctuation get empty text. Returns
/// the character CER (%), units cut by the repetition stop and empty outputs.
func listenEvaluate(_ model: MLXKanaTextModel, _ vocabulary: KanaTextVocabulary, _ acoustic: MLXHawkNetwork,
                    _ kanaVocabulary: TextVocabulary, _ lm: KanaNgramLM?, _ samples: [ListenSample],
                    outputPath: String) throws -> (Double, Int, Int) {
    var rows: [String] = []
    var errors = 0
    var total = 0
    var cut = 0
    var empty = 0
    for batch in listenBatches(samples) {
        let (features, counts) = listenPadded(listenFeatures(samples, batch, augmenter: nil))
        let acousticOut = listenAcoustic(acoustic, kanaVocabulary, features: features, counts: counts)
        var kana = acousticOut.kana
        if let lm {
            kana = listenBeamKana(acousticOut.logits, counts: counts, kanaVocabulary, lm)
        }
        let silent = kana.map { scoringForm($0).isEmpty }
        var listened: MLXArray? = nil
        if 0 < model.shape.audioDim {
            listened = acousticOut.frames
        }
        var texts: [String] = []
        if model.shape.kanaInput {
            var sources: [[Int]] = []
            var spans: [[Range<Int>]] = []
            for k in kana {
                var ids: [Int] = []
                var units: [Range<Int>] = []
                for u in KanaTextUnits.splitKana(k) {
                    let encoded = vocabulary.encodeInput(u)
                    units.append(ids.count..<(ids.count + encoded.count))
                    ids += encoded
                }
                if ids.isEmpty {
                    ids = [KanaTextVocabulary.unknown]
                    units = [0..<1]
                }
                sources.append(ids)
                spans.append(units)
            }
            let width = roundUp(sources.map { $0.count }.max() ?? 1)
            let result = model.greedy(padded(sources, width: width, fill: KanaTextVocabulary.pad), units: spans,
                                      audio: listened, frameCounts: acousticOut.frameCounts)
            cut += result.cut
            texts = result.units.map { u in u.map { vocabulary.decodeOutput($0) }.joined() }
        }
        if model.shape.kanaInput != true {
            let limits = kana.indices.map { r in
                if silent[r] {
                    return 0
                }
                return 2 * kana[r].count + 8
            }
            let allowed = kana.map { max(2, KanaTextRepetition.longest(vocabulary.encodeInput($0))) }
            let result = model.greedyUtterances(source: nil, sourceCounts: [], audio: listened,
                                                frameCounts: acousticOut.frameCounts, limits: limits, allowed: allowed)
            cut += result.cut
            texts = result.texts.map { vocabulary.decodeOutput($0) }
        }
        var i = 0
        while i < batch.count {
            let s = samples[batch[i]]
            var text = texts[i]
            if silent[i] {
                text = ""
                empty += 1
            }
            let ref = scoringForm(s.text)
            errors += editDistance(scoringForm(text), ref)
            total += ref.count
            rows.append("\(s.fileId)\t\(s.text)\t\(text)\t\(kana[i])")
            i += 1
        }
    }
    try rows.joined(separator: "\n").appending("\n").write(toFile: outputPath, atomically: true, encoding: .utf8)
    return (100.0 * Double(errors) / Double(max(1, total)), cut, empty)
}

func runListen(options: [String: [String]], positional: [String]) throws {
    guard let acousticPath = options["--acoustic"]?.first, let initDir = options["--init"]?.first,
          let mode = options["--mode"]?.first, ["kana", "audio", "both"].contains(mode), let outDir = options["--out"]?.first else {
        fail("usage: kanatext listen --acoustic <weights> --init <kanatext dir> --mode kana|audio|both --out <dir> [-e epochs] [--english-dict <cmudict>] [--kana-lm <kana text>] [--noise-bank <jsonl>] [--eval <manifest>]... [<train manifest>]")
    }
    let epochs = Int(options["-e"]?.first ?? "") ?? ListenDefaults.epochs
    if 0 < epochs && positional.count != 1 {
        fail("kanatext listen: training needs one train manifest")
    }
    Device.setDefault(device: .gpu)
    MLX.GPU.set(cacheLimit: ListenDefaults.cacheLimitBytes)
    MLXRandom.seed(Defaults.seed)

    let weights = try HawkWeights.load(from: URL(fileURLWithPath: acousticPath))
    guard let kanaVocabulary = weights.vocabulary else {
        fail("kanatext listen: \(acousticPath) has no kana readout")
    }
    let acoustic = MLXHawkNetwork(weights: weights)
    eval(acoustic)

    let vocabulary = try JSONDecoder().decode(KanaTextVocabulary.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/vocabulary.json")))
    var shape = try JSONDecoder().decode(KanaTextShape.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/shape.json")))
    shape.kanaInput = mode != "audio"
    shape.audioDim = 0
    if mode != "kana" {
        shape.audioDim = acoustic.modelDim
    }
    let model = MLXKanaTextModel(shape: shape, inputVocabulary: vocabulary.input.count, outputVocabulary: vocabulary.output.count)
    let own = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    let saved = try loadArrays(url: URL(fileURLWithPath: initDir + "/weights.safetensors"))
    let kept = saved.filter { own[$0.key]?.shape == $0.value.shape }
    model.update(parameters: ModuleParameters.unflattened(kept))
    eval(model)
    let parameterCount = own.values.reduce(0) { $0 + $1.size }
    print("mode \(mode): \(parameterCount) parameters, \(kept.count) of \(own.count) arrays from \(initDir); acoustic \(acousticPath) (\(acoustic.modelDim) wide, frozen)")

    var lm: KanaNgramLM? = nil
    if let lmPath = options["--kana-lm"]?.first {
        guard let loaded = KanaNgramLM(contentsOfFile: lmPath, vocabulary: kanaVocabulary) else {
            fail("kanatext listen: cannot read \(lmPath)")
        }
        lm = loaded
    }
    let evalSets = (options["--eval"] ?? []).map { (name: (($0 as NSString).lastPathComponent as NSString).deletingPathExtension, samples: readListenSamples($0)) }
    func evaluateAll(_ dir: String) throws -> Double {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var selection = 0.0
        for set in evalSets {
            let (cer, cut, empty) = try listenEvaluate(model, vocabulary, acoustic, kanaVocabulary, lm, set.samples,
                                                       outputPath: dir + "/outputs_\(set.name).tsv")
            print(String(format: "  %@: CER %.2f%% (%d utterances, %d cut, %d without CTC kana)", set.name, cer, set.samples.count, cut, empty))
            if selection == 0.0 {
                selection = cer
            }
        }
        return selection
    }
    if epochs == 0 {
        _ = try evaluateAll(outDir + "/ep0")
        try saveModel(model, vocabulary: vocabulary, to: outDir + "/ep0")
        return
    }

    var noiseBank: NoiseBank? = nil
    if let bankPath = options["--noise-bank"]?.first {
        noiseBank = try NoiseBank(manifestPath: bankPath)
    }
    let augmenter = FeatureAugmenter(noiseBank: noiseBank)
    let loaded = readListenSamples(positional[0])
    let samples = loaded.filter { s in
        s.text.isEmpty != true && Double(s.text.count) <= ListenDefaults.maxCharsPerFrame * Double(s.frames)
    }
    var batches = listenBatches(samples)
    let totalSteps = epochs * batches.count
    let warmupSteps = ListenDefaults.warmupSteps(total: totalSteps)
    // Reference kana per text unit, for carrying the units over to the recognized kana.
    var referenceUnits: [[String]] = []
    if shape.kanaInput {
        guard let dictPath = options["--english-dict"]?.first, let english = try? EnglishPronunciations(contentsOfFile: dictPath) else {
            fail("kanatext listen: training with kana needs --english-dict <cmudict>")
        }
        let converter = KanjiConverter(english: english)
        final class UnitKana: @unchecked Sendable {
            var items: [[String]]
            init(count: Int) {
                items = [[String]](repeating: [], count: count)
            }
        }
        let buffer = UnitKana(count: samples.count)
        DispatchQueue.concurrentPerform(iterations: 16) { worker in
            var i = worker
            while i < samples.count {
                buffer.items[i] = KanaTextUnits.splitText(samples[i].text).map { converter.convertToHiragana($0) }
                i += 16
            }
        }
        referenceUnits = buffer.items
    }
    print("train \(samples.count) utterances (\(loaded.count - samples.count) dropped: empty or more than \(ListenDefaults.maxCharsPerFrame) characters per frame), \(batches.count) batches per epoch, \(totalSteps) steps")

    // The frame attention (`listen.*`) and the pretrained kanatext layers have their own optimizers: with both, the
    // pretrained layers stay frozen for `freezeEpochs`, then learn at `baseRateRatio` of the rate (Adam ignores a
    // constant scale on the gradient, so the rate itself is set apart).
    let both = shape.kanaInput && 0 < shape.audioDim
    let listenOptimizer = ArrayLRAdam(learningRate: ListenDefaults.lrMax, betas: (0.9, 0.98), eps: 1e-9)
    let baseOptimizer = ArrayLRAdam(learningRate: ListenDefaults.lrMax, betas: (0.9, 0.98), eps: 1e-9, weightDecay: ListenDefaults.baseWeightDecay)
    let scheduler = CosineLRScheduler(lrMax: ListenDefaults.lrMax, lrMin: 0.0)
    var freezeSteps = 0
    var baseRatio: Float = 1.0
    if both {
        freezeSteps = ListenDefaults.freezeEpochs * batches.count
        baseRatio = ListenDefaults.baseRateRatio
        print("frame attention at \(ListenDefaults.lrMax) (warmup \(warmupSteps) steps); pretrained layers frozen for \(freezeSteps) steps, then at \(baseRatio) of it; \(ListenDefaults.kanaSwapRate) of the kana swapped")
    }
    let lossAndGrad = valueAndGrad(model: model) { (m: MLXKanaTextModel, a: [MLXArray]) -> [MLXArray] in
        var memory: MLXArray? = nil
        var mask: MLXArray? = nil
        if m.shape.kanaInput {
            memory = m.encode(a[0])
            mask = a[3]
        }
        var audio: MLXArray? = nil
        var audioMask: MLXArray? = nil
        if 0 < m.shape.audioDim {
            audio = a[4]
            audioMask = a[5]
        }
        let logits = m.decode(a[1], memory: memory, mask: mask, audio: audio, audioMask: audioMask)
        return [MLXKanaTextModel.loss(logits: logits, targets: a[2], smoothing: Defaults.smoothing)]
    }
    var order = SplitMix64(seed: Defaults.seed)
    var noising = SplitMix64(seed: Defaults.seed ^ 0x6B61_6E61)
    var step = 0
    var best = Double.greatestFiniteMagnitude
    var ep = 1
    while ep <= epochs {
        let start = CFAbsoluteTimeGetCurrent()
        augmenter.epochSalt = UInt64(ep)
        batches.shuffle(using: &order)
        var lossSum: Float = 0.0
        var windowSum: Float = 0.0
        var alignedUnits = 0
        var totalUnits = 0
        var swappedKana = 0
        var sourceKana = 0
        let prefetch = ListenFeatures(count: 0)
        prefetch.items = listenFeatures(samples, batches[0], augmenter: augmenter)
        var bi = 0
        while bi < batches.count {
            let current = prefetch.items
            let group = DispatchGroup()
            if bi + 1 < batches.count {
                let upcoming = batches[bi + 1]
                group.enter()
                DispatchQueue.global().async {
                    prefetch.items = listenFeatures(samples, upcoming, augmenter: augmenter)
                    group.leave()
                }
            }
            let (features, counts) = listenPadded(current)
            let acousticOut = listenAcoustic(acoustic, kanaVocabulary, features: features, counts: counts)
            let audioMask = MLXKanaTextModel.paddingMask(acousticOut.frameCounts, width: acousticOut.frames.dim(1))
            var inputs: [MLXArray] = []
            if shape.kanaInput {
                var chunks: [Chunk] = []
                var i = 0
                while i < batches[bi].count {
                    let index = batches[bi][i]
                    var swapRate = 0.0
                    if both {
                        swapRate = ListenDefaults.kanaSwapRate
                    }
                    let (chunk, aligned, unitCount, swapped) = listenAlignedChunk(recognized: acousticOut.kana[i], referenceUnits: referenceUnits[index],
                                                                               text: samples[index].text, swapRate: swapRate, vocabulary, using: &noising)
                    if step == 0 && i < 3 {
                        let shown = listenAlignedUnits(recognized: acousticOut.kana[i], referenceUnits: referenceUnits[index])
                        print("  example: " + shown.map { u in
                            var tag = ""
                            if u.aligned != true {
                                tag = " (misaligned)"
                            }
                            return "[\(u.kana) | \(u.reference)\(tag)]"
                        }.joined(separator: " "))
                    }
                    alignedUnits += aligned
                    totalUnits += unitCount
                    swappedKana += swapped
                    sourceKana += chunk.source.count
                    chunks.append(chunk)
                    i += 1
                }
                let sw = roundUp(chunks.map { $0.source.count }.max() ?? 1)
                let tw = roundUp(chunks.map { $0.target.count }.max() ?? 1)
                inputs = [
                    padded(chunks.map { $0.source }, width: sw, fill: KanaTextVocabulary.pad),
                    padded(chunks.map { $0.previous }, width: tw, fill: KanaTextVocabulary.pad),
                    padded(chunks.map { $0.target }, width: tw, fill: KanaTextVocabulary.pad),
                    unitMask(chunks, targetWidth: tw, sourceWidth: sw),
                    acousticOut.frames,
                    audioMask
                ]
            } else {
                let targetsRows = batches[bi].map { vocabulary.encodeOutput(samples[$0].text) + [KanaTextVocabulary.eos] }
                let previousRows = targetsRows.map { [KanaTextVocabulary.bos] + $0.dropLast() }
                let tw = roundUp(targetsRows.map { $0.count }.max() ?? 1)
                inputs = [
                    MLXArray.zeros([1, 1], type: Int32.self),
                    padded(previousRows, width: tw, fill: KanaTextVocabulary.pad),
                    padded(targetsRows, width: tw, fill: KanaTextVocabulary.pad),
                    MLXArray.zeros([1, 1, 1, 1]),
                    acousticOut.frames,
                    audioMask
                ]
            }
            step += 1
            // ArrayLRAdam has no bias correction; it is applied to the learning rate.
            let t = Float(step)
            let correction = (1.0 - pow(Float(0.98), t)).squareRoot() / (1.0 - pow(Float(0.9), t))
            let rate = correction * scheduler.learningRate(step: step, totalSteps: totalSteps, warmupSteps: warmupSteps)
            listenOptimizer.learningRate = MLXArray(rate)
            baseOptimizer.learningRate = MLXArray(rate * baseRatio)
            let (loss, grads) = lossAndGrad(model, inputs)
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: Defaults.clipNorm)
            var listenGrads: [(String, MLXArray)] = []
            var baseGrads: [(String, MLXArray)] = []
            for (key, value) in clipped.flattened() {
                if key.hasPrefix("listen.") {
                    listenGrads.append((key, value))
                }
                if key.hasPrefix("listen.") != true {
                    baseGrads.append((key, value))
                }
            }
            if listenGrads.isEmpty != true {
                listenOptimizer.update(model: model, gradients: ModuleParameters.unflattened(listenGrads))
            }
            if freezeSteps < step {
                baseOptimizer.update(model: model, gradients: ModuleParameters.unflattened(baseGrads))
            }
            eval(model, listenOptimizer, baseOptimizer, loss)
            let value = loss[0].item(Float.self)
            lossSum += value
            windowSum += value
            if step % ListenDefaults.logEvery == 0 {
                print(String(format: "  step %d: loss %.4f (%.0f s into the epoch, peak %d MB)", step, windowSum / Float(ListenDefaults.logEvery),
                             CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20))
                windowSum = 0.0
            }
            group.wait()
            bi += 1
        }
        print(String(format: "epoch %d/%d loss %.4f (%.0f s, peak %d MB)", ep, epochs, lossSum / Float(batches.count),
                     CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20))
        if shape.kanaInput {
            print(String(format: "  recognized kana in %d of %d units (%.1f%%; the rest misaligned, no loss); %d of %d kana swapped", alignedUnits, totalUnits,
                         100.0 * Double(alignedUnits) / Double(max(1, totalUnits)), swappedKana, sourceKana))
        }
        let selection = try evaluateAll(outDir + "/ep\(ep)")
        try saveModel(model, vocabulary: vocabulary, to: outDir + "/ep\(ep)")
        if 0.0 < selection && selection < best {
            best = selection
            try saveModel(model, vocabulary: vocabulary, to: outDir + "/best")
            print("  best so far (\(evalSets.first?.name ?? "") CER \(String(format: "%.2f", selection))%)")
        }
        ep += 1
    }
}
