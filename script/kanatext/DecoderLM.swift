import Foundation
import Haitaka
import MLX
import MLXNN
import MLXOptimizers

// kanatext lm: pretrains the decoder that charjoint uses as a character language model on text alone: no kana and
// no sound, the decoder writes each line one character at a time. It starts from a kanatext model's decoder and adds
// causal local self-attention after `DecoderLMDefaults.attentionAfter` (starting as the identity).
//   kanatext lm --init <kanatext dir> --out <dir> [-e epochs] --text <file>... [--eval-text <file>]...
// Lines are NFKC-folded and cut at characters outside the vocabulary (`CharJointNetwork.characterLMLines`); a piece
// that ends a line also learns eos. Reports the mean cross entropy per character (nats) on the eval text each epoch.

enum DecoderLMDefaults {
    static let epochs = 3
    static let lrMax: Float = 0.0005
    static let attentionAfter = [2, 5]
    /// Characters per piece (longer pieces are split) and characters per batch.
    static let maxPiece = 256
    static let batchTokens = 32_768
    /// MLX buffer cache, and steps between memory reports.
    static let cacheLimit = 4 << 30
    static let memoryReportEvery = 200
    static let smoothing: Float = 0.1
    static let clipNorm: Float = 1.0
}

/// Text lines as decoder training pieces: (characters, whether the piece ends its line).
func decoderLMPieces(_ paths: [String], _ vocabulary: KanaTextVocabulary) -> [(ids: [Int], ends: Bool)] {
    var pieces: [(ids: [Int], ends: Bool)] = []
    for path in paths {
        for line in readLines(path) {
            let parts = CharJointNetwork.characterLMLines(line, vocabulary: vocabulary)
            for (k, part) in parts.enumerated() {
                var start = 0
                while start < part.count {
                    let end = min(part.count, start + DecoderLMDefaults.maxPiece)
                    pieces.append((ids: Array(part[start..<end]), ends: k == parts.count - 1 && end == part.count))
                    start = end
                }
            }
        }
    }
    return pieces
}

/// Batches of pieces of similar length within the token budget.
func decoderLMBatches(_ pieces: [(ids: [Int], ends: Bool)]) -> [[Int]] {
    let order = pieces.indices.sorted { pieces[$0].ids.count < pieces[$1].ids.count }
    var batches: [[Int]] = []
    var current: [Int] = []
    for i in order {
        let width = roundUp(pieces[i].ids.count + 1)
        if current.isEmpty != true && DecoderLMDefaults.batchTokens < width * (current.count + 1) {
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

func runDecoderLM(options: [String: [String]]) throws {
    guard let initDir = options["--init"]?.first, let outDir = options["--out"]?.first, let textPaths = options["--text"] else {
        fail("usage: kanatext lm --init <kanatext dir> --out <dir> [-e epochs] --text <file>... [--eval-text <file>]...")
    }
    let epochs = Int(options["-e"]?.first ?? "") ?? DecoderLMDefaults.epochs
    Device.setDefault(device: .gpu)
    MemoryWatch.limitMLX(cache: DecoderLMDefaults.cacheLimit)
    var memoryWatch = MemoryWatch()
    MLXRandom.seed(Defaults.seed)
    let vocabulary = try JSONDecoder().decode(KanaTextVocabulary.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/vocabulary.json")))
    var shape = try JSONDecoder().decode(KanaTextShape.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/shape.json")))
    shape.kanaInput = false
    shape.audioDim = 0
    if shape.decoderAttentionAfter.isEmpty {
        shape.decoderAttentionAfter = DecoderLMDefaults.attentionAfter
    }
    let model = MLXKanaTextModel(shape: shape, inputVocabulary: vocabulary.input.count, outputVocabulary: vocabulary.output.count)
    let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    var loaded: [(String, MLXArray)] = []
    for (k, v) in try loadArrays(url: URL(fileURLWithPath: initDir + "/weights.safetensors")) where current[k]?.shape == v.shape {
        loaded.append((k, v))
    }
    model.update(parameters: ModuleParameters.unflattened(loaded))
    eval(model)
    let parameterCount = current.values.reduce(0) { $0 + $1.size }
    print("lm: \(parameterCount) parameters, \(loaded.count) of \(current.count) arrays from \(initDir), attention after \(shape.decoderAttentionAfter) (window \(shape.decoderAttentionWindow))")

    let pieces = decoderLMPieces(textPaths, vocabulary)
    var batches = decoderLMBatches(pieces)
    let evalPieces = decoderLMPieces(options["--eval-text"] ?? [], vocabulary)
    let evalBatches = decoderLMBatches(evalPieces)
    let characters = pieces.reduce(0) { $0 + $1.ids.count }
    print("text: \(pieces.count) pieces, \(characters) characters, \(batches.count) batches per epoch; eval \(evalPieces.count) pieces")

    func arrays(_ batch: [Int], _ source: [(ids: [Int], ends: Bool)]) -> (MLXArray, MLXArray) {
        let width = roundUp((batch.map { source[$0].ids.count }.max() ?? 0) + 1)
        let previous = padded(batch.map { [KanaTextVocabulary.bos] + source[$0].ids }, width: width, fill: KanaTextVocabulary.pad)
        let next = padded(batch.map { i in
            var t = source[i].ids
            if source[i].ends {
                t.append(KanaTextVocabulary.eos)
            }
            return t
        }, width: width, fill: KanaTextVocabulary.pad)
        return (previous, next)
    }
    func evaluate() -> Double {
        var total = 0.0
        var count = 0.0
        for batch in evalBatches {
            let (previous, next) = arrays(batch, evalPieces)
            let logp = logSoftmax(model.decode(previous, memory: nil, mask: nil), axis: -1)
            let nll = -takeAlong(logp, next.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
            let valid = (next .!= MLXArray(Int32(KanaTextVocabulary.pad))).asType(.float32)
            total += Double(sum(nll * valid).item(Float.self))
            count += Double(sum(valid).item(Float.self))
        }
        return total / max(1.0, count)
    }
    if evalBatches.isEmpty != true {
        print(String(format: "  eval before training: %.4f nats per character", evaluate()))
    }
    let totalSteps = epochs * batches.count
    let warmupSteps = CharCTCDefaults.warmupSteps(total: totalSteps)
    let optimizer = ArrayLRAdam(learningRate: DecoderLMDefaults.lrMax, betas: (0.9, 0.98), eps: 1e-9)
    let scheduler = CosineLRScheduler(lrMax: DecoderLMDefaults.lrMax, lrMin: 0.0)
    let lossAndGrad = valueAndGrad(model: model) { (m: MLXKanaTextModel, a: [MLXArray]) -> [MLXArray] in
        return [MLXKanaTextModel.loss(logits: m.decode(a[0], memory: nil, mask: nil), targets: a[1], smoothing: DecoderLMDefaults.smoothing)]
    }
    var order = SplitMix64(seed: Defaults.seed)
    var step = 0
    var best = Double.greatestFiniteMagnitude
    var ep = 1
    while ep <= epochs {
        let start = CFAbsoluteTimeGetCurrent()
        batches.shuffle(using: &order)
        var lossSum: Float = 0.0
        for batch in batches {
            let (previous, next) = arrays(batch, pieces)
            step += 1
            let t = Float(step)
            let correction = (1.0 - pow(Float(0.98), t)).squareRoot() / (1.0 - pow(Float(0.9), t))
            optimizer.learningRate = MLXArray(correction * scheduler.learningRate(step: step, totalSteps: totalSteps, warmupSteps: warmupSteps))
            let (loss, grads) = lossAndGrad(model, [previous, next])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: DecoderLMDefaults.clipNorm)
            optimizer.update(model: model, gradients: clipped)
            eval(model, optimizer, loss)
            lossSum += loss[0].item(Float.self)
            if step % DecoderLMDefaults.memoryReportEvery == 0 {
                print(memoryWatch.report(step: step))
            }
        }
        var line = String(format: "epoch %d/%d loss %.4f (%.0f s, peak %d MB)", ep, epochs, lossSum / Float(max(1, batches.count)),
                          CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20)
        var score = Double(-ep)
        if evalBatches.isEmpty != true {
            score = evaluate()
            line += String(format: "; eval %.4f nats per character", score)
        }
        print(line)
        try saveModel(model, vocabulary: vocabulary, to: outDir + "/ep\(ep)")
        if score < best {
            best = score
            try saveModel(model, vocabulary: vocabulary, to: outDir + "/best")
        }
        ep += 1
    }
}
