import Foundation
import Haitaka
import MLX
import MLXNN
import MLXOptimizers

// kanatext charctc: characters straight from the sound, without kana in between. The acoustic model (frozen) gives
// its frames (`MLXHawkNetwork.listenFrames`); `MLXCharAdapter` reads them with local self-attention that also sees the
// frames after each frame, and writes the characters of `KanaTextVocabulary.output` by CTC (greedy in evaluation).
//   kanatext charctc --acoustic <weights.safetensors> --init <kanatext dir> --out <dir> [-e epochs]
//                    [--noise-bank <jsonl>] [--eval <manifest.jsonl>]... [<train manifest.jsonl>]
// The character readout starts from the kanatext decoder's readout. Writes fileId, reference and output per utterance
// to <dir>/ep<N>/outputs_<eval name>.tsv (as listen, so the same comparison applies).

enum CharCTCDefaults {
    static let epochs = 3
    static let lrMax: Float = 0.0005
    /// Warmup: a tenth of the steps, between 100 and 500.
    static func warmupSteps(total: Int) -> Int {
        return min(500, max(100, total / 10))
    }
    static let clipNorm: Float = 1.0
}

/// Greedy CTC: the best character per frame, repeats merged, blanks (0) and other special ids dropped.
func charGreedy(_ logits: MLXArray, counts: [Int], _ vocabulary: KanaTextVocabulary) -> [String] {
    let best = argMax(logits, axis: -1)
    eval(best)
    let width = logits.dim(1)
    let ids = best.asArray(Int32.self)
    var texts: [String] = []
    var r = 0
    while r < counts.count {
        var out: [Int] = []
        var previous: Int32 = -1
        var t = 0
        while t < counts[r] {
            let id = ids[r * width + t]
            if id != previous && 3 < Int(id) {
                out.append(Int(id))
            }
            previous = id
            t += 1
        }
        texts.append(vocabulary.decodeOutput(out))
        r += 1
    }
    return texts
}

func runCharCTC(options: [String: [String]], positional: [String]) throws {
    guard let acousticPath = options["--acoustic"]?.first, let initDir = options["--init"]?.first, let outDir = options["--out"]?.first else {
        fail("usage: kanatext charctc --acoustic <weights> --init <kanatext dir> --out <dir> [-e epochs] [--noise-bank <jsonl>] [--eval <manifest>]... [<train manifest>]")
    }
    let epochs = Int(options["-e"]?.first ?? "") ?? CharCTCDefaults.epochs
    if 0 < epochs && positional.count != 1 {
        fail("kanatext charctc: training needs one train manifest")
    }
    Device.setDefault(device: .gpu)
    MemoryWatch.limitMLX(cache: SpeechDefaults.cacheLimitBytes)
    var memoryWatch = MemoryWatch()
    MLXRandom.seed(Defaults.seed)

    let weights = try HawkWeights.load(from: URL(fileURLWithPath: acousticPath))
    let acoustic = MLXHawkNetwork(weights: weights)
    eval(acoustic)
    let vocabulary = try JSONDecoder().decode(KanaTextVocabulary.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/vocabulary.json")))
    var shape = CharAdapterShape()
    shape.inputDim = acoustic.modelDim
    shape.outputDim = vocabulary.output.count
    let adapter = MLXCharAdapter(shape: shape)
    let saved = try loadArrays(url: URL(fileURLWithPath: initDir + "/weights.safetensors"))
    var readout: [(String, MLXArray)] = []
    for key in ["wOut", "bOut"] {
        if let value = saved[key], value.shape == Dictionary(uniqueKeysWithValues: adapter.parameters().flattened())[key]?.shape {
            readout.append((key, value))
        }
    }
    adapter.update(parameters: ModuleParameters.unflattened(readout))
    eval(adapter)
    let parameterCount = adapter.parameters().flattened().reduce(0) { $0 + $1.1.size }
    print("charctc: \(parameterCount) parameters (\(shape.layers) layers, width \(shape.modelDim), frames -\(shape.pastFrames)/+\(shape.futureFrames)), \(shape.outputDim) characters, readout from \(initDir) (\(readout.count) arrays); acoustic \(acousticPath) (\(acoustic.modelDim) wide, frozen)")

    func adapterInputs(_ features: MLXArray, _ counts: [Int]) -> (MLXArray, MLXArray) {
        let (frames, _) = acoustic.listenFrames(features, frameCounts: MLXArray(counts.map { Int32($0) }))
        eval(frames)
        let mask = MLXCharAdapter.windowMask(frames: frames.dim(1), counts: counts, past: shape.pastFrames, future: shape.futureFrames)
        return (frames, mask)
    }

    let evalSets = (options["--eval"] ?? []).map { (name: (($0 as NSString).lastPathComponent as NSString).deletingPathExtension, samples: readSpeechSamples($0)) }
    func evaluateAll(_ dir: String) throws -> Double {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var selection = 0.0
        for set in evalSets {
            var rows: [String] = []
            var errors = 0
            var total = 0
            for batch in speechBatches(set.samples) {
                let (features, counts) = speechPadded(speechFeatures(set.samples, batch, augmenter: nil))
                let (frames, mask) = adapterInputs(features, counts)
                let texts = charGreedy(adapter(frames, mask: mask), counts: counts, vocabulary)
                var i = 0
                while i < batch.count {
                    let s = set.samples[batch[i]]
                    let ref = scoringForm(s.text)
                    errors += editDistance(scoringForm(texts[i]), ref)
                    total += ref.count
                    rows.append("\(s.fileId)\t\(s.text)\t\(texts[i])\t")
                    i += 1
                }
            }
            try rows.joined(separator: "\n").appending("\n").write(toFile: dir + "/outputs_\(set.name).tsv", atomically: true, encoding: .utf8)
            let cer = 100.0 * Double(errors) / Double(max(1, total))
            print(String(format: "  %@: CER %.2f%% (%d utterances)", set.name, cer, set.samples.count))
            if selection == 0.0 {
                selection = cer
            }
        }
        return selection
    }
    func save(_ dir: String) throws {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var arrays: [String: MLXArray] = [:]
        for (k, v) in adapter.parameters().flattened() {
            arrays[k] = v
        }
        try MLX.save(arrays: arrays, url: URL(fileURLWithPath: dir + "/weights.safetensors"))
        try JSONEncoder().encode(shape).write(to: URL(fileURLWithPath: dir + "/shape.json"))
        try JSONEncoder().encode(vocabulary).write(to: URL(fileURLWithPath: dir + "/vocabulary.json"))
    }
    if epochs == 0 {
        _ = try evaluateAll(outDir + "/ep0")
        return
    }

    var noiseBank: NoiseBank? = nil
    if let bankPath = options["--noise-bank"]?.first {
        noiseBank = try NoiseBank(manifestPath: bankPath)
    }
    let augmenter = FeatureAugmenter(noiseBank: noiseBank)
    let loaded = readSpeechSamples(positional[0])
    let samples = loaded.filter { s in
        s.text.isEmpty != true && Double(s.text.count) <= SpeechDefaults.maxCharsPerFrame * Double(s.frames)
    }
    var batches = speechBatches(samples)
    let totalSteps = epochs * batches.count
    let warmupSteps = CharCTCDefaults.warmupSteps(total: totalSteps)
    print("train \(samples.count) utterances (\(loaded.count - samples.count) dropped), \(batches.count) batches per epoch, \(totalSteps) steps, warmup \(warmupSteps)")

    let optimizer = ArrayLRAdam(learningRate: CharCTCDefaults.lrMax, betas: (0.9, 0.98), eps: 1e-9)
    let scheduler = CosineLRScheduler(lrMax: CharCTCDefaults.lrMax, lrMin: 0.0)
    let lossAndGrad = valueAndGrad(model: adapter) { (m: MLXCharAdapter, a: [MLXArray]) -> [MLXArray] in
        let ext = MLXCTCLoss.ExtendedTargets(extTargets: a[2], skipMask: a[3], validMask: a[4], finalIndex1: a[5],
                                             finalIndex2: a[6], hasSecondFinal: a[7], inputLengths: a[8])
        return [MLXCTCLoss.loss(logits: m(a[0], mask: a[1]), targets: ext)]
    }
    var order = SplitMix64(seed: Defaults.seed)
    var step = 0
    var best = Double.greatestFiniteMagnitude
    var ep = 1
    while ep <= epochs {
        let start = CFAbsoluteTimeGetCurrent()
        augmenter.epochSalt = UInt64(ep)
        batches.shuffle(using: &order)
        var lossSum: Float = 0.0
        let prefetch = SpeechFeatures(count: 0)
        prefetch.items = speechFeatures(samples, batches[0], augmenter: augmenter)
        var bi = 0
        while bi < batches.count {
            let current = prefetch.items
            let group = DispatchGroup()
            if bi + 1 < batches.count {
                let upcoming = batches[bi + 1]
                group.enter()
                DispatchQueue.global().async {
                    prefetch.items = speechFeatures(samples, upcoming, augmenter: augmenter)
                    group.leave()
                }
            }
            let (features, counts) = speechPadded(current)
            let (frames, mask) = adapterInputs(features, counts)
            let targets = batches[bi].map { vocabulary.encodeOutput(samples[$0].text) }
            let ext = MLXCTCLoss.ExtendedTargets(targetsBatch: targets, frameCounts: counts, blankId: KanaTextVocabulary.pad)
            step += 1
            let t = Float(step)
            let correction = (1.0 - pow(Float(0.98), t)).squareRoot() / (1.0 - pow(Float(0.9), t))
            optimizer.learningRate = MLXArray(correction * scheduler.learningRate(step: step, totalSteps: totalSteps, warmupSteps: warmupSteps))
            let (loss, grads) = lossAndGrad(adapter, [frames, mask] + ext.toArrays())
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: CharCTCDefaults.clipNorm)
            optimizer.update(model: adapter, gradients: clipped)
            eval(adapter, optimizer, loss)
            lossSum += loss[0].item(Float.self)
            if step % SpeechDefaults.logEvery == 0 {
                print(memoryWatch.report(step: step))
                print(String(format: "  step %d: loss %.4f (%.0f s into the epoch, peak %d MB)", step, lossSum / Float(bi + 1),
                             CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20))
            }
            group.wait()
            bi += 1
        }
        print(String(format: "epoch %d/%d loss %.4f (%.0f s, peak %d MB)", ep, epochs, lossSum / Float(batches.count),
                     CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20))
        let selection = try evaluateAll(outDir + "/ep\(ep)")
        try save(outDir + "/ep\(ep)")
        if 0.0 < selection && selection < best {
            best = selection
            try save(outDir + "/best")
            print("  best so far (\(evalSets.first?.name ?? "") CER \(String(format: "%.2f", selection))%)")
        }
        ep += 1
    }
}

/// kanatext kana-dump --acoustic <weights.safetensors> --out <tsv> <manifest.jsonl>
/// Writes the acoustic model's greedy CTC kana for every utterance (path, kana), batched on the GPU; for checking the
/// training labels' readings against what the model hears.
func runKanaDump(options: [String: [String]], positional: [String]) throws {
    guard let acousticPath = options["--acoustic"]?.first, let outPath = options["--out"]?.first, positional.count == 1 else {
        fail("usage: kanatext kana-dump --acoustic <weights> --out <tsv> <manifest.jsonl>")
    }
    Device.setDefault(device: .gpu)
    MemoryWatch.limitMLX(cache: SpeechDefaults.cacheLimitBytes)
    let weights = try HawkWeights.load(from: URL(fileURLWithPath: acousticPath))
    guard let kanaVocabulary = weights.vocabulary else {
        fail("kanatext kana-dump: the weights carry no kana vocabulary")
    }
    let acoustic = MLXHawkNetwork(weights: weights)
    eval(acoustic)
    let samples = readSpeechSamples(positional[0])
    let batches = speechBatches(samples)
    var lines: [String] = []
    let start = CFAbsoluteTimeGetCurrent()
    for (b, batch) in batches.enumerated() {
        let (features, counts) = speechPadded(speechFeatures(samples, batch, augmenter: nil))
        let logits = acoustic(features, frameCounts: MLXArray(counts.map { Int32($0) }))
        let best = argMax(logits, axis: -1)
        eval(best)
        let width = logits.dim(1)
        let ids = best.asArray(Int32.self)
        var r = 0
        while r < batch.count {
            var text = ""
            var previous: Int32 = -1
            var t = 0
            while t < counts[r] {
                let id = ids[r * width + t]
                if id != previous && id != Int32(TextVocabulary.padId) {
                    text.append(kanaVocabulary.char(for: Int(id)))
                }
                previous = id
                t += 1
            }
            lines.append(samples[batch[r]].path + "\t" + text)
            r += 1
        }
        if (b + 1) % 200 == 0 {
            print(String(format: "  %d / %d batches (%.0f s)", b + 1, batches.count, CFAbsoluteTimeGetCurrent() - start))
        }
    }
    try (lines.joined(separator: "\n") + "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
    print(String(format: "%d utterances -> %@ (%.0f s)", lines.count, outPath, CFAbsoluteTimeGetCurrent() - start))
}
