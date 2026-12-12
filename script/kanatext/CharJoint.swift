import Foundation
import Haitaka
import MLX
import MLXNN
import MLXOptimizers

// kanatext charjoint: characters from the sound by joint CTC and attention (Watanabe et al. 2017). The acoustic model
// (frozen) gives its frames; `MLXCharAdapter` reads them (seeing frames after each frame) and writes characters by CTC;
// a decoder (the kanatext decoder without its kana encoder) writes the utterance one character at a time, attending to
// the adapter output pooled over 2 frames with sinusoidal positions.
//   kanatext charjoint --acoustic <weights.safetensors> --init <kanatext dir> --adapter <charctc dir> --out <dir>
//                      [-e epochs] [--weights <charjoint dir>] [--tune-layers N --english-dict <cmudict>] [--noise-bank <jsonl>]
//                      [--eval <manifest.jsonl>]... [<train manifest.jsonl>]
// --tune-layers trains the acoustic model's top N layers too (at `acousticRate`, keeping its kana CTC loss). Each saved
// directory also holds the acoustic model (acoustic.safetensors), so with the character LM text (char_lm*.txt) it is a
// model directory for transcribe. With --english-dict, evaluation also reports the
// acoustic model's greedy kana CER.
// The adapter starts from a charctc run, the decoder from the kanatext decoder (its frame attention from zero, so it
// starts as the kanatext language model). Evaluation decodes greedily, the decoder stopping at eos, after twice the
// CTC characters plus 8, or on repetition, and by joint CTC/attention beam search (`jointBeam`). Writes fileId, reference and output per utterance to
// <dir>/ep<N>/outputs_<eval name>.tsv (decoder), ctc_<eval name>.tsv (CTC) and beam_<eval name>.tsv (joint beam).
// --weights evaluates a trained charjoint run (-e 0).

enum CharJointDefaults {
    static let epochs = 3
    static let lrMax: Float = 0.0005
    static let ctcWeight: Float = 0.3
    static let smoothing: Float = 0.1
    static let framePool = 2
    static let positionScale: Float = 0.15
    /// With --tune-layers: the acoustic model's learning rate (its training peak, 0.864 / width, over 10) and the weight
    /// of its kana CTC loss, kept so that the hearing does not drift.
    static func acousticRate(width: Int) -> Float {
        return 0.0864 / Float(width)
    }
    static let kanaWeight: Float = 0.3
}

final class MLXCharJoint: Module, @unchecked Sendable {
    var adapter: MLXCharAdapter
    var decoder: MLXKanaTextModel
    /// The acoustic model's trained top layers (empty: frozen).
    var top: [MLXHawkTop]

    init(adapter: MLXCharAdapter, decoder: MLXKanaTextModel, top: [MLXHawkTop]) {
        self.adapter = adapter
        self.decoder = decoder
        self.top = top
        super.init()
    }

    /// Adapter output pooled for the decoder, with positions, and the pooled counts.
    static func pooled(_ hidden: MLXArray, counts: [Int]) -> (MLXArray, [Int]) {
        let pool = CharJointDefaults.framePool
        let width = max(1, hidden.dim(1) / pool)
        var padded = hidden
        if hidden.dim(1) < width * pool {
            padded = concatenated([hidden, MLXArray.zeros([hidden.dim(0), width * pool - hidden.dim(1), hidden.dim(2)])], axis: 1)
        }
        var out = padded[0..., 0 ..< (width * pool)].reshaped([hidden.dim(0), width, pool, hidden.dim(2)]).mean(axis: 2)
        out = out + framePositions(frames: width, dim: hidden.dim(2)) * CharJointDefaults.positionScale
        return (out, counts.map { min(width, max(1, ($0 + pool - 1) / pool)) })
    }
}

func runCharJoint(options: [String: [String]], positional: [String]) throws {
    guard let acousticPath = options["--acoustic"]?.first, let initDir = options["--init"]?.first,
          let adapterDir = options["--adapter"]?.first, let outDir = options["--out"]?.first else {
        fail("usage: kanatext charjoint --acoustic <weights> --init <kanatext dir> --adapter <charctc dir> --out <dir> [-e epochs] [--noise-bank <jsonl>] [--eval <manifest>]... [<train manifest>]")
    }
    let epochs = Int(options["-e"]?.first ?? "") ?? CharJointDefaults.epochs
    if let w = Float(options["--beam-ctc"]?.first ?? "") {
        JointBeamDefaults.ctcWeight = w
    }
    if let w = Float(options["--lm-weight"]?.first ?? "") {
        JointBeamDefaults.lmWeight = w
    }
    if let w = Float(options["--lm-bonus"]?.first ?? "") {
        JointBeamDefaults.lengthBonus = w
    }
    if 0 < epochs && positional.count != 1 {
        fail("kanatext charjoint: training needs one train manifest")
    }
    Device.setDefault(device: .gpu)
    MLX.GPU.set(cacheLimit: SpeechDefaults.cacheLimitBytes)
    MLXRandom.seed(Defaults.seed)

    let weights = try HawkWeights.load(from: URL(fileURLWithPath: acousticPath))
    let acoustic = MLXHawkNetwork(weights: weights)
    eval(acoustic)
    let vocabulary = try JSONDecoder().decode(KanaTextVocabulary.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/vocabulary.json")))
    let adapterShape = try JSONDecoder().decode(CharAdapterShape.self, from: Data(contentsOf: URL(fileURLWithPath: adapterDir + "/shape.json")))
    var decoderShape = try JSONDecoder().decode(KanaTextShape.self, from: Data(contentsOf: URL(fileURLWithPath: initDir + "/shape.json")))
    decoderShape.kanaInput = false
    decoderShape.audioDim = adapterShape.modelDim
    let tuneLayers = Int(options["--tune-layers"]?.first ?? "") ?? 0
    var top: [MLXHawkTop] = []
    if 0 < tuneLayers {
        top = [MLXHawkTop(network: acoustic, first: acoustic.numLayers - tuneLayers)]
    }
    let model = MLXCharJoint(adapter: MLXCharAdapter(shape: adapterShape),
                             decoder: MLXKanaTextModel(shape: decoderShape, inputVocabulary: vocabulary.input.count,
                                                       outputVocabulary: vocabulary.output.count), top: top)
    let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    var loaded: [(String, MLXArray)] = []
    for (k, v) in try loadArrays(url: URL(fileURLWithPath: adapterDir + "/weights.safetensors")) where current["adapter." + k]?.shape == v.shape {
        loaded.append(("adapter." + k, v))
    }
    for (k, v) in try loadArrays(url: URL(fileURLWithPath: initDir + "/weights.safetensors")) where current["decoder." + k]?.shape == v.shape {
        loaded.append(("decoder." + k, v))
    }
    if let trained = options["--weights"]?.first {
        loaded = []
        for (k, v) in try loadArrays(url: URL(fileURLWithPath: trained + "/weights.safetensors")) where current[k]?.shape == v.shape && k.hasPrefix("top.") != true {
            loaded.append((k, v))
        }
    }
    model.update(parameters: ModuleParameters.unflattened(loaded))
    eval(model)
    let parameterCount = current.values.reduce(0) { $0 + $1.size }
    print("charjoint: \(parameterCount) parameters, \(loaded.count) of \(current.count) arrays from \(adapterDir) and \(initDir); acoustic \(acousticPath) (\(acoustic.modelDim) wide, top \(tuneLayers) layers trained); CTC weight \(CharJointDefaults.ctcWeight)")
    let kanaVocabulary = weights.vocabulary
    var converter: KanjiConverter? = nil
    if let dictPath = options["--english-dict"]?.first, let english = try? EnglishPronunciations(contentsOfFile: dictPath) {
        converter = KanjiConverter(english: english)
    }
    if 0 < tuneLayers && converter == nil {
        fail("kanatext charjoint: --tune-layers needs --english-dict <cmudict> for the kana targets")
    }

    func inputs(_ features: MLXArray, _ counts: [Int]) -> (MLXArray, MLXArray, MLXArray) {
        let (frames, kanaLogits) = acoustic.listenFrames(features, frameCounts: MLXArray(counts.map { Int32($0) }))
        eval(frames, kanaLogits)
        let mask = MLXCharAdapter.windowMask(frames: frames.dim(1), counts: counts, past: adapterShape.pastFrames, future: adapterShape.futureFrames)
        return (frames, mask, kanaLogits)
    }
    /// Greedy CTC kana of the acoustic model.
    func greedyKana(_ logits: MLXArray, counts: [Int]) -> [String] {
        let best = argMax(logits, axis: -1)
        eval(best)
        let width = logits.dim(1)
        let ids = best.asArray(Int32.self)
        var out: [String] = []
        var r = 0
        while r < counts.count {
            var text = ""
            var previous: Int32 = -1
            var t = 0
            while t < counts[r] {
                let id = ids[r * width + t]
                if id != previous && id != Int32(TextVocabulary.padId) {
                    if let kanaVocabulary {
                        text.append(kanaVocabulary.char(for: Int(id)))
                    }
                }
                previous = id
                t += 1
            }
            out.append(text)
            r += 1
        }
        return out
    }
    let kanaMarks: Set<Character> = ["、", "。", "？", "！", "?", "!"]

    var charLM: KanaNgramLM? = nil
    if let paths = options["--char-lm"] {
        var lines: [[Int]] = []
        for path in paths {
            let whole = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
            for line in whole.split(separator: "\n") {
                let ids = vocabulary.encodeOutput(String(line)).filter { $0 != KanaTextVocabulary.unknown }
                if ids.isEmpty != true {
                    lines.append(ids)
                }
            }
        }
        let start = CFAbsoluteTimeGetCurrent()
        charLM = KanaNgramLM(lines: lines, order: KanaNgramLM.defaultOrder, vocabularySize: vocabulary.output.count)
        print(String(format: "character %d-gram LM from %d lines (%.0f s), weight %.2f, bonus %.2f", KanaNgramLM.defaultOrder, lines.count,
                     CFAbsoluteTimeGetCurrent() - start, JointBeamDefaults.lmWeight, JointBeamDefaults.lengthBonus))
    }
    let evalSets = (options["--eval"] ?? []).map { (name: (($0 as NSString).lastPathComponent as NSString).deletingPathExtension, samples: readSpeechSamples($0)) }
    func evaluateAll(_ dir: String, beam: Bool) throws -> Double {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var selection = 0.0
        for set in evalSets {
            var rows: [String] = []
            var ctcRows: [String] = []
            var beamRows: [String] = []
            var beamErrors = 0
            var errors = 0
            var ctcErrors = 0
            var total = 0
            var cut = 0
            var kanaErrors = 0
            var kanaTotal = 0
            for batch in speechBatches(set.samples) {
                let (features, counts) = speechPadded(speechFeatures(set.samples, batch, augmenter: nil))
                let (frames, mask, kanaLogits) = inputs(features, counts)
                if let converter {
                    let kana = greedyKana(kanaLogits, counts: counts)
                    var k = 0
                    while k < batch.count {
                        let ref = Array(converter.convertToHiragana(set.samples[batch[k]].text).filter { kanaMarks.contains($0) != true })
                        kanaErrors += editDistance(Array(kana[k].filter { kanaMarks.contains($0) != true }), ref)
                        kanaTotal += ref.count
                        k += 1
                    }
                }
                let hidden = model.adapter.hidden(frames, mask: mask)
                let ctcTexts = charGreedy(model.adapter.logits(hidden), counts: counts, vocabulary)
                let (audio, audioCounts) = MLXCharJoint.pooled(hidden, counts: counts)
                eval(audio)
                let ctcIds = ctcTexts.map { vocabulary.encodeOutput($0) }
                let limits = ctcIds.map { 2 * $0.count + 8 }
                let allowed = ctcIds.map { max(2, KanaTextRepetition.longest($0)) }
                let result = model.decoder.greedyUtterances(audio: audio, frameCounts: audioCounts,
                                                            limits: limits, allowed: allowed)
                cut += result.cut
                var beamTexts: [String] = []
                if beam {
                    let logProbs = logSoftmax(model.adapter.logits(hidden), axis: -1)
                    eval(logProbs)
                    beamTexts = jointBeam(model.decoder, lm: charLM, ctcLogProbs: logProbs.asArray(Float.self), vocabulary: logProbs.dim(2),
                                          frames: logProbs.dim(1), counts: counts, audio: audio, audioCounts: audioCounts,
                                          limits: limits).map { vocabulary.decodeOutput($0) }
                }
                var i = 0
                while i < batch.count {
                    let s = set.samples[batch[i]]
                    let ref = scoringForm(s.text)
                    let text = vocabulary.decodeOutput(result.texts[i])
                    errors += editDistance(scoringForm(text), ref)
                    ctcErrors += editDistance(scoringForm(ctcTexts[i]), ref)
                    total += ref.count
                    rows.append("\(s.fileId)\t\(s.text)\t\(text)\t")
                    if beam {
                        beamErrors += editDistance(scoringForm(beamTexts[i]), ref)
                        beamRows.append("\(s.fileId)\t\(s.text)\t\(beamTexts[i])\t")
                    }
                    ctcRows.append("\(s.fileId)\t\(s.text)\t\(ctcTexts[i])\t")
                    i += 1
                }
            }
            try rows.joined(separator: "\n").appending("\n").write(toFile: dir + "/outputs_\(set.name).tsv", atomically: true, encoding: .utf8)
            try ctcRows.joined(separator: "\n").appending("\n").write(toFile: dir + "/ctc_\(set.name).tsv", atomically: true, encoding: .utf8)
            var cer = 100.0 * Double(errors) / Double(max(1, total))
            print(String(format: "  %@: CER %.2f%% (decoder, %d cut) / %.2f%% (CTC) (%d utterances); acoustic greedy kana CER %.2f%%", set.name, cer, cut,
                         100.0 * Double(ctcErrors) / Double(max(1, total)), set.samples.count, 100.0 * Double(kanaErrors) / Double(max(1, kanaTotal))))
            if beam {
                try beamRows.joined(separator: "\n").appending("\n").write(toFile: dir + "/beam_\(set.name).tsv", atomically: true, encoding: .utf8)
                print(String(format: "  %@: CER %.2f%% (joint beam %d, CTC weight %.2f)", set.name, 100.0 * Double(beamErrors) / Double(max(1, total)),
                             JointBeamDefaults.width, JointBeamDefaults.ctcWeight))
                cer = 100.0 * Double(beamErrors) / Double(max(1, total))
            }
            if selection == 0.0 {
                selection = cer
            }
        }
        return selection
    }
    func save(_ dir: String) throws {
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        var arrays: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() {
            arrays[k] = v
        }
        try MLX.save(arrays: arrays, url: URL(fileURLWithPath: dir + "/weights.safetensors"))
        try JSONEncoder().encode(adapterShape).write(to: URL(fileURLWithPath: dir + "/adapter_shape.json"))
        try JSONEncoder().encode(decoderShape).write(to: URL(fileURLWithPath: dir + "/decoder_shape.json"))
        try JSONEncoder().encode(vocabulary).write(to: URL(fileURLWithPath: dir + "/vocabulary.json"))
        try acoustic.exportWeights(vocabulary: kanaVocabulary).save(to: URL(fileURLWithPath: dir + "/acoustic.safetensors"))
    }
    if epochs == 0 {
        _ = try evaluateAll(outDir + "/ep0", beam: true)
        return
    }

    var noiseBank: NoiseBank? = nil
    if let bankPath = options["--noise-bank"]?.first {
        noiseBank = try NoiseBank(manifestPath: bankPath)
    }
    let augmenter = FeatureAugmenter(noiseBank: noiseBank)
    let all = readSpeechSamples(positional[0])
    let samples = all.filter { s in
        s.text.isEmpty != true && Double(s.text.count) <= SpeechDefaults.maxCharsPerFrame * Double(s.frames)
    }
    var batches = speechBatches(samples)
    let totalSteps = epochs * batches.count
    let warmupSteps = CharCTCDefaults.warmupSteps(total: totalSteps)
    print("train \(samples.count) utterances (\(all.count - samples.count) dropped), \(batches.count) batches per epoch, \(totalSteps) steps, warmup \(warmupSteps)")
    var kanaTargets: [[Int]] = []
    if 0 < tuneLayers, let converter, let kanaVocabulary {
        final class Targets: @unchecked Sendable {
            var items: [[Int]]
            init(count: Int) {
                items = [[Int]](repeating: [], count: count)
            }
        }
        let buffer = Targets(count: samples.count)
        DispatchQueue.concurrentPerform(iterations: 16) { worker in
            var i = worker
            while i < samples.count {
                buffer.items[i] = kanaVocabulary.textToIds(converter.convertToHiragana(samples[i].text))
                i += 16
            }
        }
        kanaTargets = buffer.items
        print(String(format: "acoustic top %d layers at %.2e, kana CTC weight %.2f", tuneLayers, CharJointDefaults.acousticRate(width: acoustic.modelDim),
                     CharJointDefaults.kanaWeight))
    }

    let optimizer = ArrayLRAdam(learningRate: CharJointDefaults.lrMax, betas: (0.9, 0.98), eps: 1e-9)
    let scheduler = CosineLRScheduler(lrMax: CharJointDefaults.lrMax, lrMin: 0.0)
    let acousticOptimizer = ArrayLRAdam(learningRate: CharJointDefaults.acousticRate(width: acoustic.modelDim), betas: (0.9, 0.98), eps: 1e-9)
    // a: frames, window mask, previous, targets, audio mask, the CTC targets (7), then with tuned layers the residual
    // stream entering them, the middle layer's output, the frame mask and the kana CTC targets (7).
    let lossAndGrad = valueAndGrad(model: model) { (m: MLXCharJoint, a: [MLXArray]) -> [MLXArray] in
        var frames = a[0]
        var kana = MLXArray(Float(0.0))
        if let tuned = m.top.first {
            let (listened, last) = tuned(a[12], middle: a[13], frameMask: a[14])
            frames = listened
            let kanaExt = MLXCTCLoss.ExtendedTargets(extTargets: a[15], skipMask: a[16], validMask: a[17], finalIndex1: a[18],
                                                     finalIndex2: a[19], hasSecondFinal: a[20], inputLengths: a[21])
            kana = MLXCTCLoss.loss(logits: acoustic.readout(last), targets: kanaExt)
        }
        let hidden = m.adapter.hidden(frames, mask: a[1])
        let ext = MLXCTCLoss.ExtendedTargets(extTargets: a[5], skipMask: a[6], validMask: a[7], finalIndex1: a[8],
                                             finalIndex2: a[9], hasSecondFinal: a[10], inputLengths: a[11])
        let ctc = MLXCTCLoss.loss(logits: m.adapter.logits(hidden), targets: ext)
        let pool = CharJointDefaults.framePool
        let width = a[4].dim(3)
        var audio = hidden[0..., 0 ..< (width * pool)].reshaped([hidden.dim(0), width, pool, hidden.dim(2)]).mean(axis: 2)
        audio = audio + framePositions(frames: width, dim: hidden.dim(2)) * CharJointDefaults.positionScale
        let logits = m.decoder.decode(a[2], memory: nil, mask: nil, audio: audio, audioMask: a[4])
        let attention = MLXKanaTextModel.loss(logits: logits, targets: a[3], smoothing: CharJointDefaults.smoothing)
        return [CharJointDefaults.ctcWeight * ctc + (1.0 - CharJointDefaults.ctcWeight) * attention + CharJointDefaults.kanaWeight * kana,
                ctc, attention, kana]
    }
    var order = SplitMix64(seed: Defaults.seed)
    var step = 0
    var best = Double.greatestFiniteMagnitude
    var ep = 1
    while ep <= epochs {
        let start = CFAbsoluteTimeGetCurrent()
        augmenter.epochSalt = UInt64(ep)
        batches.shuffle(using: &order)
        var ctcSum: Float = 0.0
        var attentionSum: Float = 0.0
        var kanaSum: Float = 0.0
        let prefetch = SpeechFeatures(count: 0)
        prefetch.items = speechFeatures(samples, batches[0], augmenter: augmenter)
        var bi = 0
        while bi < batches.count {
            let currentFeatures = prefetch.items
            let group = DispatchGroup()
            if bi + 1 < batches.count {
                let upcoming = batches[bi + 1]
                group.enter()
                DispatchQueue.global().async {
                    prefetch.items = speechFeatures(samples, upcoming, augmenter: augmenter)
                    group.leave()
                }
            }
            let (features, counts) = speechPadded(currentFeatures)
            var frames: MLXArray
            var tunedInputs: [MLXArray] = []
            let countArray = MLXArray(counts.map { Int32($0) })
            if 0 < tuneLayers {
                let lower = acoustic.listenLower(features, frameCounts: countArray, first: acoustic.numLayers - tuneLayers)
                let frameMask = lower.frameMask ?? MLXArray.ones([features.dim(0), features.dim(1), 1])
                eval(lower.x, lower.middle, frameMask)
                frames = lower.x
                let kanaExt = MLXCTCLoss.ExtendedTargets(targetsBatch: batches[bi].map { kanaTargets[$0] }, frameCounts: counts,
                                                         blankId: TextVocabulary.padId)
                tunedInputs = [lower.x, lower.middle, frameMask] + kanaExt.toArrays()
            } else {
                frames = acoustic.listenFrames(features, frameCounts: countArray).frames
                eval(frames)
            }
            let mask = MLXCharAdapter.windowMask(frames: frames.dim(1), counts: counts, past: adapterShape.pastFrames, future: adapterShape.futureFrames)
            let targets = batches[bi].map { vocabulary.encodeOutput(samples[$0].text) }
            let ext = MLXCTCLoss.ExtendedTargets(targetsBatch: targets, frameCounts: counts, blankId: KanaTextVocabulary.pad)
            let width = roundUp((targets.map { $0.count }.max() ?? 0) + 1)
            let previous = padded(targets.map { [KanaTextVocabulary.bos] + $0 }, width: width, fill: KanaTextVocabulary.pad)
            let next = padded(targets.map { $0 + [KanaTextVocabulary.eos] }, width: width, fill: KanaTextVocabulary.pad)
            let pooledWidth = max(1, frames.dim(1) / CharJointDefaults.framePool)
            let pooledCounts = counts.map { min(pooledWidth, max(1, ($0 + CharJointDefaults.framePool - 1) / CharJointDefaults.framePool)) }
            let audioMask = MLXKanaTextModel.paddingMask(pooledCounts, width: pooledWidth)
            step += 1
            let t = Float(step)
            let correction = (1.0 - pow(Float(0.98), t)).squareRoot() / (1.0 - pow(Float(0.9), t))
            let schedule = correction * scheduler.learningRate(step: step, totalSteps: totalSteps, warmupSteps: warmupSteps)
            optimizer.learningRate = MLXArray(schedule)
            acousticOptimizer.learningRate = MLXArray(schedule * CharJointDefaults.acousticRate(width: acoustic.modelDim) / CharJointDefaults.lrMax)
            let (losses, grads) = lossAndGrad(model, [frames, mask, previous, next, audioMask] + ext.toArrays() + tunedInputs)
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: CharCTCDefaults.clipNorm)
            var headGrads: [(String, MLXArray)] = []
            var topGrads: [(String, MLXArray)] = []
            for (key, value) in clipped.flattened() {
                if key.hasPrefix("top.") {
                    topGrads.append((key, value))
                } else {
                    headGrads.append((key, value))
                }
            }
            optimizer.update(model: model, gradients: ModuleParameters.unflattened(headGrads))
            if topGrads.isEmpty != true {
                acousticOptimizer.update(model: model, gradients: ModuleParameters.unflattened(topGrads))
            }
            eval(model, optimizer, acousticOptimizer, losses[0])
            ctcSum += losses[1].item(Float.self)
            attentionSum += losses[2].item(Float.self)
            kanaSum += losses[3].item(Float.self)
            if step % SpeechDefaults.logEvery == 0 {
                print(String(format: "  step %d: CTC %.4f, decoder %.4f, kana %.4f (%.0f s into the epoch, peak %d MB)", step, ctcSum / Float(bi + 1),
                             attentionSum / Float(bi + 1), kanaSum / Float(bi + 1), CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20))
            }
            group.wait()
            bi += 1
        }
        print(String(format: "epoch %d/%d CTC %.4f, decoder %.4f, kana %.4f (%.0f s, peak %d MB)", ep, epochs, ctcSum / Float(batches.count),
                     attentionSum / Float(batches.count), kanaSum / Float(batches.count), CFAbsoluteTimeGetCurrent() - start, MLX.GPU.peakMemory >> 20))
        let selection = try evaluateAll(outDir + "/ep\(ep)", beam: true)
        try save(outDir + "/ep\(ep)")
        if 0.0 < selection && selection < best {
            best = selection
            try save(outDir + "/best")
            print("  best so far (\(evalSets.first?.name ?? "") CER \(String(format: "%.2f", selection))%)")
        }
        ep += 1
    }
}

enum JointBeamDefaults {
    static let width = 4
    /// Weight of the CTC prefix score; the decoder gets the rest.
    nonisolated(unsafe) static var ctcWeight: Float = 0.7
    /// Decoder candidates scored by CTC per hypothesis and step.
    static let candidates = 8
    /// Character n-gram LM fusion: weight of its log-probability and the bonus per character.
    nonisolated(unsafe) static var lmWeight: Float = 0.2
    nonisolated(unsafe) static var lengthBonus: Float = 1.5
}

/// log(exp(a) + exp(b)).
@inline(__always) func logAdd(_ a: Float, _ b: Float) -> Float {
    if a == -Float.infinity {
        return b
    }
    if b == -Float.infinity {
        return a
    }
    let m = max(a, b)
    return m + log(exp(a - m) + exp(b - m))
}

/// One hypothesis of the joint beam: its characters, decoder score, CTC prefix score and the CTC forward variables
/// (ending in a character, ending in blank) per frame.
struct JointHypothesis {
    var tokens: [Int]
    var decoderScore: Float
    var ctcScore: Float
    var lmScore: Float
    var endsInChar: [Float]
    var endsInBlank: [Float]
    var stateRow: Int

    func score() -> Float {
        return (1.0 - JointBeamDefaults.ctcWeight) * decoderScore + JointBeamDefaults.ctcWeight * ctcScore
            + JointBeamDefaults.lmWeight * lmScore + JointBeamDefaults.lengthBonus * Float(tokens.count)
    }
}

/// Joint CTC/attention beam search (Watanabe et al. 2017) over a batch. `ctcLogProbs` [B, T, V] row-major with the
/// blank at 0; `counts` the frames per row; `audio` the decoder's frames with `audioCounts`. Each step extends every
/// hypothesis by its decoder's best `candidates` characters and by eos, scored by the CTC prefix probability; a row
/// ends when `width` hypotheses have ended or none can still beat the best ended one, or at `limits[r]` characters.
func jointBeam(_ decoder: MLXKanaTextModel, lm: KanaNgramLM?, ctcLogProbs: [Float], vocabulary: Int, frames: Int, counts: [Int],
               audio: MLXArray, audioCounts: [Int], limits: [Int]) -> [[Int]] {
    let b = counts.count
    let width = JointBeamDefaults.width
    let blank = KanaTextVocabulary.pad
    let eos = KanaTextVocabulary.eos
    func logp(_ r: Int, _ t: Int, _ c: Int) -> Float {
        return ctcLogProbs[(r * frames + t) * vocabulary + c]
    }
    let baseKV = decoder.audioKeysValues(audio)
    var live: [[JointHypothesis]] = []
    var r = 0
    while r < b {
        var blankRun = [Float](repeating: -Float.infinity, count: counts[r])
        var acc: Float = 0.0
        var t = 0
        while t < counts[r] {
            acc += logp(r, t, blank)
            blankRun[t] = acc
            t += 1
        }
        live.append([JointHypothesis(tokens: [], decoderScore: 0.0, ctcScore: 0.0, lmScore: 0.0,
                                     endsInChar: [Float](repeating: -Float.infinity, count: counts[r]), endsInBlank: blankRun, stateRow: r)])
        r += 1
    }
    var ended = [[JointHypothesis]](repeating: [], count: b)
    var states = decoder.initialStates(b)
    var rowOf = Array(0..<b)
    var tokens = [Int32](repeating: Int32(KanaTextVocabulary.bos), count: b)
    var length = 0
    while true {
        var anyLive = false
        r = 0
        while r < b {
            if live[r].isEmpty != true {
                anyLive = true
            }
            r += 1
        }
        if anyLive != true {
            break
        }
        let rowIndex = MLXArray(rowOf.map { Int32($0) })
        let kv = baseKV.map { ($0.0[rowIndex], $0.1[rowIndex]) }
        let mask = MLXKanaTextModel.paddingMask(rowOf.map { audioCounts[$0] }, width: audio.dim(1))
        let logits = decoder.step(MLXArray(tokens), states: &states, keysValues: [], mask: nil, audioKeysValues: kv, audioMask: mask)
        let logProbs = logSoftmax(logits, axis: -1)
        let top = argPartition(-logProbs, kth: JointBeamDefaults.candidates - 1, axis: -1)[0..., 0 ..< JointBeamDefaults.candidates]
        let topValues = takeAlong(logProbs, top, axis: -1)
        let eosValues = logProbs[0..., eos]
        eval(top, topValues, eosValues)
        for state in states {
            eval(state.h, state.conv)
        }
        let topIds = top.asArray(Int32.self)
        let topScores = topValues.asArray(Float.self)
        let eosScores = eosValues.asArray(Float.self)
        length += 1
        var nextRows: [Int] = []
        var nextParents: [Int32] = []
        var nextTokens: [Int32] = []
        r = 0
        while r < b {
            if live[r].isEmpty {
                r += 1
                continue
            }
            let count = counts[r]
            var proposals: [JointHypothesis] = []
            for g in live[r] {
                let n = g.stateRow
                let last = g.tokens.last ?? -1
                // eos: the whole sequence's CTC probability.
                var ender = g
                ender.decoderScore += eosScores[n]
                ender.ctcScore = logAdd(g.endsInChar[count - 1], g.endsInBlank[count - 1])
                ended[r].append(ender)
                var k = 0
                while k < JointBeamDefaults.candidates {
                    let c = Int(topIds[n * JointBeamDefaults.candidates + k])
                    k += 1
                    if c < 4 {
                        continue
                    }
                    var rn = [Float](repeating: -Float.infinity, count: count)
                    var rb = [Float](repeating: -Float.infinity, count: count)
                    if g.tokens.isEmpty {
                        rn[0] = logp(r, 0, c)
                    }
                    var psi = rn[0]
                    var t = 1
                    while t < count {
                        var phi = g.endsInBlank[t - 1]
                        if c != last {
                            phi = logAdd(phi, g.endsInChar[t - 1])
                        }
                        let emit = logp(r, t, c)
                        rn[t] = logAdd(rn[t - 1], phi) + emit
                        rb[t] = logAdd(rb[t - 1], rn[t - 1]) + logp(r, t, blank)
                        psi = logAdd(psi, phi + emit)
                        t += 1
                    }
                    var h = g
                    h.tokens.append(c)
                    h.decoderScore += topScores[n * JointBeamDefaults.candidates + k - 1]
                    h.ctcScore = psi
                    if let lm {
                        h.lmScore += lm.logProb(token: c, history: g.tokens)
                    }
                    h.endsInChar = rn
                    h.endsInBlank = rb
                    proposals.append(h)
                }
            }
            proposals.sort { $0.score() > $1.score() }
            ended[r].sort { $0.score() > $1.score() }
            if width < ended[r].count {
                ended[r].removeLast(ended[r].count - width)
            }
            var kept: [JointHypothesis] = []
            let bestEnded = ended[r].first?.score() ?? -Float.infinity
            for h in proposals.prefix(width) where bestEnded < h.score() && length < limits[r] {
                var placed = h
                nextParents.append(Int32(h.stateRow))
                placed.stateRow = nextRows.count
                nextRows.append(r)
                nextTokens.append(Int32(h.tokens.last!))
                kept.append(placed)
            }
            live[r] = kept
            r += 1
        }
        if nextRows.isEmpty {
            break
        }
        let parents = MLXArray(nextParents)
        states = states.map { $0.taking(parents) }
        rowOf = nextRows
        tokens = nextTokens
    }
    return ended.map { $0.first?.tokens ?? [] }
}

/// kanatext charjoint-cpu --acoustic <weights> --model <charjoint dir> --out <dir> [--char-lm <text>]... [--limit N] [--threads N]
///                        --eval <manifest>...
/// Decodes the eval sets on the CPU (`HawkNetwork.listen` + `CharJointNetwork`) one utterance per thread at a time, and
/// writes beam_<eval name>.tsv; for checking against the MLX decoding and timing.
func runCharJointCPU(options: [String: [String]]) throws {
    guard let acousticPath = options["--acoustic"]?.first, let modelDir = options["--model"]?.first, let outDir = options["--out"]?.first else {
        fail("usage: kanatext charjoint-cpu --acoustic <weights> --model <charjoint dir> --out <dir> [--char-lm <text>]... [--limit N] --eval <manifest>...")
    }
    let network = HawkNetwork(weights: try HawkWeights.load(from: URL(fileURLWithPath: acousticPath)))
    let joint = try CharJointNetwork(directory: modelDir)
    var lm: KanaNgramLM? = nil
    if let paths = options["--char-lm"] {
        lm = CharJointNetwork.characterLM(paths: paths, vocabulary: joint.vocabulary)
    }
    let limit = Int(options["--limit"]?.first ?? "") ?? Int.max
    let workers = Int(options["--threads"]?.first ?? "") ?? ProcessInfo.processInfo.activeProcessorCount
    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    for path in options["--eval"] ?? [] {
        let name = ((path as NSString).lastPathComponent as NSString).deletingPathExtension
        let samples = Array(readSpeechSamples(path).prefix(limit))
        final class Results: @unchecked Sendable {
            var texts: [String]
            var frames: [Int]
            init(count: Int) {
                texts = [String](repeating: "", count: count)
                frames = [Int](repeating: 0, count: count)
            }
        }
        let results = Results(count: samples.count)
        let start = CFAbsoluteTimeGetCurrent()
        // Longest first, each thread taking the next utterance, so the threads finish together.
        let order = samples.indices.sorted { samples[$0].frames > samples[$1].frames }
        let lock = NSLock()
        var next = 0
        DispatchQueue.concurrentPerform(iterations: workers) { _ in
            while true {
                lock.lock()
                let k = next
                next += 1
                lock.unlock()
                if samples.count <= k {
                    break
                }
                let i = order[k]
                let features = speechFeatures(samples, [i], augmenter: nil)[0]
                let listened = network.listen(features: features)
                let text = joint.transcribe(frames: listened.frames, count: listened.count, lm: lm)
                lock.lock()
                results.texts[i] = text
                results.frames[i] = features.count
                lock.unlock()
            }
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        var rows: [String] = []
        var errors = 0
        var total = 0
        var i = 0
        while i < samples.count {
            let ref = scoringForm(samples[i].text)
            errors += editDistance(scoringForm(results.texts[i]), ref)
            total += ref.count
            rows.append("\(samples[i].fileId)\t\(samples[i].text)\t\(results.texts[i])\t")
            i += 1
        }
        try rows.joined(separator: "\n").appending("\n").write(toFile: outDir + "/beam_\(name).tsv", atomically: true, encoding: .utf8)
        let audioSeconds = Double(results.frames.reduce(0, +)) * 0.04
        print(String(format: "  %@: CER %.2f%% (%d utterances, %.0f s of audio in %.1f s on %d threads, RTF %.4f)", name,
                     100.0 * Double(errors) / Double(max(1, total)), samples.count, audioSeconds, elapsed, workers, elapsed / max(1.0, audioSeconds)))
    }
}
