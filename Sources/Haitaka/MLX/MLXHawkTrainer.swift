import Darwin
import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// CTC training for the Hawk acoustic model. RG-LRU is a linear recurrence, so gradients flow through the whole sequence without truncation.
public final class MLXHawkTrainer: @unchecked Sendable {
    public let network: MLXHawkNetwork
    public let optimizer: ArrayLRAdam
    /// The per-label CTC loss is multiplied by this (the training data's mean label count), so the loss and the
    /// gradient clipping keep the scale of a per-utterance loss.
    public let meanLabelCount: Float

    /// Gradient norm of the most recent batch, before clipping.
    public private(set) var lastGradientNorm: Float = 0.0
    /// With an RNN-T head, the CTC and RNN-T parts of the most recent loss (each at the loss scale, before weighting).
    public private(set) var lastLossParts: [Float] = []

    /// Compiled training steps keyed by the shapes of their inputs, so each holds one traced graph. The least recently
    /// used are dropped (which frees the graph in MLX) once the process's footprint apart from MLX's arrays and buffer
    /// cache has grown `compiledStepBudget` beyond what it was at the first compiled step, or beyond `compiledStepLimit`
    /// entries.
    private var compiledSteps = CompiledStepCache(limit: MLXHawkTrainer.compiledStepLimit)
    private var compiledClusterSteps: [Int: ([MLXArray]) -> [MLXArray]] = [:]
    private var compiledGradSteps = CompiledStepCache(limit: MLXHawkTrainer.compiledStepLimit)
    private var compiledApply: (([MLXArray]) -> [MLXArray])? = nil
    public static let compiledStepLimit = 4096
    public static let compiledStepBudget = 8 << 30
    /// Steps compiled so far (each new input shape traces a graph).
    public var compileCount: Int {
        return compiledSteps.misses + compiledGradSteps.misses
    }

    /// MLX buffer cache limit at the default width. Each padded sequence length needs its own buffers, so the cache
    /// grows without bound; a limit below one step's working set forces reallocation every step and slows training.
    /// Wider models get a proportionally smaller cache (down to `minCacheLimitBytes`) so cache plus activations fit.
    public static let cacheLimitBytes = 24 << 30
    public static let minCacheLimitBytes = 6 << 30
    /// Decoupled weight decay on the weight matrices (see `ArrayLRAdam.weightDecay`).
    public static let weightDecay: Float = 0.01
    /// Intermediate CTC: layers whose residual stream is also read out and trained with CTC (shared readout).
    /// Set before the first step; empty turns it off.
    public var interCTCAfter: [Int] = []
    /// Weight of the mean intermediate CTC loss; the final layer's CTC gets 1 minus this.
    public static let interCTCWeight: Float = 0.3
    /// CR-CTC: each utterance is seen as two views with different time and frequency masks, and the frame posteriors
    /// of the two views are pulled together (symmetric KL against the other view held fixed). 0 turns it off.
    public var consistencyWeight: Float = 0.0
    /// Sub-batches whose gradients are summed before one update (1: the whole batch at once). Each part's loss is
    /// weighted by its share of the labels, so the update is that of the whole batch while activations need only a part.
    public var gradientAccumulation = 1
    /// Masks of a CR-CTC view: frequency masks over the mel channels (each also masks its delta) and time masks.
    public static let freqMasks = 2
    public static let freqMaskWidth = 15
    /// One time mask per this many frames (1 s), each up to `timeMaskWidth` frames (200 ms).
    public static let framesPerTimeMask = 25
    public static let timeMaskWidth = 5
    /// With an RNN-T head, the loss is this times the per-label RNN-T loss plus the rest times the CTC loss.
    public static let transducerWeight: Float = 0.7
    /// With a character head: the loss is this times the character CTC loss plus the rest times the kana loss.
    public static let characterWeight: Float = 0.15
    /// Label positions of the RNN-T lattice are padded to a multiple of this, so compiled steps are reused.
    public static let transducerLabelStep = 16

    /// Adam updates since the moments were last zeroed; ArrayLRAdam has no bias correction, so it is applied
    /// to the learning rate here.
    private var adamSteps = 0

    public init(network: MLXHawkNetwork, learningRate: Float, meanLabelCount: Float = 1.0) {
        self.network = network
        self.meanLabelCount = meanLabelCount
        self.optimizer = ArrayLRAdam(learningRate: learningRate, weightDecay: Self.weightDecay)
        let scaled = Self.cacheLimitBytes / max(1, network.modelDim / HawkShape.defaultModelDim)
        MLX.GPU.set(cacheLimit: max(Self.minCacheLimitBytes, scaled))
    }

    public func updateLearningRate(_ lr: Float) {
        optimizer.learningRate = MLXArray(lr)
    }

    /// Restores saved weights and resets the Adam moments.
    public func rollback(to weights: HawkWeights) {
        network.importWeights(from: weights)
        optimizer.resetState()
        adamSteps = 0
        compiledSteps.removeAll()
        compiledClusterSteps.removeAll()
        compiledGradSteps.removeAll()
        compiledApply = nil
        eval(network, optimizer)
    }

    /// Inference logits [B, T, outputDim].
    public func logits(features: MLXArray) -> MLXArray {
        return network(features)
    }

    /// Runs one CTC training step and returns the loss.
    public func trainBatchCTC(
        featuresBatch: [[[Float]]],
        targetsBatch: [[Int]],
        blankId: Int = 0,
        characterTargets: [[Int]]? = nil,
        compiled: Bool = true
    ) -> Float {
        // An empty target (noise only) trains the all-blank path.
        var validFeatures: [[[Float]]] = []
        var validTargets: [[Int]] = []
        var validCharacters: [[Int]] = []
        var frameCounts: [Int] = []
        var b = 0
        while b < featuresBatch.count {
            let frames = featuresBatch[b].count
            if 0 < frames {
                validFeatures.append(featuresBatch[b])
                validTargets.append(targetsBatch[b])
                validCharacters.append(characterTargets?[b] ?? [])
                frameCounts.append(frames)
            }
            b += 1
        }
        if validFeatures.isEmpty {
            return 0.0
        }
        let consistency = 0.0 < consistencyWeight
        let useTransducer = network.transducer.isEmpty != true
        var maskCount = 0
        if consistency {
            maskCount = 2
        }
        let transducerBase = 8 + maskCount
        var inputCount = transducerBase
        if useTransducer {
            inputCount += 3
        }
        let useCharacters = network.characterHead.isEmpty != true && characterTargets != nil
        let characterBase = inputCount
        if useCharacters {
            inputCount += 7
        }
        let interAfter = interCTCAfter
        let consistencyW = consistencyWeight
        let stack = StreamingFeatureFrontEnd.frameStack
        let tap = StreamingFeatureFrontEnd.tapDim

        let lossFn = { (model: MLXHawkNetwork, arrays: [MLXArray]) -> [MLXArray] in
            let ext = MLXCTCLoss.ExtendedTargets(
                extTargets: arrays[1],
                skipMask: arrays[2],
                validMask: arrays[3],
                finalIndex1: arrays[4],
                finalIndex2: arrays[5],
                hasSecondFinal: arrays[6],
                inputLengths: arrays[7]
            )
            var x = arrays[0]
            if consistency {
                let rows = x.dim(0)
                let frames = x.dim(1)
                let timeMask = arrays[8].reshaped([rows, frames, 1])
                let taps = x[0..., 0..., 0 ..< (stack * tap)]
                let masked = (taps.reshaped([rows, frames, stack, tap]) * arrays[9].reshaped([rows, 1, 1, tap])
                              * timeMask.reshaped([rows, frames, 1, 1])).reshaped([rows, frames, stack * tap])
                if stack * tap < x.dim(2) {
                    x = concatenated([masked, x[0..., 0..., (stack * tap)...] * timeMask], axis: 2)
                } else {
                    x = masked
                }
            }
            let out = model.logitsWithIntermediate(x, frameCounts: arrays[7], intermediateAfter: interAfter)
            var parts: [MLXArray] = []
            var loss = MLXCTCLoss.loss(logits: out.logits, targets: ext)
            if out.intermediate.isEmpty != true {
                var interSum = MLXArray(Float(0.0))
                for logits in out.intermediate {
                    interSum = interSum + MLXCTCLoss.loss(logits: logits, targets: ext)
                }
                let w = MLXHawkTrainer.interCTCWeight
                loss = loss * MLXArray(1.0 - w) + interSum * MLXArray(w / Float(out.intermediate.count))
            }
            if useTransducer {
                let lattice = model.transducer[0].blankAndEmit(
                    encoded: out.output, contexts: arrays[transducerBase], nextLabels: arrays[transducerBase + 1])
                let labelCounts = arrays[transducerBase + 2]
                let nll = MLXRNNTLoss.nll(blank: lattice.blank, emit: lattice.emit, frames: arrays[7], labels: labelCounts)
                let perLabel = sum(nll) / sum(maximum(labelCounts, MLXArray(Int32(1)))).asType(.float32)
                let w = MLXHawkTrainer.transducerWeight
                parts = [stopGradient(loss), stopGradient(perLabel)]
                loss = loss * MLXArray(1.0 - w) + perLabel * MLXArray(w)
            }
            if useCharacters {
                let characterExt = MLXCTCLoss.ExtendedTargets(
                    extTargets: arrays[characterBase], skipMask: arrays[characterBase + 1], validMask: arrays[characterBase + 2],
                    finalIndex1: arrays[characterBase + 3], finalIndex2: arrays[characterBase + 4],
                    hasSecondFinal: arrays[characterBase + 5], inputLengths: arrays[characterBase + 6])
                // First view only: the auxiliary loss does not need both.
                var encoded = out.output
                if consistency {
                    encoded = encoded[0 ..< (encoded.dim(0) / 2)]
                }
                let head = model.characterHead[0]
                let characterLoss = MLXCTCLoss.loss(
                    emissions: MLXCharacterCTCReadout.emissions(encoded: encoded, w: head.w, b: head.b, targets: characterExt),
                    targets: characterExt)
                let w = MLXHawkTrainer.characterWeight
                parts.append(stopGradient(characterLoss))
                loss = loss * MLXArray(1.0 - w) + characterLoss * MLXArray(w)
            }
            if consistency {
                let logProbs = logSoftmax(out.logits, axis: -1)
                // Read from the shape, not captured: a compiled step is reused for batches with other row counts.
                let half = logProbs.dim(0) / 2
                let first = logProbs[0..<half]
                let second = logProbs[half...]
                let heldFirst = stopGradient(first)
                let heldSecond = stopGradient(second)
                let toFirst = sum(exp(heldSecond) * (heldSecond - first), axis: -1)
                let toSecond = sum(exp(heldFirst) * (heldFirst - second), axis: -1)
                let positions = MLXArray(0..<first.dim(1)).reshaped([1, first.dim(1)])
                let valid = (positions .< arrays[7][0..<half].reshaped([-1, 1])).asType(.float32)
                let labels = maximum(arrays[4][0..<half].asType(.float32) * MLXArray(Float(0.5)), MLXArray(Float(1.0)))
                let kl = sum((toFirst + toSecond) * MLXArray(Float(0.5)) * valid) / maximum(sum(labels), MLXArray(Float(1.0)))
                loss = loss + kl * MLXArray(consistencyW)
            }
            let scale = MLXArray(self.meanLabelCount)
            return [loss * scale] + parts.map { $0 * scale }
        }
        let lg = valueAndGrad(model: network, lossFn)

        /// Inputs of the rows in `rows` (with their second view for CR-CTC) and their compile key.
        func inputs(_ rows: Range<Int>, part: Int) -> (arrays: [MLXArray], key: [Int]) {
            var viewFeatures = Array(validFeatures[rows])
            var viewTargets = Array(validTargets[rows])
            var viewCounts = Array(frameCounts[rows])
            if consistency {
                viewFeatures += viewFeatures
                viewTargets += viewTargets
                viewCounts += viewCounts
            }
            let (features, maxT) = padded(viewFeatures)
            let targets = MLXCTCLoss.ExtendedTargets(targetsBatch: viewTargets, frameCounts: viewCounts, blankId: blankId)
            var arrays = [features] + targets.toArrays()
            if consistency {
                arrays += viewMasks(frameCounts: viewCounts, maxT: maxT, part: part)
            }
            var labelPositions = 0
            if useTransducer {
                let transducerArrays = transducerInputs(targets: viewTargets, blankId: blankId)
                labelPositions = transducerArrays[1].dim(1)
                arrays += transducerArrays
            }
            if useCharacters {
                arrays += MLXCTCLoss.ExtendedTargets(targetsBatch: Array(validCharacters[rows]), frameCounts: Array(frameCounts[rows]),
                                                     blankId: 0).toArrays()
            }
            return (arrays, arrays.flatMap { $0.shape } + [labelPositions])
        }

        adamSteps += 1
        let t = Float(adamSteps)
        let lr = optimizer.learningRate * ((1.0 - pow(optimizer.betas.1, t)).squareRoot() / (1.0 - pow(optimizer.betas.0, t)))
        let rowCount = validFeatures.count
        let partCount = max(1, min(gradientAccumulation, rowCount))

        if partCount == 1 {
            // The learning rate is passed as the last input so the compiled graph reads it as an argument, not a constant.
            func step(arrays: [MLXArray]) -> [MLXArray] {
                let (lossValues, grads) = lg(self.network, Array(arrays[0..<inputCount]))
                let (clipped, norm) = clipGradNorm(gradients: grads, maxNorm: 5.0)
                let outer = self.optimizer.learningRate
                self.optimizer.learningRate = arrays[inputCount]
                self.optimizer.update(model: self.network, gradients: clipped)
                self.optimizer.learningRate = outer
                return lossValues + [norm]
            }
            let prepared = inputs(0 ..< rowCount, part: 0)
            var stepFn: ([MLXArray]) -> [MLXArray] = step
            if compiled {
                switch compiledSteps.get(prepared.key) {
                case .some(let cached):
                    stepFn = cached
                case .none:
                    let fn = compile(inputs: [network, optimizer], outputs: [network, optimizer], step)
                    compiledSteps.put(prepared.key, fn)
                    stepFn = fn
                }
            }
            let lossValues = stepFn(prepared.arrays + [lr])
            eval(network, optimizer, lossValues)
            lastGradientNorm = lossValues[lossValues.count - 1].item(Float.self)
            lastLossParts = lossValues[1 ..< (lossValues.count - 1)].map { $0.item(Float.self) }
            return lossValues[0].item(Float.self)
        }

        // Gradient accumulation: each part's loss is weighted by its share of the labels, so the summed gradient
        // equals the whole batch's. Gradients travel as arrays sorted by parameter path.
        let keys = network.trainableParameters().flattened().map { $0.0 }.sorted()
        func gradStep(arrays: [MLXArray]) -> [MLXArray] {
            let (values, grads) = lg(self.network, Array(arrays[0..<inputCount]))
            let weight = arrays[inputCount]
            let sortedGrads = grads.flattened().sorted { $0.0 < $1.0 }.map { $0.1 * weight }
            return values.map { $0 * weight } + sortedGrads
        }
        func applyStep(arrays: [MLXArray]) -> [MLXArray] {
            let grads = ModuleParameters.unflattened(Array(zip(keys, arrays[0..<keys.count])))
            let (clipped, norm) = clipGradNorm(gradients: grads, maxNorm: 5.0)
            let outer = self.optimizer.learningRate
            self.optimizer.learningRate = arrays[keys.count]
            self.optimizer.update(model: self.network, gradients: clipped)
            self.optimizer.learningRate = outer
            return [norm]
        }
        var labelTotal = 0
        for targets in validTargets {
            labelTotal += max(1, targets.count)
        }
        let partRows = (rowCount + partCount - 1) / partCount
        var sums: [MLXArray] = []
        var part = 0
        while part * partRows < rowCount {
            let rows = (part * partRows) ..< min(rowCount, (part + 1) * partRows)
            var labels = 0
            for targets in validTargets[rows] {
                labels += max(1, targets.count)
            }
            let prepared = inputs(rows, part: part)
            var gradFn: ([MLXArray]) -> [MLXArray] = gradStep
            if compiled {
                switch compiledGradSteps.get(prepared.key) {
                case .some(let cached):
                    gradFn = cached
                case .none:
                    let fn = compile(inputs: [network], outputs: [], gradStep)
                    compiledGradSteps.put(prepared.key, fn)
                    gradFn = fn
                }
            }
            let out = gradFn(prepared.arrays + [MLXArray(Float(labels) / Float(labelTotal))])
            if sums.isEmpty {
                sums = out
            }
            if sums.count == out.count && part != 0 {
                sums = zip(sums, out).map { $0 + $1 }
            }
            eval(sums)
            part += 1
        }
        let valueCount = sums.count - keys.count
        var applyFn: ([MLXArray]) -> [MLXArray] = applyStep
        if compiled {
            switch compiledApply {
            case .some(let cached):
                applyFn = cached
            case .none:
                let fn = compile(inputs: [network, optimizer], outputs: [network, optimizer], applyStep)
                compiledApply = fn
                applyFn = fn
            }
        }
        let norm = applyFn(Array(sums[valueCount...]) + [lr])
        eval(network, optimizer, norm)
        lastGradientNorm = norm[0].item(Float.self)
        lastLossParts = sums[1 ..< valueCount].map { $0.item(Float.self) }
        return sums[0].item(Float.self)
    }

    /// Runs one HuBERT-style step: spans of input frames are zeroed and the network predicts the cluster class of
    /// each hidden frame. Classes come from the unmasked features, or from layer `teacherLayers` of `teacher`
    /// for the second iteration. Returns the cross-entropy over masked frames.
    public func trainBatchMaskedCluster(
        featuresBatch: [[[Float]]],
        codebook: [MLXArray],
        maskStartProbability: Double,
        maskSpan: Int,
        teacher: MLXHawkNetwork? = nil,
        teacherLayers: Int = 0
    ) -> Float {
        let valid = featuresBatch.filter { $0.isEmpty != true }
        if valid.isEmpty {
            return 0.0
        }
        let (features, maxT) = padded(valid)
        var frameCounts: [Int32] = []
        var span = [Float](repeating: 0.0, count: valid.count * maxT)
        var b = 0
        while b < valid.count {
            let frames = valid[b].count
            frameCounts.append(Int32(frames))
            var t = 0
            while t < frames {
                if Double.random(in: 0.0..<1.0) < maskStartProbability {
                    var k = 0
                    while k < maskSpan && (t + k) < frames {
                        span[b * maxT + t + k] = 1.0
                        k += 1
                    }
                }
                t += 1
            }
            b += 1
        }
        let counts = MLXArray(frameCounts)
        let spanMask = MLXArray(span, [valid.count, maxT])
        var source = features
        if let teacher = teacher {
            source = teacher.hidden(features, frameCounts: counts, layerCount: teacherLayers)
        }
        let targets = ClusterCodebook.assign(features: source, codebook: codebook)
        eval(targets)

        let lossFn = { (model: MLXHawkNetwork, arrays: [MLXArray]) -> [MLXArray] in
            let mask = arrays[1]
            let logits = model(arrays[0] * (1.0 - mask).expandedDimensions(axis: -1), frameCounts: arrays[3])
            let picked = takeAlong(logSoftmax(logits, axis: -1), arrays[2].expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
            return [-sum(picked * mask) / maximum(sum(mask), MLXArray(Float(1.0)))]
        }
        let lg = valueAndGrad(model: network, lossFn)
        func step(arrays: [MLXArray]) -> [MLXArray] {
            let (lossValues, grads) = lg(self.network, Array(arrays[0..<4]))
            let (clipped, norm) = clipGradNorm(gradients: grads, maxNorm: 5.0)
            let outer = self.optimizer.learningRate
            self.optimizer.learningRate = arrays[4]
            self.optimizer.update(model: self.network, gradients: clipped)
            self.optimizer.learningRate = outer
            return lossValues + [norm]
        }
        var stepFn: ([MLXArray]) -> [MLXArray] = step
        switch compiledClusterSteps[maxT] {
        case .some(let cached):
            stepFn = cached
        case .none:
            let fn = compile(inputs: [network, optimizer], outputs: [network, optimizer], step)
            compiledClusterSteps[maxT] = fn
            stepFn = fn
        }
        let lossValues = stepFn([features, spanMask, targets, counts, optimizer.learningRate])
        eval(network, optimizer, lossValues)
        lastGradientNorm = lossValues[1].item(Float.self)
        return lossValues[0].item(Float.self)
    }

    /// Stacks sequences into [B, T, inputDim], zero-padding T up to a multiple of 32 to limit distinct compiled shapes.
    /// Random masks of the CR-CTC views: time masks [rows, maxT] and frequency masks [rows, tapDim] (1 keeps, 0 masks),
    /// seeded by the step count so a run is reproducible.
    /// RNN-T inputs: predictor contexts [B, U + 1, context] (the labels before each lattice row, blank-padded on the
    /// left), next labels [B, U + 1] (y_{u+1}, blank past the end) and label counts [B]. U + 1 is padded up to a
    /// multiple of `transducerLabelStep`.
    private func transducerInputs(targets: [[Int]], blankId: Int) -> [MLXArray] {
        let context = network.transducer[0].context
        var longest = 0
        for labels in targets {
            longest = max(longest, labels.count)
        }
        let step = Self.transducerLabelStep
        let positions = ((longest + 1 + step - 1) / step) * step
        var contexts = [Int32](repeating: Int32(blankId), count: targets.count * positions * context)
        var next = [Int32](repeating: Int32(blankId), count: targets.count * positions)
        var b = 0
        while b < targets.count {
            let labels = targets[b]
            var u = 0
            while u <= labels.count {
                var c = 0
                while c < context {
                    let k = u - context + c
                    if 0 <= k {
                        contexts[((b * positions + u) * context) + c] = Int32(labels[k])
                    }
                    c += 1
                }
                if u < labels.count {
                    next[b * positions + u] = Int32(labels[u])
                }
                u += 1
            }
            b += 1
        }
        return [
            MLXArray(contexts, [targets.count, positions, context]),
            MLXArray(next, [targets.count, positions]),
            MLXArray(targets.map { Int32($0.count) }),
        ]
    }

    private func viewMasks(frameCounts: [Int], maxT: Int, part: Int) -> [MLXArray] {
        var rng = SplitMix64(seed: UInt64(adamSteps) &* 0x9E3779B97F4A7C15 &+ UInt64(17 + part))
        let rows = frameCounts.count
        let tap = StreamingFeatureFrontEnd.tapDim
        let mel = tap / 2
        var time = [Float](repeating: 1.0, count: rows * maxT)
        var freq = [Float](repeating: 1.0, count: rows * tap)
        var r = 0
        while r < rows {
            var k = 0
            while k < Self.freqMasks {
                let width = Int.random(in: 0...Self.freqMaskWidth, using: &rng)
                let start = Int.random(in: 0...(mel - width), using: &rng)
                var c = start
                while c < start + width {
                    freq[r * tap + c] = 0.0
                    freq[r * tap + mel + c] = 0.0
                    c += 1
                }
                k += 1
            }
            let frames = frameCounts[r]
            let masks = max(1, frames / Self.framesPerTimeMask)
            k = 0
            while k < masks {
                let width = Int.random(in: 0...Self.timeMaskWidth, using: &rng)
                let start = Int.random(in: 0...max(0, frames - width), using: &rng)
                var t = start
                while t < min(frames, start + width) {
                    time[r * maxT + t] = 0.0
                    t += 1
                }
                k += 1
            }
            r += 1
        }
        return [MLXArray(time, [rows, maxT]), MLXArray(freq, [rows, tap])]
    }

    private func padded(_ batch: [[[Float]]]) -> (MLXArray, Int) {
        var maxT = 0
        for f in batch {
            maxT = max(maxT, f.count)
        }
        maxT = ((maxT + 31) / 32) * 32
        let inDim = network.inputDim
        var flat = [Float](repeating: 0.0, count: batch.count * maxT * inDim)
        var b = 0
        while b < batch.count {
            var t = 0
            while t < batch[b].count {
                let offset = (b * maxT + t) * inDim
                let row = batch[b][t]
                var d = 0
                while d < inDim {
                    flat[offset + d] = row[d]
                    d += 1
                }
                t += 1
            }
            b += 1
        }
        return (MLXArray(flat, [batch.count, maxT, inDim]), maxT)
    }
}

/// Compiled steps keyed by input shapes, keeping the `limit` most recently used.
struct CompiledStepCache {
    let limit: Int
    /// Footprint apart from MLX's arrays and cache at the first entry, plus `MLXHawkTrainer.compiledStepBudget`.
    private var footprintCeiling = 0
    private var entries: [[Int]: ([MLXArray]) -> [MLXArray]] = [:]
    private var lastUse: [[Int]: Int] = [:]
    private var clock = 0
    private(set) var misses = 0

    init(limit: Int) {
        self.limit = limit
    }

    mutating func get(_ key: [Int]) -> (([MLXArray]) -> [MLXArray])? {
        guard let fn = entries[key] else {
            return nil
        }
        clock += 1
        lastUse[key] = clock
        return fn
    }

    mutating func put(_ key: [Int], _ fn: @escaping ([MLXArray]) -> [MLXArray]) {
        misses += 1
        clock += 1
        entries[key] = fn
        lastUse[key] = clock
        let footprint = processFootprint() - Memory.activeMemory - Memory.cacheMemory
        if footprintCeiling == 0 {
            footprintCeiling = footprint + MLXHawkTrainer.compiledStepBudget
        }
        if limit < entries.count || footprintCeiling < footprint, let oldest = lastUse.min(by: { $0.value < $1.value })?.key {
            entries[oldest] = nil
            lastUse[oldest] = nil
        }
    }

    mutating func removeAll() {
        entries.removeAll()
        lastUse.removeAll()
    }
}

/// This process's physical footprint in bytes, MLX's GPU buffers included (unlike the resident size).
public func processFootprint() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    if result != KERN_SUCCESS {
        return 0
    }
    return Int(info.phys_footprint)
}
