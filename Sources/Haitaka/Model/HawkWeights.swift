import Foundation

/// Default model shape (173M parameters with the attention blocks), shared by training and pretraining.
/// Four times the width the memory budgets are calibrated at (`defaultModelDim`).
public enum HawkShape {
    public static let numLayers = 8
    public static let modelDim = 1152
    /// Width the memory budgets are calibrated at (batch sizes and the MLX buffer cache scale down from it).
    public static let defaultModelDim = 288
    public static let rnnDim = 1536
    public static let mlpDim = 3456
    /// Number of diagonal blocks in the RG-LRU gates.
    public static let heads = 8
    public static let convWidth = 4
    /// Future frames per layer. Total delay is numLayers × convRight frames of 40 ms.
    public static let convRight = 2
    /// Griffin-style local attention blocks, each run after the recurrent layer with this index.
    public static let attentionAfter = [3, 7]
    /// Query heads of the local attention.
    public static let attentionHeads = 8
    /// Key/value heads of the local attention; each serves attentionHeads / attentionKVHeads query heads
    /// (1: multi-query, a divisor of attentionHeads: grouped-query).
    public static let attentionKVHeads = 4
    /// Frames each query may look back over (2.56 s at 40 ms), the current frame included. Strictly causal.
    public static let attentionWindow = 64
    /// Per-block windows in the order of `attentionAfter`; a block without an entry uses `attentionWindow`. The upper
    /// block sees 5.12 s.
    public static let attentionWindows: [Int] = [64, 128]
    /// Previous labels seen by the stateless RNN-T predictor (blank stands in before the first label).
    public static let transducerContext = 3
    /// Width of the predictor embedding and of the joiner's hidden layer.
    public static let transducerDim = 256
    /// `HAITAKA_UNET=1`: the middle half of the layers runs at 80 ms (see `HawkUNetWeights`), with these future frames per
    /// layer (in frames of each layer's rate), so the lookahead stays within that of the plain stack.
    public static let unet = ProcessInfo.processInfo.environment["HAITAKA_UNET"] == "1"
    public static let unetConvRights = [2, 1, 1, 1, 1, 0, 2, 1]
}

/// Two-rate encoder (Zipformer-style): after layer `downAfter` pairs of 40 ms frames are merged into one 80 ms frame
/// (concatenated, then `wDown`), the layers up to `upAfter` run at 80 ms, and after layer `upAfter` each 80 ms frame is
/// expanded back into two 40 ms frames (`wUp`) and added to the stream that entered the 80 ms part, scaled per channel.
public struct HawkUNetWeights: Sendable, Equatable {
    public let downAfter: Int
    public let upAfter: Int
    public let wDown: [Float]      // [2 × modelDim, modelDim]
    public let bDown: [Float]      // [modelDim]
    public let wUp: [Float]        // [modelDim, 2 × modelDim]
    public let bUp: [Float]        // [2 × modelDim]
    public let skipScale: [Float]  // [modelDim]

    public init(downAfter: Int, upAfter: Int, wDown: [Float], bDown: [Float], wUp: [Float], bUp: [Float], skipScale: [Float]) {
        self.downAfter = downAfter
        self.upAfter = upAfter
        self.wDown = wDown
        self.bDown = bDown
        self.wUp = wUp
        self.bUp = bUp
        self.skipScale = skipScale
    }

    public var parameterCount: Int {
        return wDown.count + bDown.count + wUp.count + bUp.count + skipScale.count
    }

    /// Whether layer `l` runs at 80 ms.
    public func isCoarse(_ l: Int) -> Bool {
        return downAfter < l && l <= upAfter
    }
}

/// Stateless RNN-T head (Ghodsi et al. 2020): the predictor embeds the previous `context` labels and mixes them with
/// a depthwise convolution and ReLU; the joiner adds the projected encoder and predictor vectors, applies tanh and
/// reads out the vocabulary (blank included). The encoder vector is the normalized last-layer output the CTC readout sees.
public struct HawkTransducerWeights: Sendable, Equatable {
    public let context: Int
    public let embedding: [Float]   // [outputDim, dim]
    public let predConv: [Float]    // [context, dim]; the last row weights the most recent label
    public let wEnc: [Float]        // [modelDim, dim]
    public let bEnc: [Float]        // [dim]
    public let wPred: [Float]       // [dim, dim]
    public let wJoint: [Float]      // [dim, outputDim]
    public let bJoint: [Float]      // [outputDim]

    public init(context: Int, embedding: [Float], predConv: [Float], wEnc: [Float], bEnc: [Float], wPred: [Float],
                wJoint: [Float], bJoint: [Float]) {
        self.context = context
        self.embedding = embedding
        self.predConv = predConv
        self.wEnc = wEnc
        self.bEnc = bEnc
        self.wPred = wPred
        self.wJoint = wJoint
        self.bJoint = bJoint
    }

    public var dim: Int {
        return bEnc.count
    }

    public var parameterCount: Int {
        return embedding.count + predConv.count + wEnc.count + bEnc.count + wPred.count + wJoint.count + bJoint.count
    }
}

/// Weights of the Hawk acoustic model (the recurrent-only variant of Griffin, De et al. 2024).
/// Each layer is RMSNorm → recurrent block → residual, then RMSNorm → gated MLP → residual.
/// The recurrent block multiplies a GeLU branch with a linear → causal conv → RG-LRU branch, then projects back.
/// All matrices are row-major [input, output] (applied as x · W).
public struct HawkWeights: Sendable, Equatable {
    public let inputDim: Int
    public let modelDim: Int
    /// Width of the recurrent block.
    public let rnnDim: Int
    /// Hidden width of the MLP.
    public let mlpDim: Int
    /// Number of diagonal blocks in the RG-LRU gate projections.
    public let heads: Int
    public let convWidth: Int
    /// Future frames seen by the convolution (lookahead). Adds this much latency per layer.
    public let convRight: Int
    public let outputDim: Int
    /// Query heads of the local attention blocks (0 when there are none).
    public let attentionHeads: Int
    /// Causal window of the local attention blocks in frames.
    public let attentionWindow: Int

    public let wIn: [Float]          // [inputDim, modelDim]
    /// Input bias. Keeps the residual stream nonzero on all-zero (silent) feature frames; otherwise each
    /// RMSNorm backward pass amplifies gradients by up to 1/√eps and deep stacks overflow.
    public let bIn: [Float]          // [modelDim]
    public let layers: [HawkLayerWeights]
    /// Local attention blocks, in order of `after`.
    public let attention: [HawkAttentionLayerWeights]
    public let finalNorm: [Float]    // [modelDim]
    public let wOut: [Float]         // [modelDim, outputDim]
    public let bOut: [Float]         // [outputDim]
    public let vocabularyCharacters: String?
    /// RNN-T head of the training-only auxiliary loss, saved so training can continue; inference ignores it.
    public let transducer: HawkTransducerWeights?
    /// Convolution stem before `wIn` (see `MLXConvStem`); nil: the stacked features go straight into `wIn`.
    public let stem: HawkStemWeights?
    /// Future frames of each layer's convolution; nil: `convRight` for every layer.
    public let layerConvRights: [Int]?
    /// Two-rate encoder; nil: every layer runs at 40 ms.
    public let unet: HawkUNetWeights?
    /// Features the model was trained on.
    public let frontEnd: FeatureFrontEndKind

    /// RG-LRU decay exponent c: a_t = σ(Λ)^(c·r_t).
    public static let decayExponent: Float = 8.0
    /// Epsilon inside RMSNorm, shared by the MLX trainer and the CPU network.
    public static let rmsNormEpsilon: Float = 1e-5
    /// Initial time constants (frames) spread log-uniformly across channels at r = 0.5.
    public static let initialTimeConstants: ClosedRange<Float> = 1.0...100.0

    public init(
        inputDim: Int,
        modelDim: Int,
        rnnDim: Int,
        mlpDim: Int,
        heads: Int,
        convWidth: Int,
        convRight: Int,
        outputDim: Int,
        wIn: [Float],
        bIn: [Float],
        layers: [HawkLayerWeights],
        finalNorm: [Float],
        wOut: [Float],
        bOut: [Float],
        vocabularyCharacters: String? = nil,
        attention: [HawkAttentionLayerWeights] = [],
        attentionHeads: Int = 0,
        attentionWindow: Int = 0,
        transducer: HawkTransducerWeights? = nil,
        stem: HawkStemWeights? = nil,
        layerConvRights: [Int]? = nil,
        unet: HawkUNetWeights? = nil,
        frontEnd: FeatureFrontEndKind = .standard
    ) {
        self.inputDim = inputDim
        self.layerConvRights = layerConvRights
        self.unet = unet
        self.frontEnd = frontEnd
        self.transducer = transducer
        self.stem = stem
        self.attention = attention
        self.attentionHeads = attentionHeads
        self.attentionWindow = attentionWindow
        self.modelDim = modelDim
        self.rnnDim = rnnDim
        self.mlpDim = mlpDim
        self.heads = heads
        self.convWidth = convWidth
        self.convRight = convRight
        self.outputDim = outputDim
        self.wIn = wIn
        self.bIn = bIn
        self.layers = layers
        self.finalNorm = finalNorm
        self.wOut = wOut
        self.bOut = bOut
        self.vocabularyCharacters = vocabularyCharacters
    }

    public var numLayers: Int {
        return layers.count
    }

    /// Attention head width (modelDim / attentionHeads); 0 without attention.
    public var attentionHeadDim: Int {
        if attentionHeads <= 0 {
            return 0
        }
        return modelDim / attentionHeads
    }

    /// Key/value heads of the local attention, read from the key projection's width; 0 without attention.
    public var attentionKVHeads: Int {
        if attention.isEmpty || attentionHeadDim <= 0 {
            return 0
        }
        return attention[0].wK.count / (modelDim * attentionHeadDim)
    }

    /// Convolution taps: `convWidth - 1` past, the current frame, and `convRight` future.
    public var convTaps: Int {
        return convWidth + convRight
    }

    /// Future frames of layer `l`'s convolution.
    public func convRight(layer l: Int) -> Int {
        if let rights = layerConvRights {
            return rights[l]
        }
        return convRight
    }

    /// Convolution taps of layer `l`.
    public func convTaps(layer l: Int) -> Int {
        return convWidth + convRight(layer: l)
    }

    /// Input-to-output latency in 40 ms frames (an 80 ms layer's future frame counts twice, and pairing waits one frame).
    public var lookaheadFrames: Int {
        var total = 0
        var l = 0
        while l < numLayers {
            var step = 1
            if let u = unet, u.isCoarse(l) {
                step = 2
            }
            total += convRight(layer: l) * step
            l += 1
        }
        if unet != nil {
            total += 1
        }
        return total
    }

    public var headDim: Int {
        return rnnDim / heads
    }

    public var parameterCount: Int {
        var n = wIn.count + bIn.count + finalNorm.count + wOut.count + bOut.count
        for layer in layers {
            n += layer.parameterCount
        }
        for block in attention {
            n += block.parameterCount
        }
        if let head = transducer {
            n += head.parameterCount
        }
        if let u = unet {
            n += u.parameterCount
        }
        if let st = stem {
            n += st.w1.count + st.b1.count + st.w2.count + st.b2.count
        }
        return n
    }

    /// Embedded vocabulary, or nil if none was saved.
    public var vocabulary: TextVocabulary? {
        guard let chars = vocabularyCharacters, chars.isEmpty != true else {
            return nil
        }
        return TextVocabulary(serializedCharacters: chars)
    }

    /// Initial Λ such that σ(Λ)^(c/2) = exp(-1/τ) for τ spread over `initialTimeConstants`.
    public static func initialLambda(rnnDim: Int) -> [Float] {
        let lo = logf(initialTimeConstants.lowerBound)
        let hi = logf(initialTimeConstants.upperBound)
        var values = [Float](repeating: 0.0, count: rnnDim)
        var n = 0
        while n < rnnDim {
            var frac: Float = 0.0
            if 1 < rnnDim {
                frac = Float(n) / Float(rnnDim - 1)
            }
            let tau = expf(lo + (hi - lo) * frac)
            let a = expf(-1.0 / (tau * decayExponent * 0.5))
            values[n] = logf(a / (1.0 - a))
            n += 1
        }
        return values
    }

    /// Saves as safetensors: tensors named after the fields (`layers.<i>.<field>`, `attention.<j>.<field>`) with the
    /// shapes in the field comments, and the sizes, `attention.<j>.after` and the vocabulary in the metadata.
    public func save(to url: URL) throws {
        typealias T = SafeTensors.Tensor
        var tensors: [(name: String, tensor: T)] = [
            ("wIn", T(shape: [inputDim, modelDim], values: wIn)),
            ("bIn", T(shape: [modelDim], values: bIn)),
        ]
        var metadata = [
            "inputDim": "\(inputDim)", "modelDim": "\(modelDim)", "rnnDim": "\(rnnDim)", "mlpDim": "\(mlpDim)",
            "heads": "\(heads)", "convWidth": "\(convWidth)", "convRight": "\(convRight)", "outputDim": "\(outputDim)",
            "attentionHeads": "\(attentionHeads)", "attentionWindow": "\(attentionWindow)",
            "numLayers": "\(layers.count)", "attentionBlocks": "\(attention.count)",
        ]
        if let chars = vocabularyCharacters {
            metadata["vocabularyCharacters"] = chars
        }
        if frontEnd != .standard {
            metadata["frontEnd"] = frontEnd.rawValue
        }
        if let rights = layerConvRights {
            metadata["layerConvRights"] = rights.map { "\($0)" }.joined(separator: ",")
        }
        for (i, layer) in layers.enumerated() {
            let p = "layers.\(i)."
            tensors += [
                (p + "norm1", T(shape: [modelDim], values: layer.norm1)),
                (p + "wGate", T(shape: [modelDim, rnnDim], values: layer.wGate)),
                (p + "wX", T(shape: [modelDim, rnnDim], values: layer.wX)),
                (p + "convW", T(shape: [convTaps(layer: i), rnnDim], values: layer.convW)),
                (p + "convB", T(shape: [rnnDim], values: layer.convB)),
                (p + "wA", T(shape: [heads, headDim, headDim], values: layer.wA)),
                (p + "bA", T(shape: [rnnDim], values: layer.bA)),
                (p + "wI", T(shape: [heads, headDim, headDim], values: layer.wI)),
                (p + "bI", T(shape: [rnnDim], values: layer.bI)),
                (p + "lambda", T(shape: [rnnDim], values: layer.lambda)),
                (p + "wO", T(shape: [rnnDim, modelDim], values: layer.wO)),
                (p + "norm2", T(shape: [modelDim], values: layer.norm2)),
                (p + "wMLPGate", T(shape: [modelDim, mlpDim], values: layer.wMLPGate)),
                (p + "wMLPUp", T(shape: [modelDim, mlpDim], values: layer.wMLPUp)),
                (p + "wMLPDown", T(shape: [mlpDim, modelDim], values: layer.wMLPDown)),
            ]
        }
        for (j, block) in attention.enumerated() {
            let p = "attention.\(j)."
            metadata[p + "after"] = "\(block.after)"
            if 0 < block.window {
                metadata[p + "window"] = "\(block.window)"
            }
            tensors += [
                (p + "norm1", T(shape: [modelDim], values: block.norm1)),
                (p + "wQ", T(shape: [modelDim, attentionHeads * attentionHeadDim], values: block.wQ)),
                (p + "wK", T(shape: [modelDim, attentionKVHeads * attentionHeadDim], values: block.wK)),
                (p + "wV", T(shape: [modelDim, attentionKVHeads * attentionHeadDim], values: block.wV)),
                (p + "wO", T(shape: [attentionHeads * attentionHeadDim, modelDim], values: block.wO)),
                (p + "norm2", T(shape: [modelDim], values: block.norm2)),
                (p + "wMLPGate", T(shape: [modelDim, mlpDim], values: block.wMLPGate)),
                (p + "wMLPUp", T(shape: [modelDim, mlpDim], values: block.wMLPUp)),
                (p + "wMLPDown", T(shape: [mlpDim, modelDim], values: block.wMLPDown)),
            ]
        }
        tensors += [
            ("finalNorm", T(shape: [modelDim], values: finalNorm)),
            ("wOut", T(shape: [modelDim, outputDim], values: wOut)),
            ("bOut", T(shape: [outputDim], values: bOut)),
        ]
        if let head = transducer {
            let k = head.dim
            metadata["transducer.context"] = "\(head.context)"
            tensors += [
                ("transducer.embedding", T(shape: [outputDim, k], values: head.embedding)),
                ("transducer.predConv", T(shape: [head.context, k], values: head.predConv)),
                ("transducer.wEnc", T(shape: [modelDim, k], values: head.wEnc)),
                ("transducer.bEnc", T(shape: [k], values: head.bEnc)),
                ("transducer.wPred", T(shape: [k, k], values: head.wPred)),
                ("transducer.wJoint", T(shape: [k, outputDim], values: head.wJoint)),
                ("transducer.bJoint", T(shape: [outputDim], values: head.bJoint)),
            ]
        }
        if let u = unet {
            metadata["unet.downAfter"] = "\(u.downAfter)"
            metadata["unet.upAfter"] = "\(u.upAfter)"
            tensors += [
                ("unet.wDown", T(shape: [2 * modelDim, modelDim], values: u.wDown)),
                ("unet.bDown", T(shape: [modelDim], values: u.bDown)),
                ("unet.wUp", T(shape: [modelDim, 2 * modelDim], values: u.wUp)),
                ("unet.bUp", T(shape: [2 * modelDim], values: u.bUp)),
                ("unet.skipScale", T(shape: [modelDim], values: u.skipScale)),
            ]
        }
        if let stem {
            metadata["stem.channels"] = "\(stem.channels)"
            tensors += [
                ("stem.w1", T(shape: [stem.channels, 3, 3, HawkStemWeights.inputChannels], values: stem.w1)),
                ("stem.b1", T(shape: [stem.channels], values: stem.b1)),
                ("stem.w2", T(shape: [stem.channels, 3, 3, stem.channels], values: stem.w2)),
                ("stem.b2", T(shape: [stem.channels], values: stem.b2)),
            ]
        }
        try SafeTensors.write(tensors, metadata: metadata, to: url)
    }

    public static func load(from url: URL) throws -> HawkWeights {
        let (tensors, metadata) = try SafeTensors.read(from: url)
        func size(_ key: String) throws -> Int {
            guard let text = metadata[key], let value = Int(text) else {
                throw SafeTensors.Failure.badHeader
            }
            return value
        }
        func values(_ name: String) throws -> [Float] {
            guard let tensor = tensors[name] else {
                throw SafeTensors.Failure.badShape(name)
            }
            return tensor.values
        }
        var layers: [HawkLayerWeights] = []
        var i = 0
        while i < (try size("numLayers")) {
            let p = "layers.\(i)."
            layers.append(HawkLayerWeights(
                norm1: try values(p + "norm1"), wGate: try values(p + "wGate"), wX: try values(p + "wX"),
                convW: try values(p + "convW"), convB: try values(p + "convB"), wA: try values(p + "wA"), bA: try values(p + "bA"),
                wI: try values(p + "wI"), bI: try values(p + "bI"), lambda: try values(p + "lambda"), wO: try values(p + "wO"),
                norm2: try values(p + "norm2"), wMLPGate: try values(p + "wMLPGate"), wMLPUp: try values(p + "wMLPUp"),
                wMLPDown: try values(p + "wMLPDown")))
            i += 1
        }
        var attention: [HawkAttentionLayerWeights] = []
        var j = 0
        while j < (try size("attentionBlocks")) {
            let p = "attention.\(j)."
            attention.append(HawkAttentionLayerWeights(
                after: try size(p + "after"), norm1: try values(p + "norm1"), wQ: try values(p + "wQ"), wK: try values(p + "wK"),
                wV: try values(p + "wV"), wO: try values(p + "wO"), norm2: try values(p + "norm2"),
                wMLPGate: try values(p + "wMLPGate"), wMLPUp: try values(p + "wMLPUp"), wMLPDown: try values(p + "wMLPDown"),
                window: Int(metadata[p + "window"] ?? "") ?? 0))
            j += 1
        }
        var transducer: HawkTransducerWeights? = nil
        if metadata["transducer.context"] != nil {
            let p = "transducer."
            transducer = HawkTransducerWeights(
                context: try size(p + "context"), embedding: try values(p + "embedding"), predConv: try values(p + "predConv"),
                wEnc: try values(p + "wEnc"), bEnc: try values(p + "bEnc"), wPred: try values(p + "wPred"),
                wJoint: try values(p + "wJoint"), bJoint: try values(p + "bJoint"))
        }
        var stem: HawkStemWeights? = nil
        if metadata["stem.channels"] != nil {
            stem = HawkStemWeights(channels: try size("stem.channels"), w1: try values("stem.w1"), b1: try values("stem.b1"),
                                   w2: try values("stem.w2"), b2: try values("stem.b2"))
        }
        var unet: HawkUNetWeights? = nil
        if metadata["unet.downAfter"] != nil {
            unet = HawkUNetWeights(downAfter: try size("unet.downAfter"), upAfter: try size("unet.upAfter"),
                                   wDown: try values("unet.wDown"), bDown: try values("unet.bDown"), wUp: try values("unet.wUp"),
                                   bUp: try values("unet.bUp"), skipScale: try values("unet.skipScale"))
        }
        var rights: [Int]? = nil
        if let text = metadata["layerConvRights"] {
            rights = text.split(separator: ",").compactMap { Int($0) }
        }
        var frontEnd = FeatureFrontEndKind.standard
        if let text = metadata["frontEnd"] {
            guard let kind = FeatureFrontEndKind(rawValue: text) else {
                throw SafeTensors.Failure.badHeader
            }
            frontEnd = kind
        }
        return HawkWeights(
            inputDim: try size("inputDim"), modelDim: try size("modelDim"), rnnDim: try size("rnnDim"), mlpDim: try size("mlpDim"),
            heads: try size("heads"), convWidth: try size("convWidth"), convRight: try size("convRight"),
            outputDim: try size("outputDim"), wIn: try values("wIn"), bIn: try values("bIn"), layers: layers,
            finalNorm: try values("finalNorm"), wOut: try values("wOut"), bOut: try values("bOut"),
            vocabularyCharacters: metadata["vocabularyCharacters"], attention: attention,
            attentionHeads: try size("attentionHeads"), attentionWindow: try size("attentionWindow"),
            transducer: transducer, stem: stem, layerConvRights: rights, unet: unet, frontEnd: frontEnd)
    }
}

/// Weights of the convolution stem: two 3×3 convolutions (stride 2 in time and frequency, causal in time) over the
/// 10 ms mel and delta channels, so 4 hops × 64 channels become 16 × `channels` per 40 ms frame (`MLXConvStem`).
public struct HawkStemWeights: Sendable, Equatable {
    public static let inputChannels = 2
    public let channels: Int
    public let w1: [Float]   // [channels, 3, 3, 2] (out, time, frequency, in)
    public let b1: [Float]   // [channels]
    public let w2: [Float]   // [channels, 3, 3, channels]
    public let b2: [Float]   // [channels]

    public init(channels: Int, w1: [Float], b1: [Float], w2: [Float], b2: [Float]) {
        self.channels = channels
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
    }
}

/// Weights of one Hawk layer.
public struct HawkLayerWeights: Sendable, Equatable {
    public let norm1: [Float]       // [modelDim]
    public let wGate: [Float]       // [modelDim, rnnDim] GeLU branch
    public let wX: [Float]          // [modelDim, rnnDim] recurrent branch
    public let convW: [Float]       // [convWidth + convRight, rnnDim]; row convWidth - 1 is the current frame, later rows are future
    public let convB: [Float]       // [rnnDim]
    public let wA: [Float]          // [heads, headDim, headDim] recurrence gate (block-diagonal)
    public let bA: [Float]          // [rnnDim]
    public let wI: [Float]          // [heads, headDim, headDim] input gate (block-diagonal)
    public let bI: [Float]          // [rnnDim]
    public let lambda: [Float]      // [rnnDim] logit Λ of the decay σ(Λ)
    public let wO: [Float]          // [rnnDim, modelDim]
    public let norm2: [Float]       // [modelDim]
    public let wMLPGate: [Float]    // [modelDim, mlpDim]
    public let wMLPUp: [Float]      // [modelDim, mlpDim]
    public let wMLPDown: [Float]    // [mlpDim, modelDim]

    public init(
        norm1: [Float], wGate: [Float], wX: [Float], convW: [Float], convB: [Float],
        wA: [Float], bA: [Float], wI: [Float], bI: [Float], lambda: [Float], wO: [Float],
        norm2: [Float], wMLPGate: [Float], wMLPUp: [Float], wMLPDown: [Float]
    ) {
        self.norm1 = norm1
        self.wGate = wGate
        self.wX = wX
        self.convW = convW
        self.convB = convB
        self.wA = wA
        self.bA = bA
        self.wI = wI
        self.bI = bI
        self.lambda = lambda
        self.wO = wO
        self.norm2 = norm2
        self.wMLPGate = wMLPGate
        self.wMLPUp = wMLPUp
        self.wMLPDown = wMLPDown
    }

    public var parameterCount: Int {
        return norm1.count + wGate.count + wX.count + convW.count + convB.count + wA.count + bA.count
            + wI.count + bI.count + lambda.count + wO.count + norm2.count + wMLPGate.count + wMLPUp.count + wMLPDown.count
    }
}

/// Weights of one Griffin-style local attention block (RMSNorm → multi-query or grouped-query attention over the last
/// `attentionWindow` frames with rotary positions → residual, then RMSNorm → gated MLP → residual).
public struct HawkAttentionLayerWeights: Sendable, Equatable {
    /// Index of the recurrent layer this block follows.
    public let after: Int
    public let norm1: [Float]       // [modelDim]
    public let wQ: [Float]          // [modelDim, heads × headDim]
    public let wK: [Float]          // [modelDim, kvHeads × headDim] key heads, each shared by a group of query heads
    public let wV: [Float]          // [modelDim, kvHeads × headDim] value heads
    public let wO: [Float]          // [heads × headDim, modelDim]
    public let norm2: [Float]       // [modelDim]
    public let wMLPGate: [Float]    // [modelDim, mlpDim]
    public let wMLPUp: [Float]      // [modelDim, mlpDim]
    public let wMLPDown: [Float]    // [mlpDim, modelDim]
    /// Frames this block looks back over; 0 uses the network's `attentionWindow`.
    public let window: Int

    public init(after: Int, norm1: [Float], wQ: [Float], wK: [Float], wV: [Float], wO: [Float],
                norm2: [Float], wMLPGate: [Float], wMLPUp: [Float], wMLPDown: [Float], window: Int = 0) {
        self.after = after
        self.window = window
        self.norm1 = norm1
        self.wQ = wQ
        self.wK = wK
        self.wV = wV
        self.wO = wO
        self.norm2 = norm2
        self.wMLPGate = wMLPGate
        self.wMLPUp = wMLPUp
        self.wMLPDown = wMLPDown
    }

    public var parameterCount: Int {
        return norm1.count + wQ.count + wK.count + wV.count + wO.count + norm2.count + wMLPGate.count + wMLPUp.count + wMLPDown.count
    }

    /// Rotary position angle for pair `i` of `headDim / 2` at frame `position` (base 10000).
    public static func rotaryAngle(position: Int, pair: Int, headDim: Int) -> Float {
        let exponent = -2.0 * Float(pair) / Float(headDim)
        return Float(position) * powf(10000.0, exponent)
    }
}
