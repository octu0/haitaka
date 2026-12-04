import Foundation
import MLX
import MLXNN

/// MLX version of `HawkTransducerWeights`: stateless predictor and full joiner of the RNN-T head.
public final class MLXTransducerHead: Module, @unchecked Sendable {
    public var embedding: MLXArray
    public var predConv: MLXArray
    public var wEnc: MLXArray
    public var bEnc: MLXArray
    public var wPred: MLXArray
    public var wJoint: MLXArray
    public var bJoint: MLXArray

    let context: Int

    init(modelDim: Int, outputDim: Int, dim: Int = HawkShape.transducerDim, context: Int = HawkShape.transducerContext) {
        self.context = context
        func uniform(_ fanIn: Int, _ shape: [Int]) -> MLXArray {
            let bound = sqrt(3.0 / Float(fanIn))
            return MLXRandom.uniform(low: -bound, high: bound, shape)
        }
        self.embedding = uniform(1, [outputDim, dim])
        self.predConv = uniform(context, [context, dim])
        self.wEnc = uniform(modelDim, [modelDim, dim])
        self.bEnc = MLXArray.zeros([dim])
        self.wPred = uniform(dim, [dim, dim])
        self.wJoint = uniform(dim, [dim, outputDim])
        self.bJoint = MLXArray.zeros([outputDim])
        super.init()
    }

    /// Predictor output projected into the joiner, [B, U + 1, dim]. contexts: [B, U + 1, context] label ids, the
    /// last column being the most recent label (blank before the first).
    func predicted(contexts: MLXArray) -> MLXArray {
        let embedded = embedding[contexts]
        let mixed = relu(sum(embedded * predConv, axis: -2))
        return matmul(mixed, wPred)
    }

    /// Blank and next-label log-probabilities [B, T, U + 1] of the full joiner over every (frame, prefix) pair.
    /// encoded: [B, T, modelDim]; contexts: [B, U + 1, context]; nextLabels: [B, U + 1] (y_{u+1}, any id past the end).
    func blankAndEmit(encoded: MLXArray, contexts: MLXArray, nextLabels: MLXArray) -> (blank: MLXArray, emit: MLXArray) {
        let enc = matmul(encoded, wEnc) + bEnc
        let pred = predicted(contexts: contexts)
        let out = MLXTransducerJoiner.function([enc, pred, wJoint, bJoint, nextLabels.asType(.int32)])
        return (out[0], out[1])
    }
}

/// The joiner tanh(enc_t + pred_u) · W + b reduced to blank and next-label log-probabilities, computed over chunks of
/// frames. The [B, T, U + 1, dim] hidden layer and the vocabulary logits exist one chunk at a time, in the forward pass
/// and again (recomputed) in the backward pass, so memory grows with the chunk rather than with T. Each chunk's
/// results are packed into one small array, so its large intermediates have a single consumer and are released before
/// the next chunk runs, and each chunk's input carries a zero taken from the previous chunk's result, so chunks run
/// one after another instead of concurrently (otherwise the evaluation keeps many chunks alive at once).
public enum MLXTransducerJoiner {
    public static let chunkFrames = 32

    static func chunk(_ enc: MLXArray, _ pred: MLXArray, _ w: MLXArray, _ bias: MLXArray, _ labels: MLXArray)
        -> (hidden: MLXArray, logits: MLXArray, normalizer: MLXArray, index: MLXArray) {
        let hidden = tanh(enc.expandedDimensions(axis: 2) + pred.expandedDimensions(axis: 1))
        let logits = matmul(hidden, w) + bias
        let normalizer = logSumExp(logits, axis: -1)
        let index = broadcast(labels.expandedDimensions(axis: 1), to: [labels.dim(0), enc.dim(1), labels.dim(1)])
        return (hidden, logits, normalizer, index)
    }

    static func bounds(_ frames: Int) -> [(Int, Int)] {
        var result: [(Int, Int)] = []
        var t0 = 0
        while t0 < frames {
            result.append((t0, min(frames, t0 + chunkFrames)))
            t0 += chunkFrames
        }
        return result
    }

    /// Inputs: enc [B, T, dim], pred [B, U + 1, dim], W [dim, V], b [V], next labels [B, U + 1] (int32).
    /// Outputs: blank and next-label log-probabilities, each [B, T, U + 1].
    nonisolated(unsafe) static let function = CustomFunction {
        Forward { inputs in
            var pairs: [MLXArray] = []
            var previous = MLXArray(Float(0.0))
            for (t0, t1) in bounds(inputs[0].dim(1)) {
                let c = chunk(inputs[0][0..., t0 ..< t1] + previous, inputs[1], inputs[2], inputs[3], inputs[4])
                let blank = c.logits[.ellipsis, 0] - c.normalizer
                let emit = takeAlong(c.logits, c.index.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1) - c.normalizer
                let pair = stacked([blank, emit], axis: 0)
                pairs.append(pair)
                previous = pair[0, 0, 0, 0] * 0.0
            }
            let both = concatenated(pairs, axis: 2)
            return [both[0], both[1]]
        }
        VJP { primals, cotangents in
            let enc = primals[0]
            let pred = primals[1]
            let w = primals[2]
            let bias = primals[3]
            let labels = primals[4]
            let batch = enc.dim(0)
            let positions = pred.dim(1)
            let dim = w.dim(0)
            let vocab = w.dim(1)
            let vocabIds = MLXArray(0 ..< vocab).reshaped([1, 1, 1, vocab])
            let isBlank = (vocabIds .== MLXArray(Int32(0))).asType(.float32)
            let predSize = batch * positions * dim
            var gradEnc: [MLXArray] = []
            var gradPred = MLXArray.zeros(like: pred)
            var gradW = MLXArray.zeros(like: w)
            var gradBias = MLXArray.zeros(like: bias)
            var previous = MLXArray(Float(0.0))
            for (t0, t1) in bounds(enc.dim(1)) {
                let c = chunk(enc[0..., t0 ..< t1] + previous, pred, w, bias, labels)
                let gBlank = cotangents[0][0..., t0 ..< t1].expandedDimensions(axis: -1)
                let gEmit = cotangents[1][0..., t0 ..< t1].expandedDimensions(axis: -1)
                let probs = exp(c.logits - c.normalizer.expandedDimensions(axis: -1))
                let isNext = (vocabIds .== c.index.expandedDimensions(axis: -1)).asType(.float32)
                let gLogits = gBlank * isBlank + gEmit * isNext - (gBlank + gEmit) * probs
                let gPre = matmul(gLogits, w.transposed()) * (1.0 - c.hidden * c.hidden)
                let packed = concatenated([
                    gPre.sum(axis: 2).reshaped([-1]),
                    gPre.sum(axis: 1).reshaped([-1]),
                    matmul(c.hidden.reshaped([-1, dim]).transposed(), gLogits.reshaped([-1, vocab])).reshaped([-1]),
                    gLogits.sum(axes: [0, 1, 2]),
                ])
                previous = packed[0] * 0.0
                let encSize = batch * (t1 - t0) * dim
                gradEnc.append(packed[0 ..< encSize].reshaped([batch, t1 - t0, dim]))
                gradPred = gradPred + packed[encSize ..< (encSize + predSize)].reshaped([batch, positions, dim])
                gradW = gradW + packed[(encSize + predSize) ..< (encSize + predSize + dim * vocab)].reshaped([dim, vocab])
                gradBias = gradBias + packed[(encSize + predSize + dim * vocab)...]
            }
            return [concatenated(gradEnc, axis: 1), gradPred, gradW, gradBias, MLXArray.zeros(like: labels)]
        }
    }
}
