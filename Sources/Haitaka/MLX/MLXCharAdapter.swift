import Foundation
import MLX
import MLXNN

/// Shape of `MLXCharAdapter`.
public struct CharAdapterShape: Codable, Sendable {
    /// Width of the acoustic frames read (the acoustic model's width).
    public var inputDim = 576
    public var modelDim = 384
    public var mlpDim = 1152
    public var heads = 6
    public var layers = 2
    /// Frames before and after each frame that its attention reads (64 = 2.56 s at 40 ms).
    public var pastFrames = 64
    public var futureFrames = 64
    /// Output characters, `KanaTextVocabulary.output` (index 0, the padding, is the CTC blank).
    public var outputDim = 0

    public init() {}
}

/// One adapter layer: RMSNorm → local self-attention over a window around each frame (rotary positions) → residual,
/// then RMSNorm → gated MLP → residual.
public final class MLXCharAdapterLayer: Module, @unchecked Sendable {
    public var norm1: MLXArray
    public var wQ: MLXArray
    public var wK: MLXArray
    public var wV: MLXArray
    public var wO: MLXArray
    public var norm2: MLXArray
    public var wMLPGate: MLXArray
    public var wMLPUp: MLXArray
    public var wMLPDown: MLXArray

    let heads: Int

    init(dim: Int, mlpDim: Int, heads: Int, residualScale: Float) {
        self.heads = heads
        func uniform(_ fanIn: Int, _ shape: [Int], scale: Float = 1.0) -> MLXArray {
            let bound = scale * sqrt(3.0 / Float(fanIn))
            return MLXRandom.uniform(low: -bound, high: bound, shape)
        }
        norm1 = MLXArray.ones([dim])
        wQ = uniform(dim, [dim, dim])
        wK = uniform(dim, [dim, dim])
        wV = uniform(dim, [dim, dim])
        wO = uniform(dim, [dim, dim], scale: residualScale)
        norm2 = MLXArray.ones([dim])
        wMLPGate = uniform(dim, [dim, mlpDim])
        wMLPUp = uniform(dim, [dim, mlpDim])
        wMLPDown = uniform(mlpDim, [mlpDim, dim], scale: residualScale)
        super.init()
    }

    /// x: [B, T, dim]; mask: additive [B, 1, T, T]; cos/sin: [T, 1, headDim / 2].
    func callAsFunction(_ x: MLXArray, mask: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let t = x.dim(1)
        let d = x.dim(2)
        let hd = d / heads
        let n = hawkRMSNorm(x, norm1)
        let q = hawkRotary(matmul(n, wQ).reshaped([b, t, heads, hd]), cos: c, sin: s).transposed(0, 2, 1, 3)
        let k = hawkRotary(matmul(n, wK).reshaped([b, t, heads, hd]), cos: c, sin: s).transposed(0, 2, 1, 3)
        let v = matmul(n, wV).reshaped([b, t, heads, hd]).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1.0 / sqrt(Float(hd)), mask: mask)
        var h = x + matmul(attended.transposed(0, 2, 1, 3).reshaped([b, t, d]), wO)
        let m = hawkRMSNorm(h, norm2)
        h = h + matmul(gelu(matmul(m, wMLPGate)) * matmul(m, wMLPUp), wMLPDown)
        return h
    }
}

/// Reads the acoustic model's frames and writes characters by CTC: a projection to `modelDim`, `layers` local
/// self-attention layers that see `pastFrames` before and `futureFrames` after each frame (bidirectional within the
/// segment), and a character readout. The acoustic model stays outside this module (frozen).
public final class MLXCharAdapter: Module, @unchecked Sendable {
    public let shape: CharAdapterShape
    public var wIn: MLXArray
    public var bIn: MLXArray
    public var layers: [MLXCharAdapterLayer]
    public var finalNorm: MLXArray
    public var wOut: MLXArray
    public var bOut: MLXArray

    public init(shape: CharAdapterShape) {
        self.shape = shape
        let inBound = sqrt(3.0 / Float(shape.inputDim))
        wIn = MLXRandom.uniform(low: -inBound, high: inBound, [shape.inputDim, shape.modelDim])
        bIn = MLXArray.zeros([shape.modelDim])
        let residualScale = 1.0 / sqrt(Float(2 * shape.layers))
        layers = (0..<shape.layers).map { _ in
            MLXCharAdapterLayer(dim: shape.modelDim, mlpDim: shape.mlpDim, heads: shape.heads, residualScale: residualScale)
        }
        finalNorm = MLXArray.ones([shape.modelDim])
        let outBound = sqrt(3.0 / Float(shape.modelDim))
        wOut = MLXRandom.uniform(low: -outBound, high: outBound, [shape.modelDim, shape.outputDim])
        bOut = MLXArray.zeros([shape.outputDim])
        super.init()
    }

    /// Additive attention mask [B, 1, T, T]: each frame reads frames within its window and before its row's count.
    public static func windowMask(frames: Int, counts: [Int], past: Int, future: Int) -> MLXArray {
        var values = [Float](repeating: -1e9, count: counts.count * frames * frames)
        var b = 0
        while b < counts.count {
            var i = 0
            while i < frames {
                var j = max(0, i - past)
                while j <= min(frames - 1, i + future) {
                    if j < counts[b] {
                        values[(b * frames + i) * frames + j] = 0.0
                    }
                    j += 1
                }
                if counts[b] <= i {
                    values[(b * frames + i) * frames + max(0, counts[b] - 1)] = 0.0
                }
                i += 1
            }
            b += 1
        }
        return MLXArray(values, [counts.count, 1, frames, frames])
    }

    /// frames: [B, T, inputDim]; mask from `windowMask` → character logits [B, T, outputDim].
    public func callAsFunction(_ frames: MLXArray, mask: MLXArray) -> MLXArray {
        return logits(hidden(frames, mask: mask))
    }

    /// Character logits from `hidden`.
    public func logits(_ hidden: MLXArray) -> MLXArray {
        return matmul(hidden, wOut) + bOut
    }

    /// The normalized last-layer output [B, T, modelDim] the readout reads.
    public func hidden(_ frames: MLXArray, mask: MLXArray) -> MLXArray {
        let t = frames.dim(1)
        let hd = shape.modelDim / shape.heads
        let half = hd / 2
        var angles = [Float](repeating: 0.0, count: t * half)
        var p = 0
        while p < t {
            var i = 0
            while i < half {
                angles[p * half + i] = HawkAttentionLayerWeights.rotaryAngle(position: p, pair: i, headDim: hd)
                i += 1
            }
            p += 1
        }
        let theta = MLXArray(angles, [t, 1, half])
        let c = cos(theta)
        let s = sin(theta)
        var h = matmul(frames, wIn) + bIn
        for layer in layers {
            h = layer(h, mask: mask, cos: c, sin: s)
        }
        return hawkRMSNorm(h, finalNorm)
    }
}
