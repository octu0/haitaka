import Foundation
import MLX
import MLXNN

/// CTC loss with the forward variables (alpha) and the analytic gradient (from the backward variables, beta) computed
/// by Metal kernels, one threadgroup per utterance walking the frames. Autodiff through the frames would unroll T steps
/// and, for each one, materialize a gradient the size of the whole [B, T, V] log-probabilities.
public enum MLXCTCLoss {
    /// Finite stand-in for -inf, so logAddExp never evaluates inf - inf.
    static let negativeInfinity: Float = -1e30

    /// Batched CTC extended label sequences: blanks interleaved with labels, length 2U + 1.
    public struct ExtendedTargets {
        public let extTargets: MLXArray     // [B, Lmax] Int32
        public let skipMask: MLXArray       // [B, Lmax] 1.0 where the s-2 → s skip is allowed
        public let validMask: MLXArray      // [B, Lmax] 1.0 at valid positions
        public let finalIndex1: MLXArray    // [B] Int32  L_b - 1
        public let finalIndex2: MLXArray    // [B] Int32  L_b - 2 (clamped to 0)
        public let hasSecondFinal: MLXArray // [B] 1.0 when 2 <= L_b
        public let inputLengths: MLXArray   // [B] Int32
        public let maxExtendedLength: Int

        public init(
            targetsBatch: [[Int]],
            frameCounts: [Int],
            blankId: Int
        ) {
            let batchSize = targetsBatch.count
            var extendedLengths = [Int](repeating: 0, count: batchSize)
            var maxLen = 1
            var b = 0
            while b < batchSize {
                let u = targetsBatch[b].count
                extendedLengths[b] = (u * 2) + 1
                if maxLen < extendedLengths[b] {
                    maxLen = extendedLengths[b]
                }
                b += 1
            }
            // Round up to a multiple of 32 to limit distinct shapes: compiled steps retrace for every
            // (frames, extended length) pair. Padding has validMask = 0 and does not affect the loss.
            maxLen = ((maxLen + 31) / 32) * 32
            self.maxExtendedLength = maxLen

            var flatExt = [Int32](repeating: Int32(blankId), count: batchSize * maxLen)
            var flatSkip = [Float](repeating: 0.0, count: batchSize * maxLen)
            var flatValid = [Float](repeating: 0.0, count: batchSize * maxLen)
            var idx1 = [Int32](repeating: 0, count: batchSize)
            var idx2 = [Int32](repeating: 0, count: batchSize)
            var hasSecond = [Float](repeating: 0.0, count: batchSize)
            var lengths = [Int32](repeating: 0, count: batchSize)

            b = 0
            while b < batchSize {
                let labels = targetsBatch[b]
                let lLen = extendedLengths[b]
                let base = b * maxLen

                // blank, l0, blank, l1, ..., blank
                var u = 0
                while u < labels.count {
                    flatExt[base + (u * 2) + 1] = Int32(labels[u])
                    u += 1
                }

                var sPos = 0
                while sPos < lLen {
                    flatValid[base + sPos] = 1.0
                    // Skip from s-2 is allowed only when s is a label that differs from the label at s-2.
                    if 2 <= sPos {
                        let cur = flatExt[base + sPos]
                        let prev2 = flatExt[base + sPos - 2]
                        if cur != Int32(blankId) && cur != prev2 {
                            flatSkip[base + sPos] = 1.0
                        }
                    }
                    sPos += 1
                }

                idx1[b] = Int32(lLen - 1)
                if 2 <= lLen {
                    idx2[b] = Int32(lLen - 2)
                    hasSecond[b] = 1.0
                }
                lengths[b] = Int32(frameCounts[b])
                b += 1
            }

            self.extTargets = MLXArray(flatExt, [batchSize, maxLen])
            self.skipMask = MLXArray(flatSkip, [batchSize, maxLen])
            self.validMask = MLXArray(flatValid, [batchSize, maxLen])
            self.finalIndex1 = MLXArray(idx1, [batchSize])
            self.finalIndex2 = MLXArray(idx2, [batchSize])
            self.hasSecondFinal = MLXArray(hasSecond, [batchSize])
            self.inputLengths = MLXArray(lengths, [batchSize])
        }

        public init(
            extTargets: MLXArray,
            skipMask: MLXArray,
            validMask: MLXArray,
            finalIndex1: MLXArray,
            finalIndex2: MLXArray,
            hasSecondFinal: MLXArray,
            inputLengths: MLXArray
        ) {
            self.extTargets = extTargets
            self.skipMask = skipMask
            self.validMask = validMask
            self.finalIndex1 = finalIndex1
            self.finalIndex2 = finalIndex2
            self.hasSecondFinal = hasSecondFinal
            self.inputLengths = inputLengths
            self.maxExtendedLength = extTargets.shape[1]
        }

        public func toArrays() -> [MLXArray] {
            return [
                extTargets,
                skipMask,
                validMask,
                finalIndex1,
                finalIndex2,
                hasSecondFinal,
                inputLengths,
            ]
        }
    }

    static let threadsPerUtterance = 256

    static let header = """
        inline float lae(float a, float b) {
            if (a == -INFINITY) { return b; }
            if (b == -INFINITY) { return a; }
            float m = max(a, b);
            return m + log(exp(a - m) + exp(b - m));
        }
        """

    /// alpha[t, s] = emit[t, s] + logaddexp(alpha[t - 1, s], alpha[t - 1, s - 1], alpha[t - 1, s - 2] where skip[s]);
    /// ll = logaddexp(alpha[T_b - 1, L_b - 1], alpha[T_b - 1, L_b - 2]) (-inf when the labels need more frames).
    static let forwardKernel = MLXFast.metalKernel(
        name: "haitaka_ctc_forward",
        inputNames: ["emit", "skip", "tlen", "slen"],
        outputNames: ["alpha", "ll"],
        source: """
            uint b = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint nth = threads_per_threadgroup.x;
            int Tb = tlen[b];
            int Lb = slen[b];
            size_t base = size_t(b) * T * L;
            for (int i = int(tid); i < T * L; i += int(nth)) {
                alpha[base + i] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (int s = int(tid); s < Lb && s < 2; s += int(nth)) {
                alpha[base + s] = emit[base + s];
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (int t = 1; t < Tb; ++t) {
                size_t row = base + size_t(t) * L;
                size_t prev = row - L;
                for (int s = int(tid); s < Lb; s += int(nth)) {
                    float a = alpha[prev + s];
                    if (0 < s) {
                        a = lae(a, alpha[prev + s - 1]);
                    }
                    if (1 < s && 0.0f < skip[size_t(b) * L + s]) {
                        a = lae(a, alpha[prev + s - 2]);
                    }
                    alpha[row + s] = a + emit[row + s];
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
            if (tid == 0) {
                size_t last = base + size_t(Tb - 1) * L;
                float v = alpha[last + Lb - 1];
                if (2 <= Lb) {
                    v = lae(v, alpha[last + Lb - 2]);
                }
                ll[b] = v;
            }
            """,
        header: header
    )

    /// beta[t, s] = emit[t, s] + logaddexp(beta[t + 1, s], beta[t + 1, s + 1], beta[t + 1, s + 2] where skip[s + 2]);
    /// d ll / d emit[t, s] = exp(alpha[t, s] + beta[t, s] - emit[t, s] - ll), times the cotangent of ll.
    static let backwardKernel = MLXFast.metalKernel(
        name: "haitaka_ctc_backward",
        inputNames: ["emit", "skip", "tlen", "slen", "alpha", "ll", "cot"],
        outputNames: ["gemit", "beta"],
        source: """
            uint b = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint nth = threads_per_threadgroup.x;
            int Tb = tlen[b];
            int Lb = slen[b];
            size_t base = size_t(b) * T * L;
            for (int i = int(tid); i < T * L; i += int(nth)) {
                beta[base + i] = -INFINITY;
                gemit[base + i] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_device);
            float total = ll[b];
            if (total == -INFINITY) {
                return;
            }
            size_t lastRow = base + size_t(Tb - 1) * L;
            for (int s = int(tid); s < Lb; s += int(nth)) {
                if (Lb - 2 <= s) {
                    beta[lastRow + s] = emit[lastRow + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (int t = Tb - 2; 0 <= t; --t) {
                size_t row = base + size_t(t) * L;
                size_t next = row + L;
                for (int s = int(tid); s < Lb; s += int(nth)) {
                    float v = beta[next + s];
                    if (s + 1 < Lb) {
                        v = lae(v, beta[next + s + 1]);
                    }
                    if (s + 2 < Lb && 0.0f < skip[size_t(b) * L + s + 2]) {
                        v = lae(v, beta[next + s + 2]);
                    }
                    beta[row + s] = v + emit[row + s];
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
            float c = cot[b];
            for (int i = int(tid); i < Tb * L; i += int(nth)) {
                int s = i % L;
                if (Lb <= s) {
                    continue;
                }
                size_t here = base + i;
                float a = alpha[here];
                float e = beta[here];
                if (a == -INFINITY || e == -INFINITY) {
                    continue;
                }
                gemit[here] = c * exp(a + e - emit[here] - total);
            }
            """,
        header: header
    )

    static func template(_ emit: MLXArray) -> [(String, any KernelTemplateArg)] {
        return [("T", emit.dim(1)), ("L", emit.dim(2))]
    }

    static func forward(_ emit: MLXArray, _ skip: MLXArray, _ tlen: MLXArray, _ slen: MLXArray) -> [MLXArray] {
        let batch = emit.dim(0)
        return forwardKernel(
            [emit, skip, tlen, slen], template: template(emit),
            grid: (batch * threadsPerUtterance, 1, 1), threadGroup: (threadsPerUtterance, 1, 1),
            outputShapes: [emit.shape, [batch]], outputDTypes: [.float32, .float32]
        )
    }

    /// Inputs: emit [B, T, L] (log-probabilities at the extended label positions), skip [B, L], frames [B], extended
    /// lengths [B]. Output: log-likelihood [B].
    nonisolated(unsafe) static let function = CustomFunction {
        Forward { inputs in
            return [forward(inputs[0], inputs[1], inputs[2], inputs[3])[1]]
        }
        VJP { primals, cotangents in
            let emit = primals[0]
            let forwardOutputs = forward(emit, primals[1], primals[2], primals[3])
            let grads = backwardKernel(
                [emit, primals[1], primals[2], primals[3], forwardOutputs[0], forwardOutputs[1], cotangents[0]], template: template(emit),
                grid: (emit.dim(0) * threadsPerUtterance, 1, 1), threadGroup: (threadsPerUtterance, 1, 1),
                outputShapes: [emit.shape, emit.shape], outputDTypes: [.float32, .float32]
            )
            return [grads[0], MLXArray.zeros(like: primals[1]), MLXArray.zeros(like: primals[2]), MLXArray.zeros(like: primals[3])]
        }
    }

    /// Log-probabilities at the extended label positions, [B, T, Lmax], from logits [B, T, V].
    public static func emissions(logits: MLXArray, targets: ExtendedTargets) -> MLXArray {
        let logProbs = logSoftmax(logits, axis: -1)
        let index = broadcast(targets.extTargets.expandedDimensions(axis: 1),
                              to: [logits.dim(0), logits.dim(1), targets.extTargets.dim(1)])
        return takeAlong(logProbs, index, axis: 2)
    }

    /// CTC negative log-likelihood per label: the batch's summed negative log-likelihood over its total label count.
    /// An utterance with no labels (noise only, the all-blank path) counts as one label, so it weighs like a
    /// one-character utterance and a batch of them averages instead of summing.
    /// Every utterance in a batch weighs the same, and a batch of short utterances is not outweighed by one of long ones.
    ///
    /// - Parameters:
    ///   - logits: [B, T, V]
    ///   - targets: extended label sequences
    public static func loss(
        logits: MLXArray,
        targets: ExtendedTargets
    ) -> MLXArray {
        return loss(emissions: emissions(logits: logits, targets: targets), targets: targets)
    }

    /// `loss` from the log-probabilities at the extended label positions (`emissions`, or `MLXCharacterCTCReadout`).
    public static func loss(emissions: MLXArray, targets: ExtendedTargets) -> MLXArray {
        let extendedLengths = targets.finalIndex1.asType(.int32) + MLXArray(Int32(1))
        let logLikelihood = function([emissions.asType(.float32), targets.skipMask.asType(.float32),
                                      targets.inputLengths.asType(.int32), extendedLengths])[0]
        // Infeasible alignments (too few frames for the labels) have -inf and are left out of the mean.
        let feasible = logLikelihood .> MLXArray(negativeInfinity * 0.5)
        let safe = which(feasible, logLikelihood, MLXArray(Float(0.0)))
        let labelCount = maximum(targets.finalIndex1.asType(.float32) * MLXArray(Float(0.5)), MLXArray(Float(1.0)))
        let totalLabels = maximum(sum(which(feasible, labelCount, MLXArray(Float(0.0)))), MLXArray(Float(1.0)))
        return -sum(safe) / totalLabels
    }
}

/// Character CTC readout over chunks of frames: the log-probabilities at the extended label positions [B, T, L] from
/// the encoder output [B, T, D] and a readout W [D, V], b [V], without materializing the [B, T, V] logits (V is 3,021
/// characters). The logits exist one chunk at a time, in the forward pass and again (recomputed) in the backward pass,
/// and chunks run one after another (each chunk's input carries a zero from the previous result), as in
/// `MLXTransducerJoiner`.
public enum MLXCharacterCTCReadout {
    public static let chunkFrames = 64

    static func bounds(_ frames: Int) -> [(Int, Int)] {
        var result: [(Int, Int)] = []
        var t0 = 0
        while t0 < frames {
            result.append((t0, min(frames, t0 + chunkFrames)))
            t0 += chunkFrames
        }
        return result
    }

    static func chunk(_ enc: MLXArray, _ w: MLXArray, _ bias: MLXArray, _ ext: MLXArray) -> (logits: MLXArray, normalizer: MLXArray, index: MLXArray) {
        let logits = matmul(enc, w) + bias
        let normalizer = logSumExp(logits, axis: -1, keepDims: true)
        let index = broadcast(ext.expandedDimensions(axis: 1), to: [ext.dim(0), enc.dim(1), ext.dim(1)])
        return (logits, normalizer, index)
    }

    /// Inputs: enc [B, T, D], W [D, V], b [V], extended targets [B, L] (int32). Output: emissions [B, T, L].
    nonisolated(unsafe) static let function = CustomFunction {
        Forward { inputs in
            var parts: [MLXArray] = []
            var previous = MLXArray(Float(0.0))
            for (t0, t1) in bounds(inputs[0].dim(1)) {
                let c = chunk(inputs[0][0..., t0 ..< t1] + previous, inputs[1], inputs[2], inputs[3])
                let e = takeAlong(c.logits, c.index, axis: 2) - c.normalizer
                parts.append(e)
                previous = e[0, 0, 0] * 0.0
            }
            return [concatenated(parts, axis: 1)]
        }
        VJP { primals, cotangents in
            let enc = primals[0]
            let w = primals[1]
            let bias = primals[2]
            let ext = primals[3]
            let batch = enc.dim(0)
            let dim = w.dim(0)
            let vocab = w.dim(1)
            let positions = ext.dim(1)
            var gradEnc: [MLXArray] = []
            var gradW = MLXArray.zeros(like: w)
            var gradBias = MLXArray.zeros(like: bias)
            var previous = MLXArray(Float(0.0))
            for (t0, t1) in bounds(enc.dim(1)) {
                let frames = t1 - t0
                let encChunk = enc[0..., t0 ..< t1] + previous
                let c = chunk(encChunk, w, bias, ext)
                let gEmit = cotangents[0][0..., t0 ..< t1]
                let probs = exp(c.logits - c.normalizer)
                let rows = MLXArray(0 ..< batch).reshaped([batch, 1, 1])
                let times = MLXArray(0 ..< frames).reshaped([1, frames, 1])
                let picked = MLXArray.zeros([batch, frames, vocab]).at[
                    broadcast(rows, to: [batch, frames, positions]), broadcast(times, to: [batch, frames, positions]), c.index
                ].add(gEmit)
                let gLogits = picked - gEmit.sum(axis: -1, keepDims: true) * probs
                let packed = concatenated([
                    matmul(gLogits, w.transposed()).reshaped([-1]),
                    matmul(encChunk.reshaped([-1, dim]).transposed(), gLogits.reshaped([-1, vocab])).reshaped([-1]),
                    gLogits.sum(axes: [0, 1]),
                ])
                previous = packed[0] * 0.0
                let encSize = batch * frames * dim
                gradEnc.append(packed[0 ..< encSize].reshaped([batch, frames, dim]))
                gradW = gradW + packed[encSize ..< (encSize + dim * vocab)].reshaped([dim, vocab])
                gradBias = gradBias + packed[(encSize + dim * vocab)...]
            }
            return [concatenated(gradEnc, axis: 1), gradW, gradBias, MLXArray.zeros(like: ext)]
        }
    }

    /// Emissions [B, T, L] for `MLXCTCLoss.loss(emissions:targets:)`.
    public static func emissions(encoded: MLXArray, w: MLXArray, b: MLXArray, targets: MLXCTCLoss.ExtendedTargets) -> MLXArray {
        return function([encoded, w, b, targets.extTargets.asType(.int32)])[0]
    }
}
