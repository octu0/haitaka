import Foundation
import MLX

/// RNN-T (transducer) loss on the joint network's log-probabilities, with the forward variables (alpha) and the
/// analytic gradient (from the backward variables, beta) computed by Metal kernels. Autodiff through the T × U lattice
/// would unroll T + U steps; the lattice is instead walked by anti-diagonals inside one threadgroup per utterance.
///
/// Inputs per utterance b: `blank[b, t, u]` = log P(blank | t, u) and `emit[b, t, u]` = log P(y_{u+1} | t, u) for
/// t < T_b, u ≤ U_b (emit at u = U_b unused). The negative log-likelihood is
/// −log P(y | x) = −(alpha[T_b − 1, U_b] + blank[T_b − 1, U_b]), with
/// alpha[t, u] = logaddexp(alpha[t − 1, u] + blank[t − 1, u], alpha[t, u − 1] + emit[t, u − 1]).
public enum MLXRNNTLoss {
    static let threadsPerUtterance = 256

    static let header = """
        inline float lae(float a, float b) {
            if (a == -INFINITY) { return b; }
            if (b == -INFINITY) { return a; }
            float m = max(a, b);
            return m + log(exp(a - m) + exp(b - m));
        }
        """

    static let forwardKernel = MLXFast.metalKernel(
        name: "haitaka_rnnt_forward",
        inputNames: ["blank", "emit", "tlen", "ulen"],
        outputNames: ["alpha", "nll"],
        source: """
            uint b = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint nth = threads_per_threadgroup.x;
            int Tb = tlen[b];
            int Ub = ulen[b];
            size_t base = size_t(b) * T * U1;
            for (int i = int(tid); i < T * U1; i += int(nth)) {
                alpha[base + i] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (int s = 0; s <= Tb - 1 + Ub; ++s) {
                for (int u = int(tid); u <= Ub; u += int(nth)) {
                    int t = s - u;
                    if (0 <= t && t < Tb) {
                        float a = -INFINITY;
                        if (t == 0 && u == 0) {
                            a = 0.0f;
                        }
                        if (0 < t) {
                            a = lae(a, alpha[base + size_t(t - 1) * U1 + u] + blank[base + size_t(t - 1) * U1 + u]);
                        }
                        if (0 < u) {
                            a = lae(a, alpha[base + size_t(t) * U1 + u - 1] + emit[base + size_t(t) * U1 + u - 1]);
                        }
                        alpha[base + size_t(t) * U1 + u] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
            if (tid == 0) {
                size_t last = base + size_t(Tb - 1) * U1 + Ub;
                nll[b] = -(alpha[last] + blank[last]);
            }
            """,
        header: header
    )

    static let backwardKernel = MLXFast.metalKernel(
        name: "haitaka_rnnt_backward",
        inputNames: ["blank", "emit", "tlen", "ulen", "alpha", "nll", "cot"],
        outputNames: ["gblank", "gemit", "beta"],
        source: """
            uint b = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            uint nth = threads_per_threadgroup.x;
            int Tb = tlen[b];
            int Ub = ulen[b];
            size_t base = size_t(b) * T * U1;
            for (int i = int(tid); i < T * U1; i += int(nth)) {
                beta[base + i] = -INFINITY;
                gblank[base + i] = 0.0f;
                gemit[base + i] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (int s = Tb - 1 + Ub; 0 <= s; --s) {
                for (int u = int(tid); u <= Ub; u += int(nth)) {
                    int t = s - u;
                    if (0 <= t && t < Tb) {
                        size_t here = base + size_t(t) * U1 + u;
                        float v = -INFINITY;
                        if (t == Tb - 1 && u == Ub) {
                            v = blank[here];
                        }
                        if (t < Tb - 1) {
                            v = lae(v, blank[here] + beta[base + size_t(t + 1) * U1 + u]);
                        }
                        if (u < Ub) {
                            v = lae(v, emit[here] + beta[here + 1]);
                        }
                        beta[here] = v;
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
            float ll = -nll[b];
            float c = cot[b];
            for (int i = int(tid); i < Tb * U1; i += int(nth)) {
                int t = i / U1;
                int u = i % U1;
                if (Ub < u) {
                    continue;
                }
                size_t here = base + size_t(t) * U1 + u;
                float a = alpha[here];
                float nextBlank = -INFINITY;
                if (t < Tb - 1) {
                    nextBlank = beta[base + size_t(t + 1) * U1 + u];
                }
                if (t == Tb - 1 && u == Ub) {
                    nextBlank = 0.0f;
                }
                gblank[here] = -c * exp(a + blank[here] + nextBlank - ll);
                if (u < Ub) {
                    gemit[here] = -c * exp(a + emit[here] + beta[here + 1] - ll);
                }
            }
            """,
        header: header
    )

    static func template(_ blank: MLXArray) -> [(String, any KernelTemplateArg)] {
        return [("T", blank.dim(1)), ("U1", blank.dim(2))]
    }

    static func forward(_ blank: MLXArray, _ emit: MLXArray, _ tlen: MLXArray, _ ulen: MLXArray) -> [MLXArray] {
        let batch = blank.dim(0)
        return forwardKernel(
            [blank, emit, tlen, ulen], template: template(blank),
            grid: (batch * threadsPerUtterance, 1, 1), threadGroup: (threadsPerUtterance, 1, 1),
            outputShapes: [blank.shape, [batch]], outputDTypes: [.float32, .float32]
        )
    }

    nonisolated(unsafe) static let function = CustomFunction {
        Forward { inputs in
            return [forward(inputs[0], inputs[1], inputs[2], inputs[3])[1]]
        }
        VJP { primals, cotangents in
            let blank = primals[0]
            let emit = primals[1]
            let tlen = primals[2]
            let ulen = primals[3]
            let forwardOutputs = forward(blank, emit, tlen, ulen)
            let grads = backwardKernel(
                [blank, emit, tlen, ulen, forwardOutputs[0], forwardOutputs[1], cotangents[0]], template: template(blank),
                grid: (blank.dim(0) * threadsPerUtterance, 1, 1), threadGroup: (threadsPerUtterance, 1, 1),
                outputShapes: [blank.shape, blank.shape, blank.shape], outputDTypes: [.float32, .float32, .float32]
            )
            return [grads[0], grads[1], MLXArray.zeros(like: tlen), MLXArray.zeros(like: ulen)]
        }
    }

    /// Negative log-likelihood per utterance [B]. blank, emit: [B, T, U + 1] (float32); tlen, ulen: [B] (int32),
    /// 1 ≤ tlen, 0 ≤ ulen.
    public static func nll(blank: MLXArray, emit: MLXArray, frames: MLXArray, labels: MLXArray) -> MLXArray {
        return function([blank.asType(.float32), emit.asType(.float32), frames.asType(.int32), labels.asType(.int32)])[0]
    }

    /// CPU reference of `nll` for one utterance (blank, emit: [T][U + 1]), used by the tests.
    public static func referenceNLL(blank: [[Float]], emit: [[Float]], labels: Int) -> Float {
        let frames = blank.count
        func lae(_ a: Float, _ b: Float) -> Float {
            if a == -Float.infinity {
                return b
            }
            if b == -Float.infinity {
                return a
            }
            let m = max(a, b)
            return m + logf(expf(a - m) + expf(b - m))
        }
        var alpha = [[Float]](repeating: [Float](repeating: -Float.infinity, count: labels + 1), count: frames)
        var t = 0
        while t < frames {
            var u = 0
            while u <= labels {
                var a: Float = -Float.infinity
                if t == 0 && u == 0 {
                    a = 0.0
                }
                if 0 < t {
                    a = lae(a, alpha[t - 1][u] + blank[t - 1][u])
                }
                if 0 < u {
                    a = lae(a, alpha[t][u - 1] + emit[t][u - 1])
                }
                alpha[t][u] = a
                u += 1
            }
            t += 1
        }
        return -(alpha[frames - 1][labels] + blank[frames - 1][labels])
    }
}
