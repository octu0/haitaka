import Accelerate
import Foundation

/// Greedy decoding with the stateless RNN-T head on CPU. Each frame emits labels until the joiner picks blank
/// (at most `maxSymbolsPerFrame`). Frames the jointly trained CTC readout calls blank with probability at least
/// `skipBlankProbability` are skipped without running the joiner.
public struct TransducerDecoder {
    public static let maxSymbolsPerFrame = 4
    public static let skipBlankProbability: Float = 0.999

    let head: HawkTransducerWeights
    let modelDim: Int
    let outputDim: Int
    let blankId = TextVocabulary.padId

    public init(head: HawkTransducerWeights, modelDim: Int, outputDim: Int) {
        self.head = head
        self.modelDim = modelDim
        self.outputDim = outputDim
    }

    /// Predictor output projected into the joiner for a context (oldest label first), [dim].
    func predicted(context: [Int]) -> [Float] {
        let k = head.dim
        var mixed = [Float](repeating: 0.0, count: k)
        var c = 0
        while c < head.context {
            let row = context[c] * k
            let convRow = c * k
            var j = 0
            while j < k {
                mixed[j] += head.embedding[row + j] * head.predConv[convRow + j]
                j += 1
            }
            c += 1
        }
        var j = 0
        while j < k {
            mixed[j] = max(0.0, mixed[j])
            j += 1
        }
        var out = [Float](repeating: 0.0, count: k)
        HawkNetwork.gemm(mixed, head.wPred, &out, m: 1, n: k, k: k)
        return out
    }

    /// Joiner log-probabilities over the vocabulary for one encoder projection and predictor output.
    func joint(enc: [Float], pred: [Float]) -> [Float] {
        let k = head.dim
        var hidden = [Float](repeating: 0.0, count: k)
        var j = 0
        while j < k {
            hidden[j] = tanhf(enc[j] + pred[j])
            j += 1
        }
        var logits = head.bJoint
        HawkNetwork.gemm(hidden, head.wJoint, &logits, m: 1, n: outputDim, k: k, beta: 1.0)
        return HawkNetwork.logSoftmax(logits)
    }

    /// Label ids for an utterance. encoded: normalized last-layer output [frames, modelDim]; ctcLogProbs: the CTC
    /// readout's log-probabilities [frames][outputDim] (only the blank column is read).
    public func greedy(encoded: [Float], ctcLogProbs: [[Float]]) -> [Int] {
        let k = head.dim
        let frames = encoded.count / modelDim
        let skipAbove = logf(Self.skipBlankProbability)
        var kept: [Int] = []
        var t = 0
        while t < frames {
            if t < ctcLogProbs.count && skipAbove <= ctcLogProbs[t][blankId] {
                t += 1
                continue
            }
            kept.append(t)
            t += 1
        }
        if kept.isEmpty {
            return []
        }
        var rows = [Float](repeating: 0.0, count: kept.count * modelDim)
        var i = 0
        while i < kept.count {
            let src = kept[i] * modelDim
            var d = 0
            while d < modelDim {
                rows[i * modelDim + d] = encoded[src + d]
                d += 1
            }
            i += 1
        }
        var projected = [Float](repeating: 0.0, count: kept.count * k)
        i = 0
        while i < kept.count {
            var j = 0
            while j < k {
                projected[i * k + j] = head.bEnc[j]
                j += 1
            }
            i += 1
        }
        HawkNetwork.gemm(rows, head.wEnc, &projected, m: kept.count, n: k, k: modelDim, beta: 1.0)

        var context = [Int](repeating: blankId, count: head.context)
        var pred = predicted(context: context)
        var labels: [Int] = []
        i = 0
        while i < kept.count {
            let enc = Array(projected[(i * k) ..< ((i + 1) * k)])
            var emitted = 0
            while emitted < Self.maxSymbolsPerFrame {
                let logProbs = joint(enc: enc, pred: pred)
                var best = 0
                var v = 1
                while v < outputDim {
                    if logProbs[best] < logProbs[v] {
                        best = v
                    }
                    v += 1
                }
                if best == blankId {
                    break
                }
                labels.append(best)
                context.removeFirst()
                context.append(best)
                pred = predicted(context: context)
                emitted += 1
            }
            i += 1
        }
        return labels
    }
}
