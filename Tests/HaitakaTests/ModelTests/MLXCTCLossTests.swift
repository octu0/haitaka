import XCTest
import MLX
import MLXNN
@testable import Haitaka

final class MLXCTCLossTests: XCTestCase {
    /// MLX CTC loss matches the pure Swift reference.
    func testMatchesPureSwiftImplementation() {
        let blankId = 0
        let vocab = 6
        let cases: [(frames: Int, labels: [Int])] = [
            (8, [1, 2, 3]),
            (12, [2, 2, 3]),      // repeated label: skip transition is disallowed
            (6, [4]),
            (10, [1, 2, 1, 2]),
        ]

        for (frames, labels) in cases {
            var flat = [Float](repeating: 0.0, count: frames * vocab)
            var t = 0
            while t < frames {
                var v = 0
                while v < vocab {
                    flat[(t * vocab) + v] = Float(((t * 7) + (v * 13)) % 11) * 0.21 - 1.0
                    v += 1
                }
                t += 1
            }

            // Reference
            var logProbs = [[Float]](repeating: [Float](repeating: 0.0, count: vocab), count: frames)
            t = 0
            while t < frames {
                var maxLogit = -Float.greatestFiniteMagnitude
                var v = 0
                while v < vocab {
                    let x = flat[(t * vocab) + v]
                    if maxLogit < x { maxLogit = x }
                    v += 1
                }
                var sumExp: Float = 0.0
                v = 0
                while v < vocab {
                    sumExp += exp(flat[(t * vocab) + v] - maxLogit)
                    v += 1
                }
                let logSumExp = maxLogit + log(sumExp)
                v = 0
                while v < vocab {
                    logProbs[t][v] = flat[(t * vocab) + v] - logSumExp
                    v += 1
                }
                t += 1
            }
            let expected = CTCLossCalculator(blankId: blankId)
                .computeLossAndGradients(logProbs: logProbs, targets: labels).loss

            // MLX
            let logits = MLXArray(flat, [1, frames, vocab])
            let ext = MLXCTCLoss.ExtendedTargets(
                targetsBatch: [labels],
                frameCounts: [frames],
                blankId: blankId
            )
            let actual = MLXCTCLoss.loss(logits: logits, targets: ext).item(Float.self)

            XCTAssertEqual(actual, expected / Float(labels.count), accuracy: 1e-3,
                           "frames=\(frames) labels=\(labels) で不一致")
        }
    }

    /// Samples of different lengths in one batch are computed independently, and the batch loss is per label.
    func testBatchMatchesIndividualLosses() {
        let blankId = 0
        let vocab = 5
        let maxFrames = 10
        let samples: [(frames: Int, labels: [Int])] = [(10, [1, 2]), (6, [3, 4, 1])]

        var flat = [Float](repeating: 0.0, count: samples.count * maxFrames * vocab)
        var b = 0
        while b < samples.count {
            var t = 0
            while t < maxFrames {
                var v = 0
                while v < vocab {
                    flat[((b * maxFrames + t) * vocab) + v] = Float(((b * 5) + (t * 3) + v) % 7) * 0.3 - 1.0
                    v += 1
                }
                t += 1
            }
            b += 1
        }

        let logits = MLXArray(flat, [samples.count, maxFrames, vocab])
        let batchExt = MLXCTCLoss.ExtendedTargets(
            targetsBatch: samples.map { $0.labels },
            frameCounts: samples.map { $0.frames },
            blankId: blankId
        )
        let batchLoss = MLXCTCLoss.loss(logits: logits, targets: batchExt).item(Float.self)

        // Must equal the summed per-sample losses over the total label count.
        var sum: Float = 0.0
        var labels = 0
        b = 0
        while b < samples.count {
            let single = logits[b..<(b + 1), 0..., 0...]
            let ext = MLXCTCLoss.ExtendedTargets(
                targetsBatch: [samples[b].labels],
                frameCounts: [samples[b].frames],
                blankId: blankId
            )
            sum += MLXCTCLoss.loss(logits: single, targets: ext).item(Float.self) * Float(samples[b].labels.count)
            labels += samples[b].labels.count
            b += 1
        }
        XCTAssertEqual(batchLoss, sum / Float(labels), accuracy: 1e-3)
    }

    /// Infeasible utterances (more required labels than frames) are excluded from the batch mean.
    func testInfeasibleUtteranceIsExcludedFromMean() {
        let vocab = 6
        let frames = 8
        var logitsRows: [[[Float]]] = []
        var b = 0
        while b < 2 {
            var seq: [[Float]] = []
            var t = 0
            while t < frames {
                var row = [Float](repeating: 0.0, count: vocab)
                var v = 0
                while v < vocab {
                    row[v] = Float((t * 3 + v * 5 + b) % 7) * 0.2
                    v += 1
                }
                seq.append(row)
                t += 1
            }
            logitsRows.append(seq)
            b += 1
        }
        let logits = MLXArray(logitsRows.flatMap { $0.flatMap { $0 } }, [2, frames, vocab])
        let feasibleTargets = [1, 2, 3]
        // 7 repeated labels need 2 * 7 + 1 = 15 > 8 frames, so this alignment is infeasible.
        let infeasibleTargets = [1, 1, 1, 1, 1, 1, 1]
        let mixed = MLXCTCLoss.ExtendedTargets(targetsBatch: [feasibleTargets, infeasibleTargets], frameCounts: [frames, frames], blankId: 0)
        let mixedLoss = MLXCTCLoss.loss(logits: logits, targets: mixed).item(Float.self)
        let single = MLXCTCLoss.ExtendedTargets(targetsBatch: [feasibleTargets], frameCounts: [frames], blankId: 0)
        let singleLoss = MLXCTCLoss.loss(logits: logits[0..<1], targets: single).item(Float.self)
        XCTAssertEqual(mixedLoss, singleLoss, accuracy: 1e-3, "整列できない発話が損失の平均に混ざっている")
        XCTAssertLessThan(mixedLoss, 1e6)
    }

    /// A noise-only utterance (no labels) is scored by the all-blank path and counts as one label.
    func testEmptyTargetScoresTheAllBlankPath() {
        let vocab = 4
        let frames = 6
        var flat = [Float](repeating: 0.0, count: 2 * frames * vocab)
        var i = 0
        while i < flat.count {
            flat[i] = Float((i * 7) % 5) * 0.3
            i += 1
        }
        let logits = MLXArray(flat, [2, frames, vocab])
        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
        var expected: Float = 0.0
        var b = 0
        while b < 2 {
            var t = 0
            while t < frames {
                expected -= logProbs[b, t, 0].item(Float.self)
                t += 1
            }
            b += 1
        }
        let empty = MLXCTCLoss.ExtendedTargets(targetsBatch: [[], []], frameCounts: [frames, frames], blankId: 0)
        XCTAssertEqual(MLXCTCLoss.loss(logits: logits, targets: empty).item(Float.self), expected / 2.0, accuracy: 1e-3)
    }

    /// The kernel's gradient w.r.t. the logits matches the reference gradient, across a batch with different lengths.
    func testGradientMatchesReference() {
        let vocab = 6
        let cases: [(frames: Int, labels: [Int])] = [(9, [1, 2, 3]), (7, [2, 2]), (5, [])]
        let width = 9
        var flat = [Float](repeating: 0.0, count: cases.count * width * vocab)
        var i = 0
        while i < flat.count {
            flat[i] = Float((i * 7 + 3) % 11) * 0.17 - 0.8
            i += 1
        }
        let logits = MLXArray(flat, [cases.count, width, vocab])
        let ext = MLXCTCLoss.ExtendedTargets(targetsBatch: cases.map { $0.labels }, frameCounts: cases.map { $0.frames }, blankId: 0)
        let grad = MLX.grad { (x: MLXArray) -> MLXArray in MLXCTCLoss.loss(logits: x, targets: ext) }(logits)
        let logProbs = logSoftmax(logits, axis: -1)
        var labelTotal: Float = 0.0
        for c in cases {
            labelTotal += Float(max(1, c.labels.count))
        }
        for (b, c) in cases.enumerated() {
            var rows: [[Float]] = []
            var t = 0
            while t < c.frames {
                rows.append(logProbs[b, t].asArray(Float.self))
                t += 1
            }
            let expected = CTCLossCalculator(blankId: 0).computeLossAndGradients(logProbs: rows, targets: c.labels).gradients
            t = 0
            while t < width {
                let actual = grad[b, t].asArray(Float.self)
                var v = 0
                while v < vocab {
                    var want: Float = 0.0
                    if t < c.frames {
                        want = expected[t][v] / labelTotal
                    }
                    XCTAssertEqual(actual[v], want, accuracy: 1e-4, "b=\(b) t=\(t) v=\(v)")
                    v += 1
                }
                t += 1
            }
        }
    }

    /// The chunked character readout gives the same emissions and gradients as reading the full logits.
    func testCharacterReadoutMatchesFullLogits() {
        let batch = 2
        let frames = 70
        let dim = 8
        let vocab = 13
        MLXRandom.seed(3)
        let enc = MLXRandom.normal([batch, frames, dim])
        let w = MLXRandom.normal([dim, vocab]) * 0.5
        let b = MLXRandom.normal([vocab]) * 0.1
        let ext = MLXCTCLoss.ExtendedTargets(targetsBatch: [[4, 5, 5, 7], [2, 9]], frameCounts: [frames, 50], blankId: 0)
        func full(_ e: MLXArray, _ w: MLXArray, _ b: MLXArray) -> MLXArray {
            return MLXCTCLoss.loss(logits: matmul(e, w) + b, targets: ext)
        }
        func chunked(_ e: MLXArray, _ w: MLXArray, _ b: MLXArray) -> MLXArray {
            return MLXCTCLoss.loss(emissions: MLXCharacterCTCReadout.emissions(encoded: e, w: w, b: b, targets: ext), targets: ext)
        }
        XCTAssertEqual(chunked(enc, w, b).item(Float.self), full(enc, w, b).item(Float.self), accuracy: 1e-4)
        let pairs: [(MLXArray, MLXArray)] = [
            (MLX.grad { (x: MLXArray) -> MLXArray in full(x, w, b) }(enc), MLX.grad { (x: MLXArray) -> MLXArray in chunked(x, w, b) }(enc)),
            (MLX.grad { (x: MLXArray) -> MLXArray in full(enc, x, b) }(w), MLX.grad { (x: MLXArray) -> MLXArray in chunked(enc, x, b) }(w)),
            (MLX.grad { (x: MLXArray) -> MLXArray in full(enc, w, x) }(b), MLX.grad { (x: MLXArray) -> MLXArray in chunked(enc, w, x) }(b)),
        ]
        for (k, pair) in pairs.enumerated() {
            XCTAssertLessThan(abs(pair.0 - pair.1).max().item(Float.self), 1e-4, "gradient \(k)")
        }
    }
}
