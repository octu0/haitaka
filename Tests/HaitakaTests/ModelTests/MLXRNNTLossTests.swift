import XCTest
import MLX
import MLXNN
@testable import Haitaka

final class MLXRNNTLossTests: XCTestCase {
    private let samples: [(frames: Int, labels: Int)] = [(7, 4), (3, 0), (5, 5), (1, 2), (6, 1)]
    private let maxFrames = 7
    private let maxLabels = 5

    /// Transducer NLL per utterance by autodiff-able MLX scalar ops; unreachable states are nil (−∞).
    private func naiveNLL(_ blank: MLXArray, _ emit: MLXArray) -> MLXArray {
        var out: [MLXArray] = []
        var b = 0
        while b < samples.count {
            let frames = samples[b].frames
            let labels = samples[b].labels
            var alpha = [[MLXArray?]](repeating: [MLXArray?](repeating: nil, count: labels + 1), count: frames)
            var t = 0
            while t < frames {
                var u = 0
                while u <= labels {
                    var a: MLXArray? = nil
                    if t == 0 && u == 0 {
                        a = MLXArray(Float(0.0))
                    }
                    if 0 < t {
                        let fromBlank = alpha[t - 1][u]! + blank[b, t - 1, u]
                        if let current = a {
                            a = logAddExp(current, fromBlank)
                        }
                        if a == nil {
                            a = fromBlank
                        }
                    }
                    if 0 < u {
                        let fromEmit = alpha[t][u - 1]! + emit[b, t, u - 1]
                        if let current = a {
                            a = logAddExp(current, fromEmit)
                        }
                        if a == nil {
                            a = fromEmit
                        }
                    }
                    alpha[t][u] = a
                    u += 1
                }
                t += 1
            }
            out.append(-(alpha[frames - 1][labels]! + blank[b, frames - 1, labels]))
            b += 1
        }
        return stacked(out)
    }

    private func inputs() -> (blank: MLXArray, emit: MLXArray, frames: MLXArray, labels: MLXArray) {
        MLXRandom.seed(7)
        let shape = [samples.count, maxFrames, maxLabels + 1]
        let blank = MLXRandom.normal(shape) - 1.0
        let emit = MLXRandom.normal(shape) - 1.0
        let frames = MLXArray(samples.map { Int32($0.frames) })
        let labels = MLXArray(samples.map { Int32($0.labels) })
        return (blank, emit, frames, labels)
    }

    /// The kernel NLL matches the CPU reference and the autodiff reference for mixed lengths, including U = 0.
    func testNLLMatchesReferences() {
        let x = inputs()
        let actual = MLXRNNTLoss.nll(blank: x.blank, emit: x.emit, frames: x.frames, labels: x.labels)
            .asArray(Float.self)
        let naive = naiveNLL(x.blank, x.emit).asArray(Float.self)
        let blankRows = x.blank.asArray(Float.self)
        let emitRows = x.emit.asArray(Float.self)
        let u1 = maxLabels + 1
        var b = 0
        while b < samples.count {
            let frames = samples[b].frames
            var blankGrid: [[Float]] = []
            var emitGrid: [[Float]] = []
            var t = 0
            while t < frames {
                let start = ((b * maxFrames) + t) * u1
                blankGrid.append(Array(blankRows[start ..< start + u1]))
                emitGrid.append(Array(emitRows[start ..< start + u1]))
                t += 1
            }
            let expected = MLXRNNTLoss.referenceNLL(blank: blankGrid, emit: emitGrid, labels: samples[b].labels)
            XCTAssertEqual(actual[b], expected, accuracy: 1e-4, "utterance \(b)")
            XCTAssertEqual(actual[b], naive[b], accuracy: 1e-4, "utterance \(b)")
            b += 1
        }
    }

    /// The analytic gradient matches autodiff of the reference recursion, and padding gets zero gradient.
    func testGradientMatchesAutodiff() {
        let x = inputs()
        let weight = MLXArray([0.5, 1.0, -0.7, 2.0, 1.3] as [Float])
        let kernelGrad = grad({ (arrays: [MLXArray]) -> [MLXArray] in
            [sum(MLXRNNTLoss.nll(blank: arrays[0], emit: arrays[1], frames: x.frames, labels: x.labels) * weight)]
        }, argumentNumbers: [0, 1])([x.blank, x.emit])
        let referenceGrad = grad({ (arrays: [MLXArray]) -> [MLXArray] in
            [sum(self.naiveNLL(arrays[0], arrays[1]) * weight)]
        }, argumentNumbers: [0, 1])([x.blank, x.emit])
        var i = 0
        while i < 2 {
            let k = kernelGrad[i].asArray(Float.self)
            let r = referenceGrad[i].asArray(Float.self)
            var worst: Float = 0.0
            var j = 0
            while j < k.count {
                worst = max(worst, abs(k[j] - r[j]))
                j += 1
            }
            XCTAssertLessThan(worst, 1e-4, "input \(i)")
            i += 1
        }
    }

    /// Blank and emit occupancies sum to the number of steps: each path takes T_b blanks and U_b emits.
    func testOccupancyCountsSteps() {
        let x = inputs()
        let g = grad({ (arrays: [MLXArray]) -> [MLXArray] in
            [sum(MLXRNNTLoss.nll(blank: arrays[0], emit: arrays[1], frames: x.frames, labels: x.labels))]
        }, argumentNumbers: [0, 1])([x.blank, x.emit])
        let blankOccupancy = (-g[0]).sum(axes: [1, 2]).asArray(Float.self)
        let emitOccupancy = (-g[1]).sum(axes: [1, 2]).asArray(Float.self)
        var b = 0
        while b < samples.count {
            XCTAssertEqual(blankOccupancy[b], Float(samples[b].frames), accuracy: 1e-3)
            XCTAssertEqual(emitOccupancy[b], Float(samples[b].labels), accuracy: 1e-3)
            b += 1
        }
    }

    /// The chunked joiner (recomputed in the backward pass) matches autodiff of the plain joiner in value and
    /// gradient, over more frames than one chunk.
    func testChunkedJoinerMatchesPlainJoiner() {
        MLXRandom.seed(3)
        let frames = MLXTransducerJoiner.chunkFrames + 9
        let enc = MLXRandom.normal([2, frames, 8])
        let pred = MLXRandom.normal([2, 5, 8])
        let w = MLXRandom.normal([8, 6])
        let bias = MLXRandom.normal([6])
        let labels = MLXArray([1, 4, 2, 0, 5, 3, 3, 1, 0, 0] as [Int32], [2, 5])
        let weightBlank = MLXRandom.normal([2, frames, 5])
        let weightEmit = MLXRandom.normal([2, frames, 5])
        func plain(_ a: [MLXArray]) -> [MLXArray] {
            let logits = matmul(tanh(a[0].expandedDimensions(axis: 2) + a[1].expandedDimensions(axis: 1)), a[2]) + a[3]
            let lp = logSoftmax(logits, axis: -1)
            let index = broadcast(labels.expandedDimensions(axis: 1), to: [2, frames, 5]).expandedDimensions(axis: -1)
            return [lp[.ellipsis, 0], takeAlong(lp, index, axis: -1).squeezed(axis: -1)]
        }
        let inputs = [enc, pred, w, bias]
        let chunked = MLXTransducerJoiner.function(inputs + [labels])
        let reference = plain(inputs)
        let kernelGrad = grad({ (a: [MLXArray]) -> [MLXArray] in
            let out = MLXTransducerJoiner.function(a + [labels])
            return [sum(out[0] * weightBlank) + sum(out[1] * weightEmit)]
        }, argumentNumbers: [0, 1, 2, 3])(inputs)
        let referenceGrad = grad({ (a: [MLXArray]) -> [MLXArray] in
            let out = plain(a)
            return [sum(out[0] * weightBlank) + sum(out[1] * weightEmit)]
        }, argumentNumbers: [0, 1, 2, 3])(inputs)
        var pairs = [(chunked[0], reference[0]), (chunked[1], reference[1])]
        var k = 0
        while k < 4 {
            pairs.append((kernelGrad[k], referenceGrad[k]))
            k += 1
        }
        for (x, y) in pairs {
            XCTAssertEqual(x.shape, y.shape)
            XCTAssertLessThan(abs(x - y).max().item(Float.self), 1e-3)
        }
    }
}
