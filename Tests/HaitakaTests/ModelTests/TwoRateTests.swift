import XCTest
import MLX
@testable import Haitaka

/// The two-rate encoder, per-layer lookahead, the convolution stem with auxiliary features and the multi-resolution
/// features. Runs on the GPU.
final class TwoRateTests: XCTestCase {
    static let rights = [2, 1, 1, 1, 1, 0, 2, 1]

    override func setUp() {
        super.setUp()
        MLXRandom.seed(11)
    }

    private func features(frames: Int, dim: Int, phase: Int = 0) -> [[Float]] {
        var seq: [[Float]] = []
        var t = 0
        while t < frames {
            var frame = [Float](repeating: 0.0, count: dim)
            var d = 0
            while d < dim {
                frame[d] = sin(Float((t + phase) * 5 + d * 11) * 0.41)
                d += 1
            }
            seq.append(frame)
            t += 1
        }
        return seq
    }

    private func network(inputDim: Int = 12) -> MLXHawkNetwork {
        return MLXHawkNetwork(inputDim: inputDim, modelDim: 16, rnnDim: 24, mlpDim: 32, heads: 3, convWidth: 4, convRight: 2,
                              numLayers: 8, outputDim: 7, attentionAfter: [3, 7], attentionHeads: 4, attentionKVHeads: 2,
                              attentionWindow: 6, attentionWindows: [6, 9], layerConvRights: Self.rights, unet: true)
    }

    private func worstDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        let x = a.asArray(Float.self)
        let y = b.asArray(Float.self)
        XCTAssertEqual(x.count, y.count)
        var worst: Float = 0.0
        var i = 0
        while i < min(x.count, y.count) {
            worst = max(worst, abs(x[i] - y[i]))
            i += 1
        }
        return worst
    }

    /// Padded rows of odd and even lengths match the same sequences run alone.
    func testFrameCountsMaskMatchesSingleSequence() {
        let net = network()
        let lengths = [19, 24, 37]
        let longest = 38
        var rows: [[Float]] = []
        for (i, n) in lengths.enumerated() {
            rows += features(frames: n, dim: 12, phase: i * 3)
            rows += [[Float]](repeating: [Float](repeating: 0.0, count: 12), count: longest - n)
        }
        let batched = net(MLXArray(rows.flatMap { $0 }, [lengths.count, longest, 12]), frameCounts: MLXArray(lengths.map { Int32($0) }))
        for (i, n) in lengths.enumerated() {
            let single = net(MLXArray(features(frames: n, dim: 12, phase: i * 3).flatMap { $0 }, [1, n, 12]))
            XCTAssertLessThan(worstDifference(batched[i, 0..<n, 0...], single[0]), 1e-4)
        }
    }

    /// Changing input frames from `s` on leaves outputs before `s - lookahead` unchanged, and the lookahead is within
    /// that of the plain 8-layer stack (16 frames).
    func testLookaheadBound() throws {
        let net = network()
        let weights = net.exportWeights()
        XCTAssertEqual(weights.lookaheadFrames, 13)
        let a = features(frames: 60, dim: 12)
        var b = a
        let s = 40
        var t = s
        while t < 60 {
            b[t] = features(frames: 1, dim: 12, phase: 100 + t)[0]
            t += 1
        }
        let outA = net(MLXArray(a.flatMap { $0 }, [1, 60, 12]))
        let outB = net(MLXArray(b.flatMap { $0 }, [1, 60, 12]))
        let keep = s - weights.lookaheadFrames
        XCTAssertLessThan(worstDifference(outA[0, 0..<keep, 0...], outB[0, 0..<keep, 0...]), 1e-5)
        XCTAssertLessThan(1e-4, worstDifference(outA[0, keep..<60, 0...], outB[0, keep..<60, 0...]))
    }

    func testWeightsRoundTripThroughFile() throws {
        let net = network()
        let weights = net.exportWeights()
        XCTAssertNotNil(weights.unet)
        XCTAssertEqual(weights.layerConvRights, Self.rights)
        XCTAssertEqual(weights.parameterCount, net.parameters().flattened().reduce(0) { $0 + $1.1.size })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("tworate_\(UUID().uuidString).safetensors")
        try weights.save(to: url)
        let loaded = try HawkWeights.load(from: url)
        XCTAssertEqual(loaded, weights)
        let other = MLXHawkNetwork(weights: loaded)
        XCTAssertEqual(other.exportWeights(), weights)
        XCTAssertFalse(HawkNetwork.supports(loaded))
        let input = MLXArray(features(frames: 23, dim: 12).flatMap { $0 }, [1, 23, 12])
        XCTAssertLessThan(worstDifference(net(input), other(input)), 1e-6)
    }

    func testGradientStaysFiniteThroughSilentFrames() {
        let net = network()
        var f = features(frames: 61, dim: 12)
        var t = 20
        while t < 41 {
            f[t] = [Float](repeating: 0.0, count: 12)
            t += 1
        }
        let g = grad({ (x: MLXArray) -> MLXArray in
            let logits = net(x)
            return sum(logits * logits)
        })(MLXArray(f.flatMap { $0 }, [1, 61, 12]))
        eval(g)
        XCTAssertFalse(any(isNaN(g) .|| isInf(g)).item(Bool.self))
    }

    /// The decoder's listen frames stay at 40 ms, and intermediate readouts of 80 ms layers are expanded to 40 ms.
    func testListenFramesAndIntermediateKeepTheFrameRate() {
        let net = network()
        let input = MLXArray(features(frames: 27, dim: 12).flatMap { $0 }, [1, 27, 12])
        XCTAssertEqual(net.listenFrames(input).frames.shape, [1, 27, 16])
        let out = net.logitsWithIntermediate(input, intermediateAfter: [3, 7])
        XCTAssertEqual(out.intermediate[0].shape, [1, 27, 7])
        XCTAssertLessThan(worstDifference(out.intermediate[1], out.logits), 1e-6)
    }

    /// CR-CTC and the RNN-T head train through the two-rate encoder on features with auxiliary dimensions after the
    /// stacked taps (only the taps get the frequency masks).
    func testTrainingWithAuxiliaryFeaturesReducesLoss() {
        let dim = StreamingFeatureFrontEnd.tapDim * StreamingFeatureFrontEnd.frameStack + 128
        let net = MLXHawkNetwork(inputDim: dim, modelDim: 16, rnnDim: 24, mlpDim: 32, heads: 3, convWidth: 4, convRight: 2,
                                 numLayers: 8, outputDim: 7, attentionAfter: [3, 7], attentionHeads: 4, attentionKVHeads: 2,
                                 attentionWindow: 6, transducer: true, layerConvRights: Self.rights, unet: true)
        let trainer = MLXHawkTrainer(network: net, learningRate: 0.01)
        trainer.consistencyWeight = 0.2
        let batch = [features(frames: 31, dim: dim), features(frames: 26, dim: dim, phase: 4)]
        let targets: [[Int]] = [[1, 2, 3, 2], [4, 5, 6]]
        let first = trainer.trainBatchCTC(featuresBatch: batch, targetsBatch: targets)
        var last = first
        var step = 0
        while step < 40 {
            last = trainer.trainBatchCTC(featuresBatch: batch, targetsBatch: targets)
            step += 1
        }
        XCTAssertTrue(last.isFinite)
        XCTAssertLessThan(last, first)
    }

    /// The stem convolves the stacked taps and passes the auxiliary features through.
    func testStemPassesAuxiliaryFeatures() {
        let stacked = StreamingFeatureFrontEnd.tapDim * StreamingFeatureFrontEnd.frameStack
        let stem = MLXConvStem(channels: MLXConvStem.defaultChannels)
        let input = MLXArray(features(frames: 9, dim: stacked + 128).flatMap { $0 }, [1, 9, stacked + 128])
        let out = stem(input)
        XCTAssertEqual(out.shape, [1, 9, 16 * MLXConvStem.defaultChannels + 128])
        XCTAssertLessThan(worstDifference(out[0..., 0..., (16 * MLXConvStem.defaultChannels)...], input[0..., 0..., stacked...]), 1e-7)
    }

    func testPeriodicityOfToneAndNoise() {
        var tone = [Float](repeating: 0.0, count: MultiResolution.longWindow)
        var noise = tone
        var rng = SplitMix64(seed: 5)
        var i = 0
        while i < tone.count {
            tone[i] = 0.3 * sinf(2.0 * Float.pi * 200.0 * Float(i) / 16000.0)
            noise[i] = Float.random(in: -0.3...0.3, using: &rng)
            i += 1
        }
        let t = tone.withUnsafeBufferPointer { MultiResolution.periodicity($0.baseAddress!, count: $0.count) }
        XCTAssertLessThan(0.9, t.voicing)
        XCTAssertEqual(t.logF0, log2f(200.0 / 180.0) / 1.5, accuracy: 0.02)
        let n = noise.withUnsafeBufferPointer { MultiResolution.periodicity($0.baseAddress!, count: $0.count) }
        XCTAssertLessThan(n.voicing, 0.5)
    }

    func testCompressionRange() {
        XCTAssertEqual(MultiResolution.compress(-100.0), -1.0, accuracy: 1e-6)
        XCTAssertEqual(MultiResolution.compress(0.0), 1.0, accuracy: 1e-6)
        XCTAssertLessThanOrEqual(MultiResolution.compress(50.0), 1.5)
        XCTAssertLessThan(MultiResolution.compress(1.0), MultiResolution.compress(2.0))
    }

    /// The 20 ms and 50 ms features of a tone peak in the mel channels around its frequency, and every value is finite.
    func testMultiResolutionFeaturesOfTone() {
        let m = MultiResolution()
        var short = [Float](repeating: 0.0, count: 320)
        var long = [Float](repeating: 0.0, count: MultiResolution.longWindow)
        var i = 0
        while i < long.count {
            long[i] = 0.2 * sinf(2.0 * Float.pi * 300.0 * Float(i) / 16000.0)
            i += 1
        }
        i = 0
        while i < 320 {
            short[i] = long[long.count - 320 + i]
            i += 1
        }
        var mel = [Float](repeating: 0.0, count: MultiResolution.shortChannels)
        var aux = [Float](repeating: 0.0, count: MultiResolution.auxTapDim)
        short.withUnsafeBufferPointer { s in
            long.withUnsafeBufferPointer { l in
                mel.withUnsafeMutableBufferPointer { mb in
                    aux.withUnsafeMutableBufferPointer { ab in
                        m.extract(short: s.baseAddress!, longPreemph: l.baseAddress!, longRaw: l.baseAddress!,
                                  mel: mb.baseAddress!, aux: ab.baseAddress!)
                    }
                }
            }
        }
        XCTAssertTrue((mel + aux).allSatisfy { $0.isFinite })
        let shortPeak = mel.indices.max { mel[$0] < mel[$1] }!
        let longPeak = (0..<MultiResolution.longChannels).max { aux[$0] < aux[$1] }!
        XCTAssertLessThan(shortPeak, 16)
        XCTAssertLessThan(4, longPeak)
        XCTAssertLessThan(0.9, aux[MultiResolution.longChannels])
    }
}
