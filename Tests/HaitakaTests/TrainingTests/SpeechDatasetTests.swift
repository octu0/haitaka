import XCTest
@testable import Haitaka

final class SpeechDatasetTests: XCTestCase {
    func testFeaturesHaveModelInputWidth() {
        var pcm = [Float](repeating: 0.0, count: 16000)
        var i = 0
        while i < pcm.count {
            pcm[i] = 0.1 * sinf(2.0 * Float.pi * 220.0 * Float(i) / 16000.0)
            i += 1
        }
        let features = SpeechDataset.extractFeaturesFromPCM(pcmData: pcm)
        XCTAssertEqual(features.count, 24)
        for frame in features {
            XCTAssertEqual(frame.count, StreamingFeatureFrontEnd.inputDim)
        }
    }

    private func tone(_ hz: Float, rate: Int, seconds: Float) -> [Float] {
        let n = Int(Float(rate) * seconds)
        var pcm = [Float](repeating: 0.0, count: n)
        var i = 0
        while i < n {
            pcm[i] = sinf(2.0 * Float.pi * hz * Float(i) / Float(rate))
            i += 1
        }
        return pcm
    }

    /// RMS over the middle half, away from the edges where the kernel is cut.
    private func middleRMS(_ x: [Float]) -> Float {
        var acc: Float = 0.0
        var i = x.count / 4
        while i < x.count * 3 / 4 {
            acc += x[i] * x[i]
            i += 1
        }
        return (acc / Float(x.count / 2)).squareRoot()
    }

    func testResampleKeepsSixteenKilohertzUnchanged() {
        let pcm = tone(440.0, rate: 16000, seconds: 0.1)
        XCTAssertEqual(SpeechDataset.resampleTo16k(pcmData: pcm, sampleRate: 16000), pcm)
    }

    func testResampleKeepsDirectCurrentAndLength() {
        for rate in [48000, 44100, 24000, 96000] {
            let pcm = [Float](repeating: 0.5, count: rate / 10)
            let out = SpeechDataset.resampleTo16k(pcmData: pcm, sampleRate: rate)
            XCTAssertEqual(out.count, Int(Float(pcm.count) / (Float(rate) / 16000.0)))
            for v in out {
                XCTAssertEqual(v, 0.5, accuracy: 1e-4)
            }
        }
    }

    func testResamplePassesSpeechBandAndRemovesAliases() {
        for rate in [48000, 44100, 24000] {
            let pass = SpeechDataset.resampleTo16k(pcmData: tone(1000.0, rate: rate, seconds: 0.5), sampleRate: rate)
            XCTAssertEqual(middleRMS(pass), Float(0.5).squareRoot(), accuracy: 0.01, "1 kHz at \(rate) Hz")
            // 11 kHz is above the 8 kHz output Nyquist frequency; without the low-pass it folds back to 5 kHz.
            let alias = SpeechDataset.resampleTo16k(pcmData: tone(11000.0, rate: rate, seconds: 0.5), sampleRate: rate)
            XCTAssertLessThan(middleRMS(alias), 0.01, "11 kHz at \(rate) Hz")
        }
    }

    /// Appended samples do not change the gain, so the utterance's own frames keep their features.
    func testGainComesFromTheGivenSamples() {
        var pcm = tone(440.0, rate: 16000, seconds: 0.5)
        pcm += [Float](repeating: 0.0, count: 8000)
        let plain = SpeechDataset.extractFeaturesFromPCM(pcmData: pcm)
        let padded = SpeechDataset.extractFeaturesFromPCM(pcmData: pcm + [Float](repeating: 0.0, count: 8000), rmsSampleCount: pcm.count)
        XCTAssertLessThan(plain.count, padded.count)
        var f = 0
        while f < plain.count - 1 {
            XCTAssertEqual(plain[f], padded[f])
            f += 1
        }
    }

    /// Writes a 16 kHz mono 16-bit WAV of a tone.
    private func writeTone(_ path: String, samples: Int) throws {
        var bytes: [UInt8] = []
        func u32(_ v: UInt32) { bytes += [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF), UInt8((v >> 16) & 0xFF), UInt8(v >> 24)] }
        func u16(_ v: UInt16) { bytes += [UInt8(v & 0xFF), UInt8(v >> 8)] }
        bytes += Array("RIFF".utf8); u32(UInt32(36 + samples * 2)); bytes += Array("WAVE".utf8)
        bytes += Array("fmt ".utf8); u32(16); u16(1); u16(1); u32(16000); u32(32000); u16(2); u16(16)
        bytes += Array("data".utf8); u32(UInt32(samples * 2))
        var n = 0
        while n < samples {
            u16(UInt16(bitPattern: Int16(8000.0 * sinf(Float(n) * 0.07))))
            n += 1
        }
        try Data(bytes).write(to: URL(fileURLWithPath: path))
    }

    /// Frame counts are written to the cache, read back while the file is unchanged, and recomputed once it changes.
    func testFrameCountCacheIsReusedAndRefreshed() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("framecache_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let wav = dir.appendingPathComponent("a.wav").path
        let cache = dir.appendingPathComponent("frames.tsv").path
        try writeTone(wav, samples: 16000)
        let first = SpeechDataset.lazyFromManifest(pairs: [(path: wav, text: "あ")], workers: 2, frameCountCache: cache)
        let frames = try XCTUnwrap(first.metaSamples.first).frameCount
        XCTAssertLessThan(0, frames)
        var entries = SpeechDataset.loadFrameCounts(path: cache)
        let entry = try XCTUnwrap(entries[wav])
        XCTAssertEqual(entry.frames, frames)
        // A cached count is used as is while the file keeps its size and time.
        entries[wav] = SpeechDataset.FrameCountEntry(size: entry.size, modified: entry.modified, frames: 7)
        SpeechDataset.saveFrameCounts(entries, path: cache)
        let reused = SpeechDataset.lazyFromManifest(pairs: [(path: wav, text: "あ")], workers: 2, frameCountCache: cache)
        XCTAssertEqual(reused.metaSamples.first?.frameCount, 7)
        // A changed file is counted again.
        try writeTone(wav, samples: 32000)
        let refreshed = SpeechDataset.lazyFromManifest(pairs: [(path: wav, text: "あ")], workers: 2, frameCountCache: cache)
        XCTAssertLessThan(frames, try XCTUnwrap(refreshed.metaSamples.first).frameCount)
        XCTAssertEqual(SpeechDataset.loadFrameCounts(path: cache)[wav]?.frames, refreshed.metaSamples.first?.frameCount)
    }

    /// Converting in parallel keeps the order and matches one-by-one conversion, and the dataset takes given kana.
    func testParallelKanaConversionAndGivenKana() throws {
        let converter = try readingConverter()
        let texts = ["今日は良い天気ですね。", "私は皆と行く。", "3,000円です", "あ", "", "人工知能の技術"]
        XCTAssertEqual(converter.convertAllToHiragana(texts, workers: 3), texts.map { converter.convertToHiragana($0) })
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("givenkana_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let wav = dir.appendingPathComponent("a.wav").path
        try writeTone(wav, samples: 16000)
        let dataset = SpeechDataset.lazyFromManifest(pairs: [(path: wav, text: "今日")], workers: 1, hiragana: ["きょー"])
        XCTAssertEqual(dataset.metaSamples.first?.hiraganaText, "きょー")
    }
}
