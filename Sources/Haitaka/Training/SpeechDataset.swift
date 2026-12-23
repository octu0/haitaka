import Foundation

/// Speech/text training set. Only paths and transcripts are kept in memory; features are computed from the
/// WAV file whenever a batch needs them.
public final class SpeechDataset: @unchecked Sendable {
    public struct SampleMeta: Sendable {
        public let path: String
        public let rawText: String
        /// Pronunciation kana used as the CTC target.
        public let hiraganaText: String
        public let frameCount: Int

        public init(path: String, rawText: String, hiraganaText: String, frameCount: Int) {
            self.path = (path as NSString).standardizingPath
            self.rawText = rawText
            self.hiraganaText = hiraganaText
            self.frameCount = frameCount
        }
    }

    public let metaSamples: [SampleMeta]

    public init(metaSamples: [SampleMeta]) {
        self.metaSamples = metaSamples
    }

    public var count: Int {
        return metaSamples.count
    }

    public func frameCount(at index: Int) -> Int {
        return metaSamples[index].frameCount
    }

    public func hiraganaText(at index: Int) -> String {
        return metaSamples[index].hiraganaText
    }

    public func features(at index: Int) -> [[Float]] {
        return Self.loadFeatures(path: metaSamples[index].path).features
    }

    /// Reads a WAV file without loading the whole file into a single `Data`.
    public static func loadWavFile(path: String) -> WavData? {
        do {
            let reader = try WavStreamReader(filePath: path)
            defer { try? reader.close() }
            return try reader.readToEnd()
        } catch {
            return nil
        }
    }

    /// `pcmTransform` runs on 16 kHz PCM before feature extraction (speed perturbation, noise mixing). It is
    /// training-only and receives `key` (the path unless given), which seeds the augmentation.
    public static func loadFeatures(
        path: String,
        key: String? = nil,
        pcmTransform: ((String, [Float]) -> [Float])? = nil
    ) -> (pcm: [Float], features: [[Float]]) {
        guard let wav = loadWavFile(path: path) else {
            return ([], [])
        }
        var pcm16k = resampleTo16k(pcmData: wav.pcmData, sampleRate: wav.sampleRate)
        if let transform = pcmTransform {
            pcm16k = transform(key ?? path, pcm16k)
        }
        return (pcm16k, extractFeaturesFromPCM(pcmData: pcm16k))
    }

    /// Builds the dataset from manifest pairs. Utterances that yield no feature frames are dropped. `hiragana`, when
    /// given, holds the kana of each pair's text (already converted by the caller); otherwise `converter` converts it
    /// here, and without either the kana stay empty.
    public static func lazyFromManifest(
        pairs: [(path: String, text: String)],
        workers: Int = 8,
        converter: KanjiConverter? = nil,
        frameCountCache: String? = nil,
        hiragana: [String]? = nil
    ) -> SpeechDataset {
        final class MetaBuffer: @unchecked Sendable {
            var items: [SampleMeta?]
            var counted: [FrameCountEntry?]
            init(count: Int) {
                self.items = [SampleMeta?](repeating: nil, count: count)
                self.counted = [FrameCountEntry?](repeating: nil, count: count)
            }
        }
        var cached: [String: FrameCountEntry] = [:]
        if let cachePath = frameCountCache {
            cached = loadFrameCounts(path: cachePath)
        }
        let known = cached
        let buffer = MetaBuffer(count: pairs.count)
        let workerCount = max(1, workers)

        DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
            var i = worker
            while i < pairs.count {
                let pair = pairs[i]
                autoreleasepool {
                    let stamp = fileStamp(path: pair.path)
                    var frameCount = -1
                    if let entry = known[pair.path], let current = stamp, entry.size == current.size, entry.modified == current.modified {
                        frameCount = entry.frames
                    }
                    if frameCount < 0 {
                        frameCount = loadFeatures(path: pair.path).features.count
                        if let current = stamp {
                            buffer.counted[i] = FrameCountEntry(size: current.size, modified: current.modified, frames: frameCount)
                        }
                    }
                    if 0 < frameCount {
                        var kana = ""
                        if let given = hiragana {
                            kana = given[i]
                        }
                        if hiragana == nil, let c = converter {
                            kana = c.convertToHiragana(pair.text)
                        }
                        buffer.items[i] = SampleMeta(path: pair.path, rawText: pair.text, hiraganaText: kana, frameCount: frameCount)
                    }
                }
                i += workerCount
            }
        }
        if let cachePath = frameCountCache {
            var merged = cached
            var added = 0
            var i = 0
            while i < pairs.count {
                if let entry = buffer.counted[i] {
                    merged[pairs[i].path] = entry
                    added += 1
                }
                i += 1
            }
            if 0 < added {
                saveFrameCounts(merged, path: cachePath)
            }
            print("frame counts: \(pairs.count - added) from \(cachePath), \(added) computed")
        }
        return SpeechDataset(metaSamples: buffer.items.compactMap { $0 })
    }

    /// Frame count of an audio file, valid while the file keeps its size and modification time.
    public struct FrameCountEntry: Sendable, Equatable {
        public let size: Int64
        public let modified: Int64
        public let frames: Int
    }

    /// First line of a frame count cache; a cache written for other front-end settings is ignored.
    static var frameCountHeader: String {
        return "#frames inputDim=\(StreamingFeatureFrontEnd.inputDim) stack=\(StreamingFeatureFrontEnd.frameStack)"
    }

    /// Size and modification time (nanoseconds) of a file, or nil if it cannot be read.
    static func fileStamp(path: String) -> (size: Int64, modified: Int64)? {
        var info = stat()
        if stat(path, &info) != 0 {
            return nil
        }
        return (Int64(info.st_size), Int64(info.st_mtimespec.tv_sec) * 1_000_000_000 + Int64(info.st_mtimespec.tv_nsec))
    }

    /// Reads a cache of tab-separated `path size modified frames` lines; empty when missing or for other settings.
    public static func loadFrameCounts(path: String) -> [String: FrameCountEntry] {
        guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
            return [:]
        }
        var lines = content.split(separator: "\n", omittingEmptySubsequences: true)
        if lines.isEmpty || String(lines[0]) != frameCountHeader {
            return [:]
        }
        lines.removeFirst()
        var result: [String: FrameCountEntry] = [:]
        result.reserveCapacity(lines.count)
        for line in lines {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false)
            if fields.count != 4 {
                continue
            }
            guard let size = Int64(fields[1]), let modified = Int64(fields[2]), let frames = Int(fields[3]) else {
                continue
            }
            result[String(fields[0])] = FrameCountEntry(size: size, modified: modified, frames: frames)
        }
        return result
    }

    /// Writes the cache atomically, sorted by path.
    public static func saveFrameCounts(_ entries: [String: FrameCountEntry], path: String) {
        var text = frameCountHeader + "\n"
        for key in entries.keys.sorted() {
            if let e = entries[key] {
                text += "\(key)\t\(e.size)\t\(e.modified)\t\(e.frames)\n"
            }
        }
        try? text.write(toFile: path, atomically: true, encoding: .utf8)
    }

    /// Zero crossings on each side of the resampling kernel; the Blackman window stops the band at about -58 dB.
    static let sincHalfCrossings = 16
    /// Kernel table resolution: entries per zero crossing.
    static let sincStepsPerCrossing = 512
    /// Low-pass cutoff relative to the 8 kHz output Nyquist frequency (7.5 kHz).
    static let sincCutoffRatio: Float = 0.9375
    /// g(u) = sinc(u) · Blackman(u / K) for u in [0, K], sampled `sincStepsPerCrossing` times per zero crossing.
    static let sincTable: [Float] = {
        let total = sincHalfCrossings * sincStepsPerCrossing
        var table = [Float](repeating: 0.0, count: total + 1)
        table[0] = 1.0
        var i = 1
        while i <= total {
            let u = Float(i) / Float(sincStepsPerCrossing)
            let piU = Float.pi * u
            let z = u / Float(sincHalfCrossings)
            let window = 0.42 + 0.5 * cosf(Float.pi * z) + 0.08 * cosf(2.0 * Float.pi * z)
            table[i] = sinf(piU) / piU * window
            i += 1
        }
        return table
    }()

    /// Resamples to 16 kHz with a Blackman-windowed sinc low-pass (7.5 kHz cutoff), so content above the output
    /// Nyquist frequency is removed instead of aliasing into the speech band. Each output sample is normalized by its
    /// kernel weights, so the DC gain is exactly 1. 16 kHz input is returned unchanged.
    public static func resampleTo16k(pcmData: [Float], sampleRate: Int) -> [Float] {
        if sampleRate == 16000 || pcmData.isEmpty {
            return pcmData
        }
        let ratio = Float(sampleRate) / 16000.0
        let outCount = Int(Float(pcmData.count) / ratio)
        if outCount <= 0 {
            return []
        }
        let cutoff = sincCutoffRatio / max(1.0, ratio)
        let radius = Float(sincHalfCrossings) / cutoff
        let tableScale = cutoff * Float(sincStepsPerCrossing)
        let tableLimit = sincHalfCrossings * sincStepsPerCrossing
        let inCount = pcmData.count
        var out = [Float](repeating: 0.0, count: outCount)
        pcmData.withUnsafeBufferPointer { srcBuf in
            sincTable.withUnsafeBufferPointer { tblBuf in
                let src = srcBuf.baseAddress!
                let tbl = tblBuf.baseAddress!
                var m = 0
                while m < outCount {
                    let center = Float(m) * ratio
                    let kStart = max(0, Int(ceilf(center - radius)))
                    let kEnd = min(inCount - 1, Int(floorf(center + radius)))
                    var acc: Float = 0.0
                    var wSum: Float = 0.0
                    var k = kStart
                    while k <= kEnd {
                        let idx = Int(abs(Float(k) - center) * tableScale)
                        if idx <= tableLimit {
                            let w = tbl[idx]
                            acc += src[k] * w
                            wSum += w
                        }
                        k += 1
                    }
                    if 1e-12 < wSum {
                        out[m] = acc / wSum
                    }
                    m += 1
                }
            }
        }
        return out
    }

    /// Offline feature extraction: the gain is fixed from the RMS of `rmsSampleCount` samples starting at `rmsOffset`
    /// (the whole clip by default), then every hop is pushed through `StreamingFeatureFrontEnd`.
    public static func extractFeaturesFromPCM(pcmData: [Float], rmsSampleCount: Int? = nil, rmsOffset: Int = 0) -> [[Float]] {
        let totalSamples = pcmData.count
        if totalSamples < 400 {
            return []
        }

        let rmsStart = min(max(0, rmsOffset), totalSamples - 1)
        let rmsCount = min(totalSamples - rmsStart, max(1, rmsSampleCount ?? (totalSamples - rmsStart)))
        var sumSquares: Float = 0.0
        var rIdx = rmsStart
        while rIdx < rmsStart + rmsCount {
            sumSquares += pcmData[rIdx] * pcmData[rIdx]
            rIdx += 1
        }
        let rms = sqrtf(sumSquares / Float(rmsCount))
        let front = StreamingFeatureFrontEnd()
        front.setGain(StreamingFeatureFrontEnd.gainForRMS(rms))
        front.beginUtterance()

        let frameSize = front.frameSize
        let hopSize = front.hopSize
        var out: [[Float]] = []
        var offset = 0
        pcmData.withUnsafeBufferPointer { buf in
            let base = buf.baseAddress!
            while (offset + frameSize) <= totalSamples {
                if let stacked = front.pushRawFrame(pcmPtr: base.advanced(by: offset), count: frameSize) {
                    out.append(Array(stacked))
                }
                offset += hopSize
            }
        }
        if let last = front.flush() {
            out.append(Array(last))
        }
        return out
    }
}
