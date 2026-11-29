import Foundation

/// One clip of a noise bank: samples held in memory, or the 16-bit samples of a 16 kHz mono WAV mapped from its file.
/// A mapped clip takes no memory of its own: the OS reads its pages from the file when they are touched and can drop
/// them again without swapping.
public struct NoiseClip: @unchecked Sendable {
    private let floats: [Float]
    private let mapped: Data?
    private let byteOffset: Int
    public let count: Int

    public init(floats: [Float]) {
        self.floats = floats
        self.mapped = nil
        self.byteOffset = 0
        self.count = floats.count
    }

    /// Maps a 16 kHz mono 16-bit PCM WAV. nil for any other format or an unreadable file. Only the RIFF chunk headers
    /// are read here; the samples stay in the file until used.
    public init?(mappedWavAt path: String) {
        let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        guard let data = try? Data(contentsOf: url, options: .alwaysMapped) else {
            return nil
        }
        guard let layout = Self.pcm16MonoLayout(data) else {
            return nil
        }
        self.floats = []
        self.mapped = data
        self.byteOffset = layout.offset
        self.count = layout.samples
    }

    /// Offset and sample count of the data chunk of a 16 kHz mono 16-bit PCM WAV, walking the chunk headers.
    static func pcm16MonoLayout(_ data: Data) -> (offset: Int, samples: Int)? {
        return data.withUnsafeBytes { raw -> (offset: Int, samples: Int)? in
            let n = raw.count
            func u32(_ o: Int) -> Int {
                return Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self)))
            }
            func u16(_ o: Int) -> Int {
                return Int(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt16.self)))
            }
            func tag(_ o: Int, _ text: String) -> Bool {
                let bytes = Array(text.utf8)
                var k = 0
                while k < 4 {
                    if raw[o + k] != bytes[k] {
                        return false
                    }
                    k += 1
                }
                return true
            }
            if n < 12 || tag(0, "RIFF") != true || tag(8, "WAVE") != true {
                return nil
            }
            var formatOK = false
            var offset = 12
            while offset + 8 <= n {
                let size = u32(offset + 4)
                if tag(offset, "fmt ") && 16 <= size && offset + 8 + 16 <= n {
                    let code = u16(offset + 8)
                    formatOK = code == 1 && u16(offset + 10) == 1 && u32(offset + 12) == 16000 && u16(offset + 22) == 16
                }
                if tag(offset, "data") {
                    if formatOK != true {
                        return nil
                    }
                    let body = offset + 8
                    return (body, max(0, min(size, n - body)) / 2)
                }
                offset += 8 + size + (size & 1)
            }
            return nil
        }
    }

    /// `n` samples starting at `offset`, wrapping around the end of the clip.
    public func wrapped(from offset: Int, count n: Int) -> [Float] {
        var out = [Float](repeating: 0.0, count: max(0, n))
        if count <= 0 || n <= 0 {
            return out
        }
        var j = offset % count
        if let data = mapped {
            let scale: Float = 1.0 / 32768.0
            let base = byteOffset
            data.withUnsafeBytes { raw in
                var i = 0
                while i < n {
                    let bits = raw.loadUnaligned(fromByteOffset: base + j * 2, as: UInt16.self)
                    out[i] = Float(Int16(bitPattern: UInt16(littleEndian: bits))) * scale
                    j += 1
                    if count <= j {
                        j = 0
                    }
                    i += 1
                }
            }
            return out
        }
        var i = 0
        while i < n {
            out[i] = floats[j]
            j += 1
            if count <= j {
                j = 0
            }
            i += 1
        }
        return out
    }

    /// Every sample.
    public func samples() -> [Float] {
        if mapped == nil {
            return floats
        }
        return wrapped(from: 0, count: count)
    }
}

/// Bank of interfering audio mixed into utterances during training while the label stays the utterance's own text.
///
/// Clips from a JSONL manifest (`{"path": ...}`) are held as 16 kHz mono PCM. A clean recording (its quietest frames
/// `cleanFloorDB` or more below its voiced frames: TTS, read speech) gets noise with probability `probability`, a
/// recording that already carries background sound (streams, videos) with `recordedProbability`. Then a target SNR is drawn from `snrRange` and one random clip is added so the utterance reaches it. The SNR is measured
/// on the voiced frames (pauses do not lower the reference), and the noise already in the utterance counts toward it:
/// a clean recording gets the whole amount, a stream that already carries game audio gets only what is missing, and an
/// utterance already noisier than the target is left as it is.
/// Background noise (game audio, BGM, sound effects) is tiled over the whole utterance. Read-aloud bot voices
/// (`voice`) are placed once at a random position, as a bot reads a comment over the streamer.
public final class NoiseBank: @unchecked Sendable {
    public enum Placement: Sendable {
        /// The clip starts at a random offset and repeats to cover the utterance.
        case tiled
        /// The clip is added once at a random position; it may run past either end of the utterance.
        case once
    }

    public static let sampleRate = 16000
    /// Probability that a clean recording gets noise, and that a recording with its own background sound does.
    public static let probability: Double = 0.7
    public static let recordedProbability: Double = 0.25
    /// Voiced-to-floor ratio in dB from which a recording counts as clean.
    public static let cleanFloorDB: Float = 40.0
    /// Target SNR range in dB over the voiced frames, sampled uniformly.
    public static let snrRange: ClosedRange<Float> = 3.0...20.0
    /// Levels are measured on frames of this many samples (20 ms).
    public static let levelFrame = 320
    /// Frames within this ratio of the 95th-percentile frame energy (-10 dB) count as voiced.
    public static let voicedRatio: Float = 0.1
    /// The quietest fraction of frames gives the noise already in the utterance.
    public static let floorFraction: Float = 0.1
    /// Bot voices are as loud as the streamer or a little quieter.
    public static let voiceProbability: Double = 0.3
    public static let voiceSNRRange: ClosedRange<Float> = 0.0...10.0

    private let clips: [NoiseClip]
    public let probability: Double
    public let recordedProbability: Double
    public let snrRange: ClosedRange<Float>
    public let placement: Placement

    public var count: Int {
        return clips.count
    }

    public var totalSeconds: Double {
        var n = 0
        for clip in clips {
            n += clip.count
        }
        return Double(n) / Double(Self.sampleRate)
    }

    /// `clips` are 16 kHz mono PCM. Empty clips are dropped.
    public convenience init(clips: [[Float]], probability: Double = NoiseBank.probability,
                            recordedProbability: Double = NoiseBank.recordedProbability,
                            snrRange: ClosedRange<Float> = NoiseBank.snrRange, placement: Placement = .tiled) {
        self.init(noiseClips: clips.map { NoiseClip(floats: $0) }, probability: probability,
                  recordedProbability: recordedProbability, snrRange: snrRange, placement: placement)
    }

    /// Empty clips are dropped.
    public init(noiseClips: [NoiseClip], probability: Double = NoiseBank.probability,
                recordedProbability: Double = NoiseBank.recordedProbability,
                snrRange: ClosedRange<Float> = NoiseBank.snrRange, placement: Placement = .tiled) {
        self.clips = noiseClips.filter { 0 < $0.count }
        self.probability = probability
        self.recordedProbability = recordedProbability
        self.snrRange = snrRange
        self.placement = placement
    }

    /// A bank of read-aloud bot voices: placed once at `voiceSNRRange` with `voiceProbability`.
    public static func voice(clips: [[Float]]) -> NoiseBank {
        return NoiseBank(clips: clips, probability: voiceProbability, recordedProbability: voiceProbability,
                         snrRange: voiceSNRRange, placement: .once)
    }

    /// Loads the WAV files listed in a JSONL manifest (`path` key), resampled to 16 kHz. Unreadable files are skipped.
    public static func loadClips(manifestPath: String) throws -> [[Float]] {
        let content = try String(contentsOfFile: manifestPath, encoding: .utf8)
        var clips: [[Float]] = []
        for line in content.split(separator: "\n") {
            guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                  let path = obj["path"] as? String else {
                continue
            }
            guard let wav = SpeechDataset.loadWavFile(path: path) else {
                continue
            }
            let pcm = SpeechDataset.resampleTo16k(pcmData: wav.pcmData, sampleRate: wav.sampleRate)
            if pcm.isEmpty != true {
                clips.append(pcm)
            }
        }
        return clips
    }

    /// Loads the clips of a JSONL manifest (`path` key): 16 kHz mono 16-bit WAVs are mapped from their files, other files
    /// are decoded and resampled into memory. Unreadable files are skipped.
    public static func loadNoiseClips(manifestPath: String) throws -> [NoiseClip] {
        let content = try String(contentsOfFile: manifestPath, encoding: .utf8)
        var clips: [NoiseClip] = []
        for line in content.split(separator: "\n") {
            guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                  let path = obj["path"] as? String else {
                continue
            }
            if let mapped = NoiseClip(mappedWavAt: path) {
                clips.append(mapped)
                continue
            }
            guard let wav = SpeechDataset.loadWavFile(path: path) else {
                continue
            }
            let pcm = SpeechDataset.resampleTo16k(pcmData: wav.pcmData, sampleRate: wav.sampleRate)
            if pcm.isEmpty != true {
                clips.append(NoiseClip(floats: pcm))
            }
        }
        return clips
    }

    public convenience init(manifestPath: String) throws {
        self.init(noiseClips: try Self.loadNoiseClips(manifestPath: manifestPath))
    }

    /// Mixes noise into 16 kHz speech PCM. Returns the input unchanged when skipped by probability or when the speech is silent.
    public func mix(_ speech: [Float]) -> [Float] {
        var rng = SystemRandomNumberGenerator()
        return mix(speech, using: &rng)
    }

    public func mix<G: RandomNumberGenerator>(_ speech: [Float], using rng: inout G) -> [Float] {
        if clips.isEmpty || speech.isEmpty {
            return speech
        }
        let level = Self.levels(speech)
        var chance = recordedProbability
        if level.floor * powf(10.0, Self.cleanFloorDB / 10.0) <= level.voiced {
            chance = probability
        }
        if chance < Double.random(in: 0.0..<1.0, using: &rng) {
            return speech
        }
        let snrDB = Float.random(in: snrRange, using: &rng)
        let clip = clips[Int.random(in: 0..<clips.count, using: &rng)]
        if placement == .once {
            let start = Int.random(in: -(clip.count / 2)...max(-(clip.count / 2), speech.count - clip.count / 2), using: &rng)
            return Self.overlay(speech: speech, voice: clip.samples(), start: start, snrDB: snrDB)
        }
        let offset = Int.random(in: 0..<clip.count, using: &rng)
        let missing = level.voiced / powf(10.0, snrDB / 10.0) - level.floor
        if missing <= 0.0 {
            return speech
        }
        return Self.add(speech: speech, segment: clip.wrapped(from: offset, count: speech.count), power: missing)
    }

    /// Mean energy of the voiced frames and of the quietest frames (the noise floor already present).
    public static func levels(_ x: [Float]) -> (voiced: Float, floor: Float) {
        var energies: [Float] = []
        var start = 0
        while start < x.count {
            let end = min(x.count, start + levelFrame)
            var acc: Float = 0.0
            var i = start
            while i < end {
                acc += x[i] * x[i]
                i += 1
            }
            energies.append(acc / Float(end - start))
            start = end
        }
        if energies.isEmpty {
            return (0.0, 0.0)
        }
        let sorted = energies.sorted()
        let loud = sorted[min(sorted.count - 1, Int(Float(sorted.count - 1) * 0.95))]
        var voicedSum: Float = 0.0
        var voicedCount = 0
        for e in energies {
            if loud * voicedRatio <= e {
                voicedSum += e
                voicedCount += 1
            }
        }
        let floorCount = max(1, Int(Float(sorted.count) * floorFraction))
        var floorSum: Float = 0.0
        var i = 0
        while i < floorCount {
            floorSum += sorted[i]
            i += 1
        }
        return (voicedSum / Float(max(1, voicedCount)), floorSum / Float(floorCount))
    }

    /// Adds `voice` once, its first sample at `start` (negative starts cut its head, and its tail is cut at the end).
    /// The gain sets the voice's own RMS to speechRMS / 10^(SNR/20), so the SNR is the level while the voice sounds.
    public static func overlay(speech: [Float], voice: [Float], start: Int, snrDB: Float) -> [Float] {
        if voice.isEmpty || speech.isEmpty {
            return speech
        }
        let speechRMS = rms(speech)
        let voiceRMS = rms(voice)
        if speechRMS <= 1e-6 || voiceRMS <= 1e-6 {
            return speech
        }
        let gain = speechRMS / voiceRMS / powf(10.0, snrDB / 20.0)
        var out = speech
        var j = max(0, -start)
        while j < voice.count && start + j < out.count {
            out[start + j] += voice[j] * gain
            j += 1
        }
        return out
    }

    /// Deterministic mix at an SNR against the whole-utterance RMS. `noise` is read from `offset` and wraps around.
    public static func mix(speech: [Float], noise: [Float], offset: Int, snrDB: Float) -> [Float] {
        let speechRMS = rms(speech)
        if speechRMS <= 1e-6 {
            return speech
        }
        return add(speech: speech, noise: noise, offset: offset, power: speechRMS * speechRMS / powf(10.0, snrDB / 10.0))
    }

    /// Adds `noise`, read from `offset` and wrapped around, scaled to mean energy `power` over the utterance.
    public static func add(speech: [Float], noise: [Float], offset: Int, power: Float) -> [Float] {
        if noise.isEmpty || speech.isEmpty || power <= 0.0 {
            return speech
        }
        return add(speech: speech, segment: NoiseClip(floats: noise).wrapped(from: offset, count: speech.count), power: power)
    }

    /// Adds `segment` (as long as the speech), scaled to mean energy `power` over the utterance.
    static func add(speech: [Float], segment: [Float], power: Float) -> [Float] {
        if segment.count != speech.count || speech.isEmpty || power <= 0.0 {
            return speech
        }
        let noiseRMS = rms(segment)
        if noiseRMS <= 1e-6 {
            return speech
        }
        let gain = power.squareRoot() / noiseRMS
        var out = speech
        var i = 0
        while i < out.count {
            out[i] += segment[i] * gain
            i += 1
        }
        return out
    }

    static func rms(_ x: [Float]) -> Float {
        if x.isEmpty {
            return 0.0
        }
        var acc: Double = 0.0
        for v in x {
            acc += Double(v) * Double(v)
        }
        return Float((acc / Double(x.count)).squareRoot())
    }
}
