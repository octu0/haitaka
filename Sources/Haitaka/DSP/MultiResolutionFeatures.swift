import Foundation

/// Which per-hop features `StreamingFeatureFrontEnd` computes.
public enum FeatureFrontEndKind: String, Sendable {
    /// 20 ms mel (100 Hz ... 8 kHz) with the voice-band equalizer, clipped to [0, 1] over 43 dB.
    case standard
    /// Multi-resolution: a 20 ms full-band mel (50 Hz ... 8 kHz, no equalizer, 80 dB with a soft upper knee), plus a
    /// 50 ms low-band mel (50 ... 2400 Hz) and four periodicity features from the same 800 samples, which end at the
    /// same sample as the 20 ms window (no extra lookahead).
    case multiResolution = "multires"

    /// Chosen per process with `HAITAKA_FRONTEND=multires`; weights record it (`HawkWeights.frontEnd`).
    public static let current: FeatureFrontEndKind = {
        if ProcessInfo.processInfo.environment["HAITAKA_FRONTEND"] == "multires" {
            return .multiResolution
        }
        return .standard
    }()
}

/// Triangular mel filters over one FFT size and band, as contiguous bin ranges.
public struct MelBank: Sendable {
    public let channels: Int
    let binStart: [Int]
    let binCount: [Int]
    let weightOffset: [Int]
    let weights: [Float]

    public init(fftSize: Int, channels: Int, fMin: Float, fMax: Float, sampleRate: Float) {
        self.channels = channels
        let melMin = 2595.0 * log10(1.0 + (fMin / 700.0))
        let melMax = 2595.0 * log10(1.0 + (fMax / 700.0))
        let step = (melMax - melMin) / Float(channels + 1)
        var points = [Float](repeating: 0.0, count: channels + 2)
        var i = 0
        while i <= channels + 1 {
            points[i] = 700.0 * (pow(10.0, (melMin + Float(i) * step) / 2595.0) - 1.0)
            i += 1
        }
        var starts = [Int](repeating: 0, count: channels)
        var counts = [Int](repeating: 0, count: channels)
        var offsets = [Int](repeating: 0, count: channels)
        var flat: [Float] = []
        var ch = 0
        while ch < channels {
            let left = points[ch]
            let center = points[ch + 1]
            let right = points[ch + 2]
            offsets[ch] = flat.count
            var first = -1
            var k = 0
            while k < fftSize / 2 {
                let freq = (Float(k) * sampleRate) / Float(fftSize)
                var w: Float = -1.0
                if left <= freq && freq <= center {
                    w = (freq - left) / (center - left)
                }
                if center < freq && freq <= right {
                    w = (right - freq) / (right - center)
                }
                if 0.0 <= w {
                    if first < 0 {
                        first = k
                    }
                    flat.append(w)
                }
                k += 1
            }
            starts[ch] = max(0, first)
            counts[ch] = flat.count - offsets[ch]
            ch += 1
        }
        binStart = starts
        binCount = counts
        weightOffset = offsets
        weights = flat
    }

    /// Natural-log mel energies of `power` into `out[0..<channels]`, each floored at `MultiResolution.logFloor`.
    @inline(__always)
    func logEnergies(power: UnsafePointer<Float>, out: UnsafeMutablePointer<Float>) {
        weights.withUnsafeBufferPointer { wBuf in
            let w = wBuf.baseAddress!
            var ch = 0
            while ch < channels {
                var sum: Float = 1e-9
                let base = binStart[ch]
                let off = weightOffset[ch]
                var i = 0
                while i < binCount[ch] {
                    sum += power[base + i] * w[off + i]
                    i += 1
                }
                out[ch] = logf(sum)
                ch += 1
            }
        }
    }
}

/// Feature extraction of the multi-resolution front end for one 10 ms hop.
public final class MultiResolution: @unchecked Sendable {
    public static let shortChannels = 64
    public static let longChannels = 28
    public static let periodicityCount = 4
    /// Per-hop auxiliary features: the 50 ms low-band mel and the periodicity features.
    public static let auxTapDim = longChannels + periodicityCount
    public static let longWindow = 800
    public static let longFFT = 1024
    /// Natural-log floor: 80 dB below 1.
    public static let logFloor: Float = -18.42

    /// Maps a natural-log energy over 80 dB to about [-1, 1], compressing values above 1 smoothly to below 1.5.
    @inline(__always)
    public static func compress(_ logEnergy: Float) -> Float {
        var x = logEnergy
        if x < logFloor {
            x = logFloor
        }
        let scaled = (x - (logFloor * 0.5)) / (-logFloor * 0.5)
        if 1.0 < scaled {
            return 1.0 + 0.5 * tanhf((scaled - 1.0) * 2.0)
        }
        return scaled
    }

    let shortFFT: FFT
    let longFFT: FFT
    let shortBank: MelBank
    let longBank: MelBank
    let shortWindow: [Float]
    let longWindowTable: [Float]
    var real: [Float]
    var imag: [Float]
    var power: [Float]
    var logs: [Float]

    public init(sampleRate: Int = 16000, frameSize: Int = 320) {
        let sr = Float(sampleRate)
        shortFFT = FFT(size: 512)
        longFFT = FFT(size: Self.longFFT)
        shortBank = MelBank(fftSize: 512, channels: Self.shortChannels, fMin: 50.0, fMax: sr / 2.0, sampleRate: sr)
        longBank = MelBank(fftSize: Self.longFFT, channels: Self.longChannels, fMin: 50.0, fMax: 2400.0, sampleRate: sr)
        func hamming(_ n: Int) -> [Float] {
            var t = [Float](repeating: 0.0, count: n)
            let factor = (2.0 * Float.pi) / Float(n - 1)
            var i = 0
            while i < n {
                t[i] = 0.54 - (0.46 * cos(Float(i) * factor))
                i += 1
            }
            return t
        }
        shortWindow = hamming(frameSize)
        longWindowTable = hamming(Self.longWindow)
        real = [Float](repeating: 0.0, count: Self.longFFT)
        imag = [Float](repeating: 0.0, count: Self.longFFT)
        power = [Float](repeating: 0.0, count: Self.longFFT / 2 + 1)
        logs = [Float](repeating: 0.0, count: Self.shortChannels)
    }

    /// Power spectrum of `count` windowed samples zero-padded to the FFT size into `power`.
    private func spectrum(_ x: UnsafePointer<Float>, count: Int, window: [Float], fft: FFT) {
        let n = fft.size
        var i = 0
        while i < count {
            real[i] = x[i] * window[i]
            imag[i] = 0.0
            i += 1
        }
        while i < n {
            real[i] = 0.0
            imag[i] = 0.0
            i += 1
        }
        real.withUnsafeMutableBufferPointer { r in
            imag.withUnsafeMutableBufferPointer { im in
                power.withUnsafeMutableBufferPointer { p in
                    fft.forward(real: r.baseAddress!, imag: im.baseAddress!)
                    fft.computePowerSpectrum(real: r.baseAddress!, imag: im.baseAddress!, powerSpectrum: p.baseAddress!, halfSize: n / 2)
                }
            }
        }
    }

    /// The 20 ms full-band mel of the pre-emphasized frame `short` (`frameSize` samples) into `mel[0..<64]`, and the
    /// 50 ms auxiliary features of the pre-emphasized `longPreemph` and the raw `longRaw` (800 samples each, ending
    /// where `short` ends) into `aux[0..<32]`.
    public func extract(short: UnsafePointer<Float>, longPreemph: UnsafePointer<Float>, longRaw: UnsafePointer<Float>,
                        mel: UnsafeMutablePointer<Float>, aux: UnsafeMutablePointer<Float>) {
        spectrum(short, count: shortWindow.count, window: shortWindow, fft: shortFFT)
        var low: Float = 1e-9
        var high: Float = 1e-9
        var k = 0
        while k < 256 {
            if k < 32 {
                low += power[k]
            }
            if 32 <= k {
                high += power[k]
            }
            k += 1
        }
        let tilt = logf(low / high) / 10.0
        logs.withUnsafeMutableBufferPointer { l in
            power.withUnsafeBufferPointer { p in
                shortBank.logEnergies(power: p.baseAddress!, out: l.baseAddress!)
            }
        }
        var c = 0
        while c < Self.shortChannels {
            mel[c] = Self.compress(logs[c])
            c += 1
        }

        spectrum(longPreemph, count: Self.longWindow, window: longWindowTable, fft: longFFT)
        logs.withUnsafeMutableBufferPointer { l in
            power.withUnsafeBufferPointer { p in
                longBank.logEnergies(power: p.baseAddress!, out: l.baseAddress!)
            }
        }
        c = 0
        while c < Self.longChannels {
            aux[c] = Self.compress(logs[c])
            c += 1
        }
        // Harmonic comb: mean absolute second difference of the 50 ms log power over 80 ... 1500 Hz (bins 5 ... 96).
        var comb: Float = 0.0
        k = 6
        while k < 96 {
            let a = logf(power[k - 1] + 1e-9)
            let b = logf(power[k] + 1e-9)
            let d = logf(power[k + 1] + 1e-9)
            comb += abs(a - (2.0 * b) + d)
            k += 1
        }
        comb = comb / 90.0 / 4.0
        let periodic = Self.periodicity(longRaw, count: Self.longWindow)
        aux[Self.longChannels] = periodic.voicing
        aux[Self.longChannels + 1] = periodic.logF0
        aux[Self.longChannels + 2] = comb
        aux[Self.longChannels + 3] = tilt
    }

    /// Peak normalized autocorrelation over lags 32 ... 266 (60 ... 500 Hz) with a 512-sample window on the mean-removed
    /// samples, and log2(F0 / 180 Hz) / 1.5 when the peak is above 0.25 (0 otherwise).
    public static func periodicity(_ x: UnsafePointer<Float>, count: Int) -> (voicing: Float, logF0: Float) {
        let window = 512
        let maxLag = 266
        if count < window + maxLag {
            return (0.0, 0.0)
        }
        var mean: Float = 0.0
        var i = 0
        while i < count {
            mean += x[i]
            i += 1
        }
        mean /= Float(count)
        let start = count - window - maxLag
        var r0: Float = 0.0
        i = 0
        while i < window {
            let d = x[start + maxLag + i] - mean
            r0 += d * d
            i += 1
        }
        if r0 <= 1e-10 {
            return (0.0, 0.0)
        }
        var scores = [Float](repeating: 0.0, count: maxLag + 1)
        var best: Float = 0.0
        var lag = 32
        while lag <= maxLag {
            var corr: Float = 0.0
            var energy: Float = 0.0
            var k = 0
            while k < window {
                let a = x[start + maxLag + k] - mean
                let b = x[start + maxLag + k - lag] - mean
                corr += a * b
                energy += b * b
                k += 1
            }
            let r = corr / sqrtf(r0 * max(1e-10, energy))
            scores[lag] = r
            if best < r {
                best = r
            }
            lag += 1
        }
        // The shortest lag at a local peak close to the best, so multiples of the period do not win.
        var bestLag = 0
        lag = 33
        while lag < maxLag && bestLag == 0 {
            if best * 0.95 <= scores[lag] && scores[lag - 1] <= scores[lag] && scores[lag + 1] <= scores[lag] {
                bestLag = lag
            }
            lag += 1
        }
        if 1.0 < best {
            best = 1.0
        }
        var logF0: Float = 0.0
        if 0.25 < best && 0 < bestLag {
            logF0 = log2f((16000.0 / Float(bestLag)) / 180.0) / 1.5
        }
        return (best, logF0)
    }
}
