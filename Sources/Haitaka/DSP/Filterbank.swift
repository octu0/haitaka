import Foundation

public struct Filterbank: Sendable {
    /// `HAITAKA_FRONTEND=wide`: no voice-band equalizer (no VAD, LPC or formant boost) and log mel energies over
    /// 80 dB (8 decades, scaled to about -1 ... 1 with no upper clip) instead of [0, 1] over 43 dB.
    public static let wideRange = ProcessInfo.processInfo.environment["HAITAKA_FRONTEND"] == "wide"
    /// Wide range: natural-log floor (80 dB below 1) and scale.
    static let wideFloor: Float = -18.42
    public let config: DSPConfig
    private let fft: FFT
    private let vad: VAD
    private let lpc: LPC
    private let durandKerner: DurandKernerSolver
    private let formantExtractor: FormantExtractor
    
    // Per-channel contiguous bin ranges in SoA form (start bin, bin count, flat weights).
    private let melBinStart: [Int]
    private let melBinCount: [Int]
    private let melWeightOffset: [Int]
    private let melWeightsFlat: [Float]
    
    public init(config: DSPConfig = DSPConfig()) {
        self.config = config
        self.fft = FFT(size: 512)
        self.vad = VAD(config: config)
        self.lpc = LPC(config: config)
        self.durandKerner = DurandKernerSolver()
        self.formantExtractor = FormantExtractor(sampleRate: Float(config.sampleRate))
        
        var weights: [[(bin: Int, weight: Float)]] = []
        let numChannels = config.melChannels
        let fftSize = 512
        let halfFft = fftSize / 2
        let fMin: Float = 100.0
        let fMax: Float = Float(config.sampleRate) / 2.0
        
        let melMin = 2595.0 * log10(1.0 + (fMin / 700.0))
        let melMax = 2595.0 * log10(1.0 + (fMax / 700.0))
        let melStep = (melMax - melMin) / Float(numChannels + 1)
        
        var melPoints = [Float](repeating: 0.0, count: numChannels + 2)
        var i = 0
        while i <= (numChannels + 1) {
            let mel = melMin + (Float(i) * melStep)
            melPoints[i] = 700.0 * (pow(10.0, mel / 2595.0) - 1.0)
            i += 1
        }
        
        var ch = 1
        while ch <= numChannels {
            let leftFreq = melPoints[ch - 1]
            let centerFreq = melPoints[ch]
            let rightFreq = melPoints[ch + 1]
            
            var channelWeights: [(bin: Int, weight: Float)] = []
            var k = 0
            while k < halfFft {
                let freq = (Float(k) * Float(config.sampleRate)) / Float(fftSize)
                if leftFreq <= freq && freq <= centerFreq {
                    let w = (freq - leftFreq) / (centerFreq - leftFreq)
                    channelWeights.append((bin: k, weight: w))
                }
                if centerFreq < freq && freq <= rightFreq {
                    let w = (rightFreq - freq) / (rightFreq - centerFreq)
                    channelWeights.append((bin: k, weight: w))
                }
                k += 1
            }
            weights.append(channelWeights)
            ch += 1
        }

        // Convert AoS weights to SoA. Each channel's bins are contiguous because frequency increases monotonically.
        var binStarts = [Int](repeating: 0, count: numChannels)
        var binCounts = [Int](repeating: 0, count: numChannels)
        var weightOffsets = [Int](repeating: 0, count: numChannels)
        var flatWeights: [Float] = []
        var wc = 0
        while wc < numChannels {
            let list = weights[wc]
            weightOffsets[wc] = flatWeights.count
            binCounts[wc] = list.count
            if 0 < list.count {
                binStarts[wc] = list[0].bin
                var wi = 0
                while wi < list.count {
                    flatWeights.append(list[wi].weight)
                    wi += 1
                }
            }
            wc += 1
        }
        self.melBinStart = binStarts
        self.melBinCount = binCounts
        self.melWeightOffset = weightOffsets
        self.melWeightsFlat = flatWeights
    }
    
    /// Window -> FFT -> formant EQ (speech frames only) -> mel -> clip to [0, 1]; `config.melChannels` values.
    /// Updates the internal VAD noise floor. Returns a copy of `workspace.featureBuffer`.
    @discardableResult
    @inline(__always)
    public func extractFeatures(
        pcmPtr: UnsafePointer<Float>,
        count: Int,
        workspace: DSPWorkspace
    ) -> [Float] {
        let fftReal = workspace.fftReal.withUnsafeMutableBufferPointer { $0.baseAddress! }
        let fftImag = workspace.fftImag.withUnsafeMutableBufferPointer { $0.baseAddress! }
        let powerSpec = workspace.powerSpectrum.withUnsafeMutableBufferPointer { $0.baseAddress! }
        let winTable = workspace.hammingWindow.withUnsafeBufferPointer { $0.baseAddress! }
        let melEnergies = workspace.melEnergies.withUnsafeMutableBufferPointer { $0.baseAddress! }
        let featureBuf = workspace.featureBuffer.withUnsafeMutableBufferPointer { $0.baseAddress! }
        
        let fftSize = 512
        var winCount = count
        if fftSize < winCount {
            winCount = fftSize
        }
        
        // Hamming window and zero padding
        var i = 0
        let winLimit = winCount - (winCount % 8)
        while i < winLimit {
            let p = SIMD8<Float>(
                pcmPtr[i+0], pcmPtr[i+1], pcmPtr[i+2], pcmPtr[i+3],
                pcmPtr[i+4], pcmPtr[i+5], pcmPtr[i+6], pcmPtr[i+7]
            )
            let w = SIMD8<Float>(
                winTable[i+0], winTable[i+1], winTable[i+2], winTable[i+3],
                winTable[i+4], winTable[i+5], winTable[i+6], winTable[i+7]
            )
            let v = p * w
            var lane = 0
            while lane < 8 {
                fftReal[i+lane] = v[lane]
                fftImag[i+lane] = 0.0
                lane += 1
            }
            i += 8
        }
        while i < winCount {
            fftReal[i] = pcmPtr[i] * winTable[i]
            fftImag[i] = 0.0
            i += 1
        }
        while i < fftSize {
            fftReal[i] = 0.0
            fftImag[i] = 0.0
            i += 1
        }
        
        fft.forward(real: fftReal, imag: fftImag)
        
        // Power spectrum (256 bins)
        fft.computePowerSpectrum(real: fftReal, imag: fftImag, powerSpectrum: powerSpec, halfSize: 256)
        
        // Formant-adaptive spectral equalizer (VAD + LPC + Durand-Kerner)
        var speech = false
        if Self.wideRange != true {
            speech = vad.processFrame(ptr: pcmPtr, count: winCount, workspace: workspace).isSpeech
        }
        if speech {
            let lpcSuccess = lpc.computeCoefficients(ptr: pcmPtr, count: winCount, workspace: workspace)
            var formantRes = FormantResult(f1: 0.0, f2: 0.0, f3: 0.0, b1: 0.0, b2: 0.0, b3: 0.0, count: 0)
            if lpcSuccess {
                workspace.lpcCoeffs.withUnsafeBufferPointer { cPtr in
                    if durandKerner.solve(coefficients: cPtr.baseAddress!, order: config.lpcOrder, workspace: workspace) {
                        workspace.durandKernerCurr.withUnsafeBufferPointer { rPtr in
                            formantRes = formantExtractor.extractFormants(roots: rPtr.baseAddress!, count: config.lpcOrder)
                        }
                    }
                }
            }

            let sRate = Float(config.sampleRate)
            var k = 0
            while k < 256 {
                let freq = (Float(k) * sRate) / 512.0
                var gain: Float = 1.0

                if freq < 200.0 || 4000.0 < freq {
                    gain = 0.2 // attenuate outside the voice band (low-frequency hum, high-frequency noise)
                } else {
                    gain = 1.0 // voice band 200-4000 Hz
                    if 0 < formantRes.count {
                        // Boost around F1
                        if 0.0 < formantRes.f1 {
                            let w1 = max(80.0, formantRes.b1 * 0.5)
                            let diff1 = abs(freq - formantRes.f1)
                            if diff1 <= w1 {
                                let peakGain = 1.0 + (1.5 * (1.0 - (diff1 / w1)))
                                if gain < peakGain { gain = peakGain }
                            }
                        }
                        // Boost around F2
                        if 0.0 < formantRes.f2 {
                            let w2 = max(80.0, formantRes.b2 * 0.5)
                            let diff2 = abs(freq - formantRes.f2)
                            if diff2 <= w2 {
                                let peakGain = 1.0 + (1.5 * (1.0 - (diff2 / w2)))
                                if gain < peakGain { gain = peakGain }
                            }
                        }
                        // Boost around F3
                        if 0.0 < formantRes.f3 {
                            let w3 = max(80.0, formantRes.b3 * 0.5)
                            let diff3 = abs(freq - formantRes.f3)
                            if diff3 <= w3 {
                                let peakGain = 1.0 + (1.5 * (1.0 - (diff3 / w3)))
                                if gain < peakGain { gain = peakGain }
                            }
                        }
                    }
                }

                powerSpec[k] = max(1e-12, powerSpec[k] * gain)
                k += 1
            }
        }
        
        // Mel energies. Bins are contiguous, so powerSpec and weights advance together.
        // Keep the sequential summation order: SIMD would change rounding and the features.
        melWeightsFlat.withUnsafeBufferPointer { wBuf in
            let flatW = wBuf.baseAddress!
            var ch = 0
            while ch < config.melChannels {
                let binBase = melBinStart[ch]
                let wBase = melWeightOffset[ch]
                let n = melBinCount[ch]
                var sumEnergy: Float = 1e-6
                if Self.wideRange {
                    sumEnergy = 1e-9
                }
                var idx = 0
                while idx < n {
                    sumEnergy += powerSpec[binBase + idx] * flatW[wBase + idx]
                    idx += 1
                }
                melEnergies[ch] = log(sumEnergy)
                ch += 1
            }
        }
        
        if Self.wideRange {
            var ch = 0
            while ch < config.melChannels {
                featureBuf[ch] = (max(melEnergies[ch], Self.wideFloor) - Self.wideFloor * 0.5) / (-Self.wideFloor * 0.5)
                ch += 1
            }
            return Array(workspace.featureBuffer)
        }
        // Clip mel energies to [0, 1]
        var ch = 0
        while ch < config.melChannels {
            let rawE = melEnergies[ch]
            let normE = (rawE + 10.0) / 10.0
            var c = normE
            if normE < 0.0 {
                c = 0.0
            }
            if 1.0 < c {
                c = 1.0
            }
            featureBuf[ch] = c
            ch += 1
        }
        
        return Array(workspace.featureBuffer)
    }
}
