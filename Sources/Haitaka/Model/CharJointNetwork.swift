import Accelerate
import Foundation

/// CPU inference for the characters-from-sound model trained by `kanatext charjoint`: `MLXCharAdapter` (local
/// self-attention over the acoustic model's frames, character CTC) and the kanatext decoder that attends to the
/// adapter output, decoded together by joint CTC/attention beam search (Watanabe et al. 2017) with optional
/// character n-gram fusion. One call decodes one segment (the acoustic model's `listenFrames` output).
/// A model directory holds weights.safetensors (`adapter.*`, `decoder.*`), adapter_shape.json, decoder_shape.json and
/// vocabulary.json.
public final class CharJointNetwork: @unchecked Sendable {
    public struct Settings: Sendable {
        public var width = 4
        /// Decoder candidates scored by CTC per hypothesis and step.
        public var candidates = 8
        /// Weight of the CTC prefix score; the decoder gets the rest.
        public var ctcWeight: Float = 0.55
        /// Character n-gram LM fusion: weight of its log-probability and the bonus per character.
        public var lmWeight: Float = 0.2
        public var lengthBonus: Float = 1.5
        /// Frames pooled for the decoder and the scale of the sinusoidal positions added to them.
        public var framePool = 2
        public var positionScale: Float = 0.15

        public init() {}
    }

    struct AdapterLayer {
        var norm1: [Float]
        var wQ: [Float]
        var wK: [Float]
        var wV: [Float]
        var wO: [Float]
        var norm2: [Float]
        var wMLPGate: [Float]
        var wMLPUp: [Float]
        var wMLPDown: [Float]
    }

    /// Causal local self-attention over the text written so far, after decoder layer `after` (`MLXHawkAttentionLayer`
    /// with a single key/value head).
    struct DecoderAttention {
        var after: Int
        var norm1: [Float]
        var wQ: [Float]
        var wK: [Float]
        var wV: [Float]
        var wO: [Float]
        var norm2: [Float]
        var wMLPGate: [Float]
        var wMLPUp: [Float]
        var wMLPDown: [Float]
    }

    struct DecoderLayer {
        var norm1: [Float]
        var wGate: [Float]
        var wX: [Float]
        var convW: [Float]
        var convB: [Float]
        var wA: [Float]
        var bA: [Float]
        var wI: [Float]
        var bI: [Float]
        var logDecay: [Float]
        var wO: [Float]
        var norm2: [Float]
        var wMLPGate: [Float]
        var wMLPUp: [Float]
        var wMLPDown: [Float]
        var listenNorm: [Float]
        var listenQ: [Float]
        var listenK: [Float]
        var listenV: [Float]
        var listenO: [Float]
    }

    public let vocabulary: KanaTextVocabulary
    public let adapterShape: CharAdapterShape
    public let decoderShape: KanaTextShape
    public var settings = Settings()
    let wIn: [Float]
    let bIn: [Float]
    let adapterLayers: [AdapterLayer]
    let adapterNorm: [Float]
    let ctcOut: [Float]
    let ctcBias: [Float]
    let embedding: [Float]
    let decoderLayers: [DecoderLayer]
    let decoderAttention: [DecoderAttention]
    let decoderNorm: [Float]
    let wOut: [Float]
    let bOut: [Float]

    public enum Failure: Error {
        case missing(String)
    }

    public init(directory: String) throws {
        func json<T: Decodable>(_ name: String, _ type: T.Type) throws -> T {
            return try JSONDecoder().decode(type, from: Data(contentsOf: URL(fileURLWithPath: directory + "/" + name)))
        }
        vocabulary = try json("vocabulary.json", KanaTextVocabulary.self)
        adapterShape = try json("adapter_shape.json", CharAdapterShape.self)
        decoderShape = try json("decoder_shape.json", KanaTextShape.self)
        let tensors = try SafeTensors.read(from: URL(fileURLWithPath: directory + "/weights.safetensors")).tensors
        func t(_ name: String) throws -> [Float] {
            guard let v = tensors[name] else {
                throw Failure.missing(name)
            }
            return v.values
        }
        wIn = try t("adapter.wIn")
        bIn = try t("adapter.bIn")
        var adapter: [AdapterLayer] = []
        var i = 0
        while i < adapterShape.layers {
            let p = "adapter.layers.\(i)."
            adapter.append(AdapterLayer(norm1: try t(p + "norm1"), wQ: try t(p + "wQ"), wK: try t(p + "wK"), wV: try t(p + "wV"),
                                        wO: try t(p + "wO"), norm2: try t(p + "norm2"), wMLPGate: try t(p + "wMLPGate"),
                                        wMLPUp: try t(p + "wMLPUp"), wMLPDown: try t(p + "wMLPDown")))
            i += 1
        }
        adapterLayers = adapter
        adapterNorm = try t("adapter.finalNorm")
        ctcOut = try t("adapter.wOut")
        ctcBias = try t("adapter.bOut")
        embedding = try t("decoder.outputEmbedding")
        var decoder: [DecoderLayer] = []
        i = 0
        while i < decoderShape.decoderLayers {
            let p = "decoder.decoder.\(i)."
            let q = "decoder.listen.\(i)."
            let lambda = try t(p + "lambda")
            let logDecay = lambda.map { l -> Float in
                var logSigmoid = -log1pf(expf(-l))
                if l < 0.0 {
                    logSigmoid = l - log1pf(expf(l))
                }
                return HawkWeights.decayExponent * logSigmoid
            }
            decoder.append(DecoderLayer(norm1: try t(p + "norm1"), wGate: try t(p + "wGate"), wX: try t(p + "wX"), convW: try t(p + "convW"),
                                        convB: try t(p + "convB"), wA: try t(p + "wA"), bA: try t(p + "bA"), wI: try t(p + "wI"),
                                        bI: try t(p + "bI"), logDecay: logDecay, wO: try t(p + "wO"), norm2: try t(p + "norm2"),
                                        wMLPGate: try t(p + "wMLPGate"), wMLPUp: try t(p + "wMLPUp"), wMLPDown: try t(p + "wMLPDown"),
                                        listenNorm: try t(q + "norm"), listenQ: try t(q + "wQ"), listenK: try t(q + "wK"),
                                        listenV: try t(q + "wV"), listenO: try t(q + "wO")))
            i += 1
        }
        decoderLayers = decoder
        var attention: [DecoderAttention] = []
        for (b, after) in decoderShape.decoderAttentionAfter.enumerated() {
            let p = "decoder.decoderAttention.\(b)."
            attention.append(DecoderAttention(after: after, norm1: try t(p + "norm1"), wQ: try t(p + "wQ"), wK: try t(p + "wK"),
                                              wV: try t(p + "wV"), wO: try t(p + "wO"), norm2: try t(p + "norm2"),
                                              wMLPGate: try t(p + "wMLPGate"), wMLPUp: try t(p + "wMLPUp"), wMLPDown: try t(p + "wMLPDown")))
        }
        decoderAttention = attention
        decoderNorm = try t("decoder.decoderNorm")
        wOut = try t("decoder.wOut")
        bOut = try t("decoder.bOut")
    }

    /// Character n-gram LM over the output vocabulary from text files (one sentence per line). Lines are NFKC-folded
    /// (full-width brackets and digits become the vocabulary's half-width ones) and cut at characters outside the
    /// vocabulary, so no n-gram joins the text on both sides of a dropped character.
    public static func characterLM(paths: [String], vocabulary: KanaTextVocabulary) -> KanaNgramLM {
        var lines: [[Int]] = []
        for path in paths {
            let whole = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
            for line in whole.split(separator: "\n") {
                lines += characterLMLines(String(line), vocabulary: vocabulary)
            }
        }
        return KanaNgramLM(lines: lines, order: KanaNgramLM.defaultOrder, vocabularySize: vocabulary.output.count)
    }

    /// One text line as LM lines: NFKC-folded, split at characters outside the vocabulary.
    public static func characterLMLines(_ text: String, vocabulary: KanaTextVocabulary) -> [[Int]] {
        var out: [[Int]] = []
        var current: [Int] = []
        for id in vocabulary.encodeOutput(text.precomposedStringWithCompatibilityMapping) {
            if id == KanaTextVocabulary.unknown {
                if current.isEmpty != true {
                    out.append(current)
                }
                current = []
                continue
            }
            current.append(id)
        }
        if current.isEmpty != true {
            out.append(current)
        }
        return out
    }

    // MARK: - Adapter

    /// Adapter output [T, modelDim] (normalized) and CTC log-probabilities [T, V] for listen frames [T, inputDim].
    func adapter(_ frames: [Float], count: Int) -> (hidden: [Float], ctc: [Float]) {
        let s = adapterShape
        let d = s.modelDim
        let hd = d / s.heads
        let half = hd / 2
        var x = [Float](repeating: 0.0, count: count * d)
        var r = 0
        while r < count {
            var c = 0
            while c < d {
                x[r * d + c] = bIn[c]
                c += 1
            }
            r += 1
        }
        HawkNetwork.gemm(frames, wIn, &x, m: count, n: d, k: s.inputDim, beta: 1.0)
        var cosines = [Float](repeating: 0.0, count: count * half)
        var sines = [Float](repeating: 0.0, count: count * half)
        r = 0
        while r < count {
            var i = 0
            while i < half {
                let angle = Double(HawkAttentionLayerWeights.rotaryAngle(position: r, pair: i, headDim: hd))
                cosines[r * half + i] = Float(cos(angle))
                sines[r * half + i] = Float(sin(angle))
                i += 1
            }
            r += 1
        }
        func rotate(_ buf: inout [Float]) {
            var row = 0
            while row < count {
                var h = 0
                while h < s.heads {
                    let base = row * d + h * hd
                    var i = 0
                    while i < half {
                        let x1 = buf[base + i]
                        let x2 = buf[base + half + i]
                        let c = cosines[row * half + i]
                        let sn = sines[row * half + i]
                        buf[base + i] = x1 * c - x2 * sn
                        buf[base + half + i] = x1 * sn + x2 * c
                        i += 1
                    }
                    h += 1
                }
                row += 1
            }
        }
        var normed = [Float](repeating: 0.0, count: count * d)
        var q = [Float](repeating: 0.0, count: count * d)
        var k = [Float](repeating: 0.0, count: count * d)
        var v = [Float](repeating: 0.0, count: count * d)
        var attended = [Float](repeating: 0.0, count: count * d)
        var gate = [Float](repeating: 0.0, count: count * s.mlpDim)
        var up = [Float](repeating: 0.0, count: count * s.mlpDim)
        let scale = 1.0 / sqrtf(Float(hd))
        for layer in adapterLayers {
            HawkNetwork.rmsNorm(x, layer.norm1, &normed, frames: count, width: d)
            HawkNetwork.gemm(normed, layer.wQ, &q, m: count, n: d, k: d)
            HawkNetwork.gemm(normed, layer.wK, &k, m: count, n: d, k: d)
            HawkNetwork.gemm(normed, layer.wV, &v, m: count, n: d, k: d)
            rotate(&q)
            rotate(&k)
            Self.windowAttention(q: q, k: k, v: v, out: &attended, rows: count, keys: count, heads: s.heads, width: d,
                                 past: s.pastFrames, future: s.futureFrames, scale: scale)
            HawkNetwork.gemm(attended, layer.wO, &x, m: count, n: d, k: d, beta: 1.0)
            HawkNetwork.rmsNorm(x, layer.norm2, &normed, frames: count, width: d)
            HawkNetwork.gemm(normed, layer.wMLPGate, &gate, m: count, n: s.mlpDim, k: d)
            HawkNetwork.gemm(normed, layer.wMLPUp, &up, m: count, n: s.mlpDim, k: d)
            var i = 0
            while i < gate.count {
                let g = gate[i]
                gate[i] = 0.5 * g * (1.0 + erff(g / sqrtf(2.0))) * up[i]
                i += 1
            }
            HawkNetwork.gemm(gate, layer.wMLPDown, &x, m: count, n: d, k: s.mlpDim, beta: 1.0)
        }
        var hidden = [Float](repeating: 0.0, count: count * d)
        HawkNetwork.rmsNorm(x, adapterNorm, &hidden, frames: count, width: d)
        let vocab = s.outputDim
        var logits = [Float](repeating: 0.0, count: count * vocab)
        r = 0
        while r < count {
            var c = 0
            while c < vocab {
                logits[r * vocab + c] = ctcBias[c]
                c += 1
            }
            r += 1
        }
        HawkNetwork.gemm(hidden, ctcOut, &logits, m: count, n: vocab, k: d, beta: 1.0)
        r = 0
        while r < count {
            let row = HawkNetwork.logSoftmax(Array(logits[(r * vocab)..<((r + 1) * vocab)]))
            var c = 0
            while c < vocab {
                logits[r * vocab + c] = row[c]
                c += 1
            }
            r += 1
        }
        return (hidden, logits)
    }

    /// Attention per head: out[r] = softmax(q[r] · k[j] scale) v[j] over keys j. With `aligned`, row r reads keys
    /// r - past ... r + future; otherwise every key. q [rows, width], k and v [keys, width], heads side by side.
    static func windowAttention(q: [Float], k: [Float], v: [Float], out: inout [Float], rows: Int, keys: Int, heads: Int,
                                width: Int, past: Int, future: Int, scale: Float, aligned: Bool = true) {
        let hd = width / heads
        var scores = [Float](repeating: 0.0, count: rows * keys)
        var h = 0
        while h < heads {
            q.withUnsafeBufferPointer { qp in
                k.withUnsafeBufferPointer { kp in
                    scores.withUnsafeMutableBufferPointer { sp in
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(keys), Int32(hd), scale,
                                    qp.baseAddress! + h * hd, Int32(width), kp.baseAddress! + h * hd, Int32(width), 0.0,
                                    sp.baseAddress!, Int32(keys))
                    }
                }
            }
            var r = 0
            while r < rows {
                var lo = 0
                var hi = keys - 1
                if aligned {
                    lo = max(0, r - past)
                    hi = min(keys - 1, r + future)
                }
                let base = r * keys
                var peak = -Float.greatestFiniteMagnitude
                var j = lo
                while j <= hi {
                    peak = max(peak, scores[base + j])
                    j += 1
                }
                var total: Float = 0.0
                j = 0
                while j < keys {
                    var e: Float = 0.0
                    if lo <= j && j <= hi {
                        e = expf(scores[base + j] - peak)
                    }
                    scores[base + j] = e
                    total += e
                    j += 1
                }
                let inverse = 1.0 / total
                j = lo
                while j <= hi {
                    scores[base + j] *= inverse
                    j += 1
                }
                r += 1
            }
            scores.withUnsafeBufferPointer { sp in
                v.withUnsafeBufferPointer { vp in
                    out.withUnsafeMutableBufferPointer { op in
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(rows), Int32(hd), Int32(keys), 1.0,
                                    sp.baseAddress!, Int32(keys), vp.baseAddress! + h * hd, Int32(width), 0.0,
                                    op.baseAddress! + h * hd, Int32(width))
                    }
                }
            }
            h += 1
        }
    }

    // MARK: - Decoder

    /// Recurrent state of the decoder for one hypothesis: per layer the RG-LRU memory and the last convWidth - 1 inputs.
    struct DecoderState {
        var memory: [[Float]]
        var conv: [[Float]]
        /// Per attention block, the rotated keys and the values of the last window − 1 steps, [steps, headDim].
        var keys: [[Float]]
        var values: [[Float]]
    }

    func initialState() -> DecoderState {
        let r = decoderShape.rnnDim
        return DecoderState(memory: decoderLayers.map { _ in [Float](repeating: 0.0, count: r) },
                            conv: decoderLayers.map { _ in [Float](repeating: 0.0, count: (decoderShape.convWidth - 1) * r) },
                            keys: decoderAttention.map { _ in [] }, values: decoderAttention.map { _ in [] })
    }

    /// One step of decoder attention block `b` at `position` for every hypothesis, updating x [N, d] and their caches.
    func attend(block b: Int, _ x: inout [Float], states: inout [DecoderState], position: Int) {
        let block = decoderAttention[b]
        let n = states.count
        let d = decoderShape.modelDim
        let m = decoderShape.mlpDim
        let heads = decoderShape.heads
        let hd = block.wK.count / d
        let half = hd / 2
        let window = decoderShape.decoderAttentionWindow
        var normed = [Float](repeating: 0.0, count: n * d)
        var q = [Float](repeating: 0.0, count: n * heads * hd)
        var k = [Float](repeating: 0.0, count: n * hd)
        var v = [Float](repeating: 0.0, count: n * hd)
        HawkNetwork.rmsNorm(x, block.norm1, &normed, frames: n, width: d)
        HawkNetwork.gemm(normed, block.wQ, &q, m: n, n: heads * hd, k: d)
        HawkNetwork.gemm(normed, block.wK, &k, m: n, n: hd, k: d)
        HawkNetwork.gemm(normed, block.wV, &v, m: n, n: hd, k: d)
        var cosines = [Float](repeating: 0.0, count: half)
        var sines = [Float](repeating: 0.0, count: half)
        var i = 0
        while i < half {
            let angle = HawkAttentionLayerWeights.rotaryAngle(position: position, pair: i, headDim: hd)
            cosines[i] = cos(angle)
            sines[i] = sin(angle)
            i += 1
        }
        func rotate(_ buf: inout [Float], _ base: Int) {
            var j = 0
            while j < half {
                let x1 = buf[base + j]
                let x2 = buf[base + half + j]
                buf[base + j] = x1 * cosines[j] - x2 * sines[j]
                buf[base + half + j] = x1 * sines[j] + x2 * cosines[j]
                j += 1
            }
        }
        var attended = [Float](repeating: 0.0, count: n * heads * hd)
        let scale = 1.0 / sqrtf(Float(hd))
        var row = 0
        while row < n {
            var h = 0
            while h < heads {
                rotate(&q, (row * heads + h) * hd)
                h += 1
            }
            rotate(&k, row * hd)
            var keys = states[row].keys[b] + k[(row * hd)..<((row + 1) * hd)]
            var values = states[row].values[b] + v[(row * hd)..<((row + 1) * hd)]
            let steps = keys.count / hd
            var weights = [Float](repeating: 0.0, count: steps)
            h = 0
            while h < heads {
                let qb = (row * heads + h) * hd
                var peak = -Float.greatestFiniteMagnitude
                var s = 0
                while s < steps {
                    var dot: Float = 0.0
                    var c = 0
                    while c < hd {
                        dot += q[qb + c] * keys[s * hd + c]
                        c += 1
                    }
                    weights[s] = dot * scale
                    peak = max(peak, weights[s])
                    s += 1
                }
                var total: Float = 0.0
                s = 0
                while s < steps {
                    weights[s] = expf(weights[s] - peak)
                    total += weights[s]
                    s += 1
                }
                s = 0
                while s < steps {
                    let w = weights[s] / total
                    var c = 0
                    while c < hd {
                        attended[qb + c] += w * values[s * hd + c]
                        c += 1
                    }
                    s += 1
                }
                h += 1
            }
            if window - 1 < steps {
                keys.removeFirst((steps - (window - 1)) * hd)
                values.removeFirst((steps - (window - 1)) * hd)
            }
            states[row].keys[b] = keys
            states[row].values[b] = values
            row += 1
        }
        HawkNetwork.gemm(attended, block.wO, &x, m: n, n: d, k: heads * hd, beta: 1.0)
        var gate = [Float](repeating: 0.0, count: n * m)
        var up = [Float](repeating: 0.0, count: n * m)
        HawkNetwork.rmsNorm(x, block.norm2, &normed, frames: n, width: d)
        HawkNetwork.gemm(normed, block.wMLPGate, &gate, m: n, n: m, k: d)
        HawkNetwork.gemm(normed, block.wMLPUp, &up, m: n, n: m, k: d)
        HawkNetwork.geluInPlace(&gate)
        HawkNetwork.multiplyInPlace(&gate, up)
        HawkNetwork.gemm(gate, block.wMLPDown, &x, m: n, n: d, k: m, beta: 1.0)
    }

    /// One decoder step for `tokens.count` hypotheses → log-probabilities [N, V]. `keys`/`values` per layer [F, d].
    func step(_ tokens: [Int], states: inout [DecoderState], keys: [[Float]], values: [[Float]], frames: Int, position: Int) -> [Float] {
        let n = tokens.count
        let d = decoderShape.modelDim
        let r = decoderShape.rnnDim
        let m = decoderShape.mlpDim
        let heads = decoderShape.heads
        let hd = r / heads
        let taps = decoderShape.convWidth
        var x = [Float](repeating: 0.0, count: n * d)
        var row = 0
        while row < n {
            var c = 0
            while c < d {
                x[row * d + c] = embedding[tokens[row] * d + c]
                c += 1
            }
            row += 1
        }
        var normed = [Float](repeating: 0.0, count: n * d)
        var branch = [Float](repeating: 0.0, count: n * r)
        var z = [Float](repeating: 0.0, count: n * r)
        var u = [Float](repeating: 0.0, count: n * r)
        var keepPre = [Float](repeating: 0.0, count: n * r)
        var admitPre = [Float](repeating: 0.0, count: n * r)
        var gate = [Float](repeating: 0.0, count: n * m)
        var up = [Float](repeating: 0.0, count: n * m)
        var q = [Float](repeating: 0.0, count: n * d)
        var attended = [Float](repeating: 0.0, count: n * d)
        let attentionHeads = decoderShape.heads
        let ahd = d / attentionHeads
        let scale = 1.0 / sqrtf(Float(ahd))
        var l = 0
        while l < decoderLayers.count {
            let layer = decoderLayers[l]
            HawkNetwork.rmsNorm(x, layer.norm1, &normed, frames: n, width: d)
            HawkNetwork.gemm(normed, layer.wGate, &branch, m: n, n: r, k: d)
            HawkNetwork.geluInPlace(&branch)
            HawkNetwork.gemm(normed, layer.wX, &z, m: n, n: r, k: d)
            row = 0
            while row < n {
                var c = 0
                while c < r {
                    var acc = layer.convB[c] + layer.convW[(taps - 1) * r + c] * z[row * r + c]
                    var j = 0
                    while j < taps - 1 {
                        acc += layer.convW[j * r + c] * states[row].conv[l][j * r + c]
                        j += 1
                    }
                    u[row * r + c] = acc
                    c += 1
                }
                var shifted = Array(states[row].conv[l][r...])
                shifted += z[(row * r)..<((row + 1) * r)]
                states[row].conv[l] = shifted
                row += 1
            }
            var h = 0
            while h < heads {
                let offset = h * hd * hd
                u.withUnsafeBufferPointer { ub in
                    layer.wA.withUnsafeBufferPointer { wa in
                        keepPre.withUnsafeMutableBufferPointer { out in
                            HawkNetwork.gemmRaw(ub.baseAddress! + h * hd, r, wa.baseAddress! + offset, hd, out.baseAddress! + h * hd, r, m: n, n: hd, k: hd, beta: 0.0)
                        }
                    }
                    layer.wI.withUnsafeBufferPointer { wi in
                        admitPre.withUnsafeMutableBufferPointer { out in
                            HawkNetwork.gemmRaw(ub.baseAddress! + h * hd, r, wi.baseAddress! + offset, hd, out.baseAddress! + h * hd, r, m: n, n: hd, k: hd, beta: 0.0)
                        }
                    }
                }
                h += 1
            }
            row = 0
            while row < n {
                var c = 0
                while c < r {
                    let i = row * r + c
                    let keep = 1.0 / (1.0 + expf(-(keepPre[i] + layer.bA[c])))
                    let admit = 1.0 / (1.0 + expf(-(admitPre[i] + layer.bI[c])))
                    let logA = keep * layer.logDecay[c]
                    let a = expf(logA)
                    let memory = a * states[row].memory[l][c] + sqrtf(1.0 - expf(2.0 * logA) + 1e-6) * (admit * u[i])
                    states[row].memory[l][c] = memory
                    branch[i] *= memory
                    c += 1
                }
                row += 1
            }
            HawkNetwork.gemm(branch, layer.wO, &x, m: n, n: d, k: r, beta: 1.0)
            HawkNetwork.rmsNorm(x, layer.norm2, &normed, frames: n, width: d)
            HawkNetwork.gemm(normed, layer.wMLPGate, &gate, m: n, n: m, k: d)
            HawkNetwork.gemm(normed, layer.wMLPUp, &up, m: n, n: m, k: d)
            HawkNetwork.geluInPlace(&gate)
            HawkNetwork.multiplyInPlace(&gate, up)
            HawkNetwork.gemm(gate, layer.wMLPDown, &x, m: n, n: d, k: m, beta: 1.0)
            var b = 0
            while b < decoderAttention.count {
                if decoderAttention[b].after == l {
                    attend(block: b, &x, states: &states, position: position)
                }
                b += 1
            }
            // Attention to the adapter frames.
            HawkNetwork.rmsNorm(x, layer.listenNorm, &normed, frames: n, width: d)
            HawkNetwork.gemm(normed, layer.listenQ, &q, m: n, n: d, k: d)
            Self.windowAttention(q: q, k: keys[l], v: values[l], out: &attended, rows: n, keys: frames, heads: attentionHeads, width: d,
                                 past: frames, future: frames, scale: scale, aligned: false)
            HawkNetwork.gemm(attended, layer.listenO, &x, m: n, n: d, k: d, beta: 1.0)
            l += 1
        }
        HawkNetwork.rmsNorm(x, decoderNorm, &normed, frames: n, width: d)
        let vocab = vocabulary.output.count
        var logits = [Float](repeating: 0.0, count: n * vocab)
        row = 0
        while row < n {
            var c = 0
            while c < vocab {
                logits[row * vocab + c] = bOut[c]
                c += 1
            }
            row += 1
        }
        HawkNetwork.gemm(normed, wOut, &logits, m: n, n: vocab, k: d, beta: 1.0)
        row = 0
        while row < n {
            let lp = HawkNetwork.logSoftmax(Array(logits[(row * vocab)..<((row + 1) * vocab)]))
            var c = 0
            while c < vocab {
                logits[row * vocab + c] = lp[c]
                c += 1
            }
            row += 1
        }
        return logits
    }

    // MARK: - Joint beam search

    struct Hypothesis {
        var tokens: [Int]
        var decoderScore: Float
        var ctcScore: Float
        var lmScore: Float
        var endsInChar: [Float]
        var endsInBlank: [Float]
        var state: DecoderState
    }

    @inline(__always) static func logAdd(_ a: Float, _ b: Float) -> Float {
        if a == -Float.infinity {
            return b
        }
        if b == -Float.infinity {
            return a
        }
        if a < b {
            return b + log1pf(expf(a - b))
        }
        return a + log1pf(expf(b - a))
    }

    /// Text of one segment from its listen frames [T, inputDim] (`HawkNetwork.listen`).
    public func transcribe(frames: [Float], count: Int, lm: KanaNgramLM?) -> String {
        if count <= 0 {
            return ""
        }
        let st = settings
        let (hidden, ctc) = adapter(frames, count: count)
        let vocab = adapterShape.outputDim
        let d = adapterShape.modelDim
        let blank = KanaTextVocabulary.pad
        let eos = KanaTextVocabulary.eos
        // CTC log-probabilities per character over time, [V, T].
        var byChar = [Float](repeating: 0.0, count: vocab * count)
        vDSP_mtrans(ctc, 1, &byChar, 1, vDSP_Length(vocab), vDSP_Length(count))
        // Greedy CTC length bounds the decoder.
        var greedy = 0
        var previous = -1
        var t = 0
        while t < count {
            var best = 0
            var c = 1
            while c < vocab {
                if ctc[t * vocab + best] < ctc[t * vocab + c] {
                    best = c
                }
                c += 1
            }
            if best != previous && 3 < best {
                greedy += 1
            }
            previous = best
            t += 1
        }
        let limit = 2 * greedy + 8
        // Pooled frames with positions, then each layer's keys and values.
        let pool = st.framePool
        let width = max(1, count / pool)
        var audio = [Float](repeating: 0.0, count: width * d)
        var p = 0
        while p < width {
            var j = 0
            while j < pool {
                let source = p * pool + j
                if source < count {
                    var c = 0
                    while c < d {
                        audio[p * d + c] += hidden[source * d + c] / Float(pool)
                        c += 1
                    }
                }
                j += 1
            }
            var k = 0
            while k < d / 2 {
                let angle = Double(p) / pow(10000.0, Double(2 * k) / Double(d))
                audio[p * d + 2 * k] += Float(sin(angle)) * st.positionScale
                audio[p * d + 2 * k + 1] += Float(cos(angle)) * st.positionScale
                k += 1
            }
            p += 1
        }
        let dd = decoderShape.modelDim
        var keys: [[Float]] = []
        var values: [[Float]] = []
        for layer in decoderLayers {
            var k = [Float](repeating: 0.0, count: width * dd)
            var v = [Float](repeating: 0.0, count: width * dd)
            HawkNetwork.gemm(audio, layer.listenK, &k, m: width, n: dd, k: d)
            HawkNetwork.gemm(audio, layer.listenV, &v, m: width, n: dd, k: d)
            keys.append(k)
            values.append(v)
        }
        func score(_ h: Hypothesis) -> Float {
            return (1.0 - st.ctcWeight) * h.decoderScore + st.ctcWeight * h.ctcScore + st.lmWeight * h.lmScore
                + st.lengthBonus * Float(h.tokens.count)
        }
        var blankRun = [Float](repeating: -Float.infinity, count: count)
        var acc: Float = 0.0
        t = 0
        while t < count {
            acc += byChar[blank * count + t]
            blankRun[t] = acc
            t += 1
        }
        var live = [Hypothesis(tokens: [], decoderScore: 0.0, ctcScore: 0.0, lmScore: 0.0,
                               endsInChar: [Float](repeating: -Float.infinity, count: count), endsInBlank: blankRun, state: initialState())]
        var ended: [Hypothesis] = []
        var length = 0
        while live.isEmpty != true {
            var states = live.map { $0.state }
            let inputs = live.map { $0.tokens.last ?? KanaTextVocabulary.bos }
            let logProbs = step(inputs, states: &states, keys: keys, values: values, frames: width, position: length)
            length += 1
            let outVocab = vocabulary.output.count
            var proposals: [Hypothesis] = []
            var n = 0
            while n < live.count {
                let g = live[n]
                let row = Array(logProbs[(n * outVocab)..<((n + 1) * outVocab)])
                var ender = g
                ender.decoderScore += row[eos]
                ender.ctcScore = Self.logAdd(g.endsInChar[count - 1], g.endsInBlank[count - 1])
                ender.state = states[n]
                ended.append(ender)
                // The decoder's best candidates (special ids skipped).
                var top: [Int] = []
                var floor = -Float.infinity
                var c = 4
                while c < outVocab {
                    if floor < row[c] || top.count < st.candidates {
                        top.append(c)
                        top.sort { row[$0] > row[$1] }
                        if st.candidates < top.count {
                            top.removeLast()
                        }
                        if top.count == st.candidates {
                            floor = row[top[st.candidates - 1]]
                        }
                    }
                    c += 1
                }
                let last = g.tokens.last ?? -1
                for c in top {
                    var rn = [Float](repeating: -Float.infinity, count: count)
                    var rb = [Float](repeating: -Float.infinity, count: count)
                    let emits = c * count
                    let blanks = blank * count
                    if g.tokens.isEmpty {
                        rn[0] = byChar[emits]
                    }
                    var psi = rn[0]
                    var t = 1
                    while t < count {
                        var phi = g.endsInBlank[t - 1]
                        if c != last {
                            phi = Self.logAdd(phi, g.endsInChar[t - 1])
                        }
                        let emit = byChar[emits + t]
                        rn[t] = Self.logAdd(rn[t - 1], phi) + emit
                        rb[t] = Self.logAdd(rb[t - 1], rn[t - 1]) + byChar[blanks + t]
                        psi = Self.logAdd(psi, phi + emit)
                        t += 1
                    }
                    var h = g
                    h.tokens.append(c)
                    h.decoderScore += row[c]
                    h.ctcScore = psi
                    if let lm {
                        h.lmScore += lm.logProb(token: c, history: g.tokens)
                    }
                    h.endsInChar = rn
                    h.endsInBlank = rb
                    h.state = states[n]
                    proposals.append(h)
                }
                n += 1
            }
            proposals.sort { score($0) > score($1) }
            ended.sort { score($0) > score($1) }
            if st.width < ended.count {
                ended.removeLast(ended.count - st.width)
            }
            let bestEnded = ended.first.map { score($0) } ?? -Float.infinity
            live = []
            for h in proposals.prefix(st.width) where bestEnded < score(h) && length < limit {
                live.append(h)
            }
        }
        return vocabulary.decodeOutput(ended.first?.tokens ?? [])
    }
}
