// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.
import Foundation

/// foreign_to_kana: grapheme-to-romaji structured perceptron (ForeignToKanaModelData, "FTK0") that spells foreign words in
/// kana, plus the JapaneseTransliterator logic around it (romaji input, ICU Any-Latin fallback).
final class ForeignToKana: @unchecked Sendable {
    let indexer: FeatureIndexer
    let vocabulary: MarisaTrie
    let encodedRomaji: [UInt8]
    let offsets: [UInt64]
    let romajiTable: [[UInt8]]
    let numSpellings: Int
    /// grapheme_edge_weights[l * (numSpellings + 1) + r]; id numSpellings is BOS/EOS.
    let edgeWeights: [Float]
    /// Code points the ICU transliteration may output (IcuTransliteratorToLatin output set).
    let latinSet: Set<UInt32>
    let latinTransform: StringTransform

    init(table: FlatTable) throws {
        guard let indexerTable = table.nested(1), let vocab = table.nested(2), let trie = vocab.bytes(0),
              let encoded = vocab.bytes(1), let offsetBytes = vocab.bytes(2) else {
            throw MecariError.badModel("foreign_to_kana")
        }
        indexer = try FeatureIndexer(table: indexerTable)
        vocabulary = try MarisaTrie(trie)
        encodedRomaji = Array(encoded)
        offsets = EliasFano.decode(offsetBytes)
        romajiTable = vocab.strings(3).map { Array($0.utf8) }
        numSpellings = vocabulary.count
        if offsets.count != numSpellings + 1 {
            throw MecariError.badModel("foreign_to_kana offsets")
        }
        let n = numSpellings + 1
        var weights = Array(repeating: Float(0), count: n * n)
        for l in 0..<n {
            for r in 0..<n {
                let combined = (UInt64(l + numSpellings) << 32) | UInt64(r + numSpellings)
                let key = withUnsafeBytes(of: combined.littleEndian) { Array($0) }
                if let index = indexer.index(of: FarmHash.hash32(key)) {
                    weights[l * n + r] = indexer.weight(at: index)
                }
            }
        }
        edgeWeights = weights

        var supported = "[a-zA-Z'"
        var set = Set<UInt32>()
        for c in UInt32(0x61)...UInt32(0x7A) {
            set.insert(c)
            set.insert(c - 0x20)
        }
        set.insert(0x27)
        let graphemes = ["ā", "ą", "à", "â", "ä", "ē", "ê", "ę", "è", "é", "ë", "ě", "ù", "û", "ü", "î", "ī", "ū", "ů", "ï", "ö", "ô", "ō", "ý",
                         "ç", "č", "ć", "ř", "š", "ť", "ñ", "ň", "ń", "ś", "ł", "ź", "ż", "ž",
                         "Ā", "Ą", "À", "Â", "Ä", "Ē", "Ê", "Ę", "È", "É", "Ë", "Ě", "Ù", "Û", "Ü", "Î", "Ī", "Ū", "Ů", "Ï", "Ö", "Ô", "Ō", "Ý",
                         "Ç", "Č", "Ć", "Ř", "Š", "Ť", "Ñ", "Ň", "Ń", "Ś", "Ł", "Ź", "Ż", "Ž"]
        for g in graphemes {
            guard let id = vocabulary.lookup(g), offsets[id] < offsets[id + 1] else {
                continue
            }
            supported += g
            for s in g.unicodeScalars {
                set.insert(s.value)
            }
        }
        supported += "]"
        set.insert(0x20)
        latinSet = set
        latinTransform = StringTransform(rawValue: "Latin; [^" + supported + "] Latin-ASCII; Lower")
    }

    // MARK: JapaneseTransliterator

    /// Hiragana pronunciations of a surface, one per space-separated word (more when a word splits), or nil.
    func transliterate(_ surface: String) -> [String]? {
        var out: [String] = []
        for input in surface.split(separator: " ", omittingEmptySubsequences: true) {
            if transliterateOne(String(input), &out) != true {
                return nil
            }
        }
        if out.isEmpty {
            return nil
        }
        return out
    }

    private func transliterateOne(_ input: String, _ out: inout [String]) -> Bool {
        if let pron = RomajiToHiraganaPron.convert(input) {
            out.append(pron)
            return true
        }
        for word in Self.splitTokens(input) {
            if let pron = convertToken(word) {
                out.append(pron)
                continue
            }
            guard let latin = toLatin(word), latin.isEmpty != true else {
                return false
            }
            for t in latin {
                if let pron = RomajiToHiraganaPron.convert(t) {
                    out.append(pron)
                    continue
                }
                for w in Self.splitTokens(t) {
                    guard let pron = convertToken(w) else {
                        return false
                    }
                    out.append(pron)
                }
            }
        }
        return out.isEmpty != true
    }

    static func splitTokens(_ s: String) -> [String] {
        s.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
    }

    /// IcuTransliteratorToLatin::Transliterate.
    func toLatin(_ input: String) -> [String]? {
        var result = input
        if input.unicodeScalars.allSatisfy({ latinSet.contains($0.value) }) != true {
            guard let t = (input as NSString).applyingTransform(latinTransform, reverse: false) else {
                return nil
            }
            result = t
        }
        var out: [String] = []
        for word in result.split(separator: " ", omittingEmptySubsequences: true) {
            var clean = String.UnicodeScalarView()
            for s in word.unicodeScalars where latinSet.contains(s.value) {
                clean.append(s)
            }
            if clean.isEmpty {
                continue
            }
            out.append(String(clean))
        }
        return out
    }

    // MARK: ForeignToKanaConverter

    private struct Node {
        var begin: Int
        var end: Int
        var romaji: [UInt8]
        var gid: Int
        var score: Float = 0
        var prev: Int?
        var backtrace: Float = 0
    }

    private struct Lattice {
        var nodes: [Node] = []
        var beginNodes: [[Int]]
        var endNodes: [[Int]]
        let size: Int

        init(size: Int, eosGid: Int) {
            self.size = size
            beginNodes = Array(repeating: [], count: size + 1)
            endNodes = Array(repeating: [], count: size + 1)
            nodes.append(Node(begin: 0, end: 0, romaji: [], gid: eosGid))
            endNodes[0].append(0)
            nodes.append(Node(begin: size, end: size, romaji: [], gid: eosGid))
            beginNodes[size].append(1)
        }

        static let bos = 0
        static let eos = 1

        mutating func insert(_ begin: Int, _ end: Int, _ romaji: [UInt8], _ gid: Int) {
            nodes.append(Node(begin: begin, end: end, romaji: romaji, gid: gid))
            beginNodes[begin].append(nodes.count - 1)
            endNodes[end].append(nodes.count - 1)
        }

        func hasEdge(_ l: Int, _ r: Int) -> Bool {
            ForeignToKana.isValidEdge(nodes[l].romaji, nodes[r].romaji)
        }

        func reachableFromBos(_ id: Int) -> Bool {
            id == Self.bos || nodes[id].prev != nil
        }
    }

    static func isValidEdge(_ left: [UInt8], _ right: [UInt8]) -> Bool {
        let a = left.last ?? 0
        let b = right.first ?? 0
        if b == UInt8(ascii: "-") {
            return RomajiToKana.isVowel(a)
        }
        if 0x61 <= a && a <= 0x7A && 0x61 <= b && b <= 0x7A {
            let row = Array(ForeignToKanaTables.invalidBigrams[Int(a - 0x61)].utf8)
            if row[Int(b - 0x61)] == UInt8(ascii: "1") {
                return false
            }
        }
        return true
    }

    private func entries(_ id: Int) -> [[UInt8]] {
        var p = Int(offsets[id])
        let end = Int(offsets[id + 1])
        var out: [[UInt8]] = []
        while p < end {
            var v: UInt32 = 0
            var shift: UInt32 = 0
            while true {
                let b = encodedRomaji[p]
                p += 1
                v |= UInt32(b & 0x7F) << shift
                if b < 0x80 {
                    break
                }
                shift += 7
            }
            out.append(romajiTable[Int(v)])
        }
        return out
    }

    static func normalize(_ token: String) -> String {
        token.folding(options: .caseInsensitive, locale: nil).precomposedStringWithCanonicalMapping
    }

    /// ConvertToken: hiragana for one token, or nil.
    func convertToken(_ token: String) -> String? {
        let text = Self.normalize(token)
        let clusters = text.map { Array(String($0).utf8) }
        if clusters.isEmpty {
            return nil
        }
        let scalarCounts = text.map { $0.unicodeScalars.count }
        let size = scalarCounts.reduce(0, +)
        var gToCp = [0]
        for c in scalarCounts {
            gToCp.append(gToCp[gToCp.count - 1] + c)
        }
        var lattice = Lattice(size: size, eosGid: numSpellings)
        let bytes = Array(text.utf8)
        var gToByte = [0]
        for c in clusters {
            gToByte.append(gToByte[gToByte.count - 1] + c.count)
        }
        populate(&lattice, bytes, gToByte, gToCp)
        scoreNodes(&lattice, bytes, clusters, gToByte, gToCp)

        guard let path = decode(&lattice) else {
            return nil
        }
        if let kana = RomajiToKana.convert(ArraySlice(path.flatMap { lattice.nodes[$0].romaji })) {
            return kana
        }
        guard let constrained = constrainedDecode(lattice) else {
            return nil
        }
        return RomajiToKana.convert(ArraySlice(constrained.flatMap { lattice.nodes[$0].romaji }))
    }

    private func populate(_ lattice: inout Lattice, _ text: [UInt8], _ gToByte: [Int], _ gToCp: [Int]) {
        var byteToG: [Int: Int] = [:]
        for (g, b) in gToByte.enumerated() {
            byteToG[b] = g
        }
        let size = lattice.size
        for g in 0..<(gToByte.count - 1) {
            let beginByte = gToByte[g]
            let beginCp = gToCp[g]
            let matches = text[beginByte...].withUnsafeBytes { vocabulary.commonPrefixSearch($0) }
            for (length, id) in matches where 0 < length {
                guard let endG = byteToG[beginByte + length] else {
                    continue
                }
                let endCp = gToCp[endG]
                for romaji in entries(id) {
                    if beginCp == 0 && romaji.first == UInt8(ascii: "-") {
                        continue
                    }
                    if romaji.contains(UInt8(ascii: "'")) {
                        if endCp != size || romaji.last != UInt8(ascii: "'") {
                            continue
                        }
                    }
                    if romaji.contains(UInt8(ascii: "'")) != true && endCp == size && Self.isValidFinal(romaji.last ?? 0) != true {
                        continue
                    }
                    lattice.insert(beginCp, endCp, romaji, id)
                }
            }
        }
    }

    static func isValidFinal(_ c: UInt8) -> Bool {
        c == UInt8(ascii: "-") || c == UInt8(ascii: ".") || RomajiToKana.isVowel(c)
    }

    // MARK: G2PFeatureExtractor

    private static func lower(_ c: UInt8) -> UInt8 {
        c | 0x20
    }

    private static func isLowerVowel(_ c: UInt8) -> Bool {
        RomajiToKana.isVowel(c)
    }

    private static func isLatinVowel(_ cluster: ArraySlice<UInt8>) -> Bool {
        guard let c = cluster.first else {
            return false
        }
        return isLowerVowel(lower(c))
    }

    private static func isLatinConsonant(_ cluster: ArraySlice<UInt8>) -> Bool {
        guard let first = cluster.first else {
            return false
        }
        let c = lower(first)
        if c < 0x61 || 0x7A < c {
            return false
        }
        return isLowerVowel(c) != true
    }

    private static func phonClass(_ cluster: ArraySlice<UInt8>) -> UInt8 {
        if isLatinVowel(cluster) {
            return UInt8(ascii: "V")
        }
        if isLatinConsonant(cluster) {
            return UInt8(ascii: "C")
        }
        return UInt8(ascii: "X")
    }

    static func estimateSyllableCount(_ text: [UInt8]) -> Int {
        var count = 0
        var inVowel = false
        for b in text {
            let c = lower(b)
            if isLowerVowel(c) || c == UInt8(ascii: "y") {
                if inVowel != true {
                    count += 1
                    inVowel = true
                }
                continue
            }
            inVowel = false
        }
        if text.last == UInt8(ascii: "e") {
            count -= 1
        }
        let n = text.count
        if 3 <= n && text[n - 2] == UInt8(ascii: "l") && text[n - 1] == UInt8(ascii: "e") && isLowerVowel(text[n - 3]) != true
            && text[n - 3] != UInt8(ascii: "y") {
            count += 1
        }
        return max(count, 0)
    }

    private static func sliceName(_ c: String, _ from: Int, _ to: Int) -> String {
        var s = c + "("
        if from < 0 {
            s += "-" + String(-from)
        }
        if 0 <= from {
            s += String(from)
        }
        s += ","
        if to < 0 {
            s += "-" + String(-to)
        }
        if 0 <= to {
            s += String(to)
        }
        return s + ")"
    }

    private func scoreNodes(_ lattice: inout Lattice, _ text: [UInt8], _ clusters: [[UInt8]], _ gToByte: [Int], _ gToCp: [Int]) {
        let numG = clusters.count
        var cpToG = Array(repeating: 0, count: lattice.size + 1)
        for g in 0..<numG {
            for cp in gToCp[g]..<gToCp[g + 1] {
                cpToG[cp] = g
            }
        }
        cpToG[lattice.size] = numG
        let phon = clusters.map { Self.phonClass(ArraySlice($0)) }
        let syllables = Self.estimateSyllableCount(text)
        var sylName = "GR+SYL_LEN[6+]"
        if syllables < 6 {
            sylName = "GR+SYL_LEN[" + String(syllables) + "]"
        }
        let leftContext = 4
        let rightContext = 5
        let maxWindow = 6

        for id in 2..<lattice.nodes.count {
            let node = lattice.nodes[id]
            let beginG = cpToG[node.begin]
            let endG = cpToG[node.end]
            var fs = FeatureScore(indexer: indexer)
            func add(_ name: String, _ parts: [ArraySlice<UInt8>]) {
                var key = Array(name.utf8)
                key.append(UInt8(ascii: "="))
                for (i, p) in parts.enumerated() {
                    if 0 < i {
                        key.append(UInt8(ascii: "/"))
                    }
                    key += p
                }
                fs.add(1, key: key)
            }
            let g = text[gToByte[beginG]..<gToByte[endG]]
            var gr = Array(g)
            gr.append(UInt8(ascii: "|"))
            gr += node.romaji
            add(sylName, [gr[...]])

            let leftSize = min(leftContext, beginG)
            let rightSize = min(rightContext, numG - endG)
            func left(_ i: Int) -> ArraySlice<UInt8> {
                text[gToByte[beginG - i]..<gToByte[beginG]]
            }
            func right(_ j: Int) -> ArraySlice<UInt8> {
                text[gToByte[endG]..<gToByte[endG + j]]
            }
            for i in 0...leftSize {
                for j in 0...rightSize {
                    if maxWindow < i + j {
                        break
                    }
                    let isBegin = i == leftSize
                    let isEnd = j == rightSize
                    if (isBegin || isEnd) && 4 < i + j {
                        break
                    }
                    if i == 2 && j == 2 {
                        continue
                    }
                    let name = Self.sliceName("G", -i, j)
                    var val = Array(left(i))
                    val.append(UInt8(ascii: "["))
                    val += gr
                    val.append(UInt8(ascii: "]"))
                    val += right(j)
                    add(name, [val[...]])
                    if isBegin {
                        add("^" + name, [val[...]])
                    }
                    if isEnd {
                        add(name + "$", [val[...]])
                    }
                }
            }
            if endG + 2 <= numG {
                var val = clusters[endG + 1]
                val.append(UInt8(ascii: "/"))
                val += gr
                add("G(2)", [val[...]])
            }

            let phonBefore = phon[0..<beginG]
            let phonAfter = phon[endG...]
            for i in 0...min(leftSize, 2) {
                for j in 0...min(rightSize, 4) {
                    if 5 < i + j {
                        break
                    }
                    let isBegin = i == leftSize
                    let isEnd = j == rightSize
                    if (isBegin || isEnd) && 4 < i + j {
                        break
                    }
                    if i == 0 && j == 0 {
                        continue
                    }
                    let name = Self.sliceName("C", -i, j)
                    var val = Array(phonBefore.suffix(i))
                    val.append(UInt8(ascii: "["))
                    val += gr
                    val.append(UInt8(ascii: "]"))
                    val += phonAfter.prefix(j)
                    add(name, [val[...]])
                    if isBegin {
                        add("^" + name, [val[...]])
                    }
                    if isEnd {
                        add(name + "$", [val[...]])
                    }
                }
            }
            if 0 <= beginG - 2 {
                var val = [phon[beginG - 2]]
                val.append(UInt8(ascii: "/"))
                val += gr
                add("C(-2)", [val[...]])
            }

            if endG + 1 < numG {
                let gr1 = clusters[endG]
                if Self.isLatinVowel(g) && gr1.isEmpty != true && gr1 == clusters[endG + 1] && Self.isLatinConsonant(gr1[...]) {
                    add("GR+V_DBL_C", [gr[...]])
                }
            }

            var current: [UInt8]?
            for i in beginG..<endG where Self.isLatinVowel(clusters[i][...]) {
                current = clusters[i]
                break
            }
            if let cur = current {
                var prevV: [UInt8] = []
                var i = beginG - 1
                while max(0, beginG - 5) <= i {
                    if Self.isLatinVowel(clusters[i][...]) {
                        prevV = clusters[i]
                        break
                    }
                    i -= 1
                }
                add("V_L", [prevV[...], cur[...]])
                var nextV: [UInt8] = []
                for k in endG..<min(endG + 5, numG) where Self.isLatinVowel(clusters[k][...]) {
                    nextV = clusters[k]
                    break
                }
                add("V_R", [cur[...], nextV[...]])
                add("V_LR", [prevV[...], cur[...], nextV[...]])
            }

            let shape: [UInt8] = node.romaji.map { c in
                if c == UInt8(ascii: "-") || c == UInt8(ascii: "'") || c == UInt8(ascii: ".") {
                    return c
                }
                if Self.isLowerVowel(c) {
                    return UInt8(ascii: "V")
                }
                return UInt8(ascii: "C")
            }
            add("R_SHAPE", [shape[...]])
            var env = Array(phonBefore.suffix(1))
            env.append(UInt8(ascii: "["))
            if g.isEmpty != true {
                env.append(Self.phonClass(g))
            }
            env.append(UInt8(ascii: "]"))
            env += phonAfter.prefix(2)
            add("R_SHAPE+ENV", [shape[...], env[...]])

            lattice.nodes[id].score = fs.score
        }
    }

    // MARK: Decoding

    private func edgeScore(_ lattice: Lattice, _ l: Int, _ r: Int) -> Float {
        lattice.nodes[r].score + edgeWeights[lattice.nodes[l].gid * (numSpellings + 1) + lattice.nodes[r].gid]
    }

    private func findBestPredecessor(_ lattice: inout Lattice, _ r: Int) {
        lattice.nodes[r].prev = nil
        var best: Int?
        var bestScore: Float = 0
        for l in lattice.endNodes[lattice.nodes[r].begin] {
            if lattice.hasEdge(l, r) != true || lattice.reachableFromBos(l) != true {
                continue
            }
            let score = lattice.nodes[l].backtrace + edgeScore(lattice, l, r)
            if best == nil || bestScore < score {
                best = l
                bestScore = score
            }
        }
        if let b = best {
            lattice.nodes[r].prev = b
            lattice.nodes[r].backtrace = bestScore
        }
    }

    /// TextLatticeViterbiDecoder::Decode.
    private func decode(_ lattice: inout Lattice) -> [Int]? {
        for end in 0...lattice.size {
            for r in lattice.endNodes[end] where r != Lattice.bos {
                findBestPredecessor(&lattice, r)
            }
        }
        findBestPredecessor(&lattice, Lattice.eos)
        var path: [Int] = []
        var node = lattice.nodes[Lattice.eos].prev
        while let n = node, lattice.nodes[n].prev != nil {
            path.append(n)
            node = lattice.nodes[n].prev
        }
        if path.isEmpty || lattice.nodes[path[path.count - 1]].prev != Lattice.bos {
            return nil
        }
        return path.reversed()
    }

    /// UnreachableNodes: nodes not on any full BOS–EOS path.
    private func unreachableNodes(_ lattice: Lattice) -> Set<Int> {
        var out = Set<Int>()
        for end in 0...lattice.size {
            for r in lattice.endNodes[end] where r != Lattice.bos {
                if lattice.endNodes[lattice.nodes[r].begin].contains(where: { lattice.hasEdge($0, r) && out.contains($0) != true }) != true {
                    out.insert(r)
                }
            }
        }
        if lattice.endNodes[lattice.size].contains(where: { lattice.hasEdge($0, Lattice.eos) && out.contains($0) != true }) != true {
            out.insert(Lattice.eos)
        }
        var end = lattice.size
        while 0 <= end {
            for l in lattice.endNodes[end].reversed() {
                if lattice.beginNodes[lattice.nodes[l].end].contains(where: { out.contains($0) != true && lattice.hasEdge(l, $0) }) != true {
                    out.insert(l)
                }
            }
            end -= 1
        }
        return out
    }

    private struct State: Hashable {
        var node: Int
        var prefix: [UInt8]
    }

    private final class Hypothesis {
        let node: Int
        let next: Hypothesis?
        let prefix: [UInt8]
        let fx: Float
        let gx: Float
        init(node: Int, next: Hypothesis?, prefix: [UInt8], fx: Float, gx: Float) {
            self.node = node
            self.next = next
            self.prefix = prefix
            self.fx = fx
            self.gx = gx
        }
    }

    static let maxConstrainedHypotheses = 1_000_000

    /// DecodeWithConstrainedSearch with RomajiPrefix: best path whose romaji converts to kana. Backtrace scores are those
    /// of the preceding plain Viterbi pass, which the C++ recomputes to the same values.
    private func constrainedDecode(_ lattice: Lattice) -> [Int]? {
        let unreachable = unreachableNodes(lattice)
        if unreachable.contains(Lattice.eos) || lattice.nodes[Lattice.eos].prev == nil {
            return nil
        }
        var agenda = MaxHeap()
        var closed = Set<State>()
        var allocated = 1
        let eosScore = lattice.nodes[Lattice.eos].backtrace
        agenda.push(Hypothesis(node: Lattice.eos, next: nil, prefix: [], fx: eosScore, gx: eosScore))
        while let top = agenda.pop() {
            let node = top.node
            if closed.insert(State(node: node, prefix: top.prefix)).inserted != true {
                continue
            }
            if node == Lattice.bos {
                var path: [Int] = []
                var h = top.next
                while let link = h, link.next != nil {
                    path.append(link.node)
                    h = link.next
                }
                return path
            }
            for l in lattice.endNodes[lattice.nodes[node].begin] {
                if lattice.hasEdge(l, node) != true || unreachable.contains(l) || lattice.reachableFromBos(l) != true {
                    continue
                }
                if Self.maxConstrainedHypotheses <= allocated {
                    return nil
                }
                guard let prefix = Self.transition(lattice.nodes[l].romaji, lattice.nodes[l].begin == 0, top.prefix) else {
                    continue
                }
                if closed.contains(State(node: l, prefix: prefix)) {
                    continue
                }
                allocated += 1
                let gx = edgeScore(lattice, l, node) + top.gx
                agenda.push(Hypothesis(node: l, next: top, prefix: prefix, fx: lattice.nodes[l].backtrace + gx, gx: gx))
            }
            if 100_000 <= agenda.count {
                agenda.shrink(to: 512)
            }
        }
        return nil
    }

    static let prefixBufferSize = 7

    /// RomajiPrefix::truncated_prepend.
    private static func prepend(_ prefix: inout [UInt8], _ s: inout ArraySlice<UInt8>) {
        let n = min(s.count, prefixBufferSize - prefix.count)
        prefix = Array(s.suffix(n)) + prefix
        s = s.dropLast(n)
    }

    /// G2PPathConstraintTransitionImpl.
    static func transition(_ romaji: [UInt8], _ isStartOfText: Bool, _ prefixIn: [UInt8]) -> [UInt8]? {
        var prefix = prefixIn
        var toPrepend = romaji[...]
        prepend(&prefix, &toPrepend)
        var threshold = RomajiToKana.maxKeyLength + 1
        if let first = prefix.first, RomajiToKana.isGeminatable(first) {
            threshold += 1
        }
        while threshold <= prefix.count {
            let u = longestUnambiguousSuffix(prefix)
            if u == 0 {
                if isStartOfText && toPrepend.isEmpty {
                    break
                }
                return nil
            }
            if RomajiToKana.canConvert(prefix.suffix(u)) != true {
                return nil
            }
            prefix.removeLast(u)
            if toPrepend.isEmpty != true {
                prepend(&prefix, &toPrepend)
            }
        }
        if toPrepend.isEmpty != true {
            return nil
        }
        if isStartOfText {
            if RomajiToKana.canConvert(prefix[...]) != true {
                return nil
            }
            return []
        }
        return prefix
    }

    static func longestUnambiguousSuffix(_ s: [UInt8]) -> Int {
        var suffixLength = 1
        while suffixLength < s.count {
            let cut = s.count - suffixLength
            var ambiguous = false
            if s[cut - 1] == s[cut] && RomajiToKana.isGeminatable(s[cut]) {
                ambiguous = true
            }
            if ambiguous != true {
                let maxCheck = min(cut, RomajiToKana.maxKeyLength - 1)
                var k = 1
                while k <= maxCheck {
                    if RomajiToKana.isKeyPrefix(s[(cut - k)..<(cut + 1)]) {
                        ambiguous = true
                        break
                    }
                    k += 1
                }
            }
            if ambiguous != true {
                return suffixLength
            }
            suffixLength += 1
        }
        return 0
    }

    /// std::priority_queue (libstdc++ push_heap / pop_heap) ordered by fx.
    private struct MaxHeap {
        var items: [Hypothesis] = []
        var count: Int { items.count }

        mutating func push(_ h: Hypothesis) {
            items.append(h)
            var hole = items.count - 1
            var parent = (hole - 1) / 2
            while 0 < hole && items[parent].fx < h.fx {
                items[hole] = items[parent]
                hole = parent
                parent = (hole - 1) / 2
            }
            items[hole] = h
        }

        mutating func pop() -> Hypothesis? {
            if items.isEmpty {
                return nil
            }
            let top = items[0]
            let last = items.removeLast()
            if items.isEmpty {
                return top
            }
            let len = items.count
            var hole = 0
            var child = hole
            while child < (len - 1) / 2 {
                child = 2 * (child + 1)
                if items[child].fx < items[child - 1].fx {
                    child -= 1
                }
                items[hole] = items[child]
                hole = child
            }
            if len % 2 == 0 && child == (len - 2) / 2 {
                child = 2 * (child + 1)
                items[hole] = items[child - 1]
                hole = child - 1
            }
            var parent = (hole - 1) / 2
            while 0 < hole && items[parent].fx < last.fx {
                items[hole] = items[parent]
                hole = parent
                parent = (hole - 1) / 2
            }
            items[hole] = last
            return top
        }

        mutating func shrink(to n: Int) {
            var kept: [Hypothesis] = []
            while kept.count < n, let h = pop() {
                kept.append(h)
            }
            items = []
            for h in kept {
                push(h)
            }
        }
    }
}
