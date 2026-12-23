// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.
import Foundation

/// Sums the weights of features in the order they are added (subako FeatureIndexer::Dot).
struct FeatureScore {
    let indexer: FeatureIndexer
    var score: Float = 0
    var keys: [String]?

    init(indexer: FeatureIndexer, collectKeys: Bool = false) {
        self.indexer = indexer
        if collectKeys {
            keys = []
        }
    }

    mutating func add(_ value: Float, key: [UInt8]) {
        guard let index = indexer.index(of: FarmHash.hash32(key)) else {
            return
        }
        score += indexer.weight(at: index) * value
        keys?.append(String(decoding: key, as: UTF8.self) + "\t" + String(value))
    }

    /// `name:arg1/arg2/…`.
    mutating func add(_ value: Float, _ name: String, _ args: [ArraySlice<UInt8>]) {
        var key = Array(name.utf8)
        key.append(UInt8(ascii: ":"))
        for (i, a) in args.enumerated() {
            if 0 < i {
                key.append(UInt8(ascii: "/"))
            }
            key += a
        }
        add(value, key: key)
    }

    mutating func add(_ value: Float, _ name: String, _ args: String...) {
        add(value, name, args.map { ArraySlice($0.utf8) })
    }

    /// Plain concatenation.
    mutating func raw(_ value: Float, _ parts: [ArraySlice<UInt8>]) {
        var key: [UInt8] = []
        for p in parts {
            key += p
        }
        add(value, key: key)
    }
}

extension String {
    var bytes: ArraySlice<UInt8> { ArraySlice(utf8) }
}

/// mecari CodePointDistances: distance to the nearest code point matching a predicate on each side.
struct CodePointDistances {
    var left: [Int?] = []
    var right: [Int?] = []

    init(count n: Int, _ predicate: (Int) -> Bool) {
        if n == 0 {
            return
        }
        left = Array(repeating: nil, count: n + 1)
        right = Array(repeating: nil, count: n + 1)
        guard var match = (0..<n).first(where: predicate) else {
            return
        }
        for i in 0..<match {
            right[i] = match - i
        }
        left[match] = 0
        right[match] = 0
        if match + 1 < n {
            for i in (match + 1)..<n {
                if predicate(i) {
                    match = i
                }
                left[i] = i - match
            }
        }
        left[n] = n - match
        for i in match...n {
            right[i] = nil
        }
        right[match] = 0
        var i = match
        while 0 < i {
            i -= 1
            if predicate(i) {
                match = i
            }
            right[i] = match - i
        }
    }
}

/// mecari SubstringDistances: positions of the salient dash tokens in the text, in order of first appearance.
struct SubstringDistances {
    struct Substring {
        var str: [UInt8]
        var indices: [Int]

        func precedingDistance(_ i: Int) -> Int? {
            guard let last = indices.last(where: { $0 <= i }) else {
                return nil
            }
            return i - last
        }

        func followingDistance(_ i: Int) -> Int? {
            guard let first = indices.first(where: { i <= $0 }) else {
                return nil
            }
            return first - i
        }
    }

    var substrings: [Substring] = []

    init(trie: MarisaTrie?, text: MecariText) {
        guard let trie else {
            return
        }
        var index: [[UInt8]: Int] = [:]
        text.utf8.withUnsafeBytes { b in
            for i in 0..<text.count {
                for (length, _) in trie.commonPrefixSearch(UnsafeRawBufferPointer(rebasing: b[text.offsets[i]...])) {
                    let token = Array(text.utf8[text.offsets[i]..<(text.offsets[i] + length)])
                    if let k = index[token] {
                        substrings[k].indices.append(i)
                    } else {
                        index[token] = substrings.count
                        substrings.append(Substring(str: token, indices: [i]))
                    }
                }
            }
        }
    }
}

/// mecari JapaneseFeatureExtractor (version 3) and the node scores.
struct FeatureExtractor {
    let indexer: FeatureIndexer
    let leftContextWidth: Int
    let version: Int
    let salientDashTokens: MarisaTrie?

    init(table: FlatTable) throws {
        guard let config = table.table(0), let indexerTable = table.table(1) else {
            throw MecariError.badModel("feature extractor")
        }
        indexer = try FeatureIndexer(table: indexerTable)
        leftContextWidth = Int(config.uint32(0))
        version = Int(config.uint32(2))
        if let trie = config.bytes(1), trie.isEmpty != true {
            salientDashTokens = try MarisaTrie(trie)
        } else {
            salientDashTokens = nil
        }
    }

    /// Analysis shared by all nodes of a lattice.
    struct Global {
        let letters: CodePointDistances
        let salient: SubstringDistances
    }

    func analyze(_ lattice: Lattice) -> Global {
        let text = lattice.text
        return Global(letters: CodePointDistances(count: text.count) { CharCategory.isLetter(text.categories[$0]) },
                      salient: SubstringDistances(trie: salientDashTokens, text: text))
    }

    func scoreAll(_ lattice: Lattice) {
        let global = analyze(lattice)
        for id in 2..<lattice.nodes.count where lattice.nodes[id].deleted != true {
            var s = FeatureScore(indexer: indexer)
            populate(lattice, id, global, &s)
            lattice.nodes[id].score = s.score
        }
    }

    func longestPrev(_ lattice: Lattice, _ id: Int) -> Int? {
        let r = lattice.longestEnd[lattice.nodes[id].begin]
        if r < 0 || r == lattice.bos {
            return nil
        }
        return r
    }

    func longestNext(_ lattice: Lattice, _ id: Int) -> Int? {
        let r = lattice.longestBegin[lattice.nodes[id].end]
        if r < 0 || r == lattice.eos {
            return nil
        }
        return r
    }

    /// GetSemioticTypeString.
    func semioticTypeString(_ lattice: Lattice, _ id: Int) -> String {
        let node = lattice.nodes[id]
        let type = SemioticType(rawValue: node.semioticType) ?? .none
        if 1 <= version && type == .integer && node.end - node.surfaceBegin == 1
            && NumberVerbalization.isDigitArabicOrKanji(lattice.text.scalars[node.surfaceBegin]) {
            return "INTEGER_OR_DIGIT"
        }
        if 2 <= version {
            return type.name
        }
        switch type {
        case .digitsS: return "DIGITS"
        case .digitsZeroMaruS: return "DIGITS_ZERO_MARU"
        case .digitsZeroReiS: return "DIGITS_ZERO_REI"
        case .decimalS: return "DECIMAL"
        default: return type.name
        }
    }

    /// SemioticTypeOrSurfaceWithPron.
    func identity(_ lattice: Lattice, _ id: Int) -> ArraySlice<UInt8> {
        if lattice.nodes[id].hasSemioticType {
            return semioticTypeString(lattice, id).bytes
        }
        return lattice.surfaceBytes(id) + "/".bytes + lattice.nodes[id].concatPron.bytes
    }

    func populate(_ lattice: Lattice, _ id: Int, _ global: Global, _ fa: inout FeatureScore) {
        let text = lattice.text
        let node = lattice.nodes[id]
        let surface = lattice.surfaceBytes(id)
        let categories = text.categories
        func cats(_ b: Int, _ e: Int) -> ArraySlice<UInt8> {
            categories[b..<e]
        }

        fa.add(1.0, "W", [surface])
        fa.add(1.0, "C", [cats(node.begin, node.end)])
        let codePoints = node.end - node.begin
        fa.add(1.0, "WL", String(codePoints))
        fa.add(Float(Double(codePoints).squareRoot()), key: Array("SQL".utf8))
        fa.add(Float(0.5 * Double(codePoints)), key: Array("LL".utf8))

        let pronConcat: String
        if node.parts.count == 1 {
            pronConcat = node.parts[0].pron
        } else {
            pronConcat = node.parts.map(\.pron).joined(separator: " ")
        }
        let pronBytes = pronConcat.bytes
        if node.parts.count == 1 || node.hasSemioticType != true {
            fa.add(1.0, "R", [pronBytes])
            fa.add(1.0, "WR", [surface, pronBytes])
            fa.add(Float((Double(pronBytes.count) / 3.0).squareRoot()), key: Array("SQRL".utf8))
            fa.add(Float(0.5 * Double(pronBytes.count) / 3.0), key: Array("LRL".utf8))
        }

        let size = lattice.size
        // The C++ loops compare a signed start with an unsigned position, so they do not run when the start is negative.
        for begin in (node.begin - leftContextWidth)...node.begin where leftContextWidth <= node.begin {
            for end in (begin + 1)...(begin + 3) {
                if begin < 0 || size <= end {
                    continue
                }
                let prefix = String(begin - node.begin) + "_" + String(end - begin) + ":"
                fa.raw(0.1, ["BSS".bytes, prefix.bytes, text.bytes(begin, end)])
                fa.raw(0.1, ["BCS".bytes, prefix.bytes, cats(begin, end)])
            }
        }
        for begin in (node.end - 2)...node.end where 2 <= node.end {
            for end in (begin + 1)...(begin + 3) {
                if begin < 0 || size <= end {
                    continue
                }
                let prefix = String(begin - node.end) + "_" + String(end - begin) + ":"
                fa.raw(0.1, ["ESS".bytes, prefix.bytes, text.bytes(begin, end)])
                fa.raw(0.1, ["ECS".bytes, prefix.bytes, cats(begin, end)])
            }
        }

        func contextIdentity(_ n: Int) -> ArraySlice<UInt8> {
            if 3 <= version && lattice.nodes[n].hasSemioticType && lattice.nodes[n].parts.count != 1 {
                return semioticTypeString(lattice, n).bytes
            }
            return lattice.surfaceBytes(n)
        }
        var left: [ArraySlice<UInt8>] = [[], []]
        var leftCats: [ArraySlice<UInt8>] = [[], []]
        var prev = id
        var li = 2
        while 0 < li {
            li -= 1
            guard let p = longestPrev(lattice, prev) else {
                break
            }
            prev = p
            left[li] = contextIdentity(p)
            leftCats[li] = cats(lattice.nodes[p].begin, lattice.nodes[p].end)
        }
        var right: [ArraySlice<UInt8>] = [[], [], []]
        var rightCats: [ArraySlice<UInt8>] = [[], [], []]
        var next = id
        for i in 0..<3 {
            guard let n = longestNext(lattice, next) else {
                break
            }
            next = n
            right[i] = contextIdentity(n)
            rightCats[i] = cats(lattice.nodes[n].begin, lattice.nodes[n].end)
        }
        func addContext(_ focus: ArraySlice<UInt8>) {
            if left[1].isEmpty != true {
                fa.add(0.5, "W-1", [focus, left[1]])
                fa.add(0.5, "C-1", [focus, leftCats[1]])
            }
            if right[0].isEmpty != true {
                fa.add(0.5, "W+1", [focus, right[0]])
                fa.add(0.5, "C+1", [focus, rightCats[0]])
            }
            if left[0].isEmpty != true {
                fa.add(0.5, "W2-1", [focus, left[0], left[1]])
            }
            if right[1].isEmpty != true {
                fa.add(0.5, "W2+1", [focus, right[0], right[1]])
            }
            if right[2].isEmpty != true {
                fa.add(0.5, "W3+1", [focus, right[0], right[1], right[2]])
            }
            if left[1].isEmpty != true && right[0].isEmpty != true {
                fa.add(0.5, "W2+0", [focus, left[1], right[0]])
            }
        }
        var semioticType: ArraySlice<UInt8> = []
        if node.hasSemioticType {
            semioticType = semioticTypeString(lattice, id).bytes
            addContext(semioticType)
            addContext(surface + "+".bytes + semioticType)
            if node.attributes.contains(.counterSandhiNumber) {
                addContext(semioticType + "+S".bytes)
                addContext(surface + "+".bytes + semioticType + "+S".bytes)
            }
        }
        if node.hasSemioticType != true {
            var focus = surface
            if pronBytes.isEmpty != true {
                focus = surface + "+".bytes + pronBytes
            }
            addContext(focus)
        }

        if node.hasSemioticType {
            fa.add(1.0, "S", [semioticType])
            if 1 <= version {
                populateSalientContext(lattice, id, global, semioticType, &fa)
            }
        }
        populateCounterSandhi(lattice, id, &fa)
        populateContextSemiotic(lattice, id, &fa)
        populateLseqAswd(lattice, id, &fa)
        populateContextLetters(lattice, id, global.letters, &fa)
        populateDash(lattice, id, global, &fa)
    }

    func populateSalientContext(_ lattice: Lattice, _ id: Int, _ global: Global, _ identity: ArraySlice<UInt8>,
                                _ fa: inout FeatureScore) {
        let index = lattice.text.skipWhitespaces(lattice.nodes[id].begin)
        for token in global.salient.substrings {
            if let d = token.precedingDistance(index), d <= 32 {
                fa.raw(1.0, ["SALIENT:>=-32:".bytes, token.str[...], ":".bytes, identity])
            }
            if let d = token.followingDistance(index), d <= 16 {
                fa.raw(1.0, ["SALIENT:<=16:".bytes, token.str[...], ":".bytes, identity])
            }
        }
    }

    func populateDash(_ lattice: Lattice, _ id: Int, _ global: Global, _ fa: inout FeatureScore) {
        let node = lattice.nodes[id]
        let surface = lattice.surface(id)
        if (surface != "-" && surface != "・") || node.begin == 0 || node.end == lattice.size {
            return
        }
        let categories = lattice.text.categories
        if categories[node.begin - 1] == CharCategory.decimalDigit
            && categories[lattice.text.skipWhitespaces(node.end)] == CharCategory.decimalDigit {
            populateSalientContext(lattice, id, global, (surface + "/" + node.concatPron).bytes, &fa)
        }
    }

    func codePointsBefore(_ lattice: Lattice, _ begin: Int) -> ArraySlice<UInt8> {
        lattice.text.bytes(max(begin - 1, 0), begin)
    }

    func codePointsAfter(_ lattice: Lattice, _ end: Int) -> ArraySlice<UInt8> {
        lattice.text.bytes(end, min(end + 1, lattice.size))
    }

    func populateContextSemiotic(_ lattice: Lattice, _ id: Int, _ fa: inout FeatureScore) {
        let node = lattice.nodes[id]
        var leftShortest = -1
        var leftLongest = -1
        for l in lattice.prevNodes(id) where lattice.nodes[l].hasSemioticType {
            if leftShortest < 0 {
                leftShortest = l
                leftLongest = l
                continue
            }
            if lattice.nodes[leftShortest].begin < lattice.nodes[l].begin {
                leftShortest = l
                continue
            }
            if lattice.nodes[l].begin < lattice.nodes[leftLongest].begin {
                leftLongest = l
            }
        }
        var rightShortest = -1
        var rightLongest = -1
        for r in lattice.beginNodes[node.end] where lattice.hasEdge(id, r) && lattice.nodes[r].hasSemioticType {
            if rightShortest < 0 {
                rightShortest = r
                rightLongest = r
                continue
            }
            if lattice.nodes[r].end < lattice.nodes[rightShortest].end {
                rightShortest = r
                continue
            }
            if lattice.nodes[rightLongest].end < lattice.nodes[r].end {
                rightLongest = r
            }
        }
        if leftShortest < 0 && rightShortest < 0 {
            return
        }
        let identity = identity(lattice, id)
        if 0 <= leftShortest {
            fa.raw(1.0, [identity, ":LS_MIN:".bytes, semioticTypeString(lattice, leftShortest).bytes])
            fa.raw(0.5, [identity, ":LS_MAX:".bytes, semioticTypeString(lattice, leftLongest).bytes])
            fa.raw(1.0, [identity, ":LS_MIN-1:".bytes, codePointsBefore(lattice, lattice.nodes[leftShortest].begin)])
            fa.raw(0.5, [identity, ":LS_MAX-1:".bytes, codePointsBefore(lattice, lattice.nodes[leftLongest].begin)])
        }
        if 0 <= rightShortest {
            fa.raw(1.0, [identity, ":RS_MIN:".bytes, semioticTypeString(lattice, rightShortest).bytes])
            fa.raw(0.5, [identity, ":RS_MAX:".bytes, semioticTypeString(lattice, rightLongest).bytes])
            fa.raw(1.0, [identity, ":RS_MIN+1:".bytes, codePointsAfter(lattice, lattice.nodes[rightShortest].end)])
            fa.raw(0.5, [identity, ":RS_MAX+1:".bytes, codePointsAfter(lattice, lattice.nodes[rightLongest].end)])
        }
    }

    func populateCounterSandhi(_ lattice: Lattice, _ id: Int, _ fa: inout FeatureScore) {
        let node = lattice.nodes[id]
        let surface = lattice.surfaceBytes(id)
        let before = codePointsBefore(lattice, node.begin)
        let after = codePointsAfter(lattice, node.end)
        if node.attributes.contains(.counterSandhiNumber) {
            let pn = (node.parts.last?.pron ?? "").bytes
            fa.add(1.0, key: Array("CNT_S_NUM".utf8))
            fa.add(1.0, "CNT_S_NUM_S", [surface])
            fa.add(1.0, "CNT_S_NUM_PN", [pn])
            fa.raw(1.0, ["CNT_S_NUM_L1+PN:".bytes, before, "+".bytes, pn])
            fa.raw(1.0, ["CNT_S_NUM_PN+R1:".bytes, pn, "+".bytes, after])
            fa.raw(1.0, ["CNT_S_NUM_L1+SPN+R1:".bytes, before, "+".bytes, surface, "/".bytes, pn, "+".bytes, after])
            return
        }
        if node.attributes.contains(.counterSandhiSuffix) != true {
            return
        }
        fa.add(1.0, key: Array("CNT_S_SUF".utf8))
        let pron = node.concatPron.bytes
        fa.add(1.0, "CNT_S_SUF_SP", [surface, pron])
        if after.isEmpty != true {
            fa.raw(1.0, ["CNT_S_SUF_SP+R1:".bytes, surface, "/".bytes, pron, "+".bytes, after])
        }
        var num = -1
        for l in lattice.prevNodes(id) where lattice.nodes[l].semioticType == SemioticType.integer.rawValue {
            if num < 0 || lattice.nodes[l].begin < lattice.nodes[num].begin {
                num = l
            }
        }
        if num < 0 {
            return
        }
        fa.raw(1.0, ["CNT_S_SUF_L1+SP:".bytes, lattice.surfaceBytes(num), "+".bytes, surface, "/".bytes, pron])
        let beforeNum = codePointsBefore(lattice, lattice.nodes[num].begin)
        if beforeNum.isEmpty != true {
            fa.raw(1.0, ["CNT_S_SUF_L2+SP:".bytes, beforeNum, "+".bytes, surface, "/".bytes, pron])
            if after.isEmpty != true {
                fa.raw(1.0, ["CNT_S_SUF_L2+SP+R1:".bytes, beforeNum, "+".bytes, surface, "/".bytes, pron, "+".bytes, after])
            }
        }
    }

    func populateLseqAswd(_ lattice: Lattice, _ id: Int, _ fa: inout FeatureScore) {
        let node = lattice.nodes[id]
        if node.attributes.isDisjoint(with: [.aswd, .lseq]) {
            return
        }
        var type = "LSEQ"
        if node.attributes.contains(.aswd) {
            type = "ASWD"
        }
        fa.add(1.0, key: Array(type.utf8))
        let surface = Array(lattice.surfaceBytes(id))
        var vowels = 0
        var consonants = 0
        var maxConsonants = 0
        var maxVowels = 0
        var runConsonants = 0
        var runVowels = 0
        for c in surface {
            if 0x80 <= c {
                maxConsonants = max(runConsonants, maxConsonants)
                runConsonants = 0
                maxVowels = max(runVowels, maxVowels)
                runVowels = 0
                continue
            }
            if Populator.isAsciiVowel(c) {
                vowels += 1
                runVowels += 1
                maxConsonants = max(runConsonants, maxConsonants)
                runConsonants = 0
                continue
            }
            consonants += 1
            runConsonants += 1
            maxVowels = max(runVowels, maxVowels)
            runVowels = 0
        }
        maxConsonants = max(runConsonants, maxConsonants)
        maxVowels = max(runVowels, maxVowels)
        if 0 < maxConsonants {
            var bucket = String(maxConsonants)
            if 4 <= maxConsonants {
                bucket = ">=4"
            }
            fa.raw(1.0, [type.bytes, ":MAX_CONSECUTIVE_CONSONANTS:".bytes, bucket.bytes])
        }
        if 0 < maxVowels {
            var bucket = String(maxVowels)
            if 3 <= maxVowels {
                bucket = ">=3"
            }
            fa.raw(1.0, [type.bytes, ":MAX_CONSECUTIVE_VOWELS:".bytes, bucket.bytes])
        }
        if vowels != 0 || consonants != 0 {
            fa.raw(1.0, [type.bytes, ":VOWEL_TO_CONSONANT_RATIO:".bytes, Self.ratioBucket(vowels, consonants).bytes])
        }
        var length = String(surface.count)
        if 6 <= surface.count {
            length = "6+"
        }
        fa.raw(1.0, [type.bytes, ":LEN".bytes, length.bytes])
    }

    static func ratioBucket(_ vowels: Int, _ consonants: Int) -> String {
        if vowels == 0 {
            return "0"
        }
        if consonants == 0 {
            return "inf"
        }
        if vowels == consonants {
            return "1"
        }
        var num = vowels
        var denom = consonants
        var bucket = ""
        if denom < num {
            swap(&num, &denom)
            bucket = "1 + "
        }
        let bounds: [(Int, Int, String)] = [(6, 1, "(0, 1/6]"), (5, 1, "(1/6, 1/5]"), (4, 1, "(1/5, 1/4]"), (3, 1, "(1/4, 1/3]"),
                                            (2, 1, "(1/3, 1/2]"), (3, 2, "(1/2, 2/3]"), (4, 3, "(2/3, 3/4]"), (5, 4, "(3/4, 4/5]"),
                                            (6, 5, "(4/5, 5/6]")]
        for (a, b, label) in bounds where num * a <= b * denom {
            return bucket + label
        }
        return bucket + "(5/6, 1]"
    }

    func populateContextLetters(_ lattice: Lattice, _ id: Int, _ letters: CodePointDistances, _ fa: inout FeatureScore) {
        if letters.left.isEmpty {
            return
        }
        let window = 20
        let node = lattice.nodes[id]
        var preceding: Int?
        if 0 < node.begin, let d = letters.left[node.begin - 1], d + 1 <= window {
            preceding = d + 1
        }
        var following: Int?
        if let d = letters.right[node.end], d + 1 <= window {
            following = d + 1
        }
        if preceding == nil && following == nil {
            return
        }
        let text = lattice.text
        let identity = identity(lattice, id)
        let first = text.categories[node.surfaceBegin]
        let populateLetter = node.hasSemioticType || CharCategory.isPunct(first) || CharCategory.isSymbol(first)
        if let d = preceding {
            let i = node.begin - d
            if populateLetter || d != 1 {
                fa.add(1.0, "LEFT_LETTER", [text.bytes(i, i + 1), identity])
            }
            fa.add(1.0, "LEFT_LETTER_CATEGORY", [text.categories[i..<(i + 1)], identity])
        }
        if let d = following {
            let i = node.end + d - 1
            if populateLetter || d != 1 {
                fa.add(1.0, "RIGHT_LETTER", [text.bytes(i, i + 1), identity])
            }
            fa.add(1.0, "RIGHT_LETTER_CATEGORY", [text.categories[i..<(i + 1)], identity])
        }
    }
}
