// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.
import Foundation

/// mecari JapaneseLatticePopulator: dictionary matches, unknown words and fallbacks.
final class Populator {
    let lattice: Lattice
    let lexicon: Lexicon
    var validBoundaries: [Bool] = []
    /// Spans of semiotic nodes, in insertion order (a hash set in the C++).
    var semioticSpans: [(Int, Int)] = []

    let suffixWords: SuffixWordVerbalizer?
    let money: MonetaryData?
    let foreignToKana: ForeignToKana?

    init(lattice: Lattice, lexicon: Lexicon, suffixWords: SuffixWordVerbalizer?, money: MonetaryData?, foreignToKana: ForeignToKana?) {
        self.money = money
        self.foreignToKana = foreignToKana
        self.lattice = lattice
        self.lexicon = lexicon
        self.suffixWords = suffixWords
    }

    var text: MecariText { lattice.text }

    func populate() {
        populateValidBoundaries()
        populateDictionaryMatches()
        populateAfterDictionary()
        populateUnknownNodes()
        populateFallback()
        finishSemiotics()
        if let v = suffixWords {
            applyNumberSuffix(v)
        }
    }

    func populateAfterDictionary() {
        let numericSpans = NumericSpans.find(text)
        populateNumbers(numericSpans)
        if let m = money {
            populateMoney(m, numericSpans)
        }
        populateIterationMark()
    }

    func isValidNode(_ span: Span) -> Bool {
        validBoundaries[span.beginWs] && validBoundaries[span.end]
    }

    // MARK: Boundaries

    private static let nonSpaceSegmentedScripts: Set<String> = ["Hani", "Hira", "Jpan", "Kana", "Hrkt", "Thai", "Laoo", "Khmr", "Mymr"]

    static func isLowerThenUpper(_ a: GeneralCategory, _ b: GeneralCategory) -> Bool {
        a == .lowercaseLetter && (b == .uppercaseLetter || b == .titlecaseLetter)
    }

    static func isLatticeBoundaryAllowed(_ cp1: UInt32, _ cp2: UInt32, _ p1: CodePointProperties, _ p2: CodePointProperties) -> Bool {
        let cat1 = p1.generalCategory
        let cat2 = p2.generalCategory
        if cat1 == cat2 || (cat1.isLetter && cat2.isLetter) {
            let script = p1.script
            if script == p2.script {
                if cat1 == .decimalDigitNumber {
                    return false
                }
                if script != "Zyyy" && script != "Zinh" && nonSpaceSegmentedScripts.contains(script) != true
                    && isLowerThenUpper(cat1, cat2) != true {
                    return false
                }
            }
        }
        if cp1 == 0x200D || cp2 == 0x200D {
            return false
        }
        if (0x20D0 <= cp2 && cp2 <= 0x20F0) || (0xFE00 <= cp2 && cp2 <= 0xFE0F) || (0x1F3FB <= cp2 && cp2 <= 0x1F3FF)
            || (0xE0020 <= cp2 && cp2 <= 0xE0040) || (0xE005B <= cp2 && cp2 <= 0xE007F) {
            return false
        }
        return true
    }

    static func isKanaBoundaryAllowed(_ cp1: UInt32, _ cp2: UInt32) -> Bool {
        let invalidHiragana: Set<UInt32> = [0x3041, 0x3043, 0x3045, 0x3047, 0x3049, 0x3083, 0x3085, 0x3087, 0x308E, 0x30FC]
        let invalidKatakana: Set<UInt32> = [0x30A1, 0x30A3, 0x30A5, 0x30A7, 0x30A9, 0x30E3, 0x30E5, 0x30E7, 0x30EE, 0x30FC]
        let isHiragana = (0x3041 <= cp1 && cp1 <= 0x3096) || cp1 == 0x30FC
        let isKatakana = (0x30A1 <= cp1 && cp1 <= 0x30FA) || cp1 == 0x30FC
        if isHiragana && invalidHiragana.contains(cp2) {
            return false
        }
        if isKatakana && invalidKatakana.contains(cp2) {
            return false
        }
        return true
    }

    func populateValidBoundaries() {
        let n = text.count
        validBoundaries = Array(repeating: false, count: n + 1)
        if n == 0 {
            return
        }
        validBoundaries[0] = true
        if 1 < n {
            for i in 1..<n {
                let a = text.scalars[i - 1]
                let b = text.scalars[i]
                validBoundaries[i] = Self.isLatticeBoundaryAllowed(a, b, text.properties[i - 1], text.properties[i])
                    && Self.isKanaBoundaryAllowed(a, b)
            }
        }
        validBoundaries[n] = true
    }

    // MARK: Dictionary

    private func insertEntry(_ entry: [PronPart], _ span: Span) {
        let id = lattice.insert(span)
        if entry.isEmpty {
            lattice.nodes[id].parts = [PronPart(pron: SpecialPron.unknown)]
        } else {
            lattice.nodes[id].parts = entry
        }
    }

    func populateDictionaryMatches() {
        let n = text.count
        var span = Span()
        while span.begin < n {
            span.beginWs = span.begin
            span.begin = text.skipWhitespaces(span.begin)
            if span.begin == n {
                break
            }
            let start = text.offsets[span.begin]
            let matches = text.utf8.withUnsafeBytes { b in
                lexicon.prefixSearch(UnsafeRawBufferPointer(rebasing: b[start...]))
            }
            for (length, id) in matches {
                for entry in lexicon.entries(id) {
                    var pos = span.begin + 1
                    while text.offsets[pos] < start + length {
                        pos += 1
                    }
                    span.end = pos
                    if isValidNode(span) != true {
                        continue
                    }
                    insertEntry(entry, span)
                }
            }
            span.begin += 1
        }
    }

    private func populateDictionaryExactMatches(_ key: String, _ span: Span) -> Bool {
        guard let id = lexicon.lookup(key) else {
            return false
        }
        var inserted = false
        for entry in lexicon.entries(id) {
            insertEntry(entry, span)
            inserted = true
        }
        return inserted
    }

    // MARK: Iteration mark 々

    func populateIterationMark() {
        let n = text.count
        if n < 2 {
            return
        }
        for i in 1..<n where text.scalars[i] == 0x3005 {
            for node in lattice.endNodes[i] {
                let l = lattice.nodes[node]
                if l.begin != i - 1 || l.parts.count != 1 || isSpecialPron(l.parts[0].pron) {
                    continue
                }
                let inserted = lattice.insert(i, i, i + 1)
                lattice.nodes[inserted].parts = [PronPart(pron: l.parts[0].pron, accents: l.parts[0].accents, spelling: "々")]
                lattice.addConstraint(node, inserted)
            }
        }
    }

    // MARK: Unknown words

    func findUnknownNode(from: Int) -> Span {
        var i = from
        while i < text.count {
            if let end = UnknownMatcher(text: text).match(i) {
                return Span(beginWs: text.findLastPrecedingSpace(i), begin: i, end: end)
            }
            i += 1
        }
        return Span()
    }

    func populateUnknownNodes() {
        var cur = Span()
        while true {
            cur = findUnknownNode(from: cur.end)
            if cur.found != true {
                break
            }
            let longest = lattice.longestBegin[cur.beginWs]
            if 0 <= longest {
                let longestEnd = lattice.nodes[longest].end
                if cur.end <= longestEnd {
                    cur.end = longestEnd
                    continue
                }
                if longestEnd + 2 == cur.end {
                    let next = lattice.longestBegin[longestEnd]
                    if 0 <= next && lattice.surface(next) == "'s" {
                        cur.end = lattice.nodes[next].end
                        continue
                    }
                }
            }
            if let semiotic = longestSemioticNode(beginAt: cur.beginWs) {
                if cur.end < lattice.nodes[semiotic].end {
                    cur.end = lattice.nodes[semiotic].end
                }
                continue
            }
            if lattice.endNodes[cur.end].contains(where: { lattice.nodes[$0].hasSemioticType }) {
                continue
            }
            var allowOov = lattice.beginNodes[cur.beginWs].isEmpty
            if allowOov != true && text.properties[cur.begin].isCaseSensitive {
                let surface = Array(text.bytes(cur.begin, cur.end))
                if let quote = surface.firstIndex(of: UInt8(ascii: "'")) {
                    allowOov = quote != surface.count - 1
                }
            }
            if isValidNode(cur) {
                populateUnknown(cur, allowOov: allowOov)
            }
        }
    }

    private func longestSemioticNode(beginAt begin: Int) -> Int? {
        var result: Int?
        for id in lattice.beginNodes[begin] where lattice.nodes[id].hasSemioticType {
            if result == nil || lattice.nodes[result ?? id].end < lattice.nodes[id].end {
                result = id
            }
        }
        return result
    }

    func populateUnknown(_ span: Span, allowOov: Bool = true) {
        let original = text.string(span.begin, span.end)
        var found = false
        let folded = original.folding(options: .caseInsensitive, locale: nil)
        if folded != original && isValidNode(span) {
            found = populateDictionaryExactMatches(folded, span)
        }
        if found != true {
            let nfkc = original.precomposedStringWithCompatibilityMapping
            if nfkc != original && isValidNode(span) {
                found = populateDictionaryExactMatches(nfkc, span)
            }
        }
        if found != true && allowOov {
            let id = lattice.insert(span)
            populateOovPron(id)
            lattice.nodes[id].attributes.insert(.unknown)
        }
    }

    // MARK: OOV pronunciations

    func populateOovPron(_ id: Int) {
        let node = lattice.nodes[id]
        let scalars = text.scalars[node.surfaceBegin..<node.end]
        let isKana = scalars.isEmpty != true && scalars.allSatisfy { c in
            let script = UnicodeTable.properties(c).script
            return c == 0x30FC || script == "Kana" || script == "Hira"
        }
        if isKana {
            lattice.nodes[id].parts = [PronPart(pron: Self.kanaToHiraganaReading(lattice.surface(id)))]
            return
        }
        if (node.begin..<node.end).contains(where: { CharCategory.isLetter(text.categories[$0]) }) != true {
            lattice.nodes[id].parts = [PronPart(pron: SpecialPron.unknown)]
            return
        }
        var transliterated = false
        if let ftk = foreignToKana, let prons = ftk.transliterate(lattice.surface(id)) {
            lattice.nodes[id].parts = prons.map { PronPart(pron: $0) }
            lattice.nodes[id].attributes.insert(.aswd)
            transliterated = true
        }
        if populateLseq(id) != true && transliterated != true {
            lattice.nodes[id].parts = [PronPart(pron: SpecialPron.unknown)]
        }
    }

    static func isLseqCandidate(_ surface: [UInt8]) -> Bool {
        if surface.allSatisfy(isAsciiAlpha) != true {
            return false
        }
        if surface.count <= 4 {
            return true
        }
        let vowels = surface.filter(isAsciiVowel).count
        if vowels == 0 || vowels == surface.count {
            return true
        }
        let upper = surface.filter { UInt8(ascii: "A") <= $0 && $0 <= UInt8(ascii: "Z") }.count
        return surface.count - upper <= 1
    }

    static func isAsciiAlpha(_ c: UInt8) -> Bool {
        (UInt8(ascii: "A") <= c && c <= UInt8(ascii: "Z")) || (UInt8(ascii: "a") <= c && c <= UInt8(ascii: "z"))
    }

    static func isAsciiVowel(_ c: UInt8) -> Bool {
        let u = c & 0xDF
        return u == UInt8(ascii: "A") || u == UInt8(ascii: "E") || u == UInt8(ascii: "I") || u == UInt8(ascii: "O") || u == UInt8(ascii: "U")
            || u == UInt8(ascii: "Y")
    }

    static let asciiLetters = ["えー", "びー", "しー", "でぃー", "いー", "えふ", "じー", "えいち", "あい", "じぇー", "けー", "える", "えむ",
                               "えぬ", "おー", "ぴー", "きゅー", "あーる", "えす", "てぃー", "ゆー", "ぶい", "だぶりゅー", "えっくす", "わい", "ぜっと"]

    func populateLseq(_ id: Int) -> Bool {
        let surface = Array(lattice.surfaceBytes(id))
        if surface.allSatisfy(Self.isAsciiAlpha) != true || Self.isLseqCandidate(surface) != true {
            return false
        }
        var target = id
        let parts = lattice.nodes[id].parts
        if parts.isEmpty != true && (parts.count != 1 || parts[0].pron != SpecialPron.unknown) {
            let node = lattice.nodes[id]
            target = lattice.insert(node.begin, node.surfaceBegin, node.end)
            lattice.nodes[target].attributes.insert(.unknown)
        }
        lattice.nodes[target].parts = surface.map { c in
            PronPart(pron: Self.asciiLetters[Int((c & 0xDF) - UInt8(ascii: "A"))], accents: [1], spelling: String(UnicodeScalar(c)))
        }
        lattice.nodes[target].attributes.insert(.lseq)
        return true
    }

    static func kanaToHiraganaReading(_ kana: String) -> String {
        let pairs: [(String, String)] = [
            ("ㇰ", "く"), ("ㇱ", "し"), ("ㇲ", "す"), ("ㇳ", "と"), ("ㇴ", "ぬ"), ("ㇵ", "は"), ("ㇶ", "ひ"), ("ㇷ", "ふ"), ("ㇸ", "へ"),
            ("ㇹ", "ほ"), ("ㇺ", "む"), ("ㇻ", "ら"), ("ㇼ", "り"), ("ㇽ", "る"), ("ㇾ", "れ"), ("ㇿ", "ろ"), ("ヵ", "か"),
            ("ㇷ゚", "ぷ"), ("セ゚", "せ"), ("ツ゚", "とぅ"), ("ト゚", "とぅ"), ("ヶ", "か"), ("ゕ", "か"), ("ゖ", "け"),
        ]
        let scalars = Array(kana.unicodeScalars)
        var replaced = String.UnicodeScalarView()
        var i = 0
        outer: while i < scalars.count {
            for (from, to) in pairs {
                let f = Array(from.unicodeScalars)
                if i + f.count <= scalars.count && Array(scalars[i..<(i + f.count)]) == f {
                    replaced.append(contentsOf: to.unicodeScalars)
                    i += f.count
                    continue outer
                }
            }
            replaced.append(scalars[i])
            i += 1
        }
        var out = String.UnicodeScalarView()
        for s in replaced {
            let v = s.value
            if (0x30A1 <= v && v <= 0x30F6) || v == 0x30FD || v == 0x30FE {
                out.append(UnicodeScalar(v - 0x60) ?? s)
            } else {
                out.append(s)
            }
        }
        return String(out)
    }

    // MARK: Fallback

    func populateFallback() {
        while true {
            var inserted = false
            var pos = 0
            while pos < lattice.size {
                let hasRight = lattice.beginNodes[pos].isEmpty != true
                let hasLeft = lattice.endNodes[pos].isEmpty != true
                let begin = text.skipWhitespaces(pos)
                if hasLeft != true && hasRight {
                    var span = Span(beginWs: pos, begin: pos, end: pos)
                    while 0 < span.beginWs {
                        span.beginWs = text.findLastPrecedingSpace(span.beginWs - 1)
                        span.begin = text.skipWhitespaces(span.beginWs)
                        if 0 < span.size && isValidNode(span) {
                            populateUnknown(span)
                            inserted = true
                            break
                        }
                        if span.beginWs == pos {
                            break
                        }
                    }
                }
                if hasLeft && hasRight != true {
                    var span = Span(beginWs: pos, begin: begin, end: begin + 1)
                    while span.end <= lattice.size {
                        if 0 < span.size && isValidNode(span) {
                            populateUnknown(span)
                            inserted = true
                            break
                        }
                        span.end += 1
                    }
                }
                pos = begin + 1
            }
            if inserted != true {
                break
            }
        }
    }
}

func isSpecialPron(_ pron: String) -> Bool {
    pron == SpecialPron.empty || pron == SpecialPron.unknown || pron.hasPrefix("sil")
}

/// japanese_lattice_populator.cc MatchUnknown, written out by hand (subako text matchers do not backtrack).
struct UnknownMatcher {
    let text: MecariText

    private static let nativeScripts: Set<String> = ["Hani", "Hira", "Jpan", "Kana", "Hrkt"]

    func match(_ from: Int) -> Int? {
        if let end = numbers(from) {
            return end
        }
        if let end = katakana(from) {
            return end
        }
        if let end = latin(from) {
            return end
        }
        if let end = emoji(from) {
            return end
        }
        return foreignScript(from)
    }

    private func numbers(_ from: Int) -> Int? {
        var i = from
        while i < text.count && text.properties[i].generalCategory.isNumber {
            i += 1
        }
        if i == from {
            return nil
        }
        return i
    }

    private func isKatakanaLetter(_ i: Int) -> Bool {
        text.properties[i].block == Block.katakana && text.scalars[i] != 0x30FB
    }

    private func katakana(_ from: Int) -> Int? {
        if text.count <= from || isKatakanaLetter(from) != true {
            return nil
        }
        let invalidStarters: Set<UInt32> = [0x30A1, 0x30A3, 0x30A5, 0x30A7, 0x30A9, 0x30E3, 0x30E5, 0x30E7, 0x308E, 0x30FC]
        if invalidStarters.contains(text.scalars[from]) {
            return nil
        }
        var i = from + 1
        while i < text.count && isKatakanaLetter(i) {
            i += 1
        }
        return i
    }

    private func latin(_ from: Int) -> Int? {
        if text.count <= from || text.properties[from].hasLatin != true {
            return nil
        }
        var prev = text.properties[from].generalCategory
        var i = from + 1
        while i < text.count {
            var j = i
            if text.scalars[j] == 0x27 {
                j += 1
            }
            if text.count <= j || text.properties[j].hasLatin != true {
                break
            }
            let cat = text.properties[j].generalCategory
            if Populator.isLowerThenUpper(prev, cat) {
                break
            }
            prev = cat
            i = j + 1
        }
        return i
    }

    private func emoji(_ from: Int) -> Int? {
        let n = text.count
        if n <= from {
            return nil
        }
        let p = text.properties
        if from + 1 < n && p[from].isRegionalIndicator && p[from + 1].isRegionalIndicator {
            return from + 2
        }
        if p[from].isEmoji != true {
            return nil
        }
        var i = from + 1
        do {
            var j = i
            if j < n && p[j].isEmojiModifier {
                j += 1
            }
            var tags = 0
            while j < n && ((0xE0020 <= text.scalars[j] && text.scalars[j] <= 0xE0040) || (0xE005B <= text.scalars[j] && text.scalars[j] <= 0xE007E)) {
                j += 1
                tags += 1
            }
            if 0 < tags && j < n && text.scalars[j] == 0xE007F {
                return j + 1
            }
        }
        do {
            var j = i
            if j < n && p[j].isVariationSelector {
                j += 1
            }
            if j < n && p[j].block == Block.combiningMarksForSymbols {
                return j + 1
            }
        }
        if i < n && p[i].isVariationSelector {
            i += 1
        }
        if i < n && p[i].isEmojiModifier {
            i += 1
        }
        while i + 1 < n && text.scalars[i] == 0x200D && p[i + 1].isEmoji {
            i += 2
            if i < n && p[i].isVariationSelector {
                i += 1
            }
            if i < n && p[i].isEmojiModifier {
                i += 1
            }
        }
        return i
    }

    private func foreignScript(_ from: Int) -> Int? {
        if text.count <= from {
            return nil
        }
        let script = text.properties[from].script
        if script == "Zyyy" || script == "Zinh" || Self.nativeScripts.contains(script) {
            return nil
        }
        var prev = text.properties[from].generalCategory
        var i = from + 1
        while i < text.count {
            let s = text.properties[i].script
            if s != "Zinh" && s != script {
                break
            }
            let cat = text.properties[i].generalCategory
            if Populator.isLowerThenUpper(prev, cat) {
                break
            }
            prev = cat
            i += 1
        }
        if i == from + 1 {
            return nil
        }
        return i
    }
}
