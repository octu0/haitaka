// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// counter_suffix/suffix_word_verbalizer and suffix_word_verbalizer_rules: sound changes between a number and a counter.
struct SuffixWordVerbalizer {
    struct Word {
        var unidicCategory: String?
        var canonicalPron: String?
    }

    struct Replacements {
        var num: String?
        var suf: String?
        var preserve: Bool
    }

    struct ExceptionRule {
        var codePointBeforeNe: [String]?
        var num: [(codePointBefore: String?, eq: [Int], pron: Replacements)]?
        var lastDigit: [(eq: [Int], pron: Replacements)]?
        var numText: [(eq: [String], pron: Replacements)]?
        var otherwise: Replacements?
    }

    struct Matcher {
        var val: Int
        var sokuon: Bool
        var replace: String?
        var suf: Int
        var sufReplace: String?
        var decimalFractionDigitsCountLt: Int
    }

    enum Change {
        case none
        case voice
        case devoice
        case replace(String)
    }

    struct Euphony {
        var numberSuffixToReplace = ""
        var numberSuffixReplacement = ""
        var counterChange = Change.none
        var preserve = false

        var found: Bool {
            if numberSuffixReplacement.isEmpty != true || preserve {
                return true
            }
            if case .none = counterChange {
                return false
            }
            return true
        }
    }

    enum GeneralCategory: Int {
        case none = 0, default1, default2, default3, default4, default5, default6, default7, default8, default9, default10
        case kilo, kaiFloor
    }

    let words: [String: [String: Word]]
    let exceptionRules: [String: ExceptionRule]
    let unidicRules: [String: [Matcher]]
    let generalRules: [Int: [Matcher]]

    init(table: FlatTable) throws {
        guard let map = table.table(0), let rules = table.table(1) else {
            throw MecariError.badModel("suffix word verbalizer")
        }
        var words: [String: [String: Word]] = [:]
        for entry in map.tables(0) {
            var ws: [String: Word] = [:]
            for w in entry.tables(1) {
                ws[w.string(0) ?? ""] = Word(unidicCategory: w.string(1), canonicalPron: w.string(2))
            }
            words[entry.string(0) ?? ""] = ws
        }
        self.words = words

        func replacements(_ t: FlatTable?) -> Replacements {
            Replacements(num: t?.string(0), suf: t?.string(1), preserve: t?.uint8(2) == 1)
        }
        func ubytes(_ t: FlatTable, _ id: Int) -> [Int] {
            guard let b = t.bytes(id) else {
                return []
            }
            return b.map { Int($0) }
        }
        let exceptionValues = rules.tables(1).map { v in
            var rule = ExceptionRule()
            if v.has(0) {
                rule.codePointBeforeNe = v.strings(0)
            }
            if v.has(1) {
                rule.num = v.tables(1).map { m in (m.string(0), ubytes(m, 1), replacements(m.table(2))) }
            }
            if v.has(2) {
                rule.lastDigit = v.tables(2).map { m in (ubytes(m, 0), replacements(m.table(1))) }
            }
            if v.has(3) {
                rule.numText = v.tables(3).map { m in (m.strings(0), replacements(m.table(1))) }
            }
            if let o = v.table(4) {
                rule.otherwise = replacements(o.table(0))
            }
            return rule
        }
        var exceptionRules: [String: ExceptionRule] = [:]
        for m in rules.tables(0) {
            exceptionRules[m.string(0) ?? ""] = exceptionValues[Int(m.uint32(1))]
        }
        self.exceptionRules = exceptionRules

        func matchers(_ t: FlatTable, _ id: Int) -> [Matcher] {
            t.tables(id).map { m in
                Matcher(val: Int(m.uint8(0)), sokuon: m.uint8(1) == 1, replace: m.string(2), suf: Int(m.uint8(3)),
                        sufReplace: m.string(4), decimalFractionDigitsCountLt: Int(m.uint8(5)))
            }
        }
        let unidicValues = rules.tables(3).map { matchers($0, 0) }
        var unidicRules: [String: [Matcher]] = [:]
        for m in rules.tables(2) {
            unidicRules[m.string(0) ?? ""] = unidicValues[Int(m.uint32(1))]
        }
        self.unidicRules = unidicRules
        var generalRules: [Int: [Matcher]] = [:]
        for r in rules.tables(4) {
            generalRules[Int(r.uint8(0))] = matchers(r, 1)
        }
        self.generalRules = generalRules
    }

    static func asciiLower(_ s: String) -> String {
        String(decoding: s.utf8.map { c in
            if 0x41 <= c && c <= 0x5A {
                return c + 0x20
            }
            return c
        }, as: UTF8.self)
    }

    func word(_ suffix: String, _ reading: String) -> Word? {
        words[Self.asciiLower(suffix)]?[reading]
    }

    func isCounterSuffix(_ suffix: String, _ reading: String) -> Bool {
        word(suffix, reading) != nil
    }

    /// Returns the rewritten (last number word, counter) readings, or nil when nothing changes.
    func verbalize(number: String, suffix: String, numberReading: String, suffixReading: String, decimalFractionDigits: Int,
                   codePointBefore: String) -> (String, String)? {
        var normalized = suffixReading
        func setResult(_ match: Euphony) -> (String, String)? {
            var outNumber = numberReading
            if match.numberSuffixReplacement.isEmpty != true {
                let keep = numberReading.utf8.count - match.numberSuffixToReplace.utf8.count
                outNumber = String(decoding: Array(numberReading.utf8.prefix(keep)), as: UTF8.self) + match.numberSuffixReplacement
            }
            let outSuffix = Self.rewrite(normalized, match.counterChange)
            if outNumber != numberReading || outSuffix != suffixReading {
                return (outNumber, outSuffix)
            }
            return nil
        }
        func defaultResult() -> (String, String)? {
            if normalized != suffixReading {
                return (numberReading, normalized)
            }
            return nil
        }

        var exception = exceptionRules[suffix]
        if exception == nil {
            exception = exceptionRules[suffix + "\t" + suffixReading]
        }
        if let rule = exception {
            let match = Self.applyException(rule, number, numberReading, codePointBefore)
            if match.found {
                return setResult(match)
            }
        }
        if let w = word(suffix, suffixReading) {
            if let c = w.canonicalPron {
                normalized = c
            }
            if let category = w.unidicCategory, let rule = unidicRules[category] {
                let match = Self.apply(rule, decimalFractionDigits, numberReading)
                if match.found {
                    return setResult(match)
                }
                return defaultResult()
            }
        }
        let category = Self.generalCategory(suffix, normalized)
        if let rule = generalRules[category.rawValue] {
            let match = Self.apply(rule, decimalFractionDigits, numberReading)
            if match.found {
                return setResult(match)
            }
        }
        return defaultResult()
    }

    static func rewrite(_ reading: String, _ change: Change) -> String {
        switch change {
        case .none:
            return reading
        case .replace(let r):
            return r
        case .voice, .devoice:
            var scalars = Array(reading.unicodeScalars.map(\.value))
            if scalars.isEmpty {
                return ""
            }
            var w = scalars[0]
            if case .voice = change {
                if (0x304B <= w && w <= 0x3061 && w % 2 == 1) || (0x3064 <= w && w <= 0x3068 && w % 2 == 0)
                    || (0x306F <= w && w <= 0x307B && w % 3 == 0) {
                    w += 1
                }
                if w == 0x308F {
                    w = 0x3070
                }
            } else {
                if 0x306F <= w && w <= 0x307B && w % 3 == 0 {
                    w += 2
                }
                if w == 0x308F {
                    w = 0x3071
                }
            }
            scalars[0] = w
            var out = ""
            for s in scalars {
                out.unicodeScalars.append(Unicode.Scalar(s)!)
            }
            return out
        }
    }

    static func apply(_ matchers: [Matcher], _ decimalFractionDigits: Int, _ r: String) -> Euphony {
        func make(_ m: Matcher, _ toReplace: String, _ sokuon: String = "") -> Euphony {
            var result = Euphony()
            if m.decimalFractionDigitsCountLt != 0 && m.decimalFractionDigitsCountLt <= decimalFractionDigits {
                return result
            }
            switch m.suf {
            case 1:
                result.counterChange = .voice
            case 2:
                result.counterChange = .devoice
            default:
                if let s = m.sufReplace {
                    result.counterChange = .replace(s)
                }
            }
            if let rep = m.replace {
                result.numberSuffixToReplace = toReplace
                result.numberSuffixReplacement = rep
                return result
            }
            if m.sokuon {
                if sokuon.isEmpty {
                    return result
                }
                result.numberSuffixToReplace = toReplace
                result.numberSuffixReplacement = sokuon
            }
            return result
        }
        let bytes = Array(r.utf8)
        func ends(_ s: String) -> Bool {
            let b = Array(s.utf8)
            return b.count <= bytes.count && Array(bytes.suffix(b.count)) == b
        }
        func endsBeforeLast(_ s: String) -> Bool {
            let b = Array(s.utf8)
            return b.count + 3 <= bytes.count && Array(bytes[(bytes.count - 3 - b.count)..<(bytes.count - 3)]) == b
        }
        for m in matchers {
            switch m.val {
            case 1:
                if ends("いち") {
                    return make(m, "いち", "いっ")
                }
            case 3:
                if ends("さん") {
                    return make(m, "さん")
                }
            case 4:
                if ends("よん") {
                    return make(m, "よん", "よっ")
                }
            case 6:
                if ends("ろく") {
                    return make(m, "ろく", "ろっ")
                }
            case 7:
                if ends("なな") {
                    return make(m, "なな")
                }
            case 8:
                if ends("はち") {
                    return make(m, "はち", "はっ")
                }
            case 9:
                if 9 <= bytes.count && endsBeforeLast("きゅ") {
                    if ends("ー") {
                        return make(m, "きゅー")
                    }
                    if ends("う") {
                        return make(m, "きゅう")
                    }
                }
            case 10:
                if 9 <= bytes.count && endsBeforeLast("じゅ") {
                    if ends("ー") {
                        return make(m, "じゅー", "じゅっ")
                    }
                    if ends("う") {
                        return make(m, "じゅう", "じゅっ")
                    }
                }
            case 100:
                if 9 <= bytes.count && ends("ゃく") {
                    let c = String(decoding: bytes[(bytes.count - 9)..<(bytes.count - 6)], as: UTF8.self)
                    switch c {
                    case "ひ": return make(m, "ひゃく", "ひゃっ")
                    case "び": return make(m, "びゃく", "びゃっ")
                    case "ぴ": return make(m, "ぴゃく", "ぴゃっ")
                    default: break
                    }
                }
            case 101:
                if ends("せん") {
                    return make(m, "せん")
                }
                if ends("ぜん") {
                    return make(m, "ぜん")
                }
            case 102:
                if ends("まん") {
                    return make(m, "まん")
                }
            case 90:
                if ends("ぜろ") {
                    return make(m, "ぜろ")
                }
            case 91:
                if ends("なに") {
                    return make(m, "なに")
                }
            case 92:
                if ends("なん") {
                    return make(m, "なん")
                }
            default:
                return Euphony()
            }
        }
        return Euphony()
    }

    static func applyException(_ rule: ExceptionRule, _ numberIn: String, _ numberReading: String,
                               _ codePointBefore: String) -> Euphony {
        var result = Euphony()
        func make(_ p: Replacements) -> Euphony {
            if p.preserve {
                result.preserve = true
                return result
            }
            if let n = p.num {
                result.numberSuffixToReplace = numberReading
                result.numberSuffixReplacement = n
            }
            if let s = p.suf {
                result.counterChange = .replace(s)
            }
            return result
        }
        if let ne = rule.codePointBeforeNe, codePointBefore.isEmpty != true, ne.contains(codePointBefore) {
            return result
        }
        var number = numberIn
        if let nums = rule.num {
            var num = -1
            switch number {
            case "10", "十": num = 10
            case "14", "十四": num = 14
            case "17", "十七": num = 17
            case "24", "二十四": num = 24
            case "27", "二十七": num = 27
            default:
                if 1 < number.utf8.count && number.utf8.first == 0x30 {
                    number = String(number.dropFirst())
                }
                let scalars = Array(number.unicodeScalars)
                if scalars.count == 1 {
                    num = NumberVerbalization.digitArabicOrKanji(scalars[0].value)
                }
            }
            if num != -1 {
                for m in nums where m.codePointBefore == nil || m.codePointBefore == codePointBefore {
                    if m.eq.contains(num) {
                        return make(m.pron)
                    }
                }
            }
        }
        if let lastDigits = rule.lastDigit, let last = number.unicodeScalars.last {
            let d = NumberVerbalization.digitArabicOrKanji(last.value)
            if d != -1 {
                for m in lastDigits where m.eq.contains(d) {
                    return make(m.pron)
                }
            }
        }
        if let texts = rule.numText {
            for m in texts where m.eq.contains(number) {
                return make(m.pron)
            }
        }
        if let o = rule.otherwise {
            return make(o)
        }
        return result
    }

    static func generalCategory(_ s: String, _ r: String) -> GeneralCategory {
        if (s == "F" || s == "階") && r == "かい" {
            return .kaiFloor
        }
        if (s.hasPrefix("キロ") || s.hasPrefix("k") || s.hasPrefix("K")) && r.hasPrefix("きろ") {
            return .kilo
        }
        let rb = Array(r.utf8)
        if rb.count < 3 || rb[0] != 0xE3 {
            return .none
        }
        let isX81 = rb[1] == 0x81
        if isX81 != true && rb[1] != 0x82 {
            return .none
        }
        let u2 = rb[2]
        var r1 = ""
        if 3 < rb.count {
            r1 = String(decoding: rb[3..<min(6, rb.count)], as: UTF8.self)
        }
        if isX81 {
            if (0x82 <= u2 && u2 <= 0xA2 && u2 % 2 == 0 && u2 != 0x98) || (0xB0 <= u2 && u2 <= 0xBC && u2 % 3 == 2)
                || [0xA5, 0xA7, 0xA9, 0xBE, 0xBF].contains(u2) {
                return .default1
            }
        } else {
            if u2 == 0x80 || u2 == 0x81 || u2 == 0x82 || (0x89 <= u2 && u2 <= 0x8D) {
                return .default1
            }
        }
        if u2 == 0x98 {
            if r1 == "ゃ" || r1 == "ゅ" || r1 == "ょ" {
                return .default2
            }
            return .default4
        }
        if isX81 && 0xAA <= u2 && u2 <= 0xAE {
            if (s.hasPrefix("ナノ") || s.hasPrefix("n")) && r.hasPrefix("なの") {
                return .none
            }
            return .default3
        }
        let scalars = Array(s.unicodeScalars).map { UnicodeTable.properties($0) }
        let isKaKiKuKeKo = isX81 && 0x8B <= u2 && u2 <= 0x93 && u2 % 2 == 1
        var head = false
        if let first = scalars.first {
            head = first.hasLatin || s.hasPrefix("%") || (first.hasKatakana && (scalars.count == 1 || scalars[1].hasKatakana))
        }
        if head {
            if isKaKiKuKeKo {
                return .default5
            }
            if isX81 && 0xB0 <= u2 && u2 <= 0xBD && u2 % 3 != 1 {
                return .default6
            }
        }
        if isKaKiKuKeKo {
            return .default7
        }
        if isX81 && ((0x95 <= u2 && u2 <= 0xA1 && u2 % 2 == 1) || u2 == 0xA4 || u2 == 0xA6 || u2 == 0xA8) {
            return .default8
        }
        if isX81 && 0xAF <= u2 && u2 <= 0xBB && u2 % 3 == 1 && r1 != "ー" && scalars.contains(where: { $0.hasHan }) {
            return .default9
        }
        if s == "羽" && r == "わ" {
            return .default10
        }
        return .none
    }
}

/// counter_suffix/japanese_apply_number_suffix.h.
extension Populator {
    private struct SandhiInfo {
        var existingL: Int?
        var existingR: Int?
        var numPron: String
        var sufPron: String
    }

    func isNumberNodeForSandhi(_ id: Int) -> Bool {
        let n = lattice.nodes[id]
        let t = n.semioticType
        if t == SemioticType.integer.rawValue || t == SemioticType.fraction.rawValue || t == SemioticType.decimal.rawValue {
            return true
        }
        let surface = lattice.surface(id)
        if surface == "何" && n.parts.count == 1 && (n.parts[0].pron == "なに" || n.parts[0].pron == "なん") {
            return true
        }
        return surface.contains("数") || surface.contains("いく")
    }

    func applyNumberSuffix(_ verbalizer: SuffixWordVerbalizer) {
        if lattice.size < 2 {
            return
        }
        for boundary in 1..<lattice.size {
            var lr: [Int: [(Int, SandhiInfo)]] = [:]
            var numNodes: [Int] = []
            for num in lattice.endNodes[boundary] where isNumberNodeForSandhi(num) {
                for suf in lattice.beginNodes[boundary] {
                    let s = lattice.nodes[suf]
                    if s.hasSemioticType || s.parts.count != 1 || lattice.isFullyConnectedLeft(suf) != true
                        || verbalizer.isCounterSuffix(lattice.surface(suf), s.parts[0].pron) != true {
                        continue
                    }
                    let n = lattice.nodes[num]
                    let numPron = n.parts.last?.pron ?? ""
                    let sufPron = s.parts[0].pron
                    var before = ""
                    if 0 < n.begin {
                        before = text.string(n.begin - 1, n.begin)
                    }
                    guard let (outNum, outSuf) = verbalizer.verbalize(
                        number: lattice.surface(num), suffix: lattice.surface(suf), numberReading: numPron, suffixReading: sufPron,
                        decimalFractionDigits: decimalFractionDigits(num), codePointBefore: before) else {
                        continue
                    }
                    var info = SandhiInfo(existingL: num, existingR: suf, numPron: numPron, sufPron: sufPron)
                    if outNum != numPron {
                        info.existingL = findExistingSandhiNode(num, outNum)
                        if let e = info.existingL {
                            lattice.nodes[e].attributes.insert(.counterSandhiNumber)
                        }
                        info.numPron = outNum
                    }
                    if outSuf != sufPron {
                        info.existingR = findExistingSandhiNode(suf, outSuf)
                        info.sufPron = outSuf
                        if let e = info.existingR {
                            lattice.nodes[e].attributes.insert(.counterSandhiSuffix)
                            lattice.nodes[e].semioticType = s.semioticType
                        }
                    }
                    lr[num, default: []].append((suf, info))
                }
                if lr[num] != nil {
                    numNodes.append(num)
                }
            }
            if numNodes.isEmpty != true {
                applySandhi(boundary, numNodes, lr)
            }
        }
    }

    private func decimalFractionDigits(_ id: Int) -> Int {
        let n = lattice.nodes[id]
        if n.semioticType != SemioticType.decimal.rawValue {
            return 0
        }
        var end = n.end
        if end < text.count {
            end += 1
        }
        let sub = MecariText(text.string(n.begin, end))
        for s in NumericSpans.find(sub) where s.isDecimalFrac && s.span.end <= n.end - n.begin {
            return s.digits.count
        }
        return 0
    }

    private func findExistingSandhiNode(_ target: Int, _ lastPron: String) -> Int? {
        let t = lattice.nodes[target]
        for id in lattice.beginNodes[t.begin] {
            let n = lattice.nodes[id]
            if n.end != t.end || lattice.isFullyConnectedLeft(id) != true || n.parts.last?.pron != lastPron
                || n.parts.count != t.parts.count {
                continue
            }
            if zip(n.parts.dropLast(), t.parts.dropLast()).allSatisfy({ $0.pron == $1.pron }) {
                return id
            }
        }
        return nil
    }

    private func clone(_ id: Int) -> Int {
        let n = lattice.nodes[id]
        let c = lattice.insert(n.begin, n.surfaceBegin, n.end)
        lattice.nodes[c].attributes = n.attributes
        lattice.nodes[c].semioticType = n.semioticType
        lattice.nodes[c].parts = n.parts
        return c
    }

    private func applySandhi(_ boundary: Int, _ numNodes: [Int], _ lr: [Int: [(Int, SandhiInfo)]]) {
        let lOriginal = lattice.endNodes[boundary].count
        let rOriginal = lattice.beginNodes[boundary].count
        func fullPron(_ id: Int, _ last: String) -> String {
            lattice.nodes[id].parts.dropLast().map(\.pron).joined(separator: " ") + last
        }
        var insertedL: [String: Int] = [:]
        var insertedR: [String: Int] = [:]
        var pairs = Set<[String]>()
        for l in numNodes {
            for (r, info) in lr[l] ?? [] {
                if lattice.nodes[l].hasSemioticType, let e = info.existingL {
                    lattice.nodes[e].semioticType = lattice.nodes[l].semioticType
                }
                let fullL = fullPron(l, info.numPron)
                let fullR = fullPron(r, info.sufPron)
                if pairs.insert([fullL, fullR]).inserted != true {
                    continue
                }
                var lt = info.existingL ?? insertedL[fullL]
                if lt == nil {
                    let c = clone(l)
                    lattice.nodes[c].parts[lattice.nodes[c].parts.count - 1].pron = info.numPron
                    insertedL[fullL] = c
                    lt = c
                }
                var rt = info.existingR ?? insertedR[fullR]
                if rt == nil {
                    let c = clone(r)
                    lattice.nodes[c].parts = [PronPart(pron: info.sufPron)]
                    insertedR[fullR] = c
                    rt = c
                }
                lattice.addConstraint(lt!, rt!)
            }
        }
        let lnodes = lattice.endNodes[boundary]
        let rnodes = lattice.beginNodes[boundary]
        for i in 0..<rOriginal {
            let r = rnodes[i]
            for j in 0..<lOriginal {
                lattice.addConstraint(lnodes[j], r)
            }
            if lattice.nodes[r].prevConstraints.count == lattice.endNodes[boundary].count {
                lattice.nodes[r].prevConstraints = []
            }
        }
        for i in lOriginal..<lnodes.count {
            lattice.nodes[lnodes[i]].attributes.insert(.counterSandhiNumber)
        }
        for i in rOriginal..<rnodes.count {
            lattice.nodes[rnodes[i]].attributes.insert(.counterSandhiSuffix)
        }
    }
}
