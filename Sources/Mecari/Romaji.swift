// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// foreign_to_kana/short_string_prefix_map + romaji_to_kana: strict romaji (as produced by the G2P model) to hiragana.
enum RomajiToKana {
    static let map: [[UInt8]: String] = {
        var m: [[UInt8]: String] = [:]
        for (k, v) in ForeignToKanaTables.romajiToHiragana {
            m[Array(k.utf8)] = v
        }
        return m
    }()

    static let maxKeyLength = map.keys.map(\.count).max() ?? 0

    /// Every prefix (including the whole) of every key.
    static let keyPrefixes: Set<[UInt8]> = {
        var s = Set<[UInt8]>()
        for k in map.keys {
            for n in 1...k.count {
                s.insert(Array(k.prefix(n)))
            }
        }
        return s
    }()

    static func longestPrefixMatch(_ input: ArraySlice<UInt8>) -> (value: String, length: Int)? {
        var n = min(maxKeyLength, input.count)
        while 0 < n {
            if let v = map[Array(input.prefix(n))] {
                return (v, n)
            }
            n -= 1
        }
        return nil
    }

    static func isKeyPrefix(_ s: ArraySlice<UInt8>) -> Bool {
        s.isEmpty != true && s.count <= maxKeyLength && keyPrefixes.contains(Array(s))
    }

    static func isVowel(_ c: UInt8) -> Bool {
        c == 0x61 || c == 0x69 || c == 0x75 || c == 0x65 || c == 0x6F
    }

    static func isGeminatable(_ c: UInt8) -> Bool {
        Array("bcdfghjkmprstvwz".utf8).contains(c)
    }

    static func convert(_ input: ArraySlice<UInt8>) -> String? {
        var romaji = input
        var out = ""
        let endsWithSmallTsu = romaji.last == UInt8(ascii: "'")
        if endsWithSmallTsu {
            romaji = romaji.dropLast()
        }
        while romaji.isEmpty != true {
            if romaji.first == UInt8(ascii: ".") {
                romaji = romaji.dropFirst()
                continue
            }
            var prefix = ""
            if 2 <= romaji.count && romaji[romaji.startIndex] == romaji[romaji.startIndex + 1] && isGeminatable(romaji[romaji.startIndex]) {
                romaji = romaji.dropFirst()
                prefix = "っ"
            }
            guard let m = longestPrefixMatch(romaji) else {
                return nil
            }
            out += prefix + m.value
            romaji = romaji.dropFirst(m.length)
        }
        if endsWithSmallTsu {
            out += "っ"
        }
        return out
    }

    static func canConvert(_ input: ArraySlice<UInt8>) -> Bool {
        convert(input) != nil
    }
}

/// foreign_script/romaji_to_hiragana_pron: loose romaji (as typed by people) to a hiragana pronunciation, with the
/// default options (double vowels elongated only word-initially and -finally, "oh" elongation).
struct RomajiToHiraganaPron {
    private enum Group: Int {
        case vowel = 0, k, g, s, z, t, d, n, h, b, p, m, r
    }

    private struct GroupVowel {
        var group = Group.vowel
        var vowel = 1
        var hasValue: Bool { group != .vowel }
    }

    private struct Props {
        var gmn = false
        var oh = false
        var v = GroupVowel()
        var vSmall = false
        var vYoon = false
        var y = GroupVowel()
        var yYoon = true
        var h = GroupVowel()
        var w = GroupVowel()
    }

    private static let moras: [[String]] = [
        ["あ", "い", "う", "え", "お"], ["か", "き", "く", "け", "こ"], ["が", "ぎ", "ぐ", "げ", "ご"], ["さ", "し", "す", "せ", "そ"],
        ["ざ", "じ", "ず", "ぜ", "ぞ"], ["た", "ち", "つ", "て", "と"], ["だ", "ぢ", "づ", "で", "ど"], ["な", "に", "ぬ", "ね", "の"],
        ["は", "ひ", "ふ", "へ", "ほ"], ["ば", "び", "ぶ", "べ", "ぼ"], ["ぱ", "ぴ", "ぷ", "ぺ", "ぽ"], ["ま", "み", "む", "め", "も"],
        ["ら", "り", "る", "れ", "ろ"],
    ]
    /// ぁぃぅぇぉ (0–4) and ゃゅょ (5–7).
    private static let smalls = ["ぁ", "ぃ", "ぅ", "ぇ", "ぉ", "ゃ", "ゅ", "ょ"]
    private static let a = 0, i = 1, u = 2, e = 3, o = 4

    private static func toSmallYoon(_ v: Int) -> Int {
        switch v {
        case a: return 5
        case u: return 6
        case o: return 7
        default: return v
        }
    }

    private static func gv(_ g: Group, _ v: Int = 1) -> GroupVowel {
        GroupVowel(group: g, vowel: v)
    }

    private static let props: [Props] = {
        var p = Array(repeating: Props(), count: 26)
        func set(_ c: Character, _ f: (inout Props) -> Void) {
            f(&p[Int(c.asciiValue! - 0x61)])
        }
        set("b") { $0 = Props(gmn: true, oh: true, v: gv(.b), y: gv(.b)) }
        set("c") { $0 = Props(gmn: true, oh: true, v: gv(.k), y: gv(.t), h: gv(.t)) }
        set("d") { $0 = Props(gmn: true, oh: true, v: gv(.d), y: gv(.d), h: gv(.d, e), w: gv(.d, o)) }
        set("f") { $0 = Props(gmn: true, oh: true, v: gv(.h, u), vSmall: true, y: gv(.h, u)) }
        set("g") { $0 = Props(gmn: true, oh: true, v: gv(.g), y: gv(.g), w: gv(.g, u)) }
        set("h") { $0 = Props(gmn: true, oh: true, v: gv(.h), y: gv(.h)) }
        set("j") { $0 = Props(gmn: true, oh: true, v: gv(.z), vSmall: true, vYoon: true, y: gv(.z)) }
        set("k") { $0 = Props(gmn: true, oh: true, v: gv(.k), y: gv(.k), w: gv(.k, u)) }
        set("l") { $0 = Props(oh: true, v: gv(.r), y: gv(.r)) }
        set("m") { $0 = Props(gmn: true, oh: true, v: gv(.m), y: gv(.m)) }
        set("n") { $0 = Props(oh: true, v: gv(.n), y: gv(.n)) }
        set("p") { $0 = Props(gmn: true, oh: true, v: gv(.p), y: gv(.p)) }
        set("q") { $0 = Props(oh: true, v: gv(.k, u), vSmall: true, y: gv(.k, u), w: gv(.k, u)) }
        set("r") { $0 = Props(oh: true, v: gv(.r), y: gv(.r)) }
        set("s") { $0 = Props(gmn: true, oh: true, v: gv(.s), y: gv(.s), h: gv(.s), w: gv(.s, u)) }
        set("t") { $0 = Props(gmn: true, oh: true, v: gv(.t), y: gv(.t), h: gv(.t, e), w: gv(.t, o)) }
        set("v") { $0 = Props(gmn: true, oh: true) }
        set("w") { $0 = Props(gmn: true, oh: true) }
        set("z") { $0 = Props(gmn: true, oh: true, v: gv(.z), y: gv(.z)) }
        return p
    }()

    private static func props(_ c: UInt8) -> Props {
        if c < 0x61 || 0x7A < c {
            return Props()
        }
        return props[Int(c - 0x61)]
    }

    private static func lower(_ c: UInt8) -> UInt8 {
        if 0x41 <= c && c <= 0x5A {
            return c + 0x20
        }
        return c
    }

    /// RemainingInput: a position in the input.
    private struct Rest {
        let input: [UInt8]
        var pos: Int

        func peek(_ n: Int = 1) -> UInt8 {
            if pos + n - 1 < input.count {
                return RomajiToHiraganaPron.lower(input[pos + n - 1])
            }
            return 0
        }

        var atStart: Bool { pos == 0 }
        var isEmpty: Bool { input.count <= pos }

        mutating func consume() -> UInt8 {
            let c = peek()
            if isEmpty != true {
                pos += 1
            }
            return c
        }

        mutating func skip() {
            pos += 1
        }
    }

    private var rest: Rest
    private var out = ""
    private var geminateNext = false

    private init(_ input: String) {
        rest = Rest(input: Array(input.utf8), pos: 0)
    }

    static func convert(_ input: String) -> String? {
        var c = RomajiToHiraganaPron(input)
        while c.step() {
        }
        if c.rest.isEmpty != true || c.geminateNext {
            return nil
        }
        return c.out
    }

    private func parseVowel(_ rIn: Rest) -> (vowel: Int, elongated: Bool, rest: Rest)? {
        var r = rIn
        let initial = r.atStart
        let c = r.consume()
        func shouldElongate() -> Bool {
            if r.peek() != c {
                return false
            }
            return initial || r.peek(2) == 0
        }
        func result(_ v: Int, _ elongated: Bool) -> (Int, Bool, Rest) {
            if elongated {
                r.skip()
            }
            return (v, elongated, r)
        }
        switch c {
        case 0x61: return result(Self.a, shouldElongate())
        case 0x69: return result(Self.i, shouldElongate())
        case 0x75: return result(Self.u, shouldElongate())
        case 0x65: return result(Self.e, shouldElongate())
        case 0x6F:
            let oh = r.peek() == 0x68 && (r.peek(2) == 0 || Self.props(r.peek(2)).oh)
            return result(Self.o, shouldElongate() || oh)
        case 0xC3:
            switch r.peek() {
            case 0x82, 0xA2: return result(Self.a, true)
            case 0x8E, 0xAE: return result(Self.i, true)
            case 0x9B, 0xBB: return result(Self.u, true)
            case 0x8A, 0xAA: return result(Self.e, true)
            case 0x94, 0xB4: return result(Self.o, true)
            default: return nil
            }
        case 0xC4:
            switch r.peek() {
            case 0x80, 0x81: return result(Self.a, true)
            case 0x92, 0x93: return result(Self.e, true)
            case 0xAA, 0xAB: return result(Self.i, true)
            default: return nil
            }
        case 0xC5:
            switch r.peek() {
            case 0x8C, 0x8D: return result(Self.o, true)
            case 0xAA, 0xAB: return result(Self.u, true)
            default: return nil
            }
        default:
            return nil
        }
    }

    private mutating func consumeVowel(_ r: Rest) -> (vowel: Int, elongated: Bool)? {
        guard let p = parseVowel(r) else {
            return nil
        }
        rest = p.rest
        return (p.vowel, p.elongated)
    }

    private mutating func consumeVowelAfter(_ c: UInt8, _ rIn: Rest) -> (vowel: Int, elongated: Bool)? {
        var r = rIn
        if r.consume() != c {
            return nil
        }
        return consumeVowel(r)
    }

    private mutating func emit(_ s: String, _ elongated: Bool = false) {
        out += s
        if elongated {
            out += "ー"
        }
    }

    private mutating func emitGeminatable(_ s: String) {
        if geminateNext {
            out += "っ"
            geminateNext = false
        }
        out += s
    }

    private mutating func emitMora(_ g: Group, _ v: Int, _ elongated: Bool = false) {
        emitGeminatable(Self.moras[g.rawValue][v])
        if elongated {
            out += "ー"
        }
    }

    private mutating func emitMora(_ g: Group, _ v: Int, small: Int, _ elongated: Bool) {
        emitMora(g, v)
        emit(Self.smalls[small], elongated)
    }

    private mutating func step() -> Bool {
        var r = rest
        if r.peek() == r.peek(2) && r.peek() == r.peek(3) {
            return false
        }
        if let p = consumeVowel(r) {
            emit(Self.moras[0][p.vowel], p.elongated)
            return true
        }
        let c = r.consume()
        let pr = Self.props(c)
        if pr.gmn && r.peek() == c {
            geminateNext = true
            rest = r
            return true
        }
        if pr.v.hasValue, let p = consumeVowel(r) {
            if pr.vSmall != true || p.vowel == pr.v.vowel {
                emitMora(pr.v.group, p.vowel, p.elongated)
                return true
            }
            var small = p.vowel
            if pr.vYoon {
                small = Self.toSmallYoon(p.vowel)
            }
            emitMora(pr.v.group, pr.v.vowel, small: small, p.elongated)
            return true
        }
        if pr.y.hasValue, let p = consumeVowelAfter(0x79, r) {
            var small = p.vowel
            if pr.yYoon {
                small = Self.toSmallYoon(p.vowel)
            }
            emitMora(pr.y.group, pr.y.vowel, small: small, p.elongated)
            return true
        }
        if pr.h.hasValue, let p = consumeVowelAfter(0x68, r) {
            if p.vowel == pr.h.vowel {
                emitMora(pr.h.group, pr.h.vowel, p.elongated)
                return true
            }
            emitMora(pr.h.group, pr.h.vowel, small: Self.toSmallYoon(p.vowel), p.elongated)
            return true
        }
        if pr.w.hasValue, let p = consumeVowelAfter(0x77, r) {
            emitMora(pr.w.group, pr.w.vowel, small: p.vowel, p.elongated)
            return true
        }
        switch c {
        case 0x6E:
            emit("ん")
            rest = r
            return true
        case 0x74:
            guard let p = consumeVowelAfter(0x73, r) else {
                return false
            }
            if p.vowel == Self.u {
                emitMora(.t, Self.u, p.elongated)
                return true
            }
            emitMora(.t, Self.u, small: p.vowel, p.elongated)
            return true
        case 0x79:
            guard let p = parseVowel(r) else {
                return false
            }
            switch p.vowel {
            case Self.a: emit("や", p.elongated)
            case Self.u: emit("ゆ", p.elongated)
            case Self.o: emit("よ", p.elongated)
            case Self.e: emit("いぇ", p.elongated)
            default: return false
            }
            rest = p.rest
            return true
        case 0x76:
            if let p = consumeVowel(r) {
                emitGeminatable("ゔ")
                if p.vowel != Self.u {
                    emit(Self.smalls[p.vowel])
                }
                if p.elongated {
                    out += "ー"
                }
                return true
            }
            guard let p = consumeVowelAfter(0x79, r) else {
                return false
            }
            emitGeminatable("ゔ")
            emit(Self.smalls[Self.toSmallYoon(p.vowel)], p.elongated)
            return true
        case 0x77:
            guard let p = consumeVowel(r) else {
                return false
            }
            emit(["わ", "うぃ", "う", "うぇ", "を"][p.vowel], p.elongated)
            return true
        default:
            return false
        }
    }
}
