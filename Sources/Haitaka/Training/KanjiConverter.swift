import Foundation
import Mecari

/// Tokenizes Japanese text and converts it into pronunciation kana (hiragana) used as training targets.
///
/// Words and their spoken readings come from the mecari pronunciation model (Sources/Mecari), which reads numbers,
/// money, counters with their sound changes, and Latin-script words in context. Only label policy is applied on top.
public struct KanjiConverter: Sendable {
    let analyzer: MecariAnalyzer

    public init(analyzer: MecariAnalyzer) {
        self.analyzer = analyzer
    }

    /// Loads the mecari pronunciation model (mecari_prons.bin).
    public init(modelPath: String) throws {
        analyzer = try MecariAnalyzer(modelPath: modelPath)
    }

    /// Surface form and reading of one morpheme.
    public struct Token: Sendable {
        public let surface: String
        public let reading: String

        public init(surface: String, reading: String) {
            self.surface = surface
            self.reading = reading
        }
    }

    /// Whether the scalar is a long-vowel mark or a stretch mark (wave dash, tildes, half-width ｰ, bars, dashes).
    static func isProlongedMark(_ val: UInt32) -> Bool {
        switch val {
        case 0x301C, // WAVE DASH (〜)
             0xFF5E, // FULLWIDTH TILDE (～)
             0x3030, // WAVY DASH (〰)
             0x223C, // TILDE OPERATOR (∼)
             0xFF70, // HALFWIDTH KATAKANA-HIRAGANA PROLONGED SOUND MARK (ｰ)
             0x2015, // HORIZONTAL BAR (―)
             0x2014, // EM DASH (—)
             0x2013, // EN DASH (–)
             0x2500, // BOX DRAWINGS LIGHT HORIZONTAL (─)
             0xFF0D: // FULLWIDTH HYPHEN-MINUS (－)
            return true
        default:
            return false
        }
    }

    /// Normalizes dashes used as stretch marks (あ――, え——) to the long-vowel mark 「ー」, which the reading model would
    /// otherwise drop. Wave dashes and tildes are left to it, as it reads them as a stretch (ら〜めん) or a range
    /// (1〜2時間 から); dashes after a Latin letter or a digit join words (Wi–Fi, Ｂ－ｔｏ－Ｂ) and are left as well.
    static func normalizeDashes(_ text: String) -> String {
        var result = ""
        result.reserveCapacity(text.count)
        var previous: UInt32 = 0
        for scalar in text.unicodeScalars {
            let joinsWords = isLatinLetterOrDigit(previous)
            previous = scalar.value
            if isDash(scalar.value) && joinsWords != true {
                result.append("ー")
                continue
            }
            result.unicodeScalars.append(scalar)
        }
        return result
    }

    static func isDash(_ val: UInt32) -> Bool {
        val == 0x2013 || val == 0x2014 || val == 0x2015 || val == 0x2500 || val == 0xFF0D
    }

    static func isLatinLetterOrDigit(_ val: UInt32) -> Bool {
        switch val {
        case 0x30...0x39, 0x41...0x5A, 0x61...0x7A, 0xFF10...0xFF19, 0xFF21...0xFF3A, 0xFF41...0xFF5A:
            return true
        default:
            return false
        }
    }

    /// Removes bracketed laugh annotations containing 「笑」 (笑, 爆笑, 冷笑); they describe laughter and are not spoken as 「わらい」.
    /// Only contents up to 6 characters are removed, so long bracketed quotes remain.
    /// A bare 「w」 is kept because it is spoken as 「だぶりゅー」.
    static func removeLaughAnnotations(_ text: String) -> String {
        let chars = Array(text)
        var out: [Character] = []
        out.reserveCapacity(chars.count)
        var i = 0
        while i < chars.count {
            let c = chars[i]
            if c == "(" || c == "（" {
                var j = i + 1
                var hasLaugh = false
                while j < chars.count && j - i <= 7 && chars[j] != ")" && chars[j] != "）" {
                    if chars[j] == "笑" {
                        hasLaugh = true
                    }
                    j += 1
                }
                if hasLaugh && j < chars.count && (chars[j] == ")" || chars[j] == "）") {
                    i = j + 1
                    continue
                }
            }
            out.append(c)
            i += 1
        }
        return String(out)
    }

    /// Words before which 「方」 is the person (あの方) rather than the side or way (こっちの方が, 行った方がいい).
    static let personDemonstratives: Set<String> = ["この", "その", "あの", "どの"]

    /// Spoken readings chosen by policy where mecari gives another one: (surface, mecari reading) -> reading.
    static let policyReadings: [String: [String: String]] = [
        "いう": ["いう": "ゆー"],
        "言う": ["いう": "ゆー"],
        "良い": ["よい": "いー"],
    ]

    static let demonstratives: Set<String> = ["これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "こっち", "そっち", "あっち"]

    /// Words after which 「君」 is the pronoun きみ rather than the name suffix くん.
    static let kimiPredecessors: Set<String> = [
        "は", "が", "を", "に", "の", "と", "も", "で", "へ", "や", "から", "まで", "でも", "だから", "そして",
        "また", "まだ", "もう", "ずっと", "ねえ", "ねぇ", "ああ", "いつも", "だけ", "きっと", "ただ", "なぜ", "もし",
    ]

    /// Whether the surface ends with kanji or katakana.
    static func endsWithKanjiOrKatakana(_ surface: String) -> Bool {
        guard let last = surface.unicodeScalars.last else {
            return false
        }
        return isKatakana(last) || (0x4E00 <= last.value && last.value <= 0x9FFF) || (0x3400 <= last.value && last.value <= 0x4DBF)
    }

    /// Reading of a token under the label policy, given mecari's reading and the tokens before it.
    static func policyReading(surface: String, reading: String, previous: [Token]) -> String {
        if let r = policyReadings[surface]?[reading] {
            return r
        }
        let prev = previous.last
        // mecari reads 方 as the person かた even where it is the side or way (こっちの方が, 行った方がいい).
        if surface == "方" && reading == "かた" && personDemonstratives.contains(prev?.surface ?? "") != true {
            return "ほー"
        }
        // 君 is くん after a name (たかし君) and the pronoun きみ at the start or after particles and conjunctions.
        if surface == "君" && reading == "きみ", let p = prev, p.reading.isEmpty != true, kimiPredecessors.contains(p.surface) != true {
            return "くん"
        }
        // The particle は stretched (それはー, 人はー) is わー after a noun or a demonstrative; elsewhere (あはー) it is the
        // interjection はー.
        if (surface == "はー" || surface == "はぁ"), let p = prev, endsWithKanjiOrKatakana(p.surface) || demonstratives.contains(p.surface) {
            return "わー"
        }
        return reading
    }

    /// A stretch split off its word (ありがと + うー, そ + うー) lengthens the word's last vowel: the vowel becomes ー.
    static func joinStretch(_ reading: String, after previous: String) -> String {
        let chars = Array(reading)
        guard 2 <= chars.count, chars.dropFirst().allSatisfy({ $0 == "ー" }), let last = previous.last,
              let prevVowel = vowel(of: last) else {
            return reading
        }
        var lengthens = false
        switch chars[0] {
        case "う":
            lengthens = prevVowel == "お" || prevVowel == "う"
        case "い":
            lengthens = prevVowel == "い" || prevVowel == "え"
        case "え", "お", "あ":
            lengthens = prevVowel == chars[0]
        default:
            break
        }
        if lengthens {
            return String(chars.dropFirst())
        }
        return reading
    }

    /// Splits text into morphemes, returning surface forms and readings together.
    public func tokenize(_ text: String) -> [Token] {
        let clean = Self.removeLaughAnnotations(Self.normalizeDashes(text))
        if clean.isEmpty {
            return []
        }
        var tokens: [Token] = []
        for t in analyzer.analyze(clean) {
            var reading = ""
            for pron in t.prons where Self.isSpoken(pron) {
                reading += pron.replacingOccurrences(of: " ", with: "")
            }
            if reading.isEmpty {
                // Pauses (sil-m, sil-s) and unread symbols: keep the punctuation marks the surface carries.
                tokens.append(Token(surface: t.surface, reading: String(kanaOnly(t.surface).filter { Self.punctuation.contains($0) })))
                continue
            }
            reading = Self.policyReading(surface: t.surface, reading: reading, previous: tokens)
            // The particles は and へ keep mecari's reading, which tells them from は in laughter (あははは).
            if t.surface != "は" && t.surface != "へ" {
                reading = Self.pronunciation(surface: t.surface, reading: reading)
            }
            reading = Self.joinStretch(reading, after: tokens.last?.reading ?? "")
            tokens.append(Token(surface: t.surface, reading: kanaOnly(reading)))
        }
        return tokens
    }

    /// Whether a mecari pronunciation is a spoken reading rather than a pause or a special mark.
    static func isSpoken(_ pron: String) -> Bool {
        if pron.isEmpty || pron.hasPrefix("sil") {
            return false
        }
        return pron != "*" && pron != "∅"
    }

    /// Spoken readings of words read either way; the training reading is the one mecari picks in context.
    /// The training target can carry only one reading (whether the speaker said 「あたし」 cannot be known from the text),
    /// so these are registered only in the stage-2 dictionary, mapping any reading the acoustic model emits back to the same surface.
    public static let readingVariants: [String: [String]] = [
        "私": ["あたし", "わたくし"],
        "皆": ["みんな", "みな"],
    ]

    /// True for a surface written in katakana (with ー allowed) and nothing else.
    static func isKatakanaWord(_ surface: String) -> Bool {
        if surface.isEmpty {
            return false
        }
        for scalar in surface.unicodeScalars {
            if isKatakana(scalar) != true && scalar.value != 0x30FC && isProlongedMark(scalar.value) != true {
                return false
            }
        }
        return true
    }

    static func isKatakana(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x30A1...0x30FA:
            return true
        default:
            return false
        }
    }

    /// Vowel (あ/い/う/え/お) of a kana, or nil for ん, っ, ー, and symbols.
    static func vowel(of kana: Character) -> Character? {
        switch kana {
        case "あ", "か", "が", "さ", "ざ", "た", "だ", "な", "は", "ば", "ぱ", "ま", "や", "ら", "わ", "ぁ", "ゃ", "ゎ":
            return "あ"
        case "い", "き", "ぎ", "し", "じ", "ち", "ぢ", "に", "ひ", "び", "ぴ", "み", "り", "ゐ", "ぃ":
            return "い"
        case "う", "く", "ぐ", "す", "ず", "つ", "づ", "ぬ", "ふ", "ぶ", "ぷ", "む", "ゆ", "る", "ぅ", "ゅ", "ゔ":
            return "う"
        case "え", "け", "げ", "せ", "ぜ", "て", "で", "ね", "へ", "べ", "ぺ", "め", "れ", "ゑ", "ぇ":
            return "え"
        case "お", "こ", "ご", "そ", "ぞ", "と", "ど", "の", "ほ", "ぼ", "ぽ", "も", "よ", "ろ", "を", "ぉ", "ょ":
            return "お"
        default:
            return nil
        }
    }

    /// Verbs whose final 「う」 is kept rather than lengthened (dictionary form ending in an o- or u-row kana + う).
    /// Volitional forms (行こう, 見よう) and kana words such as 「そう」, 「もう」, 「ありがとう」 are long vowels, so only listed verbs are kept.
    static let uEndingVerbs: Set<String> = [
        "思う", "追う", "問う", "酔う", "沿う", "食う", "吸う", "縫う", "乞う", "負う", "覆う", "請う",
        "装う", "添う", "集う", "揃う", "争う", "救う", "狂う", "通う", "見舞う", "住まう", "買う", "会う",
    ]

    /// Normalizes an orthographic reading to pronunciation kana.
    ///
    /// Training targets must correspond to sounds. In orthography the same sound [oː] is written
    /// 「おう」, 「おお」, or 「ー」, and the particles 「は」 and 「を」 are pronounced わ and お.
    /// The stage-2 kana-to-kanji dictionary is built from the same readings, so the pipeline stays consistent.
    ///   - Particles 「は」, 「へ」 (standalone tokens) -> わ, え; 「を」 -> お
    ///   - ぢ, づ -> じ, ず
    ///   - The second kana of a same-vowel pair (おう, おお, えい, ええ, ああ, いい, うう) -> ー,
    ///     except the final う of verbs in `uEndingVerbs` (思う, 追う, 食う), and except えい inside
    ///     katakana loanwords (メイン, メイク, ベイビー), where the い is pronounced.
    static func pronunciation(surface: String, reading: String) -> String {
        switch surface {
        case "は":
            return "わ"
        case "へ":
            return "え"
        default:
            break
        }
        let chars = Array(reading)
        var result: [Character] = []
        result.reserveCapacity(chars.count)
        let keepsFinalU = Self.uEndingVerbs.contains(surface)
        let loanword = Self.isKatakanaWord(surface)
        var i = 0
        while i < chars.count {
            var c = chars[i]
            switch c {
            case "を":
                c = "お"
            case "ぢ":
                c = "じ"
            case "づ":
                c = "ず"
            default:
                break
            }
            if 0 < i, let prevVowel = Self.vowel(of: result[result.count - 1]) {
                let isLast = (i == chars.count - 1)
                var lengthens = false
                switch c {
                case "う":
                    lengthens = (prevVowel == "お" || prevVowel == "う") && (isLast && keepsFinalU) != true
                case "い":
                    lengthens = prevVowel == "い" || (prevVowel == "え" && loanword != true)
                case "え":
                    lengthens = (prevVowel == "え")
                case "お":
                    lengthens = (prevVowel == "お")
                case "あ":
                    lengthens = (prevVowel == "あ")
                default:
                    break
                }
                if lengthens {
                    c = "ー"
                }
            }
            result.append(c)
            i += 1
        }
        return String(result)
    }

    /// The punctuation marks kept in kana text: 、。？！. They mark pauses and intonation, so the acoustic
    /// model learns them as targets and the kana n-gram LM learns where they go. Scoring strips them
    /// again (`stripPunctuation` in train), so kana CER stays comparable.
    public static let punctuation: Set<Character> = ["、", "。", "？", "！"]

    /// Keeps hiragana, the long-vowel mark and the four punctuation marks; ASCII and full-width
    /// variants of the marks are folded into 、。？！.
    public func kanaOnly(_ text: String) -> String {
        // Normalize to precomposed form, then select scalar by scalar. Checking by grapheme cluster
        // would let kana with combining marks (e.g. 「を」 + dakuten) through as one character and grow the vocabulary without bound.
        var result = ""
        for scalar in text.precomposedStringWithCanonicalMapping.unicodeScalars {
            let val = scalar.value
            switch val {
            case 0x3041...0x3096, 0x30FC:
                result.unicodeScalars.append(scalar)
            case _ where Self.isProlongedMark(val):
                result.append("ー")
            case 0x3001, 0xFF0C, 0x2C:
                result.append("、")
            case 0x3002, 0xFF0E, 0x2E:
                result.append("。")
            case 0xFF1F, 0x3F:
                result.append("？")
            case 0xFF01, 0x21:
                result.append("！")
            default:
                break
            }
        }
        return result
    }

    /// Collapses runs of punctuation to their first mark, drops a leading mark, and collapses runs of 「ー」
    /// (「ありがとうー」 reads 「ありがとー」; CTC cannot emit a repeated 「ー」 without a blank between them anyway).
    static func tidyKana(_ text: String) -> String {
        var result = ""
        var lastWasPunctuation = true
        var lastWasLong = false
        for c in text {
            if punctuation.contains(c) {
                if lastWasPunctuation != true {
                    result.append(c)
                }
                lastWasPunctuation = true
                lastWasLong = false
                continue
            }
            var c = c
            // A small vowel after the same vowel is a stretch (なぁ なー, すごぉい すごーい); after another vowel it
            // makes a mora (ふぁ, てぃ) and stays.
            if "ぁぃぅぇぉ".contains(c), let last = result.last, let v = vowel(of: last), let small = vowel(of: c), v == small {
                c = "ー"
            }
            if c != "ー" || lastWasLong != true {
                result.append(c)
            }
            lastWasPunctuation = false
            lastWasLong = c == "ー"
        }
        return result
    }

    /// `convertToHiragana` of every text, computed on `workers` threads; the order is kept.
    public func convertAllToHiragana(_ texts: [String], workers: Int) -> [String] {
        final class Buffer: @unchecked Sendable {
            var items: [String]
            init(count: Int) {
                self.items = [String](repeating: "", count: count)
            }
        }
        let buffer = Buffer(count: texts.count)
        let workerCount = max(1, workers)
        DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
            var i = worker
            while i < texts.count {
                autoreleasepool {
                    buffer.items[i] = convertToHiragana(texts[i])
                }
                i += workerCount
            }
        }
        return buffer.items
    }

    /// Normalizes text to hiragana with punctuation (see `kanaOnly`).
    public func convertToHiragana(_ text: String) -> String {
        if text.isEmpty {
            return ""
        }
        var rawHira = ""
        for token in tokenize(text) {
            rawHira.append(token.reading)
        }
        return Self.tidyKana(kanaOnly(rawHira))
    }

    /// Converts katakana to hiragana.
    public func normalizeKana(_ text: String) -> String {
        if text.isEmpty {
            return ""
        }
        var normalized = ""
        for scalar in text.unicodeScalars {
            let val = scalar.value
            switch val {
            case 0x30A1...0x30F6:
                switch UnicodeScalar(val - 0x60) {
                case .some(let hScalar):
                    normalized.append(Character(hScalar))
                case .none:
                    normalized.append(Character(scalar))
                }
            case _ where Self.isProlongedMark(val):
                normalized.append("ー")
            default:
                normalized.append(Character(scalar))
            }
        }
        return normalized
    }
}
