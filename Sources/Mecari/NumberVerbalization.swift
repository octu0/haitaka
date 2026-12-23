// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// One verbalized part: a pronunciation and the spelling it stands for.
struct Verbal: Equatable {
    var pron: String
    var spelling: String

    init(_ pron: String, _ spelling: String) {
        self.pron = pron
        self.spelling = spelling
    }

    var part: PronPart { PronPart(pron: pron, spelling: spelling) }
}

/// japanese_number_factorization.h and japanese_number_verbalization.cc for the pronunciation (kProns) output.
enum NumberVerbalization {
    static let maxCardinalDigits = 20
    static let digitFactorization = [3, 2, 1, 16, 3, 2, 1, 12, 3, 2, 1, 8, 3, 2, 1, 4, 3, 2, 1, 0]

    static func kanjiDigit(_ c: UInt32) -> Int {
        switch c {
        case 0x96F6, 0x3007: return 0  // 零 〇
        case 0x4E00, 0x58F1: return 1  // 一 壱
        case 0x4E8C, 0x5F10: return 2  // 二 弐
        case 0x4E09, 0x53C2: return 3  // 三 参
        case 0x56DB: return 4
        case 0x4E94: return 5
        case 0x516D: return 6
        case 0x4E03: return 7
        case 0x516B: return 8
        case 0x4E5D: return 9
        default: return -1
        }
    }

    static func kanjiPower(_ c: UInt32) -> Int {
        switch c {
        case 0x5341, 0x62FE: return 1  // 十 拾
        case 0x767E: return 2  // 百
        case 0x5343: return 3  // 千
        case 0x4E07, 0x842C: return 4  // 万 萬
        case 0x5104: return 8  // 億
        case 0x5146: return 12  // 兆
        case 0x4EAC: return 16  // 京
        default: return -1
        }
    }

    static func isKanjiDigit(_ c: UInt32) -> Bool { kanjiDigit(c) != -1 }
    static func isKanjiPower(_ c: UInt32) -> Bool { kanjiPower(c) != -1 }
    static func isArabicDigit(_ c: UInt32) -> Bool { 0x30 <= c && c <= 0x39 }

    static func arabicDigit(_ c: UInt32) -> Int {
        if isArabicDigit(c) {
            return Int(c) - 0x30
        }
        return -1
    }

    static func digitArabicOrKanji(_ c: UInt32) -> Int {
        let d = arabicDigit(c)
        if d != -1 {
            return d
        }
        return kanjiDigit(c)
    }

    static func isDigitArabicOrKanji(_ c: UInt32) -> Bool { digitArabicOrKanji(c) != -1 }

    static func isDigitGroupSeparator(_ c: UInt32) -> Bool {
        c == 0x2C || c == 0x3001 || c == 0x20
    }

    // MARK: Tables

    static let hundred = Verbal("ひゃく", "百")
    static let thousand = Verbal("せん", "千")
    static let tenThousand = Verbal("まん", "万")
    static let hundredMillion = Verbal("おく", "億")
    static let trillion = Verbal("ちょー", "兆")
    static let tenQuadrillion = Verbal("けー", "京")
    static let ten = Verbal("じゅー", "十")
    static let zero = Verbal("ぜろ", "ゼロ")
    static let zeroMaru = Verbal("まる", "丸")
    static let zeroRei = Verbal("れー", "零")
    static let twoLong = Verbal("にー", "二")
    static let twoShort = Verbal("に", "二")
    static let fiveLong = Verbal("ごー", "五")
    static let fiveShort = Verbal("ご", "五")
    static let sevenShichi = Verbal("しち", "七")
    static let dotTen = Verbal("てん", "点")

    static let hundreds = zip(["ひゃく", "にひゃく", "さんびゃく", "よんひゃく", "ごひゃく", "ろっぴゃく", "ななひゃく", "はっぴゃく", "きゅーひゃく"],
                              ["百", "二百", "三百", "四百", "五百", "六百", "七百", "八百", "九百"]).map { Verbal($0, $1) }
    static let hundredsSokuon = zip(["ひゃっ", "にひゃっ", "さんびゃっ", "よんひゃっ", "ごひゃっ", "ろっぴゃっ", "ななひゃっ", "はっぴゃっ", "きゅーひゃっ"],
                                    ["百", "二百", "三百", "四百", "五百", "六百", "七百", "八百", "九百"]).map { Verbal($0, $1) }
    static let thousands = zip(["いっせん", "にせん", "さんぜん", "よんせん", "ごせん", "ろくせん", "ななせん", "はっせん", "きゅーせん"],
                               ["一千", "二千", "三千", "四千", "五千", "六千", "七千", "八千", "九千"]).map { Verbal($0, $1) }
    static let trillions = zip(["いっちょー", "にちょー", "さんちょー", "よんちょー", "ごちょー", "ろくちょー", "ななちょー", "はっちょー", "きゅーちょー"],
                               ["一兆", "二兆", "三兆", "四兆", "五兆", "六兆", "七兆", "八兆", "九兆"]).map { Verbal($0, $1) }
    static let tenQuadrillions = zip(["いっけー", "にけー", "さんけー", "よんけー", "ごけー", "ろっけー", "ななけー", "はっけー", "きゅーけー"],
                                     ["一京", "二京", "三京", "四京", "五京", "六京", "七京", "八京", "九京"]).map { Verbal($0, $1) }
    static let digitsShort = [zero, Verbal("いち", "一"), twoShort, Verbal("さん", "三"), Verbal("よん", "四"), fiveShort,
                              Verbal("ろく", "六"), Verbal("なな", "七"), Verbal("はち", "八"), Verbal("きゅー", "九")]
    static let digitsLong = [zero, digitsShort[1], twoLong, digitsShort[3], digitsShort[4], fiveLong, digitsShort[6],
                             digitsShort[7], digitsShort[8], digitsShort[9]]
    static let englishDigits = [zero, Verbal("わん", "ワン"), Verbal("つー", "ツー"), Verbal("すりー", "スリー"), Verbal("ふぉー", "フォー"),
                                Verbal("ふぁいぶ", "ファイブ"), Verbal("しっくす", "シックス"), Verbal("せぶん", "セブン"), Verbal("えいと", "エイト"),
                                Verbal("ないん", "ナイン")]

    static func nativeDigit(_ d: Int) -> Verbal { digitsShort[d] }
    static func nativeDigitLong(_ d: Int) -> Verbal { digitsLong[d] }

    static func power(_ p: Int) -> Verbal? {
        switch p {
        case 1: return ten
        case 2: return hundred
        case 3: return thousand
        case 4: return tenThousand
        case 8: return hundredMillion
        case 12: return trillion
        case 16: return tenQuadrillion
        default: return nil
        }
    }

    static func isEmptyOrAllZero(_ digits: [Int]) -> Bool {
        digits.allSatisfy { $0 == 0 }
    }

    static func removeZeroesTail(_ digits: [Int]) -> [Int] {
        var d = digits
        while 1 < d.count && d[d.count - 1] == 0 {
            d.removeLast()
        }
        return d
    }

    static func removeLeadingZeroes(_ digits: [Int]) -> [Int] {
        var d = digits
        while 1 < d.count && d[0] == 0 {
            d.removeFirst()
        }
        return d
    }

    // MARK: Cardinals

    private static func verbalizeFactor(_ digits: [Int], _ i: Int, _ factorIndex: Int, _ prevFactor: Int, _ prevDigit: Int,
                                        _ result: inout [Verbal]) -> Bool {
        let digit = digits[i]
        let factor = digitFactorization[factorIndex]
        if digit == 0 && (factor <= 3 || 4 <= prevFactor) {
            return false
        }
        switch factor {
        case 2:
            result.append(hundreds[digit - 1])
        case 3:
            // せん instead of いっせん, except for 一千万 and the like.
            if digit == 1 && ((prevFactor == -1 && digits.count <= i + 4)
                || (digits[i + 1] == 0 && digits[i + 2] == 0 && digits[i + 3] == 0) != true) {
                result.append(thousand)
            } else {
                result.append(thousands[digit - 1])
            }
        case 12:
            if digit != 0 {
                result.append(trillions[digit - 1])
                break
            }
            if prevFactor == 1 {
                result[result.count - 1] = Verbal("じゅっちょー", "十兆")
            } else {
                result.append(trillion)
            }
        case 16:
            if digit != 0 {
                result.append(tenQuadrillions[digit - 1])
                break
            }
            if prevFactor == 1 {
                result[result.count - 1] = Verbal("じゅっけー", "十京")
            } else {
                if prevFactor == 2 {
                    result[result.count - 1] = hundredsSokuon[prevDigit - 1]
                }
                result.append(tenQuadrillion)
            }
        default:
            if digit != 0 && (digit == 1 && factor == 1) != true {
                result.append(nativeDigit(digit))
            }
            if factor != 0, let p = power(factor) {
                result.append(p)
            }
        }
        return true
    }

    static func cardinal(_ digits: [Int], zeroRei: Bool = false) -> [Verbal]? {
        if maxCardinalDigits < digits.count {
            return nil
        }
        return unsafeCardinal(digits, zeroRei: zeroRei)
    }

    static func unsafeCardinal(_ digits: [Int], zeroRei: Bool = false) -> [Verbal] {
        if digits.count == 1 && digits[0] == 0 {
            if zeroRei {
                return [zeroRei_]
            }
            return [zero]
        }
        var result: [Verbal] = []
        var factorIndex = maxCardinalDigits - digits.count
        var prevFactor = -1
        var prevDigit = -1
        for i in 0..<digits.count {
            if verbalizeFactor(digits, i, factorIndex, prevFactor, prevDigit, &result) {
                prevFactor = digitFactorization[factorIndex]
                prevDigit = digits[i]
            }
            factorIndex += 1
        }
        return result
    }

    private static let zeroRei_ = zeroRei

    static func cardinal(_ num: Int) -> [Verbal]? {
        cardinal(Array(String(num)).map { Int(String($0)) ?? 0 })
    }

    static func parseArabicCardinal(_ input: [UInt32]) -> [Int]? {
        guard let first = input.first else {
            return nil
        }
        let d0 = arabicDigit(first)
        if d0 == -1 || (d0 == 0 && 1 < input.count) {
            return nil
        }
        var digits = [d0]
        for c in input.dropFirst() {
            if isDigitGroupSeparator(c) {
                continue
            }
            let d = arabicDigit(c)
            if d == -1 || digits.count == maxCardinalDigits {
                return nil
            }
            digits.append(d)
        }
        return digits
    }

    static func parseMixedKanjiCardinal(_ input: [UInt32]) -> [Int]? {
        guard let first = input.first else {
            return nil
        }
        if digitArabicOrKanji(first) == 0 {
            if input.count != 1 {
                return nil
            }
            return [0]
        }
        var factorIndex = maxCardinalDigits
        var digits: [Int] = []
        var kanjiPowerValue = -1
        for c in input.reversed() {
            if isDigitGroupSeparator(c) {
                continue
            }
            let digit = digitArabicOrKanji(c)
            if digit != -1 {
                if kanjiPowerValue != -1 {
                    digits[digits.count - 1] = digit
                    kanjiPowerValue = -1
                } else {
                    if factorIndex == 0 {
                        return nil
                    }
                    digits.append(digit)
                    factorIndex -= 1
                }
                continue
            }
            let prevPower = kanjiPowerValue
            kanjiPowerValue = kanjiPower(c)
            if kanjiPowerValue == -1 {
                return nil
            }
            if prevPower != -1 && prevPower < 4 {
                digits[digits.count - 1] = 1
            }
            var allowed = false
            var i = factorIndex
            while 0 < i {
                digits.append(0)
                factorIndex -= 1
                if digitFactorization[i - 1] == kanjiPowerValue {
                    allowed = true
                    break
                }
                i -= 1
            }
            if allowed != true {
                return nil
            }
        }
        if 3 < kanjiPowerValue || digits.isEmpty {
            return nil
        }
        digits.reverse()
        if digits[0] == 0 {
            digits[0] = 1
        }
        return digits
    }

    static func parseFraction(_ input: [UInt32], _ parse: (UInt32) -> Int) -> [Int]? {
        var out: [Int] = []
        for c in input {
            let d = parse(c)
            if d == -1 {
                return nil
            }
            out.append(d)
        }
        return out
    }

    // MARK: Decimals

    private static func multiplyBy10(_ intPart: inout [Int], _ fracPart: inout [Int]) {
        if fracPart.isEmpty {
            if isEmptyOrAllZero(intPart) != true {
                intPart.append(0)
            }
            return
        }
        if (isEmptyOrAllZero(intPart) && fracPart[0] == 0) != true {
            intPart.append(fracPart[0])
        }
        fracPart.removeFirst()
    }

    private static func quantityLog10(_ quantity: [UInt32]) -> Int? {
        var total = 0
        var prev = -1
        for c in quantity {
            let p = kanjiPower(c)
            if p == -1 || p <= prev {
                return nil
            }
            prev = p
            total += p
        }
        return total
    }

    static func decimal(intPart intIn: [Int], fracPart fracIn: [Int], quantity quantityIn: String, omitNilFracPart: Bool,
                        omitTrailingFracPartZeroes: Bool) -> [Verbal]? {
        var intPart = intIn
        var fracPart = fracIn
        var quantity = quantityIn
        var normalized = true
        switch quantity {
        case "百万":
            multiplyBy10(&intPart, &fracPart)
            multiplyBy10(&intPart, &fracPart)
            quantity = "万"
        case "千万":
            multiplyBy10(&intPart, &fracPart)
            multiplyBy10(&intPart, &fracPart)
            multiplyBy10(&intPart, &fracPart)
            quantity = "万"
        case "十億":
            multiplyBy10(&intPart, &fracPart)
            quantity = "億"
        default:
            normalized = false
        }
        if normalized {
            if isEmptyOrAllZero(intPart) {
                intPart = [0]
            }
            if isEmptyOrAllZero(fracPart) {
                fracPart = []
            }
        }
        var hasFracDigits = fracPart.isEmpty != true
        if omitNilFracPart {
            hasFracDigits = isEmptyOrAllZero(fracPart) != true
        }
        if hasFracDigits != true {
            if quantity.isEmpty != true {
                if isEmptyOrAllZero(intPart) {
                    if intPart.isEmpty {
                        intPart.append(0)
                    }
                } else {
                    guard let p = quantityLog10(quantity.unicodeScalars.map(\.value)) else {
                        return nil
                    }
                    intPart += Array(repeating: 0, count: p)
                }
            }
            return cardinal(intPart)
        }
        var result: [Verbal] = []
        let useZeroRei = isEmptyOrAllZero(intPart)
        if useZeroRei {
            result.append(zeroRei)
        } else {
            guard let c = cardinal(intPart) else {
                return nil
            }
            result = c
            let last = result[result.count - 1]
            switch last.pron {
            case "いち": result[result.count - 1].pron = "いっ"
            case "はち": result[result.count - 1].pron = "はっ"
            case ten.pron: result[result.count - 1].pron = "じゅっ"
            case "に": result[result.count - 1] = twoLong
            case "ご": result[result.count - 1] = fiveLong
            default: break
            }
        }
        result.append(dotTen)
        var digits = fracPart
        if omitTrailingFracPartZeroes {
            digits = removeZeroesTail(fracPart)
        }
        for d in digits {
            if d == 0 && useZeroRei {
                result.append(zeroRei)
            } else {
                result.append(nativeDigitLong(d))
            }
        }
        if digits.count == 1 && digits[0] != 0 {
            result[result.count - 1] = nativeDigit(digits[0])
        }
        let lastDigit = digits.last ?? 0
        var q = Array(quantity.unicodeScalars.map(\.value))
        if q.isEmpty != true {
            adjustLastDigitBeforeQuantity(&result, lastDigit, &q)
            for c in q {
                guard let p = power(kanjiPower(c)) else {
                    return nil
                }
                result.append(p)
            }
        }
        return result
    }

    /// 1.5万 → いってんご まん, 2.3百 → にてんさんびゃく, 1.1千 → いってんいっせん …
    private static func adjustLastDigitBeforeQuantity(_ result: inout [Verbal], _ lastDigit: Int, _ q: inout [UInt32]) {
        if lastDigit == 2 || lastDigit == 5 {
            result[result.count - 1] = nativeDigit(lastDigit)
            return
        }
        if q[0] == 0x767E && (lastDigit == 3 || lastDigit == 6 || lastDigit == 8) {
            result[result.count - 1] = hundreds[lastDigit - 1]
            q.removeFirst()
            return
        }
        if q[0] != 0x5343 {
            return
        }
        switch lastDigit {
        case 0:
            result[result.count - 1] = zero
        case 1, 3, 8:
            result[result.count - 1] = thousands[lastDigit - 1]
            q.removeFirst()
        default:
            break
        }
    }

    static func arabicDecimal(intPart: [UInt32], fracPart: [UInt32], quantity: String, omitNilFracPart: Bool,
                              omitTrailingFracPartZeroes: Bool) -> [Verbal]? {
        guard let i = parseArabicCardinal(intPart), let f = parseFraction(fracPart, arabicDigit) else {
            return nil
        }
        return decimal(intPart: i, fracPart: f, quantity: quantity, omitNilFracPart: omitNilFracPart,
                       omitTrailingFracPartZeroes: omitTrailingFracPartZeroes)
    }

    static func mixedKanjiDecimal(intPart: [UInt32], fracPart: [UInt32], quantity: String, omitNilFracPart: Bool,
                                  omitTrailingFracPartZeroes: Bool) -> [Verbal]? {
        guard let i = parseMixedKanjiCardinal(intPart), let f = parseFraction(fracPart, digitArabicOrKanji) else {
            return nil
        }
        return decimal(intPart: i, fracPart: f, quantity: quantity, omitNilFracPart: omitNilFracPart,
                       omitTrailingFracPartZeroes: omitTrailingFracPartZeroes)
    }
}
