// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.
import Foundation

/// ICU general categories (UCharCategory).
enum GeneralCategory: Int {
    case unassigned = 0, uppercaseLetter, lowercaseLetter, titlecaseLetter, modifierLetter, otherLetter
    case nonSpacingMark, enclosingMark, combiningSpacingMark
    case decimalDigitNumber, letterNumber, otherNumber
    case spaceSeparator, lineSeparator, paragraphSeparator
    case control, format, privateUse, surrogate
    case dashPunctuation, startPunctuation, endPunctuation, connectorPunctuation, otherPunctuation
    case mathSymbol, currencySymbol, modifierSymbol, otherSymbol
    case initialPunctuation, finalPunctuation

    var isLetter: Bool {
        rawValue <= 5 && 1 <= rawValue
    }

    var isNumber: Bool {
        9 <= rawValue && rawValue <= 11
    }

    var isMark: Bool {
        6 <= rawValue && rawValue <= 8
    }
}

/// ICU block codes mecari looks at (UBlockCode).
enum Block {
    static let combiningMarksForSymbols = 43
    static let letterlikeSymbols = 44
    static let enclosedAlphanumerics = 51
    static let hiragana = 62
    static let katakana = 63
    static let enclosedCjkLettersAndMonths = 68
    static let cjkCompatibility = 69
    static let alphabeticPresentationForms = 80
    static let halfwidthAndFullwidthForms = 87
    static let mathematicalAlphanumericSymbols = 93
    static let katakanaPhoneticExtensions = 107
    static let enclosedAlphanumericSupplement = 195
    static let enclosedIdeographicSupplement = 196
}

/// Character properties of ICU 78, as mecari's C++ sees them.
struct CodePointProperties {
    let packed: UInt64

    /// ICU short script name (uscript_getScript), e.g. "Latn", "Hira", "Kana", "Hani", "Zyyy" (Common), "Zinh" (Inherited).
    var script: String {
        UnicodeData.scriptNames[Int(packed & 0xFF)]
    }

    var hasLatin: Bool { packed >> 8 & 1 == 1 }
    var hasKatakana: Bool { packed >> 9 & 1 == 1 }
    var hasHan: Bool { packed >> 10 & 1 == 1 }
    var hasHiragana: Bool { packed >> 11 & 1 == 1 }
    var generalCategory: GeneralCategory { GeneralCategory(rawValue: Int(packed >> 12 & 0x1F)) ?? .unassigned }
    var isWhitespace: Bool { packed >> 17 & 1 == 1 }
    var isCaseSensitive: Bool { packed >> 18 & 1 == 1 }
    var isEmoji: Bool { packed >> 19 & 1 == 1 }
    var isEmojiModifier: Bool { packed >> 20 & 1 == 1 }
    var isRegionalIndicator: Bool { packed >> 21 & 1 == 1 }
    var isVariationSelector: Bool { packed >> 22 & 1 == 1 }
    var isUppercase: Bool { packed >> 23 & 1 == 1 }
    var isDigit: Bool { packed >> 24 & 1 == 1 }
    var isPrint: Bool { packed >> 25 & 1 == 1 }
    var block: Int { Int(packed >> 26 & 0x1FF) }
    /// mecari character category as its feature letter ('A' + enum).
    var category: UInt8 { UInt8(packed >> 35 & 0x3F) + 65 }
}

enum UnicodeTable {
    private static let table: (starts: [UInt32], values: [UInt64]) = {
        let compact = UnicodeData.ranges.filter { $0.isWhitespace != true }
        let bytes = [UInt8](Data(base64Encoded: compact) ?? Data())
        var starts: [UInt32] = []
        var values: [UInt64] = []
        starts.reserveCapacity(UnicodeData.rangeCount)
        values.reserveCapacity(UnicodeData.rangeCount)
        bytes.withUnsafeBytes { b in
            for i in 0..<UnicodeData.rangeCount {
                starts.append(readUInt32(b, i * 12))
                values.append(readUInt64(b, i * 12 + 4))
            }
        }
        return (starts, values)
    }()

    /// Properties of the first 64K code points, looked up directly.
    private static let bmp: [UInt64] = {
        var out = [UInt64](repeating: 0, count: 0x10000)
        let t = table
        for i in 0..<t.starts.count {
            let start = Int(t.starts[i])
            if 0x10000 <= start {
                break
            }
            var end = 0x10000
            if i + 1 < t.starts.count {
                end = min(end, Int(t.starts[i + 1]))
            }
            for c in start..<end {
                out[c] = t.values[i]
            }
        }
        return out
    }()

    static func properties(_ c: UInt32) -> CodePointProperties {
        if c < 0x10000 {
            return CodePointProperties(packed: bmp[Int(c)])
        }
        let starts = table.starts
        var lo = 0
        var hi = starts.count
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if starts[mid] <= c {
                lo = mid
            } else {
                hi = mid
            }
        }
        return CodePointProperties(packed: table.values[lo])
    }

    static func properties(_ s: Unicode.Scalar) -> CodePointProperties {
        properties(s.value)
    }
}
