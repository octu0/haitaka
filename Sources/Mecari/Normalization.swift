// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.
import Foundation

/// mecari input_normalization.cc: NormalizeText + ApplyRewrites for one line of prose.
enum InputNormalization {
    static func normalize(_ text: String) -> String {
        rewrite(Array(collapseWhitespace(replaceCodePoints(applyNormalizationForms(text))).unicodeScalars))
    }

    private static func isCompatibilityNormalizable(_ c: UInt32) -> Bool {
        if c == 0x309F {
            return true
        }
        let p = UnicodeTable.properties(c)
        switch p.block {
        case Block.letterlikeSymbols:
            return c == 0x212F || (p.generalCategory.isLetter && c != 0x2133)
        case Block.cjkCompatibility:
            return isCjkCompatibilityWithSuperscript(c) != true
        case Block.mathematicalAlphanumericSymbols, Block.halfwidthAndFullwidthForms, Block.enclosedAlphanumerics,
             Block.enclosedAlphanumericSupplement, Block.enclosedCjkLettersAndMonths, Block.enclosedIdeographicSupplement,
             Block.alphabeticPresentationForms:
            return true
        default:
            return false
        }
    }

    private static func isCjkCompatibilityWithSuperscript(_ c: UInt32) -> Bool {
        [0x3378, 0x3379, 0x339F, 0x33A0, 0x33A1, 0x33A2, 0x33A3, 0x33A4, 0x33A5, 0x33A6, 0x33A8, 0x33AF].contains(c)
    }

    /// Runs of code points that NFKC may fold get NFKC, the rest NFC.
    private static func applyNormalizationForms(_ text: String) -> String {
        var out = ""
        var run = String.UnicodeScalarView()
        var runIsCompatibility = false
        func flush() {
            if run.isEmpty {
                return
            }
            let s = String(run)
            if runIsCompatibility {
                out += s.precomposedStringWithCompatibilityMapping
            } else {
                out += s.precomposedStringWithCanonicalMapping
            }
            run = String.UnicodeScalarView()
        }
        for s in text.unicodeScalars {
            let compatibility = isCompatibilityNormalizable(s.value)
            if run.isEmpty != true && compatibility != runIsCompatibility {
                flush()
            }
            runIsCompatibility = compatibility
            run.append(s)
        }
        flush()
        return out
    }

    private static let replacements: [UInt32: String] = {
        var m: [UInt32: String] = [
            0x3378: "dm²", 0x3379: "dm³", 0x339F: "mm²", 0x33A0: "cm²", 0x33A1: "m²", 0x33A2: "km²",
            0x33A3: "mm³", 0x33A4: "cm³", 0x33A5: "m³", 0x33A6: "km³", 0x33A8: "m/s²", 0x33AF: "rad/s²",
            0x00AD: "", 0x2060: "", 0xFA11: "崎",
        ]
        for c: UInt32 in [0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069] {
            m[c] = ""
        }
        for c: UInt32 in [0x00B4, 0x2018, 0x2019, 0x201A, 0x201B] {
            m[c] = "'"
        }
        for c: UInt32 in [0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0x2E3A, 0x2E3B, 0xFE63, 0xFF0D] {
            m[c] = "-"
        }
        return m
    }()

    private static func replaceCodePoints(_ text: String) -> String {
        var out = ""
        for s in text.unicodeScalars {
            if let r = replacements[s.value] {
                out += r
            } else {
                out.unicodeScalars.append(s)
            }
        }
        return out
    }

    /// subako NormalizeProseWhitespace with leading and trailing whitespace removed.
    private static func collapseWhitespace(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        var inWhitespace = false
        var newlines = 0
        for s in text.unicodeScalars {
            if UnicodeTable.properties(s).isWhitespace {
                inWhitespace = true
                if s.value == 0x0A {
                    newlines += 1
                }
                continue
            }
            if inWhitespace && out.isEmpty != true {
                if newlines == 0 {
                    out.append(" ")
                }
                if newlines == 1 {
                    out.append("\n")
                }
                if 2 <= newlines {
                    out.append(contentsOf: "\n\n".unicodeScalars)
                }
            }
            inWhitespace = false
            newlines = 0
            out.append(s)
        }
        return String(out)
    }

    /// ー between ASCII digits → -, then = between katakana → ・.
    private static func rewrite(_ input: [Unicode.Scalar]) -> String {
        var s = input
        func isDigit(_ i: Int) -> Bool {
            0 <= i && i < s.count && 0x30 <= s[i].value && s[i].value <= 0x39
        }
        func isKatakana(_ i: Int) -> Bool {
            0 <= i && i < s.count && UnicodeTable.properties(s[i]).script == "Kana"
        }
        for i in 0..<s.count where s[i].value == 0x30FC && isDigit(i - 1) && isDigit(i + 1) {
            s[i] = "-"
        }
        let dashed = s
        for i in 0..<s.count where dashed[i] == "=" && (isKatakana(i - 1) || (0 < i && dashed[i - 1].value == 0x30FC)) && isKatakana(i + 1) {
            s[i] = "・"
        }
        var out = String.UnicodeScalarView()
        out.append(contentsOf: s)
        return String(out)
    }
}
