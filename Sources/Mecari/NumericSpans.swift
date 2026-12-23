// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// semiotic/japanese_numeric_spans: runs of Arabic and kanji numerals shared by the semiotic generators.
struct NumericSpan {
    var span = Span()
    var digits: [Int] = []
    var groupSeparator: UInt32 = 0
    var hasKanjiDigit = false
    var hasKanjiPower = false
    var isDecimalInt = false
    var decimalQuantityStart = -1

    var hasGroupSeparator: Bool { groupSeparator != 0 }
    var hasKanji: Bool { hasKanjiDigit || hasKanjiPower }
    var isDecimalFrac: Bool { decimalQuantityStart != -1 }
    var hasDecimalQuantity: Bool { isDecimalFrac && decimalQuantityStart != span.end }
    var hasZero: Bool { digits.contains(0) }
    var startsWithZero: Bool { digits.isEmpty != true && digits[0] == 0 }
    var isDecimalPart: Bool { isDecimalInt || isDecimalFrac }
    var isTwoDigitsWithLeadingZero: Bool { digits.count == 2 && digits[0] == 0 }

    var verbalizableAsCardinal: Bool {
        digits.isEmpty != true && digits.count <= NumberVerbalization.maxCardinalDigits && (digits[0] != 0 || digits.count == 1)
    }

    var isArabicCardinal: Bool {
        hasKanji != true && isDecimalInt != true && isDecimalFrac != true && verbalizableAsCardinal
    }

    var asInt: Int {
        digits.reduce(0) { $0 * 10 + $1 }
    }

    func prevCodePoint(_ text: MecariText) -> UInt32 {
        if span.begin == 0 {
            return 0
        }
        return text.scalars[span.begin - 1]
    }

    func nextCodePoint(_ text: MecariText, limit: Int? = nil) -> UInt32 {
        if span.end == (limit ?? text.count) {
            return 0
        }
        return text.scalars[span.end]
    }
}

enum NumericSpans {
    typealias NV = NumberVerbalization

    private static func isSubMyriadKanjiPower(_ c: UInt32) -> Bool {
        let p = NV.kanjiPower(c)
        return p != -1 && p < 4
    }

    /// FindNextNumber over text[0..<limit] (kAll or kNone).
    static func findNextNumber(_ text: MecariText, from: Int, limit: Int, allowKanji: Bool) -> NumericSpan {
        var result = NumericSpan()
        var begin = -1
        var i = from
        while i < limit {
            let c = text.scalars[i]
            if NV.isArabicDigit(c) || (allowKanji && (NV.isKanjiDigit(c) || isSubMyriadKanjiPower(c))) {
                begin = i
                break
            }
            i += 1
        }
        if begin == -1 {
            return result
        }
        result.span.begin = begin
        result.span.beginWs = text.findLastPrecedingSpace(begin)
        var hasArabicDigit = false
        i = begin
        while i < limit {
            let c = text.scalars[i]
            if NV.isArabicDigit(c) {
                if result.hasKanjiDigit {
                    result.span.end = i
                    return result
                }
                hasArabicDigit = true
                i += 1
                continue
            }
            i += 1
            if allowKanji != true {
                result.span.end = i - 1
                return result
            }
            if NV.isKanjiDigit(c) && (hasArabicDigit != true || result.hasKanjiDigit) {
                result.hasKanjiDigit = true
                continue
            }
            if NV.isKanjiPower(c) {
                result.hasKanjiPower = true
                continue
            }
            result.span.end = i - 1
            return result
        }
        result.span.end = limit
        return result
    }

    private static func isCombiningOrVariation(_ c: UInt32) -> Bool {
        (0x20D0 <= c && c <= 0x20F0) || (0xFE00 <= c && c <= 0xFE0F)
    }

    static func find(_ text: MecariText) -> [NumericSpan] {
        var spans: [NumericSpan] = []
        var cur = NumericSpan()
        while true {
            cur = findNextNumber(text, from: cur.span.end, limit: text.count, allowKanji: true)
            if cur.span.found != true {
                break
            }
            if cur.span.end < text.count && isCombiningOrVariation(text.scalars[cur.span.end]) {
                continue
            }
            spans.append(cur)
        }
        if spans.isEmpty {
            return spans
        }
        mergeDigitSeparatorGroups(text, &spans)
        for i in 0..<spans.count {
            analyze(text, &spans[i])
        }
        splitOptionalSpans(text, &spans)
        sortSpans(&spans)
        detectDecimals(text, &spans)
        deleteSpansStartingWithDecimalFraction(&spans)
        fixupMixedKanjiSpans(text, &spans)
        return spans
    }

    private static func areConsecutiveWithSeparator(_ a: NumericSpan, _ b: NumericSpan) -> Bool {
        a.span.end + 1 == b.span.begin
    }

    private static func digitGroupSeparatorsAreValid(_ text: MecariText, _ spans: ArraySlice<NumericSpan>) -> Bool {
        let first = spans[spans.startIndex]
        if NV.digitArabicOrKanji(text.scalars[first.span.begin]) == 0 || 4 < first.span.size {
            return false
        }
        var precedingHasKanjiDigit = first.hasKanjiDigit
        for s in spans.dropFirst() {
            if s.span.size != 3 && s.span.size != 4 {
                return false
            }
            if precedingHasKanjiDigit {
                if s.hasKanji != true {
                    return false
                }
            } else {
                precedingHasKanjiDigit = s.hasKanjiDigit
            }
        }
        return true
    }

    private static func merge(_ spans: ArraySlice<NumericSpan>) -> NumericSpan {
        var result = NumericSpan()
        result.span = Span(beginWs: spans[spans.startIndex].span.beginWs, begin: spans[spans.startIndex].span.begin,
                           end: spans[spans.endIndex - 1].span.end)
        for s in spans {
            result.hasKanjiDigit = result.hasKanjiDigit || s.hasKanjiDigit
            result.hasKanjiPower = result.hasKanjiPower || s.hasKanjiPower
        }
        return result
    }

    static func sortSpans(_ spans: inout [NumericSpan]) {
        spans.sort { a, b in
            a.span.end < b.span.end || (a.span.end == b.span.end && a.span.beginWs < b.span.beginWs)
        }
    }

    private static func deleteRemoved(_ spans: inout [NumericSpan]) {
        spans.removeAll { $0.span.found != true }
    }

    static func analyze(_ text: MecariText, _ s: inout NumericSpan) {
        if s.hasKanji != true {
            for i in s.span.begin..<s.span.end {
                let c = text.scalars[i]
                if NV.isDigitGroupSeparator(c) {
                    s.groupSeparator = c
                    continue
                }
                let d = NV.arabicDigit(c)
                if d != -1 {
                    s.digits.append(d)
                }
            }
            return
        }
        for i in s.span.begin..<s.span.end {
            let c = text.scalars[i]
            if NV.isDigitGroupSeparator(c) {
                s.groupSeparator = c
                continue
            }
            var d = NV.arabicDigit(c)
            if d == -1 {
                d = NV.kanjiDigit(c)
                if d != -1 {
                    s.hasKanjiDigit = true
                }
            }
            if d == -1 {
                s.hasKanjiPower = true
            }
        }
        if let parsed = NV.parseMixedKanjiCardinal(Array(text.scalars[s.span.begin..<s.span.end])) {
            s.digits = parsed
        }
    }

    private static func matchesDigitDashBefore(_ text: MecariText, _ pos: Int) -> Bool {
        2 <= pos && text.scalars[pos - 1] == 0x2D && NV.isArabicDigit(text.scalars[pos - 2])
    }

    private static func matchesDashDigitFrom(_ text: MecariText, _ pos: Int) -> Bool {
        pos + 1 < text.count && text.scalars[pos] == 0x2D && NV.isArabicDigit(text.scalars[pos + 1])
    }

    static func mergeDigitSeparatorGroups(_ text: MecariText, _ spans: inout [NumericSpan]) {
        if spans.count <= 1 {
            return
        }
        func processConsecutive(_ begin: Int, _ end: Int, _ separator: UInt32, _ prevSeparator: UInt32) {
            if begin + 1 == end {
                return
            }
            let sequence = spans[begin..<end]
            if separator != 0x20 && spans[begin].prevCodePoint(text) == separator {
                return
            }
            let spansBegin = sequence[sequence.startIndex].span.begin
            let spansEnd = sequence[sequence.endIndex - 1].span.end
            if 2 <= spansBegin && spansEnd + 2 <= text.count && matchesDigitDashBefore(text, spansBegin)
                && matchesDashDigitFrom(text, spansEnd) {
                return
            }
            if digitGroupSeparatorsAreValid(text, sequence) != true {
                return
            }
            var merged = merge(sequence)
            analyze(text, &merged)
            if merged.digits.isEmpty {
                return
            }
            if separator == 0x20 || (prevSeparator != 0 && prevSeparator != 0x20 && prevSeparator != separator) {
                spans.append(merge(sequence))
            } else {
                spans[begin] = merge(sequence)
                for k in (begin + 1)..<end {
                    spans[k].span = Span()
                }
            }
        }
        var begin = 0
        var separator = spans[0].nextCodePoint(text)
        var prevSeparator: UInt32 = 0
        // The C++ loop re-reads the size, so spans appended by processConsecutive are visited too.
        var end = 1
        while end < spans.count {
            defer {
                end += 1
            }
            let nextSeparator = spans[end - 1].nextCodePoint(text)
            let consecutive = areConsecutiveWithSeparator(spans[end - 1], spans[end])
            if consecutive != true || separator != nextSeparator || NV.isDigitGroupSeparator(separator) != true {
                processConsecutive(begin, end, separator, prevSeparator)
                prevSeparator = 0
                if consecutive {
                    prevSeparator = nextSeparator
                }
                begin = end
                if consecutive != true || nextSeparator != 0x2E {
                    separator = spans[end].nextCodePoint(text)
                }
            }
        }
        processConsecutive(begin, spans.count, separator, prevSeparator)
        deleteRemoved(&spans)
    }

    private static func validateDecimalFractionAndFindQuantity(_ text: MecariText, _ s: NumericSpan) -> Int {
        if s.hasGroupSeparator {
            return -1
        }
        let span = s.span
        if s.hasKanjiPower != true {
            return span.end
        }
        var firstPower = -1
        var firstPowerPos = -1
        let first = text.scalars[span.begin]
        var isDigit: (UInt32) -> Bool = NV.isArabicDigit
        if NV.isArabicDigit(first) != true {
            if NV.isKanjiDigit(first) != true {
                return -1
            }
            isDigit = NV.isKanjiDigit
        }
        var i = span.begin + 1
        while i < span.end {
            let c = text.scalars[i]
            let p = NV.kanjiPower(c)
            if p != -1 {
                firstPower = p
                firstPowerPos = i
                break
            }
            if isDigit(c) != true {
                return -1
            }
            i += 1
        }
        if firstPowerPos == -1 {
            return span.end
        }
        if firstPower == 1 {
            return -1
        }
        if firstPowerPos == span.end - 1 || (firstPowerPos == span.end - 2 && firstPower < NV.kanjiPower(text.scalars[span.end - 1])) {
            return firstPowerPos
        }
        return -1
    }

    static func detectDecimals(_ text: MecariText, _ spans: inout [NumericSpan]) {
        if spans.isEmpty {
            return
        }
        var fracs = Array(repeating: -1, count: spans.count)
        if 1 < spans.count {
            for i in 1..<spans.count {
                let s = spans[i]
                let quantityStart = validateDecimalFractionAndFindQuantity(text, s)
                let prev = s.prevCodePoint(text)
                if quantityStart == -1 {
                    continue
                }
                let dotOk = prev == 0x2E || (prev == 0x30FB && (s.hasKanjiDigit || s.nextCodePoint(text) == 0x25))
                if dotOk != true {
                    continue
                }
                let e = s.span.end
                var after = true
                if e < text.count && text.scalars[e] == prev {
                    after = text.count <= e + 1 || NV.isDigitArabicOrKanji(text.scalars[e + 1]) != true
                }
                if after {
                    fracs[i] = quantityStart
                }
            }
        }
        for i in 0..<(spans.count - 1) {
            let s = spans[i]
            let isDecimalInt = s.verbalizableAsCardinal && fracs[i] == -1 && fracs[i + 1] != -1
                && areConsecutiveWithSeparator(s, spans[i + 1]) && s.prevCodePoint(text) != s.nextCodePoint(text)
            if isDecimalInt != true {
                continue
            }
            spans[i].isDecimalInt = true
            spans[i + 1].decimalQuantityStart = fracs[i + 1]
            let next = spans[i + 1]
            if let d = NV.parseFraction(Array(text.scalars[next.span.begin..<next.decimalQuantityStart]), NV.digitArabicOrKanji) {
                spans[i + 1].digits = d
            }
        }
    }

    static func deleteSpansStartingWithDecimalFraction(_ spans: inout [NumericSpan]) {
        var i = 0
        outer: while i < spans.count {
            while spans[i].isDecimalFrac {
                let begin = spans[i].span.beginWs
                let end = spans[i].span.end
                while true {
                    i += 1
                    if i == spans.count {
                        break outer
                    }
                    if spans[i].span.beginWs != begin || spans[i].span.end < end {
                        break
                    }
                    spans[i].span = Span()
                }
            }
            i += 1
        }
        deleteRemoved(&spans)
    }

    static func fixupMixedKanjiSpans(_ text: MecariText, _ spans: inout [NumericSpan]) {
        let originalCount = spans.count
        var changed = false
        for i in 0..<originalCount {
            if spans[i].hasKanji != true || spans[i].digits.isEmpty != true || spans[i].isDecimalFrac {
                continue
            }
            let limit = spans[i].span.end
            var cur = NumericSpan()
            cur.span.end = spans[i].span.beginWs
            while true {
                cur = findNextNumber(text, from: cur.span.end, limit: limit, allowKanji: false)
                if cur.span.found != true {
                    break
                }
                if cur.span.end < limit && isCombiningOrVariation(text.scalars[cur.span.end]) {
                    continue
                }
                spans.append(cur)
            }
            spans[i].span = Span()
            changed = true
        }
        if changed != true {
            return
        }
        sortSpans(&spans)
        if 2 <= spans.count {
            for i in 0..<(spans.count - 1) where spans[i].span.beginWs == spans[i + 1].span.beginWs && spans[i].span.end == spans[i + 1].span.end {
                spans[i].span = Span()
            }
        }
        deleteRemoved(&spans)
        if spans.isEmpty {
            return
        }
        mergeDigitSeparatorGroups(text, &spans)
        for i in 0..<spans.count where spans[i].span.found && spans[i].digits.isEmpty {
            analyze(text, &spans[i])
        }
        detectDecimals(text, &spans)
        deleteSpansStartingWithDecimalFraction(&spans)
        sortSpans(&spans)
    }

    static func splitOptionalSpans(_ text: MecariText, _ spans: inout [NumericSpan]) {
        let initial = spans.count
        for i in 0..<initial {
            let s = spans[i]
            if text.scalars[s.span.end - 1] != 0x4EAC {
                continue
            }
            var n = findNextNumber(text, from: s.span.beginWs, limit: s.span.end - 1, allowKanji: true)
            if n.span.found != true {
                continue
            }
            analyze(text, &n)
            spans.append(n)
        }
    }
}
