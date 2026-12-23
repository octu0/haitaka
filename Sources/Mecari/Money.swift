// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// semiotic/japanese_monetary_data: currencies and their symbols.
struct MonetaryData {
    enum CountryType: Int {
        case any = 0, withCountry, withoutCountry
    }

    struct Currency {
        var iso: String
        var subunitType: Int
        var unitWithCountry: String?
        var unitWithoutCountry: String?
        var subunitWithCountry: String?
        var subunitWithoutCountry: String?
        var eurozoneLegacy: Bool
    }

    struct Symbol {
        var length: Int
        var currency: Currency
        var type: CountryType
    }

    let currencies: [Currency]
    let symbols: [(Int, CountryType)]
    let reverseSymbols: [(Int, CountryType)]
    let trie: MarisaTrie
    let reverseTrie: MarisaTrie
    let maxSymbolLength: Int

    init(table: FlatTable) throws {
        currencies = table.tables(0).map { c in
            Currency(iso: c.string(0) ?? "", subunitType: Int(c.uint8(1)), unitWithCountry: c.string(2), unitWithoutCountry: c.string(3),
                     subunitWithCountry: c.string(4), subunitWithoutCountry: c.string(5), eurozoneLegacy: c.uint8(6) == 1)
        }
        func structs(_ id: Int) -> [(Int, CountryType)] {
            guard let v = table.vector(id) else {
                return []
            }
            return (0..<v.count).map { i in
                let p = v.start + 4 * i
                return (Int(readUInt16(table.buffer, p)), CountryType(rawValue: Int(table.buffer[p + 2])) ?? .any)
            }
        }
        symbols = structs(1)
        reverseSymbols = structs(3)
        guard let t = table.bytes(2), let r = table.bytes(4) else {
            throw MecariError.badModel("monetary data")
        }
        trie = try MarisaTrie(t)
        reverseTrie = try MarisaTrie(r)
        maxSymbolLength = Int(table.uint16(5))
    }

    private static func longest(_ matches: [(length: Int, id: Int)]) -> (length: Int, id: Int)? {
        var best: (length: Int, id: Int)?
        for m in matches where best == nil || best!.length < m.length {
            best = m
        }
        return best
    }

    func longestPrefix(_ bytes: ArraySlice<UInt8>) -> Symbol? {
        guard let m = Self.longest(trie.commonPrefixSearch(Array(bytes))) else {
            return nil
        }
        let (index, type) = symbols[m.id]
        return Symbol(length: m.length, currency: currencies[index], type: type)
    }

    func longestSuffix(_ bytes: ArraySlice<UInt8>) -> Symbol? {
        let tail = bytes.suffix(maxSymbolLength)
        guard let m = Self.longest(reverseTrie.commonPrefixSearch(Array(tail.reversed()))) else {
            return nil
        }
        let (index, type) = reverseSymbols[m.id]
        return Symbol(length: m.length, currency: currencies[index], type: type)
    }
}

/// semiotic/japanese_monetary_verbalization.
enum MonetaryVerbalization {
    typealias NV = NumberVerbalization

    static func parts(_ s: String?) -> [Verbal] {
        guard let s else {
            return []
        }
        return s.split(separator: " ").map { part in
            var pron = String(part)
            if let u = pron.firstIndex(of: "_") {
                pron = String(pron[..<u])
            }
            return Verbal(pron, "")
        }
    }

    static func unit(_ c: MonetaryData.Currency, useCountry: Bool) -> [Verbal]? {
        var pron = c.unitWithoutCountry ?? c.unitWithCountry
        if useCountry {
            pron = c.unitWithCountry ?? c.unitWithoutCountry
        }
        if pron != nil {
            var result = parts(pron)
            if result.count == 1 {
                let spellings: [String: String]
                if c.iso == "JPY" {
                    spellings = ["にほんえん": "日本円", "えん": "円"]
                } else {
                    spellings = ["どる": "ドル", "ぽんど": "ポンド", "ゆーろ": "ユーロ"]
                }
                if let s = spellings[result[0].pron] {
                    result[0].spelling = s
                }
            }
            return result
        }
        if c.iso.isEmpty != true && c.iso.utf8.allSatisfy({ (0x41 <= $0 && $0 <= 0x5A) || (0x61 <= $0 && $0 <= 0x7A) }) {
            return c.iso.utf8.map { b in
                let upper = b & 0xDF
                return Verbal(Populator.asciiLetters[Int(upper - 0x41)], String(UnicodeScalar(upper)))
            }
        }
        return nil
    }

    static func subunit(_ c: MonetaryData.Currency, useCountry: Bool) -> [Verbal] {
        var result = parts(c.subunitWithoutCountry ?? c.subunitWithCountry)
        if useCountry {
            result = parts(c.subunitWithCountry ?? c.subunitWithoutCountry)
        }
        if result.count == 1 {
            if c.iso == "JPY" {
                result[0].spelling = "銭"
            } else {
                let spellings = ["せんと": "セント", "ぺんす": "ペンス"]
                if let s = spellings[result[0].pron] {
                    result[0].spelling = s
                }
            }
        }
        return result
    }

    static func asSubunits(_ c: MonetaryData.Currency, _ frac: [Int]) -> [Int]? {
        var n = 0
        switch c.subunitType {
        case 0: n = 2
        case 1: n = 3
        default: return nil
        }
        var digits = NV.removeZeroesTail(frac)
        if n < digits.count {
            return nil
        }
        while digits.count < n {
            digits.append(0)
        }
        while let first = digits.first, first == 0 {
            digits.removeFirst()
        }
        return digits
    }

    private static func appendUnit(_ c: MonetaryData.Currency, _ useCountry: Bool, _ out: inout [Verbal]) -> Bool {
        guard let words = unit(c, useCountry: useCountry), let first = words.first else {
            return false
        }
        if let last = out.last {
            if first.pron == "えん" && last.pron == "よん" {
                out[out.count - 1].pron = "よ"
            }
            if first.pron == "ぽんど" && last.pron == "じゅー" {
                out[out.count - 1].pron = "じゅっ"
            }
        }
        out += words
        return true
    }

    private static func appendSubunitWithAmount(_ digits: [Int], _ c: MonetaryData.Currency, _ useCountry: Bool,
                                                _ out: inout [Verbal]) -> Bool {
        guard let cardinal = NV.cardinal(digits) else {
            return false
        }
        out += cardinal
        var sub = subunit(c, useCountry: useCountry)
        if let first = sub.first, out.isEmpty != true {
            if digits == [1] && first.pron == "ぺんす" {
                sub[0] = Verbal("ぺにー", "ペニー")
            }
            if first.pron == "せん" || first.pron == "せんと" {
                switch out[out.count - 1].pron {
                case "いち": out[out.count - 1].pron = "いっ"
                case "はち": out[out.count - 1].pron = "はっ"
                case "じゅー": out[out.count - 1].pron = "じゅっ"
                default: break
                }
            }
        }
        out += sub
        return true
    }

    static func verbalize(_ c: MonetaryData.Currency, _ type: MonetaryData.CountryType, intPart: [Int], fracPart: [Int],
                          quantity: String, allowSubunits allowIn: Bool) -> [Verbal]? {
        var result: [Verbal] = []
        let zeroFrac = NV.isEmptyOrAllZero(fracPart)
        let zeroInt = NV.isEmptyOrAllZero(intPart)
        let useCountry = type == .withCountry
        var allowSubunits = allowIn
        if c.subunitWithCountry == nil && c.subunitWithoutCountry == nil {
            allowSubunits = false
        }
        var subunits: [Int]?
        if allowSubunits && zeroFrac != true && quantity.isEmpty {
            subunits = asSubunits(c, fracPart)
        }
        if let s = subunits {
            if zeroInt {
                if appendSubunitWithAmount(s, c, useCountry, &result) != true {
                    return nil
                }
                return result
            }
            guard let cardinal = NV.cardinal(intPart) else {
                return nil
            }
            result += cardinal
            if appendUnit(c, useCountry, &result) != true || appendSubunitWithAmount(s, c, useCountry, &result) != true {
                return nil
            }
            return result
        }
        guard let amount = NV.decimal(intPart: intPart, fracPart: fracPart, quantity: quantity, omitNilFracPart: true,
                                      omitTrailingFracPartZeroes: true) else {
            return nil
        }
        result += amount
        if appendUnit(c, useCountry, &result) != true {
            return nil
        }
        return result
    }
}

/// semiotic/japanese_populate_money.cc.
extension Populator {
    private struct MoneyAmount {
        var span: Span
        var intPart: [Int]
        var fracPart: [Int]
        var quantity: String
    }

    private struct SymbolMatch {
        var symbol: MonetaryData.Symbol
        var span: Span
    }

    private struct MoneyOption {
        var type: SemioticType
        var country: MonetaryData.CountryType
        var allowSubunits: Bool
    }

    /// Matches one of the words at `pos`, returning the position after it.
    private func matchWords(_ pos: Int, _ words: [String]) -> Int? {
        for w in words {
            let s = Array(w.unicodeScalars.map(\.value))
            if pos + s.count <= text.count && Array(text.scalars[pos..<(pos + s.count)]) == s {
                return pos + s.count
            }
        }
        return nil
    }

    private func isValidCurrencyBoundary(_ i: Int) -> Bool {
        if text.isWhitespace(i) {
            return true
        }
        let c = text.categories[i]
        return c != UInt8(ascii: "A") && c != UInt8(ascii: "H") && c != UInt8(ascii: "I")
    }

    private func matchQuantity(_ end: inout Int) -> String {
        var pos = text.skipWhitespaces(end)
        if pos == text.count {
            return ""
        }
        let quantities: [(String, [String], [String])] = [
            ("千", ["k", "THOUSAND", "Thousand", "thousand"], []),
            ("百万", ["M", "m"], ["illion", "ILLION"]),
            ("十億", ["B", "b"], ["n", "N", "illion", "ILLION"]),
            ("兆", ["T", "t"], ["n", "N", "rillion", "RILLION"]),
        ]
        var quantity = ""
        for (q, heads, tails) in quantities {
            guard let p = matchWords(pos, heads) else {
                continue
            }
            pos = matchWords(p, tails) ?? p
            quantity = q
            break
        }
        if quantity.isEmpty {
            return ""
        }
        if pos < text.count && isValidCurrencyBoundary(pos) != true {
            return ""
        }
        end = pos
        return quantity
    }

    private func matchMoneyAmount(_ spans: [NumericSpan], _ i: Int) -> MoneyAmount {
        let intSpan = spans[i]
        if intSpan.isDecimalInt && i + 1 < spans.count && spans[i + 1].isDecimalFrac {
            let frac = spans[i + 1]
            var end = frac.span.end
            var quantity = ""
            if frac.hasDecimalQuantity {
                quantity = text.string(frac.decimalQuantityStart, frac.span.end)
            } else {
                quantity = matchQuantity(&end)
            }
            return MoneyAmount(span: Span(beginWs: intSpan.span.beginWs, begin: intSpan.span.begin, end: end), intPart: intSpan.digits,
                               fracPart: frac.digits, quantity: quantity)
        }
        var span = intSpan.span
        let quantity = matchQuantity(&span.end)
        return MoneyAmount(span: span, intPart: intSpan.digits, fracPart: [], quantity: quantity)
    }

    private func findSymbolBefore(_ money: MonetaryData, _ span: Span) -> SymbolMatch? {
        if span.beginWs == 0 {
            return nil
        }
        let before = text.utf8[0..<text.offsets[span.beginWs]]
        guard let sym = money.longestSuffix(before) else {
            return nil
        }
        var s = Span()
        s.begin = text.codePointIndex(utf8Offset: before.count - sym.length)
        s.beginWs = text.findLastPrecedingSpace(s.begin)
        s.end = span.beginWs
        if 0 < s.begin && isValidCurrencyBoundary(s.begin - 1) != true {
            return nil
        }
        return SymbolMatch(symbol: sym, span: s)
    }

    private func findSymbolAfter(_ money: MonetaryData, _ span: Span) -> SymbolMatch? {
        if span.end == text.count {
            return nil
        }
        var start = text.offsets[span.end]
        while start < text.utf8.count && [0x20, 0x09, 0x0A, 0x0B, 0x0C, 0x0D].contains(text.utf8[start]) {
            start += 1
        }
        guard let sym = money.longestPrefix(text.utf8[start...]) else {
            return nil
        }
        var s = Span()
        s.beginWs = span.end
        s.begin = text.codePointIndex(utf8Offset: start)
        s.end = text.codePointIndex(utf8Offset: start + sym.length)
        if s.end < text.count && isValidCurrencyBoundary(s.end) != true {
            return nil
        }
        return SymbolMatch(symbol: sym, span: s)
    }

    private func moneyOptions(_ amount: MoneyAmount, _ symbol: MonetaryData.Symbol, allowSubunits: Bool = true) -> [MoneyOption] {
        var result: [MoneyOption] = []
        var hasInt = NumberVerbalization.isEmptyOrAllZero(amount.intPart) != true
        let hasFrac = NumberVerbalization.isEmptyOrAllZero(amount.fracPart) != true
        if hasInt != true && hasFrac != true {
            hasInt = true
        }
        let c = symbol.currency
        let hasSubunits = allowSubunits && hasFrac && amount.quantity.isEmpty
            && MonetaryVerbalization.asSubunits(c, amount.fracPart) != nil
        let unitCountry = c.unitWithCountry != nil
        let subunitCountry = c.subunitWithCountry != nil
        if symbol.type != .withCountry || unitCountry != true {
            if hasSubunits || hasFrac != true {
                result.append(MoneyOption(type: .money, country: .withoutCountry, allowSubunits: true))
            }
            if hasFrac {
                result.append(MoneyOption(type: .moneyAsDecimal, country: .withoutCountry, allowSubunits: false))
            }
        }
        if symbol.type != .withoutCountry {
            var countrySubunits = subunitCountry
            if hasInt {
                countrySubunits = unitCountry
            }
            if (hasSubunits && countrySubunits) || (hasFrac != true && unitCountry) {
                result.append(MoneyOption(type: .moneyWithCountry, country: .withCountry, allowSubunits: true))
            }
            if unitCountry && hasFrac {
                result.append(MoneyOption(type: .moneyWithCountryAsDecimal, country: .withCountry, allowSubunits: false))
            }
        }
        return result
    }

    private func populateMoneyOne(_ span: Span, _ amount: MoneyAmount, _ symbol: MonetaryData.Symbol) {
        for o in moneyOptions(amount, symbol) {
            if let v = MonetaryVerbalization.verbalize(symbol.currency, o.country, intPart: NumberVerbalization.removeLeadingZeroes(amount.intPart),
                                                       fracPart: amount.fracPart, quantity: amount.quantity, allowSubunits: o.allowSubunits) {
                addOrUpdate(o.type, span, v)
            }
        }
    }

    private func populateMoneyRange(_ spans: [NumericSpan], _ i: Int, _ beginAmountIn: MoneyAmount, _ symbol: SymbolMatch) {
        var beginAmount = beginAmountIn
        if beginAmount.span.end == text.count {
            return
        }
        var next = i + 1
        if beginAmount.fracPart.isEmpty != true {
            next = i + 2
        }
        if spans.count <= next {
            return
        }
        var pos = beginAmount.span.end
        pos = matchWords(pos, [" "]) ?? pos
        guard let p = matchWords(pos, ["-", "~", "〜"]) else {
            return
        }
        pos = matchWords(p, [" "]) ?? p
        if spans[next].span.begin != pos {
            return
        }
        let endAmount = matchMoneyAmount(spans, next)
        let span = Span(beginWs: symbol.span.beginWs, begin: symbol.span.begin, end: endAmount.span.end)
        if endAmount.quantity.isEmpty != true && beginAmount.quantity.isEmpty {
            beginAmount.quantity = endAmount.quantity
        }
        guard let head = NumberVerbalization.decimal(intPart: beginAmount.intPart, fracPart: beginAmount.fracPart, quantity: beginAmount.quantity,
                                                     omitNilFracPart: false, omitTrailingFracPartZeroes: false) else {
            return
        }
        for o in moneyOptions(endAmount, symbol.symbol, allowSubunits: false) {
            if let tail = MonetaryVerbalization.verbalize(symbol.symbol.currency, o.country,
                                                          intPart: NumberVerbalization.removeLeadingZeroes(endAmount.intPart),
                                                          fracPart: endAmount.fracPart, quantity: endAmount.quantity, allowSubunits: o.allowSubunits) {
                addOrUpdate(o.type, span, head + [Verbal("から", "")] + tail)
            }
        }
    }

    func populateMoney(_ money: MonetaryData, _ spans: [NumericSpan]) {
        var i = 0
        while i < spans.count {
            defer {
                i += 1
            }
            if spans[i].isDecimalFrac {
                continue
            }
            let amount = matchMoneyAmount(spans, i)
            if let after = findSymbolAfter(money, amount.span) {
                populateMoneyOne(Span(beginWs: amount.span.beginWs, begin: amount.span.begin, end: after.span.end), amount, after.symbol)
            }
            if let before = findSymbolBefore(money, amount.span), before.symbol.currency.eurozoneLegacy != true {
                populateMoneyOne(Span(beginWs: before.span.beginWs, begin: before.span.begin, end: amount.span.end), amount, before.symbol)
                populateMoneyRange(spans, i, amount, before)
            }
            if amount.fracPart.isEmpty != true {
                i += 1
            }
        }
    }
}
