// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// semiotic/japanese_semiotic_type.h.
enum SemioticType: Int {
    case none = 0, integer, decimal, digits, digitsZeroRei, digitsZeroMaru, digitsEn, fraction, timeOfDay24, timeOfDay12
    case dateDM, dateMD, dateMY, dateYM, dateYMD, dateDMY, dateMDY, dateRYMD, ratio
    case money, moneyAsDecimal, moneyWithCountry, moneyWithCountryAsDecimal
    case digitsS, digitsZeroReiS, digitsZeroMaruS, decimalS, basePrefixedDigits, yearsList

    var name: String {
        switch self {
        case .none: return "NONE"
        case .integer: return "INTEGER"
        case .decimal: return "DECIMAL"
        case .digits: return "DIGITS"
        case .digitsZeroRei: return "DIGITS_ZERO_REI"
        case .digitsZeroMaru: return "DIGITS_ZERO_MARU"
        case .digitsEn: return "DIGITS_EN"
        case .fraction: return "FRACTION"
        case .timeOfDay24: return "TIME_OF_DAY_24"
        case .timeOfDay12: return "TIME_OF_DAY_12"
        case .dateDM: return "DATE_DM"
        case .dateMD: return "DATE_MD"
        case .dateMY: return "DATE_MY"
        case .dateYM: return "DATE_YM"
        case .dateYMD: return "DATE_YMD"
        case .dateDMY: return "DATE_DMY"
        case .dateMDY: return "DATE_MDY"
        case .dateRYMD: return "DATE_RYMD"
        case .ratio: return "RATIO"
        case .money: return "MONEY"
        case .moneyAsDecimal: return "MONEY_AS_DECIMAL"
        case .moneyWithCountry: return "MONEY_WITH_COUNTRY"
        case .moneyWithCountryAsDecimal: return "MONEY_WITH_COUNTRY_AS_DECIMAL"
        case .digitsS: return "DIGITS_S"
        case .digitsZeroReiS: return "DIGITS_ZERO_REI_S"
        case .digitsZeroMaruS: return "DIGITS_ZERO_MARU_S"
        case .decimalS: return "DECIMAL_S"
        case .basePrefixedDigits: return "BASE_PREFIXED_DIGITS"
        case .yearsList: return "YEARS_LIST"
        }
    }
}

/// semiotic/japanese_semiotic_populator.h (SemioticLatticePopulator) and japanese_populate_numbers.h.
extension Populator {
    func addOrUpdate(_ type: SemioticType, _ span: Span, _ parts: [Verbal]) {
        let joined = parts.map(\.pron).joined()
        var found = false
        for id in lattice.beginNodes[span.beginWs] {
            let n = lattice.nodes[id]
            if n.end == span.end && n.hasSemioticType != true && n.concatPron == joined {
                lattice.nodes[id].parts = parts.map(\.part)
                lattice.nodes[id].semioticType = type.rawValue
                semioticSpans.append((n.begin, n.end))
                found = true
            }
        }
        if found != true {
            let id = lattice.insert(span)
            lattice.nodes[id].parts = parts.map(\.part)
            lattice.nodes[id].semioticType = type.rawValue
            lattice.nodes[id].attributes.insert(.unknown)
            semioticSpans.append((span.beginWs, span.end))
        }
    }

    func markForDeletion(_ id: Int) {
        lattice.nodes[id].parts = [PronPart(pron: SpecialPron.unknown)]
    }

    func finishSemiotics() {
        var spans: [(Int, Int)] = []
        for s in semioticSpans where spans.contains(where: { $0 == s }) != true {
            spans.append(s)
        }
        var stars: [Int] = []
        for (begin, end) in spans {
            for b in begin..<end {
                for id in lattice.beginNodes[b] {
                    let n = lattice.nodes[id]
                    if n.end <= end && n.parts.count == 1 && n.parts[0].pron == SpecialPron.unknown && stars.contains(id) != true {
                        stars.append(id)
                    }
                }
            }
        }
        lattice.delete(stars)
        for (begin, end) in spans {
            func deleteIncomplete(_ pos: Int) {
                var remove: [Int] = []
                for id in lattice.beginNodes[pos] {
                    let n = lattice.nodes[id]
                    if (n.begin == begin && n.end == end) != true && n.end <= end
                        && (lattice.hasPrevNode(id) != true || lattice.hasNextNode(id) != true) {
                        remove.append(id)
                    }
                }
                lattice.delete(remove)
            }
            for i in begin..<end {
                deleteIncomplete(i)
            }
            var i = end - 1
            while begin <= i {
                deleteIncomplete(i)
                i -= 1
            }
        }
    }

    // MARK: Numbers

    func populateNumbers(_ spans: [NumericSpan]) {
        typealias NV = NumberVerbalization
        var i = 0
        while i < spans.count {
            let span = spans[i]
            defer {
                i += 1
            }
            if span.isDecimalInt {
                if i == spans.count - 1 || spans[i + 1].isDecimalFrac != true {
                    continue
                }
                if populateDecimal(span, spans[i + 1]) {
                    i += 1
                }
                continue
            }
            if span.digits.isEmpty {
                continue
            }
            if span.verbalizableAsCardinal || (span.hasKanji != true && span.isTwoDigitsWithLeadingZero) {
                var digits = span.digits
                if span.isTwoDigitsWithLeadingZero {
                    digits.removeFirst()
                }
                addOrUpdate(.integer, span.span, NV.unsafeCardinal(digits))
            }
            if span.hasKanjiPower || span.groupSeparator == 0x20 {
                continue
            }
            if 1 < span.digits.count {
                populateDigits(.digits, .digitsS, span, NV.zero)
            }
            if span.digits.count == 1 && span.digits[0] == 2 {
                addOrUpdate(.digits, span.span, [NV.twoLong])
            }
            if span.digits.count == 1 && span.digits[0] == 5 {
                addOrUpdate(.digits, span.span, [NV.fiveLong])
            }
            if span.hasZero {
                populateDigits(.digitsZeroRei, .digitsZeroReiS, span, NV.zeroRei)
                populateDigits(.digitsZeroMaru, .digitsZeroMaruS, span, NV.zeroMaru)
            }
            if span.hasKanjiDigit != true && (1 < span.digits.count || span.digits[0] != 0) {
                addOrUpdate(.digitsEn, span.span, span.digits.map { NV.englishDigits[$0] })
            }
        }
    }

    private func populateDigits(_ type: SemioticType, _ shortType: SemioticType, _ span: NumericSpan, _ zero: Verbal) {
        let parts = span.digits.map { d in
            if d == 0 {
                return zero
            }
            return NumberVerbalization.nativeDigitLong(d)
        }
        addOrUpdateWithOptionalTwoFiveElongation(type, shortType, span.span, parts)
    }

    private func populateDecimal(_ intSpan: NumericSpan, _ fracSpan: NumericSpan) -> Bool {
        let quantity = text.string(fracSpan.decimalQuantityStart, fracSpan.span.end)
        guard let parts = NumberVerbalization.decimal(intPart: intSpan.digits, fracPart: fracSpan.digits, quantity: quantity,
                                                       omitNilFracPart: false, omitTrailingFracPartZeroes: false) else {
            return false
        }
        for id in lattice.beginNodes[fracSpan.span.begin - 1] {
            let n = lattice.nodes[id]
            if lattice.surface(id) == "." && n.parts.count == 1 && n.parts[0].pron == NumberVerbalization.dotTen.pron {
                markForDeletion(id)
            }
        }
        let span = Span(beginWs: intSpan.span.beginWs, begin: intSpan.span.begin, end: fracSpan.span.end)
        addOrUpdateWithOptionalTwoFiveElongation(.decimal, .decimalS, span, parts)
        return true
    }

    func addOrUpdateWithOptionalTwoFiveElongation(_ type: SemioticType, _ shortType: SemioticType, _ span: Span, _ parts: [Verbal]) {
        addOrUpdate(type, span, parts)
        var short = parts
        let last = short.count - 1
        if short[last].pron == NumberVerbalization.twoLong.pron {
            short[last] = NumberVerbalization.twoShort
            addOrUpdate(shortType, span, short)
        }
        if short[last].pron == NumberVerbalization.fiveLong.pron {
            short[last] = NumberVerbalization.fiveShort
            addOrUpdate(shortType, span, short)
        }
    }
}
