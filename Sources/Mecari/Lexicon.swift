// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// One pronunciation part of a lexicon entry (an entry is a list of parts, one per sub-word).
public struct PronPart: Equatable, Sendable {
    public var pron: String
    public var accents: [UInt8]
    /// The spelling of this part when the entry splits its surface.
    public var spelling: String

    public init(pron: String, accents: [UInt8] = [], spelling: String = "") {
        self.pron = pron
        self.accents = accents
        self.spelling = spelling
    }
}

/// Special pronunciations (mecari special_prons.h).
public enum SpecialPron {
    public static let unknown = "*"
    public static let empty = "∅"
}

/// The pronunciation lexicon: a spelling trie, and for each spelling an encoded list of entries.
final class Lexicon: @unchecked Sendable {
    let spellings: MarisaTrie
    let pronLists: MarisaTrie
    let spellingToPronList: ShrunkArray

    init(table: FlatTable) throws {
        guard let entryList = table.table(0), let trie = entryList.bytes(0), let pronData = table.table(1),
              let pronTrie = pronData.bytes(0), let index = pronData.table(1) else {
            throw MecariError.badModel("dictionary")
        }
        spellings = try MarisaTrie(trie)
        pronLists = try MarisaTrie(pronTrie)
        spellingToPronList = try ShrunkArray(table: index)
    }

    /// Spellings that are prefixes of `text`, shortest first: (byte length, spelling id).
    func prefixSearch(_ text: UnsafeRawBufferPointer) -> [(length: Int, id: Int)] {
        spellings.commonPrefixSearch(text)
    }

    func lookup(_ spelling: String) -> Int? {
        spellings.lookup(spelling)
    }

    /// The entries of a spelling. An empty encoded list is one entry with the unknown pronunciation.
    func entries(_ spellingId: Int) -> [[PronPart]] {
        Self.decode(pronLists.reverseLookup(spellingToPronList[spellingId]))
    }

    static let entrySeparator: UInt8 = 1
    static let partSeparator: UInt8 = 2
    static let spellingSeparator: UInt8 = 3
    static let maxCode: UInt8 = 94

    static func decode(_ encoded: [UInt8]) -> [[PronPart]] {
        if encoded.isEmpty {
            return [[PronPart(pron: SpecialPron.unknown)]]
        }
        return encoded.split(separator: entrySeparator, omittingEmptySubsequences: false).map { entry in
            entry.split(separator: partSeparator, omittingEmptySubsequences: false).map { decodePart(Array($0)) }
        }
    }

    static func decodePart(_ encoded: [UInt8]) -> PronPart {
        var part = PronPart(pron: "")
        var i = 0
        var pron: [UInt8] = []
        while i < encoded.count && encoded[i] <= maxCode && encoded[i] != spellingSeparator {
            pron += symbol(encoded[i])
            i += 1
        }
        while i < encoded.count && encoded[i] != spellingSeparator {
            part.accents.append(encoded[i] - (maxCode + 1))
            i += 1
        }
        if i < encoded.count {
            part.spelling = String(decoding: encoded[(i + 1)...], as: UTF8.self)
        }
        part.pron = String(decoding: pron, as: UTF8.self)
        return part
    }

    /// UTF-8 of one pronunciation code.
    static func symbol(_ code: UInt8) -> [UInt8] {
        switch code {
        case 4:
            return Array(SpecialPron.empty.utf8)
        case 5:
            return Array("sil-s".utf8)
        case 6:
            return Array("sil-m".utf8)
        case 7:
            return Array("sil-l".utf8)
        case 8:
            return [0xE3, 0x83, 0xBC]
        default:
            if 9 <= code && code < 9 + 63 {
                return [0xE3, 0x81, 0x81 + (code - 9)]
            }
            return [0xE3, 0x82, 0x80 + (code - 9 - 63)]
        }
    }
}
