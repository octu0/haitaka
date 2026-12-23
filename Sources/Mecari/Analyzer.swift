// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// One word of the best path.
public struct MecariToken: Sendable {
    public var surface: String
    var prons: [String]
    var hasPrecedingSpace: Bool

    /// The spoken reading: the prons joined, without pauses (sil-*), unknown (*) and empty (∅) parts.
    public var reading: String {
        var out = ""
        for pron in prons where pron.isEmpty != true && pron.hasPrefix("sil") != true && pron != SpecialPron.unknown && pron != SpecialPron.empty {
            out += pron.replacingOccurrences(of: " ", with: "")
        }
        return out
    }
}

/// Pronunciation-only mecari analyzer (mecari_prons.bin, `MJL0`).
public final class MecariAnalyzer: @unchecked Sendable {
    let file: MappedFile
    let lexicon: Lexicon
    let features: FeatureExtractor
    let suffixWords: SuffixWordVerbalizer
    let money: MonetaryData
    let foreignToKana: ForeignToKana

    public init(modelPath: String) throws {
        file = try MappedFile(path: modelPath)
        if FlatTable.identifier(file.bytes) != "MJL0" {
            throw MecariError.badModel("identifier")
        }
        let root = FlatTable.root(file.bytes)
        guard let populator = root.nested(0), let dictionary = populator.nested(5), let scorer = root.nested(1),
              let suffix = populator.nested(1), let monetary = populator.nested(3), let foreign = populator.nested(7) else {
            throw MecariError.badModel("sections")
        }
        lexicon = try Lexicon(table: dictionary)
        features = try FeatureExtractor(table: scorer)
        suffixWords = try SuffixWordVerbalizer(table: suffix)
        money = try MonetaryData(table: monetary)
        foreignToKana = try ForeignToKana(table: foreign)
    }

    func buildLattice(_ normalized: String) -> Lattice {
        let lattice = Lattice(MecariText(normalized))
        let populator = Populator(lattice: lattice, lexicon: lexicon, suffixWords: suffixWords, money: money, foreignToKana: foreignToKana)
        populator.populate()
        features.scoreAll(lattice)
        return lattice
    }

    /// Tokens of the best path for one line.
    public func analyze(_ line: String) -> [MecariToken] {
        let normalized = InputNormalization.normalize(line)
        if normalized.isEmpty {
            return []
        }
        let lattice = buildLattice(normalized)
        return lattice.decode().map { id in
            let node = lattice.nodes[id]
            return MecariToken(surface: lattice.surface(id), prons: node.parts.map(\.pron), hasPrecedingSpace: node.surfaceBegin != node.begin)
        }
    }
}

extension MecariAnalyzer {
    /// Every node with its score and features, in the form of .tmp/mecari/dump_lattice.sh, for comparing with the C++ analyzer.
    func dumpLattice(_ line: String) -> String {
        let normalized = InputNormalization.normalize(line)
        let lattice = buildLattice(normalized)
        let best = Set(lattice.decode())
        let global = features.analyze(lattice)
        var out = "#S\t\(normalized)\n"
        for begin in 0..<lattice.size {
            for id in lattice.beginNodes[begin] {
                let node = lattice.nodes[id]
                var fa = FeatureScore(indexer: features.indexer, collectKeys: true)
                features.populate(lattice, id, global, &fa)
                let pron = node.parts.map(\.pron).joined(separator: " ")
                var onPath = 0
                if best.contains(id) {
                    onPath = 1
                }
                out += "N\t\(node.begin)\t\(node.end)\t\(lattice.surface(id))\t\(pron)\t\(node.score)\t\(onPath)\n"
                for k in fa.keys ?? [] {
                    out += "F\t\(k)\n"
                }
            }
        }
        return out
    }
}
