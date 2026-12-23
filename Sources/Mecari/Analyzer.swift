// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// One word of the best path.
public struct MecariToken: Equatable, Sendable {
    public var surface: String
    public var prons: [String]
    public var hasPrecedingSpace: Bool
}

/// Pronunciation-only mecari analyzer (mecari_prons.bin, `MJL0`).
public final class MecariAnalyzer: @unchecked Sendable {
    let file: MappedFile
    let lexicon: Lexicon
    let features: FeatureExtractor
    let suffixWords: SuffixWordVerbalizer?
    let money: MonetaryData?
    let foreignToKana: ForeignToKana?

    public init(modelPath: String) throws {
        file = try MappedFile(path: modelPath)
        if FlatTable.identifier(file.bytes) != "MJL0" {
            throw MecariError.badModel("identifier")
        }
        let root = FlatTable.root(file.bytes)
        guard let populator = root.nested(0), let dictionary = populator.nested(5), let scorer = root.nested(1) else {
            throw MecariError.badModel("sections")
        }
        lexicon = try Lexicon(table: dictionary)
        features = try FeatureExtractor(table: scorer)
        if let t = populator.nested(1) {
            suffixWords = try SuffixWordVerbalizer(table: t)
        } else {
            suffixWords = nil
        }
        if let t = populator.nested(3) {
            money = try MonetaryData(table: t)
        } else {
            money = nil
        }
        if let t = populator.nested(7) {
            foreignToKana = try ForeignToKana(table: t)
        } else {
            foreignToKana = nil
        }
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

    /// The line in mecari's mcorpus form (`surface{pron pron}` …), as `mecari_analyze_main` prints it.
    public static func mcorpusLine(_ tokens: [MecariToken]) -> String {
        func escape(_ s: String) -> String {
            var out = ""
            for c in s.unicodeScalars {
                if "\\#{}()[]<>".unicodeScalars.contains(c) {
                    out.append("\\")
                }
                out.unicodeScalars.append(c)
            }
            return out
        }
        enum Item {
            case unannotated(String)
            case pron(String, String, Bool)
        }
        var items: [Item] = []
        for token in tokens {
            let unannotated = token.prons.isEmpty || (token.prons.count == 1 && token.prons[0] == SpecialPron.unknown)
            var prevUnannotated = false
            if case .unannotated = items.last {
                prevUnannotated = true
            }
            let explicitSpan = prevUnannotated || token.surface.isEmpty
            var tokenText = token.surface
            if token.hasPrecedingSpace {
                if unannotated != true && explicitSpan {
                    if prevUnannotated, case .unannotated(let t) = items.removeLast() {
                        items.append(.unannotated(t + " "))
                    } else {
                        items.append(.unannotated(" "))
                    }
                } else {
                    tokenText = " " + token.surface
                }
            }
            if unannotated {
                items.append(.unannotated(tokenText))
            } else {
                let pron = token.prons.joined(separator: " ").replacingOccurrences(of: SpecialPron.empty, with: "")
                items.append(.pron(tokenText, pron, explicitSpan))
            }
        }
        var out = ""
        for item in items {
            switch item {
            case .unannotated(let t):
                out += escape(t)
            case .pron(let t, let p, let explicit):
                if explicit {
                    out += "[" + escape(t) + "]"
                } else {
                    out += escape(t)
                }
                out += "{" + escape(p) + "}"
            }
        }
        return out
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
