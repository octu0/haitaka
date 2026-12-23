@testable import Mecari

/// The analyzer output in mecari's mcorpus form (`surface{pron pron}` …), as `mecari_analyze_main` prints it, for
/// comparing with the C++ golden outputs.
enum MCorpus {
    static func line(_ tokens: [MecariToken]) -> String {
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
