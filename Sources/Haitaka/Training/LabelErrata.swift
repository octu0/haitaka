import Foundation

/// Errata of training labels, one decision per training segment, kept as a tab-separated file:
/// `path<TAB>decision<TAB>text<TAB>note<TAB>original` after a header line. `keep` confirms the label, `fix` replaces it
/// with `text` (empty: the segment holds no speech), `drop` removes the segment from training. `original` is the label
/// the decision was made on; a decision applies only while the segment still has that label, so a segment cut again
/// under the same path is not changed by a stale entry. Tabs and line breaks inside fields are written as spaces.
public struct LabelErrata: Sendable, Equatable {
    public enum Decision: String, Sendable, CaseIterable {
        case keep
        case fix
        case drop
    }

    public struct Entry: Sendable, Equatable {
        public let path: String
        public let decision: Decision
        public let text: String
        public let note: String
        public let original: String

        public init(path: String, decision: Decision, text: String = "", note: String = "", original: String = "") {
            self.path = path
            self.decision = decision
            self.text = text
            self.note = note
            self.original = original
        }
    }

    public static let header = "path\tdecision\ttext\tnote\toriginal"

    /// Entries by segment path.
    public private(set) var entries: [String: Entry] = [:]

    public init(entries: [Entry] = []) {
        for entry in entries {
            self.entries[entry.path] = entry
        }
    }

    /// Reads a file; a missing file gives empty errata. Lines with an unknown decision are skipped.
    public static func load(path: String) -> LabelErrata {
        guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
            return LabelErrata()
        }
        var result = LabelErrata()
        for line in content.split(separator: "\n", omittingEmptySubsequences: true) {
            if line.hasPrefix("path\tdecision") {
                continue
            }
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
            if fields.count < 2 {
                continue
            }
            guard let decision = Decision(rawValue: fields[1]) else {
                continue
            }
            var text = ""
            if 2 < fields.count {
                text = fields[2]
            }
            var note = ""
            if 3 < fields.count {
                note = fields[3]
            }
            var original = ""
            if 4 < fields.count {
                original = fields[4]
            }
            result.set(Entry(path: fields[0], decision: decision, text: text, note: note, original: original))
        }
        return result
    }

    public mutating func set(_ entry: Entry) {
        entries[entry.path] = entry
    }

    public mutating func remove(path: String) {
        entries[path] = nil
    }

    /// Text of the file: the header, then the entries sorted by path.
    public var serialized: String {
        func clean(_ s: String) -> String {
            return s.replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\r", with: " ")
                .replacingOccurrences(of: "\n", with: " ")
        }
        var text = Self.header + "\n"
        for key in entries.keys.sorted() {
            if let e = entries[key] {
                text += "\(clean(e.path))\t\(e.decision.rawValue)\t\(clean(e.text))\t\(clean(e.note))\t\(clean(e.original))\n"
            }
        }
        return text
    }

    /// The label a segment trains with: the fixed text for `fix`, nil for `drop`, the label itself otherwise or when
    /// the entry was made on another label.
    public func applied(path: String, label: String) -> String? {
        guard let e = entries[path], e.original.isEmpty || e.original == label else {
            return label
        }
        switch e.decision {
        case .keep:
            return label
        case .fix:
            return e.text
        case .drop:
            return nil
        }
    }

    /// Writes the file atomically.
    public func save(path: String) throws {
        try serialized.write(toFile: path, atomically: true, encoding: .utf8)
    }
}
