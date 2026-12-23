// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// mecari character categories as feature letters ('A' + CharacterCategory).
enum CharCategory {
    static let whiteSpace = UInt8(ascii: "c")
    static let other = UInt8(ascii: "d")
    static let decimalDigit = UInt8(ascii: "S")

    static func isLetter(_ c: UInt8) -> Bool {
        c == UInt8(ascii: "A") || c == UInt8(ascii: "C") || c == UInt8(ascii: "E") || c == UInt8(ascii: "F")
            || c == UInt8(ascii: "G") || c == UInt8(ascii: "H") || c == UInt8(ascii: "I") || c == UInt8(ascii: "M")
    }

    /// Pc Pd Pe Pf Pi Po Ps.
    static func isPunct(_ c: UInt8) -> Bool {
        UInt8(ascii: "V") <= c && c <= UInt8(ascii: "\\")
    }

    /// Sc Sk Sm So.
    static func isSymbol(_ c: UInt8) -> Bool {
        UInt8(ascii: "]") <= c && c <= UInt8(ascii: "`")
    }
}

/// The text of a lattice: code points, UTF-8, and per-code-point properties.
struct MecariText {
    let scalars: [UInt32]
    let utf8: [UInt8]
    /// UTF-8 offset of each code point, plus the total length.
    let offsets: [Int]
    /// Character category of each code point, plus a trailing Other.
    let categories: [UInt8]
    let properties: [CodePointProperties]

    init(_ text: String) {
        var scalars: [UInt32] = []
        var utf8: [UInt8] = []
        var offsets: [Int] = []
        var categories: [UInt8] = []
        var properties: [CodePointProperties] = []
        for s in text.unicodeScalars {
            offsets.append(utf8.count)
            scalars.append(s.value)
            UTF8.encode(s) { utf8.append($0) }
            let p = UnicodeTable.properties(s)
            properties.append(p)
            categories.append(p.category)
        }
        offsets.append(utf8.count)
        categories.append(CharCategory.other)
        self.scalars = scalars
        self.utf8 = utf8
        self.offsets = offsets
        self.categories = categories
        self.properties = properties
    }

    var count: Int { scalars.count }

    func bytes(_ begin: Int, _ end: Int) -> ArraySlice<UInt8> {
        utf8[offsets[begin]..<offsets[end]]
    }

    func string(_ begin: Int, _ end: Int) -> String {
        String(decoding: bytes(begin, end), as: UTF8.self)
    }

    func isWhitespace(_ i: Int) -> Bool {
        categories[i] == CharCategory.whiteSpace
    }

    func skipWhitespaces(_ pos: Int) -> Int {
        var n = pos
        while n < count {
            if isWhitespace(n) != true {
                return n
            }
            n += 1
        }
        return count
    }

    func findLastPrecedingSpace(_ pos: Int) -> Int {
        var n = pos - 1
        while 0 <= n {
            if isWhitespace(n) != true {
                return n + 1
            }
            n -= 1
        }
        return 0
    }

    /// Code point index of a UTF-8 offset (the first code point that starts at or after it).
    func codePointIndex(utf8Offset: Int) -> Int {
        var lo = 0
        var hi = count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if offsets[mid] < utf8Offset {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        return lo
    }
}

/// A span of code points; `beginWs` includes the preceding whitespace.
struct Span {
    var beginWs = 0
    var begin = 0
    var end = 0

    var size: Int { end - begin }
    var found: Bool { end != 0 }
}

struct NodeAttributes: OptionSet {
    let rawValue: UInt32
    static let unknown = NodeAttributes(rawValue: 1 << 0)
    static let lseq = NodeAttributes(rawValue: 1 << 1)
    static let aswd = NodeAttributes(rawValue: 1 << 2)
    static let counterSandhiNumber = NodeAttributes(rawValue: 1 << 3)
    static let counterSandhiSuffix = NodeAttributes(rawValue: 1 << 4)
}

struct LatticeNode {
    var begin: Int
    var surfaceBegin: Int
    var end: Int
    var parts: [PronPart] = []
    var attributes: NodeAttributes = []
    /// JapaneseSemioticType; 0 is NONE.
    var semioticType = 0
    var score: Float = 0
    var prevConstraints: [Int] = []
    var backtraceScore: Float = 0
    var prev = -1
    var deleted = false

    var hasSemioticType: Bool { semioticType != 0 }

    var concatPron: String {
        parts.map(\.pron).joined()
    }
}

/// subako TextLatticeWithPrevConstraints + mecari BaseJapaneseLattice. Node ids are indices into `nodes`.
final class Lattice {
    let text: MecariText
    var nodes: [LatticeNode] = []
    var beginNodes: [[Int]]
    var endNodes: [[Int]]
    var longestBegin: [Int]
    var longestEnd: [Int]
    let bos = 0
    let eos = 1

    init(_ text: MecariText) {
        self.text = text
        let n = text.count
        beginNodes = Array(repeating: [], count: n + 1)
        endNodes = Array(repeating: [], count: n + 1)
        longestBegin = Array(repeating: -1, count: n + 1)
        longestEnd = Array(repeating: -1, count: n + 1)
        nodes.append(LatticeNode(begin: 0, surfaceBegin: 0, end: 0))
        nodes.append(LatticeNode(begin: n, surfaceBegin: n, end: n))
        endNodes[0].append(bos)
        beginNodes[n].append(eos)
        longestEnd[0] = bos
        longestBegin[n] = eos
    }

    var size: Int { text.count }

    @discardableResult
    func insert(_ begin: Int, _ surfaceBegin: Int, _ end: Int) -> Int {
        let id = nodes.count
        nodes.append(LatticeNode(begin: begin, surfaceBegin: surfaceBegin, end: end))
        beginNodes[begin].append(id)
        endNodes[end].append(id)
        if longestBegin[begin] < 0 || nodes[longestBegin[begin]].end < end {
            longestBegin[begin] = id
        }
        if longestEnd[end] < 0 || begin < nodes[longestEnd[end]].begin {
            longestEnd[end] = id
        }
        return id
    }

    @discardableResult
    func insert(_ span: Span) -> Int {
        insert(span.beginWs, span.begin, span.end)
    }

    func surface(_ id: Int) -> String {
        text.string(nodes[id].surfaceBegin, nodes[id].end)
    }

    func surfaceBytes(_ id: Int) -> ArraySlice<UInt8> {
        text.bytes(nodes[id].surfaceBegin, nodes[id].end)
    }

    func addConstraint(_ lnode: Int, _ rnode: Int) {
        if nodes[rnode].prevConstraints.contains(lnode) != true {
            nodes[rnode].prevConstraints.append(lnode)
        }
    }

    func isFullyConnectedLeft(_ id: Int) -> Bool {
        let c = nodes[id].prevConstraints
        return c.isEmpty || c.count == endNodes[nodes[id].begin].count
    }

    func prevNodes(_ id: Int) -> [Int] {
        if isFullyConnectedLeft(id) {
            return endNodes[nodes[id].begin]
        }
        return nodes[id].prevConstraints
    }

    func hasEdge(_ lnode: Int, _ rnode: Int) -> Bool {
        isFullyConnectedLeft(rnode) || nodes[rnode].prevConstraints.contains(lnode)
    }

    /// subako TextLattice::DeleteNodes + BaseJapaneseLattice::DeleteFromBegin/End. The longest-node caches are recomputed
    /// as the C++ does: the first node with the largest end, and the first node with the largest begin (the shortest).
    func delete(_ ids: [Int]) {
        if ids.isEmpty {
            return
        }
        let set = Set(ids)
        for id in ids {
            nodes[id].deleted = true
        }
        for b in Set(ids.map { nodes[$0].begin }) {
            beginNodes[b].removeAll { set.contains($0) }
            var longest = -1
            for id in beginNodes[b] where longest < 0 || nodes[longest].end < nodes[id].end {
                longest = id
            }
            longestBegin[b] = longest
        }
        for e in Set(ids.map { nodes[$0].end }) {
            endNodes[e].removeAll { set.contains($0) }
            var longest = -1
            for id in endNodes[e] where longest < 0 || nodes[longest].begin < nodes[id].begin {
                longest = id
            }
            longestEnd[e] = longest
        }
    }

    func hasPrevNode(_ id: Int) -> Bool {
        nodes[id].prevConstraints.isEmpty != true || endNodes[nodes[id].begin].isEmpty != true
    }

    func hasNextNode(_ id: Int) -> Bool {
        beginNodes[nodes[id].end].contains { hasEdge(id, $0) }
    }

    /// subako TextLatticeViterbiDecoder::Decode with the node score as the edge score.
    func decode() -> [Int] {
        func reachable(_ id: Int) -> Bool {
            id == bos || 0 <= nodes[id].prev
        }
        func findBestPredecessor(_ r: Int) {
            nodes[r].prev = -1
            var bestScore: Float = 0
            var best = -1
            for l in prevNodes(r) where reachable(l) {
                let score = nodes[l].backtraceScore + nodes[r].score
                if best < 0 || bestScore < score {
                    bestScore = score
                    best = l
                }
            }
            if 0 <= best {
                nodes[r].prev = best
                nodes[r].backtraceScore = bestScore
            }
        }
        if 0 < size {
            for end in 1...size {
                for r in endNodes[end] {
                    findBestPredecessor(r)
                }
            }
        }
        findBestPredecessor(eos)
        var path: [Int] = []
        var node = nodes[eos].prev
        while 0 <= node && 0 <= nodes[node].prev {
            path.append(node)
            node = nodes[node].prev
        }
        if path.isEmpty || nodes[path[path.count - 1]].prev != bos {
            return []
        }
        return path.reversed()
    }
}
