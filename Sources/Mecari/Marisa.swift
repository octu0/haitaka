// Read-only port of marisa-trie 0.3.1 (BSD-2-Clause OR LGPL-2.1-or-later; used here under BSD-2-Clause, Copyright (c) 2010-2025
// Susumu Yata and contributors). Only the searches mecari uses. The search cache of the original is a speed-up that gives the
// same answers, so it is read past and not used.

/// A succinct bit vector with rank and select built at load time.
struct MarisaBitVector {
    let units: UnsafeRawBufferPointer
    let size: Int
    let ones: Int
    /// Number of ones before each 64-bit word.
    private let ranks: [UInt32]

    init(units: UnsafeRawBufferPointer, size: Int, ones: Int) {
        self.units = units
        self.size = size
        self.ones = ones
        let words = (size + 63) / 64
        var r = [UInt32](repeating: 0, count: words + 1)
        var total: UInt32 = 0
        for w in 0..<words {
            r[w] = total
            total += UInt32(Self.word(units, w).nonzeroBitCount)
        }
        r[words] = total
        ranks = r
    }

    @inline(__always) private static func word(_ units: UnsafeRawBufferPointer, _ w: Int) -> UInt64 {
        readUInt64(units, w * 8)
    }

    @inline(__always) subscript(i: Int) -> Bool {
        (units[i >> 3] >> UInt8(i & 7)) & 1 == 1
    }

    /// Ones in [0, i).
    func rank1(_ i: Int) -> Int {
        let w = i >> 6
        let bits = i & 63
        if bits == 0 {
            return Int(ranks[w])
        }
        let masked = Self.word(units, w) & ((UInt64(1) << UInt64(bits)) - 1)
        return Int(ranks[w]) + masked.nonzeroBitCount
    }

    /// Position of the i-th one (counting from zero).
    func select1(_ i: Int) -> Int {
        var lo = 0
        var hi = ranks.count - 1
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if Int(ranks[mid]) <= i {
                lo = mid
            } else {
                hi = mid
            }
        }
        return lo * 64 + Self.selectInWord(Self.word(units, lo), i - Int(ranks[lo]))
    }

    /// Position of the i-th zero (counting from zero).
    func select0(_ i: Int) -> Int {
        var lo = 0
        var hi = ranks.count - 1
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1
            if mid * 64 - Int(ranks[mid]) <= i {
                lo = mid
            } else {
                hi = mid
            }
        }
        return lo * 64 + Self.selectInWord(~Self.word(units, lo), i - (lo * 64 - Int(ranks[lo])))
    }

    private static func selectInWord(_ w0: UInt64, _ k: Int) -> Int {
        var w = w0
        var n = k
        while n != 0 {
            w &= w &- 1
            n -= 1
        }
        return w.trailingZeroBitCount
    }
}

/// Sequential reader of marisa's mapped layout.
struct MarisaReader {
    let buffer: UnsafeRawBufferPointer
    var position: Int

    mutating func uint32() -> Int {
        let v = readUInt32(buffer, position)
        position += 4
        return Int(v)
    }

    mutating func uint64() -> Int {
        let v = readUInt64(buffer, position)
        position += 8
        return Int(v)
    }

    /// A marisa Vector: 64-bit byte size, the bytes, padding to 8.
    mutating func vector() -> UnsafeRawBufferPointer {
        let n = uint64()
        let start = position
        position += n
        position += (8 - n % 8) % 8
        return UnsafeRawBufferPointer(rebasing: buffer[start..<(start + n)])
    }

    mutating func bitVector() -> MarisaBitVector {
        let units = vector()
        let size = uint32()
        let ones = uint32()
        _ = vector()
        _ = vector()
        _ = vector()
        return MarisaBitVector(units: units, size: size, ones: ones)
    }
}

/// marisa FlatVector: values of `valueSize` bits.
struct MarisaFlatVector {
    let units: UnsafeRawBufferPointer
    let valueSize: Int

    subscript(i: Int) -> Int {
        Int(readBits(units, bit: i * valueSize, width: valueSize))
    }
}

final class MarisaLevel {
    let louds: MarisaBitVector
    let terminals: MarisaBitVector
    let links: MarisaBitVector
    let bases: UnsafeRawBufferPointer
    let extras: MarisaFlatVector
    let tail: UnsafeRawBufferPointer
    /// Ends of tail entries in binary mode; nil in text mode (entries end with a zero byte).
    let tailEnds: MarisaBitVector?
    let next: MarisaLevel?
    let numL1Nodes: Int

    init(_ r: inout MarisaReader) {
        louds = r.bitVector()
        terminals = r.bitVector()
        links = r.bitVector()
        bases = r.vector()
        let extraUnits = r.vector()
        let valueSize = r.uint32()
        _ = r.uint32()
        _ = r.uint64()
        extras = MarisaFlatVector(units: extraUnits, valueSize: valueSize)
        tail = r.vector()
        let ends = r.bitVector()
        if ends.size == 0 {
            tailEnds = nil
        } else {
            tailEnds = ends
        }
        if links.ones != 0 && tail.count == 0 {
            next = MarisaLevel(&r)
        } else {
            next = nil
        }
        _ = r.vector()
        numL1Nodes = r.uint32()
        _ = r.uint32()
    }

    /// Search state shared with the next levels.
    struct State {
        var queryPosition = 0
        var nodeId = 0
        var key: [UInt8] = []
    }

    @inline(__always) func link(_ node: Int) -> Int {
        Int(bases[node]) | (extras[links.rank1(node)] * 256)
    }

    @inline(__always) func link(_ node: Int, _ linkId: Int) -> Int {
        Int(bases[node]) | (extras[linkId] * 256)
    }

    func findChild(_ q: UnsafeRawBufferPointer, _ s: inout State) -> Bool {
        var loudsPosition = louds.select0(s.nodeId) + 1
        if louds[loudsPosition] != true {
            return false
        }
        s.nodeId = loudsPosition - s.nodeId - 1
        var linkId = -1
        repeat {
            if links[s.nodeId] {
                if linkId < 0 {
                    linkId = links.rank1(s.nodeId)
                } else {
                    linkId += 1
                }
                let before = s.queryPosition
                if match(q, &s, link(s.nodeId, linkId)) {
                    return true
                }
                if s.queryPosition != before {
                    return false
                }
            } else {
                if bases[s.nodeId] == q[s.queryPosition] {
                    s.queryPosition += 1
                    return true
                }
            }
            s.nodeId += 1
            loudsPosition += 1
        } while louds[loudsPosition]
        return false
    }

    /// Matches the string stored at `link` (in the next level or the tail) against the query.
    func match(_ q: UnsafeRawBufferPointer, _ s: inout State, _ link: Int) -> Bool {
        if let next {
            return next.matchNode(q, &s, link)
        }
        return tailMatch(q, &s, link)
    }

    private func matchNode(_ q: UnsafeRawBufferPointer, _ s: inout State, _ start: Int) -> Bool {
        var node = start
        while true {
            if links[node] {
                if match(q, &s, link(node)) != true {
                    return false
                }
            } else {
                if bases[node] == q[s.queryPosition] {
                    s.queryPosition += 1
                } else {
                    return false
                }
            }
            if node <= numL1Nodes {
                return true
            }
            if q.count <= s.queryPosition {
                return false
            }
            node = louds.select1(node) - node - 1
        }
    }

    private func tailMatch(_ q: UnsafeRawBufferPointer, _ s: inout State, _ start: Int) -> Bool {
        var offset = start
        if let ends = tailEnds {
            repeat {
                if tail[offset] != q[s.queryPosition] {
                    return false
                }
                s.queryPosition += 1
                let end = ends[offset]
                offset += 1
                if end {
                    return true
                }
            } while s.queryPosition < q.count
            return false
        }
        repeat {
            if tail[offset] != q[s.queryPosition] {
                return false
            }
            s.queryPosition += 1
            offset += 1
            if tail[offset] == 0 {
                return true
            }
        } while s.queryPosition < q.count
        return false
    }

    /// Appends the string stored at `link` to the key (in the reverse order for next levels, as marisa does).
    func restore(_ s: inout State, _ link: Int) {
        if let next {
            next.restoreNode(&s, link)
            return
        }
        var offset = link
        if let ends = tailEnds {
            repeat {
                s.key.append(tail[offset])
                offset += 1
            } while ends[offset - 1] != true
            return
        }
        while tail[offset] != 0 {
            s.key.append(tail[offset])
            offset += 1
        }
    }

    private func restoreNode(_ s: inout State, _ start: Int) {
        var node = start
        while true {
            if links[node] {
                restore(&s, link(node))
            } else {
                s.key.append(bases[node])
            }
            if node <= numL1Nodes {
                return
            }
            node = louds.select1(node) - node - 1
        }
    }
}

/// A mapped marisa trie: exact lookup, common prefix search and reverse lookup by key id.
public final class MarisaTrie: @unchecked Sendable {
    let top: MarisaLevel

    public init(_ bytes: UnsafeRawBufferPointer) throws {
        let header: [UInt8] = Array("We love Marisa.".utf8) + [0]
        if bytes.count < 16 || Array(bytes[0..<16]) != header {
            throw MecariError.badModel("marisa header")
        }
        var r = MarisaReader(buffer: bytes, position: 16)
        top = MarisaLevel(&r)
        if r.position != bytes.count {
            throw MecariError.badModel("marisa layout")
        }
    }

    public var count: Int {
        top.terminals.ones
    }

    public func lookup(_ key: [UInt8]) -> Int? {
        key.withUnsafeBytes { q in
            var s = MarisaLevel.State()
            while s.queryPosition < q.count {
                if top.findChild(q, &s) != true {
                    return nil
                }
            }
            if top.terminals[s.nodeId] != true {
                return nil
            }
            return top.terminals.rank1(s.nodeId)
        }
    }

    public func lookup(_ key: String) -> Int? {
        lookup(Array(key.utf8))
    }

    /// Keys that are prefixes of `query`, shortest first: (byte length, key id).
    public func commonPrefixSearch(_ query: UnsafeRawBufferPointer) -> [(length: Int, id: Int)] {
        var out: [(length: Int, id: Int)] = []
        var s = MarisaLevel.State()
        if top.terminals[0] {
            out.append((0, top.terminals.rank1(0)))
        }
        while s.queryPosition < query.count {
            if top.findChild(query, &s) != true {
                return out
            }
            if top.terminals[s.nodeId] {
                out.append((s.queryPosition, top.terminals.rank1(s.nodeId)))
            }
        }
        return out
    }

    public func commonPrefixSearch(_ query: [UInt8]) -> [(length: Int, id: Int)] {
        query.withUnsafeBytes { commonPrefixSearch($0) }
    }

    /// The key with this id.
    public func reverseLookup(_ id: Int) -> [UInt8] {
        var s = MarisaLevel.State()
        s.nodeId = top.terminals.select1(id)
        if s.nodeId == 0 {
            return []
        }
        while true {
            if top.links[s.nodeId] {
                let before = s.key.count
                top.restore(&s, top.link(s.nodeId))
                s.key[before...].reverse()
            } else {
                s.key.append(top.bases[s.nodeId])
            }
            if s.nodeId <= top.numL1Nodes {
                s.key.reverse()
                return s.key
            }
            s.nodeId = top.louds.select1(s.nodeId) - s.nodeId - 1
        }
    }

    /// Every (key, id) in id order. Used for small tries.
    public func allKeys() -> [[UInt8]] {
        (0..<count).map { reverseLookup($0) }
    }
}
