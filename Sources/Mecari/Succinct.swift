// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// Reads a little-endian base-128 varint.
func readVarint(_ b: UnsafeRawBufferPointer, _ p: inout Int) -> UInt64 {
    var shift: UInt64 = 0
    var v: UInt64 = 0
    while true {
        let c = b[p]
        p += 1
        v |= UInt64(c & 0x7F) << shift
        if c < 0x80 {
            return v
        }
        shift += 7
    }
}

/// Reads `width` (at most 57) bits starting at bit `bit`, least significant bit first.
@inline(__always) func readBits(_ b: UnsafeRawBufferPointer, bit: Int, width: Int) -> UInt64 {
    if width == 0 {
        return 0
    }
    var v: UInt64 = 0
    let first = bit >> 3
    let last = min(b.count, first + 8)
    for i in first..<last {
        v |= UInt64(b[i]) << UInt64(8 * (i - first))
    }
    return (v >> UInt64(bit & 7)) & ((UInt64(1) << UInt64(width)) - 1)
}

/// gloop Elias-Fano arrays (layout of version 2 and later), decoded once into memory.
enum EliasFano {
    static func decode(_ b: UnsafeRawBufferPointer) -> [UInt64] {
        var p = 0
        _ = readVarint(b, &p)
        _ = readVarint(b, &p)
        let size = Int(readVarint(b, &p))
        let maxValue = readVarint(b, &p)
        let width = Int(readVarint(b, &p))
        let zeroBits = Int(maxValue >> UInt64(width))
        let highBytes = (size + zeroBits + 1 + 7) / 8
        let high = UnsafeRawBufferPointer(rebasing: b[p..<(p + highBytes)])
        let lowStart = p + highBytes
        let low = UnsafeRawBufferPointer(rebasing: b[lowStart..<min(b.count, lowStart + (size * width + 7) / 8)])
        var out: [UInt64] = []
        out.reserveCapacity(size)
        var i = 0
        for byteIndex in 0..<high.count {
            var byte = high[byteIndex]
            while byte != 0 && i < size {
                let lowest = byte.trailingZeroBitCount
                byte &= byte &- 1
                let hi = UInt64(byteIndex * 8 + lowest - i)
                out.append((hi << UInt64(width)) | readBits(low, bit: i * width, width: width))
                i += 1
            }
            if size <= i {
                break
            }
        }
        return out
    }
}

/// gloop ShrunkArray of complexity 1: fixed-width bit fields.
struct ShrunkArray {
    let data: UnsafeRawBufferPointer
    let width: Int
    let base: Int

    init(table: FlatTable) throws {
        guard let key = table.structPosition(0), let data = table.bytes(1) else {
            throw MecariError.badModel("shrunk array")
        }
        let k0 = readUInt64(table.buffer, key)
        let k1 = readUInt64(table.buffer, key + 8)
        if k1 != 0 {
            throw MecariError.badModel("shrunk array of complexity above 1")
        }
        self.data = data
        width = Int(k0 & 0x7F)
        base = Int(k0 >> 13)
    }

    subscript(i: Int) -> Int {
        Int(readBits(data, bit: base + i * width, width: width))
    }
}

/// subako FeatureIndexer: feature keys are farmhash32 fingerprints, weights are 8-bit codebook indices.
struct FeatureIndexer {
    let keys: [UInt32]
    let codebook: [Float]
    let weightIndices: UnsafeRawBufferPointer

    init(table: FlatTable) throws {
        guard let keyBytes = table.bytes(0) else {
            throw MecariError.badModel("feature keys")
        }
        if table.uint8(1) != 2 || table.uint8(3) != 0 {
            throw MecariError.badModel("feature indexer: only Fixed8 weights with farmhash32 are supported")
        }
        guard let weights = table.table(2), let indices = weights.bytes(1) else {
            throw MecariError.badModel("feature weights")
        }
        keys = EliasFano.decode(keyBytes).map { UInt32(truncatingIfNeeded: $0) }
        codebook = weights.floats(0)
        weightIndices = indices
        if keys.count != indices.count || codebook.count != 256 {
            throw MecariError.badModel("feature indexer sizes")
        }
    }

    /// Index of the feature, or nil when the model does not have it.
    func index(of fingerprint: UInt32) -> Int? {
        var lo = 0
        var hi = keys.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if keys[mid] < fingerprint {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        if lo < keys.count && keys[lo] == fingerprint {
            return lo
        }
        return nil
    }

    func weight(at index: Int) -> Float {
        codebook[Int(weightIndices[index])]
    }
}
