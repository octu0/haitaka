// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.

/// farmhash::farmhashmk::Hash32, the fingerprint of feature keys.
enum FarmHash {
    private static let c1: UInt32 = 0xCC9E2D51
    private static let c2: UInt32 = 0x1B873593

    @inline(__always) private static func rotate(_ v: UInt32, _ s: UInt32) -> UInt32 {
        if s == 0 {
            return v
        }
        return (v >> s) | (v << (32 - s))
    }

    @inline(__always) private static func fmix(_ h0: UInt32) -> UInt32 {
        var h = h0
        h ^= h >> 16
        h &*= 0x85EBCA6B
        h ^= h >> 13
        h &*= 0xC2B2AE35
        h ^= h >> 16
        return h
    }

    @inline(__always) private static func mur(_ a0: UInt32, _ h0: UInt32) -> UInt32 {
        var a = a0 &* c1
        a = rotate(a, 17)
        a &*= c2
        var h = h0 ^ a
        h = rotate(h, 19)
        return h &* 5 &+ 0xE6546B64
    }

    public static func hash32(_ s: UnsafeRawBufferPointer) -> UInt32 {
        let n = s.count
        @inline(__always) func fetch(_ p: Int) -> UInt32 { readUInt32(s, p) }
        if n <= 4 {
            var b: UInt32 = 0
            var c: UInt32 = 9
            for i in 0..<n {
                // The C++ reads each byte as a signed char.
                let v = UInt32(bitPattern: Int32(Int8(bitPattern: s[i])))
                b = b &* c1 &+ v
                c ^= b
            }
            return fmix(mur(b, mur(UInt32(n), c)))
        }
        if n <= 12 {
            var a = UInt32(n)
            var b = UInt32(n) &* 5
            var c: UInt32 = 9
            let d = b
            a &+= fetch(0)
            b &+= fetch(n - 4)
            c &+= fetch((n >> 1) & 4)
            return fmix(mur(c, mur(b, mur(a, d))))
        }
        if n <= 24 {
            var a = fetch((n >> 1) - 4)
            let b = fetch(4)
            let c = fetch(n - 8)
            let d = fetch(n >> 1)
            let e = fetch(0)
            let f = fetch(n - 4)
            var h = d &* c1 &+ UInt32(n)
            a = rotate(a, 12) &+ f
            h = mur(c, h) &+ a
            a = rotate(a, 3) &+ c
            h = mur(e, h) &+ a
            a = rotate(a &+ f, 12) &+ d
            h = mur(b, h) &+ a
            return fmix(h)
        }
        var h = UInt32(truncatingIfNeeded: n)
        var g = c1 &* UInt32(truncatingIfNeeded: n)
        var f = g
        @inline(__always) func rm(_ x: UInt32) -> UInt32 { rotate(x &* c1, 17) &* c2 }
        let a0 = rm(fetch(n - 4))
        let a1 = rm(fetch(n - 8))
        let a2 = rm(fetch(n - 16))
        let a3 = rm(fetch(n - 12))
        let a4 = rm(fetch(n - 20))
        h ^= a0
        h = rotate(h, 19)
        h = h &* 5 &+ 0xE6546B64
        h ^= a2
        h = rotate(h, 19)
        h = h &* 5 &+ 0xE6546B64
        g ^= a1
        g = rotate(g, 19)
        g = g &* 5 &+ 0xE6546B64
        g ^= a3
        g = rotate(g, 19)
        g = g &* 5 &+ 0xE6546B64
        f &+= a4
        f = rotate(f, 19) &+ 113
        var iterations = (n - 1) / 20
        var p = 0
        while true {
            let a = fetch(p)
            let b = fetch(p + 4)
            let c = fetch(p + 8)
            let d = fetch(p + 12)
            let e = fetch(p + 16)
            h &+= a
            g &+= b
            f &+= c
            h = mur(d, h) &+ e
            g = mur(c, g) &+ a
            f = mur(b &+ e &* c1, f) &+ d
            f &+= g
            g &+= f
            p += 20
            iterations -= 1
            if iterations == 0 {
                break
            }
        }
        g = rotate(g, 11) &* c1
        g = rotate(g, 17) &* c1
        f = rotate(f, 11) &* c1
        f = rotate(f, 17) &* c1
        h = rotate(h &+ g, 19)
        h = h &* 5 &+ 0xE6546B64
        h = rotate(h, 17) &* c1
        h = rotate(h &+ f, 19)
        h = h &* 5 &+ 0xE6546B64
        h = rotate(h, 17) &* c1
        return h
    }

    public static func hash32(_ bytes: [UInt8]) -> UInt32 {
        bytes.withUnsafeBytes { hash32($0) }
    }

    public static func hash32(_ s: String) -> UInt32 {
        hash32(Array(s.utf8))
    }
}
