// Ported from google/mecari (Apache License 2.0). See LICENSE in this directory.
import Foundation

/// A read-only memory-mapped file. The model is used in place, as the C++ library does.
public final class MappedFile: @unchecked Sendable {
    public let bytes: UnsafeRawBufferPointer
    private let length: Int

    public init(path: String) throws {
        let fd = open(path, O_RDONLY)
        if fd < 0 {
            throw MecariError.cannotOpen(path)
        }
        defer { close(fd) }
        var st = stat()
        if fstat(fd, &st) != 0 {
            throw MecariError.cannotOpen(path)
        }
        length = Int(st.st_size)
        guard let p = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), p != MAP_FAILED else {
            throw MecariError.cannotOpen(path)
        }
        bytes = UnsafeRawBufferPointer(start: UnsafeRawPointer(p), count: length)
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: bytes.baseAddress), length)
    }
}

public enum MecariError: Error, Equatable {
    case cannotOpen(String)
    case badModel(String)
}

/// Little-endian reads on a byte region.
@inlinable func readUInt32(_ b: UnsafeRawBufferPointer, _ at: Int) -> UInt32 {
    UInt32(littleEndian: b.loadUnaligned(fromByteOffset: at, as: UInt32.self))
}

@inlinable func readUInt16(_ b: UnsafeRawBufferPointer, _ at: Int) -> UInt16 {
    UInt16(littleEndian: b.loadUnaligned(fromByteOffset: at, as: UInt16.self))
}

@inlinable func readUInt64(_ b: UnsafeRawBufferPointer, _ at: Int) -> UInt64 {
    UInt64(littleEndian: b.loadUnaligned(fromByteOffset: at, as: UInt64.self))
}

/// A flatbuffers table read by hand: only the accessors the model needs.
struct FlatTable {
    let buffer: UnsafeRawBufferPointer
    let position: Int
    private let vtable: Int
    private let vtableSize: Int

    init(buffer: UnsafeRawBufferPointer, position: Int) {
        self.buffer = buffer
        self.position = position
        vtable = position - Int(Int32(bitPattern: readUInt32(buffer, position)))
        vtableSize = Int(readUInt16(buffer, vtable))
    }

    /// The root table of a flatbuffer that starts at the beginning of `buffer`.
    static func root(_ buffer: UnsafeRawBufferPointer) -> FlatTable {
        FlatTable(buffer: buffer, position: Int(readUInt32(buffer, 0)))
    }

    /// The four-byte file identifier after the root offset.
    static func identifier(_ buffer: UnsafeRawBufferPointer) -> String {
        String(decoding: UnsafeRawBufferPointer(rebasing: buffer[4..<8]), as: UTF8.self)
    }

    private func fieldOffset(_ id: Int) -> Int {
        let o = 4 + 2 * id
        if vtableSize <= o {
            return 0
        }
        return Int(readUInt16(buffer, vtable + o))
    }

    func has(_ id: Int) -> Bool {
        fieldOffset(id) != 0
    }

    func uint8(_ id: Int, default value: UInt8 = 0) -> UInt8 {
        let o = fieldOffset(id)
        if o == 0 {
            return value
        }
        return buffer[position + o]
    }

    func uint16(_ id: Int, default value: UInt16 = 0) -> UInt16 {
        let o = fieldOffset(id)
        if o == 0 {
            return value
        }
        return readUInt16(buffer, position + o)
    }

    func uint32(_ id: Int, default value: UInt32 = 0) -> UInt32 {
        let o = fieldOffset(id)
        if o == 0 {
            return value
        }
        return readUInt32(buffer, position + o)
    }

    /// Position of an inline struct field.
    func structPosition(_ id: Int) -> Int? {
        let o = fieldOffset(id)
        if o == 0 {
            return nil
        }
        return position + o
    }

    private func indirect(_ id: Int) -> Int? {
        let o = fieldOffset(id)
        if o == 0 {
            return nil
        }
        let p = position + o
        return p + Int(readUInt32(buffer, p))
    }

    func table(_ id: Int) -> FlatTable? {
        guard let p = indirect(id) else {
            return nil
        }
        return FlatTable(buffer: buffer, position: p)
    }

    /// (start of the elements, element count) of a vector field.
    func vector(_ id: Int) -> (start: Int, count: Int)? {
        guard let p = indirect(id) else {
            return nil
        }
        return (p + 4, Int(readUInt32(buffer, p)))
    }

    /// A [ubyte] field as a byte region.
    func bytes(_ id: Int) -> UnsafeRawBufferPointer? {
        guard let v = vector(id) else {
            return nil
        }
        return UnsafeRawBufferPointer(rebasing: buffer[v.start..<(v.start + v.count)])
    }

    /// A flatbuffer nested in a [ubyte] field.
    func nested(_ id: Int) -> FlatTable? {
        guard let b = bytes(id) else {
            return nil
        }
        return FlatTable.root(b)
    }

    func string(_ id: Int) -> String? {
        guard let b = bytes(id) else {
            return nil
        }
        return String(decoding: b, as: UTF8.self)
    }

    func tables(_ id: Int) -> [FlatTable] {
        guard let v = vector(id) else {
            return []
        }
        return (0..<v.count).map { i in
            let p = v.start + 4 * i
            return FlatTable(buffer: buffer, position: p + Int(readUInt32(buffer, p)))
        }
    }

    func strings(_ id: Int) -> [String] {
        guard let v = vector(id) else {
            return []
        }
        return (0..<v.count).map { i in
            let p = v.start + 4 * i
            let q = p + Int(readUInt32(buffer, p))
            let n = Int(readUInt32(buffer, q))
            return String(decoding: UnsafeRawBufferPointer(rebasing: buffer[(q + 4)..<(q + 4 + n)]), as: UTF8.self)
        }
    }

    func floats(_ id: Int) -> [Float] {
        guard let v = vector(id) else {
            return []
        }
        return (0..<v.count).map { i in Float(bitPattern: readUInt32(buffer, v.start + 4 * i)) }
    }
}
