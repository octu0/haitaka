import Darwin
import Foundation
import MLX

/// System memory pressure seen from the training loop: swap traffic since the last reading and this process's physical
/// footprint (which includes the MLX buffers on the GPU, unlike the resident size).
public struct MemoryWatch {
    public var swapIns: UInt64 = 0
    public var swapOuts: UInt64 = 0

    public static func counters() -> (ins: UInt64, outs: UInt64) {
        var info = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
        }
        if result != KERN_SUCCESS {
            return (0, 0)
        }
        return (UInt64(info.swapins), UInt64(info.swapouts))
    }

    public static func footprintMB() -> Int {
        return processFootprint() >> 20
    }

    public init() {
        let c = Self.counters()
        swapIns = c.ins
        swapOuts = c.outs
    }

    /// Pages swapped in and out since the last call.
    public mutating func delta() -> (ins: UInt64, outs: UInt64) {
        let c = Self.counters()
        let d = (ins: c.ins &- swapIns, outs: c.outs &- swapOuts)
        swapIns = c.ins
        swapOuts = c.outs
        return d
    }
}


extension MemoryWatch {
    /// Memory limits for MLX training on a 64 GB machine: total MLX memory (arrays plus cache) and the buffer cache.
    /// Beyond the limit MLX reuses or waits for buffers instead of pushing the system into swap.
    public static let mlxMemoryLimit = 40 << 30

    /// Sets MLX's memory limit and buffer cache limit.
    public static func limitMLX(cache: Int) {
        Memory.memoryLimit = mlxMemoryLimit
        Memory.cacheLimit = cache
    }

    /// One log line: swap traffic since the last call, this process's footprint and MLX's peak, with a warning when
    /// pages were swapped out.
    public mutating func report(step: Int) -> String {
        let swapped = delta()
        var warning = ""
        if 0 < swapped.outs {
            warning = " ⚠ swapping"
        }
        return "    [memory] step \(step): swap in \(swapped.ins) / out \(swapped.outs) pages, footprint \(Self.footprintMB()) MB, " +
            "MLX peak \(Memory.peakMemory >> 20) MB" + warning
    }
}
