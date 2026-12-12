import XCTest
@testable import Haitaka

final class LabelErrataTests: XCTestCase {
    /// Entries survive saving and loading; fields with tabs or line breaks are flattened, and a later entry for the
    /// same path replaces the earlier one.
    func testRoundTripAndReplace() throws {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("errata_\(UUID().uuidString).tsv").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        var errata = LabelErrata()
        errata.set(LabelErrata.Entry(path: "/a/b.wav", decision: .fix, text: "今日は\t晴れ", note: "一行目\n二行目"))
        errata.set(LabelErrata.Entry(path: "/a/c.wav", decision: .drop))
        errata.set(LabelErrata.Entry(path: "/a/d.wav", decision: .keep, note: "後ろは bot"))
        errata.set(LabelErrata.Entry(path: "/a/c.wav", decision: .keep))
        try errata.save(path: path)
        let loaded = LabelErrata.load(path: path)
        XCTAssertEqual(loaded.entries.count, 3)
        XCTAssertEqual(loaded.entries["/a/b.wav"], LabelErrata.Entry(path: "/a/b.wav", decision: .fix, text: "今日は 晴れ", note: "一行目 二行目"))
        XCTAssertEqual(loaded.entries["/a/c.wav"]?.decision, .keep)
        XCTAssertEqual(loaded.entries["/a/d.wav"]?.note, "後ろは bot")
        XCTAssertTrue(loaded.serialized.hasPrefix(LabelErrata.header + "\n"))
    }

    /// A missing file is empty errata, and lines with an unknown decision are skipped.
    func testMissingFileAndUnknownDecision() throws {
        XCTAssertTrue(LabelErrata.load(path: "/nonexistent/errata.tsv").entries.isEmpty)
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("errata_\(UUID().uuidString).tsv").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        try (LabelErrata.header + "\n/a.wav\tmaybe\tx\t\n/b.wav\tdrop\t\t\n").write(toFile: path, atomically: true, encoding: .utf8)
        let loaded = LabelErrata.load(path: path)
        XCTAssertEqual(Array(loaded.entries.keys), ["/b.wav"])
    }
}
