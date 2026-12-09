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

    /// Decisions apply only to the label they were made on: fix replaces, drop removes, keep and stale entries keep.
    func testAppliedOnlyToTheOriginalLabel() {
        let errata = LabelErrata(entries: [
            LabelErrata.Entry(path: "/f.wav", decision: .fix, text: "節約を", original: "スイッチー役を"),
            LabelErrata.Entry(path: "/e.wav", decision: .fix, text: "", original: "黒、白"),
            LabelErrata.Entry(path: "/d.wav", decision: .drop, original: "あ"),
            LabelErrata.Entry(path: "/k.wav", decision: .keep, original: "はい"),
        ])
        XCTAssertEqual(errata.applied(path: "/f.wav", label: "スイッチー役を"), "節約を")
        XCTAssertEqual(errata.applied(path: "/f.wav", label: "別の発話"), "別の発話")
        XCTAssertEqual(errata.applied(path: "/e.wav", label: "黒、白"), "")
        XCTAssertNil(errata.applied(path: "/d.wav", label: "あ"))
        XCTAssertEqual(errata.applied(path: "/k.wav", label: "はい"), "はい")
        XCTAssertEqual(errata.applied(path: "/none.wav", label: "そのまま"), "そのまま")
    }
}
