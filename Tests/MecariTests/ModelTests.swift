import XCTest
@testable import Mecari

/// Tests that read the released model (.tmp/mecari/models/mecari_prons.bin). Skipped when it is not there.
final class ModelTests: XCTestCase {
    static let modelPath = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent(".tmp/mecari/models/mecari_prons.bin").path

    func modelFile() throws -> MappedFile {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.modelPath), "model not downloaded")
        return try MappedFile(path: Self.modelPath)
    }

    func testFarmHashMatchesReference() {
        // Values of farmhashmk::Hash32 from the reference implementation (the Python port checked against the model).
        let expected: [(String, UInt32)] = [("", 0xdc56d17a), ("a", 0x3c973d4d), ("SQL", 0x4ce1e1cd), ("W:東京", 0xa489151f),
                                            ("WR:東京/とーきょー", 0x2284a991), (String(repeating: "x", count: 30), 0x70412782),
                                            ("W2+1:私+わたし/は/東京", 0xecc5b59c)]
        for (key, value) in expected {
            XCTAssertEqual(FarmHash.hash32(key), value, key)
        }
    }

    func testFeatureKeysOfTheModel() throws {
        let file = try modelFile()
        XCTAssertEqual(FlatTable.identifier(file.bytes), "MJL0")
        let root = FlatTable.root(file.bytes)
        let scorer = try XCTUnwrap(root.nested(1))
        let indexer = try FeatureIndexer(table: try XCTUnwrap(scorer.table(1)))
        XCTAssertEqual(indexer.keys.count, 3_651_396)
        for key in ["W:東京", "WR:東京/とーきょー", "W-1:は+わ/私", "W+1:私+わたし/は", "S:DIGITS_S", "CNT_S_NUM", "SQL", "LL", "WL:5"] {
            XCTAssertNotNil(indexer.index(of: FarmHash.hash32(key)), key)
        }
        for key in ["WR:東京/とうきょう", "W:xyzzy-not-a-feature"] {
            XCTAssertNil(indexer.index(of: FarmHash.hash32(key)), key)
        }
    }

    func testLexicon() throws {
        let file = try modelFile()
        let populator = try XCTUnwrap(FlatTable.root(file.bytes).nested(0))
        let lexicon = try Lexicon(table: try XCTUnwrap(populator.nested(5)))
        XCTAssertEqual(lexicon.spellings.count, 823_614)
        XCTAssertEqual(lexicon.pronLists.count, 380_204)
        for id in stride(from: 0, to: lexicon.spellings.count, by: 9_973) {
            XCTAssertEqual(lexicon.spellings.lookup(lexicon.spellings.reverseLookup(id)), id)
        }
        let tokyo = try XCTUnwrap(lexicon.lookup("東京"))
        XCTAssertTrue(lexicon.entries(tokyo).contains([PronPart(pron: "とーきょー")]))
        let wa = try XCTUnwrap(lexicon.lookup("は"))
        XCTAssertTrue(lexicon.entries(wa).contains { $0.map(\.pron) == ["わ"] })
        let prefixes = Array("東京都庁".utf8).withUnsafeBytes { lexicon.prefixSearch($0) }
        let lengths = prefixes.map(\.length)
        XCTAssertEqual(lengths, lengths.sorted())
        XCTAssertTrue(lengths.contains(6))
        XCTAssertNil(lexicon.lookup("xyzzy東京都庁ではない"))
    }
}

final class UnicodePropertiesTests: XCTestCase {
    func testMatchesTheIcuDump() {
        let a = UnicodeTable.properties(0x3042)
        XCTAssertEqual(a.script, "Hira")
        XCTAssertEqual(a.generalCategory, .otherLetter)
        XCTAssertEqual(a.block, Block.hiragana)
        XCTAssertEqual(a.category, UInt8(ascii: "F"))
        let choonpu = UnicodeTable.properties(0x30FC)
        XCTAssertEqual(choonpu.script, "Zyyy")
        XCTAssertTrue(choonpu.hasKatakana && choonpu.hasHiragana)
        XCTAssertTrue(UnicodeTable.properties(0x20).isWhitespace)
        let grin = UnicodeTable.properties(0x1F600)
        XCTAssertTrue(grin.isEmoji)
        XCTAssertEqual(grin.category, UInt8(ascii: "`"))
        XCTAssertEqual(UnicodeTable.properties(0x41).category, UInt8(ascii: "A"))
    }
}

/// Compares the analyzer with outputs of the C++ mecari_analyze_main (.tmp/mecari/golden, made in the Linux container).
final class GoldenTests: XCTestCase {
    func testGoldenOutputs() throws {
        let dir = URL(fileURLWithPath: ModelTests.modelPath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("golden")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: dir.appendingPathComponent("input.txt").path), "golden outputs not generated")
        let analyzer = try MecariAnalyzer(modelPath: ModelTests.modelPath)
        for name in ["", "_semiotic"] {
            let inputPath = dir.appendingPathComponent("input\(name).txt").path
            if FileManager.default.fileExists(atPath: inputPath) != true {
                continue
            }
            let inputs = try String(contentsOfFile: inputPath, encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: false)
            let expected = try String(contentsOfFile: dir.appendingPathComponent("output\(name).txt").path, encoding: .utf8)
                .split(separator: "\n", omittingEmptySubsequences: false)
            var outputs: [String] = []
            var same = 0
            let start = Date()
            for (i, line) in expected.enumerated() where i < inputs.count && line.isEmpty != true {
                let out = MecariAnalyzer.mcorpusLine(analyzer.analyze(String(inputs[i])))
                outputs.append(out)
                if out == line {
                    same += 1
                }
            }
            let elapsed = Date().timeIntervalSince(start)
            try (outputs.joined(separator: "\n") + "\n").write(toFile: dir.appendingPathComponent("swift_output\(name).txt").path,
                                                               atomically: true, encoding: .utf8)
            print("golden\(name): \(same) / \(outputs.count) lines identical, \(elapsed) s")
        }
    }
}

final class ProbeTests: XCTestCase {
    /// Writes the Swift lattice dump of .tmp/mecari/golden/probe_input.txt to probe_swift.txt.
    func testDumpProbeLattices() throws {
        let dir = URL(fileURLWithPath: ModelTests.modelPath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("golden")
        let inputPath = dir.appendingPathComponent("probe_input.txt").path
        try XCTSkipUnless(FileManager.default.fileExists(atPath: inputPath), "no probe input")
        let analyzer = try MecariAnalyzer(modelPath: ModelTests.modelPath)
        var out = ""
        for line in try String(contentsOfFile: inputPath, encoding: .utf8).split(separator: "\n") {
            out += analyzer.dumpLattice(String(line))
        }
        try out.write(toFile: dir.appendingPathComponent("probe_swift.txt").path, atomically: true, encoding: .utf8)
    }
}
