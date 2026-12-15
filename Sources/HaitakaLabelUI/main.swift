import Foundation
import Haitaka
import Network

// Local web UI for reviewing training labels against recognizer outputs and editing the label errata.
// Usage: HaitakaLabelUI [--candidates <tsv>] [--errata <tsv>] [--port N], then open http://<this machine>:<port>/
// The candidates file is written by .tmp/labelclean/analyze.py; the errata file is a `LabelErrata`.

setbuf(stdout, nil)

enum LabelUIDefaults {
    static let candidates = ".tmp/labelclean/candidates.tsv"
    static let errata = ".tmp/labelclean/errata.tsv"
    static let port: UInt16 = 8765
}

var candidatesPath = LabelUIDefaults.candidates
var errataPath = LabelUIDefaults.errata
var port = LabelUIDefaults.port
var argIdx = 1
let args = CommandLine.arguments
while argIdx < args.count {
    switch args[argIdx] {
    case "--candidates":
        if (argIdx + 1) < args.count {
            candidatesPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--errata":
        if (argIdx + 1) < args.count {
            errataPath = args[argIdx + 1]
            argIdx += 1
        }
    case "--port":
        if (argIdx + 1) < args.count {
            port = UInt16(args[argIdx + 1]) ?? port
            argIdx += 1
        }
    default:
        break
    }
    argIdx += 1
}

/// One row of the candidates file: the header names become the JSON keys sent to the page.
struct Candidates {
    let columns: [String]
    let rows: [[String: String]]
    let paths: Set<String>

    static func load(path: String) -> Candidates? {
        guard let content = try? String(contentsOfFile: path, encoding: .utf8) else {
            return nil
        }
        let lines = content.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
        guard let head = lines.first else {
            return nil
        }
        let columns = head.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        var rows: [[String: String]] = []
        var paths = Set<String>()
        for line in lines.dropFirst() {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
            var row: [String: String] = [:]
            for (i, name) in columns.enumerated() where i < fields.count {
                row[name] = fields[i]
            }
            if let p = row["ファイル"] {
                paths.insert(p)
            }
            rows.append(row)
        }
        return Candidates(columns: columns, rows: rows, paths: paths)
    }

    /// The label a candidate was shown with (recorded in the errata as the label the decision was made on).
    func label(of path: String) -> String {
        for row in rows where row["ファイル"] == path {
            return row["ラベル"] ?? ""
        }
        return ""
    }
}

/// The candidates, read again whenever the file changes, so the page can be opened before the list exists.
final class CandidateSource: @unchecked Sendable {
    let path: String
    private var loaded = Candidates(columns: [], rows: [], paths: [])
    private var modified: Date? = nil

    init(path: String) {
        self.path = path
    }

    var current: Candidates {
        let stamp = (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date
        if stamp != modified {
            modified = stamp
            loaded = Candidates.load(path: path) ?? Candidates(columns: [], rows: [], paths: [])
        }
        return loaded
    }
}
let source = CandidateSource(path: candidatesPath)
/// The errata file, read from disk on every access: it is also rewritten outside the UI (written back to the subtitles
/// and emptied), and keeping it in memory would put the old decisions back on the next save.
final class ErrataStore: @unchecked Sendable {
    private let lock = NSLock()
    let path: String

    init(path: String) {
        self.path = path
    }

    var snapshot: LabelErrata {
        lock.lock()
        defer { lock.unlock() }
        return LabelErrata.load(path: path)
    }

    func update(_ body: (inout LabelErrata) -> Void) throws {
        lock.lock()
        defer { lock.unlock() }
        var errata = LabelErrata.load(path: path)
        body(&errata)
        try errata.save(path: path)
    }
}
let store = ErrataStore(path: errataPath)
print("candidates: \(source.current.rows.count) rows from \(candidatesPath) (read again when the file changes)")
print("errata: \(store.snapshot.entries.count) entries in \(errataPath)")

struct Response {
    var status = "200 OK"
    var contentType = "text/plain; charset=utf-8"
    var headers: [String] = ["Cache-Control: no-store"]
    var body = Data()
}

func json(_ object: Any) -> Response {
    var r = Response()
    r.contentType = "application/json; charset=utf-8"
    r.body = (try? JSONSerialization.data(withJSONObject: object)) ?? Data()
    return r
}

/// Requested byte range from a `Range: bytes=a-b` header (`a-` and `-n` forms included), clamped to `count`.
func byteRange(_ header: String?, count: Int) -> ClosedRange<Int>? {
    guard let h = header, h.hasPrefix("bytes="), 0 < count else {
        return nil
    }
    let spec = h.dropFirst("bytes=".count).split(separator: ",").first.map(String.init) ?? ""
    let ends = spec.split(separator: "-", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
    if ends.count != 2 {
        return nil
    }
    if ends[0].isEmpty {
        guard let n = Int(ends[1]), 0 < n else {
            return nil
        }
        return max(0, count - n) ... (count - 1)
    }
    guard let start = Int(ends[0]), start < count else {
        return nil
    }
    var end = count - 1
    if let e = Int(ends[1]) {
        end = min(e, count - 1)
    }
    if end < start {
        return nil
    }
    return start ... end
}

func handle(method: String, target: String, body: Data, range: String?) -> Response {
    let parts = target.split(separator: "?", maxSplits: 1).map(String.init)
    let route = parts[0]
    var query: [String: String] = [:]
    if 1 < parts.count {
        for item in parts[1].split(separator: "&") {
            let kv = item.split(separator: "=", maxSplits: 1).map(String.init)
            if kv.count == 2 {
                query[kv[0]] = kv[1].removingPercentEncoding ?? kv[1]
            }
        }
    }
    if method == "GET" && route == "/" {
        var r = Response()
        r.contentType = "text/html; charset=utf-8"
        r.body = Data(LabelUIPage.html.utf8)
        return r
    }
    let candidates = source.current
    if method == "GET" && route == "/api/items" {
        let errata = store.snapshot
        var items: [[String: Any]] = []
        for row in candidates.rows {
            var item: [String: Any] = row
            if let p = row["ファイル"], let e = errata.entries[p] {
                item["decision"] = e.decision.rawValue
                item["fixText"] = e.text
                item["note"] = e.note
            }
            items.append(item)
        }
        return json(["columns": candidates.columns, "items": items, "errataPath": store.path, "candidatesPath": source.path])
    }
    if method == "GET" && route == "/audio" {
        // Only files listed in the candidates are served.
        guard let p = query["path"], candidates.paths.contains(p), let data = FileManager.default.contents(atPath: p) else {
            var r = Response()
            r.status = "404 Not Found"
            return r
        }
        var r = Response()
        // Browsers fetch media in byte ranges; answering every request with the whole file makes the first play stop early.
        r.contentType = "audio/wav"
        r.headers = ["Accept-Ranges: bytes", "Cache-Control: private, max-age=3600"]
        r.body = data
        if let span = byteRange(range, count: data.count) {
            r.status = "206 Partial Content"
            r.headers.append("Content-Range: bytes \(span.lowerBound)-\(span.upperBound)/\(data.count)")
            r.body = data.subdata(in: span.lowerBound ..< (span.upperBound + 1))
        }
        return r
    }
    if method == "POST" && route == "/api/errata" {
        guard let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any], let p = obj["path"] as? String,
              candidates.paths.contains(p) else {
            var r = Response()
            r.status = "400 Bad Request"
            return r
        }
        let decisionName = obj["decision"] as? String ?? ""
        do {
            try store.update { errata in
                if let decision = LabelErrata.Decision(rawValue: decisionName) {
                    errata.set(LabelErrata.Entry(path: p, decision: decision, text: obj["text"] as? String ?? "",
                                                 note: obj["note"] as? String ?? "", original: candidates.label(of: p)))
                }
                if LabelErrata.Decision(rawValue: decisionName) == nil {
                    errata.remove(path: p)
                }
            }
        } catch {
            var r = Response()
            r.status = "500 Internal Server Error"
            r.body = Data("cannot write \(store.path): \(error)".utf8)
            return r
        }
        return json(["ok": true, "count": store.snapshot.entries.count])
    }
    var r = Response()
    r.status = "404 Not Found"
    return r
}

/// Reads one HTTP request (headers, then Content-Length bytes of body), answers it and closes the connection.
func serve(_ connection: NWConnection) {
    var buffer = Data()
    func receive() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { data, _, complete, error in
            if let d = data {
                buffer.append(d)
            }
            guard let headerEnd = buffer.range(of: Data("\r\n\r\n".utf8)) else {
                if complete || error != nil {
                    connection.cancel()
                    return
                }
                receive()
                return
            }
            let head = String(decoding: buffer[buffer.startIndex ..< headerEnd.lowerBound], as: UTF8.self)
            var length = 0
            var range: String? = nil
            for line in head.split(separator: "\r\n") {
                let lower = line.lowercased()
                if lower.hasPrefix("range:") {
                    range = lower.dropFirst("range:".count).trimmingCharacters(in: .whitespaces)
                }
                if lower.hasPrefix("content-length:") {
                    length = Int(lower.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)) ?? 0
                }
            }
            let body = buffer[headerEnd.upperBound...]
            if body.count < length && complete != true && error == nil {
                receive()
                return
            }
            let requestLine = head.split(separator: "\r\n").first.map(String.init) ?? ""
            let fields = requestLine.split(separator: " ").map(String.init)
            var response = Response()
            response.status = "400 Bad Request"
            if 2 <= fields.count {
                response = handle(method: fields[0], target: fields[1], body: Data(body.prefix(length)), range: range)
            }
            let extra = response.headers.map { $0 + "\r\n" }.joined()
            var out = Data("HTTP/1.1 \(response.status)\r\nContent-Type: \(response.contentType)\r\nContent-Length: \(response.body.count)\r\n\(extra)Connection: close\r\n\r\n".utf8)
            out.append(response.body)
            connection.send(content: out, completion: .contentProcessed { _ in connection.cancel() })
        }
    }
    receive()
}

let parameters = NWParameters.tcp
// Bound on every interface so other machines on the local network can open the page (no authentication).
parameters.requiredLocalEndpoint = NWEndpoint.hostPort(host: "0.0.0.0", port: NWEndpoint.Port(rawValue: port)!)
guard let listener = try? NWListener(using: parameters) else {
    print("error: cannot listen on port \(port)")
    exit(1)
}
listener.newConnectionHandler = { connection in
    connection.start(queue: .main)
    serve(connection)
}
listener.stateUpdateHandler = { state in
    switch state {
    case .ready:
        print("open http://localhost:\(port)/")
    case .failed(let error):
        print("error: \(error)")
        exit(1)
    default:
        break
    }
}
listener.start(queue: .main)
dispatchMain()
