import Foundation
import Haitaka
import MLX

// Speech samples for the models that read the acoustic model's frames (charctc, charjoint): manifest reading, batches
// of similar length, features in parallel and zero padding.

enum SpeechDefaults {
    /// Padded frames and utterances per batch.
    static let frameBudget = 32768
    static let maxBatch = 256
    static let workers = 8
    static let cacheLimitBytes = 8 << 30
    /// Utterances with more characters per frame are dropped from training (subtitle cut off or shifted).
    static let maxCharsPerFrame = 0.5
    static let logEvery = 500
}

struct SpeechSample {
    let path: String
    let fileId: String
    let text: String
    let frames: Int
}

nonisolated(unsafe) let speechLaugh = try! NSRegularExpression(pattern: "[(（][^()（）]{0,6}?笑[^()（）]{0,6}?[)）]")

/// The text the decoder learns to write: laugh annotations and ♪ dropped, runs of spaces collapsed.
func speechText(_ raw: String) -> String {
    let range = NSRange(raw.startIndex..., in: raw)
    let dropped = speechLaugh.stringByReplacingMatches(in: raw, range: range, withTemplate: "").replacingOccurrences(of: "♪", with: "")
    return dropped.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
}

func readSpeechSamples(_ path: String) -> [SpeechSample] {
    var pairs: [(path: String, text: String)] = []
    for line in readLines(path) {
        guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              let p = obj["path"] as? String, let t = obj["text"] as? String else {
            continue
        }
        pairs.append((path: p, text: t))
    }
    let dataset = SpeechDataset.lazyFromManifest(pairs: pairs, workers: SpeechDefaults.workers)
    return dataset.metaSamples.map { m in
        SpeechSample(path: m.path, fileId: ((m.path as NSString).lastPathComponent as NSString).deletingPathExtension,
                     text: speechText(m.rawText), frames: m.frameCount)
    }
}

/// Utterances of similar length, at most `frameBudget` padded frames and `maxBatch` utterances per batch.
func speechBatches(_ samples: [SpeechSample]) -> [[Int]] {
    let budget = SpeechDefaults.frameBudget
    let rows = SpeechDefaults.maxBatch
    let order = samples.indices.sorted { samples[$0].frames < samples[$1].frames }
    var batches: [[Int]] = []
    var current: [Int] = []
    for i in order {
        let width = roundUp(samples[i].frames)
        if current.isEmpty != true && (rows <= current.count || budget < width * (current.count + 1)) {
            batches.append(current)
            current = []
        }
        current.append(i)
    }
    if current.isEmpty != true {
        batches.append(current)
    }
    return batches
}

final class SpeechFeatures: @unchecked Sendable {
    var items: [[[Float]]]
    init(count: Int) {
        items = [[[Float]]](repeating: [], count: count)
    }
}

func speechFeatures(_ samples: [SpeechSample], _ indices: [Int], augmenter: FeatureAugmenter?) -> [[[Float]]] {
    let buffer = SpeechFeatures(count: indices.count)
    let workers = max(1, min(SpeechDefaults.workers, indices.count))
    DispatchQueue.concurrentPerform(iterations: workers) { worker in
        var i = worker
        while i < indices.count {
            let path = samples[indices[i]].path
            buffer.items[i] = autoreleasepool {
                SpeechDataset.loadFeatures(path: path, pcmTransform: augmenter?.pcmTransform).features
            }
            i += workers
        }
    }
    return buffer.items
}

/// Features [B, F, D] zero-padded to a multiple of 32 frames, with each row's frame count.
func speechPadded(_ batch: [[[Float]]]) -> (MLXArray, [Int]) {
    let counts = batch.map { $0.count }
    let width = roundUp(counts.max() ?? 1)
    let dim = StreamingFeatureFrontEnd.inputDim
    var flat = [Float](repeating: 0.0, count: batch.count * width * dim)
    var b = 0
    while b < batch.count {
        var t = 0
        while t < batch[b].count {
            let offset = (b * width + t) * dim
            var d = 0
            while d < dim {
                flat[offset + d] = batch[b][t][d]
                d += 1
            }
            t += 1
        }
        b += 1
    }
    return (MLXArray(flat, [batch.count, width, dim]), counts)
}

/// Sinusoidal positions [1, frames, dim] (sin on even channels, cos on odd).
func framePositions(frames: Int, dim: Int) -> MLXArray {
    var values = [Float](repeating: 0.0, count: frames * dim)
    var m = 0
    while m < frames {
        var k = 0
        while k < dim / 2 {
            let angle = Double(m) / pow(10000.0, Double(2 * k) / Double(dim))
            values[m * dim + 2 * k] = Float(sin(angle))
            values[m * dim + 2 * k + 1] = Float(cos(angle))
            k += 1
        }
        m += 1
    }
    return MLXArray(values, [1, frames, dim])
}

