import CryptoKit
import Foundation
import InferenceContracts
import MLX
import TensorIO

/// Text-only conditioning for the Qwen3.5-4B → H3 single-layer ridge release.
public enum H3PlatoKeyEncoder {
  private static let configDigest = "f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa"
  private static let tokenizerDigest = "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"

  // Retain only three validated file descriptors and the most recent token IDs. Each lookup
  // compares inode, size, mtime and ctime through TensorIO before reusing a verification.
  private final class AdmissionCache: @unchecked Sendable {
    let lock = NSLock()
    var files: [String: SafeTensorFile] = [:]
    var prompt: String?
    var ids: [Int32] = []
  }
  private static let cache = AdmissionCache()

  private struct Inputs {
    let model: SafeTensorFile
    let key: SafeTensorFile
    let sink: SafeTensorFile?
  }

  /// Validates the exact converted weights, fitted key, text tokenizer and geometry before MLX allocation.
  public static func validate(donor: URL, key: URL, tokenizer: URL, sink: URL? = nil) throws {
    _ = try checkedData(tokenizer, bytes: 19_989_343, digest: tokenizerDigest)
    _ = try inputs(donor: donor, key: key, sink: sink)
  }

  private static func inputs(donor: URL, key: URL, sink: URL?) throws -> Inputs {
    _ = try checkedData(donor.appendingPathComponent("config.json"), bytes: 3366, digest: configDigest)
    let map = try checkedFile(key, bytes: 52_460_548, digest: H3PlatoKeySelection.keySHA256)
    let sinkFile = try sink.map { try checkedFile($0, bytes: 20_648, digest: H3PlatoKeySelection.sinkSHA256) }
    let weights = try checkedFile(donor.appendingPathComponent("model.safetensors"),
      bytes: 3_034_300_695, digest: H3PlatoKeySelection.donorWeightsSHA256)
    return Inputs(model: weights, key: map, sink: sinkFile)
  }

  private static func checkedData(_ url: URL, bytes: Int, digest: String) throws -> Data {
    let resolved = url.resolvingSymlinksInPath()
    let info = try resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    guard resolved.isFileURL, info.isRegularFile == true, info.fileSize == bytes else {
      throw H3CheckpointError.invalid("Wrong H3 Plato’s Key input size or type: \(url.lastPathComponent)")
    }
    let data = try Data(contentsOf: resolved, options: .mappedIfSafe)
    guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == digest else {
      throw H3CheckpointError.invalid("H3 Plato’s Key checksum mismatch: \(url.lastPathComponent)")
    }
    return data
  }

  private static func checkedFile(_ url: URL, bytes: UInt64, digest: String) throws -> SafeTensorFile {
    let resolved = url.resolvingSymlinksInPath()
    cache.lock.lock()
    defer { cache.lock.unlock() }
    if let known = cache.files[digest], (try? known.checkUnchanged(at: resolved)) != nil {
      return known
    }
    let file = try SafeTensorFile(url: resolved)
    guard file.fileByteCount == bytes, try H3OmniCheckpoint.checkedDigest(file: file, url: resolved) == digest else {
      throw H3CheckpointError.invalid("Wrong H3 Plato’s Key checkpoint: \(url.lastPathComponent)")
    }
    cache.files[digest] = file
    return file
  }

  /// The release's token-span fit uses the donor's native sequence at inference, without a chat template.
  public static func tokenIDs(prompt: String, tokenizer: URL) throws -> [Int32] {
    let data = try checkedData(tokenizer, bytes: 19_989_343, digest: tokenizerDigest)
    cache.lock.lock()
    defer { cache.lock.unlock() }
    if prompt == cache.prompt { return cache.ids }
    struct Spec: Decodable {
      struct Model: Decodable { let vocab: [String: Int32]; let merges: [[String]] }
      struct Pre: Decodable {
        struct Step: Decodable { let pattern: [String: String]? }
        let pretokenizers: [Step]
      }
      struct Added: Decodable { let id: Int32; let content: String }
      let model: Model
      let pre_tokenizer: Pre
      let added_tokens: [Added]
    }
    let spec = try JSONDecoder().decode(Spec.self, from: data)
    guard let regex = spec.pre_tokenizer.pretokenizers.first?.pattern?["Regex"] else {
      throw H3CheckpointError.invalid("Missing Qwen3.5 donor token split.")
    }
    let encoder = try H3QwenTokenizer(vocabulary: spec.model.vocab,
      merges: spec.model.merges.map { $0.joined(separator: " ") }, regex: regex,
      specialIDs: Dictionary(uniqueKeysWithValues: spec.added_tokens.map { ($0.content, $0.id) }),
      maximumEntries: 250_000)
    let ids = try encoder.encode(prompt)
    guard (1...H3QwenRequest.maximumTextRows).contains(ids.count),
      ids.allSatisfy({ (0..<248_320).contains($0) }) else {
      throw H3CheckpointError.invalid("H3 Plato’s Key accepts 1–\(H3QwenRequest.maximumTextRows) donor text tokens.")
    }
    cache.prompt = prompt
    cache.ids = ids
    return ids
  }

  public static func encode(prompt: String, donor: URL, key: URL, tokenizer: URL,
    sink: URL? = nil, progress: (Int, Int) throws -> Void = { _, _ in }) throws -> H3QwenTextEncoder.Output {
    guard Device.defaultDevice().deviceType == .gpu else {
      throw H3CheckpointError.invalid("H3 Plato’s Key conditioning requires an MLX Metal device.")
    }
    try Task.checkCancellation()
    let ids = try tokenIDs(prompt: prompt, tokenizer: tokenizer)
    let source = try inputs(donor: donor, key: key, sink: sink)
    let originalLimit = Memory.cacheLimit
    Memory.cacheLimit = 128 * 1024 * 1024
    defer {
      Stream.gpu.synchronize()
      Memory.clearCache()
      Memory.cacheLimit = originalLimit
    }
    let states = try H3PlatoQwenDonor(file: source.model).encode(ids, progress: progress)
    try Task.checkCancellation()
    let mapped = try project(states, matrix: tensor(source.key, "R"),
      donorMean: tensor(source.key, "donor_mean"), targetMean: tensor(source.key, "target_mean"),
      scale: tensor(source.key, "scale"), sink: source.sink.map { try tensor($0, "token0_sink") })
    let hidden = mapped.asType(.bfloat16)
    eval(hidden)
    try source.model.checkUnchanged(at: donor.appendingPathComponent("model.safetensors"))
    try source.key.checkUnchanged(at: key)
    if let sink { try source.sink?.checkUnchanged(at: sink) }
    try Task.checkCancellation()
    return .init(hidden: hidden, tokenIDs: ids, tags: [Int32](repeating: 1, count: ids.count))
  }

  static func project(_ states: MLXArray, matrix: MLXArray, donorMean: MLXArray,
    targetMean: MLXArray, scale: MLXArray, sink: MLXArray?) -> MLXArray {
    let mapped = matmul(states.asType(.float32) - donorMean, matrix) * scale + targetMean
    guard let sink, mapped.dim(0) >= 2 else { return mapped }
    let first = mapped[0]
    let firstRMS = sqrt(mean(first * first))
    let selected = MLX.where(firstRMS .< 50, sink, first)
    return concatenated([selected.expandedDimensions(axis: 0), mapped[1...]], axis: 0)
  }

  static func tensor(_ file: SafeTensorFile, _ name: String) throws -> MLXArray {
    guard let desc = file.tensors[name] else { throw H3CheckpointError.invalid("Missing donor/key tensor \(name)") }
    let shape = desc.shape.map(Int.init)
    return try file.withTensorBytes(named: name) { bytes in
      switch desc.dtype {
      case "U32": return MLXArray(bytes, shape, type: UInt32.self)
      case "BF16": return MLXArray(bytes, shape, type: UInt16.self).view(dtype: .bfloat16)
      case "F32": return MLXArray(bytes, shape, type: Float.self)
      default: throw H3CheckpointError.invalid("Unsupported donor/key tensor precision: \(name)")
      }
    }
  }
}
