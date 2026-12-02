import CryptoKit
import Foundation
import InferenceContracts
import MLX
import TensorIO

/// Text-only conditioning for the pinned Qwen3.5 → H3 ridge and trained projections.
public enum H3PlatoKeyEncoder {
  // Retain one validated descriptor per pinned asset and the most recent token plan. Each lookup
  // compares inode, size, mtime and ctime through TensorIO before reusing a verification.
  private final class AdmissionCache: @unchecked Sendable {
    let lock = NSLock()
    var files: [String: SafeTensorFile] = [:]
    var prompt: String?
    var tokens: TokenPlan?
  }
  private static let cache = AdmissionCache()

  struct TokenPlan {
    let donorIDs: [Int32]
    let outputIDs: [Int32]
    let lastDonorRows: [Int]?
  }

  private struct Inputs {
    let model: SafeTensorFile
    let key: SafeTensorFile
    let sink: SafeTensorFile?
  }

  /// Validates the exact converted weights, fitted key, text tokenizer and geometry before MLX allocation.
  public static func validate(donor: URL, key: URL, tokenizer: URL, sink: URL? = nil,
    targetTokenizer: URL? = nil, variant: H3PlatoKeySelection.Variant = .ridge) throws {
    _ = try checkedData(tokenizer, bytes: 19_989_343, digest: H3PlatoKeySelection.donorTokenizerSHA256)
    if variant.isTrained { _ = try checkedTarget(targetTokenizer) }
    _ = try inputs(donor: donor, key: key, sink: sink, variant: variant)
  }

  private static func inputs(donor: URL, key: URL, sink: URL?, variant: H3PlatoKeySelection.Variant) throws -> Inputs {
    _ = try checkedData(donor.appendingPathComponent("config.json"), bytes: variant.donor.configBytes,
      digest: variant.donor.configSHA256)
    let map = try checkedFile(key, bytes: UInt64(variant.fileBytes), digest: variant.keySHA256)
    let sinkFile = try sink.map { try checkedFile($0, bytes: 20_648, digest: H3PlatoKeySelection.sinkSHA256) }
    let weights = try checkedFile(donor.appendingPathComponent("model.safetensors"),
      bytes: variant.donor.weightsBytes, digest: variant.donor.weightsSHA256)
    return Inputs(model: weights, key: map, sink: sinkFile)
  }

  /// Return the verified descriptors used by the image tower, including when a preparation
  /// worker runs without tokenizers or language/sampler components.
  static func referenceWeights(donor: URL, key: URL) throws -> (SafeTensorFile, SafeTensorFile) {
    let files = try inputs(donor: donor, key: key, sink: nil, variant: .textVisionLoRA)
    return (files.model, files.key)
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

  static func checkedTarget(_ target: URL?) throws -> Data {
    guard let target else { throw H3CheckpointError.invalid("Trained H3 keys require the target Qwen tokenizer.") }
    return try checkedData(target, bytes: 7_032_403, digest: H3PlatoKeySelection.targetTokenizerSHA256)
  }

  public static func tokenIDs(prompt: String, tokenizer: URL, targetTokenizer: URL? = nil,
    variant: H3PlatoKeySelection.Variant = .ridge) throws -> [Int32] {
    try tokenPlan(prompt: prompt, tokenizer: tokenizer, targetTokenizer: targetTokenizer, variant: variant).outputIDs
  }

  static func tokenPlan(prompt: String, tokenizer: URL, targetTokenizer: URL?,
    variant: H3PlatoKeySelection.Variant) throws -> TokenPlan {
    let data = try checkedData(tokenizer, bytes: 19_989_343, digest: H3PlatoKeySelection.donorTokenizerSHA256)
    let target = variant.isTrained ? try checkedTarget(targetTokenizer) : nil
    cache.lock.lock()
    defer { cache.lock.unlock() }
    if prompt == cache.prompt, let tokens = cache.tokens, (tokens.lastDonorRows == nil) == (target == nil) {
      return tokens
    }
    let encoder = try donorTokenizer(data)
    let tokens: TokenPlan
    if let target {
      let segmenter = try H3QwenTokenizer(bytes: target, useCheckpointSplit: true)
      let targetIDs = try segmenter.encode(prompt)
      try validateOutputLength(targetIDs.count)
      let pieces = try segmenter.individualPieces(targetIDs)
      var donorIDs: [Int32] = [], selected: [Int] = []
      for piece in pieces {
        let ids = try encoder.encode(piece)
        donorIDs.append(contentsOf: ids.isEmpty ? try encoder.encode(" ") : ids)
        guard donorIDs.count <= H3QwenRequest.maximumTextRows else {
          throw H3CheckpointError.invalid("Forced segmentation exceeds the H3 donor window of \(H3QwenRequest.maximumTextRows) text tokens.")
        }
        selected.append(donorIDs.count - 1)
      }
      tokens = TokenPlan(donorIDs: donorIDs, outputIDs: targetIDs, lastDonorRows: selected)
    } else {
      let ids = try encoder.encode(prompt)
      try validateOutputLength(ids.count)
      tokens = TokenPlan(donorIDs: ids, outputIDs: ids, lastDonorRows: nil)
    }
    guard tokens.donorIDs.allSatisfy({ (0..<248_320).contains($0) }) else {
      throw H3CheckpointError.invalid("H3 Plato’s Key input contains an unknown donor token.")
    }
    cache.prompt = prompt
    cache.tokens = tokens
    return tokens
  }

  static func donorTokenizer(_ data: Data) throws -> H3QwenTokenizer {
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
    return try H3QwenTokenizer(vocabulary: spec.model.vocab,
      merges: spec.model.merges.map { $0.joined(separator: " ") }, regex: regex,
      specialIDs: Dictionary(uniqueKeysWithValues: spec.added_tokens.map { ($0.content, $0.id) }),
      maximumEntries: 250_000)
  }

  private static func validateOutputLength(_ count: Int) throws {
    guard (1...H3QwenRequest.maximumTextRows).contains(count) else {
      throw H3CheckpointError.invalid("H3 Plato’s Key accepts 1–\(H3QwenRequest.maximumTextRows) output text tokens.")
    }
  }

  public static func encode(prompt: String, donor: URL, key: URL, tokenizer: URL,
    sink: URL? = nil, targetTokenizer: URL? = nil, variant: H3PlatoKeySelection.Variant = .ridge,
    progress: (Int, Int) throws -> Void = { _, _ in }) throws -> H3QwenTextEncoder.Output {
    guard Device.defaultDevice().deviceType == .gpu else {
      throw H3CheckpointError.invalid("H3 Plato’s Key conditioning requires an MLX Metal device.")
    }
    try Task.checkCancellation()
    let tokens = try tokenPlan(prompt: prompt, tokenizer: tokenizer, targetTokenizer: targetTokenizer, variant: variant)
    let source = try inputs(donor: donor, key: key, sink: sink, variant: variant)
    let originalLimit = Memory.cacheLimit
    Memory.cacheLimit = 128 * 1024 * 1024
    defer {
      Stream.gpu.synchronize()
      Memory.clearCache()
      Memory.cacheLimit = originalLimit
    }
    let adapter = variant.isTrained ? try H3PlatoTextAdapter(file: source.key, donor: variant.donor) : nil
    let states = try H3PlatoQwenDonor(geometry: .init(variant.donor), file: source.model, adapter: adapter)
      .encode(tokens.donorIDs, selectedRows: tokens.lastDonorRows, progress: progress)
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
    return .init(hidden: hidden, tokenIDs: tokens.outputIDs, tags: [Int32](repeating: 1, count: tokens.outputIDs.count))
  }

  static func project(_ states: MLXArray, matrix: MLXArray, donorMean: MLXArray,
    targetMean: MLXArray, scale: MLXArray, sink: MLXArray?) -> MLXArray {
    let mapped = matmul(states.asType(.float32) - donorMean.asType(.float32), matrix.asType(.float32)) * scale + targetMean.asType(.float32)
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
      case "F16": return MLXArray(bytes, shape, type: UInt16.self).view(dtype: .float16)
      case "F32": return MLXArray(bytes, shape, type: Float.self)
      default: throw H3CheckpointError.invalid("Unsupported donor/key tensor precision: \(name)")
      }
    }
  }
}
