import CryptoKit
import Foundation
import InferenceContracts
import MLX
import TensorIO

/// The handles are immutable after admission. TensorIO uses positional reads and verifies file identity.
final class MOSSPlatoInputs: @unchecked Sendable {
  let selection: MOSSPlatoKeySelection
  let model, key: SafeTensorFile
  let modelURL, keyURL: URL

  init(_ requested: MOSSPlatoKeySelection) throws {
    try requested.validate()
    let folder = URL(fileURLWithPath: requested.donorDirectory).standardizedFileURL.resolvingSymlinksInPath()
    keyURL = URL(fileURLWithPath: requested.keyPath).standardizedFileURL.resolvingSymlinksInPath()
    modelURL = folder.appendingPathComponent("model.safetensors")
    selection = .init(donorDirectory: folder.path, keyPath: keyURL.path)
    _ = try Self.checkedData(folder.appendingPathComponent("config.json"),
      bytes: MOSSPlatoKeySelection.donorConfigBytes, digest: MOSSPlatoKeySelection.donorConfigSHA256)
    key = try Self.checkedFile(keyURL, bytes: UInt64(MOSSPlatoKeySelection.keyBytes), digest: MOSSPlatoKeySelection.keyDigest)
    let metadata = key.metadata
    guard metadata["plato.method"] == "ridge", metadata["plato.target_preset"] == "moss_image",
      metadata["plato.source_layer"] == "last", metadata["plato.source_layer_norm"] == "true",
      metadata["plato.target_layer"] == "last", metadata["plato.target_layer_norm"] == "true",
      metadata["plato.source_template"] == MOSSQwenTokenizer.render("{prompt}"),
      metadata["plato.strip_prompt"] == "true",
      key.tensors["weight"]?.shape == [4096, 2048], key.tensors["weight"]?.dtype == "F16",
      key.tensors["mu_x"]?.shape == [2048], key.tensors["mu_y"]?.shape == [4096] else {
      throw MOSSError("Unexpected MOSS ridge extraction or projection geometry.")
    }
    model = try Self.checkedFile(modelURL, bytes: MOSSPlatoKeySelection.donorWeightsBytes,
      digest: MOSSPlatoKeySelection.donorWeightsSHA256)
  }

  func checkedTokenizer() throws -> Data {
    try Self.checkedData(URL(fileURLWithPath: selection.donorDirectory).appendingPathComponent("tokenizer.json"),
      bytes: MOSSPlatoKeySelection.donorTokenizerBytes, digest: MOSSPlatoKeySelection.donorTokenizerSHA256)
  }
  func checkUnchanged() throws {
    try model.checkUnchanged(at: modelURL)
    try key.checkUnchanged(at: keyURL)
  }
  private static func checkedData(_ url: URL, bytes: Int, digest: String) throws -> Data {
    let data = try MOSSImagePreflight.bounded(url, maximum: bytes)
    guard data.count == bytes, MOSSImagePreflight.digest(data) == digest else {
      throw MOSSError("Incorrect MOSS donor metadata: " + url.lastPathComponent)
    }
    return data
  }
  private static func checkedFile(_ url: URL, bytes: UInt64, digest: String) throws -> SafeTensorFile {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    // Duplicate the same open file for TensorIO. An atomic pathname change cannot substitute
    // different bytes between the streamed checksum and subsequent tensor reads.
    let file = try SafeTensorFile(url: URL(fileURLWithPath: "/dev/fd/\(handle.fileDescriptor)"))
    guard file.fileByteCount == bytes else { throw MOSSError("Unexpected MOSS file size: " + url.lastPathComponent) }
    try file.checkUnchanged(at: url)
    var hash = SHA256()
    while try autoreleasepool(invoking: {
      try Task.checkCancellation()
      guard let chunk = try handle.read(upToCount: 4 * 1024 * 1024), !chunk.isEmpty else { return false }
      hash.update(data: chunk)
      return true
    }) {}
    guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == digest else {
      throw MOSSError("MOSS checkpoint checksum mismatch: " + url.lastPathComponent)
    }
    try file.checkUnchanged(at: url)
    return file
  }
}

final class MOSSPlatoWeights: MOSSQwenWeightAccess {
  let inputs: MOSSPlatoInputs
  let format = MOSSQwenFormat.mlx2B
  let profiler: MOSSProfiler?
  init(_ inputs: MOSSPlatoInputs, profiler: MOSSProfiler? = nil) {
    self.inputs = inputs
    self.profiler = profiler
  }
  private func raw(_ name: String) -> String {
    "language_model.model." + name.dropFirst("language_model.".count)
  }
  func contains(_ name: String) -> Bool { inputs.model.tensors[raw(name)] != nil }
  static func read(_ name: String, from file: SafeTensorFile) throws -> MLXArray {
    guard let t = file.tensors[name], let type = ["U32": DType.uint32, "F16": .float16,
      "BF16": .bfloat16, "F32": .float32][t.dtype] else { throw MOSSError("Missing MOSS key or donor tensor: " + name) }
    return try file.withTensorBytes(named: name) { MLXArray(Data($0), t.shape.map(Int.init), dtype: type) }
  }
  func tensor(_ name: String) throws -> MLXArray { try Self.read(raw(name), from: inputs.model) }
  func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
    try quantizedMM(x, tensor(name + ".weight"), scales: tensor(name + ".scales"),
      biases: tensor(name + ".biases"), groupSize: 64, bits: 4)
  }
  func embeddings(_ tokens: [Int]) throws -> MLXArray {
    // The full packed vocabulary is large. Gather only the rows present in this request.
    func rows(_ suffix: String, _ columns: Int, _ dtype: DType) throws -> MLXArray {
      let stride = UInt64(columns * dtype.size)
      let name = raw("language_model.embed_tokens." + suffix)
      let values = try tokens.map { id -> MLXArray in
        let start = UInt64(id) * stride
        return try inputs.model.withTensorBytes(named: name, range: start..<(start + stride),
          access: .buffered) { MLXArray(Data($0), [1, columns], dtype: dtype) }
      }
      return concatenated(values, axis: 0)
    }
    return try dequantized(rows("weight", 256, .uint32), scales: rows("scales", 32, .bfloat16),
      biases: rows("biases", 32, .bfloat16), groupSize: 64, bits: 4).expandedDimensions(axis: 0)
  }
  func project(_ hidden: MLXArray) throws -> MLXArray {
    let xMean = try Self.read("mu_x", from: inputs.key)
    let yMean = try Self.read("mu_y", from: inputs.key)
    let weight = try Self.read("weight", from: inputs.key)
    return Self.project(hidden, weight: weight, sourceMean: xMean, targetMean: yMean)
  }
  static func project(_ hidden: MLXArray, weight: MLXArray, sourceMean: MLXArray, targetMean: MLXArray) -> MLXArray {
    (matmul(hidden.asType(.float32) - sourceMean, weight.asType(.float32).T) + targetMean).asType(hidden.dtype)
  }
}
