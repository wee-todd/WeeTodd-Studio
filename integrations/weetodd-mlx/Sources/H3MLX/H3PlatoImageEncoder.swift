import Foundation
import InferenceContracts
import MLX
import TensorIO

/// Produces the frozen H3 rows in an encoder process that exits before transformer sampling.
public enum H3PlatoImageEncoder {
  public struct Reference: Codable {
    public let source: String
    public let mergedRows: Int
    public let visualLoRAPairsApplied: Int
  }

  public struct Receipt: Codable {
    public let modelSHA256: String
    public let keySHA256: String
    public let references: [Reference]
    public let textLoRAPairsApplied: Int
    public let rows: Int
    public let mlxPeak: Int
  }

  static func request(_ data: Data) throws -> (H3NativeImageRequest, H3PlatoKeySelection) {
    guard data.count <= 1024 * 1024,
      let fields = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      Set(fields.keys).subtracting(["format"]) == ["base", "selection"],
      fields["format"] == nil || ["weetodd-h3-image-encode-v1", "forest-encoder-v1"].contains(fields["format"] as? String ?? ""),
      var base = fields["base"] as? [String: Any],
      let still = base.removeValue(forKey: "still_image") as? [String: Any],
      still["mode"] as? String == "h3_image", still["frame_selection"] as? String == "middle",
      let rawSelection = fields["selection"] else {
      throw H3CheckpointError.invalid("Choose a native H3 still recipe and 4B Plato vision key.")
    }
    let selection = try H3PlatoKeySelection(recipe: rawSelection)
    guard selection.variant == .textVisionLoRA else {
      throw H3CheckpointError.invalid("H3 stills require the Qwen3.5-4B trained text and vision key.")
    }
    return try (H3NativeImageRequest.compile(base, forEncoding: true), selection)
  }

  public static func encode(requestData: Data, output: URL,
    progress: (String) -> Void = { _ in }) throws -> Receipt {
    let (job, selection) = try request(requestData)
    try H3ImageMemoryPlan.checkDevice(rows: job.geometry.videoRows, geometry: job.geometry)
    let manager = FileManager.default
    guard output.isFileURL, output.pathExtension == "safetensors", !manager.fileExists(atPath: output.path) else {
      throw H3CheckpointError.invalid("Choose a new .safetensors destination.")
    }
    let tokenizer = selection.donorDirectory.appendingPathComponent("tokenizer.json")
    try H3PlatoKeyEncoder.validate(donor: selection.donorDirectory, key: selection.keyURL, tokenizer: tokenizer,
      sink: selection.sinkURL, targetTokenizer: selection.targetTokenizerURL, variant: selection.variant)
    _ = try H3PlatoKeyEncoder.checkedTarget(job.tokenizer)
    let modelURL = selection.donorDirectory.appendingPathComponent("model.safetensors")
    let model = try SafeTensorFile(url: modelURL), key = try SafeTensorFile(url: selection.keyURL)
    var grids: [H3QwenRequest.Grid] = []
    var features: [MLXArray] = []
    var references: [Reference] = []
    let oldLimit = Memory.cacheLimit
    Memory.cacheLimit = 48 * 1024 * 1024
    defer { Stream.gpu.synchronize(); Memory.clearCache(); Memory.cacheLimit = oldLimit }
    for (index, picture) in job.pictures.enumerated() {
      progress("Encoding reference \(index + 1) of \(job.pictures.count)")
      try autoreleasepool {
        let loaded = try H3StillReferenceMedia.load(path: picture.path, maximumPixels: 1_048_576, nativeImage: true)
        guard loaded.sourceSHA256 == picture.sha256 else { throw H3CheckpointError.invalid("Selected reference changed.") }
        let image = loaded.reference
        let result = try H3PlatoVision4B.encodeWithAudit(reference: image, donor: model, key: key, useLoRA: true)
        let rows = (image.height / 32) * (image.width / 32)
        guard result.hidden.shape == [rows, 2560], result.appliedPairs == 98,
          all(isFinite(result.hidden)).item(Bool.self) else {
          throw H3CheckpointError.invalid("The learned vision encoder returned invalid reference features.")
        }
        grids.append(.init(temporal: 1, height: image.height / 16, width: image.width / 16))
        features.append(result.hidden)
        references.append(.init(source: picture.sha256, mergedRows: rows, visualLoRAPairsApplied: result.appliedPairs))
      }
    }
    let tokens = try autoreleasepool { try H3PlatoImageTokens(prompt: job.prompt, grids: grids, targetURL: job.tokenizer, donorURL: tokenizer) }
    let images: MLXArray? = features.isEmpty ? nil : concatenated(features, axis: 0)
    if let images { eval(images) }
    features.removeAll()
    Memory.clearCache()
    let (hidden, pairs) = try H3PlatoVisionLanguage4B.encode(donor: selection.donorDirectory, key: selection.keyURL,
      sink: selection.sinkURL, ids: tokens.ids, positions: tokens.positions, imageFeatures: images,
      selectedRows: tokens.selected, tags: tokens.plan.tags) { index, total in progress("Language layer \(index) of \(total)") }
    guard pairs == 121, hidden.dtype == .bfloat16, hidden.shape == [tokens.selected.count, 5120],
      all(isFinite(hidden)).item(Bool.self) else { throw H3CheckpointError.invalid("The learned language encoder returned invalid H3 rows.") }
    try model.checkUnchanged(at: modelURL)
    try key.checkUnchanged(at: selection.keyURL)
    let modelHash = selection.variant.donor.weightsSHA256, keyHash = selection.variant.keySHA256
    let sources = String(decoding: try JSONEncoder().encode(references.map(\.source)), as: UTF8.self)
    let metadata = ["format": H3PlatoConditioning.format, "prompt": job.prompt, "source_sha256": sources,
      "model_sha256": modelHash, "key_sha256": keyHash, "vision_lora": "true", "text_lora": "true",
      "vis_lora_scale": "1.0", "te_lora_scale": "1.0"]
    let staging = output.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).safetensors")
    defer { try? manager.removeItem(at: staging) }
    try save(arrays: ["hidden": hidden, "ids": MLXArray(tokens.plan.tokenIDs), "tags": MLXArray(tokens.plan.tags)],
      metadata: metadata, url: staging)
    try Task.checkCancellation()
    try manager.moveItem(at: staging, to: output)
    return Receipt(modelSHA256: modelHash, keySHA256: keyHash, references: references,
      textLoRAPairsApplied: pairs, rows: hidden.dim(0), mlxPeak: Memory.peakMemory)
  }
}
