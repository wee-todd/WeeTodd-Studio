import Foundation
import InferenceContracts
import MLX
import TensorIO

/// Image-prompt conditioning from the trained 4B Plato key at its calibrated unit strength.
/// Features must already contain the image tower's bundled vision-LoRA updates.
enum H3PlatoVisionLanguage4B {
  static func encode(donor: URL, key: URL, sink: URL?, ids: [Int32],
    positions: [[Int32]], imageFeatures: MLXArray?, selectedRows: [Int], tags: [Int32],
    progress: (Int, Int) throws -> Void = { _, _ in }) throws -> (hidden: MLXArray, pairs: Int) {
    try Task.checkCancellation()
    guard Device.defaultDevice().deviceType == .gpu else {
      throw H3CheckpointError.invalid("The Qwen3.5 language donor requires Metal.")
    }
    guard !ids.isEmpty, ids.allSatisfy({ (0..<248_320).contains($0) }),
      positions.count == 3, positions.allSatisfy({ $0.count == ids.count && $0.allSatisfy { $0 >= 0 } }),
      !selectedRows.isEmpty, selectedRows.count == tags.count,
      selectedRows.allSatisfy({ ids.indices.contains($0) }),
      zip(selectedRows, selectedRows.dropFirst()).allSatisfy({ $0 < $1 }),
      (imageFeatures?.shape ?? [0, 2560]) == [ids.filter { $0 == 248056 }.count, 2560] else {
      throw H3CheckpointError.invalid("Invalid 4B donor positions, image feature geometry, or retained rows.")
    }
    for (row, tag) in zip(selectedRows, tags) {
      let token = ids[row]
      let isVisual = token == 248053 || token == 248054 || token == 248056
      guard tag == (isVisual ? 0 : 1) else {
        throw H3CheckpointError.invalid("H3 modality tag disagrees with the selected donor token.")
      }
    }
    let checkpointURL = donor.appendingPathComponent("model.safetensors")
    let model = try SafeTensorFile(url: checkpointURL)
    let mapping = try SafeTensorFile(url: key)
    guard model.fileByteCount == H3PlatoKeySelection.Donor.qwen4B.weightsBytes,
      mapping.fileByteCount == UInt64(H3PlatoKeySelection.Variant.textVisionLoRA.fileBytes),
      mapping.metadata["has_vision_proj"] == "true",
      mapping.metadata["has_vis_lora"] == "true", mapping.metadata["vision_arch"] == "qwen",
      mapping.tensors["vision_R"]?.shape == [15360, 5120],
      mapping.tensors["R"]?.shape == [15360, 5120] else {
      throw H3CheckpointError.invalid("Expected the installed 4B Qwen3.5 donor and trained 4B vision key.")
    }
    let adapter = try H3PlatoTextAdapter(file: mapping, donor: .qwen4B)
    let language = H3PlatoQwenDonor(geometry: .init(.qwen4B), file: model, adapter: adapter)
    let originalCacheLimit = Memory.cacheLimit
    Memory.cacheLimit = 128 * 1024 * 1024
    defer {
      Stream.gpu.synchronize()
      Memory.clearCache()
      Memory.cacheLimit = originalCacheLimit
    }
    let taps = try imageFeatures.map { try language.encodeImages(ids, imageFeatures: $0, positions: positions,
        selectedRows: selectedRows, progress: progress) } ?? language.encode(ids, selectedRows: selectedRows, progress: progress)
    let text = tags.indices.filter { tags[$0] == 1 }
    let visual = tags.indices.filter { tags[$0] == 0 }
    // Stage the two large projection weights independently, then restore serialized token order.
    var groups: [MLXArray] = []
    var inverse = [Int32](repeating: 0, count: tags.count)
    var offset = 0
    for (prefix, rows) in [("", text), ("vision_", visual)] where !rows.isEmpty {
      try Task.checkCancellation()
      let projected = try project(taps, rows: rows, file: mapping, prefix: prefix)
      groups.append(projected)
      for (index, row) in rows.enumerated() { inverse[row] = Int32(offset + index) }
      offset += rows.count
    }
    var output = concatenated(groups, axis: 0)[MLXArray(inverse)]
    if let sink, tags.count >= 2 {
      let file = try SafeTensorFile(url: sink)
      let vector = try H3PlatoKeyEncoder.tensor(file, "token0_sink")
      let first = output[0].asType(.float32)
      let repaired = MLX.where(sqrt(mean(first * first)) .< 50, vector, first)
      output = concatenated([repaired.asType(.bfloat16).expandedDimensions(axis: 0), output[1...]], axis: 0)
      try file.checkUnchanged(at: sink)
    }
    eval(output)
    try model.checkUnchanged(at: checkpointURL)
    try mapping.checkUnchanged(at: key)
    try Task.checkCancellation()
    return (output, adapter.applied.count)
  }

  static func project(_ taps: MLXArray, rows: [Int], file: SafeTensorFile,
    prefix: String) throws -> MLXArray {
    let matrix = try H3PlatoKeyEncoder.tensor(file, prefix + "R").asType(.float32)
    let sourceMean = try H3PlatoKeyEncoder.tensor(file, prefix + "donor_mean").asType(.float32)
    let targetMean = try H3PlatoKeyEncoder.tensor(file, prefix + "target_mean").asType(.float32)
    let scale = prefix.isEmpty ? try H3PlatoKeyEncoder.tensor(file, "scale") : MLXArray(Float(1))
    eval(matrix, sourceMean, targetMean, scale)
    var pieces: [MLXArray] = []
    for start in stride(from: 0, to: rows.count, by: 128) {
      try Task.checkCancellation()
      let indices = MLXArray(rows[start..<min(start + 128, rows.count)].map(Int32.init))
      let input = taps[indices].asType(.float32) - sourceMean
      let output = (matmul(input, matrix) * scale + targetMean).asType(.bfloat16)
      eval(output)
      pieces.append(output)
    }
    let result = concatenated(pieces, axis: 0)
    eval(result)
    return result
  }
}
