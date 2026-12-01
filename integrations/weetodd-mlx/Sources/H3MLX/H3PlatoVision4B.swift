import Foundation
import MLX
import MLXNN
import TensorIO

/// Qwen3.5-4B's dense vision tower, streamed from the mixed 4-bit language/BF16 vision checkpoint.
/// Each call handles one still. The published key's visual LoRA hooks are evaluated during
/// projection, including both merger projections before the output enters the language model.
public enum H3PlatoVision4B {
  public struct Output {
    public let hidden: MLXArray
    public let appliedPairs: Int
    public let mergedGrid: [Int]
  }

  public static func encode(reference: H3StillReference, donor: SafeTensorFile,
    key: SafeTensorFile, useLoRA: Bool) throws -> MLXArray {
    try encodeWithAudit(reference: reference, donor: donor, key: key, useLoRA: useLoRA).hidden
  }

  public static func encodeWithAudit(reference: H3StillReference, donor: SafeTensorFile,
    key: SafeTensorFile, useLoRA: Bool) throws -> Output {
    try Task.checkCancellation()
    let packed = try H3QwenImageProcessor.packRGB8(image: reference.rgb8,
      width: reference.width, height: reference.height)
    let grid = packed.grid
    let weights = try Weights(donor: donor, key: key, enabled: useLoRA)
    let previousCacheLimit = Memory.cacheLimit
    Memory.cacheLimit = min(previousCacheLimit, 64 * 1024 * 1024)
    defer {
      Stream.gpu.synchronize()
      Memory.clearCache()
      Memory.cacheLimit = previousCacheLimit
    }

    let position = try positions(rows: grid.height, columns: grid.width, weights: weights)
    // The stored MLX convolution kernel is [out,time,y,x,channel], while the shared
    // H3 image processor packs each input row in [channel,time,y,x] order.
    let kernel = try weights.base("patch_embed.proj.weight", [1024, 2, 16, 16, 3])
      .transposed(0, 4, 1, 2, 3).reshaped([1024, 1536])
    let bias = try weights.base("patch_embed.proj.bias", [1024])
    var hidden = addMM(bias, packed.pixels.asType(.bfloat16), kernel.T) + position.absolute
    eval(hidden)
    for layer in 0..<24 {
      try Task.checkCancellation()
      hidden = try block(hidden, layer: layer, position: position, weights: weights)
      eval(hidden)
    }
    let mergedInput = try weights.norm(hidden, name: "merger.norm").reshaped([-1, 4096])
    let expanded = try weights.linear(mergedInput, name: "merger.linear_fc1", outputSize: 4096)
    let merged = try weights.linear(gelu(expanded), name: "merger.linear_fc2", outputSize: 2560)
    eval(merged)
    try weights.verify()
    let mergedGrid = [1, grid.height / 2, grid.width / 2]
    guard merged.shape == [mergedGrid[1] * mergedGrid[2], 2560] else {
      throw H3CheckpointError.invalid("Unexpected Qwen3.5-4B vision merger output.")
    }
    return Output(hidden: merged, appliedPairs: weights.applied.count, mergedGrid: mergedGrid)
  }

  private final class Weights {
    let donor: SafeTensorFile
    let key: SafeTensorFile
    let rank: Int
    let scale: Float
    let expected: Set<String>
    var applied = Set<String>()

    init(donor: SafeTensorFile, key: SafeTensorFile, enabled: Bool) throws {
      self.donor = donor
      self.key = key
      guard key.metadata["has_vis_lora"] == "true",
        let rank = Int(key.metadata["vis_lora_rank"] ?? ""), rank == 16,
        let alpha = Float(key.metadata["vis_lora_alpha"] ?? ""), alpha.isFinite, alpha > 0 else {
        throw H3CheckpointError.invalid("Missing Qwen3.5-4B rank-16 vision LoRA metadata.")
      }
      self.rank = rank
      self.scale = alpha / Float(rank)
      var names = Set(["merger.linear_fc1", "merger.linear_fc2"])
      for i in 0..<24 {
        for projection in ["attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"] {
          names.insert("blocks.\(i)." + projection)
        }
      }
      let published = Set(key.tensors.keys.filter { $0.hasPrefix("vis_lora.") })
      let required = Set(names.flatMap { ["vis_lora.visual.\($0).lora_A", "vis_lora.visual.\($0).lora_B"] })
      guard published == required else {
        throw H3CheckpointError.invalid("Expected 98 complete Qwen3.5-4B vision LoRA pairs.")
      }
      expected = enabled ? names : []
    }

    func verify() throws {
      guard applied == expected else {
        throw H3CheckpointError.invalid("The Qwen3.5-4B vision pass omitted a LoRA projection.")
      }
      try donor.checkUnchanged()
      try key.checkUnchanged()
    }

    func read(_ file: SafeTensorFile, _ name: String, _ shape: [Int], dtype: String) throws -> MLXArray {
      guard let descriptor = file.tensors[name], descriptor.dtype == dtype,
        descriptor.shape == shape.map(UInt64.init) else {
        throw H3CheckpointError.invalid("Incompatible Qwen3.5-4B vision tensor \(name).")
      }
      return try file.withTensorBytes(named: name) { bytes in
        MLXArray(bytes, shape, type: UInt16.self).view(dtype: dtype == "F16" ? .float16 : .bfloat16)
      }
    }

    func base(_ name: String, _ shape: [Int]) throws -> MLXArray {
      try read(donor, "vision_tower." + name, shape, dtype: "BF16")
    }

    func norm(_ x: MLXArray, name: String) throws -> MLXArray {
      let shape = [x.dim(-1)]
      return try MLXFast.layerNorm(x, weight: base(name + ".weight", shape),
        bias: base(name + ".bias", shape), eps: 1e-6)
    }

    func linear(_ input: MLXArray, name: String, outputSize: Int) throws -> MLXArray {
      let inputSize = input.dim(-1)
      let weight = try base(name + ".weight", [outputSize, inputSize])
      let bias = try base(name + ".bias", [outputSize])
      let result = addMM(bias, input, weight.T)
      guard expected.contains(name) else { return result }
      guard applied.insert(name).inserted else {
        throw H3CheckpointError.invalid("Repeated Qwen3.5-4B vision LoRA projection \(name).")
      }
      let prefix = "vis_lora.visual." + name
      let down = try read(key, prefix + ".lora_A", [rank, inputSize], dtype: "F16").asType(input.dtype)
      let up = try read(key, prefix + ".lora_B", [outputSize, rank], dtype: "F16").asType(input.dtype)
      return result + matmul(matmul(input, down.T), up.T) * scale
    }
  }

  private struct Position {
    let absolute: MLXArray
    let cosine: MLXArray
    let sine: MLXArray
  }

  /// Position of each individual patch in the already merge-ordered input. Bilinearly
  /// interpolate the learned square table with aligned corners and build 2-D RoPE.
  private static func positions(rows: Int, columns: Int, weights: Weights) throws -> Position {
    let count = rows * columns
    var indices = [[Int32]](repeating: [], count: 4)
    var factors = [[Float]](repeating: [], count: 4)
    var angles = [Float]()
    angles.reserveCapacity(count * 32)
    let inverse = (0..<16).map { powf(10_000, -Float($0) / 16) }
    for i in 0..<count {
      let block = i / 4
      let row = (block / (columns / 2)) * 2 + (i % 4) / 2
      let column = (block % (columns / 2)) * 2 + i % 2
      let y = Float(row) * 47 / Float(rows - 1)
      let x = Float(column) * 47 / Float(columns - 1)
      let top = Int(y), left = Int(x)
      let bottom = min(top + 1, 47), right = min(left + 1, 47)
      let dx = x - Float(left), dy = y - Float(top)
      let corners = [top * 48 + left, top * 48 + right, bottom * 48 + left, bottom * 48 + right]
      let coefficients = [(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx]
      for c in 0..<4 {
        indices[c].append(Int32(corners[c]))
        factors[c].append(coefficients[c])
      }
      for coord in [row, column] {
        angles.append(contentsOf: inverse.map { Float(coord) * $0 })
      }
    }
    let table = try weights.base("pos_embed.weight", [2304, 1024])
    let corners = (0..<4).map { i in
      table.take(MLXArray(indices[i]), axis: 0) * MLXArray(factors[i], [count, 1]).asType(.bfloat16)
    }
    let half = MLXArray(angles, [count, 1, 32])
    let phase = concatenated([half, half], axis: -1)
    let position = Position(absolute: corners[0] + corners[1] + corners[2] + corners[3],
      cosine: MLX.cos(phase), sine: MLX.sin(phase))
    eval(position.absolute, position.cosine, position.sine)
    return position
  }

  private static func rotate(_ heads: MLXArray, position: Position) -> MLXArray {
    let float = heads.asType(.float32)
    let turned = concatenated([-float[.ellipsis, 32..<64], float[.ellipsis, 0..<32]], axis: -1)
    return (float * position.cosine + turned * position.sine).asType(heads.dtype)
  }

  private static func block(_ x: MLXArray, layer: Int, position: Position, weights: Weights) throws -> MLXArray {
    let name = "blocks.\(layer)."
    let count = x.dim(0)
    let input = try weights.norm(x, name: name + "norm1")
    let qkv = try weights.linear(input, name: name + "attn.qkv", outputSize: 3072)
      .reshaped([count, 3, 16, 64]).transposed(1, 0, 2, 3)
    func heads(_ x: MLXArray) -> MLXArray {
      x.transposed(1, 0, 2).expandedDimensions(axis: 0)
    }
    let attended = MLXFast.scaledDotProductAttention(
      queries: heads(rotate(qkv[0], position: position)), keys: heads(rotate(qkv[1], position: position)),
      values: heads(qkv[2]), scale: 0.125, mask: nil
    ).transposed(0, 2, 1, 3).reshaped([count, 1024])
    let attention = try weights.linear(attended, name: name + "attn.proj", outputSize: 1024)
    let residual = x + attention
    let feedInput = try weights.norm(residual, name: name + "norm2")
    let feed = try weights.linear(feedInput, name: name + "mlp.linear_fc1", outputSize: 4096)
    return try residual + weights.linear(geluApproximate(feed), name: name + "mlp.linear_fc2", outputSize: 1024)
  }
}
