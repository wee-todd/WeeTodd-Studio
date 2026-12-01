import Foundation
import InferenceContracts
import MLX
import TensorIO

/// Each trained text key and its vision counterpart use six donor taps and the same text factors.
/// A vision release's additional tensors are outside this text-only operation.
final class H3PlatoTextAdapter {
  private(set) var applied = Set<String>()
  let file: SafeTensorFile
  let scale: Float

  let tapDepths: [Int]
  let lastDepth: Int

  init(file: SafeTensorFile, donor: H3PlatoKeySelection.Donor) throws {
    let layers = H3PlatoQwenDonor.Geometry(donor).layerCount
    let expected: [Int] = switch donor {
    case .qwen08B, .qwen2B: [0, -2, -4, -8, -12, -18]
    case .qwen4B: [0, -2, -5, -10, -16, -24]
    }
    guard file.metadata["alignment"] == "forced_qwen_seg", file.metadata["has_te_lora"] == "true",
      let encoded = file.metadata["donor_layers"]?.data(using: .utf8),
      try JSONDecoder().decode([Int].self, from: encoded) == expected,
      let rank = Float(file.metadata["lora_rank"] ?? ""), rank == 32,
      let alpha = Float(file.metadata["lora_alpha"] ?? ""), alpha == 32 else {
      throw H3CheckpointError.invalid("Unexpected trained H3 text adapter contract.")
    }
    // HF hidden_states has one embedding plus one state per block. Its final state is normalized.
    tapDepths = expected.map { $0 >= 0 ? $0 : layers + 1 + $0 }
    lastDepth = layers - 1
    self.file = file
    scale = alpha / rank
  }

  func addingUpdate(to base: MLXArray, input: MLXArray, name: String) throws -> MLXArray {
    let stem = "te_lora." + name
    guard file.tensors[stem + ".lora_A"] != nil else { return base }
    let a = try H3PlatoKeyEncoder.tensor(file, stem + ".lora_A")
    let b = try H3PlatoKeyEncoder.tensor(file, stem + ".lora_B")
    applied.insert(name)
    return Self.addingUpdate(to: base, input: input, a: a, b: b, scale: scale)
  }

  static func addingUpdate(to base: MLXArray, input: MLXArray, a: MLXArray,
    b: MLXArray, scale: Float) -> MLXArray {
    let down = matmul(input, a.asType(input.dtype).T)
    let delta = matmul(down, b.asType(input.dtype).T) * scale
    return base + delta.asType(base.dtype)
  }
}
