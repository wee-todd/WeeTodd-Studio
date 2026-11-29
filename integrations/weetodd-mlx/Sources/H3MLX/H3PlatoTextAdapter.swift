import MLX
import TensorIO

/// The two pinned trained releases have the same 128 text LoRA pairs and six text taps.
/// A vision release's additional tensors are outside this text-only operation.
struct H3PlatoTextAdapter {
  let file: SafeTensorFile
  let scale: Float

  // HF hidden_states is a 33-element sequence: embedding, 31 residuals, normalized output.
  // Published order [0,-2,-5,-10,-16,-24] fixes the input columns of R.
  static let tapDepths = [0, 31, 28, 23, 17, 9]
  static let lastDepth = 31

  init(file: SafeTensorFile) throws {
    guard file.metadata["alignment"] == "forced_qwen_seg", file.metadata["has_te_lora"] == "true",
      file.metadata["donor_layers"] == "[0, -2, -5, -10, -16, -24]",
      let rank = Float(file.metadata["lora_rank"] ?? ""), rank == 32,
      let alpha = Float(file.metadata["lora_alpha"] ?? ""), alpha == 32 else {
      throw H3CheckpointError.invalid("Unexpected trained H3 text adapter contract.")
    }
    self.file = file
    scale = alpha / rank
  }

  func addingUpdate(to base: MLXArray, input: MLXArray, name: String) throws -> MLXArray {
    let stem = "te_lora." + name
    guard file.tensors[stem + ".lora_A"] != nil else { return base }
    let a = try H3PlatoKeyEncoder.tensor(file, stem + ".lora_A")
    let b = try H3PlatoKeyEncoder.tensor(file, stem + ".lora_B")
    return Self.addingUpdate(to: base, input: input, a: a, b: b, scale: scale)
  }

  static func addingUpdate(to base: MLXArray, input: MLXArray, a: MLXArray,
    b: MLXArray, scale: Float) -> MLXArray {
    let down = matmul(input, a.asType(input.dtype).T)
    let delta = matmul(down, b.asType(input.dtype).T) * scale
    return base + delta.asType(base.dtype)
  }
}
