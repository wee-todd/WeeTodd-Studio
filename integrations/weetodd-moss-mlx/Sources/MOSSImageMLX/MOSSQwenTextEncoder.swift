import Foundation
import MLX
import MLXNN
import MLXLMCommon

enum MOSSQwenFormat {
  case native9B, mlx2B
  var layers: Int { self == .mlx2B ? 24 : 32 }
  var heads: Int { self == .mlx2B ? 8 : 16 }
  var valueHeads: Int { self == .mlx2B ? 16 : 32 }
  var valueWidth: Int { valueHeads * 128 }
  var convolutionWidth: Int { 4096 + valueWidth }
  func norm(_ x: MLXArray, weight: MLXArray) -> MLXArray {
    // The MLX conversion has already folded the Qwen RMS scale's unit offset.
    self == .mlx2B ? MLXFast.rmsNorm(x, weight: weight, eps: 1e-6) : MOSSQwenMath.norm(x, weight: weight)
  }
}

protocol MOSSQwenWeightAccess: MOSSWeightAccess {
  var format: MOSSQwenFormat { get }
  func embeddings(_ tokens: [Int]) throws -> MLXArray
}
extension MOSSWeightSource: MOSSQwenWeightAccess {
  var format: MOSSQwenFormat { .native9B }
  func embeddings(_ tokens: [Int]) throws -> MLXArray {
    try tensor("language_model.embed_tokens.weight")[MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)]
  }
}


final class MOSSQwenTextEncoder {
  let weights: any MOSSQwenWeightAccess
  private var format: MOSSQwenFormat { weights.format }
  init(weights: any MOSSQwenWeightAccess) { self.weights = weights }
  func encode(tokens: [Int], progress: ((Int, Int) -> Void)? = nil) throws -> MLXArray {
    guard !tokens.isEmpty, tokens.count <= 4096 else { throw MOSSError("Invalid conditioner token count.") }
    var x = try weights.embeddings(tokens)
    for layer in 0..<format.layers {
      try Task.checkCancellation()
      let prefix = "language_model.layers.\(layer)."
      let y = format.norm(x, weight: try weights.tensor(prefix + "input_layernorm.weight"))
      let mixed = layer % 4 == 3 ? try attention(y, prefix: prefix + "self_attn.") : try delta(y, prefix: prefix + "linear_attn.")
      x = x + mixed
      let normed = format.norm(x, weight: try weights.tensor(prefix + "post_attention_layernorm.weight"))
      let gate = try weights.linear(normed, prefix + "mlp.gate_proj")
      let up = try weights.linear(normed, prefix + "mlp.up_proj")
      let activation = silu(gate) * up
      let activated = weights.profiler?.evaluate("qwen/FFN activation", activation) ?? activation
      x = x + (try weights.linear(activated, prefix + "mlp.down_proj"))
      eval(x); progress?(layer + 1, format.layers)
    }
    let output = format.norm(x, weight: try weights.tensor("language_model.norm.weight"))
    eval(output); return output
  }
  private func attention(_ x: MLXArray, prefix p: String) throws -> MLXArray {
    let n = x.dim(1)
    let qAndGate = try weights.linear(x, p + "q_proj").reshaped(1, n, format.heads, 512)
    let gate = qAndGate[.ellipsis, 256...].reshaped(1, n, format.heads * 256)
    var q = format.norm(qAndGate[.ellipsis, 0..<256], weight: try weights.tensor(p + "q_norm.weight")).transposed(0, 2, 1, 3)
    var k = format.norm(try weights.linear(x, p + "k_proj").reshaped(1, n, format.heads / 4, 256), weight: try weights.tensor(p + "k_norm.weight")).transposed(0, 2, 1, 3)
    q = MLXFast.RoPE(q, dimensions: 64, traditional: false, base: 10_000_000, scale: 1, offset: 0)
    k = MLXFast.RoPE(k, dimensions: 64, traditional: false, base: 10_000_000, scale: 1, offset: 0)
    let v = try weights.linear(x, p + "v_proj").reshaped(1, n, format.heads / 4, 256).transposed(0, 2, 1, 3)
    let mask: MLXFast.ScaledDotProductAttentionMaskMode
    if format == .mlx2B {
      mask = .causal
    } else {
      let row = MLXArray(0..<n)
      mask = .array(row.expandedDimensions(axis: 0) .<= row.expandedDimensions(axis: 1))
    }
    let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / 16,
      mask: mask).transposed(0, 2, 1, 3).reshaped(1, n, format.heads * 256)
    let attention = weights.profiler?.evaluate("qwen/full attention + RoPE", attended) ?? attended
    return try weights.linear(attention * sigmoid(gate), p + "o_proj")
  }
  private func delta(_ x: MLXArray, prefix p: String) throws -> MLXArray {
    let n = x.dim(1)
    let qkv = try weights.linear(x, p + "in_proj_qkv")
    let padded = concatenated([MLXArray.zeros([1, 3, format.convolutionWidth], dtype: qkv.dtype), qkv], axis: 1)
    let stored = try weights.tensor(p + "conv1d.weight")
    let kernel = format == .mlx2B ? stored : stored.transposed(0, 2, 1)
    let mixed = silu(conv1d(padded, kernel, groups: format.convolutionWidth))
    let q = mixed[.ellipsis, 0..<2048].reshaped(1, n, 16, 128)
    let k = mixed[.ellipsis, 2048..<4096].reshaped(1, n, 16, 128)
    let v = mixed[.ellipsis, 4096...].reshaped(1, n, format.valueHeads, 128)
    let a = try weights.linear(x, p + "in_proj_a"), b = try weights.linear(x, p + "in_proj_b")
    let aLog = try weights.tensor(p + "A_log"), dtBias = try weights.tensor(p + "dt_bias")
    var out: MLXArray
    if format == .mlx2B {
      let invRoot = 1 / sqrt(Float(128))
      let qUnit = MLXFast.rmsNorm(q, weight: .mlxNone, eps: 1e-6) * MLXArray(invRoot * invRoot).asType(q.dtype)
      let kUnit = MLXFast.rmsNorm(k, weight: .mlxNone, eps: 1e-6) * MLXArray(invRoot).asType(k.dtype)
      out = gatedDeltaUpdate(q: qUnit, k: kUnit, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias).0
    } else {
      out = MOSSQwenMath.delta(q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias)
    }
    if let profiler = weights.profiler { out = profiler.evaluate("qwen/GDN + causal conv", out) }
    let gate = try weights.linear(x, p + "in_proj_z").reshaped(1, n, format.valueHeads, 128)
    let weight = try weights.tensor(p + "norm.weight")
    let normalized: MLXArray
    if format == .mlx2B {
      let norm = MLXFast.rmsNorm(out, weight: weight, eps: 1e-6)
      normalized = (norm.asType(.float32) * silu(gate.asType(.float32))).asType(x.dtype)
    } else {
      normalized = MOSSQwenMath.gatedNorm(out.asType(x.dtype), weight: weight, gate: gate)
    }
    return try weights.linear(normalized.reshaped(1, n, format.valueWidth), p + "out_proj")
  }
}
