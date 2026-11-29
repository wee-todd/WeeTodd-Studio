import Foundation
import MLX
import MLXNN
import TensorIO

/// The pinned MLX conversion has ordinary RMS scales (the source model's unit offset is already
/// folded in), channel-last convolution kernels, and affine 4-bit matrices with group size 64.
struct H3PlatoQwenDonor {
  let file: SafeTensorFile
  let adapter: H3PlatoTextAdapter?
  private let root = "language_model.model."

  private func weight(_ name: String) throws -> MLXArray {
    try H3PlatoKeyEncoder.tensor(file, root + name)
  }

  private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
    let base = try quantizedMatmul(x, weight(name + ".weight"), scales: weight(name + ".scales"),
      biases: weight(name + ".biases"), groupSize: 64, bits: 4)
    return try adapter?.addingUpdate(to: base, input: x, name: name) ?? base
  }

  private func embeddings(_ ids: [Int32]) throws -> MLXArray {
    // The quantized vocabulary is ~358 MB. Read just the packed rows used by this prompt.
    func gather(_ suffix: String, columns: Int, packed: Bool) throws -> MLXArray {
      let name = root + "embed_tokens." + suffix
      let stride = UInt64(columns * (packed ? 4 : 2))
      let rows = try ids.map { id in
        try Task.checkCancellation()
        let offset = UInt64(id) * stride
        return try file.withTensorBytes(named: name, range: offset..<(offset + stride)) { raw in
          packed ? MLXArray(raw, [1, columns], type: UInt32.self) :
            MLXArray(raw, [1, columns], type: UInt16.self).view(dtype: .bfloat16)
        }
      }
      return concatenated(rows, axis: 0)
    }
    return try dequantized(gather("weight", columns: 320, packed: true),
      scales: gather("scales", columns: 40, packed: false), biases: gather("biases", columns: 40, packed: false),
      groupSize: 64, bits: 4)
  }

  func encode(_ ids: [Int32], selectedRows: [Int]?, progress: (Int, Int) throws -> Void) throws -> MLXArray {
    var hidden = try embeddings(ids)
    eval(hidden)
    let lastDepth = adapter == nil ? 32 : H3PlatoTextAdapter.lastDepth
    let indices = selectedRows.map { MLXArray($0.map(Int32.init)) }
    var captured: [Int: MLXArray] = [:]
    func capture(_ depth: Int) {
      guard let indices, H3PlatoTextAdapter.tapDepths.contains(depth) else { return }
      let rows = hidden[indices]
      eval(rows)
      captured[depth] = rows
    }
    capture(0)
    try progress(0, lastDepth)
    for index in 0..<lastDepth {
      try Task.checkCancellation()
      let prefix = "layers.\(index)."
      let normed = try MLXFast.rmsNorm(hidden, weight: weight(prefix + "input_layernorm.weight"), eps: 1e-6)
      let attended = (index % 4 == 3)
        ? try attention(normed, prefix: prefix + "self_attn.")
        : try recurrentAttention(normed, prefix: prefix + "linear_attn.")
      let residual = hidden + attended
      let ff = try MLXFast.rmsNorm(residual, weight: weight(prefix + "post_attention_layernorm.weight"), eps: 1e-6)
      let gate = try linear(ff, prefix + "mlp.gate_proj")
      let up = try linear(ff, prefix + "mlp.up_proj")
      hidden = try residual + linear(silu(gate) * up, prefix + "mlp.down_proj")
      eval(hidden)
      capture(index + 1)
      try progress(index + 1, lastDepth)
    }
    if adapter != nil {
      let taps = try H3PlatoTextAdapter.tapDepths.map { depth in
        guard let rows = captured[depth] else { throw H3CheckpointError.invalid("Missing trained H3 text tap.") }
        return rows
      }
      let output = concatenated(taps, axis: -1)
      eval(output)
      return output
    }
    let output = try MLXFast.rmsNorm(hidden, weight: weight("norm.weight"), eps: 1e-6)
    eval(output)
    return output
  }

  private func attention(_ x: MLXArray, prefix: String) throws -> MLXArray {
    let count = x.dim(0)
    let qAndGate = try linear(x, prefix + "q_proj").reshaped(count, 16, 512)
    func rotary(_ features: MLXArray, name: String) throws -> MLXArray {
      let norm = try MLXFast.rmsNorm(features, weight: weight(prefix + name + "_norm.weight"), eps: 1e-6)
      let headsFirst = norm.transposed(1, 0, 2).expandedDimensions(axis: 0)
      return MLXFast.RoPE(headsFirst, dimensions: 64, traditional: false,
        base: 10_000_000, scale: 1, offset: 0)
    }
    let q = try rotary(qAndGate[.ellipsis, ..<256], name: "q")
    let k = try rotary(linear(x, prefix + "k_proj").reshaped(count, 4, 256), name: "k")
    let v = try linear(x, prefix + "v_proj").reshaped(count, 4, 256).transposed(1, 0, 2).expandedDimensions(axis: 0)
    let attention = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / 16, mask: .causal)
    let gate = sigmoid(qAndGate[.ellipsis, 256...]).reshaped(count, 4096)
    return try linear(attention.transposed(0, 2, 1, 3).reshaped(count, 4096) * gate, prefix + "o_proj")
  }

  private func recurrentAttention(_ x: MLXArray, prefix: String) throws -> MLXArray {
    let count = x.dim(0)
    let qkv = try linear(x, prefix + "in_proj_qkv")
    let padded = concatenated([MLXArray.zeros([3, 8192], dtype: x.dtype), qkv], axis: 0)
    let conv = try silu(conv1d(padded.expandedDimensions(axis: 0), weight(prefix + "conv1d.weight"),
      groups: 8192)).reshaped(count, 8192)
    func normalized(_ part: Range<Int>, scale: Float) -> MLXArray {
      let heads = conv[.ellipsis, part].reshaped(count, 16, 128)
      return MLXFast.rmsNorm(heads, weight: .mlxNone, eps: 1e-6) * MLXArray(scale).asType(x.dtype)
    }
    let q = normalized(0..<2048, scale: 1 / 128)
    let k = normalized(2048..<4096, scale: 1 / sqrt(128))
    let v = conv[.ellipsis, 4096...].reshaped(count, 32, 128)
    let step = try softplus(linear(x, prefix + "in_proj_a") + weight(prefix + "dt_bias"))
    let decay = try exp(-exp(weight(prefix + "A_log")) * step)
    let beta = try sigmoid(linear(x, prefix + "in_proj_b"))
    let out = Self.recurrence(q: q, k: k, v: v, decay: decay, beta: beta)
    let norm = try MLXFast.rmsNorm(out, weight: weight(prefix + "norm.weight"), eps: 1e-6)
    let gate = try linear(x, prefix + "in_proj_z").reshaped(count, 32, 128)
    let gated = (norm.asType(.float32) * silu(gate.asType(.float32))).asType(x.dtype)
    return try linear(gated.reshaped(count, 4096), prefix + "out_proj")
  }

  // Each SIMD group maintains one value channel of a 128-wide recurrent memory.
  // Four coefficients per lane allow pairwise read/update/query reductions in float32.
  private static let delta = MLXFast.metalKernel(name: "weetodd_qwen35_donor_delta_v1",
    inputNames: ["q", "k", "v", "decay", "beta"], outputNames: ["out"], source: """
      const uint lane = thread_position_in_grid.x % 32;
      const uint channel = thread_position_in_grid.x / 32;
      const uint head = channel / 128;
      const uint value_heads = v_shape[1], key_heads = q_shape[1];
      const uint key_head = head / (value_heads / key_heads);
      float4 state = 0;
      for (int t = 0; t < q_shape[0]; ++t) {
        uint base = (t * key_heads + key_head) * 128 + lane;
        float4 key(k[base], k[base+32], k[base+64], k[base+96]);
        float4 query(q[base], q[base+32], q[base+64], q[base+96]);
        uint gate = t * value_heads + head;
        uint value = t * value_heads * 128 + channel;
        state *= float(decay[gate]);
        float error = float(v[value]) - simd_sum(dot(state, key));
        state += key * (error * float(beta[gate]));
        float feature = simd_sum(dot(state, query));
        if (lane == 0) out[value] = static_cast<T>(feature);
      }
      """)

  static func recurrence(q: MLXArray, k: MLXArray, v: MLXArray, decay: MLXArray, beta: MLXArray) -> MLXArray {
    delta([q, k, v, decay, beta], template: [("T", v.dtype)],
      grid: (32 * v.dim(1) * 128, 1, 1), threadGroup: (256, 1, 1),
      outputShapes: [v.shape], outputDTypes: [v.dtype])[0]
  }
}
