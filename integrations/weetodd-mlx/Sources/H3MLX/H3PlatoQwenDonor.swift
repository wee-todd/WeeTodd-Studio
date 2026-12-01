import Foundation
import InferenceContracts
import MLX
import MLXNN
import TensorIO

/// The pinned MLX conversion has ordinary RMS scales (the source model's unit offset is already
/// folded in), channel-last convolution kernels, and affine 4-bit matrices with group size 64.
struct H3PlatoQwenDonor {
  struct Geometry {
    let width, layerCount, attentionHeads, kvHeads, valueHeads: Int

    init(_ donor: H3PlatoKeySelection.Donor) {
      switch donor {
      case .qwen08B:
        (width, layerCount, attentionHeads, kvHeads, valueHeads) = (1024, 24, 8, 2, 16)
      case .qwen2B:
        (width, layerCount, attentionHeads, kvHeads, valueHeads) = (2048, 24, 8, 2, 16)
      case .qwen4B:
        (width, layerCount, attentionHeads, kvHeads, valueHeads) = (2560, 32, 16, 4, 32)
      }
    }
    var attentionWidth: Int { attentionHeads * 256 }
    var valueWidth: Int { valueHeads * 128 }
    var convolutionWidth: Int { 2 * 2048 + valueWidth }
  }

  let geometry: Geometry
  let file: SafeTensorFile
  let adapter: H3PlatoTextAdapter?
  private let root = "language_model.model."

  private func weight(_ name: String) throws -> MLXArray {
    try H3PlatoKeyEncoder.tensor(file, root + name)
  }

  private func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
    let base = try quantizedMM(x, weight(name + ".weight"), scales: weight(name + ".scales"),
      biases: weight(name + ".biases"), groupSize: 64, bits: 4)
    return try adapter?.addingUpdate(to: base, input: x, name: name) ?? base
  }

  private func embeddings(_ ids: [Int32]) throws -> MLXArray {
    // Read just the packed embedding rows used by this prompt.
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
    return try dequantized(gather("weight", columns: geometry.width / 8, packed: true),
      scales: gather("scales", columns: geometry.width / 64, packed: false), biases: gather("biases", columns: geometry.width / 64, packed: false),
      groupSize: 64, bits: 4)
  }

  func encode(_ ids: [Int32], selectedRows: [Int]?, progress: (Int, Int) throws -> Void) throws -> MLXArray {
    try forward(hidden: embeddings(ids), rotary: nil, selectedRows: selectedRows, progress: progress)
  }

  /// Image pads receive merged ViT features before tap zero and before every causal layer.
  func encodeImages(_ ids: [Int32], imageFeatures: MLXArray, positions: [[Int32]],
    selectedRows: [Int], progress: (Int, Int) throws -> Void) throws -> MLXArray {
    let input = try imageEmbeddings(ids, imageFeatures: imageFeatures)
    let rotary = try ImageRotary(positions: positions, count: ids.count, dtype: input.dtype)
    return try forward(hidden: input, rotary: rotary, selectedRows: selectedRows, progress: progress)
  }

  func imageEmbeddings(_ ids: [Int32], imageFeatures: MLXArray) throws -> MLXArray {
    // Gather only the distinct lexical embeddings. The merged image rows occupy
    // one contiguous bank after them. The lookup restores the exact serialized prompt order.
    let pad: Int32 = 248056
    let unique = Set(ids.filter { $0 != pad }).sorted()
    guard !unique.isEmpty, imageFeatures.ndim == 2,
      imageFeatures.shape == [ids.filter { $0 == pad }.count, geometry.width] else {
      throw H3CheckpointError.invalid("The Qwen3.5 image-pad sequence and merged ViT features disagree.")
    }
    let lexical = try embeddings(unique)
    let target = Dictionary(uniqueKeysWithValues: unique.enumerated().map { ($0.element, Int32($0.offset)) })
    var next = Int32(unique.count)
    let lookup = ids.map { id in
      if let row = target[id] { return row }
      defer { next += 1 }
      return next
    }
    let bank = concatenated([lexical, imageFeatures.asType(lexical.dtype)], axis: 0)
    return bank[MLXArray(lookup)]
  }

  /// 64 of the 256 channels carry paired rotations. The 32 frequencies use the interleaved
  /// T/H/W layout of this pinned Qwen3.5 checkpoint (11 temporal, 11 height, 10 width).
  struct ImageRotary {
    let cosines: MLXArray
    let sines: MLXArray

    init(positions: [[Int32]], count: Int, dtype: DType) throws {
      guard positions.count == 3, positions.allSatisfy({ $0.count == count }) else {
        throw H3CheckpointError.invalid("Qwen3.5 mRoPE requires three axes over the full donor sequence.")
      }
      let inverse = (0..<32).map { pow(Float(10_000_000), -Float($0) / 32) }
      var values: [Float] = []
      values.reserveCapacity(count * 32)
      for row in 0..<count {
        for frequency in 0..<32 {
          values.append(Float(positions[frequency % 3][row]) * inverse[frequency])
        }
      }
      let phases = MLXArray(values, [1, 1, count, 32])
      cosines = cos(phases).asType(dtype)
      sines = sin(phases).asType(dtype)
      eval(cosines, sines)
    }

    func apply(_ heads: MLXArray) -> MLXArray {
      let low = heads[.ellipsis, ..<32]
      let high = heads[.ellipsis, 32..<64]
      return concatenated([low * cosines - high * sines, high * cosines + low * sines,
        heads[.ellipsis, 64...]], axis: -1)
    }
  }

  private func forward(hidden input: MLXArray, rotary: ImageRotary?, selectedRows: [Int]?,
    progress: (Int, Int) throws -> Void) throws -> MLXArray {
    var hidden = input
    eval(hidden)
    let lastDepth = adapter?.lastDepth ?? geometry.layerCount
    let indices = selectedRows.map { MLXArray($0.map(Int32.init)) }
    var captured: [Int: MLXArray] = [:]
    func capture(_ depth: Int) {
      guard let indices, let adapter, adapter.tapDepths.contains(depth) else { return }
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
        ? try attention(normed, prefix: prefix + "self_attn.", imageRotary: rotary)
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
    if let adapter {
      let taps = try adapter.tapDepths.map { depth in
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

  private func attention(_ x: MLXArray, prefix: String, imageRotary: ImageRotary?) throws -> MLXArray {
    let count = x.dim(0)
    let qAndGate = try linear(x, prefix + "q_proj").reshaped(count, geometry.attentionHeads, 512)
    func rotary(_ features: MLXArray, name: String) throws -> MLXArray {
      let norm = try MLXFast.rmsNorm(features, weight: weight(prefix + name + "_norm.weight"), eps: 1e-6)
      let headsFirst = norm.transposed(1, 0, 2).expandedDimensions(axis: 0)
      if let imageRotary { return imageRotary.apply(headsFirst) }
      return MLXFast.RoPE(headsFirst, dimensions: 64, traditional: false,
        base: 10_000_000, scale: 1, offset: 0)
    }
    let q = try rotary(qAndGate[.ellipsis, ..<256], name: "q")
    let k = try rotary(linear(x, prefix + "k_proj").reshaped(count, geometry.kvHeads, 256), name: "k")
    let v = try linear(x, prefix + "v_proj").reshaped(count, geometry.kvHeads, 256).transposed(1, 0, 2).expandedDimensions(axis: 0)
    let attention = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / 16, mask: .causal)
    let gate = sigmoid(qAndGate[.ellipsis, 256...]).reshaped(count, geometry.attentionWidth)
    return try linear(attention.transposed(0, 2, 1, 3).reshaped(count, geometry.attentionWidth) * gate, prefix + "o_proj")
  }

  private func recurrentAttention(_ x: MLXArray, prefix: String) throws -> MLXArray {
    let count = x.dim(0)
    let qkv = try linear(x, prefix + "in_proj_qkv")
    let padded = concatenated([MLXArray.zeros([3, geometry.convolutionWidth], dtype: x.dtype), qkv], axis: 0)
    let conv = try silu(conv1d(padded.expandedDimensions(axis: 0), weight(prefix + "conv1d.weight"),
      groups: geometry.convolutionWidth)).reshaped(count, geometry.convolutionWidth)
    func normalized(_ part: Range<Int>, scale: Float) -> MLXArray {
      let heads = conv[.ellipsis, part].reshaped(count, 16, 128)
      return MLXFast.rmsNorm(heads, weight: .mlxNone, eps: 1e-6) * MLXArray(scale).asType(x.dtype)
    }
    let q = normalized(0..<2048, scale: 1 / 128)
    let k = normalized(2048..<4096, scale: 1 / sqrt(128))
    let v = conv[.ellipsis, 4096...].reshaped(count, geometry.valueHeads, 128)
    let step = try softplus(linear(x, prefix + "in_proj_a") + weight(prefix + "dt_bias"))
    let decay = try exp(-exp(weight(prefix + "A_log")) * step)
    let beta = try sigmoid(linear(x, prefix + "in_proj_b"))
    let out = Self.recurrence(q: q, k: k, v: v, decay: decay, beta: beta)
    let norm = try MLXFast.rmsNorm(out, weight: weight(prefix + "norm.weight"), eps: 1e-6)
    let gate = try linear(x, prefix + "in_proj_z").reshaped(count, geometry.valueHeads, 128)
    let gated = (norm.asType(.float32) * silu(gate.asType(.float32))).asType(x.dtype)
    return try linear(gated.reshaped(count, geometry.valueWidth), prefix + "out_proj")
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
