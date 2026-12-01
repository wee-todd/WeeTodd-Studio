import Foundation
import MLX
import MLXNN
import MLXRandom
import TensorIO

/// Official MiniMax-H3-Image single-frame VAE for the released FP16 checkpoint.
/// Both RGB and latents use channels-last order.
public enum H3NativeImageVAE {
  private static let channels = 24
  private static let hidden = 1024
  private static let heads = 16
  private static let headWidth = 64
  private static let intermediate = 4096
  private static let patchSize = 16
  private static let patchValues = 768
  private static let blockCount = 24
  private static let epsilon: Float = 1e-5

  /// Normalization from the released MiniMax-H3-Image VAE configuration.
  private static let latentsMean: [Float] = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
  ]
  private static let latentsStandardDeviation: [Float] = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
  ]

  static func denormalize(_ latent: MLXArray) -> MLXArray {
    latent.asType(.float32) * MLXArray(latentsStandardDeviation) + MLXArray(latentsMean)
  }

  /// Validate the decoder directory without loading model weights. The released
  /// normalization is fixed; reference encoder tensors are checked only for editing.
  public static func preflight(checkpoint: URL) throws {
    _ = try Checkpoint(url: checkpoint)
  }

  /// Decode normalized H3 latents of shape [1, 1, H/16, W/16, 24] on Metal.
  public static func decode(latent: MLXArray, checkpoint: URL) throws -> MLXArray {
    guard latent.ndim == 5, latent.shape[0] == 1, latent.shape[1] == 1,
      (2...512).contains(latent.shape[2]), (2...512).contains(latent.shape[3]),
      latent.shape[4] == channels, latent.dtype.isFloatingPoint,
      latent.shape[2] * latent.shape[3] * patchSize * patchSize <= 20_000_000 else {
      throw H3CheckpointError.invalid("MiniMax-H3-Image VAE requires a single channels-last image latent.")
    }
    try Task.checkCancellation()
    let weights = try Checkpoint(url: checkpoint)
    return try Device.withDefaultDevice(.gpu) {
      let cacheLimit = Memory.cacheLimit
      Memory.cacheLimit = min(cacheLimit, 128 * 1024 * 1024)
      defer {
        Stream.gpu.synchronize()
        Memory.clearCache()
        Memory.cacheLimit = cacheLimit
      }
      let normalized = latent.asType(.float32)
      guard all(isFinite(normalized)).item(Bool.self) else {
        throw H3CheckpointError.invalid("MiniMax-H3-Image VAE input contains non-finite values.")
      }
      let native = denormalize(normalized)
      let pixels = try decodeImage(native, weights: weights)
      guard all(isFinite(pixels)).item(Bool.self) else {
        throw H3CheckpointError.invalid("MiniMax-H3-Image VAE returned non-finite pixels.")
      }
      try weights.file.checkUnchanged(at: checkpoint)
      try Task.checkCancellation()
      return pixels
    }
  }

  private static func decodeImage(_ native: MLXArray, weights: Checkpoint) throws -> MLXArray {
    let height = native.shape[2] * patchSize
    let width = native.shape[3] * patchSize
    let y = H3VideoVAEDecoder.splitTiles(height)
    let x = H3VideoVAEDecoder.splitTiles(width)
    let tileHeight = y.lengths[0] / patchSize
    let tileWidth = x.lengths[0] / patchSize
    let patchCount = tileHeight * tileWidth

    let projection = try weights.linear("decoder.x_embedder")
    let postQuant = try weights.linear("post_quant_conv", reshape: [channels, channels], precision: .float32)
    let mapped = postQuant.apply(native.reshaped([1, height / patchSize, width / patchSize, channels]))
    let registers = try weights.read("decoder.register_tokens").asType(.float32)
    let suffix = concatenated([registers, MLXArray.zeros([1, 1, hidden])], axis: 1)

    // All tiles have the same geometry. Evaluate four independent tiles at a
    // time, keeping only one set of F16 block weights resident across batches.
    var tiles: [MLXArray] = []
    for row in y.starts {
      for column in x.starts {
        let top = row / patchSize
        let left = column / patchSize
        tiles.append(mapped[0..<1, top..<(top + tileHeight), left..<(left + tileWidth), 0..<channels]
          .reshaped([1, patchCount, channels]))
      }
    }
    var batches: [MLXArray] = []
    for first in stride(from: 0, to: tiles.count, by: 4) {
      try Task.checkCancellation()
      let inputs = concatenated(Array(tiles[first..<min(first + 4, tiles.count)]), axis: 0)
      let embedded = projection.apply(inputs.asType(.float16)).asType(.float32)
      let tokens = concatenated([embedded, broadcast(suffix, to: [inputs.shape[0], 5, hidden])], axis: 1)
      eval(tokens)
      batches.append(tokens)
    }
    tiles.removeAll(keepingCapacity: true)

    let rotary = try rotaryAngles(positions: positions(height: tileHeight, width: tileWidth), dtype: .float16)
    eval(rotary.cosine, rotary.sine)
    for index in 0..<blockCount {
      try Task.checkCancellation()
      let block = try Block(index: index, weights: weights)
      for batch in batches.indices {
        try Task.checkCancellation()
        let value = block.evaluate(batches[batch], rotary: rotary)
        eval(value)
        batches[batch] = value
      }
    }

    let head = try weights.linear("decoder.proj_out", precision: .float32)
    let normWeight = try weights.read("decoder.norm_out.weight").asType(.float32)
    let normBias = try weights.read("decoder.norm_out.bias").asType(.float32)
    for batch in batches {
      try Task.checkCancellation()
      let normalized = MLXFast.layerNorm(batch[0..<batch.shape[0], 0..<patchCount, 0..<hidden],
        weight: normWeight, bias: normBias, eps: epsilon)
      let pixels = unpatch(head.apply(normalized), height: tileHeight, width: tileWidth)
      eval(pixels)
      for index in 0..<batch.shape[0] {
        tiles.append(pixels[index..<(index + 1)])
      }
    }
    batches.removeAll()
    return try stitch(tiles, height: height, width: width)
  }

  /// Half of each 64-value attention head rotates in the image plane; no temporal coordinate.
  static func positions(height: Int, width: Int) -> MLXArray {
    let y = 2 * (MLXArray((0..<height).map(Float.init)) + 0.5) / Float(height) - 1
    let x = 2 * (MLXArray((0..<width).map(Float.init)) + 0.5) / Float(width) - 1
    let rows = broadcast(y.reshaped([height, 1]), to: [height, width])
    let columns = broadcast(x.reshaped([1, width]), to: [height, width])
    let spatial = stacked([rows, columns], axis: -1).reshaped([1, height * width, 2])
    return concatenated([spatial, MLXArray.zeros([1, 5, 2])], axis: 1)
  }

  private static func rotaryAngles(positions: MLXArray, dtype: DType) throws -> H3VideoVAERotary {
    guard positions.ndim == 3, positions.shape[0] == 1, positions.shape[2] == 2,
      (1...261).contains(positions.shape[1]), positions.dtype == .float32 else {
      throw H3CheckpointError.invalid("Invalid MiniMax-H3-Image VAE rotary coordinates.")
    }
    let inverse = MLXArray((0..<8).map { Float(pow(100.0, -Double($0) / 8)) })
    let angles = Float(2 * Double.pi) * positions.expandedDimensions(axis: 3)
      * inverse.reshaped([1, 1, 1, 8])
    let frequencies = angles.reshaped([1, positions.shape[1], 16])
    let doubled = concatenated([frequencies, frequencies], axis: -1)
    return H3VideoVAERotary(
      cosine: cos(doubled).asType(dtype).reshaped([1, positions.shape[1], 1, 32]),
      sine: sin(doubled).asType(dtype).reshaped([1, positions.shape[1], 1, 32]))
  }

  static func rotate(_ normalized: MLXArray, positions: MLXArray) throws -> MLXArray {
    let rotary = try rotaryAngles(positions: positions, dtype: normalized.dtype)
    return rotate(normalized, rotary: rotary)
  }

  private static func rotate(_ normalized: MLXArray, rotary: H3VideoVAERotary) -> MLXArray {
    let first = normalized[.ellipsis, 0..<32]
    let splitHalf = concatenated([-first[.ellipsis, 16..<32], first[.ellipsis, 0..<16]], axis: -1)
    return concatenated([first * rotary.cosine + splitHalf * rotary.sine,
      normalized[.ellipsis, 32..<headWidth]], axis: -1)
  }

  static func unpatch(_ projected: MLXArray, height: Int, width: Int) -> MLXArray {
    let batch = projected.shape[0]
    return projected.reshaped([batch, height, width, 3, patchSize, patchSize])
      .transposed(0, 1, 4, 2, 5, 3)
      .reshaped([batch, 1, height * patchSize, width * patchSize, 3])
  }

  private static func stitch(_ tiles: [MLXArray], height: Int, width: Int) throws -> MLXArray {
    let y = H3VideoVAEDecoder.splitTiles(height)
    let x = H3VideoVAEDecoder.splitTiles(width)
    guard tiles.count == y.starts.count * x.starts.count else {
      throw H3CheckpointError.invalid("MiniMax-H3-Image VAE returned incomplete spatial tiles.")
    }
    var rows: [MLXArray] = []
    var previousStrip: MLXArray?
    for row in y.starts.indices {
      try Task.checkCancellation()
      var parts: [MLXArray] = []
      var previousTile: MLXArray?
      for column in x.starts.indices {
        var tile = tiles[row * x.starts.count + column]
        if let previousStrip {
          let left = x.starts[column]
          let above = previousStrip[0..<1, 0..<1, 0..<y.overlaps[row - 1],
            left..<(left + x.lengths[column]), 0..<3]
          tile = H3VideoVAEDecoder.blend(above, tile, extent: y.overlaps[row - 1], axis: 2)
        }
        if let previousTile {
          tile = H3VideoVAEDecoder.blend(previousTile, tile, extent: x.overlaps[column - 1], axis: 3)
        }
        previousTile = tile
        let keep = x.lengths[column] - (column < x.overlaps.count ? x.overlaps[column] : 0)
        parts.append(tile[0..<1, 0..<1, 0..<y.lengths[row], 0..<keep, 0..<3])
      }
      let strip = concatenated(parts, axis: 3)
      let keep = y.lengths[row] - (row < y.overlaps.count ? y.overlaps[row] : 0)
      rows.append(strip[0..<1, 0..<1, 0..<keep, 0..<width, 0..<3])
      previousStrip = row < y.overlaps.count
        ? strip[0..<1, 0..<1, keep..<y.lengths[row], 0..<width, 0..<3] : nil
      eval(strip)
    }
    let result = concatenated(rows, axis: 2)
    eval(result)
    return result
  }

  private struct Linear {
    let weight: MLXArray
    let bias: MLXArray

    func apply(_ input: MLXArray) -> MLXArray {
      addMM(bias, input, weight.T)
    }
  }

  private struct Block {
    let queryKeyValue: Linear
    let attentionOutput: Linear
    let feedIn: Linear
    let feedOut: Linear
    let firstNorm: MLXArray
    let secondNorm: MLXArray
    let firstScale: MLXArray
    let secondScale: MLXArray

    init(index: Int, weights: Checkpoint) throws {
      let prefix = "decoder.transformer_blocks.\(index)."
      queryKeyValue = try weights.linear(prefix + "attn.to_qkv")
      attentionOutput = try weights.linear(prefix + "attn.to_out")
      feedIn = try weights.linear(prefix + "ff.w1")
      feedOut = try weights.linear(prefix + "ff.w2")
      firstNorm = try weights.read(prefix + "norm1.weight").asType(.float32)
      secondNorm = try weights.read(prefix + "norm2.weight").asType(.float32)
      firstScale = try weights.read(prefix + "scale1").asType(.float32)
      secondScale = try weights.read(prefix + "scale2").asType(.float32)
    }

    func evaluate(_ tokens: MLXArray, rotary: H3VideoVAERotary) -> MLXArray {
      let batch = tokens.shape[0]
      let count = tokens.shape[1]
      func normalized(_ input: MLXArray, weight: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(input, weight: weight, eps: epsilon).asType(.float16)
      }
      func normalizedHeads(_ input: MLXArray) -> MLXArray {
        let values = input.asType(.float32)
        let rms = (values * rsqrt(mean(values * values, axis: -1, keepDims: true) + epsilon))
          .asType(.float16)
        return rotate(rms, rotary: rotary).transposed(0, 2, 1, 3)
      }
      let qkv = queryKeyValue.apply(normalized(tokens, weight: firstNorm))
        .reshaped([batch, count, heads, 3, headWidth])
      let attention = MLXFast.scaledDotProductAttention(
        queries: normalizedHeads(qkv[.ellipsis, 0, 0..<headWidth]),
        keys: normalizedHeads(qkv[.ellipsis, 1, 0..<headWidth]),
        values: qkv[.ellipsis, 2, 0..<headWidth].transposed(0, 2, 1, 3),
        scale: 0.125, mask: nil).transposed(0, 2, 1, 3).reshaped([batch, count, hidden])
      let residual = tokens + attentionOutput.apply(attention).asType(.float32) * firstScale
      let feed = feedIn.apply(normalized(residual, weight: secondNorm))
      let activation = silu(feed[.ellipsis, 0..<intermediate]) * feed[.ellipsis, intermediate..<(2 * intermediate)]
      return residual + feedOut.apply(activation).asType(.float32) * secondScale
    }
  }

  private struct Checkpoint {
    let file: SafeTensorFile
    let mean: [Float]
    let standardDeviation: [Float]

    init(url: URL) throws {
      let file = try SafeTensorFile(url: url)
      func require(_ name: String, _ shape: [Int], dtype: String = "F16") throws {
        guard let tensor = file.tensors[name], tensor.dtype == dtype,
          tensor.shape == shape.map(UInt64.init) else {
          throw H3CheckpointError.invalid("MiniMax-H3-Image VAE requires \(dtype) tensor \(name) with shape \(shape).")
        }
      }
      func linear(_ stem: String, rows: Int, columns: Int) throws {
        try require(stem + ".weight", [rows, columns])
        try require(stem + ".bias", [rows])
      }
      try require("post_quant_conv.weight", [channels, channels, 1, 1])
      try require("post_quant_conv.bias", [channels])
      try linear("decoder.x_embedder", rows: hidden, columns: channels)
      try require("decoder.register_tokens", [1, 4, hidden])
      try require("decoder.norm_out.weight", [hidden])
      try require("decoder.norm_out.bias", [hidden])
      try linear("decoder.proj_out", rows: patchValues, columns: hidden)
      for index in 0..<blockCount {
        let prefix = "decoder.transformer_blocks.\(index)."
        for name in ["norm1.weight", "norm2.weight", "scale1", "scale2"] {
          try require(prefix + name, [hidden])
        }
        try linear(prefix + "attn.to_qkv", rows: 3 * hidden, columns: hidden)
        try linear(prefix + "attn.to_out", rows: hidden, columns: hidden)
        try linear(prefix + "ff.w1", rows: 2 * intermediate, columns: hidden)
        try linear(prefix + "ff.w2", rows: hidden, columns: intermediate)
      }
      if file.tensors["decoder.mask_token"] != nil {
        try require("decoder.mask_token", [1, 1, hidden])
      }
      guard !file.tensors.keys.contains(where: { $0.hasPrefix("decoder.transformer_blocks.24.") }) else {
        throw H3CheckpointError.invalid("Choose the official 24-layer image VAE, not a video or Pruna VAE.")
      }
      try file.checkUnchanged(at: url)
      self.file = file
      self.mean = H3NativeImageVAE.latentsMean
      self.standardDeviation = H3NativeImageVAE.latentsStandardDeviation
    }

    func read(_ name: String, precision: DType = .float16) throws -> MLXArray {
      guard let tensor = file.tensors[name], tensor.dtype == "F16" else {
        throw H3CheckpointError.invalid("Missing MiniMax-H3-Image VAE decoder tensor \(name).")
      }
      let shape = tensor.shape.map(Int.init)
      return try file.withTensorBytes(named: name) { bytes in
        MLXArray(bytes, shape, type: UInt16.self).view(dtype: .float16).asType(precision)
      }
    }

    func linear(_ name: String, reshape: [Int]? = nil, precision: DType = .float16) throws -> Linear {
      var weight = try read(name + ".weight", precision: precision)
      if let reshape { weight = weight.reshaped(reshape) }
      let bias = try read(name + ".bias", precision: precision)
      return Linear(weight: weight, bias: bias)
    }
  }
}

extension H3NativeImageVAE {
  private static let encoderChannels = [128, 256, 256, 512, 512, 1024]

  public static func preflightEncoding(checkpoint: URL) throws {
    let weights = try Checkpoint(url: checkpoint)
    try EncoderLayout().validate(weights.file)
    try weights.file.checkUnchanged(at: checkpoint)
  }

  /// Encode one RGB8 picture into normalized [1, 1, H/16, W/16, 24] latents.
  public static func encodeReference(rgb8: Data, width: Int, height: Int,
    checkpoint: URL) throws -> MLXArray {
    guard (32...4096).contains(width), (32...4096).contains(height),
      width.isMultiple(of: patchSize), height.isMultiple(of: patchSize),
      rgb8.count == width * height * 3 else {
      throw H3CheckpointError.invalid("MiniMax-H3-Image reference requires complete RGB8 pixels on a 16-pixel grid.")
    }
    try Task.checkCancellation()
    let weights = try Checkpoint(url: checkpoint)
    let layout = EncoderLayout()
    try layout.validate(weights.file)
    return try Device.withDefaultDevice(.gpu) {
      let cacheLimit = Memory.cacheLimit
      Memory.cacheLimit = min(cacheLimit, 128 * 1024 * 1024)
      defer {
        Stream.gpu.synchronize()
        Memory.clearCache()
        Memory.cacheLimit = cacheLimit
      }
      let pixels = rgb8.withUnsafeBytes {
        MLXArray($0, [1, 1, height, width, 3], type: UInt8.self)
      }
      let rgbMean = MLXArray([Float(0.485), 0.456, 0.406])
      let rgbDeviation = MLXArray([Float(0.229), 0.224, 0.225])
      let normalized = (pixels.asType(.float32) / 255 - rgbMean) / rgbDeviation
      let posterior = try encodeMoments(normalized, layout: layout, file: weights.file)
      let latent = sampleReferencePosterior(posterior, mean: weights.mean,
        standardDeviation: weights.standardDeviation)
      guard all(isFinite(latent)).item(Bool.self) else {
        throw H3CheckpointError.invalid("MiniMax-H3-Image VAE produced non-finite reference latents.")
      }
      try weights.file.checkUnchanged(at: checkpoint)
      try Task.checkCancellation()
      return latent
    }
  }

  private static func encodeMoments(_ pixels: MLXArray, layout: EncoderLayout,
    file: SafeTensorFile) throws -> MLXArray {
    let height = pixels.shape[2], width = pixels.shape[3]
    let y = H3VideoVAEDecoder.splitTiles(height)
    let x = H3VideoVAEDecoder.splitTiles(width)
    let encoder = try Encoder(layout: layout, file: file)
    var moments: [MLXArray] = []
    for (top, tileHeight) in zip(y.starts, y.lengths) {
      for (left, tileWidth) in zip(x.starts, x.lengths) {
        try Task.checkCancellation()
        let tile = pixels[0..<1, 0..<1, top..<(top + tileHeight), left..<(left + tileWidth), 0..<3]
        moments.append(try encoder.moments(tile))
      }
    }
    return try stitchEncoderMoments(moments, height: height, width: width)
  }

  private static func lastTemporalPlane(_ oidhw: MLXArray) -> MLXArray {
    // A single causal frame sees zeros at every temporal tap except the last.
    let plane = oidhw[0..<oidhw.shape[0], 0..<oidhw.shape[1], oidhw.shape[2] - 1,
      0..<oidhw.shape[3], 0..<oidhw.shape[4]]
    return contiguous(plane.transposed(0, 2, 3, 1))
  }

  private static func sampleReferencePosterior(_ moments: MLXArray, mean: [Float],
    standardDeviation: [Float]) -> MLXArray {
    let posteriorMean = moments[.ellipsis, 0..<channels]
    let logVariance = clip(moments[.ellipsis, channels..<(2 * channels)], min: -30, max: 20)
    let deviation = exp(0.5 * logVariance)
    let shape = moments.shape
    // The release resets seed 42 per picture and samples in channel-major order.
    let noise = MLXRandom.normal([1, channels, 1, shape[2], shape[3]],
      key: MLXRandom.key(42)).transposed(0, 2, 3, 4, 1)
    return (posteriorMean + deviation * noise - MLXArray(mean)) / MLXArray(standardDeviation)
  }

  private static func stitchEncoderMoments(_ tiles: [MLXArray], height: Int, width: Int) throws -> MLXArray {
    let y = H3VideoVAEDecoder.splitTiles(height)
    let x = H3VideoVAEDecoder.splitTiles(width)
    guard tiles.count == y.starts.count * x.starts.count else {
      throw H3CheckpointError.invalid("MiniMax-H3-Image VAE returned incomplete reference moments.")
    }
    func blend(_ previous: MLXArray, _ current: MLXArray, extent: Int, axis: Int) -> MLXArray {
      let previousCount = previous.shape[axis]
      let currentCount = current.shape[axis]
      var weightShape = [1, 1, 1, 1, 1]
      weightShape[axis] = extent
      let weight = MLXArray((0..<extent).map(Float.init)).reshaped(weightShape) / Float(extent)
      func slice(_ value: MLXArray, range: Range<Int>) -> MLXArray {
        var indices: [any MLXArrayIndex] = value.shape.map { 0..<$0 }
        indices[axis] = range
        return value[indices]
      }
      let tail = slice(previous, range: (previousCount - extent)..<previousCount)
      let head = slice(current, range: 0..<extent)
      let leading = tail * (1 - weight) + head * weight
      return concatenated([leading, slice(current, range: extent..<currentCount)], axis: axis)
    }
    var rows: [MLXArray] = []
    for row in y.starts.indices {
      try Task.checkCancellation()
      let keepHeight = (y.lengths[row] - (row < y.overlaps.count ? y.overlaps[row] : 0)) / patchSize
      var parts: [MLXArray] = []
      for column in x.starts.indices {
        let index = row * x.starts.count + column
        var tile = tiles[index]
        if row > 0 {
          tile = blend(tiles[index - x.starts.count], tile,
            extent: y.overlaps[row - 1] / patchSize, axis: 2)
        }
        if column > 0 {
          tile = blend(tiles[index - 1], tile, extent: x.overlaps[column - 1] / patchSize, axis: 3)
        }
        let keepWidth = (x.lengths[column] - (column < x.overlaps.count ? x.overlaps[column] : 0)) / patchSize
        parts.append(tile[0..<1, 0..<1, 0..<keepHeight, 0..<keepWidth, 0..<(2 * channels)])
      }
      rows.append(concatenated(parts, axis: 3))
    }
    let result = concatenated(rows, axis: 2)
    eval(result)
    return result
  }

  private struct EncoderLayout {
    let convolutions: [String: [Int]]
    let norms: [String: Int]

    init() {
      var convolutions: [String: [Int]] = [:]
      var norms: [String: Int] = [:]
      func conv(_ name: String, input: Int, output: Int, kernel: Int = 3) {
        convolutions[name] = [output, input, kernel, kernel, kernel]
      }
      conv("encoder.conv_in", input: 3, output: encoderChannels[0])
      for (index, output) in encoderChannels.enumerated() {
        let level = "encoder.down.\(index)"
        let input = index > 0 ? encoderChannels[index - 1] : output
        for (block, blockInput) in [input, output].enumerated() {
          let stem = level + ".block.\(block)"
          norms[stem + ".norm1"] = blockInput
          norms[stem + ".norm2"] = output
          conv(stem + ".conv1", input: blockInput, output: output)
          conv(stem + ".conv2", input: output, output: output)
          if blockInput != output {
            conv(stem + ".nin_shortcut", input: blockInput, output: output, kernel: 1)
          }
        }
        if index < 4 { conv(level + ".downsample.conv", input: output, output: output) }
      }
      let moments = 2 * channels
      norms["encoder.norm_out"] = 1024
      conv("encoder.conv_out", input: 1024, output: moments)
      conv("quant_conv", input: moments, output: moments, kernel: 1)
      self.convolutions = convolutions
      self.norms = norms
    }

    func validate(_ file: SafeTensorFile) throws {
      func require(_ name: String, shape: [Int]) throws {
        guard let tensor = file.tensors[name], tensor.dtype == "F16",
          tensor.shape == shape.map(UInt64.init) else {
          throw H3CheckpointError.invalid("MiniMax-H3-Image VAE requires F16 reference encoder tensor \(name) with shape \(shape).")
        }
      }
      for (name, shape) in convolutions {
        try require(name + ".weight", shape: shape)
        try require(name + ".bias", shape: [shape[0]])
      }
      for (name, count) in norms {
        try require(name + ".weight", shape: [count])
        try require(name + ".bias", shape: [count])
      }
    }
  }

  private struct Encoder {
    private typealias Affine = (weight: MLXArray, bias: MLXArray)
    private let convolutions: [String: Affine]
    private let norms: [String: Affine]

    init(layout: EncoderLayout, file: SafeTensorFile) throws {
      func read(_ name: String, shape: [Int]) throws -> MLXArray {
        try file.withTensorBytes(named: name) {
          MLXArray($0, shape, type: Float16.self).asType(.float32)
        }
      }
      var convolutions: [String: Affine] = [:]
      for (name, shape) in layout.convolutions {
        try Task.checkCancellation()
        let weight = lastTemporalPlane(try read(name + ".weight", shape: shape))
        let bias = try read(name + ".bias", shape: [shape[0]])
        eval(weight, bias)
        convolutions[name] = (weight, bias)
      }
      var norms: [String: Affine] = [:]
      for (name, count) in layout.norms {
        norms[name] = (try read(name + ".weight", shape: [count]), try read(name + ".bias", shape: [count]))
      }
      self.convolutions = convolutions
      self.norms = norms
    }

    func moments(_ pixels: MLXArray) throws -> MLXArray {
      func conv(_ input: MLXArray, name: String, before: Int = 0, after: Int = 0,
        stride: Int = 1) throws -> MLXArray {
        try Task.checkCancellation()
        guard let params = convolutions[name] else {
          throw H3CheckpointError.invalid("Missing MiniMax-H3-Image encoder convolution \(name).")
        }
        let vertical = try H3VideoVAEEncoderOps.reflectSpatial(input, axis: 2, before: before, after: after)
        let padded = try H3VideoVAEEncoderOps.reflectSpatial(vertical, axis: 3, before: before, after: after)
        let result = (conv2d(padded.squeezed(axis: 1),
          params.weight, stride: IntOrPair((stride, stride))) + params.bias).expandedDimensions(axis: 1)
        eval(result)
        return result
      }
      func norm(_ input: MLXArray, name: String) throws -> MLXArray {
        guard let params = norms[name] else {
          throw H3CheckpointError.invalid("Missing MiniMax-H3-Image encoder normalization \(name).")
        }
        return try H3VideoVAEEncoderOps.temporallyIsolatedGroupNorm(input,
          weight: params.weight, bias: params.bias)
      }
      var value = try conv(pixels, name: "encoder.conv_in", before: 1, after: 1)
      for (index, output) in encoderChannels.enumerated() {
        let level = "encoder.down.\(index)"
        for block in 0..<2 {
          value = try H3VideoVAEEncoder.residualBlock(value, name: level + ".block.\(block)", out: output,
            normalize: { try norm($0, name: $1) },
            convolve: { input, name, _, _, padding, _ in
              try conv(input, name: name, before: padding, after: padding)
            })
        }
        if index < 4 {
          value = try conv(value, name: level + ".downsample.conv", after: 1, stride: 2)
        }
      }
      let projected = try conv(silu(norm(value, name: "encoder.norm_out")),
        name: "encoder.conv_out", before: 1, after: 1)
      return try conv(projected, name: "quant_conv")
    }
  }
}
