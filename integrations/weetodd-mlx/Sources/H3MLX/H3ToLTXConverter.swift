import CryptoKit
import Foundation
import MLX
import MLXNN
import TensorIO

/// Frozen Efficient-Large-Model H3-to-LTX latent adapter, revision
/// cfcd8a7cc36c135142287584728f7fe362df0867. Both boundaries are normalized.
public enum H3ToLTXConverter {
  public static let modelSHA256 = "170199a390c40ac97f5895bc9c8cc29817e74fb9193c858a85d8c0f1f30724ac"
  public static let configSHA256 = "49e13820453c4e75b8c17c8248b46cfa6ab05c2b91fd52895a07ffd5d4dc3dd3"

  /// Older standalone tensors omit metadata. Reject contradictory declarations when present.
  public static func validateSourceMetadata(_ metadata: [String: String], frames: Int,
    width: Int, height: Int) throws {
    guard (5...4097).contains(frames), (frames - 5).isMultiple(of: 17) else {
      throw H3CheckpointError.invalid("Use the native H3 generated frame count (5 + 17n) for LTX finishing.")
    }
    if let domain = metadata["normalization"],
      !["h3_sampler_normalized", "H3 sampler normalized; no H3 VAE mean/std applied"].contains(domain) {
      throw H3CheckpointError.invalid("Expected the H3 sampler's normalized video latent.")
    }
    for key in ["fps", "decodedFPS"] {
      if let value = metadata[key], Double(value) != 24 {
        throw H3CheckpointError.invalid("The H3 video latent must use its native 24 fps timeline.")
      }
    }
    for (key, expected) in [("decodedFrames", frames), ("width", width), ("height", height)] {
      if let value = metadata[key], Int(value) != expected {
        throw H3CheckpointError.invalid("The requested geometry disagrees with the H3 input metadata for \(key).")
      }
    }
  }

  /// Accepts H3 sampler rows [1,rows,96] or [1,T,H/16,W/16,24].
  /// Returns [1,ceil((F-1)/8)+1,H/32,W/32,128] in the LTX normalized domain.
  public static func convert(normalizedH3: MLXArray, pixelFrames: Int, pixelHeight: Int,
    pixelWidth: Int, modelDirectory: URL) throws -> MLXArray {
    let aligned = try align(normalizedH3, pixelFrames: pixelFrames, pixelHeight: pixelHeight,
      pixelWidth: pixelWidth, dtype: .bfloat16)
    let file = try checkpoint(modelDirectory)
    let result = try run(aligned, blocks: 22, groups: 16) { name in
      guard let tensor = file.tensors[name], tensor.dtype == "BF16" else {
        throw H3CheckpointError.invalid("Invalid H3-to-LTX parameter: \(name)")
      }
      return try file.withTensorBytes(named: name) { bytes in
        MLXArray(bytes, tensor.shape.map(Int.init), type: UInt16.self).view(dtype: .bfloat16)
      }
    }
    try file.checkUnchanged()
    guard result.shape == Array(aligned.shape.dropLast()) + [128],
      all(isFinite(result)).item(Bool.self) else {
      throw H3CheckpointError.invalid("H3-to-LTX conversion produced invalid LTX latents.")
    }
    return result
  }

  static func checkpoint(_ directory: URL) throws -> SafeTensorFile {
    let config = directory.appendingPathComponent("config.json").resolvingSymlinksInPath()
    guard directory.isFileURL, try config.resourceValues(forKeys: [.fileSizeKey]).fileSize == 1024,
      SHA256.hash(data: try Data(contentsOf: config)).map({ String(format: "%02x", $0) }).joined() == configSHA256 else {
      throw H3CheckpointError.invalid("H3-to-LTX config differs from the pinned release.")
    }
    let url = directory.appendingPathComponent("model.safetensors").resolvingSymlinksInPath()
    let file = try SafeTensorFile(url: url, maximumHeaderBytes: 1_048_576)
    guard file.fileByteCount == 389_541_112, try H3OmniCheckpoint.checkedDigest(file: file, url: url) == modelSHA256 else {
      throw H3CheckpointError.invalid("H3-to-LTX weights differ from the pinned release.")
    }
    return file
  }

  static func align(_ input: MLXArray, pixelFrames: Int, pixelHeight: Int, pixelWidth: Int,
    dtype: DType) throws -> MLXArray {
    guard pixelFrames > 0, pixelHeight > 0, pixelWidth > 0, pixelHeight.isMultiple(of: 32),
      pixelWidth.isMultiple(of: 32), input.dtype.isFloatingPoint else {
      throw H3CheckpointError.invalid("H3-to-LTX conversion requires a positive frame count, 32-pixel multiples and floating-point latents.")
    }
    // The H3 tokenizer emits five samples per 17-frame window, dropping the final three.
    let sourceFrames = (1 + (pixelFrames - 1) / 17) * 5 - 3
    let targetFrames = (pixelFrames - 1) / 8 + ((pixelFrames - 1).isMultiple(of: 8) ? 1 : 2)
    let height = pixelHeight / 32, width = pixelWidth / 32
    let (tiles, tilesOverflow) = height.multipliedReportingOverflow(by: width)
    let (rows, rowsOverflow) = tiles.multipliedReportingOverflow(by: sourceFrames)
    guard !tilesOverflow, !rowsOverflow, rows <= Int(Int32.max) / 96 else {
      throw H3CheckpointError.invalid("H3-to-LTX latent shape exceeds the MLX index range.")
    }
    let packed: MLXArray
    if input.shape == [1, rows, 96] {
      packed = input.reshaped([1, sourceFrames, height, width, 96])
    } else if input.shape == [1, sourceFrames, height * 2, width * 2, 24] {
      // Pixel-unshuffle uses channel, y-phase, x-phase in the feature axis.
      packed = input.reshaped([1, sourceFrames, height, 2, width, 2, 24])
        .transposed(0, 1, 2, 4, 6, 3, 5).reshaped([1, sourceFrames, height, width, 96])
    } else {
      throw H3CheckpointError.invalid("Normalized H3 latents do not match the supplied pixel frames and canvas.")
    }
    guard all(isFinite(packed)).item(Bool.self) else {
      throw H3CheckpointError.invalid("The normalized H3 input contains nonfinite video latents.")
    }
    let source = (0..<sourceFrames).map { min(($0 / 5) * 17 + ($0 % 5) * 4, pixelFrames - 1) }
    var slots = Array(repeating: [Int32](), count: targetFrames)
    for (index, position) in source.enumerated() {
      // Rounding a half-cell down reproduces first-index nearest-neighbor ties.
      let nearest = (position + 3) / 8
      guard slots[nearest].count < 3 else {
        throw H3CheckpointError.invalid("H3 timeline exceeds the adapter's three temporal packing slots.")
      }
      slots[nearest].append(Int32(index))
    }
    var low = [Int32](), high = [Int32](), fraction = [Float]()
    var right = 0
    for frame in 0..<targetFrames {
      let target = frame * 8
      while right < sourceFrames - 1 && source[right] < target { right += 1 }
      let left = max(right - 1, 0)
      let span = source[right] - source[left]
      low.append(Int32(left)); high.append(Int32(right))
      fraction.append(span == 0 ? 0 : min(1, Float(target - source[left]) / Float(span)))
    }
    let values = packed.asType(dtype)
    let left = take(values, MLXArray(low), axis: 1).asType(.float32)
    let rightValues = take(values, MLXArray(high), axis: 1).asType(.float32)
    let timeShape = [1, targetFrames, 1, 1, 1]
    let mix = MLXArray(fraction, timeShape).asType(dtype).asType(.float32)
    let linear = ((1 - mix) * left + mix * rightValues).asType(dtype)
    var features = [linear]
    for slot in 0..<3 {
      let indices = slots.map { $0.count > slot ? $0[slot] : 0 }
      let mask = slots.map { Float($0.count > slot ? 1 : 0) }
      features.append(take(values, MLXArray(indices), axis: 1) * MLXArray(mask, timeShape).asType(dtype))
    }
    let result = concatenated(features, axis: -1)
    eval(result)
    try Task.checkCancellation()
    return result
  }

  /// Weight names and shapes follow the frozen PyTorch checkpoint (OI-DHW).
  /// Materialize each residual block so its weight and activation storage can retire.
  static func run(_ input: MLXArray, blocks: Int, groups: Int,
    read: (String) throws -> MLXArray) throws -> MLXArray {
    func affine(_ x: MLXArray, _ name: String) throws -> MLXArray {
      let weight = try read(name + ".weight")
      let matrix = weight.reshaped([weight.dim(0), weight.dim(1)])
      return try addMM(read(name + ".bias"), x, matrix.T)
    }
    func normalized(_ x: MLXArray, _ name: String) throws -> MLXArray {
      let norm = GroupNorm(groupCount: groups, dimensions: x.dim(-1), eps: 1e-6,
        affine: false, pytorchCompatible: true)
      // Accumulate statistics and apply affine parameters in float before the BF16 boundary.
      return try (norm(x.asType(.float32)) * read(name + ".weight").asType(.float32)
        + read(name + ".bias").asType(.float32)).asType(x.dtype)
    }
    func spatial(_ x: MLXArray, _ name: String) throws -> MLXArray {
      let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
      let weights = try read(name + ".weight").squeezed(axis: 2).transposed(0, 2, 3, 1)
      let value = try conv2d(x.reshaped([b*t, h, w, c]), weights, padding: 1) + read(name + ".bias")
      return value.reshaped([b, t, h, w, c])
    }
    func temporal(_ x: MLXArray, _ name: String) throws -> MLXArray {
      // Independent three-tap convolution per channel, including zero boundary frames.
      let paddedTime = padded(x, widths: [0, 1, 0, 0, 0] as [IntOrPair])
      let weights = try read(name + ".weight").reshaped([x.dim(-1), 3]).T.asType(.float32)
      var sum = try read(name + ".bias").asType(.float32)
      for tap in 0..<3 {
        sum = sum + paddedTime[0..., tap..<(tap+x.dim(1)), 0..., 0..., 0...].asType(.float32) * weights[tap]
      }
      return sum.asType(x.dtype)
    }

    let skip = try affine(input, "skip")
    let stemWeight = try read("stem.weight").transposed(0, 2, 3, 4, 1)
    var hidden = try conv3d(input, stemWeight, padding: 1) + read("stem.bias")
    eval(skip, hidden)
    for index in 0..<blocks {
      try Task.checkCancellation()
      hidden = try autoreleasepool {
        let prefix = "blocks.\(index)."
        let activation = try silu(normalized(hidden, prefix + "norm"))
        let feature = try temporal(spatial(activation, prefix + "spatial"), prefix + "temporal")
        let pair = try split(affine(silu(feature), prefix + "in_proj"), parts: 2, axis: -1)
        let updated = try hidden + affine(pair[0] * silu(pair[1]), prefix + "out_proj")
        eval(updated)
        return updated
      }
    }
    let result = try skip + affine(silu(normalized(hidden, "final_norm")), "head")
    eval(result)
    try Task.checkCancellation()
    return result
  }
}
