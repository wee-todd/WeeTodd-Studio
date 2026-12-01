import Darwin
import Foundation
import TensorIO

public enum H3CheckpointError: Error, Equatable { case invalid(String) }

public struct H3TensorInfo: Sendable, Equatable {
  public let dtype: String
  public let shape: [UInt64]
  public init(dtype: String, shape: [UInt64]) { self.dtype = dtype; self.shape = shape }
}

/// Inspects the existing direct Comfy checkpoint in place. This does not map or
/// copy the giant transformer weights; a sampler may stream each checked tensor.
public enum H3FastVariant: String, Sendable, Codable {
  case denseV1 = "dense-v1"
  case vsaV1 = "vsa-v1"
}

enum H3AdaLNCurve: Sendable {
  case fl2va, nativeImage

  var rank: Int { switch self { case .fl2va: 64; case .nativeImage: 8 } }
  var grid: Int { switch self { case .fl2va: 1001; case .nativeImage: 1025 } }
  var tableInfo: H3TensorInfo { .init(dtype: "F32", shape: [UInt64(grid), UInt64(rank)]) }
}

public struct H3CheckpointLayout: Sendable {
  public let omniVariant: H3OmniVariant?
  public let fastVariant: H3FastVariant?
  public let prefix: String
  public let blockCount: Int
  public let quantizedProjections: Int
  let curve: H3AdaLNCurve?
  public var curveRank: Int? { curve?.rank }
  public var isNativeImage: Bool { curve == .nativeImage }
  // The native image and direct Comfy exports group all query, key and
  // value heads. The FL2VA curve and FastH3 layouts store rows per head.
  var hasGroupedQKV: Bool { fastVariant == nil && curve != .fl2va }
  private let quantizedBases: [String]

  private struct FileIdentity: Equatable {
    let device: dev_t
    let inode: ino_t
    let size: off_t
    let modifiedSeconds: Int
    let modifiedNanos: Int
    let changedSeconds: Int
    let changedNanos: Int

    init(_ status: stat) {
      device = status.st_dev
      inode = status.st_ino
      size = status.st_size
      modifiedSeconds = status.st_mtimespec.tv_sec
      modifiedNanos = status.st_mtimespec.tv_nsec
      changedSeconds = status.st_ctimespec.tv_sec
      changedNanos = status.st_ctimespec.tv_nsec
    }
  }

  private final class ValidationCache: @unchecked Sendable {
    private let lock = NSLock()
    private var identity: FileIdentity?
    private var layout: H3CheckpointLayout?

    func lookup(_ candidate: FileIdentity) -> H3CheckpointLayout? {
      lock.lock()
      defer { lock.unlock() }
      return identity == candidate ? layout : nil
    }

    func remember(_ candidate: FileIdentity, layout: H3CheckpointLayout) {
      lock.lock()
      defer { lock.unlock() }
      identity = candidate
      self.layout = layout
    }
  }

  private static let validationCache = ValidationCache()

  private static func fileIdentity(at url: URL) throws -> FileIdentity {
    var status = stat()
    guard url.isFileURL, fstatat(AT_FDCWD, url.path, &status, 0) == 0,
      status.st_mode & S_IFMT == S_IFREG else {
      throw H3CheckpointError.invalid("H3 checkpoint is not a local regular file.")
    }
    return FileIdentity(status)
  }

  public init(tensors: [String: H3TensorInfo], allowNativeImage: Bool = false) throws {
    try self.init(tensors: tensors, pagedAffine: false, computedRotary: false,
      allowNativeImage: allowNativeImage)
  }

  init(tensors: [String: H3TensorInfo], pagedAffine: Bool, computedRotary: Bool,
    fastVariant: H3FastVariant? = nil, allowNativeImage: Bool = false) throws {
    let candidates = ["model.diffusion_model.", "diffusion_model.", ""]
      .filter { tensors[$0 + "video_patch_proj.weight"] != nil }
    guard candidates.count == 1 else {
      throw H3CheckpointError.invalid("Expected one MiniMax H3 transformer namespace.")
    }
    let root = candidates[0]
    let curve: H3AdaLNCurve?
    let table = root.isEmpty ? tensors["adaln_t_table"] : nil
    switch table {
    case H3AdaLNCurve.fl2va.tableInfo: curve = .fl2va
    case H3AdaLNCurve.nativeImage.tableInfo:
      try Self.requireNativeImageAdmission(allowNativeImage)
      guard !pagedAffine, !computedRotary, fastVariant == nil,
        !tensors.keys.contains(where: { $0.contains("audio_patch_proj") || $0.contains("audio_out") }) else {
        throw H3CheckpointError.invalid("MiniMax-H3-Image requires an audio-free image checkpoint.")
      }
      curve = .nativeImage
    default: curve = nil
    }
    let curved = curve != nil
    let curveWidth = UInt64(curve?.rank ?? 2688)
    guard !root.isEmpty || curved || (fastVariant != nil && pagedAffine && computedRotary) else {
      throw H3CheckpointError.invalid("Rootless H3 requires a supported AdaLN curve.")
    }
    func require(_ suffix: String, _ shape: [UInt64], _ dtypes: Set<String> = ["BF16", "F16"]) throws {
      guard let tensor = tensors[root + suffix], tensor.shape == shape,
        dtypes.contains(tensor.dtype) else {
        throw H3CheckpointError.invalid("Missing or incompatible H3 tensor: \(suffix)")
      }
    }
    let ioBiasTypes: Set<String> = fastVariant == nil ? ["F32"] : ["BF16"]
    try require("video_patch_proj.weight", [5376, 96], curved ? ["F32"] : ["BF16", "F16"])
    try require("video_patch_proj.bias", [5376], ioBiasTypes)
    if curve != .nativeImage {
      try require("audio_patch_proj.weight", [5376, 32], curved ? ["F32"] : ["BF16", "F16"])
      try require("audio_patch_proj.bias", [5376], ioBiasTypes)
    }
    try require("condition_proj.weight", [5376, 5120])
    try require("condition_proj.bias", [5376])
    let videoOutputRows: UInt64 = curve == .nativeImage ? 576 : 96
    try require("final_layer.video_out.weight", [videoOutputRows, 5376], curved ? ["F32"] : ["BF16", "F16"])
    try require("final_layer.video_out.bias", [videoOutputRows], ioBiasTypes)
    if curve != .nativeImage {
      try require("final_layer.audio_out.weight", [32, 5376], curved ? ["F32"] : ["BF16", "F16"])
      try require("final_layer.audio_out.bias", [32], ioBiasTypes)
    }
    try require("final_layer.norm.weight", [5376])
    try require("final_layer.adaln_proj.linear.weight", [10752, curveWidth],
      curve == .nativeImage ? ["F16"] : (curved ? ["F32"] : ["BF16", "F16"]))
    try require("final_layer.adaln_proj.linear.bias", [10752],
      curve == .nativeImage ? ["BF16"] : (curved ? ["F32"] : ["BF16", "F16"]))
    if !curved {
      try require("time_embedder.proj_in.weight", [5376, 256])
      try require("time_embedder.proj_in.bias", [5376], ioBiasTypes)
      try require("time_embedder.proj_out.weight", [2688, 5376])
      try require("time_embedder.proj_out.bias", [2688], ioBiasTypes)
    }
    if !computedRotary { try require("rope.inv_freq", [16], ["F32"]) }
    guard !pagedAffine || curved || fastVariant != nil else { throw H3CheckpointError.invalid("Paged affine H3 requires the FL2VA64 architecture.") }
    try require("token_refiner.final_norm.weight", [5376])
    for index in 0..<2 {
      let base = "token_refiner.blocks.\(index)."
      for name in ["attn.q_norm.weight", "attn.k_norm.weight"] {
        try require(base + name, [128])
      }
      for name in ["norm1.weight", "norm2.weight"] {
        try require(base + name, [5376])
      }
      for (name, shape) in [
        ("attn.qkv_proj.weight", [UInt64(21504), 5376]),
        ("attn.out_proj.weight", [5376, 7168]),
        ("mlp.fc1.weight", [28672, 5376]),
        ("mlp.fc2.weight", [5376, 14336]),
      ] {
        if fastVariant != nil {
          let stem = base + String(name.dropLast(".weight".count))
          try require(base + name, [shape[0], shape[1] / 4], ["U32"])
          try require(stem + ".scales", [shape[0], shape[1] / 64], ["BF16"])
          try require(stem + ".biases", [shape[0], shape[1] / 64], ["BF16"])
        } else { try require(base + name, shape) }
      }
    }

    let projections: [(String, [UInt64])] = [
      ("attn.qkv_proj", [21504, 5376]), ("attn.out_proj", [5376, 7168]),
      ("mlp.fc1", [28672, 5376]), ("mlp.fc2", [5376, 14336]),
      ("adaln_proj.linear", [96768, curveWidth]),
    ]
    var quantized: [String] = []
    for index in 0..<50 {
      let block = "blocks.\(index)."
      for name in ["attn.q_norm.weight", "attn.k_norm.weight"] {
        try require(block + name, [128])
      }
      for name in ["norm1.weight", "norm2.weight"] {
        try require(block + name, [5376])
      }
      try require(block + "adaln_proj.linear.bias", [96768],
        curve == .nativeImage ? ["BF16"] : (curved ? ["F32"] : ["BF16", "F16"]))
      if fastVariant == .vsaV1 {
        try require(block + "attn.gate_compress.weight", [7168, 5376], ["BF16"])
      } else if tensors[root + block + "attn.gate_compress.weight"] != nil {
        throw H3CheckpointError.invalid("A dense H3 checkpoint cannot contain a trained VSA branch.")
      }
      for (name, shape) in projections {
        let base = root + "blocks.\(index)." + name
        guard let weight = tensors[base + ".weight"], weight.shape == ((pagedAffine && weight.dtype == "U32") ? [shape[0], shape[1] / 4] : shape) else {
          throw H3CheckpointError.invalid("Missing or incompatible H3 projection: \(base)")
        }
        switch weight.dtype {
        case "F16" where curve == .nativeImage && name == "adaln_proj.linear": break
        case "BF16" where !curved: break
        case "F16" where !curved: break
        case "BF16" where curved && name != "adaln_proj.linear": break
        case "F32" where curved && name == "adaln_proj.linear": break
        case "U32" where pagedAffine && (name != "adaln_proj.linear" || fastVariant != nil):
          guard tensors[base + ".scales"] == H3TensorInfo(dtype: "BF16", shape: [shape[0], shape[1] / 64]),
            tensors[base + ".biases"] == H3TensorInfo(dtype: "BF16", shape: [shape[0], shape[1] / 64]) else {
            throw H3CheckpointError.invalid("Incomplete paged affine H3 metadata: \(base)")
          }
        case "I8" where curve != .nativeImage:
          guard tensors[base + ".weight_scale"] == H3TensorInfo(dtype: "F32", shape: [shape[0], 1]),
            let marker = tensors[base + ".comfy_quant"], marker.dtype == "U8",
            marker.shape.count == 1, let count = marker.shape.first, (1...4096).contains(count) else {
            throw H3CheckpointError.invalid("Incomplete Comfy INT8 metadata: \(base)")
          }
          quantized.append(base)
        default:
          throw H3CheckpointError.invalid("Unsupported H3 projection dtype: \(base)")
        }
      }
    }
    self.omniVariant = nil
    self.fastVariant = fastVariant
    prefix = root
    self.curve = curve
    blockCount = 50
    quantizedProjections = quantized.count
    quantizedBases = quantized
  }

  /// Only the strict Omni schema validator constructs this intrinsic layout.
  init(validatedOmni variant: H3OmniVariant) {
    omniVariant = variant
    fastVariant = nil
    prefix = ""
    blockCount = 50
    quantizedProjections = 310
    curve = nil
    quantizedBases = []
  }

  public init(url: URL, allowNativeImage: Bool = false) throws {
    if H3CheckpointSource.isPaged(url) {
      self = try H3CheckpointSource.inspect(url).layout
      return
    }
    let identity = try Self.fileIdentity(at: url)
    if let cached = Self.validationCache.lookup(identity) {
      if cached.isNativeImage { try Self.requireNativeImageAdmission(allowNativeImage) }
      self = cached
      return
    }
    try self.init(validatingURL: url, allowNativeImage: allowNativeImage)
    guard try Self.fileIdentity(at: url) == identity else {
      throw H3CheckpointError.invalid("H3 checkpoint changed during validation.")
    }
    Self.validationCache.remember(identity, layout: self)
  }

  private static func requireNativeImageAdmission(_ allowed: Bool) throws {
    guard allowed else { throw H3CheckpointError.invalid("MiniMax-H3-Image requires the native image workflow.") }
  }

  private init(validatingURL url: URL, allowNativeImage: Bool) throws {
    let file = try SafeTensorFile(url: url)
    if file.metadata["modified_from"] == "FastVideo/FastVideo-FastH3-Omni-8-Step-V1"
      || file.tensors["blocks.0.attn.to_gate_compress.weight"] != nil {
      throw H3CheckpointError.invalid("FastH3 Omni requires its dedicated verified source and execution contract.")
    }
    let headers = file.tensors.mapValues { H3TensorInfo(dtype: $0.dtype, shape: $0.shape) }
    try self.init(tensors: headers, allowNativeImage: allowNativeImage)
    if file.tensors["adaln_t_table"] != nil && !isNativeImage {
      guard file.metadata["partition"]?.uppercased() == "FL2VA",
        file.metadata["adaln_curve_grid"] == "1001",
        file.metadata["adaln_curve_rank"] == "64",
        file.metadata["adaln_curve_centered"] == "true" else {
        throw H3CheckpointError.invalid("Unsupported H3 FL2VA AdaLN curve metadata.")
      }
    }
    if isNativeImage {
      guard let configText = file.metadata["config"], let data = configText.data(using: .utf8),
        let config = try JSONSerialization.jsonObject(with: data) as? [String: Any],
        let transformer = config["transformer"] as? [String: Any],
        transformer["pdd_steps"] as? Int == 6,
        let grid = transformer["pdd_sigmas"] as? [Double], grid.count == 7,
        zip(grid, H3ImageLCMSampler.pddSigmas).allSatisfy({ abs($0 - Double($1)) < 1e-6 }) else {
        throw H3CheckpointError.invalid("MiniMax-H3-Image checkpoint needs the released six-head PDD sigma metadata.")
      }
    }
    for base in quantizedBases {
      let name = base + ".comfy_quant"
      let marker: Data = try file.withTensorBytes(named: name,
        range: 0..<file.tensors[name]!.byteCount, access: .buffered) { Data($0) }
      guard let object = try JSONSerialization.jsonObject(with: marker) as? [String: Any],
        object["format"] as? String == "int8_tensorwise",
        Set(object.keys).isSubset(of: ["format", "convrot", "convrot_groupsize"]) else {
        throw H3CheckpointError.invalid("Unsupported Comfy INT8 marker: \(base)")
      }
    }
    try file.checkUnchanged(at: url)
  }
}
