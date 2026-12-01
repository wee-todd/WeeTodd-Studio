import Foundation
import MLX
import MLXNN
import TensorIO

/// H3's shared final modulation and separate FP32 velocity heads.
public enum H3FinalLayer {
  /// Internal retained NNC admission. Ordinary MLX execution keeps its BF16 residual policy.
  enum ResidualPrecision: Sendable {
    case bfloat16
    case float32

    var dtype: DType {
      switch self {
      case .bfloat16: return .bfloat16
      case .float32: return .float32
      }
    }
  }

  public struct Output {
    public let video: MLXArray
    public let audio: MLXArray
    public init(video: MLXArray, audio: MLXArray) {
      self.video = video
      self.audio = audio
    }
  }

  public static func evaluate(checkpointURL: URL, input: MLXArray,
    timeEmbeddings: MLXArray, timestepIndices: MLXArray,
    videoIndices: MLXArray, audioIndices: MLXArray) throws -> Output {
    try evaluate(checkpointURL: checkpointURL, input: input,
      timeEmbeddings: timeEmbeddings, timestepIndices: timestepIndices,
      videoIndices: videoIndices, audioIndices: audioIndices,
      observe: { _, _ in })
  }

  static func evaluate(checkpointURL: URL, input: MLXArray,
    timeEmbeddings: MLXArray, timestepIndices: MLXArray,
    videoIndices: MLXArray, audioIndices: MLXArray,
    maximumRows: Int = 40_000, residualPrecision: ResidualPrecision = .bfloat16,
    imageSigma: Float? = nil, imageNextSigma: Float? = nil,
    lora: (any H3LoRAApplying)? = nil, loraInput: MLXArray? = nil,
    observe: (String, MLXArray) throws -> Void) throws -> Output {
    guard input.ndim == 3, input.shape[0] == 1,
      [40_000,64_000,H3Geometry.maximumImagePackedRows,H3RegenerateAdmission.maximumPackedRows].contains(maximumRows), (1...maximumRows).contains(input.shape[1]), input.shape[2] == 5376,
      input.dtype == residualPrecision.dtype, timeEmbeddings.ndim == 2,
      (1...128).contains(timeEmbeddings.shape[0]),
      [8, 64, 2688].contains(timeEmbeddings.shape[1]),
      timeEmbeddings.dtype.isFloatingPoint,
      timestepIndices.shape == [input.shape[1]],
      timestepIndices.dtype == .int32,
      videoIndices.ndim == 1, videoIndices.dtype == .int32,
      audioIndices.ndim == 1, audioIndices.dtype == .int32 else {
      throw H3CheckpointError.invalid("Invalid H3 final layer inputs.")
    }
    let timesteps = timestepIndices.asArray(Int32.self)
    let videos = videoIndices.asArray(Int32.self)
    let audios = audioIndices.asArray(Int32.self)
    guard timesteps.allSatisfy({ (0..<timeEmbeddings.shape[0]).contains(Int($0)) }),
      videos.allSatisfy({ (0..<input.shape[1]).contains(Int($0)) }),
      audios.allSatisfy({ (0..<input.shape[1]).contains(Int($0)) }) else {
      throw H3CheckpointError.invalid("H3 final output index exceeds packed rows.")
    }
    try Task.checkCancellation()
    let layout = try H3CheckpointLayout(url: checkpointURL, allowNativeImage: true)
    guard timeEmbeddings.shape[1] == (layout.curveRank ?? 2688) else {
      throw H3CheckpointError.invalid("H3 final AdaLN coordinates differ from the checkpoint.")
    }
    let tensorURL = try H3CheckpointSource.fileURL(checkpointURL)
    let file = try SafeTensorFile(url: tensorURL)
    defer {
      Stream.gpu.synchronize()
      Memory.clearCache()
    }
    let prefix = layout.prefix + "final_layer."
    func read(_ suffix: String, shape: [Int], dtype: String) throws -> MLXArray {
      let name = prefix + suffix
      guard let descriptor = file.tensors[name], descriptor.dtype == dtype,
        descriptor.shape == shape.map(UInt64.init) else {
        throw H3CheckpointError.invalid("Missing H3 final layer tensor: \(suffix)")
      }
      let value = try file.withTensorBytes(named: name) { bytes in
        dtype == "F32"
          ? MLXArray(bytes, shape, type: Float.self)
          : MLXArray(bytes, shape, type: UInt16.self).view(dtype: dtype == "F16" ? .float16 : .bfloat16)
      }
      eval(value)
      return value
    }
    let modWeight = try read("adaln_proj.linear.weight",
      shape: [10752, layout.curveRank ?? 2688],
      dtype: layout.isNativeImage ? "F16" : (layout.curveRank == nil ? "BF16" : "F32")).asType(layout.curveRank == nil ? .bfloat16 : .float32)
    let modBias = try read("adaln_proj.linear.bias",
      shape: [10752], dtype: layout.isNativeImage ? "BF16" : (layout.curveRank == nil ? "BF16" : "F32")).asType(layout.curveRank == nil ? .bfloat16 : .float32)
    let activated = layout.curveRank == nil
      ? silu(timeEmbeddings.asType(.float32)).asType(.bfloat16)
      : timeEmbeddings.asType(.float32)
    let baseModulation = addMM(modBias, activated, modWeight.T)
    let modulation = try lora?.apply(base: baseModulation, input: loraInput ?? activated,
      target: "diffusion_model.final_layer.adaln_proj.linear", reorderQKV: false) ?? baseModulation
    eval(modulation)
    try observe("modulation", modulation)
    if layout.isNativeImage {
      guard let imageSigma, let imageNextSigma, !videos.isEmpty, audios.isEmpty else {
        throw H3CheckpointError.invalid("Image PDD heads require the active sigma interval and zero audio rows.")
      }
      let bank = try read("video_out.weight", shape: [576,5376], dtype: "F32").reshaped([6,96,5376])
      let biases = try read("video_out.bias", shape: [576], dtype: "F32").reshaped([6,96])
      let head = try H3ImagePDDHead.combine(weight: bank, bias: biases,
        sigmas: H3ImageLCMSampler.pddSigmas, sigma: imageSigma, nextSigma: imageNextSigma)
      let normWeight = try read("norm.weight", shape: [5376], dtype: "BF16")
      // Limit the FP32 residual promotion and gathered scale/shift to one row window.
      var parts: [MLXArray] = []
      for start in stride(from: 0, to: videos.count, by: 8192) {
        try Task.checkCancellation()
        let selected = videoIndices[start..<min(start + 8192, videos.count)]
        let times = take(timestepIndices, selected, axis: 0)
        let normalized = modulatedNormalization(input: take(input, selected, axis: 1), normWeight: normWeight,
          shift: take(modulation[0..., 0..<5376], times, axis: 0),
          scale: take(modulation[0..., 5376..<10752], times, axis: 0))
        let part = addMM(head.bias, normalized.asType(.float32), head.weight.T)
        eval(part)
        parts.append(part)
      }
      let video = concatenated(parts, axis: 1)
      let audio = MLXArray.zeros([1,0,32], dtype: .float32)
      eval(video)
      try file.checkUnchanged(at: tensorURL)
      try Task.checkCancellation()
      return Output(video:video,audio:audio)
    }
    let shift = take(modulation[0..<timeEmbeddings.shape[0], 0..<5376],
      timestepIndices, axis: 0)
    let scale = take(modulation[0..<timeEmbeddings.shape[0], 5376..<10752],
      timestepIndices, axis: 0)
    let normWeight = try read("norm.weight", shape: [5376], dtype: "BF16")
    let normalized = modulatedNormalization(input: input,
      normWeight: normWeight, shift: shift, scale: scale)
    eval(normalized)
    try observe("normalized", normalized)
    func outputHead(_ suffix: String, rows: Int) throws -> MLXArray {
      let weight = try read(suffix + ".weight", shape: [rows, 5376],
        dtype: layout.curveRank == nil ? "BF16" : "F32").asType(.float32)
      let bias = try read(suffix + ".bias", shape: [rows], dtype: layout.fastVariant == nil ? "F32" : "BF16").asType(.float32)
      let projected = addMM(bias, normalized.asType(.float32), weight.T)
      eval(projected)
      return projected
    }
    let video = try outputHead("video_out", rows: 96)
    let audio = try outputHead("audio_out", rows: 32)
    let result = Output(video: take(video, videoIndices, axis: 1),
      audio: take(audio, audioIndices, axis: 1))
    eval(result.video, result.audio)
    try file.checkUnchanged(at: tensorURL)
    try H3CheckpointSource.checkUnchanged(checkpointURL)
    try Task.checkCancellation()
    return result
  }

  static func evaluateOmni(source: H3OmniCheckpoint, input: MLXArray,
    timeEmbeddings: MLXArray, timestepIndices: MLXArray,
    videoIndices: MLXArray, audioIndices: MLXArray,
    plan: H3PDDPlan, step: Int) throws -> Output {
    try source.withParameters { scope in
      let activated = silu(timeEmbeddings.asType(.float32)).asType(.bfloat16)
      let modulation = try scope.project("final_layer.adaln_proj.linear",input:activated)
        + scope.read("final_layer.adaln_proj.linear.bias")
      let shift = take(modulation[0..<timeEmbeddings.shape[0],0..<5376],timestepIndices,axis:0)
      let scale = take(modulation[0..<timeEmbeddings.shape[0],5376..<10752],timestepIndices,axis:0)
      let normalized = try modulatedNormalization(input:input,
        normWeight:scope.read("final_layer.norm.weight"),shift:shift,scale:scale)
      func head(_ name:String, _ modality:H3PDDPlan.Modality, _ indices:MLXArray) throws -> MLXArray {
        // Output-head banks are an FP32 runtime island despite BF16 checkpoint storage.
        // Promote before fusion so its source-dtype preservation cannot round fused parameters.
        let parameters = try H3PDDHeadFusion.fuse(weight:scope.read("final_layer." + name + ".weight").asType(.float32),
          bias:scope.read("final_layer." + name + ".bias").asType(.float32),plan:plan,step:step,modality:modality)
        return addMM(parameters.bias!.asType(.float32),take(normalized,indices,axis:1).asType(.float32),parameters.weight.asType(.float32).T)
      }
      let output = try Output(video:head("video_out",.video,videoIndices),audio:head("audio_out",.audio,audioIndices))
      eval(output.video,output.audio)
      return output
    }
  }

  /// Python's retained NNC path leaves x in FP32 through FinalLayer.norm_out. MLX promotes
  /// the BF16 norm weight to x's FP32 dtype. Modulation stays in its original dtype; there
  /// is no FP16/BF16 residual cast before RMS normalization or before the FP32 heads.
  static func modulatedNormalization(input: MLXArray, normWeight: MLXArray,
    shift: MLXArray, scale: MLXArray) -> MLXArray {
    MLXFast.rmsNorm(input, weight: normWeight, eps: 1e-5) * (1 + scale) + shift
  }
}
