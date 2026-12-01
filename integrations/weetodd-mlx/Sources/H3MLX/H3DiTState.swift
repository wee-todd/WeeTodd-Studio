import Foundation
import MLX

/// Process-local H3 denoiser state for ordinary synchronized AV generation.
public final class H3DiTState {
  public let layout: H3PackedLayout
  private let core: H3WeightedDiTState

  public var backendReport: H3BackendReport { core.backendReport }
  public var isResident: Bool { core.isResident }
  public var residentActivationBytes: Int { core.residentActivationBytes }

  public convenience init(checkpointURL: URL, layout: H3PackedLayout,
    textEmbeddings: MLXArray, timestepTable: [Float],
    projectionMode: H3ProjectionMode = .weightDecoded, transformerWeightCacheGB:Int = 0,
    turboLoRAURL: URL? = nil, turboLoRAStrength: Float = 1,
    additionalLoRAs: [H3LoRAAdapter] = [],
    loRAAdapters: [H3LoRAAdapter]? = nil,
    progress: (Int, Int) -> Void = { _, _ in }) throws {
    try self.init(checkpointURL: checkpointURL, layout: layout,
      textEmbeddings: textEmbeddings, timestepTable: timestepTable,
      blockCount: 50, projectionMode: projectionMode, transformerWeightCacheGB:transformerWeightCacheGB,
      turboLoRAURL: turboLoRAURL, turboLoRAStrength: turboLoRAStrength,
      additionalLoRAs: additionalLoRAs, loRAAdapters: loRAAdapters,
      progress: progress)
  }

  init(checkpointURL: URL, layout: H3PackedLayout,
    textEmbeddings: MLXArray, timestepTable: [Float], blockCount: Int,
    projectionMode: H3ProjectionMode = .weightDecoded, transformerWeightCacheGB:Int = 0,
    allowMPP: Bool = false, experimentalSol: H3SolTaskPolicy? = nil,
    turboLoRAURL: URL? = nil, turboLoRAStrength: Float = 1,
    additionalLoRAs: [H3LoRAAdapter] = [],
    loRAAdapters: [H3LoRAAdapter]? = nil,
    funControl: H3FunControlCondition? = nil,
    vdn:H3VDNSelection? = nil,
    regenerate:H3RegenerateExecutionContext? = nil,
    preparationObserver: H3PreparationObservation.Observer? = nil,
    allowNativeImage: Bool = false,
    progress: (Int, Int) -> Void = { _, _ in }) throws {
    self.layout = layout
    core = try H3WeightedDiTState(checkpointURL: checkpointURL,
      layout: .audiovisual(layout), textEmbeddings: textEmbeddings,
      timestepTable: timestepTable, blockCount: blockCount,
      projectionMode: projectionMode, allowMPP: allowMPP, transformerWeightCacheGB:transformerWeightCacheGB, experimentalSol:experimentalSol, turboLoRAURL: turboLoRAURL,
      turboLoRAStrength: turboLoRAStrength,
      additionalLoRAs: additionalLoRAs, loRAAdapters: loRAAdapters, funControl: funControl,vdn:vdn,regenerate:regenerate,
      preparationObserver: preparationObserver, allowNativeImage: allowNativeImage, progress: progress)
  }

  public func predict(videoLatents: MLXArray, audioLatents: MLXArray,
    timestepIndices: [Int32], progress: (Int, Int) -> Void = { _, _ in }) throws
    -> H3FinalLayer.Output {
    try core.predict(videoLatents: videoLatents, audioLatents: audioLatents,
      timestepIndices: timestepIndices, progress: progress)
  }

  public func unload() { core.unload() }
  func unloadAndReport() -> H3BackendReport {
    core.unload()
    return core.backendReport
  }
}

/// Reference-conditioned H3 shares the same weighted transformer stage.
public final class H3ReferenceDiTState: H3ReferenceVelocityPredictor {
  /// The shared reference stage owns its weights until the operation completes,
  /// and releases them on success, downstream failure or cancellation.
  static func withStage<T>(_ make: () throws -> H3ReferenceDiTState,
    operation: (H3ReferenceDiTState) throws -> T) rethrows -> T {
    let state = try make()
    defer { state.unload() }
    return try operation(state)
  }

  public let layout: H3ReferenceLayout
  private let core: H3WeightedDiTState

  public var backendReport: H3BackendReport { core.backendReport }
  public var isResident: Bool { core.isResident }
  public var residentActivationBytes: Int { core.residentActivationBytes }
  var nativeEvaluationCount: Int { core.nativeEvaluationCount }
  var nativeKernelSeconds: Double { core.nativeKernelSeconds }
  var nativeBridgeSeconds: Double { core.nativeBridgeSeconds }
  var nativeTransferAndManagementSeconds: Double { core.nativeTransferAndManagementSeconds }
  var nativeChildReaped: Bool { core.nativeChildReaped }

  public convenience init(checkpointURL: URL, layout: H3ReferenceLayout,
    textEmbeddings: MLXArray, timestepTable: [Float],
    projectionMode: H3ProjectionMode = .weightDecoded, transformerWeightCacheGB:Int = 0,
    turboLoRAURL: URL? = nil, turboLoRAStrength: Float = 1,
    additionalLoRAs: [H3LoRAAdapter] = [],
    loRAAdapters: [H3LoRAAdapter]? = nil,
    progress: (Int, Int) -> Void = { _, _ in }) throws {
    try self.init(checkpointURL: checkpointURL, layout: layout,
      textEmbeddings: textEmbeddings, timestepTable: timestepTable,
      blockCount: 50, projectionMode: projectionMode, transformerWeightCacheGB:transformerWeightCacheGB,
      turboLoRAURL: turboLoRAURL, turboLoRAStrength: turboLoRAStrength,
      additionalLoRAs: additionalLoRAs, loRAAdapters: loRAAdapters,
      progress: progress)
  }

  init(checkpointURL: URL, layout: H3ReferenceLayout,
    textEmbeddings: MLXArray, timestepTable: [Float], blockCount: Int, omni: H3OmniRunner.Context? = nil,
    projectionMode: H3ProjectionMode = .weightDecoded, transformerWeightCacheGB:Int = 0,
    allowMPP: Bool = false, nativeWorkerURL: URL? = nil,
    experimentalSol: H3SolTaskPolicy? = nil,
    turboLoRAURL: URL? = nil, turboLoRAStrength: Float = 1,
    additionalLoRAs: [H3LoRAAdapter] = [],
    loRAAdapters: [H3LoRAAdapter]? = nil,
    allowNativeImage: Bool = false,
    progress: (Int, Int) -> Void = { _, _ in }) throws {
    self.layout = layout
    core = try H3WeightedDiTState(checkpointURL: checkpointURL,
      layout: .references(layout), textEmbeddings: textEmbeddings,
      timestepTable: timestepTable, blockCount: blockCount, omni: omni,
      projectionMode: projectionMode, allowMPP: allowMPP, nativeWorkerURL: nativeWorkerURL, transformerWeightCacheGB:transformerWeightCacheGB,
      experimentalSol: experimentalSol, turboLoRAURL: turboLoRAURL,
      turboLoRAStrength: turboLoRAStrength,
      additionalLoRAs: additionalLoRAs, loRAAdapters: loRAAdapters,
      allowNativeImage: allowNativeImage, progress: progress)
  }

  public func predict(videoLatents: MLXArray, audioLatents: MLXArray,
    timestepIndices: [Int32], progress: (Int, Int) -> Void = { _, _ in }) throws
    -> H3FinalLayer.Output {
    try core.predict(videoLatents: videoLatents, audioLatents: audioLatents,
      timestepIndices: timestepIndices, progress: progress)
  }

  public func unload() { core.unload() }
  func unloadAndReport() -> H3BackendReport {
    core.unload()
    return core.backendReport
  }
}
