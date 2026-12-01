import Foundation
import MLX

/// Admission for expanded native stills. Estimates include all retained row owners, the
/// largest unfused SDPA fallback window and decoder/PNG staging. No canvas is resized.
struct H3ImageMemoryPlan {
  static let denseRowLimit = 40_000
  let estimatedBytes: Int
  let largestBufferBytes: Int

  init(rows: Int, geometry: H3Geometry) throws {
    guard geometry.stillImageMode == .nativeImage,
      (geometry.videoRows...geometry.maximumPackedRows).contains(rows) else {
      throw H3CheckpointError.invalid("Invalid native image packed rows.")
    }
    let pixels = geometry.width * geometry.height
    let grouped = rows > Self.denseRowLimit
    let heads = try H3RegenerateAttention.preferredHeadGroupSize(rows: rows, heads: 56, headWidth: 128)
    let fullHidden = rows * 5376 * 2
    let qkvBuffer = grouped ? max(8192 * 21504 * 2, rows * heads * 128 * 2) : rows * 21504 * 2
    let scoreWindow = grouped ? rows * heads * 256 * 4 : 0
    let feedBuffer = (rows >= 16_384 ? 8192 : rows) * 28672 * 2
    largestBufferBytes = max(fullHidden, qkvBuffer, feedBuffer, scoreWindow, pixels * 3 * 4)
    // Twelve live hidden-width owners plus Q/K/V, weight and allocator workspace.
    // The VAE tiles, blended strips, full RGB result and PNG encoder form a separate stage.
    let sampler = rows * ((12 * 5376 + 3 * 7168) * 2) + scoreWindow + 8 * 1024 * 1024 * 1024
    let decoder = pixels * 64 + 3 * 1024 * 1024 * 1024
    estimatedBytes = max(sampler, decoder)
  }

  func validate(workingSet: Int, available: Int, maxBuffer: Int) throws {
    let gib = Double(1024 * 1024 * 1024)
    guard estimatedBytes <= min(workingSet, available), largestBufferBytes <= maxBuffer else {
      throw H3CheckpointError.invalid(String(format:
        "This native canvas needs an estimated %.1f GiB and a %.1f GiB Metal buffer. Currently available %.1f GiB, Metal working set %.1f GiB, largest buffer %.1f GiB.",
        Double(estimatedBytes) / gib, Double(largestBufferBytes) / gib, Double(available) / gib,
        Double(workingSet) / gib, Double(maxBuffer) / gib))
    }
  }

  @discardableResult
  static func checkDevice(rows: Int, geometry: H3Geometry) throws -> Self? {
    // Existing production-size images retain their ordinary memory policy.
    guard rows > denseRowLimit || geometry.width * geometry.height > 20_000_000 else { return nil }
    let plan = try Self(rows: rows, geometry: geometry)
    let gpu = GPU.deviceInfo()
    try plan.validate(workingSet: Int(gpu.maxRecommendedWorkingSetSize),
      available: H3TransformerCachePlan.availableMemory(), maxBuffer: gpu.maxBufferSize)
    return plan
  }
}
