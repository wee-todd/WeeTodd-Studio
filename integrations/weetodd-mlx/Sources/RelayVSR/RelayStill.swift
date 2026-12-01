import CoreGraphics
import Foundation
import ImageIO
import InferenceContracts
import InferenceMedia
import Metal
import MLX

/// A single RelayVSR keyframe, reconstructed with its own endpoint at both ends.
public enum RelayStill {
  struct Source {
    let image: CGImageSource
    let geometry: RelayGeometry
    let maxSide: Int

    init(_ url: URL, scale: NativeRelayVSRScale = .x2) throws {
      let settings = [kCGImageSourceShouldCache: false] as CFDictionary
      guard let image = CGImageSourceCreateWithURL(url as CFURL, settings),
        CGImageSourceGetCount(image) == 1,
        let props = CGImageSourceCopyPropertiesAtIndex(image, 0, settings) as? [CFString: Any],
        let w = props[kCGImagePropertyPixelWidth] as? Int,
        let h = props[kCGImagePropertyPixelHeight] as? Int else {
        throw RelayVSRError.invalid("Select a single decodable still image for the reference.")
      }
      let orientation = props[kCGImagePropertyOrientation] as? Int ?? 1
      let swap = (5...8).contains(orientation)
      geometry = try RelayGeometry(width: swap ? h : w, height: swap ? w : h, scale: scale)
      self.image = image
      maxSide = max(w, h)
    }

    func pixels() throws -> MLXArray { geometry.prepare(try rgb()) }

    func rgb() throws -> MLXArray {
      let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: maxSide]
      guard let cg = CGImageSourceCreateThumbnailAtIndex(image, 0, options as CFDictionary),
        cg.width == geometry.width, cg.height == geometry.height,
        let space = CGColorSpace(name: CGColorSpace.sRGB) else {
        throw RelayVSRError.invalid("Could not decode the reference at its oriented source dimensions.")
      }
      var bytes = Data(count: cg.width * cg.height * 4)
      try bytes.withUnsafeMutableBytes { raw in
        guard let context = CGContext(data: raw.baseAddress, width: cg.width, height: cg.height,
          bitsPerComponent: 8, bytesPerRow: cg.width * 4, space: space,
          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue) else {
          throw RelayVSRError.invalid("Could not allocate the reference RGB image.")
        }
        let bounds = CGRect(x: 0, y: 0, width: cg.width, height: cg.height)
        context.setFillColor(CGColor(gray: 1, alpha: 1))
        context.fill(bounds)
        context.draw(cg, in: bounds)
      }
      return MLXArray(bytes, [cg.height, cg.width, 4], dtype: .uint8)[0..., 0..., 0..<3]
    }
  }

  public struct Admission: Codable, Sendable {
    public let scale: Int, sourceWidth: Int, sourceHeight: Int, outputWidth: Int, outputHeight: Int
    public let tileWidth: Int, tileHeight: Int, tileCount: Int, contextMargin: Int, cropX: Int, cropY: Int
    public let estimatedBytes: UInt64
  }

  public static func process(input: URL, output: URL, models: URL, preflight: Bool,
    onWait: @Sendable () -> Void = {}) throws -> RelayMovie.Admission {
    let plan = try finish(input: input, output: output, models: models, preflight: preflight, onWait: onWait)
    return .init(scale: plan.scale, outputWidth: plan.outputWidth, outputHeight: plan.outputHeight,
      estimatedBytes: plan.estimatedBytes)
  }

  public static func finish(input: URL, output: URL, models: URL, preflight: Bool,
    scale: NativeRelayVSRScale = .x2, width: Int? = nil, height: Int? = nil, seed: UInt64 = 42,
    onWait: @Sendable () -> Void = {}, progress: @Sendable (String) -> Void = { _ in }) throws -> Admission {
    let source = try Source(input, scale: scale), g = source.geometry
    let fm = FileManager.default, parent = output.deletingLastPathComponent()
    guard output.pathExtension.lowercased() == "png", !fm.fileExists(atPath: output.path),
      try parent.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else {
      throw RelayVSRError.invalid("Choose a new PNG in an existing output folder.")
    }
    let folder = try RelayMovie.validateModels(models, scale: scale)
    let plan = try RelayStillPlan(source: g, width: width, height: height)
    let tile = plan.tileGeometry
    var options = RelayMovieOptions(seed: seed, frameLimit: 1)
    options.scale = scale
    guard let device = MTLCreateSystemDefaultDevice() else { throw RelayVSRError.invalid("RelayVSR requires Metal.") }
    try RelayMemoryPlan.validate(geometry: tile, options: options, budget: device.recommendedMaxWorkingSetSize)
    let admission = Admission(scale: scale.rawValue, sourceWidth: g.width, sourceHeight: g.height,
      outputWidth: plan.width, outputHeight: plan.height, tileWidth: tile.width, tileHeight: tile.height,
      tileCount: plan.tiles.count, contextMargin: plan.margin, cropX: plan.cropX, cropY: plan.cropY,
      estimatedBytes: RelayMemoryPlan.estimatedBytes(geometry: tile, options: options))
    if preflight { return admission }
    let lease = try NativeInferenceLease.acquire(onWait: onWait)
    defer { Memory.clearCache(); lease.release() }
    let scratch = parent.appendingPathComponent(".relay-still-" + UUID().uuidString, isDirectory: true)
    try fm.createDirectory(at: scratch, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer { try? fm.removeItem(at: scratch) }
    let raw = try source.rgb()
    func inputTile(_ index: Int) -> MLXArray {
      let (x, y) = plan.tiles[index]
      return tile.prepare(raw[y.origin..<(y.origin + y.count), x.origin..<(x.origin + x.count), 0...])
    }
    func latentURL(_ index: Int) -> URL { scratch.appendingPathComponent("tile-\(index).safetensors") }
    // Every tile is an independent still. Preserve only evaluated endpoint latents between weighted stages.
    try autoreleasepool {
      let wan = try RelayWan(weights: folder.appendingPathComponent(scale.checkpointNames[0]),
        geometry: tile, steps: options.steps, seed: seed)
      for i in plan.tiles.indices {
        try Task.checkCancellation()
        progress("RelayVSR · reconstructing tile \(i + 1) of \(plan.tiles.count)")
        try autoreleasepool {
          let endpoint = try wan.keyframe(inputTile(i), independentTile: i)
          try save(arrays: ["latent": endpoint], url: latentURL(i))
        }
      }
    }
    Memory.clearCache()
    try Task.checkCancellation()
    var bytes = Data(count: plan.width * plan.height * 3)
    try autoreleasepool {
      let flash = try RelayFlash(weights: folder.appendingPathComponent(scale.checkpointNames[1]), geometry: tile)
      for i in plan.tiles.indices {
        try Task.checkCancellation()
        progress("RelayVSR · decoding tile \(i + 1) of \(plan.tiles.count)")
        try autoreleasepool {
          guard let latent = try loadArrays(url: latentURL(i))["latent"] else {
            throw RelayVSRError.invalid("Missing the reconstructed RelayVSR tile.")
          }
          flash.beginWindow()
          let endpoint = try flash.prepareEndpoint(latent)
          let prediction = try flash.frame(inputTile(i), start: endpoint, end: endpoint, detail: options.detail)
          let rgb = prediction[0..<tile.outputHeight, 0..<tile.outputWidth, 0..<3]
          guard all(isFinite(rgb)).item(Bool.self) else { throw RelayVSRError.invalid("Nonfinite RelayVSR image.") }
          let data = clip((rgb + 1) * 127.5 + 0.5, min: 0, max: 255).asType(.uint8).asData(access: .copy).data
          plan.copyCore(data, tile: i, into: &bytes)
        }
        try fm.removeItem(at: latentURL(i))
      }
    }
    Memory.clearCache()
    let temporary = scratch.appendingPathComponent("finished.png")
    try Task.checkCancellation()
    try MediaOutput.writeRGB8PNG(bytes, width: plan.width, height: plan.height, to: temporary)
    try Task.checkCancellation()
    try fm.moveItem(at: temporary, to: output)
    return admission
  }
}
