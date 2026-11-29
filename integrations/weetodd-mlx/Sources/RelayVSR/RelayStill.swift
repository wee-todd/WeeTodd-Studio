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

    init(_ url: URL) throws {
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
      geometry = try RelayGeometry(width: swap ? h : w, height: swap ? w : h)
      self.image = image
      maxSide = max(w, h)
    }

    func pixels() throws -> MLXArray {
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
      return geometry.prepare(MLXArray(bytes, [cg.height, cg.width, 4], dtype: .uint8)[0..., 0..., 0..<3])
    }
  }

  public static func process(input: URL, output: URL, models: URL, preflight: Bool,
    onWait: @Sendable () -> Void = {}) throws -> RelayMovie.Admission {
    let source = try Source(input), g = source.geometry
    let fm = FileManager.default, parent = output.deletingLastPathComponent()
    guard output.pathExtension.lowercased() == "png", !fm.fileExists(atPath: output.path),
      try parent.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else {
      throw RelayVSRError.invalid("Choose a new PNG in an existing output folder.")
    }
    let folder = try RelayMovie.validateModels(models, scale: .x2)
    let options = RelayMovieOptions(frameLimit: 1)
    guard let device = MTLCreateSystemDefaultDevice() else { throw RelayVSRError.invalid("RelayVSR requires Metal.") }
    try RelayMemoryPlan.validate(geometry: g, options: options, budget: device.recommendedMaxWorkingSetSize)
    let admission = RelayMovie.Admission(scale: 2, outputWidth: g.outputWidth, outputHeight: g.outputHeight,
      estimatedBytes: RelayMemoryPlan.estimatedBytes(geometry: g, options: options))
    if preflight { return admission }
    let lease = try NativeInferenceLease.acquire(onWait: onWait)
    defer { lease.release() }
    let input = try source.pixels()
    let flash = try RelayFlash(weights: folder.appendingPathComponent(g.scale.checkpointNames[1]), geometry: g)
    let endpoint = try autoreleasepool {
      let wan = try RelayWan(weights: folder.appendingPathComponent(g.scale.checkpointNames[0]), geometry: g,
        steps: options.steps, seed: options.seed)
      return try flash.prepareEndpoint(wan.keyframe(input))
    }
    try Task.checkCancellation()
    flash.beginWindow()
    let prediction = try flash.frame(input, start: endpoint, end: endpoint, detail: options.detail)
    let rgb = prediction[0..<g.outputHeight, 0..<g.outputWidth, 0..<3]
    guard all(isFinite(rgb)).item(Bool.self) else { throw RelayVSRError.invalid("Nonfinite RelayVSR image.") }
    let data = clip((rgb + 1) * 127.5 + 0.5, min: 0, max: 255).asType(.uint8).asData(access: .copy).data
    let temporary = parent.appendingPathComponent(".relay-reference-\(UUID().uuidString).png")
    defer { try? fm.removeItem(at: temporary) }
    try MediaOutput.writeRGB8PNG(data, width: g.outputWidth, height: g.outputHeight, to: temporary)
    try Task.checkCancellation()
    try fm.moveItem(at: temporary, to: output)
    return admission
  }
}
