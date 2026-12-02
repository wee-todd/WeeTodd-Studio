import CoreGraphics
import Foundation
import ImageIO
import libwebp

public enum GeneratedStillFormat: String, CaseIterable, Codable, Sendable {
  case quality100, lossless, png

  public static let preference = "weetodd.generatedStillFormat"
  public static var preferred: Self {
    UserDefaults.standard.string(forKey: preference).flatMap(Self.init(rawValue:)) ?? .quality100
  }

  public var label: String {
    switch self {
    case .quality100: "WebP · quality 100"
    case .lossless: "WebP · lossless"
    case .png: "PNG"
    }
  }
}

// The worker still publishes and validates its native receipt. Only completed takes
// enter the project library. Failed exports retain the worker's recoverable original.
public struct GeneratedStillTake {
  public let directory: URL
  public let format: GeneratedStillFormat
  public var worker: URL { directory.appendingPathComponent("worker", isDirectory: true) }

  public init(directory: URL, format: GeneratedStillFormat = .preferred) throws {
    self.directory = directory
    self.format = format
    let manager = FileManager.default
    try manager.createDirectory(at: directory.deletingLastPathComponent(), withIntermediateDirectories: true)
    try manager.createDirectory(at: directory, withIntermediateDirectories: false)
  }

  public func publish(_ source: URL, width: Int, height: Int, result: Data) throws -> URL {
    try publish(source, width: width, height: height, result: result, finish: nil)
  }

  func publish(_ source: URL, width: Int, height: Int, result: Data, finish: [String: Any]?) throws -> URL {
    let manager = FileManager.default
    let input = source.standardizedFileURL.resolvingSymlinksInPath()
    let owned = worker.standardizedFileURL.resolvingSymlinksInPath()
    guard owned.deletingLastPathComponent().path == directory.standardizedFileURL.resolvingSymlinksInPath().path,
      input.path.hasPrefix(owned.path + "/"),
      let imageSource = CGImageSourceCreateWithURL(input as CFURL, nil),
      CGImageSourceGetType(imageSource) as String? == "public.png", CGImageSourceGetCount(imageSource) == 1,
      let props = CGImageSourceCopyPropertiesAtIndex(imageSource, 0, nil) as? [String: Any],
      props[kCGImagePropertyPixelWidth as String] as? Int == width,
      props[kCGImagePropertyPixelHeight as String] as? Int == height,
      let render = try JSONSerialization.jsonObject(with: result) as? [String: Any] else {
      throw StudioError.invalid("The generated image does not match this take.")
    }
    let final = directory.appendingPathComponent("still", isDirectory: true)
    let staging = directory.appendingPathComponent(".publish-" + UUID().uuidString, isDirectory: true)
    try manager.createDirectory(at: staging, withIntermediateDirectories: false)
    defer { try? manager.removeItem(at: staging) }
    let pixels = try format == .png ? nil : encodedWebP(imageSource, properties: props)
    let name = pixels == nil ? "image.png" : "image.webp"
    let file = staging.appendingPathComponent(name)
    if let pixels { try pixels.write(to: file, options: .withoutOverwriting) }
    else { try manager.copyItem(at: input, to: file) }
    let published = final.appendingPathComponent(name)
    let digest = try NativeHeadlessJob.fileHash(file)
    var receipt: [String: Any] = ["schema": "weetodd-generated-still-v1", "render": render]
    var asset = render["asset"] as? [String: Any] ?? [:]
    asset["path"] = published.path; asset["width"] = width; asset["height"] = height
    receipt["finish"] = finish
    receipt["asset"] = asset
    receipt["imagePath"] = published.path; receipt["imageSHA256"] = digest
    receipt["receiptPath"] = final.appendingPathComponent("receipt.json").path
    receipt["storageFormat"] = (pixels == nil ? GeneratedStillFormat.png : format).rawValue
    if let sourceHash = finish?["inputSHA256"] as? String { receipt["workerImageSHA256"] = sourceHash }
    else { receipt["workerImageSHA256"] = try NativeHeadlessJob.fileHash(input) }
    try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
      .write(to: staging.appendingPathComponent("receipt.json"), options: .withoutOverwriting)
    try manager.moveItem(at: staging, to: final)
    if finish != nil { try? manager.removeItem(at: input) }
    else { try? manager.removeItem(at: worker) }
    return published
  }

  // Generated stills are normally 8-bit RGB(A). Preserve the original PNG for
  // deep color, non-upright orientation or pixel layouts requiring conversion.
  private func encodedWebP(_ source: CGImageSource, properties: [String: Any]) throws -> Data? {
    guard let w = properties[kCGImagePropertyPixelWidth as String] as? Int, w <= WEBP_MAX_DIMENSION,
      let h = properties[kCGImagePropertyPixelHeight as String] as? Int, h <= WEBP_MAX_DIMENSION,
      (properties[kCGImagePropertyOrientation as String] as? Int ?? 1) == 1,
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
    return try Self.encodedWebP(image, format: format)
  }

  /// Export a still in its RGB profile. Explicit exports can normalize unusual pixel layouts
  /// to WebP's eight-bit format; the project publisher keeps those originals as PNG.
  public static func exportWebP(_ image: CGImage) throws -> Data {
    guard image.width <= WEBP_MAX_DIMENSION, image.height <= WEBP_MAX_DIMENSION else {
      throw StudioError.invalid("WebP supports images up to 16,383 pixels on each side.")
    }
    if let encoded = try encodedWebP(image, format: .lossless) { return encoded }
    let colorSpace = image.colorSpace?.model == .rgb ? image.colorSpace : CGColorSpace(name: CGColorSpace.sRGB)
    let stride = image.width * 4
    guard let colorSpace, let context = CGContext(data: nil, width: image.width, height: image.height,
      bitsPerComponent: 8, bytesPerRow: stride, space: colorSpace,
      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
      let buffer = context.data else { throw StudioError.invalid("Could not prepare RGB pixels for WebP.") }
    context.setBlendMode(.copy)
    context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    let bytes = buffer.assumingMemoryBound(to: UInt8.self)
    for pixel in 0..<(image.width * image.height) {
      let offset = pixel * 4, alpha = Int(bytes[offset + 3])
      if alpha > 0 && alpha < 255 {
        for channel in offset..<(offset + 3) {
          bytes[channel] = UInt8(clamping: (Int(bytes[channel]) * 255 + alpha / 2) / alpha)
        }
      }
    }
    let data = Data(bytesNoCopy: buffer, count: stride * image.height, deallocator: .none)
    return try withExtendedLifetime(context) {
      guard let provider = CGDataProvider(data: data as CFData),
        let rgb = CGImage(width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 32,
          bytesPerRow: stride, space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
          provider: provider, decode: nil, shouldInterpolate: false, intent: image.renderingIntent),
        let encoded = try encodedWebP(rgb, format: .lossless) else {
        throw StudioError.invalid("Could not encode the converted RGB pixels as WebP.")
      }
      return encoded
    }
  }

  private static func encodedWebP(_ image: CGImage, format: GeneratedStillFormat) throws -> Data? {
    let w = image.width, h = image.height
    guard image.bitsPerComponent == 8, image.colorSpace?.model == .rgb,
      image.bitmapInfo.intersection(.byteOrderMask) != .byteOrder32Little,
      let backing = image.dataProvider?.data, let bytes = CFDataGetBytePtr(backing),
      CFDataGetLength(backing) >= image.bytesPerRow * h else { return nil }

    var config = WebPConfig(), picture = WebPPicture()
    guard WebPConfigInit(&config) == 1, WebPPictureInit(&picture) == 1 else {
      throw StudioError.invalid("Could not initialize the WebP encoder.")
    }
    defer { WebPPictureFree(&picture) }
    config.lossless = format == .lossless ? 1 : 0
    config.quality = format == .lossless ? 75 : 100
    config.method = 6; config.exact = 1; config.use_sharp_yuv = 1; config.thread_level = 1
    picture.use_argb = 1; picture.width = Int32(w); picture.height = Int32(h)
    let stride = Int32(image.bytesPerRow)
    let imported: Int32 = withExtendedLifetime(backing) {
      switch (image.bitsPerPixel, image.alphaInfo) {
      case (32, .last): return WebPPictureImportRGBA(&picture, bytes, stride)
      case (32, .noneSkipLast): return WebPPictureImportRGBX(&picture, bytes, stride)
      case (24, .none): return WebPPictureImportRGB(&picture, bytes, stride)
      default: return -1
      }
    }
    if imported == -1 { return nil }
    var writer = WebPMemoryWriter()
    WebPMemoryWriterInit(&writer)
    defer { WebPMemoryWriterClear(&writer) }
    picture.writer = WebPMemoryWrite
    let encoded = withUnsafeMutablePointer(to: &writer) { pointer in
      picture.custom_ptr = UnsafeMutableRawPointer(pointer)
      return imported == 1 && WebPEncode(&config, &picture) == 1
    }
    guard encoded, let encodedBytes = writer.mem else { throw StudioError.invalid("WebP encoding failed.") }
    var stream = WebPData(bytes: encodedBytes, size: writer.size)
    guard let icc = image.colorSpace?.copyICCData(), let profileBytes = CFDataGetBytePtr(icc) else {
      return Data(bytes: encodedBytes, count: writer.size)
    }
    guard let mux = WebPMuxCreate(&stream, 0) else { throw StudioError.invalid("Could not open the encoded WebP.") }
    defer { WebPMuxDelete(mux) }
    var profile = WebPData(bytes: profileBytes, size: CFDataGetLength(icc)), output = WebPData()
    defer { WebPDataClear(&output) }
    guard withExtendedLifetime(icc, { WebPMuxSetChunk(mux, "ICCP", &profile, 1) }) == WEBP_MUX_OK,
      WebPMuxAssemble(mux, &output) == WEBP_MUX_OK else {
      throw StudioError.invalid("Could not save the generated image’s color profile.")
    }
    return Data(bytes: output.bytes, count: output.size)
  }
}
