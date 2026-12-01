import CoreGraphics
import Foundation
import ImageIO
import StudioCore
import UniformTypeIdentifiers

enum ImageTakeFileFormat: String, CaseIterable {
  case png = "PNG", jpeg = "JPEG", webP = "WebP"
  var type: UTType {
    switch self {
    case .png: .png
    case .jpeg: .jpeg
    case .webP: .webP
    }
  }
}

struct ImageTakeExport {
  let source: URL
  let storage: GeneratedStillFormat?

  static func resolve(stored: URL, takePath: String, projectFolder: URL) throws -> Self {
    let base = takePath + "/Output/"
    let receiptURL = try ImageProject.file(base + "still/receipt.json", in: projectFolder)
    let receipt = (try? Data(contentsOf: receiptURL)).flatMap {
      (try? JSONSerialization.jsonObject(with: $0)) as? [String: Any]
    }
    let worker = try ImageProject.file(base + "worker/image.png", in: projectFolder)
    if let digest = receipt?["workerImageSHA256"] as? String,
      FileManager.default.fileExists(atPath: worker.path), try NativeHeadlessJob.fileHash(worker) == digest {
      return Self(source: worker, storage: .png)
    }
    let storage = (receipt?["storageFormat"] as? String).flatMap(GeneratedStillFormat.init(rawValue:))
    return Self(source: stored, storage: storage)
  }

  func panelMessage(for format: ImageTakeFileFormat) -> String {
    if source.pathExtension.lowercased() == "webp" {
      if format == .webP { return "Save a copy of the full-resolution WebP master." }
      let master = storage == .quality100 ? "quality-100 WebP" : (storage == .lossless ? "lossless WebP" : "WebP")
      return "This \(format.rawValue) will be converted from the take’s full-resolution \(master) master."
    }
    if format == .webP { return "Save the full-resolution still as lossless WebP." }
    return "Save the full-resolution still as \(format.rawValue)."
  }

  func save(as format: ImageTakeFileFormat, to destination: URL) throws {
    guard let input = CGImageSourceCreateWithURL(source as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
      CGImageSourceGetCount(input) == 1, let inputType = CGImageSourceGetType(input) as String? else {
      throw ProjectIssue("Couldn’t read the full-resolution image for this take.")
    }
    if inputType == format.type.identifier {
      if source.standardizedFileURL.resolvingSymlinksInPath() == destination.standardizedFileURL.resolvingSymlinksInPath() { return }
      try Data(contentsOf: source, options: .mappedIfSafe).write(to: destination, options: .atomic)
      return
    }
    guard source.standardizedFileURL.resolvingSymlinksInPath() != destination.standardizedFileURL.resolvingSymlinksInPath() else {
      throw ProjectIssue("Choose a new file for the converted image.")
    }
    let properties = CGImageSourceCopyPropertiesAtIndex(input, 0, nil) as? [String: Any]
    let image: CGImage?
    if (properties?[kCGImagePropertyOrientation as String] as? Int ?? 1) == 1 {
      image = CGImageSourceCreateImageAtIndex(input, 0, nil)
    } else {
      guard let width = properties?[kCGImagePropertyPixelWidth as String] as? Int,
        let height = properties?[kCGImagePropertyPixelHeight as String] as? Int else {
        throw ProjectIssue("Couldn’t read the original image dimensions.")
      }
      image = CGImageSourceCreateThumbnailAtIndex(input, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: max(width, height)] as CFDictionary)
    }
    guard let image else { throw ProjectIssue("Couldn’t decode the full-resolution image.") }
    if format == .webP {
      try GeneratedStillTake.exportWebP(image).write(to: destination, options: .atomic)
      return
    }
    let bytes = NSMutableData()
    guard let output = CGImageDestinationCreateWithData(bytes, format.type.identifier as CFString, 1, nil) else {
      throw ProjectIssue("The \(format.rawValue) encoder is unavailable.")
    }
    let options: [CFString: Any] = format == .jpeg ? [
      kCGImageDestinationLossyCompressionQuality: 0.95,
      kCGImageDestinationBackgroundColor: CGColor(gray: 1, alpha: 1)
    ] : [:]
    CGImageDestinationAddImage(output, image, options as CFDictionary)
    guard CGImageDestinationFinalize(output) else { throw ProjectIssue("Couldn’t encode the still as \(format.rawValue).") }
    try (bytes as Data).write(to: destination, options: .atomic)
  }
}
