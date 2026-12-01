import CoreGraphics
import Foundation
import ImageIO
import StudioCore
import UniformTypeIdentifiers
import XCTest
@testable import WeeToddImageStudio

final class ImageTakeExportTests: XCTestCase {
  private let fm = FileManager.default
  private var folder: URL!
  private let takePath = "Takes/123"
  private let original = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABCAYAAAAb4BS0AAAAFUlEQVR4nGP05ZnPIJD7J82y/e5MABqdBQ+OaifSAAAAAElFTkSuQmCC")!

  override func setUpWithError() throws {
    folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: folder, withIntermediateDirectories: true)
  }
  override func tearDownWithError() throws { try fm.removeItem(at: folder) }

  private func decoder(_ url: URL, _ type: UTType, width: Int, height: Int) throws -> CGImage {
    let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
    XCTAssertEqual(CGImageSourceGetType(source) as String?, type.identifier)
    let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
    XCTAssertEqual(image.width, width)
    XCTAssertEqual(image.height, height)
    return image
  }

  private func rgba(_ image: CGImage) throws -> Data {
    let context = try XCTUnwrap(CGContext(data: nil, width: image.width, height: image.height, bitsPerComponent: 8,
      bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue))
    context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    return Data(bytes: try XCTUnwrap(context.data), count: image.width * image.height * 4)
  }

  private func publish(_ format: GeneratedStillFormat) throws -> (URL, URL) {
    let take = try GeneratedStillTake(directory: folder.appendingPathComponent(takePath + "/Output"), format: format)
    try fm.createDirectory(at: take.worker, withIntermediateDirectories: true)
    let worker = take.worker.appendingPathComponent("image.png")
    try original.write(to: worker)
    let stored = try take.publish(worker, width: 3, height: 1, result: Data("{}".utf8))
    XCTAssertFalse(fm.fileExists(atPath: worker.path))
    return (stored, worker)
  }

  func testSaveAsFromPublishedQuality100WebPDecodesEveryFormat() throws {
    let (stored, _) = try publish(.quality100)
    let export = try ImageTakeExport.resolve(stored: stored, takePath: takePath, projectFolder: folder)
    XCTAssertEqual(export.source.standardizedFileURL.path, stored.standardizedFileURL.resolvingSymlinksInPath().path)
    XCTAssertTrue(export.panelMessage(for: .png).contains("converted from the take’s full-resolution quality-100 WebP"))
    for format in ImageTakeFileFormat.allCases {
      let destination = folder.appendingPathComponent("export." + format.type.preferredFilenameExtension!)
      try Data("previous".utf8).write(to: destination)
      try export.save(as: format, to: destination)
      let decoded = try decoder(destination, format.type, width: 3, height: 1)
      XCTAssertEqual(decoded.colorSpace?.model, .rgb)
      if format == .png {
        XCTAssertEqual(try rgba(decoded), try rgba(decoder(stored, .webP, width: 3, height: 1)))
      } else if format == .webP {
        XCTAssertEqual(try Data(contentsOf: destination), try Data(contentsOf: stored))
      }
    }
  }

  func testUsesOnlyVerifiedWorkerAndPreservesPNGBytes() throws {
    let (stored, worker) = try publish(.quality100)
    try fm.createDirectory(at: worker.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data("unrelated".utf8).write(to: worker)
    XCTAssertEqual(try ImageTakeExport.resolve(stored: stored, takePath: takePath, projectFolder: folder).source, stored)
    try original.write(to: worker)
    let export = try ImageTakeExport.resolve(stored: stored, takePath: takePath, projectFolder: folder)
    XCTAssertEqual(export.source.standardizedFileURL.path, worker.standardizedFileURL.resolvingSymlinksInPath().path)
    let png = folder.appendingPathComponent("copy.png")
    try export.save(as: .png, to: png)
    XCTAssertEqual(try Data(contentsOf: png), original)
    let webP = folder.appendingPathComponent("copy.webp")
    try export.save(as: .webP, to: webP)
    _ = try decoder(webP, .webP, width: 3, height: 1)
  }

  func testOrientedWideGamutJPEGConvertsAtDisplayDimensionsWithProfile() throws {
    let color = try XCTUnwrap(CGColorSpace(name: CGColorSpace.displayP3))
    let ctx = try XCTUnwrap(CGContext(data: nil, width: 20, height: 10, bitsPerComponent: 8, bytesPerRow: 80,
      space: color, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
    ctx.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: 10, height: 10))
    ctx.setFillColor(red: 0, green: 0, blue: 1, alpha: 1)
    ctx.fill(CGRect(x: 10, y: 0, width: 10, height: 10))
    let image = try XCTUnwrap(ctx.makeImage())
    let file = folder.appendingPathComponent("rotated.jpg")
    let target = try XCTUnwrap(CGImageDestinationCreateWithURL(file as CFURL, UTType.jpeg.identifier as CFString, 1, nil))
    CGImageDestinationAddImage(target, image, [kCGImagePropertyOrientation: 6] as CFDictionary)
    XCTAssertTrue(CGImageDestinationFinalize(target))
    let export = ImageTakeExport(source: file, storage: nil)
    for format in [ImageTakeFileFormat.png, .webP] {
      let url = folder.appendingPathComponent(format.rawValue)
      try export.save(as: format, to: url)
      let decoded = try decoder(url, format.type, width: 10, height: 20)
      XCTAssertEqual(decoded.colorSpace?.name as String?, CGColorSpace.displayP3 as String)
    }
  }
}
