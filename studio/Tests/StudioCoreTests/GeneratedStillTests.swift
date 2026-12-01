import Foundation
import libwebp
import XCTest
@testable import StudioCore

final class GeneratedStillTests: XCTestCase {
  // Three straight-alpha pixels, including nonzero RGB under fully transparent alpha.
  let rgba = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABCAYAAAAb4BS0AAAAFUlEQVR4nGP05ZnPIJD7J82y/e5MABqdBQ+OaifSAAAAAElFTkSuQmCC")!
  let deepPNG = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABEAAAAABuG5crAAAAD0lEQVR4nGNgKGVP+P8fAAaJAtsNXjVEAAAAAElFTkSuQmCC")!

  func testPublishesWebPAndVerifiableReceipt() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    for format in GeneratedStillFormat.allCases {
      let take = try GeneratedStillTake(directory: root.appendingPathComponent(format.rawValue), format: format)
      try FileManager.default.createDirectory(at: take.worker, withIntermediateDirectories: true)
      let original = take.worker.appendingPathComponent("image.png")
      try rgba.write(to: original)
      let file = try take.publish(original, width: 3, height: 1, result: Data(#"{"fingerprint":"seeded"}"#.utf8))
      let encoded = try Data(contentsOf: file)
      let receipt = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: file.deletingLastPathComponent()
        .appendingPathComponent("receipt.json"))) as? [String: Any])
      XCTAssertEqual(receipt["imagePath"] as? String, file.path)
      XCTAssertEqual(receipt["imageSHA256"] as? String, NativeHeadlessJob.hash(encoded))
      XCTAssertEqual(receipt["workerImageSHA256"] as? String, NativeHeadlessJob.hash(rgba))
      XCTAssertEqual(receipt["storageFormat"] as? String, format.rawValue)
      XCTAssertEqual((receipt["render"] as? [String: Any])?["fingerprint"] as? String, "seeded")
      XCTAssertFalse(FileManager.default.fileExists(atPath: original.path))
      if format == .png { XCTAssertEqual(encoded, rgba); continue }
      XCTAssertEqual(file.pathExtension, "webp")
      try encoded.withUnsafeBytes { bytes in
        let pointer = bytes.bindMemory(to: UInt8.self).baseAddress!
        var features = WebPBitstreamFeatures()
        XCTAssertEqual(WebPGetFeatures(pointer, bytes.count, &features), VP8_STATUS_OK)
        XCTAssertEqual(features.format, format == .lossless ? 2 : 1)
        let decoded = try XCTUnwrap(WebPDecodeRGBA(pointer, bytes.count, nil, nil))
        defer { WebPFree(decoded) }
        let pixels = Array(UnsafeBufferPointer(start: decoded, count: 12))
        XCTAssertEqual([pixels[3], pixels[7], pixels[11]], [0, 102, 255])
        if format == .lossless { XCTAssertEqual(pixels, [77,12,159,0,93,121,155,102,150,0,120,255]) }
      }
    }
  }

  func testPreservesDeepPNGAndProtectsSourceOnWrongSizeOrPath() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let take = try GeneratedStillTake(directory: root, format: .quality100)
    try FileManager.default.createDirectory(at: take.worker, withIntermediateDirectories: true)
    let source = take.worker.appendingPathComponent("image.png"), outside = root.appendingPathComponent("reference.png")
    try deepPNG.write(to: source); try rgba.write(to: outside)
    let receipt = Data("{}".utf8)
    XCTAssertThrowsError(try take.publish(outside, width: 3, height: 1, result: receipt))
    XCTAssertThrowsError(try take.publish(source, width: 1, height: 3, result: receipt))
    XCTAssertEqual(try Data(contentsOf: source), deepPNG)
    let file = try take.publish(source, width: 3, height: 1, result: receipt)
    XCTAssertEqual(file.pathExtension, "png")
    XCTAssertEqual(try Data(contentsOf: file), deepPNG)
    XCTAssertEqual(try Data(contentsOf: outside), rgba)
  }
}
