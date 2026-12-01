import CoreGraphics
import Foundation
import ImageIO
import XCTest
@testable import StudioCore

final class H3ImageResolutionModeTests: XCTestCase {
  func testNativeKeepsEveryPixelAndRejectsOffGridOrOversizedRequests() throws {
    for (width, height) in [(16_384, 16_384), (16_384, 32), (4096, 2304)] {
      let size = try H3ImageResolutionMode.native.nativeDimensions(width: width, height: height)
      XCTAssertEqual(size.width, width)
      XCTAssertEqual(size.height, height)
    }
    for mode in H3ImageResolutionMode.allCases {
      for (width, height) in [(0, 32), (32, 31), (16_416, 32), (Int.max, 32)] {
        XCTAssertThrowsError(try mode.nativeDimensions(width: width, height: height))
      }
    }
  }

  func testLearnedFinishesUseAlignedBoundedSourceAndMatchingWeights() throws {
    let mode = H3ImageResolutionMode.relayVSR
    for (w, h, factor) in [(768, 768, 2), (8192, 8192, 2), (8224, 1536, 4),
      (16_384, 16_384, 4), (32, 16_384, 4), (800, 544, 2)] {
      let size = try mode.nativeDimensions(width: w, height: h)
      XCTAssertEqual(mode.relayScale(width: w, height: h)?.rawValue, factor)
      XCTAssertTrue(size.width.isMultiple(of: 32) && size.height.isMultiple(of: 32))
      XCTAssertLessThanOrEqual(size.width * size.height, 20_000_000)
      XCTAssertTrue((w..<(w + 32 * factor)).contains(size.width * factor))
      XCTAssertTrue((h..<(h + 32 * factor)).contains(size.height * factor))
    }
  }

  func testLargeNativeMasterBeyondFormerSixteenMiBFileLimit() throws {
    guard let path = ProcessInfo.processInfo.environment["WEETODD_H3_LARGE_TEST_PNG"] else {
      throw XCTSkip("Set WEETODD_H3_LARGE_TEST_PNG to a generated PNG larger than 16 MiB.")
    }
    let source = URL(fileURLWithPath: path)
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: dir) }
    let target = dir.appendingPathComponent("image.png")
    try FileManager.default.copyItem(at: source, to: target)
    XCTAssertGreaterThan(try target.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0, 16 * 1024 * 1024)
    let header = try XCTUnwrap(CGImageSourceCreateWithURL(target as CFURL, nil))
    let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(header, 0, nil) as? [String: Any])
    let w = try XCTUnwrap(props[kCGImagePropertyPixelWidth as String] as? Int)
    let h = try XCTUnwrap(props[kCGImagePropertyPixelHeight as String] as? Int)
    let request = UUID(), fingerprint = "sha256:" + String(repeating: "a", count: 64)
    let receipt: [String: Any] = ["nativeRuntime": "swift-mlx", "requestID": request.uuidString,
      "jobID": UUID().uuidString, "fingerprint": fingerprint, "asset": ["path": target.path, "width": w, "height": h],
      "normalizedRequest": ["configuration": ["width": w, "height": h, "seed": 9]]]
    XCTAssertEqual(try NativeH3ImageResult.image(result: receipt, output: dir, fingerprint: fingerprint,
      requestID: request, seed: 9, width: w, height: h).path, target.resolvingSymlinksInPath().path)
  }

  func testPngMasterAtWebPEdgeAndRelaySourceSurvivesPublication() throws {
    let width = 16_384
    let context = try XCTUnwrap(CGContext(data: nil, width: width, height: 1, bitsPerComponent: 8,
      bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let take = try GeneratedStillTake(directory: root, format: .quality100)
    try FileManager.default.createDirectory(at: take.worker, withIntermediateDirectories: false)
    let intermediate = take.worker.appendingPathComponent("image.png")
    try Data("original fixture".utf8).write(to: intermediate)
    let learned = take.worker.appendingPathComponent("relay.png")
    let writer = try XCTUnwrap(CGImageDestinationCreateWithURL(learned as CFURL, "public.png" as CFString, 1, nil))
    CGImageDestinationAddImage(writer, try XCTUnwrap(context.makeImage()), nil)
    XCTAssertTrue(CGImageDestinationFinalize(writer))
    let final = try take.publish(learned, width: width, height: 1, result: Data("{}".utf8),
      finish: ["runtime": "swift-mlx"])
    XCTAssertEqual(final.pathExtension, "png")
    XCTAssertTrue(FileManager.default.fileExists(atPath: intermediate.path))
    XCTAssertFalse(FileManager.default.fileExists(atPath: learned.path))
    let receipt = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf:
      final.deletingLastPathComponent().appendingPathComponent("receipt.json"))) as? [String: Any])
    XCTAssertEqual((receipt["finish"] as? [String: String])?["runtime"], "swift-mlx")
  }
}
