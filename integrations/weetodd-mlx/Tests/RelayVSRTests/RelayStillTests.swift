import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers
import XCTest
@testable import RelayVSR

final class RelayStillTests: XCTestCase {
  func testReferenceUsesNativeRasterAndCompositesTransparencyOnWhite() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: dir) }
    // Top row red/transparent; bottom row blue/green.
    let bytes = Data([255,0,0,255, 0,0,0,0, 0,0,255,255, 0,255,0,255])
    let provider = try XCTUnwrap(CGDataProvider(data: bytes as CFData))
    let image = try XCTUnwrap(CGImage(width: 2, height: 2, bitsPerComponent: 8,
      bitsPerPixel: 32, bytesPerRow: 8, space: CGColorSpace(name: CGColorSpace.sRGB)!,
      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
      provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    let input = dir.appendingPathComponent("source.png")
    let writer = try XCTUnwrap(CGImageDestinationCreateWithURL(input as CFURL, UTType.png.identifier as CFString, 1, nil))
    CGImageDestinationAddImage(writer, image, nil)
    XCTAssertTrue(CGImageDestinationFinalize(writer))
    let source = try RelayStill.Source(input)
    XCTAssertEqual(source.geometry.outputWidth, 4)
    XCTAssertEqual(source.geometry.outputHeight, 4)
    try Device.withDefaultDevice(.cpu) {
      let rgb = try source.pixels()[0..<2, 0..<2, 0...].asArray(Float.self)
      XCTAssertEqual(rgb, [1,-1,-1, 1,1,1, -1,-1,1, -1,1,-1])
    }
    // Destination validation precedes heavy weight loading and never replaces the input.
    XCTAssertThrowsError(try RelayStill.process(input: input, output: input, models: dir, preflight: false)) {
      XCTAssertTrue($0.localizedDescription.contains("new PNG"))
    }
    XCTAssertThrowsError(try RelayStill.process(input: input, output: dir.appendingPathComponent("ref.mov"),
      models: dir, preflight: true)) { XCTAssertTrue($0.localizedDescription.contains("new PNG")) }
    XCTAssertThrowsError(try RelayStill.Source(dir.appendingPathComponent("missing.png")))
  }
}
