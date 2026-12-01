import CoreGraphics
import Foundation
import ImageIO
import XCTest

/// A worker result with real pixels for tests that exercise the project image publisher.
func generatedPNG(in directory: URL, width: Int, height: Int, tint: UInt8 = 42) throws -> URL {
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  let path = directory.appendingPathComponent("generated.png")
  let data = Data(repeating: tint, count: width * height * 3) as CFData
  let provider = try XCTUnwrap(CGDataProvider(data: data))
  let cg = try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
    bytesPerRow: width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: [],
    provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
  let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(path as CFURL, "public.png" as CFString, 1, nil))
  CGImageDestinationAddImage(destination, cg, nil)
  XCTAssertTrue(CGImageDestinationFinalize(destination))
  return path
}
