import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import H3ChatDirector

private func photo(at url: URL, blueTriangle: Bool, width: Int = 320, height: Int = 320) throws {
    let image = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
    image.setFillColor(CGColor(gray: 1, alpha: 1))
    image.fill(CGRect(x: 0, y: 0, width: width, height: height))
    image.setFillColor(CGColor(red: blueTriangle ? 0 : 1, green: 0, blue: blueTriangle ? 1 : 0, alpha: 1))
    if blueTriangle {
        image.move(to: CGPoint(x: 32, y: 50))
        image.addLine(to: CGPoint(x: 288, y: 50))
        image.addLine(to: CGPoint(x: 160, y: 272))
        image.fillPath()
    } else {
        image.fillEllipse(in: CGRect(x: 40, y: 40, width: 240, height: 240))
    }
    let pixels = try #require(image.makeImage())
    let out = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
    CGImageDestinationAddImage(out, pixels, nil)
    #expect(CGImageDestinationFinalize(out))
}

@Test func visionInputBoundsSourceDecodeAndPreservesOrder() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: dir) }
    let first = dir.appendingPathComponent("1.png"), second = dir.appendingPathComponent("2.png")
    try photo(at: first, blueTriangle: false, width: 2048, height: 256)
    try photo(at: second, blueTriangle: true, width: 8, height: 16)
    let refs = try DirectorVision(urls: [first, second], referenceCount: 2)
    #expect(try refs.images.map { try $0.asCIImage().extent.size } ==
        [CGSize(width: 1024, height: 128), CGSize(width: 32, height: 32)])
    #expect(throws: (any Error).self) { try DirectorVision(urls: [first], referenceCount: 2) }
    #expect(throws: (any Error).self) { try DirectorVision(urls: Array(repeating: first, count: 5), referenceCount: 5) }
    try Data("broken image".utf8).write(to: first)
    #expect(throws: (any Error).self) { try DirectorVision(urls: [first], referenceCount: 1) }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["WEETODD_H3_VISION_DONOR"] != nil))
func installedDirectorGroundsTheSameQuestionInChangedPixels() async throws {
    let donor = try #require(ProcessInfo.processInfo.environment["WEETODD_H3_VISION_DONOR"])
    // XCTest hosts this opt-in model run outside the worker executable.
    final class TestBundleMarker {}
    let release = Bundle(for: TestBundleMarker.self).bundleURL.deletingLastPathComponent()
    let metal = ProcessInfo.processInfo.environment["WEETODD_H3_VISION_METALLIB"].map { URL(fileURLWithPath: $0) }
        ?? release.appendingPathComponent("mlx.metallib")
    try #require(FileManager.default.isReadableFile(atPath: metal.path))
    GPU.metallib = metal
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: dir) }
    let url = dir.appendingPathComponent("reference.png")
    let request = ChatRequest(donorDirectory: donor,
        messages: [.init(role: .user, content: "What color and shape are in this picture? Answer in a few words.")], referenceCount: 1)
    for (blue, color, shape) in [(false, "red", "circle"), (true, "blue", "triangle")] {
        try photo(at: url, blueTriangle: blue)
        let result = try await LocalDirector.direct(request, referenceURLs: [url])
        #expect(result.action == .reply)
        #expect(result.message.localizedCaseInsensitiveContains(color))
        #expect(result.message.localizedCaseInsensitiveContains(shape))
    }
}
