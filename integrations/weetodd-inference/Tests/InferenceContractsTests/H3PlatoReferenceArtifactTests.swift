import Foundation
import InferenceContracts
import XCTest

final class H3PlatoReferenceArtifactTests: XCTestCase {
  func testEntryBindsExactSourceModelProcessorGridAndPayloadAndCanBeRepaired() throws {
    typealias Artifact = H3PlatoReferenceArtifact
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let source = String(repeating: "a", count: 64)
    let bytes = Data(repeating: 1, count: 8 * 2560 * 2)
    let url = try Artifact.url(in: dir, source: source)
    try Artifact.store(bytes, height: 4, width: 8, source: source, directory: dir)
    let features = try Artifact.read(url, source: source)
    XCTAssertEqual(features.bytes, bytes)
    XCTAssertEqual(features.height, 4)
    XCTAssertEqual(features.width, 8)
    XCTAssertEqual(features.rows, 8)
    XCTAssertThrowsError(try Artifact.read(url, source: String(repeating: "b", count: 64)))

    let original = try Data(contentsOf: url)
    for field in [Artifact.processor, H3PlatoKeySelection.Donor.qwen4B.weightsSHA256,
      H3PlatoKeySelection.Variant.textVisionLoRA.keySHA256, Artifact.format] {
      var invalid = original
      let range = try XCTUnwrap(invalid.range(of: Data(field.utf8)))
      invalid[range.lowerBound] ^= 1
      try invalid.write(to: url)
      XCTAssertThrowsError(try Artifact.read(url, source: source))
    }
    // Swapping the two axes preserves the number of rows but changes multimodal positions.
    var swapped = original
    let height = try XCTUnwrap(swapped.range(of: Data(#""grid_height":"4""#.utf8)))
    let width = try XCTUnwrap(swapped.range(of: Data(#""grid_width":"8""#.utf8)))
    swapped[height.upperBound - 2] = UInt8(ascii: "8")
    swapped[width.upperBound - 2] = UInt8(ascii: "4")
    try swapped.write(to: url)
    XCTAssertThrowsError(try Artifact.read(url, source: source))

    var damaged = original
    damaged[damaged.count - 1] ^= 1
    try damaged.write(to: url)
    XCTAssertThrowsError(try Artifact.read(url, source: source))
    try Artifact.store(bytes, height: 4, width: 8, source: source, directory: dir)
    XCTAssertEqual(try Artifact.read(url, source: source).bytes, bytes)
    XCTAssertThrowsError(try Artifact.store(bytes, height: Int.max, width: 8, source: source, directory: dir))
    XCTAssertThrowsError(try Artifact.store(Data(), height: 4, width: 8, source: source, directory: dir))
    XCTAssertEqual(try Artifact.read(url, source: source).bytes, bytes)
    var nonfinite = bytes
    nonfinite[0] = 0x80
    nonfinite[1] = 0x7f
    XCTAssertThrowsError(try Artifact.store(nonfinite, height: 4, width: 8, source: source, directory: dir))
    XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path), [url.lastPathComponent])
    let link = dir.appendingPathComponent("linked-cache")
    try FileManager.default.createSymbolicLink(at: link, withDestinationURL: dir.deletingLastPathComponent())
    XCTAssertThrowsError(try Artifact.store(bytes, height: 4, width: 8, source: source, directory: link))

  }
}
