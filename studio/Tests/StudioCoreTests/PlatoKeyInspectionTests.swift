import CryptoKit
import Foundation
import XCTest
@testable import StudioCore

final class PlatoKeyInspectionTests: XCTestCase {
  func testRenamedFileMatchesOnlyByFullContent() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("renamed")
    let header = Data(#"{"test":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#.utf8)
    var length = UInt64(header.count).littleEndian
    var data = withUnsafeBytes(of: &length) { Data($0) } + header + Data([1])
    let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    let release = PlatoKeyRelease(.h3, "test/key.safetensors", donor: "Donor", target: "H3",
      variant: "Ridge", bytes: Int64(data.count), sha256: hash)
    try data.write(to: file)
    let link = directory.appendingPathComponent("linked.safetensors")
    try FileManager.default.createSymbolicLink(at: link, withDestinationURL: file)
    let key = try PlatoKeyInspection.inspect(link, releases: [release])
    XCTAssertEqual(key.sha256, hash)
    XCTAssertEqual(key.publishedPath, "test/key.safetensors")
    XCTAssertEqual(key.source.absoluteString,
      "https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/blob/" + PlatoKeyCollection.h3.revision + "/test/key.safetensors")
    data[data.count - 1] = 2
    try data.write(to: file)
    XCTAssertThrowsError(try PlatoKeyInspection.inspect(file, releases: [release]))
    try data.dropLast().write(to: file)
    XCTAssertThrowsError(try PlatoKeyInspection.inspect(file, releases: [release]))
    XCTAssertThrowsError(try PlatoKeyInspection.inspect(directory))
  }

  func testCatalogDirectionsAndVariants() throws {
    let releases = PlatoKeyInspection.releases
    XCTAssertEqual(releases.count, 61)
    XCTAssertEqual(Set(releases.map(\.sha256)).count, releases.count)
    XCTAssertTrue(releases.allSatisfy { $0.sha256.count == 64 && $0.bytes > 0 })
    let reverse = try XCTUnwrap(releases.first { $0.path == "moss_image/qwen35_9b_to_qwen35_2b_moss_image_ridge.safetensors" })
    XCTAssertEqual(reverse.donor, "Qwen3.5-9B")
    XCTAssertEqual(reverse.target, "Qwen3.5-2B (reverse)")
    let vision = try XCTUnwrap(releases.first { $0.path == "qwen3.5/minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors" })
    XCTAssertEqual(vision.donor, "Qwen3.5-4B")
    XCTAssertTrue(vision.variant.contains("vision"))
  }

  func testInspectCommandRequiresOneSource() throws {
    let args = try NativeUpscalerSetupArguments(["inspect-plato-key", "--source", "key.safetensors"])
    XCTAssertEqual(args.action, .inspectPlatoKey)
    XCTAssertEqual(args.values["--source"], "key.safetensors")
    XCTAssertThrowsError(try NativeUpscalerSetupArguments(["inspect-plato-key"]))
    XCTAssertThrowsError(try NativeUpscalerSetupArguments(["inspect-plato-key", "--source", "a", "--source", "b"]))
  }
}
