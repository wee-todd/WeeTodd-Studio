import Foundation
import ImageLayout
import InferenceContracts
import XCTest
@testable import StudioCore

final class MOSSPlatoEncoderTests: XCTestCase {
  func testNativeRequestAndLegacyPreferencesKeepTheOriginalEncoder() throws {
    var draft = DrawThingsImageDraft(destination: .init(scope: .project, projectID: UUID()))
    draft.selectProvider(.nativeMOSS); draft.prompt = "A blue glass vase"
    draft.mossImage?.transformerDirectory = "/models/transformer"; draft.mossImage?.sharedDirectory = "/models/shared"
    let saved = try JSONEncoder().encode(draft)
    XCTAssertFalse(String(decoding: saved, as: UTF8.self).contains("platoTextEncoder"))
    let restored = try JSONDecoder().decode(DrawThingsImageDraft.self, from: saved)
    XCTAssertNil(restored.mossImage?.platoTextEncoder)
    let bytes = try NativeMOSSImagePreparation.request(draft: restored, requestID: UUID(), seed: 1)
    let root = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
    XCTAssertNil(root["platoTextEncoder"])
    let missing = MOSSPlatoEncoderLinks(donorDirectory: "/donor", keyPath: "/key")
    XCTAssertThrowsError(try NativeMOSSImageResult.validateTextEncoder(["normalizedRequest": root], expected: missing))
  }

  func testPublished2BDiscoveryPlainAndGlobalLayoutRequestsAndReceipts() throws {
    guard let library = ProcessInfo.processInfo.environment["WEETODD_MOSS_PLATO_LIBRARY"] else {
      throw XCTSkip("Set WEETODD_MOSS_PLATO_LIBRARY to verify the installed MOSS key and 2B donor.")
    }
    let root = URL(fileURLWithPath: library)
    var draft = DrawThingsImageDraft(destination: .init(scope: .project, projectID: UUID()))
    draft.selectProvider(.nativeMOSS); draft.prompt = "A red vase on a stone table"; draft.seed = 21
    draft.mossImage?.platoTextEncoder = .init()
    var settings = try XCTUnwrap(draft.mossImage)
    let query = MOSSModelQuery(settings)
    let links = MOSSModelDiscovery.discover(query: query, remembered: .init(), libraries: [root])
    links.applying(to: query).apply(to: &settings)
    guard let projected = settings.platoTextEncoder else { return XCTFail("Missing projected settings") }
    XCTAssertEqual(projected.donorDirectory, root.appendingPathComponent(H3PlatoKeySelection.Donor.qwen2B.librarySubpath).path)
    let key = root.appendingPathComponent("WeeTodd/PlatoKeys/MOSS").appendingPathComponent(MOSSPlatoKeySelection.keyFilename)
    XCTAssertEqual(projected.keyPath, key.path)
    XCTAssertTrue(try PlatoKeyInspection.inspect(key).supportsMOSSTextGeneration)
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: folder) }
    try links.write(to: folder.appendingPathComponent("links.json"))
    XCTAssertEqual(try MOSSModelLinks.read(from: folder.appendingPathComponent("links.json")), links)
    try FileManager.default.createDirectory(at: folder.appendingPathComponent("Shared/vae"), withIntermediateDirectories: true)
    try Data("{}".utf8).write(to: folder.appendingPathComponent("Shared/vae/config.json"))
    try FileManager.default.createDirectory(at: folder.appendingPathComponent("SFT/transformer"), withIntermediateDirectories: true)
    try Data("{}".utf8).write(to: folder.appendingPathComponent("SFT/transformer/config.json"))
    XCTAssertNil(MOSSModelSetup.discover(root: folder, variant: "sft"))
    XCTAssertNotNil(MOSSModelSetup.discover(root: folder, variant: "sft", projected: true))
    settings.sharedDirectory = folder.appendingPathComponent("Shared").path
    draft.mossImage = settings
    for layout in [nil, ImageLayoutDraft(width: draft.width, height: draft.height, caption: draft.prompt)] {
      draft.mossLayout = layout
      let restored = try JSONDecoder().decode(DrawThingsImageDraft.self, from: JSONEncoder().encode(draft))
      let bytes = try NativeMOSSImagePreparation.request(draft: restored, requestID: UUID(), seed: 21)
      let request = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
      let wire = try XCTUnwrap(request["platoTextEncoder"] as? [String: String])
      XCTAssertEqual(wire["keySHA256"], MOSSPlatoKeySelection.keyDigest)
      XCTAssertEqual(wire["format"], MOSSPlatoKeySelection.formatID)
      XCTAssertEqual((request["layout"] != nil), layout != nil)
      XCTAssertEqual(try MOSSPlatoEncoderLinks.fromRequest(wire)?.selection(), try projected.selection())
      XCTAssertNoThrow(try NativeMOSSImageResult.validateTextEncoder(["normalizedRequest": request], expected: projected))
      var wrong = wire; wrong["keySHA256"] = H3PlatoKeySelection.Variant.ridge2B.keySHA256
      XCTAssertThrowsError(try MOSSPlatoEncoderLinks.fromRequest(wrong))
      XCTAssertThrowsError(try NativeMOSSImageResult.validateTextEncoder(["normalizedRequest": ["platoTextEncoder": wrong]], expected: projected))
    }
    draft.mossImage?.regionalLayout = true
    XCTAssertThrowsError(try NativeMOSSImagePreparation.request(draft: draft, requestID: UUID(), seed: 21))
    draft.mossImage?.regionalLayout = false
    draft.mossLayout?.sourceReconstruction = .init(path: "/reference.png", sha256: String(repeating: "a", count: 64))
    XCTAssertThrowsError(try NativeMOSSImagePreparation.request(draft: draft, requestID: UUID(), seed: 21))
    XCTAssertThrowsError(try MOSSPlatoEncoderLinks.verifyKey(folder.appendingPathComponent("links.json")))
    XCTAssertThrowsError(try MOSSPlatoEncoderLinks.verifyDonor(root.appendingPathComponent(H3PlatoKeySelection.Donor.qwen4B.librarySubpath)))
  }
}
