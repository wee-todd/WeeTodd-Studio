import Foundation
import StudioCore
import XCTest
@testable import WeeToddStudio

final class H3PlatoEncoderRoutingTests: XCTestCase {
  @MainActor func testLegacyRoutingRejectsBothExplicitEncoderAndSavedProfile() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let store = StudioStore(dataDirectory: root, restoreSession: false)
    store.runtime.nativeH3Enabled = false
    var clip = Clip(engine: .h3)
    clip.generationSelection = GenerationSelection(task: "t2v")
    XCTAssertNoThrow(try store.clipLibraryRuntime(for: clip))
    clip.generationSelection?.h3PlatoEncoder = .init(donorDirectory: "/donor", keyPath: "/key", sinkPath: "/sink")
    XCTAssertThrowsError(try store.clipLibraryRuntime(for: clip))
    clip.generationSelection?.h3PlatoEncoder = nil
    let file = root.appendingPathComponent("projected.json")
    try Data(#"{"engine":"h3","plato_text_encoder":{}}"#.utf8).write(to: file)
    clip.profileID = file.path
    XCTAssertThrowsError(try store.clipLibraryRuntime(for: clip))
    store.runtime.nativeH3Enabled = true
    XCTAssertNoThrow(try store.clipLibraryRuntime(for: clip))
  }
}
