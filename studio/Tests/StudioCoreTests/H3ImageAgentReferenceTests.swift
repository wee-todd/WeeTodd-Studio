import Foundation
import InferenceContracts
import XCTest
@testable import StudioCore

final class H3ImageAgentReferenceTests: XCTestCase {
  func testReferenceReadinessFollowsPhotoBytesAndProject() throws {
    let project = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: project) }
    let cache = H3ImageAgent.referenceCacheDirectory(for: project)
    XCTAssertEqual(cache.lastPathComponent, "ReferenceEmbeddings")
    XCTAssertEqual(cache.deletingLastPathComponent().path, project.path)
    let photo = project.appendingPathComponent("photo.png")
    try Data([1, 2, 3]).write(to: photo)
    let digest = try H3PlatoReferenceArtifact.sourceDigest(photo)
    XCTAssertFalse(H3ImageAgent.isReferencePrepared(photo, cacheDirectory: cache))
    try H3PlatoReferenceArtifact.store(Data(repeating: 1, count: 4 * 2560 * 2), height: 4, width: 4,
      source: digest, directory: cache)
    XCTAssertTrue(H3ImageAgent.isReferencePrepared(photo, cacheDirectory: cache))
    let copy = project.appendingPathComponent("renamed.png")
    try FileManager.default.copyItem(at: photo, to: copy)
    XCTAssertTrue(H3ImageAgent.isReferencePrepared(copy, cacheDirectory: cache))
    XCTAssertFalse(H3ImageAgent.isReferencePrepared(photo, cacheDirectory: project.appendingPathComponent("other-cache")))
    try Data([3, 2, 1]).write(to: photo)
    XCTAssertFalse(H3ImageAgent.isReferencePrepared(photo, cacheDirectory: cache))
    let artifact = try H3PlatoReferenceArtifact.url(in: cache, source: digest)
    try Data([0]).write(to: artifact)
    XCTAssertFalse(H3ImageAgent.isReferencePrepared(copy, cacheDirectory: cache))
  }

  func testExactRegenerationValidatesTheSavedPromptWithoutCallingDirectorOrRequiringChatHistory() {
    let absent = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    var progress = [String]()
    XCTAssertThrowsError(try H3ImageAgent.runTurn(messages: [], references: [], width: 512, height: 512,
      seed: 9, models: .init(root: absent), output: absent, renderPrompt: "  ", helpers: absent,
      cancellation: .init(), progress: { progress.append($0) })) { error in
      XCTAssertTrue(error.localizedDescription.contains("image prompt"))
    }
    XCTAssertTrue(progress.isEmpty)
    XCTAssertThrowsError(try H3ImageAgent.runTurn(messages: [], references: [], width: 512, height: 512,
      seed: 9, models: .init(root: absent), output: absent, renderPrompt: "A new bloom.", helpers: absent,
      cancellation: .init(), progress: { progress.append($0) })) { error in
      XCTAssertTrue(error.localizedDescription.contains("model library"))
    }
    XCTAssertFalse(progress.contains(where: { $0.contains("Planning") }))
  }
}
