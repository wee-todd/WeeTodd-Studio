import AVFoundation
import StudioCore
import XCTest
@testable import WeeToddStudio

final class ProjectMediaSessionTests: XCTestCase {
  @MainActor func testSwitchProjectsAndRelaunchRestoresTheTakeFrameAndLoop() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let movie = folder.appendingPathComponent("First.weetodd")
    let other = folder.appendingPathComponent("Other.weetodd")
    var project = StudioProject()
    let photo = MediaAsset(name: "Reference", kind: .image, path: folder.appendingPathComponent("photo.png").path)
    let take = MediaAsset(name: "Retake", kind: .video, path: folder.appendingPathComponent("clip.mov").path)
    project.assets = [photo, take]
    try ProjectStorage.write(project, to: movie)
    try FileManager.default.copyItem(at: movie, to: other)
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(movie)
    let library = store.projectMedia
    library.select(.asset(take.id))
    let outgoing = try XCTUnwrap(library.selection)
    let cursor = CMTime(value: 83, timescale: 24)
    outgoing.edit {
      $0.cursor = cursor
      $0.inPoint = CMTime(value: 318, timescale: 100)
      $0.outPoint = CMTime(value: 390, timescale: 100)
      $0.loopEnabled = true
    }
    store.load(other)
    library.select(.asset(photo.id))
    outgoing.edit { $0.cursor = .zero }
    store.load(movie)
    library.restoreSelection(in: store.project.reviewMedia())
    let first = try XCTUnwrap(library.selection)
    XCTAssertEqual(first.review.mediaID, .asset(take.id))
    XCTAssertEqual(first.review.cursor, cursor)
    XCTAssertTrue(first.review.loopEnabled)
    library.select(.asset(photo.id))
    library.select(.asset(take.id))
    XCTAssertEqual(library.selection?.review, first.review)
    library.capture()
    let restored = StudioStore(dataDirectory: folder, restoreSession: false)
    restored.restoreAutosavedProject()
    XCTAssertEqual(restored.projectURL, movie)
    restored.projectMedia.restoreSelection(in: restored.project.reviewMedia())
    XCTAssertEqual(restored.projectMedia.selection?.review, first.review)
    XCTAssertFalse(restored.dirty)
  }

  @MainActor func testOpeningTheActiveFileForReviewPreservesUnsavedEdits() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let movie = folder.appendingPathComponent("Edited.weetodd")
    try ProjectStorage.write(StudioProject(), to: movie)
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.openForReview(movie)
    store.change { $0.name = "Still editing" }
    let session = store.documentSessionID
    store.openForReview(movie)
    XCTAssertEqual(store.documentSessionID, session)
    XCTAssertEqual(store.project.name, "Still editing")
    XCTAssertTrue(store.dirty)
    XCTAssertTrue(store.showProjectMedia)
    XCTAssertNotEqual(try ProjectStorage.read(movie).name, store.project.name)
  }

  @MainActor func testDirtyRecoveryIsNeverSilentlyBoundToLastFile() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let movie = folder.appendingPathComponent("Original.weetodd")
    var document = StudioProject()
    try ProjectStorage.write(document, to: movie)
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(movie)
    document.name = "Pending work"
    try ProjectStorage.write(document, to: folder.appendingPathComponent("Autosave.weetodd"))
    let restarted = StudioStore(dataDirectory: folder, restoreSession: false)
    restarted.restoreAutosavedProject()
    XCTAssertTrue(restarted.dirty)
    XCTAssertNil(restarted.projectURL)
    XCTAssertEqual(restarted.project.name, "Pending work")
    XCTAssertNotEqual(try ProjectStorage.read(movie).name, document.name)
  }
}
