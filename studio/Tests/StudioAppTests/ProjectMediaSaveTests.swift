import Foundation
import StudioCore
import XCTest
@testable import WeeToddStudio

final class ProjectMediaSaveTests: XCTestCase {
  private var folder: URL!
  private var file: URL { folder.appendingPathComponent("Original.weetodd") }

  override func setUpWithError() throws {
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try ProjectStorage.write(StudioProject(), to: file)
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: folder)
  }

  @MainActor func testImmediateRelaunchAfterSaveRestoresTheJustSavedEdit() throws {
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(file)
    store.change { $0.name = "Latest edit" }
    store.save()
    XCTAssertNil(store.error)
    let restart = StudioStore(dataDirectory: folder, restoreSession: false)
    restart.restoreAutosavedProject()
    XCTAssertEqual(restart.project.name, "Latest edit")
    XCTAssertEqual(restart.project, try ProjectStorage.read(file))
    XCTAssertEqual(restart.projectURL, file)
    XCTAssertFalse(restart.dirty)
  }

  @MainActor func testRestoringArchivedCurrentProjectPreservesRecencyAndArchive() throws {
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(file)
    let opened = try XCTUnwrap(store.projectMedia.catalog.projects.first)
    store.projectMedia.archive(opened)
    let catalogFile = folder.appendingPathComponent("ProjectMediaCatalog.json")
    let previous = try Data(contentsOf: catalogFile)

    let restart = StudioStore(dataDirectory: folder, restoreSession: false)
    restart.restoreAutosavedProject()
    XCTAssertEqual(restart.projectMedia.entryID, opened.id)
    let restored = try XCTUnwrap(restart.projectMedia.catalog.projects.first)
    XCTAssertTrue(restored.isArchived)
    XCTAssertEqual(restored.lastOpened, opened.lastOpened)
    XCTAssertEqual(try Data(contentsOf: catalogFile), previous)
  }

  @MainActor func testSaveFollowsRegisteredFileAfterItMovesAndLeavesTheReplacementAlone() throws {
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(file)
    let originalID = try XCTUnwrap(store.projectMedia.entryID)
    let moved = folder.appendingPathComponent("Moved.weetodd")
    try FileManager.default.moveItem(at: file, to: moved)
    // A Finder duplicate can carry the same document UUID and exact JSON.
    try FileManager.default.copyItem(at: moved, to: file)
    let replacement = try Data(contentsOf: file)

    store.change { $0.name = "Edit to original" }
    store.save()
    XCTAssertNil(store.error)
    XCTAssertFalse(store.dirty)
    XCTAssertEqual(store.projectURL?.resolvingSymlinksInPath(), moved.resolvingSymlinksInPath())
    XCTAssertEqual(try Data(contentsOf: file), replacement)
    XCTAssertEqual(try ProjectStorage.read(moved).name, "Edit to original")
    XCTAssertEqual(store.projectMedia.catalog.match(at: moved, projectID: store.project.id)?.id, originalID)
    XCTAssertEqual(store.projectMedia.catalog.projects.count, 1)
  }

  @MainActor func testSaveRefusesReplacementWhenTheRegisteredFileIsGone() throws {
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(file)
    let before = try ProjectStorage.read(file)
    try ProjectStorage.write(before, to: file)
    let replacement = try Data(contentsOf: file)
    store.change { $0.name = "Unsaved changes" }
    store.save()
    XCTAssertTrue(store.error?.contains("Save Project As") == true)
    XCTAssertTrue(store.dirty)
    XCTAssertEqual(try Data(contentsOf: file), replacement)
  }

  @MainActor func testMovedFolderRebasesOnlyOriginalRelativeMediaOnSave() throws {
    let original = folder.appendingPathComponent("Collection", isDirectory: true)
    let moved = folder.appendingPathComponent("Renamed", isDirectory: true)
    try FileManager.default.createDirectory(at: original, withIntermediateDirectories: true)
    let url = original.appendingPathComponent("Movie.weetodd")
    let absolute = folder.appendingPathComponent("Library.png").path
    let edited = folder.appendingPathComponent("Alternative.png").path
    var document = StudioProject()
    document.assets = [
      MediaAsset(name: "Collected", kind: .image, path: "Photo.png"),
      MediaAsset(name: "Absolute", kind: .image, path: absolute),
      MediaAsset(name: "Changed", kind: .image, path: "Alternate.png")
    ]
    try ProjectStorage.write(document, to: url)
    let store = StudioStore(dataDirectory: folder, restoreSession: false)
    store.load(url)
    store.change { $0.assets[2].path = edited }
    try FileManager.default.moveItem(at: original, to: moved)
    store.save()
    XCTAssertNil(store.error)
    let relocated = try ProjectStorage.read(moved.appendingPathComponent("Movie.weetodd"))
    let expected = moved.appendingPathComponent("Photo.png").resolvingSymlinksInPath()
    XCTAssertEqual(URL(fileURLWithPath: relocated.assets[0].path).resolvingSymlinksInPath(), expected)
    XCTAssertEqual(relocated.assets[1].path, absolute)
    XCTAssertEqual(relocated.assets[2].path, edited)
    XCTAssertEqual(store.project, relocated)
  }
}
