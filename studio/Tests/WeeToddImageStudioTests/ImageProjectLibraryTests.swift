import Foundation
import XCTest
@testable import WeeToddImageStudio

final class ImageProjectLibraryTests: XCTestCase {
  private var folder: URL!
  private let png = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9WHh0FkAAAAASUVORK5CYII=")!

  override func setUpWithError() throws {
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: folder.appendingPathComponent("References"), withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws { try FileManager.default.removeItem(at: folder) }

  func testLegacyLibraryRecoversAttachmentsAndOrphansWithoutMovingThem() throws {
    for version in [1, 2] {
      let id = UUID(), oldID = UUID(), orphanID = UUID(), chatID = UUID()
      let path = "References/\(id).png", orphanPath = "References/\(orphanID).png"
      try png.write(to: folder.appendingPathComponent(orphanPath))
      let draftRef = ProjectReference(id: id, name: "Light.png", path: path, roleDescription: "Lighting")
      let turnRef = ProjectReference(id: oldID, name: "Light.png", path: path, roleDescription: "Subject")
      let take = ImageExchange(id: UUID(), submitted: Date(), user: "Original", references: [turnRef], canvas: .square, seed: 4)
      var draft = ImageDraft()
      draft.references = [draftRef]
      let chat = ImageChat(id: chatID, draft: draft, exchanges: [take])
      let legacyChat = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(chat)) as? [String: Any])
      var manifest: [String: Any] = ["version": version, "id": chatID.uuidString, "title": "Study"]
      if version == 1 {
        manifest["draft"] = legacyChat["draft"]
        manifest["exchanges"] = legacyChat["exchanges"]
      } else {
        manifest["chats"] = [legacyChat, ["id": UUID().uuidString, "draft": legacyChat["draft"]!, "exchanges": []]]
        manifest["selectedChatID"] = chatID.uuidString
      }
      try JSONSerialization.data(withJSONObject: manifest).write(to: folder.appendingPathComponent("project.json"))
      let project = try ImageProject.read(folder)
      XCTAssertEqual(Set(project.references.map(\.path)), [path, orphanPath])
      XCTAssertEqual(project.references.first { $0.path == orphanPath }?.id, orphanID)
      XCTAssertEqual(project.references.first { $0.path == path }?.name, "Light.png")
      XCTAssertTrue(project.references.allSatisfy { $0.roleDescription == nil })
      XCTAssertEqual(project.draft.references, [draftRef])
      XCTAssertEqual(project.exchanges[0].references, [turnRef])
      try project.write(folder)
      XCTAssertEqual(try ImageProject.read(folder).references, project.references)
      try FileManager.default.removeItem(at: folder.appendingPathComponent(orphanPath))
    }
  }

  func testGalleryRetainsIndependentChatAndTakeDestinationsAndPromptsRoundTrip() throws {
    var project = ImageProject(title: "Lookbook")
    var first = ImageExchange(id: UUID(), submitted: Date(timeIntervalSince1970: 2), user: "Blue", references: [], canvas: .square, seed: 0)
    first.imagePath = "Takes/blue.png"; first.state = .complete
    var second = ImageExchange(id: UUID(), submitted: Date(timeIntervalSince1970: 3), user: "Red", references: [], canvas: .square, seed: 0)
    second.imagePath = "Takes/red.png"; second.state = .complete; second.regeneratedFrom = first.id
    project.exchanges = [first]
    let otherID = UUID()
    project.chats.append(ImageChat(id: otherID, exchanges: [second]))
    project.savedPrompts = [SavedImagePrompt(text: "Front light on frosted glass")]
    try project.write(folder)
    let restored = try ImageProject.read(folder)
    XCTAssertEqual(restored.generations.map(\.id), [second.id, first.id])
    XCTAssertEqual(restored.generations.map(\.chatID), [otherID, project.selectedChatID])
    XCTAssertEqual(restored.generations.map(\.path), ["Takes/red.png", "Takes/blue.png"])
    XCTAssertEqual(restored.generations.first?.turn.regeneratedFrom, first.id)
    XCTAssertEqual(restored.savedPrompts, project.savedPrompts)
  }

  func testRepeatedFilesUseOriginalLibraryIdentityWithoutDuplicateCopies() throws {
    let first = folder.appendingPathComponent("color.png"), copy = folder.appendingPathComponent("renamed.png")
    try png.write(to: first)
    try png.write(to: copy)
    let imported = try ImageProject.importReferences([first, copy], into: folder)
    XCTAssertEqual(imported.count, 1)
    let repeated = try ImageProject.importReferences([copy, first], into: folder, existing: imported)
    XCTAssertEqual(repeated, imported)
    XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.appendingPathComponent("References").path).count, 1)
  }

  func testFailedImportPreservesAnExistingMatchAndRollsBackOnlyNewCopies() throws {
    let first = folder.appendingPathComponent("first.png"), other = folder.appendingPathComponent("second.png")
    try (png + Data([1])).write(to: first)
    try (png + Data([2])).write(to: other)
    let original = try ImageProject.importReferences([first], into: folder)
    XCTAssertThrowsError(try ImageProject.importReferences([first, other, folder.appendingPathComponent("missing.png")],
      into: folder, existing: original))
    let files = try FileManager.default.contentsOfDirectory(atPath: folder.appendingPathComponent("References").path)
    XCTAssertEqual(files, [(original[0].path as NSString).lastPathComponent])
    XCTAssertEqual(try Data(contentsOf: ImageProject.file(original[0].path, in: folder)), png + Data([1]))
    let different = try ImageProject.importReferences([other], into: folder, existing: original)
    XCTAssertNotEqual(original[0].id, different[0].id)
  }

  func testUnsafeLibraryEntryOrConflictingIDsCannotOpen() throws {
    let id = UUID()
    var project = ImageProject(title: "Album")
    project.references = [ProjectReference(id: id, name: "Invalid", path: "../other.png")]
    try project.write(folder)
    XCTAssertThrowsError(try ImageProject.read(folder))
    project.references = [ProjectReference(id: id, name: "One", path: "References/one.png"),
      ProjectReference(id: id, name: "Two", path: "References/two.png")]
    try project.write(folder)
    XCTAssertThrowsError(try ImageProject.read(folder))
  }

  func testOrphanScanSkipsSymlinksAndNonImages() throws {
    let outside = folder.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
    try png.write(to: outside)
    defer { try? FileManager.default.removeItem(at: outside) }
    let dir = folder.appendingPathComponent("References")
    try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent("\(UUID()).png"), withDestinationURL: outside)
    try Data("invalid".utf8).write(to: dir.appendingPathComponent("\(UUID()).png"))
    try ImageProject(title: "Album").write(folder)
    XCTAssertTrue(try ImageProject.read(folder).references.isEmpty)
  }
}
