import Foundation
import StudioCore
import XCTest
@testable import WeeToddImageStudio

final class ImageStudioStoreTests: XCTestCase {
  private var directory: URL!
  private var defaults: UserDefaults!
  private var domain: String!

  override func setUpWithError() throws {
    directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    domain = "ImageStudioTests." + UUID().uuidString
    defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
  }
  override func tearDownWithError() throws {
    defaults.removePersistentDomain(forName: domain)
    if FileManager.default.fileExists(atPath: directory.path) { try FileManager.default.removeItem(at: directory) }
  }

  @MainActor private func finished(_ store: ImageStudioStore) async throws {
    for _ in 0..<300 where store.busy { try await Task.sleep(nanoseconds: 10_000_000) }
    XCTAssertFalse(store.busy)
  }

  @MainActor func testTurnCompletesInOriginalProjectAndReopensWithOriginalInputs() async throws {
    let png = try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9WHh0FkAAAAASUVORK5CYII="))
    let secondPNG = png + Data("second image".utf8)
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, refs, width, height, seed, _, output, _ in
      XCTAssertEqual(try refs.map { try Data(contentsOf: $0) }, [secondPNG, png])
      XCTAssertEqual(width, 576); XCTAssertEqual(height, 1024); XCTAssertEqual(seed, 15)
      try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
      let image = output.appendingPathComponent("image.png")
      try FileManager.default.copyItem(at: refs[0], to: image)
      return H3ImageAgentResult(message: "Here is the portrait.", prompt: "A portrait", imageURL: image)
    }
    store.setModelRoot(directory)
    let projectFolder = try XCTUnwrap(store.folder)
    let a = directory.appendingPathComponent("first.png"), b = directory.appendingPathComponent("second.png")
    try png.write(to: a); try secondPNG.write(to: b)
    await store.attach([b, a]); try FileManager.default.removeItem(at: b)
    store.editDraft {
      $0.text = "Make a portrait"; $0.canvas = .portrait; $0.seed = "15"
      $0.references[0].roleDescription = "Subject"; $0.references[1].roleDescription = "Lighting"
    }
    store.send(); store.create(title: "Another project")
    XCTAssertNotEqual(store.folder, projectFolder)
    try await finished(store)
    XCTAssertTrue(try XCTUnwrap(store.project).exchanges.isEmpty)
    store.open(projectFolder)
    let exchange = try XCTUnwrap(store.project?.exchanges.first)
    XCTAssertEqual(exchange.state, .complete); XCTAssertEqual(store.previewID, exchange.id)
    XCTAssertEqual(exchange.references.map(\.name), ["second.png", "first.png"])
    XCTAssertNil(exchange.trainingID)
    let request = try JSONDecoder().decode(ImageTurnRequest.self, from: Data(contentsOf: projectFolder.appendingPathComponent(exchange.takePath + "/request.json")))
    XCTAssertEqual(request.messages, [.init(role: "user", content: "Make a portrait\nAttached photo roles\n<Picture 1>: Subject\n<Picture 2>: Lighting")])
    XCTAssertEqual(request.seed, 15)
    XCTAssertEqual(store.project?.history.last?.content, exchange.assistantHistory)
    XCTAssertEqual(request.references, exchange.references)
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.folder, projectFolder); XCTAssertEqual(reopened.previewID, exchange.id)
    XCTAssertEqual(reopened.modelRoot?.path, directory.path)
  }

  @MainActor func testCancelRestoresExactDraftAndDoesNotPolluteHistory() async throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, _, _, _, _, _, _, _ in
      try await Task.sleep(nanoseconds: 3_000_000_000)
      return .init(message: "Unused", prompt: nil, imageURL: nil)
    }
    store.setModelRoot(directory)
    store.editDraft { $0.text = "Draw a vase"; $0.seed = "0"; $0.canvas = .landscape }
    store.send(); store.cancel(); try await finished(store)
    let turn = try XCTUnwrap(store.project?.exchanges.first)
    XCTAssertEqual(turn.state, .cancelled); XCTAssertEqual(store.project?.history, [])
    store.restore(turn); try store.flushDraft()
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.project?.draft.text, "Draw a vase"); XCTAssertEqual(reopened.project?.draft.seed, "0")
    XCTAssertEqual(reopened.project?.draft.canvas, .landscape)
  }

  @MainActor func testInterruptedTurnRecoversAndTrainingOptInIsProspective() async throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, _, _, _, _, _, _, _ in
      .init(message: "A blue sky.", prompt: nil, imageURL: nil)
    }
    store.setModelRoot(directory)
    store.editDraft { $0.text = "What color is the sky?" }; store.send()
    store.setRecording(true)
    try await finished(store)
    XCTAssertNil(store.project?.exchanges.last?.trainingID)
    store.editDraft { $0.text = "Again?" }; store.send(); try await finished(store)
    let recorded = try XCTUnwrap(store.project?.exchanges.last)
    XCTAssertNotNil(recorded.trainingID)
    let originalEpoch = try XCTUnwrap(recorded.trainingEpoch)
    let correction = ImageFeedback(action: "render", message: "A sky study.", prompt: "Blue sky, watercolour")
    try store.saveFeedback(for: recorded, feedback: correction)
    XCTAssertEqual(try store.priorFeedback(for: recorded), correction)
    let jsonl = directory.appendingPathComponent("reviewed.jsonl")
    await store.exportReviewed(to: jsonl)
    let row = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: jsonl)) as? [String: [[String: String]]])
    let content = try XCTUnwrap(row["messages"]?.last?["content"])
    let target = try JSONDecoder().decode([String: String].self, from: Data(content.utf8))
    XCTAssertEqual(target, ["action": "render", "message": correction.message, "prompt": correction.prompt])
    store.clearTraining(); XCTAssertNotEqual(store.trainingEpoch, originalEpoch)
    var interrupted = try XCTUnwrap(store.project)
    interrupted.exchanges[0].state = .running
    try interrupted.write(try XCTUnwrap(store.folder))
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.project?.exchanges.first?.state, .interrupted)
    XCTAssertEqual(reopened.project?.exchanges.count, 2)
  }

  func testProjectMediaCannotEscapeViaRelativeOrSymlinkPath() throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: directory.appendingPathComponent("References"), withDestinationURL: directory.deletingLastPathComponent())
    for path in ["../outside.png", "/tmp/outside.png", "References/outside.png"] {
      XCTAssertThrowsError(try ImageProject.file(path, in: directory))
    }
  }
}
