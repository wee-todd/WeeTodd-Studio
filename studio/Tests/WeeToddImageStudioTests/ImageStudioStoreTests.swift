import Foundation
import ImageIO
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

  @MainActor func testLiveDraftIsScopedToItsRunningChatAndClearsOnStop() async throws {
    let bitmap = try XCTUnwrap(CGContext(data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 32,
      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.makeImage())
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, _, _, _, _, _, _, _, _, _, _, preview, _ in
      preview?(.init(image: bitmap, stage: .sampling(step: 2, total: 6)))
      preview?(.init(image: bitmap, stage: .sampling(step: 1, total: 6)))
      try await Task.sleep(for: .seconds(15))
      return .init(message: "finished", prompt: nil, imageURL: nil)
    }
    store.setModelRoot(directory)
    let original = try XCTUnwrap(store.project?.selectedChatID)
    let folder = try XCTUnwrap(store.folder)
    store.editDraft { $0.text = "Draw a cup" }; store.send()
    for _ in 0..<100 where store.livePreview == nil { try await Task.sleep(for: .milliseconds(10)) }
    XCTAssertEqual(store.livePreview?.stage, .sampling(step: 2, total: 6))
    store.newChat(); XCTAssertNil(store.livePreview)
    store.openChat(original); XCTAssertNotNil(store.livePreview)
    store.create(title: "Another project"); XCTAssertNil(store.livePreview)
    store.open(folder); XCTAssertNotNil(store.livePreview)
    store.cancel(); try await finished(store)
    XCTAssertNil(store.livePreview)
    XCTAssertNil(store.project?.exchanges.last?.imagePath)
  }

  @MainActor func testTurnCompletesInOriginalProjectAndReopensWithOriginalInputs() async throws {
    let png = try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9WHh0FkAAAAASUVORK5CYII="))
    let secondPNG = png + Data("second image".utf8)
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, refs, width, height, seed, _, output, _, _, _, _, _, _ in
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

  @MainActor func testRenamePersistsWithoutMovingTheProjectOrLosingItsDraft() throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    let id = try XCTUnwrap(store.project?.id)
    let folder = try XCTUnwrap(store.folder)
    store.editDraft { $0.text = "An unfinished brief" }
    XCTAssertThrowsError(try store.rename(projectID: UUID(), to: "Wrong project"))
    XCTAssertThrowsError(try store.rename(projectID: id, to: "  "))
    try store.rename(projectID: id, to: "  Stage portraits  ")
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.project?.title, "Stage portraits")
    XCTAssertEqual(reopened.recent.first?.title, "Stage portraits")
    XCTAssertEqual(reopened.folder, folder)
    XCTAssertEqual(reopened.project?.id, id)
    XCTAssertEqual(reopened.project?.draft.text, "An unfinished brief")
  }

  @MainActor func testChatsIsolateHistoryDraftsAndRunningTurnsAndRestoreTheirSelection() async throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { messages, _, width, height, _, _, _, mode, _, _, _, _, _ in
      XCTAssertEqual(messages.count, 1)
      XCTAssertEqual(width, 768); XCTAssertEqual(height, 768)
      XCTAssertEqual(mode, .relayVSR)
      return .init(message: "Saved reply", prompt: nil, imageURL: nil)
    }
    store.setModelRoot(directory)
    let firstID = try XCTUnwrap(store.project?.selectedChatID)
    store.editDraft { $0.text = "A copper lantern"; $0.canvas.mode = .relayVSR }
    store.send()
    store.newChat()
    let secondID = try XCTUnwrap(store.project?.selectedChatID)
    XCTAssertNotEqual(firstID, secondID)
    XCTAssertEqual(store.project?.history, [])
    store.editDraft { $0.text = "Keep this second draft"; $0.seed = "45" }
    try await finished(store)
    XCTAssertEqual(store.project?.draft.text, "Keep this second draft")
    XCTAssertEqual(store.project?.exchanges.count, 0)
    store.openChat(firstID)
    XCTAssertEqual(store.project?.exchanges.first?.reply, "Saved reply")
    XCTAssertEqual(store.project?.selectedChat.title, "A copper lantern")
    XCTAssertEqual(store.project?.history.count, 2)
    XCTAssertEqual(store.project?.draft.canvas.mode, .relayVSR)
    store.openChat(secondID)
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.project?.selectedChatID, secondID)
    XCTAssertEqual(reopened.project?.draft.seed, "45")
    XCTAssertEqual(reopened.project?.draft.text, "Keep this second draft")
    XCTAssertEqual(reopened.project?.chats.count, 2)
    XCTAssertEqual(reopened.project?.history, [])
  }

  @MainActor func testRecentListDeduplicatesAliasesToTheSameProject() throws {
    let original = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    let projectFolder = try XCTUnwrap(original.folder)
    let alias = directory.appendingPathComponent("Alias")
    try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: projectFolder)
    defaults.set([alias.path, projectFolder.path], forKey: "imageProjects")
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.recent.count, 1)
    XCTAssertEqual(reopened.project?.id, original.project?.id)
  }

  @MainActor func testDismissedComposerCannotWriteIntoTheNewChat() throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    let first = try XCTUnwrap(store.project?.selectedChatID)
    store.editDraft(in: first) { $0.text = "Original draft" }
    store.newChat()
    store.editDraft(in: first) { $0.text = "Late text field commit" }
    store.send(in: first)
    XCTAssertEqual(store.project?.draft.text, "")
    XCTAssertTrue(store.project?.exchanges.isEmpty == true)
    store.openChat(first)
    XCTAssertEqual(store.project?.draft.text, "Original draft")
  }

  func testLegacyProjectBecomesOneChatWithoutMovingTakes() throws {
    let id = UUID(), exchangeID = UUID()
    let old: [String: Any] = ["version":1, "title":"Archive", "id":id.uuidString,
      "draft":["text":"unfinished","seed":"42","references":[],"canvas":"largeSquare"] as [String: Any],
      "exchanges":[["id":exchangeID.uuidString,"submitted":0,"user":"First take","seed":42,
                    "references":[],"canvas":"portrait","state":"complete","reply":"Here it is.",
                    "imagePath":"Takes/first/Output/still/image.png"] as [String: Any]]]
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try JSONSerialization.data(withJSONObject: old).write(to: directory.appendingPathComponent("project.json"))
    var restored = try ImageProject.read(directory)
    XCTAssertEqual(restored.chats.count, 1); XCTAssertEqual(restored.selectedChatID, id)
    XCTAssertEqual(restored.draft.text, "unfinished"); XCTAssertEqual(restored.draft.canvas.width, 1024)
    XCTAssertEqual(restored.exchanges.first?.canvas.width, 576)
    XCTAssertEqual(restored.exchanges.first?.imagePath, "Takes/first/Output/still/image.png")
    restored.title = "Updated"; try restored.write(directory)
    XCTAssertEqual(try ImageProject.read(directory).exchanges.first?.id, exchangeID)
  }

  @MainActor func testCancelRestoresExactDraftAndDoesNotPolluteHistory() async throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, _, _, _, _, _, _, _, _, _, _, _, _ in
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
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, _, _, _, _, _, _, _, _, _, _, _, _ in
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

  @MainActor func testGalleryReopensOriginalAndRegeneratesIntoThatChat() async throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults) { _, _, width, height, seed, _, output, _, cache, prompt, format, _, _ in
      XCTAssertEqual(cache?.lastPathComponent, "ReferenceEmbeddings")
      if let prompt {
        XCTAssertEqual(prompt, "The exact revised caption.")
        XCTAssertEqual([width, height], [576, 1024])
        XCTAssertEqual(seed, 13)
        XCTAssertEqual(format, .png)
      }
      try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
      let image = output.appendingPathComponent("image.png")
      try Data([1]).write(to: image)
      return .init(message: "Done", prompt: prompt ?? "An enhanced caption.", imageURL: image)
    }
    store.setModelRoot(directory)
    let chat = try XCTUnwrap(store.project?.selectedChatID)
    store.editDraft { $0.text = "Make a still"; $0.seed = "42" }
    store.send(); try await finished(store)
    let original = try XCTUnwrap(store.project?.exchanges.first)
    store.editDraft { $0.text = "Keep this draft" }
    store.newChat()
    store.focusGeneration(chatID: chat, turnID: original.id)
    XCTAssertEqual(store.project?.selectedChatID, chat)
    XCTAssertEqual(store.focusedGeneration?.turnID, original.id)
    let focus = store.focusedGeneration
    store.focusGeneration(chatID: chat, turnID: original.id)
    XCTAssertNotEqual(store.focusedGeneration, focus)
    store.savePrompt(try XCTUnwrap(original.renderPrompt))
    store.savePrompt("  An enhanced caption. ")
    XCTAssertEqual(store.project?.savedPrompts.count, 1)
    XCTAssertTrue(store.regenerate(original, prompt: "The exact revised caption.", canvas: .portrait,
                                   seed: "13", references: [], masterFormat: .png))
    try await finished(store)
    let project = try XCTUnwrap(store.project)
    let replay = try XCTUnwrap(project.exchanges.last)
    XCTAssertEqual(project.draft.text, "Keep this draft")
    XCTAssertEqual(replay.regeneratedFrom, original.id)
    XCTAssertNotEqual(replay.id, original.id)
    XCTAssertEqual(replay.masterFormat, .png)
    XCTAssertEqual(project.exchanges.first?.renderPrompt, "An enhanced caption.")
    XCTAssertEqual(project.generations.count, 2)
    let request = try JSONDecoder().decode(ImageTurnRequest.self, from: Data(contentsOf:
      try XCTUnwrap(store.folder).appendingPathComponent(replay.takePath + "/request.json")))
    XCTAssertEqual(request.regeneratedFrom, original.id)
    XCTAssertEqual(request.renderPrompt, replay.renderPrompt)
    XCTAssertEqual(request.masterFormat, .png)
  }

  @MainActor func testEmbeddingPoliciesAndManualPreparationAreProjectScoped() async throws {
    let store = ImageStudioStore(dataDirectory: directory, defaults: defaults, prepareReference: { source, _, cache in
      try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
      try Data().write(to: cache.appendingPathComponent(source.lastPathComponent))
    }, checkReference: { source, cache in
      FileManager.default.fileExists(atPath: cache.appendingPathComponent(source.lastPathComponent).path)
    })
    store.setModelRoot(directory)
    let png = try XCTUnwrap(Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9WHh0FkAAAAASUVORK5CYII="))
    let files = try (0..<3).map { index in
      let file = directory.appendingPathComponent("source-\(index).png")
      try (png + Data([UInt8(index)])).write(to: file)
      return file
    }
    await store.attach([files[0]])
    let folder = try XCTUnwrap(store.folder)
    XCTAssertNotNil(store.embeddingQuestion)
    store.create(title: "Other")
    XCTAssertNil(store.embeddingQuestion)
    store.open(folder)
    store.answerEmbeddingQuestion(try XCTUnwrap(store.embeddingQuestion), prepare: false)
    let first = try XCTUnwrap(store.project?.references.first)
    XCTAssertEqual(store.embeddingStatus(first), "On demand")
    store.prepareEmbedding(first)
    await store.preparationTask?.value
    XCTAssertEqual(store.embeddingStatus(first), "Ready")
    store.toggleReference(first)
    store.discussImage(try ImageProject.file(first.path, in: folder), turn: nil)
    XCTAssertEqual(store.project?.draft.references.map(\.id), [first.id])
    XCTAssertEqual(store.project?.draft.text, "What do you see in <Picture 1>?")
    store.editDraft { $0.text = "Inspect the highlights." }
    store.discussImage(try ImageProject.file(first.path, in: folder), turn: nil)
    XCTAssertEqual(store.project?.draft.text, "Inspect the highlights.")
    store.setEmbeddingPolicy(.automatic)
    await store.attach([files[1]])
    await store.preparationTask?.value
    XCTAssertNil(store.embeddingQuestion)
    XCTAssertEqual(store.embeddingStatus(try XCTUnwrap(store.project?.references.last)), "Ready")
    store.setEmbeddingPolicy(.whenGenerating)
    await store.attach([files[2]])
    XCTAssertNil(store.embeddingQuestion)
    XCTAssertNil(store.preparationTask)
    XCTAssertEqual(store.embeddingStatus(try XCTUnwrap(store.project?.references.last)), "On demand")
    await store.attach([files[0]])
    XCTAssertEqual(store.project?.references.count, 3)
    let reopened = ImageStudioStore(dataDirectory: directory, defaults: defaults)
    XCTAssertEqual(reopened.embeddingPolicy, .whenGenerating)
  }

  func testProjectMediaCannotEscapeViaRelativeOrSymlinkPath() throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(at: directory.appendingPathComponent("References"), withDestinationURL: directory.deletingLastPathComponent())
    for path in ["../outside.png", "/tmp/outside.png", "References/outside.png"] {
      XCTAssertThrowsError(try ImageProject.file(path, in: directory))
    }
  }
}
