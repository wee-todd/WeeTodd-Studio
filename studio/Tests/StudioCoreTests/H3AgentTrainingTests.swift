import Foundation
import XCTest
@testable import StudioCore

final class H3AgentTrainingTests: XCTestCase {
  func testExplicitReviewReplacesPredictionAndExcludesUnreviewedData() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let store = H3AgentTrainingStore(directory: root.appendingPathComponent("collection"))
    let export = root.appendingPathComponent("actions.jsonl")
    let turn = H3ImageAgentTurn(role: "user", content: "Render the bowl from <Picture 1>.")
    let incorrect = H3ImageAgentResult(message: "Advice", prompt: nil, imageURL: nil)
    let id = try store.record(messages: [turn], referenceCount: 1, result: incorrect)
    _ = try store.record(messages: [.init(role: "user", content: "unreviewed-secret")], referenceCount: 0, result: incorrect)
    XCTAssertEqual(try store.exportReviewed(to: export), 0)
    XCTAssertThrowsError(try store.review(id: id, action: "render", message: "Now", prompt: " "))
    try store.review(id: id, action: "render", message: "Paint the bowl.", prompt: "A blue bowl from <Picture 1>.")
    XCTAssertEqual(try store.exportReviewed(to: export), 1)
    let data = try Data(contentsOf: export)
    let row = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: [[String: String]]])
    XCTAssertEqual(row["messages"]?.map { $0["role"] }, ["system", "user", "assistant"])
    XCTAssertEqual(row["messages"]?.last?["content"], H3ImageAgentResult(message: "Paint the bowl.", prompt: "A blue bowl from <Picture 1>.", imageURL: nil).historyContent)
    XCTAssertFalse(String(decoding: data, as: UTF8.self).contains("unreviewed-secret"))
    try store.review(id: id, action: "reply", message: "Use blue glaze.", prompt: "stale")
    XCTAssertNil(try store.reviewedTarget(id: id)?.prompt)
    let keep = store.directory.appendingPathComponent("keep.txt")
    try Data().write(to: keep)
    try store.removeAll()
    XCTAssertTrue(FileManager.default.fileExists(atPath: keep.path))
    XCTAssertEqual(try store.exportReviewed(to: export), 0)
  }

  func testEmptyModelRootListsAllPrerequisites() {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let missing = Set(H3ImageAgentModelPaths(root: root).missingFiles)
    XCTAssertTrue(missing.contains("chat_template.jinja"))
    XCTAssertTrue(missing.contains("minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors"))
    XCTAssertEqual(missing.count, 10)
  }
}
