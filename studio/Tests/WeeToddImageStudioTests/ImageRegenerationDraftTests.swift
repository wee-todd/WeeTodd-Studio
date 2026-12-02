import Foundation
import XCTest
@testable import WeeToddImageStudio

final class ImageRegenerationDraftTests: XCTestCase {
  func testReloadingSettingsPreservesEditedPromptAndReferenceOrder() {
    let first = ProjectReference(id: UUID(), name: "Subject", path: "References/a.png", roleDescription: "face")
    let second = ProjectReference(id: UUID(), name: "Jacket", path: "References/b.png", roleDescription: "clothing")
    let canvas = ImageCanvas(ratio: .portrait, tenths: 17, mode: .relayVSR)
    var original = ImageExchange(id: UUID(), submitted: Date(), user: "Combine both photos.",
      references: [first, second], canvas: canvas, seed: .max)
    original.renderPrompt = "Photo of the person in picture 1 wearing the jacket in picture 2."
    var draft = ImageRegenerationDraft(original: original, masterFormat: .lossless)

    XCTAssertEqual(draft.inputs.text, original.renderPrompt)
    XCTAssertEqual(draft.inputs.references, [first, second])
    XCTAssertEqual(draft.inputs.canvas, canvas)
    XCTAssertEqual(draft.inputs.fixedSeed, UInt32.max)
    XCTAssertEqual(draft.masterFormat, .lossless)

    draft.inputs.text = "Swap the subject and clothing sources."
    draft.editReferences { $0.swapAt(0, 1) }
    let editedCaption = draft.inputs.text
    draft.loadSettings(canvas: .square, seed: "", masterFormat: .png)
    XCTAssertEqual(draft.inputs.text, editedCaption)
    XCTAssertEqual(draft.inputs.references, [second, first])
    XCTAssertEqual(draft.inputs.canvas, .square)
    XCTAssertTrue(draft.inputs.validSeed)
    XCTAssertNil(draft.inputs.fixedSeed)
    XCTAssertEqual(draft.masterFormat, .png)
    XCTAssertEqual(original.references, [first, second])
  }

  func testRoleEditsReplacePriorDirectionsAndReorderCaptionLabelsBySource() {
    let person = ProjectReference(id: UUID(), name: "Person", path: "References/a.png", roleDescription: "subject")
    let room = ProjectReference(id: UUID(), name: "Room", path: "References/b.png", roleDescription: "lighting")
    var original = ImageExchange(id: UUID(), submitted: Date(), user: "Draw.", references: [person, room], canvas: .square, seed: 7)
    original.renderPrompt = "  Place the person from <Picture 1> in the room from <Picture 2>.\n"
    var draft = ImageRegenerationDraft(original: original, masterFormat: .png)
    XCTAssertEqual(draft.inputs.text, original.renderPrompt)

    draft.editReferences { $0[1].roleDescription = "lighting only" }
    XCTAssertNil(draft.referenceIssue)
    XCTAssertTrue(draft.inputs.text.hasSuffix("<Picture 2> — lighting only"))
    draft.editReferences { $0[1].roleDescription = "entire room" }
    draft.editReferences { $0.swapAt(0, 1) }
    XCTAssertNil(draft.referenceIssue)
    XCTAssertTrue(draft.inputs.text.hasPrefix("  Place the person from <Picture 2> in the room from <Picture 1>.\n"))
    XCTAssertTrue(draft.inputs.text.hasSuffix("<Picture 1> — entire room\n<Picture 2> — subject"))
    XCTAssertFalse(draft.inputs.text.contains("lighting only"))
    XCTAssertEqual(draft.inputs.text.components(separatedBy: "Reference directions").count, 2)

    var nextTake = ImageExchange(id: UUID(), submitted: Date(), user: "Rerun", references: draft.inputs.references, canvas: .square, seed: 7)
    nextTake.renderPrompt = draft.inputs.text
    var chained = ImageRegenerationDraft(original: nextTake, masterFormat: .png)
    XCTAssertEqual(chained.inputs.text, nextTake.renderPrompt)
    chained.editReferences { $0[0].roleDescription = "furniture" }
    XCTAssertFalse(chained.inputs.text.contains("entire room"))
    XCTAssertTrue(chained.inputs.text.contains("<Picture 1> — furniture"))
    XCTAssertEqual(chained.inputs.text.components(separatedBy: "Reference directions").count, 2)

    draft.editReferences { $0.swapAt(0, 1) }
    draft.editReferences { $0[1].roleDescription = "lighting" }
    XCTAssertEqual(draft.inputs.text, original.renderPrompt)
  }

  func testRemovedSourceCannotSilentlyBindToAnotherAndNewSlotsGetDirections() {
    let a = ProjectReference(id: UUID(), name: "One", path: "References/a.png")
    let b = ProjectReference(id: UUID(), name: "Two", path: "References/b.png", roleDescription: "clothing")
    var original = ImageExchange(id: UUID(), submitted: Date(), user: "Draw.", references: [a], canvas: .square, seed: 1)
    original.renderPrompt = "Render <Picture 1>."
    var draft = ImageRegenerationDraft(original: original, masterFormat: .png)
    draft.editReferences { $0.append(b) }
    XCTAssertTrue(draft.inputs.text.contains("<Picture 2> — clothing"))
    XCTAssertNil(draft.referenceIssue)
    draft.editReferences { $0.removeFirst() }
    XCTAssertTrue(draft.inputs.text.contains("Render <Picture 1 removed>."))
    XCTAssertTrue(draft.inputs.text.contains("<Picture 1> — clothing"))
    XCTAssertTrue(draft.referenceIssue?.contains("<Picture 1 removed>") == true)
    draft.inputs.text = "Render <picture 1>."
    XCTAssertNotNil(draft.referenceIssue)
    draft.inputs.text = "Render the clothing in <Picture 1>."
    XCTAssertNil(draft.referenceIssue)
    draft.editReferences { $0.removeAll() }
    XCTAssertNotNil(draft.referenceIssue)
    draft.inputs.text = "Render an apple."
    XCTAssertNil(draft.referenceIssue)
  }

  func testLegacyTakeWithNoUsableH3PromptStartsWithOriginalRequest() {
    var original = ImageExchange(id: UUID(), submitted: Date(), user: "An apple.", references: [], canvas: .square, seed: 0)
    for prompt in [nil, "", "  \n", "  Full generation prompt\n"] as [String?] {
      original.renderPrompt = prompt
      let draft = ImageRegenerationDraft(original: original, masterFormat: .quality100)
      XCTAssertEqual(draft.inputs.text, prompt?.contains("Full") == true ? prompt : original.user)
    }
  }
}
