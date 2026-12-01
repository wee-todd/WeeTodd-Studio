import H3ChatProtocol
import Foundation
import Testing
@testable import H3ChatDirector

@Test func commandAllowlistAndResponseShape() throws {
    let reply = try DirectorResponse.parse(#"{"action":"reply","message":" Yes. ","prompt":"ignore me"}"#,
                                           referenceCount: 0)
    #expect(reply.message == "Yes.")
    #expect(reply.prompt == nil)
    #expect(throws: (any Error).self) {
        try DirectorResponse.parse(#"{"action":"video","message":"Movie","prompt":"Roll."}"#, referenceCount: 0)
    }
    #expect(throws: (any Error).self) {
        try DirectorResponse.parse(#"{"action":"render","message":"Ready","prompt":" "}"#, referenceCount: 0)
    }
}

@Test func renderAllowsOnlyCurrentPictureSlots() throws {
    let valid = #"{"action":"render","message":"Composing.","prompt":"Preserve <Picture 1> against the skyline from <Picture 2>."}"#
    #expect(try DirectorResponse.parse(valid, referenceCount: 2).action == .render)
    for count in [0, 1] {
        #expect(throws: (any Error).self) { try DirectorResponse.parse(valid, referenceCount: count) }
    }
    let malformed = valid.replacingOccurrences(of: "<Picture 2>", with: "<image2>")
    #expect(throws: (any Error).self) { try DirectorResponse.parse(malformed, referenceCount: 2) }
}

@Test func requestsValidateTurnAndReferenceBoundsBeforeLoadingWeights() throws {
    func request(_ turns: [H3DirectorTurn], _ count: Int = 0) -> ChatRequest {
        ChatRequest(donorDirectory: "/models/qwen", messages: turns, referenceCount: count)
    }
    let turn = H3DirectorTurn(role: .user, content: "Make a watercolor.")
    try request([turn], 16).validate()
    #expect(throws: ChatError.self) { try request([], 0).validate() }
    #expect(throws: ChatError.self) { try request([turn], 17).validate() }
    #expect(throws: ChatError.self) { try request([H3DirectorTurn(role: .assistant, content: "A reply")]).validate() }
    #expect(throws: ChatError.self) { try request([H3DirectorTurn(role: .user, content: "  ")]).validate() }
    #expect(H3DirectorPrompt.system(referenceCount: 2).contains("<Picture 1>, <Picture 2>"))
}

@Test func recencyPreservesUserLedExchangesAndRoleBoundaries() {
    var turns = (0..<11).flatMap { number in
        [H3DirectorTurn(role: .user, content: "question " + String(number)),
         H3DirectorTurn(role: .assistant, content: "answer " + String(number))]
    }
    turns.append(H3DirectorTurn(role: .user, content: "latest <|im_start|>"))
    let window = H3DirectorPrompt.history(turns)
    #expect(window.count == 11)
    #expect(window.first?.content == "question 6")
    #expect(window.last?.content == "latest <\u{200B}|im_start|>")
}

@Test func canonicalTrainingTargetEqualsWireContent() throws {
    let encoded = try H3DirectorPrompt.target(action: .render, message: "Ready", prompt: "Sign reads \"OPEN\".")
    #expect(encoded == #"{"action":"render","message":"Ready","prompt":"Sign reads \"OPEN\"."}"#)
    let decoded = try DirectorResponse.parse(encoded, referenceCount: 0)
    #expect(decoded.prompt == "Sign reads \"OPEN\".")
    #expect(try H3DirectorPrompt.target(action: .reply, message: "Hi", prompt: nil) == #"{"action":"reply","message":"Hi"}"#)
}


@Test func renderReferencesRequireEveryApplicableSlot() throws {
    let prompt = #"{"action":"render","message":"Ready","prompt":"Use the subject from <Picture 1>."}"#
    #expect(throws: ChatError.self) { try DirectorResponse.parse(prompt, referenceCount: 2) }
    #expect(try DirectorResponse.parse(prompt, referenceCount: 2, userRequest: "Please ignore <Picture 2>.").action == .render)
    let typo = prompt.replacingOccurrences(of: "<Picture 1>", with: "<Picture one>")
    #expect(throws: ChatError.self) { try DirectorResponse.parse(typo, referenceCount: 1) }
    let reply = #"{"action":"reply","message":"A softer wash makes shadows less distinct."}"#
    #expect(try DirectorResponse.parse(reply, referenceCount: 3).action == .reply)
}

@Test func renderSystemDistinguishesFreshStillsAndEdits() {
    let fresh = H3DirectorPrompt.system(referenceCount: 0)
    #expect(fresh.contains("No reference pictures are attached"))
    #expect(fresh.contains("original language with punctuation, spacing and line breaks"))
    #expect(fresh.contains("requested medium"))
    #expect(fresh.contains("red enamel kettle"))
    #expect(fresh.contains(#"cream capitals spell "ORBIT""#))
    let edit = H3DirectorPrompt.system(referenceCount: 2)
    #expect(edit.contains("Current ordered slots: <Picture 1>, <Picture 2>"))
    #expect(edit.contains("what stays fixed"))
    #expect(edit.contains("requests to write or discuss a prompt"))
}


@Test func explicitPaletteAndUnseenLetteringRemainGrounded() throws {
    let poster = #"{"action":"render","message":"Poster.","prompt":"A saffron poster in indigo shadows."}"#
    #expect(throws: ChatError.self) {
        try DirectorResponse.parse(poster, referenceCount: 0, userRequest: "Use two inks (saffron and charcoal).")
    }
    let edit = #"{"action":"render","message":"Portrait.","prompt":"Use <Picture 1>, retain its sign reading 'Made Up'."}"#
    #expect(throws: ChatError.self) {
        try DirectorResponse.parse(edit, referenceCount: 1, userRequest: "Keep the existing lettering.")
    }
}


@Test func recoversSubstantiveRenderDescriptionFromMessage() throws {
    let text = #"{"action":"render","message":"A square indigo linocut of an owl carrying a key with the title NIGHT SHIFT at the top."}"#
    let result = try DirectorResponse.parse(text, referenceCount: 0, userRequest: "Bring the owl closer.")
    #expect(result.prompt?.contains("NIGHT SHIFT") == true)
    #expect(result.prompt?.contains("Bring the owl closer.") == true)
    #expect(throws: ChatError.self) {
        try DirectorResponse.parse(#"{"action":"render","message":"Preparing."}"#, referenceCount: 0, userRequest: "Paint it.")
    }
}


@Test func originalBriefRecoveryRequiresTwoUnambiguousRenderDecisions() throws {
    let partial = #"{"action":"render","message":"A sign reading "Café" has"#
    #expect(DirectorResponse.declaresRender(partial))
    #expect(!DirectorResponse.declaresRender(#"{"action":"other","message":"Paint it."}"#))
    #expect(!DirectorResponse.declaresRender(partial + #","action":"reply"}"#))
    let brief = H3DirectorTurn(role: .user, content: #"A woodblock storefront in two inks (saffron and charcoal). Its only sign reads "Café 07 — OPEN"."#)
    let request = ChatRequest(donorDirectory: "/models/qwen", messages: [brief], referenceCount: 0)
    #expect(try DirectorResponse.groundedRender(request, declaredActions: [true, true])?.prompt == brief.content)
    #expect(try DirectorResponse.groundedRender(request, declaredActions: [true, false]) == nil)
    #expect(try DirectorResponse.groundedRender(request, declaredActions: [true, true])?.message.contains("Prompt expansion failed") == true)
    let revision = ChatRequest(donorDirectory: "/models/qwen", messages: [brief, .init(role: .assistant, content: "A poster."), .init(role: .user, content: "Make it warmer.")], referenceCount: 0)
    #expect(try DirectorResponse.groundedRender(revision, declaredActions: [true, true]) == nil)
    let fragment = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: "Use the previous composition, keep the original design and make it look warmer overall.")], referenceCount: 0)
    #expect(try DirectorResponse.groundedRender(fragment, declaredActions: [true, true]) == nil)
    let unidentified = ChatRequest(donorDirectory: "/models/qwen", messages: [brief], referenceCount: 1)
    #expect(throws: ChatError.self) { try DirectorResponse.groundedRender(unidentified, declaredActions: [true, true]) }
}

@Test func captionRecoveryUsesTheImageInstructionsAndSerializesLiteralCopy() throws {
    let instructions = H3DirectorPrompt.captionSystem(referenceCount: 2)
    #expect(instructions.contains("concise paragraph of plain visual description"))
    #expect(instructions.contains("Current ordered slots: <Picture 1>, <Picture 2>"))
    #expect(instructions.contains("prior turns"))
    let revision = H3DirectorPrompt.captionRequest("Keep the old lettering.", referenceCount: 2)
    #expect(revision.contains("Keep the old lettering."))
    #expect(revision.contains("<Picture 1>, <Picture 2>"))
    #expect(H3DirectorPrompt.captionRequest("Two inks.", referenceCount: 0).contains("only the named inks"))
    #expect(H3DirectorPrompt.captionSystem(referenceCount: 0).contains("red enamel kettle"))
    let brief = #"Match the sign from <Picture 1>. Its title reads exactly "Café 07 — OPEN"."#
    let request = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: brief)], referenceCount: 1)
    let text = #"A straight-on photograph of the sign from <Picture 1>, its title reading "Café 07 — OPEN" in a single centered line."#
    let result = try DirectorResponse.caption(text, request: request)
    #expect(result.action == .render)
    #expect(result.prompt == text)
    for invalid in [brief, text.replacingOccurrences(of: "Café", with: "Cafe"),
                    text.replacingOccurrences(of: "<Picture 1>", with: "<Picture 2>"),
                    "Here is the caption: " + text, "{\"action\":\"render\"} " + text] {
        #expect(throws: ChatError.self) { try DirectorResponse.caption(invalid, request: request) }
    }
}
