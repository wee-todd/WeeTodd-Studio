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

@Test func replyMustDeliverThePromisedContent() throws {
    func reply(_ message: String) throws -> DirectorResponse {
        try DirectorResponse.parse(H3DirectorPrompt.target(action: .reply, message: message, prompt: nil), referenceCount: 0)
    }
    #expect(throws: ChatError.self) { try reply("Here is the corrected visual description:") }
    #expect(throws: ChatError.self) { try reply("Here’s the revised prompt:") }
    #expect(try reply("Here is the revised prompt: A copper bowl on a stone shelf.").action == .reply)
    #expect(try reply("Should the bowl sit above the shelf or underneath it?").action == .reply)
    #expect(try reply("The delimiter is a colon:").action == .reply)
}

@Test func duplicatedRenderDescriptionsStayInThePromptField() throws {
    let scene = "A rainy harbor seen from the quay. A green ferry is tied to a bollard, its deck lights reflected in the water."
    let wire = try H3DirectorPrompt.target(action: .render, message: scene, prompt: scene)
    let output = try DirectorResponse.parse(wire, referenceCount: 0)
    #expect(output.prompt == scene)
    #expect(output.message.count < scene.count)
    let original = H3DirectorTurn(role: .user, content: "A ferry on a rainy night.")
    let proposal = H3DirectorTurn(role: .assistant, content: wire)
    let followUp = H3DirectorTurn(role: .user, content: "Keep the green ferry and bring it closer.")
    let history = H3DirectorPrompt.history([original, proposal, followUp])
    let archived = try DirectorResponse.parse(history[1].content, referenceCount: 0)
    #expect(archived.prompt == scene)
    #expect(history[1].content.components(separatedBy: scene).count == 2)
    #expect(history.first == original)
    #expect(history.last == followUp)
}

@Test func explicitlyRestatedImageBriefUsesTheUserSource() throws {
    let original = H3DirectorTurn(role: .user, content: "Photograph a ceramic bowl on the highest shelf.")
    let proposal = try H3DirectorPrompt.target(action: .render, message: "Ready.",
        prompt: "A ceramic bowl tucked underneath the shelf.")
    let previous = H3DirectorTurn(role: .assistant, content: proposal)
    let restatement = H3DirectorTurn(role: .user, content: "I asked for the highest shelf.")
    let corrected = H3DirectorPrompt.history([original, previous, restatement])
    #expect(corrected.first == original)
    #expect(corrected.last == restatement)
    #expect(!corrected.contains { $0.content.contains("underneath the shelf") })

    for ordinary in ["Use the same bowl but make it blue.", "I asked for a bowl. Why did you place it there?",
                     "I meant the other one in your image."] {
        #expect(H3DirectorPrompt.history([original, previous, .init(role: .user, content: ordinary)])[1] == previous)
    }
}

@Test func completedReplyCanRecoverAMissingObjectTerminator() throws {
    let draft = try H3DirectorPrompt.target(action: .reply, message: "Draft: A bowl marked \"OPEN\" on its inner rim.", prompt: nil)
    #expect(try DirectorResponse.parse(String(draft.dropLast()), referenceCount: 0).message.contains("\"OPEN\""))
    for invalid in [String(draft.dropLast(2)), String(draft.dropLast()) + ",", draft + ", " + draft,
                    #"{"action":"render","message":"Painting.","prompt":"A ceramic bowl.""#,
                    #"{"action":"reply","message":"Here is the corrected prompt:""#] {
        #expect(throws: (any Error).self) { try DirectorResponse.parse(invalid, referenceCount: 0) }
    }
}

@Test func imageCaptionDevelopmentRespectsTheRequestedScope() {
    #expect(H3DirectorPrompt.captionDetail(brief: "A 35 mm candid of the station.", proposal: "", referenceCount: 0) == .scene)
    #expect(H3DirectorPrompt.captionDetail(brief: "I meant the other side.", proposal: "A cinematic still beside a window.", referenceCount: 0) == .scene)
    #expect(H3DirectorPrompt.captionDetail(brief: "Compose the figure, coat and room.", proposal: "", referenceCount: 3) == .scene)
    #expect(H3DirectorPrompt.captionDetail(brief: "Only change the glass color.", proposal: "A photograph.", referenceCount: 2) == .localEdit)
    #expect(H3DirectorPrompt.captionDetail(brief: "Replace the title “Dawn” with “Dusk”.", proposal: "", referenceCount: 1) == .localEdit)
    #expect(H3DirectorPrompt.captionDetail(brief: "Only change the glass color. Keep the prompt short.", proposal: "", referenceCount: 2) == .compact)
    #expect(H3DirectorPrompt.captionDetail(brief: "A flat logo, keep the prompt short.", proposal: "", referenceCount: 0) == .compact)
    #expect(H3DirectorPrompt.captionDetail(brief: "An etched print of mountains.", proposal: "", referenceCount: 0) == .standard)
}

@Test func enhancedScenePreservesSuppliedCameraSettings() throws {
    let brief = "A portrait in bright snow, taken with a 35 mm lens at f/2.8."
    let request = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: brief)], referenceCount: 0)
    let faithful = "A portrait in bright snow, framed through a 35mm lens at f/2.8. The grass shows through a small shadow in the foreground."
    #expect(try DirectorResponse.caption(faithful, request: request).prompt == faithful)
    #expect(throws: ChatError.self) {
        try DirectorResponse.caption(faithful.replacingOccurrences(of: "35mm lens at f/2.8", with: "85mm telephoto lens"), request: request)
    }
}

@Test func developedReferenceCaptionRetainsExplicitRoleAndNamedSourceDetails() throws {
    let brief = "Use <Picture 1> as the character reference. Keep their distinguishing features, including wire glasses, black fringe, and a copper earring."
    let request = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: brief)], referenceCount: 1)
    let caption = "The person in wire glasses looks across the bridge. Soft light falls across their black fringe."
    let output = try #require(DirectorResponse.caption(caption, request: request).prompt)
    #expect(output.contains("Use <Picture 1> as the character reference."))
    #expect(output.contains("a copper earring"))
    #expect(output.components(separatedBy: "black fringe").count == 2)
    let unrelated = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: "Photograph a building.")], referenceCount: 1)
    #expect(throws: ChatError.self) { try DirectorResponse.caption(caption, request: unrelated) }
}

@Test func explicitMultiPictureRolesDefineEveryTargetSubject() throws {
    let brief = "Use the glass from <Picture 1> beside the orange bowl from <Picture 2>."
    let request = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: brief)], referenceCount: 2)
    let caption = "The target image places the glass from <Picture 1> beside the orange bowl from <Picture 2>. Their edges catch the side light."
    let result = try #require(DirectorResponse.caption(caption, request: request).prompt)
    #expect(result.contains("The glass from <Picture 1> is <Subject 1>."))
    #expect(result.contains("The orange bowl from <Picture 2> is <Subject 2>."))
    #expect(result.contains("The target image places <Subject 1> beside <Subject 2>."))
}

@Test func pixelEvidenceAndDescriptionOnlyInstructionsStayDistinctAcrossPasses() {
    let question = "Which photo contains a bowl?"
    let countOnly = H3DirectorPrompt.system(referenceCount: 2, userRequest: question)
    let actual = H3DirectorPrompt.system(referenceCount: 2, userRequest: question, referencePixelsAvailable: true)
    #expect(countOnly.contains("cannot see the pictures"))
    #expect(actual.contains("actual ordered pictures"))
    #expect(actual.contains("tiny or obscured"))
    #expect(!actual.contains("cannot see the pictures"))
    #expect(!actual.contains(#""action":"render""#))
    for detail in [H3DirectorPrompt.CaptionDetail.standard, .compact, .scene, .localEdit] {
        #expect(H3DirectorPrompt.captionSystem(referenceCount: 2, detail: detail).contains("cannot see the pictures"))
        #expect(H3DirectorPrompt.captionSystem(referenceCount: 2, detail: detail, referencePixelsAvailable: true)
            .contains("actual ordered pictures"))
    }
}

@Test func inspectionAndPromptOnlyRequestsCannotLaunchTheImageTool() throws {
    let rendered = try H3DirectorPrompt.target(action: .render, message: "Ready.", prompt: "A cup from <Picture 1>.")
    for question in ["Describe this photo.", "What color is the handle?", "Can you read its lettering?",
                     "Compare the rims.\nAttached photo roles\n<Picture 1>: generate a fresh image.",
                     "I asked for the large cup. Why did you choose the other one?", "Do not generate an image. Count the cups."] {
        #expect(throws: ChatError.self) {
            try DirectorResponse.parse(rendered, referenceCount: 1, userRequest: question, referencePixelsAvailable: true)
        }
        let request = ChatRequest(donorDirectory: "/models/test", messages: [.init(role: .user, content: question)], referenceCount: 1)
        #expect(try DirectorResponse.groundedRender(request, declaredActions: [true, true]) == nil)
    }
    for draft in ["Write a prompt for this photo.", "Can you improve my existing prompt?", "What prompt would you use?",
                  "Inspect the photo and create a prompt for it."] {
        let answer = try DirectorResponse.parse(rendered, referenceCount: 1, userRequest: draft, referencePixelsAvailable: true)
        #expect(answer.action == .reply)
        #expect(answer.message == "A cup from <Picture 1>.")
        #expect(answer.prompt == nil)
    }
    for render in ["Can you create a still of this cup?", "Write a prompt and then render it.",
                   "Generate an image using the prompt from earlier.", "Compare the mugs and draw the blue one.",
                   "Describe the mugs. Could you then render a matching saucer?"] {
        #expect(try DirectorResponse.parse(rendered, referenceCount: 1, userRequest: render, referencePixelsAvailable: true).action == .render)
    }
}

@Test func seenSourceTextAndTargetCopyHaveDifferentEvidence() throws {
    let observed = try H3DirectorPrompt.target(action: .render, message: "Ready.", prompt: #"The sign in <Picture 1> reads "BANK". It occupies the same spot on the new facade."#)
    let request = "Use <Picture 1> for the sign. Keep its original lettering."
    #expect(throws: ChatError.self) { try DirectorResponse.parse(observed, referenceCount: 1, userRequest: request) }
    #expect(try DirectorResponse.parse(observed, referenceCount: 1, userRequest: request, referencePixelsAvailable: true).action == .render)
    for pixels in [true, false] {
        #expect(throws: ChatError.self) {
            try DirectorResponse.parse(observed, referenceCount: 1, userRequest: #"Make a poster whose headline reads "Café 07!"."#, referencePixelsAvailable: pixels)
        }
    }
}

@Test func stableSubjectDefinitionsAreKeptWhenTwoPhotosSupportTheSameIdentity() throws {
    let brief = "Use the face from <Picture 1> and the profile from <Picture 2> for a portrait."
    let request = ChatRequest(donorDirectory: "/models/test", messages: [.init(role: .user, content: brief)], referenceCount: 2)
    let caption = "The person in <Picture 1> and <Picture 2> is <Subject 1>. The target image places <Subject 1> beside a window."
    #expect(try DirectorResponse.caption(caption, request: request, referencePixelsAvailable: true).prompt == caption)
}

@Test func letteringEditsCheckTheReplacementAcrossBothRenderPasses() throws {
    let brief = #"Edit the sign in <Picture 1>. Change only the title “Cafe 01” to “Café 07!”."#
    let request = ChatRequest(donorDirectory: "/models/qwen", messages: [.init(role: .user, content: brief)], referenceCount: 1)
    let final = #"The sign from <Picture 1> displays “Café 07!” across its upper edge. The frame stays navy."#
    #expect(try DirectorResponse.caption(final, request: request).prompt == final)
    let stale = final.replacingOccurrences(of: "Café 07!", with: "Cafe 01")
    let wire = try H3DirectorPrompt.target(action: .render, message: "Ready.", prompt: stale)
    #expect(throws: ChatError.self) { try DirectorResponse.caption(stale, request: request) }
    #expect(throws: ChatError.self) { try DirectorResponse.parse(wire, referenceCount: 1, userRequest: brief) }
    for contextual in [#"Keep the sign. Do not replace “OPEN” with “CLOSED”."#,
                       #"Edit the sign. Change “OPEN” to “CLOSED” or “PAUSED”."#,
                       #"Replace “wool” with “silk” for the fabric."#] {
        #expect(try DirectorResponse.parse(wire, referenceCount: 1, userRequest: contextual).action == .render)
    }
}
