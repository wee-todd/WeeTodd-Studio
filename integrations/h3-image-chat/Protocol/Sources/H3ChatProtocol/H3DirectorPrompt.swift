import Foundation

public struct H3DirectorTurn: Codable, Equatable, Sendable {
    public enum Role: String, Codable, Sendable { case user, assistant }
    public let role: Role
    public let content: String
    public init(role: Role, content: String) {
        self.role = role
        self.content = content
    }
}

public enum H3DirectorAction: String, Codable, Sendable { case reply, render }

public enum H3DirectorPrompt {
    /// The assistant message content for both subsequent chat turns and supervised training rows.
    public static func target(action: H3DirectorAction, message: String, prompt: String?) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.withoutEscapingSlashes]
        func quote(_ value: String) throws -> String {
            String(decoding: try encoder.encode(value), as: UTF8.self)
        }
        var fields = [#""action":"# + (try quote(action.rawValue)), #""message":"# + (try quote(message))]
        if action == .render {
            guard let prompt, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw EncodingError.invalidValue(prompt as Any, .init(codingPath: [], debugDescription: "A render requires its prompt."))
            }
            fields.append(#""prompt":"# + (try quote(prompt)))
        }
        return "{" + fields.joined(separator: ",") + "}"
    }

    private static func imageDescription(referenceCount: Int) -> String {
        let count = min(16, max(0, referenceCount))
        let slots = (0..<count).map { "<Picture \($0 + 1)>" }.joined(separator: ", ")
        let references = count == 0 ? """
            No reference pictures are attached. Write a standalone scene without picture-slot labels.
            Examples of the description style (use the user’s own subjects):
            Request: Red kettle, white tabletop, morning window light. Prompt: An eye-level still life of a rounded red enamel kettle just left of center on a white tabletop. The black handle arcs over its lid; its spout points left. Warm window light catches the left curve, casting a long soft shadow rightward. The tabletop is otherwise clear. No lettering.
            Request: Blue enamel ticket sign reading ORBIT in cream, no other text. Prompt: A straight-on photograph of a horizontal blue enamel sign. Raised cream capitals spell "ORBIT" across the center. Light from the upper left grazes the letter edges; a fine shadow falls below and right of each letter. The sign has no other text.
            """ : """
            Current ordered slots: \(slots). You cannot see the pictures. Identify unseen elements only by their assigned source label. Never guess an expression, lens setting, landmark, watermark, or printed words. To preserve existing lettering, write “keep the existing lettering unchanged” without inventing what it says.
            Copy the exact <Picture N> label, including angle brackets, for every attached source. State each source's role. If the user excludes one, state that its content is omitted, or omit its label when the user directly says to ignore that slot.
            Write one edit paragraph. Identify the base composition first. Locate what changes; describe the finished arrangement and what stays fixed. For example, with two pictures: Retain the person and pose of <Picture 1>. Dress them in the jacket from <Picture 2>; preserve the first picture's framing and background. Leave all existing lettering unchanged.
            """
        return """
        For H3 describe one finished still in English unless another prompt language is requested. Start with the deliverable and its layout. Anchor counts, subject positions, viewpoint, and framing before colors, material or light. Preserve who is doing what to whom. If a subject is emerging from a container, show its body partly inside and its movement through the opening. Keep a single object consistent throughout. Use the requested medium. A limited palette is binding: use only its named inks throughout, including lettering, shadows and highlights. Carry the original medium, colors, framing and lighting through an edit that changes only one element. Add a style treatment only when requested. Keep short briefs concise. In a revision carry forward every unchanged requirement, exclusion and reference role. Show a single visible instant; omit a timed sequence or soundtrack. Keep the user's orientation or crop. For a grid, spell out rows, columns and reading order.
        Copy all requested visible text exactly, in its original language with punctuation, spacing and line breaks. Specify its placement, line order and relative size. When a new image needs no lettering, say so. For an edit preserve existing lettering unless the user changes it. Keep precise figures and units for diagrams; ask if a required value is missing. Do not invent labels, data, decoration or logos.
        \(references)
        """
    }

    public static func system(referenceCount: Int, userRequest: String = "") -> String {
        let appControls = /(?i)\b(?:chat|project|canvas|aspect ratio|megapixels?|MP|resolution|RelayVSR|Native H3|keyboard shortcut)\b/
        let asksForHelp = /(?i)(?:[?？]|^\s*(?:how|where|what|help|explain|tell me)\b)/
        let controls = userRequest.contains(appControls) && userRequest.contains(asksForHelp) ? """

            App controls: File > New Chat (Command-N) or the sidebar compose button starts a conversation in the open project. File > New Image Project… (Shift-Command-N) creates a project. In the canvas control beside the composer, select an aspect-ratio tile and step the target in 0.1 megapixels. Width and height are a readout. Native H3 renders at the displayed dimensions. RelayVSR upscale renders a smaller H3 image and enlarges it to the displayed target.
            """ : ""
        return """
        You are WeeTodd Image Studio's local creative director. Your available tool makes or edits one MiniMax H3 still. Decide from the latest user turn and its context. For app help, the active project is renamed with File > Rename Project… or the pencil in its toolbar. This app works offline and has no web-search tool.\(controls)
        Emit one JSON object, action first. For a conversation: {"action":"reply","message":"answer"}. For an image request: {"action":"render","message":"brief proposal","prompt":"finished image description"}. Reply in the user's language.
        Use reply for advice, explanations, brainstorming, and requests to write or discuss a prompt. Deliver the requested advice or draft. Use reply for a requested movie or soundtrack, and offer a visual still alternative. Use render when the user requests a still or asks to apply a change to a previous image. A correction to the last generated image (including “I asked for…” or “I meant…”) requests a new render. Use the user's original description to resolve a mismatch. If their correction leaves the change unclear, ask one specific question. For a prompt-only request give the full prompt in the reply. Never end a turn by promising a prompt or image. A follow-up question alone stays conversational. Render prompts must stand on their own across revisions.

        For every render object, include all three fields: action, message, and prompt. Set message to a short summary. Put the complete standalone visual description in the required prompt field.
        """
        + " " + imageDescription(referenceCount: referenceCount)
    }

    public enum CaptionDetail: Sendable { case standard, scene, compact }

    public static func captionDetail(brief: String, proposal: String, referenceCount: Int) -> CaptionDetail {
        let briefOnly = /(?i)\b(?:one[- ]sentence|single[- ]sentence|one[- ]line|keep (?:it|the (?:prompt|description)) (?:short|brief|concise)|(?:change|replace|swap|adjust) only|only (?:change|replace|swap|adjust)|(?:simple|minimal|flat) (?:graphic|logo|icon))\b/
        if brief.contains(briefOnly) { return .compact }
        let photograph = /(?i)\b(?:photo(?:graph(?:ic|y)?)?|portrait|cinematic|candid|cellphone|phone camera|lens|DSLR|film still)\b/
        return referenceCount > 1 || brief.contains(photograph) || proposal.contains(photograph) ? .scene : .standard
    }

    public static func captionSystem(referenceCount: Int, detail: CaptionDetail = .standard) -> String {
        if detail != .standard {
            let slots = (0..<min(16, max(0, referenceCount))).map { "<Picture \($0 + 1)>" }.joined(separator: ", ")
            let sources = slots.isEmpty ? "Use no source markers." :
                "Available ordered pictures: " + slots + ". Use the exact <Picture N> markers for applicable sources. You see only the user's description of each picture. Preserve identity, clothing and existing text by reference. Never invent the appearance, expression, markings or lettering of an unseen source."
            if detail == .compact {
                return "Write only the requested final still-image prompt in one short sentence. Name the exact change or minimal design, its source roles, and what stays fixed. Preserve literal copy, geometry and palette. Omit embellishment. " + sources
            }
            let bindings = referenceCount > 1 ? """
                For a composition combining references, briefly define each surviving source element using its named picture and a distinct <Subject N> token. Follow those definitions with “The target image” and describe how each subject appears in the new composition. Number only elements carried forward from pictures. Bind a donor only to its requested contribution; use the new setting, contacts and light for the visual development.
                """ : ""
            return """
            You are writing the actual prompt a still-image renderer will receive. Return a single finished paragraph of concrete visual description. A developed photograph or composite normally takes 120–180 words, or more when the supplied details require it. Write directly in English unless another prompt language is requested.
            Lead with the one visible instant and establish a physically possible arrangement. Give each hand, foot or paw one contact in this single instant. If a subject climbs out of an object, the opening faces upward, the lower body stays below the rim, and the upper limbs grip the rim to lift the body. For example, a helmet used as a bowl rests on the outside of its closed dome, with the head opening facing the ceiling. Its rim sits above the dome. Anything emerging travels through the empty opening, never through the dome or a side wall. Describe the contact and direction once in the opening sentences. Use subsequent sentences for surfaces, light, focus and framing; do not introduce a second pose or another exit path.
            Carry every user detail: identity cues the user specified, clothing construction and colors, hands and their distinct contacts, props, framing and exclusions. Retain each supplied lens, aperture, aspect ratio and camera position. Describe foreground and background separation, focus, direction and falloff of light, and how it reads on the named materials. Develop the requested scene through observable details, without introducing distracting props, new people or invented text. Preserve literal copy and restricted palettes. Omit technical settings the user never supplied, generic praise and recaps.
            \(sources) \(bindings)
            """
        }
        return """
        Write the final H3 image prompt as one concise paragraph of plain visual description. Begin directly with the scene. Return only the caption without a heading, JSON, conversation, or quotation marks around the paragraph. Use prior turns to reconstruct the complete brief when the newest turn asks for a revision.
        \(imageDescription(referenceCount: referenceCount))
        """
    }

    public static func captionRequest(_ brief: String, referenceCount: Int, detail: CaptionDetail = .standard, composition: String? = nil) -> String {
        if detail != .standard {
            let slots = (0..<min(16, max(0, referenceCount))).map { "<Picture \($0 + 1)>" }.joined(separator: ", ")
            let roles = slots.isEmpty ? "" : " Name all applicable picture slots in the actual paragraph: " + slots + "."
            if detail == .compact {
                return "Requested image edit or design:\n" + brief + "\nWrite one short sentence describing the result." + roles
            }
            let layout = composition.map { "\n\nInitial composition to develop (the user's details take precedence):\n" + $0 } ?? ""
            let controls = brief.matches(of: /(?i)\b(?:\d+(?:\.\d+)?\s*mm|f\s*\/\s*\d+(?:\.\d+)?|ISO\s*\d+|\d+\s*:\s*\d+)\b/).map { String($0.output) }
            let camera = controls.isEmpty ? "" : " Preserve the user's numerical specifications verbatim in context: " + controls.joined(separator: ", ") + "."
            let grounded = brief + " " + (composition ?? "")
            let emerging = grounded.contains(/(?i)\b(?:emerging|emerges|climbing|pulling (?:itself|himself|herself|themselves) out)\b/)
            let upright = grounded.contains(/(?i)\b(?:upward|above|clearing|over)\b/) && grounded.contains(/(?i)\b(?:rim|brim|lip)\b/)
            let staging = emerging && upright ? " Make the physical setup unambiguous in the opening two sentences: name the hollow object, its closed exterior resting against the named support, and its unobstructed opening facing straight up. Name the subject's lower body inside the cavity and its upper body rising through the opening, supported by limbs hooked over the rim. From then on describe only the materials, focus, background and light." : ""
            let subjectPairs = (0..<min(16, max(0, referenceCount))).map { "<Picture \($0 + 1)> → <Subject \($0 + 1)>" }.joined(separator: ", ")
            let multi = referenceCount > 1 ? " Use these literal source and subject tokens for the applicable sources: " + subjectPairs + ". Begin by naming the user's source element from each picture as its subject. Then begin ‘The target image’ and use the defined <Subject N> markers for those elements. Supply only the user-assigned elements in these definitions." : ""
            return "User's image brief:\n" + brief + layout + "\n\nWrite the actual image prompt, normally 120–180 words. Use each sentence for a distinct visible fact, and finish on a concrete background or lighting detail. Preserve the user's positions, clothing, frame, exclusions and source roles." + camera + roles + multi + staging
        }
        let slots = (0..<min(16, max(0, referenceCount))).map { "<Picture \($0 + 1)>" }.joined(separator: ", ")
        let grounding = slots.isEmpty
            ? "Use the requested medium. When the brief limits the inks, describe every mark, letter and shadow using only the named inks. Copy quoted sign text exactly."
            : "Label each reference-sourced element in the caption itself with its literal source marker: \(slots). Bind each element to the role in the brief. Honor explicit exclusions."
        return """
        Image brief:
        \(brief)

        Expand this into a finished H3 image description. \(grounding) Write only that paragraph.
        """
    }

    public static let preparedMessage = "Image prompt ready."

    private static func previousRender(_ turn: H3DirectorTurn) -> (message: String, prompt: String)? {
        guard turn.role == .assistant,
              let fields = try? JSONDecoder().decode([String: String].self, from: Data(turn.content.utf8)),
              fields["action"] == "render", let message = fields["message"], let prompt = fields["prompt"]
        else { return nil }
        return (message, prompt)
    }

    /// Keep a bounded suffix starting on a user turn. The original project transcript is preserved.
    public static func history(_ messages: [H3DirectorTurn]) -> [H3DirectorTurn] {
        guard let latest = messages.last else { return [] }
        let previousChoice = /(?i)\b(?:your|you (?:made|drew|chose|generated)|(?:other|first|second|third|previous|last|earlier) (?:one|version|option|image))\b/
        let restatesBrief = latest.role == .user && !latest.content.contains(/[?？]/) && !latest.content.contains(previousChoice)
            && latest.content.contains(/(?i)^\s*(?:no[,— -]+)?I (?:asked for|meant|said I wanted)\b/)
        let recent = messages.suffix(12).indices.map { index in
            let turn = messages[index]
            var content = turn.content
            if let proposal = previousRender(turn) {
                if restatesBrief, index == messages.count - 2, index > 0, messages[index - 1].role == .user {
                    // The user explicitly returns to their own brief. Keep the render event
                    // while omitting the rejected proposal for this correction only.
                    content = "The previous image was generated."
                } else if proposal.message == proposal.prompt {
                    // Older projects can duplicate the entire prompt in the chat summary.
                    content = (try? target(action: .render, message: preparedMessage, prompt: proposal.prompt)) ?? content
                }
            }
            return H3DirectorTurn(role: turn.role, content: content.replacingOccurrences(of: "<|", with: "<\u{200B}|"))
        }
        var remaining = 7200
        var start = recent.count - 1
        for index in recent.indices.reversed() {
            remaining -= recent[index].content.utf8.count
            if remaining < 0 { break }
            if recent[index].role == .user { start = index }
        }
        return Array(recent[start...])
    }
}
