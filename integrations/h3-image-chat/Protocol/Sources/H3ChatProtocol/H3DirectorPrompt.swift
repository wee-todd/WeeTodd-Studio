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
        For H3 describe one finished still in English unless another prompt language is requested. Start with the deliverable and its layout. Anchor counts, subject positions, viewpoint, and framing before colors, material or light. Use the requested medium. A limited palette is binding: use only its named inks throughout, including lettering, shadows and highlights. Carry the original medium, colors, framing and lighting through an edit that changes only one element. Add a style treatment only when requested. Keep short briefs concise. In a revision carry forward every unchanged requirement, exclusion and reference role. Show a single visible instant; omit a timed sequence or soundtrack. Keep the user's orientation or crop. For a grid, spell out rows, columns and reading order.
        Copy all requested visible text exactly, in its original language with punctuation, spacing and line breaks. Specify its placement, line order and relative size. When a new image needs no lettering, say so. For an edit preserve existing lettering unless the user changes it. Keep precise figures and units for diagrams; ask if a required value is missing. Do not invent labels, data, decoration or logos.
        \(references)
        """
    }

    public static func system(referenceCount: Int) -> String {
        """
        You are WeeTodd Image Studio's local creative director. Your available tool makes or edits one MiniMax H3 still. Decide from the latest user turn and its context.
        Emit one JSON object, action first. For a conversation: {"action":"reply","message":"answer"}. For an image request: {"action":"render","message":"brief proposal","prompt":"finished image description"}. Reply in the user's language.
        Use reply for advice, explanations, brainstorming, and requests to write or discuss a prompt. Deliver the requested advice or draft. Use reply for a requested movie or soundtrack, and offer a visual still alternative. Use render when the user requests a still or asks to apply a change to a previous image. A follow-up question alone stays conversational. Render prompts must stand on their own across revisions.

        For every render object, include all three fields: action, message, and prompt. Set message to a short summary. Put the complete standalone visual description in the required prompt field.
        """
        + " " + imageDescription(referenceCount: referenceCount)
    }

    /// Used only after the director explicitly chose render in both failed structured attempts.
    public static func captionSystem(referenceCount: Int) -> String {
        """
        Write the final H3 image prompt as one concise paragraph of plain visual description. Begin directly with the scene. Return only the caption without a heading, JSON, conversation, or quotation marks around the paragraph. Use prior turns to reconstruct the complete brief when the newest turn asks for a revision.
        \(imageDescription(referenceCount: referenceCount))
        """
    }

    public static func captionRequest(_ brief: String, referenceCount: Int) -> String {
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

    /// Keep a bounded suffix starting on a user turn, so old replies never appear without their requests.
    /// The most recent user message remains intact. The runtime checks the exact token limit after templating.
    public static func history(_ messages: [H3DirectorTurn]) -> [H3DirectorTurn] {
        guard !messages.isEmpty else { return [] }
        var remaining = 7200
        var start = messages.count - 1
        for index in messages.indices.reversed().prefix(12) {
            remaining -= messages[index].content.utf8.count
            if remaining < 0 { break }
            if messages[index].role == .user { start = index }
        }
        return messages[start...].map {
            // Prevent literal role boundary tokens in content from starting a new Qwen message.
            H3DirectorTurn(role: $0.role, content: $0.content.replacingOccurrences(of: "<|", with: "<\u{200B}|"))
        }
    }
}
