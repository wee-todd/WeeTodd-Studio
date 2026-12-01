import H3ChatProtocol
import Foundation

package struct ChatError: LocalizedError {
    package let errorDescription: String?
    package init(_ message: String) { errorDescription = message }
}

package struct ChatRequest: Decodable {
    let donorDirectory: String
    let messages: [H3DirectorTurn]
    let referenceCount: Int

    package static func read(from url: URL) throws -> Self {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        let maximum = 128 * 1024
        let data = try file.read(upToCount: maximum + 1) ?? Data()
        guard data.count <= maximum else { throw ChatError("The chat request exceeds 128 KiB.") }
        let request = try JSONDecoder().decode(Self.self, from: data)
        try request.validate()
        return request
    }

    func validate() throws {
        guard donorDirectory.hasPrefix("/"), !donorDirectory.contains("\u{0}") else {
            throw ChatError("Select the local Qwen3.5-4B MLX donor folder.")
        }
        guard (0...16).contains(referenceCount) else {
            throw ChatError("H3 Image accepts up to 16 ordered reference pictures.")
        }
        guard messages.last?.role == .user,
              messages.allSatisfy({ !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            throw ChatError("Send a nonempty user message as the final turn.")
        }
    }
}

package struct DirectorResponse: Decodable {
    package let action: H3DirectorAction
    package let message: String
    package let prompt: String?

    static func declaresRender(_ raw: String) -> Bool {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let prefix = /^(?:```json\s+)?\{\s*"action"\s*:\s*"render"\s*,/
        guard let action = text.prefixMatch(of: prefix) else { return false }
        return !text[action.range.upperBound...].contains(/"action"\s*:/)
    }

    static func caption(_ raw: String, request: ChatRequest) throws -> Self {
        let caption = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let latest = request.messages.last?.content ?? ""
        let invalidStart = /(?i)^(?:[{`#]|(?:here(?: is|'s)|certainly|sure[,!]|(?:image )?(?:prompt|caption)\s*:))/
        guard caption.count >= 40, caption != latest.trimmingCharacters(in: .whitespacesAndNewlines),
              !caption.contains(invalidStart) else {
            throw ChatError("The director did not return an expanded image caption.")
        }
        // Recovery must preserve supplied literal copy even when the caption omits quotation marks.
        if latest.contains(/(?i)\b(?:reads?|says?|spells?|text|lettering|caption|sign|title)\b/) {
            for match in latest.matches(of: /"([^"\n]+)"|“([^”\n]+)”/) {
                if let literal = match.output.1 ?? match.output.2, !caption.contains(literal) {
                    throw ChatError("The expanded caption changed the requested visible text.")
                }
            }
        }
        let wire = try H3DirectorPrompt.target(action: .render, message: "I’ve prepared an expanded H3 image prompt.", prompt: caption)
        return try parse(wire, referenceCount: request.referenceCount, userRequest: latest, history: H3DirectorPrompt.history(request.messages))
    }

    /// If both model attempts chose render but failed to finish a valid proposal, an original
    /// single-turn brief can stand on its own. Later turns need a successfully rebuilt scene.
    static func groundedRender(_ request: ChatRequest, declaredActions: [Bool]) throws -> Self? {
        guard declaredActions == [true, true], request.messages.count == 1,
              let brief = request.messages.first, brief.role == .user, brief.content.count >= 64 else { return nil }
        // A one-message request can still refer to absent conversation history.
        let earlierWork = /(?i)\b(?:previous|earlier|as before|same as|last (?:one|image|version)|try again|do it again|make it|change it)\b/
        guard !brief.content.contains(earlierWork) else { return nil }
        let wire = try H3DirectorPrompt.target(action: .render, message: "Prompt expansion failed. I’m using your original wording for this image.", prompt: brief.content)
        return try parse(wire, referenceCount: request.referenceCount, userRequest: brief.content, history: [brief])
    }

    static func parse(_ raw: String, referenceCount: Int, userRequest: String = "", history: [H3DirectorTurn] = []) throws -> Self {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let firstLine = text.firstIndex(of: "\n"),
           ["```", "```json"].contains(text[..<firstLine].lowercased()), text.hasSuffix("```") {
            text = String(text[text.index(after: firstLine)...].dropLast(3))
        }
        let result = try JSONDecoder().decode(Self.self, from: Data(text.utf8))
        let message = result.message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !message.isEmpty else { throw ChatError("The director returned an empty message.") }
        if result.action == .reply {
            return Self(action: .reply, message: message, prompt: nil)
        }
        let prompt: String
        if let proposed = result.prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !proposed.isEmpty {
            prompt = proposed
        } else if result.prompt == nil, !userRequest.isEmpty, message.count >= 64 {
            // The small donor occasionally places its whole description in the render message.
            // Keep its description and the original constraints, then run the same checks below.
            prompt = message + " " + userRequest
        } else {
            throw ChatError("A render proposal needs a complete image prompt.")
        }
        var labeled = Set<Int>()
        for match in prompt.matches(of: /(?i)<\s*(?:picture|image|video)\s*([^>\n]*)(?:>|$)/) {
            guard let index = Int(match.output.1), index >= 1, index <= referenceCount,
                  match.output.0 == "<Picture \(index)>" else {
                throw ChatError("The image prompt uses an unavailable or incorrectly labeled reference.")
            }
            labeled.insert(index)
        }
        // Only an explicit exclusion authorizes a missing slot. For other phrasings the
        // director can name the slot while explaining that its content is excluded.
        let excluded = userRequest.matches(
            of: /(?i)\b(?:ignore|exclude|omit|skip|do not use|don't use)\s+(?:the\s+)?<?(?:picture|image|reference)\s+(\d+)\b/
        ).compactMap { Int($0.output.1) }
        guard Set(0..<referenceCount).allSatisfy({ labeled.contains($0 + 1) || excluded.contains($0 + 1) }) else {
            throw ChatError("The image prompt omitted an attached reference slot.")
        }
        let userTurns = history.filter { $0.role == .user }.map(\.content) + [userRequest]
        // An explicitly enumerated ink set binds this request. Reject added common
        // color names so the generator can retry with the user's exact palette.
        let palettePattern = /(?i)\b(?:two|three|four|[234])[- ]inks?(?:\s+only)?\s*[:(]\s*([^.;)\n]+)/
        if userRequest.contains(palettePattern) {
            let allowed = userRequest.lowercased()
            let colorWords = /(?i)\b(?:black|white|blue|red|yellow|green|orange|purple|violet|indigo|pink|brown|teal|turquoise|cyan|magenta|gold|silver|navy|cream|charcoal|saffron)\b/
            let extra = prompt.matches(of: colorWords).contains { !allowed.contains($0.output.lowercased()) }
            guard !extra else { throw ChatError("The image prompt added a color outside the requested ink set.") }
        }
        if referenceCount > 0, userRequest.contains(/(?i)\b(?:existing|original|source)\s+(?:lettering|text|wording|inscription)s?\b/) {
            let supplied = userTurns.joined(separator: "\n")
            let quoted = /"([^"\n]+)"|“([^”\n]+)”|(?:^|\s)'([^'\n]+)'(?![\p{L}\d])/
            for match in prompt.matches(of: quoted) {
                if let literal = match.output.1 ?? match.output.2 ?? match.output.3,
                   !supplied.contains(literal) {
                    throw ChatError("The image prompt guessed wording from an unseen reference.")
                }
            }
        }
        return Self(action: .render, message: message, prompt: prompt)
    }
}
