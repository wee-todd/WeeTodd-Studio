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
    var referencePaths: [String]? = nil
    package var referenceURLs: [URL] { (referencePaths ?? []).map { URL(fileURLWithPath: $0) } }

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
        if let paths = referencePaths {
            guard paths.count == referenceCount, paths.count <= 4,
                  paths.allSatisfy({ $0.hasPrefix("/") && !$0.contains("\u{0}") }),
                  Set(referenceURLs.map { $0.standardizedFileURL.resolvingSymlinksInPath() }).count == paths.count else {
                throw ChatError("Supply the matching list of up to four distinct, ordered local pictures.")
            }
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

    /// When the user unambiguously names one surviving element from each source,
    /// number those elements in Swift so the small donor cannot misbind a Subject.
    private static func bindSourceSubjects(_ caption: String, brief: String, referenceCount: Int) -> String {
        guard referenceCount > 1, !caption.contains(/<Subject \d+>/),
              H3DirectorPrompt.captionDetail(brief: brief, proposal: caption, referenceCount: referenceCount) == .scene
        else { return caption }
        let sourceRole = /(?i)\b(?:the|a|an)\s+((?:(?!(?:from|of|to|on|in|at|with|and|or|the|a|an)\b)[\p{L}\d’'-]+\s+){0,5}[\p{L}\d’'-]+)\s+from\s+<Picture (\d+)>/
        var roles = [Int: String]()
        for match in brief.matches(of: sourceRole) {
            guard let index = Int(match.output.2), (1...referenceCount).contains(index), roles[index] == nil else { return caption }
            roles[index] = String(match.output.1)
        }
        guard roles.count == referenceCount else { return caption }
        var target = caption
        var definitions = [String]()
        var subjects = [String]()
        for index in 1...referenceCount {
            guard let role = roles[index], let noun = role.split(separator: " ").last else { return caption }
            let picture = "<Picture \(index)>"
            let subject = "<Subject \(index)>"
            guard target.contains(picture) || target.contains(subject) || target.localizedCaseInsensitiveContains(String(noun)) else { return caption }
            definitions.append("The " + role + " from " + picture + " is " + subject + ".")
            subjects.append(subject)
            target = target.replacingOccurrences(of: "the " + role + " from " + picture, with: subject, options: .caseInsensitive)
            target = target.replacingOccurrences(of: subject + ", " + subject + ",", with: subject)
            target = target.replacingOccurrences(of: subject + ", " + subject, with: subject)
        }
        if !target.localizedCaseInsensitiveContains("the target image") {
            definitions.append("The target image combines " + subjects.formatted(.list(type: .and)) + ".")
        }
        return definitions.joined(separator: " ") + " " + target
    }

    static func caption(_ raw: String, request: ChatRequest, referencePixelsAvailable: Bool = false) throws -> Self {
        var caption = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let latest = request.messages.last?.content ?? ""
        if H3DirectorPrompt.replyIntent(latest) == .answer { throw ChatError("Answer the user's question in a reply.") }
        let invalidStart = /(?i)^(?:[{`#]|(?:here(?: is|'s)|certainly|sure[,!]|(?:image )?(?:prompt|caption)\s*:))/
        guard caption.count >= 40, caption != latest.trimmingCharacters(in: .whitespacesAndNewlines),
              !caption.contains(invalidStart) else {
            throw ChatError("The director did not return an expanded image caption.")
        }
        // A lone explicitly assigned source has an unambiguous role. The donor may
        // describe the complete target but omit the label. Restore the user's own
        // source-assignment sentence before applying normal slot validation.
        if request.referenceCount == 1, !caption.contains("<Picture 1>"),
           let role = latest.firstMatch(of: /(?i)(?:^|[.!?]\s+)(Use <Picture 1> as [^.!?\n]{1,180}[.!])/) {
            caption = String(role.output.1) + " " + caption
        }
        if request.referenceCount > 0,
           let supplied = latest.firstMatch(of: /(?i)\b(?:keep|preserve|retain)\b[^.!?\n]{0,130}?\bincluding\s+([^.!?\n]{1,400})/) {
            // Keep explicit source-detail lists faithful when the model drops a garment
            // component or identifying feature. Copy only details absent from the caption.
            let details = supplied.output.1.split(separator: ",").map {
                String($0).trimmingCharacters(in: .whitespaces).replacingOccurrences(of: #"^(?:and |as well as )"#, with: "", options: [.regularExpression, .caseInsensitive])
            }
            let captionWords = Set(caption.lowercased().split { !$0.isLetter && !$0.isNumber })
            let missing = details.filter { detail in
                let words = detail.lowercased().split { !$0.isLetter && !$0.isNumber }.filter {
                    $0.count > 2 && !["the", "and", "his", "her", "its", "their", "with"].contains($0)
                }
                return !words.isEmpty && !words.allSatisfy(captionWords.contains)
            }
            if !missing.isEmpty, details.count > 1 {
                caption += " Retain the specified source details, including " + missing.formatted(.list(type: .and)) + "."
            }
        }
        caption = bindSourceSubjects(caption, brief: latest, referenceCount: request.referenceCount)
        let wire = try H3DirectorPrompt.target(action: .render, message: "I’ve prepared an expanded H3 image prompt.", prompt: caption)
        return try parse(wire, referenceCount: request.referenceCount, userRequest: latest, history: H3DirectorPrompt.history(request.messages), referencePixelsAvailable: referencePixelsAvailable)
    }

    /// If both model attempts chose render but failed to finish a valid proposal, an original
    /// single-turn brief can stand on its own. Later turns need a successfully rebuilt scene.
    static func groundedRender(_ request: ChatRequest, declaredActions: [Bool], referencePixelsAvailable: Bool = false) throws -> Self? {
        guard declaredActions == [true, true], request.messages.count == 1,
              let brief = request.messages.first, brief.role == .user, brief.content.count >= 64,
              H3DirectorPrompt.replyIntent(brief.content) == nil else { return nil }
        // A one-message request can still refer to absent conversation history.
        let earlierWork = /(?i)\b(?:previous|earlier|as before|same as|last (?:one|image|version)|try again|do it again|make it|change it)\b/
        guard !brief.content.contains(earlierWork) else { return nil }
        let wire = try H3DirectorPrompt.target(action: .render, message: "Prompt expansion failed. I’m using your original wording for this image.", prompt: brief.content)
        return try parse(wire, referenceCount: request.referenceCount, userRequest: brief.content, history: [brief], referencePixelsAvailable: referencePixelsAvailable)
    }

    static func parse(_ raw: String, referenceCount: Int, userRequest: String = "", history: [H3DirectorTurn] = [], referencePixelsAvailable: Bool = false) throws -> Self {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let firstLine = text.firstIndex(of: "\n"),
           ["```", "```json"].contains(text[..<firstLine].lowercased()), text.hasSuffix("```") {
            text = String(text[text.index(after: firstLine)...].dropLast(3))
        }
        // The donor can emit a complete text answer and stop just before the closing brace.
        // Only recover the two canonical reply fields with a fully closed JSON string.
        if text.wholeMatch(of: /\{\s*"action"\s*:\s*"reply"\s*,\s*"message"\s*:\s*"(?:\\.|[^"\\])*"\s*/) != nil {
            text.append("}")
        }
        let result = try JSONDecoder().decode(Self.self, from: Data(text.utf8))
        let message = result.message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !message.isEmpty else { throw ChatError("The director returned an empty message.") }
        if result.action == .reply {
            // A syntactically valid reply can still stop at the introduction to its deliverable.
            if message.contains(/(?i)\b(?:here(?:['’]s| is| are)|(?:corrected|revised|updated|requested|following) (?:image|prompt|description|version))[^:\n]{0,200}[:：]$/) {
                throw ChatError("The reply introduced an answer and stopped. Deliver the requested text, choose render for an image correction, or ask a specific clarification.")
            }
            return Self(action: .reply, message: message, prompt: nil)
        }
        let intent = H3DirectorPrompt.replyIntent(userRequest)
        guard intent != .answer else {
            throw ChatError("This turn asks for an answer. Use reply and give the requested explanation or visual observation.")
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
        // Preserve unambiguous positive camera measurements. Alternatives and requests to
        // replace a setting need contextual interpretation and are left to the director.
        let cameraValue = /(?i)\b(?:\d+(?:\.\d+)?\s*mm|f\s*\/\s*\d+(?:\.\d+)?|ISO\s*\d+)\b/
        func cameraValues(_ text: String) -> Set<String> {
            Set(text.matches(of: cameraValue).map { $0.output.lowercased().filter { !$0.isWhitespace } })
        }
        let alternateSetting = /(?i)\b(?:instead of|rather than|replace|avoid|either|or|not|from)\s+(?:(?:the|an?)\s+)?(?:\d+(?:\.\d+)?\s*mm|f\s*\/\s*\d|ISO\s*\d)/
        if !userRequest.contains(alternateSetting),
           !cameraValues(userRequest).isSubset(of: cameraValues(prompt)) {
            throw ChatError("The image prompt omitted or changed a supplied camera setting.")
        }
        // Verify explicit target lettering on the structured response and on every caption-development pass.
        // Text mentioned as a source to replace/translate does not itself have to appear in the finished image.
        // Only enforce quoted substitutions in an affirmative lettering instruction. Quotes
        // can also identify a style, an object to remove, or alternatives the director may choose.
        let substitution = /(?i)(?:^|[.!?;\n]\s*|\band\s+)(?:please\s+)?(?:only\s+)?(?:change|replace|rename|correct|update)\s+(?:only\s+)?(?:(?:the|its)\s+)?(?:(word|number|numeral|lettering|text|title|headline|label|caption)\s+)?(?:from\s+)?(?:"[^"]+"|“[^”]+”|'[^'\n]+')\s+(?:to|with)\s+(?:"([^"]+)"|“([^”]+)”|'([^'\n]+)')/
        let lettering = /(?i)\b(?:sign|poster|wording|typeface|headline|caption|label|lettering|inscription|text)\b/
        for match in userRequest.matches(of: substitution) {
            guard match.output.1 != nil || userRequest.contains(lettering),
                  userRequest[match.range.upperBound...].prefixMatch(of: /(?i)\s+or\b/) == nil,
                  let replacement = match.output.2 ?? match.output.3 ?? match.output.4 else { continue }
            if !prompt.contains(replacement) {
                throw ChatError("The finished lettering must include the supplied replacement exactly: " + String(replacement))
            }
        }
        let copy = /(?i)\b(?:reads?|says?|spells?|reading|saying|spelling|(?:new |final )?(?:title|headline|label|caption|text|lettering)(?:\s+(?:is|of))?)\s*(?:exactly\s*)?[:=]?\s*(?:"([^"]+)"|“([^”]+)”|'([^'\n]+)')/
        for match in userRequest.matches(of: copy) {
            let following = userRequest[match.range.upperBound...]
            if following.prefixMatch(of: /(?i)^\s+(?:to|with)\s+["“']/) != nil { continue }
            if let literal = match.output.1 ?? match.output.2 ?? match.output.3, !prompt.contains(literal) {
                throw ChatError("Keep the requested visible wording exactly as supplied, including spacing, language and punctuation.")
            }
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
        if !referencePixelsAvailable, referenceCount > 0, userRequest.contains(/(?i)\b(?:existing|original|source)\s+(?:lettering|text|wording|inscription)s?\b/) {
            let supplied = userTurns.joined(separator: "\n")
            let quoted = /"([^"\n]+)"|“([^”\n]+)”|(?:^|\s)'([^'\n]+)'(?![\p{L}\d])/
            for match in prompt.matches(of: quoted) {
                if let literal = match.output.1 ?? match.output.2 ?? match.output.3,
                   !supplied.contains(literal) {
                    throw ChatError("The image prompt guessed wording from an unseen reference.")
                }
            }
        }
        if intent == .draftPrompt { return Self(action: .reply, message: prompt, prompt: nil) }
        let summary = (message == prompt || result.prompt == nil) ? H3DirectorPrompt.preparedMessage : message
        return Self(action: .render, message: summary, prompt: prompt)
    }
}
