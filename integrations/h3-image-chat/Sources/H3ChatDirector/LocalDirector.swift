import H3ChatProtocol
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

private struct PreparedTokenizer: TokenizerLoader {
    let tokenizer: any MLXLMCommon.Tokenizer
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer { tokenizer }
}

package enum LocalDirector {
    package typealias RetentionProbe = (DirectorResponse, [String: Int]) throws -> Void

    package static func direct(_ request: ChatRequest, event: ((String) -> Void)? = nil,
                               retentionProbe: RetentionProbe? = nil) async throws -> DirectorResponse {
        let directory = URL(fileURLWithPath: request.donorDirectory, isDirectory: true)
        try validateDonor(at: directory)
        Memory.cacheLimit = 128 * 1024 * 1024
        defer {
            Stream.defaultStream(.gpu).synchronize()
            Memory.clearCache()
        }

        let loader = #huggingFaceTokenizerLoader()
        let tokenizer = try await loader.load(from: directory)
        guard let end = tokenizer.eosTokenId, end == tokenizer.convertTokenToId("<|im_end|>") else {
            throw ChatError("Select a Qwen3.5 donor with its original chat tokenizer.")
        }
        let history = H3DirectorPrompt.history(request.messages)
        let turns: [[String: any Sendable]] = history.map { ["role": $0.role.rawValue, "content": $0.content] }
        func inputTokens(system: String, caption: Bool = false, detail: H3DirectorPrompt.CaptionDetail = .standard, composition: String? = nil) throws -> [Int] {
            var content = turns
            if caption, let last = history.last, !content.isEmpty {
                content[content.count - 1]["content"] = H3DirectorPrompt.captionRequest(last.content, referenceCount: request.referenceCount, detail: detail, composition: composition)
            }
            let messages: [[String: any Sendable]] = [["role": "system", "content": system]] + content
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages, tools: nil, additionalContext: ["enable_thinking": false])
            guard tokens.count <= 3072 else {
                throw ChatError("The recent conversation exceeds 3,072 tokens. Shorten the request or start a new chat with the details to keep.")
            }
            return tokens
        }
        let brief = request.messages.last?.content ?? ""
        let instructions = H3DirectorPrompt.system(referenceCount: request.referenceCount, userRequest: brief)
        let directorTokens = try inputTokens(system: instructions)
        let context = try await LLMModelFactory.shared.load(from: directory, using: PreparedTokenizer(tokenizer: tokenizer))
        var issue = "The response reached the token limit."
        var declaredActions: [Bool] = []
        var validatedRender: DirectorResponse?
        var developmentTokens: [Int]?
        for attempt in 0..<3 {
            let captionOnly = validatedRender != nil || attempt == 2
            if captionOnly, validatedRender == nil, declaredActions != [true, true] { break }
            let detail = H3DirectorPrompt.captionDetail(brief: brief, proposal: validatedRender?.prompt ?? "", referenceCount: request.referenceCount)
            let tokens: [Int]
            if captionOnly {
                tokens = try developmentTokens ?? inputTokens(system: H3DirectorPrompt.captionSystem(referenceCount: request.referenceCount, detail: detail), caption: true, detail: detail)
            } else if attempt == 1 {
                tokens = try inputTokens(system: instructions + "\nFinish the request in this turn. Select the appropriate action and include its complete answer or image description.")
            } else {
                tokens = directorTokens
            }
            let parameters = GenerateParameters(maxTokens: 512, temperature: attempt == 1 && !captionOnly ? 0.35 : 0,
                prefill: .init(stepSize: 128), seed: 0)
            let cache = try context.model.newCache(parameters: parameters)
            event?("generation_start")
            var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(tokens)), model: context.model,
                cache: cache, parameters: parameters)
            var generated: [Int] = []
            var finished = false
            while let token = iterator.next() {
                if generated.isEmpty { event?("first_token") }
                if token == end { finished = true; break }
                generated.append(token)
            }
            let text = context.tokenizer.decode(tokenIds: generated)
            if !captionOnly { declaredActions.append(DirectorResponse.declaresRender(text)) }
            var proposal: DirectorResponse?
            if finished {
                do {
                    proposal = captionOnly
                        ? try DirectorResponse.caption(text, request: request)
                        : try DirectorResponse.parse(text, referenceCount: request.referenceCount,
                            userRequest: request.messages.last?.content ?? "", history: history)
                } catch {
                    issue = error.localizedDescription
                }
            }
            if proposal == nil, captionOnly {
                proposal = try validatedRender ?? DirectorResponse.groundedRender(request, declaredActions: declaredActions)
            }
            guard let result = proposal else { continue }
            if !captionOnly, let prompt = result.prompt {
                let scope = H3DirectorPrompt.captionDetail(brief: brief, proposal: prompt, referenceCount: request.referenceCount)
                if scope != .standard,
                   let next = try? inputTokens(system: H3DirectorPrompt.captionSystem(referenceCount: request.referenceCount, detail: scope),
                                               caption: true, detail: scope, composition: prompt) {
                    // Keep the validated result if a second input or output exceeds its limit.
                    // Each pass reuses the model and ends the lifetime of its own cache.
                    validatedRender = result
                    developmentTokens = next
                    continue
                }
            }
            if let retentionProbe {
                Stream.defaultStream(.gpu).synchronize()
                Memory.clearCache()
                let cacheBytes = cache.flatMap(\.state).reduce(0) { $0 + $1.nbytes }
                let retained = ["inputTokens": tokens.count, "outputTokens": generated.count,
                    "cacheLayers": cache.count, "cacheTokens": cache.map(\.offset).max() ?? 0,
                    "cacheStateBytes": cacheBytes, "mlxActiveBytes": Memory.activeMemory]
                try withExtendedLifetime((context, iterator)) { try retentionProbe(result, retained) }
            }
            return result
        }
        throw ChatError("The director could not finish a valid proposal. " + issue)
    }

    private static func validateDonor(at directory: URL) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let architecture = config?["text_config"] as? [String: Any]
        let quantization = config?["quantization"] as? [String: Any]
        guard config?["model_type"] as? String == "qwen3_5", architecture?["hidden_size"] as? Int == 2560,
              architecture?["num_hidden_layers"] as? Int == 32, quantization?["bits"] as? Int == 4 else {
            throw ChatError("Chat requires the unadapted 4-bit MLX Qwen3.5-4B donor.")
        }
        for filename in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
            guard FileManager.default.isReadableFile(atPath: directory.appendingPathComponent(filename).path) else {
                throw ChatError("The local donor is missing \(filename).")
            }
        }
    }
}
