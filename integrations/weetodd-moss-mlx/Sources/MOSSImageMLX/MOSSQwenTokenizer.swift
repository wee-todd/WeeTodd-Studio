import Foundation
import Hub
import Tokenizers

public final class MOSSQwenTokenizer {
  let tokenizer: any Tokenizer
  public static func render(_ prompt: String) -> String {
    "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n<think>\n"
  }
  public init(directory: URL) async throws { tokenizer = try await AutoTokenizer.from(modelFolder: directory) }
  init(projectedData: Data) throws {
    guard let model = try JSONSerialization.jsonObject(with: projectedData) as? [NSString: Any] else {
      throw MOSSError("Invalid MOSS donor tokenizer JSON.")
    }
    tokenizer = try AutoTokenizer.from(tokenizerConfig: ["tokenizer_class": "TokenizersBackend",
      "eos_token": "<|im_end|>", "clean_up_tokenization_spaces": false], tokenizerData: Config(model))
  }
  static func projectedPrompt(_ prompt: String) -> String {
    // Match Python str.strip(): include U+001C–001F and preserve zero-width space.
    let space = CharacterSet.whitespacesAndNewlines.subtracting(CharacterSet(charactersIn: "\u{200b}"))
      .union(CharacterSet(charactersIn: "\u{1c}\u{1d}\u{1e}\u{1f}"))
    let trimmed = prompt.trimmingCharacters(in: space)
    if trimmed.hasPrefix("<|im_start|>") || trimmed.hasPrefix("<|turn>") { return prompt }
    return render(trimmed)
  }
  func projectedTokens(_ prompt: String) throws -> [Int] {
    let ids = tokenizer.encode(text: Self.projectedPrompt(prompt), addSpecialTokens: false)
    guard (1...1024).contains(ids.count), ids.allSatisfy({ (0..<248320).contains($0) }) else {
      throw MOSSError("The MOSS projected encoder accepts up to 1024 donor tokens including its prompt template.")
    }
    return ids
  }
  public func tokens(_ prompt: String) throws -> [Int] {
    let tokens = tokenizer.encode(text: Self.render(prompt), addSpecialTokens: false)
    guard !tokens.isEmpty, tokens.count <= 4096, tokens.allSatisfy({ (0..<248320).contains($0) }) else {
      throw MOSSError("MOSS accepts up to 4096 tokens including its template. Shorten the prompt or layout; nothing was truncated.")
    }
    return tokens
  }
}
