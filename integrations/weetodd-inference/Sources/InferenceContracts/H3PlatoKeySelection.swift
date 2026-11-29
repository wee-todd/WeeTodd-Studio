import Foundation

/// A saved digest identifies the fitted map, its layer taps and token alignment.
public struct H3PlatoKeySelection: Equatable, Sendable {
  public static let format = "weetodd-h3-plato-qwen35-4b-v1"
  public static let donorWeightsSHA256 = "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"
  public static let sinkSHA256 = "164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285"
  public static let sinkFilename = "h3_qwen32b_token0_sink.safetensors"
  public static let targetTokenizerSHA256 = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
  public static let targetTokenizerFilename = "h3_qwen32b_tokenizer.json"
  /// Digest used by the original ridge-only API.
  public static let keySHA256 = Variant.ridge.keySHA256

  public enum Variant: String, CaseIterable, Sendable {
    case ridge, textLoRA, textVisionLoRA

    public var keySHA256: String {
      switch self {
      case .ridge: "e37df0b80691505ad4798c5d9913193e7ea3c5588162651f8b11f24b1f0d5270"
      case .textLoRA: "ba8bc70966b9165af741f905e35789cafea4b95c4be7f8584247e58eba0e4864"
      case .textVisionLoRA: "87b74623938878cdeb1f8dfbc47fa1daf6b803e101eb7627f81a9a3ec771670e"
      }
    }

    public var fileBytes: Int {
      switch self {
      case .ridge: 52_460_548
      case .textLoRA: 242_291_212
      case .textVisionLoRA: 412_700_188
      }
    }

    public var filename: String {
      let kind: String
      switch self {
      case .ridge: kind = "ridge"
      case .textLoRA: kind = "lora"
      case .textVisionLoRA: kind = "lora_vision"
      }
      return "minimax_h3_32b_pk_" + kind + "_qwen3.5_4b.safetensors"
    }

    public init?(keySHA256: String) {
      guard let match = Self.allCases.first(where: { $0.keySHA256 == keySHA256 }) else { return nil }
      self = match
    }

  }

  public let donorDirectory: URL
  public let keyURL: URL
  public let sinkURL: URL
  public let variant: Variant
  public let targetTokenizerURL: URL?

  public init(donorDirectory: URL, keyURL: URL, sinkURL: URL, variant: Variant = .ridge,
    targetTokenizerURL: URL? = nil) {
    self.donorDirectory = donorDirectory
    self.keyURL = keyURL
    self.sinkURL = sinkURL
    self.variant = variant
    self.targetTokenizerURL = targetTokenizerURL
  }

  public init(recipe value: Any) throws {
    guard let fields = value as? [String: String], fields["format"] == Self.format,
      let hash = fields["key_sha256"], let variant = Variant(keySHA256: hash),
      let donor = fields["donor_directory"], let key = fields["key_path"], let sink = fields["sink_path"]
    else { throw ContractError.invalid("Unknown H3 Qwen3.5-4B key or recipe format.") }
    var required: Set<String> = ["format", "donor_directory", "key_path", "key_sha256", "sink_path"]
    if variant != .ridge { required.insert("target_tokenizer_path") }
    let target = fields["target_tokenizer_path"]
    guard Set(fields.keys) == required, ([donor, key, sink] + [target].compactMap { $0 }).allSatisfy({
      $0.hasPrefix("/") && !$0.utf8.contains(0) && $0.utf8.count <= 4096
    }) else { throw ContractError.invalid("The H3 encoder recipe must include the local asset paths for its key.") }
    self.init(donorDirectory: URL(fileURLWithPath: donor), keyURL: URL(fileURLWithPath: key),
      sinkURL: URL(fileURLWithPath: sink), variant: variant, targetTokenizerURL: target.map { URL(fileURLWithPath: $0) })
  }

  public var recipe: [String: String] {
    var fields = ["format": Self.format, "donor_directory": donorDirectory.path, "key_path": keyURL.path,
      "key_sha256": variant.keySHA256, "sink_path": sinkURL.path]
    fields["target_tokenizer_path"] = targetTokenizerURL?.path
    return fields
  }
}
