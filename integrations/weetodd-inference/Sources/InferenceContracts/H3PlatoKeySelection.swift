import Foundation

/// A saved digest identifies the fitted map, its layer taps and token alignment.
public struct H3PlatoKeySelection: Equatable, Sendable {
  public enum Donor: String, CaseIterable, Sendable {
    case qwen08B = "0.8B", qwen2B = "2B", qwen4B = "4B"

    public var modelName: String { "Qwen3.5-" + rawValue }
    public var format: String { "weetodd-h3-plato-qwen35-" + rawValue.lowercased() + "-v1" }

    public var configBytes: Int {
      switch self {
      case .qwen08B: 3112
      case .qwen2B: 3113
      case .qwen4B: 3366
      }
    }

    public var configSHA256: String {
      switch self {
      case .qwen08B: "ba7770da23eae5ebd6827571f086e331956b33f4442a9e876fb4aa10969a6772"
      case .qwen2B: "beb7fc5a6e0405fe332821cf1a8ef7b69bb390a8c8933171647de5579debf949"
      case .qwen4B: "f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa"
      }
    }

    public var weightsBytes: UInt64 {
      switch self {
      case .qwen08B: 625_229_487
      case .qwen2B: 1_722_271_785
      case .qwen4B: 3_034_300_695
      }
    }

    public var weightsSHA256: String {
      switch self {
      case .qwen08B: "f5a0d9dd3efa73510542a8023d610ff26be2b4b020d181cfc4bedaa1fcc5dd9e"
      case .qwen2B: "713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5"
      case .qwen4B: "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"
      }
    }
  }

  /// Public aliases for previously saved Qwen3.5-4B jobs.
  public static let format = Donor.qwen4B.format
  public static let donorWeightsSHA256 = Donor.qwen4B.weightsSHA256
  public static let donorTokenizerSHA256 = "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4"
  public static let sinkSHA256 = "164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285"
  public static let sinkFilename = "h3_qwen32b_token0_sink.safetensors"
  public static let targetTokenizerSHA256 = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
  public static let targetTokenizerFilename = "h3_qwen32b_tokenizer.json"
  /// Digest used by the original ridge-only API.
  public static let keySHA256 = Variant.ridge.keySHA256

  public enum Variant: String, CaseIterable, Sendable {
    case ridge, textLoRA, textVisionLoRA
    case ridge2B, textLoRA2B, textVisionLoRA2B
    case ridge08B, textLoRA08B, textVisionLoRA08B

    public var donor: Donor {
      switch self {
      case .ridge, .textLoRA, .textVisionLoRA: .qwen4B
      case .ridge2B, .textLoRA2B, .textVisionLoRA2B: .qwen2B
      case .ridge08B, .textLoRA08B, .textVisionLoRA08B: .qwen08B
      }
    }

    private enum Fit: String { case ridge, lora, lora_vision }

    private var fit: Fit {
      switch self {
      case .ridge, .ridge2B, .ridge08B: .ridge
      case .textLoRA, .textLoRA2B, .textLoRA08B: .lora
      case .textVisionLoRA, .textVisionLoRA2B, .textVisionLoRA08B: .lora_vision
      }
    }

    public var isTrained: Bool { fit != .ridge }

    public var keySHA256: String {
      switch self {
      case .ridge08B: "ac7800190af65e7dd51f6286d851c6cf362b93177106daddde1a5d744e43de34"
      case .textLoRA08B: "79ffbfb9e2a2751a2a84cd026ef41b238c954a30fc46a22fbdb6e4dbbc23189b"
      case .textVisionLoRA08B: "5074cc7c28f6e0a245c39f10843f1fb3e595e77091e890189ad88c5f19079822"
      case .ridge2B: "3bf309ffa40ed10fd173fe066fa1db087e2477fef92211433f22b3595c77ff97"
      case .textLoRA2B: "4a111a0f72ed155ecc5da7adb3b4dd0ea18ac09c5f2b5c148531f55826de27fa"
      case .textVisionLoRA2B: "590c4288f5824eadec2df649b9c9b3adb2d3a480bf6e7844cff3f4fc46fbeafb"
      case .ridge: "e37df0b80691505ad4798c5d9913193e7ea3c5588162651f8b11f24b1f0d5270"
      case .textLoRA: "ba8bc70966b9165af741f905e35789cafea4b95c4be7f8584247e58eba0e4864"
      case .textVisionLoRA: "87b74623938878cdeb1f8dfbc47fa1daf6b803e101eb7627f81a9a3ec771670e"
      }
    }

    public var fileBytes: Int {
      switch self {
      case .ridge08B: 20_997_108
      case .textLoRA08B: 88_517_732
      case .textVisionLoRA08B: 156_513_044
      case .ridge2B: 41_972_740
      case .textLoRA2B: 169_532_908
      case .textVisionLoRA2B: 308_462_076
      case .ridge: 52_460_548
      case .textLoRA: 242_291_212
      case .textVisionLoRA: 412_700_188
      }
    }

    public var filename: String {
      "minimax_h3_32b_pk_" + fit.rawValue + "_qwen3.5_" + donor.rawValue.lowercased() + ".safetensors"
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
    guard let fields = value as? [String: String],
      let hash = fields["key_sha256"], let variant = Variant(keySHA256: hash), fields["format"] == variant.donor.format,
      let donor = fields["donor_directory"], let key = fields["key_path"], let sink = fields["sink_path"]
    else { throw ContractError.invalid("The H3 key and Qwen3.5 donor recipe format must match a supported release.") }
    var required: Set<String> = ["format", "donor_directory", "key_path", "key_sha256", "sink_path"]
    if variant.isTrained { required.insert("target_tokenizer_path") }
    let target = fields["target_tokenizer_path"]
    guard Set(fields.keys) == required, ([donor, key, sink] + [target].compactMap { $0 }).allSatisfy({
      $0.hasPrefix("/") && !$0.utf8.contains(0) && $0.utf8.count <= 4096
    }) else { throw ContractError.invalid("The H3 encoder recipe must include the local asset paths for its key.") }
    self.init(donorDirectory: URL(fileURLWithPath: donor), keyURL: URL(fileURLWithPath: key),
      sinkURL: URL(fileURLWithPath: sink), variant: variant, targetTokenizerURL: target.map { URL(fileURLWithPath: $0) })
  }

  public var recipe: [String: String] {
    var fields = ["format": variant.donor.format, "donor_directory": donorDirectory.path, "key_path": keyURL.path,
      "key_sha256": variant.keySHA256, "sink_path": sinkURL.path]
    fields["target_tokenizer_path"] = targetTokenizerURL?.path
    return fields
  }
}
