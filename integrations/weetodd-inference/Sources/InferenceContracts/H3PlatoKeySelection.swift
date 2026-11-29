import Foundation

/// The version covers the donor conversion, tokenizer, fitted projection and first-token treatment.
public struct H3PlatoKeySelection: Equatable, Sendable {
  public static let format = "weetodd-h3-plato-qwen35-4b-v1"
  public static let keySHA256 = "e37df0b80691505ad4798c5d9913193e7ea3c5588162651f8b11f24b1f0d5270"
  public static let donorWeightsSHA256 = "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"
  public static let sinkSHA256 = "164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285"
  public static let sinkFilename = "h3_qwen32b_token0_sink.safetensors"

  public let donorDirectory: URL
  public let keyURL: URL
  public let sinkURL: URL

  public init(donorDirectory: URL, keyURL: URL, sinkURL: URL) {
    self.donorDirectory = donorDirectory
    self.keyURL = keyURL
    self.sinkURL = sinkURL
  }

  public init(recipe value: Any) throws {
    guard let fields = value as? [String: String],
      Set(fields.keys) == ["format", "donor_directory", "key_path", "key_sha256", "sink_path"],
      fields["format"] == Self.format, fields["key_sha256"] == Self.keySHA256,
      let donor = fields["donor_directory"], let key = fields["key_path"], let sink = fields["sink_path"],
      [donor, key, sink].allSatisfy({ $0.hasPrefix("/") && !$0.utf8.contains(0) && $0.utf8.count <= 4096 })
    else { throw ContractError.invalid("Invalid H3 Qwen3.5-4B Plato’s Key selection or asset paths.") }
    self.init(donorDirectory: URL(fileURLWithPath: donor), keyURL: URL(fileURLWithPath: key),
      sinkURL: URL(fileURLWithPath: sink))
  }

  public var recipe: [String: String] {
    ["format": Self.format, "donor_directory": donorDirectory.path, "key_path": keyURL.path,
      "key_sha256": Self.keySHA256, "sink_path": sinkURL.path]
  }
}
