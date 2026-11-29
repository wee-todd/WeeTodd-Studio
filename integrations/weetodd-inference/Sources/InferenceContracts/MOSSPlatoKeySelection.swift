import Foundation

/// The published MOSS-template ridge key and the exact MLX donor release used with it.
public struct MOSSPlatoKeySelection: Codable, Hashable, Sendable {
  public static let formatID = "weetodd-moss-plato-qwen35-2b-v1"
  public static let keyFilename = "qwen35_2b_to_qwen35_9b_moss_image_ridge.safetensors"
  public static let keyDigest = "f38d9545188a600acf6d5726d6966042420f53f3e226977bbff42ed64a1b57df"
  public static let keyBytes = 16_803_436
  public static let donorWeightsSHA256 = H3PlatoKeySelection.Donor.qwen2B.weightsSHA256
  public static let donorWeightsBytes = H3PlatoKeySelection.Donor.qwen2B.weightsBytes
  public static let donorConfigSHA256 = H3PlatoKeySelection.Donor.qwen2B.configSHA256
  public static let donorConfigBytes = H3PlatoKeySelection.Donor.qwen2B.configBytes
  public static let donorTokenizerSHA256 = H3PlatoKeySelection.donorTokenizerSHA256
  public static let donorTokenizerBytes = 19_989_343

  public let format: String
  public let donorDirectory: String
  public let keyPath: String
  public let keySHA256: String

  public init(donorDirectory: String, keyPath: String) {
    self.format = Self.formatID
    self.donorDirectory = donorDirectory
    self.keyPath = keyPath
    self.keySHA256 = Self.keyDigest
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    format = try fields.decode(String.self, forKey: .format)
    donorDirectory = try fields.decode(String.self, forKey: .donorDirectory)
    keyPath = try fields.decode(String.self, forKey: .keyPath)
    keySHA256 = try fields.decode(String.self, forKey: .keySHA256)
    try validate()
  }

  public func validate() throws {
    guard format == Self.formatID, keySHA256 == Self.keyDigest else {
      throw ContractError.invalid("Select the published Qwen3.5-2B ridge key calibrated for MOSS-Image.")
    }
    guard [donorDirectory, keyPath].allSatisfy({
      $0.hasPrefix("/") && !$0.utf8.contains(0) && $0.utf8.count <= 4096
    }) else {
      throw ContractError.invalid("The MOSS projected encoder requires absolute local donor and key paths.")
    }
  }
}
