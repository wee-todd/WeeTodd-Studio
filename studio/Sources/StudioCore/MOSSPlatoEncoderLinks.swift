import Foundation
import InferenceContracts

/// Editable links stay on the draft until both published components are available for admission.
public struct MOSSPlatoEncoderLinks: Codable, Equatable, Hashable, Sendable {
  public var donorDirectory: String
  public var keyPath: String
  public init(donorDirectory: String = "", keyPath: String = "") {
    self.donorDirectory = donorDirectory
    self.keyPath = keyPath
  }

  public func selection() throws -> MOSSPlatoKeySelection {
    let value = MOSSPlatoKeySelection(donorDirectory: donorDirectory, keyPath: keyPath)
    try value.validate()
    return MOSSPlatoKeySelection(donorDirectory: URL(fileURLWithPath: donorDirectory).standardizedFileURL.resolvingSymlinksInPath().path,
      keyPath: URL(fileURLWithPath: keyPath).standardizedFileURL.resolvingSymlinksInPath().path)
  }

  public static func matches(_ first: Self?, _ second: Self?) -> Bool {
    if first == second { return true }
    guard let first, let second, let selection = try? first.selection() else { return false }
    return selection == (try? second.selection())
  }

  public static func fromRequest(_ value: Any?) throws -> Self? {
    guard let value else { return nil }
    guard let object = value as? [String: String] else { throw StudioError.invalid("Invalid MOSS projected encoder in the saved request.") }
    let data = try JSONSerialization.data(withJSONObject: object)
    let selection = try JSONDecoder().decode(MOSSPlatoKeySelection.self, from: data)
    return Self(donorDirectory: selection.donorDirectory, keyPath: selection.keyPath)
  }

  public static func verifyKey(_ url: URL) throws {
    do {
      try GenerationLibraryFileIdentity.verifyRelease(url.resolvingSymlinksInPath(),
        bytes: Int64(MOSSPlatoKeySelection.keyBytes), sha256: MOSSPlatoKeySelection.keyDigest)
    } catch {
      try Task.checkCancellation()
      throw StudioError.invalid("Choose the published MOSS Qwen3.5-2B to 9B ridge key.")
    }
  }

  /// Discovery reads the small config and verifies weight metadata. The worker pins every file.
  public static func verifyDonor(_ folder: URL) throws {
    let config = folder.appendingPathComponent("config.json").resolvingSymlinksInPath()
    let model = folder.appendingPathComponent("model.safetensors").resolvingSymlinksInPath()
    let tokenizer = folder.appendingPathComponent("tokenizer.json").resolvingSymlinksInPath()
    guard (try? model.resourceValues(forKeys: [.fileSizeKey]).fileSize) == Int(MOSSPlatoKeySelection.donorWeightsBytes),
      (try? tokenizer.resourceValues(forKeys: [.fileSizeKey]).fileSize) == MOSSPlatoKeySelection.donorTokenizerBytes,
      (try? GenerationLibraryFileIdentity.verifyRelease(config, bytes: Int64(MOSSPlatoKeySelection.donorConfigBytes),
        sha256: MOSSPlatoKeySelection.donorConfigSHA256)) != nil else {
      throw StudioError.invalid("Choose the Qwen3.5-2B MLX 4-bit donor folder for the MOSS ridge key.")
    }
  }

  public static func validateTask(_ draft: DrawThingsImageDraft) throws {
    guard draft.mossLayout?.sourceReconstruction?.enabled != true, draft.mossImage?.regionalLayout != true else {
      throw StudioError.invalid("The projected MOSS encoder supports global prompts from text or a layout. Use Qwen3.5-9B for enforced subject boxes or source reconstruction.")
    }
  }
}
