import Foundation
import InferenceContracts

public extension H3PlatoKeySelection.Donor {
  var modelSetupPresetID: String {
    switch self {
    case .qwen08B: "swift-h3-plato-08b-text"
    case .qwen2B: "swift-h3-plato-2b-text"
    case .qwen4B: "swift-h3-plato-text"
    }
  }
  var ridgeKey: H3PlatoKeySelection.Variant {
    switch self {
    case .qwen08B: .ridge08B
    case .qwen2B: .ridge2B
    case .qwen4B: .ridge
    }
  }
  var trainedTextKey: H3PlatoKeySelection.Variant {
    switch self {
    case .qwen08B: .textLoRA08B
    case .qwen2B: .textLoRA2B
    case .qwen4B: .textLoRA
    }
  }
  var librarySubpath: String {
    let folder = self == .qwen4B ? "WeeTodd/assistant-qualification/" : "WeeTodd/H3/TextEncoders/"
    return folder + modelName + "-MLX-4bit"
  }
}

public extension ModelSetupPreset {
  var h3PlatoDonor: H3PlatoKeySelection.Donor? {
    H3PlatoKeySelection.Donor.allCases.first { $0.modelSetupPresetID == id }
  }
}

/// Per-clip links to the installed donor, key and alignment inputs.
public struct H3PlatoEncoderLinks: Codable, Equatable, Sendable {
  public var donorDirectory: String
  public var keyPath: String
  public var sinkPath: String
  public var targetTokenizerPath: String?
  // Ridge predates persisted key hashes. Keep its original document and fingerprint encoding.
  private var selectedKeySHA256: String?
  private enum CodingKeys: String, CodingKey {
    case donorDirectory, keyPath, sinkPath, targetTokenizerPath
    case selectedKeySHA256 = "keySHA256"
  }
  public var keySHA256: String { selectedKeySHA256 ?? H3PlatoKeySelection.Variant.ridge.keySHA256 }
  public var variant: H3PlatoKeySelection.Variant? { H3PlatoKeySelection.Variant(keySHA256: keySHA256) }

  public init(donorDirectory: String = "", keyPath: String = "", sinkPath: String = "",
    keySHA256: String? = nil, targetTokenizerPath: String? = nil) {
    self.donorDirectory = donorDirectory
    self.keyPath = keyPath
    self.sinkPath = sinkPath
    self.selectedKeySHA256 = keySHA256 == H3PlatoKeySelection.Variant.ridge.keySHA256 ? nil : keySHA256
    self.targetTokenizerPath = targetTokenizerPath
  }

  public static var keyFilename: String { H3PlatoKeySelection.Variant.ridge.filename }
  public static var targetTokenizerFilename: String { H3PlatoKeySelection.targetTokenizerFilename }
  public static func label(for variant: H3PlatoKeySelection.Variant?) -> String {
    switch variant {
    case .ridge, .ridge2B, .ridge08B: "Ridge"
    case .textLoRA: "Trained text LoRA · recommended for dialogue"
    case .textLoRA2B, .textLoRA08B: "Trained text LoRA"
    case .textVisionLoRA, .textVisionLoRA2B, .textVisionLoRA08B: "Text + vision key · text only"
    case nil: "Unknown key"
    }
  }

  /// Run on a background queue. Identify the actual bytes, including renamed files.
  public func selectingKey(_ url: URL, targetTokenizer: String? = nil) throws -> Self {
    let file = url.standardizedFileURL.resolvingSymlinksInPath()
    let inspected = try PlatoKeyInspection.inspect(file)
    guard let variant = H3PlatoKeySelection.Variant(keySHA256: inspected.sha256) else {
      throw StudioError.invalid("Choose a published Qwen3.5 H3 projection key supported by Studio.")
    }
    guard let donor = self.variant?.donor, donor == variant.donor else {
      throw StudioError.invalid("This key requires the " + variant.donor.modelName + " donor. Select that text encoder first.")
    }
    let target = !variant.isTrained ? nil : targetTokenizer ?? targetTokenizerPath
      ?? url.deletingLastPathComponent().appendingPathComponent(Self.targetTokenizerFilename).path
    return Self(donorDirectory: donorDirectory, keyPath: file.path, sinkPath: sinkPath,
      keySHA256: variant.keySHA256, targetTokenizerPath: target)
  }
  public static var sinkFilename: String { H3PlatoKeySelection.sinkFilename }
  public static let donorFiles = ["config.json", "model.safetensors", "tokenizer.json"]

  public var sourcePaths: [String] {
    let root = URL(fileURLWithPath: donorDirectory)
    return Self.donorFiles.map { root.appendingPathComponent($0).path } + [keyPath, sinkPath] + [targetTokenizerPath].compactMap { $0 }
  }

  func resolved() throws -> H3PlatoKeySelection {
    guard let variant else {
      throw StudioError.invalid("Choose a verified H3 projection key supported by Studio.")
    }
    guard variant.isTrained == (targetTokenizerPath != nil) else {
      throw StudioError.invalid("Trained H3 keys require the original H3 tokenizer for text alignment. Ridge uses the donor tokenizer alone.")
    }
    var paths = [(variant.donor.modelName + " donor folder", donorDirectory), ("H3 projection key", keyPath), ("H3 first-token sink", sinkPath)]
    if let targetTokenizerPath { paths.append(("H3 target tokenizer", targetTokenizerPath)) }
    for (name, path) in paths {
      guard path.hasPrefix("/"), !path.utf8.contains(0), path.utf8.count <= 4096 else {
        throw StudioError.invalid("Link the installed " + name + " in the H3 text encoder settings.")
      }
    }
    return H3PlatoKeySelection(donorDirectory: URL(fileURLWithPath: donorDirectory),
      keyURL: URL(fileURLWithPath: keyPath), sinkURL: URL(fileURLWithPath: sinkPath), variant: variant,
      targetTokenizerURL: targetTokenizerPath.map { URL(fileURLWithPath: $0) })
  }

  public static func fromRecipe(_ value: Any?) throws -> Self? {
    guard let value else { return nil }
    let selection = try H3PlatoKeySelection(recipe: value)
    return Self(donorDirectory: selection.donorDirectory.path, keyPath: selection.keyURL.path, sinkPath: selection.sinkURL.path,
      keySHA256: selection.variant.keySHA256, targetTokenizerPath: selection.targetTokenizerURL?.path)
  }

  func recipe() throws -> [String: String] {
    let selection = try resolved()
    for path in sourcePaths {
      let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
      let metadata = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      guard metadata?.isRegularFile == true, (metadata?.fileSize ?? 0) > 0, FileManager.default.isReadableFile(atPath: url.path) else {
        throw StudioError.invalid("Relink the missing H3 projected encoder input: " + path)
      }
    }
    if let targetTokenizerPath { try Self.verifyTargetTokenizer(URL(fileURLWithPath: targetTokenizerPath)) }
    try Self.validateDonor(selection.donorDirectory, expected: selection.variant.donor)
    return selection.recipe
  }

  /// Discovery reads only bounded config and weight metadata. Worker and frozen-job validation also check SHA-256.
  static func installedDonor(in folder: URL) -> H3PlatoKeySelection.Donor? {
    let config = folder.appendingPathComponent("config.json").resolvingSymlinksInPath()
    let weights = folder.appendingPathComponent("model.safetensors").resolvingSymlinksInPath()
    guard let size = try? config.resourceValues(forKeys: [.fileSizeKey]).fileSize, (1...2 * 1024 * 1024).contains(size),
      let data = try? Data(contentsOf: config), let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
      json["model_type"] as? String == "qwen3_5", let text = json["text_config"] as? [String: Any],
      let quant = json["quantization"] as? [String: Any], quant["bits"] as? Int == 4, quant["group_size"] as? Int == 64,
      let bytes = try? weights.resourceValues(forKeys: [.fileSizeKey]).fileSize,
      donorFiles.allSatisfy({ FileManager.default.isReadableFile(atPath: folder.appendingPathComponent($0).path) }) else { return nil }
    let donor: H3PlatoKeySelection.Donor
    switch (text["hidden_size"] as? Int, text["num_hidden_layers"] as? Int) {
    case (1024, 24): donor = .qwen08B
    case (2048, 24): donor = .qwen2B
    case (2560, 32): donor = .qwen4B
    default: return nil
    }
    return UInt64(bytes) == donor.weightsBytes ? donor : nil
  }

  public static func validateDonor(_ folder: URL, expected: H3PlatoKeySelection.Donor) throws {
    guard installedDonor(in: folder) == expected else {
      throw StudioError.invalid("Choose the " + expected.modelName + " MLX 4-bit donor folder matching this H3 key.")
    }
  }

  private static func verifyTargetTokenizer(_ url: URL) throws {
    let target = url.resolvingSymlinksInPath()
    guard let size = try target.resourceValues(forKeys: [.fileSizeKey]).fileSize, (1...32 * 1024 * 1024).contains(size) else {
      throw StudioError.invalid("Choose the original H3 target tokenizer for the trained key.")
    }
    do { try GenerationLibraryFileIdentity.verifyRelease(target, bytes: Int64(size), sha256: H3PlatoKeySelection.targetTokenizerSHA256) }
    catch {
      try Task.checkCancellation()
      throw StudioError.invalid("The target tokenizer checksum differs from the original H3 tokenizer. Relink its tokenizer.json for trained-key alignment.")
    }
  }

  /// Resolve initial links only after the user chooses a projected encoder. File verification belongs off the UI thread.
  public static func initialSelection(library: URL?, remembered: Self, donor: H3PlatoKeySelection.Donor = .qwen4B) -> Self {
    var result = remembered.variant?.donor == donor ? remembered : Self(keySHA256: donor.ridgeKey.keySHA256)
    guard let library else { return result }
    let keys = library.appendingPathComponent("WeeTodd/PlatoKeys/H3")
    let folder = library.appendingPathComponent(donor.librarySubpath)
    let sink = keys.appendingPathComponent(sinkFilename)
    let fm = FileManager.default
    if result.donorDirectory.isEmpty, installedDonor(in: folder) == donor { result.donorDirectory = folder.path }
    if result.sinkPath.isEmpty, fm.isReadableFile(atPath: sink.path) { result.sinkPath = sink.path }
    guard result.keyPath.isEmpty else { return result }
    for variant in [donor.trainedTextKey, donor.ridgeKey] {
      let file = keys.appendingPathComponent(variant.filename).resolvingSymlinksInPath()
      guard (try? GenerationLibraryFileIdentity.verifyRelease(file, bytes: Int64(variant.fileBytes), sha256: variant.keySHA256)) != nil else { continue }
      var target: URL?
      if variant.isTrained {
        let support = library.appendingPathComponent("WeeTodd/H3/Support")
        target = [keys.appendingPathComponent(targetTokenizerFilename),
          support.appendingPathComponent("h3-swift-fl2va-support/tokenizer/tokenizer.json"),
          support.appendingPathComponent("h3-swift-ref2va-support/tokenizer/tokenizer.json")]
          .first { (try? verifyTargetTokenizer($0)) != nil }
        guard target != nil else { continue }
      }
      return Self(donorDirectory: result.donorDirectory, keyPath: file.path, sinkPath: result.sinkPath,
        keySHA256: variant.keySHA256, targetTokenizerPath: target?.path)
    }
    return result
  }

  public static func validateTask(clip: Clip, in project: StudioProject) throws {
    guard clip.engine == .h3, ["t2v", "t2va"].contains(clip.inferredTask),
      clip.attachments.allSatisfy({ $0.role == .lora }), clip.continuityMode == "independent",
      !project.isContinuousSceneMember(clip), !project.shouldSaveContinuityContext(for: clip),
      clip.extensionDirection.isEmpty, clip.audioDriverSelection == nil, clip.musicSource == nil,
      clip.generationSelection?.h3Joint == nil, clip.generationSelection?.h3MotionFidelity == nil,
      clip.generationSelection?.h3Reference == nil else {
      throw StudioError.invalid("The projected Qwen3.5 encoder requires independent text-to-video with generated audio. Choose the full encoder for references, controls, continuity or refinement.")
    }
  }

  func matchesProjectedComponents(_ recipe: [String: Any]) -> Bool {
    guard let components = recipe["components"] as? [String: Any],
      components["text_encoder"] == nil, components["processor"] == nil,
      let path = components["tokenizer"] as? String, path.hasPrefix("/") else { return false }
    let expected = URL(fileURLWithPath: donorDirectory).appendingPathComponent("tokenizer.json")
    return expected.resolvingSymlinksInPath().standardizedFileURL == URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL
  }

  static func supports(_ recipe: [String: Any]) -> Bool {
    let components = recipe["components"] as? [String: Any]
    let conditioning = recipe["conditioning"] as? [String: Any]
    let config = recipe["config"] as? [String: Any]
    let incompatible = ["fasth3", "fasth3_omni", "vdn", "two_stage", "refinement", "joint_refinement",
      "joint_latents", "motion_fidelity", "continuation", "still_image"]
    return components?["task"] as? String == "t2va" && components?["vision_encoder"] == nil
      && components?["fun_controlnet"] == nil && conditioning?["task"] as? String == "t2v"
      && (conditioning?["inputs"] as? [Any])?.isEmpty == true
      && (conditioning?["audio_policy"] as? String ?? "generated") == "generated"
      && (config?["transformer_backend"] as? String ?? "mlx") == "mlx"
      && (config?["attention_policy"] as? String ?? "dense") == "dense"
      && incompatible.allSatisfy { recipe[$0] == nil }
  }
}
