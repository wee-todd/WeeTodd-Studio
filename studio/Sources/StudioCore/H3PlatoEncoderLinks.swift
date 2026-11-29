import Foundation
import InferenceContracts

/// Per-clip links to the installed donor and the two released H3 projection assets.
public struct H3PlatoEncoderLinks: Codable, Equatable {
  public var donorDirectory: String
  public var keyPath: String
  public var sinkPath: String

  public init(donorDirectory: String = "", keyPath: String = "", sinkPath: String = "") {
    self.donorDirectory = donorDirectory
    self.keyPath = keyPath
    self.sinkPath = sinkPath
  }

  public static let keyFilename = "minimax_h3_32b_pk_ridge_qwen3.5_4b.safetensors"
  public static var sinkFilename: String { H3PlatoKeySelection.sinkFilename }
  public static let donorFiles = ["config.json", "model.safetensors", "tokenizer.json"]

  public var sourcePaths: [String] {
    let root = URL(fileURLWithPath: donorDirectory)
    return Self.donorFiles.map { root.appendingPathComponent($0).path } + [keyPath, sinkPath]
  }

  func resolved() throws -> H3PlatoKeySelection {
    for (name, path) in [("Qwen3.5-4B donor folder", donorDirectory), ("H3 ridge key", keyPath), ("H3 first-token sink", sinkPath)] {
      guard path.hasPrefix("/"), !path.utf8.contains(0), path.utf8.count <= 4096 else {
        throw StudioError.invalid("Link the installed " + name + " in the H3 text encoder settings.")
      }
    }
    return H3PlatoKeySelection(donorDirectory: URL(fileURLWithPath: donorDirectory),
      keyURL: URL(fileURLWithPath: keyPath), sinkURL: URL(fileURLWithPath: sinkPath))
  }

  public static func fromRecipe(_ value: Any?) throws -> Self? {
    guard let value else { return nil }
    let selection = try H3PlatoKeySelection(recipe: value)
    return Self(donorDirectory: selection.donorDirectory.path, keyPath: selection.keyURL.path, sinkPath: selection.sinkURL.path)
  }

  func recipe() throws -> [String: String] {
    let fields = try resolved().recipe
    for path in sourcePaths {
      let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
      let metadata = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      guard metadata?.isRegularFile == true, (metadata?.fileSize ?? 0) > 0, FileManager.default.isReadableFile(atPath: url.path) else {
        throw StudioError.invalid("Relink the missing H3 projected encoder input: " + path)
      }
    }
    return fields
  }

  public static func validateTask(clip: Clip, in project: StudioProject) throws {
    guard clip.engine == .h3, ["t2v", "t2va"].contains(clip.inferredTask),
      clip.attachments.allSatisfy({ $0.role == .lora }), clip.continuityMode == "independent",
      !project.shouldSaveContinuityContext(for: clip), clip.extensionDirection.isEmpty, clip.audioDriverSelection == nil, clip.musicSource == nil,
      clip.generationSelection?.h3Joint == nil, clip.generationSelection?.h3MotionFidelity == nil,
      clip.generationSelection?.h3Reference == nil else {
      throw StudioError.invalid("The projected Qwen3.5-4B encoder requires independent text-to-video with generated audio. Choose the full encoder for references, controls, continuity or refinement.")
    }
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
