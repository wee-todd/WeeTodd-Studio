import Foundation
import H3ChatProtocol
import ImageIO

public struct H3ImageAgentTurn: Codable, Equatable, Sendable {
  public let role: String
  public let content: String
  public init(role: String, content: String) { self.role = role; self.content = content }
}

public struct H3ImageAgentPreview: Sendable {
  public let image: CGImage
  public enum Stage: Equatable, Sendable {
    case sampling(step: Int, total: Int)
    case upscaling
  }
  public let stage: Stage

  public init(image: CGImage, stage: Stage) { self.image = image; self.stage = stage }

  static func read(_ url: URL, stage: Stage, maxPixels: Int) -> Self? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
      let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
        kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: maxPixels,
        kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceShouldCacheImmediately: true
      ] as CFDictionary) else { return nil }
    return Self(image: image, stage: stage)
  }
}

public struct H3ImageAgentResult: Sendable {
  public let message: String
  public let prompt: String?
  public let imageURL: URL?
  public var historyContent: String {
    (try? H3DirectorPrompt.target(action: prompt == nil ? .reply : .render, message: message, prompt: prompt)) ?? message
  }
  public init(message: String, prompt: String?, imageURL: URL?) {
    self.message = message; self.prompt = prompt; self.imageURL = imageURL
  }
}

public struct H3ImageAgentModelPaths: Sendable {
  public let root: URL
  public init(root: URL) { self.root = root }
  public var donor: URL { root.appendingPathComponent("WeeTodd/assistant-qualification/Qwen3.5-4B-MLX-4bit") }
  private var keys: URL { root.appendingPathComponent("WeeTodd/PlatoKeys/H3") }
  var key: URL { keys.appendingPathComponent("minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors") }
  var sink: URL { keys.appendingPathComponent("h3_qwen32b_token0_sink.safetensors") }
  var tokenizer: URL { keys.appendingPathComponent("h3_qwen32b_tokenizer.json") }
  var denoiser: URL { root.appendingPathComponent("WeeTodd/H3/MiniMax-H3-Image/GGUF/Unsloth/MLX-BF16-decoded/calibration-v1/minimax_h3_image_pruned-UD-Q4_K_XL-decoded-4k-cal-v1.safetensors") }
  var vae: URL { root.appendingPathComponent("WeeTodd/H3/MiniMax-H3-Image/vae/Ostris/ostris_h3_image_vae_fp16.safetensors") }
  var donorFiles: [URL] { ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"].map { donor.appendingPathComponent($0) } }
  public var missingFiles: [String] {
    (donorFiles + [key, sink, tokenizer, denoiser, vae]).filter {
      !FileManager.default.isReadableFile(atPath: $0.path)
    }.map { $0.lastPathComponent }
  }
}

private actor H3ImageAgentAdmission {
  static let shared = H3ImageAgentAdmission()
  private var busy = false
  func acquire() throws {
    guard !busy else { throw StudioError.invalid("Another Image Studio turn is running.") }
    busy = true
  }
  func release() { busy = false }
}

public enum H3ImageAgent {
  static let keyDigest = "87b74623938878cdeb1f8dfbc47fa1daf6b803e101eb7627f81a9a3ec771670e"
  static let donorDigest = "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"

  public static func run(messages: [H3ImageAgentTurn], references: [URL], width: Int, height: Int,
    seed: UInt64, modelRoot: URL, outputDirectory: URL,
    onProgress: @escaping @Sendable (String) -> Void) async throws -> H3ImageAgentResult {
    try await run(messages: messages, references: references, width: width, height: height, seed: seed,
      modelRoot: modelRoot, outputDirectory: outputDirectory, mode: .native, onProgress: onProgress)
  }

  public static func run(messages: [H3ImageAgentTurn], references: [URL], width: Int, height: Int,
    seed: UInt64, modelRoot: URL, outputDirectory: URL, mode: H3ImageResolutionMode,
    onPreview: (@Sendable (H3ImageAgentPreview) -> Void)? = nil,
    onProgress: @escaping @Sendable (String) -> Void) async throws -> H3ImageAgentResult {
    try await H3ImageAgentAdmission.shared.acquire()
    do {
      let cancellation = NativeHeadlessCancellation()
      let value = try await withTaskCancellationHandler {
        try await Task.detached(priority: .userInitiated) {
          try runTurn(messages: messages, references: references, width: width, height: height, seed: seed,
            models: .init(root: modelRoot), output: outputDirectory, mode: mode,
            helpers: Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers"), cancellation: cancellation,
            preview: onPreview, progress: onProgress)
        }.value
      } onCancel: { cancellation.cancel() }
      await H3ImageAgentAdmission.shared.release()
      return value
    } catch {
      await H3ImageAgentAdmission.shared.release()
      throw error
    }
  }

  static func runTurn(messages: [H3ImageAgentTurn], references: [URL], width: Int, height: Int, seed: UInt64,
    models: H3ImageAgentModelPaths, output: URL, mode: H3ImageResolutionMode = .native, helpers: URL,
    cancellation: NativeHeadlessCancellation,
    preview: (@Sendable (H3ImageAgentPreview) -> Void)? = nil, progress: (String) -> Void) throws -> H3ImageAgentResult {
    let native = try mode.nativeDimensions(width: width, height: height)
    guard messages.last?.role == "user", !messages.isEmpty,
      messages.allSatisfy({ ["assistant", "user"].contains($0.role) && !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }),
      references.count <= 4, Set(references.map(\.standardizedFileURL)).count == references.count,
      references.allSatisfy(\.isFileURL), models.root.isFileURL, output.isFileURL,
      seed <= UInt32.max else {
      throw StudioError.invalid("Use a user message, up to four distinct photos and a supported still canvas.")
    }
    let fm = FileManager.default
    guard models.donorFiles.allSatisfy({ fm.isReadableFile(atPath: $0.path) }) else {
      throw StudioError.invalid("Choose the model library containing Qwen3.5-4B-MLX-4bit to start chatting.")
    }
    let scratch = fm.temporaryDirectory.appendingPathComponent("weetodd-image-" + UUID().uuidString)
    try fm.createDirectory(at: scratch, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer { try? fm.removeItem(at: scratch) }
    func save(_ value: Any, _ name: String, in directory: URL) throws -> URL {
      let file = directory.appendingPathComponent(name)
      try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]).write(to: file, options: .withoutOverwriting)
      return file
    }
    let id = UUID()
    func execute(_ product: String, _ args: [String], _ stage: String) throws -> [String: Any] {
      let folder = helpers.appendingPathComponent(product == "WeeToddH3Chat" ? "Chat" : "H3")
      let log = scratch.appendingPathComponent(stage + ".log")
      var lastStep: String?
      let result = try ExternalEngineProcess.run(executable: folder.appendingPathComponent(product), arguments: args,
        directory: folder, log: log, cancellation: cancellation) { line in
        guard ["render", "upscale"].contains(stage),
          let event = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { return }
        if stage == "render", let preview, event["event"] as? String == "preview",
          event["jobID"] as? String == id.uuidString, let step = event["step"] as? Int, (1...6).contains(step),
          event["total"] as? Int == 6 {
          let file = scratch.appendingPathComponent("draft-\(id.uuidString)-\(step).png")
          if let frame = H3ImageAgentPreview.read(file, stage: .sampling(step: step, total: 6), maxPixels: 256) { preview(frame) }
        } else if let message = event["message"] as? String,
          (stage == "upscale" || message.hasPrefix("Sampling H3 image") || ["image_decode", "preview_unavailable"].contains(event["stage"] as? String ?? "")),
          message != lastStep {
          lastStep = message; progress(message)
        }
      }
      let lines = String(decoding: result.output, as: UTF8.self).split(separator: "\n")
      guard result.exitCode == 0 else {
        if let diagnostic = lines.reversed().compactMap({ line -> String? in
          let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]
          return obj?["error"] as? String
        }).first { throw StudioError.invalid("\(stage.capitalized) failed. " + String(diagnostic.prefix(1200))) }
        let diagnostic = lines.last.map { String($0.prefix(900)) } ?? "Exit \(result.exitCode)"
        throw StudioError.invalid("\(stage.capitalized) failed. " + diagnostic)
      }
      guard let object = lines.reversed().compactMap({ try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }).first else {
        throw StudioError.invalid("The \(stage) worker did not return a result.")
      }
      return object
    }

    progress("Planning with Qwen3.5-4B")
    let history = messages.suffix(32).map { ["role": $0.role, "content": $0.content] }
    let chatRequest = try save(["messages": history, "referenceCount": references.count,
      "donorDirectory": models.donor.path], "chat.json", in: scratch)
    let decision = try execute("WeeToddH3Chat", ["--request", chatRequest.path], "chat")
    guard let action = decision["action"] as? String, ["reply", "render"].contains(action),
      let message = decision["message"] as? String, !message.isEmpty else {
      throw StudioError.invalid("The director returned an unrecognized action.")
    }
    if action == "reply" { return .init(message: message, prompt: nil, imageURL: nil) }
    guard let prompt = decision["prompt"] as? String, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      prompt.utf8.count <= 32_768 else { throw StudioError.invalid("The director returned an empty or oversized image prompt.") }
    let missing = models.missingFiles(mode: mode, width: width, height: height)
    guard missing.isEmpty else { throw StudioError.invalid("The image model library is missing " + missing.joined(separator: ", ")) }
    guard !fm.fileExists(atPath: output.path) else { throw StudioError.invalid("This take already exists. Use a new take directory.") }
    let relay = try mode.relayScale(width: width, height: height).map { scale in
      guard fm.isExecutableFile(atPath: helpers.appendingPathComponent("H3/WeeToddRelayVSR").path) else {
        throw StudioError.invalid("The bundled RelayVSR helper is missing.")
      }
      progress("Checking the learned RelayVSR \(scale.label) checkpoints")
      return try H3ImageRelayFinish(scale: scale, root: models.relayLibrary, checkCancellation: cancellation.check)
    }
    progress("Checking the calibrated H3 transformer")
    let calibrated = try H3ImageAgentCalibration.verify(models.denoiser, checkCancellation: cancellation.check)
    let take = try GeneratedStillTake(directory: output)
    // A successfully exported take is durable. An interrupted attempt may retain its recipe and worker output for diagnosis.
    let refs: [[String: Any]] = try references.map { file in
      try cancellation.check()
      return ["id": UUID().uuidString, "path": file.path, "sha256": try NativeHeadlessJob.fileHash(file),
        "kind": "image", "role": "reference", "strength": 1.0]
    }
    var components = ["task": "h3_image", "tokenizer": models.tokenizer.path, "transformer": models.denoiser.path,
      "image_vae": models.vae.path]
    var recipe: [String: Any] = ["format": "weetodd-headless-v2", "engine": "h3", "prompt": prompt,
      "components": components, "conditioning": ["version": 1, "task": "h3_image", "audio_policy": "generated", "inputs": refs] as [String: Any],
      "config": ["width": native.width, "height": native.height, "seed": seed, "steps": 7, "sampling_method": "lcm",
        "noise_clip_std": 0, "s_noise": 1.1, "s_noise_end": 0.9, "transformer_weight_cache_gb": 0] as [String: Any],
      "still_image": ["version": 1, "mode": "h3_image", "frame_selection": "middle", "request_id": id.uuidString] as [String: Any]]
    let selection = ["format": "weetodd-h3-plato-qwen35-4b-v1", "donor_directory": models.donor.path,
      "key_path": models.key.path, "key_sha256": keyDigest, "sink_path": models.sink.path, "target_tokenizer_path": models.tokenizer.path]
    let encoderInput = try save(["base": recipe, "selection": selection], "encoder-request.json", in: scratch)
    let conditioning = scratch.appendingPathComponent("conditioning.safetensors")
    progress("Encoding the H3 prompt and references")
    let enc = try execute("WeeToddH3Encode", ["--request", encoderInput.path, "--output", conditioning.path], "encode")
    guard enc["modelSHA256"] as? String == donorDigest, enc["keySHA256"] as? String == keyDigest,
      enc["textLoRAPairsApplied"] as? Int == 121, let visual = enc["references"] as? [[String: Any]], visual.count == refs.count,
      zip(visual, refs).allSatisfy({ $0["source"] as? String == $1["sha256"] as? String && $0["visualLoRAPairsApplied"] as? Int == 98 }) else {
      throw StudioError.invalid("The encoder did not verify the selected Qwen weights, learned key and reference photos.")
    }
    let conditioningDigest = try NativeHeadlessJob.fileHash(conditioning)
    components.merge(["plato_conditioning": conditioning.path, "plato_conditioning_sha256": conditioningDigest,
      "plato_model_sha256": Self.donorDigest, "plato_key_sha256": Self.keyDigest]) { _, new in new }
    recipe["components"] = components
    let recipeURL = try save(recipe, "recipe.json", in: scratch)
    let envelope = try save(["version": 1, "engine": "h3", "jobID": id.uuidString, "recipePath": recipeURL.path,
      "recipeSHA256": try NativeHeadlessJob.fileHash(recipeURL), "outputDirectory": take.worker.path] as [String: Any], "envelope.json", in: scratch)
    let args = ["--request", envelope.path, "--output", take.worker.path]
    progress("Preparing the streaming H3 renderer")
    guard let pre = try execute("WeeToddH3MLXWorker", ["preflight"] + args, "preflight")["result"] as? [String: Any],
      pre["eligibility"] as? String == "allowed", let fingerprint = pre["fingerprint"] as? String else {
      throw StudioError.invalid("H3 could not preflight this image request.")
    }
    try calibrated.checkUnchanged(at: models.denoiser)
    _ = try execute("WeeToddH3MLXWorker", ["render"] + args + (preview == nil ? [] : ["--live-preview"]), "render")
    try calibrated.checkUnchanged(at: models.denoiser)
    try cancellation.check()
    let receiptData = try Data(contentsOf: take.worker.appendingPathComponent("receipt.json"))
    guard let receipt = try JSONSerialization.jsonObject(with: receiptData) as? [String: Any],
      receipt["eligibility"] as? String == "allowed", receipt["evaluations"] as? Int == 6,
      let normalized = receipt["normalizedRequest"] as? [String: Any], let config = normalized["configuration"] as? [String: Any],
      config["referenceCount"] as? Int == refs.count, config["conditioningSHA256"] as? String == conditioningDigest,
      normalized["modelID"] as? String == models.denoiser.path else {
      throw StudioError.invalid("The completed image does not match its H3 model and conditioning.")
    }
    let png = try NativeH3ImageResult.image(result: receipt, output: take.worker, fingerprint: fingerprint, requestID: id,
      seed: UInt32(seed), width: native.width, height: native.height)
    // Store the original prompt and reproducible selection without stale scratch paths.
    var generation: [String: Any] = ["prompt": prompt, "selection": selection, "references": refs, "seed": seed, "width": width, "height": height,
      "encoder": enc, "denoiser": models.denoiser.path, "calibrationVersion": 1,
      "qualifiedDenoiserSHA256": H3ImageAgentCalibration.modelSHA256, "vae": models.vae.path,
      "resolutionMode": mode.rawValue, "nativeWidth": native.width, "nativeHeight": native.height]
    var master = png
    var finish: [String: Any]?
    if let relay {
      // The native image and worker receipt stay addressable even if the learned finish is interrupted.
      generation["nativeImage"] = "worker/image.png"
      generation["nativeReceipt"] = "worker/receipt.json"
      if let preview, let image = H3ImageAgentPreview.read(png, stage: .upscaling, maxPixels: 1024) { preview(image) }
      let inputDigest = try NativeHeadlessJob.fileHash(png)
      generation["nativeImageSHA256"] = inputDigest
      master = take.worker.appendingPathComponent("relay.png")
      progress("Upscaling the H3 image with RelayVSR \(relay.scale.label)")
      finish = try relay.render(native: png, output: master, width: width, height: height, seed: seed) {
        try execute("WeeToddRelayVSR", $0, "upscale")
      }
      finish?["inputSHA256"] = inputDigest
      finish?["inputPath"] = png.path
      generation["upscale"] = finish
    }
    _ = try save(generation, "generation.json", in: output)
    try cancellation.check()
    progress("Saving your image")
    let file = try take.publish(master, width: width, height: height, result: receiptData, finish: finish)
    return .init(message: message, prompt: prompt, imageURL: file)
  }
}
