import Foundation
import H3ChatProtocol
import ImageIO
import InferenceContracts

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
  var selection: [String: String] {
    H3PlatoKeySelection(donorDirectory: donor, keyURL: key, sinkURL: sink, variant: .textVisionLoRA, targetTokenizerURL: tokenizer).recipe
  }
  var sink: URL { keys.appendingPathComponent("h3_qwen32b_token0_sink.safetensors") }
  var tokenizer: URL { keys.appendingPathComponent("h3_qwen32b_tokenizer.json") }
  var denoiser: URL { root.appendingPathComponent("WeeTodd/H3/MiniMax-H3-Image/GGUF/Unsloth/MLX-BF16-decoded/calibration-v1/minimax_h3_image_pruned-UD-Q4_K_XL-decoded-4k-cal-v1.safetensors") }
  var vae: URL { root.appendingPathComponent("WeeTodd/H3/MiniMax-H3-Image/vae/Ostris/ostris_h3_image_vae_fp16.safetensors") }
  static let directorOnlyFiles = ["tokenizer_config.json", "chat_template.jinja"]
  var hasVisionProcessor: Bool {
    ["preprocessor_config.json", "processor_config.json"].contains {
      FileManager.default.isReadableFile(atPath: donor.appendingPathComponent($0).path)
    }
  }
  var donorFiles: [URL] {
    (["model.safetensors", "config.json", "tokenizer.json"] + Self.directorOnlyFiles).map { donor.appendingPathComponent($0) }
  }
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
  static let keyDigest = H3PlatoKeySelection.Variant.textVisionLoRA.keySHA256
  static let donorDigest = H3PlatoKeySelection.Donor.qwen4B.weightsSHA256

  public static func referenceCacheDirectory(for projectFolder: URL) -> URL {
    projectFolder.appendingPathComponent("ReferenceEmbeddings", isDirectory: true)
  }

  /// Verifies source contents and the derived artifact. Call away from the main actor for large uploads.
  public static func isReferencePrepared(_ reference: URL, cacheDirectory: URL) -> Bool {
    guard let digest = try? H3PlatoReferenceArtifact.sourceDigest(reference),
      let file = try? H3PlatoReferenceArtifact.url(in: cacheDirectory, source: digest) else { return false }
    return (try? H3PlatoReferenceArtifact.read(file, source: digest)) != nil
  }

  private static func withWorker<T: Sendable>(priority: TaskPriority,
    _ work: @escaping @Sendable (NativeHeadlessCancellation) throws -> T) async throws -> T {
    let cancellation = NativeHeadlessCancellation()
    let task = Task.detached(priority: priority) { try work(cancellation) }
    return try await withTaskCancellationHandler { try await task.value } onCancel: {
      task.cancel()
      cancellation.cancel()
    }
  }

  public static func prepareReference(_ reference: URL, modelRoot: URL, cacheDirectory: URL) async throws {
    guard modelRoot.isFileURL else { throw StudioError.invalid("Choose a local model library.") }
    try await withWorker(priority: .utility) { cancellation in
      let models = H3ImageAgentModelPaths(root: modelRoot)
      let digest = try H3PlatoReferenceArtifact.sourceDigest(reference)
      let cached = try H3PlatoReferenceArtifact.url(in: cacheDirectory, source: digest)
      try cancellation.check()
      if (try? H3PlatoReferenceArtifact.read(cached, source: digest)) != nil { return }
      let directory = FileManager.default.temporaryDirectory.appendingPathComponent("weetodd-reference-" + UUID().uuidString)
      try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
      defer { try? FileManager.default.removeItem(at: directory) }
      let request = directory.appendingPathComponent("request.json")
      let fields: [String: Any] = ["selection": models.selection, "sourceSHA256": digest, "referencePath": reference.path]
      try JSONSerialization.data(withJSONObject: fields).write(to: request)
      let helpers = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/H3")
      let result = try ExternalEngineProcess.run(executable: helpers.appendingPathComponent("WeeToddH3Encode"),
        arguments: ["--prepare-reference", request.path, "--reference-cache", cacheDirectory.path], directory: helpers,
        log: directory.appendingPathComponent("prepare.log"), cancellation: cancellation)
      let receipt = try response(result, stage: "reference preparation")
      guard receipt["source"] as? String == digest,
        receipt["visualLoRAPairsApplied"] as? Int == H3PlatoReferenceArtifact.visualLoRAPairs,
        try H3PlatoReferenceArtifact.read(cached, source: digest).rows == receipt["mergedRows"] as? Int else {
        throw StudioError.invalid("The reference worker did not verify the prepared photo.")
      }
      try cancellation.check()
    }
  }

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
    try await run(messages: messages, references: references, width: width, height: height, seed: seed,
      modelRoot: modelRoot, outputDirectory: outputDirectory, mode: mode, referenceCacheDirectory: nil,
      onPreview: onPreview, onProgress: onProgress)
  }

  public static func run(messages: [H3ImageAgentTurn], references: [URL], width: Int, height: Int,
    seed: UInt64, modelRoot: URL, outputDirectory: URL, mode: H3ImageResolutionMode,
    referenceCacheDirectory: URL? = nil, renderPrompt: String? = nil, masterFormat: GeneratedStillFormat = .preferred,
    onPreview: (@Sendable (H3ImageAgentPreview) -> Void)? = nil,
    onProgress: @escaping @Sendable (String) -> Void) async throws -> H3ImageAgentResult {
    try await H3ImageAgentAdmission.shared.acquire()
    do {
      let value = try await withWorker(priority: .userInitiated) { cancellation in
        try runTurn(messages: messages, references: references, width: width, height: height, seed: seed,
          models: .init(root: modelRoot), output: outputDirectory, mode: mode, referenceCacheDirectory: referenceCacheDirectory,
          renderPrompt: renderPrompt, masterFormat: masterFormat,
          helpers: Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers"), cancellation: cancellation,
          preview: onPreview, progress: onProgress)
      }
      await H3ImageAgentAdmission.shared.release()
      return value
    } catch {
      await H3ImageAgentAdmission.shared.release()
      throw error
    }
  }

  static func runTurn(messages: [H3ImageAgentTurn], references: [URL], width: Int, height: Int, seed: UInt64,
    models: H3ImageAgentModelPaths, output: URL, mode: H3ImageResolutionMode = .native,
    referenceCacheDirectory: URL? = nil, renderPrompt: String? = nil, masterFormat: GeneratedStillFormat = .preferred, helpers: URL,
    cancellation: NativeHeadlessCancellation,
    preview: (@Sendable (H3ImageAgentPreview) -> Void)? = nil, progress: (String) -> Void) throws -> H3ImageAgentResult {
    let native = try mode.nativeDimensions(width: width, height: height)
    guard renderPrompt != nil || (messages.last?.role == "user" &&
      messages.allSatisfy({ ["assistant", "user"].contains($0.role) && !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })),
      referenceCacheDirectory?.isFileURL != false,
      references.count <= 4, Set(references.map(\.standardizedFileURL)).count == references.count,
      references.allSatisfy(\.isFileURL), models.root.isFileURL, output.isFileURL,
      seed <= UInt32.max else {
      throw StudioError.invalid("Use a user message, up to four distinct photos and a supported still canvas.")
    }
    let fm = FileManager.default
    guard renderPrompt != nil || models.donorFiles.allSatisfy({ fm.isReadableFile(atPath: $0.path) }) else {
      throw StudioError.invalid("Choose the model library containing Qwen3.5-4B-MLX-4bit to start chatting.")
    }
    if renderPrompt == nil, !references.isEmpty, !models.hasVisionProcessor {
      throw StudioError.invalid("Visual chat needs the Qwen image processor. Run the support-model installer to add preprocessor_config.json to the 4B donor folder.")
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
        if stage == "encode", line.hasPrefix("Reused prepared reference ") { progress(line) }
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
      return try response(result, stage: stage)
    }

    let message: String
    let prompt: String
    if let renderPrompt {
      message = "Regenerated this take."
      prompt = renderPrompt
    } else {
      progress(references.isEmpty ? "Planning with Qwen3.5-4B" : "Inspecting pictures with Qwen3.5-4B")
      let history = messages.suffix(32).map { ["role": $0.role, "content": $0.content] }
      let chatRequest = try save(["messages": history, "referenceCount": references.count, "referencePaths": references.map(\.path),
        "donorDirectory": models.donor.path], "chat.json", in: scratch)
      let decision = try execute("WeeToddH3Chat", ["--request", chatRequest.path], "chat")
      guard let action = decision["action"] as? String, ["reply", "render"].contains(action),
        let reply = decision["message"] as? String, !reply.isEmpty else {
        throw StudioError.invalid("The director returned an unrecognized action.")
      }
      if action == "reply" { return .init(message: reply, prompt: nil, imageURL: nil) }
      message = reply
      prompt = decision["prompt"] as? String ?? ""
    }
    guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, prompt.utf8.count <= 32_768 else {
      throw StudioError.invalid("The image prompt is empty or exceeds 32 KiB.")
    }
    let missing = models.missingFiles(mode: mode, width: width, height: height).filter {
      renderPrompt == nil || !H3ImageAgentModelPaths.directorOnlyFiles.contains($0)
    }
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
    let take = try GeneratedStillTake(directory: output, format: masterFormat)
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
    let selection = models.selection
    let encoderInput = try save(["base": recipe, "selection": selection], "encoder-request.json", in: scratch)
    let conditioning = scratch.appendingPathComponent("conditioning.safetensors")
    progress("Encoding the H3 prompt and references")
    let cacheArguments = referenceCacheDirectory.map { ["--reference-cache", $0.path] } ?? []
    let enc = try execute("WeeToddH3Encode", ["--request", encoderInput.path, "--output", conditioning.path] + cacheArguments, "encode")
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

  private static func response(_ result: ExternalEngineProcess.Result, stage: String) throws -> [String: Any] {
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
}
