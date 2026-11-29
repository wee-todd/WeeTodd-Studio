import AVFoundation
import InferenceContracts
import Foundation

public enum H3BridgeFinishMode: String, Codable, CaseIterable {
  case draft, refinement, msr
  public var label: String {
    switch self {
    case .draft: return "Bridge draft"
    case .refinement: return "Three-step refinement"
    case .msr: return "MSR refinement"
    }
  }
}

public struct H3BridgeFinishEnhancements: Codable, Equatable {
  public var cqStrength: Double?
  public var refineDetails: Bool
  public var relayDelivery: NativeRelayVSRScale?

  public init(cqStrength: Double? = nil, refineDetails: Bool = false, relayDelivery: NativeRelayVSRScale? = nil) {
    self.cqStrength = cqStrength
    self.refineDetails = refineDetails
    self.relayDelivery = relayDelivery
  }

  public func label(for mode: H3BridgeFinishMode) -> String {
    var stages = [mode.label]
    if let cqStrength { stages.append("CQ Enhancer V2 (\(cqStrength.formatted()))") }
    if refineDetails { stages.append("Refine Details") }
    if let relayDelivery { stages.append("RelayVSR " + relayDelivery.label) }
    return stages.joined(separator: " + ")
  }

  public func offersRelayDelivery(for mode: H3BridgeFinishMode, canvas: (width: Int, height: Int)) -> Bool {
    mode == .refinement && cqStrength != nil && !refineDetails && min(canvas.width, canvas.height) == 768
  }

  func validate(for mode: H3BridgeFinishMode) throws {
    if let cqStrength {
      guard mode != .draft, cqStrength.isFinite, cqStrength > 0, cqStrength <= 3 else {
        throw StudioError.invalid("CQ Enhancer V2 requires three-step or MSR refinement and a strength above 0 and at most 3.")
      }
    }
  }
}

public enum H3BridgeComponent: String, Codable, CaseIterable {
  case bridge, upscaler, h3VAE, videoVAE, transformer, gemma, audioVAE, distillLoRA, msrAdapter
  case cqAdapter, detailAdapter, distilledTransformer

  public var label: String {
    switch self {
    case .bridge: return "H3 → LTX bridge folder"
    case .upscaler: return "H3 learned upscaler"
    case .h3VAE: return "H3 video VAE"
    case .videoVAE: return "LTX Conv video VAE"
    case .transformer: return "LTX 2.5 development Q8 pages"
    case .gemma: return "LTX Gemma Q8 pages"
    case .audioVAE: return "LTX audio VAE"
    case .distillLoRA: return "Rank-450 distillation LoRA"
    case .msrAdapter: return "Licon MSR V2 adapter"
    case .cqAdapter: return "CQ Enhancer V2 adapter"
    case .detailAdapter: return "Lightricks Refine Details adapter"
    case .distilledTransformer: return "LTX 2.5 distilled Q8 pages"
    }
  }
  public var directory: Bool { [.bridge, .transformer, .distilledTransformer, .gemma].contains(self) }

  public static func required(for mode: H3BridgeFinishMode, upscale: Bool, enhancements: H3BridgeFinishEnhancements = .init()) -> [Self] {
    var fields: [Self] = [.bridge, .videoVAE]
    if upscale { fields += [.upscaler, .h3VAE] }
    if mode != .draft { fields += [.transformer, .gemma, .audioVAE, .distillLoRA] }
    if mode == .msr { fields.append(.msrAdapter) }
    if enhancements.cqStrength != nil { fields.append(.cqAdapter) }
    if enhancements.refineDetails {
      if mode == .draft { fields.append(.gemma) }
      fields += [.distilledTransformer, .detailAdapter]
    }
    return fields
  }
}

public struct H3BridgeModels: Codable, Equatable {
  public var paths: [String: String] = [:]
  public init() {}
  public subscript(_ field: H3BridgeComponent) -> String {
    get { paths[field.rawValue] ?? "" }
    set { paths[field.rawValue] = newValue }
  }

  /// Reuse Studio profile components and the family layout in the selected model library.
  public static func discover(take: RenderVersion, profiles: URL, library: String, learnedUpscaler: String?) -> Self {
    var models = Self()
    let fm = FileManager.default
    func json(_ file: URL) -> [String: Any] {
      guard let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 2_097_152,
        let data = try? Data(contentsOf: file) else { return [:] }
      return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
    }
    func use(_ field: H3BridgeComponent, _ path: String?) {
      if models[field].isEmpty, let path, path.hasPrefix("/"), fm.isReadableFile(atPath: path) { models[field] = path }
    }
    use(.upscaler, learnedUpscaler)
    let recipe = json(take.h3BridgeSourceFile("studio-recipe.json"))
    use(.h3VAE, (recipe["components"] as? [String: Any])?["video_vae"] as? String)
    var roots: [URL] = []
    if !library.isEmpty { roots.append(URL(fileURLWithPath: library).standardizedFileURL) }
    if let learnedUpscaler, !learnedUpscaler.isEmpty {
      roots.append(URL(fileURLWithPath: learnedUpscaler).deletingLastPathComponent().deletingLastPathComponent())
    }
    roots += (fm.mountedVolumeURLs(includingResourceValuesForKeys: nil) ?? []).map { $0.appendingPathComponent("ai-models") }
    for root in roots {
      let family = root.lastPathComponent == "WeeTodd" ? root : root.appendingPathComponent("WeeTodd")
      use(.bridge, family.appendingPathComponent("H3-to-LTX-2.5").path)
      use(.upscaler, family.appendingPathComponent("H3-Upscalers/minimax_h3_latent_upscaler_3d_bf16.safetensors").path)
      let adapters = family.appendingPathComponent("LoRAs/LTX-2.5")
      use(.cqAdapter, adapters.appendingPathComponent("CQdesign/ltx2.5-CQ-enhancer-lora-V2.safetensors").path)
      use(.detailAdapter, adapters.appendingPathComponent("Refine-Details/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors").path)
      use(.msrAdapter, family.appendingPathComponent("LoRAs/LTX-2.5/LTX-2.5-Licon-MSR-V2.safetensors").path)
      use(.msrAdapter, family.deletingLastPathComponent().appendingPathComponent("ImgGen/LTX-IC-LoRA/LTX-2.5-Licon-MSR-V2.safetensors").path)
    }
    var distilledComponents: [String: Any]?
    let files = (try? fm.contentsOfDirectory(at: profiles, includingPropertiesForKeys: nil)) ?? []
    for file in files.filter({ $0.pathExtension == "json" }).sorted(by: { $0.path < $1.path }) {
      let profile = json(file)
      guard profile["engine"] as? String == "ltx25", let components = profile["components"] as? [String: Any] else { continue }
      if let msr = components["msr_lora_path"] as? String, msr.lowercased().contains("msr-v2") { use(.msrAdapter, msr) }
      if let vae = components["video_vae_path"] as? String, vae.lowercased().contains("conv") { use(.videoVAE, vae) }
      guard let transformer = components["transformer_path"] as? String else { continue }
      let root = URL(fileURLWithPath: transformer)
      switch root.lastPathComponent {
      case "ltx-2.5-22b-distilled-transformer-q8-paged":
        use(.distilledTransformer, transformer)
        if models[.distilledTransformer] == transformer, distilledComponents == nil { distilledComponents = components }
        continue
      case "ltx-2.5-22b-dev-transformer-q8-paged":
        use(.transformer, transformer)
        use(.distillLoRA, components["distilled_lora_path"] as? String)
      default: continue
      }
      use(.gemma, components["text_encoder_path"] as? String)
      use(.audioVAE, components["audio_vae_path"] as? String)
    }
    use(.gemma, distilledComponents?["text_encoder_path"] as? String)
    use(.audioVAE, distilledComponents?["audio_vae_path"] as? String)
    return models
  }
}

extension RenderVersion {
  public var bridgeFinishLabel: String? {
    bridgeFinishMode.map { (bridgeFinishEnhancements ?? .init()).label(for: $0) }
  }

  /// Collected takes store these two sidecars beside the collected latent manifest.
  public func h3BridgeSourceFile(_ name: String) -> URL {
    let render = URL(fileURLWithPath: path).deletingLastPathComponent().appendingPathComponent(name)
    if let manifest = jointLatentArtifact?.manifest {
      let collected = URL(fileURLWithPath: manifest).deletingLastPathComponent().appendingPathComponent(name)
      if FileManager.default.isReadableFile(atPath: collected.path) { return collected }
    }
    return render
  }
}

public enum H3BridgeScale: Double, CaseIterable {
  case source = 1, oneAndHalf = 1.5, double = 2
  public func canvas(_ artifact: H3JointLatentArtifact) -> (width: Int, height: Int)? {
    guard (32...4096).contains(artifact.width), (32...4096).contains(artifact.height), (60...362).contains(artifact.generatedFrames) else { return nil }
    if self == .source { return (artifact.width, artifact.height) }
    func aligned(_ dimension: Int) -> Int { Int((Double(dimension) * rawValue / 32).rounded()) * 32 }
    let w = aligned(artifact.width), h = aligned(artifact.height)
    let rows = ((artifact.generatedFrames - 5) / 17 * 5 + 2) * (w / 32) * (h / 32)
      + 2 * Int((Double(artifact.generatedFrames) / 24 * 40).rounded(.toNearestOrEven)) + 1
    guard w > artifact.width, h > artifact.height, w <= 2 * artifact.width, h <= 2 * artifact.height,
      max(w, h) <= 1920, min(w, h) <= 1088, rows <= 64_000 else { return nil }
    return (w, h)
  }
}

public struct H3BridgeFinishPlan {
  public let mode: H3BridgeFinishMode
  public let scale: H3BridgeScale
  public let source: RenderVersion
  public let models: H3BridgeModels
  public let referenceImage: String? // nil selects frame zero of the saved take
  public let upscaleReference: Bool
  public let strength: Double
  public let enhancements: H3BridgeFinishEnhancements
  public var label: String { enhancements.label(for: mode) }
  public init(mode: H3BridgeFinishMode, scale: H3BridgeScale, source: RenderVersion, models: H3BridgeModels,
    referenceImage: String? = nil, strength: Double = 1, upscaleReference: Bool = false,
    enhancements: H3BridgeFinishEnhancements = .init()) {
    self.mode = mode; self.scale = scale; self.source = source; self.models = models
    self.referenceImage = referenceImage; self.strength = strength; self.upscaleReference = upscaleReference
    self.enhancements = enhancements
  }

  public var deliveryCanvas: (width: Int, height: Int)? {
    guard let artifact = source.jointLatentArtifact, let canvas = scale.canvas(artifact) else { return nil }
    let factor = enhancements.relayDelivery?.rawValue ?? 1
    return (canvas.width * factor, canvas.height * factor)
  }

  public func version(movie: URL, duration: Double) -> RenderVersion {
    var version = RenderVersion(path: movie.path, seed: source.seed, prompt: source.prompt,
      recipePath: movie.deletingLastPathComponent().appendingPathComponent("receipt.json").path,
      usableSourceIn: source.usableSourceIn, usableDuration: source.usableDuration ?? duration)
    version.bridgeSourceVersionID = source.id
    version.bridgeFinishMode = mode
    version.bridgeFinishEnhancements = enhancements
    return version
  }

  func finishRequest(reference: URL?, ffmpeg: URL) throws -> [String: Any] {
    try enhancements.validate(for: mode)
    var request: [String: Any] = ["mode": mode == .draft ? "decode" : "refine",
      "output": "finish", "latent": "converted.safetensors", "sourcePCM": "source.wav",
      "videoVAE": models[.videoVAE], "ffmpeg": ffmpeg.path]
    if mode != .draft {
      request["sourceRecipe"] = "studio-recipe.json"
      for field in [H3BridgeComponent.transformer, .gemma, .distillLoRA, .audioVAE] { request[field.rawValue] = models[field] }
      request["connector"] = URL(fileURLWithPath: models[.transformer]).appendingPathComponent("pages/fixed.safetensors").path
    }
    if mode == .msr {
      guard let reference, strength > 0 && strength <= 3 else { throw StudioError.invalid("Select an MSR V2 image and an adapter strength above 0 and at most 3.") }
      request["msr"] = ["image": reference.path, "adapter": models[.msrAdapter], "strength": strength] as [String: Any]
    }
    if let strength = enhancements.cqStrength {
      request["cq"] = ["adapter": models[.cqAdapter], "strength": strength] as [String: Any]
    }
    return request
  }

  func detailRequest(ffmpeg: URL) -> [String: Any] {
    let distilled = URL(fileURLWithPath: models[.distilledTransformer])
    return ["mode": "refine-details", "output": "refine-details",
      "latent": mode == .draft ? "converted.safetensors" : "finish/refined.safetensors",
      "sourcePCM": "source.wav", "sourceRecipe": "studio-recipe.json", "ffmpeg": ffmpeg.path,
      "videoVAE": models[.videoVAE], "gemma": models[.gemma],
      "transformer": distilled.path, "connector": distilled.appendingPathComponent("pages/fixed.safetensors").path,
      "detailAdapter": models[.detailAdapter]]
  }

  public func run(directory: URL, worker: URL, finisher: URL, ffmpeg: URL,
    relayWorker: URL? = nil, relayModels: URL? = nil, cancellation: NativeHeadlessCancellation, progress: (String) -> Void) throws -> URL {
    let fm = FileManager.default
    guard let artifact = source.jointLatentArtifact, let canvas = scale.canvas(artifact) else {
      throw StudioError.invalid("Select a saved native H3 take with full audio/video latents and an available canvas.")
    }
    for executable in [worker, finisher, ffmpeg] where !fm.isExecutableFile(atPath: executable.path) {
      throw StudioError.invalid("Missing executable \(executable.lastPathComponent). Check the Studio installation and FFmpeg settings.")
    }
    try enhancements.validate(for: mode)
    let delivery = try enhancements.relayDelivery.map { deliveryScale in
      guard enhancements.offersRelayDelivery(for: mode, canvas: canvas), enhancements.cqStrength == 0.5 else {
        throw StudioError.invalid("RelayVSR delivery requires a 768p CQ-only three-step finish at strength 0.5.")
      }
      return try H3BridgeRelayDelivery(scale: deliveryScale, worker: relayWorker, models: relayModels)
    }
    for field in H3BridgeComponent.required(for: mode, upscale: scale != .source, enhancements: enhancements) {
      let path = models[field]; var isDirectory: ObjCBool = false
      guard path.hasPrefix("/"), fm.fileExists(atPath: path, isDirectory: &isDirectory), isDirectory.boolValue == field.directory, fm.isReadableFile(atPath: path) else {
        throw StudioError.invalid("Link \(field.label) under Model files.")
      }
    }
    if enhancements.refineDetails {
      let root = URL(fileURLWithPath: models[.distilledTransformer])
      let manifest = root.appendingPathComponent("paged_manifest.json")
      struct Pages: Decodable { let source: String, format: String }
      guard let bytes = try? manifest.resourceValues(forKeys: [.fileSizeKey]).fileSize, bytes <= 1 << 20,
        let data = try? Data(contentsOf: manifest), let pages = try? JSONDecoder().decode(Pages.self, from: data),
        pages.format == "weetodd-ltx25-transformer-paged-q8-v1",
        pages.source == "ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        fm.isReadableFile(atPath: root.appendingPathComponent("pages/fixed.safetensors").path) else {
        throw StudioError.invalid("Link the unmerged LTX 2.5 distilled Q8 pages and their fixed connector for Refine Details.")
      }
    }
    var relayDirectory: URL?
    if upscaleReference {
      guard mode == .msr, let relayWorker, fm.isExecutableFile(atPath: relayWorker.path), let relayModels else {
        throw StudioError.invalid("Choose the RelayVSR 2× model folder and verify the bundled worker.")
      }
      relayDirectory = try NativeRelayVSRScale.x2.resolveDirectory(relayModels)
    }
    try artifact.verify(); try cancellation.check()
    try fm.createDirectory(at: directory.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.createDirectory(at: directory, withIntermediateDirectories: false)
    @discardableResult func run(_ binary: URL, _ args: [String], _ stage: String, _ label: String) throws -> Data {
      progress(label)
      let result = try ExternalEngineProcess.run(executable: binary, arguments: args, directory: directory,
        log: directory.appendingPathComponent(stage + ".log"), cancellation: cancellation, maximumOutput: 65536, captureOutput: false)
      guard result.exitCode == 0 else {
        let detail = String(decoding: result.output.suffix(2000), as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        throw StudioError.invalid("\(label) failed. \(detail)\nLog: \(directory.appendingPathComponent(stage + ".log").path)")
      }
      return result.output
    }
    try delivery?.preflight(canvas: canvas, directory: directory, ffmpeg: ffmpeg, run: run)
    // Keep small conditioning inputs with this job. Every worker reads the same immutable snapshot.
    let pcm = source.h3BridgeSourceFile("audio.wav")
    guard fm.isReadableFile(atPath: pcm.path) else { throw StudioError.invalid("The original H3 audio.wav is missing from this saved take.") }
    try fm.copyItem(at: pcm, to: directory.appendingPathComponent("source.wav"))
    if mode != .draft || enhancements.refineDetails { try fm.copyItem(at: source.h3BridgeSourceFile("studio-recipe.json"), to: directory.appendingPathComponent("studio-recipe.json")) }
    var reference: URL?
    if mode == .msr {
      if let referenceImage {
        let original = URL(fileURLWithPath: referenceImage)
        let copy = directory.appendingPathComponent("reference").appendingPathExtension(original.pathExtension)
        try fm.copyItem(at: original, to: copy); reference = copy
      } else {
        let frame = directory.appendingPathComponent("source-frame-zero.png")
        try run(ffmpeg, ["-nostdin", "-v", "error", "-n", "-i", source.path, "-map", "0:v:0", "-frames:v", "1", frame.path],
          "reference", "Extracting the first H3 frame")
        reference = frame
      }
    }
    if let relayDirectory, let relayWorker, let input = reference {
      let prepared = directory.appendingPathComponent("reference-relay-2x.png")
      try run(relayWorker, ["--studio", "image", input.path, prepared.path, "--models", relayDirectory.path],
        "relay-reference", "Upscaling the MSR reference with RelayVSR")
      reference = prepared
    }
    let request = try finishRequest(reference: reference, ffmpeg: ffmpeg)
    var input = artifact.manifest
    let size = ["--width", String(canvas.width), "--height", String(canvas.height)]
    if scale != .source {
      let prepared = directory.appendingPathComponent("prepared")
      try run(worker, ["prepare-ltx-source", "--input", input, "--upscaler", models[.upscaler], "--video-vae", models[.h3VAE]]
        + size + ["--output", prepared.path], "prepare", "Upscaling the H3 latent")
      input = prepared.appendingPathComponent("upscaled.safetensors").path
    }
    try run(worker, ["convert-ltx-latent", "--input", input, "--model", models[.bridge], "--frames", String(artifact.generatedFrames)]
      + size + ["--output", directory.appendingPathComponent("converted.safetensors").path], "convert", "Converting the H3 latent")
    func finish(_ request: [String: Any], stage: String, label: String) throws -> URL {
      let job = directory.appendingPathComponent(stage + ".json")
      try JSONSerialization.data(withJSONObject: request, options: [.prettyPrinted, .sortedKeys]).write(to: job, options: .withoutOverwriting)
      try run(finisher, [job.path], stage, label)
      let output = directory.appendingPathComponent(stage), receipt = output.appendingPathComponent("receipt.json")
      guard let data = try? Data(contentsOf: receipt),
        let recorded = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
        let recordedRequest = recorded["request"] as? NSDictionary, recordedRequest.isEqual(to: request),
        recorded["mode"] as? String == request["mode"] as? String else {
        throw StudioError.invalid("The \(label) receipt does not match the saved request. Inspect \(receipt.path).")
      }
      return output
    }
    let refinementLabel = H3BridgeFinishEnhancements(cqStrength: enhancements.cqStrength).label(for: mode)
    var output = try finish(request, stage: "finish", label: refinementLabel)
    if enhancements.refineDetails {
      try cancellation.check()
      output = try finish(detailRequest(ffmpeg: ffmpeg), stage: "refine-details", label: "Refine Details")
    }
    try verifyPresentationAudio(source: directory.appendingPathComponent("source.wav"),
      rendered: output.appendingPathComponent("presentation.wav"), frames: artifact.generatedFrames)
    let movie = output.appendingPathComponent("render.mp4")
    guard fm.isReadableFile(atPath: movie.path) else { throw StudioError.invalid("Missing finished movie at \(movie.path).") }
    if let delivery {
      try cancellation.check()
      return try delivery.upscale(finish: output, directory: directory, ffmpeg: ffmpeg,
        canvas: canvas, frames: artifact.generatedFrames, run: run)
    }
    return movie
  }

  /// The lossless presentation sidecar must be precisely the audible interval of the source H3 WAV.
  func verifyPresentationAudio(source: URL, rendered: URL, frames: Int) throws {
    let original = try AVAudioFile(forReading: source), finished = try AVAudioFile(forReading: rendered)
    let nominal = Int64((Double(frames) / 24 * 32_000).rounded(.toNearestOrEven))
    let count = min(nominal, original.length)
    func stereoFloat(_ file: AVAudioFile) -> Bool {
      return file.fileFormat.sampleRate == 32_000 && file.fileFormat.channelCount == 2 &&
        file.processingFormat.commonFormat == .pcmFormatFloat32 && !file.processingFormat.isInterleaved
    }
    guard abs(nominal - original.length) <= 960, count > 0, finished.length == count,
      stereoFloat(original), stereoFloat(finished),
      let left = AVAudioPCMBuffer(pcmFormat: original.processingFormat, frameCapacity: 4096),
      let right = AVAudioPCMBuffer(pcmFormat: finished.processingFormat, frameCapacity: 4096) else {
      throw StudioError.invalid("The presentation soundtrack differs from the source H3 stereo PCM timeline.")
    }
    var remaining = count
    while remaining > 0 {
      try Task.checkCancellation()
      let frames = AVAudioFrameCount(min(4096, remaining))
      try original.read(into: left, frameCount: frames)
      try finished.read(into: right, frameCount: frames)
      guard left.frameLength == frames, right.frameLength == frames, let a = left.floatChannelData, let b = right.floatChannelData,
        (0..<2).allSatisfy({ memcmp(a[$0], b[$0], Int(frames) * MemoryLayout<Float>.size) == 0 }) else {
        throw StudioError.invalid("The presentation WAV has changed H3 dialogue samples.")
      }
      remaining -= Int64(frames)
    }
  }
}
