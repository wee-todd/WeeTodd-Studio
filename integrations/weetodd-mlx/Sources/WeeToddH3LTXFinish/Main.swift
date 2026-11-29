import Foundation
import InferenceContracts
import LTX25MLX
import MLX

@main struct BridgeBenchmark {
  static func ffmpeg(_ executable: URL, _ args: [String]) throws {
    let process = Process()
    process.executableURL = executable
    process.arguments = ["-nostdin", "-v", "error", "-n"] + args
    try process.run(); process.waitUntilExit()
    guard process.terminationStatus == 0 else { throw BenchmarkError.invalid("FFmpeg exited with status \(process.terminationStatus).") }
  }

  static func requirePublishingEncoders(_ listing: String) throws {
    let available = Set(listing.split(separator:"\n").compactMap { line -> String? in
      let fields = line.split(whereSeparator: { $0.isWhitespace })
      guard fields.count >= 2, let type = fields[0].first, type == "V" || type == "A" else { return nil }
      return String(fields[1])
    })
    let missing = Set(["ffv1","libx264","aac","pcm_f32le"]).subtracting(available)
    guard missing.isEmpty else {
      throw BenchmarkError.invalid("FFmpeg is missing required encoders: " + missing.sorted().joined(separator:", "))
    }
  }

  static func checkFFmpeg(_ executable: URL) throws {
    let process = Process(), output = Pipe()
    process.executableURL = executable
    process.arguments = ["-hide_banner","-encoders"]
    process.standardOutput = output
    process.standardError = output
    try process.run()
    try output.fileHandleForWriting.close()
    let data = try output.fileHandleForReading.readToEnd() ?? Data()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else { throw BenchmarkError.invalid("FFmpeg encoder discovery failed with status \(process.terminationStatus).") }
    try requirePublishingEncoders(String(decoding:data,as:UTF8.self))
  }

  static func run(file: URL, preflight: Bool) throws {
    let start = Date()
    let specification = try Data(contentsOf:file)
    let request = try JSONDecoder().decode(Request.self, from:specification)
    let root = file.deletingLastPathComponent()
    let s = try Settings(request:request,root:root)
    guard !request.output.isEmpty, !request.output.utf8.contains(0) else { throw BenchmarkError.invalid("Missing output directory.") }
    guard request.mode != .refineDetails || request.distillLoRA == nil else { throw BenchmarkError.invalid("Refine Details requires its distilled transformer without a distillation LoRA.") }
    guard request.detailAdapter == nil || request.mode == .refineDetails else { throw BenchmarkError.invalid("detailAdapter requires refine-details mode.") }
    let output = URL(fileURLWithPath:request.output,relativeTo:root).standardizedFileURL
    let fm = FileManager.default, parent = output.deletingLastPathComponent()
    guard !fm.fileExists(atPath:output.path),
      try parent.resourceValues(forKeys:[.isDirectoryKey]).isDirectory == true else {
      throw BenchmarkError.invalid("Use a new output directory under an existing parent.")
    }
    let inferenceLease = try preflight ? nil : NativeInferenceLease.acquire {
      try? event("waiting", ["message": "Waiting for another local inference job"])
    }
    defer { inferenceLease?.release() }
    GPU.metallib = try NativeMLXMetalLibrary.resolve(executable: URL(fileURLWithPath:CommandLine.arguments[0]))
    _ = try MLXVideoDecoder(checkpoint:s.videoVAE)
    let geometry = s.geometry
    var admission: [String:Any] = ["mode":request.mode.rawValue, "visible_frames":s.frames,
      "padded_frames":geometry.frames, "fps":s.fps, "video_shape":s.videoShape]
    let scratch = parent.appendingPathComponent(".h3-ltx-finish-" + UUID().uuidString)
    if !preflight { try fm.createDirectory(at:scratch, withIntermediateDirectories:false) }
    defer { if !preflight { try? fm.removeItem(at:scratch) } }
    if request.mode == .encodeRGB {
      let rgb = try s.component(request.rgb,"rgb")
      let bytes = try rgb.resourceValues(forKeys:[.fileSizeKey]).fileSize
      guard bytes == s.frames * s.height * s.width * 12 else { throw BenchmarkError.invalid("Raw Float32 RGB does not match the geometry byte count.") }
      _ = try MLXVideoEncoder(checkpoint:s.videoVAE)
      admission["encoder_workspace"] = try MLXVideoEncodePlan(frames:geometry.frames,width:s.width,height:s.height,
        maximumOwnedBufferBytes:s.rgbBudget).ownedBufferBytes
      try event("preflight",admission)
      if preflight { return }
      try encodeRGB(rgb,output:scratch.appendingPathComponent("video.safetensors"),settings:s)
    } else {
      var video = try s.component(request.latent,"latent")
      let mediaTool = try s.component(request.ffmpeg,"ffmpeg")
      guard fm.isExecutableFile(atPath:mediaTool.path) else { throw BenchmarkError.invalid("ffmpeg must be executable.") }
      try checkFFmpeg(mediaTool)
      let pcm = try request.pcm(at:root,geometry:s.bridge)
      admission["presentation_samples_per_channel"] = pcm.samples
      admission["original_pcm"] = pcm.url.path
      admission["sample_rate"] = 32000
      admission["decoder_workspace"] = try MLXVideoDecodePlan(shape:geometry.videoShape, configuration:s.decodeConfig).admittedActivationBytes
      if request.mode == .refine {
        let recipe = try request.h3Recipe(at:root)
        _ = try s.weights()
        _ = try MLXSamplingRunner(configuration:s.config,maximumActivationBytes:s.transformerBudget,
          videoAttentionGroups:s.attentionGroups)
        if s.guideLayout != nil {
          let bytes = try MLXAVBlock.estimatedActivationBytes(configuration:s.config,perTokenVideo:true)
          guard bytes <= s.transformerBudget else { throw BenchmarkError.invalid("Reference per-token modulation needs \(bytes) bytes, exceeding the transformer activation budget.") }
        }
        if let cq = s.cqReceipt { admission["cq"] = cq }
        if let msr = s.msr {
          _ = try MLXVideoEncoder(checkpoint:s.videoVAE)
          admission["msr"] = msr.receipt
        }
        _ = try MLXAudioEncoder(checkpoint:s.component(request.audioVAE,"audioVAE"), maximumMelFrames:MLXAudioMelPlan.maximumMelFrames)
        try autoreleasepool {
          let encoder = try MLXTextEncoder(gemmaRoot:s.component(request.gemma,"gemma",directory:true),
            connectorURL:s.component(request.connector,"connector"))
          _ = try MLXTextEncodingPlan(promptTokens:encoder.tokenize(recipe.prompt).count,maximumOwnedBufferBytes:6 << 30)
        }
        admission["sigmas"] = s.sigmas
        admission["seed"] = recipe.config.seed
        admission["distillation_strength"] = 0.8
        admission["both_modalities_updated"] = true
        admission["attention"] = s.attention
        try event("preflight",admission)
        if preflight { return }
        let pcm16 = scratch.appendingPathComponent("context-16k.wav")
        try ffmpeg(mediaTool, ["-i",pcm.url.path,"-af","aresample=16000","-ac","2","-c:a","pcm_f32le",pcm16.path])
        let context = scratch.appendingPathComponent("conditioning.safetensors")
        try autoreleasepool { try conditioning(prompt:recipe.prompt, audio:pcm16, output:context, settings:s) }
        let refined = scratch.appendingPathComponent("refined.safetensors")
        let applied = try autoreleasepool {
          try sample(video,context:context,seed:recipe.config.seed,output:refined,ffmpeg:mediaTool,settings:s)
        }
        admission.merge(applied) { _, verified in verified }
        video = refined
        try fm.removeItem(at:pcm16); try fm.removeItem(at:context)
      } else if request.mode == .refineDetails {
        let refined = scratch.appendingPathComponent("refined.safetensors")
        let details = try autoreleasepool {
          try runRefineDetails(settings:s, pcm:pcm.url, output:refined, preflight:preflight)
        }
        admission["refine_details"] = details
        admission["seed"] = details["source_seed"]
        if preflight { try event("preflight",admission); return }
        video = refined
      } else {
        try event("preflight",admission)
        if preflight { return }
      }
      let visual = scratch.appendingPathComponent("visible.mkv")
      try autoreleasepool { try decode(video,videoOutput:visual,ffmpeg:mediaTool,settings:s) }
      let wave = scratch.appendingPathComponent("presentation.wav")
      try ffmpeg(mediaTool, ["-i",pcm.url.path,"-af","atrim=end_sample=\(pcm.samples)","-c:a","pcm_f32le",wave.path])
      try ffmpeg(mediaTool, ["-i",visual.path,"-i",wave.path,"-map","0:v:0","-map","1:a:0",
        "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p","-fps_mode","cfr","-r","24",
        "-c:a","aac","-b:a","256k","-movflags","+faststart",scratch.appendingPathComponent("render.mp4").path])
    }
    admission["wall_seconds"] = -start.timeIntervalSinceNow
    admission["peak_mlx_bytes"] = Memory.peakMemory
    admission["request"] = try JSONSerialization.jsonObject(with:specification)
    let receipt = try JSONSerialization.data(withJSONObject:admission, options:[.prettyPrinted,.sortedKeys,.withoutEscapingSlashes])
    try receipt.write(to:scratch.appendingPathComponent("receipt.json"))
    try fm.moveItem(at:scratch,to:output)
    try event("complete", ["output":output.path, "peak_mlx_bytes":Memory.peakMemory])
  }

  static func main() {
    do {
      let args = Array(CommandLine.arguments.dropFirst())
      guard args.count == 1 || (args.count == 2 && args[0] == "--preflight") else {
        throw BenchmarkError.invalid("Usage: WeeToddH3LTXFinish [--preflight] JOB.json")
      }
      try run(file:URL(fileURLWithPath:args.last!).standardizedFileURL,preflight:args.count == 2)
    } catch {
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }
}
