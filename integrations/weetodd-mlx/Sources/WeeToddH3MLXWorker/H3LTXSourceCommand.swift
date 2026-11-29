import Foundation
import H3MLX
import InferenceContracts
import MLX

/// Export the native H3 learned-upscale result before any second diffusion pass.
enum H3LTXSourceCommand {
  // SHA-256 of the length prefix and SafeTensors header for the released BF16 upscaler.
  private static let learnedHeader = "5076b75180d036316b1aa2996349ac919286d254c2617aabc993608b0c566025"

  static func run(_ arguments: [String]) throws -> [String: Any] {
    let rgb = arguments.last == "--rgb"
    let args = rgb ? arguments.dropLast() : arguments[...]
    guard args.count == 12, args[0] == "--input", args[2] == "--upscaler",
      args[4] == "--video-vae", args[6] == "--width", args[8] == "--height",
      args[10] == "--output", let width = Int(args[7]), let height = Int(args[9]) else {
      throw H3CheckpointError.invalid("Usage: prepare-ltx-source --input JOINT_MANIFEST --upscaler H3_UPSCALER --video-vae H3_VIDEO_VAE --width W --height H --output NEW_DIRECTORY [--rgb]")
    }
    let input = URL(fileURLWithPath: args[1]), upscaler = URL(fileURLWithPath: args[3])
    let vae = URL(fileURLWithPath: args[5]), output = URL(fileURLWithPath: args[11]).standardizedFileURL
    let files = FileManager.default, parent = output.deletingLastPathComponent()
    guard try parent.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true,
      !files.fileExists(atPath: output.path) else {
      throw H3CheckpointError.invalid("Supply a new output directory inside an existing parent.")
    }
    let inferenceLease = try H3MLXWorker.acquireInferenceLease()
    defer { inferenceLease.release() }
    let started = Date()
    let (manifest, rows) = try H3JointLatentArtifact.loadForExport(manifestURL: input)
    let source = try manifest.geometry
    let target = try H3Geometry(width: width, height: height,
      durationSeconds: min(Double(source.frames) / 24, 15), canvasAdmission: .spatialRefinement)
    try H3LearnedLatentUpscaler.validateGeometry(source: source, target: target)
    let layout = try H3VideoVAELayout(url: vae)
    try layout.validateVideoUse()
    if rgb { _ = try H3VideoVAEDecoder.preflightSpatial(geometry: target) }
    GPU.metallib = try NativeMLXMetalLibrary.resolve(executable: URL(fileURLWithPath: CommandLine.arguments[0]))
    Memory.peakMemory = Memory.activeMemory
    let stage = parent.appendingPathComponent(".h3-ltx-source-" + UUID().uuidString)
    try files.createDirectory(at: stage, withIntermediateDirectories: false)
    defer { try? files.removeItem(at: stage) }

    let result = try H3LearnedLatentUpscaler.upscale(
      rows: MLXArray(rows.video, [1, source.videoRows, 96]), source: source, target: target,
      checkpointURL: upscaler, expectedHeaderSHA256: learnedHeader, videoVAE: vae)
    let normalized = try H3LatentCodec.videoDecoderInput(rows: result.videoRows,
      latentFrames: target.videoLatentFrames, latentHeight: height / 16, latentWidth: width / 16,
      mean: Array(repeating: 0, count: 24), standardDeviation: Array(repeating: 1, count: 24))
    guard all(isFinite(normalized)).item(Bool.self) else {
      throw H3CheckpointError.invalid("H3 learned upscaler returned nonfinite video latents.")
    }
    let metadata = ["layout": "NDHWC", "normalization": "h3_sampler_normalized",
      "decodedFrames": String(target.frames), "fps": "24", "width": String(width), "height": String(height)]
    try MLX.save(arrays: ["video": normalized], metadata: metadata,
      url: stage.appendingPathComponent("upscaled.safetensors"))
    var receipt: [String: Any] = ["operation": "prepare-ltx-source", "status": "success",
      "sourcePayloadSHA256": manifest.payloadSHA256, "componentIdentity": manifest.componentIdentity,
      "sourceWidth": source.width, "sourceHeight": source.height, "width": width, "height": height,
      "frames": target.frames, "fps": 24, "targetLatentShape": normalized.shape,
      "upscalerHeaderSHA256": result.headerSHA256, "upscaleLoadSeconds": result.loadSeconds,
      "upscaleForwardSeconds": result.upscaleSeconds, "latent": "upscaled.safetensors"]
    if rgb {
      let decodeStarted = Date()
      let scale = MLXArray(layout.latentsStandardDeviation), offset = MLXArray(layout.latentsMean)
      try writeRGB(latent: normalized * scale + offset, vae: vae, geometry: target,
        to: stage.appendingPathComponent("rgb.f32"))
      receipt["rgb"] = "rgb.f32"
      receipt["rgbFormat"] = "signed [-1,1] FHWC float32 little-endian"
      receipt["rgbBytes"] = target.frames * height * width * 3 * MemoryLayout<Float>.size
      receipt["videoDecodeSeconds"] = Date().timeIntervalSince(decodeStarted)
    }
    let usage = try H3RenderResourceUsage.capture(peakMLXBytes: Memory.peakMemory)
    receipt["peakMLXBytes"] = usage.peakMLXBytes
    receipt["peakPhysicalBytes"] = usage.peakPhysicalBytes
    receipt["wallSeconds"] = Date().timeIntervalSince(started)
    try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
      .write(to: stage.appendingPathComponent("geometry.json"))
    try Task.checkCancellation()
    try files.moveItem(at: stage, to: output)
    receipt["path"] = output.path
    return receipt
  }

  private static func writeRGB(latent: MLXArray, vae: URL, geometry: H3Geometry, to url: URL) throws {
    guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
      throw H3CheckpointError.invalid("Cannot create the float RGB control.")
    }
    let writer = try FileHandle(forWritingTo: url)
    defer { try? writer.close() }
    var written = 0
    try H3VideoVAEDecoder.decodeChunks(checkpointURL: vae, latent: latent,
      memoryMode: .normal, precision: .float32) { chunk in
      let rgb = try H3LatentCodec.videoPixelsUnitRGB(chunk) * Float(2) - Float(1)
      guard rgb.shape == [1, rgb.dim(1), geometry.height, geometry.width, 3],
        all(isFinite(rgb)).item(Bool.self) else {
        throw H3CheckpointError.invalid("Invalid H3 decoder float RGB control.")
      }
      try writer.write(contentsOf: rgb.asData(access: .copy).data)
      written += rgb.dim(1)
    }
    guard written == geometry.frames else { throw H3CheckpointError.invalid("Incomplete float RGB clip.") }
    try writer.synchronize()
  }
}
