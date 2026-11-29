import Foundation
import H3MLX
import InferenceContracts
import MLX

/// Convert an exported, finished H3 video latent for the LTX-2.5 Conv VAE.
enum H3LTXBridgeCommand {
  private static func normalizedVideo(_ input: URL, frames: Int, width: Int, height: Int) throws -> MLXArray {
    if input.pathExtension == "json" {
      let (manifest, rows) = try H3JointLatentArtifact.loadForExport(manifestURL: input)
      guard manifest.generatedFrames == frames, manifest.width == width, manifest.height == height else {
        throw H3CheckpointError.invalid("The supplied geometry must match the saved H3 take.")
      }
      return MLXArray(rows.video, [1, rows.video.count / 96, 96])
    }
    let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: input)
    guard arrays.count == 1, let video = arrays["video"] else {
      throw H3CheckpointError.invalid("The input must contain one normalized H3 video tensor named video.")
    }
    try H3ToLTXConverter.validateSourceMetadata(metadata, frames: frames, width: width, height: height)
    return video
  }

  static func run(_ arguments: [String]) throws -> [String: Any] {
    guard arguments.count == 12, arguments[0] == "--input",
      arguments[2] == "--model", arguments[4] == "--frames",
      arguments[6] == "--width", arguments[8] == "--height", arguments[10] == "--output",
      let frames = Int(arguments[5]), let width = Int(arguments[7]), let height = Int(arguments[9])
    else {
      throw H3CheckpointError.invalid(
        "Usage: convert-ltx-latent --input H3_MANIFEST.json|NORMALIZED_VIDEO.safetensors --model ADAPTER_DIR --frames N --width W --height H --output NEW_FILE.safetensors")
    }
    let input = URL(fileURLWithPath: arguments[1])
    let model = URL(fileURLWithPath: arguments[3])
    let output = URL(fileURLWithPath: arguments[11])
    let files = FileManager.default
    let parent = output.deletingLastPathComponent()
    guard ["safetensors", "json"].contains(input.pathExtension), output.pathExtension == "safetensors",
      try parent.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true,
      !files.fileExists(atPath: output.path) else {
      throw H3CheckpointError.invalid("Supply an H3 latent input and a new SafeTensors output in an existing directory.")
    }
    let inferenceLease = try H3MLXWorker.acquireInferenceLease()
    defer { inferenceLease.release() }
    let start = Date()
    GPU.metallib = try NativeMLXMetalLibrary.resolve(executable: URL(fileURLWithPath: CommandLine.arguments[0]))
    let video = try normalizedVideo(input, frames: frames, width: width, height: height)
    Memory.peakMemory = Memory.activeMemory
    let convertStart = Date()
    let converted = try H3ToLTXConverter.convert(normalizedH3: video, pixelFrames: frames,
      pixelHeight: height, pixelWidth: width, modelDirectory: model)
    let outputVideo = converted.squeezed(axis: 0).asType(.float32)
    eval(outputVideo)
    let conversionSeconds = Date().timeIntervalSince(convertStart)
    let paddedFrames = (outputVideo.shape[0] - 1) * 8 + 1
    let metadata = ["layout": "FHWC", "normalization": "ltx_checkpoint_normalized",
      "sourceFrames": String(frames), "paddedFrames": String(paddedFrames),
      "width": String(width), "height": String(height), "fps": "24"]
    let temporary = parent.appendingPathComponent(".\(UUID().uuidString).safetensors")
    defer { try? files.removeItem(at: temporary) }
    try MLX.save(arrays: ["video": outputVideo], metadata: metadata, url: temporary)
    try Task.checkCancellation()
    let usage = try H3RenderResourceUsage.capture(peakMLXBytes: Memory.peakMemory)
    try files.moveItem(at: temporary, to: output)
    return ["status": "success", "operation": "convert-ltx-latent", "path": output.path,
      "inputShape": video.shape, "outputShape": outputVideo.shape, "sourceFrames": frames,
      "paddedFrames": paddedFrames, "conversionSeconds": conversionSeconds,
      "wallSeconds": Date().timeIntervalSince(start), "peakMLXBytes": usage.peakMLXBytes,
      "peakPhysicalBytes": usage.peakPhysicalBytes]
  }
}
