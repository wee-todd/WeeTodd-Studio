import Foundation
import InferenceContracts

/// Movie delivery for the saved 768p CQ finish. The still-image MSR path uses its own reference stage.
struct H3BridgeRelayDelivery {
  typealias Run = (URL, [String], String, String) throws -> Data
  let scale: NativeRelayVSRScale
  let worker: URL
  let models: URL

  init(scale: NativeRelayVSRScale, worker: URL?, models: URL?) throws {
    guard let worker, FileManager.default.isExecutableFile(atPath: worker.path), let models else {
      throw StudioError.invalid("Choose the RelayVSR \(scale.label) model folder and verify the bundled worker.")
    }
    self.scale = scale
    self.worker = worker
    self.models = try scale.resolveDirectory(models)
  }

  private func arguments(input: URL, output: URL) -> [String] {
    ["--studio", input.path, output.path, "--models", models.path, "--scale", String(scale.rawValue),
      "--steps", "4", "--interval", "15", "--detail", "1", "--seed", "42"]
  }

  func preflight(canvas: (width: Int, height: Int), directory: URL, ffmpeg: URL, run: Run) throws {
    // The worker checks checkpoint headers, Metal admission and the hardware encoder at the actual delivery raster.
    let probe = directory.appendingPathComponent("relay-canvas.mov")
    defer { try? FileManager.default.removeItem(at: probe) }
    _ = try run(ffmpeg, ["-v", "error", "-nostdin", "-n", "-f", "lavfi", "-i",
      "color=size=\(canvas.width)x\(canvas.height):rate=24", "-frames:v", "1", "-c:v", "rawvideo",
      "-pix_fmt", "bgra", "-tag:v", "BGRA", probe.path], "relay-canvas", "Checking the RelayVSR canvas")
    let response = try run(worker, arguments(input: probe, output: directory.appendingPathComponent("probe.mov")) + ["--preflight"],
      "relay-preflight", "Checking RelayVSR \(scale.label) delivery")
    guard let object = try JSONSerialization.jsonObject(with: response) as? [String: Any],
      object["status"] as? String == "ok", let result = object["result"] as? [String: Any],
      result["preflight"] as? Bool == true, let admission = result["admission"] as? [String: Any],
      admission["scale"] as? Int == scale.rawValue, admission["outputWidth"] as? Int == canvas.width * scale.rawValue,
      admission["outputHeight"] as? Int == canvas.height * scale.rawValue else {
      throw StudioError.invalid("RelayVSR preflight did not admit the requested delivery dimensions.")
    }
  }

  func upscale(finish: URL, directory: URL, ffmpeg: URL, canvas: (width: Int, height: Int),
    frames: Int, run: Run) throws -> URL {
    let delivery = directory.appendingPathComponent("relay-\(scale.rawValue)x")
    try FileManager.default.createDirectory(at: delivery, withIntermediateDirectories: false)
    let input = delivery.appendingPathComponent("cq-source.mov"), output = delivery.appendingPathComponent("render.mov")
    defer { try? FileManager.default.removeItem(at: input) }
    let cqMovie = finish.appendingPathComponent("render.mp4")
    _ = try run(ffmpeg, ["-v", "error", "-nostdin", "-n", "-i", finish.appendingPathComponent("visible.mkv").path,
      "-i", cqMovie.path, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "rawvideo", "-pix_fmt", "bgra",
      "-tag:v", "BGRA", "-fps_mode", "passthrough", "-c:a", "copy", input.path],
      "relay-input", "Preparing the lossless CQ frames and dialogue")
    let log = try run(worker, arguments(input: input, output: output), "relay-upscale", "Upscaling the CQ finish with RelayVSR \(scale.label)")
    guard let last = log.split(separator: 10).last,
      let object = try JSONSerialization.jsonObject(with: Data(last)) as? [String: Any],
      object["status"] as? String == "ok", let result = object["result"] as? [String: Any],
      result["video"] as? String == output.path, let metadata = result["metadata"] as? [String: Any],
      metadata["scale"] as? Int == scale.rawValue, metadata["frames"] as? Int == frames,
      result["usable_source_in"] as? Double == 0, let duration = result["usable_duration"] as? Double,
      abs(duration - Double(frames) / 24) < 0.5 / 24, FileManager.default.isReadableFile(atPath: output.path) else {
      throw StudioError.invalid("RelayVSR did not return the requested movie and frame count. The 768p CQ finish is at \(cqMovie.path).")
    }
    func audioHash(_ movie: URL, stage: String) throws -> String {
      let bytes = try run(ffmpeg, ["-v", "error", "-nostdin", "-i", movie.path, "-map", "0:a:0",
        "-c:a", "pcm_f32le", "-f", "hash", "-hash", "sha256", "-"], stage, "Verifying the dialogue soundtrack")
      let value = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
      guard value.hasPrefix("SHA256="), value.count == 71, value.dropFirst(7).allSatisfy(\.isHexDigit) else {
        throw StudioError.invalid("Could not verify the CQ dialogue soundtrack.")
      }
      return String(value.dropFirst(7))
    }
    let sourceAudio = try audioHash(cqMovie, stage: "cq-audio")
    guard try audioHash(output, stage: "relay-audio") == sourceAudio else {
      throw StudioError.invalid("The RelayVSR delivery changed the CQ dialogue soundtrack.")
    }
    let parent = try Data(contentsOf: finish.appendingPathComponent("receipt.json"))
    let receipt: [String: Any] = ["format": "weetodd-h3-cq-relay-delivery-v1", "video": output.lastPathComponent,
      "cqFinish": try JSONSerialization.jsonObject(with: parent), "cqMovie": "../finish/render.mp4",
      "scale": scale.rawValue, "width": canvas.width * scale.rawValue, "height": canvas.height * scale.rawValue,
      "frames": frames, "fps": 24, "relaySeed": 42, "steps": 4, "keyframeInterval": 15, "detail": 1,
      "modelDirectory": models.path, "checkpoints": scale.checkpointNames, "decodedAudioSHA256": sourceAudio]
    try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
      .write(to: delivery.appendingPathComponent("receipt.json"), options: .atomic)
    return output
  }
}
