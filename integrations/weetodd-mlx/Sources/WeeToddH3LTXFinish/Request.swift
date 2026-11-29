import AdapterRuntime
import AVFoundation
import Foundation
import InferenceContracts
import LTX25Engine
import LTX25MLX
import TensorIO

enum BenchmarkError: Error, CustomStringConvertible {
  case invalid(String)
  var description: String { switch self { case .invalid(let message): return message } }
}

struct BridgeGeometry {
  let width: Int, height: Int, frames: Int
  let model: AVGeometry
  var shape: [Int] { [model.latentFrames, model.latentHeight, model.latentWidth, 128] }
  var metadata: [String:String] {
    ["layout":"FHWC", "normalization":"ltx_checkpoint_normalized", "sourceFrames":String(frames),
     "width":String(width), "height":String(height), "paddedFrames":String(model.frames), "fps":"24"]
  }

  init(width: Int, height: Int, frames: Int, fps: Double) throws {
    guard fps == 24, (5...4097).contains(frames), (frames - 5) % 17 == 0 else {
      throw BenchmarkError.invalid("Expected a 24 fps H3 take with 5 + 17n visible frames.")
    }
    self.width = width; self.height = height; self.frames = frames
    model = try AVGeometry(width: width, height: height,
      frames: MLXMovieUpscalePlan.paddedFrameCount(frames), fps: fps)
  }

  init(metadata: [String:String], tensorShape: [UInt64], dtype: String) throws {
    guard metadata["normalization"] == "ltx_checkpoint_normalized", metadata["layout"] == "FHWC",
      let frames = metadata["sourceFrames"].flatMap(Int.init), let w = metadata["width"].flatMap(Int.init),
      let h = metadata["height"].flatMap(Int.init), let padded = metadata["paddedFrames"].flatMap(Int.init) else {
      throw BenchmarkError.invalid("Expected checkpoint-normalized FHWC metadata from convert-ltx-latent.")
    }
    try self.init(width:w, height:h, frames:frames, fps:Double(metadata["fps"] ?? "24") ?? 0)
    guard dtype == "F32", tensorShape == shape.map(UInt64.init), padded == model.frames else {
      throw BenchmarkError.invalid("Tensor dtype, shape or padded timeline differs from its bridge metadata.")
    }
  }

  func visibleSamples(sourceCount: Int64, sampleRate: Double) throws -> Int {
    let target = Double(frames) / 24 * sampleRate
    guard sampleRate == 32000, sourceCount > 0, abs(Double(sourceCount) - target) <= 0.030 * sampleRate else {
      throw BenchmarkError.invalid("Expected original stereo 32 kHz H3 audio within 30 ms of the source take.")
    }
    return min(Int(sourceCount), Int(target.rounded(.toNearestOrEven)))
  }
}

struct Request: Decodable {
  enum Mode: String, Decodable { case decode, refine, refineDetails = "refine-details", encodeRGB = "encode-rgb" }
  let mode: Mode, output: String, videoVAE: String
  let latent: String?, rgb: String?, geometry: String?, sourcePCM: String?, sourceRecipe: String?
  let gemma: String?, transformer: String?, connector: String?, distillLoRA: String?, audioVAE: String?
  let ffmpeg: String?
  let msr: MSR?
  let cq: CQ?
  let detailAdapter: String?
  struct CQ: Decodable {
    let adapter: String
    let strength: Float
    static let sha256 = "bc0924477007509db63a5a1a6c51c83194e724e8db6f04bc1fc3ba8225a5b730"
  }

  func cqEnhancer(at root: URL) throws -> LoRAAdapter? {
    guard let cq else { return nil }
    guard mode == .refine, cq.strength.isFinite, cq.strength > 0, cq.strength <= 3 else {
      throw BenchmarkError.invalid("CQ Enhancer V2 requires refine mode and a strength above zero and at most 3.")
    }
    let url = try resolve(cq.adapter, relativeTo: root, name: "cq.adapter")
    do {
      try NativeMediaSource(path: url.path, sha256: CQ.sha256).verify()
    } catch is CancellationError { throw CancellationError() }
    catch { throw BenchmarkError.invalid("Choose the published CQ Enhancer V2 video safetensors. Its SHA-256 could not be verified.") }
    return LoRAAdapter(path: url.path, strength: cq.strength)
  }

  struct MSR: Decodable {
    let adapter: String, image: String
    let strength: Float
  }

  func subject(at root: URL, target: AVGeometry, maximumOwnedBufferBytes: Int) throws -> BridgeMSR? {
    guard let msr else { return nil }
    guard mode == .refine else { throw BenchmarkError.invalid("MSR conditioning requires refine mode.") }
    guard msr.strength.isFinite, msr.strength > 0, msr.strength <= 3 else {
      throw BenchmarkError.invalid("MSR adapter strength must be finite, greater than zero and at most 3.")
    }
    let adapter = try resolve(msr.adapter, relativeTo: root, name: "msr.adapter")
    let image = try resolve(msr.image, relativeTo: root, name: "msr.image")
    return try BridgeMSR(adapter: adapter, strength: msr.strength,
      guide: MLXMSRSubjectGuide(image: image, target: target, maximumOwnedBufferBytes: maximumOwnedBufferBytes))
  }

  struct Recipe: Decodable {
    struct Config: Decodable { let seed: UInt64 }
    let engine: String, prompt: String, config: Config
  }

  func resolve(_ path: String?, relativeTo root: URL, name: String, directory: Bool = false) throws -> URL {
    guard let path, !path.isEmpty, !path.utf8.contains(0) else { throw BenchmarkError.invalid("Supply \(name) in the request.") }
    let url = URL(fileURLWithPath:path, relativeTo:root).standardizedFileURL.resolvingSymlinksInPath()
    let values = try url.resourceValues(forKeys:[.isRegularFileKey,.isDirectoryKey])
    guard directory ? values.isDirectory == true : values.isRegularFile == true else {
      throw BenchmarkError.invalid("Invalid \(name) at \(url.path)")
    }
    return url
  }

  func geometry(at root: URL) throws -> BridgeGeometry {
    if mode == .encodeRGB {
      struct RGB: Decodable { let frames: Int, width: Int, height: Int, fps: Double }
      let file = try resolve(geometry, relativeTo: root, name:"geometry")
      let rgb = try JSONDecoder().decode(RGB.self, from:Data(contentsOf:file))
      return try BridgeGeometry(width:rgb.width, height:rgb.height, frames:rgb.frames, fps:rgb.fps)
    }
    let file = try SafeTensorFile(url:resolve(latent,relativeTo:root,name:"latent"))
    guard let video = file.tensors["video"] else { throw BenchmarkError.invalid("Missing video in input safetensors.") }
    return try BridgeGeometry(metadata:file.metadata, tensorShape:video.shape, dtype:video.dtype)
  }

  func pcm(at root: URL, geometry: BridgeGeometry) throws -> (url: URL, samples: Int) {
    let url = try resolve(sourcePCM, relativeTo:root, name:"sourcePCM")
    let file = try AVAudioFile(forReading:url)
    let format = file.fileFormat
    guard url.pathExtension.lowercased() == "wav", format.channelCount == 2,
      format.streamDescription.pointee.mFormatID == kAudioFormatLinearPCM,
      format.streamDescription.pointee.mFormatFlags & kAudioFormatFlagIsFloat != 0,
      format.streamDescription.pointee.mBitsPerChannel == 32 else {
      throw BenchmarkError.invalid("The sourcePCM file must be the original stereo Float32 H3 WAV.")
    }
    let visible = try geometry.visibleSamples(sourceCount:file.length, sampleRate:format.sampleRate)
    // Scan the whole bounded native waveform, including source overhang. The
    // refinement encoder consumes the full take before fitting its audio tokens.
    let processing = file.processingFormat
    guard processing.commonFormat == .pcmFormatFloat32, !processing.isInterleaved,
      let buffer = AVAudioPCMBuffer(pcmFormat:processing, frameCapacity:4096) else {
      throw BenchmarkError.invalid("Cannot inspect the two native PCM channels.")
    }
    while file.framePosition < file.length {
      let frames = AVAudioFrameCount(min(Int64(buffer.frameCapacity),file.length - file.framePosition))
      try file.read(into:buffer, frameCount:frames)
      guard buffer.frameLength == frames, let channels = buffer.floatChannelData else {
        throw BenchmarkError.invalid("Incomplete source PCM read.")
      }
      for channel in 0..<2 {
        guard UnsafeBufferPointer(start:channels[channel],count:Int(frames)).allSatisfy(\.isFinite) else {
          throw BenchmarkError.invalid("The original H3 PCM contains nonfinite samples.")
        }
      }
    }
    return (url,visible)
  }

  func h3Recipe(at root: URL) throws -> Recipe {
    let file = try resolve(sourceRecipe,relativeTo:root,name:"sourceRecipe")
    let recipe = try JSONDecoder().decode(Recipe.self,from:Data(contentsOf:file))
    guard recipe.engine == "h3", !recipe.prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else {
      throw BenchmarkError.invalid("Supply the H3 take's saved Studio recipe containing its positive prompt and seed.")
    }
    return recipe
  }
}
