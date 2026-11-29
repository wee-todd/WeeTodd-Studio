import AdapterRuntime
import Foundation
import InferenceMedia
import LTX25Engine
import LTX25MLX
import LTX25Video
import Metal
import MLX
import TensorIO

struct BridgeMSR {
    let adapter: URL, strength: Float, guide: MLXMSRSubjectGuide

    var receipt: [String: Any] {
        let g = guide.geometry
        return ["adapter": adapter.path, "adapter_strength": strength, "image": guide.image.path,
            "image_sha256": guide.imageSHA256, "role": "subject", "slot": 1,
            "slot_embedding": "fourier_mlp", "reference_strength": 1, "attention_strength": 1,
            "reference_denoise_mask": 0, "reference_time_offset_seconds": -1.0 / g.fps,
            "reference_width": g.width, "reference_height": g.height, "reference_frames": g.frames,
            "reference_latent_shape": [g.latentFrames, g.latentHeight, g.latentWidth, 128],
            "attention_group_rows": guide.layout.groupRows, "per_token_video_timesteps": true]
    }
}

/// Finishing stages shared by Studio and the benchmark CLI. Sampling, encoding, decoding
/// and frame publication reuse the native Swift MLX worker implementations.
struct Settings {
    let bridge: BridgeGeometry, videoVAE: URL, request: Request, root: URL
    var width: Int { bridge.width }
    var height: Int { bridge.height }
    var frames: Int { bridge.frames }
    var fps: Double { bridge.model.fps }
    var geometry: AVGeometry { bridge.model }
    var videoShape: [Int] { bridge.shape }
    let config: AVBlockConfiguration
    let msr: BridgeMSR?
    let cq: LoRAAdapter?
    let guideLayout: MLXMSRLayout?
    var attention: String {
        if cq != nil { return "video-guide-grouped-mlx-sdpa" }
        return msr == nil ? "dense-mlx-sdpa" : "msr-grouped-mlx-sdpa"
    }
    var attentionGroups: [Int] { guideLayout?.groupRows ?? [] }
    var cqReceipt: [String: Any]? {
        guard let cq else { return nil }
        return ["adapter": cq.path, "adapter_sha256": Request.CQ.sha256, "adapter_strength": cq.strength,
                "guide": "converted_h3_video", "guide_tokens": geometry.videoTokens,
                "reference_downscale_factor": 1, "reference_denoise_mask": 0,
                "attention_group_rows": attentionGroups]
    }
    let transformerBudget: Int
    let rgbBudget = 64 << 30, decodeBudget = 32 << 30
    let sigmas = [0.909375, 0.725, 0.421875, 0]

    init(request: Request, root: URL) throws {
        self.request = request
        self.root = root
        bridge = try request.geometry(at: root)
        videoVAE = try request.resolve(request.videoVAE, relativeTo: root, name: "videoVAE")
        msr = try request.subject(at: root, target: bridge.model, maximumOwnedBufferBytes: rgbBudget)
        cq = try request.cqEnhancer(at: root)
        if cq != nil {
            guideLayout = try .withSourceVideo(target: bridge.model, subject: msr?.guide.layout)
            transformerBudget = try MLXMovieMemoryPlan.activationCeiling(physicalMemory: ProcessInfo.processInfo.physicalMemory,
                recommendedWorkingSet: MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)
        } else {
            guideLayout = msr?.guide.layout
            transformerBudget = 16 << 30
        }
        config = try AVBlockConfiguration(videoTokens: guideLayout?.videoTokens ?? bridge.model.videoTokens,
            audioTokens: bridge.model.audioFrames, textTokens: 1024)
    }

    func component(_ value: String?, _ name: String, directory: Bool = false) throws -> URL {
        try request.resolve(value, relativeTo: root, name: name, directory: directory)
    }

    var decodeConfig: VideoDecodeConfiguration {
        var c = VideoDecodeConfiguration()
        c.maximumActivationBytes = decodeBudget
        c.maximumLatentFrames = geometry.latentFrames
        c.maximumLatentWidth = geometry.latentWidth
        c.maximumLatentHeight = geometry.latentHeight
        c.frameRate = fps
        return c
    }

    func weights() throws -> MLXDenoiserWeights {
        let model = try component(request.transformer, "transformer", directory: true)
        let lora = try component(request.distillLoRA, "distillLoRA")
        let header = try SafeTensorFile(url: lora)
        guard header.metadata["lora_rank"] == "450", header.metadata["lora_alpha"] == "450",
              header.metadata["model_version"] == "2.5.0" else {
            throw BenchmarkError.invalid("Expected the released LTX 2.5 rank-450 distillation adapter.")
        }
        var adapters = [LoRAAdapter(path: lora.path, strength: 0.8)]
        if let msr {
            let file = try SafeTensorFile(url: msr.adapter, maximumHeaderBytes: 4 << 20)
            try LTXAdapterCompatibility.validateMSRAudioMetadata(file.metadata)
            adapters.append(LoRAAdapter(path: msr.adapter.path, strength: msr.strength))
        }
        if let cq { adapters.append(cq) }
        let weights = try MLXDenoiserWeights(root: model, configuration: config,
            adapters: adapters, msrAdapterPath: msr?.adapter.path, maximumActivationBytes: transformerBudget)
        guard weights.sourceCheckpoint == "ltx-2.5-22b-dev-transformer-bf16.safetensors" else {
            throw BenchmarkError.invalid("Unexpected transformer source")
        }
        return weights
    }
}

func event(_ name: String, _ info: [String: Any] = [:]) throws {
    var payload = info
    payload["event"] = name
    payload["unix_seconds"] = Date().timeIntervalSince1970
    let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys, .withoutEscapingSlashes])
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([10]))
}

func tensor(_ file: URL, key: String, expected: [Int]) throws -> MLXArray {
    let arrays = try loadArrays(url: file)
    guard let result = arrays[key], result.shape == expected, result.dtype == .float32,
          MLX.isFinite(result).all().item(Bool.self) else {
        throw BenchmarkError.invalid("Expected finite normalized Float32 \(key) \(expected) in \(file.path)")
    }
    return result
}

func saveResult(_ arrays: [String: MLXArray], at file: URL, metadata: [String:String] = [:]) throws {
    guard !FileManager.default.fileExists(atPath: file.path) else { throw BenchmarkError.invalid("Output file already exists: \(file.path)") }
    let temp = file.deletingLastPathComponent().appendingPathComponent(UUID().uuidString + ".safetensors")
    defer { try? FileManager.default.removeItem(at: temp) }
    try save(arrays: arrays, metadata: metadata, url: temp)
    try FileManager.default.moveItem(at: temp, to: file)
}

func encodeRGB(_ rgb: URL, output: URL, settings s: Settings) throws {
    let g = s.geometry
    let expected = s.frames * s.width * s.height * 3 * 4
    let data = try Data(contentsOf: rgb, options: .mappedIfSafe)
    guard data.count == expected else { throw BenchmarkError.invalid("RGB input expected \(expected) bytes, got \(data.count)") }
    let pixels = MLXArray(data, [s.frames, s.height, s.width, 3], type: Float.self)
    let paddedRGB: MLXArray
    if g.frames > s.frames {
        let tail = broadcast(pixels[(s.frames - 1)..<s.frames], to: [g.frames - s.frames, s.height, s.width, 3])
        paddedRGB = concatenated([pixels, tail], axis: 0)
    } else { paddedRGB = pixels }
    let encoder = try MLXVideoEncoder(checkpoint: s.videoVAE)
    let latent = try encoder.encode(paddedRGB, maximumOwnedBufferBytes: s.rgbBudget) { done in
        try event("rgb_encoder_layer", ["layer": done])
    }
    guard latent.shape == s.videoShape else { throw BenchmarkError.invalid("Unexpected RGB encoder output") }
    try saveResult(["video": latent], at: output, metadata: s.bridge.metadata)
}

func decode(_ latent: URL, videoOutput: URL, ffmpeg: URL, settings s: Settings) throws {
    let x = try tensor(latent, key: "video", expected: s.videoShape)
    let decoder = try MLXVideoDecoder(checkpoint: s.videoVAE)
    let writer = try RawVideoWriter(ffmpeg: ffmpeg,
        output: videoOutput, width: s.width, height: s.height, frames: s.frames, fps: s.fps, encoding: .ffv1)
    defer { writer.cancel() }
    try decoder.decodeRGB8(latent: x.transposed(3, 0, 1, 2).expandedDimensions(axis: 0), configuration: s.decodeConfig,
        progress: { done, total in try event("conv_decoder_layer", ["completed": done, "total": total]) },
        receive: { index, bytes in if index < s.frames { try writer.append(bytes, frame: index) } })
    try writer.finish()
    try event("visible_rgb", ["sha256": writer.rgbSHA256 ?? "", "frames": s.frames, "fps": s.fps])
}

func conditioning(prompt: String, audio: URL, output: URL, settings s: Settings) throws {
    let textStart = Date()
    let text = try autoreleasepool {
        let encoder = try MLXTextEncoder(gemmaRoot: s.component(s.request.gemma, "gemma", directory: true), connectorURL: s.component(s.request.connector, "connector"))
        return try encoder.encode(prompt: prompt, maximumOwnedBufferBytes: 6 << 30, progress: {
            if $0.completed == $0.total { try event("ltx_text_" + $0.stage, ["completed": $0.completed]) }
        })
    }
    try event("ltx_text_encoded", ["seconds": -textStart.timeIntervalSinceNow])
    let audioStart = Date()
    let audioLatent = try autoreleasepool {
        let mel = try MLXAudioMel.encode(wav: audio)
        return try MLXAudioEncoder(checkpoint: s.component(s.request.audioVAE, "audioVAE"), maximumMelFrames: MLXAudioMelPlan.maximumMelFrames).encode(mel: mel)
    }
    try event("ltx_audio_encoded", ["seconds": -audioStart.timeIntervalSinceNow])
    let count = audioLatent.shape[0], target = s.geometry.audioFrames
    let fitted: MLXArray
    if count >= target { fitted = audioLatent[0..<target] }
    else { fitted = concatenated([audioLatent, MLXArray.zeros([target-count, 128])], axis: 0) }
    try saveResult(["audio": fitted, "video_text": text.video, "audio_text": text.audio], at: output)
    try event("conditioning_complete", ["text_tokens": text.tokenIDs.count, "encoded_audio_frames": count, "fitted_audio_frames": target])
}

/// Draw both target noise tensors before appending any clean reference rows.
func bridgeNoisedTargets(video: MLXArray, audio: MLXArray, seed: UInt64, sigma: Float)
    -> (video: MLXArray, audio: MLXArray) {
    let (next, videoKey) = MLXRandom.split(key: MLXRandom.key(seed))
    let (_, audioKey) = MLXRandom.split(key: next)
    func noised(_ clean: MLXArray, _ key: MLXArray) -> MLXArray {
        let noise = MLXRandom.normal(clean.shape, key: key)
        return clean * (1-sigma) + noise * sigma
    }
    return (noised(video, videoKey), noised(audio, audioKey))
}

func sample(_ latent: URL, context: URL, seed: UInt64, output: URL, ffmpeg: URL, settings s: Settings) throws -> [String: Any] {
    let g = s.geometry
    let cleanVideo = try tensor(latent, key: "video", expected: s.videoShape).reshaped([g.videoTokens,128])
    let ctx = try loadArrays(url: context)
    guard let cleanAudio = ctx["audio"], let videoText = ctx["video_text"], let audioText = ctx["audio_text"],
          cleanAudio.shape == [g.audioFrames,128], videoText.shape == [1024,4096], audioText.shape == [1024,2048],
          [cleanAudio, videoText, audioText].allSatisfy({ $0.dtype == .float32 && MLX.isFinite($0).all().item(Bool.self) }) else {
        throw BenchmarkError.invalid("Invalid prepared LTX AV conditioning")
    }
    let targets = bridgeNoisedTargets(video: cleanVideo, audio: cleanAudio, seed: seed, sigma: Float(s.sigmas[0]))
    var inputs = ["video_latent": targets.video, "audio_latent": targets.audio,
        "video_text": videoText, "audio_text": audioText,
        "audio_positions": MLXArray(g.audioPositions, [g.audioFrames,1])]
    var videoCondition: MLXVideoDenoiseCondition?
    if let layout = s.guideLayout {
        var references = [MLXArray]()
        if let msr = s.msr {
            let subject = try autoreleasepool {
                try msr.guide.encode(adapter: msr.adapter, checkpoint: s.videoVAE, ffmpeg: ffmpeg,
                    directory: output.deletingLastPathComponent()) { completed, total in
                        try event("msr_reference_encode", ["completed": completed, "total": total])
                    }
            }
            references.append(subject)
            try event("msr_reference_ready", msr.receipt)
        }
        if let cq = s.cqReceipt {
            references.append(cleanVideo)
            try event("cq_source_guide_ready", cq)
        }
        let prepared = try layout.prepare(generated: targets.video, references: references)
        inputs["video_latent"] = prepared.latent
        inputs["video_attention_templates"] = prepared.attentionTemplates
        inputs["video_positions"] = MLXArray(layout.positions, [layout.videoTokens,3])
        videoCondition = prepared.condition
    } else {
        inputs["video_positions"] = MLXArray(g.videoPositions, [g.videoTokens,3])
    }
    let model = try s.weights()
    let runner = try MLXSamplingRunner(configuration: s.config, maximumActivationBytes: s.transformerBudget,
        videoAttentionGroups: s.attentionGroups)
    var evaluations = 0
    try event("joint_sample_start", ["seed": seed, "video_tokens": s.config.videoTokens, "target_video_tokens": g.videoTokens,
        "audio_tokens": g.audioFrames, "attention": s.attention, "solver": "Euler", "eta": 0, "cfg": 1, "frozen_audio": false])
    var previous = Date()
    let result = try runner.evaluate(inputs, schedule: SamplingSchedule(sigmas: s.sigmas, eta: 0),
        videoConditioning: videoCondition, frozenAudio: false, fixedWeights: model.readFixed, blockWeights: model.readBlock,
        fixedAdapters: model.fixedAdapters, blockAdapters: model.blockAdapters,
        stageProgress: { step, block in
            if block.completedBlocks % 8 == 0 { try event("joint_block", ["step": step,"stage": block.stage,"block": block.completedBlocks]) }
        }, progress: { p in
            evaluations += 1
            let now = Date()
            try event("joint_update", ["step": p.completedSteps, "sigma": p.sigma, "next_sigma": p.nextSigma, "seconds": now.timeIntervalSince(previous)])
            previous = now
        })
    guard evaluations == 3, let video = result["video"], let audio = result["audio"],
          audio.shape == cleanAudio.shape, video.shape == [s.config.videoTokens,128] else { throw BenchmarkError.invalid("Incomplete joint trajectory") }
    var applied = [String: Any]()
    if let videoCondition {
        var offset = g.videoTokens
        func verifiedGuide(_ initial: [String: Any], count: Int) throws -> [String: Any] {
            let rows = offset..<(offset + count)
            let error = MLX.abs(video[rows] - videoCondition.clean[rows]).max().item(Float.self)
            guard error == 0 else { throw BenchmarkError.invalid("A frozen reference changed during refinement.") }
            offset += count
            return initial.merging(["applied_steps": evaluations, "encoded_reference_tokens": count,
                "terminal_reference_max_abs_error": error, "attention_group_rows": s.attentionGroups]) { _, new in new }
        }
        if let msr = s.msr {
            applied["msr"] = try verifiedGuide(msr.receipt, count: msr.guide.geometry.videoTokens)
        }
        if let cq = s.cqReceipt {
            applied["cq"] = try verifiedGuide(cq, count: g.videoTokens)
        }
    }
    let targetVideo = s.guideLayout == nil ? video : video[0..<g.videoTokens]
    try saveResult(["video": targetVideo.reshaped(s.videoShape), "audio": audio], at: output, metadata: s.bridge.metadata)
    return applied
}
