import AdapterRuntime
import Foundation
import InferenceContracts
import LTX25Engine
import LTX25MLX
import MLX
import Metal

enum RefineDetailsIdentity {
    static let digest = "771a84f70e143af89867fc714ebbf7bd6edcaa4974c0360cba4a2d292a99f0e6"
    static let transformer = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"

    static func verify(adapter: URL, transformerRoot: URL) throws {
        let manifest = transformerRoot.appendingPathComponent("paged_manifest.json")
        guard let size = try manifest.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 1 << 20,
            let object = try JSONSerialization.jsonObject(with: Data(contentsOf: manifest)) as? [String: Any],
            object["source"] as? String == transformer, let metadata = object["metadata"] as? [String: Any],
            metadata["weetodd_baked_loras"] == nil || (metadata["weetodd_baked_loras"] as? [Any])?.isEmpty == true else {
            throw BenchmarkError.invalid("Refine Details requires unmerged Q8 pages of the released distilled LTX 2.5 transformer.")
        }
        guard try adapter.resourceValues(forKeys: [.fileSizeKey]).fileSize == 1_308_787_534 else {
            throw BenchmarkError.invalid("The Refine Details file differs from the published checkpoint size.")
        }
        do {
            try NativeMediaSource(path: adapter.path, sha256: digest).verify()
        } catch is CancellationError { throw CancellationError() }
        catch { throw BenchmarkError.invalid("Choose the official Lightricks Refine Details 1.0 checkpoint. Its full-file SHA-256 could not be verified.") }
    }
}

func runRefineDetails(settings s: Settings, pcm: URL, output: URL, preflight: Bool) throws -> [String: Any] {
    let request = s.request, root = s.root
    guard request.mode == .refineDetails, request.distillLoRA == nil, request.cq == nil, request.msr == nil else {
        throw BenchmarkError.invalid("The distilled Refine Details pass takes one detailAdapter and its source movie latent.")
    }
    let source = try s.component(request.latent, "latent")
    let recipe = try request.h3Recipe(at: root)
    let adapter = try s.component(request.detailAdapter, "detailAdapter")
    let transformer = try s.component(request.transformer, "transformer", directory: true)
    try RefineDetailsIdentity.verify(adapter: adapter, transformerRoot: transformer)
    let activationBudget = try MLXMovieMemoryPlan.activationCeiling(physicalMemory: ProcessInfo.processInfo.physicalMemory,
        recommendedWorkingSet: MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)
    let plan = try RefineDetailsPlan(geometry: s.geometry, activationBudget: activationBudget)
    let tile = try AVGeometry(width: plan.tileWidth * 32, height: plan.tileHeight * 32,
        frames: (plan.tileFrames - 1) * 8 + 1, fps: s.fps)
    let layout = try MLXReferenceVideoLayout(geometry: tile, strength: 1)
    let config = try AVBlockConfiguration(videoTokens: layout.videoTokens, audioTokens: 1, textTokens: 1024)
    let model = try MLXDenoiserWeights(root: transformer, configuration: config,
        adapters: [LoRAAdapter(path: adapter.path, strength: 1)], maximumActivationBytes: activationBudget,
        icControlFamilies: [adapter.path: "refine_details"])
    let denoiser = try MLXDenoiser(configuration: config, maximumActivationBytes: activationBudget)
    if plan.tOrigins.count > 1 {
        _ = try MLXVideoEncoder(checkpoint: s.videoVAE)
        _ = try MLXVideoEncodePlan(frames: tile.frames, width: s.width, height: s.height, maximumOwnedBufferBytes: s.rgbBudget)
    }
    try autoreleasepool {
        let text = try MLXTextEncoder(gemmaRoot: s.component(request.gemma, "gemma", directory: true),
            connectorURL: s.component(request.connector, "connector"))
        _ = try MLXTextEncodingPlan(promptTokens: text.tokenize(recipe.prompt).count, maximumOwnedBufferBytes: 6 << 30)
    }

    var receipt: [String: Any] = [
        "adapter": adapter.path, "adapter_sha256": RefineDetailsIdentity.digest, "adapter_strength": 1,
        "transformer_source": RefineDetailsIdentity.transformer, "source_latent": source.path,
        "source_seed": recipe.config.seed, "prompt": recipe.prompt, "cfg": 1, "solver": "Euler", "sigmas": plan.sigmas,
        "reference_downscale_factor": 1, "reference_strength": 1, "reference_denoise_mask": 0,
        "tile_width": tile.width, "tile_height": tile.height, "window_frames": tile.frames,
        "x_origins_latent": plan.xOrigins, "y_origins_latent": plan.yOrigins, "time_origins_latent": plan.tOrigins,
        "activation_ceiling_bytes": activationBudget, "source_visible_frames": s.frames, "source_padded_frames": s.geometry.frames,
        "guide_preparation": plan.tOrigins.count == 1 ? "whole_normalized_source_latent" : "fresh_causal_encoding_per_temporal_window",
        "fusion": "per_step_normalized_gaussian", "blend_variance": 0.05, "grid_cycle": 1,
        "shared_noise_fields": 1, "source_pcm": pcm.path, "audio_publication": "original_h3_pcm",
        "audio_conditioning": false, "transformer_modalities": ["video"],
        "expected_tile_forwards": plan.tiles.count * (plan.sigmas.count - 1)]
    try event("refine_details_admission", receipt)
    if preflight { return receipt }

    let videoText = try autoreleasepool {
        let encoder = try MLXTextEncoder(gemmaRoot: s.component(request.gemma, "gemma", directory: true),
            connectorURL: s.component(request.connector, "connector"))
        return try encoder.encode(prompt: recipe.prompt, maximumOwnedBufferBytes: 6 << 30).video
    }
    guard videoText.shape == [1024,4096], videoText.dtype == .float32, MLX.isFinite(videoText).all().item(Bool.self) else {
        throw BenchmarkError.invalid("Refine Details received invalid positive video conditioning.")
    }
    let guide = try tensor(source, key: "video", expected: s.videoShape)
    let windows = try refineDetailsGuides(guide: guide, plan: plan, settings: s, scratch: output.deletingLastPathComponent())
    let noise = MLXRandom.normal(s.videoShape, key: MLXRandom.key(recipe.config.seed))
    let positions = MLXArray(layout.positions, [layout.videoTokens,3])
    // Fixed-shape placeholders satisfy the shared engine ABI. Video-only mode
    // skips audio inputs, projections, cross-attention, and audio block weights.
    let unusedAudio = MLXArray.zeros([1,128])
    let unusedText = MLXArray.zeros([1024,2048])
    let unusedPositions = MLXArray.zeros([1,1])
    let schedule = try SamplingSchedule(sigmas: plan.sigmas, eta: 0)
    var forwards = 0
    let video = try plan.fuse(initial: noise) { step, region, crop in
        guard let window = windows[region.time.lowerBound] else { throw BenchmarkError.invalid("Missing causal guide window.") }
        let sourceRows = window[0..<tile.latentFrames,region.y,region.x].reshaped([tile.videoTokens,128])
        let target = crop.reshaped([tile.videoTokens,128])
        let prepared = try layout.prepare(generated: target, reference: sourceRows)
        let inputs = ["video_latent": prepared.latent, "audio_latent": unusedAudio,
            "video_text": videoText, "audio_text": unusedText, "video_positions": positions, "audio_positions": unusedPositions]
        let sigma = Float(plan.sigmas[step])
        let result = try denoiser.evaluate(inputs, sigma: sigma, videoDenoiseMask: prepared.condition.mask,
            fixedWeights: model.readFixed, blockWeights: model.readBlock, fixedAdapters: model.fixedAdapters,
            blockAdapters: model.blockAdapters, perturbation: .init(videoOnly: true))
        guard Set(result.keys) == ["video"], let velocity = result["video"], velocity.shape == [layout.videoTokens,128],
            MLX.abs(prepared.latent[tile.videoTokens..<layout.videoTokens] - sourceRows).max().item(Float.self) == 0 else {
            throw BenchmarkError.invalid("Refine Details returned an unexpected modality or altered its clean source guide.")
        }
        // Per-token sigma is zero on the immutable guide and the schedule
        // value on target rows. Only target predictions enter Euler fusion.
        let clean = target - sigma * velocity[0..<tile.videoTokens]
        let euler = schedule.steps[step]
        forwards += 1
        try event("refine_details_tile", ["step": step + 1, "forward": forwards, "t": region.time.lowerBound,
            "y": region.y.lowerBound, "x": region.x.lowerBound, "expected": plan.tiles.count * schedule.steps.count])
        return (target * euler.sampleScale + clean * euler.predictionScale).reshaped(crop.shape)
    }
    guard forwards == plan.tiles.count * schedule.steps.count else { throw BenchmarkError.invalid("Incomplete Refine Details trajectory.") }
    try saveResult(["video": video], at: output, metadata: s.bridge.metadata)
    receipt["completed_tile_forwards"] = forwards
    receipt["max_input_guide_error"] = 0
    return receipt
}
