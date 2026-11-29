import Foundation
import AdapterRuntime
import TensorIO

public enum LTXAdapterCompatibility {
  public static func weightStack(_ adapters: [LoRAAdapter]) throws -> LoRAWeightStack {
    try LoRAWeightStack(adapters: adapters,plan: standardPlan)
  }

  /// First native qualification scope: dense standard 22B transformer adapters. Keep the
  /// 2.3 source family independent of the retired 2.3 generation engine. IC/MSR and
  /// other task adapters must use their own conditioning validator before execution.
  public static func standardPlan(file: SafeTensorFile, strength: Float) throws -> LoRAPlan {
    if let version = file.metadata["model_version"], !version.isEmpty {
      let parts = version.split(separator: ".")
      guard parts.count >= 2, let major = Int(parts[0]), let minor = Int(parts[1]),
            major > 2 || (major == 2 && minor >= 3) else {
        throw LTXError.invalid("LTX LoRA must declare version 2.3 or newer, or prove compatibility without version metadata.")
      }
    }
    guard !file.metadata.keys.contains(where: { $0.hasPrefix("reference_") }),
          file.metadata["adapter_family"].map({ $0 == "standard" }) ?? true else {
      throw LTXError.invalid("This LTX adapter requires a separately qualified conditioning task; ordinary LoRA application is not sufficient.")
    }
    return try LoRAPlan(file: file, strength: strength, targetShapes: targetShapes,
      normalize: normalize)
  }

  /// A task adapter needs both compatible matrices and a complete, typed
  /// conditioning signature. Never admit it through `standardPlan` alone.
  public static func unionControlPlan(file: SafeTensorFile, strength: Float) throws -> LoRAPlan {
    guard file.metadata["model_version"] == "2.3.0",
      file.metadata["reference_downscale_factor"] == "2",
      file.metadata["reference_temporal_scale_factor"].map({ $0 == "1" }) ?? true,
      file.metadata["reference_spatial_scale_factor"] == nil,
      file.metadata["adapter_family"].map({ $0 == "union_control" }) ?? true else {
      throw LTXError.invalid("Union Control needs the compatible LTX 2.3 IC-LoRA reference metadata.")
    }
    let plan = try LoRAPlan(file: file, strength: strength,
      targetShapes: targetShapes, normalize: normalize)
    let expected = Set((0..<48).flatMap { block in
      ["attn1.to_k", "attn1.to_out", "attn1.to_q", "attn1.to_v",
       "attn2.to_k", "attn2.to_out", "attn2.to_q", "attn2.to_v",
       "ff.proj_in", "ff.proj_out"].map { "transformer_blocks.\(block).\($0)" }
    })
    guard plan.pairs.count == 480, Set(plan.pairs.map(\.target)) == expected,
      plan.pairs.allSatisfy({ $0.rank == 64 }) else {
      throw LTXError.invalid("Union Control needs its complete 48-block, rank-64 task adapter.")
    }
    return plan
  }

  /// Ingredients uses a full-resolution static reference sheet. Its complete
  /// rank-128 signature is distinct from the half-resolution Union guide.
  public static func ingredientsPlan(file: SafeTensorFile, strength: Float) throws -> LoRAPlan {
    guard ["2.3", "2.3.0", "2.5", "2.5.0"].contains(file.metadata["model_version"] ?? ""),
      file.metadata["reference_downscale_factor"] == "1",
      file.metadata["reference_temporal_scale_factor"].map({ $0 == "1" }) ?? true,
      file.metadata["reference_spatial_scale_factor"] == nil,
      file.metadata["adapter_family"].map({ $0 == "ingredients_reference_sheet" }) ?? true else {
      throw LTXError.invalid("Ingredients needs compatible full-resolution LTX 2.3 or 2.5 reference metadata.")
    }
    let plan = try LoRAPlan(file: file, strength: strength,
      targetShapes: targetShapes, normalize: normalize)
    let expected = Set((0..<48).flatMap { block in
      ["attn1.to_k", "attn1.to_out", "attn1.to_q", "attn1.to_v",
       "attn2.to_k", "attn2.to_out", "attn2.to_q", "attn2.to_v",
       "ff.proj_in", "ff.proj_out"].map { "transformer_blocks.\(block).\($0)" }
    })
    guard plan.pairs.count == 480, Set(plan.pairs.map(\.target)) == expected,
      plan.pairs.allSatisfy({ $0.rank == 128 }) else {
      throw LTXError.invalid("Ingredients needs its complete 48-block, rank-128 task adapter.")
    }
    return plan
  }

  /// Motion Track and CrossView use rank 32 but different trained spatial grids.
  /// Complete projection signatures admit metadata-poor CrossView checkpoints.
  public static func icControlPlan(file: SafeTensorFile, strength: Float, family: String) throws -> LoRAPlan {
    if family == "refine_details" { return try refineDetailsPlan(file: file, strength: strength) }
    if family == "ingredients_reference_sheet" { return try ingredientsPlan(file:file,strength:strength) }
    if family == "union_control" { return try unionControlPlan(file:file,strength:strength) }
    guard ["motion_track","crossview_warp"].contains(family),
      file.metadata["reference_downscale_factor"] == (family == "motion_track" ? "2" : "1"),
      file.metadata["reference_temporal_scale_factor"].map({ $0 == "1" }) ?? true,
      file.metadata["reference_spatial_scale_factor"] == nil,
      file.metadata["adapter_family"].map({ $0 == family }) ?? true,
      file.metadata["weetodd_adapter_family"].map({ $0 == family }) ?? true else {
      throw LTXError.invalid("IC task family does not match its trained reference grid.")
    }
    if let version=file.metadata["model_version"],
      !["2.3","2.3.0","2.5","2.5.0"].contains(version) {
      throw LTXError.invalid("IC control requires compatible LTX 2.3 or 2.5 weights.")
    }
    let plan=try LoRAPlan(file:file,strength:strength,targetShapes:targetShapes,normalize:normalize)
    let expected=Set((0..<48).flatMap { block in
      ["attn1.to_k","attn1.to_out","attn1.to_q","attn1.to_v",
       "attn2.to_k","attn2.to_out","attn2.to_q","attn2.to_v",
       "ff.proj_in","ff.proj_out"].map { "transformer_blocks.\(block).\($0)" }
    })
    guard plan.pairs.count == 480,Set(plan.pairs.map(\.target)) == expected,
      plan.pairs.allSatisfy({ $0.rank == 32 }) else {
      throw LTXError.invalid("Motion Track and CrossView require their complete 48-block rank-32 task signature.")
    }
    return plan
  }

  /// Licon MSR uses the same 48-block rank-128 projection family as Ingredients,
  /// plus five learned Fourier-slot tensors. The slot tensors are loaded only
  /// while preparing references; ordinary LoRA application cannot use them.
  public static func msrPlan(file: SafeTensorFile, strength: Float) throws -> LoRAPlan {
    guard file.metadata["reference_slot_embedding_type"] == "fourier_mlp",
      file.metadata["reference_token_order"] == "prepend",
      file.metadata["reference_slot_time_offsets"] == "pic1_based_negative_time",
      file.metadata["reference_slot_embedding_num_frequencies"] == "16",
      file.metadata["reference_slot_embedding_hidden_dim"] == "256",
      file.metadata["reference_slot_embedding_dim"] == "128" else {
      throw LTXError.invalid("MSR needs its learned Fourier slots and prepended negative-time reference layout.")
    }
    let slotShapes:[String:[UInt64]]=[
      "frequencies":[16], "net.0.weight":[256,33], "net.0.bias":[256],
      "net.2.weight":[128,256], "net.2.bias":[128]]
    let prefixes=["diffusion_model.reference_slot_embedding.","reference_slot_embedding."]
    guard let prefix=prefixes.first(where: { prefix in
      slotShapes.allSatisfy { name,shape in
        guard let tensor=file.tensors[prefix+name] else { return false }
        return tensor.shape == shape && ["BF16","F16","F32"].contains(tensor.dtype)
      }
    }) else { throw LTXError.invalid("MSR learned-slot tensors are incomplete or incompatible.") }
    let audioEnabled=file.metadata["reference_audio_slot_embedding_enabled"]?.lowercased() == "true"
    var auxiliaries=Set(slotShapes.keys.map { prefix+$0 })
    if audioEnabled {
      try validateMSRAudioMetadata(file.metadata)
      guard let audioPrefix=["diffusion_model.reference_audio_slot_embedding.","reference_audio_slot_embedding."].first(where:{ p in
        slotShapes.allSatisfy { name,shape in
          file.tensors[p+name].map { $0.shape == shape && ["BF16","F16","F32"].contains($0.dtype) } ?? false
        }
      }) else { throw LTXError.invalid("MSR V2 audio-slot tensors are incomplete.") }
      auxiliaries.formUnion(slotShapes.keys.map { audioPrefix+$0 })
    }
    let plan=try LoRAPlan(file:file,strength:strength,targetShapes:targetShapes,
      normalize:normalize,auxiliaryTensors:auxiliaries)
    let expected=Set((0..<48).flatMap { block in
      ["attn1.to_k","attn1.to_out","attn1.to_q","attn1.to_v",
       "attn2.to_k","attn2.to_out","attn2.to_q","attn2.to_v",
       "ff.proj_in","ff.proj_out"].map { "transformer_blocks.\(block).\($0)" }
      + (audioEnabled ? ["audio_attn1.to_k","audio_attn1.to_out","audio_attn1.to_q","audio_attn1.to_v",
        "audio_attn2.to_k","audio_attn2.to_out","audio_attn2.to_q","audio_attn2.to_v",
        "audio_ff.proj_in","audio_ff.proj_out","video_to_audio_attn.to_k","video_to_audio_attn.to_out",
        "video_to_audio_attn.to_q","video_to_audio_attn.to_v"].map { "transformer_blocks.\(block).\($0)" } : [])
    })
    guard plan.pairs.count == (audioEnabled ? 1152 : 480),Set(plan.pairs.map(\.target)) == expected,
      plan.pairs.allSatisfy({ $0.rank == 128 }) else {
      throw LTXError.invalid("MSR needs the complete 48-block rank-128 task adapter.")
    }
    return plan
  }

  public static func validateMSRAudioMetadata(_ metadata:[String:String]) throws {
    let expected=["reference_audio_conditioning":"id_lora_clean_negative_rope",
      "reference_audio_token_order":"pic1_to_picN_then_target",
      "reference_audio_rope_layout":"absolute_image_slot_windows","reference_audio_overflow_mode":"truncate",
      "reference_audio_slot_embedding_type":"fourier_mlp","reference_audio_slot_embedding_num_frequencies":"16",
      "reference_audio_slot_embedding_hidden_dim":"256","reference_audio_slot_embedding_dim":"128",
      "trainable_cross_modal_direction":"video_to_audio"]
    guard expected.allSatisfy({ metadata[$0.key] == $0.value }),
      ["reference_slot_embedding_enabled","reference_audio_slot_embedding_enabled","reference_audio_sparse_slots"].allSatisfy({ metadata[$0]?.lowercased() == "true" }),
      Double(metadata["reference_audio_slot_duration_seconds"] ?? "") == 5,
      Double(metadata["reference_audio_end_margin_seconds"] ?? "") == 0.04 else {
      throw LTXError.invalid("MSR V2 requires its released sparse audio-slot metadata and 5-second windows.")
    }
  }

  /// Pixel-Spatial x2 is a stage-two DFR task adapter, not an ordinary LoRA.
  /// Its reference metadata and complete rank-32 projection set are required.
  public static func pixelSpatialDFRPlan(file: SafeTensorFile, strength: Float) throws -> LoRAPlan {
    guard file.metadata["model_version"] == "2.5",
      file.metadata["reference_downscale_factor"] == "2",
      file.metadata["reference_spatial_scale_factor"] == "2" else {
      throw LTXError.invalid("DFR needs the LTX 2.5 Pixel-Spatial x2 reference adapter.")
    }
    let plan = try LoRAPlan(file:file,strength:strength,targetShapes:targetShapes,normalize:normalize)
    let expected = Set((0..<48).flatMap { block in
      ["attn1.to_k","attn1.to_out","attn1.to_q","attn1.to_v",
       "attn2.to_k","attn2.to_out","attn2.to_q","attn2.to_v",
       "ff.proj_in","ff.proj_out"].map { "transformer_blocks.\(block).\($0)" }
    })
    guard plan.pairs.count == 480,Set(plan.pairs.map(\.target)) == expected,
      plan.pairs.allSatisfy({ $0.rank == 32 }) else {
      throw LTXError.invalid("DFR needs its complete 48-block rank-32 Pixel-Spatial adapter.")
    }
    return plan
  }

  public static func normalize(_ source: String) -> String? {
    if source.hasPrefix("lora_unet_") { return flattenedTargets[source] }
    var key = source
    let prefixes = ["base_model.model.model.diffusion_model.", "base_model.model.diffusion_model.",
      "base_model.model.transformer.", "base_model.model.", "model.diffusion_model.",
      "diffusion_model.", "transformer."]
    if let prefix = prefixes.first(where: key.hasPrefix) { key.removeFirst(prefix.count) }
    // Append a delimiter so replacement also handles an adapter stem with no .weight suffix.
    key += "."
    for (before, after) in [(".to_out.0.", ".to_out."),
      (".ff.net.0.proj.", ".ff.proj_in."), (".ff.net.2.", ".ff.proj_out."),
      (".audio_ff.net.0.proj.", ".audio_ff.proj_in."), (".audio_ff.net.2.", ".audio_ff.proj_out."),
      (".linear_1.", ".linear1."), (".linear_2.", ".linear2.")] {
      key = key.replacingOccurrences(of: before, with: after)
    }
    key.removeLast()
    return key
  }

  /// Flattened names retain underscores inside projection names. Resolve only
  /// aliases of known destinations rather than guessing underscore boundaries.
  private static let flattenedTargets: [String:String] = {
    var result:[String:String]=[:], ambiguous:Set<String>=[]
    for target in targetShapes.keys {
      var exported=target
      for (before,after) in [(".to_out", ".to_out.0"),
        (".audio_ff.proj_in", ".audio_ff.net.0.proj"),
        (".audio_ff.proj_out", ".audio_ff.net.2"),
        (".ff.proj_in", ".ff.net.0.proj"), (".ff.proj_out", ".ff.net.2"),
        (".linear1", ".linear_1"), (".linear2", ".linear_2")] {
        exported=exported.replacingOccurrences(of:before,with:after)
      }
      for name in [target,exported] {
        let alias="lora_unet_"+name.replacingOccurrences(of:".",with:"_")
        if let prior=result[alias],prior != target { ambiguous.insert(alias) }
        else { result[alias]=target }
      }
    }
    for alias in ambiguous { result.removeValue(forKey:alias) }
    return result
  }()

  public static let targetShapes: [String: [UInt64]] = {
    var result = blockTargetShapes
    // Dimensions verified against the released 2.5 22B transformer header. The
    // metadata version never bypasses shape validation, including older adapters.
    for (name, dim, outputs): (String, UInt64, UInt64) in [
      ("adaln_single", 4096, 9), ("audio_adaln_single", 2048, 9),
      ("prompt_adaln_single", 4096, 2), ("audio_prompt_adaln_single", 2048, 2),
      ("av_ca_a2v_gate_adaln_single", 4096, 1), ("av_ca_v2a_gate_adaln_single", 2048, 1),
      ("av_ca_video_scale_shift_adaln_single", 4096, 4), ("av_ca_audio_scale_shift_adaln_single", 2048, 4),
    ] {
      result[name + ".emb.timestep_embedder.linear1"] = [dim, 256]
      result[name + ".emb.timestep_embedder.linear2"] = [dim, dim]
      result[name + ".linear"] = [outputs * dim, dim]
    }
    result["patchify_proj"] = [4096, 128]; result["proj_out"] = [128, 4096]
    result["audio_patchify_proj"] = [2048, 128]; result["audio_proj_out"] = [128, 2048]
    return result
  }()

  public static let blockTargetShapes: [String: [UInt64]] = {
    var tails: [String: [UInt64]] = [:]
    for name in ["attn1", "attn2", "audio_attn1", "audio_attn2"] {
      let dimension: UInt64 = name.hasPrefix("audio_") ? 2048 : 4096
      for projection in ["to_q", "to_k", "to_v", "to_out"] {
        tails[name + "." + projection] = [dimension, dimension]
      }
      tails[name + ".to_gate_logits"] = [32, dimension]
    }
    for (name, shape): (String, [UInt64]) in [
      ("ff.proj_in", [16384, 4096]), ("ff.proj_out", [4096, 16384]),
      ("audio_ff.proj_in", [8192, 2048]), ("audio_ff.proj_out", [2048, 8192]),
      ("audio_to_video_attn.to_q", [2048, 4096]), ("audio_to_video_attn.to_k", [2048, 2048]),
      ("audio_to_video_attn.to_v", [2048, 2048]), ("audio_to_video_attn.to_out", [4096, 2048]),
      ("audio_to_video_attn.to_gate_logits", [32, 4096]),
      ("video_to_audio_attn.to_q", [2048, 2048]), ("video_to_audio_attn.to_k", [2048, 4096]),
      ("video_to_audio_attn.to_v", [2048, 4096]), ("video_to_audio_attn.to_out", [2048, 2048]),
      ("video_to_audio_attn.to_gate_logits", [32, 2048]),
    ] { tails[name] = shape }
    var result: [String: [UInt64]] = [:]
    for block in 0..<48 {
      for (name, shape) in tails { result["transformer_blocks.\(block).\(name)"] = shape }
    }
    return result
  }()
}
