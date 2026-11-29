import Foundation
import InferenceContracts

public struct NativeModelScanResult {
  public let candidates: [String: [String]]
  public let warnings: [String]
}

/// Weight-free setup for the Swift audiovisual workers. Specialized DFR presets
/// retain explicit adapter contracts and are preflighted by the shared worker.
public enum NativeModelSetup {
  public static let engines: Set<String> = ["h3", "ltx25"]

  public static func libraryAdapter(at url: URL, modelHint: LoRAModel? = nil)
    -> (kind: LTXLibraryAdapterKind, model: LoRAModel, requirements: String, supportsVoiceReferences: Bool)? {
    guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
      let tensors = try? NativeModelInspector.header(url),
      let metadata = tensors["__metadata__"] as? [String: String] else { return nil }
    let model: LoRAModel?
    do { model = try NativeLoRAInspection.model(metadata, hint: modelHint) }
    catch { return nil }
    guard model != .h3 else { return nil }
    for kind in [LTXLibraryAdapterKind.distilledRefinement, .dfr, .msr, .ingredients, .union, .motionTrack, .crossview] {
      if (try? NativeModelInspector.matches(url, key: kind.componentKey, engine: "ltx25", task: "t2v", inspectedHeader: tensors)) == true {
        let requirements = kind == .msr && metadata["reference_audio_slot_embedding_enabled"] != "True"
          ? "Requires appearance references and the MSR component setup. This adapter supports images."
          : kind.requirements
        return (kind, model ?? .ltx25, requirements,
          kind == .msr && metadata["reference_audio_slot_embedding_enabled"] == "True")
      }
    }
    return nil
  }

  public static func adapterBinding(at url: URL, kind: LTXLibraryAdapterKind) throws -> LTX25AdapterBinding {
    let source = url.standardizedFileURL.resolvingSymlinksInPath()
    guard let adapter = libraryAdapter(at: source), adapter.kind == kind else {
      throw StudioError.invalid("The selected \(kind.label) file is missing or incompatible. Refresh the LoRA library and select a compatible adapter.")
    }
    let binding = LTX25AdapterBinding(kind: kind, path: source.path,
      supportsVoiceReferences: adapter.supportsVoiceReferences)
    try binding.validate()
    return binding
  }

  /// Seed adapter setup from compatible installed bindings, preserving paths in place.
  public static func linkedSelection(preset: ModelSetupPreset, profilesDirectory: String,
    adapterPath: String, componentKey: String) throws -> [String: String] {
    guard preset.engine == "ltx25", catalog().contains(where: { $0.id == preset.id }),
      preset.components.contains(where: { $0.key == componentKey }) else {
      throw StudioError.invalid("Choose a supported native adapter setup.")
    }
    let sources = try NativeLTXPreparation.componentSources(directory: profilesDirectory)
    var selected: [String: String] = [:]
    for field in preset.components {
      try Task.checkCancellation()
      let paths = field.key == componentKey ? [adapterPath] : sources.compactMap { source -> String? in
        let components = source.recipe["components"] as? [String: Any] ?? [:]
        return (components[field.key] ?? (field.key == "dev_transformer_path" ? components["transformer_path"] : nil)
          ?? (source.recipe["config"] as? [String: Any])?[field.key]) as? String
      }
      selected[field.key] = paths.first { path in
        guard path.hasPrefix("/") else { return false }
        let url = URL(fileURLWithPath: path)
        if ["transformer_path", "dev_transformer_path"].contains(field.key) {
          return matchesLTX25Transformer(url, dev: field.key == "dev_transformer_path")
        }
        return matchesLTX25Component(url, key: field.key)
      }
    }
    return selected
  }

  static func matchesLTX25Component(_ url: URL, key: String) -> Bool {
    guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey]),
      values.isRegularFile == true || values.isDirectory == true else { return false }
    return (try? NativeModelInspector.matches(url, key: key, engine: "ltx25", task: "t2v")) == true
  }

  /// Distinguish training variants using checkpoint provenance, never folder names.
  static func matchesLTX25Transformer(_ url: URL, dev: Bool) -> Bool {
    if dev {
      return (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        && matchesLTX25Component(url, key: "dev_transformer_path")
    }
    guard matchesLTX25Component(url, key: "transformer_path") else { return false }
    if (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
      guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.appendingPathComponent("paged_manifest.json").path),
        (attributes[.size] as? NSNumber)?.intValue ?? Int.max <= 2 * 1024 * 1024,
        let bytes = try? Data(contentsOf: url.appendingPathComponent("paged_manifest.json")),
        let manifest = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any] else { return false }
      return manifest["source"] as? String == "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
    }
    return url.lastPathComponent == "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
  }

  /// The download path shares discovery's raw Dev admission; page conversion
  /// and the shared worker retain their stricter complete-source validation.
  static func validateDevSource(at url: URL) throws {
    guard try NativeModelInspector.matches(url, key: "dev_transformer_path", engine: "ltx25", task: "t2v") else {
      throw StudioError.invalid("The downloaded Dev source is incompatible with native Q8 page preparation.")
    }
  }
  static func validateDistilledAdapter(at url: URL) throws {
    guard try NativeModelInspector.matches(url, key: "distilled_lora_path", engine: "ltx25", task: "t2v") else {
      throw StudioError.invalid("The downloaded distillation adapter is incompatible with native guided refinement.")
    }
  }

  /// Inspect bounded headers and manifests in user-selected folders. This never
  /// reads tensor payloads, copies weights, or starts the optional Python runtime.
  /// The worker still validates the selected complete stack before generation.
  public static func scan(presetID: String, roots: [String]) throws -> NativeModelScanResult {
    guard let preset = catalog().first(where: { $0.id == presetID }), !roots.isEmpty else {
      throw StudioError.invalid("Choose a native preset and at least one model folder.")
    }
    let fm = FileManager.default
    var candidates = Dictionary(uniqueKeysWithValues: preset.components.map { ($0.key, [String]()) })
    var warnings: [String] = []
    var seen: Set<String> = []
    var pending = roots.reversed().map { URL(fileURLWithPath: $0) }
    var inspected = 0
    while let next = pending.popLast() {
      try Task.checkCancellation()
      inspected += 1
      if inspected > 20_000 {
        warnings.append("Scan entry limit reached. Choose a smaller model folder.")
        break
      }
      let url = next.standardizedFileURL.resolvingSymlinksInPath()
      guard seen.insert(url.path).inserted else { continue }
      var directory: ObjCBool = false
      guard fm.fileExists(atPath: url.path, isDirectory: &directory) else {
        if roots.contains(next.path) { warnings.append("Model folder is unavailable: \(next.path)") }
        continue
      }
      let kind = directory.boolValue ? "directory" : "file"
      if kind == "directory" || ["safetensors","json"].contains(url.pathExtension) {
        for component in preset.components where (component.accepts ?? [component.kind]).contains(kind) {
          if (try? NativeModelInspector.matches(url, key: component.key,
            engine: preset.engine, task: preset.task)) == true {
            candidates[component.key, default: []].append(url.path)
          }
        }
      }
      guard directory.boolValue else { continue }
      let children = (try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil,
        options: [.skipsHiddenFiles])) ?? []
      for child in children.sorted(by: { $0.path > $1.path }) {
        if [".git", ".cache", "pages"].contains(child.lastPathComponent) ||
          child.lastPathComponent.hasPrefix("._") { continue }
        pending.append(child)
      }
    }
    for component in preset.components {
      let matches = Array(Set(candidates[component.key, default: []])).sorted()
      candidates[component.key] = matches
      if matches.isEmpty { warnings.append("No compatible \(component.label) found. Import it directly if installed elsewhere.") }
      else if matches.count > 1 { warnings.append("Multiple candidates for \(component.label); choose the intended component.") }
    }
    warnings.append("Discovery checks headers and manifests. Worker preflight validates the selected stack.")
    return NativeModelScanResult(candidates: candidates, warnings: warnings)
  }

  public static func catalog() -> [ModelSetupPreset] {
    func component(_ key: String, _ label: String, _ accepts: [String], importOnly: Bool? = nil) -> ModelSetupComponent {
      ModelSetupComponent(key: key, label: label, kind: accepts[0], accepts: accepts, importOnly: importOnly)
    }
    let h3 = [
      component("checkpoint", "H3 task manifest", ["directory"]),
      component("transformer", "H3 Comfy INT8 or compatible direct transformer", ["file"]),
      component("text_encoder", "Qwen3-VL text encoder pages", ["directory"]),
      component("processor", "Qwen3-VL processor", ["directory"]),
      component("tokenizer", "Qwen tokenizer", ["directory", "file"]),
      component("video_vae", "H3 video VAE", ["file"]),
      component("audio_vae", "H3 folded-weight audio VAE", ["file"]),
    ]
    let ltx = [
      component("transformer_path", "LTX 2.5 distilled transformer", ["directory", "file"]),
      component("text_encoder_path", "LTX 2.5 Gemma 4 pack", ["directory", "file"]),
      component("video_vae_path", "LTX 2.5 video VAE", ["file"]),
      component("audio_vae_path", "LTX 2.5 audio VAE and vocoder", ["file"]),
      component("spatial_upscaler_path", "LTX spatial latent upscaler", ["file"]),
    ]
    let ordinary = [("h3", "MiniMax H3", h3), ("ltx25", "LTX 2.5", ltx)].flatMap { engine, title, fields in
      (engine == "h3" ? [("text", "t2v", "Text to video"),
        ("image", "fflf", "Image to video"), ("reference", "ref2va", "Reference to video")]
        : [("text", "t2v", "Text to video"), ("image", "fflf", "Image to video")])
        .map { suffix, task, label in
          ModelSetupPreset(id: "swift-\(engine)-\(suffix)", name: "\(title) · \(label) · Swift",
            engine: engine, task: task,
            description: "Reuse installed components in place. Text-only setup runs Swift worker preflight now; image and reference tasks run it after clip media is attached.",
            components: fields + (engine == "h3" && task != "t2v"
              ? [component("vision_encoder","Qwen3-VL vision tower",["file","directory"])] : []))
        }
    }
    let guided = LTX25GuidanceMode.allCases.map { mode in
      ModelSetupPreset(id: "swift-ltx25-" + mode.rawValue,
        name: "LTX 2.5 · " + mode.label + " · Swift", engine: "ltx25", task: "t2v",
        description: "Experimental Dev guidance with negative prompts. Reuse an unmerged Dev Q8 paged pack or prepare native pages from the official raw Dev checkpoint, plus the rank-450 distilled refinement adapter. Quality and performance are unqualified; clips require explicit experimental opt-in.",
        components: [component("dev_transformer_path", "Unmerged LTX 2.5 Dev Q8 pages or raw BF16 source", ["directory","file"])]
          + ltx.filter { $0.key != "transformer_path" }
          + [component("distilled_lora_path", "Official LTX 2.5 distilled refinement adapter", ["file"])])
    }
    let automaticDuration = ([ordinary.first { $0.id == "swift-ltx25-text" }!]+guided).map { base in
      let mode = String(base.id.dropFirst("swift-ltx25-".count))
      return ModelSetupPreset(id: "swift-ltx25-auto-duration"+(mode == "text" ? "" : "-"+mode),
        name: base.name+" · Automatic duration head", engine: "ltx25", task: "t2v",
        description: "Link the optional LTX 2.5 duration head in place. Manual timing stays the default; clips must explicitly enable experimental automatic timing. Only ordinary one-shot text/image/first-last tasks are supported.",
        components:base.components+[component("duration_head_path","LTX 2.5 BF16 duration head",["file"])])
    }
    let detail = component("dfr_detailing_lora_path", "Pixel-Spatial x2 DFR adapter", ["file"])
    let temporal = component("dfr_temporal_upsampler_path", "LTX temporal x2 latent upscaler", ["file"])
    let dfr = (0...2).map { rounds in
      ModelSetupPreset(id: rounds == 0 ? "swift-ltx25-dfr-spatial" : "swift-ltx25-dfr-temporal-\(rounds)",
        name: rounds == 0 ? "LTX 2.5 · DFR spatial · Swift" : "LTX 2.5 · DFR + \(rounds) temporal round\(rounds == 1 ? "" : "s") · Swift",
        engine: "ltx25", task: "t2v",
        description: "Reuse installed DFR components in place. Swift worker preflight checks the full adapter stack before creating this profile.",
        components: ltx + [detail] + (rounds == 0 ? [] : [temporal]))
    }
    let references=[("msr","ref2va","MSR images / V2 voices","msr_lora_path","MSR learned-slot adapter"),
      ("ingredients","control","Ingredients sheet","ingredients_lora_path","Ingredients adapter")].map {
      family,task,label,key,adapter in
      ModelSetupPreset(id:"swift-ltx25-"+family,name:"LTX 2.5 · "+label+" · Swift",engine:"ltx25",task:task,
        description: family == "ingredients"
          ? "Experimental single-stage reference-sheet generation. LTX 2.5 adapters start at strength 1.0 and their trained 768 by 448 canvas; legacy LTX 2.3 adapters retain strength 1.2 and their existing canvas. Attach a described sheet and prepare the clip for Swift worker preflight."
          : "Experimental single-stage reference generation. Link installed components, attach described images and prepare the clip for Swift worker preflight. Identity and audio quality remain under qualification.",
        components:ltx.filter { $0.key != "spatial_upscaler_path" }+[component(key,adapter,["file"])])
    }
    let union=ModelSetupPreset(id:"swift-ltx25-union",name:"LTX 2.5 · Union Control · Swift",engine:"ltx25",task:"control",
      description:"Experimental two-stage control generation. Attach one preprocessed Canny, depth or pose movie. Studio freezes a quarter-canvas RGB guide; the Union adapter is active only in stage one.",
      components:ltx+[component("union_lora_path","LTX 2.3 Union rank-64 adapter",["file"])])
    let controls = [("motion-track", "Motion Track", "motion_track_lora_path", "Motion Track rank-32 adapter"),
      ("crossview", "CrossView", "crossview_lora_path", "CrossView v2 rank-32 adapter")].map {
      family, label, key, adapter in
      ModelSetupPreset(id: "swift-ltx25-" + family, name: "LTX 2.5 · " + label + " · Swift",
        engine: "ltx25", task: "control",
        description: family == "motion-track"
          ? "Experimental two-stage control generation. Attach one movie with drawn or tracked trajectories. The Motion Track adapter is active only in stage one."
          : "Experimental two-stage view generation. Attach an already prepared depth-warp movie and its source movie in that order. The CrossView adapter is active only in stage one.",
        components: ltx + [component(key, adapter, ["file"])])
    }
    let crossviewIngredients = ModelSetupPreset(id: "swift-ltx25-crossview-ingredients",
      name: "LTX 2.5 · CrossView + Ingredients · Swift", engine: "ltx25", task: "control",
      description: "Experimental two-stage generation using a prepared depth warp, its source movie and a complete Ingredients reference sheet fitted with black padding. Both compatible adapters are active in stage one; the refinement uses a clean transformer.",
      components: ltx + [component("crossview_lora_path", "CrossView v2 rank-32 adapter", ["file"]),
        component("ingredients_lora_path", "Ingredients adapter", ["file"])])
    let h3Fun = ModelSetupPreset(id: "swift-h3-fun-control", name: "MiniMax H3 · Fun Union Control · Swift",
      engine: "h3", task: "control",
      description: "Experimental generation using one prepared Canny, depth, HED, MLSD or pose movie. Choose the original full-width five- or ten-block Fun branch and a compatible full-width H3 transformer. Turbo LoRAs cannot be combined with this control route.",
      components: h3 + [component("fun_controlnet", "H3 Fun Union full-width control branch", ["file"])])
    let vdn=ModelSetupPreset(id:"swift-h3-vdn8",name:"MiniMax H3 · VDN 8-step · Swift",engine:"h3",task:"t2v",
      description:"Experimental eight-evaluation text-to-video. Reuse the original pruned H3 pages, installed released VDN stage and SiLU input grid. Both required adapters run at strength 1. References, continuity and extra LoRAs are unavailable. Worker preflight validates the full stack before saving.",
      components:h3.filter { $0.key != "transformer" } + [
        component("vdn_transformer","Original pruned H3 Q8 pages",["directory"],importOnly:true),
        component("vdn_stage","VDN stage-dmd-step-250 folder",["directory"],importOnly:true),
        component("vdn_input_grid","Original-width H3 SiLU timestep grid",["file"],importOnly:true)])
    let vdn50=ModelSetupPreset(id:"swift-h3-vdn50",name:"MiniMax H3 · VDN 50-step · Swift",engine:"h3",task:"t2v",
      description:"Experimental fifty-evaluation text-to-video with the released standard VDN adapter and stage-b-step-2000. Reuse installed H3 Q8 pages. References, continuity and extra LoRAs are unavailable; the worker validates the complete stack.",
      components:h3.filter { $0.key != "transformer" } + [
        component("vdn_transformer","Original pruned H3 Q8 pages",["directory"],importOnly:true),
        component("vdn_stage","VDN stage-b-step-2000 folder",["directory"],importOnly:true)])
    let fast = [("dense","dense-v1"),("vsa","vsa-v1")].map { label,variant in
      ModelSetupPreset(id:"swift-h3-fast-"+label,name:"MiniMax H3 · FastH3 "+label.uppercased()+" · Swift",engine:"h3",task:"t2v",
        description:"Experimental Preview v1 text-to-audiovisual generation with four Euler evaluations. Reuse existing affine Q8 pages in place. No extra LoRAs, reference inputs or continuity; the worker validates the named trained checkpoint.",
        components:h3.filter { $0.key != "transformer" } + [
          component("fast_"+label+"_transformer","FastH3 "+variant+" Q8 pages",["directory"],importOnly:true)])
    }
    let omni = ModelSetupPreset(id:NativeH3OmniProfile.presetID,
      name:"MiniMax H3 · FastH3 Omni · 8 evaluations · Experimental Swift",engine:"h3",task:"ref2va",
      description:NativeH3OmniProfile.requirements + " Link the pinned ddalcu affine Q8 transformer and separate official FastVideo contract. Reuse compatible Qwen/vision, tokenizer and original VAEs in place. Model weights retain the MiniMax H3 Community License; the official MLX kit has no weights.",
      components:h3.filter { !["checkpoint","transformer","processor"].contains($0.key) } + [
        component("omni_transformer","Pinned FastH3 Omni affine Q8 transformer",["file"]),
        component("omni_contract","Pinned official fastvideo_inference.json contract",["file"]),
        component("vision_encoder","Compatible Qwen3-VL vision source",["file","directory"])])
    let projected = ModelSetupPreset(id: "swift-h3-plato-text", name: "MiniMax H3 · Projected Qwen3.5-4B · Text to video",
      engine: "h3", task: "t2v", description: "Link the installed 4-bit donor, qualified H3 projection key and first-token sink for experimental text-only generation.",
      components: h3.filter { !["text_encoder", "tokenizer", "processor"].contains($0.key) } + [
        component("plato_donor", "Qwen3.5-4B MLX 4-bit donor folder", ["directory"], importOnly: true),
        component("plato_key", "H3 Qwen3.5-4B projection key", ["file"], importOnly: true),
        component("plato_sink", "H3 first-token sink", ["file"], importOnly: true)])
    return ordinary + [projected,h3Fun,vdn,vdn50,omni] + fast + dfr + references + [union] + controls + [crossviewIngredients] + guided + automaticDuration
  }

  public static func recipe(preset: ModelSetupPreset, selected: [String: String],
    memoryMode: ModelSetupMemoryMode, platoTargetTokenizer: String? = nil) throws -> [String: Any] {
    guard catalog().contains(where: { $0.id == preset.id }),
      Set(selected.keys) == Set(preset.components.map(\.key)) else {
      throw StudioError.invalid("Choose one component for every native setup field.")
    }
    let manager = FileManager.default
    var components: [String: Any] = [:]
    for field in preset.components {
      guard let raw = selected[field.key], !raw.isEmpty, raw.hasPrefix("/"), !raw.utf8.contains(0) else {
        throw StudioError.invalid("Select an absolute path for \(field.label).")
      }
      let path = URL(fileURLWithPath: raw).standardizedFileURL.resolvingSymlinksInPath().path
      var directory: ObjCBool = false
      guard manager.fileExists(atPath: path, isDirectory: &directory),
        (field.accepts ?? [field.kind]).contains(directory.boolValue ? "directory" : "file") else {
        throw StudioError.invalid("\(field.label) is missing or has the wrong file type.")
      }
      if preset.engine == "h3",field.key == "tokenizer",directory.boolValue {
        let tokenizer=URL(fileURLWithPath:path).appendingPathComponent("tokenizer.json").resolvingSymlinksInPath()
        let info=try? tokenizer.resourceValues(forKeys:[.isRegularFileKey,.fileSizeKey])
        guard info?.isRegularFile == true,let size=info?.fileSize,size>0,size<=32*1024*1024 else {
          throw StudioError.invalid("Choose a Qwen tokenizer folder containing a regular tokenizer.json under 32 MiB.")
        }
        components[field.key]=tokenizer.path
      } else { components[field.key] = path }
    }
    let lowMemory = memoryMode == .lowerMemory ||
      (memoryMode == .automatic && ProcessInfo.processInfo.physicalMemory <= 64 * 1_073_741_824)
    var config: [String: Any]
    if preset.engine == "h3" {
      components["task"] = ["t2v": "t2va", "fflf": "fl2va", "ref2va": "ref2va", "control": "t2va"][preset.task]!
      config = ["width": 384, "height": 256, "duration_seconds": 2.5,
        "steps": 20, "seed": 0, "drop_adaln": true, "resolution_mode": "custom",
        "memory_mode": lowMemory ? "low_memory_bf16" : "normal",
        "projection_backend": "mlx", "sampling_method": "euler"]
    } else {
      config = ["pipeline_mode": "distilled", "width": 768, "height": 512,
        "duration_seconds": 5.0, "frame_rate": 24.0, "seed": 0,
        "stage1_steps": 8, "stage2_steps": 3, "low_memory": true,
        "low_ram_streaming": false]
      let modeID = preset.id.replacingOccurrences(of:"swift-ltx25-auto-duration-",with:"swift-ltx25-")
      if let mode = LTX25GuidanceMode(rawValue: String(modeID.dropFirst("swift-ltx25-".count))) {
        guard let dev = components.removeValue(forKey: "dev_transformer_path") as? String,
          (try? URL(fileURLWithPath:dev).resourceValues(forKeys:[.isDirectoryKey]).isDirectory) == true,
          (try? NativeModelInspector.matches(URL(fileURLWithPath: dev), key: "dev_transformer_path", engine: "ltx25", task: "t2v")) == true,
          let adapter = components["distilled_lora_path"] as? String,
          (try? NativeModelInspector.matches(URL(fileURLWithPath: adapter), key: "distilled_lora_path", engine: "ltx25", task: "t2v")) == true else {
          throw StudioError.invalid("Choose an unmerged compatible Dev paged pack and the official distilled refinement adapter.")
        }
        components["transformer_path"] = dev
        config["pipeline_mode"] = mode.rawValue
        config["stage1_steps"] = mode == .guided ? 30 : 15
        config["stage1_sampler"] = mode == .guided ? "euler_guided" : "res_2s_guided"
        config["stage2_sampler"] = "euler"
        config["video_cfg_scale"] = 3.0; config["audio_cfg_scale"] = 7.0
        config["stg_scale"] = mode == .guided ? 1.0 : 0.0
        config["video_rescale_scale"] = mode == .guided ? 0.7 : 0.45
        config["audio_rescale_scale"] = mode == .guided ? 0.7 : 1.0
        config["modality_scale"] = 3.0; config["stg_blocks"] = mode == .guided ? [28] : []
        config["negative_prompt"] = ""
      }
      if let head = components["duration_head_path"] as? String {
        components["duration_head_header_sha256"] = try NativeLTXAutomaticDuration.validateHead(at:URL(fileURLWithPath:head))
      }
      let controlKeys: [String: [String]] = [
        "swift-ltx25-union": ["union_lora_path"],
        "swift-ltx25-motion-track": ["motion_track_lora_path"],
        "swift-ltx25-crossview": ["crossview_lora_path"],
        "swift-ltx25-crossview-ingredients": ["crossview_lora_path", "ingredients_lora_path"]]
      if let keys = controlKeys[preset.id] {
        let adapters = try keys.map { key -> [Any] in
          guard let adapter = components.removeValue(forKey: key) as? String else {
            throw StudioError.invalid("Choose every dedicated control adapter.")
          }
          return [adapter, 1.0]
        }
        components["ic_loras"] = adapters; config["ic_lora_single_stage"] = false
      }
      if ["swift-ltx25-msr","swift-ltx25-ingredients"].contains(preset.id) {
        let msr=preset.id == "swift-ltx25-msr",key=msr ? "msr_lora_path" : "ingredients_lora_path"
        guard let adapter=components[key] as? String else { throw StudioError.invalid("Choose the dedicated reference adapter.") }
        if !msr { components.removeValue(forKey:key) }
        let strength:Double
        if msr { strength=1.0 }
        else {
          let defaults=NativeModelInspector.ingredientsDefaults(URL(fileURLWithPath:adapter))
          strength=defaults.strength
          config["width"]=defaults.width;config["height"]=defaults.height
        }
        components["ic_loras"]=[[adapter,strength]];components["spatial_upscaler_path"]=""
        if msr { components["msr_lora_strength"]=strength }
        config["ic_lora_single_stage"]=true
      }
      if preset.id.hasPrefix("swift-ltx25-dfr-") {
        let rounds = preset.id == "swift-ltx25-dfr-spatial" ? 0
          : preset.id == "swift-ltx25-dfr-temporal-1" ? 1 : 2
        guard let detail = components.removeValue(forKey: "dfr_detailing_lora_path") as? String else {
          throw StudioError.invalid("Choose the Pixel-Spatial x2 DFR adapter.")
        }
        let temporal = components.removeValue(forKey: "dfr_temporal_upsampler_path") as? String ?? ""
        config["width"] = 512; config["height"] = 256; config["duration_seconds"] = 2.0
        config["dfr_enabled"] = true
        config["dfr_detailing_lora_path"] = detail
        config["dfr_detailing_lora_strength"] = 0.5
        config["dfr_temporal_rounds"] = rounds
        config["dfr_temporal_upsampler_path"] = temporal
      }
    }
    var conditioning: [String: Any] = ["version": 1, "task": preset.task,
      "inputs": [], "audio_policy": "generated"]
    let controlFamilies = ["swift-ltx25-motion-track": "motion_track",
      "swift-ltx25-crossview": "crossview_warp", "swift-ltx25-crossview-ingredients": "crossview_ingredients"]
    if let family = controlFamilies[preset.id] { conditioning["control_family"] = family }
    if preset.id == NativeH3OmniProfile.presetID {
      let source=components.removeValue(forKey:"omni_transformer") as! String
      let contract=components.removeValue(forKey:"omni_contract") as! String
      let file=NativeModelDownloadFile(repo:"ddalcu/FastH3-Omni-MLX-Serve-8bit",revision:"3277ecd1f31f46037f8d51e4882d24139be8d112",filename:"transformer.safetensors",size:NativeH3OmniProfile.sourceBytes,sha256:NativeH3OmniProfile.sourceSHA256,target:"transformer.safetensors",provider:nil)
      guard try NativeModelDownloads.verified(URL(fileURLWithPath:source),file:file),
        try NativeModelInspector.matches(URL(fileURLWithPath:contract),key:"omni_contract",engine:"h3",task:"ref2va") else {
        throw StudioError.invalid("FastH3 Omni source or official contract checksum differs from the pinned release. Link the matching installed files.")
      }
      components["transformer"]=source
      config["steps"]=9;config["width"]=768;config["height"]=512;config["duration_seconds"]=5.0
      let recipe:[String:Any] = ["format":"weetodd-headless-v2","engine":"h3","candidate":preset.id,
        "components":components,"config":config,"prompt":"A continuous scene with synchronized sound.","conditioning":conditioning,
        "fasth3_omni":["version":1,"contract_path":contract,"contract_sha256":NativeH3OmniProfile.contractSHA256]]
      _=try NativeH3OmniProfile.ordinary(recipe)
      return recipe
    }
    if preset.id.hasPrefix("swift-h3-fast-") {
      let sparse = preset.id == "swift-h3-fast-vsa"
      components["transformer"] = components.removeValue(forKey:sparse ? "fast_vsa_transformer":"fast_dense_transformer")
      config["steps"] = 5;config["width"] = 672;config["height"] = 384;config["duration_seconds"] = 5.0
      return ["format":"weetodd-headless-v2","engine":"h3","candidate":preset.id,
        "components":components,"config":config,"fasth3":["variant":sparse ? "vsa-v1":"dense-v1"],
        "prompt":"A continuous scene with synchronized sound.","conditioning":conditioning]
    }
    if ["swift-h3-vdn8","swift-h3-vdn50"].contains(preset.id) {
      let turbo=preset.id=="swift-h3-vdn8",points=preset.id=="swift-h3-vdn8" ? 9:51
      let stageName=turbo ? "stage-dmd-step-250":"stage-b-step-2000"
      let stage=URL(fileURLWithPath:components.removeValue(forKey:"vdn_stage") as! String)
      guard stage.lastPathComponent==stageName else {
        throw StudioError.invalid("Choose the released \(stageName) VDN folder for this preset.")
      }
      let grid=components.removeValue(forKey:"vdn_input_grid") as? String
      components["transformer"]=components.removeValue(forKey:"vdn_transformer")
      let paths=[stage.appendingPathComponent("adapters/default/adapter_model.safetensors").path,
        stage.appendingPathComponent("adapters/turbo/adapter_model.safetensors").path]
      config["steps"]=points;config["width"]=672;config["height"]=384;config["duration_seconds"]=5.0
      let fields:[String:Any]=["repository":stage.deletingLastPathComponent().path,"checkpoint":stage.path,
        "model_spec":stage.appendingPathComponent("model_spec.json").path,
        "linear_branch":stage.appendingPathComponent("linear_branch/model.safetensors").path,
        "default_adapter":paths[0],"turbo_adapter":turbo ? paths[1] as Any:NSNull(),"schedule_points":points,
        "stage":stageName,"inference_backend":"verified"]
      let adapters:[[String:Any]]=Array(paths.prefix(turbo ? 2:1)).enumerated().map { index,path in
        ["path":path,"strength":1.0,"profile":index==0 ? "standard":"turbo","qkv_layout":"contiguous_qkv",
         "start_after_evaluations":0,"adaln_input_grid":index==1 ? grid! as Any:NSNull()]
      }
      return ["format":"weetodd-headless-v2","engine":"h3","candidate":preset.id,
        "components":components,"config":config,"vdn":fields,"loras":["version":1,"adapters":adapters],
        "prompt":"A continuous scene with synchronized sound.","conditioning":conditioning]
    }
    var projected: [String: String]?
    if preset.id == "swift-h3-plato-text" {
      guard let donor = components.removeValue(forKey: "plato_donor") as? String,
        let key = components.removeValue(forKey: "plato_key") as? String,
        let sink = components.removeValue(forKey: "plato_sink") as? String else {
        throw StudioError.invalid("Link the Qwen3.5-4B donor, H3 projection key and first-token sink.")
      }
      let links = try H3PlatoEncoderLinks(donorDirectory: donor, sinkPath: sink)
        .selectingKey(URL(fileURLWithPath: selected["plato_key"] ?? key), targetTokenizer: platoTargetTokenizer)
      projected = try links.recipe()
      components["tokenizer"] = URL(fileURLWithPath: links.donorDirectory).appendingPathComponent("tokenizer.json").path
    }
    var result: [String: Any] = ["format": "weetodd-headless-v2", "engine": preset.engine,
      "candidate": preset.id, "components": components, "config": config,
      "prompt": "A continuous scene with synchronized sound.", "conditioning": conditioning]
    result["plato_text_encoder"] = projected
    return result
  }

  public static func stage(_ recipe: [String: Any], directory: String) throws -> String {
    let root = URL(fileURLWithPath: directory).standardizedFileURL
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    let destination = root.appendingPathComponent("swift-setup-\(UUID().uuidString).json")
    let data = try JSONSerialization.data(withJSONObject: recipe, options: [.prettyPrinted, .sortedKeys])
    guard data.count <= 1024 * 1024 else { throw StudioError.invalid("Model recipe exceeds 1 MiB.") }
    try data.write(to: destination, options: .atomic)
    return destination.path
  }
}

private enum NativeModelInspector {
  static func ingredientsDefaults(_ url: URL) -> (strength:Double,width:Int,height:Int) {
    let metadata = (try? header(url)["__metadata__"]) as? [String:String] ?? [:]
    // The released 2.5 adapter is trained at 768x448. Keep legacy 2.3
    // setup and all saved recipes unchanged; filenames do not select defaults.
    return ["2.5","2.5.0"].contains(metadata["model_version"] ?? "")
      ? (1.0,768,448) : (1.2,768,512)
  }
  private static func document(_ url: URL) throws -> [String: Any] {
    let size = (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
    guard size > 0, size <= 2 * 1024 * 1024,
      let value = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
      throw StudioError.invalid("Invalid bounded model manifest.")
    }
    return value
  }

  fileprivate static func header(_ url: URL) throws -> [String: Any] {
    let file = try FileHandle(forReadingFrom: url)
    defer { try? file.close() }
    guard let prefix = try file.read(upToCount: 8), prefix.count == 8 else {
      throw StudioError.invalid("Truncated model header.")
    }
    let length = prefix.enumerated().reduce(UInt64(0)) { $0 | (UInt64($1.element) << (8 * $1.offset)) }
    guard length > 0, length <= 16 * 1024 * 1024,
      let bytes = try file.read(upToCount: Int(length)), bytes.count == Int(length),
      let value = try JSONSerialization.jsonObject(with: bytes) as? [String: Any] else {
      throw StudioError.invalid("Invalid bounded SafeTensors header.")
    }
    return value
  }

  private static func embedded(_ value: Any?) -> [String: Any]? {
    if let object = value as? [String: Any] { return object }
    if let string = value as? String,
      let data = string.data(using: .utf8), data.count <= 2 * 1024 * 1024 {
      return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }
    return nil
  }

  private static func completeControlAdapter(_ tensors: [String: Any], rank: Int, audio:Bool=false, auxiliary:Set<String>=[]) -> Bool {
    let keys = tensors.keys.filter { $0 != "__metadata__" && !auxiliary.contains($0) }
    guard keys.count == (audio ? 2304 : 960) else { return false }
    var targets = Set<String>()
    for name in keys where name.hasSuffix(".lora_A.weight") {
      let partner = name.replacingOccurrences(of: ".lora_A.weight", with: ".lora_B.weight")
      guard let down = tensors[name] as? [String: Any], let up = tensors[partner] as? [String: Any],
        ["BF16", "F16", "F32"].contains(down["dtype"] as? String ?? ""),
        ["BF16", "F16", "F32"].contains(up["dtype"] as? String ?? ""),
        let a = down["shape"] as? [Int], let b = up["shape"] as? [Int],
        a.count == 2, b.count == 2, a[0] == rank, b[1] == rank else { return false }
      var stem = String(name.dropLast(".lora_A.weight".count))
      let prefixes = ["base_model.model.model.diffusion_model.", "base_model.model.diffusion_model.",
        "base_model.model.transformer.", "base_model.model.", "model.diffusion_model.",
        "diffusion_model.", "transformer."]
      if let prefix = prefixes.first(where: stem.hasPrefix) { stem.removeFirst(prefix.count) }
      stem += "."
      for (old, new) in [(".to_out.0.", ".to_out."), (".ff.net.0.proj.", ".ff.proj_in."),
        (".ff.net.2.", ".ff.proj_out."), (".audio_ff.net.0.proj.",".audio_ff.proj_in."), (".audio_ff.net.2.",".audio_ff.proj_out.")] { stem = stem.replacingOccurrences(of: old, with: new) }
      stem.removeLast()
      let parts = stem.split(separator: ".")
      guard parts.count >= 4, parts[0] == "transformer_blocks", let block = Int(parts[1]),
        (0..<48).contains(block), String(block) == parts[1] else { return false }
      let tail = parts.dropFirst(2).joined(separator: ".")
      let attention = ["attn1", "attn2"].flatMap { family in
        ["to_k", "to_out", "to_q", "to_v"].map { family + "." + $0 }
      }
      let shape: [Int]
      if attention.contains(tail) { shape = [4096, 4096] }
      else if tail == "ff.proj_in" { shape = [16384, 4096] }
      else if tail == "ff.proj_out" { shape = [4096, 16384] }
      else if audio, ["audio_attn1","audio_attn2"].flatMap({ family in ["to_k","to_out","to_q","to_v"].map { family+"."+$0 } }).contains(tail) { shape=[2048,2048] }
      else if audio,tail == "audio_ff.proj_in" { shape=[8192,2048] }
      else if audio,tail == "audio_ff.proj_out" { shape=[2048,8192] }
      else if audio,["video_to_audio_attn.to_q","video_to_audio_attn.to_out"].contains(tail) { shape=[2048,2048] }
      else if audio,["video_to_audio_attn.to_k","video_to_audio_attn.to_v"].contains(tail) { shape=[2048,4096] }
      else { return false }
      guard a[1] == shape[1], b[0] == shape[0], targets.insert(stem).inserted else { return false }
    }
    return targets.count == (audio ? 1152 : 480)
  }

  static func matches(_ url: URL, key: String, engine: String, task: String,
    inspectedHeader: [String: Any]? = nil) throws -> Bool {
    let directory = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
    if engine == "h3" {
      if key == "plato_key" {
        guard !directory, url.pathExtension == "safetensors" else { return false }
        return (try? PlatoKeyInspection.inspect(url).supportsH3TextGeneration) == true
      }
      if key == "plato_sink" {
        guard !directory, (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) == 20_648 else { return false }
        return try NativeHeadlessJob.fileHash(url) == H3PlatoKeySelection.sinkSHA256
      }
      if key == "plato_donor" {
        guard directory, let config = try? document(url.appendingPathComponent("config.json")),
          let text = config["text_config"] as? [String: Any], let quant = config["quantization"] as? [String: Any] else { return false }
        return config["model_type"] as? String == "qwen3_5" && text["hidden_size"] as? Int == 2560
          && text["num_hidden_layers"] as? Int == 32 && quant["bits"] as? Int == 4 && quant["group_size"] as? Int == 64
          && H3PlatoEncoderLinks.donorFiles.allSatisfy { FileManager.default.isReadableFile(atPath: url.appendingPathComponent($0).path) }
      }
      if key=="omni_contract" {
        guard !directory,let size=(try? FileManager.default.attributesOfItem(atPath:url.path)[.size] as? NSNumber)?.int64Value,size==776 else {return false}
        let file=NativeModelDownloadFile(repo:"FastVideo/FastVideo-FastH3-Omni-8-Step-V1",revision:"53e0d26a1691aa473b6262d8196a8feb2c297df0",filename:"fastvideo_inference.json",size:776,sha256:NativeH3OmniProfile.contractSHA256,target:"fastvideo_inference.json",provider:nil)
        return try NativeModelDownloads.verified(url,file:file)
      }
      if key=="omni_transformer" {
        guard !directory,(try? FileManager.default.attributesOfItem(atPath:url.path)[.size] as? NSNumber)?.int64Value==NativeH3OmniProfile.sourceBytes,
          let metadata=(try? header(url)["__metadata__"]) as? [String:String] else {return false}
        return metadata["modified_from"]=="FastVideo/FastVideo-FastH3-Omni-8-Step-V1" && metadata["quantization"]=="affine 8-bit g64"
      }
      if ["fast_dense_transformer","fast_vsa_transformer"].contains(key) {
        guard directory,let manifest = try? document(url.appendingPathComponent("paged_manifest.json")),
          manifest["format"] as? String == "weetodd-h3-paged-v1",manifest["num_blocks"] as? Int == 50,
          let fixed = manifest["fixed"] as? [String:Any],fixed["file"] as? String == "pages/fixed.safetensors",
          let tensors = try? header(url.appendingPathComponent("pages/fixed.safetensors")) else { return false }
        let sparse = key == "fast_vsa_transformer"
        return manifest["source"] as? String == "FastVideo/FastVideo-FastH3-4-step-Preview-v1-"+(sparse ? "VSA":"Dense")+"-DataFree"
          && tensors["adaln_t_table"] == nil
          && (tensors["token_refiner.blocks.0.attn.qkv_proj.weight"] as? [String:Any])?["dtype"] as? String == "U32"
      }
      if key=="vdn_transformer" {
        guard directory,let manifest=try? document(url.appendingPathComponent("paged_manifest.json")),
          manifest["format"] as? String == "weetodd-h3-paged-v1",manifest["num_blocks"] as? Int == 50,
          let fixed=manifest["fixed"] as? [String:Any],let file=fixed["file"] as? String,
          file=="pages/fixed.safetensors",let tensors=try? header(url.appendingPathComponent(file)) else { return false }
        return (tensors["adaln_t_table"] as? [String:Any])?["shape"] as? [Int] == [1001,64]
      }
      if key=="vdn_input_grid" {
        guard !directory,let tensors=try? header(url) else { return false }
        return Set(tensors.keys.filter { $0 != "__metadata__" }) == ["silu_t_emb_grid"]
          && (tensors["silu_t_emb_grid"] as? [String:Any])?["shape"] as? [Int] == [1025,2688]
          && (tensors["silu_t_emb_grid"] as? [String:Any])?["dtype"] as? String == "BF16"
      }
      if key=="vdn_stage" {
        guard directory,["stage-dmd-step-250","stage-b-step-2000"].contains(url.lastPathComponent),
          let spec=try? document(url.appendingPathComponent("model_spec.json")),spec["format_version"] as? Int == 2,
          let tensors=try? header(url.appendingPathComponent("linear_branch/model.safetensors")),
          tensors.keys.filter({ $0 != "__metadata__" }).count==800 else { return false }
        for name in (url.lastPathComponent=="stage-dmd-step-250" ? ["default","turbo"]:["default"]) {
          guard (try? document(url.appendingPathComponent("adapters/\(name)/adapter_config.json")))?["type"] as? String == "lora",
            FileManager.default.fileExists(atPath:url.appendingPathComponent("adapters/\(name)/adapter_model.safetensors").path) else { return false }
        }
        return true
      }
      if key == "fun_controlnet" {
        guard !directory else { return false }
        let tensors = try header(url)
        let prefixes = ["model.diffusion_model.", "diffusion_model.", "controlnet.", ""].filter {
          tensors[$0 + "control_proj_in.weight"] != nil
        }
        guard prefixes.count == 1, let prefix = prefixes.first else { return false }
        let count = tensors[prefix + "control_blocks.9.adaln_proj.linear.weight"] != nil ? 10 : 5
        var expected: [String: [Int]] = ["control_proj_in.weight": [5376,196], "control_proj_in.bias": [5376],
          "control_blocks.0.before_proj.weight": [5376,5376], "control_blocks.0.before_proj.bias": [5376]]
        let shapes: [String: [Int]] = ["adaln_proj.linear.weight": [96768,2688], "adaln_proj.linear.bias": [96768],
          "norm1.weight": [5376], "norm2.weight": [5376], "attn.norm_q.weight": [128], "attn.norm_k.weight": [128],
          "attn.to_q.weight": [7168,5376], "attn.to_k.weight": [7168,5376], "attn.to_v.weight": [7168,5376],
          "attn.to_out.0.weight": [5376,7168], "ff.net.0.proj.weight": [28672,5376], "ff.net.2.weight": [5376,14336],
          "after_proj.weight": [5376,5376], "after_proj.bias": [5376]]
        for block in 0..<count { for (name, shape) in shapes { expected["control_blocks.\(block)." + name] = shape } }
        guard Set(tensors.keys.filter { $0 != "__metadata__" }) == Set(expected.keys.map { prefix + $0 }) else { return false }
        return expected.allSatisfy { name, shape in
          guard let info = tensors[prefix + name] as? [String: Any] else { return false }
          return info["shape"] as? [Int] == shape && ["BF16", "F16", "F32"].contains(info["dtype"] as? String ?? "")
        }
      }
      if key == "vision_encoder" {
        var file=url
        if directory {
          if let manifest=try? document(url.appendingPathComponent("paged_text_encoder_manifest.json")),
            manifest["format"] as? String == "weetodd-h3-qwen-paged-v2",
            let vision=manifest["vision"] as? [String:Any],vision["file"] as? String == "pages/vision.safetensors" {
            file=url.appendingPathComponent("pages/vision.safetensors")
          } else { file=url.appendingPathComponent("text_encoder.safetensors") }
        }
        let tensors=try header(file)
        return tensors.keys.filter { $0.hasPrefix("visual.") }.count == 529
          && (tensors["visual.patch_embed.proj.weight"] as? [String:Any])?["shape"] as? [Int] == [1152,3,2,16,16]
          && (tensors["visual.blocks.26.attn.qkv.weight"] as? [String:Any])?["shape"] as? [Int] == [3456,288]
          && (tensors["visual.deepstack_merger_list.2.linear_fc2.weight"] as? [String:Any])?["shape"] as? [Int] == [5120,1152]
      }
      if key == "checkpoint" {
        guard directory, let info = try? document(url.appendingPathComponent("model_index.json"))["_minimax_h3"] as? [String: Any],
          let partition = info["partition"] as? String, let tasks = info["tasks"] as? [String] else { return false }
        let expected = task == "ref2va" ? "ref2va" : "fl2va"
        return partition == expected && tasks.contains(["t2v", "control"].contains(task) ? "t2va" : task == "fflf" ? "fl2va" : task)
      }
      if directory {
        switch key {
        case "text_encoder":
          guard let config = try? document(url.appendingPathComponent("config.json")) else { return false }
          let text = embedded(config["text_config"]) ?? embedded(config["text_encoder"]) ?? config
          return (text["hidden_size"] as? Int ?? text["hidden"] as? Int) == 5120 &&
            FileManager.default.fileExists(atPath: url.appendingPathComponent("paged_text_encoder_manifest.json").path)
        case "processor":
          guard let config = (try? document(url.appendingPathComponent("processor_config.json"))) ??
            (try? document(url.appendingPathComponent("preprocessor_config.json"))) else { return false }
          return config["processor_class"] as? String == "Qwen3VLProcessor"
        case "tokenizer":
          guard let config = try? document(url.appendingPathComponent("tokenizer_config.json")) else { return false }
          return ["Qwen2Tokenizer", "Qwen2TokenizerFast"].contains(config["tokenizer_class"] as? String ?? "") &&
            FileManager.default.fileExists(atPath: url.appendingPathComponent("tokenizer.json").path)
        default: return false
        }
      }
      let tensors = try header(url)
      if key == "transformer" {
        func shape(_ name:String) -> [Int]? { (tensors[name] as? [String:Any])?["shape"] as? [Int] }
        let prefixes = ["model.diffusion_model.", "diffusion_model.", ""].filter {
          shape($0 + "video_patch_proj.weight") != nil
        }
        guard prefixes.count == 1, let prefix = prefixes.first,
          shape(prefix + "video_patch_proj.weight") == [5376,96],
          shape(prefix + "audio_patch_proj.weight") == [5376,32],
          shape(prefix + "condition_proj.weight") == [5376,5120] else { return false }
        func dtype(_ name: String) -> String? { (tensors[prefix + name] as? [String: Any])?["dtype"] as? String }
        if task == "fflf" && !prefix.isEmpty { return false }
        if task == "ref2va" && prefix.isEmpty { return false }
        if task == "control" && (prefix.isEmpty
          || shape(prefix + "time_embedder.proj_out.weight") != [2688,5376]
          || shape(prefix + "blocks.0.adaln_proj.linear.weight") != [96768,2688]
          || shape(prefix + "final_layer.adaln_proj.linear.weight") != [10752,2688]) {
          return false
        }
        if !prefix.isEmpty {
          return ["BF16", "F16"].contains(dtype("video_patch_proj.weight") ?? "")
            && ["BF16", "F16"].contains(dtype("audio_patch_proj.weight") ?? "")
            && ["BF16", "F16"].contains(dtype("condition_proj.weight") ?? "")
        }
        let metadata = tensors["__metadata__"] as? [String: String] ?? [:]
        return shape("adaln_t_table") == [1001,64]
          && (tensors["adaln_t_table"] as? [String: Any])?["dtype"] as? String == "F32"
          && metadata["partition"]?.uppercased() == "FL2VA"
          && metadata["adaln_curve_grid"] == "1001" && metadata["adaln_curve_rank"] == "64"
          && metadata["adaln_curve_centered"] == "true"
          && dtype("video_patch_proj.weight") == "F32" && dtype("audio_patch_proj.weight") == "F32"
          && ["BF16", "F16"].contains(dtype("condition_proj.weight") ?? "")
      }
      guard ["video_vae", "audio_vae"].contains(key) else { return false }
      let metadata = tensors["__metadata__"] as? [String: String] ?? [:]
      return key == "video_vae"
        ? metadata["minimax_h3_video_vae"] != nil && tensors.keys.contains(where: { $0.hasPrefix("decoder.") })
        : metadata["minimax_h3_audio_vae"] != nil && tensors.keys.contains(where: { $0.hasPrefix("decoder.") })
    }
    if directory {
      guard ["transformer_path", "dev_transformer_path", "text_encoder_path"].contains(key),
        let manifest = try? document(url.appendingPathComponent("paged_manifest.json")),
        let fixed = manifest["fixed"] as? [String: Any], let file = fixed["file"] as? String,
        FileManager.default.fileExists(atPath: url.appendingPathComponent(file).path) else { return false }
      let metadata = manifest["metadata"] as? [String: Any] ?? [:]
      if ["transformer_path", "dev_transformer_path"].contains(key) {
        let config = embedded(metadata["config"])
        if key == "dev_transformer_path" {
          // Task identity is the pack's declared source provenance, not the folder name.
          guard manifest["format"] as? String == "weetodd-ltx25-transformer-paged-q8-v1",
            manifest["source"] as? String == "ltx-2.5-22b-dev-transformer-bf16.safetensors",
            metadata["weetodd_baked_loras"] == nil,
            manifest["bits"] as? Int == 8, manifest["group_size"] as? Int == 64,
            manifest["num_layers"] as? Int == 48,
            (manifest["layers"] as? [Any])?.count == 48 else { return false }
        }
        return manifest["kind"] as? String == "transformer" &&
          (metadata["model_version"] as? String)?.hasPrefix("2.5") == true && config?["transformer"] is [String: Any]
      }
      let gemma = embedded(metadata["gemma_config"])
      return manifest["kind"] as? String == "gemma" && gemma?["model_type"] as? String == "gemma4_unified"
    }
    if key == "duration_head_path" { return (try? NativeLTXAutomaticDuration.validateHead(at:url)) != nil }
    let tensors = try inspectedHeader ?? header(url)
    let metadata = tensors["__metadata__"] as? [String: String] ?? [:]
    let config = embedded(metadata["config"]) ?? [:]
    switch key {
    case "dev_transformer_path":
      guard url.lastPathComponent == "ltx-2.5-22b-dev-transformer-bf16.safetensors",
        metadata["model_version"] == "2.5.0", metadata["weetodd_baked_loras"] == nil,
        let transformer = config["transformer"] as? [String:Any],
        transformer["num_layers"] as? Int == 48, transformer["cross_attention_dim"] as? Int == 4096,
        transformer["audio_cross_attention_dim"] as? Int == 2048, tensors.count == 4350 else { return false }
      return (0..<48).allSatisfy { index in
        let tensor = tensors["model.diffusion_model.transformer_blocks.\(index).attn1.to_q.weight"] as? [String:Any]
        return tensor?["dtype"] as? String == "BF16" && tensor?["shape"] as? [Int] == [4096,4096]
      }
    case "distilled_lora_path":
      guard ["2.5", "2.5.0"].contains(metadata["model_version"] ?? ""),
        metadata["lora_rank"] == "450", metadata["lora_alpha"] == "450" else { return false }
      let names = tensors.keys.filter { $0 != "__metadata__" }
      let factors = names.filter { $0.hasSuffix(".lora_A.weight") }
      guard names.count == 3320, factors.count == 1660 else { return false }
      return factors.allSatisfy { name in
        let partner = name.replacingOccurrences(of: ".lora_A.weight", with: ".lora_B.weight")
        guard let a = tensors[name] as? [String: Any], let b = tensors[partner] as? [String: Any],
          a["dtype"] as? String == "BF16", b["dtype"] as? String == "BF16",
          let ashape = a["shape"] as? [Int], let bshape = b["shape"] as? [Int],
          ashape.count == 2, bshape.count == 2, ashape.allSatisfy({ $0 > 0 }),
          bshape.allSatisfy({ $0 > 0 }), ashape[0] == bshape[1] else { return false }
        return true
      }
    case "motion_track_lora_path", "crossview_lora_path":
      let motion = key == "motion_track_lora_path"
      guard metadata["reference_downscale_factor"] == (motion ? "2" : "1"),
        metadata["reference_spatial_scale_factor"] == nil,
        (metadata["reference_temporal_scale_factor"] ?? "1") == "1",
        !metadata.keys.contains(where: { $0.hasPrefix("reference_slot_") }),
        metadata["adapter_family"] == nil || metadata["adapter_family"] == (motion ? "motion_track" : "crossview"),
        metadata["model_version"].map({ ["2.3", "2.3.0", "2.5"].contains($0) }) ?? !motion else { return false }
      return completeControlAdapter(tensors, rank: 32)
    case "union_lora_path":
      let keys=tensors.keys.filter { $0.hasSuffix(".lora_A.weight") || $0.hasSuffix(".lora_B.weight") }
      let a=keys.filter { $0.hasSuffix(".lora_A.weight") }
      return keys.count == 960 && a.count == 480 && metadata["model_version"]?.hasPrefix("2.3") == true
        && metadata["reference_downscale_factor"] == "2" && a.allSatisfy { name in
          let partner=name.replacingOccurrences(of:".lora_A.weight",with:".lora_B.weight")
          guard let down=(tensors[name] as? [String:Any])?["shape"] as? [Int],down.count == 2,
            let up=(tensors[partner] as? [String:Any])?["shape"] as? [Int],up.count == 2 else { return false }
          return down[0] == 64 && up[1] == 64
        }
    case "msr_lora_path","ingredients_lora_path":
      let keys=tensors.keys.filter { $0.hasSuffix(".lora_A.weight") || $0.hasSuffix(".lora_B.weight") }
      let a=keys.filter { $0.hasSuffix(".lora_A.weight") }
      let audio=key == "msr_lora_path" && metadata["reference_audio_slot_embedding_enabled"] == "True"
      guard keys.count == (audio ? 2304 : 960),a.count == (audio ? 1152 : 480),a.allSatisfy({ name in
        let partner=name.replacingOccurrences(of:".lora_A.weight",with:".lora_B.weight")
        guard let down=(tensors[name] as? [String:Any])?["shape"] as? [Int],down.count == 2,
          let up=(tensors[partner] as? [String:Any])?["shape"] as? [Int],up.count == 2 else { return false }
        return down[0] == 128 && up[1] == 128
      }) else { return false }
      if key == "ingredients_lora_path" {
        return ["2.3","2.3.0","2.5","2.5.0"].contains(metadata["model_version"] ?? "")
          && metadata["reference_downscale_factor"] == "1"
          && metadata["reference_spatial_scale_factor"] == nil
          && (metadata["reference_temporal_scale_factor"] ?? "1") == "1"
          && (metadata["adapter_family"] ?? "ingredients_reference_sheet") == "ingredients_reference_sheet"
          && completeControlAdapter(tensors,rank:128)
      }
      guard metadata["reference_slot_embedding_type"] == "fourier_mlp",
        metadata["reference_token_order"] == "prepend",
        metadata["reference_slot_time_offsets"] == "pic1_based_negative_time",
        metadata["reference_slot_embedding_num_frequencies"] == "16",
        metadata["reference_slot_embedding_hidden_dim"] == "256",
        metadata["reference_slot_embedding_dim"] == "128" else { return false }
      let shapes:[String:[Int]]=["frequencies":[16],"net.0.weight":[256,33],"net.0.bias":[256],"net.2.weight":[128,256],"net.2.bias":[128]]
      let families=audio ? ["reference_slot_embedding.","reference_audio_slot_embedding."] : ["reference_slot_embedding."]
      var auxiliary=Set<String>()
      for family in families {
        guard let prefix=["diffusion_model."+family,family].first(where:{ tensors[$0+"frequencies"] != nil }),
          shapes.allSatisfy({ name,shape in
            guard let tensor=tensors[prefix+name] as? [String:Any] else { return false }
            return tensor["shape"] as? [Int] == shape && ["BF16","F16","F32"].contains(tensor["dtype"] as? String ?? "")
          }) else { return false }
        auxiliary.formUnion(shapes.keys.map { prefix+$0 })
      }
      if audio {
        let expected=["reference_audio_slot_embedding_type":"fourier_mlp","reference_audio_slot_embedding_num_frequencies":"16",
          "reference_audio_slot_embedding_hidden_dim":"256","reference_audio_slot_embedding_dim":"128",
          "reference_audio_conditioning":"id_lora_clean_negative_rope","reference_audio_token_order":"pic1_to_picN_then_target",
          "reference_audio_rope_layout":"absolute_image_slot_windows","reference_audio_sparse_slots":"True",
          "reference_audio_overflow_mode":"truncate","reference_audio_slot_embedding_enabled":"True","trainable_cross_modal_direction":"video_to_audio","video_parameters_frozen":"True"]
        guard expected.allSatisfy({metadata[$0.key] == $0.value}),
          Double(metadata["reference_audio_slot_duration_seconds"] ?? "") == 5,
          Double(metadata["reference_audio_end_margin_seconds"] ?? "") == 0.04 else { return false }
      }
      return completeControlAdapter(tensors,rank:128,audio:audio,auxiliary:auxiliary)
    case "dfr_detailing_lora_path":
      guard metadata["model_version"] == "2.5",
        metadata["reference_downscale_factor"] == "2",
        metadata["reference_spatial_scale_factor"] == "2" else { return false }
      let keys = Array(tensors.keys.filter { $0 != "__metadata__" })
      let a = keys.filter { $0.hasSuffix(".lora_A.weight") }
      let b = Set(keys.filter { $0.hasSuffix(".lora_B.weight") })
      return keys.count == 960 && a.count == 480 && b.count == 480 && a.allSatisfy { name in
        let partner = name.replacingOccurrences(of: ".lora_A.weight", with: ".lora_B.weight")
        guard b.contains(partner), let info = tensors[name] as? [String: Any],
          let shape = info["shape"] as? [Int], shape.count == 2, shape[0] == 32,
          let other = tensors[partner] as? [String: Any],
          let otherShape = other["shape"] as? [Int], otherShape.count == 2,
          otherShape[1] == 32 else { return false }
        return true
      }
    case "dfr_temporal_upsampler_path":
      guard config["_class_name"] as? String == "LatentUpsampler",
        config["in_channels"] as? Int == 128, config["mid_channels"] as? Int == 512,
        config["num_blocks_per_stage"] as? Int == 4, config["dims"] as? Int == 3,
        config["spatial_upsample"] as? Bool == false,
        config["temporal_upsample"] as? Bool == true else { return false }
      return (tensors["initial_conv.weight"] as? [String: Any])?["shape"] as? [Int] == [512,128,3,3,3]
        && (tensors["upsampler.0.weight"] as? [String: Any])?["shape"] as? [Int] == [1024,512,3,3,3]
        && (tensors["final_conv.weight"] as? [String: Any])?["shape"] as? [Int] == [128,512,3,3,3]
    case "transformer_path":
      return metadata["model_version"]?.hasPrefix("2.5") == true && config["transformer"] is [String: Any] &&
        tensors.keys.contains(where: { $0.hasSuffix("patchify_proj.weight") })
    case "text_encoder_path":
      return embedded(metadata["gemma_config"])?["model_type"] as? String == "gemma4_unified" &&
        tensors.keys.contains("model.embed_tokens.weight")
    case "video_vae_path":
      if (config["vae"] as? [String:Any])?["_class_name"] as? String == "CausalDiffusionVAE" {
        return NativeLTXDiffusionVAE.matches(metadata:metadata,tensors:tensors)
      }
      return config["vae"] is [String: Any] && tensors.keys.contains(where: { $0.hasPrefix("decoder.") })
    case "audio_vae_path":
      return tensors.keys.contains(where: { $0.hasPrefix("audio_vae.decoder.") }) &&
        tensors.keys.contains(where: { $0.hasPrefix("vocoder.") })
    case "spatial_upscaler_path":
      return config["_class_name"] as? String == "LatentUpsampler" &&
        config["in_channels"] as? Int == 128 && config["dims"] as? Int == 3 &&
        config["spatial_upsample"] as? Bool == true && config["temporal_upsample"] as? Bool == false
    default: return false
    }
  }
}
