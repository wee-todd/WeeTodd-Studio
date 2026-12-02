import Foundation
import MLX
import MLXRandom

/// Official MiniMax-H3-Image, kept separate from the Pruna and video-still recipes.
public struct H3NativeImageRequest: Sendable {
  struct Picture: Sendable { let path: String; let sha256: String }
  public let prompt: String
  public let geometry: H3Geometry
  public let seed: UInt64
  public let transformer: URL
  let plato: H3PlatoConditioning?
  public let tokenizer: URL
  public let decoder: URL
  public let sigmas = H3ImageLCMSampler.sigmas
  public var evaluations: Int { sigmas.count - 1 }
  let pictures: [Picture]
  public var referenceURLs: [URL] { pictures.map { URL(fileURLWithPath:$0.path) } }

  static func compile(_ root: [String:Any], forEncoding: Bool = false) throws -> Self {
    func number(_ value: Any?) -> Double? {
      guard let value = value as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID(),
        value.doubleValue.isFinite else { return nil }
      return value.doubleValue
    }
    func integer(_ value: Any?, _ range: ClosedRange<Int>) -> Int? {
      guard let number = number(value), let result = Int(exactly:number),range.contains(result) else { return nil }
      return result
    }
    guard Set(root.keys).subtracting(["conditioning"]) == ["format","engine","prompt","components","config"],
      root["format"] as? String == "weetodd-headless-v2",root["engine"] as? String == "h3",
      let prompt = root["prompt"] as? String,prompt.utf8.count <= 65_536,
      !prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty,
      let components = root["components"] as? [String:Any],
      components["task"] as? String == "h3_image",
      let config = root["config"] as? [String:Any],
      let width = integer(config["width"],32...H3Geometry.maximumImageSide),let height = integer(config["height"],32...H3Geometry.maximumImageSide),
      let points = integer(config["steps"],3...7),let seed = integer(config["seed"],0...Int(UInt32.max)) else {
      throw H3CheckpointError.invalid("Invalid MiniMax-H3-Image recipe, dimensions or sampling count.")
    }
    let commonComponents: Set<String> = ["task","transformer","tokenizer","image_vae"]
    let plato: H3PlatoConditioning?
    if forEncoding {
      guard Set(components.keys) == commonComponents else {
        throw H3CheckpointError.invalid("Choose a transformer, image VAE and target tokenizer for H3 Plato encoding.")
      }
      plato = nil
    } else {
      guard Set(components.keys) == commonComponents.union(["plato_conditioning","plato_conditioning_sha256","plato_model_sha256","plato_key_sha256"]) else {
        throw H3CheckpointError.invalid("H3 image sampling requires the prepared Plato conditioning and its verified digests.")
      }
      plato = try H3PlatoConditioning(components)
    }
    let required = Set(["width","height","steps","seed","sampling_method","s_noise","s_noise_end","noise_clip_std"])
    guard Set(config.keys).subtracting(["transformer_weight_cache_gb"]) == required,
      config["transformer_weight_cache_gb"] == nil || integer(config["transformer_weight_cache_gb"],0...0) != nil,
      points == 7,config["sampling_method"] as? String == "lcm",number(config["s_noise"]) == 1.1,
      number(config["s_noise_end"]) == 0.9,number(config["noise_clip_std"]) == 0 else {
      throw H3CheckpointError.invalid("H3 Image requires six LCM evaluations and streamed transformer weights.")
    }
    func file(_ key: String) throws -> URL {
      guard let value = components[key] as? String,value.hasPrefix("/"),!value.utf8.contains(0) else {
        throw H3CheckpointError.invalid("Link an absolute MiniMax-H3-Image component path for \(key).")
      }
      return URL(fileURLWithPath:value)
    }
    var pictures: [Picture] = []
    if let value = root["conditioning"] {
      guard let value = value as? [String:Any],
        Set(value.keys) == ["version","task","inputs","audio_policy"],
        integer(value["version"],1...1) != nil,value["task"] as? String == "h3_image",
        value["audio_policy"] as? String == "generated",let inputs = value["inputs"] as? [[String:Any]],
        inputs.count <= 4 else {
        throw H3CheckpointError.invalid("MiniMax-H3-Image editing accepts up to four ordered pictures.")
      }
      var ids = Set<UUID>()
      pictures = try inputs.map { item in
        guard Set(item.keys) == ["id","kind","role","path","sha256","strength"],
          let id = (item["id"] as? String).flatMap(UUID.init(uuidString:)),ids.insert(id).inserted,
          item["kind"] as? String == "image",item["role"] as? String == "reference",
          let path = item["path"] as? String,path.hasPrefix("/"),!path.utf8.contains(0),
          let digest = item["sha256"] as? String,digest.utf8.count == 64,
          digest.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
          number(item["strength"]) == 1 else {
          throw H3CheckpointError.invalid("Image references need distinct IDs, local files, SHA-256 digests and full strength.")
        }
        return Picture(path:path,sha256:digest)
      }
    }
    return try Self(prompt:prompt,geometry:H3Geometry(width:width,height:height,stillImageMode:.nativeImage),
      seed:UInt64(seed),transformer:file("transformer"),plato:plato,tokenizer:file("tokenizer"),decoder:file("image_vae"),pictures:pictures)
  }
}

public enum H3NativeImageRunner {
  enum Packing {
    case text(H3PackedLayout,H3RowSchedule)
    case edit(H3ReferenceLayout,H3ReferenceRowSchedule)
    var table: [Float] { switch self { case .text(_,let rows): rows.table; case .edit(_,let rows): rows.table } }
    var indices: [[Int32]] { switch self { case .text(_,let rows): rows.indicesByStep; case .edit(_,let rows): rows.indicesByStep } }
    var count: Int { switch self { case .text(let layout,_): layout.tags.count; case .edit(let layout,_): layout.tags.count } }
  }
  public struct Admission {
    let request: H3NativeImageRequest
    let textTags: [Int32]
    let verifiedPlato: H3PlatoConditioning.Verified
    public var textRows: Int { textTags.count }
    public var visualPadRows: [Int] { verifiedPlato.tokens.visualRanges.map { $0.count - 2 } }
    let packing: Packing
    let references: [H3StillReference]
    let visionGrids: [H3QwenRequest.Grid]
    public var packedRows: Int { packing.count }
    public let estimatedWorkingSetBytes: Int?
    public var referenceRows: Int {
      if case .edit(let layout,_) = packing { return layout.conditionVideoIndices.count }; return 0
    }
    public var referenceCanvases: [[String:Int]] { references.map { ["width":$0.width,"height":$0.height] } }
    public var visionCanvases: [[String:Int]] { visionGrids.map { ["width":$0.width * 16,"height":$0.height * 16] } }
  }

  /// Header, tokenizer, bounded reference and packed-row admission precedes weights.
  public static func preflight(_ request: H3NativeImageRequest) throws -> Admission {
    try Task.checkCancellation()
    let model = try H3CheckpointLayout(url:request.transformer,allowNativeImage:true)
    guard model.isNativeImage else { throw H3CheckpointError.invalid("Choose the official pruned MiniMax-H3-Image checkpoint.") }
    try H3NativeImageVAE.preflight(checkpoint:request.decoder)
    guard let plato = request.plato else { throw H3CheckpointError.invalid("Prepare H3 image conditioning before sampling.") }
    var references: [H3StillReference] = [], grids: [H3QwenRequest.Grid] = []
    for (index,picture) in request.pictures.enumerated() {
      try Task.checkCancellation()
      let reference = try H3StillReferenceMedia.load(path:picture.path,maximumPixels:index == 0 ? 2_000_000 : 1_000_000, nativeImage: true)
      let vision = try H3StillReferenceMedia.load(path:picture.path,maximumPixels:1_048_576, nativeImage: true)
      guard reference.sourceSHA256 == picture.sha256,vision.sourceSHA256 == picture.sha256 else {
        throw H3CheckpointError.invalid("An image reference changed after selection. Check settings again.")
      }
      references.append(reference.reference)
      grids.append(.init(temporal:1,height:vision.reference.height / 16,width:vision.reference.width / 16))
    }
    if !references.isEmpty {
      try H3NativeImageVAE.preflightEncoding(checkpoint:request.decoder)
    }
    let tokenizer = try H3QwenTokenizer(url:request.tokenizer,usePublishedSplit:true)
    let tokens = try H3QwenRequest.keyframes(prompt:request.prompt,grids:grids,tokenizer:tokenizer,imageModel:true)
    let verified = try plato.verify(prompt:request.prompt,digests:request.pictures.map(\.sha256),tokens:tokens)
    let schedule = try H3Schedule(sigmas:request.sigmas)
    let packing: Packing
    if references.isEmpty {
      let layout = try H3PackedLayout(geometry:request.geometry,textTags:tokens.tags,anchors:[])
      packing = .text(layout,try H3RowSchedule(layout:layout,video:schedule,audio:schedule))
    } else {
      let specs = references.map { H3ReferenceSpec.image(latentHeight:$0.height / 16,latentWidth:$0.width / 16) }
      let layout = try H3ReferenceLayout(geometry:request.geometry,textTags:tokens.tags,references:specs)
      packing = .edit(layout,try H3ReferenceRowSchedule(layout:layout,video:schedule,audio:schedule))
    }
    let memory = try H3ImageMemoryPlan.checkDevice(rows: packing.count, geometry: request.geometry)
    try Task.checkCancellation()
    return Admission(request:request,textTags:tokens.tags,verifiedPlato:verified,packing:packing,references:references,visionGrids:grids,estimatedWorkingSetBytes:memory?.estimatedBytes)
  }

  public static func sample(_ admission: Admission,
    onPreview: ((Int, Int, Data) -> Void)? = nil,
    progress: (String,Int,Int) -> Void = { _,_,_ in }) throws -> H3SampledLatents {
    let request = admission.request
    try H3ImageMemoryPlan.checkDevice(rows: admission.packedRows, geometry: request.geometry)
    defer { Stream.gpu.synchronize();Memory.clearCache() }
    let conditioned = try admission.verifiedPlato.decode()
    progress("plato_conditioning_loaded",1,1)
    guard conditioned.tags == admission.textTags else { throw H3CheckpointError.invalid("Image text rows changed after preflight.") }
    progress("text_weights_released",1,1)
    var encoded: [MLXArray] = []
    for (index,reference) in admission.references.enumerated() {
      let rows = try autoreleasepool {
        progress("reference_video_encode",index,admission.references.count)
        let latent = try H3NativeImageVAE.encodeReference(rgb8:reference.rgb8,
          width:reference.width,height:reference.height,checkpoint:request.decoder)
        return try H3LatentCodec.packNormalizedVideo(latent)
      }
      encoded.append(rows)
    }
    if !encoded.isEmpty { progress("reference_video_weights_released",1,1) }
    let geometry = request.geometry
    var preview: H3ImageDraftPreview?
    if onPreview != nil {
      do { preview = try H3ImageDraftPreview(checkpoint: request.decoder) }
      catch {
        try Task.checkCancellation()
        progress("preview_unavailable", 0, 1)
      }
    }
    let publish: ((Int, Int, MLXArray) -> Void)? = preview.map { color in
      { step, total, clean in
        if let png = try? color.png(cleanRows: clean, geometry: geometry) { onPreview?(step, total, png) }
      }
    }
    let noise = MLXRandom.normal([1,24,1,geometry.height / 16,geometry.width / 16],
      key:MLXRandom.key(request.seed)).asType(.float32)
    let target = noise.reshaped([1,24,1,geometry.height / 32,2,geometry.width / 32,2])
      .transposed(0,2,3,5,1,4,6).reshaped([1,geometry.videoRows,96])
    let initial: MLXArray
    if encoded.isEmpty { initial = target }
    else {
      let clean = concatenated(encoded,axis:1)
      let conditionNoise = MLXRandom.normal(clean.shape,key:MLXRandom.key(request.seed ^ 0x4833494D414745)).asType(.float32)
      initial = concatenated([Float(0.999) * clean + (1 - Float(0.999)) * conditionNoise,target],axis:1)
    }
    eval(initial)
    encoded.removeAll()
    let text = conditioned.hidden.reshaped([1,admission.textTags.count,5120])
    let audio = MLXArray.zeros([1,0,32],dtype:.float32)
    let rows: MLXArray, report: H3BackendReport
    switch admission.packing {
    case .text(let layout,_):
      let state = try H3DiTState(checkpointURL:request.transformer,layout:layout,textEmbeddings:text,
        timestepTable:admission.packing.table,blockCount:50,transformerWeightCacheGB:0,
        allowNativeImage:true) { progress("transformer_prepare",$0,$1) }
      defer { state.unload() }
      rows = try H3ImageLCMSampler.run(initial:initial,conditionRows:0,seed:request.seed,onClean:publish,predict:{ value,index in
        try state.predict(videoLatents:value,audioLatents:audio,timestepIndices:admission.packing.indices[index]) {
            progress("sampling_block_\(index + 1)",$0,$1)
          }.video
      },progress:{ progress("sampling",$0,$1) })
      report = state.unloadAndReport()
    case .edit(let layout,_):
      let state = try H3ReferenceDiTState(checkpointURL:request.transformer,layout:layout,textEmbeddings:text,
        timestepTable:admission.packing.table,blockCount:50,transformerWeightCacheGB:0,
        allowNativeImage:true) { progress("transformer_prepare",$0,$1) }
      defer { state.unload() }
      rows = try H3ImageLCMSampler.run(initial:initial,conditionRows:admission.referenceRows,seed:request.seed,onClean:publish,predict:{ value,index in
        try state.predict(videoLatents:value,audioLatents:audio,timestepIndices:admission.packing.indices[index]) {
            progress("sampling_block_\(index + 1)",$0,$1)
          }.video
      },progress:{ progress("sampling",$0,$1) })
      report = state.unloadAndReport()
    }
    progress("transformer_weights_released",1,1)
    try Task.checkCancellation()
    let targetRows = rows[0..<1,admission.referenceRows..<rows.shape[1],0..<96]
    return H3SampledLatents(video:targetRows.asArray(Float.self),audio:[],backendReport:report)
  }
}
