import Foundation
import H3MLX
import InferenceContracts

enum H3ImageWorker {
  static func execute(envelope: NativeVideoJobEnvelope, recipeData: Data, render: Bool,
    previewDirectory: URL? = nil, emitProgress: @escaping ([String: Any]) -> Void) throws -> [String: Any] {
    let started = Date()
    let twoStage = try H3TwoStageRecipe.prepare(data:recipeData)
    let prepared = try H3ImageRecipe.compile(data: twoStage?.ordinaryRecipe ?? recipeData) { path, digest, geometry in
      let loaded = try H3StillReferenceMedia.load(path: path, outputGeometry: geometry, pixelBudgetPercent: 100)
      guard loaded.sourceSHA256 == digest else {
        throw H3CheckpointError.invalid("An H3 image reference changed. Check settings again.")
      }
      return loaded.reference
    }
    if prepared.nativeImage == nil {
      let decoder = try H3VideoVAELayout(url: prepared.decoder)
      try prepared.mode.validateDecoder(imageOnly: decoder.imageOnly)
    }
    let imageAdmission = try prepared.nativeImage.map(H3NativeImageRunner.preflight)
    let rows: Int, evaluations: Int
    let runner:H3TwoStageRunner?
    var twoStageMetadata:[String:Any]?
    if let image = prepared.nativeImage, let imageAdmission {
      guard twoStage == nil else { throw H3CheckpointError.invalid("The native H3 still uses its six-evaluation image schedule.") }
      rows = imageAdmission.packedRows
      evaluations = image.evaluations
      runner = nil
    } else if let twoStage {
      let task=prepared.text.map(H3TwoStageTask.text) ?? .references(prepared.reference!)
      let value=try H3TwoStageRunner(task:task,plan:twoStage.plan,resizeMethod:twoStage.resizeMethod,
        learnedUpscaler:twoStage.learnedUpscaler,learnedUpscalerHeaderSHA256:twoStage.learnedUpscalerHeaderSHA256,
        draftOnlyAdapters:twoStage.draftOnlyAdapters)
      let checked=try value.preflight()
      rows=checked.finalPackedRows;evaluations=checked.evaluations
      twoStageMetadata=try value.metadata(checked);runner=value
    } else if let text = prepared.text {
      let checked = try H3T2VARunner.preflight(text)
      rows = checked.packedRows; evaluations = checked.evaluations;runner=nil
    } else {
      let checked = try H3Ref2VAStillRunner.preflight(prepared.reference!)
      rows = checked.packedRows; evaluations = checked.evaluations;runner=nil
    }
    let root = try JSONSerialization.jsonObject(with: recipeData) as! [String: Any]
    let fields = root["still_image"] as! [String: Any]
    let components = root["components"] as! [String: Any]
    let executable = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
    var paths = [prepared.decoder, executable]
    paths.append(try NativeMLXMetalLibrary.resolve(executable: executable))
    for key in ["transformer", "text_encoder", "tokenizer", "video_vae", "plato_conditioning"] {
      if let path = components[key] as? String { paths.append(URL(fileURLWithPath: path)) }
    }
    if prepared.reference != nil, let path = components["vision_encoder"] as? String { paths.append(URL(fileURLWithPath: path)) }
    paths += prepared.nativeImage?.referenceURLs ?? []
    paths += (prepared.text?.loRAAdapters ?? prepared.reference?.loRAAdapters ?? []).map(\.url)
    if let upscaler=twoStage?.learnedUpscaler {paths.append(upscaler)}
    let fingerprint = try H3ImageIdentity.fingerprint(recipe: root, components: paths)
    if let expected = fields["expected_fingerprint"] as? String, expected != fingerprint {
      throw H3CheckpointError.invalid("H3 model files or image settings changed after preflight. Check settings again.")
    }
    let geometry = prepared.geometry
    var normalizedRecipe = root
    var savedFields = fields; savedFields.removeValue(forKey: "expected_fingerprint")
    normalizedRecipe["still_image"] = savedFields
    let seed = prepared.nativeImage?.seed ?? prepared.text?.seed ?? prepared.reference!.seed
    var configuration: [String: Any] = ["width": geometry.width, "height": geometry.height,
      "steps": evaluations, "seed": seed, "decoderMode": prepared.mode.rawValue,
      "frameSelection": prepared.selection.rawValue,
      "selectedFrame": prepared.mode.selectedIndex(prepared.selection), "sourceTask": prepared.sourceTask]
    if let image = prepared.nativeImage, let admission = imageAdmission {
      configuration["modelFamily"] = "MiniMaxAI/MiniMax-H3-Image"
      configuration["sampler"] = "lcm"
      configuration["sigmas"] = image.sigmas
      configuration["transformerWeightCacheGB"] = 0
      configuration["conditioningSource"] = "Qwen3.5-4B Plato"
      configuration["conditioningSHA256"] = components["plato_conditioning_sha256"]
      configuration["conditioningModelSHA256"] = components["plato_model_sha256"]
      configuration["conditioningKeySHA256"] = components["plato_key_sha256"]
      configuration["conditioningRows"] = admission.textRows
      if let bytes = admission.estimatedWorkingSetBytes { configuration["estimatedWorkingSetBytes"] = bytes }
      configuration["referenceCount"] = image.referenceURLs.count
      configuration["referenceCanvases"] = admission.referenceCanvases
      configuration["visionCanvases"] = admission.visionCanvases
      configuration["referenceRows"] = admission.referenceRows
      configuration["visualPadRowsPerPicture"] = admission.visualPadRows
    }
    let normalized: [String: Any] = ["engine": "h3", "prompt": root["prompt"]!,
      "modelID": components["transformer"]!, "configuration": configuration, "recipe": normalizedRecipe]
    var result: [String: Any] = ["nativeRuntime": "swift-mlx", "jobID": envelope.jobID.uuidString,
      "requestID": fields["request_id"] ?? envelope.recipeSHA256,
      "eligibility": "allowed", "issues": [], "fingerprint": fingerprint,
      "normalizedRequest": normalized, "packedRows": rows, "evaluations": evaluations,
      "framesSampled": geometry.frames, "audioDecoded": false,
      "preflightSeconds": Date().timeIntervalSince(started)]
    if let twoStageMetadata {result["twoStage"]=twoStageMetadata}
    guard render else { return result }
    let lease = try H3MLXWorker.acquireInferenceLease()
    defer { lease.release() }
    let output = URL(fileURLWithPath: envelope.outputDirectory)
    let manager = FileManager.default
    guard !manager.fileExists(atPath: output.path), manager.fileExists(atPath: output.deletingLastPathComponent().path) else {
      throw H3CheckpointError.invalid("H3 image output must be a new directory with an existing parent.")
    }
    let staging = output.deletingLastPathComponent().appendingPathComponent(".h3-image-" + UUID().uuidString)
    try manager.createDirectory(at: staging, withIntermediateDirectories: false)
    defer { try? manager.removeItem(at: staging) }
    var boundary = Date(), timings: [String: Double] = [:]
    let progress: (String, Int, Int) -> Void = { stage, completed, total in
      if let name = H3WorkerStageBoundary.name(stage: stage, completed: completed, total: total) {
        let now = Date(); timings[name] = now.timeIntervalSince(boundary); boundary = now
      }
      let message: String
      if stage.hasPrefix("sampling_block_"), let step = Int(stage.dropFirst("sampling_block_".count)) {
        message = "Sampling H3 image · step \(step) of \(evaluations)"
      } else {
        switch stage {
        case "sampling": message = "Sampling H3 image · \(completed) of \(evaluations)"
        case "preview_unavailable": message = "Draft preview unavailable · Continuing render"
        case "text": message = "Encoding the image prompt"
        case "transformer_prepare": message = "Preparing the H3 model"
        case "reference_video_encode": message = "Encoding reference images"
        case "transformer_weights_released": message = "H3 sampling complete"
        default: message = "Preparing the H3 image"
        }
      }
      var event: [String: Any] = ["event": "progress", "stage": stage, "message": message]
      if let fraction = H3WorkerProgress.fraction(stage: stage, completed: completed, total: total, evaluations: evaluations) { event["fraction"] = fraction }
      emitProgress(event)
    }
    let sampled: H3SampledLatents
    if let imageAdmission {
      let preview: ((Int, Int, Data) -> Void)? = previewDirectory.map { directory in
        { step, total, png in
          let file = directory.appendingPathComponent("draft-\(envelope.jobID.uuidString)-\(step).png")
          if (try? png.write(to: file, options: .withoutOverwriting)) != nil {
            emitProgress(["event": "preview", "step": step, "total": total, "jobID": envelope.jobID.uuidString])
          }
        }
      }
      sampled = try H3NativeImageRunner.sample(imageAdmission, onPreview: preview, progress: progress)
    }
    else if let runner {
      sampled=try runner.sample(progress:progress) {stage,seconds in timings[stage]=seconds}
    } else if let text = prepared.text { sampled = try H3T2VARunner.sample(text, progress: progress) }
    else { sampled = try H3Ref2VAStillRunner.sample(prepared.reference!, progress: progress) }
    try Task.checkCancellation()
    emitProgress(["event": "progress", "stage": "image_decode", "fraction": 0.85, "message": "Decoding H3 still image"])
    let memory = prepared.text?.videoDecodeMemoryMode ?? prepared.reference?.videoDecodeMemoryMode
    let precision = prepared.text?.videoDecodePrecision ?? prepared.reference?.videoDecodePrecision ?? .defaultPrecision
    let decodeStarted=Date()
    let png = try H3ImageOutput.decode(videoRows: sampled.rows.video, geometry: geometry,
      decoder: prepared.decoder, mode: prepared.mode, selection: prepared.selection,
      memoryMode: memory, precision: precision)
    timings["imageDecode"] = Date().timeIntervalSince(decodeStarted)
    try Task.checkCancellation()
    try png.write(to: staging.appendingPathComponent("image.png"), options: .withoutOverwriting)
    result["asset"] = ["path": output.appendingPathComponent("image.png").path,
      "width": geometry.width, "height": geometry.height]
    result["receiptPath"] = output.appendingPathComponent("receipt.json").path
    result["stageSeconds"] = timings; result["totalSeconds"] = Date().timeIntervalSince(started)
    try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
      .write(to: staging.appendingPathComponent("receipt.json"), options: .withoutOverwriting)
    try manager.moveItem(at: staging, to: output)
    return result
  }
}
