import AVFoundation
import CryptoKit
import Foundation
import InferenceContracts
import XCTest
@testable import StudioCore

final class H3BridgeFinishTests: XCTestCase {
  private func temporary() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
    addTeardownBlock { try? FileManager.default.removeItem(at: url) }
    return url
  }

  private func audio(_ url: URL, frames: Int, sample: Float = 0.125) throws {
    let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 32_000, channels: 2))
    let data = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
    let channels = try XCTUnwrap(data.floatChannelData)
    data.frameLength = data.frameCapacity
    for channel in 0..<2 { channels[channel].update(repeating: sample * Float(channel + 1), count: frames) }
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try file.write(from: data)
  }

  private func savedTake(_ root: URL) throws -> RenderVersion {
    let fm = FileManager.default, joint = root.appendingPathComponent("joint-latents")
    try fm.createDirectory(at: joint, withIntermediateDirectories: false)
    let frames = 73, audioFloats = 2 * Int((Double(frames) / 24 * 40).rounded(.toNearestOrEven)) * 32
    let video = 22 * 96, bytes = Data(count: (audioFloats + video) * 4)
    let hash = NativeHeadlessJob.hash(bytes)
    try bytes.write(to: joint.appendingPathComponent("joint-latents.f32"))
    let metadata: [String: Any] = ["format": "weetodd-h3-swift-joint-latents-v1", "task": "t2va", "width": 32,
      "height": 32, "generatedFrames": frames, "componentIdentity": String(repeating: "b", count: 64),
      "videoFloats": video, "audioFloats": audioFloats, "payloadBytes": bytes.count, "payloadSHA256": hash]
    let manifest = joint.appendingPathComponent("manifest.json"), json = try JSONSerialization.data(withJSONObject: metadata)
    try json.write(to: manifest)
    let artifact = try XCTUnwrap(H3JointLatentArtifact.adopt(metadata: ["jointLatentManifest": manifest.path,
      "jointLatentManifestSHA256": NativeHeadlessJob.hash(json), "jointLatentPayloadSHA256": hash]))
    let recipe = root.appendingPathComponent("studio-recipe.json")
    try Data(#"{"engine":"h3","config":{"seed":42},"prompt":"Blue cup dialogue"}"#.utf8).write(to: recipe)
    try audio(root.appendingPathComponent("audio.wav"), frames: Int((Double(frames) / 24 * 32_000).rounded(.toNearestOrEven)))
    return RenderVersion(path: root.appendingPathComponent("render.mp4").path, seed: 42, prompt: "Blue cup dialogue",
      recipePath: recipe.path, jointLatentArtifact: artifact)
  }

  private func script(_ url: URL, _ code: String) throws {
    try Data(("#!/bin/sh\nset -eu\n" + code).utf8).write(to: url)
    try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
  }

  private func modelFiles(_ root: URL) throws -> H3BridgeModels {
    var models = H3BridgeModels()
    for field in H3BridgeComponent.allCases {
      let url = root.appendingPathComponent(field.rawValue)
      if field.directory { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false) }
      else { try Data([0]).write(to: url) }
      models[field] = url.path
    }
    let distilled = URL(fileURLWithPath: models[.distilledTransformer])
    let pages = distilled.appendingPathComponent("pages")
    try FileManager.default.createDirectory(at: pages, withIntermediateDirectories: false)
    try Data([0]).write(to: pages.appendingPathComponent("fixed.safetensors"))
    try Data(#"{"format":"weetodd-ltx25-transformer-paged-q8-v1","source":"ltx-2.5-22b-distilled-transformer-bf16.safetensors"}"#.utf8)
      .write(to: distilled.appendingPathComponent("paged_manifest.json"))
    return models
  }

  private func finishWorker(_ url: URL) throws {
    try script(url, #"""
    stage=$(/usr/bin/plutil -extract output raw "$1")
    mode=$(/usr/bin/plutil -extract mode raw "$1")
    latent=$(/usr/bin/plutil -extract latent raw "$1")
    test -f "$latent" && test -f source.wav
    mkdir "$stage"
    cp source.wav "$stage/presentation.wav"
    printf '%s' "$mode" > "$stage/render.mp4"
    if [ "$mode" = refine ]; then touch "$stage/refined.safetensors"; fi
    { printf '{"mode":"%s","request":' "$mode"; cat "$1"; printf '}'; } > "$stage/receipt.json"
    """#)
  }

  func testSourceSizeDraftAndThreeStepBaselineOmitConditioning() throws {
    let root = try temporary(), take = try savedTake(root)
    var models = H3BridgeModels()
    models[.videoVAE] = "/conv"; models[.transformer] = "/dev"
    for mode in [H3BridgeFinishMode.draft, .refinement] {
      let plan = H3BridgeFinishPlan(mode: mode, scale: .source, source: take, models: models)
      let request = try plan.finishRequest(reference: nil, ffmpeg: root)
      XCTAssertNil(request["msr"])
      XCTAssertNil(request["cq"])
      XCTAssertNil(request["detailAdapter"])
      XCTAssertEqual(request["mode"] as? String, mode == .draft ? "decode" : "refine")
      XCTAssertEqual(request["connector"] as? String, mode == .draft ? nil : "/dev/pages/fixed.safetensors")
    }
    XCTAssertEqual(H3BridgeComponent.required(for: .draft, upscale: false), [.bridge, .videoVAE])
    XCTAssertEqual(H3BridgeComponent.required(for: .draft, upscale: false, enhancements: .init(refineDetails: true)),
      [.bridge, .videoVAE, .gemma, .distilledTransformer, .detailAdapter])
    var source = try XCTUnwrap(take.jointLatentArtifact)
    source.width = 896; source.height = 512; source.generatedFrames = 124
    XCTAssertEqual(H3BridgeScale.oneAndHalf.canvas(source)?.width, 1344)
    XCTAssertEqual(H3BridgeScale.oneAndHalf.canvas(source)?.height, 768)
    XCTAssertNil(H3BridgeScale.double.canvas(source))
  }

  func testMSRUsesOnlyUpscaledSubjectPNGAndOriginalPCM() throws {
    let root = try temporary(), take = try savedTake(root), fm = FileManager.default
    let models = try modelFiles(root)
    let original = root.appendingPathComponent("external.png")
    try Data("original".utf8).write(to: original)
    let relay = root.appendingPathComponent("relay"), relayModels = root.appendingPathComponent("x2")
    try fm.createDirectory(at: relayModels, withIntermediateDirectories: false)
    for file in NativeRelayVSRScale.x2.checkpointNames { try Data([0]).write(to: relayModels.appendingPathComponent(file)) }
    try script(relay, #"""
    test "$1" = --studio && test "$2" = image && test "$5" = --models
    test -f "$3"
    printf '%s' 'upscaled' > "$4"
    """#)
    let worker = root.appendingPathComponent("h3"), finisher = root.appendingPathComponent("finisher")
    try script(worker, #"""
    if [ "$1" = prepare-ltx-source ]; then
      mkdir "${13}"; touch "${13}/upscaled.safetensors"
    else
      test "$1" = convert-ltx-latent && test -f "$3"; touch "${13}"
    fi
    """#)
    try finishWorker(finisher)
    let directory = root.appendingPathComponent("new-job"), plan = H3BridgeFinishPlan(mode: .msr, scale: .double,
      source: take, models: models, referenceImage: original.path, strength: 1.75, upscaleReference: true)
    var progress: [String] = []
    let result = try plan.run(directory: directory, worker: worker, finisher: finisher, ffmpeg: URL(fileURLWithPath: "/usr/bin/true"),
      relayWorker: relay, relayModels: relayModels, cancellation: .init(), progress: { progress.append($0) })
    let request = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("finish.json"))) as? [String: Any])
    let msr = try XCTUnwrap(request["msr"] as? [String: Any])
    let ref = URL(fileURLWithPath: try XCTUnwrap(msr["image"] as? String))
    XCTAssertEqual(try String(contentsOf: ref, encoding: .utf8), "upscaled")
    XCTAssertEqual(msr["strength"] as? Double, 1.75)
    XCTAssertEqual(msr["adapter"] as? String, models[.msrAdapter])
    XCTAssertEqual(request["sourcePCM"] as? String, "source.wav")
    XCTAssertEqual(try String(contentsOf: original, encoding: .utf8), "original")
    XCTAssertTrue(fm.fileExists(atPath: result.path))
    XCTAssertEqual(progress, ["Upscaling the MSR reference with RelayVSR", "Upscaling the H3 latent", "Converting the H3 latent", "MSR refinement"])
    let tampered = root.appendingPathComponent("changed.wav")
    try audio(tampered, frames: 97_333, sample: 0.25)
    XCTAssertThrowsError(try plan.verifyPresentationAudio(source: take.h3BridgeSourceFile("audio.wav"), rendered: tampered, frames: 73))
  }

  func testDiscoversCQAndOfficialDetailAdaptersAndBothTransformerFamilies() throws {
    let root = try temporary(), take = try savedTake(root), fm = FileManager.default
    let family = root.appendingPathComponent("WeeTodd/LoRAs/LTX-2.5")
    let cq = family.appendingPathComponent("CQdesign/ltx2.5-CQ-enhancer-lora-V2.safetensors")
    let detail = family.appendingPathComponent("Refine-Details/ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors")
    for file in [cq, detail] {
      try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
      try Data([0]).write(to: file)
    }
    let profiles = root.appendingPathComponent("Profiles")
    try fm.createDirectory(at: profiles, withIntermediateDirectories: false)
    for kind in ["dev", "distilled"] {
      let transformer = root.appendingPathComponent("ltx-2.5-22b-\(kind)-transformer-q8-paged")
      try fm.createDirectory(at: transformer, withIntermediateDirectories: false)
      let profile: [String: Any] = ["engine": "ltx25", "components": ["transformer_path": transformer.path]]
      try JSONSerialization.data(withJSONObject: profile).write(to: profiles.appendingPathComponent(kind + ".json"))
    }
    let discovered = H3BridgeModels.discover(take: take, profiles: profiles, library: root.path, learnedUpscaler: nil)
    XCTAssertEqual(discovered[.cqAdapter], cq.path)
    XCTAssertEqual(discovered[.detailAdapter], detail.path)
    XCTAssertEqual(discovered[.transformer], root.appendingPathComponent("ltx-2.5-22b-dev-transformer-q8-paged").path)
    XCTAssertEqual(discovered[.distilledTransformer], root.appendingPathComponent("ltx-2.5-22b-distilled-transformer-q8-paged").path)
  }

  func testCQAndDetailStagesHaveSeparateAdaptersAndPublishFinalReceipt() throws {
    let root = try temporary(), take = try savedTake(root), models = try modelFiles(root)
    let identity = URL(fileURLWithPath: "/usr/bin/true")
    let conversion = root.appendingPathComponent("converter"), finisher = root.appendingPathComponent("finisher")
    try script(conversion, #"touch "${13}""#)
    try finishWorker(finisher)
    for mode in [H3BridgeFinishMode.draft, .refinement, .msr] {
      let enhancements = H3BridgeFinishEnhancements(cqStrength: mode == .draft ? nil : 0.5, refineDetails: true)
      let job = root.appendingPathComponent(mode.rawValue)
      let plan = H3BridgeFinishPlan(mode: mode, scale: .source, source: take, models: models,
        referenceImage: mode == .msr ? take.recipePath : nil, enhancements: enhancements)
      let movie = try plan.run(directory: job, worker: conversion, finisher: finisher, ffmpeg: identity,
        cancellation: .init(), progress: { _ in })
      let version = plan.version(movie: movie, duration: 73.0/24)
      let reopened = try JSONDecoder().decode(RenderVersion.self, from: JSONEncoder().encode(version))
      XCTAssertEqual(reopened.bridgeFinishLabel, plan.label)
      XCTAssertEqual(reopened.bridgeSourceVersionID, take.id)
      XCTAssertEqual(reopened.bridgeFinishEnhancements, enhancements)
      XCTAssertEqual(reopened.path, job.appendingPathComponent("refine-details/render.mp4").path)
      XCTAssertEqual(reopened.recipePath, job.appendingPathComponent("refine-details/receipt.json").path)
      XCTAssertEqual(try String(contentsOf: movie, encoding: .utf8), "refine-details")
      let receipt = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: reopened.recipePath))) as? [String: Any])
      let detail = try XCTUnwrap(receipt["request"] as? [String: Any])
      XCTAssertEqual(detail["mode"] as? String, "refine-details")
      XCTAssertEqual(detail["latent"] as? String, mode == .draft ? "converted.safetensors" : "finish/refined.safetensors")
      XCTAssertEqual(detail["transformer"] as? String, models[.distilledTransformer])
      XCTAssertEqual(detail["connector"] as? String, models[.distilledTransformer] + "/pages/fixed.safetensors")
      XCTAssertEqual(detail["detailAdapter"] as? String, models[.detailAdapter])
      XCTAssertEqual(detail["sourcePCM"] as? String, "source.wav")
      XCTAssertEqual(detail["sourceRecipe"] as? String, "studio-recipe.json")
      XCTAssertNil(detail["cq"]); XCTAssertNil(detail["msr"]); XCTAssertNil(detail["distillLoRA"]); XCTAssertNil(detail["audioVAE"])
      let first = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: job.appendingPathComponent("finish.json"))) as? [String: Any])
      if mode != .draft {
        let cq = try XCTUnwrap(first["cq"] as? [String: Any])
        XCTAssertEqual(cq["strength"] as? Double, 0.5)
        XCTAssertEqual(cq["adapter"] as? String, models[.cqAdapter])
        XCTAssertEqual(first["transformer"] as? String, models[.transformer])
        XCTAssertEqual(first["msr"] != nil, mode == .msr)
      }
      XCTAssertNil(first["detailAdapter"])
    }
  }

  func testIncorrectFinalReceiptDoesNotPublishIntermediateVersion() throws {
    let root = try temporary(), take = try savedTake(root), models = try modelFiles(root)
    let conversion = root.appendingPathComponent("convert"), finisher = root.appendingPathComponent("finish-worker")
    let good = root.appendingPathComponent("produce-stage")
    try script(conversion, #"touch "${13}""#)
    try finishWorker(good)
    try script(finisher, #"""
    if [ "$(/usr/bin/plutil -extract mode raw "$1")" = refine-details ]; then
      cp -R finish refine-details
    else
      exec "$(dirname "$0")/produce-stage" "$1"
    fi
    """#)
    let plan = H3BridgeFinishPlan(mode: .draft, scale: .source, source: take, models: models,
      enhancements: .init(refineDetails: true))
    XCTAssertThrowsError(try plan.run(directory: root.appendingPathComponent("job"), worker: conversion,
      finisher: finisher, ffmpeg: URL(fileURLWithPath: "/usr/bin/true"), cancellation: .init(), progress: { _ in })) {
      XCTAssertTrue($0.localizedDescription.contains("receipt does not match"))
    }
  }

  func testInvalidCQOnDraftAndMissingDistilledManifestFailBeforeConversion() throws {
    let root = try temporary(), take = try savedTake(root), models = try modelFiles(root)
    for (mode, strength) in [(H3BridgeFinishMode.draft, 0.5), (.refinement, 3.5)] {
      let plan = H3BridgeFinishPlan(mode: mode, scale: .source, source: take, models: models,
        enhancements: .init(cqStrength: strength))
      XCTAssertThrowsError(try plan.finishRequest(reference: nil, ffmpeg: root))
    }
    var swapped = models
    swapped[.distilledTransformer] = models[.transformer]
    let plan = H3BridgeFinishPlan(mode: .refinement, scale: .source, source: take, models: swapped,
      enhancements: .init(refineDetails: true))
    let job = root.appendingPathComponent("job"), identity = URL(fileURLWithPath: "/usr/bin/true")
    XCTAssertThrowsError(try plan.run(directory: job, worker: identity, finisher: identity,
      ffmpeg: identity, cancellation: .init(), progress: { _ in })) { error in
        XCTAssertTrue(error.localizedDescription.contains("unmerged"))
      }
    XCTAssertFalse(FileManager.default.fileExists(atPath: job.path))
    var older = take
    older.bridgeFinishMode = .refinement
    let reopened = try JSONDecoder().decode(RenderVersion.self, from: JSONEncoder().encode(older))
    XCTAssertNil(reopened.bridgeFinishEnhancements)
    XCTAssertEqual(reopened.bridgeFinishLabel, "Three-step refinement")
  }

  func testCollectedTakeRetainsOriginalRecipeAndPCM() throws {
    let root = try temporary(), take = try savedTake(root)
    var project = StudioProject(), clip = Clip(engine: .h3)
    clip.versions = [take]; project.clips = [clip]
    let media = root.appendingPathComponent("Media")
    try FileManager.default.createDirectory(at: media, withIntermediateDirectories: false)
    var collected = try ProjectStorage.collectH3CreativeMedia(project, to: media)
    ProjectStorage.mapPaths(&collected) { $0.hasPrefix("Media/") ? root.appendingPathComponent($0).path : $0 }
    let result = collected.clips[0].versions[0]
    try result.jointLatentArtifact?.verify()
    for name in ["studio-recipe.json", "audio.wav"] {
      let file = result.h3BridgeSourceFile(name)
      XCTAssertTrue(file.path.hasPrefix(media.path + "/"))
      XCTAssertEqual(try Data(contentsOf: take.h3BridgeSourceFile(name)), try Data(contentsOf: file))
    }
  }
}
