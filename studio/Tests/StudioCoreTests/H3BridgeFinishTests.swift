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

  func testSourceSizeDraftAndThreeStepBaselineOmitConditioning() throws {
    let root = try temporary(), take = try savedTake(root)
    var models = H3BridgeModels()
    models[.videoVAE] = "/conv"; models[.transformer] = "/dev"
    for mode in [H3BridgeFinishMode.draft, .refinement] {
      let plan = H3BridgeFinishPlan(mode: mode, scale: .source, source: take, models: models)
      let request = try plan.finishRequest(reference: nil, ffmpeg: root)
      XCTAssertNil(request["msr"])
      XCTAssertEqual(request["mode"] as? String, mode == .draft ? "decode" : "refine")
      XCTAssertEqual(request["connector"] as? String, mode == .draft ? nil : "/dev/pages/fixed.safetensors")
    }
    XCTAssertEqual(H3BridgeComponent.required(for: .draft, upscale: false), [.bridge, .videoVAE])
    var source = try XCTUnwrap(take.jointLatentArtifact)
    source.width = 896; source.height = 512; source.generatedFrames = 124
    XCTAssertEqual(H3BridgeScale.oneAndHalf.canvas(source)?.width, 1344)
    XCTAssertEqual(H3BridgeScale.oneAndHalf.canvas(source)?.height, 768)
    XCTAssertNil(H3BridgeScale.double.canvas(source))
  }

  func testMSRUsesOnlyUpscaledSubjectPNGAndOriginalPCM() throws {
    let root = try temporary(), take = try savedTake(root), fm = FileManager.default
    var models = H3BridgeModels()
    for field in H3BridgeComponent.allCases {
      let url = root.appendingPathComponent(field.rawValue)
      if field.directory { try fm.createDirectory(at: url, withIntermediateDirectories: false) }
      else { try Data([0]).write(to: url) }
      models[field] = url.path
    }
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
    try script(finisher, "mkdir finish\ncp source.wav finish/presentation.wav\ntouch finish/render.mp4")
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
