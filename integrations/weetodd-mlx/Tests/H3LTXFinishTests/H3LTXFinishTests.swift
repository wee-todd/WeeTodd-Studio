import AppKit
import AVFoundation
import MLX
import XCTest
@testable import WeeToddH3LTXFinish

final class H3LTXFinishTests: XCTestCase {
  private func request(mode: String = "refine", strength: Float? = nil) throws -> Request {
    var json: [String: Any] = ["mode": mode, "output": "out", "videoVAE": "vae"]
    if let strength {
      json["msr"] = ["adapter": "msr.safetensors", "image": "subject.png", "strength": strength] as [String: Any]
    }
    return try JSONDecoder().decode(Request.self, from: JSONSerialization.data(withJSONObject: json))
  }

  func testOptionalMSRRequiresRefineAndSupportedStrength() throws {
    let target = try BridgeGeometry(width: 64, height: 64, frames: 5, fps: 24).model
    let root = FileManager.default.temporaryDirectory
    for mode in ["decode", "encode-rgb", "refine"] {
      XCTAssertNil(try request(mode: mode).subject(at: root, target: target, maximumOwnedBufferBytes: 2 << 30))
    }
    for mode in ["decode", "encode-rgb"] {
      XCTAssertThrowsError(try request(mode: mode, strength: 1).subject(at: root, target: target, maximumOwnedBufferBytes: 2 << 30)) {
        XCTAssertTrue(String(describing: $0).contains("requires refine"))
      }
    }
    for strength: Float in [-1, 0, 3.01] {
      XCTAssertThrowsError(try request(strength: strength).subject(at: root, target: target, maximumOwnedBufferBytes: 2 << 30)) {
        XCTAssertTrue(String(describing: $0).contains("strength"))
      }
    }
  }

  func testMSRAddsCleanSlotRowsAfterUnchangedTargetNoise() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes:nil, pixelsWide:64, pixelsHigh:64,
      bitsPerSample:8, samplesPerPixel:3, hasAlpha:false, isPlanar:false, colorSpaceName:.deviceRGB,
      bytesPerRow:0, bitsPerPixel:0))
    try XCTUnwrap(bitmap.representation(using:.png, properties:[:])).write(to:root.appendingPathComponent("subject.png"))
    try Data([1]).write(to:root.appendingPathComponent("msr.safetensors"))
    let target = try BridgeGeometry(width: 64, height: 64, frames: 5, fps: 24).model
    let msr = try XCTUnwrap(request(strength: 0.75).subject(at: root, target: target, maximumOwnedBufferBytes: 2 << 30))
    XCTAssertEqual(msr.strength, 0.75)
    XCTAssertEqual(msr.guide.geometry.frames, 33)
    XCTAssertEqual(msr.guide.imageSHA256.count, 64)
    let layout = msr.guide.layout, guideRows = msr.guide.geometry.videoTokens
    XCTAssertEqual(layout.groupRows, [target.videoTokens,guideRows])
    XCTAssertEqual(layout.positions[target.videoTokens*3], msr.guide.geometry.videoPositions[0] - 1/24)
    try Device.withDefaultDevice(.cpu) {
      let cleanVideo = MLXArray.ones([target.videoTokens,128]), cleanAudio = MLXArray.ones([target.audioFrames,128])
      let sigma: Float = 0.909375
      let targets = bridgeNoisedTargets(video: cleanVideo, audio: cleanAudio, seed: 42, sigma: sigma)
      let (next, videoKey) = MLXRandom.split(key: MLXRandom.key(42))
      let (_, audioKey) = MLXRandom.split(key: next)
      let baselineVideo = cleanVideo*(1-sigma) + MLXRandom.normal(cleanVideo.shape, key:videoKey)*sigma
      let baselineAudio = cleanAudio*(1-sigma) + MLXRandom.normal(cleanAudio.shape, key:audioKey)*sigma
      let reference = MLXArray.ones([guideRows,128])*3
      let prepared = try layout.prepare(generated: targets.video, references: [reference])
      XCTAssertEqual(prepared.latent[0..<target.videoTokens].asArray(Float.self), baselineVideo.asArray(Float.self))
      XCTAssertEqual(targets.audio.asArray(Float.self), baselineAudio.asArray(Float.self))
      XCTAssertEqual(prepared.latent[target.videoTokens...].asArray(Float.self), reference.asArray(Float.self))
      XCTAssertEqual(prepared.condition.mask, [Float](repeating:1,count:target.videoTokens) + [Float](repeating:0,count:guideRows))
      XCTAssertEqual(prepared.attentionTemplates.shape, [2,layout.videoTokens])
    }
  }

  func testCQRequiresVerifiedVideoV2WeightsAndRefineMode() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try Data("wrong checkpoint".utf8).write(to: root.appendingPathComponent("candidate"))
    func request(_ mode: String, strength: Double) throws -> Request {
      let spec: [String: Any] = ["mode": mode, "videoVAE":"vae", "output":"out",
        "cq": ["adapter":"candidate", "strength":strength]]
      return try JSONDecoder().decode(Request.self, from: JSONSerialization.data(withJSONObject: spec))
    }
    for mode in ["decode", "encode-rgb", "refine-details"] {
      XCTAssertThrowsError(try request(mode, strength: 0.5).cqEnhancer(at: root))
    }
    for strength in [-0.1, 0, 4] {
      XCTAssertThrowsError(try request("refine", strength: strength).cqEnhancer(at: root))
    }
    XCTAssertThrowsError(try request("refine", strength: 0.5).cqEnhancer(at: root))
  }

  func testPublishingPreflightRequiresExactEncoderNamesAndSuccessfulDiscovery() throws {
    let list = " V.S..D ffv1 FFmpeg video codec 1\n V....D libx264 H.264\n A....D aac AAC\n A..... pcm_f32le PCM"
    XCTAssertNoThrow(try BridgeBenchmark.requirePublishingEncoders(list))
    XCTAssertThrowsError(try BridgeBenchmark.requirePublishingEncoders(list.replacingOccurrences(of:"libx264 ",with:"libx264rgb ")))
    XCTAssertThrowsError(try BridgeBenchmark.checkFFmpeg(URL(fileURLWithPath:"/usr/bin/false")))
  }

  func testNormalizedBridgeShapeAndCausalTail() throws {
    let geometry = try BridgeGeometry(width:1344,height:768,frames:124,fps:24)
    XCTAssertEqual(geometry.model.frames,129)
    XCTAssertEqual(geometry.model.audioFrames,135)
    XCTAssertEqual(geometry.shape,[17,24,42,128])
    let roundTrip = try BridgeGeometry(metadata:geometry.metadata, tensorShape:[17,24,42,128], dtype:"F32")
    XCTAssertEqual(roundTrip.frames,124)
    XCTAssertThrowsError(try BridgeGeometry(metadata:geometry.metadata, tensorShape:[16,24,42,128], dtype:"F32"))
    var wrong = geometry.metadata
    wrong["normalization"] = "raw"
    XCTAssertThrowsError(try BridgeGeometry(metadata:wrong, tensorShape:[17,24,42,128], dtype:"F32"))
    wrong = geometry.metadata
    wrong["fps"] = "25"
    XCTAssertThrowsError(try BridgeGeometry(metadata:wrong, tensorShape:[17,24,42,128], dtype:"F32"))
  }

  func testPCMPreflightChecksBothChannelsAndTheEntireTail() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory:true)
    try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false)
    defer { try? FileManager.default.removeItem(at:dir) }
    let geometry = try BridgeGeometry(width:64,height:64,frames:5,fps:24)
    let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate:32000,channels:2))
    for (i, sample) in [Float.zero, .nan, .infinity].enumerated() {
      let filename = "source-\(i).wav"
      let url = dir.appendingPathComponent(filename)
      try autoreleasepool {
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let wav = try AVAudioFile(forWriting:url, settings:settings)
        let data = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat:format,frameCapacity:6700))
        data.frameLength = 6700
        let channels = try XCTUnwrap(data.floatChannelData)
        for ch in 0..<2 { channels[ch].initialize(repeating:0,count:6700) }
        channels[i % 2][6699] = sample
        try wav.write(from:data)
      }
      let json: [String:String] = ["mode":"decode", "output":"out", "videoVAE":"vae", "sourcePCM":filename]
      let request = try JSONDecoder().decode(Request.self,from:JSONSerialization.data(withJSONObject:json))
      if sample.isFinite {
        XCTAssertEqual(try request.pcm(at:dir,geometry:geometry).samples,6667)
      } else {
        XCTAssertThrowsError(try request.pcm(at:dir,geometry:geometry)) { error in
          XCTAssertTrue(String(describing:error).contains("nonfinite"))
        }
      }
    }
  }

  func testSourcePCMTrimsOnlyNativeRounding() throws {
    let geometry = try BridgeGeometry(width:1344,height:768,frames:124,fps:24)
    XCTAssertEqual(try geometry.visibleSamples(sourceCount:165600,sampleRate:32000),165333)
    XCTAssertEqual(try geometry.visibleSamples(sourceCount:165200,sampleRate:32000),165200)
    XCTAssertThrowsError(try geometry.visibleSamples(sourceCount:168000,sampleRate:32000))
    XCTAssertThrowsError(try geometry.visibleSamples(sourceCount:165600,sampleRate:48000))
    XCTAssertThrowsError(try BridgeGeometry(width:1344,height:768,frames:121,fps:24))
  }
}
