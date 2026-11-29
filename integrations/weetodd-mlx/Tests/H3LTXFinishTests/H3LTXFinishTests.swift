import AVFoundation
import XCTest
@testable import WeeToddH3LTXFinish

final class H3LTXFinishTests: XCTestCase {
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
