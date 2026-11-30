import AVFoundation
import XCTest
@testable import WeeToddStudio

final class SourceReviewPlayerTests: XCTestCase {
  private func movie(ticks: [Int64], scale: Int32) async throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mov")
    addTeardownBlock { try? FileManager.default.removeItem(at: url) }
    let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
      AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 64
    ])
    input.mediaTimeScale = scale
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
    writer.add(input)
    guard writer.startWriting() else { throw try XCTUnwrap(writer.error) }
    writer.startSession(atSourceTime: .zero)
    for (index, tick) in ticks.enumerated() {
      var pixel: CVPixelBuffer?
      CVPixelBufferCreate(nil, 64, 64, kCVPixelFormatType_32BGRA, nil, &pixel)
      let frame = try XCTUnwrap(pixel)
      CVPixelBufferLockBaseAddress(frame, [])
      memset(CVPixelBufferGetBaseAddress(frame), Int32(index * 3 % 256), CVPixelBufferGetDataSize(frame))
      CVPixelBufferUnlockBaseAddress(frame, [])
      while !input.isReadyForMoreMediaData, writer.status == .writing { try await Task.sleep(nanoseconds: 1_000_000) }
      guard adaptor.append(frame, withPresentationTime: CMTime(value: tick, timescale: scale)) else {
        throw try XCTUnwrap(writer.error)
      }
    }
    writer.endSession(atSourceTime: CMTime(value: ticks.last! + ticks[1], timescale: scale))
    input.markAsFinished()
    await writer.finishWriting()
    XCTAssertEqual(writer.status, .completed)
    return url
  }

  @MainActor private func wait(_ condition: () -> Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
    for _ in 0..<300 where !condition() { try await Task.sleep(nanoseconds: 10_000_000) }
    XCTAssertTrue(condition(), file: file, line: line)
  }

  @MainActor func testVariableFrameRateUsesRealPresentationSamplesAndMovieTimescale() async throws {
    let ticks: [Int64] = [0, 1001, 3101, 4200, 5161]
    let url = try await movie(ticks: ticks, scale: 30000)
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
    let clock = try await SourceReviewClock(asset: asset)
    let time = CMTime(value: 3101, timescale: 30000)
    XCTAssertEqual(clock.position(at: CMTime(value: 4199, timescale: 30000)), time)
    XCTAssertEqual(clock.position(at: time).timescale, clock.scale)
    XCTAssertEqual(clock.frame(at: time, step: -1), CMTime(value: 1001, timescale: 30000))
    XCTAssertEqual(clock.frame(at: time, step: 1), CMTime(value: 4200, timescale: 30000))
    XCTAssertEqual(clock.frameIndex(at: time), 2)
  }

  @MainActor func testNativeSteppingNavigationAndPausedRestoreAt24FPS() async throws {
    let url = try await movie(ticks: (0..<36).map(Int64.init), scale: 24)
    let player = SourceReviewTransport()
    defer { player.close() }
    let start = CMTime(value: 7, timescale: 24)
    var saved = start
    await player.open(url: url, position: saved, loop: nil) { saved = $0 }
    try await wait { player.isReady && player.player.currentTime() == start }
    player.step(1)
    player.step(1)
    player.step(-1)
    let target = CMTime(value: 8, timescale: 24)
    try await wait { player.player.currentTime() == target }
    XCTAssertEqual(saved, target)
    XCTAssertEqual(player.clock?.frameIndex(at: saved), 8)
    player.play()
    try await wait { saved >= CMTime(value: 11, timescale: 24) }
    NotificationCenter.default.post(name: Notification.Name("WeeToddReviewWillNavigate"), object: nil)
    XCTAssertFalse(player.isPlaying)
    XCTAssertEqual(player.player.rate, 0)
    XCTAssertEqual(saved, player.clock?.position(at: player.player.currentTime()))
    let parked = saved
    player.close()
    // A stale playback completion or tick must never write to the next project, even for the same URL.
    var restored = parked
    await player.open(url: url, position: restored, loop: nil) { restored = $0 }
    try await wait { player.isReady && player.player.currentTime() == parked }
    try await Task.sleep(nanoseconds: 90_000_000)
    let generator = AVAssetImageGenerator(asset: try XCTUnwrap(player.player.currentItem?.asset))
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = .zero
    let decoded = try await generator.image(at: player.player.currentTime())
    XCTAssertEqual(decoded.actualTime, parked)
    XCTAssertEqual(restored, parked)
    XCTAssertEqual(saved, parked)
    XCTAssertFalse(player.isPlaying)
    XCTAssertEqual(player.player.rate, 0)
  }

  @MainActor func testWordLoopUsesItsExactAudioBoundaryAndRepeatsUntilPaused() async throws {
    let url = try await movie(ticks: (0..<24).map(Int64.init), scale: 24)
    let range = CMTimeRange(start: CMTime(value: 75, timescale: 1000), end: CMTime(value: 251, timescale: 1000))
    let player = SourceReviewTransport()
    defer { player.close() }
    var frames: [CMTime] = []
    await player.open(url: url, position: .zero, loop: range) { frames.append($0) }
    try await wait { player.isReady }
    player.play(from: range.start)
    XCTAssertEqual(player.player.currentItem?.forwardPlaybackEndTime, range.end)
    try await wait { zip(frames, frames.dropFirst()).contains { $0.0 > $0.1 } }
    XCTAssertTrue(player.isPlaying)
    player.pause()
    let stopped = player.position
    try await Task.sleep(nanoseconds: 150_000_000)
    XCTAssertEqual(player.position, stopped)
    player.setLoop(nil)
    player.play()
    XCTAssertFalse(player.player.currentItem!.forwardPlaybackEndTime.isValid)
  }
}
