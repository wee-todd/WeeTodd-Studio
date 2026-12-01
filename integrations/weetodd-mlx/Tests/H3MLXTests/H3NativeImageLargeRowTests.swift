import Foundation
import MLX
import XCTest
@testable import H3MLX

final class H3NativeImageLargeRowTests: XCTestCase {
  /// Real one-block qualification crosses both dense attention and input projection limits
  /// without starting a six-step 16K-square render.
  func testCalibratedBlockWithLargeNativeCanvasWhenRequested() throws {
    guard let path = ProcessInfo.processInfo.environment["WEETODD_H3_IMAGE_LARGE_BLOCK"] else {
      throw XCTSkip("Set WEETODD_H3_IMAGE_LARGE_BLOCK to the calibrated native image transformer.")
    }
    let geometry = try H3Geometry(width: 16_384, height: 4_128, stillImageMode: .nativeImage)
    let layout = try H3PackedLayout(geometry: geometry, textTags: [1, 1], anchors: [])
    _ = try H3ImageMemoryPlan.checkDevice(rows: layout.tags.count, geometry: geometry)
    let schedule = try H3Schedule(sigmas: H3ImageLCMSampler.sigmas)
    let plan = try H3RowSchedule(layout: layout, video: schedule, audio: schedule)
    let state = try H3DiTState(checkpointURL: URL(fileURLWithPath: path), layout: layout,
      textEmbeddings: .ones([1, 2, 5120], dtype: .bfloat16), timestepTable: plan.table,
      blockCount: 1, allowNativeImage: true)
    defer { state.unload() }
    let started = Date()
    let result = try state.predict(videoLatents: .ones([1, geometry.videoRows, 96]),
      audioLatents: .zeros([1, 0, 32]), timestepIndices: plan.indicesByStep[0])
    XCTAssertEqual(result.video.shape, [1, 66_048, 96])
    XCTAssertEqual(result.audio.shape, [1, 0, 32])
    XCTAssertTrue(all(isFinite(result.video)).item(Bool.self))
    XCTAssertGreaterThan(max(abs(result.video)).item(Float.self), 0)
    print("Native H3 image block: packedRows=\(layout.tags.count) seconds=\(Date().timeIntervalSince(started)) peakBytes=\(Memory.peakMemory)")
  }
}
