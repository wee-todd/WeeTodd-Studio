import Foundation
import ImageIO
import MLX
import XCTest
@testable import H3MLX

final class H3NativeImageTests: XCTestCase {
  func testImageGeometryHasNoAudioAndAdmitsPublisherCanvases() throws {
    for (width, height) in [(4096,4096),(4736,3552),(3552,4736),(5472,3072),(16_384,9_216),(32,16_384),(16_384,16_384)] {
      let geometry = try H3Geometry(width: width, height: height, stillImageMode: .nativeImage)
      XCTAssertEqual(geometry.videoLatentFrames, 1)
      XCTAssertEqual(geometry.audioRows, 0)
      let packed = try H3PackedLayout(geometry: geometry, textTags: [1,1], anchors: [])
      XCTAssertEqual(packed.tags.count, 2 + width * height / 1024)
      XCTAssertFalse(packed.tags.contains(2))
    }
    XCTAssertThrowsError(try H3Geometry(width: 16_416, height: 32, stillImageMode: .nativeImage))
    XCTAssertThrowsError(try H3Geometry(width: 16_383, height: 32, stillImageMode: .nativeImage))
    XCTAssertThrowsError(try H3Geometry(width: 16_384, height: 32, stillImageMode: .singleLatent))
    XCTAssertThrowsError(try H3Geometry(width: 16_384, height: 32, durationSeconds: 2.5))
  }

  func testFullNativeSquareKeepsReferenceRowsAndChecksMetalBeforeAllocation() throws {
    let geometry = try H3Geometry(width: 16_384, height: 16_384, stillImageMode: .nativeImage)
    let layout = try H3ReferenceLayout(geometry: geometry, textTags: [1, 0, 1],
      references: [.image(latentHeight: 64, latentWidth: 64)])
    XCTAssertEqual(layout.conditionVideoIndices.count, 1024)
    XCTAssertEqual(layout.targetVideoIndices.count, 262_144)
    XCTAssertTrue(layout.audioIndices.isEmpty)
    let plan = try H3ImageMemoryPlan(rows: layout.tags.count, geometry: geometry)
    XCTAssertNoThrow(try plan.validate(workingSet: plan.estimatedBytes, available: plan.estimatedBytes,
      maxBuffer: plan.largestBufferBytes))
    XCTAssertThrowsError(try plan.validate(workingSet: plan.estimatedBytes, available: 8 << 30,
      maxBuffer: plan.largestBufferBytes))
    XCTAssertThrowsError(try plan.validate(workingSet: plan.estimatedBytes, available: plan.estimatedBytes,
      maxBuffer: plan.largestBufferBytes - 1))
  }

  func testMaximumEdgePNGRoundTripsIntoBoundedNativeEditReference() throws {
    let w = 16_384, h = 32
    let pixels = Data(repeating: 92, count: w * h * 3)
    let png = try H3ImageOutput.png(rgb: pixels, width: w, height: h)
    let source = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
    let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
    XCTAssertEqual(props[kCGImagePropertyPixelWidth] as? Int, w)
    XCTAssertEqual(props[kCGImagePropertyPixelHeight] as? Int, h)
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
    try png.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let loaded = try H3StillReferenceMedia.load(path: url.path, maximumPixels: 1_048_576, nativeImage: true)
    XCTAssertEqual(loaded.reference.width, 2048)
    XCTAssertEqual(loaded.reference.height, 32)
    XCTAssertThrowsError(try H3StillReferenceMedia.load(path: url.path))
    XCTAssertEqual(try H3StillReferenceMedia.resolveCanvas(sourceWidth: 16_384, sourceHeight: 16_384,
      maximumPixels: 1_048_576, nativeImage: true), .init(width: 1024, height: 1024))
  }

  func testFlowLCMUsesDenoisedPredictionThenInterpolatedNoise() throws {
    // H3 predicts d(x)/dt for t=1-sigma. A positive velocity adds to x0.
    let x = MLXArray([Float(2),4], [1,1,2])
    let velocity = MLXArray([Float(1),-2], [1,1,2])
    let noise = MLXArray([Float(-1),2], [1,1,2])
    let next = try H3ImageLCMSampler.step(sample: x, velocity: velocity,
      sigma: 0.75, nextSigma: 0.5, noiseMultiplier: 1.1, noise: noise)
    let expected: [Float] = [0.825,2.35]
    for (a,b) in zip(next.asArray(Float.self), expected) { XCTAssertEqual(a,b,accuracy:1e-6) }
    let last = try H3ImageLCMSampler.step(sample: x, velocity: velocity,
      sigma: 0.75, nextSigma: 0, noiseMultiplier: 1, noise: nil)
    XCTAssertEqual(last.asArray(Float.self), [2.75,2.5])
  }

  func testFourImageReferencesUseNoAudioAndRejectPackedOverflow() throws {
    let geometry = try H3Geometry(width: 4096, height: 4096, stillImageMode: .nativeImage)
    let refs = Array(repeating: H3ReferenceSpec.image(latentHeight: 32,latentWidth: 32),count:4)
    let layout = try H3ReferenceLayout(geometry:geometry,textTags:[1,1],references:refs)
    XCTAssertEqual(layout.conditionVideoIndices.count,1024)
    XCTAssertTrue(layout.audioIndices.isEmpty)
    XCTAssertThrowsError(try H3ReferenceLayout(geometry:geometry,textTags:[1],
      references:Array(repeating:.image(latentHeight:192,latentWidth:192),count:4)))
  }

  func testReferencePreparationHasAnIndependentPixelBudget() throws {
    let base = try H3StillReferenceMedia.resolveCanvas(sourceWidth:4736,sourceHeight:3552,
      maximumPixels:2_000_000)
    XCTAssertLessThanOrEqual(base.width * base.height,2_000_000)
    XCTAssertGreaterThan(base.width * base.height,1_700_000)
    XCTAssertEqual(Double(base.width) / Double(base.height),4.0/3,accuracy:0.015)
    let small = try H3StillReferenceMedia.resolveCanvas(sourceWidth:256,sourceHeight:256,
      maximumPixels:2_000_000)
    XCTAssertEqual(small.width,256)
  }

  func testLiveEstimatesOnlyContainCleanTargetRowsAndPreserveTheSeededResult() throws {
    let initial = MLXArray([Float(99), 2], [1, 2, 1])
    func run(_ preview: ((Int, Int, MLXArray) -> Void)?) throws -> [Float] {
      try H3ImageLCMSampler.run(initial: initial, conditionRows: 1, seed: 42, onClean: preview,
        predict: { tensor, _ in MLXArray.ones(tensor.shape) }).asArray(Float.self)
    }
    var estimates: [Float] = []
    let sampled = try run { step, total, image in
      XCTAssertEqual([step, total], [estimates.count + 1, 6])
      XCTAssertEqual(image.shape, [1, 1, 1])
      estimates.append(image.item(Float.self))
    }
    XCTAssertEqual(estimates.count, 6)
    XCTAssertEqual(estimates.first, 3)
    XCTAssertEqual(estimates.last, sampled.last)
    XCTAssertEqual(sampled, try run(nil))
  }

  func testLCMHasSixCallsFiveNoiseDrawsAndImmutableReferenceRows() throws {
    let initial = MLXArray([Float(123),1], [1,2,1])
    var calls = 0
    var multipliers: [Float] = []
    let output = try H3ImageLCMSampler.run(initial: initial, conditionRows: 1,
      seed: 7, noise: { shape, index in
        multipliers.append(H3ImageLCMSampler.noiseMultiplier(at: index))
        return MLXArray.zeros(shape)
      }, predict: { value, index in
        XCTAssertEqual(value[0,0,0].item(Float.self),123)
        XCTAssertEqual(index,calls); calls += 1
        return MLXArray.zeros(value.shape)
      })
    XCTAssertEqual(calls,6)
    XCTAssertEqual(multipliers.count,5)
    XCTAssertEqual(multipliers[0],1.1,accuracy:1e-6)
    XCTAssertEqual(multipliers[4],0.94,accuracy:1e-6)
    XCTAssertEqual(H3ImageLCMSampler.noiseMultiplier(at: 5),0.9,accuracy:1e-6)
    XCTAssertEqual(output[0,0,0].item(Float.self),123)
  }

  func testLCMReplayUsesAnExplicitSeedAndRejectsBadVelocity() throws {
    func run(_ seed: UInt64) throws -> [Float] {
      try H3ImageLCMSampler.run(initial: MLXArray.ones([1,2,96]), conditionRows: 0,
        seed: seed, predict: { value,_ in value * 0.01 }).asArray(Float.self)
    }
    XCTAssertEqual(try run(17),try run(17))
    XCTAssertNotEqual(try run(17),try run(18))
    XCTAssertThrowsError(try H3ImageLCMSampler.run(initial: MLXArray.ones([1,2,96]),
      conditionRows: 0, seed: 0, predict: { _,_ in MLXArray.ones([1,1,96]) }))
  }

  func testPDDHeadsAreBasePlusStepOffsetAndWeightSkippedIntervals() throws {
    let heads = MLXArray([Float(10),1,2,3,4,5], [6,1,1])
    let bias = MLXArray([Float(20),2,4,6,8,10], [6,1])
    let grid: [Float] = [1,0.9,0.7,0.5,0.3,0.1,0]
    let first = try H3ImagePDDHead.combine(weight: heads, bias: bias, sigmas: grid,
      sigma: 1, nextSigma: 0.9)
    XCTAssertEqual(first.weight.item(Float.self),10)
    let second = try H3ImagePDDHead.combine(weight: heads, bias: bias, sigmas: grid,
      sigma: 0.9, nextSigma: 0.7)
    XCTAssertEqual(second.weight.item(Float.self),11)
    let fused = try H3ImagePDDHead.combine(weight: heads, bias: bias, sigmas: grid,
      sigma: 1, nextSigma: 0.7)
    XCTAssertEqual(fused.weight.item(Float.self),10 + Float(2)/3,accuracy:1e-5)
    XCTAssertEqual(fused.bias.item(Float.self),20 + Float(4)/3,accuracy:1e-5)
  }
}
