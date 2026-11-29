import Foundation
import MLX
import XCTest
@testable import H3MLX

final class H3ToLTXConverterTests: XCTestCase {
  func testStandaloneTensorMetadataIsOptionalButMustAgreeWithTheTake() throws {
    let valid = ["normalization": "h3_sampler_normalized", "decodedFrames": "124",
      "width": "1344", "height": "768", "fps": "24"]
    func validate(_ metadata: [String: String]) throws {
      try H3ToLTXConverter.validateSourceMetadata(metadata, frames: 124, width: 1344, height: 768)
    }
    try validate([:])
    try validate(valid)
    XCTAssertThrowsError(try H3ToLTXConverter.validateSourceMetadata([:], frames: 120,
      width: 1344, height: 768))
    for (key, value) in [("fps", "25"), ("decodedFPS", "30"), ("normalization", "vae"),
      ("decodedFrames", "121"), ("width", "768"), ("height", "1344")] {
      var metadata = valid
      metadata[key] = value
      XCTAssertThrowsError(try validate(metadata))
    }
  }

  func testPhysicalChannelsAndSamplerRowsHaveIdenticalInterpolationAndSlotOrder() throws {
    try Device.withDefaultDevice(.cpu) {
      // The 56-frame clip crosses three H3 17-frame boundaries. The H3 samples at 4 and 12 lie
      // exactly halfway between two LTX frames; each must land in the earlier slot.
      let linear: [Float] = [0, 2, 4, 6.75, 8.75, 11.5, 13.5, 16]
      let slots = [[0,1], [2,3], [4,5], [6,7], [8,9,10], [11,12], [13,14,15], [16]]
      func physical(_ time: Float, _ y: Int, _ x: Int, _ channel: Int) -> Float {
        1000 * time + Float(100 * channel + 10 * y + x)
      }
      var ndhwc = [Float](), rows = [Float]()
      for t in 0..<17 {
        for y in 0..<2 {
          for x in 0..<4 {
            for channel in 0..<24 { ndhwc.append(physical(Float(t), y, x, channel)) }
          }
        }
        for tile in 0..<2 {
          for channel in 0..<24 {
            for y in 0..<2 {
              for dx in 0..<2 { rows.append(physical(Float(t), y, tile * 2 + dx, channel)) }
            }
          }
        }
      }
      var expected = [Float]()
      for t in 0..<8 {
        for tile in 0..<2 {
          for lane in 0..<4 {
            for c in 0..<24 {
              for y in 0..<2 {
                for dx in 0..<2 {
                  let time: Float? = lane == 0 ? linear[t] :
                    (lane <= slots[t].count ? Float(slots[t][lane - 1]) : nil)
                  expected.append(time.map { physical($0, y, tile * 2 + dx, c) } ?? 0)
                }
              }
            }
          }
        }
      }
      for input in [MLXArray(ndhwc, [1,17,2,4,24]), MLXArray(rows, [1,34,96])] {
        let aligned = try H3ToLTXConverter.align(input, pixelFrames: 56, pixelHeight: 32,
          pixelWidth: 64, dtype: .float32)
        XCTAssertEqual(aligned.shape, [1,8,1,2,384])
        XCTAssertEqual(aligned.asArray(Float.self), expected)
      }
    }
  }

  func testRepeatedFinalPositionUsesFirstSampleWhenInterpolationSpanIsZero() throws {
    try Device.withDefaultDevice(.cpu) {
      let values = (0..<(7 * 96)).map { Float($0 / 96) }
      let aligned = try H3ToLTXConverter.align(MLXArray(values, [1,7,96]), pixelFrames: 18,
        pixelHeight: 32, pixelWidth: 32, dtype: .float32).asArray(Float.self)
      // The last two H3 samples both represent frame 17. The padded LTX frame 24
      // uses the left sample for a zero span; all its nearest-neighbor slots are empty.
      XCTAssertEqual(Array(aligned.suffix(384)), Array(repeating: 5, count: 96)
        + Array(repeating: 0, count: 288))
    }
  }

  func testRejectsGeometryWithFourNeighborsAndMismatchedShapes() throws {
    try Device.withDefaultDevice(.cpu) {
      let rows = MLXArray.zeros([1,12,96])
      XCTAssertThrowsError(try H3ToLTXConverter.align(rows, pixelFrames: 35,
        pixelHeight: 32, pixelWidth: 32, dtype: .float32))
      XCTAssertThrowsError(try H3ToLTXConverter.align(rows, pixelFrames: 22,
        pixelHeight: 32, pixelWidth: 32, dtype: .float32))
      XCTAssertThrowsError(try H3ToLTXConverter.align(rows, pixelFrames: 22,
        pixelHeight: 48, pixelWidth: 32, dtype: .float32))
      XCTAssertThrowsError(try H3ToLTXConverter.align(rows, pixelFrames: 0,
        pixelHeight: 32, pixelWidth: 32, dtype: .float32))
      let nonfinite = MLXArray(Array(repeating: Float.nan, count: 7 * 96), [1,7,96])
      XCTAssertThrowsError(try H3ToLTXConverter.align(nonfinite, pixelFrames: 22,
        pixelHeight: 32, pixelWidth: 32, dtype: .float32))
    }
  }

  func testReducedNetworkMatchesIndependentConvolutionAndNormalizationOracle() throws {
    try Device.withDefaultDevice(.cpu) {
      // 3 temporal by 2x2 spatial cells, two norm groups, and an expansion of 2.
      // Reference values were calculated using channels-first, zero-padded im2col
      // and Apple Accelerate SGEMM, with scalar SiLU and double-precision statistics.
      let dims = [
        "stem.weight": [4,2,3,3,3], "stem.bias": [4], "skip.weight": [2,2,1,1,1],
        "skip.bias": [2], "blocks.0.norm.weight": [4], "blocks.0.norm.bias": [4],
        "blocks.0.spatial.weight": [4,4,1,3,3], "blocks.0.spatial.bias": [4],
        "blocks.0.temporal.weight": [4,1,3,1,1], "blocks.0.temporal.bias": [4],
        "blocks.0.in_proj.weight": [16,4,1,1,1], "blocks.0.in_proj.bias": [16],
        "blocks.0.out_proj.weight": [4,8,1,1,1], "blocks.0.out_proj.bias": [4],
        "final_norm.weight": [4], "final_norm.bias": [4], "head.weight": [2,4,1,1,1],
        "head.bias": [2],
      ]
      let x = (0..<24).map { Float(($0 * 5 + 7) % 19 - 9) / 8 }
      let result = try H3ToLTXConverter.run(MLXArray(x, [1,3,2,2,2]), blocks: 1, groups: 2) { name in
        let shape = try XCTUnwrap(dims[name])
        let salt = name.utf8.reduce(0) { ($0 + Int($1)) % 43 }
        let values = (0..<shape.reduce(1, *)).map { Float(($0 * 17 + salt) % 29 - 14) / 32 }
        return MLXArray(values, shape)
      }
      let oracle: [Float] = [
        -0.50130856, 0.38667896, -0.09765801, 0.96505284, -0.53226197, 0.38385114,
        -0.12342358, 0.889516, -0.59094, 0.3501256, -0.23718628, 0.52053964,
        -0.63697946, 0.46372378, -0.2874916, 0.51159656, -0.6429112, 0.43204767,
        -0.30530313, 0.32224202, -0.6869394, 0.34705836, -0.36068854, 0.41839126,
      ]
      XCTAssertEqual(result.shape, [1,3,2,2,2])
      for (value, reference) in zip(result.asArray(Float.self), oracle) {
        XCTAssertEqual(value, reference, accuracy: 2e-6)
      }
    }
  }

  func testRejectsDifferentAdapterConfigOfSameSize() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    try Data(repeating: 32, count: 1024).write(to: directory.appendingPathComponent("config.json"))
    XCTAssertThrowsError(try H3ToLTXConverter.checkpoint(directory)) {
      XCTAssertTrue(String(describing: $0).contains("config differs"))
    }
  }
}
