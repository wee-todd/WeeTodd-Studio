import Foundation
import InferenceContracts
import MLX
import XCTest
@testable import H3MLX

final class H3PlatoKeyEncoderTests: XCTestCase {
  func test08BAttentionProjectsBeyondItsResidualWidth() {
    let geometry = H3PlatoQwenDonor.Geometry(.qwen08B)
    XCTAssertEqual(geometry.width, 1024)
    XCTAssertEqual(geometry.attentionWidth, 2048)
    XCTAssertEqual(geometry.valueWidth, 2048)
    XCTAssertEqual(geometry.convolutionWidth, 6144)
    XCTAssertEqual(geometry.layerCount, 24)
  }

  func testCenteredNonSquareProjectionAndDefaultSinkConditions() {
    // (X − [1,2]) ⋅ [[1,3,0],[-1,0,2]] × 2 + [4,5,6]
    let source = MLXArray([Float(2), 4, 3, 1], [2, 2])
    let matrix = MLXArray([Float(1), 3, 0, -1, 0, 2], [2, 3])
    func project(_ x: MLXArray, _ sink: MLXArray?) -> [Float] {
      H3PlatoKeyEncoder.project(x, matrix: matrix, donorMean: MLXArray([Float(1), 2]),
        targetMean: MLXArray([Float(4), 5, 6]), scale: MLXArray([Float(2)]), sink: sink).asArray(Float.self)
    }
    let sink = MLXArray([Float(91), 92, 93])
    XCTAssertEqual(project(source, nil), [2, 11, 14, 10, 17, 2])
    XCTAssertEqual(project(source, sink), [91, 92, 93, 10, 17, 2])
    XCTAssertEqual(project(source[..<1], sink), [2, 11, 14])
    let loud = source * Float(100)
    XCTAssertEqual(project(loud, nil), project(loud, sink))
  }

  func testDeltaUpdateDecaysStateAndSharesKeyHeads() {
    // All queries/keys address coordinate zero. Two value heads share the same key head.
    var vectors = [Float](repeating: 0, count: 256)
    vectors[0] = 1
    vectors[128] = 1
    let qk = MLXArray(vectors, [2, 1, 128])
    let values = MLXArray([Float(2), 6, 7, 1], [2, 2, 1]) * MLXArray.ones([2, 2, 128])
    let out = H3PlatoQwenDonor.recurrence(q: qk, k: qk, v: values,
      decay: MLXArray([Float(1), 1, 0.5, 0.25], [2, 2]), beta: MLXArray.ones([2, 2]) * Float(0.5))
    XCTAssertEqual(out[.ellipsis, 2].asArray(Float.self), [1, 3, 3.75, 0.875])
  }

  func testEqualKeyAndValueHeadsUseIndependentRecurrentFeatures() {
    // The 2B donor has one key head for each value head. The second head's
    // query addresses an orthogonal coordinate and must not read the first.
    var queries = [Float](repeating: 0, count: 256)
    var keys = queries
    queries[0] = 1
    queries[128] = 1
    keys[0] = 1
    keys[129] = 1
    let values = MLXArray([Float(3), 7], [1, 2, 1]) * MLXArray.ones([1, 2, 128])
    let output = H3PlatoQwenDonor.recurrence(q: MLXArray(queries, [1, 2, 128]),
      k: MLXArray(keys, [1, 2, 128]), v: values,
      decay: MLXArray.ones([1, 2]), beta: MLXArray.ones([1, 2]))
    XCTAssertEqual(output[.ellipsis, 2].asArray(Float.self), [3, 0])
  }

  func testRejectsUnidentifiedTokenizer() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try Data("{}".utf8).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    XCTAssertThrowsError(try H3PlatoKeyEncoder.tokenIDs(prompt: "Hi", tokenizer: url))
  }

  func testInstalledDonorRawTokenizationMatchesPublishedVocabulary() throws {
    guard let folder = ProcessInfo.processInfo.environment["WEETODD_H3_PLATO_DONOR"] else {
      throw XCTSkip("Set WEETODD_H3_PLATO_DONOR to exercise the installed donor tokenizer.")
    }
    let url = URL(fileURLWithPath: folder).appendingPathComponent("tokenizer.json")
    XCTAssertEqual(try H3PlatoKeyEncoder.tokenIDs(prompt: "élève 東京: don’t STOP 24/7!", tokenizer: url),
      [236940, 220, 115197, 25, 1459, 1357, 44020, 220, 17, 19, 14, 22, 0])
  }

  func testInstalledDonorTextWithSink() throws {
    try compareRidge(variant: .ridge, donorVariable: "WEETODD_H3_PLATO_DONOR",
      keyVariable: "WEETODD_H3_PLATO_KEY", referenceVariable: "WEETODD_H3_PLATO_REFERENCE", depth: 32)
  }

  func testInstalled2BDonorTextWithSink() throws {
    try compareRidge(variant: .ridge2B, donorVariable: "WEETODD_H3_PLATO_2B_DONOR",
      keyVariable: "WEETODD_H3_PLATO_2B_KEY", referenceVariable: "WEETODD_H3_PLATO_2B_REFERENCE", depth: 24)
  }

  func testInstalled08BDonorTextWithSink() throws {
    try compareRidge(variant: .ridge08B, donorVariable: "WEETODD_H3_PLATO_08B_DONOR",
      keyVariable: "WEETODD_H3_PLATO_08B_KEY", referenceVariable: "WEETODD_H3_PLATO_08B_REFERENCE", depth: 24)
  }

  private func compareRidge(variant: H3PlatoKeySelection.Variant, donorVariable: String,
    keyVariable: String, referenceVariable: String, depth: Int) throws {
    let env = ProcessInfo.processInfo.environment
    guard let donorPath = env[donorVariable], let keyPath = env[keyVariable],
      let sinkPath = env["WEETODD_H3_PLATO_SINK"] else {
      throw XCTSkip("Set the donor, key and sink paths for the weighted smoke test.")
    }
    let donor = URL(fileURLWithPath: donorPath)
    var layers: [Int] = []
    let output = try H3PlatoKeyEncoder.encode(prompt: "A red fox jumps.", donor: donor,
      key: URL(fileURLWithPath: keyPath), tokenizer: donor.appendingPathComponent("tokenizer.json"),
      sink: URL(fileURLWithPath: sinkPath), variant: variant) { layer, total in
        XCTAssertEqual(total, depth)
        layers.append(layer)
      }
    XCTAssertEqual(layers, Array(0...depth))
    XCTAssertEqual(output.tokenIDs, [32, 2438, 37550, 33075, 13])
    XCTAssertEqual(output.tags, [1, 1, 1, 1, 1])
    XCTAssertEqual(output.hidden.shape, [5, 5120])
    XCTAssertEqual(output.hidden.dtype, .bfloat16)
    let rows = output.hidden.asType(.float32)
    XCTAssertTrue(isFinite(rows).all().item(Bool.self))
    let rms = sqrt(mean(rows * rows, axis: -1)).asArray(Float.self)
    XCTAssertGreaterThan(rms[0], 50)
    XCTAssertTrue(rms.dropFirst().allSatisfy { $0 > 0 })
    if let reference = env[referenceVariable] {
      let referenceData = try Data(contentsOf: URL(fileURLWithPath: reference))
      XCTAssertEqual(referenceData.count, 5 * 5120 * 4)
      guard referenceData.count == 5 * 5120 * 4 else { return }
      let expected = referenceData.withUnsafeBytes { MLXArray($0, [5, 5120], type: Float.self) }
      let cosine = sum(rows * expected, axis: -1) / sqrt(sum(rows * rows, axis: -1) * sum(expected * expected, axis: -1))
      let error = sqrt(sum((rows - expected) * (rows - expected), axis: -1) / sum(expected * expected, axis: -1))
      print("H3 Plato’s Key same-donor row cosines", cosine.asArray(Float.self),
        "relative L2", error.asArray(Float.self))
      XCTAssertGreaterThan(cosine.min().item(Float.self), 0.995)
      XCTAssertLessThan(error.max().item(Float.self), 0.10)
    }
  }
}
