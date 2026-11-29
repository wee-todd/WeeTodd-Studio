import Foundation
import InferenceContracts
import MLX
import XCTest
@testable import H3MLX

final class H3PlatoTrainedEncoderTests: XCTestCase {
  // Includes two target words that expand to two donor rows and three isolated UTF-8 fragments.
  private let prompt = "Say “Proszę napraw!” 🦊"
  private let targetIDs: [Int32] = [45764, 1036, 1336, 130620, 133731, 17839, 11162, 99, 232]

  func testTrainedLoRAUpdatesTheQuantizedOutputWithBothFactorsAndScale() {
    let input = MLXArray([Float(2), -3], [1, 2])
    let base = MLXArray([Float(5), 1, -2], [1, 3])
    let actual = H3PlatoTextAdapter.addingUpdate(to: base, input: input,
      a: MLXArray([Float(2), 1], [1, 2]), b: MLXArray([Float(2), 4, -2], [3, 1]), scale: 0.5)
    XCTAssertEqual(actual.asArray(Float.self), [6, 3, -3])
  }

  func testPinnedForcedSegmentationSelectsLastSubtokenAndEnforcesDonorWindow() throws {
    let (donor, assets) = try locations()
    let tokenizer = donor.appendingPathComponent("tokenizer.json")
    let target = assets.appendingPathComponent("h3_qwen32b_tokenizer.json")
    let plan = try H3PlatoKeyEncoder.tokenPlan(prompt: prompt, tokenizer: tokenizer, targetTokenizer: target, variant: .textLoRA)
    XCTAssertEqual(plan.outputIDs, targetIDs)
    XCTAssertEqual(plan.donorIDs, [44240, 1001, 1289, 13945, 4991, 25035, 1006, 17306, 28373, 5513, 5513])
    XCTAssertEqual(plan.lastDonorRows, [0, 1, 2, 4, 6, 7, 8, 9, 10])
    XCTAssertThrowsError(try H3PlatoKeyEncoder.tokenIDs(prompt: String(repeating: " napraw", count: 513),
      tokenizer: tokenizer, targetTokenizer: target, variant: .textLoRA)) { error in
        guard case H3CheckpointError.invalid(let message) = error else {
          return XCTFail("Expected a donor window rejection, got \(error)")
        }
        XCTAssertTrue(message.contains("donor window"))
    }
    XCTAssertThrowsError(try H3PlatoKeyEncoder.tokenIDs(prompt: prompt, tokenizer: tokenizer, variant: .textVisionLoRA))
  }

  func testBothInstalledTrainedTextProjectionsAgainstReference() throws {
    let (donor, assets) = try locations()
    let env = ProcessInfo.processInfo.environment
    let releases: [(H3PlatoKeySelection.Variant, String)] = [(.textLoRA, "lora"), (.textVisionLoRA, "lora_vision")]
    var first: MLXArray?
    for (variant, tag) in releases {
      let key = assets.appendingPathComponent("minimax_h3_32b_pk_\(tag)_qwen3.5_4b.safetensors")
      var depths: [Int] = []
      let result = try H3PlatoKeyEncoder.encode(prompt: prompt, donor: donor, key: key,
        tokenizer: donor.appendingPathComponent("tokenizer.json"),
        sink: assets.appendingPathComponent("h3_qwen32b_token0_sink.safetensors"),
        targetTokenizer: assets.appendingPathComponent("h3_qwen32b_tokenizer.json"), variant: variant) { done, total in
          XCTAssertEqual(total, 31)
          depths.append(done)
        }
      XCTAssertEqual(depths, Array(0...31))
      XCTAssertEqual(result.tokenIDs, targetIDs)
      XCTAssertEqual(result.tags, Array(repeating: 1, count: targetIDs.count))
      XCTAssertEqual(result.hidden.shape, [targetIDs.count, 5120])
      XCTAssertEqual(result.hidden.dtype, .bfloat16)
      let rows = result.hidden.asType(.float32)
      XCTAssertTrue(isFinite(rows).all().item(Bool.self))
      if let first { XCTAssertEqual(max(abs(first - rows)).item(Float.self), 0) }
      else { first = rows }
      if let reference = env["WEETODD_H3_PLATO_TRAINED_REFERENCES"] {
        let file = URL(fileURLWithPath: reference).appendingPathComponent("trained-\(tag)-mapped.f32")
        let data = try Data(contentsOf: file)
        XCTAssertEqual(data.count, rows.size * 4)
        guard data.count == rows.size * 4 else { return }
        let expected = data.withUnsafeBytes { MLXArray($0, rows.shape, type: Float.self) }
        let norm = sum(expected * expected, axis: -1)
        let cosine = sum(rows * expected, axis: -1) / sqrt(sum(rows * rows, axis: -1) * norm)
        let l2 = sqrt(sum((rows - expected) * (rows - expected), axis: -1) / norm)
        print("Trained H3 \(tag) token cosines", cosine.asArray(Float.self), "relative L2", l2.asArray(Float.self))
        XCTAssertGreaterThan(cosine.min().item(Float.self), 0.995)
        XCTAssertLessThan(l2.max().item(Float.self), 0.10)
      }
    }
  }

  private func locations() throws -> (URL, URL) {
    let env = ProcessInfo.processInfo.environment
    guard let donor = env["WEETODD_H3_PLATO_DONOR"], let assets = env["WEETODD_H3_PLATO_TRAINED_ASSETS"] else {
      throw XCTSkip("Set the Qwen donor and trained H3 asset locations to check the published releases.")
    }
    return (URL(fileURLWithPath: donor), URL(fileURLWithPath: assets))
  }
}
