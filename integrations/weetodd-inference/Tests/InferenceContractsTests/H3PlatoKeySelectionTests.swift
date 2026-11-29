import Foundation
import InferenceContracts
import XCTest

final class H3PlatoKeySelectionTests: XCTestCase {
  func testTrainedKeyRequiresPinnedVariantAndLocalAlignmentTokenizer() throws {
    let donor = URL(fileURLWithPath: "/models/donor")
    let key = URL(fileURLWithPath: "/models/key")
    let sink = URL(fileURLWithPath: "/models/sink")
    let tokenizer = URL(fileURLWithPath: "/models/target.json")
    for variant in H3PlatoKeySelection.Variant.allCases {
      let value = H3PlatoKeySelection(donorDirectory: donor, keyURL: key, sinkURL: sink,
        variant: variant, targetTokenizerURL: variant == .ridge ? nil : tokenizer)
      XCTAssertEqual(try H3PlatoKeySelection(recipe: value.recipe), value)
      XCTAssertEqual(value.recipe["key_sha256"], variant.keySHA256)
      var invalid = value.recipe
      invalid["target_tokenizer_path"] = variant == .ridge ? tokenizer.path : nil
      XCTAssertThrowsError(try H3PlatoKeySelection(recipe: invalid))
      invalid = value.recipe
      invalid["target_tokenizer_path"] = "../target.json"
      XCTAssertThrowsError(try H3PlatoKeySelection(recipe: invalid))
      invalid = value.recipe
      invalid["key_sha256"] = String(repeating: "0", count: 64)
      XCTAssertThrowsError(try H3PlatoKeySelection(recipe: invalid))
    }
  }
}
