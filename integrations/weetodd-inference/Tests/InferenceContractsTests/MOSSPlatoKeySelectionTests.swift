import Foundation
import XCTest
@testable import InferenceContracts

final class MOSSPlatoKeySelectionTests: XCTestCase {
  func testReleaseRoundTripAndInvalidReceipts() throws {
    let selection = MOSSPlatoKeySelection(donorDirectory: "/models/donor", keyPath: "/models/key")
    let encoded = try JSONEncoder().encode(selection)
    XCTAssertEqual(try JSONDecoder().decode(MOSSPlatoKeySelection.self, from: encoded), selection)
    let original = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: String])
    for (name, value) in [
      ("format", H3PlatoKeySelection.Donor.qwen2B.format),
      ("keySHA256", H3PlatoKeySelection.Variant.ridge2B.keySHA256),
      ("donorDirectory", "relative/donor"), ("keyPath", "/invalid\u{0}file")
    ] {
      var invalid = original
      invalid[name] = value
      let data = try JSONEncoder().encode(invalid)
      XCTAssertThrowsError(try JSONDecoder().decode(MOSSPlatoKeySelection.self, from: data))
    }
  }
}
