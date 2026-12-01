import Foundation
import XCTest
@testable import StudioCore

final class H3ImageAgentCalibrationTests: XCTestCase {
  func testRejectsUnqualifiedFileWithExpectedName() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    let header = Data(#"{"__metadata__":{"sourceGGUF":"UD-Q4_K_XL"},"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#.utf8)
    var length = UInt64(header.count).littleEndian
    try (withUnsafeBytes(of: &length) { Data($0) } + header + Data([1])).write(to: url)
    XCTAssertThrowsError(try H3ImageAgentCalibration.verify(url, checkCancellation: {})) {
      XCTAssertTrue($0.localizedDescription.contains("calibrated"))
    }
  }

  func testInstalledCalibratedTransformer() throws {
    guard let path = ProcessInfo.processInfo.environment["WEETODD_H3_CALIBRATED_TRANSFORMER"] else {
      throw XCTSkip("Set WEETODD_H3_CALIBRATED_TRANSFORMER to check the installed fitted checkpoint.")
    }
    let file = try H3ImageAgentCalibration.verify(URL(fileURLWithPath: path), checkCancellation: {})
    XCTAssertEqual(file.fileByteCount, 40_234_649_896)
  }
}
