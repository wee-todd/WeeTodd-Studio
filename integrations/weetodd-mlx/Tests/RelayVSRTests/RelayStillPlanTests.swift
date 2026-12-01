import Foundation
import InferenceContracts
import XCTest
@testable import RelayVSR

final class RelayStillPlanTests: XCTestCase {
  func testCroppedTilesReassembleEveryPixelAtItsNativeLocation() throws {
    let source = try RelayGeometry(width: 541, height: 521)
    let plan = try RelayStillPlan(source: source, width: 1072, height: 1024)
    XCTAssertEqual(plan.tiles.count, 4)
    XCTAssertEqual(plan.cropX, 5)
    XCTAssertEqual(plan.cropY, 9)
    let factor = 2
    var result = Data(repeating: 0, count: plan.width * plan.height * 3)
    for (i, tile) in plan.tiles.enumerated() {
      var pixels = Data(count: plan.tileGeometry.outputWidth * plan.tileGeometry.outputHeight * 3)
      pixels.withUnsafeMutableBytes { raw in
        let bytes = raw.bindMemory(to: UInt8.self)
        for y in 0..<plan.tileGeometry.outputHeight {
          for x in 0..<plan.tileGeometry.outputWidth {
            let pos = (y * plan.tileGeometry.outputWidth + x) * 3
            bytes[pos] = UInt8(truncatingIfNeeded: tile.x.origin * factor + x)
            bytes[pos + 1] = UInt8(truncatingIfNeeded: tile.y.origin * factor + y)
            bytes[pos + 2] = 255
          }
        }
      }
      plan.copyCore(pixels, tile: i, into: &result)
    }
    let correct = result.withUnsafeBytes { raw in
      let bytes = raw.bindMemory(to: UInt8.self)
      for y in 0..<plan.height {
        for x in 0..<plan.width {
          let offset = (y * plan.width + x) * 3
          if bytes[offset] != UInt8(truncatingIfNeeded: plan.cropX + x) ||
            bytes[offset + 1] != UInt8(truncatingIfNeeded: plan.cropY + y) || bytes[offset + 2] != 255 { return false }
        }
      }
      return true
    }
    XCTAssertTrue(correct)
  }

  func testFull16KPlanFitsFixedTilesAndRejectsUnreachableTargets() throws {
    let g = try RelayGeometry(width: 4096, height: 4096, scale: .x4)
    let plan = try RelayStillPlan(source: g, width: 16_384, height: 16_384)
    XCTAssertEqual(plan.tileGeometry.outputWidth, 1024)
    XCTAssertEqual(plan.tileGeometry.outputHeight, 1024)
    XCTAssertEqual(plan.tiles.map { $0.x.core.count * $0.y.core.count }.reduce(0, +), 4096 * 4096)
    XCTAssertThrowsError(try RelayStillPlan(source: g, width: 16_385, height: 16_384))
    XCTAssertThrowsError(try RelayStillPlan(source: g, width: nil, height: 256))
  }
}
