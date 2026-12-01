import Foundation
import XCTest
@testable import WeeToddImageStudio

final class ImageCanvasTests: XCTestCase {
  func testAllRatiosHaveAnAlignedMonotonicCanvasFromPointOneTo16K() throws {
    for ratio in ImageAspectRatio.allCases {
      var lastArea = 0
      for tick in 1...ratio.maximumTenths {
        let canvas = ImageCanvas(ratio: ratio, tenths: tick)
        XCTAssertEqual(canvas.tenths, tick)
        XCTAssertTrue(canvas.width.isMultiple(of: 32) && canvas.height.isMultiple(of: 32))
        XCTAssertLessThanOrEqual(max(canvas.width, canvas.height), 16_384)
        XCTAssertGreaterThanOrEqual(canvas.width * canvas.height, lastArea)
        lastArea = canvas.width * canvas.height
      }
      let maxed = ImageCanvas(ratio: ratio, tenths: .max, mode: .relayVSR)
      XCTAssertEqual(max(maxed.width, maxed.height), 16_384)
      XCTAssertEqual(try JSONDecoder().decode(ImageCanvas.self, from: JSONEncoder().encode(maxed)), maxed)
    }
    XCTAssertEqual(ImageCanvas(ratio: .widescreen, tenths: .max).height, 9216)
    XCTAssertEqual(ImageCanvas(ratio: .story, tenths: .max).width, 9216)
    XCTAssertEqual(ImageCanvas(ratio: .square, tenths: 168).width, 4096)
  }

  func testSavedPresetDimensionsAndModeSurviveRoundTrip() throws {
    for (preset, width, height) in [("square",768,768),("portrait",576,1024),("landscape",1024,576),("largeSquare",1024,1024)] {
      let restored = try JSONDecoder().decode(ImageCanvas.self, from: JSONEncoder().encode(preset))
      XCTAssertEqual(restored.width, width); XCTAssertEqual(restored.height, height)
      XCTAssertEqual(restored.mode, .native)
      XCTAssertEqual(try JSONDecoder().decode(ImageCanvas.self, from: JSONEncoder().encode(restored)), restored)
    }
  }
}
