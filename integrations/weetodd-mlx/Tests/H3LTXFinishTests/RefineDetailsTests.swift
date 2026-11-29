import Foundation
import LTX25Engine
import MLX
import XCTest
import TensorIO
@testable import WeeToddH3LTXFinish

final class RefineDetailsTests: XCTestCase {
    func testWholeClipUsesOneAlignedGuideAndTwoByTwoTilesForComparison() throws {
        let plan = try RefineDetailsPlan(geometry: AVGeometry(width: 1344, height: 768, frames: 129, fps: 24))
        XCTAssertEqual(plan.xOrigins, [0, 10])
        XCTAssertEqual(plan.yOrigins, [0, 6])
        XCTAssertEqual(plan.tOrigins, [0])
        XCTAssertEqual(plan.tileWidth, 32)
        XCTAssertEqual(plan.tileHeight, 18)
        XCTAssertEqual(plan.tileFrames, 17)
        XCTAssertEqual(plan.tiles.count, 4)
        XCTAssertEqual(plan.sigmas.count - 1, 8)
    }

    func testWindowedPortraitUsesIndependentCausalGuidesAndOverlap() throws {
        let plan = try RefineDetailsPlan(geometry: AVGeometry(width: 576, height: 1024, frames: 249, fps: 24))
        XCTAssertEqual(plan.tileWidth, 18)
        XCTAssertEqual(plan.tileHeight, 32)
        XCTAssertEqual(plan.tileFrames, 13)
        XCTAssertEqual(plan.tOrigins.first, 0)
        XCTAssertEqual(plan.tOrigins.last, 19)
        XCTAssertTrue(zip(plan.tOrigins, plan.tOrigins.dropFirst()).allSatisfy { $1 - $0 <= 7 })
        for tile in plan.tiles {
            XCTAssertEqual(tile.sourcePixels.lowerBound, tile.time.lowerBound * 8)
            XCTAssertEqual(tile.sourcePixels.count, 97)
            XCTAssertEqual(tile.weights[0] == 0, tile.time.lowerBound > 0)
        }
    }

    func testPreflightRejectsDevelopmentPagesBakedPagesAndWrongAdapter() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let wrong = root.appendingPathComponent("wrong.safetensors")
        try Data([0]).write(to: wrong)
        let variants: [(String, [String: Any], String)] = [
            ("ltx-2.5-22b-dev-transformer-bf16.safetensors", [:], "unmerged"),
            (RefineDetailsIdentity.transformer, ["weetodd_baked_loras": [["strength": 1]]], "unmerged"),
            (RefineDetailsIdentity.transformer, [:], "checkpoint size")]
        for (source, metadata, expected) in variants {
            let object: [String: Any] = ["source": source, "metadata": metadata]
            try JSONSerialization.data(withJSONObject: object).write(to: root.appendingPathComponent("paged_manifest.json"))
            XCTAssertThrowsError(try RefineDetailsIdentity.verify(adapter: wrong, transformerRoot: root)) {
                XCTAssertTrue(String(describing: $0).contains(expected))
            }
        }
    }

    func testActualPinnedAdapterHeaderAndFullFileDigestWhenSupplied() throws {
        guard let directory = ProcessInfo.processInfo.environment["WEETODD_REFINE_DETAILS_DISTILLED_ROOT"],
            let location = ProcessInfo.processInfo.environment["WEETODD_REFINE_DETAILS_ADAPTER"] else {
            throw XCTSkip("Set the installed Refine Details adapter and distilled paged checkpoint for the optional admission test.")
        }
        let adapter = URL(fileURLWithPath: location)
        try RefineDetailsIdentity.verify(adapter: adapter, transformerRoot: URL(fileURLWithPath: directory))
        let plan = try LTXAdapterCompatibility.icControlPlan(file: SafeTensorFile(url: adapter), strength: 1, family: "refine_details")
        XCTAssertEqual(plan.pairs.count, 480)
        XCTAssertTrue(plan.pairs.allSatisfy { $0.scale == 1 && $0.rank == 128 })
    }

    func testFusionReadsCommonPriorStateAndNormalizesOverlapsAtEachStep() throws {
        try Device.withDefaultDevice(.cpu) {
            let g = try AVGeometry(width: 1056, height: 32, frames: 9, fps: 24)
            let plan = try RefineDetailsPlan(geometry: g)
            let original = MLXArray.zeros([2, 1, 33, 1])
            var steps = [Int]()
            let output = try plan.fuse(initial: original) { step, tile, crop in
                steps.append(step)
                if step == 0 {
                    XCTAssertEqual(crop.max().item(Float.self), 0)
                    return crop + Float(tile.x.lowerBound == 0 ? 1 : 3)
                }
                if step == 1 && tile.x.lowerBound > 0 {
                    let firstOverlap = crop[0,0,0,0].item(Float.self)
                    XCTAssertGreaterThan(firstOverlap, 1)
                    XCTAssertLessThan(firstOverlap, 3)
                }
                return crop
            }
            XCTAssertEqual(steps, (0..<8).flatMap { [$0, $0] })
            XCTAssertEqual(output[0,0,0,0].item(Float.self), 1, accuracy: 0.00001)
            XCTAssertEqual(output[0,0,32,0].item(Float.self), 3, accuracy: 0.00001)
            XCTAssertTrue(MLX.isFinite(output).all().item(Bool.self))
            XCTAssertThrowsError(try plan.fuse(initial: original) { _,_,_ in .zeros([1]) })
        }
    }
}
