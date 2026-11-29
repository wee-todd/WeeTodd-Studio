import MLX
import XCTest
@testable import LTX25MLX

extension MLXDenoiserTests {
    func testRefineDetailsVideoOnlyMatchesIsolatedVideoAndUsesZeroTimeGuideRows() throws {
        let fixture = try fixture()
        // The shared constructor checks Metal availability. All test tensor
        // allocations, model arithmetic and perturbation comparisons use CPU.
        let runner = try MLXDenoiser(configuration: fixture.configuration, blockCount: 1)
        try Device.withDefaultDevice(.cpu) {
            let inputs = fixture.inputs.mapValues { MLXArray($0) }
            let rows = fixture.configuration.videoTokens
            XCTAssertGreaterThan(rows, 1)
            var mask = [Float](repeating: 1, count: rows)
            mask[rows - 1] = 0
            var fixedReads = Set<String>(), blockReads = Set<String>()
            func evaluate(_ mask: [Float], only: Bool) throws -> [String: MLXArray] {
                try runner.evaluate(inputs, sigma: fixture.sigma, videoDenoiseMask: mask,
                    fixedWeights: { name, shape in
                        if only { fixedReads.insert(name) }
                        return try self.weight(name, shape)
                    }, blockWeights: { index, name, shape in
                        if only { blockReads.insert(name) }
                        return try self.weight("transformer_blocks.\(index)." + name, shape)
                    }, perturbation: .init(skipCrossModality: true, videoOnly: only))
            }
            let independent = try XCTUnwrap(evaluate(mask, only: false)["video"])
            let videoOnly = try evaluate(mask, only: true)
            XCTAssertEqual(Set(videoOnly.keys), ["video"])
            let guided = try XCTUnwrap(videoOnly["video"])
            XCTAssertLessThan((guided - independent).abs().max().item(Float.self), 0.00001)
            let uniform = try XCTUnwrap(evaluate(Array(repeating: 1, count: rows), only: true)["video"])
            XCTAssertGreaterThan((guided - uniform).abs().max().item(Float.self), 0.00001)
            XCTAssertFalse(blockReads.isEmpty)
            XCTAssertTrue(blockReads.allSatisfy { $0.hasPrefix("attn1.") || $0.hasPrefix("attn2.") ||
                $0.hasPrefix("ff.") || ["scale_shift_table","prompt_scale_shift_table"].contains($0) })
            XCTAssertFalse(fixedReads.isEmpty)
            XCTAssertTrue(fixedReads.allSatisfy { !$0.contains("audio") && !$0.hasPrefix("av_ca_") })
        }
    }
}
