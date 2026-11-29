import Foundation
import InferenceContracts
import MLX
import XCTest
@testable import MOSSImageMLX

final class PlatoEncoderTests: XCTestCase {
  func testPublishedPromptFormattingRetainsTemplateRowsAndPrefilledPrompts() {
    XCTAssertEqual(MOSSQwenTokenizer.projectedPrompt(" \n cats\t"), MOSSQwenTokenizer.render("cats"))
    XCTAssertEqual(MOSSQwenTokenizer.projectedPrompt("  \n "), MOSSQwenTokenizer.render(""))
    XCTAssertEqual(MOSSQwenTokenizer.projectedPrompt("\u{1c}cat\u{1f}"), MOSSQwenTokenizer.render("cat"))
    XCTAssertEqual(MOSSQwenTokenizer.projectedPrompt("\u{200b}cat"), MOSSQwenTokenizer.render("\u{200b}cat"))
    for opening in ["<|im_start|>", "<|turn>"] {
      let alreadyFormatted = " \t" + opening + "user\nhello\n"
      XCTAssertEqual(MOSSQwenTokenizer.projectedPrompt(alreadyFormatted), alreadyFormatted)
    }
    XCTAssertEqual(MOSSQwenTokenizer.projectedPrompt("A <|im_start|> token"), MOSSQwenTokenizer.render("A <|im_start|> token"))
  }

  func testPublishedTargetBySourceMatrixUsesBothMeans() {
    let values = MLXArray([Float(2), 4, 3, 1], [1, 2, 2]).asType(.bfloat16)
    let weight = MLXArray([Float(1), -1, 3, 0, 0, 2], [3, 2]).asType(.float16)
    let result = MOSSPlatoWeights.project(values, weight: weight, sourceMean: MLXArray([Float(1), 2]),
      targetMean: MLXArray([Float(3), 4, 5]))
    XCTAssertEqual(result.shape, [1, 2, 3])
    XCTAssertEqual(result.dtype, .bfloat16)
    XCTAssertEqual(result.asType(.float32).asArray(Float.self), [2, 7, 9, 6, 10, 3])
  }

  func testProjectedSelectionRejectsRegionalAndSourceRoutesBeforeOpeningFiles() throws {
    var request = MOSSImageRequest(transformerDirectory: "/transformer", sharedDirectory: "/shared", prompt: "A cup.")
    request.platoTextEncoder = .init(donorDirectory: "/donor", keyPath: "/key")
    request.configuration.regionalLayout = true
    XCTAssertThrowsError(try request.effectivePrompt()) { XCTAssertTrue($0.localizedDescription.contains("global text")) }
    request.configuration.regionalLayout = false
    request.sourceImage = .init(path: "/source.png", sha256: String(repeating: "0", count: 64), noiseLevel: 0.35)
    XCTAssertThrowsError(try request.effectivePrompt()) { XCTAssertTrue($0.localizedDescription.contains("global text")) }
  }

  private func selection() throws -> MOSSPlatoKeySelection {
    let env = ProcessInfo.processInfo.environment
    guard let donor = env["WEETODD_MOSS_PLATO_DONOR"], let key = env["WEETODD_MOSS_PLATO_KEY"] else {
      throw XCTSkip("Set WEETODD_MOSS_PLATO_DONOR and WEETODD_MOSS_PLATO_KEY to check the installed encoder.")
    }
    return .init(donorDirectory: donor, keyPath: key)
  }

  func testInstalledPositiveAndNegativeMatchIndependentQwenAndRidgeReference() throws {
    guard let path = ProcessInfo.processInfo.environment["WEETODD_MOSS_PLATO_REFERENCE_DIR"] else {
      throw XCTSkip("Set WEETODD_MOSS_PLATO_REFERENCE_DIR to check all projected feature rows.")
    }
    let root = URL(fileURLWithPath: path)
    let inputs = try MOSSPlatoInputs(selection())
    let tokenizer = try MOSSQwenTokenizer(projectedData: inputs.checkedTokenizer())
    let weights = MOSSPlatoWeights(inputs)
    let donor = MOSSQwenTextEncoder(weights: weights)
    XCTAssertThrowsError(try tokenizer.projectedTokens(String(repeating: " cup", count: 1025)))
    for (name, prompt) in [("positive", "A blue cup to the left of a red book."), ("negative", "blurry text, extra cups")] {
      let ids = try tokenizer.projectedTokens(prompt)
      let expectedIDs = try JSONDecoder().decode([Int].self, from: Data(contentsOf: root.appendingPathComponent(name + "-ids.json")))
      XCTAssertEqual(ids, expectedIDs)
      var layers: [Int] = []
      let mapped = try weights.project(donor.encode(tokens: ids) { layer, total in
        XCTAssertEqual(total, 24)
        layers.append(layer)
      })
      XCTAssertEqual(layers, Array(1...24))
      XCTAssertEqual(mapped.dtype, .bfloat16)
      XCTAssertEqual(mapped.shape, [1, ids.count, 4096])
      let buf = try Data(contentsOf: root.appendingPathComponent(name + "-mapped.f32"))
      XCTAssertEqual(buf.count, mapped.size * 4)
      guard buf.count == mapped.size * 4 else { return }
      let reference = buf.withUnsafeBytes { MLXArray($0, mapped.shape, type: Float.self) }
      let rows = mapped.asType(.float32), norm = sum(reference * reference, axis: -1)
      let cos = sum(rows * reference, axis: -1) / sqrt(norm * sum(rows * rows, axis: -1))
      let error = sqrt(sum(square(rows - reference), axis: -1) / norm)
      let minCos = cos.min().item(Float.self), maxL2 = error.max().item(Float.self)
      print("MOSS projected \(name) \(ids.count) rows, minimum cosine \(minCos), maximum relative L2 \(maxL2)")
      XCTAssertGreaterThanOrEqual(minCos, 0.999)
      XCTAssertLessThanOrEqual(maxL2, 0.045)
    }
  }

  func testInstalledProjectedPreflightWithOnlyVAEInSharedDirectory() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let shared = env["WEETODD_MOSS_MODEL_SHARED"], let transformer = env["WEETODD_MOSS_TRANSFORMER"] else {
      throw XCTSkip("Set WEETODD_MOSS_MODEL_SHARED and WEETODD_MOSS_TRANSFORMER to check VAE-only preflight.")
    }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: folder) }
    try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent("vae"),
      withDestinationURL: URL(fileURLWithPath: shared).appendingPathComponent("vae"))
    var request = MOSSImageRequest(transformerDirectory: transformer, sharedDirectory: folder.path, prompt: "A cup.")
    request.platoTextEncoder = try selection()
    request.configuration.guidance = 1
    let prepared = try await MOSSImagePreflight.inspect(request)
    XCTAssertNil(prepared.negativeTokens)
    XCTAssertEqual(prepared.sourceIdentities["text_encoder"], MOSSPlatoKeySelection.donorWeightsSHA256)
    XCTAssertEqual(MOSSRunReceipt(prepared).projectionKeySHA256, MOSSPlatoKeySelection.keyDigest)
    request.platoTextEncoder = nil
    do { _ = try await MOSSImagePreflight.inspect(request); XCTFail("Native conditioning requires the native encoder.") }
    catch { XCTAssertFalse(error.localizedDescription.isEmpty) }
  }
}
