import CryptoKit
import Foundation
import InferenceContracts
import MLX
import XCTest
@testable import H3MLX

final class H3PlatoImageEncoderTests: XCTestCase {
  private func base(_ count: Int) -> [String: Any] {
    let pictures: [[String: Any]] = (0..<count).map { index in
      ["kind": "image", "role": "reference", "strength": 1, "id": UUID().uuidString,
       "path": "/image-\(index).png", "sha256": String(repeating: "a", count: 64)]
    }
    return ["format": "weetodd-headless-v2", "engine": "h3", "prompt": "A mountain lake.",
      "still_image": ["version": 1, "mode": "h3_image", "frame_selection": "middle"],
      "components": ["task": "h3_image", "transformer": "/transformer", "tokenizer": "/tokenizer", "image_vae": "/vae"],
      "conditioning": ["version": 1, "task": "h3_image", "audio_policy": "generated", "inputs": pictures],
      "config": ["steps": 7, "sampling_method": "lcm", "width": 512, "height": 512, "seed": 42,
        "s_noise": 1.1, "s_noise_end": 0.9, "noise_clip_std": 0, "transformer_weight_cache_gb": 0]]
  }

  private func parse(_ base: [String: Any], variant: H3PlatoKeySelection.Variant = .textVisionLoRA) throws -> H3NativeImageRequest {
    let selection = H3PlatoKeySelection(donorDirectory: URL(fileURLWithPath: "/donor"), keyURL: URL(fileURLWithPath: "/key"),
      sinkURL: URL(fileURLWithPath: "/sink"), variant: variant, targetTokenizerURL: URL(fileURLWithPath: "/tokenizer"))
    let data = try JSONSerialization.data(withJSONObject: ["base": base, "selection": selection.recipe])
    return try H3PlatoImageEncoder.request(data).0
  }

  func testAdmitsTextAndOneThroughFourOrderedReferences() throws {
    for count in 0...4 {
      let result = try parse(base(count))
      XCTAssertEqual(result.pictures.map(\.path), (0..<count).map { "/image-\($0).png" })
      XCTAssertEqual(result.evaluations, 6)
      XCTAssertEqual(result.geometry.audioRows, 0)
    }
    var text = base(0)
    text.removeValue(forKey: "conditioning")
    XCTAssertTrue(try parse(text).pictures.isEmpty)
  }

  func testRejectsWrongDonorExtraReferenceAndResidentCache() {
    XCTAssertThrowsError(try parse(base(0), variant: .textVisionLoRA2B))
    XCTAssertThrowsError(try parse(base(5)))
    var job = base(0)
    var config = job["config"] as! [String: Any]
    config["transformer_weight_cache_gb"] = 20
    job["config"] = config
    XCTAssertThrowsError(try parse(job))
  }

  func testArtifactBindsExactPromptSourceOrderAndNativeRows() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let url = dir.appendingPathComponent("rows.safetensors")
    let sources = ["left", "right"]
    let tokens = H3QwenRequest(tokenIDs: [1,2,3,4,5,6,7], tags: [0,0,0,0,0,0,1], visualRanges: [0..<3,3..<6])
    let metadata = ["format": H3PlatoConditioning.format, "prompt": "A picture.", "source_sha256": "[\"left\",\"right\"]",
      "model_sha256": H3PlatoConditioning.publishedModel, "key_sha256": H3PlatoConditioning.publishedKey,
      "text_lora":"true", "vision_lora":"true", "vis_lora_scale":"1.0", "te_lora_scale":"1.0"]
    try save(arrays: ["ids": MLXArray(tokens.tokenIDs), "tags": MLXArray(tokens.tags),
      "hidden": MLXArray.zeros([7,5120], dtype: .bfloat16)], metadata: metadata, url: url)
    let checksum = SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
    let input = try H3PlatoConditioning(["plato_conditioning": url.path, "plato_conditioning_sha256": checksum,
      "plato_model_sha256": H3PlatoConditioning.publishedModel, "plato_key_sha256": H3PlatoConditioning.publishedKey])
    XCTAssertEqual(try input.verify(prompt: "A picture.", digests: sources, tokens: tokens).decode().hidden.shape, [7,5120])
    XCTAssertThrowsError(try input.verify(prompt: "A different picture.", digests: sources, tokens: tokens))
    XCTAssertThrowsError(try input.verify(prompt: "A picture.", digests: sources.reversed(), tokens: tokens))
    let swapped = H3QwenRequest(tokenIDs: tokens.tokenIDs.reversed(), tags: tokens.tags, visualRanges: tokens.visualRanges)
    XCTAssertThrowsError(try input.verify(prompt: "A picture.", digests: sources, tokens: swapped))
  }
}
