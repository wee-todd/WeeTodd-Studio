import Foundation
import MLX
import XCTest
@testable import H3MLX

final class H3NativeImageVAETests: XCTestCase {
  func testOfficialFP16ImageDecoderAndEncoderAreAdmitted() throws {
    let url = try checkpoint()
    defer { try? FileManager.default.removeItem(at: url) }
    XCTAssertNoThrow(try H3NativeImageVAE.preflight(checkpoint: url))
    XCTAssertNoThrow(try H3NativeImageVAE.preflightEncoding(checkpoint: url))
  }

  func testRejectsPrunaWidthWrongLastBlockAndMissingEncoderBeforeInference() throws {
    for mutation in ["pruna", "last_block", "encoder"] {
      let url = try checkpoint(mutation: mutation)
      defer { try? FileManager.default.removeItem(at: url) }
      if mutation == "encoder" {
        XCTAssertNoThrow(try H3NativeImageVAE.preflight(checkpoint: url))
        XCTAssertThrowsError(try H3NativeImageVAE.preflightEncoding(checkpoint: url))
      } else {
        XCTAssertThrowsError(try H3NativeImageVAE.preflight(checkpoint: url))
      }
    }
  }

  func testImageRotaryUsesTwoCoordinatesAndLeavesUnrotatedHalf() throws {
    try Device.withDefaultDevice(.cpu) {
      let positions = H3NativeImageVAE.positions(height: 2, width: 2)
      XCTAssertEqual(positions.shape, [1, 9, 2])
      XCTAssertEqual(positions[0, 0].asArray(Float.self), [-0.5, -0.5])
      XCTAssertEqual(positions[0, 3].asArray(Float.self), [0.5, 0.5])
      XCTAssertEqual(positions[0, 4..<9].asArray(Float.self), Array(repeating: 0, count: 10))
      let normalized = MLXArray.ones([1, 9, 1, 64])
      let rotated = try H3NativeImageVAE.rotate(normalized, positions: positions)
      XCTAssertEqual(rotated.shape, [1, 9, 1, 64])
      XCTAssertEqual(rotated[0, 0, 0, 32..<64].asArray(Float.self), Array(repeating: 1, count: 32))
      XCTAssertEqual(rotated[0, 0, 0, 0].item(Float.self), -1, accuracy: 1e-6)
      XCTAssertEqual(rotated[0, 0, 0, 16].item(Float.self), -1, accuracy: 1e-6)
      XCTAssertEqual(rotated[0, 4, 0].asArray(Float.self), Array(repeating: 1, count: 64))
    }
  }

  func testImagePatchesUnpackChannelMajorAndKeepSingleFrame() {
    Device.withDefaultDevice(.cpu) {
      let projected = MLXArray((0..<1536).map(Float.init), [1, 2, 768])
      let image = H3NativeImageVAE.unpatch(projected, height: 1, width: 2)
      XCTAssertEqual(image.shape, [1, 1, 16, 32, 3])
      XCTAssertEqual(image[0, 0, 0, 0].asArray(Float.self), [0, 256, 512])
      XCTAssertEqual(image[0, 0, 15, 31].asArray(Float.self), [1023, 1279, 1535])
    }
  }

  func testPublisherNormalizationIsUsedWithoutCheckpointStatistics() {
    Device.withDefaultDevice(.cpu) {
      let normalized = MLXArray.zeros([1, 1, 2, 2, 24])
      let native = H3NativeImageVAE.denormalize(normalized)
      XCTAssertEqual(native.shape, normalized.shape)
      XCTAssertEqual(native[0, 0, 0, 0, 0].item(Float.self), 0.858090341091156, accuracy: 1e-7)
      XCTAssertEqual(native[0, 0, 1, 1, 23].item(Float.self), 0.7056031823158264, accuracy: 1e-7)
      let unit = H3NativeImageVAE.denormalize(MLXArray.ones([1, 1, 1, 1, 24]))
      XCTAssertEqual(unit[0, 0, 0, 0, 0].item(Float.self), 2.0804677605628967, accuracy: 1e-6)
    }
  }

  func testRejectsInvalidLatentAndRGBGeometryBeforeOpeningCheckpoint() throws {
    let absent = URL(fileURLWithPath: "/no-image-vae.safetensors")
    try Device.withDefaultDevice(.cpu) {
      XCTAssertThrowsError(try H3NativeImageVAE.decode(latent: MLXArray.zeros([1, 2, 2, 2, 24]), checkpoint: absent))
      XCTAssertThrowsError(try H3NativeImageVAE.encodeReference(rgb8: Data(count: 32 * 32 * 3 - 1), width: 32, height: 32, checkpoint: absent))
    }
  }

  /// Opt-in real-weight smoke test, kept out of ordinary CI and checkpoint-free runs.
  func testRealCheckpointReferenceRoundTripWhenRequested() throws {
    guard let location = ProcessInfo.processInfo.environment["WEETODD_H3_IMAGE_VAE"] else {
      throw XCTSkip("Set WEETODD_H3_IMAGE_VAE to qualify the released FP16 VAE on Metal.")
    }
    let checkpoint = URL(fileURLWithPath: location)
    try H3NativeImageVAE.preflightEncoding(checkpoint: checkpoint)
    var source = Data()
    for y in 0..<64 {
      for x in 0..<64 { source.append(contentsOf: [UInt8(x * 4), UInt8(y * 4), 128]) }
    }
    let started = Date()
    let latent = try H3NativeImageVAE.encodeReference(rgb8: source, width: 64, height: 64, checkpoint: checkpoint)
    let encoded = Date()
    XCTAssertEqual(latent.shape, [1, 1, 4, 4, 24])
    XCTAssertTrue(all(isFinite(latent)).item(Bool.self))
    let pixels = try H3NativeImageVAE.decode(latent: latent, checkpoint: checkpoint)
    let finished = Date()
    XCTAssertEqual(pixels.shape, [1, 1, 64, 64, 3])
    XCTAssertTrue(all(isFinite(pixels)).item(Bool.self))
    let rgb = try H3LatentCodec.videoPixelsRGB8(pixels).asArray(UInt8.self)
    let error = zip(source, rgb).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) / 255 } / Double(source.count)
    XCTAssertLessThan(error, 0.15, "A simple color gradient should survive the real VAE round trip.")
    print("H3 image VAE qualification: encode_seconds=\(encoded.timeIntervalSince(started)), decode_seconds=\(finished.timeIntervalSince(encoded)), mean_rgb_error=\(error), mlx_peak_bytes=\(Memory.peakMemory), mlx_active_bytes=\(Memory.activeMemory)")
  }

  private func checkpoint(mutation: String = "") throws -> URL {
    var header: [String: Any] = [:]
    var offset: UInt64 = 0
    func tensor(_ name: String, _ shape: [Int], dtype: String = "F16") {
      let count = UInt64(shape.reduce(1, *) * (dtype == "F32" ? 4 : 2))
      header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + count]]
      offset += count
    }
    tensor("post_quant_conv.weight", [24, 24, 1, 1])
    tensor("post_quant_conv.bias", [24])
    tensor("decoder.mask_token", [1, 1, 1024])
    tensor("decoder.x_embedder.weight", [mutation == "pruna" ? 2048 : 1024, 24])
    tensor("decoder.x_embedder.bias", [1024])
    tensor("decoder.register_tokens", [1, 4, 1024])
    tensor("decoder.norm_out.weight", [1024])
    tensor("decoder.norm_out.bias", [1024])
    tensor("decoder.proj_out.weight", [768, 1024])
    tensor("decoder.proj_out.bias", [768])
    for index in 0..<24 {
      let prefix = "decoder.transformer_blocks.\(index)."
      for name in ["norm1.weight", "norm2.weight", "scale1", "scale2"] { tensor(prefix + name, [1024]) }
      for (name, rows, columns) in [
        ("attn.to_qkv", 3072, 1024), ("attn.to_out", 1024, 1024),
        ("ff.w1", 8192, 1024), ("ff.w2", 1024, 4096),
      ] {
        tensor(prefix + name + ".weight", [rows, columns],
          dtype: mutation == "last_block" && index == 23 && name == "ff.w2" ? "BF16" : "F16")
        tensor(prefix + name + ".bias", [rows])
      }
    }
    if mutation != "encoder" {
      func conv(_ name: String, _ input: Int, _ output: Int, kernel: Int = 3) {
        tensor(name + ".weight", [output, input, kernel, kernel, kernel])
        tensor(name + ".bias", [output])
      }
      func norm(_ name: String, _ count: Int) {
        tensor(name + ".weight", [count]); tensor(name + ".bias", [count])
      }
      let channels = [128, 256, 256, 512, 512, 1024]
      conv("encoder.conv_in", 3, 128)
      for (index, output) in channels.enumerated() {
        let input = index == 0 ? output : channels[index - 1]
        let prefix = "encoder.down.\(index)"
        for (block, blockInput) in [input, output].enumerated() {
          let stem = prefix + ".block.\(block)"
          norm(stem + ".norm1", blockInput); norm(stem + ".norm2", output)
          conv(stem + ".conv1", blockInput, output); conv(stem + ".conv2", output, output)
          if blockInput != output { conv(stem + ".nin_shortcut", blockInput, output, kernel: 1) }
        }
        if index < 4 { conv(prefix + ".downsample.conv", output, output) }
      }
      norm("encoder.norm_out", 1024); conv("encoder.conv_out", 1024, 48)
      conv("quant_conv", 48, 48, kernel: 1)
    }
    let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    var length = UInt64(json.count).littleEndian
    var bytes = withUnsafeBytes(of: &length) { Data($0) }
    bytes.append(json)
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
    try bytes.write(to: url)
    let file = try FileHandle(forWritingTo: url)
    defer { try? file.close() }
    try file.truncate(atOffset: UInt64(bytes.count) + offset)
    return url
  }
}
