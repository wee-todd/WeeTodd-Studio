import CryptoKit
import Foundation
import TensorIO

/// The dedicated Image Studio recipe requires the fitted Unsloth transformer. The model-preparation
/// tool verifies the entire output. On launch of a render, verify both repaired tensors in place.
enum H3ImageAgentCalibration {
  static let modelSHA256 = "be6a3a3938acd682b50ba8359fcd9b4fd15ab1d552ba0cf5b7ddbbd58361800f"
  private static let repaired: [(name: String, shape: [UInt64], digest: String)] = [
    ("blocks.24.attn.out_proj.weight", [5376, 7168], "3d6cfd88d0e42d9dd73de9ad15dd460cfc97d881b0fc4d99b8643e09663cbc17"),
    ("blocks.24.mlp.fc2.weight", [5376, 14336], "1df827002c7ea14a9c461589bf9cfdd614c217f52e49a04d2ebb08b9df58ca83")
  ]

  static func verify(_ url: URL, checkCancellation: () throws -> Void) throws -> SafeTensorFile {
    try checkCancellation()
    let file = try SafeTensorFile(url: url)
    let error = StudioError.invalid("Image Studio requires the calibrated UD-Q4_K_XL transformer. Prepare it using the model setup guide.")
    guard file.fileByteCount == 40_234_649_896, file.metadata["sourceGGUF"] == "UD-Q4_K_XL" else { throw error }
    for expected in repaired {
      guard let tensor = file.tensors[expected.name], tensor.shape == expected.shape, tensor.dtype == "BF16" else { throw error }
      var hash = SHA256()
      var start: UInt64 = 0
      while start < tensor.byteCount {
        try checkCancellation()
        let end = min(start + 4 * 1024 * 1024, tensor.byteCount)
        try file.withTensorBytes(named: expected.name, range: start..<end, access: .buffered) { hash.update(bufferPointer: $0) }
        start = end
      }
      guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == expected.digest else { throw error }
    }
    try file.checkUnchanged(at: url)
    return file
  }
}
