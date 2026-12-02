import CryptoKit
import Darwin
import Foundation
import TensorIO

/// Image-only merger output. The language encoder still conditions these rows on each prompt.
/// The grid counts 16-pixel patches before the 2x2 merge, in upright image coordinates.
public enum H3PlatoReferenceArtifact {
  public static let format = "weetodd-h3-plato-4b-reference-v1"
  public static let processor = "native-still-imageio-aspect-grid32-1048576-qwen16-merge2-v1"
  public static let maximumPixels = 1_048_576
  public static let featureWidth = 2560
  public static let visualLoRAPairs = 98

  public struct Features {
    public let height: Int
    public let width: Int
    public let bytes: Data
    public var rows: Int { height * width / 4 }
  }

  private static let model = H3PlatoKeySelection.Donor.qwen4B.weightsSHA256
  private static let key = H3PlatoKeySelection.Variant.textVisionLoRA.keySHA256

  public static func sourceDigest(_ source: URL) throws -> String {
    guard source.isFileURL else { throw ContractError.invalid("Choose a local reference photo.") }
    let fd = open(source.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)
    guard fd >= 0 else { throw ContractError.invalid("Cannot open the reference photo.") }
    let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    defer { try? handle.close() }
    var info = stat()
    guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG,
      (1...1_073_741_824).contains(info.st_size) else {
      throw ContractError.invalid("Choose a regular reference photo up to 1 GiB.")
    }
    var hash = SHA256(), remaining = Int(info.st_size)
    while remaining > 0 {
      try Task.checkCancellation()
      let consumed = try autoreleasepool {
        let data = try handle.read(upToCount: min(remaining, 1024 * 1024)) ?? Data()
        hash.update(data: data)
        return data.count
      }
      guard consumed > 0 else { throw ContractError.invalid("The reference photo changed.") }
      remaining -= consumed
    }
    guard (try handle.read(upToCount: 1) ?? Data()).isEmpty else { throw ContractError.invalid("The reference photo changed.") }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
  }

  private static func identity(_ source: String) -> Data {
    Data([format, processor, model, key, source].joined(separator: "\n").utf8)
  }

  public static func url(in directory: URL, source: String) throws -> URL {
    guard directory.isFileURL, source.utf8.count == 64,
      source.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
      throw ContractError.invalid("Invalid H3 reference cache directory or photo digest.")
    }
    var status = stat()
    if lstat(directory.path, &status) == 0 {
      guard status.st_mode & S_IFMT == S_IFDIR else {
        throw ContractError.invalid("Choose a reference cache folder inside the project.")
      }
    } else if errno != ENOENT {
      throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    let name = SHA256.hash(data: identity(source)).map { String(format: "%02x", $0) }.joined()
    return directory.appendingPathComponent(name + ".safetensors")
  }

  private static func checkGrid(height: Int, width: Int) throws {
    guard (2...128).contains(height), (2...128).contains(width),
      height.isMultiple(of: 2), width.isMultiple(of: 2),
      (16...(maximumPixels / 256)).contains(height * width) else {
      throw ContractError.invalid("Invalid Plato reference feature grid.")
    }
  }

  // Bind both grid axes as well as the embedding bytes to the selected source and encoder.
  private static func checksum(_ bytes: Data, height: Int, width: Int, source: String) -> String {
    var hash = SHA256()
    hash.update(data: identity(source))
    hash.update(data: Data("\n\(height)x\(width)\n".utf8))
    hash.update(data: bytes)
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
  }

  private static func finite(_ bytes: Data) -> Bool {
    bytes.withUnsafeBytes { buffer in
      for offset in stride(from: 0, to: bytes.count, by: 2) {
        if buffer.loadUnaligned(fromByteOffset: offset, as: UInt16.self).littleEndian & 0x7f80 == 0x7f80 { return false }
      }
      return true
    }
  }

  public static func read(_ fileURL: URL, source: String) throws -> Features {
    let file = try SafeTensorFile(url: fileURL, maximumHeaderBytes: 8192)
    let meta = file.metadata
    guard meta["format"] == format, meta["processor"] == processor, meta["model_sha256"] == model,
      meta["key_sha256"] == key, meta["source_sha256"] == source,
      let h = meta["grid_height"].flatMap(Int.init), let w = meta["grid_width"].flatMap(Int.init) else {
      throw ContractError.invalid("Prepared reference belongs to another photo or encoder.")
    }
    try checkGrid(height: h, width: w)
    guard file.tensors.count == 1, let tensor = file.tensors["vision_features"], tensor.dtype == "BF16",
      tensor.shape == [UInt64(h * w / 4), UInt64(featureWidth)] else {
      throw ContractError.invalid("Invalid Plato reference feature tensor.")
    }
    let bytes = try file.withTensorBytes(named: "vision_features") { Data($0) }
    guard checksum(bytes, height: h, width: w, source: source) == meta["features_sha256"], finite(bytes) else {
      throw ContractError.invalid("Prepared reference failed its feature checksum.")
    }
    try file.checkUnchanged(at: fileURL)
    return Features(height: h, width: w, bytes: bytes)
  }

  public static func store(_ bytes: Data, height: Int, width: Int, source: String, directory: URL) throws {
    let destination = try url(in: directory, source: source)
    try checkGrid(height: height, width: width)
    let rows = height * width / 4
    guard bytes.count == rows * featureWidth * 2, finite(bytes) else {
      throw ContractError.invalid("Invalid BF16 feature values or byte count for the prepared reference grid.")
    }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    let staging = directory.appendingPathComponent(".\(UUID().uuidString).partial")
    defer { try? FileManager.default.removeItem(at: staging) }
    let metadata = ["format": format, "processor": processor, "source_sha256": source,
      "model_sha256": model, "key_sha256": key, "grid_height": String(height), "grid_width": String(width),
      "features_sha256": checksum(bytes, height: height, width: width, source: source)]
    let tensor = try SafeTensorStreamWriter.Tensor(dtype: "BF16", shape: [UInt64(rows), UInt64(featureWidth)])
    let writer = try SafeTensorStreamWriter(url: staging, tensors: ["vision_features": tensor], metadata: metadata)
    try bytes.withUnsafeBytes { buffer in
      for start in stride(from: 0, to: bytes.count, by: 4 * 1024 * 1024) {
        let stop = min(bytes.count, start + 4 * 1024 * 1024)
        try writer.append(tensor: "vision_features", bytes: UnsafeRawBufferPointer(rebasing: buffer[start..<stop]))
      }
    }
    _ = try writer.finish()
    try Task.checkCancellation()
    // Both paths are on the project volume. Atomic replacement also repairs a corrupt entry
    // without dropping a known-good file if a write is interrupted.
    guard rename(staging.path, destination.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
  }
}
