import CGGML
import CryptoKit
import Foundation

struct ConversionError: LocalizedError {
  var errorDescription: String?
  init(_ text: String) { errorDescription = text }
}

let sourceSHA = "90616d8cef7d4c234485c17ba63db85db1cbe38f50400e66e704060c2494ffdd"
let teacherSHA = "a767f5325db019588b3491a93d80288d336c826a7aeb87bec67675e554367222"
let resultSHA = "be6a3a3938acd682b50ba8359fcd9b4fd15ab1d552ba0cf5b7ddbbd58361800f"
let resultSize: UInt64 = 40_234_649_896
let repairedShapes = ["blocks.24.attn.out_proj.weight": [5376, 7168], "blocks.24.mlp.fc2.weight": [5376, 14336]]

func hex(_ hash: SHA256.Digest) -> String { hash.map { String(format: "%02x", $0) }.joined() }

func digest(_ url: URL, bytes: UInt64) throws -> String {
  let f = try FileHandle(forReadingFrom: url)
  defer { try? f.close() }
  guard try f.seekToEnd() == bytes else { throw ConversionError("Wrong file size: \(url.lastPathComponent)") }
  try f.seek(toOffset: 0)
  var hash = SHA256()
  while try autoreleasepool(invoking: {
    guard let chunk = try f.read(upToCount: 4 << 20), !chunk.isEmpty else { return false }
    hash.update(data: chunk)
    return true
  }) {}
  return hex(hash.finalize())
}

func checkedColumns(_ data: Data) throws -> [String: [Int]] {
  let indices = try JSONDecoder().decode([String: [Int]].self, from: data)
  guard Set(indices.keys) == Set(repairedShapes.keys) else { throw ConversionError("Unexpected calibration targets.") }
  for (name, values) in indices {
    let width = repairedShapes[name]![1]
    guard values.count == width / 64, values == values.sorted(), Set(values).count == values.count,
      values.allSatisfy({ (0..<width).contains($0) }) else { throw ConversionError("Invalid fitted channel indices for \(name).") }
  }
  return indices
}

extension FileHandle {
  func readExactly(_ length: Int) throws -> Data {
    guard let data = try read(upToCount: length), data.count == length else { throw ConversionError("Unexpected end of weight data.") }
    return data
  }
}

struct Teacher {
  let file: FileHandle
  let starts: [String: UInt64]
  init(url: URL) throws {
    file = try FileHandle(forReadingFrom: url)
    let length = try file.readExactly(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
    guard length <= 4 << 20, let header = try JSONSerialization.jsonObject(with: file.readExactly(Int(length))) as? [String: Any] else {
      throw ConversionError("Invalid teacher safetensors header.")
    }
    var starts: [String: UInt64] = [:]
    for (name, shape) in repairedShapes {
      guard let tensor = header[name] as? [String: Any], tensor["dtype"] as? String == "BF16",
        tensor["shape"] as? [Int] == shape, let offsets = tensor["data_offsets"] as? [UInt64], offsets.count == 2,
        offsets[1] >= offsets[0], offsets[1] - offsets[0] == UInt64(shape[0] * shape[1] * 2) else {
        throw ConversionError("Invalid teacher tensor \(name).")
      }
      starts[name] = 8 + length + offsets[0]
    }
    self.starts = starts
  }

  func restore(_ name: String, columns: [Int], firstValue: Int, payload: inout [ggml_bf16_t]) throws {
    let width = repairedShapes[name]![1]
    guard firstValue.isMultiple(of: width), payload.count.isMultiple(of: width) else { throw ConversionError("Misaligned repair rows.") }
    try file.seek(toOffset: starts[name]! + UInt64(firstValue * 2))
    let original = try file.readExactly(payload.count * 2)
    original.withUnsafeBytes { bytes in
      for row in stride(from: 0, to: payload.count, by: width) {
        for c in columns {
          let index = row + c
          payload[index].bits = bytes.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self).littleEndian
        }
      }
    }
  }
}

struct Tensor {
  let name: String, kind: ggml_type, dtype: String, shape: [Int], start: UInt64, elements: Int
  var byteCount: Int { elements * (dtype == "F32" ? 4 : 2) }
  var quantized: Bool { [GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K].contains(kind) }
}

func sourceLayout(_ url: URL) throws -> [Tensor] {
  guard let context = gguf_init_from_file(url.path, gguf_init_params(no_alloc: true, ctx: nil)) else {
    throw ConversionError("Unable to read the GGUF header.")
  }
  defer { gguf_free(context) }
  guard gguf_get_n_tensors(context) == 528 else { throw ConversionError("The calibrated source requires 528 GGUF tensors.") }
  let start = gguf_get_data_offset(context)
  return try (0..<gguf_get_n_tensors(context)).map { index in
    let kind = gguf_get_tensor_type(context, index)
    let dtype: String
    switch kind {
    case GGML_TYPE_F32: dtype = "F32"
    case GGML_TYPE_F16: dtype = "F16"
    case GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K: dtype = "BF16"
    default: throw ConversionError("Unsupported GGUF tensor type.")
    }
    let dims = gguf_get_tensor_ne(context, index)!
    var shape = Array(UnsafeBufferPointer(start: dims, count: Int(GGML_MAX_DIMS))).map(Int.init)
    while shape.count > 1 && shape.last == 1 { shape.removeLast() }
    let elements = shape.reduce(1, *)
    return Tensor(name: String(cString: gguf_get_tensor_name(context, index)), kind: kind, dtype: dtype,
      shape: Array(shape.reversed()), start: UInt64(start + gguf_get_tensor_offset(context, index)), elements: elements)
  }.sorted { $0.start < $1.start }
}

func outputHeader(_ tensors: [Tensor], reservedBytes: Int? = nil) throws -> Data {
  var fields: [String: Any] = [:], offset = 0
  for t in tensors {
    fields[t.name] = ["dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, offset + t.byteCount]] as [String: Any]
    offset += t.byteCount
  }
  fields["__metadata__"] = ["sourceGGUF": "UD-Q4_K_XL",
    "config": #"{"transformer":{"pdd_steps":6,"pdd_sigmas":[1.0,0.967523694,0.887548506,0.75,0.532773912,0.232008874,0.0]}}"#]
  var header = try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
  // The qualified release reserved its initial header size when normalizing sourceGGUF metadata.
  let padded = reservedBytes ?? (header.count + 7) / 8 * 8
  guard padded >= header.count, padded.isMultiple(of: 8) else { throw ConversionError("Invalid reserved header size.") }
  header.append(Data(repeating: 32, count: padded - header.count))
  var n = UInt64(header.count).littleEndian
  return withUnsafeBytes(of: &n) { Data($0) } + header
}

func convert(_ source: URL, teacher: Teacher, columns: [String: [Int]], output: FileHandle?) throws -> String {
  let tensors = try sourceLayout(source)
  let input = try FileHandle(forReadingFrom: source)
  defer { try? input.close() }
  var hash = SHA256(), count: UInt64 = 0
  func emit(_ data: Data) throws {
    hash.update(data: data)
    try output?.write(contentsOf: data)
    count += UInt64(data.count)
  }
  try emit(outputHeader(tensors, reservedBytes: 55_744))
  for t in tensors {
    try input.seek(toOffset: t.start)
    if !t.quantized {
      var remaining = t.byteCount
      while remaining > 0 {
        let bytes = min(4 << 20, remaining)
        try autoreleasepool { try emit(input.readExactly(bytes)) }
        remaining -= bytes
      }
      continue
    }
    guard let decode = ggml_get_type_traits(t.kind)?.pointee.to_float, let width = t.shape.last,
      width.isMultiple(of: 256), t.shape.count == 2 else { throw ConversionError("Invalid quantized matrix \(t.name).") }
    let chunk = max(1, (1 << 20) / width) * width
    for start in stride(from: 0, to: t.elements, by: chunk) {
      try autoreleasepool {
        let n = min(chunk, t.elements - start)
        let packed = try input.readExactly(ggml_row_size(t.kind, Int64(n)))
        var decoded = [Float](repeating: 0, count: n)
        var result = [ggml_bf16_t](repeating: ggml_bf16_t(), count: n)
        packed.withUnsafeBytes { decode($0.baseAddress, &decoded, Int64(n)) }
        ggml_fp32_to_bf16_row(&decoded, &result, Int64(n))
        if let fittedColumns = columns[t.name] {
          guard repairedShapes[t.name] == t.shape else { throw ConversionError("Wrong repair geometry.") }
          try teacher.restore(t.name, columns: fittedColumns, firstValue: start, payload: &result)
        }
        try result.withUnsafeBytes { try emit(Data($0)) }
      }
    }
  }
  guard count == resultSize else { throw ConversionError("Converted size \(count) differs from the calibrated release.") }
  return hex(hash.finalize())
}

func prepare(_ arguments: [String]) throws {
  guard arguments.count == 4 else { throw ConversionError("Usage: prepare.sh SOURCE.gguf TEACHER.safetensors OUTPUT.safetensors|--verify-only") }
  let manager = FileManager.default
  let source = URL(fileURLWithPath: arguments[1])
  let teacherURL = URL(fileURLWithPath: arguments[2])
  let dest = arguments[3] == "--verify-only" ? nil : URL(fileURLWithPath: arguments[3]).standardizedFileURL
  if let dest, manager.fileExists(atPath: dest.path) {
    guard try digest(dest, bytes: resultSize) == resultSHA else { throw ConversionError("Destination exists with different content.") }
    print("Verified installed calibrated transformer at \(dest.path)")
    return
  }
  let columns = try checkedColumns(Data(contentsOf: URL(fileURLWithPath: arguments[0])))
  guard try digest(source, bytes: 13_607_428_832) == sourceSHA else { throw ConversionError("Wrong Unsloth GGUF digest.") }
  guard try digest(teacherURL, bytes: 40_234_657_162) == teacherSHA else { throw ConversionError("Wrong licensed BF16 teacher digest.") }
  let teacher = try Teacher(url: teacherURL)
  defer { try? teacher.file.close() }
  let partial = dest.map { $0.deletingLastPathComponent().appendingPathComponent(".calibration-\(UUID().uuidString).part") }
  defer { if let partial { try? manager.removeItem(at: partial) } }
  let stream = try partial.map { partial in
    try manager.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
    guard manager.createFile(atPath: partial.path, contents: nil) else { throw ConversionError("Cannot create output beside destination.") }
    return try FileHandle(forWritingTo: partial)
  }
  defer { try? stream?.close() }
  let check = try convert(source, teacher: teacher, columns: columns, output: stream)
  guard check == resultSHA else { throw ConversionError("Calibrated output SHA-256 mismatch: \(check)") }
  if let dest, let partial {
    try stream?.synchronize()
    try stream?.close()
    try manager.moveItem(at: partial, to: dest)
  }
  print("Verified \(resultSize) bytes, SHA-256 \(check)")
}

#if !H3_MODEL_TESTS
@main enum Prepare {
  static func main() {
    do { try prepare(Array(CommandLine.arguments.dropFirst())) }
    catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
  }
}
#endif
