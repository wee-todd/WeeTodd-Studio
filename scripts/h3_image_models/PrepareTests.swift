import CGGML
import Foundation

@main struct PrepareTests {
  static func main() throws {
    let fixture = URL(fileURLWithPath: CommandLine.arguments[1])
    let columns = try checkedColumns(Data(contentsOf: fixture))
    precondition(columns["blocks.24.attn.out_proj.weight"]?.count == 112)
    precondition(columns["blocks.24.mlp.fc2.weight"]?.count == 224)
    var broken = columns
    broken["blocks.24.attn.out_proj.weight"]![0] = -1
    do {
      _ = try checkedColumns(JSONEncoder().encode(broken))
      fatalError("Out-of-range channel was accepted")
    } catch is ConversionError {}

    let t = Tensor(name: "x", kind: GGML_TYPE_F16, dtype: "F16", shape: [2, 3], start: 0, elements: 6)
    let header = try outputHeader([t])
    let size = header.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
    precondition(size.isMultiple(of: 8) && size == header.count - 8)
    let fields = try JSONSerialization.jsonObject(with: header.dropFirst(8)) as! [String: Any]
    let parsed = fields["x"] as! [String: Any]
    precondition(parsed["data_offsets"] as? [Int] == [0,12] && parsed["shape"] as? [Int] == [2,3])

    let temporary = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try Data("abc".utf8).write(to: temporary)
    defer { try? FileManager.default.removeItem(at: temporary) }
    let hash = try digest(temporary, bytes: 3)
    precondition(hash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    do { _ = try digest(temporary, bytes: 4); fatalError("Wrong length was accepted") } catch is ConversionError {}
    print("H3 calibration indices, safetensors header and input identity checks passed.")
  }
}
