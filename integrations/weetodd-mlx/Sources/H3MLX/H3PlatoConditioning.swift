import CryptoKit
import Foundation
import InferenceContracts
import MLX
import TensorIO

/// A frozen picture-conditioned 4B encoder result. The sampler receives the same H3 IDs,
/// modality tags and row boundaries that its original 32B encoder would use.
struct H3PlatoConditioning: Sendable {
  let url: URL
  let artifactSHA256: String
  let modelSHA256: String
  let keySHA256: String
  static let format = "weetodd-h3-plato-4b-vision-v1"
  static let publishedModel = H3PlatoKeySelection.Donor.qwen4B.weightsSHA256
  static let publishedKey = H3PlatoKeySelection.Variant.textVisionLoRA.keySHA256

  init(_ components: [String:Any]) throws {
    guard let path = components["plato_conditioning"] as? String,
      path.hasPrefix("/"), !path.utf8.contains(0),
      let artifact = components["plato_conditioning_sha256"] as? String, artifact.utf8.count == 64,
      artifact.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
      let model = components["plato_model_sha256"] as? String, model == Self.publishedModel,
      let key = components["plato_key_sha256"] as? String, key == Self.publishedKey else {
      throw H3CheckpointError.invalid("Choose the frozen 4B visual conditioning, installed Qwen3.5-4B model digest and published 4B vision key digest.")
    }
    url = URL(fileURLWithPath:path); artifactSHA256 = artifact; modelSHA256 = model; keySHA256 = key
  }

  struct Verified {
    let file: SafeTensorFile
    let url: URL
    let tokens: H3QwenRequest
    func decode() throws -> H3QwenTextEncoder.Output {
      try file.checkUnchanged(at:url)
      let hidden = try file.withTensorBytes(named:"hidden") {
        MLXArray($0, [tokens.tags.count, 5120], type:UInt16.self).view(dtype:.bfloat16)
      }
      eval(hidden)
      try file.checkUnchanged(at:url)
      return .init(hidden:hidden,tokenIDs:tokens.tokenIDs,tags:tokens.tags)
    }
  }

  func verify(prompt: String, digests: [String], tokens: H3QwenRequest) throws -> Verified {
    let file = try SafeTensorFile(url:url, maximumHeaderBytes:1024*1024)
    let rows = UInt64(tokens.tokenIDs.count)
    let metadata = file.metadata
    guard digests.count <= 4, tokens.visualRanges.count == digests.count,
      metadata["format"] == Self.format, metadata["vision_lora"] == "true", metadata["text_lora"] == "true",
      metadata["vis_lora_scale"] == "1.0", metadata["te_lora_scale"] == "1.0", metadata["prompt"].map({ $0.utf8.elementsEqual(prompt.utf8) }) == true,
      let sources = metadata["source_sha256"],
      try JSONDecoder().decode([String].self, from:Data(sources.utf8)) == digests,
      metadata["model_sha256"] == modelSHA256, metadata["key_sha256"] == keySHA256 else {
      throw H3CheckpointError.invalid("Plato conditioning metadata differs from the prompt, ordered source digests, 4B model or key.")
    }
    guard Set(file.tensors.keys) == ["ids","tags","hidden"],
      file.tensors["hidden"]?.dtype == "BF16", file.tensors["hidden"]?.shape == [rows,5120],
      file.tensors["ids"]?.dtype == "I32", file.tensors["ids"]?.shape == [rows],
      file.tensors["tags"]?.dtype == "I32", file.tensors["tags"]?.shape == [rows] else {
      throw H3CheckpointError.invalid("Plato conditioning requires BF16 [rows,5120] and ordered I32 ids/tags [rows].")
    }
    for (name,expected) in [("ids",tokens.tokenIDs),("tags",tokens.tags)] {
      let matches = try file.withTensorBytes(named:name) { bytes in
        expected.enumerated().allSatisfy { index,value in
          bytes.loadUnaligned(fromByteOffset:index * 4, as:Int32.self).littleEndian == value
        }
      }
      guard matches else { throw H3CheckpointError.invalid("Plato \(name) differ from the H3 tokenizer and supplied visual grids.") }
    }
    let handle = try FileHandle(forReadingFrom:url)
    defer { try? handle.close() }
    var hash = SHA256()
    while let chunk = try handle.read(upToCount:1024*1024), !chunk.isEmpty {
      try Task.checkCancellation()
      hash.update(data:chunk)
    }
    guard hash.finalize().map({ String(format:"%02x",$0) }).joined() == artifactSHA256 else {
      throw H3CheckpointError.invalid("Plato conditioning file SHA-256 differs from the saved recipe.")
    }
    let finite = try file.withTensorBytes(named:"hidden") { bytes in
      for offset in stride(from:0,to:bytes.count,by:2) {
        if bytes.loadUnaligned(fromByteOffset:offset,as:UInt16.self).littleEndian & 0x7f80 == 0x7f80 { return false }
      }
      return true
    }
    guard finite else { throw H3CheckpointError.invalid("Plato conditioning contains a non-finite BF16 value.") }
    try file.checkUnchanged(at:url)
    return Verified(file:file,url:url,tokens:tokens)
  }
}
