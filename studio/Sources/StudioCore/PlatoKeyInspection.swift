import Foundation
import InferenceContracts
import TensorIO

enum PlatoKeyCollection: Sendable {
  case h3, moss

  var repository: String {
    switch self {
    case .h3: return "Alissonerdx/TE-PK-Minimax-H3"
    case .moss: return "nynxz/PlatoKeys"
    }
  }

  var revision: String {
    switch self {
    case .h3: return "973b0fb2c7a758f31c8874982070e94ad2fa1226"
    case .moss: return "69c4f73db84c5cde2def8890da1ac06f27355ad0"
    }
  }
}

struct PlatoKeyRelease: Sendable {
  let collection: PlatoKeyCollection
  let path, donor, target, variant: String
  let bytes: Int64
  let sha256: String

  init(_ collection: PlatoKeyCollection, _ path: String, donor: String, target: String,
    variant: String, bytes: Int64, sha256: String) {
    self.collection = collection
    self.path = path
    self.donor = donor
    self.target = target
    self.variant = variant
    self.bytes = bytes
    self.sha256 = sha256
  }
}

/// Identity of a pinned publication. Execution capability is qualified separately per donor and task.
public struct PlatoKeyInspection: Encodable, Identifiable, Sendable {
  public let donor, target, variant, publishedPath, sha256: String
  public let source: URL
  public let fileBytes: Int64
  public var id: String { sha256 }
  public var supportsMOSSTextGeneration: Bool { sha256 == MOSSPlatoKeySelection.keyDigest }
  public var supportsH3TextGeneration: Bool { H3PlatoKeySelection.Variant(keySHA256: sha256) != nil }

  public static func inspect(_ url: URL) throws -> Self {
    try inspect(url, releases: releases)
  }

  static func inspect(_ url: URL, releases: [PlatoKeyRelease]) throws -> Self {
    guard url.isFileURL else { throw StudioError.invalid("Choose a local Plato’s Key file.") }
    let file = url.resolvingSymlinksInPath()
    let values = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    guard values.isRegularFile == true, let size = values.fileSize else {
      throw StudioError.invalid("Choose a regular safetensors file.")
    }
    let unknown = StudioError.invalid("This file does not match a cataloged H3 or MOSS Plato’s Key. Check the release and download integrity.")
    let candidates = releases.filter { $0.bytes == Int64(size) }
    guard !candidates.isEmpty else { throw unknown }

    let header = try SafeTensorFile(url: file, maximumHeaderBytes: 1024 * 1024)
    let digest = try NativeMovieFrozenMedia.digest(file)
    try header.checkUnchanged(at: url)
    guard let key = candidates.first(where: { $0.sha256 == digest }) else { throw unknown }
    let source = URL(string: "https://huggingface.co")!
      .appendingPathComponent(key.collection.repository)
      .appendingPathComponent("blob")
      .appendingPathComponent(key.collection.revision)
      .appendingPathComponent(key.path)
    return Self(donor: key.donor, target: key.target, variant: key.variant, publishedPath: key.path,
      sha256: digest, source: source, fileBytes: key.bytes)
  }
}
