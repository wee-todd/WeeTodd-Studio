import Foundation
import ImageLayout
import InferenceContracts

/// Folder preferences only. Recipes, adapters and model weights remain separate.
public struct MOSSModelLinks: Codable, Equatable, Sendable {
  public var format = "weetodd-moss-model-links-v1"
  public var libraryDirectory = ""
  public var sharedDirectory = ""
  public var transformerDirectories: [String: String] = [:]
  public var analyzerDirectory = ""
  public var projectedSharedDirectory: String?
  public var platoTextEncoder: MOSSPlatoEncoderLinks?
  public init() {}

  public mutating func remember(_ query: MOSSModelQuery) {
    if Self.absolute(query.libraryDirectory) { libraryDirectory = query.libraryDirectory }
    if let selected = query.platoTextEncoder {
      var links = platoTextEncoder ?? .init()
      if Self.absolute(selected.donorDirectory) { links.donorDirectory = selected.donorDirectory }
      if Self.absolute(selected.keyPath) { links.keyPath = selected.keyPath }
      if !links.donorDirectory.isEmpty || !links.keyPath.isEmpty { platoTextEncoder = links }
      if Self.absolute(query.sharedDirectory) { projectedSharedDirectory = query.sharedDirectory }
    } else if Self.absolute(query.sharedDirectory) { sharedDirectory = query.sharedDirectory }
    if ["sft", "base"].contains(query.variant), query.quantizationBits == nil || [4, 8].contains(query.quantizationBits!),
      Self.absolute(query.transformerDirectory) { transformerDirectories[query.profileKey] = query.transformerDirectory }
  }
  public func applying(to query: MOSSModelQuery) -> MOSSModelQuery {
    var value = query
    if value.libraryDirectory.isEmpty { value.libraryDirectory = libraryDirectory }
    if var selected = value.platoTextEncoder {
      if selected.donorDirectory.isEmpty { selected.donorDirectory = platoTextEncoder?.donorDirectory ?? "" }
      if selected.keyPath.isEmpty { selected.keyPath = platoTextEncoder?.keyPath ?? "" }
      value.platoTextEncoder = selected
      if value.sharedDirectory.isEmpty { value.sharedDirectory = projectedSharedDirectory ?? sharedDirectory }
    } else if value.sharedDirectory.isEmpty { value.sharedDirectory = sharedDirectory }
    if value.transformerDirectory.isEmpty { value.transformerDirectory = transformerDirectories[value.profileKey] ?? "" }
    return value
  }
  public static func read(from url: URL) throws -> Self {
    let file = try FileHandle(forReadingFrom: url); defer { try? file.close() }
    let data = try file.read(upToCount: 65537) ?? Data()
    guard data.count <= 65536 else { throw StudioError.invalid("MOSS model links exceed 64 KiB.") }
    let value = try JSONDecoder().decode(Self.self, from: data)
    let projected = [value.projectedSharedDirectory, value.platoTextEncoder?.donorDirectory, value.platoTextEncoder?.keyPath].compactMap { $0 }
    let paths = [value.libraryDirectory, value.sharedDirectory, value.analyzerDirectory] + Array(value.transformerDirectories.values) + projected
    let keys = Set(["sft", "base"].flatMap { variant in ["bf16", "q4", "q8"].map { variant + ":" + $0 } })
    guard value.format == "weetodd-moss-model-links-v1", paths.allSatisfy({ $0.isEmpty || absolute($0) }),
      Set(value.transformerDirectories.keys).isSubset(of: keys) else { throw StudioError.invalid("Invalid MOSS model folder preferences.") }
    return value
  }
  public func write(to url: URL) throws {
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(self).write(to: url, options: .atomic)
  }
  private static func absolute(_ value: String) -> Bool { value.hasPrefix("/") && !value.utf8.contains(0) }
}

/// Captures only selection fields, so background discovery cannot overwrite a later selection.
public struct MOSSModelQuery: Hashable, Sendable {
  public var libraryDirectory, sharedDirectory, transformerDirectory, variant: String
  public var quantizationBits: Int?
  public var platoTextEncoder: MOSSPlatoEncoderLinks?
  public init(_ settings: MOSSImageSettings) {
    libraryDirectory = settings.libraryDirectory; sharedDirectory = settings.sharedDirectory
    platoTextEncoder = settings.platoTextEncoder
    transformerDirectory = settings.transformerDirectory; variant = settings.variant; quantizationBits = settings.quantizationBits
  }
  public var profileKey: String { variant + ":" + (quantizationBits.map { "q\($0)" } ?? "bf16") }
  public func apply(to settings: inout MOSSImageSettings) {
    settings.libraryDirectory = libraryDirectory; settings.sharedDirectory = sharedDirectory
    settings.transformerDirectory = transformerDirectory
    settings.platoTextEncoder = platoTextEncoder
  }
}

public enum MOSSModelDiscovery {
  public static func mountedLibraries() -> [URL] {
    (FileManager.default.mountedVolumeURLs(includingResourceValuesForKeys: nil) ?? [])
      .map { $0.appendingPathComponent("ai-models", isDirectory: true) }.sorted { $0.path < $1.path }
  }
  /// Checks known component paths and verifies the small projection key only when selected.
  public static func discover(query: MOSSModelQuery, remembered: MOSSModelLinks, libraries: [URL]) -> MOSSModelLinks {
    var links = remembered; links.remember(query)
    var resolved = links.applying(to: query)
    var roots: [URL] = [], seen = Set<String>()
    for hint in [resolved.libraryDirectory, resolved.sharedDirectory, resolved.transformerDirectory] where hint.hasPrefix("/") {
      var directory = URL(fileURLWithPath: hint).standardizedFileURL
      for _ in 0..<8 {
        if seen.insert(directory.path).inserted { roots.append(directory) }
        let parent = directory.deletingLastPathComponent(); if parent == directory { break }; directory = parent
      }
    }
    for root in libraries where root.isFileURL {
      if seen.insert(root.standardizedFileURL.path).inserted { roots.append(root.standardizedFileURL) }
    }
    let manager = FileManager.default
    func exists(_ directory: URL, _ name: String) -> Bool { manager.fileExists(atPath: directory.appendingPathComponent(name).path) }
    for root in roots {
      if var projected = resolved.platoTextEncoder {
        if projected.donorDirectory.isEmpty {
          let folder = root.appendingPathComponent(H3PlatoKeySelection.Donor.qwen2B.librarySubpath)
          if (try? MOSSPlatoEncoderLinks.verifyDonor(folder)) != nil { projected.donorDirectory = folder.path }
        }
        if projected.keyPath.isEmpty {
          let file = root.appendingPathComponent("WeeTodd/PlatoKeys/MOSS").appendingPathComponent(MOSSPlatoKeySelection.keyFilename)
          if (try? MOSSPlatoEncoderLinks.verifyKey(file)) != nil { projected.keyPath = file.path }
        }
        resolved.platoTextEncoder = projected
      }
      for family in [root, root.appendingPathComponent("WeeTodd/MOSS-Image"), root.appendingPathComponent("MOSS-Image")] {
        for shared in [family.appendingPathComponent("Shared"), family.appendingPathComponent("moss-image-shared"), family] where resolved.sharedDirectory.isEmpty {
          let required = resolved.platoTextEncoder == nil ? ["text_encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "vae/config.json"] : ["vae/config.json"]
          if required.allSatisfy({ exists(shared, $0) }) {
            resolved.sharedDirectory = shared.path
            if resolved.libraryDirectory.isEmpty { resolved.libraryDirectory = family.path }
          }
        }
        // Affine conversions must be explicitly selected or remembered for their precision.
        let officialKey = resolved.variant + ":bf16"
        if ["sft", "base"].contains(resolved.variant), links.transformerDirectories[officialKey] == nil {
          for transformer in [family.appendingPathComponent(resolved.variant == "sft" ? "SFT/transformer" : "Base/transformer"),
            family.appendingPathComponent("moss-image-" + resolved.variant + "/transformer")] {
            if exists(transformer, "config.json"), !exists(transformer, "moss_quantization.json"),
              let files = try? manager.contentsOfDirectory(at: transformer.resolvingSymlinksInPath(), includingPropertiesForKeys: nil),
              files.contains(where: { $0.pathExtension == "safetensors" }) {
              links.transformerDirectories[officialKey] = transformer.path
              if resolved.quantizationBits == nil && resolved.transformerDirectory.isEmpty { resolved.transformerDirectory = transformer.path }
              if resolved.libraryDirectory.isEmpty { resolved.libraryDirectory = family.path }; break
            }
          }
        }
      }
    }
    links.remember(resolved)
    if links.analyzerDirectory.isEmpty {
      var fallback: String?
      for root in roots {
        if let model = MOSSLayoutAnalysisPreparation.discoverModel(libraryHint: root.path) {
          if MOSSLayoutAnalysisPreparation.visionModel(URL(fileURLWithPath: model)) == .gemma4_12b {
            links.analyzerDirectory = model; break
          }
          if fallback == nil { fallback = model }
        }
      }
      if links.analyzerDirectory.isEmpty { links.analyzerDirectory = fallback ?? "" }
    }
    return links
  }
}
