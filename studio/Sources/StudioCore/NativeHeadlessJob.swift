import AVFoundation
import CryptoKit
import Darwin
import Foundation
import InferenceContracts
import CoreFoundation

/// Immutable native movie jobs freeze the same headless recipes consumed by Studio and ComfyUI.
/// This host owns sequential execution and finishing; the existing Swift worker owns inference.
public struct NativeHeadlessJob: Codable {
  public static let format = "weetodd-studio-native-job-v1"
  public static let processingFormat = "weetodd-studio-native-job-v2"
  public static let sequenceFormat = "weetodd-studio-native-job-v3"
  public static let supportedFormats = [format, processingFormat, sequenceFormat]
  public var hasProcessing: Bool { project.clips.contains { $0.videoProcessing != nil } }
  /// Restoration and delivery changes never authorize a second generation.
  public func generationIdentity() throws -> String { try generationIdentity(keepingUnusedWorkers: false) }
  func legacyGenerationIdentity() throws -> String { try generationIdentity(keepingUnusedWorkers: true) }
  private func generationIdentity(keepingUnusedWorkers: Bool) throws -> String {
    var frozen = self; frozen.processingRuntime = nil; frozen.nativeProcessingRuntime = nil; frozen.h3ProcessingRuntime = nil
    if !keepingUnusedWorkers {
      let generationEngines = Set(recipes.values.map(\.engine))
      frozen.workers = frozen.workers.filter { generationEngines.contains($0.key) }
    }
    frozen.project.settings.format = .mp4; frozen.project.settings.quality = 20
    for i in frozen.project.clips.indices {
      frozen.project.clips[i].videoProcessing = nil
      if frozen.project.clips[i].settingsOverride != nil {
        frozen.project.clips[i].settingsOverride!.format = .mp4
        frozen.project.clips[i].settingsOverride!.quality = 20
      }
    }
    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
    return Self.hash(try encoder.encode(frozen))
  }
  public struct Recipe: Codable {
    public var engine: String
    public var bytes: Data
    public var signature: String
    public var report: Data
    public init(engine: String, bytes: Data, signature: String, report: Data = Data()) {
      self.engine = engine; self.bytes = bytes; self.signature = signature; self.report = report
    }
  }
  public struct Source: Codable, Equatable {
    var path: String
    var size: UInt64
    var modified: Date
    var sha256: String?
    static func capture(_ path: String) throws -> Source {
      let attributes = try FileManager.default.attributesOfItem(atPath: path)
      guard attributes[.type] as? FileAttributeType == .typeRegular,
        let size = attributes[.size] as? NSNumber, size.uint64Value > 0,
        let modified = attributes[.modificationDate] as? Date else {
        throw StudioError.invalid("Relink the native job input: \(path)")
      }
      return Source(path: path, size: size.uint64Value, modified: modified)
    }
  }
  public var project: StudioProject
  public var recipes: [String: Recipe]
  public var workers: [String: String]
  public var ffmpeg: String
  public var sources: [Source]
  public var processingRuntime: FlashVSRRuntime?
  public var nativeProcessingRuntime: NativePixelCQRuntime?
  public var h3ProcessingRuntime:H3RegenerateRuntime?
  private struct Envelope: Codable { var format: String; var payload: Data; var payloadSHA256: String }
  public static func hash(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }
  public static func fileHash(_ url: URL) throws -> String {
    try fileHash(url, checkCancellation: { try Task.checkCancellation() })
  }
  static func fileHash(_ url: URL, checkCancellation: () throws -> Void) throws -> String {
    let handle = try FileHandle(forReadingFrom: url); defer { try? handle.close() }
    var digest = SHA256()
    while try autoreleasepool(invoking:{ () throws -> Bool in
      try checkCancellation()
      guard let chunk=try handle.read(upToCount:1024*1024),!chunk.isEmpty else{return false}
      digest.update(data:chunk);return true
    }) {}
    return digest.finalize().map { String(format: "%02x", $0) }.joined()
  }
  public init(project: StudioProject, recipes: [String: Recipe], workers: [String: String], ffmpeg: String,
    processingRuntime: FlashVSRRuntime? = nil, nativeProcessingRuntime: NativePixelCQRuntime? = nil, h3ProcessingRuntime:H3RegenerateRuntime? = nil) throws {
    self.project = project; self.recipes = recipes; self.workers = workers; self.ffmpeg = ffmpeg
    sources = []
    self.processingRuntime = processingRuntime; self.nativeProcessingRuntime = nativeProcessingRuntime; self.h3ProcessingRuntime=h3ProcessingRuntime
    try validate()
    let owners = try sceneOwners()
    var paths = Set(project.clips.filter { recipes[$0.id.uuidString] == nil && owners[$0.id.uuidString] == nil }.map(\.sourcePath))
    // Preparation may freeze movie tails and RGB guides. Protect these and the original
    // editorial sources; component/checkpoint admission remains owned by each worker.
    for clip in project.clips {
      if !clip.extensionSource.isEmpty { paths.insert(clip.extensionSource) }
    }
    func inputs(_ value: Any, parent: String = "") {
      if let object = value as? [String: Any] {
        for (key, item) in object {
          if ["path", "sourcePath", "manifest"].contains(key), let path = item as? String,
            path.hasPrefix("/") { paths.insert(path) }
          if !["components", "loras"].contains(key) { inputs(item, parent: key) }
        }
      } else if let items = value as? [Any] { items.forEach { inputs($0, parent: parent) } }
    }
    var ripplePaths = Set<String>(), h3Paths = Set<String>()
    var h3Digests:[String:String]=[:]
    func h3Input(_ path:String,_ expected:String?=nil) throws {
      let canonical=try Self.canonicalSource(path)
      if let expected {
        guard expected.utf8.count==64,expected.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
          (h3Digests[canonical] == nil || h3Digests[canonical] == expected) else {
          throw StudioError.invalid("An H3 frozen input digest changed during export: \(path)")
        }
        h3Digests[canonical]=expected
      }
      paths.insert(canonical);h3Paths.insert(canonical)
    }
    func h3Artifact(_ fields:[String:Any],key:String,payload:String) throws {
      guard let path=fields[key] else { return }
      guard let path=path as? String,let digest=fields["source_manifest_sha256"] as? String else {
        throw StudioError.invalid("An H3 artifact needs its frozen manifest path and digest.")
      }
      try h3Input(path,digest)
      let canonical=try Self.canonicalSource(path)
      let size=try FileManager.default.attributesOfItem(atPath:canonical)[.size] as? NSNumber
      guard let size,size.uint64Value>0,size.uint64Value<=1024*1024 else {
        throw StudioError.invalid("An H3 frozen manifest exceeds its bounded metadata admission.")
      }
      guard try Self.fileHash(URL(fileURLWithPath:canonical))==digest else {
        throw StudioError.invalid("An H3 frozen manifest digest changed during export: \(path)")
      }
      guard let manifest=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:canonical))) as? [String:Any],
        let payloadSHA=manifest["payloadSHA256"] as? String else {
        throw StudioError.invalid("An H3 frozen manifest has no bounded payload identity.")
      }
      // Preserve the worker's sibling lookup; canonicalize each existing file separately.
      try h3Input(URL(fileURLWithPath:path).deletingLastPathComponent().appendingPathComponent(payload).path,payloadSHA)
    }
    for recipe in recipes.values {
      let raw = try JSONSerialization.jsonObject(with: recipe.bytes) as! [String: Any]
      inputs(raw)
      if recipe.engine == "h3" {
        if let links = try H3PlatoEncoderLinks.fromRecipe(raw["plato_text_encoder"]) {
          let selection = try links.resolved()
          try H3PlatoEncoderLinks.validateDonor(selection.donorDirectory, expected: selection.variant.donor)
          try h3Input(links.keyPath, links.keySHA256)
          if let target = links.targetTokenizerPath {
            try h3Input(target, H3PlatoKeySelection.targetTokenizerSHA256)
          }
          try h3Input(links.sinkPath, H3PlatoKeySelection.sinkSHA256)
          let donor = selection.variant.donor
          for (name, digest) in [("config.json", donor.configSHA256), ("model.safetensors", donor.weightsSHA256),
            ("tokenizer.json", H3PlatoKeySelection.donorTokenizerSHA256)] {
            try h3Input(selection.donorDirectory.appendingPathComponent(name).path, digest)
          }
        }
        let conditioning=raw["conditioning"] as? [String:Any]
        for input in conditioning?["inputs"] as? [[String:Any]] ?? [] {
          if let path=input["soundtrack_path"] {
            guard let path=path as? String,let digest=input["soundtrack_sha256"] as? String else {
              throw StudioError.invalid("An H3 movie sidecar needs its own frozen path and digest.")
            }
            try h3Input(path,digest)
          }
        }
        if let motion=raw["motion_fidelity"] as? [String:Any],let path=motion["source_video"] {
          guard let path=path as? String,let digest=motion["source_sha256"] as? String else {
            throw StudioError.invalid("H3 Motion Fidelity needs its frozen source movie digest.")
          }
          try h3Input(path,digest)
        }
        if let fields=raw["refinement"] as? [String:Any] {
          try h3Artifact(fields,key:"source_manifest",payload:"joint-latents.f32")
        }
        if let fields=raw["continuation"] as? [String:Any] {
          try h3Artifact(fields,key:"source_context",payload:"latents.f32")
        }
      }
      if try NativeHeadlessRipple.draft(recipe) != nil {
        for key in ["source_path", "guide_path", "first_reference_path"] { ripplePaths.insert(raw[key] as! String) }
        for reference in try NativeHeadlessRipple.references(raw) { ripplePaths.insert(reference["path"] as! String) }
        guard raw["source_sha256"] as? String == (try Self.fileHash(URL(fileURLWithPath: raw["source_path"] as! String))) else {
          throw StudioError.invalid("The Ripple source changed during job export.")
        }
      }
    }
    paths.formUnion(ripplePaths)
    let canonicalPaths=Set(try paths.map(Self.canonicalSource))
    let hashedPaths=h3Paths.union(try ripplePaths.map(Self.canonicalSource))
    sources = try canonicalPaths.sorted().map { path in
      var source = try Source.capture(path)
      if hashedPaths.contains(path) {
        source.sha256 = try Self.fileHash(URL(fileURLWithPath:path))
        if let expected=h3Digests[path],source.sha256 != expected {
          throw StudioError.invalid("An H3 frozen input digest changed during export: \(path)")
        }
      }
      return source
    }
  }
  // All source paths already exist. OS canonical identity avoids duplicate aliases
  // and /var vs /private/var re-aliasing by Foundation URL normalization.
  private static func canonicalSource(_ path:String) throws -> String {
    guard path.hasPrefix("/"),path.utf8.count<=4096,!path.utf8.contains(0),
      let resolved=Darwin.realpath(path,nil) else {
      throw StudioError.invalid("Relink the native job input: \(path)")
    }
    defer { free(resolved) }
    return String(cString:resolved)
  }
  public static func validateFinishing(_ project: StudioProject) throws {
    guard project.audioPresentation == nil else {
      throw StudioError.invalid("Native headless jobs cannot export audio visuals or captions. Render the takes in Studio, then use Export movie.")
    }
    try project.settings.validate()
    guard project.settings.format == .proRes || (0...51).contains(project.settings.quality) else {
      throw StudioError.invalid("Native H.264 finishing quality must be from 0 to 51.")
    }
    guard !project.clips.isEmpty, project.titles.isEmpty, project.audio.isEmpty,
      project.audioMixPolicy == nil || ["legacy-v1", "studio-v1"].contains(project.audioMixPolicy!),
      project.settings.format != .pngSequence,
      project.settings.upscaling == .off, project.settings.interpolation == .off,
      ["fit", "fill"].contains(project.settings.fit) else {
      throw StudioError.invalid("Native headless jobs support cut movies with embedded source audio. Titles, added audio, PNG sequences and enhancement finishing require the Python job exporter.")
    }
    for clip in project.clips {
      let settings = clip.settings(in: project)
      try settings.validate()
      guard settings == project.settings else {
        throw StudioError.invalid("Native cut assembly requires the movie's finishing settings on every clip. Per-clip finishing overrides require the Python job exporter.")
      }
      guard clip.duration.isFinite, clip.duration > 0, clip.sourceIn.isFinite, clip.sourceIn >= 0,
        clip.volume.isFinite, (0...2).contains(clip.volume), (clip.sourcePan ?? 0) == 0,
        clip.transition == "cut", clip.motionFidelity?.enabled != true,
        settings.upscaling == .off, settings.interpolation == .off else {
        throw StudioError.invalid("Native headless jobs cannot silently omit pan, transitions, enhancements, motion fidelity or unsupported finishing.")
      }
    }
  }
  public func validate() throws {
    try Self.validateFinishing(project)
    for clip in project.clips { try clip.videoProcessing?.validate() }
    if project.clips.contains(where: { $0.videoProcessing?.hasFlashVSR == true }), processingRuntime == nil {
      throw StudioError.invalid("Connect the optional FlashVSR+ runtime before exporting a processing recipe.")
    }
    if project.clips.contains(where:{$0.videoProcessing?.hasH3Regenerate==true}),h3ProcessingRuntime==nil {
      throw StudioError.invalid("Connect the native H3 restoration runtime before exporting this sequence.")
    }
    if project.clips.contains(where: { $0.videoProcessing?.hasNative == true }), nativeProcessingRuntime == nil {
      throw StudioError.invalid("Link the native LTX upscaler components before exporting a Pixel Spatial + CQ recipe.")
    }
    let owners = try sceneOwners()
    for clip in project.clips {
      let members = try project.continuousSceneMembers(for: clip)
      guard members.allSatisfy({ $0.videoProcessing == clip.videoProcessing }) else {
        throw StudioError.invalid("A continuous scene requires one shared video-processing recipe.")
      }
    }
    let ids = Set(project.clips.map { $0.id.uuidString })
    guard Set(recipes.keys).isSubset(of: ids), ids.count == project.clips.count else {
      throw StudioError.invalid("Native job recipes must target unique existing clips.")
    }
    for clip in project.clips {
      if let recipe = recipes[clip.id.uuidString] {
        let ripple = try NativeHeadlessRipple.validate(recipe, clip: clip, ffmpeg: ffmpeg)
        guard ripple != nil || clip.rippleDraft?.sourceMatches(clip) != true else {
          throw StudioError.invalid("A pending Ripple draft requires its dedicated frozen edit request.")
        }
        guard ["h3", "ltx25"].contains(recipe.engine), ripple != nil || recipe.engine == clip.engine.rawValue,
          recipe.bytes.count <= 1024 * 1024, !recipe.bytes.isEmpty,
          let document = try JSONSerialization.jsonObject(with: recipe.bytes) as? [String: Any],
          ripple != nil || document["format"] as? String == "weetodd-headless-v2",
          document["engine"] as? String == recipe.engine,
          let worker = workers[recipe.engine], FileManager.default.isExecutableFile(atPath: worker) else {
          throw StudioError.invalid("A native clip requires its frozen headless recipe and executable Swift worker.")
        }
        if ripple == nil {
          let frozen = try H3PlatoEncoderLinks.fromRecipe(document["plato_text_encoder"])
          if let frozen {
            guard recipe.engine == "h3", H3PlatoEncoderLinks.supports(document), frozen.matchesProjectedComponents(document) else {
              throw StudioError.invalid("A frozen projected H3 recipe requires ordinary text-only generation and the selected donor tokenizer.")
            }
            try H3PlatoEncoderLinks.validateTask(clip: clip, in: project)
          }
          if let selected = clip.generationSelection?.h3PlatoEncoder, try selected.resolved().recipe != frozen?.resolved().recipe {
            throw StudioError.invalid("The frozen H3 recipe differs from the clip’s selected projected encoder. Re-export the current edit.")
          }
        }
        if ripple == nil, let source = clip.continuity?.sourceClipID ?? clip.extensionClipID,
          recipes[source.uuidString] != nil {
          throw StudioError.invalid("Render and accept the continuity source before exporting its dependent clip.")
        }
      } else if clip.sourcePath.isEmpty && owners[clip.id.uuidString] == nil {
        throw StudioError.invalid("Every reused clip needs an accepted source take.")
      }
    }
    guard FileManager.default.isExecutableFile(atPath: ffmpeg) else {
      throw StudioError.invalid("Native headless movie finishing requires an executable FFmpeg path.")
    }
  }
  struct Scene: Codable, Equatable {
    var version: Int
    var members: [ContinuousSceneMember]
    var frameRate: Double
    var publicationMode: String
    enum CodingKeys: String, CodingKey {
      case version, members
      case frameRate = "frame_rate"
      case publicationMode = "publication_mode"
    }
  }
  func scene(_ recipe: Recipe) throws -> Scene? {
    guard !recipe.report.isEmpty,
      let report = try JSONSerialization.jsonObject(with: recipe.report) as? [String: Any],
      let raw = report["scene"] else { return nil }
    let scene = try JSONDecoder().decode(Scene.self, from: JSONSerialization.data(withJSONObject: raw))
    guard (1...2).contains(scene.version),scene.frameRate.isFinite,scene.frameRate > 0,
      let document=try JSONSerialization.jsonObject(with:recipe.bytes) as? [String:Any],
      let frozenScene=document["scene"] as? [String:Any],let frozenVersion=frozenScene["version"] as? NSNumber,
      CFGetTypeID(frozenVersion) != CFBooleanGetTypeID(),frozenVersion.doubleValue==Double(scene.version),
      ["single_decode_native_latent_chain", "windowed_decode_native_latent_chain"].contains(scene.publicationMode) else {
      throw StudioError.invalid("Native job has an invalid prepared scene report.")
    }
    return scene
  }
  func sceneOwners() throws -> [String: String] {
    var owners: [String: String] = [:]
    for (id, recipe) in recipes {
      let raw = try JSONSerialization.jsonObject(with: recipe.bytes) as? [String: Any]
      let report = try scene(recipe)
      guard (raw?["scene"] == nil) == (report == nil) else {
        throw StudioError.invalid("A frozen scene recipe needs its exact prepared member report.")
      }
      guard let report else { continue }
      guard let leader = project.clips.first(where: { $0.id.uuidString == id }),
        try project.continuousSceneMembers(for: leader).map(\.id) == report.members.map(\.clipID),
        report.members.first?.clipID == leader.id else {
        throw StudioError.invalid("A native scene recipe must own its complete contiguous scene.")
      }
      for member in report.members {
        let key = member.clipID.uuidString
        guard owners[key] == nil, key == id || recipes[key] == nil else {
          throw StudioError.invalid("A scene member cannot render independently in the same job.")
        }
        owners[key] = id
      }
    }
    return owners
  }
  public func verifySources() throws {
    for source in sources {
      var current = try Source.capture(source.path)
      if source.sha256 != nil { current.sha256 = try Self.fileHash(URL(fileURLWithPath: source.path)) }
      guard current == source else {
        throw StudioError.invalid("A frozen native job source changed. Re-export the current edit: \(source.path)")
      }
    }
  }
  public func write(to url: URL) throws {
    guard !FileManager.default.fileExists(atPath: url.path) else {
      throw StudioError.invalid("Choose a new job filename. Existing jobs are not overwritten.")
    }
    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
    let payload = try encoder.encode(self)
    let version = h3ProcessingRuntime != nil || project.clips.contains(where:{$0.videoProcessing?.isSequence==true}) ? Self.sequenceFormat : hasProcessing || processingRuntime != nil || nativeProcessingRuntime != nil ? Self.processingFormat : Self.format
    let envelope = Envelope(format: version, payload: payload, payloadSHA256: Self.hash(payload))
    try encoder.encode(envelope).write(to: url, options: .withoutOverwriting)
  }
  public static func read(from url: URL, workerOverrides: [String: String] = [:]) throws -> NativeHeadlessJob {
    let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
    guard attributes[.type] as? FileAttributeType == .typeRegular,
      ((attributes[.size] as? NSNumber)?.intValue ?? Int.max) <= 64 * 1024 * 1024 else {
      throw StudioError.invalid("Native job must be a regular JSON file under 64 MiB.")
    }
    let decoder = JSONDecoder(), envelope = try decoder.decode(Envelope.self, from: Data(contentsOf: url))
    guard Self.supportedFormats.contains(envelope.format), Self.hash(envelope.payload) == envelope.payloadSHA256 else {
      throw StudioError.invalid("Native job manifest changed. Re-export the current edit.")
    }
    var job = try decoder.decode(Self.self, from: envelope.payload)
    guard (envelope.format == Self.sequenceFormat) || (envelope.format == Self.processingFormat && job.h3ProcessingRuntime==nil && !job.project.clips.contains(where:{$0.videoProcessing?.isSequence==true})) || (!job.hasProcessing && job.processingRuntime == nil && job.nativeProcessingRuntime == nil && job.h3ProcessingRuntime==nil) else {
      throw StudioError.invalid("Processing recipes require a version 2 native job.")
    }
    let selectedEngines = Set(job.recipes.values.map(\.engine))
    guard Set(workerOverrides.keys).isSubset(of: selectedEngines) else {
      throw StudioError.invalid("A worker override must select an engine rendered by this native job.")
    }
    job.workers.merge(workerOverrides) { _, new in new }
    try job.validate(); try job.verifySources(); return job
  }
}

/// Signals cancel the same process that owns the weighted stage, including before its first event.
public final class NativeHeadlessCancellation: @unchecked Sendable {
  private let lock = NSLock()
  private var cancelled = false
  private var process: Process?
  private var cancellationAction: (() -> Void)?
  public init() {}
  public func cancel() {
    lock.lock(); cancelled = true; let child = process; let action = cancellationAction; lock.unlock()
    if child?.isRunning == true { child?.interrupt() }; action?()
  }
  func onCancellation(_ action: (() -> Void)?) throws {
    lock.lock(); cancellationAction = action; let stopped = cancelled; lock.unlock()
    if stopped { action?(); throw CancellationError() }
  }
  func attach(_ child: Process?) throws {
    lock.lock(); process = child; let stopped = cancelled; lock.unlock()
    if stopped { if child?.isRunning == true { child?.interrupt() }; throw CancellationError() }
  }
  func check() throws { lock.lock(); let stopped = cancelled; lock.unlock(); if stopped { throw CancellationError() } }
}

public enum NativeHeadlessExecutor {
  public typealias Worker = (String, URL, URL, String) throws -> [String: Any]
  public typealias NativeProcessingPreflight = (VideoProcessingRecipe, NativePixelCQRuntime) async throws -> NativeVideoProcessingPlan
  public typealias SequenceProcessingPreflight = (VideoProcessingRecipe,FlashVSRRuntime?,NativePixelCQRuntime?,H3RegenerateRuntime?) async throws -> NativeVideoProcessingPlan
  public typealias ProcessingPreflight = (VideoProcessingRecipe, FlashVSRRuntime) async throws -> NativeVideoProcessingPlan
  private struct State: Codable {
    var jobSHA256: String
    var workerSHA256: [String: String]
    var completed: [String: String] = [:]
    var mediaSHA256: [String: String] = [:]
    var project: StudioProject
    var movieSHA256: String?
    var rippleArtifactSHA256: [String: String]?
    var generationSHA256: String?
    var movieInputFingerprint: String?
    var moviePath: String?
    var finishedMovies: [String: String]?
  }
  /// CLI event protocol matches the ordinary Studio/Comfy worker handoff.
  public static func worker(_ executable: String, recipe: URL, output: URL, mode: String,
    cancellation: NativeHeadlessCancellation, emit: (Data) -> Void, ffmpeg: String? = nil) throws -> [String: Any] {
    try cancellation.check()
    guard !FileManager.default.fileExists(atPath: output.path) else { throw StudioError.invalid("Native worker output already exists.") }
    let bytes = try Data(contentsOf: recipe), engine = (try JSONSerialization.jsonObject(with: bytes) as? [String: Any])?["engine"] as? String
    let id = UUID().uuidString
    var envelope: [String: Any] = ["version": 1, "jobID": id, "engine": engine ?? "",
      "recipePath": recipe.path, "recipeSHA256": NativeHeadlessJob.hash(bytes), "outputDirectory": output.path]
    if let ffmpeg {
      guard ffmpeg.hasPrefix("/"), ffmpeg.utf8.count <= 4096, !ffmpeg.utf8.contains(0),
        FileManager.default.isExecutableFile(atPath: ffmpeg) else {
        throw StudioError.invalid("Native worker FFmpeg must be an executable absolute local path.")
      }
      envelope["ffmpegPath"] = ffmpeg
    }
    let request = output.deletingLastPathComponent().appendingPathComponent(".\(id).request.json")
    try JSONSerialization.data(withJSONObject: envelope).write(to: request)
    defer { try? FileManager.default.removeItem(at: request) }
    let process = Process(), pipe = Pipe()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = [mode, "--request", request.path, "--output", output.path]
    process.standardOutput = pipe
    let log = output.deletingLastPathComponent().appendingPathComponent("\(id).stderr.log")
    FileManager.default.createFile(atPath: log.path, contents: nil)
    let handle = try FileHandle(forWritingTo: log); defer { try? handle.close() }
    process.standardError = handle
    let eventsURL = output.deletingLastPathComponent().appendingPathComponent("\(id).events.jsonl")
    FileManager.default.createFile(atPath: eventsURL.path, contents: nil)
    let events = try FileHandle(forWritingTo: eventsURL); defer { try? events.close() }
    try process.run()
    defer { if process.isRunning { process.interrupt() }; process.waitUntilExit(); try? cancellation.attach(nil) }
    try cancellation.attach(process)
    var pending = Data(), terminal: [String: Any]?
    func line(_ data: Data) throws {
      guard data.count <= 65536, let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        throw StudioError.invalid("Invalid native worker event.")
      }
      try events.write(contentsOf: data + Data([10]))
      emit(data + Data([10]))
      if value["status"] != nil {
        guard terminal == nil else { throw StudioError.invalid("Duplicate native worker completion.") }
        terminal = value
      }
    }
    while true {
      try cancellation.check()
      let chunk = pipe.fileHandleForReading.availableData
      if chunk.isEmpty { break }
      pending.append(chunk)
      while let newline = pending.firstIndex(of: 10) {
        try line(Data(pending[..<newline])); pending.removeSubrange(...newline)
      }
      guard pending.count <= 65536 else { throw StudioError.invalid("Oversized native worker event.") }
    }
    if !pending.isEmpty { try line(pending) }
    process.waitUntilExit(); try cancellation.check()
    guard process.terminationStatus == 0, terminal?["status"] as? String == "success",
      let result = terminal?["result"] as? [String: Any],
      (result["jobID"] as? String).flatMap(UUID.init(uuidString:)) == UUID(uuidString: id),
      result["nativeRuntime"] as? String == "swift-mlx" else {
      throw StudioError.invalid("Native worker failed or returned a different completion identity: \(terminal?["error"] as? String ?? "no valid receipt")")
    }
    if mode == "render" {
      guard let path = result["video"] as? String ?? result["video_path"] as? String ?? result["path"] as? String else { throw StudioError.invalid("Native worker returned no movie.") }
      let url = URL(fileURLWithPath: path).resolvingSymlinksInPath().standardizedFileURL
      let root = output.resolvingSymlinksInPath().standardizedFileURL.path + "/"
      guard url.path.hasPrefix(root), FileManager.default.isReadableFile(atPath: url.path) else {
        throw StudioError.invalid("Native worker movie escaped its output directory.")
      }
    }
    return result
  }
  public static func run(job: NativeHeadlessJob, output: URL, resume: Bool = false,
    preflightOnly: Bool = false, cancellation: NativeHeadlessCancellation = NativeHeadlessCancellation(),
    emit: @escaping (Data) -> Void = { FileHandle.standardOutput.write($0) },
    worker customWorker: Worker? = nil, processingPreflight: ProcessingPreflight? = nil,
    processingBackend: (any FlashVSRBackend)? = nil,
    nativeProcessingPreflight: NativeProcessingPreflight? = nil, nativeProcessingWorker: NativePixelCQService.Worker? = nil,
    sequenceProcessingPreflight:SequenceProcessingPreflight? = nil, sequenceProcessingWorker:VideoProcessingSequenceExecutor.Worker? = nil) async throws -> [String: Any] {
    try job.validate(); try job.verifySources(); try cancellation.check()
    try await preflightFinishing(project: job.project, ffmpeg: job.ffmpeg, cancellation: cancellation)
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    let lockURL = output.appendingPathComponent(".job.lock")
    let fd = Darwin.open(lockURL.path, O_CREAT | O_RDWR, 0o600)
    guard fd >= 0, flock(fd, LOCK_EX | LOCK_NB) == 0 else {
      if fd >= 0 { Darwin.close(fd) }; throw StudioError.invalid("Another process owns this native job output.")
    }
    defer { flock(fd, LOCK_UN); Darwin.close(fd) }
    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
    let identity = NativeHeadlessJob.hash(try encoder.encode(job))
    var hashes: [String: String] = [:]
    for engine in Set(job.recipes.values.map(\.engine)) { hashes[engine] = try NativeHeadlessJob.fileHash(URL(fileURLWithPath: job.workers[engine]!)) }
    let generationIdentity = try job.generationIdentity(), legacyGenerationIdentity = try job.legacyGenerationIdentity()
    var state = State(jobSHA256: identity, workerSHA256: hashes, project: job.project,
      generationSHA256: job.hasProcessing ? generationIdentity : nil)
    let stateURL = output.appendingPathComponent("job-state.json")
    if FileManager.default.fileExists(atPath: stateURL.path) {
      guard resume else { throw StudioError.invalid("This output already contains a job. Use --resume or a new directory.") }
      state = try JSONDecoder().decode(State.self, from: Data(contentsOf: stateURL))
      guard (state.generationSHA256.map { $0 == generationIdentity || $0 == legacyGenerationIdentity } ?? (state.jobSHA256 == identity)), state.workerSHA256 == hashes else {
        throw StudioError.invalid("The native job or Swift worker changed. Use the original runtime or re-export.")
      }
      if state.generationSHA256 != nil { state.generationSHA256 = generationIdentity }
      for (id, path) in state.completed {
        guard state.mediaSHA256[id] == (try? NativeHeadlessJob.fileHash(URL(fileURLWithPath: path))) else {
          throw StudioError.invalid("A completed native take changed. Preserve it and use a new output directory.")
        }
        guard let clip = state.project.clips.first(where: { $0.id.uuidString == id }),
          let version = clip.versions.last(where: { $0.path == path }) else {
          throw StudioError.invalid("A completed native take lost its accepted version identity.")
        }
        try version.jointLatentArtifact?.verify()
      }
    }
    for (id, path) in state.completed {
      if let recipe = job.recipes[id], try NativeHeadlessRipple.draft(recipe) != nil {
        guard let clip = state.project.clips.first(where: { $0.id.uuidString == id }) else {
          throw StudioError.invalid("Ripple resume lost its destination clip.")
        }
        try NativeHeadlessRipple.verifyResume(recipe: recipe, clip: clip, completedPath: path,
          artifacts: state.rippleArtifactSHA256 ?? [:])
      }
    }
    for (path, expected) in state.rippleArtifactSHA256 ?? [:] {
      guard expected == (try? NativeHeadlessJob.fileHash(URL(fileURLWithPath: path))) else {
        throw StudioError.invalid("An accepted Ripple receipt or replay artifact changed. Use a new exported job.")
      }
    }
    if state.generationSHA256 != nil {
      state.project.settings = job.project.settings
      for i in state.project.clips.indices {
        state.project.clips[i].videoProcessing = job.project.clips[i].videoProcessing
        state.project.clips[i].settingsOverride = job.project.clips[i].settingsOverride
      }
    }
    // Admit every downstream model before either generation worker can acquire the GPU.
    var processingPlans: [UUID: NativeVideoProcessingPlan] = [:]
    for clip in job.project.clips {
      guard let recipe = clip.videoProcessing else { continue }
      try cancellation.check()
      if recipe.isSequence {
        let admitted:NativeVideoProcessingPlan
        if let sequenceProcessingPreflight {admitted=try await sequenceProcessingPreflight(recipe,job.processingRuntime,job.nativeProcessingRuntime,job.h3ProcessingRuntime)}
        else {admitted=try await NativeVideoProcessingPlan.preflight(recipe:recipe,runtime:job.processingRuntime,nativeRuntime:job.nativeProcessingRuntime,h3Runtime:job.h3ProcessingRuntime,cancellation:cancellation)}
        guard admitted.recipe==recipe,(!recipe.hasFlashVSR || admitted.runtime==job.processingRuntime),
          (!recipe.hasH3Regenerate || admitted.h3Runtime==job.h3ProcessingRuntime),
          Set(admitted.resources.keys)==Set(recipe.steps.filter(\.isFlashVSR).map(\.id)),
          Set(admitted.h3Resources?.keys.map{$0} ?? [])==Set(recipe.steps.filter(\.isH3Regenerate).map(\.id)),
          Set(admitted.pixelResources?.keys.map{$0} ?? [])==Set(recipe.steps.filter(\.isNative).map(\.id)) else {
          throw StudioError.invalid("Sequence admission differs from its frozen per-stage resources.")
        }
        processingPlans[clip.id]=admitted;continue
      }
      var nativeResources: NativePixelCQResources?
      if let prefix = recipe.nativePrefix {
        guard let runtime = job.nativeProcessingRuntime else { throw StudioError.invalid("Native processing runtime is missing.") }
        let admitted: NativeVideoProcessingPlan
        if let nativeProcessingPreflight { admitted = try await nativeProcessingPreflight(prefix, runtime) }
        else { admitted = try await NativeVideoProcessingPlan.preflight(recipe: prefix, nativeRuntime: runtime, cancellation: cancellation) }
        guard admitted.recipe == prefix, admitted.native?.runtime == runtime else {
          throw StudioError.invalid("The native processing admission does not match the frozen recipe/runtime.")
        }
        nativeResources = admitted.native
      }
      try cancellation.check(); try Task.checkCancellation()
      let plan: NativeVideoProcessingPlan
      if let suffix = recipe.flashSuffix {
        guard let runtime = job.processingRuntime else { throw StudioError.invalid("FlashVSR runtime is missing.") }
        let admitted: NativeVideoProcessingPlan
        if let processingPreflight { admitted = try await processingPreflight(suffix, runtime) }
        else { admitted = try await NativeVideoProcessingPlan.preflight(recipe: suffix, runtime: runtime) }
        guard admitted.recipe == suffix, admitted.runtime == runtime,
          Set(admitted.resources.keys) == Set(suffix.steps.map(\.id)) else {
          throw StudioError.invalid("The processing admission does not match the frozen recipe/runtime.")
        }
        plan = .init(recipe: recipe, runtime: runtime, resources: admitted.resources, native: nativeResources)
      } else {
        guard let nativeResources else { throw StudioError.invalid("Native processing resources are missing.") }
        plan = .init(recipe: recipe, native: nativeResources)
      }
      processingPlans[clip.id] = plan
    }
    let resumedGenerations = state.completed.count
    var newlyGenerated = 0
    let call: Worker = customWorker ?? { executable, recipe, destination, mode in
      try worker(executable, recipe: recipe, output: destination, mode: mode, cancellation: cancellation, emit: emit, ffmpeg: job.ffmpeg)
    }
    let recipeRoot = output.appendingPathComponent("recipes")
    try FileManager.default.createDirectory(at: recipeRoot, withIntermediateDirectories: true)
    func recipeURL(_ clip: Clip, _ recipe: NativeHeadlessJob.Recipe) throws -> URL {
      let url = recipeRoot.appendingPathComponent(clip.id.uuidString + ".json")
      if FileManager.default.fileExists(atPath: url.path) {
        guard try Data(contentsOf: url) == recipe.bytes else { throw StudioError.invalid("The frozen job recipe changed.") }
      } else { try recipe.bytes.write(to: url, options: .withoutOverwriting) }
      return url
    }
    // Admit every pending recipe and every reused source before the first weighted stage.
    let owners = try job.sceneOwners()
    for clip in job.project.clips {
      if let owner = owners[clip.id.uuidString], owner != clip.id.uuidString, state.completed[owner] == nil { continue }
      if let recipe = job.recipes[clip.id.uuidString], state.completed[clip.id.uuidString] == nil {
        let target = try NativeHeadlessRipple.target(recipe) ?? output.appendingPathComponent("preflight-\(clip.id)")
        guard !FileManager.default.fileExists(atPath: target.path) else { throw StudioError.invalid("The frozen native take output already exists. Resume its completed job or export a new job.") }
        _ = try call(job.workers[recipe.engine]!, recipeURL(clip, recipe), target, "preflight")
      } else {
        var accepted = state.project.clips.first { $0.id == clip.id }!
        if let path = state.completed[owners[clip.id.uuidString] ?? clip.id.uuidString] { accepted.sourcePath = path }
        else if processingPlans[clip.id] != nil, let lineage = clip.versions.last(where: { $0.path == clip.sourcePath })?.processingLineage {
          accepted.sourcePath = lineage.source.path
        }
        try await inspect(clip: accepted)
      }
    }
    if preflightOnly { return ["status": "success", "native_runtime": "swift-mlx", "python_inference": false, "generations": job.recipes.count, "newlyGenerated": 0, "resumedGenerations": resumedGenerations,
      "clips": job.project.clips.count] }
    try encoder.encode(state).write(to: stateURL, options: .atomic)
    for index in job.project.clips.indices {
      let clip = job.project.clips[index], id = clip.id.uuidString
      guard let recipe = job.recipes[id], state.completed[id] == nil else { continue }
      try job.verifySources(); try cancellation.check()
      let target = try NativeHeadlessRipple.target(recipe) ?? output.appendingPathComponent("take-\(id)")
      guard !FileManager.default.fileExists(atPath: target.path) else { throw StudioError.invalid("The frozen native take output already exists.") }
      var published = false
      defer { if !published { try? FileManager.default.removeItem(at: target) } }
      let frozen = try recipeURL(clip, recipe)
      let result = try call(job.workers[recipe.engine]!, frozen, target, "render")
      try cancellation.check(); try job.verifySources()
      if try NativeHeadlessRipple.draft(recipe) != nil {
        let (path, artifacts) = try await NativeHeadlessRipple.accept(result: result, recipe: recipe, target: target,
          project: &state.project, index: index)
        try cancellation.check(); try job.verifySources()
        state.completed[id] = path; state.mediaSHA256[id] = try NativeHeadlessJob.fileHash(URL(fileURLWithPath: path))
        if state.rippleArtifactSHA256 == nil { state.rippleArtifactSHA256 = [:] }
        state.rippleArtifactSHA256!.merge(artifacts) { _, new in new }
        try encoder.encode(state).write(to: stateURL, options: .atomic); published = true; newlyGenerated += 1
        continue
      }
      guard let path = result["video"] as? String else { throw StudioError.invalid("Native worker returned no movie.") }
      let report = recipe.report.isEmpty ? [:] : (try JSONSerialization.jsonObject(with: recipe.report) as? [String: Any] ?? [:])
      let descriptor = try report["generation"].map {
        try JSONDecoder().decode(GenerationDescriptor.self, from: JSONSerialization.data(withJSONObject: $0))
      }
      let fingerprint = report["resolvedFingerprint"] as? String
      let stats = RenderStats(result: result)
      if let scene = try job.scene(recipe) {
        guard let raw = result["scene"],
          try JSONDecoder().decode(NativeHeadlessJob.Scene.self,
            from: JSONSerialization.data(withJSONObject: raw)) == scene else {
          throw StudioError.invalid("The completed scene does not match its frozen member ranges.")
        }
        let takeID = UUID()
        var versions: [UUID: RenderVersion] = [:]
        for range in scene.members {
          let member = job.project.clips.first { $0.id == range.clipID }!
          var visible = member; visible.sourcePath = path; visible.sourceIn = range.sourceIn; visible.duration = range.duration
          try await inspect(clip: visible, requireAudio: true)
          versions[member.id] = RenderVersion(path: path, seed: member.seed, prompt: member.prompt,
            recipePath: frozen.path, stats: stats, generationSettings: descriptor,
            resolvedFingerprint: fingerprint, usableSourceIn: range.sourceIn, usableDuration: range.duration,
            sceneMembers: scene.members, sceneTakeID: takeID, sceneInputFingerprint: recipe.signature,
            sceneFrameRate: scene.frameRate)
        }
        try state.project.acceptContinuousScene(versions: versions, members: scene.members)
        var asset = MediaAsset(name: "Continuous scene · " + clip.name, kind: .video, path: path, scope: .project)
        asset.duration = scene.members.reduce(0) { $0 + $1.duration }; asset.fps = scene.frameRate
        state.project.assets.append(asset)
      } else {
        guard result["scene"] == nil else { throw StudioError.invalid("Native worker returned an unexpected scene.") }
        var updated = clip; updated.sourcePath = path; updated.sourceIn = result["usable_source_in"] as? Double ?? 0
        let available = result["usable_duration"] as? Double ?? clip.duration
        guard available.isFinite, available > 0 else { throw StudioError.invalid("Native worker returned no usable interval.") }
        if result["use_complete_duration"] as? Bool == true { updated.duration = available }
        else { updated.duration = min(clip.duration, available) }
        let isMovie = report["task"] as? String == "video_upscale"
        let measured = try await inspect(clip: updated, requireAudio: true, measureMovie: isMovie || report["task"] as? String == "motion_fidelity")
        if isMovie {
          guard measured["frames"] as? Int == report["sourceFrames"] as? Int else {
            throw StudioError.invalid("Source-movie output frame count differs from its frozen preparation.")
          }
        }
        let movieDuration = try NativeLTXMovieAcceptance.duration(prepared: report, result: result, media: measured)
        let motionDuration=try NativeH3MotionFidelityAcceptance.duration(prepared:report,result:result,media:measured)
        let completeDuration=motionDuration ?? movieDuration
        if let completeDuration { updated.sourceIn = 0; updated.duration = completeDuration }
        let usableDuration = completeDuration ?? available
        let composed = try JSONSerialization.jsonObject(with: recipe.bytes) as? [String: Any]
        var version = RenderVersion(path: path, seed: clip.seed,
          prompt: composed?["prompt"] as? String ?? clip.prompt, recipePath: frozen.path,
          stats: stats, generationSettings: descriptor, resolvedFingerprint: fingerprint,
          usableSourceIn: updated.sourceIn, usableDuration: usableDuration)
        if let raw = result["continuation_artifact"] {
          version.continuationArtifact = try JSONDecoder().decode(ContinuationArtifact.self, from: JSONSerialization.data(withJSONObject: raw))
        }
        if clip.engine == .h3 {
          version.jointLatentArtifact = try H3JointLatentArtifact.adopt(metadata:result["metadata"] as? [String:Any] ?? [:])
        }
        updated.versions.append(version); updated.renderedSignature = recipe.signature
        state.project.clips[index] = updated
        var asset = MediaAsset(name: clip.name + " render", kind: .video, path: path, scope: .clip, owner: clip.id)
        guard let measuredDuration=measured["duration"] as? Double else { throw StudioError.invalid("Native movie inspection returned no duration.") }
        asset.duration = completeDuration ?? measuredDuration
        if completeDuration != nil {
          guard let measuredFPS=measured["fps"] as? Double else { throw StudioError.invalid("Native movie inspection returned no frame rate.") }
          asset.fps=measuredFPS
        }
        state.project.assets.append(asset)
      }
      state.completed[id] = path
      state.mediaSHA256[id] = try NativeHeadlessJob.fileHash(URL(fileURLWithPath: path))
      try encoder.encode(state).write(to: stateURL, options: .atomic); published = true
      newlyGenerated += 1
    }
    try job.verifySources(); try cancellation.check()
    var processingReceipts: [String: VideoProcessingReceipt] = [:], reusedProcessingSteps = 0
    for clip in job.project.clips {
      try cancellation.check()
      let id = clip.id.uuidString
      let originalPath = state.completed[owners[id] ?? id] ?? clip.sourcePath
      guard let plan = processingPlans[clip.id] else {
        if state.generationSHA256 != nil, let index = state.project.clips.firstIndex(where: { $0.id == clip.id }) {
          state.project.clips[index].sourcePath = originalPath
        }
        continue
      }
      let sourceVersion = clip.versions.last { $0.path == originalPath }
      let source: FlashVSRFile
      if let saved = sourceVersion?.processingLineage?.source { source = saved }
      else { source = try await Task.detached { try FlashVSRFile.capture(URL(fileURLWithPath: originalPath)) }.value }
      let acceptance=try VideoProcessingAcceptanceToken(project:state.project,clipID:clip.id)
      let result = try await NativeVideoProcessingExecutor.run(plan: plan, source: source,
        directory: output.appendingPathComponent("processing"), backend: processingBackend, nativeWorker: nativeProcessingWorker, sequenceWorker:sequenceProcessingWorker,cancellation: cancellation)
      try cancellation.check(); try job.verifySources()
      try VideoProcessingAcceptance.apply(result, to: clip.id, project: &state.project,expected:acceptance)
      processingReceipts[result.receipt.video.path] = result.receipt
      reusedProcessingSteps += result.reusedSteps
      try encoder.encode(state).write(to: stateURL, options: .atomic)
    }
    let suffix = job.project.settings.format == .mp4 ? "mp4" : "mov"
    var finalIdentity = state.project
    // Version creation dates and history are not movie inputs.
    for i in finalIdentity.clips.indices { finalIdentity.clips[i].versions = [] }
    finalIdentity.assets = []
    let movieKey = NativeHeadlessJob.hash(try encoder.encode(finalIdentity))
    let movie = output.appendingPathComponent(state.generationSHA256 == nil ? "movie.\(suffix)" : "movie-\(movieKey).\(suffix)")
    if state.generationSHA256 != nil {
      if state.finishedMovies == nil { state.finishedMovies = [:] }
      if let oldKey = state.movieInputFingerprint, let oldHash = state.movieSHA256 {
        state.finishedMovies![oldKey] = oldHash
      }
      state.movieSHA256 = state.finishedMovies?[movieKey]
    }
    if let expected = state.movieSHA256 {
      guard expected == (try? NativeHeadlessJob.fileHash(movie)) else { throw StudioError.invalid("The finished native movie changed.") }
    } else {
      guard !FileManager.default.fileExists(atPath: movie.path) else { throw StudioError.invalid("An unverified finished movie already exists.") }
      try await finish(project: state.project, ffmpeg: job.ffmpeg, movie: movie, cancellation: cancellation,
        processingReceipts: processingReceipts)
      state.movieSHA256 = try NativeHeadlessJob.fileHash(movie)
    }
    if state.generationSHA256 != nil { state.finishedMovies![movieKey] = state.movieSHA256 }
    state.movieInputFingerprint = movieKey; state.moviePath = movie.path
    try encoder.encode(state).write(to: stateURL, options: .atomic)
    try ProjectStorage.write(state.project, to: output.appendingPathComponent("result.weetodd"))
    let result: [String: Any] = ["status": "success", "native_runtime": "swift-mlx", "python_inference": false,
      "video": movie.path, "project": output.appendingPathComponent("result.weetodd").path,
      "generations": job.recipes.count, "newlyGenerated": newlyGenerated,
      "resumedGenerations": resumedGenerations, "reusedProcessingSteps": reusedProcessingSteps, "clips": job.project.clips.count]
    try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]).write(to: output.appendingPathComponent("result.json"), options: .atomic)
    return result
  }
  /// Codec/filter availability is checked without media or model inference. Output,
  /// time and cancellation are bounded even for an invalid configured executable.
  static func preflightFinishing(project: StudioProject, ffmpeg: String,
    cancellation: NativeHeadlessCancellation) async throws {
    func capabilities(_ option: String) throws -> Set<String> {
      try cancellation.check()
      let log = FileManager.default.temporaryDirectory.appendingPathComponent("NativeFFmpeg-" + UUID().uuidString)
      guard FileManager.default.createFile(atPath: log.path, contents: nil) else {
        throw StudioError.invalid("Cannot inspect FFmpeg finishing capabilities.")
      }
      defer { try? FileManager.default.removeItem(at: log) }
      let handle = try FileHandle(forWritingTo: log); defer { try? handle.close() }
      let process = Process(); process.executableURL = URL(fileURLWithPath: ffmpeg)
      process.arguments = ["-hide_banner", option]; process.standardOutput = handle; process.standardError = handle
      try process.run()
      defer {
        if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) }
        process.waitUntilExit(); try? cancellation.attach(nil)
      }
      try cancellation.attach(process)
      let started = Date()
      while process.isRunning {
        try cancellation.check()
        let size = (try FileManager.default.attributesOfItem(atPath: log.path)[.size] as? NSNumber)?.intValue ?? Int.max
        guard size <= 1024 * 1024, Date().timeIntervalSince(started) <= 10 else {
          throw StudioError.invalid("FFmpeg capability inspection exceeded its bounded output or time.")
        }
        // Foundation Process owns a run loop on the launching thread. Keep this
        // bounded, weight-free probe on that thread through its final wait.
        Thread.sleep(forTimeInterval: 0.02)
      }
      try cancellation.check()
      guard process.terminationStatus == 0 else { throw StudioError.invalid("FFmpeg cannot report its finishing capabilities.") }
      try handle.synchronize()
      let size = (try FileManager.default.attributesOfItem(atPath: log.path)[.size] as? NSNumber)?.intValue ?? Int.max
      guard size <= 1024 * 1024 else { throw StudioError.invalid("FFmpeg capability output is too large.") }
      let text = try String(contentsOf: log, encoding: .utf8)
      return Set(text.split(separator: "\n").compactMap { line in
        let fields = line.split(whereSeparator: { $0.isWhitespace })
        return fields.count >= 2 ? String(fields[1]) : nil
      })
    }
    let encoders = try capabilities("-encoders")
    let neededEncoders: Set<String> = project.settings.format == .proRes ? ["prores_ks", "pcm_s16le"] : ["libx264", "aac"]
    guard neededEncoders.isSubset(of: encoders) else {
      throw StudioError.invalid("FFmpeg is missing native movie encoders: " + neededEncoders.subtracting(encoders).sorted().joined(separator: ", "))
    }
    let filters = try capabilities("-filters")
    let neededFilters: Set<String> = ["trim", "setpts", "scale", project.settings.fit == "fill" ? "crop" : "pad",
      "setsar", "fps", "format", "concat", "anullsrc", "atrim", "asetpts", "aresample", "aformat", "volume", "apad"]
    guard neededFilters.isSubset(of: filters) else {
      throw StudioError.invalid("FFmpeg is missing native finishing filters: " + neededFilters.subtracting(filters).sorted().joined(separator: ", "))
    }
    let muxers = try capabilities("-muxers")
    let muxer = project.settings.format == .mp4 ? "mp4" : "mov"
    guard muxers.contains(muxer) else { throw StudioError.invalid("FFmpeg is missing the " + muxer + " movie muxer.") }
  }
  @discardableResult
  private static func inspect(clip: Clip, requireAudio: Bool = false, measureMovie: Bool = false) async throws -> [String: Any] {
    let url = URL(fileURLWithPath: clip.sourcePath)
    let asset = AVURLAsset(url: url)
    let duration = try await asset.load(.duration).seconds
    if requireAudio {
      guard !(try await asset.loadTracks(withMediaType: .audio)).isEmpty else {
        throw StudioError.invalid("Native worker returned no synchronized audio track.")
      }
    }
    guard !(try await asset.loadTracks(withMediaType: .video)).isEmpty,
      duration.isFinite, duration + 0.05 >= clip.sourceIn + clip.duration else {
      throw StudioError.invalid("The accepted native take does not cover its frozen editorial interval.")
    }
    guard measureMovie else { return ["duration": duration] }
    // Reuse compressed-sample timing inspection: exact visible count/cadence
    // and preferred-transform canvas, without decoding or retaining movie RGB.
    let clock = try await NativeMovieFrozenMedia.videoClock(url)
    let tracks = try await asset.loadTracks(withMediaType: .video)
    guard let track = tracks.first else { throw StudioError.invalid("Native movie has no video track.") }
    let videoDuration = try await track.load(.timeRange).duration.seconds
    guard videoDuration.isFinite, videoDuration > 0 else { throw StudioError.invalid("Native movie has no finite video interval.") }
    return ["duration": duration, "videoDuration": videoDuration, "frames": clock.times.count,
      "fps": clock.fps, "width": clock.width, "height": clock.height]
  }
  private static func finish(project: StudioProject, ffmpeg: String, movie: URL,
    cancellation: NativeHeadlessCancellation, processingReceipts: [String: VideoProcessingReceipt] = [:]) async throws {
    var arguments = ["-v", "error", "-nostdin"], filters: [String] = [], labels = ""
    let settings = project.settings
    var nextInput = 0
    for (index, clip) in project.clips.enumerated() {
      try await inspect(clip: clip)
      let videoInput = nextInput; var audioInput = nextInput; nextInput += 1
      if let receipt = processingReceipts[clip.sourcePath] {
        try receipt.restored.verify(); try receipt.audio?.verify()
        arguments += ["-r", receipt.fps.argument, "-i", receipt.restored.path]
        if let audio = receipt.audio { audioInput = nextInput; nextInput += 1; arguments += ["-i", audio.path] }
      } else { arguments += ["-i", clip.sourcePath] }
      let start = String(format: "%.12f", clip.sourceIn), duration = String(format: "%.12f", clip.duration)
      let scale = settings.fit == "fill"
        ? "scale=\(settings.width):\(settings.height):force_original_aspect_ratio=increase,crop=\(settings.width):\(settings.height)"
        : "scale=\(settings.width):\(settings.height):force_original_aspect_ratio=decrease,pad=\(settings.width):\(settings.height):(ow-iw)/2:(oh-ih)/2"
      filters.append("[\(videoInput):v:0]trim=start=\(start):duration=\(duration),setpts=PTS-STARTPTS,\(scale),setsar=1,fps=\(settings.fps),format=yuv420p[v\(index)]")
      let audio = try await AVURLAsset(url: URL(fileURLWithPath: clip.sourcePath)).loadTracks(withMediaType: .audio)
      if audio.isEmpty {
        filters.append("anullsrc=r=48000:cl=stereo,atrim=duration=\(duration)[a\(index)]")
      } else {
        filters.append("[\(audioInput):a:0]atrim=start=\(start):duration=\(duration),asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,volume=\(clip.volume),apad,atrim=duration=\(duration)[a\(index)]")
      }
      labels += "[v\(index)][a\(index)]"
    }
    filters.append(labels + "concat=n=\(project.clips.count):v=1:a=1[v][a]")
    arguments += ["-filter_complex", filters.joined(separator: ";"), "-map", "[v]", "-map", "[a]"]
    if settings.format == .proRes { arguments += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-c:a", "pcm_s16le"] }
    else { arguments += ["-c:v", "libx264", "-crf", String(settings.quality), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"] }
    let partial = movie.deletingLastPathComponent().appendingPathComponent(".movie.partial." + movie.pathExtension)
    defer { try? FileManager.default.removeItem(at: partial) }
    arguments += ["-n", partial.path]
    func assemble() throws {
      let process = Process(); process.executableURL = URL(fileURLWithPath: ffmpeg); process.arguments = arguments
      let log = movie.deletingLastPathComponent().appendingPathComponent("finishing.log")
      FileManager.default.createFile(atPath: log.path, contents: nil)
      let handle = try FileHandle(forWritingTo: log); defer { try? handle.close() }
      process.standardOutput = handle; process.standardError = handle
      try process.run()
      defer { if process.isRunning { process.interrupt() }; process.waitUntilExit(); try? cancellation.attach(nil) }
      try cancellation.attach(process)
      // Keep Foundation Process on its launching thread until it exits.
      while process.isRunning { try cancellation.check(); Thread.sleep(forTimeInterval: 0.02) }
      try cancellation.check()
      guard process.terminationStatus == 0 else { throw StudioError.invalid("Native movie finishing failed. Inspect finishing.log.") }
    }
    try assemble()
    try FileManager.default.moveItem(at: partial, to: movie)
  }
}
