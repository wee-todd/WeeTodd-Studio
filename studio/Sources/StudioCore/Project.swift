import CryptoKit
import Foundation

public enum Engine: String, Codable, CaseIterable, Identifiable {
  case h3, ltx23, ltx25, drawThings, movie
  public var id: String { rawValue }
  public var label: String {
    switch self {
    case .h3: return "MiniMax H3"
    case .ltx23: return "LTX 2.3"
    case .ltx25: return "LTX 2.5"
    case .drawThings: return "Draw Things"
    case .movie: return "Movie / Still"
    }
  }
}
public enum AssetScope: String, Codable, CaseIterable { case global, project, clip }
public enum AssetKind: String, Codable, CaseIterable {
  case video, image, audio, sequence, text, lora, refmod
}
public enum MediaRole: String, Codable, CaseIterable, Identifiable {
  case reference, first, last, keyframe, audioDriver, control, lora
  public var id: String { rawValue }
  public var label: String {
    switch self {
    case .reference: return "Reference"
    case .first: return "First frame"
    case .last: return "Last frame"
    case .keyframe: return "Keyframe"
    case .audioDriver: return "Audio driver"
    case .control: return "Control guide"
    case .lora: return "LoRA"
    }
  }
}
public struct MediaAsset: Codable, Identifiable, Equatable {
  public var id = UUID()
  public var name: String
  public var kind: AssetKind
  public var path: String
  public var scope: AssetScope
  public var owner: UUID?
  public var duration: Double = 0
  public var width: Int = 0
  public var height: Int = 0
  public var fps: Double = 0
  public var thumbnail: String = ""
  public var text: String = ""
  public var loraModel: LoRAModel?
  public var loraProfile: String?
  public var loraLayout: String?
  public var loraAdalnInputGrid: String?
  public var loraPrompt: LoRAPromptMetadata?
  public var refmodKind: String?
  public var refmodTokenCount: Int?
  public var refmodSHA256: String?
  public var upscaleReceipt: String?
  public var generation: ImageGeneration?
  public var musicGeneration: MusicGeneration?
  public var voiceGeneration: VoiceGeneration?
  /// Optional named intervals in the original movie's presentation time.
  public var reviewRanges: [NamedVideoReviewRange]?
  public init(
    name: String, kind: AssetKind, path: String = "", scope: AssetScope = .project,
    owner: UUID? = nil
  ) {
    self.name = name
    self.kind = kind
    self.path = path
    self.scope = scope
    self.owner = owner
  }
}
public struct Attachment: Codable, Identifiable, Equatable {
  public var id = UUID()
  public var assetID: UUID
  public var role: MediaRole
  public var time: Double = 0
  public var strength: Double = 1
  /// Source-movie upscaling uses a complete, explicit interval at the original
  /// frame rate. Nil preserves older attachment contracts.
  public var sourceStartSeconds:Double?
  public var sourceDurationSeconds:Double?
  public var h3ReferencePlacement:H3ReferencePlacement?
  public var h3LoRA:H3LoRASettings?
  /// Missing in legacy projects means enabled. Disabling keeps the saved strength.
  public var enabled: Bool?
  public var isEnabled: Bool { enabled ?? true }
  public var loraGroupID: UUID?
  public var loraGroupName: String?
  public var controlType = "canny_edges"
  public var description = ""
  public var referenceRole: String?
  public var referencePriority: String?
  public var referenceFrames: String?
  public var referenceSizePolicy: String?
  public var attentionStrength: Double?
  /// Canonical interval in the original audio, shared by adjacent music-video shots.
  public var audioSourceStart: Double?
  public var audioSourceDuration: Double?
  /// Stable visual attachment identity for an MSR V2 voice; never an array index.
  public var msrAudioReferenceID: UUID?
  public init(assetID: UUID, role: MediaRole, time: Double = 0) {
    self.assetID = assetID
    self.role = role
    self.time = time
  }
}
public enum Interpolation: String, Codable, CaseIterable { case off, rife, metalFX }
public enum Upscaling: String, Codable, CaseIterable { case off, lanczos, metalFX }
public enum MovieFormat: String, Codable, CaseIterable { case mp4, mov, proRes, pngSequence }
public struct MovieSettings: Codable, Equatable {
  public var fps: Double = 24
  public var interpolatedFPS: Double = 48
  public var width = 1920
  public var height = 1080
  public var upscaleWidth = 3840
  public var upscaleHeight = 2160
  public var interpolation: Interpolation = .off
  public var upscaling: Upscaling = .off
  public var format: MovieFormat = .mp4
  public var rifeScale: Double = 1
  public var fit = "fit"
  public var quality = 18
  public init() {}
  public var outputFPS: Double { interpolation == .off ? fps : interpolatedFPS }
  public var outputWidth: Int { upscaling == .off ? width : upscaleWidth }
  public var outputHeight: Int { upscaling == .off ? height : upscaleHeight }
  public func validate() throws {
    guard fps.isFinite, fps >= 1, fps <= 120, interpolatedFPS.isFinite,
      interpolatedFPS >= 1, interpolatedFPS <= 240,
      [width, height, upscaleWidth, upscaleHeight].allSatisfy({
        $0 >= 64 && $0 <= 8192 && $0 % 2 == 0
      })
    else {
      throw StudioError.invalid(
        "Choose even movie dimensions from 64 to 8192 and valid frame rates.")
    }
    if interpolation != .off {
      let ratio = interpolatedFPS / fps
      guard ratio >= 2, ratio <= 4, abs(ratio.rounded() - ratio) < 0.0001 else {
        throw StudioError.invalid(
          "Interpolation requires an integer 2×, 3×, or 4× frame-rate multiplier.")
      }
      if interpolation == .metalFX && abs(ratio - 2) > 0.0001 {
        throw StudioError.invalid("MetalFX frame interpolation currently supports 2× only.")
      }
    }
  }
}
public struct RenderVersion: Codable, Identifiable, Equatable {
  public var id = UUID()
  public var path: String
  public var created = Date()
  public var seed: Int
  public var prompt: String
  public var recipePath: String
  public var stats: RenderStats?
  public var generationSettings: GenerationDescriptor?
  public var resolvedFingerprint: String?
  /// Usable generated segment, excluding extension context. Nil supports older projects.
  public var usableSourceIn: Double?
  public var usableDuration: Double?
  public var continuationArtifact: ContinuationArtifact?
  public var jointLatentArtifact:H3JointLatentArtifact?
  public var bridgeFinishMode: H3BridgeFinishMode?
  public var bridgeFinishEnhancements: H3BridgeFinishEnhancements?
  public var bridgeSourceVersionID: UUID?
  public var processingLineage: VideoProcessingLineage?
  /// All member takes point into one movie and must be activated together.
  public var sceneMembers: [ContinuousSceneMember]?
  public var sceneTakeID: UUID?
  public var sceneInputFingerprint: String?
  public var sceneFrameRate: Double?
  public init(path: String, seed: Int, prompt: String, recipePath: String, stats: RenderStats? = nil, generationSettings: GenerationDescriptor? = nil, resolvedFingerprint: String? = nil, usableSourceIn: Double? = nil, usableDuration: Double? = nil, continuationArtifact: ContinuationArtifact? = nil, jointLatentArtifact:H3JointLatentArtifact?=nil, sceneMembers: [ContinuousSceneMember]? = nil, sceneTakeID: UUID? = nil, sceneInputFingerprint: String? = nil, sceneFrameRate: Double? = nil) {
    self.path = path
    self.seed = seed
    self.prompt = prompt
    self.recipePath = recipePath
    self.stats = stats
    self.generationSettings = generationSettings
    self.resolvedFingerprint = resolvedFingerprint
    self.usableSourceIn = usableSourceIn
    self.usableDuration = usableDuration
    self.continuationArtifact = continuationArtifact
    self.jointLatentArtifact=jointLatentArtifact
    self.sceneMembers = sceneMembers
    self.sceneTakeID = sceneTakeID
    self.sceneInputFingerprint = sceneInputFingerprint
    self.sceneFrameRate = sceneFrameRate
  }
}
public struct Clip: Codable, Identifiable, Equatable {
  public var id = UUID()
  public var name = "Untitled clip"
  public var engine: Engine = .ltx25
  public var profileID = "auto"
  public var prompt = ""
  public var soundscape = "Natural location sound. No dialogue."
  public var music = "N/A"
  public var musicSource: MusicShotSource?
  public var sourcePan: Double?
  public var audioDriverSelection: AudioDriverSelection?
  public var audioDriverMixKey: String?
  public var reviewedTakeFingerprint: String?
  public var negativePrompt = ""
  public var duration: Double = 5
  public var sourceIn: Double = 0
  public var sourcePath = ""
  public var seed = 42
  public var generationWidth = 768
  public var generationHeight = 448
  public var attachments: [Attachment] = []
  public var versions: [RenderVersion] = []
  public var settingsOverride: MovieSettings?
  public var transition = "cut"
  public var transitionDuration: Double = 0.5
  public var volume: Double = 1
  public var extensionDirection = ""
  public var extensionSource = ""
  public var depthDirectory = ""
  public var motionDirectory = ""
  public var rippleDraft: RippleDraft?
  public var rippleTakes: [RippleTake]?
  public var motionFidelity: MotionFidelitySettings?
  public var videoProcessing: VideoProcessingRecipe?
  public var h3PagingCacheGB: Double?
  public var motionResult: MotionFidelityResult?
  public var motionRecipeID: String?
  public var motionPrompt: String?
  public var renderedSignature = ""
  public var validatedSignature = ""
  public var extensionClipID: UUID?
  public var continuity: ClipContinuity?
  public var generationSelection: GenerationSelection?
  public var savedNativeGenerations: [String: SavedNativeGenerationSettings]?
  public var lastLocalEngine: Engine?
  public var drawThings: DrawThingsSelection?
  public init(name: String = "Untitled clip", engine: Engine = .ltx25) {
    self.name = name
    self.engine = engine
  }
  public mutating func activateVersion(_ version: RenderVersion) throws {
    guard version.sceneMembers == nil, version.sceneTakeID == nil else {
      throw StudioError.invalid("Select this continuous scene take for all member shots together.")
    }
    guard versions.contains(where: { $0.id == version.id }) else {
      throw StudioError.invalid("This version does not belong to the selected clip.")
    }
    // Reselecting the active source must preserve trims, including legacy extensions.
    guard sourcePath != version.path else { return }
    let previous = versions.last(where: { $0.path == sourcePath })
    let isAppendExtension = extensionDirection == "after" && !extensionSource.isEmpty
    let hasAmbiguousLegacyStart = isAppendExtension && previous != nil && previous?.usableSourceIn == nil
    let previousStart = previous?.usableSourceIn ?? 0
    // Old append versions do not distinguish context frames from a later user trim.
    // An explicit version choice starts at its known usable segment instead of treating
    // that unknown context prefix as a trim. Existing duration remains the user's choice.
    let relativeTrim = hasAmbiguousLegacyStart ? 0 : max(0, sourceIn - previousStart)
    // A legacy target has no better context boundary than the current append source.
    let legacyTargetStart = isAppendExtension ? (previous?.usableSourceIn ?? sourceIn) : 0
    let start = version.usableSourceIn ?? legacyTargetStart
    guard start.isFinite, start >= 0, relativeTrim.isFinite, duration.isFinite, duration > 0 else {
      throw StudioError.invalid("This version has an invalid source interval.")
    }
    var length = duration
    if let available = version.usableDuration {
      guard available.isFinite, available > relativeTrim else {
        throw StudioError.invalid("This version is shorter than the clip's trim. Adjust the trim before selecting it.")
      }
      length = min(length, available - relativeTrim)
    }
    sourcePath = version.path
    sourceIn = start + relativeTrim
    duration = length
    renderedSignature = ""
    motionResult = nil
  }
  public func settings(in project: StudioProject) -> MovieSettings {
    settingsOverride ?? project.settings
  }
  public var inferredTask: String {
    if let selection = generationSelection { return selection.task }
    if !extensionDirection.isEmpty { return "extension" }
    if attachments.contains(where: { $0.role == .control }) { return "control" }
    if attachments.contains(where: { $0.role == .audioDriver }) { return "a2v" }
    if attachments.contains(where: { $0.role == .reference }) { return "ref2va" }
    if engine == .drawThings, attachments.count == 1, attachments.first?.role == .first {
      return "i2v"
    }
    if attachments.contains(where: { [.first, .last, .keyframe].contains($0.role) }) {
      return "fflf"
    }
    return "t2v"
  }
  public var displayTask: String {
    if engine == .movie { return "Imported media" }
    if reviewUsesSourceVideo { return "Video extension" }
    switch inferredTask {
    case "i2v": return "Image to video"
    case "fflf": return "First and last frames"
    case "ref2va": return "Reference video"
    case "a2v": return "Audio-driven video"
    case "control": return "Controlled video"
    case "extension": return "Video extension"
    case "video_upscale": return "Source movie 2× upscale"
    default: return "Text to video"
    }
  }
}
public struct TitleOverlay: Codable, Identifiable, Equatable {
  public var id = UUID()
  public var text = "Your title"
  public var start: Double = 0
  public var duration: Double = 3
  public var position = "lower"
  public var fontSize = 56
  public var color = "white"
  public init() {}
}
public struct AudioTrack: Codable, Identifiable, Equatable {
  public var id = UUID()
  public var name = "Music"
  public var muted = false
  public var solo = false
  public var replacesSource = false
  public var role: AudioTrackRole = .music
  public var gainDb: Double = 0
  public var pan: Double = 0
  public var ducking: AudioDucking?
  public var reverb: AudioReverb?
  public init(name: String = "Music", role: AudioTrackRole = .music) { self.name = name; self.role = role }
  enum CodingKeys: String, CodingKey { case id, name, muted, solo, replacesSource, role, gainDb, pan, ducking, reverb }
  public init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    id = try c.decode(UUID.self, forKey: .id); name = try c.decode(String.self, forKey: .name)
    muted = try c.decodeIfPresent(Bool.self, forKey: .muted) ?? false
    solo = try c.decodeIfPresent(Bool.self, forKey: .solo) ?? false
    replacesSource = try c.decodeIfPresent(Bool.self, forKey: .replacesSource) ?? false
    role = try c.decodeIfPresent(AudioTrackRole.self, forKey: .role) ?? (name == "Music" ? .music : .other)
    gainDb = try c.decodeIfPresent(Double.self, forKey: .gainDb) ?? 0
    pan = try c.decodeIfPresent(Double.self, forKey: .pan) ?? 0
    ducking = try c.decodeIfPresent(AudioDucking.self, forKey: .ducking)
    reverb = try c.decodeIfPresent(AudioReverb.self, forKey: .reverb)
  }
}
public struct AudioRegion: Codable, Identifiable, Equatable {
  public var captions: [AudioCaption]?
  public var instrumental: Bool?
  public var id = UUID()
  public var assetID: UUID
  public var trackID: UUID?
  public var path: String
  public var start: Double = 0
  public var sourceIn: Double = 0
  public var duration: Double = 5
  public var volume: Double = 0.8
  public var fade: Double = 0.2
  public var fadeIn: Double?
  public var fadeOut: Double?
  public var anchor: ClipAudioAnchor?
  public var fadeCurve: String?
  public var envelope: AudioEnvelopeSlice?
  public var effectiveFadeIn: Double { fadeIn ?? fade }
  public var effectiveFadeOut: Double { fadeOut ?? fade }
  public init(assetID: UUID, path: String) {
    self.assetID = assetID
    self.path = path
  }
}
public struct StudioProject: Codable, Equatable {
  /// UI associations never enter worker payloads or clip render identity.
  public var generationPresetSelections: [String: PresetSelectionState]?
  public var generationLibraryBindings: [String: GenerationModelRef]?
  public var generationContentProject: Self {
    var value = self
    value.generationPresetSelections = nil
    for index in value.assets.indices where value.assets[index].reviewRanges != nil {
      value.assets[index].reviewRanges = nil
    }
    return value
  }
  public var generationInputProject: Self {
    var value = generationContentProject; value.generationLibraryBindings = nil; return value
  }
  public var audioPresentation: AudioPresentation?
  public var production: MusicVideoProduction?
  public var musicDraft: MusicDraft?
  public var voiceDraft: VoiceDraft?
  public var voicePresets: [VoicePreset]?
  public var audioMixPolicy: String?
  public var planning: ProjectPlanning?
  public var version = 1
  public var id = UUID()
  public var name = "Untitled movie"
  public var settings = MovieSettings()
  public var clips: [Clip] = []
  public var assets: [MediaAsset] = []
  public var titles: [TitleOverlay] = []
  public var audio: [AudioRegion] = []
  public var audioTracks: [AudioTrack] = [AudioTrack()]
  public init() { audioMixPolicy = "studio-v1" }
  public var duration: Double {
    clips.enumerated().reduce(0) { value, pair in
      value + pair.element.duration - overlap(before: pair.offset)
    }
  }
  public func overlap(before index: Int) -> Double {
    guard index > 0, index < clips.count, clips[index].transition != "cut" else { return 0 }
    return max(
      0,
      min(clips[index].transitionDuration, clips[index - 1].duration / 2, clips[index].duration / 2)
    )
  }
  public func start(of index: Int) -> Double {
    guard index > 0 else { return 0 }
    return (0..<min(index, clips.count)).reduce(0) { $0 + clips[$1].duration - overlap(before: $1) }
      - overlap(before: index)
  }
  public mutating func split(_ id: UUID, at seconds: Double) throws -> UUID {
    guard let i = clips.firstIndex(where: { $0.id == id }) else {
      throw StudioError.invalid("Select a clip to split.")
    }
    let original = clips[i]
    guard !original.sourcePath.isEmpty, seconds > 0.05, seconds < original.duration - 0.05 else {
      throw StudioError.invalid("Split a rendered or imported clip inside its duration.")
    }
    var second = original
    second.id = UUID()
    second.name += " · B"
    second.sourceIn += seconds
    second.duration -= seconds
    second.transition = "cut"
    // Split edits the existing movie; rerendering remains an explicit version operation.
    second.attachments = original.attachments.filter {
      $0.time >= seconds || $0.role == .reference || $0.role == .lora
    }
    for j in second.attachments.indices where second.attachments[j].role == .keyframe {
      second.attachments[j].time -= seconds
    }
    // Clip-owned links must survive deletion or relinking of either split half.
    var cloned: [UUID: UUID] = [:]
    for j in second.attachments.indices {
      let sourceID = second.attachments[j].assetID
      if let newID = cloned[sourceID] {
        second.attachments[j].assetID = newID
      } else if var linked = assets.first(where: { $0.id == sourceID && $0.scope == .clip }) {
        linked.id = UUID()
        linked.owner = second.id
        assets.append(linked)
        cloned[sourceID] = linked.id
        second.attachments[j].assetID = linked.id
      }
    }
    clips[i].duration = seconds
    clips[i].name += " · A"
    clips[i].attachments.removeAll { $0.role == .keyframe && $0.time >= seconds }
    clips.insert(second, at: i + 1)
    splitAnchoredAudio(clipID: id, secondID: second.id, at: seconds)
    return second.id
  }
  public mutating func move(_ id: UUID, before target: UUID?) {
    guard id != target, let from = clips.firstIndex(where: { $0.id == id }) else { return }
    let clip = clips.remove(at: from)
    let to = target.flatMap { id in clips.firstIndex(where: { $0.id == id }) } ?? clips.count
    clips.insert(clip, at: to)
  }
  public func validate() throws {
    guard version == 1 else {
      throw StudioError.invalid("This project uses an unsupported document version.")
    }
    try settings.validate()
    try validateAudio()
    guard Set(clips.map(\.id)).count == clips.count, Set(assets.map(\.id)).count == assets.count
    else {
      throw StudioError.invalid("Project contains duplicate clip or asset IDs.")
    }
    for c in clips {
      guard c.duration.isFinite, c.duration > 0, c.sourceIn.isFinite, c.sourceIn >= 0 else {
        throw StudioError.invalid(
          "Clip duration must be positive and its in point cannot be negative.")
      }
      try c.settings(in: self).validate()
      try c.videoProcessing?.validate()
    }
  }
}
public enum StudioError: LocalizedError {
  case invalid(String)
  public var errorDescription: String? {
    if case .invalid(let message) = self { return message }
    return nil
  }
}
public enum ProjectStorage {
  /// Collect regeneration inputs as media. nativeRequest remains immutable historical
  /// execution evidence; reopening a take uses its relocated editor layout.
  public static func collectMOSSLayoutReferences(_ project: inout StudioProject,
    collect: (String) throws -> String) rethrows {
    for i in project.assets.indices {
      guard var layout = project.assets[i].generation?.mossLayout else { continue }
      if let source = layout.sourceReconstruction { layout.sourceReconstruction?.path = try collect(source.path) }
      if let guide = layout.guideImagePath { layout.guideImagePath = try collect(guide) }
      project.assets[i].generation?.mossLayout = layout
    }
  }
  public static func read(_ url: URL) throws -> StudioProject {
    var p = try JSONDecoder().decode(StudioProject.self, from: Data(contentsOf: url))
    mapPaths(&p) { value in
      guard !value.isEmpty, !value.hasPrefix("/") else { return value }
      return url.deletingLastPathComponent().appendingPathComponent(value).standardizedFileURL.path
    }
    try p.validate()
    return p
  }
  public static func mapPaths(_ project: inout StudioProject, transform: (String) -> String) {
    project.mapRipplePaths(transform)
    project.mapMusicSourcePaths(transform)
    project.mapVoicePaths(transform)
    project.mapMusicReferencePaths(transform)
    for i in project.assets.indices {
      project.assets[i].path = transform(project.assets[i].path)
      if let receipt = project.assets[i].upscaleReceipt { project.assets[i].upscaleReceipt = transform(receipt) }
      if let source = project.assets[i].generation?.mossLayout?.sourceReconstruction?.path {
        project.assets[i].generation?.mossLayout?.sourceReconstruction?.path = transform(source)
      }
      if let guide = project.assets[i].generation?.mossLayout?.guideImagePath {
        project.assets[i].generation?.mossLayout?.guideImagePath = transform(guide)
      }
      if let artifacts = project.assets[i].musicGeneration?.artifacts {
        project.assets[i].musicGeneration?.artifacts = transform(artifacts)
      }
      if let grid = project.assets[i].loraAdalnInputGrid {
        project.assets[i].loraAdalnInputGrid = transform(grid)
      }
      if project.assets[i].kind == .sequence {
        project.assets[i].text = transform(project.assets[i].text)
      }
    }
    for i in project.clips.indices {
      project.clips[i].generationSelection?.mapH3CreativePaths(transform)
      if var saved=project.clips[i].savedNativeGenerations {
        for key in Array(saved.keys) { saved[key]?.selection?.mapH3CreativePaths(transform) }
        project.clips[i].savedNativeGenerations=saved
      }
      for j in project.clips[i].attachments.indices {
        if let soundtrack=project.clips[i].attachments[j].h3ReferencePlacement?.soundtrackPath {
          project.clips[i].attachments[j].h3ReferencePlacement?.soundtrackPath=transform(soundtrack)
        }
      }
      project.clips[i].sourcePath = transform(project.clips[i].sourcePath)
      if project.clips[i].motionResult != nil {
        project.clips[i].motionResult!.path = transform(project.clips[i].motionResult!.path)
        project.clips[i].motionResult!.sourcePath = transform(
          project.clips[i].motionResult!.sourcePath)
        project.clips[i].motionResult!.report = transform(project.clips[i].motionResult!.report)
        if let recipe = project.clips[i].motionResult!.recipePath {
          project.clips[i].motionResult!.recipePath = transform(recipe)
        }
      }
      project.clips[i].extensionSource = transform(project.clips[i].extensionSource)
      project.clips[i].depthDirectory = transform(project.clips[i].depthDirectory)
      project.clips[i].motionDirectory = transform(project.clips[i].motionDirectory)
      for j in project.clips[i].versions.indices {
        project.clips[i].versions[j].path = transform(project.clips[i].versions[j].path)
        project.clips[i].versions[j].recipePath = transform(project.clips[i].versions[j].recipePath)
        if var lineage = project.clips[i].versions[j].processingLineage {
          lineage.source = FlashVSRFile(path: transform(lineage.source.path), sha256: lineage.source.sha256, bytes: lineage.source.bytes)
          lineage.receiptPath = transform(lineage.receiptPath)
          project.clips[i].versions[j].processingLineage = lineage
        }
        if let manifest=project.clips[i].versions[j].jointLatentArtifact?.manifest {
          project.clips[i].versions[j].jointLatentArtifact?.manifest=transform(manifest)
        }
        if let manifest = project.clips[i].versions[j].continuationArtifact?.manifest {
          project.clips[i].versions[j].continuationArtifact?.manifest = transform(manifest)
        }
      }
    }
    for i in project.audio.indices { project.audio[i].path = transform(project.audio[i].path) }
  }
  public static func write(_ project: StudioProject, to url: URL) throws {
    try project.validate()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(project).write(to: url, options: .atomic)
  }
}

extension Clip {
  /// Processing can change while generation runs without rejecting its accepted original.
  public func matchesGenerationSubmission(_ other: Clip) -> Bool {
    var current = self, submitted = other
    current.videoProcessing = nil; submitted.videoProcessing = nil
    return current == submitted
  }
  public var reuseFingerprint: String {
    planningDigest([generationFingerprint, sourcePath, String(sourceIn)])
  }
  public var hasReviewedReusedTake: Bool {
    !sourcePath.isEmpty && reviewedTakeFingerprint == reuseFingerprint
  }
  public var generationFingerprint: String {
    var c = self
    c.reviewedTakeFingerprint = nil
    c.rippleDraft = nil
    c.rippleTakes = nil
    c.motionFidelity = nil
    c.videoProcessing = nil
    c.savedNativeGenerations = nil
    c.lastLocalEngine = nil
    c.motionResult = nil
    c.motionRecipeID = nil
    c.motionPrompt = nil
    c.sourcePath = ""
    c.sourceIn = 0
    c.versions = []
    c.renderedSignature = ""
    c.validatedSignature = ""
    c.name = ""
    c.transition = "cut"
    c.transitionDuration = 0
    c.volume = 1
    c.sourcePan = nil
    c.settingsOverride = nil
    c.depthDirectory = ""
    c.motionDirectory = ""
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    return SHA256.hash(data: (try? encoder.encode(c)) ?? Data()).map { String(format: "%02x", $0) }
      .joined()
  }
}
