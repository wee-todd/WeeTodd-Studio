import InferenceContracts
import Foundation

public enum GenerationProvider: String, CaseIterable, Identifiable {
  case local, drawThings
  public var id: String { rawValue }
  public var label: String { self == .local ? "WeeTodd (local)" : "Draw Things" }
}

extension Clip {
  public var reviewUsesSourceVideo: Bool {
    [.ltx23, .ltx25].contains(engine) && continuityMode == "motion"
  }
  public var reviewUsesContinuityFrame: Bool {
    engine != .drawThings && engine != .movie && continuityMode == "frame"
  }
  public var reviewAttachments: [Attachment] {
    attachments.filter {
      !($0.role == .first && reviewUsesContinuityFrame)
        && ($0.role != .lora || (engine != .drawThings && $0.isEnabled))
    }
  }
  public var reviewMediaCount: Int {
    return reviewAttachments.filter { $0.role != .lora }.count
      + (reviewUsesContinuityFrame || reviewUsesSourceVideo ? 1 : 0)
  }
  public var reviewLoRACount: Int {
    engine == .drawThings ? drawThings?.loras.filter(\.isEnabled).count ?? 0
      : reviewAttachments.filter { $0.role == .lora }.count
  }

  public mutating func selectAutomaticModelComponents() {
    let task = inferredTask
    profileID = "auto"
    if generationSelection == nil { generationSelection = GenerationSelection(task: task) }
  }

  public var generationProvider: GenerationProvider { engine == .drawThings ? .drawThings : .local }

  public mutating func selectGenerationProvider(_ provider: GenerationProvider) {
    guard provider != generationProvider else { return }
    if provider == .drawThings {
      selectGenerationEngine(.drawThings)
    } else {
      selectLocalModel([Engine.h3, .ltx23, .ltx25].contains(lastLocalEngine ?? .movie)
        ? lastLocalEngine! : .ltx25)
    }
  }

  public mutating func selectLocalModel(_ model: Engine) {
    guard [.h3, .ltx23, .ltx25].contains(model), model != engine else { return }
    let hasSavedSettings = savedNativeGenerations?[model.rawValue] != nil
    var media = self
    media.generationSelection = nil
    let task = media.inferredTask
    selectGenerationEngine(model)
    if !hasSavedSettings {
      generationSelection = model == .ltx25
        ? LTX25GenerationConfig.distilled.appliedSelection(task: task) : GenerationSelection(task: task)
    }
  }

  public mutating func selectGenerationPreset(_ preset: GenerationPreset) {
    generationSelection = GenerationSelection(task: inferredTask, preset: preset)
  }

  public mutating func selectGenerationTask(_ task: String) {
    if generationSelection == nil { generationSelection = GenerationSelection() }
    generationSelection?.task = task
  }

  public mutating func selectGenerationEngine(_ target: Engine) {
    guard target != engine else { return }
    if [.h3, .ltx23, .ltx25].contains(engine) {
      lastLocalEngine = engine
      if savedNativeGenerations == nil { savedNativeGenerations = [:] }
      savedNativeGenerations?[engine.rawValue] = SavedNativeGenerationSettings(
        profileID: profileID, selection: generationSelection)
    }
    engine = target
    if let saved = savedNativeGenerations?[target.rawValue] {
      profileID = saved.profileID
      generationSelection = saved.selection
    } else {
      profileID = "auto"
      generationSelection = target == .drawThings || target == .movie ? nil : GenerationSelection()
    }
  }
}

/// Inactive native settings survive a backend round trip without affecting the current render.
public struct SavedNativeGenerationSettings: Codable, Equatable {
  public var profileID: String
  public var selection: GenerationSelection?
}

public enum GenerationPreset: String, Codable, CaseIterable, Identifiable {
  case balanced, speed, lowMemory, custom
  public var id: String { rawValue }
  public var label: String {
    switch self {
    case .balanced: return "Balanced"
    case .speed: return "Speed"
    case .lowMemory: return "Low memory"
    case .custom: return "Custom"
    }
  }
}

public enum NativeH3SamplingMethod: String, Codable, CaseIterable, Identifiable {
  case euler, resMultistep = "res_multistep", pikaFlex = "pika_flex"
  public var id: String { rawValue }
  public var label: String { self == .euler ? "Euler" : self == .pikaFlex ? "Pika Flex · 6 evaluations" : "Res multistep (experimental)" }
}

public enum LTX25GuidanceMode: String, Codable, CaseIterable, Identifiable {
  case guided, guidedHQ = "guided_hq"
  public var id: String { rawValue }
  public var label: String { self == .guided ? "Production guided (experimental)" : "HQ guided (experimental)" }
}

/// Explicit experimental intent; absent on every existing distilled clip.
public struct LTX25GuidanceSettings: Codable, Equatable {
  public var mode: LTX25GuidanceMode
  public var experimentalEnabled: Bool
  public var audioCFG: Double?
  public var stgScale: Double?
  public var videoRescale: Double?
  public var audioRescale: Double?
  public var modalityScale: Double?
  public var stgBlocks: [Int]?
  /// Nil inherits profile timing; an empty array explicitly selects adaptive timing.
  public var sigmas: [Double]?
  public init(mode: LTX25GuidanceMode, experimentalEnabled: Bool = false) {
    self.mode = mode; self.experimentalEnabled = experimentalEnabled
  }
}

/// Explicit user intent. Nil on older clips preserves their exact recipe behavior.
public struct LTX25KeyframeSettings:Codable,Equatable {
  public var generatedCount:Int
  public var experimentalEnabled:Bool
  public init(generatedCount:Int=0,experimentalEnabled:Bool=false) {
    self.generatedCount=generatedCount;self.experimentalEnabled=experimentalEnabled
  }
}

public enum LTX25SingleStageMethod:String,Codable,CaseIterable,Identifiable {
  case euler,ancestral="euler_ancestral",cfgpp="euler_ancestral_cfg_pp"
  public var id:String { rawValue }
  public var label:String { switch self {
    case .euler:return "Euler"
    case .ancestral:return "Euler ancestral"
    case .cfgpp:return "Euler ancestral CFG++"
  } }
}
public enum LTX25NegativeSchedule:String,Codable,CaseIterable,Identifiable {
  case full,balanced,speed
  public var id:String { rawValue }
  public var label:String { rawValue.capitalized }
  public var evaluationCount:Int { self == .full ? 15 : self == .balanced ? 12 : 10 }
}
public struct LTX25SingleStageSettings:Codable,Equatable {
  public var method:LTX25SingleStageMethod
  public var negativeSchedule:LTX25NegativeSchedule
  public var experimentalEnabled:Bool
  public init(method:LTX25SingleStageMethod = .ancestral,negativeSchedule:LTX25NegativeSchedule = .full,experimentalEnabled:Bool=false) {
    self.method=method;self.negativeSchedule=negativeSchedule;self.experimentalEnabled=experimentalEnabled
  }
}

/// Nil preserves the selected model profile, including older DFR recipes.
public struct LTX25DFRSettings: Codable, Equatable {
  public var enabled: Bool
  public var temporalRounds: Int
  public var detailingStrength: Double
  public var experimentalEnabled: Bool
  public init(enabled: Bool = true, temporalRounds: Int = 0,
    detailingStrength: Double = 0.5, experimentalEnabled: Bool = false) {
    self.enabled = enabled; self.temporalRounds = temporalRounds
    self.detailingStrength = detailingStrength; self.experimentalEnabled = experimentalEnabled
  }
  public func validate() throws {
    guard (0...2).contains(temporalRounds), detailingStrength.isFinite,
      detailingStrength > 0, detailingStrength <= 3, !enabled || experimentalEnabled else {
      throw StudioError.invalid("DFR requires experimental opt-in, zero to two temporal rounds and detailing strength above zero through 3.")
    }
  }
}

/// Dense remains the behavior of older saved selections and recipes.
public enum NativeH3AttentionPolicy: String, Codable, CaseIterable, Identifiable {
  case dense
  case solExperimental = "sol_experimental"
  public var id: String { rawValue }
  public var label: String { self == .dense ? "Dense" : "Sol · approximate / experimental" }
  public static func resolved(selection: Self?, recipeValue: String?) -> Self {
    selection ?? recipeValue.flatMap(Self.init(rawValue:)) ?? .dense
  }
}

public enum NativeH3VideoDecodePrecision: String, Codable, CaseIterable, Identifiable {
  case float32, float16
  public var id: String { rawValue }
  public var label: String { self == .float32 ? "FP32" : "FP16 · experimental" }
  public static func resolved(selection: Self?, recipeValue: String?) -> Self {
    selection ?? recipeValue.flatMap(Self.init(rawValue:)) ?? .float32
  }
}

/// Explicit user intent. Nil on older clips preserves their exact recipe behavior.
public struct GenerationSelection: Codable, Equatable {
  public var task: String
  public var preset: GenerationPreset
  public var steps: Int?
  public var refinementSteps: Int?
  public var cfg: Double?
  public var shift: Double?
  public var memoryPolicy: String?
  public var projectionBackend: String?
  public var transformerBackend: String?
  public var h3SamplingMethod: NativeH3SamplingMethod?
  public var h3VideoDecodePrecision: NativeH3VideoDecodePrecision?
  public var h3AttentionPolicy: NativeH3AttentionPolicy?
  public var h3TransformerWeightCacheGB:Int?
  public var h3Reference:H3ReferenceSettings?
  public var h3PlatoEncoder: H3PlatoEncoderLinks?
  public var h3Joint:H3JointSettings?
  public var h3MotionFidelity:H3MotionFidelitySettings?
  public var ltx25DiffusionVAE:LTX25DiffusionVAESettings?
  public var ltx25Guidance: LTX25GuidanceSettings?
  public var ltx25ConfigID: String?
  public var ltx25ConfigName: String?
  public var ltx25AdapterBinding: LTX25AdapterBinding?
  public var ltx25AutomaticDuration: LTX25AutomaticDurationSettings?
  public var ltx25Keyframes:LTX25KeyframeSettings?
  public var ltx25SingleStage:LTX25SingleStageSettings?
  public var ltx25DFR:LTX25DFRSettings?
  public var ltx25MovieUpscale:LTX25MovieUpscaleSettings?
  public var movieUpscaleMethod: MovieUpscaleMethod?
  public var reCaVSRSettings: ReCaVSRSettings?
  public var relayVSRScale: NativeRelayVSRScale?
  public init(task: String = "t2v", preset: GenerationPreset = .balanced) {
    self.task = task
    self.preset = preset
  }
  public var isModified: Bool {
    steps != nil || refinementSteps != nil || cfg != nil || shift != nil
      || memoryPolicy != nil || projectionBackend != nil || transformerBackend != nil
      || ltx25AdapterBinding != nil || reCaVSRSettings != nil || relayVSRScale != nil
      || ltx25DiffusionVAE != nil || h3SamplingMethod != nil || h3VideoDecodePrecision != nil || h3AttentionPolicy != nil || h3TransformerWeightCacheGB != nil || h3Reference != nil || h3PlatoEncoder != nil || h3Joint != nil || h3MotionFidelity != nil || ltx25Guidance != nil || ltx25AutomaticDuration != nil || ltx25Keyframes != nil || ltx25SingleStage != nil || ltx25DFR != nil || ltx25MovieUpscale != nil
  }
  public mutating func resetOverrides() {
    ltx25ConfigID = nil; ltx25ConfigName = nil
    ltx25AdapterBinding = nil
    reCaVSRSettings = nil
    relayVSRScale = nil
    steps = nil; refinementSteps = nil; cfg = nil; shift = nil
    memoryPolicy = nil; projectionBackend = nil; transformerBackend = nil
    h3PlatoEncoder = nil
    h3Reference=nil;h3Joint=nil;h3MotionFidelity=nil
    h3SamplingMethod = nil; h3VideoDecodePrecision = nil; h3AttentionPolicy = nil; h3TransformerWeightCacheGB = nil; ltx25Guidance = nil; ltx25AutomaticDuration = nil
    ltx25DiffusionVAE=nil
    ltx25Keyframes = nil;ltx25SingleStage = nil;ltx25DFR = nil;ltx25MovieUpscale = nil
  }
  public static func taskLabel(_ task: String) -> String {
    switch task {
    case "t2v": return "Text to video"
    case "i2v": return "Image to video"
    case "fflf": return "First and last frames"
    case "ref2va": return "Reference video"
    case "a2v": return "Audio-driven video"
    case "control": return "Controlled video"
    case "extension": return "Video extension"
    case "video_upscale": return "Source movie upscale"
    default: return task
    }
  }
}

public struct GenerationControls: Codable, Equatable {
  public var evaluations: Int?
  public var refinementSteps: Int?
  public var cfg: Double?
  public var shift: Double?
  public var stepsEditable: Bool
  public var refinementStepsEditable: Bool
  public var cfgEditable: Bool
  public var shiftEditable: Bool
  public var stepsExplanation: String
  public var cfgExplanation: String
  public var shiftExplanation: String
}
public struct GenerationDescriptor: Codable, Equatable {
  public struct Preset: Codable, Equatable, Identifiable {
    public var id: String
    public var name: String
    public var description: String
  }
  public var supportedTasks: [String]
  public var controls: GenerationControls
  public var presets: [Preset]
  public var referenceFamily: String? = nil
  public var pipelineMode: String? = nil
  public var frameRate: Double? = nil
  public var samplingMethod: String? = nil
  public var videoDecodePrecision: String? = nil
  public var videoDecodePrecisionEditable: Bool? = nil
  public var attentionPolicy: String? = nil
  public var attentionPolicyEditable: Bool? = nil
  public var transformerWeightCacheGB:Int? = nil
  public var transformerWeightCacheEditable:Bool? = nil
  public var vdn: Bool? = nil
  public var h3PlatoEncoder: H3PlatoEncoderLinks? = nil
  public var fasth3: Bool? = nil
  public var fasth3Omni: Bool? = nil
  public var dfrEnabled: Bool? = nil
  public var dfrTemporalAvailable: Bool? = nil
  public var dfrTemporalRounds: Int? = nil
  public var dfrDetailingStrength: Double? = nil
  public var singleStageEnabled: Bool? = nil

  /// Present the validated recipe rather than assuming the ordinary distilled schedule.
  public var ltx25ExecutionSummary: String {
    if dfrEnabled == true { return "DFR refinement" }
    if let pipelineMode, pipelineMode != "distilled" { return "experimental Dev guidance" }
    if singleStageEnabled == true || controls.refinementSteps == 0 {
      return controls.evaluations.map { "single-stage · \($0) evaluations" } ?? "single-stage sampling"
    }
    if let first = controls.evaluations, let second = controls.refinementSteps {
      return "two-stage · \(first) + \(second) evaluations"
    }
    return "sampling settings pending"
  }
}

public struct AccelerationSettings: Codable, Equatable {
  public var h3MemoryPolicy: String = "automatic"
  public var h3ProjectionBackend: String = "auto"
  public init() {}
}

extension GenerationSelection {
  /// Asset records can be relinked or reclassified without changing the clip's attachments.
  public static func assetFingerprint(for clip: Clip, assets: [MediaAsset]) -> String {
    let referenced = Set(clip.attachments.map(\.assetID))
    let records = assets.filter { referenced.contains($0.id) }
      .sorted { $0.id.uuidString < $1.id.uuidString }
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    return ((try? encoder.encode(records)) ?? Data()).base64EncodedString()
  }
}

extension AccelerationSettings {
  public static func memoryPolicyLabel(_ policy: String) -> String {
    switch policy {
    case "automatic": return "Automatic"
    case "recipe": return "Recipe default"
    case "paged": return "Paged · lower memory"
    case "pagedNormal": return "Paged · larger workspace"
    case "resident": return "Resident · experimental high RAM"
    default: return policy
    }
  }
}
