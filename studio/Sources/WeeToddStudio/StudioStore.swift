import AVFoundation
import AppKit
import Combine
import Foundation
import StudioCore
import ImageLayout
import InferenceContracts
import UniformTypeIdentifiers

struct RuntimeSettings: Codable {
  var root: String
  var pythonPath: String
  var profilesDirectory: String
  var ffmpegPath = ""
  var ffprobePath = ""
  var rifePath = ""
  var rifeWeights = ""
  var metalPath = ""
  var captionModelDirectory: String?
  var presentationHelperPath: String?
  var drawThingsHelperPath: String?
  var ltx25WorkerPath: String?
  var relayVSRWorkerPath: String?
  var relayVSRModelDirectory: String?
  var reCaVSRWorkerPath: String?
  var reCaVSRModelDirectory: String?
  var nativeLTX25Enabled: Bool?
  var usesNativeLTX25: Bool { nativeLTX25Enabled ?? true }
  var ltx25PreviewDecoder: String?
  var ltx25PreviewCheckpoint: String?
  var ltx25PreviewWideCheckpoint: String?
  var h3WorkerPath: String?
  var drama3WorkerPath: String?
  var mossWorkerPath: String?
  var nativeH3Enabled: Bool?
  var usesNativeH3: Bool { nativeH3Enabled ?? true }
  var acceleration: AccelerationSettings?
  var loraFolders: [LoRAFolder]?
  var automaticallyDiscoverLoRAs: Bool?
  var voiceModels: VoiceModelSettings?
  var musicModels: MusicModelSettings?
  var rippleAdapterPath: String?
  var rippleProfileID: String?
  var nativeRippleEnabled: Bool?
  var generationSettings: Self {
    var value = self
    // Freeze the resolved backend in execution identity while keeping an
    // absent saved preference distinct from an explicit legacy opt-out.
    value.nativeH3Enabled = usesNativeH3
    value.nativeLTX25Enabled = usesNativeLTX25
    // Preview decoding affects display only, not the prepared render identity.
    value.ltx25PreviewDecoder = nil
    value.ltx25PreviewCheckpoint = nil
    value.ltx25PreviewWideCheckpoint = nil
    value.loraFolders = nil
    value.automaticallyDiscoverLoRAs = nil
    value.voiceModels = nil
    value.musicModels = nil
    value.rippleAdapterPath = nil
    value.rippleProfileID = nil
    value.relayVSRWorkerPath = nil
    value.relayVSRModelDirectory = nil
    value.reCaVSRWorkerPath = nil
    value.reCaVSRModelDirectory = nil
    return value
  }

  static func restoring(_ data: Data?, defaults: Self) -> Self {
    var value = data.flatMap { try? JSONDecoder().decode(Self.self, from: $0) } ?? defaults
    if let bundled = defaults.ltx25WorkerPath { value.ltx25WorkerPath = bundled }
    if let bundled = defaults.reCaVSRWorkerPath { value.reCaVSRWorkerPath = bundled }
    if value.reCaVSRModelDirectory == nil { value.reCaVSRModelDirectory = defaults.reCaVSRModelDirectory }
    if let bundled = defaults.relayVSRWorkerPath { value.relayVSRWorkerPath = bundled }
    if value.relayVSRModelDirectory == nil { value.relayVSRModelDirectory = defaults.relayVSRModelDirectory }
    if let bundled = defaults.h3WorkerPath { value.h3WorkerPath = bundled }
    if let bundled = defaults.drama3WorkerPath { value.drama3WorkerPath = bundled }
    if let bundled = defaults.mossWorkerPath { value.mossWorkerPath = bundled }
    value.presentationHelperPath = defaults.presentationHelperPath
    let savedHelper = value.drawThingsHelperPath?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    if !FileManager.default.isExecutableFile(atPath: savedHelper) {
      let bundledHelper = defaults.drawThingsHelperPath?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
      value.drawThingsHelperPath = FileManager.default.isExecutableFile(atPath: bundledHelper) ? bundledHelper : nil
    }
    return value
  }

  static func defaults() -> Self {
    let root =
      ProcessInfo.processInfo.environment["WEETODD_ROOT"] ?? Bundle.main.object(
        forInfoDictionaryKey: "WeeToddRuntimeRoot") as? String ?? ""
    let support = StudioStore.supportDirectory
    var value = Self(
      root: root, pythonPath: root.isEmpty ? "" : root + "/.venv/bin/python",
      profilesDirectory: support.appendingPathComponent("Profiles").path)
    value.metalPath =
      Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/StudioMetal").path
    value.presentationHelperPath = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddCLI").path
    let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddDrawThings").path
    if FileManager.default.isExecutableFile(atPath: helper) { value.drawThingsHelperPath = helper }
    let ltx = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddLTXWorker").path
    if FileManager.default.isExecutableFile(atPath: ltx) { value.ltx25WorkerPath = ltx }
    let reca = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddReCaVSR").path
    if FileManager.default.isExecutableFile(atPath: reca) { value.reCaVSRWorkerPath = reca }
    value.reCaVSRModelDirectory = ProcessInfo.processInfo.environment["WEETODD_RECAVSR_MODELS"] ?? NativeReCaVSRPreparation.discoverModels()
    let relay = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddRelayVSR").path
    if FileManager.default.isExecutableFile(atPath: relay) { value.relayVSRWorkerPath = relay }
    value.relayVSRModelDirectory = ProcessInfo.processInfo.environment["WEETODD_RELAYVSR_MODELS"]
      ?? NativeRelayVSRPreparation.discoverModels()
    let h3 = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddH3MLXWorker").path
    if FileManager.default.isExecutableFile(atPath: h3) { value.h3WorkerPath = h3 }
    let drama = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/WeeToddDrama3Worker").path
    if FileManager.default.isExecutableFile(atPath: drama) { value.drama3WorkerPath = drama }
    let moss = Bundle.main.bundleURL.appendingPathComponent("Contents/Resources/MOSSNative/WeeToddMOSSImageWorker").path
    if FileManager.default.isExecutableFile(atPath: moss) { value.mossWorkerPath = moss }
    return value
  }
}
struct ModelProfile: Identifiable, Codable {
  var id: String
  var name: String
  var engine: String
  var task: String
  var generation: GenerationDescriptor?
}

struct BridgeResponseBuffer {
  private(set) var data = Data()
  private let maximum: Int
  private let retained: Int
  init(workflow: Bool) {
    // A complete workflow checkpoint plus its success envelope must survive any
    // trimming of earlier progress lines, including a trim mid-response.
    maximum = workflow ? WorkflowCheckpoint.maximumBytes + 1024 * 1024 : 2_000_000
    retained = workflow ? WorkflowCheckpoint.maximumBytes + 64 * 1024 : 1_000_000
  }
  mutating func append(_ part: Data) {
    if part.count > maximum - data.count {
      // Trim before appending so one unusually large pipe read cannot grow the
      // retained buffer beyond its bound. Preserve the same rolling-tail contract.
      if part.count >= retained {
        data = Data(part.suffix(retained))
      } else {
        data = Data(data.suffix(retained - part.count))
        data.append(part)
      }
    } else {
      data.append(part)
    }
  }
}

@MainActor final class Bridge: ObservableObject {
  @Published var busy = false
  @Published var log = ""
  @Published var message = "Ready"
  @Published var fraction: Double = 0
  @Published var startedAt: Date?
  @Published var lastOutputAt: Date?
  @Published var livePreview: BridgeProgressEvent?
  @Published var workerEventsPath: String?
  @Published var workerEventsTruncated = false
  @Published var workerEventsArchiveError: String?
  typealias Invocation = @MainActor (String, RuntimeSettings, [String: Any], URL?) async throws -> [String: Any]
  private let invocation: Invocation?
  init(invocation: Invocation? = nil) { self.invocation = invocation }
  func independent() -> Bridge { Bridge(invocation: invocation) }
  private var process: Process?
  private var speechInput:FileHandle?
  let speechPlayback=NativeSpeechPlayback()
  @Published var acceptsSpeechText=false
  @Published var speechTextPending=false
  @Published var speechTextAcceptedRevision=0
  private var speechTextSequence=0
  func appendSpeechText(_ text:String) throws {
    guard acceptsSpeechText,!speechTextPending,let speechInput else {throw StudioError.invalid("Start a live text generation first.")}
    guard !text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty,text.utf8.count<=32000 else {throw StudioError.invalid("Append between 1 and 32,000 bytes of text.")}
    speechTextSequence+=1
    var data=try JSONSerialization.data(withJSONObject:["op":"append","text":text,"sequence":speechTextSequence]);data.append(10);try speechInput.write(contentsOf:data);speechTextPending=true
  }
  func finishSpeechText() {guard let speechInput else{return};try? speechInput.write(contentsOf:Data("{\"op\":\"finish\"}\n".utf8));try? speechInput.close();self.speechInput=nil;acceptsSpeechText=false;speechTextPending=false}
  private var preparationTask: Task<Data, Error>?
  private var cancellationRequested = false
  func cancel() {
    cancellationRequested = true
    finishSpeechText();speechPlayback.stop()
    message = "Cancelling and releasing render resources…"
    preparationTask?.cancel()
    process?.interrupt()
    let cancelledProcess = process
    DispatchQueue.main.asyncAfter(deadline: .now() + 15) { [weak self] in
      guard let self, let cancelledProcess, self.process === cancelledProcess,
        self.cancellationRequested, cancelledProcess.isRunning else { return }
      cancelledProcess.terminate()
      DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
        guard let self, self.process === cancelledProcess, self.cancellationRequested,
          cancelledProcess.isRunning else { return }
        kill(cancelledProcess.processIdentifier, SIGKILL)
      }
    }
  }
  func invoke(
    _ command: String, runtime: RuntimeSettings, payload: [String: Any], output: URL? = nil
  ) async throws -> [String: Any] {
    guard !busy else {
      throw StudioError.invalid("Another job is active. Wait or cancel it first.")
    }
    if let invocation {
      busy = true
      defer { busy = false }
      return try await invocation(command, runtime, payload, output)
    }
    if (runtime.nativeRippleEnabled == true || runtime.usesNativeLTX25),
      ["ripple-inspect", "ripple-frame"].contains(command) {
      busy = true; cancellationRequested = false; startedAt = Date(); fraction = 0
      message = "Inspecting Ripple source in Swift…"; log = ""; livePreview = nil
      defer { busy = false; preparationTask = nil }
      guard let ripple = payload["ripple"] as? [String: Any] else {
        throw StudioError.invalid("A Ripple source request is required.")
      }
      let job = Task.detached(priority: .userInitiated) {
        try Task.checkCancellation()
        let result: [String: Any]
        if command == "ripple-inspect" { result = try await NativeRippleMedia.inspect(ripple) }
        else {
          guard let output else { throw StudioError.invalid("Ripple extraction requires a destination.") }
          result = try await NativeRippleMedia.extractFrame(ripple, into: output)
        }
        return try JSONSerialization.data(withJSONObject: result)
      }
      preparationTask = job
      let bytes = try await withTaskCancellationHandler(operation: { try await job.value }, onCancel: { job.cancel() })
      guard !cancellationRequested else { throw CancellationError() }
      fraction = 1; message = "Ripple source ready"
      return try JSONSerialization.jsonObject(with: bytes) as! [String: Any]
    }
    let nativeH3Preparation = ["h3-native-catalog", "h3-native-describe", "h3-native-prepare"].contains(command)
    let nativeRelayPreparation = ["relay-native-describe", "relay-native-prepare", "recavsr-native-describe", "recavsr-native-prepare"].contains(command)
    if nativeH3Preparation || nativeRelayPreparation || ["ltx-native-catalog", "ltx-native-describe", "ltx-native-prepare",
      "ripple-native-prepare"].contains(command) {
      busy = true; cancellationRequested = false; startedAt = Date(); fraction = 0
      message = command.hasPrefix("recavsr-") ? "Preparing ReCaVSR in Swift…" : nativeRelayPreparation ? "Preparing RelayVSR in Swift…"
        : nativeH3Preparation ? "Preparing H3 in Swift…" : "Preparing LTX in Swift…"
      log = ""; livePreview = nil
      defer { busy = false; preparationTask = nil }
      var body = payload; body["runtime"] = try runtime.object()
      let input = try JSONSerialization.data(withJSONObject: body)
      guard input.count <= 16 * 1024 * 1024 else { throw StudioError.invalid("Studio preparation request exceeds 16 MiB.") }
      let job = Task.detached(priority: .userInitiated) {
        try Task.checkCancellation()
        let request = try JSONSerialization.jsonObject(with: input) as! [String: Any]
        let result: [String: Any]
        switch command {
        case "h3-native-catalog":
          let settings = request["runtime"] as! [String: Any]
          result = ["profiles": try NativeH3Preparation.catalog(directory: settings["profilesDirectory"] as? String ?? "")]
        case "h3-native-describe": result = try NativeH3Preparation.describe(request: request)
        case "recavsr-native-describe": result = try NativeReCaVSRPreparation.describe(request: request)
        case "recavsr-native-prepare":
          guard let output else { throw StudioError.invalid("Preparation requires a job directory.") }
          result = try await NativeReCaVSRPreparation.prepare(request: request, destination: output)
        case "relay-native-describe": result = try NativeRelayVSRPreparation.describe(request: request)
        case "relay-native-prepare":
          guard let output else { throw StudioError.invalid("Preparation requires a job directory.") }
          result = try await NativeRelayVSRPreparation.prepare(request: request, destination: output)
        case "h3-native-prepare":
          guard let output else { throw StudioError.invalid("Preparation requires a job directory.") }
          result = try await NativeH3Preparation.prepareWithMedia(request: request, destination: output)
        case "ltx-native-catalog":
          let settings = request["runtime"] as! [String: Any]
          result = ["profiles": try NativeLTXPreparation.catalog(directory: settings["profilesDirectory"] as? String ?? "")]
        case "ltx-native-describe": result = try NativeLTXPreparation.describe(request: request)
        case "ripple-native-prepare":
          guard let output, let rawDraft = request["draft"],
            let takePath = request["takeOutput"] as? String else {
            throw StudioError.invalid("Ripple preparation needs a draft and take destination.")
          }
          let draft = try JSONDecoder().decode(RippleDraft.self,
            from: JSONSerialization.data(withJSONObject: rawDraft))
          result = try await NativeRipplePreparation.prepare(draft: draft,
            runtime: request["runtime"] as! [String: Any], into: output,
            output: URL(fileURLWithPath: takePath))
        default:
          guard let output else { throw StudioError.invalid("Preparation requires a job directory.") }
          result = try await NativeLTXPreparation.prepareWithMedia(request: request, destination: output)
        }
        try Task.checkCancellation()
        return try JSONSerialization.data(withJSONObject: result)
      }
      preparationTask = job
      let bytes = try await withTaskCancellationHandler(operation: { try await job.value }, onCancel: { job.cancel() })
      guard !cancellationRequested else { throw CancellationError() }
      fraction = 1; message = "Swift preparation complete"
      return try JSONSerialization.jsonObject(with: bytes) as! [String: Any]
    }
    let conversionVerb = ["ltx-native-preflight-transformer-conversion": "preflight-transformer-conversion",
      "ltx-native-convert-transformer": "convert-transformer"][command]
    let nativeDrama = ["drama3-render", "drama3-preflight", "drama3-stream", "drama3-supplement-head"].contains(command)
    let nativeLTX = ["ltx-native-render", "ltx-native-preflight"].contains(command) || conversionVerb != nil
    let nativeH3 = ["h3-native-render", "h3-native-preflight"].contains(command)
    let nativeReCa = ["recavsr-native-render", "recavsr-native-preflight"].contains(command)
    let nativeRelay = command == "relay-native-render"
    let mossConversion = command == "moss-native-convert"
    let mossAnalysis = command == "moss-layout-analyze"
    let nativeMOSS = ["moss-native-render", "moss-native-preflight"].contains(command) || mossConversion || mossAnalysis
    let nativeWorker = nativeLTX || nativeH3 || nativeDrama || nativeRelay || nativeReCa || nativeMOSS
    if nativeWorker {
      workerEventsPath = nil; workerEventsTruncated = false; workerEventsArchiveError = nil
    }
    if nativeWorker {
      let workerPath = nativeMOSS ? runtime.mossWorkerPath : nativeReCa ? runtime.reCaVSRWorkerPath : nativeRelay ? runtime.relayVSRWorkerPath : nativeDrama ? runtime.drama3WorkerPath : nativeH3 ? runtime.h3WorkerPath : runtime.ltx25WorkerPath
      let label = nativeMOSS ? "MOSS" : nativeReCa ? "ReCaVSR" : nativeRelay ? "RelayVSR" : nativeDrama ? "Drama 3" : nativeH3 ? "H3" : "LTX"
      guard let worker = workerPath, FileManager.default.isExecutableFile(atPath: worker), output != nil else {
        throw StudioError.invalid("The native \(label) worker is missing. Use a complete Studio build.")
      }
    } else {
      guard FileManager.default.isExecutableFile(atPath: runtime.pythonPath),
        FileManager.default.fileExists(atPath: runtime.root + "/scripts/studio_bridge.py")
      else {
        throw StudioError.invalid(
          "Select the WeeTodd repository and its Python environment in Runtime Settings.")
      }
    }
    busy = true
    cancellationRequested = false
    startedAt = Date()
    lastOutputAt = startedAt
    fraction = 0
    log = ""
    livePreview = nil
    let previewFile = ["ltx-native-render", "h3-native-render"].contains(command) ? output?.appendingPathExtension("preview.png")
      : (["dt-generate-image", "image-generate"].contains(command) ? output?.appendingPathComponent("live-preview.png") : nil)
    defer {
      busy = false; process = nil; livePreview = nil
      if let previewFile { try? FileManager.default.removeItem(at: previewFile) }
      if nativeRelay || nativeReCa, let output,
        !FileManager.default.fileExists(atPath: output.appendingPathComponent("video.mov").path) {
        try? FileManager.default.removeItem(at: output)
      }
    }
    var env = ProcessInfo.processInfo.environment
    if command == "setup-download" {
      message = "Checking macOS Keychain — respond to its permission dialog if shown…"
      let token = try await BackgroundCredential.read { try ModelDownloadToken.read() }
      env = try ModelDownloadToken.environment(env, savedToken: token)
    }
    if command.hasPrefix("dt-"), let connection = payload["connection"] as? [String: Any],
      let reference = connection["credentialRef"] as? String {
      message = "Checking macOS Keychain — respond to its permission dialog if shown…"
      if let secret = try await BackgroundCredential.read(using: { try DrawThingsCredential.read(reference) }) {
        env["WEETODD_DT_CREDENTIAL"] = secret
      }
    }
    guard !cancellationRequested else { throw CancellationError() }
    env["PYTHONUNBUFFERED"] = "1"
    let input = StudioStore.supportDirectory.appendingPathComponent(
      "Requests/\(UUID().uuidString).json")
    try FileManager.default.createDirectory(
      at: input.deletingLastPathComponent(), withIntermediateDirectories: true)
    var body = payload
    if let conversionVerb {
      body = try NativeTransformerConversion.request(source: payload["source_path"] as? String ?? "",
        destination: output!, sourceIdentity: payload["source_identity"] as? [String: Any],
        requiresIdentity: conversionVerb == "convert-transformer")
      guard NSDictionary(dictionary: body).isEqual(to: payload) else {
        throw StudioError.invalid("Native transformer conversion transport differs from its validated request.")
      }
    } else if nativeDrama {
      body = payload
    } else if mossAnalysis {
      guard let source = payload["recipePath"] as? String else { throw StudioError.invalid("Prepare the image analysis request first.") }
      let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: source)); defer { try? file.close() }
      let bytes = try file.read(upToCount: 2 * 1024 * 1024 + 1) ?? Data()
      guard bytes.count <= 2 * 1024 * 1024, let root = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
        root["schema"] as? String == "weetodd-moss-layout-request-v1" else { throw StudioError.invalid("Invalid image analysis request.") }
      body = root; body["outputDirectory"] = output!.path
    } else if nativeMOSS && !mossConversion {
      guard let path = payload["recipePath"] as? String else { throw StudioError.invalid("Prepare the MOSS request first.") }
      let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
      defer { try? file.close() }
      let bytes = try file.read(upToCount: 2 * 1024 * 1024 + 1) ?? Data()
      guard bytes.count <= 2 * 1024 * 1024, let root = try JSONSerialization.jsonObject(with: bytes) as? [String: Any],
        root["schema"] as? String == "weetodd-moss-image-request-v1" else { throw StudioError.invalid("Invalid MOSS request.") }
      body = root; body["outputPath"] = output!.appendingPathComponent("image.png").path
    } else if mossConversion {
      guard let source = payload["source"] as? String, source.hasPrefix("/"),
        let bits = payload["bits"] as? Int, [4, 8].contains(bits), payload["component"] as? String == "transformer" else { throw StudioError.invalid("Choose official MOSS source weights and affine Q8 or Q4.") }
    } else if nativeLTX || nativeH3 {
      body = try nativeH3
        ? NativeVideoJobRequest.h3(payload: payload, runtime: runtime, output: output!)
        : NativeVideoJobRequest.ltx(payload: payload, runtime: runtime, output: output!)
    } else {
      body["runtime"] = try runtime.object()
    }
    try JSONSerialization.data(withJSONObject: body, options: [.prettyPrinted, .sortedKeys]).write(
      to: input, options: .atomic)
    defer { try? FileManager.default.removeItem(at: input) }
    // Create the archive before launching weighted work, outside its atomic output.
    let archive = try nativeWorker
      ? NativeWorkerEventArchive(output: output!, jobID: body["jobID"] as? String ?? UUID().uuidString) : nil
    if let archive { workerEventsPath = archive.url.path }
    defer { archive?.finish() }
    busy = true
    startedAt = Date()
    lastOutputAt = startedAt
    fraction = 0
    message = nativeReCa ? "Upscaling with ReCaVSR…" : nativeRelay ? "Upscaling with RelayVSR…" : command.capitalized + "…"
    log = ""
    let task = Process()
    if nativeReCa, let output, let worker = runtime.reCaVSRWorkerPath, let recipePath = payload["recipePath"] as? String {
      try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
      task.executableURL = URL(fileURLWithPath: worker)
      task.arguments = try NativeReCaVSRPreparation.arguments(recipePath: recipePath, worker: worker,
        output: output.appendingPathComponent("video.mov"))
      if command == "recavsr-native-preflight" { task.arguments!.append("--preflight") }
    } else if nativeReCa { throw StudioError.invalid("Prepare the ReCaVSR clip before rendering.") }
    else if nativeRelay, let output, let worker = runtime.relayVSRWorkerPath,
      let recipePath = payload["recipePath"] as? String {
      try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
      task.executableURL = URL(fileURLWithPath: worker)
      task.arguments = try NativeRelayVSRPreparation.arguments(recipePath: recipePath, worker: worker,
        output: output.appendingPathComponent("video.mov"))
    } else if nativeRelay {
      throw StudioError.invalid("Prepare the RelayVSR clip before rendering.")
    } else {
      task.executableURL = URL(fileURLWithPath: nativeMOSS ? runtime.mossWorkerPath! : nativeDrama ? runtime.drama3WorkerPath! : nativeH3 ? runtime.h3WorkerPath! : nativeLTX ? runtime.ltx25WorkerPath! : runtime.pythonPath)
      if mossConversion {
        task.arguments = ["convert-model", "--input", payload["source"] as! String, "--output", output!.path,
          "--component", "transformer", "--bits", String(payload["bits"] as! Int)]
      } else {
      task.arguments = nativeWorker ? [mossAnalysis ? "analyze-layout" : conversionVerb ?? (command == "drama3-supplement-head" ? "supplement-head" : command == "drama3-stream" ? "stream-text" : command.hasSuffix("render") ? "render" : "preflight"), "--request", input.path]
        : [runtime.root + "/scripts/studio_bridge.py", command, "--request", input.path]
      if let output { task.arguments! += ["--output", output.path] }
      }
    }
    task.currentDirectoryURL = nativeWorker ? input.deletingLastPathComponent() : URL(fileURLWithPath: runtime.root)
    task.environment = env
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = pipe
    if command == "drama3-stream" {let input=Pipe();task.standardInput=input;speechInput=input.fileHandleForWriting;acceptsSpeechText=true}
    if nativeDrama {speechPlayback.start()}
    process = task
    do { try task.run() } catch {
      busy = false
      process = nil
      throw error
    }
    defer {
      busy = false
      process = nil
      finishSpeechText()
      if cancellationRequested {speechPlayback.stop()}
      try? FileManager.default.removeItem(at: input)
    }
    let response: [String: Any] = try await withCheckedThrowingContinuation { continuation in
      DispatchQueue.global(qos: .userInitiated).async {
        var responseBuffer = BridgeResponseBuffer(workflow: command.hasPrefix("workflow-"))
        var progressStream = BridgeProgressStream()
        while true {
          let part = pipe.fileHandleForReading.availableData
          if part.isEmpty { break }
          archive?.append(part)
          responseBuffer.append(part)
          let text = String(decoding: part, as: UTF8.self)
          let events = progressStream.append(part)
          let archiveTruncated = archive?.truncated ?? false, archiveError = archive?.errorMessage
          DispatchQueue.main.async {
            guard self.process === task else { return }
            self.log = String((self.log + text).suffix(30000))
            self.lastOutputAt = Date()
            if archive != nil {
              self.workerEventsTruncated = archiveTruncated; self.workerEventsArchiveError = archiveError
            }
            for event in events {
              self.message = event.message
              if event.inputSequence==self.speechTextSequence,let accepted=event.inputAccepted {self.speechTextPending=false;if accepted {self.speechTextAcceptedRevision+=1}}
              self.fraction = event.fraction ?? self.fraction
              if nativeDrama,let output,let audio=event.audioPreviewPath,!self.cancellationRequested {self.speechPlayback.enqueue(audio,output:output)}
              if let previewFile, event.previewPath == previewFile.path,
                let revision = event.previewRevision, revision > (self.livePreview?.previewRevision ?? 0),
                !self.cancellationRequested {
                self.livePreview = event
              }
            }
          }
        }
        task.waitUntilExit()
        archive?.finish()
        let archiveTruncated = archive?.truncated ?? false, archiveError = archive?.errorMessage
        let lines = String(decoding: responseBuffer.data, as: UTF8.self).split(separator: "\n")
        let last = lines.reversed().compactMap { line -> [String: Any]? in
          guard let data = String(line).data(using: .utf8),
            let d = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            d["status"] != nil
          else { return nil }
          return d
        }.first
        let failure = StudioError.invalid(last?["error"] as? String
          ?? (last?["status"] as? String == "cancelled" ? "Job cancelled." : "The job failed. Open the log for details."))
        if let archive {
          DispatchQueue.main.async {
            self.workerEventsTruncated = archiveTruncated; self.workerEventsArchiveError = archiveError
            if nativeMOSS && self.cancellationRequested {
              self.message = "Cancelled"
              continuation.resume(throwing: CancellationError())
              return
            }
            if task.terminationStatus == 0, var result = last?["result"] as? [String: Any] {
              result["workerEventsPath"] = archive.url.path
              result["workerEventsTruncated"] = archiveTruncated
              if let archiveError { result["workerEventsArchiveError"] = archiveError }
              continuation.resume(returning: result)
            } else { continuation.resume(throwing: failure) }
          }
        } else {
          // Preserve the Python host's existing response path.
          if task.terminationStatus == 0, let result = last?["result"] as? [String: Any] {
            continuation.resume(returning: result)
          } else { continuation.resume(throwing: failure) }
        }
      }
    }
    if (nativeRelay || nativeReCa) && cancellationRequested { throw CancellationError() }
    message = "Ready"
    fraction = 1
    return response
  }
}
extension Encodable {
  func object() throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: JSONEncoder().encode(self)) as! [String: Any]
  }
}

@MainActor final class StudioStore: ObservableObject {
  nonisolated static var supportDirectory: URL {
    if let override = ProcessInfo.processInfo.environment["WEETODD_STUDIO_DATA"] {
      return URL(fileURLWithPath: override)
    }
    return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("WeeTodd Studio")
  }
  @Published var project = StudioProject()
  @Published var globalAssets: [MediaAsset] = []
  @Published var loraGroups: [LoRAGroup] = []
  @Published var loraPromptLibrary: [String: LoRAPromptMetadata] = [:]
  @Published var h3TwoStageModels = H3TwoStageModelLinks()
  @Published var h3ImageVAEPath = ""
  var preparedH3Image: PreparedH3Image?
  var preparedMOSSImage: PreparedMOSSImage?
  var discoverMOSSFolders: @Sendable (MOSSModelQuery, MOSSModelLinks, [URL]) -> MOSSModelLinks = MOSSModelDiscovery.discover
  @Published var mossModelLinks = MOSSModelLinks()
  @Published var generationLibrary = GenerationLibrarySnapshot()
  @Published var generationLibraryBusy = false
  @Published var generationLibraryError: String?
  @Published var showGenerationLibrary = false
  var generationLibraryIndex = GenerationLibraryIndex()
  var generationLibraryAttempt = UUID()
  var generationLibraryRefreshTask: Task<Void, Never>?
  var generationLibraryRefreshRequested = false
  var generationLibraryWritable = true
  var imagePresetUndo: ImagePresetUndo?
  var restorationPresetUndo: RestorationPresetUndo?
  @Published var generationPresets = GenerationPresetLibrary()
  @Published var generationPresetError: String?
  var generationPresetsWritable = true
  var generationPresetStorageIdentity: String?
  @Published var restorationPresetSelections: [String: PresetSelectionState] = [:]
  @Published var restorationModelSelections: [String: GenerationModelRef] = [:]
  @Published var mossModelDiscoveryBusy = false
  @Published var mossAnalyzerFamily: ImageLayoutVisionModel?
  @Published var mossRecommendedGemmaDirectory: String?
  @Published var mossSharedTokenizerAvailable = false
  var mossModelDiscoveryAttempt = UUID()
  var mossAnalyzerSelectionAttempt = UUID()
  var mossModelLinksWritable = true
  @Published var scannedLoRAEntries: [LoRAFolderEntry] = []
  @Published var loraFolderWarnings: [String] = []
  @Published var loraFolderScanBusy = false
  @Published var loraFolderScanKey: String?
  @Published var automaticallyDiscoveredLoRAFolders: [LoRAFolder] = []
  var loraFolderRefreshRequested = false
  @Published var showLoRALibrary = false
  @Published var selectedClipID: UUID?
  @Published var selectedAssetID: UUID?
  @Published var selectedTitleID: UUID?
  @Published var selectedAudioID: UUID?
  let playbackPosition = TimelinePlaybackPosition()
  var playhead: Double {
    get { playbackPosition.seconds }
    set {
      // Idle seeks also refresh position-dependent editor actions such as keyframe placement.
      if !isPlaying { objectWillChange.send() }
      playbackPosition.seconds = newValue
    }
  }
  @Published var zoom: Double = 42
  @Published var runtime = RuntimeSettings.defaults()
  @Published var profiles: [ModelProfile] = []
  @Published var savedLTX25Configs: [LTX25GenerationConfig] = []
  @Published var ltx25AdapterSelectionBusy = false
  @Published var generationInputsFocusRequest = UUID()
  var ltx25ConfigLibraryError: String?
  @Published var generationDescriptions: [UUID: [String: Any]] = [:]
  @Published var projectURL: URL?
  @Published var showProjectMedia = false
  let projectMedia: ProjectMediaSession
  @Published var showPrompt = false
  @Published var rippleClipID: UUID?
  @Published var rippleInspection: [String: Any]?
  @Published var rippleInspectionKey: RippleDraft?
  @Published var rippleSelectedTakeID: UUID?
  @Published var showAudioPresentation = false
  @Published var audioVisualFeatures: AudioVisualFeatures?
  @Published var reCaVSRSettings = try! ReCaVSRSettings()
  @Published var reCaVSRResult: (source: String, output: String)?
  @Published var showVideoUpscale = false
  @Published var videoUpscaleTool = NativeUpscalerTool.flashVSR {
    didSet {
      guard videoUpscaleTool != oldValue else { return }
      videoUpscalePlan = nil; h3RegeneratePlan = nil
      let name = switch videoUpscaleTool {
      case .flashVSR: "FlashVSR+"
      case .h3Regenerate: "H3 Regenerate"
      case .relayVSR: "RelayVSR"
      case .reCaVSR: "ReCaVSR"
      }
      videoUpscaleStatus = videoUpscaleSourcePath.isEmpty ? "Select a source movie." : "Check setup for " + name + "."
    }
  }
  @Published var nativeUpscalerModelLibrary = ""
  @Published var h3RegenerateSettings = H3RegenerateSettings()
  @Published var h3RegeneratePlan: H3RegenerateResolvedPlan?
  @Published var h3RegenerateResult: H3RegenerateReceipt?
  @Published var videoUpscaleSettings = FlashVSRSettings()
  @Published var videoUpscaleRuntime = FlashVSRRuntime()
  @Published var videoUpscaleSourcePath = ""
  @Published var videoUpscaleSourceAssetID: UUID?
  @Published var videoUpscaleBusy = false
  @Published var videoUpscaleStatus = "Select a source movie."
  @Published var videoUpscalePlan: FlashVSRResolvedPlan?
  @Published var videoUpscaleResult: FlashVSRReceipt?
  @Published var relayVSRResult: (source: String, output: String)?
  @Published var relayVSRScale: NativeRelayVSRScale = .x2
  @Published var videoUpscalePresets: [VideoUpscalePreset] = []
  @Published var videoUpscalePresetName = ""
  var videoUpscaleTask: Task<Void, Never>?
  @Published var h3BridgeSourceID: UUID?
  var videoProcessingCancellation: NativeHeadlessCancellation?
  @Published var showVoice = false
  @Published var showVoiceLibrary = false
  @Published var voiceLibraryProfiles: [VoiceProfileSnapshot] = []
  @Published var voiceLibraryBusy = false
  var nativeVoiceSetupTask:Task<Void,Never>?
  var nativeVoiceSetupAttempt = UUID()
  @Published var nativeVoiceSetupMessage: String?
  @Published var selectedVoiceAssetID: UUID?
  lazy var audioMixBridge = bridge.independent()
  @Published var showMusic = false
  @Published var selectedMusicAssetID: UUID?
  @Published var musicModelStatus: String?
  let musicPlayer = AVPlayer()
  @Published var showMotionPrompt = false
  @Published var showWorkflows = false
  @Published var showShotList = false
  @Published var showMusicVideoWorkflow = false
  @Published var showMusicVideoProduction = false
  @Published var productionRunning = false
  @Published var productionStatus: MusicVideoProductionStatus?
  @Published var showProductionLibrary = false
  @Published var showRuntime = false
  @Published var showDrawThings = false
  @Published var drawThingsConnections: [DrawThingsConnection] = []
  let drawThingsDiscovery = DrawThingsCatalogDiscovery()
  let attachmentDigests = AttachmentDigestStore()
  var drawThingsCatalogs: [String: [String: Any]] { drawThingsDiscovery.catalogs }
  @Published var drawThingsLoRAGroups: [DrawThingsLoRAGroup] = []
  @Published var imageDraft: DrawThingsImageDraft? { didSet { persistImageWorkspace() } }
  @Published var imageEstimate: [String: Any]?
  @Published var imagePreviewPath: String? { didSet { persistImageWorkspace() } }
  @Published var referenceSheetOpen = false
  @Published var referenceImageFailure: (key: String, message: String)?
  var activeReferenceLease: ReferenceWorkspaceLease?
  var imageWorkspaceLibrary = ImageWorkspaceLibrary()
  var restoringImageWorkspace = true
  @Published var showDrawThingsConfigImport = false
  var configImportClipID: UUID?
  @Published var drawThingsClipEstimates: [UUID: [String: Any]] = [:]
  var preparedDrawThingsClip: PreparedDrawThingsClip?
  @Published var showProjectSettings = false
  @Published var showLog = false
  @Published var showActions = false
  @Published var selectedTrackID: UUID?
  @Published var error: String?
  @Published var validationErrors: [UUID: String] = [:]
  @Published var notice = "Create a clip or drop a movie onto the timeline."
  @Published var preparedPrompt = ""
  @Published var preparedRecipe: String?
  @Published var preparedReport = ""
  @Published var pendingContinuousScene: PendingContinuousSceneTake?
  @Published var showContinuousSceneReview = false
  @Published var acceptingContinuousScene = false
  @Published var connectingContinuousScene = false
  @Published var motionPromptDraft = ""
  @Published var motionRecipePrompt = ""
  @Published var motionPromptClipName = ""
  @Published var motionPromptUsingOverride = false
  @Published var motionPromptLoading = false
  @Published var motionPromptEditorError: String?
  @Published var dirty = false
  @Published var player = AVPlayer()
  @Published var isPlaying = false {
    didSet { if !isPlaying { playbackClipStates.removeAll() } }
  }
  var playbackClipStates: [UUID: ClipState] = [:]
  @Published var queue: [UUID] = []
  @Published var previewMode = "Timeline"
  @Published var preparingTimelinePlayback = false
  @Published var timelinePlaybackIssues: [UUID: String] = [:]
  @Published var timelinePlaybackWarning: String?
  var timelinePlaybackPlan: TimelinePlaybackPlan?
  var timelineBuildTask: Task<Void, Never>?
  var timelineBuildID = UUID()
  var timelineSeekID = UUID()
  var timelineSeekPending = false
  var timelineItemStatus: NSKeyValueObservation?
  var timelineClock: TimelineFallbackClock?
  var scrubWasPlaying: Bool?
  let bridge: Bridge
  let descriptionBridge: Bridge
  let dataDirectory: URL
  @Published var preparingImageRequest = false
  @Published private(set) var activeNativeRequest: UUID?
  @Published private(set) var nativePreviewOwner: (request: UUID, session: UUID, project: UUID, clip: UUID)?
  var nativeRenderPreview: BridgeProgressEvent? {
    guard let owner = nativePreviewOwner, owner.request == activeNativeRequest,
      owner.session == documentSessionID, owner.project == project.id,
      owner.clip == selectedClipID, bridge.busy else { return nil }
    return bridge.livePreview
  }
  private(set) var documentSessionID = UUID()
  @Published var preparingDrawThings = false
  @Published var characterDirectorBusy = false
  lazy var characterDirector = CharacterDirectorCoordinator(store: self)
  var operationBusy: Bool { videoUpscaleBusy || characterDirectorBusy || voiceLibraryBusy || nativeVoiceSetupMessage != nil || bridge.busy || preparingImageRequest || activeNativeRequest != nil || preparingDrawThings || acceptingContinuousScene || connectingContinuousScene }
  var preparedFingerprint: String?
  var motionPromptSession: MotionPromptEditorSession?
  private var undoStates: [StudioProject] = []
  private var redoStates: [StudioProject] = []
  private var lastUndoGroup: UUID?
  private var autosaveTask: Task<Void, Never>?
  private var playbackObservation: TimelinePlayerObservation?
  private var bridgeObservation: AnyCancellable?
  private var catalogObservation: AnyCancellable?
  private var digestObservation: AnyCancellable?
  var selectedClip: Clip? { project.clips.first { $0.id == selectedClipID } }
  var allAssets: [MediaAsset] { globalAssets + project.assets }
  var selectedAsset: MediaAsset? { allAssets.first { $0.id == selectedAssetID } }
  var canUndo: Bool { showVideoUpscale ? canUndoRestorationPreset : !undoStates.isEmpty }
  var canRedo: Bool { !showVideoUpscale && !redoStates.isEmpty }

  init(dataDirectory: URL = StudioStore.supportDirectory, restoreSession: Bool = true,
       invocation: Bridge.Invocation? = nil) {
    self.dataDirectory = dataDirectory
    projectMedia = ProjectMediaSession(directory: dataDirectory)
    bridge = Bridge(invocation: invocation)
    descriptionBridge = Bridge(invocation: invocation)
    digestObservation = attachmentDigests.objectWillChange.sink { [weak self] _ in
      self?.objectWillChange.send()
    }
    catalogObservation = drawThingsDiscovery.objectWillChange.sink { [weak self] _ in
      self?.objectWillChange.send()
    }
    bridgeObservation = bridge.objectWillChange.sink { [weak self] _ in
      self?.objectWillChange.send()
    }
    playbackObservation = TimelinePlayerObservation(player: player, tick: { [weak self] time, item in
      MainActor.assumeIsolated { self?.playbackTick(time.seconds, item: item) }
    }, ended: { [weak self] item in
      MainActor.assumeIsolated { self?.playbackEnded(item: item) }
    })
    var runtimeDefaults = runtime
    runtimeDefaults.profilesDirectory = dataDirectory.appendingPathComponent("Profiles").path
    runtime = RuntimeSettings.restoring(
      try? Data(contentsOf: dataDirectory.appendingPathComponent("runtime.json")),
      defaults: runtimeDefaults)
    loadVideoUpscalePreferences()
    loadMOSSModelLinks()
    loadGenerationLibrary()
    loadLTX25Configs()
    loadGenerationPresets()
    do { try migrateLegacyRestorationPresets() } catch { generationPresetError = error.localizedDescription }
    guard restoreSession else { return }
    try? FileManager.default.createDirectory(
      at: dataDirectory.appendingPathComponent("Profiles"),
      withIntermediateDirectories: true)
    if let data = try? Data(
      contentsOf: dataDirectory.appendingPathComponent("global-assets.json")),
      let value = try? JSONDecoder().decode([MediaAsset].self, from: data)
    {
      globalAssets = value
    }
    loadLoRAGroups()
    loadLoRAPromptMetadata()
    loadH3ImageModels()
    loadH3TwoStageModels()
    loadDrawThingsConnections()
    loadDrawThingsLoRAGroups()
    let args = CommandLine.arguments
    if let i = args.firstIndex(of: "--project"), args.count > i + 1 {
      load(URL(fileURLWithPath: args[i + 1]))
      showProjectMedia = projectURL != nil
    } else {
      restoreAutosavedProject()
      showProjectMedia = projectURL != nil || (!dirty && project.clips.isEmpty)
    }
    restoreImageWorkspaces()
    Task {
      await reloadProfiles()
      await refreshGenerationLibrary(force: true)
      refreshPreview()
    }
  }
  /// Director can hold the first edits in a movie, before any timeline/project change.
  /// Anchor its UUID in the active restore snapshot before creating UUID-scoped drafts.
  func directorSessionURL(key: String) throws -> URL {
    try FileManager.default.createDirectory(at: dataDirectory, withIntermediateDirectories: true)
    try preserveRecovery()
    try ProjectStorage.write(project, to: dataDirectory.appendingPathComponent("Autosave.weetodd"))
    return dataDirectory.appendingPathComponent("Director/\(project.id.uuidString)/\(key).json")
  }
  func restoreAutosavedProject() {
    guard let recovered = try? ProjectStorage.read(dataDirectory.appendingPathComponent("Autosave.weetodd")) else { return }
    project = recovered
    selectedClipID = recovered.clips.first?.id
    // A copied document can share its UUID. Restore its file association only when
    // the last registered file still exists and contains exactly this snapshot.
    if let entry = projectMedia.catalog.projects.first(where: { $0.id == projectMedia.catalog.lastOpenedID }),
       entry.projectID == recovered.id, entry.isAvailable,
       (try? ProjectStorage.read(entry.url)) == recovered {
      projectURL = entry.url
      projectMedia.restored(entry)
      dirty = false
      notice = "Reopened " + entry.name
      return
    }
    dirty = true
    notice = "Recovered your autosaved project. Save it to choose a project file."
  }
  func change(undoGroup: UUID? = nil, _ body: (inout StudioProject) -> Void) {
    var updated = project
    body(&updated)
    for i in updated.clips.indices where updated.clips[i].audioDriverSelection != nil {
      let clip = updated.clips[i]
      if let old = project.clips.first(where: { $0.id == clip.id }),
        project.audioDriverRevision(for: old) != updated.audioDriverRevision(for: clip) {
        updated.clips[i].audioDriverMixKey = nil
      }
    }
    guard updated != project else { return }
    if undoGroup == nil || undoGroup != lastUndoGroup { undoStates.append(project) }
    lastUndoGroup = undoGroup
    if undoStates.count > 80 { undoStates.removeFirst() }
    redoStates.removeAll()
    let metadataOnly = updated.generationContentProject == project.generationContentProject
    project = updated
    if metadataOnly { persistProjectMetadata() } else { changed() }
  }
  func editClip(undoGroup: UUID? = nil, _ body: (inout Clip) -> Void) {
    guard let i = project.clips.firstIndex(where: { $0.id == selectedClipID }) else { return }
    var separated = false
    change(undoGroup: undoGroup) { project in
      let previousEngine = project.clips[i].engine
      body(&project.clips[i])
      if previousEngine != project.clips[i].engine && project.clips[i].engine != .ltx25 {
        separated = project.separateContinuousSceneMember(clipID: project.clips[i].id)
      }
    }
    if separated {
      notice = "Separated this shot from its LTX 2.5 group. It now generates independently; images, takes and edit points are preserved. Undo restores the scene."
    }
  }
  func separateContinuousScene(clipID: UUID) {
    var separated = false
    change { separated = $0.separateContinuousSceneMember(clipID: clipID) }
    if separated {
      notice = "This shot now generates independently. Images, takes and edit points are preserved. Undo restores the scene."
    }
  }
  func changed() {
    preparedDrawThingsClip = nil
    validationErrors.removeAll()
    prepareTimelinePlayback()
    dirty = true
    preparedRecipe = nil
    preparedFingerprint = nil
    preparedPrompt = ""
    preparedReport = ""
    persistProjectMetadata()
  }
  func persistProjectMetadata() {
    dirty = true
    autosaveTask?.cancel()
    autosaveTask = Task { [weak self] in
      try? await Task.sleep(nanoseconds: 600_000_000)
      guard !Task.isCancelled, let self else { return }
      do {
        try self.preserveRecovery()
        try ProjectStorage.write(
          self.project, to: self.dataDirectory.appendingPathComponent("Autosave.weetodd"))
      } catch { self.notice = "Autosave needs attention: \(error.localizedDescription)" }
    }
  }
  func undo() {
    if showVideoUpscale { do { try undoRestorationPreset() } catch { notice = error.localizedDescription }; return }
    lastUndoGroup = nil
    guard let value = undoStates.popLast() else { return }
    redoStates.append(project)
    let metadataOnly = value.generationContentProject == project.generationContentProject
    project = value
    if metadataOnly { persistProjectMetadata() } else { changed(); refreshPreview() }
  }
  func redo() {
    guard !showVideoUpscale else { return }
    lastUndoGroup = nil
    guard let value = redoStates.popLast() else { return }
    undoStates.append(project)
    let metadataOnly = value.generationContentProject == project.generationContentProject
    project = value
    if metadataOnly { persistProjectMetadata() } else { changed(); refreshPreview() }
  }
  func select(_ id: UUID) {
    preparedDrawThingsClip = nil
    lastUndoGroup = nil
    selectedClipID = id
    selectedTitleID = nil
    selectedAudioID = nil
    selectedTrackID = nil
    preparedRecipe = nil
    pausePlayback()
    if previewMode != "Movie" { prepareTimelinePlayback() }
    if let index = project.clips.firstIndex(where: { $0.id == id }) {
      seek(project.start(of: index))
    }
  }
  func addClip(_ engine: Engine = .ltx25) {
    var c = Clip(name: "Shot \(project.clips.count + 1)", engine: engine)
    if engine != .movie && engine != .drawThings { c.generationSelection = GenerationSelection() }
    if engine == .ltx25 && runtime.usesNativeLTX25 { try? c.applyLTX25Config(.distilled) }
    if engine == .drawThings {
      c.drawThings = DrawThingsSelection(profileID: drawThingsConnections.first?.id ?? "",
        modelID: "", modelFamily: "")
    }
    change { $0.clips.append(c) }
    select(c.id)
  }
  func deleteClip() {
    guard let id = selectedClipID else { return }
    change {
      $0.clips.removeAll { $0.id == id }
      $0.audio.removeAll { $0.anchor?.clipID == id }
      $0.assets.removeAll { $0.scope == .clip && $0.owner == id }
    }
    selectedClipID = project.clips.first?.id
    refreshPreview()
  }
  func duplicateClip() {
    guard var c = selectedClip else { return }
    let oldID = c.id
    c.id = UUID()
    c.name += " copy"
    // Duplicate clip-store links, retaining the same underlying media files.
    var links: [MediaAsset] = []
    for old in project.assets where old.owner == oldID && old.scope == .clip {
      var linked = old
      linked.id = UUID()
      linked.owner = c.id
      for i in c.attachments.indices where c.attachments[i].assetID == old.id {
        c.attachments[i].assetID = linked.id
      }
      links.append(linked)
    }
    change { p in
      let i = p.clips.firstIndex { $0.id == oldID } ?? p.clips.count - 1
      p.clips.insert(c, at: i + 1)
      p.assets.append(contentsOf: links)
    }
    select(c.id)
  }
  func split() {
    guard let span = TimelinePlaybackPlan(project: project).span(at: playhead) else { return }
    do {
      var p = project
      let next = try p.split(span.clipID, at: playhead - span.start)
      change { $0 = p }
      select(next)
    } catch { self.error = error.localizedDescription }
  }
  func save(asNew: Bool = false) {
    var target = asNew ? nil : projectURL
    if target == nil {
      let panel = NSSavePanel()
      panel.title = "Save WeeTodd Project"
      panel.nameFieldStringValue = project.name + ".weetodd"
      panel.canCreateDirectories = true
      guard panel.runModal() == .OK else { return }
      target = panel.url
    }
    guard var target else { return }
    do {
      var confirmedEntryID: UUID?
      var savedDocument = project
      if !asNew, let originalURL = projectURL, let id = projectMedia.entryID {
        guard let entry = projectMedia.catalog.projects.first(where: { $0.id == id }) else {
          throw StudioError.invalid("The original project is unavailable. Use Save Project As… to choose a destination.")
        }
        let current = entry.url
        guard projectMedia.catalog.match(at: current, projectID: project.id)?.id == id,
              var stored = try? JSONDecoder().decode(StudioProject.self, from: Data(contentsOf: current)),
              stored.id == project.id else {
          throw StudioError.invalid("The original project is missing or was replaced. Use Save Project As… to choose a destination.")
        }
        let oldDirectory = originalURL.deletingLastPathComponent().standardizedFileURL
        let newDirectory = current.deletingLastPathComponent().standardizedFileURL
        if oldDirectory != newDirectory {
          // ProjectStorage expands relative links on open. Only those original relative
          // links follow the document to its new folder; absolute or edited paths stay as chosen.
          var relocated: [String: String] = [:]
          ProjectStorage.mapPaths(&stored) { value in
            if !value.isEmpty && !value.hasPrefix("/") {
              let old = oldDirectory.appendingPathComponent(value).standardizedFileURL.path
              relocated[old] = newDirectory.appendingPathComponent(value).standardizedFileURL.path
            }
            return value
          }
          ProjectStorage.mapPaths(&savedDocument) { relocated[$0] ?? $0 }
        }
        target = current
        confirmedEntryID = id
      }
      try ProjectStorage.write(savedDocument, to: target)
      if savedDocument != project { project = savedDocument }
      projectMedia.saved(project, at: target, previousURL: projectURL, confirmedEntryID: confirmedEntryID)
      projectURL = target
      dirty = false
      notice = "Saved \(target.lastPathComponent)"
      // Quit can arrive before the debounced autosave. Make the clean document's startup
      // snapshot current now. Its write can fail independently of the successful user save.
      let snapshot = dataDirectory.appendingPathComponent("Autosave.weetodd")
      do {
        if snapshot.standardizedFileURL != target.standardizedFileURL {
          try ProjectStorage.write(project, to: snapshot)
        }
        autosaveTask?.cancel()
        autosaveTask = nil
      } catch {
        self.error = "Saved \(target.lastPathComponent), but the startup snapshot could not be updated. " + error.localizedDescription
      }
    } catch { self.error = error.localizedDescription }
  }
  func openProject() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.json, UTType(filenameExtension: "weetodd") ?? .data]
    guard panel.runModal() == .OK, let url = panel.url else { return }
    openForReview(url)
  }
  /// Keep recovery separate for each opened document, including copies sharing a project UUID.
  func preserveRecovery() throws {
    guard dirty else { return }
    let folder = dataDirectory.appendingPathComponent("Recovery")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let stem = folder.appendingPathComponent(documentSessionID.uuidString)
    try ProjectStorage.write(project, to: stem.appendingPathExtension("weetodd"))
    let provenance = ["name": project.name, "originalPath": projectURL?.path ?? ""]
    try JSONEncoder().encode(provenance).write(to: stem.appendingPathExtension("json"), options: .atomic)
  }
  func replaceDocument(_ value: StudioProject, url: URL?, isDirty: Bool) throws {
    // Failure leaves the current document and its file association intact.
    try preserveRecovery()
    // Startup restores this active snapshot, independently of historical recovery files.
    // Write before replacing in-memory state so a failed write leaves the old document active.
    try ProjectStorage.write(value, to: dataDirectory.appendingPathComponent("Autosave.weetodd"))
    projectMedia.opened(value, at: url)
    autosaveTask?.cancel()
    cancelMotionPromptEditor()
    referenceSheetOpen = false; imageDraft = nil; imagePreviewPath = nil
    musicPlayer.pause(); musicPlayer.replaceCurrentItem(with: nil)
    rippleClipID = nil; rippleInspection = nil; rippleInspectionKey = nil; rippleSelectedTakeID = nil
    showVoice = false; selectedVoiceAssetID = nil
    showMusic = false; selectedMusicAssetID = nil; musicModelStatus = nil
    undoStates.removeAll(); redoStates.removeAll(); lastUndoGroup = nil
    invalidateTimelinePlayback()
    documentSessionID = UUID()
    project = value
    projectURL = url
    selectedClipID = value.clips.first?.id
    selectedAssetID = nil; selectedTitleID = nil; selectedAudioID = nil; selectedTrackID = nil
    playhead = 0; queue.removeAll()
    generationDescriptions.removeAll(); validationErrors.removeAll(); drawThingsClipEstimates.removeAll()
    preparedDrawThingsClip = nil; preparedRecipe = nil; preparedFingerprint = nil
    preparedPrompt = ""; preparedReport = ""
    pendingContinuousScene = nil; showContinuousSceneReview = false
    showPrompt = false; error = nil
    dirty = isDirty
    refreshPreview()
  }
  func load(_ url: URL) {
    do {
      try replaceDocument(ProjectStorage.read(url), url: url, isDirty: false)
      notice = "Opened \(url.lastPathComponent)"
    } catch { self.error = error.localizedDescription }
  }
  func newProject() {
    do {
      try replaceDocument(StudioProject(), url: nil, isDirty: false)
      notice = "New movie. Previous unsaved edits are available in Recovery."
    } catch { self.error = error.localizedDescription }
  }
  func chooseImports(scope: AssetScope = .project, addToTimeline: Bool = false) {
    let panel = NSOpenPanel()
    panel.allowsMultipleSelection = true
    panel.canChooseDirectories = false
    guard panel.runModal() == .OK else { return }
    Task { await importURLs(panel.urls, scope: scope, addToTimeline: addToTimeline) }
  }
  func importURLs(
    _ urls: [URL], scope: AssetScope, addToTimeline: Bool = false, loraModel: LoRAModel? = nil,
    loraProfile: String? = nil, loraLayout: String? = nil, loraAdalnInputGrid: String? = nil
  ) async {
    let importedClipID = selectedClipID
    if scope == .clip && importedClipID == nil && !addToTimeline {
      error = "Select a clip before importing into its asset store."
      return
    }
    for url in urls {
      do {
        var inspection: [String: Any] = ["path": url.path]
        if let loraModel { inspection["loraModel"] = loraModel.rawValue }
        if loraModel == .h3 {
          if let loraProfile { inspection["loraProfile"] = loraProfile }
          if let loraLayout { inspection["loraLayout"] = loraLayout }
          if let loraAdalnInputGrid { inspection["loraAdalnInputGrid"] = loraAdalnInputGrid }
        }
        let info: [String: Any]
        if let still = try NativeAssetInspection.inspectStill(url) {
          info = still
        } else if let media = try await NativeAssetInspection.inspectAVMedia(url) {
          info = media
        } else if url.pathExtension.lowercased() == "safetensors",
          NativeLoRAImport.usesNative(runtime: runtime, modelHint: loraModel, selectedEngine: selectedClip?.engine) {
          info = try await NativeLoRAImport.inspect(url, modelHint: loraModel,
            profile: loraProfile)
        } else {
          info = try await bridge.invoke("inspect", runtime: runtime, payload: inspection)
        }
        let kind = AssetKind(rawValue: info["kind"] as? String ?? "video") ?? .video
        var asset = MediaAsset(
          name: url.deletingPathExtension().lastPathComponent, kind: kind, path: url.path,
          scope: scope, owner: scope == .clip ? importedClipID : nil)
        asset.duration = info["duration"] as? Double ?? 0
        asset.width = info["width"] as? Int ?? 0
        asset.height = info["height"] as? Int ?? 0
        asset.fps = info["fps"] as? Double ?? 0
        asset.text = info["text"] as? String ?? ""
        if kind == .refmod {
          asset.refmodKind = info["referenceKind"] as? String
          asset.refmodTokenCount = info["tokenCount"] as? Int
          asset.refmodSHA256 = info["sha256"] as? String
        }
        if kind == .lora {
          asset.loraModel =
            (info["loraModel"] as? String).flatMap(LoRAModel.init(rawValue:)) ?? loraModel
          if asset.loraModel == .mossImage { asset.loraProfile = info["loraProfile"] as? String }
          if asset.loraModel == .h3 {
            asset.loraProfile = info["loraProfile"] as? String ?? (loraModel == .h3 ? loraProfile : nil)
            asset.loraLayout = info["loraLayout"] as? String ?? (loraModel == .h3 ? loraLayout : nil)
            asset.loraAdalnInputGrid = info["loraAdalnInputGrid"] as? String ?? (loraModel == .h3 ? loraAdalnInputGrid : nil)
          }
        }
        if addToTimeline && (kind == .video || kind == .image) {
          var c = Clip(name: asset.name, engine: .movie)
          c.sourcePath = asset.path
          c.duration = kind == .image ? 5 : max(0.1, asset.duration)
          asset.scope = .clip
          asset.owner = c.id
          change {
            $0.clips.append(c)
            $0.assets.append(asset)
          }
          select(c.id)
        } else if scope == .global {
          globalAssets.append(asset)
          saveGlobals()
        } else {
          change { $0.assets.append(asset) }
        }
        selectedAssetID = asset.id
        notice = "Linked \(asset.name) to \(asset.scope.rawValue) assets."
      } catch {
        self.error = error.localizedDescription
        break
      }
    }
  }
  func saveGlobals() {
    do {
      try JSONEncoder().encode(globalAssets).write(
        to: dataDirectory.appendingPathComponent("global-assets.json"), options: .atomic)
    } catch { self.error = error.localizedDescription }
  }
  func useAsset(_ asset: MediaAsset, role: MediaRole, time: Double = 0) {
    if asset.kind == .text {
      editClip { $0.prompt = asset.text }
      return
    }
    guard selectedClip != nil else {
      error = "Select or create a clip first."
      return
    }
    if role == .lora {
      applyLoRAMembers([LoRAMember(asset: asset)])
      return
    }
    if selectedClip?.attachments.contains(where: { attachment in
      attachment.role != .lora && allAssets.contains { $0.id == attachment.assetID && $0.kind == .refmod }
    }) == true {
      error = "Remove the visual H3 RefMod before adding another conditioning input."
      return
    }
    if let clip = selectedClip, !clip.canAssignMedia(asset, role: role) {
      error = "Choose a supported reference purpose from the asset menu. Movies may need a reference sheet or control guide; LTX audio uses Audio driver."
      return
    }
    if role == .first || role == .last, let id = selectedClipID {
      assignEndpoint(asset, to: id, role: role)
      return
    }
    if let action = selectedClip?.referenceActions(for: asset).first(where: {
      $0.role == role && $0.preparation == nil
    }) {
      do {
        var updated = selectedClip!
        try updated.attachReference(asset, action: action)
        editClip { $0 = updated }
      } catch { self.error = error.localizedDescription }
      return
    }
    editClip { c in
      if [.first, .last, .audioDriver].contains(role) {
        c.attachments.removeAll { $0.role == role }
      }
      c.attachments.append(Attachment(assetID: asset.id, role: role, time: time))
    }
  }
  func addAssetToTimeline(_ asset: MediaAsset) {
    if asset.kind == .audio {
      placeAudioTake(asset, role: asset.voiceGeneration != nil ? .voice : .music)
    } else if [.video, .image, .sequence].contains(asset.kind) {
      var c = Clip(name: asset.name, engine: .movie)
      c.sourcePath = asset.path
      c.duration = asset.kind == .image ? 5 : max(0.1, asset.duration)
      var linked = asset
      linked.id = UUID()
      linked.scope = .clip
      linked.owner = c.id
      change {
        $0.clips.append(c)
        $0.assets.append(linked)
      }
      select(c.id)
    }
  }
  func createMovieUpscaleCopy(method: MovieUpscaleMethod) async {
    guard !operationBusy, let source=selectedClip,!source.sourcePath.isEmpty else { return }
    let session=documentSessionID,projectID=project.id,requestID=UUID()
    activeNativeRequest=requestID
    defer { if activeNativeRequest==requestID { activeNativeRequest=nil } }
    do {
      let measured = try await method == .relayVSR
        ? Self.inspectNativeMovie(source.sourcePath, requiresAudio: false)
        : NativeLTXMoviePreparation.inspectSource(URL(fileURLWithPath:source.sourcePath))
      guard documentSessionID==session,project.id==projectID,selectedClipID==source.id,
        selectedClip==source else { throw StudioError.invalid("The source clip changed while inspecting its movie. Create the copy again.") }
      var media=MediaAsset(name:source.name+" source",kind:.video,path:source.sourcePath,scope:.clip,owner:source.id)
      media.duration=measured["duration"] as? Double ?? 0;media.fps=measured["fps"] as? Double ?? 0
      let copy=try NativeLTXMovieClipCopy.create(source:source,media:media,method:method)
      change { project in
        guard let index=project.clips.firstIndex(where:{ $0.id==source.id }) else { return }
        project.clips.insert(copy.clip,at:index+1);project.assets.append(copy.asset)
      }
      select(copy.clip.id)
      notice = method == .relayVSR ? "Created a RelayVSR copy. Choose 2× or 4× and use Upscale clip to run it."
        : "Created a separate LTX 2× copy. Enable its experimental movie controls, then prepare."
    } catch { self.error=error.localizedDescription }
  }
  func addTitle() {
    var t = TitleOverlay()
    t.start =
      selectedClipID.flatMap { id in project.clips.firstIndex { $0.id == id } }.map {
        project.start(of: $0)
      } ?? 0
    change { $0.titles.append(t) }
    selectedTitleID = t.id
    selectedAudioID = nil
  }
  func relink(_ asset: MediaAsset) {
    let panel = NSOpenPanel()
    guard panel.runModal() == .OK, let url = panel.url else { return }
    let old = asset.path
    if let i = globalAssets.firstIndex(where: { $0.id == asset.id }) {
      globalAssets[i].path = url.path
      saveGlobals()
    }
    change { p in
      for i in p.assets.indices where p.assets[i].id == asset.id { p.assets[i].path = url.path }
      for i in p.clips.indices where p.clips[i].sourcePath == old {
        p.clips[i].sourcePath = url.path
      }
      for i in p.audio.indices where p.audio[i].path == old { p.audio[i].path = url.path }
      p.mapMusicSourcePaths { $0 == old ? url.path : $0 }
      p.mapVoicePaths { $0 == old ? url.path : $0 }
      p.mapMusicReferencePaths { $0 == old ? url.path : $0 }
    }
    refreshPreview()
  }
  var timelineAudioLease: AudioMixLease?

  func collectMedia() {
    let panel = NSOpenPanel()
    panel.title = "Choose a folder for the portable project"
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.canCreateDirectories = true
    guard panel.runModal() == .OK, let folder = panel.url else { return }
    Task { do {
      let bundle = folder.appendingPathComponent(
        project.name + "-" + String(UUID().uuidString.prefix(6)))
      let media = bundle.appendingPathComponent("Media")
      try FileManager.default.createDirectory(at: media, withIntermediateDirectories: true)
      let snapshot=project,globals=globalAssets
      var p = try await Task.detached {try ProjectStorage.collectH3CreativeMedia(snapshot,to:media)}.value
      var copied: [String: String] = [:]
      let used = Set(p.clips.flatMap { $0.attachments.map(\.assetID) } + p.audio.map(\.assetID))
      for var asset in globals where used.contains(asset.id) {
        asset.scope = .project
        p.assets.append(asset)
      }
      func collect(_ value: String) throws -> String {
        if value.isEmpty { return value }
        if let known = copied[value] { return known }
        let source = URL(fileURLWithPath: value)
        let target = media.appendingPathComponent(
          UUID().uuidString + "-" + source.lastPathComponent)
        try FileManager.default.copyItem(at: source, to: target)
        let relative = "Media/" + target.lastPathComponent
        copied[value] = relative
        return relative
      }
      try ProjectStorage.collectMOSSLayoutReferences(&p, collect: collect)
      for i in p.assets.indices where p.assets[i].kind != .lora {
        p.assets[i].path = try collect(p.assets[i].path)
        if let receipt = p.assets[i].upscaleReceipt { p.assets[i].upscaleReceipt = try collect(receipt) }
        if let generation = p.assets[i].musicGeneration {
          if let known = copied[generation.artifacts] {
            p.assets[i].musicGeneration?.artifacts = known
          } else {
            let target = media.appendingPathComponent(UUID().uuidString + "-music")
            var collected = try ProjectStorage.collectMusicArtifacts(generation, to: target)
            collected.artifacts = "Media/" + target.lastPathComponent
            copied[generation.artifacts] = collected.artifacts
            p.assets[i].musicGeneration = collected
          }
        }
        if p.assets[i].kind == .sequence { p.assets[i].text = try collect(p.assets[i].text) }
      }
      for i in p.clips.indices {
        p.clips[i].sourcePath = try collect(p.clips[i].sourcePath)
        if p.clips[i].motionResult != nil {
          p.clips[i].motionResult!.path = try collect(p.clips[i].motionResult!.path)
          p.clips[i].motionResult!.sourcePath = try collect(p.clips[i].motionResult!.sourcePath)
          p.clips[i].motionResult!.report = try collect(p.clips[i].motionResult!.report)
          if let recipe = p.clips[i].motionResult!.recipePath {
            p.clips[i].motionResult!.recipePath = try collect(recipe)
          }
        }
        if let source=p.clips[i].generationSelection?.h3MotionFidelity?.sourceVideo {
          p.clips[i].generationSelection?.h3MotionFidelity?.sourceVideo=try collect(source)
        }
        if var saved=p.clips[i].savedNativeGenerations {
          for key in Array(saved.keys) {
            if let source=saved[key]?.selection?.h3MotionFidelity?.sourceVideo {
              saved[key]?.selection?.h3MotionFidelity?.sourceVideo=try collect(source)
            }
          }
          p.clips[i].savedNativeGenerations=saved
        }
        p.clips[i].extensionSource = try collect(p.clips[i].extensionSource)
        p.clips[i].depthDirectory = try collect(p.clips[i].depthDirectory)
        p.clips[i].motionDirectory = try collect(p.clips[i].motionDirectory)
        for j in p.clips[i].versions.indices {
          p.clips[i].versions[j].path = try collect(p.clips[i].versions[j].path)
          if p.clips[i].versions[j].bridgeFinishMode != nil {
            p.clips[i].versions[j].recipePath = try collect(p.clips[i].versions[j].recipePath)
          }
          if var lineage = p.clips[i].versions[j].processingLineage {
            lineage.source = FlashVSRFile(path: try collect(lineage.source.path), sha256: lineage.source.sha256, bytes: lineage.source.bytes)
            lineage.receiptPath = try collect(lineage.receiptPath)
            p.clips[i].versions[j].processingLineage = lineage
          }
          if let artifact = p.clips[i].versions[j].continuationArtifact {
            if let known = copied[artifact.manifest] {
              p.clips[i].versions[j].continuationArtifact?.manifest = known
            } else {
              let context = media.appendingPathComponent(UUID().uuidString + "-context")
              var collected = try ProjectStorage.collectContinuationArtifact(artifact, to: context)
              collected.manifest = "Media/" + context.lastPathComponent + "/manifest.json"
              copied[artifact.manifest] = collected.manifest
              p.clips[i].versions[j].continuationArtifact = collected
            }
          }
        }
      }
      for i in p.clips.indices {
        for j in p.clips[i].attachments.indices {
          if let soundtrack=p.clips[i].attachments[j].h3ReferencePlacement?.soundtrackPath {
            p.clips[i].attachments[j].h3ReferencePlacement?.soundtrackPath=try collect(soundtrack)
          }
        }
      }
      for i in p.audio.indices { p.audio[i].path = try collect(p.audio[i].path) }
      try p.mapRipplePaths(collect)
      try p.mapMusicSourcePaths(collect)
      try p.mapVoicePaths(collect)
      try p.mapMusicReferencePaths(collect)
      // Collected media have new identities; rebuild drivers from these portable sources.
      for i in p.clips.indices where p.clips[i].audioDriverSelection != nil { p.clips[i].audioDriverMixKey = nil }
      let target = bundle.appendingPathComponent(snapshot.name + ".weetodd")
      try ProjectStorage.write(p, to: target)
      notice = "Collected \(copied.count) media files. Model weights remain shared."
      NSWorkspace.shared.activateFileViewerSelecting([target])
    } catch { self.error = error.localizedDescription } }
  }
  func saveRuntime(reloadProfiles: Bool = true) {
    do {
      try JSONEncoder().encode(runtime).write(
        to: dataDirectory.appendingPathComponent("runtime.json"), options: .atomic)
      if reloadProfiles { Task { await self.reloadProfiles() } }
    } catch { self.error = error.localizedDescription }
  }
  func reloadProfiles() async {
    guard !bridge.busy else { return }
    do {
      var available: [[String: Any]] = []
      if runtime.usesNativeLTX25 {
        let result = try await bridge.invoke("ltx-native-catalog", runtime: runtime, payload: [:])
        available += result["profiles"] as? [[String: Any]] ?? []
      }
      if runtime.usesNativeH3 {
        let result = try await bridge.invoke("h3-native-catalog", runtime: runtime, payload: [:])
        available += result["profiles"] as? [[String: Any]] ?? []
      }
      if !runtime.usesNativeLTX25 && !runtime.usesNativeH3 {
        let result = try await bridge.invoke("catalog", runtime: runtime, payload: [:])
        available = result["profiles"] as? [[String: Any]] ?? []
      } else if FileManager.default.isExecutableFile(atPath: runtime.pythonPath),
        FileManager.default.fileExists(atPath: runtime.root + "/scripts/studio_bridge.py"),
        let legacy = try? await bridge.invoke("catalog", runtime: runtime, payload: [:]) {
        available += (legacy["profiles"] as? [[String: Any]] ?? []).filter {
          let engine = $0["engine"] as? String
          return !(runtime.usesNativeLTX25 && engine == "ltx25")
            && !(runtime.usesNativeH3 && engine == "h3")
        }
      }
      profiles = available.compactMap { d in
        guard let id = d["id"] as? String, let name = d["name"] as? String,
          let engine = d["engine"] as? String, let task = d["task"] as? String
        else { return nil }
        let generation = (d["generation"] as? [String: Any]).flatMap {
          try? JSONDecoder().decode(GenerationDescriptor.self, from: JSONSerialization.data(withJSONObject: $0))
        }
        return ModelProfile(id: id, name: name, engine: engine, task: task, generation: generation)
      }
      await refreshGenerationLibrary(force: true)
    } catch { notice = error.localizedDescription }
  }
  func importRecipes() {
    let panel = NSOpenPanel()
    panel.allowedContentTypes = [.json]
    panel.allowsMultipleSelection = true
    guard panel.runModal() == .OK else { return }
    do {
      let folder = URL(fileURLWithPath: runtime.profilesDirectory)
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      for url in panel.urls {
        let d = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        guard d?["format"] as? String == "weetodd-headless-v2" else {
          throw StudioError.invalid("Import a WeeTodd headless v2 recipe, not a ComfyUI graph.")
        }
        var target = folder.appendingPathComponent(url.lastPathComponent)
        if FileManager.default.fileExists(atPath: target.path) {
          target = folder.appendingPathComponent(UUID().uuidString + "-" + url.lastPathComponent)
        }
        try FileManager.default.copyItem(at: url, to: target)
      }
      Task { await reloadProfiles() }
    } catch { self.error = error.localizedDescription }
  }
  func payload() throws -> [String: Any] {
    [
      "project": try project.generationInputProject.object(),
      "globalAssets": try JSONSerialization.jsonObject(with: JSONEncoder().encode(globalAssets)),
      "clipID": selectedClipID?.uuidString ?? "",
    ]
  }
  func generationRequestKey(for clip: Clip) -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    let relevantProfiles = profiles.filter { $0.engine == clip.engine.rawValue }.sorted { $0.id < $1.id }
    let profileMetadata = relevantProfiles.map { profile in
      let attributes = try? FileManager.default.attributesOfItem(atPath: profile.id)
      return profile.id + "|" + String(describing: attributes?[.modificationDate])
        + "|" + String(describing: attributes?[.size])
    }.joined(separator: "\n")
    // Automatic configs inspect bindings even when their old schedules are absent
    // from the profile catalog. Include directory membership in readiness identity.
    var bindingMetadata = ""
    if clip.engine == .ltx25, runtime.usesNativeLTX25, clip.profileID == "auto",
      !runtime.profilesDirectory.isEmpty,
      clip.generationSelection?.ltx25ConfigID != nil,
      let urls = try? FileManager.default.contentsOfDirectory(
        at: URL(fileURLWithPath: runtime.profilesDirectory),
        includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey]) {
      let bindings = urls.filter { $0.pathExtension == "json" }.sorted { $0.path < $1.path }
      bindingMetadata = "|bindings:\(bindings.count)|" + bindings.prefix(1001).map { url in
        let values = try? url.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
        return url.path + "|" + String(describing: values?.contentModificationDate?.timeIntervalSince1970)
          + "|" + String(describing: values?.fileSize)
      }.joined(separator: "\n")
    }
    let referenced = Set(clip.attachments.map(\.assetID))
    let mediaMetadata = allAssets.filter { referenced.contains($0.id) }.sorted { $0.id.uuidString < $1.id.uuidString }.map { asset in
      let attributes = try? FileManager.default.attributesOfItem(atPath: asset.path)
      return asset.path + "|" + String(describing: attributes?[.modificationDate])
        + "|" + String(describing: attributes?[.size])
    }.joined(separator: "\n")
    if let bindings = project.generationLibraryBindings?.filter({ $0.key == "clip-model:" + clip.id.uuidString || $0.key.hasPrefix("finishing:" + clip.id.uuidString + ":") }), !bindings.isEmpty { bindingMetadata += (try? encoder.encode(bindings).base64EncodedString()) ?? "" }
    let relay = clip.usesRelayVSR ? [runtime.relayVSRWorkerPath, runtime.relayVSRModelDirectory]
      .map { $0 ?? "" }.joined(separator: "|") : ""
    return clip.generationFingerprint + ((try? encoder.encode(runtime.generationSettings).base64EncodedString()) ?? "")
      + project.continuityDependencyFingerprint(for: clip)
      + continuousSceneDependencyKey(for: clip)
      + GenerationSelection.assetFingerprint(for: clip, assets: allAssets)
      + ((try? encoder.encode(relevantProfiles).base64EncodedString()) ?? "")
      + ((try? encoder.encode(loraGroups).base64EncodedString()) ?? "")
      + String(clip.settings(in: project).fps) + profileMetadata + bindingMetadata + mediaMetadata + relay + (clip.usesReCaVSR ? (runtime.reCaVSRWorkerPath ?? "") + (runtime.reCaVSRModelDirectory ?? "") : "")
  }
  func generationDescriptionTaskKey(for clip: Clip) -> String {
    // Reopening clears descriptions even when the selected clip's render inputs are identical.
    // Keep session identity out of generationRequestKey so saved takes remain reusable.
    documentSessionID.uuidString + "|" + generationRequestKey(for: clip)
  }
  func describeGeneration() async {
    guard let clip = selectedClip, clip.engine != .movie, clip.engine != .drawThings else { return }
    let key = generationRequestKey(for: clip)
    let session = documentSessionID
    do {
      if clip.inferredTask == "video_upscale", !clip.usesNativeMovieUpscaler, !runtime.usesNativeLTX25 { throw StudioError.invalid("LTX movie upscaling requires Swift LTX 2.5. Enable its native runtime.") }
      let command = clip.usesReCaVSR ? "recavsr-native-describe" : clip.usesRelayVSR ? "relay-native-describe"
        : clip.engine == .ltx25 && runtime.usesNativeLTX25 ? "ltx-native-describe"
        : clip.engine == .h3 && runtime.usesNativeH3 ? "h3-native-describe" : "describe-generation"
      var result = try await descriptionBridge.independent().invoke(command, runtime: try clipLibraryRuntime(for: clip), payload: try payload())
      guard documentSessionID == session, selectedClipID == clip.id,
        selectedClip.map({ generationRequestKey(for: $0) }) == key else { return }
      result["studioInput"] = key
      result["studioEngine"] = clip.engine.rawValue
      result["studioTask"] = clip.inferredTask
      result["studioProfile"] = clip.profileID
      generationDescriptions[clip.id] = result
      let readiness = result["readinessErrors"] as? [String] ?? []
      validationErrors[clip.id] = readiness.isEmpty ? nil : readiness.joined(separator: "\n")
    } catch {
      guard documentSessionID == session, selectedClipID == clip.id,
        selectedClip.map({ generationRequestKey(for: $0) }) == key else { return }
      validationErrors[clip.id] = error.localizedDescription
    }
  }
  func generateSelected() async {
    guard !operationBusy else { return }
    let target = selectedClipID, session = documentSessionID
    if !canGenerateSelected { await prepareSelected() }
    guard selectedClipID == target, documentSessionID == session, canGenerateSelected else { return }
    await renderPrepared()
  }
  func prepareSelected() async {
    guard !operationBusy else { return }
    let target = selectedClipID, originalSession = documentSessionID
    if selectedClip?.audioDriverSelection != nil,
      selectedClip?.usesNativeMovieUpscaler != true,
      !(selectedClip?.engine == .ltx25 && runtime.usesNativeLTX25),
      !(selectedClip?.engine == .h3 && runtime.usesNativeH3) {
      guard await prepareAudioDriver(), selectedClipID == target,
        documentSessionID == originalSession else { return }
    }
    guard let clip = selectedClip else { return }
    if clip.engine == .drawThings { await prepareDrawThingsClip(); return }
    let requestID = UUID()
    activeNativeRequest = requestID
    defer { if activeNativeRequest == requestID { activeNativeRequest = nil } }
    let session = documentSessionID
    let projectID = project.id
    let key = generationRequestKey(for: clip)
    let settings = runtime
    func isCurrent() -> Bool {
      documentSessionID == session && project.id == projectID && selectedClipID == clip.id
        && selectedClip.map { generationRequestKey(for: $0) == key } == true
    }
    preparedRecipe = nil; preparedFingerprint = nil
    do {
      let settings = try clipLibraryRuntime(for: clip)
      _ = try await preflightClipVideoProcessing(clip)
      if clip.engine == .ltx25, !settings.usesNativeLTX25,
        let leader = try project.continuousSceneMembers(for: clip).first,
        (leader.continuity?.sceneDecodeMode ?? "single") != "single" {
        throw StudioError.invalid("Bounded scene decoding requires Swift LTX 2.5. Enable it or choose Full decode.")
      }
      let nativeRelay = clip.usesNativeMovieUpscaler
      if clip.inferredTask == "video_upscale", !nativeRelay, !settings.usesNativeLTX25 { throw StudioError.invalid("LTX movie upscaling requires Swift LTX 2.5. Enable its native runtime.") }
      let body = try payload()
      let nativeLTX = !nativeRelay && clip.engine == .ltx25 && settings.usesNativeLTX25
      let nativeH3 = clip.engine == .h3 && settings.usesNativeH3
      let describeCommand = nativeRelay ? (clip.usesReCaVSR ? "recavsr-native-describe" : "relay-native-describe")
        : nativeLTX ? "ltx-native-describe" : nativeH3 ? "h3-native-describe" : "describe-generation"
      var description = try await descriptionBridge.invoke(describeCommand, runtime: settings, payload: body)
      guard isCurrent() else {
        notice = "Preflight stopped because its project or clip changed. Prepare the current clip again."
        return
      }
      description["studioInput"] = key
      description["studioEngine"] = clip.engine.rawValue
      description["studioTask"] = clip.inferredTask
      description["studioProfile"] = clip.profileID
      generationDescriptions[clip.id] = description
      let snapshot = signature(for: clip)
      let destination = dataDirectory.appendingPathComponent("Jobs/\(requestID.uuidString)/prepared")
      let prepareCommand = nativeRelay ? (clip.usesReCaVSR ? "recavsr-native-prepare" : "relay-native-prepare")
        : nativeLTX ? "ltx-native-prepare" : nativeH3 ? "h3-native-prepare" : "prepare"
      var r = try await bridge.invoke(prepareCommand, runtime: settings, payload: body, output: destination)
      if nativeLTX || nativeH3, let recipePath = r["recipePath"] as? String {
        _ = try await bridge.invoke(nativeH3 ? "h3-native-preflight" : "ltx-native-preflight",
          runtime: settings, payload: ["recipePath": recipePath],
          output: destination.deletingLastPathComponent().appendingPathComponent("render"))
        var report = r["report"] as? [String: Any] ?? [:]
        report["nativeRuntime"] = "swift-mlx"
        r["report"] = report
      }
      guard isCurrent(), signature(for: clip) == snapshot else {
        notice = "Clip changed during preflight. Prepare it again."
        return
      }
      preparedRecipe = r["recipePath"] as? String
      preparedPrompt = r["prompt"] as? String ?? ""
      preparedReport = String(decoding: try JSONSerialization.data(withJSONObject: r["report"] ?? [:],
        options: [.prettyPrinted, .sortedKeys]), as: UTF8.self)
      if let i = project.clips.firstIndex(where: { $0.id == clip.id }) {
        project.clips[i].validatedSignature = snapshot
      }
      validationErrors[clip.id] = nil
      preparedFingerprint = snapshot
      notice = nativeRelay ? clip.nativeMovieUpscalerName + " is ready to upscale the source movie."
        : "Preflight passed. Review the exact prompt, then render."
    } catch {
      guard isCurrent() else { return }
      self.error = error.localizedDescription
      validationErrors[clip.id] = error.localizedDescription
    }
  }
  func renderPrepared() async {
    if selectedClip?.engine == .drawThings { await renderDrawThingsClip(); return }
    guard !operationBusy, let path = preparedRecipe, let c = selectedClip else { return }
    let session = documentSessionID
    let projectID = project.id
    let submittedSignature = signature(for: c)
    let settings = runtime
    let requestID = UUID()
    activeNativeRequest = requestID
    defer { if activeNativeRequest == requestID { activeNativeRequest = nil } }
    do {
      let settings = try clipLibraryRuntime(for: c)
      guard signature(for: c) == preparedFingerprint else {
        throw StudioError.invalid("Clip changed. Prepare it again before rendering.")
      }
      let processingPlan = try await preflightClipVideoProcessing(c)
      guard documentSessionID == session, project.id == projectID, project.clips.first(where: { $0.id == c.id }) == c else {
        throw StudioError.invalid("Clip changed during processing admission. Prepare the current clip again.")
      }
      let destination = URL(fileURLWithPath: path).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("render")
      let prompt = preparedPrompt
      let prepared = (try? JSONSerialization.jsonObject(with: Data(preparedReport.utf8))) as? [String: Any]
      let resolved = prepared ?? generationDescriptions[c.id]
      let generationSettings = resolved?["generation"].flatMap {
        try? JSONDecoder().decode(GenerationDescriptor.self,
          from: JSONSerialization.data(withJSONObject: $0))
      }
      let resolvedFingerprint = prepared?["resolvedFingerprint"] as? String
      let sceneClips = try project.continuousSceneMembers(for: c)
      let sceneKey = sceneClips.isEmpty ? "" : continuousSceneDependencyKey(for: c)
      let sceneReport = try prepared?["scene"].map { try ContinuousSceneRenderReport.decode($0) }
      if !sceneClips.isEmpty && sceneReport == nil {
        throw StudioError.invalid("Prepare the complete continuous scene before rendering.")
      }
      // Native publication is immutable; each take gets its own destination.
      let nativeRelay = c.usesNativeMovieUpscaler
      let nativeLTX = !nativeRelay && c.engine == .ltx25 && settings.usesNativeLTX25
      let nativeH3 = c.engine == .h3 && settings.usesNativeH3
      if nativeLTX || nativeH3 { nativePreviewOwner = (requestID, session, projectID, c.id) }
      defer { if nativePreviewOwner?.request == requestID { nativePreviewOwner = nil } }
      let renderDestination = sceneClips.isEmpty && !nativeLTX && !nativeH3 && !nativeRelay ? destination
        : destination.appendingPathComponent(requestID.uuidString)
      if nativeH3 {
        try FileManager.default.createDirectory(at: renderDestination.deletingLastPathComponent(),
          withIntermediateDirectories: true)
      }
      let r = try await bridge.invoke(
        nativeRelay ? (c.usesReCaVSR ? "recavsr-native-render" : "relay-native-render")
          : nativeLTX ? "ltx-native-render" : nativeH3 ? "h3-native-render" : "render",
        runtime: settings, payload: ["recipePath": path], output: renderDestination)
      guard let video = r["video"] as? String else {
        throw StudioError.invalid("Renderer did not return a movie.")
      }
      let reCaReceipt = c.usesReCaVSR ? try await Self.verifyReCaVSRResult(output: video, recipe: path) : nil
      try Task.checkCancellation()
      let info: [String: Any]
      if nativeLTX || nativeH3 || nativeRelay {
        info = try await Self.inspectNativeMovie(video, requiresAudio: !nativeRelay)
      }
      else { info = try await bridge.invoke("inspect", runtime: settings, payload: ["path": video]) }
      if !sceneClips.isEmpty {
        try receiveContinuousScene(result: r, media: info, prepared: sceneReport!,
          clips: sceneClips, requestKey: sceneKey, projectID: projectID, session: session,
          recipePath: path, generation: generationSettings, resolvedFingerprint: resolvedFingerprint)
        return
      }
      if r["scene"] != nil {
        throw StudioError.invalid("The renderer returned an unexpected scene. Movie saved at \(video)")
      }
      var renderedDuration = info["duration"] as? Double ?? c.duration
      var renderedStart = 0.0
      if nativeRelay {
        // The exported timeline already matches the selected interval, including any leading audio.
        renderedDuration = info["duration"] as? Double ?? 0
      } else if let start = r["usable_source_in"] as? Double, let duration = r["usable_duration"] as? Double {
        renderedStart = start
        renderedDuration = duration
      } else if !c.extensionSource.isEmpty && !nativeH3 {
        // Swift H3 publishes only the newly generated interval. Legacy
        // extension renderers publish the source followed by that interval.
        let source = try await bridge.invoke(
          "inspect", runtime: settings, payload: ["path": c.extensionSource])
        let sourceDuration = source["duration"] as? Double ?? 0
        renderedDuration -= sourceDuration
        if c.extensionDirection == "after" { renderedStart = sourceDuration }
      }
      let continuationArtifact = try (r["continuation_artifact"] as? [String: Any]).map {
        try JSONDecoder().decode(ContinuationArtifact.self, from: JSONSerialization.data(withJSONObject: $0))
      }
      guard renderedDuration.isFinite, renderedDuration > 0, renderedStart.isFinite, renderedStart >= 0 else {
        throw StudioError.invalid("The extension returned no new frames.")
      }
      let metadata = r["metadata"] as? [String: Any] ?? [:]
      let jointArtifact:H3JointLatentArtifact?
      if nativeH3 {
        let bytes=try JSONSerialization.data(withJSONObject:metadata)
        jointArtifact=try await Task.detached {
          try H3JointLatentArtifact.adopt(metadata:JSONSerialization.jsonObject(with:bytes) as? [String:Any] ?? [:])
        }.value
      } else {jointArtifact=nil}
      let generationConfig = metadata["generation"] as? [String: Any] ?? [:]
      let automaticDuration = try nativeLTX ? NativeLTXAutomaticDurationAcceptance.duration(
        prepared: prepared, result: r,
        measuredVideoDuration: info["videoDuration"] as? Double ?? info["duration"] as? Double ?? 0,
        measuredContainerDuration: info["duration"] as? Double ?? 0,
        measuredFPS: info["fps"] as? Double ?? 0) : nil
      let movieDuration = try nativeRelay ? renderedDuration
        : nativeLTX ? NativeLTXMovieAcceptance.duration(prepared:prepared,result:r,media:info) : nil
      let motionDuration=try nativeH3 ? NativeH3MotionFidelityAcceptance.duration(prepared:prepared,result:r,media:info) : nil
      if let motionDuration {renderedStart=0;renderedDuration=motionDuration}
      let preserveEditorialDuration = !nativeRelay && ((prepared?["preserveEditorialDuration"] as? Bool)
        ?? ([Engine.ltx23, .ltx25].contains(c.engine) && c.extensionSource.isEmpty
          && c.extensionDirection.isEmpty && c.continuityMode != "motion"
          && generationConfig["duration_mode"] as? String != "automatic"))
      let measuredFPS = info["fps"] as? Double ?? prepared?["nativeFPS"] as? Double ?? 24
      let tolerance = 0.5 / (measuredFPS.isFinite && measuredFPS > 0 ? measuredFPS : 24)
      let mediaDuration = info["duration"] as? Double ?? renderedStart + renderedDuration
      let tooShort = preserveEditorialDuration && (
        renderedDuration + tolerance < c.duration || renderedStart + c.duration > mediaDuration + tolerance)
      guard documentSessionID == session, project.id == projectID,
        let current = project.clips.first(where: { $0.id == c.id }) else {
        throw StudioError.invalid("The destination project or clip changed. The completed video is saved at \(video)")
      }
      let stillCurrent = current.matchesGenerationSubmission(c) && signature(for: current) == submittedSignature
      var finishedClip = c
      finishedClip.duration = motionDuration ?? movieDuration ?? automaticDuration ?? (nativeH3 && continuationArtifact != nil && r["use_complete_duration"] as? Bool == true
        ? renderedDuration : preserveEditorialDuration ? c.duration : min(c.duration, renderedDuration))
      let finishedSignature = signature(for: finishedClip)
      change { p in
        guard let i = p.clips.firstIndex(where: { $0.id == c.id }) else { return }
        p.clips[i].versions.append(
          RenderVersion(path: video, seed: c.seed, prompt: prompt, recipePath: path,
                        stats: RenderStats(result: r), generationSettings: generationSettings,
                        resolvedFingerprint: resolvedFingerprint, usableSourceIn: renderedStart,
                        usableDuration: renderedDuration, continuationArtifact: continuationArtifact,jointLatentArtifact:jointArtifact))
        if stillCurrent && !tooShort {
          p.clips[i].sourcePath = video
          p.clips[i].sourceIn = renderedStart
          p.clips[i].duration = finishedClip.duration
          p.clips[i].renderedSignature = finishedSignature
        }
        var asset = MediaAsset(
          name: c.name + " render", kind: .video, path: video, scope: .clip, owner: c.id)
        asset.duration = motionDuration ?? movieDuration ?? automaticDuration ?? (preserveEditorialDuration ? mediaDuration : min(c.duration, renderedDuration))
        if nativeRelay { asset.fps = measuredFPS }
        asset.upscaleReceipt = reCaReceipt
        p.assets.append(asset)
      }
      if tooShort {
        throw StudioError.invalid("Generated take is shorter than the planned shot. Timeline timing was preserved; the take is saved in clip versions and at \(video).")
      }
      if stillCurrent && selectedClipID == c.id {
        if finishedClip.duration != c.duration, let accepted = selectedClip {
          // Exact frame durations can replace the editor's rounded seconds. Refresh
          // the resolved input key before recording the completed take's signature.
          let acceptedKey = generationRequestKey(for: accepted)
          await describeGeneration()
          guard documentSessionID == session, project.id == projectID else { return }
          if let index = project.clips.firstIndex(where: { $0.id == c.id }),
            project.clips[index] == accepted,
            generationRequestKey(for: project.clips[index]) == acceptedKey,
            generationDescriptions[c.id]?["studioInput"] as? String == acceptedKey {
            project.clips[index].renderedSignature = signature(for: project.clips[index])
            changed()
          }
        }
        guard selectedClipID == c.id else { return }
        showPrompt = false
        refreshPreview()
      }
      if stillCurrent, let accepted = project.clips.first(where: { $0.id == c.id }) {
        guard documentSessionID == session, project.id == projectID else { return }
        try await processAcceptedClipVideo(videoProcessingDestination(for: accepted), plan: processingPlan)
      }
      notice = stillCurrent ? (processingPlan == nil ? "Render complete. Added to clip versions and Clip Assets." : "Generation and upscale complete. Original retained in Versions.")
        : "Render saved as a version. The clip changed during generation; prepare its new settings."
    } catch { self.error = error.localizedDescription }
  }
  func extend(_ direction: String) {
    guard let old = selectedClip, !old.sourcePath.isEmpty else {
      error = "Render or import a movie before extending it."
      return
    }
    var c = Clip(
      name: old.name + " · extension", engine: old.engine == .movie ? .ltx25 : old.engine)
    c.prompt = old.prompt
    c.generationSelection = GenerationSelection(task: "extension")
    c.extensionDirection = direction
    c.extensionSource = old.sourcePath
    c.extensionClipID = old.id
    c.generationWidth = old.generationWidth
    c.generationHeight = old.generationHeight
    change { p in
      let i = p.clips.firstIndex(where: { $0.id == old.id })!
      p.clips.insert(c, at: direction == "before" ? i : i + 1)
    }
    select(c.id)
    showPrompt = true
  }
  func exportMovie() {
    let panel = NSSavePanel()
    let f = project.settings.format
    panel.nameFieldStringValue =
      project.name + (f == .pngSequence ? "-frames" : f == .mp4 ? ".mp4" : ".mov")
    guard panel.runModal() == .OK, let url = panel.url else { return }
    Task { await export(to: url) }
  }
  func export(to url: URL) async {
    do {
      _ = try await bridge.invoke("export", runtime: runtime, payload: try payload(), output: url)
      notice = "Exported \(url.lastPathComponent)"
      NSWorkspace.shared.activateFileViewerSelecting([url])
    } catch { self.error = error.localizedDescription }
  }
}
