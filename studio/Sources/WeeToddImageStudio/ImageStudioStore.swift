import Foundation
import SwiftUI
import StudioCore

struct RecentImageProject: Identifiable {
  var id: URL { folder }
  let folder: URL
  let title: String
}

@MainActor final class ImageStudioStore: ObservableObject {
  typealias Runner = ([H3ImageAgentTurn], [URL], Int, Int, UInt64, URL, URL, H3ImageResolutionMode,
    URL?, String?, GeneratedStillFormat, (@Sendable (H3ImageAgentPreview) -> Void)?, @escaping @Sendable (String) -> Void) async throws -> H3ImageAgentResult

  @Published private(set) var project: ImageProject?
  @Published private(set) var folder: URL?
  @Published private(set) var recent: [RecentImageProject] = []
  @Published private(set) var modelRoot: URL?
  @Published private(set) var missingModels: [String] = []
  @Published private(set) var runningChatID: UUID?
  @Published private(set) var runningFolder: URL?
  @Published private var renderedPreview: H3ImageAgentPreview?
  var livePreview: H3ImageAgentPreview? {
    guard runningFolder == folder, runningChatID == project?.selectedChatID,
      let activeID, project?.exchanges.contains(where: { $0.id == activeID }) == true else { return nil }
    return renderedPreview
  }
  @Published private(set) var progress = ""
  @Published private(set) var importing = false
  @Published var notice: String?
  @Published private(set) var recording: Bool
  @Published private(set) var trainingEpoch: UUID
  @Published var previewID: UUID?
  @Published var imageDetail: ImageDetailSelection?
  @Published var focusedGeneration: GenerationFocus?
  @Published private(set) var globalCanvas: ImageCanvas
  @Published private(set) var globalSeed: String
  @Published private(set) var globalMasterFormat: GeneratedStillFormat
  @Published private(set) var embeddingPolicy: ReferenceEmbeddingPolicy
  @Published var embeddingQuestions: [ReferenceEmbeddingRequest] = []
  @Published var embeddingStates: [URL: String] = [:]
  var embeddingQueue: [ReferenceEmbeddingRequest] = []
  var preparationTask: Task<Void, Never>?
  var embeddingScan: Task<Void, Never>?
  var scanID = UUID()
  let prepareReferenceFile: @Sendable (URL, URL, URL) async throws -> Void
  let checkReferenceFile: @Sendable (URL, URL) -> Bool
  var activeTurnID: UUID? { runningFolder == folder && runningChatID == project?.selectedChatID ? activeID : nil }


  private let dataDirectory: URL
  private let defaults: UserDefaults
  private let run: Runner
  private var job: Task<Void, Never>?
  private var draftSave: Task<Void, Never>?
  private var activeID: UUID?
  private var recordingSession = UUID()
  private var training: H3AgentTrainingStore { H3AgentTrainingStore(directory: dataDirectory.appendingPathComponent("Training")) }
  var busy: Bool { runningFolder != nil }

  init(dataDirectory: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    .appendingPathComponent("WeeTodd Image Studio"), defaults: UserDefaults = .standard,
    prepareReference: @escaping @Sendable (URL, URL, URL) async throws -> Void = { try await H3ImageAgent.prepareReference($0, modelRoot: $1, cacheDirectory: $2) },
    checkReference: @escaping @Sendable (URL, URL) -> Bool = { H3ImageAgent.isReferencePrepared($0, cacheDirectory: $1) },
    runner: @escaping Runner = H3ImageAgent.run) {
    self.dataDirectory = dataDirectory; self.defaults = defaults; run = runner
    prepareReferenceFile = prepareReference; checkReferenceFile = checkReference
    globalCanvas = defaults.data(forKey: "globalImageCanvas").flatMap { try? JSONDecoder().decode(ImageCanvas.self, from: $0) } ?? .square
    globalSeed = defaults.string(forKey: "globalImageSeed") ?? ""
    globalMasterFormat = defaults.string(forKey: GeneratedStillFormat.preference).flatMap(GeneratedStillFormat.init(rawValue:)) ?? .quality100
    embeddingPolicy = defaults.string(forKey: "imageReferenceEmbeddingPolicy").flatMap(ReferenceEmbeddingPolicy.init(rawValue:)) ?? .ask
    recording = defaults.bool(forKey: "recordAgentExamples")
    trainingEpoch = defaults.string(forKey: "trainingEpoch").flatMap(UUID.init(uuidString:)) ?? UUID()
    defaults.set(trainingEpoch.uuidString, forKey: "trainingEpoch")
    if let savedRoot = defaults.string(forKey: "imageModelLibrary") { modelRoot = URL(fileURLWithPath: savedRoot) }
    else {
      let candidates = MOSSModelDiscovery.mountedLibraries()
      modelRoot = candidates.first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("WeeTodd/H3").path) }
        ?? candidates.first { FileManager.default.fileExists(atPath: $0.path) }
    }
    let paths = defaults.stringArray(forKey: "imageProjects") ?? []
    let titles = defaults.dictionary(forKey: "imageProjectTitles") as? [String: String] ?? [:]
    var recentFolders = Set<String>()
    recent = paths.compactMap { path in
      let folder = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL.resolvingSymlinksInPath()
      guard recentFolders.insert(folder.path).inserted else { return nil }
      return RecentImageProject(folder: folder, title: titles[path] ?? folder.lastPathComponent)
    }
    if let first = recent.first { open(first.folder) }
    else { create(title: "Untitled project") }
  }

  func setModelRoot(_ url: URL) {
    modelRoot = url.standardizedFileURL
    defaults.set(modelRoot?.path, forKey: "imageModelLibrary")
    checkModels()
  }

  func setEmbeddingPolicy(_ policy: ReferenceEmbeddingPolicy) {
    embeddingPolicy = policy
    defaults.set(policy.rawValue, forKey: "imageReferenceEmbeddingPolicy")
  }

  func setDefaults(canvas: ImageCanvas, seed: String, format: GeneratedStillFormat) {
    let seed = seed.trimmingCharacters(in: .whitespacesAndNewlines)
    guard seed.isEmpty || UInt32(seed) != nil else { return }
    globalCanvas = canvas; globalSeed = seed; globalMasterFormat = format
    defaults.set(try? JSONEncoder().encode(canvas), forKey: "globalImageCanvas")
    defaults.set(seed, forKey: "globalImageSeed")
    defaults.set(format.rawValue, forKey: GeneratedStillFormat.preference)
  }

  func checkModels() {
    let canvas = project?.draft.canvas ?? .square
    missingModels = modelRoot.map {
      H3ImageAgentModelPaths(root: $0).missingFiles(mode: canvas.mode, width: canvas.width, height: canvas.height)
    } ?? []
  }

  func create(title: String) {
    do {
      try flushDraft()
      let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !title.isEmpty else { throw ProjectIssue("Enter a project name.") }
      var document = ImageProject(title: title)
      document.draft.canvas = globalCanvas; document.draft.seed = globalSeed
      let destination = dataDirectory.appendingPathComponent("Projects/" + document.id.uuidString, isDirectory: true)
      try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
      try document.write(destination)
      select(document, folder: destination)
    } catch { notice = error.localizedDescription }
  }

  func open(_ url: URL) {
    do {
      try flushDraft()
      let destination = url.standardizedFileURL.resolvingSymlinksInPath()
      var document = try ImageProject.read(destination)
      var recovered = false
      for c in document.chats.indices {
        for i in document.chats[c].exchanges.indices where document.chats[c].exchanges[i].state == .running &&
          !(runningFolder == destination && document.chats[c].exchanges[i].id == activeID) {
          document.chats[c].exchanges[i].state = .interrupted
          document.chats[c].exchanges[i].issue = "Image Studio closed before this turn finished. Restore the request to try again."
          recovered = true
        }
      }
      if recovered { try document.write(destination) }
      select(document, folder: destination)
    } catch { notice = "Couldn’t open this project. " + error.localizedDescription }
  }

  private func select(_ document: ImageProject, folder: URL) {
    self.folder = folder; project = document
    imageDetail = nil; focusedGeneration = nil
    refreshEmbeddingStates()
    checkModels()
    previewID = document.exchanges.last(where: { $0.imagePath != nil })?.id
    recent.removeAll { $0.folder == folder }
    recent.insert(RecentImageProject(folder: folder, title: document.title), at: 0)
    saveRecent()
  }

  private func saveRecent() {
    defaults.set(recent.map(\.folder.path), forKey: "imageProjects")
    defaults.set(Dictionary(uniqueKeysWithValues: recent.map { ($0.folder.path, $0.title) }), forKey: "imageProjectTitles")
  }

  func rename(projectID: UUID, to name: String) throws {
    let title = name.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !title.isEmpty else { throw ProjectIssue("Enter a project name.") }
    guard let folder, project?.id == projectID else { throw ProjectIssue("Select the project you want to rename.") }
    try update(folder: folder, projectID: projectID) { $0.title = title }
    if let index = recent.firstIndex(where: { $0.folder == folder }) {
      recent[index] = RecentImageProject(folder: folder, title: title)
      saveRecent()
    }
  }

  func newChat() {
    var chat = ImageChat(id: UUID())
    chat.draft.canvas = globalCanvas; chat.draft.seed = globalSeed
    switchChat(to: chat, creating: true)
  }

  func openChat(_ id: UUID) {
    guard let project, project.selectedChatID != id, let chat = project.chats.first(where: { $0.id == id }) else { return }
    switchChat(to: chat, creating: false)
  }

  private func switchChat(to chat: ImageChat, creating: Bool) {
    guard let folder, let project else { return }
    do {
      try flushDraft()
      try update(folder: folder, projectID: project.id) { document in
        if creating { document.chats.append(chat) }
        document.selectedChatID = chat.id
      }
      checkModels()
      imageDetail = nil; focusedGeneration = nil
      previewID = chat.exchanges.last(where: { $0.imagePath != nil })?.id
    } catch { notice = error.localizedDescription }
  }

  func editDraft(in chatID: UUID? = nil, _ change: (inout ImageDraft) -> Void) {
    guard let selected = project?.selectedChatID, chatID == nil || chatID == selected else { return }
    let previousCanvas = project!.draft.canvas
    change(&project!.draft)
    if previousCanvas != project!.draft.canvas { checkModels() }
    draftSave?.cancel()
    draftSave = Task {
      do { try await Task.sleep(nanoseconds: 300_000_000); try flushDraft() }
      catch is CancellationError {} catch { notice = error.localizedDescription }
    }
  }

  func flushDraft() throws {
    guard let pending = draftSave else { return }
    pending.cancel()
    if let folder, let project { try project.write(folder) }
    draftSave = nil
  }

  func update(folder destination: URL, projectID: UUID, _ change: (inout ImageProject) throws -> Void) throws {
    var document: ImageProject
    if folder == destination, let project { document = project } else { document = try ImageProject.read(destination) }
    guard document.id == projectID else { throw ProjectIssue("The original project has been replaced. Its take files are in \(destination.path).") }
    try change(&document)
    try document.write(destination)
    if folder == destination { project = document }
  }

  func attach(_ files: [URL]) async {
    guard let folder, let project, !importing, !files.isEmpty else { return }
    importing = true
    defer { importing = false }
    do {
      let refs = try await Task.detached(priority: .userInitiated) { try ImageProject.importReferences(files, into: folder, existing: project.references) }.value
      var added: [ProjectReference] = []
      try update(folder: folder, projectID: project.id) { document in
        guard let c = document.chats.firstIndex(where: { $0.id == project.selectedChatID }) else { throw ProjectIssue("The original chat is missing.") }
        for ref in refs {
          if !document.references.contains(where: { $0.path == ref.path }) {
            document.references.append(ref); added.append(ref)
          }
          if document.chats[c].draft.references.count < 4 && !document.chats[c].draft.references.contains(where: { $0.path == ref.path }) {
            document.chats[c].draft.references.append(ref)
          }
        }
      }
      importedReferences(added, folder: folder, projectID: project.id)
    } catch { notice = error.localizedDescription }
  }

  func restore(_ turn: ImageExchange) {
    editDraft {
      $0.text = turn.user; $0.canvas = turn.canvas; $0.seed = String(turn.seed); $0.references = turn.references
    }
  }

  func useAsReference(_ turn: ImageExchange) {
    guard let path = turn.imagePath, let project, let folder else { return }
    let ref = project.references.first { $0.path == path } ?? ProjectReference(id: UUID(), name: "Generated image", path: path)
    do {
      try update(folder: folder, projectID: project.id) { document in
        if !document.references.contains(where: { $0.path == path }) { document.references.append(ref) }
        if !document.draft.references.contains(where: { $0.path == path }) {
          guard document.draft.references.count < 4 else { throw ProjectIssue("Choose up to four references per turn.") }
          document.draft.references.append(ref)
        }
      }
      if !project.references.contains(where: { $0.path == path }) { importedReferences([ref], folder: folder, projectID: project.id) }
    } catch { notice = error.localizedDescription }
  }

  func send(in chatID: UUID? = nil) {
    guard let project, chatID == nil || chatID == project.selectedChatID else { return }
    _ = submit(project.draft, source: nil, masterFormat: globalMasterFormat)
  }

  @discardableResult
  func regenerate(_ original: ImageExchange, prompt: String, canvas: ImageCanvas, seed: String,
    references: [ProjectReference], masterFormat: GeneratedStillFormat) -> Bool {
    guard let project, project.exchanges.contains(where: { $0.id == original.id && $0.imagePath != nil }) else {
      notice = "Open the chat containing the original generation."; return false
    }
    return submit(.init(text: prompt, references: references, canvas: canvas, seed: seed), source: original.id, masterFormat: masterFormat)
  }

  private func submit(_ draft: ImageDraft, source: UUID?, masterFormat: GeneratedStillFormat) -> Bool {
    guard let project, let folder, !busy, !importing else { notice = "Wait for the current task to finish."; return false }
    let input = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !input.isEmpty else { return false }
    guard let modelRoot else { notice = "Choose your local ai-models folder in Model Library."; return false }
    guard draft.validSeed else { notice = "Enter a seed from 0 through 4294967295, or leave it blank for a random seed."; return false }
    guard draft.references.count <= 4, Set(draft.references.map(\.path)).count == draft.references.count else {
      notice = "Choose up to four distinct reference images."; return false
    }
    let exchange = ImageExchange(id: UUID(), submitted: Date(), user: input, references: draft.references,
      canvas: draft.canvas, seed: draft.fixedSeed ?? .random(in: .min ... .max), regeneratedFrom: source, masterFormat: masterFormat)
    let exactPrompt = source == nil ? nil : draft.text
    let messages = project.history + [H3ImageAgentTurn(role: "user", content: exchange.userContent)]
    let request = ImageTurnRequest(messages: messages, references: draft.references,
      width: draft.canvas.size.width, height: draft.canvas.size.height, seed: exchange.seed, modelRoot: modelRoot, resolutionMode: exchange.canvas.mode,
      renderPrompt: exactPrompt, regeneratedFrom: source, masterFormat: masterFormat)
    do {
      let references = try draft.references.map { try ImageProject.file($0.path, in: folder) }
      for ref in references where !FileManager.default.isReadableFile(atPath: ref.path) {
        throw ProjectIssue("A reference file is missing. Remove it and attach the original again.")
      }
      let cache = try Self.cacheDirectory(in: folder)
      let take = try ImageProject.file(exchange.takePath, in: folder)
      try FileManager.default.createDirectory(at: take, withIntermediateDirectories: true)
      try ImageProject.write(request, to: take.appendingPathComponent("request.json"))
      try update(folder: folder, projectID: project.id) { document in
        document.exchanges.append(exchange)
        if source == nil { document.draft.text = "" }
      }
      focusedGeneration = nil; activeID = exchange.id; runningChatID = project.selectedChatID; runningFolder = folder; progress = "Starting H3…"
      let recordingTicket = recording && source == nil ? recordingSession : nil
      let output = take.appendingPathComponent("Output", isDirectory: true)
      job = Task { [self] in
        defer {
          renderedPreview = nil; activeID = nil; runningChatID = nil; runningFolder = nil; job = nil; progress = ""
          if self.folder == folder, !draft.references.isEmpty { refreshEmbeddingStates(for: draft.references) }
          startNextPreparation()
        }
        var finished = exchange
        do {
          try Task.checkCancellation()
          if let preparationTask {
            progress = "Waiting for reference preparation"
            await preparationTask.value
            try Task.checkCancellation()
          }
          let result = try await run(messages, references, request.width, request.height, UInt64(request.seed), modelRoot, output, exchange.canvas.mode,
            cache, exactPrompt, masterFormat, { frame in
            Task { @MainActor in
              guard self.activeID == exchange.id, self.job?.isCancelled == false else { return }
              if case let .sampling(step, _) = frame.stage, let previous = self.renderedPreview {
                if previous.stage == .upscaling { return }
                if case let .sampling(last, _) = previous.stage, step <= last { return }
              }
              self.renderedPreview = frame
            }
          }) { line in
            Task { @MainActor in if self.activeID == exchange.id, self.job?.isCancelled == false { self.progress = line } }
          }
          if result.imageURL == nil { try Task.checkCancellation() }
          if let image = result.imageURL {
            let file = image.standardizedFileURL.resolvingSymlinksInPath()
            let base = output.standardizedFileURL.resolvingSymlinksInPath().path + "/"
            guard file.path.hasPrefix(base), FileManager.default.isReadableFile(atPath: file.path) else {
              throw ProjectIssue("The generated image is missing from this turn’s output folder.")
            }
            finished.imagePath = exchange.takePath + "/Output/" + String(file.path.dropFirst(base.count))
          }
          finished.state = .complete; finished.reply = result.message; finished.renderPrompt = result.prompt
          finished.assistantHistory = result.historyContent
          if recording, recordingTicket == recordingSession {
            do {
              finished.trainingID = try training.record(messages: messages, referenceCount: references.count, result: result, referencePixelsAvailable: !references.isEmpty)
              finished.trainingEpoch = trainingEpoch
            } catch { notice = "The turn finished. Couldn’t save its training example. " + error.localizedDescription }
          }
        } catch {
          let stopped = Task.isCancelled || error is CancellationError
          finished.state = stopped ? .cancelled : .failed
          finished.issue = stopped ? "Stopped. Restore the request to try again." : error.localizedDescription
        }
        do {
          try update(folder: folder, projectID: project.id) { document in
            guard let c = document.chats.firstIndex(where: { $0.id == project.selectedChatID }),
              let index = document.chats[c].exchanges.firstIndex(where: { $0.id == exchange.id }) else { throw ProjectIssue("The original turn is missing.") }
            document.chats[c].exchanges[index] = finished
          }
          if self.folder == folder, self.project?.selectedChatID == project.selectedChatID, finished.imagePath != nil { previewID = finished.id }
        } catch { notice = "Couldn’t save this turn. Its files are in \(take.path). " + error.localizedDescription }
      }
      return true
    } catch { notice = error.localizedDescription; return false }
  }

  func cancel() { job?.cancel(); if busy { renderedPreview = nil; progress = "Stopping…" } }

  func setRecording(_ enabled: Bool) {
    recording = enabled; recordingSession = UUID(); defaults.set(enabled, forKey: "recordAgentExamples")
  }

  func saveFeedback(for turn: ImageExchange, feedback: ImageFeedback) throws {
    guard let id = turn.trainingID, turn.trainingEpoch == trainingEpoch else {
      throw ProjectIssue("This example is no longer in the local training collection.")
    }
    try training.review(id: id, action: feedback.action, message: feedback.message,
      prompt: feedback.action == "render" ? feedback.prompt : nil)
  }

  func priorFeedback(for turn: ImageExchange) throws -> ImageFeedback? {
    guard let id = turn.trainingID, turn.trainingEpoch == trainingEpoch,
      let target = try training.reviewedTarget(id: id) else { return nil }
    return ImageFeedback(action: target.action, message: target.message, prompt: target.prompt ?? "")
  }

  func exportReviewed(to url: URL) async {
    let recordsDirectory = training.directory
    do {
      let count = try await Task.detached(priority: .utility) {
        try H3AgentTrainingStore(directory: recordsDirectory).exportReviewed(to: url)
      }.value
      notice = "Exported \(count) reviewed \(count == 1 ? "example" : "examples") to \(url.lastPathComponent)."
    } catch { notice = error.localizedDescription }
  }

  func clearTraining() {
    do {
      try training.removeAll(); recordingSession = UUID(); trainingEpoch = UUID()
      defaults.set(trainingEpoch.uuidString, forKey: "trainingEpoch")
    } catch { notice = error.localizedDescription }
  }
}
