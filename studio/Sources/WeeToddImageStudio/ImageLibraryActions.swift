import Foundation
import StudioCore

struct GenerationFocus: Identifiable, Equatable {
  let id = UUID()
  let turnID: UUID
}

struct ImageDetailSelection: Identifiable {
  let id = UUID()
  let url: URL
  let turn: ImageExchange?
}

enum ReferenceEmbeddingPolicy: String, CaseIterable {
  case ask, automatic, whenGenerating
  var label: String {
    switch self {
    case .ask: "Ask on upload"
    case .automatic: "Always prepare on upload"
    case .whenGenerating: "Prepare when generating"
    }
  }
}

struct ReferenceEmbeddingRequest: Identifiable {
  let id = UUID()
  let folder: URL
  let projectID: UUID
  let references: [ProjectReference]
}

extension ImageStudioStore {
  func openImage(_ url: URL, turn: ImageExchange? = nil) {
    imageDetail = ImageDetailSelection(url: url, turn: turn)
  }

  func focusGeneration(chatID: UUID, turnID: UUID) {
    guard project?.chats.first(where: { $0.id == chatID })?.exchanges.contains(where: {
      $0.id == turnID && $0.imagePath != nil
    }) == true else { return }
    openChat(chatID)
    guard project?.selectedChatID == chatID else { return }
    focusedGeneration = GenerationFocus(turnID: turnID)
  }

  func toggleReference(_ ref: ProjectReference) {
    guard let project, project.references.contains(where: { $0.path == ref.path }) else { return }
    if project.draft.references.contains(where: { $0.path == ref.path }) {
      editDraft { $0.references.removeAll { $0.path == ref.path } }
    } else if project.draft.references.count < 4 {
      editDraft { $0.references.append(ref) }
    } else { notice = "Four pictures are selected. Remove one from this turn to use another." }
  }

  func discussImage(_ url: URL, turn: ImageExchange?) {
    guard let folder, let project else { return }
    let file = url.standardizedFileURL.resolvingSymlinksInPath()
    let ref = project.references.first { (try? ImageProject.file($0.path, in: folder)) == file }
    guard let path = ref?.path ?? turn?.imagePath,
      (try? ImageProject.file(path, in: folder)) == file else { return }
    let attached = project.draft.references.contains { $0.path == path }
    guard attached || project.draft.references.count < 4 else {
      notice = "Detach a picture before adding this one to the chat."; return
    }
    imageDetail = nil
    if !attached {
      if let ref { toggleReference(ref) }
      else if let turn { useAsReference(turn) }
    }
    editDraft(in: project.selectedChatID) { draft in
      guard let index = draft.references.firstIndex(where: { $0.path == path }),
        draft.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
      draft.text = "What do you see in <Picture \(index + 1)>?"
    }
  }

  func masterFormat(for turn: ImageExchange) -> GeneratedStillFormat {
    if let format = turn.masterFormat { return format }
    if let folder, let receipt = try? ImageProject.file(turn.takePath + "/Output/still/receipt.json", in: folder),
      let data = try? Data(contentsOf: receipt),
      let format = try? JSONDecoder().decode(LegacyMasterFormat.self, from: data) { return format.storageFormat }
    return turn.imagePath?.lowercased().hasSuffix(".png") == true ? .png : .quality100
  }

  func savePrompt(_ text: String) {
    let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !value.isEmpty, let project, let folder else { return }
    do {
      try update(folder: folder, projectID: project.id) { document in
        if !document.savedPrompts.contains(where: { $0.text == value }) {
          document.savedPrompts.insert(SavedImagePrompt(text: value), at: 0)
        }
      }
    } catch { notice = error.localizedDescription }
  }

  func usePrompt(_ text: String) {
    editDraft { draft in
      if draft.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { draft.text = text }
      else { draft.text += "\n\n" + text }
    }
  }

  func deleteSavedPrompt(_ id: UUID) {
    guard let project, let folder else { return }
    do { try update(folder: folder, projectID: project.id) { $0.savedPrompts.removeAll { $0.id == id } } }
    catch { notice = error.localizedDescription }
  }

  var embeddingQuestion: ReferenceEmbeddingRequest? {
    embeddingQuestions.first { $0.folder == folder && $0.projectID == project?.id }
  }

  func answerEmbeddingQuestion(_ request: ReferenceEmbeddingRequest, prepare: Bool) {
    embeddingQuestions.removeAll { $0.id == request.id }
    if prepare { queueEmbeddings(request) }
  }

  func importedReferences(_ references: [ProjectReference], folder: URL, projectID: UUID) {
    guard !references.isEmpty else { return }
    let request = ReferenceEmbeddingRequest(folder: folder, projectID: projectID, references: references)
    switch embeddingPolicy {
    case .ask: embeddingQuestions.append(request)
    case .automatic: queueEmbeddings(request)
    case .whenGenerating: break
    }
  }

  func prepareEmbedding(_ ref: ProjectReference) {
    guard let folder, let project, project.references.contains(where: { $0.path == ref.path }) else { return }
    queueEmbeddings(.init(folder: folder, projectID: project.id, references: [ref]))
  }

  func embeddingStatus(_ ref: ProjectReference) -> String {
    guard let folder else { return "On demand" }
    return embeddingStates[folder.appendingPathComponent(ref.path)] ?? "On demand"
  }

  private func queueEmbeddings(_ batch: ReferenceEmbeddingRequest) {
    guard modelRoot != nil else { notice = "Choose the model library in Studio Settings to prepare reference embeddings."; return }
    for ref in batch.references {
      let key = batch.folder.appendingPathComponent(ref.path)
      if let state = embeddingStates[key], ["Ready", "Queued", "Preparing…"].contains(state) { continue }
      embeddingStates[key] = "Queued"
      embeddingQueue.append(.init(folder: batch.folder, projectID: batch.projectID, references: [ref]))
    }
    startNextPreparation()
  }

  func startNextPreparation() {
    guard !busy, preparationTask == nil, !embeddingQueue.isEmpty, let modelRoot else { return }
    let item = embeddingQueue.removeFirst(), ref = item.references[0]
    let key = item.folder.appendingPathComponent(ref.path)
    embeddingStates[key] = "Preparing…"
    preparationTask = Task {
      defer { preparationTask = nil; startNextPreparation() }
      do {
        let project = self.folder == item.folder ? self.project : try ImageProject.read(item.folder)
        guard project?.id == item.projectID, project?.references.contains(where: { $0.path == ref.path }) == true else {
          throw ProjectIssue("The source project or reference changed.")
        }
        let source = try ImageProject.file(ref.path, in: item.folder)
        let cache = try Self.cacheDirectory(in: item.folder)
        try await prepareReferenceFile(source, modelRoot, cache)
        embeddingStates[key] = "Ready"
      } catch {
        embeddingStates[key] = "Failed · " + error.localizedDescription
      }
    }
  }

  static func cacheDirectory(in folder: URL) throws -> URL {
    try ImageProject.file(H3ImageAgent.referenceCacheDirectory(for: folder).lastPathComponent, in: folder)
  }

  func refreshEmbeddingStates(for subset: [ProjectReference]? = nil) {
    embeddingScan?.cancel()
    scanID = UUID()
    guard let folder, let project, !project.references.isEmpty,
      let cache = try? Self.cacheDirectory(in: folder) else { return }
    let currentScan = scanID, check = checkReferenceFile
    let references = subset ?? project.references
    let startingStates = embeddingStates
    embeddingScan = Task {
      let scan = Task.detached(priority: .utility) {
        var found = Set<URL>()
        if FileManager.default.fileExists(atPath: cache.path) {
          for ref in references {
            if Task.isCancelled { break }
            if let file = try? ImageProject.file(ref.path, in: folder), check(file, cache) {
              found.insert(folder.appendingPathComponent(ref.path))
            }
          }
        }
        return found
      }
      let ready = await withTaskCancellationHandler(operation: { await scan.value }, onCancel: { scan.cancel() })
      guard currentScan == scanID, !Task.isCancelled else { return }
      for ref in references {
        let key = folder.appendingPathComponent(ref.path)
        guard embeddingStates[key] == startingStates[key], embeddingStates[key] != "Preparing…", embeddingStates[key] != "Queued" else { continue }
        if ready.contains(key) { embeddingStates[key] = "Ready" }
        else if embeddingStates[key] == "Ready" { embeddingStates.removeValue(forKey: key) }
      }
    }
  }
}

private struct LegacyMasterFormat: Decodable {
  let storageFormat: GeneratedStillFormat
}
