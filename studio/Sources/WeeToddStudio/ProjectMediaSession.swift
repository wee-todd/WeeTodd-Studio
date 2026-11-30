import AVFoundation
import Combine
import Foundation
import StudioCore

/// Bindings in a departing viewer keep this session, even after a new project becomes active.
@MainActor final class ProjectReviewSelection: ObservableObject, Identifiable {
  let id = UUID()
  let entryID: UUID?
  @Published private(set) var review: ProjectMediaReview
  var didEdit: (() -> Void)?

  init(entryID: UUID?, review: ProjectMediaReview) {
    self.entryID = entryID
    self.review = review
  }

  func edit(_ change: (inout ProjectMediaReview) -> Void) {
    var value = review
    change(&value)
    guard value != review else { return }
    review = value
    didEdit?()
  }
}

@MainActor final class ProjectMediaSession: ObservableObject {
  @Published private(set) var catalog: ProjectReviewCatalog
  @Published private(set) var entryID: UUID?
  @Published private(set) var selection: ProjectReviewSelection?
  @Published var warning: String?
  private let file: URL
  private var saveTask: Task<Void, Never>?
  private var needsSave = false
  private var catalogReadable = true

  init(directory: URL) {
    file = directory.appendingPathComponent("ProjectMediaCatalog.json")
    do { catalog = try ProjectReviewCatalog.read(from: file) }
    catch {
      catalog = ProjectReviewCatalog()
      catalogReadable = false
      warning = "The project list could not be read. Your existing catalog is preserved. " + error.localizedDescription
    }
  }

  func capture() {
    NotificationCenter.default.post(name: Notification.Name("WeeToddReviewWillNavigate"), object: nil)
    flush()
  }

  func flush() {
    saveTask?.cancel()
    saveTask = nil
    guard needsSave, catalogReadable else { return }
    if let selection, let id = selection.entryID {
      catalog.recordReview(selection.review, entryID: id)
    }
    do {
      try catalog.write(to: file)
      needsSave = false
    } catch {
      warning = "Could not save the project list or review position. " + error.localizedDescription
    }
  }

  private func changed() {
    needsSave = true
    guard saveTask == nil else { return }
    saveTask = Task { [weak self] in
      try? await Task.sleep(for: .milliseconds(800))
      guard !Task.isCancelled else { return }
      self?.flush()
    }
  }

  func opened(_ project: StudioProject, at url: URL?) {
    capture()
    selection = nil
    if let url {
      entryID = catalog.recordOpen(at: url, projectID: project.id, name: project.name)
    } else {
      catalog.lastOpenedID = nil
      entryID = nil
    }
    needsSave = true
    flush()
  }

  func restored(_ entry: ReviewedProject) {
    entryID = entry.id
    selection = nil
  }

  func saved(_ project: StudioProject, at url: URL, previousURL: URL?, confirmedEntryID: UUID? = nil) {
    capture()
    let previous = previousURL?.standardizedFileURL == url.standardizedFileURL ? entryID : nil
    let id = catalog.recordSave(at: url, projectID: project.id, name: project.name, previousEntryID: previous,
      confirmedEntryID: confirmedEntryID)
    entryID = id
    if let state = selection?.review {
      setSelection(state)
    }
    needsSave = true
    flush()
  }

  func restoreSelection(in items: [ProjectReviewMedia]) {
    if let selection, items.contains(where: { $0.id == selection.review.mediaID }) { return }
    let entry = catalog.projects.first { $0.id == entryID }
    if let last = entry?.lastReview, items.contains(where: { $0.id == last.mediaID }) {
      setSelection(last)
    } else if let item = items.first(where: { $0.approvedReference }) ?? items.first {
      select(item.id)
    } else {
      capture()
      selection = nil
    }
  }

  func select(_ id: ProjectReviewMediaID) {
    guard selection?.review.mediaID != id else { return }
    capture()
    let entry = catalog.projects.first { $0.id == entryID }
    setSelection(entry?.review(for: id) ?? ProjectMediaReview(mediaID: id))
    needsSave = true
    flush()
  }

  private func setSelection(_ state: ProjectMediaReview) {
    let current = ProjectReviewSelection(entryID: entryID, review: state)
    current.didEdit = { [weak self, weak current] in
      guard let self, let current, self.selection === current else { return }
      self.changed()
    }
    selection = current
  }

  func pin(_ entry: ReviewedProject) {
    catalog.setPinned(!entry.isPinned, entryID: entry.id)
    needsSave = true
    flush()
  }

  func archive(_ entry: ReviewedProject) {
    catalog.setArchived(!entry.isArchived, entryID: entry.id)
    needsSave = true
    flush()
  }

  func relocate(_ entry: ReviewedProject, to url: URL, project: StudioProject) throws {
    try catalog.relocate(entryID: entry.id, to: url, projectID: project.id)
    needsSave = true
    flush()
  }
}
