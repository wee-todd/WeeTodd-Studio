import AVFoundation
import AppKit
import StudioCore
import SwiftUI
import UniformTypeIdentifiers

extension StudioStore {
  func openForReview(_ url: URL) {
    if let match = projectMedia.catalog.match(at: url, projectID: project.id), match.id == projectMedia.entryID {
      if match.isArchived { projectMedia.archive(match) }
      projectURL = url
      enterProjectMedia()
      return
    }
    let previous = documentSessionID
    load(url)
    if previous != documentSessionID { enterProjectMedia() }
  }

  func enterProjectMedia() {
    pausePlayback()
    musicPlayer.pause()
    showProjectMedia = true
  }
}

private enum MediaFilter: String, CaseIterable {
  case all = "All media"
  case approved = "Approved photos"
  case video = "Videos"
}

struct ProjectMediaWorkspace: View {
  @EnvironmentObject private var store: StudioStore
  @ObservedObject var library: ProjectMediaSession
  @State private var projectSearch = ""
  @State private var mediaSearch = ""
  @State private var archived = false
  @State private var filter = MediaFilter.all
  @State private var inventory = [ProjectReviewMedia]()
  @State private var inventoryGeneration = 0

  private var projects: [ReviewedProject] {
    library.catalog.projects.filter {
      $0.isArchived == archived && (projectSearch.isEmpty || $0.name.localizedCaseInsensitiveContains(projectSearch)
        || $0.url.lastPathComponent.localizedCaseInsensitiveContains(projectSearch))
    }
  }

  private var visibleMedia: [ProjectReviewMedia] {
    inventory.filter { row in
      (filter != .approved || row.approvedReference) && (filter != .video || row.kind == .video) &&
        (mediaSearch.isEmpty || row.name.localizedCaseInsensitiveContains(mediaSearch)
          || URL(fileURLWithPath: row.path).lastPathComponent.localizedCaseInsensitiveContains(mediaSearch))
    }
  }

  var body: some View {
    HSplitView {
      projectSidebar.frame(minWidth: 185, idealWidth: 225, maxWidth: 320)
      mediaSidebar.frame(minWidth: 235, idealWidth: 270, maxWidth: 395)
      detail.frame(minWidth: 450, maxWidth: .infinity, maxHeight: .infinity)
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .onChange(of: store.project) { _, _ in inventoryGeneration += 1 }
    .onChange(of: store.globalAssets) { _, _ in inventoryGeneration += 1 }
    .task(id: inventoryGeneration) {
      let document = store.documentSessionID
      let project = store.project
      let assets = store.globalAssets
      let rows = await Task.detached(priority: .userInitiated) { project.reviewMedia(availableAssets: assets) }.value
      guard !Task.isCancelled, document == store.documentSessionID else { return }
      inventory = rows
      library.restoreSelection(in: rows)
    }
    .onChange(of: store.documentSessionID) { _, _ in
      inventoryGeneration += 1
      inventory = []
      mediaSearch = ""
      filter = .all
    }
    .onDisappear { library.capture() }
  }

  private var projectSidebar: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack {
        Text("Projects").font(.title2.weight(.semibold))
        Spacer()
        Button { store.openProject() } label: { Image(systemName: "folder.badge.plus") }
          .accessibilityLabel("Open project").help("Open an existing project").buttonStyle(.borderless)
      }
      TextField("Find a project", text: $projectSearch)
      Picker("Project list", selection: $archived) {
        Text("Recent").tag(false)
        Text("Archived").tag(true)
      }.pickerStyle(.segmented).labelsHidden()
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 4) {
          ForEach(projects) { entry in
            Button { open(entry) } label: {
              HStack(spacing: 8) {
                Image(systemName: entry.isPinned ? "pin.fill" : "folder")
                VStack(alignment: .leading, spacing: 2) {
                  Text(entry.name).fontWeight(entry.id == library.entryID ? .semibold : .regular)
                  Text(entry.url.lastPathComponent).font(.caption).foregroundStyle(.secondary)
                }.lineLimit(1)
                Spacer()
              }.padding(8).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(entry.name)
            .background(entry.id == library.entryID ? Color.accentColor.opacity(0.16) : .clear,
                        in: RoundedRectangle(cornerRadius: 6))
            .contextMenu {
              Button(entry.isPinned ? "Unpin" : "Pin") { library.pin(entry) }
              Button(entry.isArchived ? "Restore to Recent" : "Archive") { library.archive(entry) }
              Button("Locate Project…") { locate(entry) }
            }
            .help(entry.url.path)
          }
          if projects.isEmpty {
            Text(archived ? "No archived projects" : "No matching projects")
              .foregroundStyle(.secondary).font(.callout).padding(.vertical, 6)
          }
        }
      }
      if let warning = library.warning {
        Text(warning).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
      }
      Button("Open Project…") { store.openProject() }
      Button("New Project…") { store.createReviewProject() }
    }.padding(16).background(Color(nsColor: .controlBackgroundColor))
  }

  private func open(_ entry: ReviewedProject) {
    if !entry.isAvailable { locate(entry); return }
    if library.entryID == entry.id {
      if entry.isArchived { library.archive(entry); archived = false }
      return
    }
    store.openForReview(entry.url)
    if library.entryID == entry.id { archived = false }
  }

  private func locate(_ entry: ReviewedProject) {
    let panel = NSOpenPanel()
    panel.title = "Locate " + entry.name
    panel.allowedContentTypes = [.json, .init(filenameExtension: "weetodd") ?? .data]
    guard panel.runModal() == .OK, let url = panel.url else { return }
    do {
      let project = try ProjectStorage.read(url)
      try library.relocate(entry, to: url, project: project)
      if library.entryID == entry.id {
        store.projectURL = url
        if entry.isArchived { library.archive(entry) }
      } else {
        try store.replaceDocument(project, url: url, isDirty: false)
      }
      archived = false
    } catch { store.error = error.localizedDescription }
  }

  private var mediaSidebar: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text(store.project.name).font(.title2.weight(.semibold)).lineLimit(2)
      TextField("Find media", text: $mediaSearch)
      Picker("Show", selection: $filter) {
        ForEach(MediaFilter.allCases, id: \.self) { Text($0.rawValue).tag($0) }
      }
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 5) {
          ForEach(visibleMedia) { item in
            Button { library.select(item.id) } label: {
              HStack(spacing: 9) {
                if item.kind == .image {
                  CachedImageThumbnail(path: item.path, maximumPixelSize: 128, contentMode: .fill)
                    .frame(width: 58, height: 42).clipped()
                } else {
                  ProjectMoviePoster(path: item.path)
                }
                VStack(alignment: .leading, spacing: 3) {
                  Text(item.name).lineLimit(2)
                  if item.approvedReference {
                    Label("Approved reference", systemImage: "checkmark.seal.fill").foregroundStyle(.green)
                      .font(.caption)
                  } else {
                    Text(item.listDescription).font(.caption).foregroundStyle(.secondary)
                  }
                }
                Spacer(minLength: 1)
              }.padding(6).contentShape(Rectangle())
            }.buttonStyle(.plain)
              .accessibilityLabel(item.name + ", " + item.listDescription)
              .background(library.selection?.review.mediaID == item.id ? Color.accentColor.opacity(0.16) : .clear,
                          in: RoundedRectangle(cornerRadius: 6))
          }
          if visibleMedia.isEmpty {
            Text("No matching media").font(.callout).foregroundStyle(.secondary)
          }
        }
      }
      Button("Open Timeline Editor") {
        library.capture()
        store.showProjectMedia = false
      }.buttonStyle(.link)
    }.padding(16)
  }

  @ViewBuilder private var detail: some View {
    if let selection = library.selection,
       let item = inventory.first(where: { $0.id == selection.review.mediaID }) {
      ProjectMediaDetail(item: item, selection: selection)
        .id(selection.id)
    } else {
      ContentUnavailableView("Select media to review", systemImage: "photo.on.rectangle.angled")
    }
  }
}

private extension ProjectReviewMedia {
  var listDescription: String {
    if approvedReference { return "Approved reference" }
    switch id {
    case .asset: return kind == .image ? "Photo" : "Video"
    case .clipSource: return "Timeline source"
    case .take: return "Rendered take"
    }
  }
}

private struct ProjectMediaDetail: View {
  let item: ProjectReviewMedia
  @ObservedObject var selection: ProjectReviewSelection
  @State private var markerIndex = 0
  @State private var available: Bool?

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack {
        VStack(alignment: .leading, spacing: 4) {
          Text(item.name).font(.title.weight(.semibold)).lineLimit(2)
          if item.approvedReference {
            Label("Approved reference", systemImage: "checkmark.seal.fill").foregroundStyle(.green)
          }
        }
        Spacer()
        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: item.path)]) }
      }
      if available == nil {
        ProgressView()
      } else if available == false {
        ContentUnavailableView("Media offline", systemImage: "externaldrive.badge.questionmark",
                               description: Text(item.path))
      } else if item.kind == .image {
        CachedImageThumbnail(path: item.path, maximumPixelSize: 2400)
          .frame(maxWidth: .infinity, maxHeight: .infinity)
          .accessibilityLabel(item.name)
      } else {
        if item.reviewRanges.count > 1 {
          Picker("Marked range", selection: $markerIndex) {
            ForEach(item.reviewRanges.indices, id: \.self) { Text(item.reviewRanges[$0].name).tag($0) }
          }
        }
        let marker = item.reviewRanges.indices.contains(markerIndex) ? item.reviewRanges[markerIndex] : nil
        SourceReviewPlayer(url: URL(fileURLWithPath: item.path),
          position: Binding(get: { selection.review.cursor }, set: { time in selection.edit { $0.cursor = time } }),
          loop: Binding(get: {
            guard let start = selection.review.inPoint, let end = selection.review.outPoint else { return nil }
            return CMTimeRange(start: start, end: end)
          }, set: { range in selection.edit { $0.inPoint = range?.start; $0.outPoint = range?.end } }),
          loopEnabled: Binding(get: { selection.review.loopEnabled }, set: { on in selection.edit { $0.loopEnabled = on } }),
          marker: marker.map { CMTimeRange(start: $0.inPoint, end: $0.outPoint) }, markerLabel: marker?.name)
      }
    }.padding(20)
      .task(id: item.path) { available = FileManager.default.fileExists(atPath: item.path) }
  }
}

private struct ProjectMoviePoster: View {
  let path: String
  @State private var image: CGImage?

  var body: some View {
    ZStack {
      Color.secondary.opacity(0.1)
      if let image { Image(decorative: image, scale: 1).resizable().aspectRatio(contentMode: .fill) }
      else { Image(systemName: "film").foregroundStyle(.secondary) }
    }.frame(width: 58, height: 42).clipped()
      .task(id: path) {
        image = nil
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: URL(fileURLWithPath: path)))
        generator.maximumSize = CGSize(width: 128, height: 96)
        generator.appliesPreferredTrackTransform = true
        let poster = try? await generator.image(at: .zero)
        if !Task.isCancelled { image = poster?.image }
      }
  }
}

extension StudioStore {
  func createReviewProject() {
    let panel = NSSavePanel()
    panel.title = "Create project"
    panel.nameFieldStringValue = "Untitled.weetodd"
    panel.canCreateDirectories = true
    panel.allowedContentTypes = [UTType(filenameExtension: "weetodd") ?? .data]
    panel.allowsOtherFileTypes = false
    guard panel.runModal() == .OK, let url = panel.url else { return }
    var document = StudioProject()
    document.name = url.deletingPathExtension().lastPathComponent
    do {
      try preserveRecovery()
      let temporary = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).weetodd")
      defer { try? FileManager.default.removeItem(at: temporary) }
      try ProjectStorage.write(document, to: temporary)
      try FileManager.default.moveItem(at: temporary, to: url)
      try replaceDocument(document, url: url, isDirty: false)
      notice = "Created " + document.name
    } catch { self.error = error.localizedDescription }
  }
}
