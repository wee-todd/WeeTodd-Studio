import AppKit
import SwiftUI
import StudioCore
import UniformTypeIdentifiers

@main struct WeeToddImageStudioApp: App {
  @StateObject private var store = ImageStudioStore()
  @State private var newProject = false
  @State private var preferences = false

  init() { H3ImageAgentSmoke.runIfRequested() }

  var body: some Scene {
    Window("WeeTodd Image Studio", id: "image-studio") {
      ImageStudioWorkspace(store: store, newProject: $newProject, preferences: $preferences)
        .frame(minWidth: 830, minHeight: 560)
        .onDisappear { try? store.flushDraft() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
          try? store.flushDraft()
        }
    }
    .defaultSize(width: 1180, height: 760)
    .commands {
      CommandGroup(replacing: .newItem) {
        Button("New Image Project…") { newProject = true }.keyboardShortcut("n")
        Button("Open Image Project…") { if let url = ImagePanels.folder(title: "Open Image Project") { store.open(url) } }
          .keyboardShortcut("o")
      }
      CommandGroup(replacing: .appSettings) {
        Button("Image Studio Settings…") { preferences = true }.keyboardShortcut(",")
      }
    }
  }
}

enum ImagePanels {
  @MainActor static func folder(title: String) -> URL? {
    let panel = NSOpenPanel(); panel.title = title; panel.canChooseFiles = false; panel.canChooseDirectories = true
    return panel.runModal() == .OK ? panel.url : nil
  }
  @MainActor static func images() -> [URL] {
    let panel = NSOpenPanel(); panel.title = "Attach Reference Images"; panel.allowedContentTypes = [.image]
    panel.allowsMultipleSelection = true; panel.canChooseDirectories = false
    return panel.runModal() == .OK ? panel.urls : []
  }
}

struct ImageStudioWorkspace: View {
  @ObservedObject var store: ImageStudioStore
  @Binding var newProject: Bool
  @Binding var preferences: Bool
  @State private var name = ""
  @State private var feedback: ImageExchange?

  var body: some View {
    NavigationSplitView {
      VStack(alignment: .leading, spacing: 0) {
        HStack {
          Text("Projects").font(.title3.weight(.semibold))
          Spacer()
          Button { name = ""; newProject = true } label: { Image(systemName: "plus") }
            .buttonStyle(.borderless).accessibilityLabel("New project").help("New project")
        }.padding(.horizontal, 16).padding(.top, 20).padding(.bottom, 12)
        List(selection: Binding(get: { store.folder }, set: { if let url = $0, url != store.folder { store.open(url) } })) {
          ForEach(store.recent) { item in
            Label(item.title, systemImage: store.runningFolder == item.folder ? "ellipsis.circle" : "folder")
              .lineLimit(1).tag(item.folder).help(item.title)
          }
        }.listStyle(.sidebar)
        Divider()
        VStack(alignment: .leading, spacing: 12) {
          Button { if let url = ImagePanels.folder(title: "Open Image Project") { store.open(url) } }
            label: { Label("Open project…", systemImage: "folder.badge.plus") }
          Toggle("Record examples", isOn: Binding(get: { store.recording }, set: store.setRecording))
            .toggleStyle(.switch).controlSize(.mini).help("Record new agent training examples on this Mac")
          Button { preferences = true } label: { Label("Studio settings…", systemImage: "gearshape") }
        }.buttonStyle(.plain).padding(16)
      }.navigationSplitViewColumnWidth(min: 150, ideal: 190, max: 290)
    } detail: {
      if let project = store.project, let folder = store.folder {
        HSplitView {
          ImageConversation(store: store, project: project, folder: folder, feedback: { feedback = $0 })
            .frame(minWidth: 315, idealWidth: 440, maxWidth: .infinity)
          ImageTakePreview(store: store, project: project, folder: folder)
            .frame(minWidth: 275, idealWidth: 460, maxWidth: .infinity)
        }
        .navigationTitle(project.title)
        .toolbar {
          ToolbarItem { Button { NSWorkspace.shared.open(folder) } label: { Label("Show project folder", systemImage: "folder") }.help("Show project folder in Finder") }
          ToolbarItem { Button { preferences = true } label: {
            Label("Model library", systemImage: store.modelRoot == nil || !store.missingModels.isEmpty ? "externaldrive.badge.exclamationmark" : "externaldrive")
          }.help("Model library and training settings") }
        }
      } else {
        ContentUnavailableView { Label("Open an image project", systemImage: "folder") } actions: {
          Button("New project…") { newProject = true }
          Button("Open project…") { if let url = ImagePanels.folder(title: "Open Image Project") { store.open(url) } }
        }
      }
    }
    .sheet(isPresented: $newProject) {
      VStack(alignment: .leading, spacing: 18) {
        Text("New image project").font(.title2.weight(.semibold))
        TextField("Project name", text: $name).textFieldStyle(.roundedBorder).onSubmit(createProject)
        HStack { Spacer(); Button("Cancel") { newProject = false }.keyboardShortcut(.cancelAction)
          Button("Create", action: createProject).keyboardShortcut(.defaultAction).disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) }
      }.padding(24).frame(width: 370)
    }
    .sheet(isPresented: $preferences) { ImageStudioPreferences(store: store) }
    .sheet(item: $feedback) { ImageFeedbackEditor(store: store, turn: $0) }
    .alert("Image Studio", isPresented: Binding(get: { store.notice != nil }, set: { if !$0 { store.notice = nil } })) {
      Button("OK") { store.notice = nil }
    } message: { Text(store.notice ?? "") }
  }

  private func createProject() {
    guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
    store.create(title: name); newProject = false; name = ""
  }
}
