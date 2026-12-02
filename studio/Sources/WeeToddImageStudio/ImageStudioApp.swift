import AppKit
import SwiftUI
import StudioCore
import UniformTypeIdentifiers

@main struct WeeToddImageStudioApp: App {
  @StateObject private var store = ImageStudioStore()
  @State private var newProject = false
  @State private var renaming: ImageProject?
  @State private var preferences = false

  init() { H3ImageAgentSmoke.runIfRequested() }

  var body: some Scene {
    Window("WeeTodd Image Studio", id: "image-studio") {
      ImageStudioWorkspace(store: store, newProject: $newProject, renaming: $renaming, preferences: $preferences)
        .frame(minWidth: 830, minHeight: 560)
        .onDisappear { try? store.flushDraft() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
          try? store.flushDraft()
        }
    }
    .defaultSize(width: 1180, height: 760)
    .commands {
      CommandGroup(replacing: .newItem) {
        Button("New Chat") { store.newChat() }.keyboardShortcut("n").disabled(store.project == nil)
        Button("New Image Project…") { newProject = true }.keyboardShortcut("n", modifiers: [.command, .shift])
        Button("Open Image Project…") { if let url = ImagePanels.folder(title: "Open Image Project") { store.open(url) } }
          .keyboardShortcut("o")
        Button("Rename Project…") { renaming = store.project }.disabled(store.project == nil)
      }
      CommandGroup(after: .help) {
        Button("H3 Image Director Guide") {
          if let url = Bundle.main.url(forResource: "H3-Image-Director-Guide", withExtension: "md") {
            NSWorkspace.shared.open(url)
          }
        }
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
    let panel = NSOpenPanel(); panel.title = "Add Project References"; panel.allowedContentTypes = [.image]
    panel.allowsMultipleSelection = true; panel.canChooseDirectories = false
    return panel.runModal() == .OK ? panel.urls : []
  }
}

private enum SidebarSelection: Hashable { case project(URL), chat(UUID) }

struct ImageStudioWorkspace: View {
  @ObservedObject var store: ImageStudioStore
  @Binding var newProject: Bool
  @Binding var renaming: ImageProject?
  @Binding var preferences: Bool
  @State private var feedback: ImageExchange?

  var body: some View {
    NavigationSplitView {
      VStack(alignment: .leading, spacing: 0) {
        HStack {
          Text("Projects").font(.title3.weight(.semibold))
          Spacer()
          Button { newProject = true } label: { Image(systemName: "plus") }
            .buttonStyle(.borderless).accessibilityLabel("New project").help("New project")
        }.padding(.horizontal, 16).padding(.top, 20).padding(.bottom, 12)
        List(selection: Binding<SidebarSelection?>(get: {
          store.project.map { .chat($0.selectedChatID) }
        }, set: { value in
          switch value {
          case let .project(url): if url != store.folder { store.open(url) }
          case let .chat(id): store.openChat(id)
          case nil: break
          }
        })) {
          ForEach(store.recent) { item in
            HStack {
              Label(item.title, systemImage: "folder").lineLimit(1)
              if item.folder == store.folder {
                Spacer()
                Button { store.newChat() } label: { Image(systemName: "square.and.pencil") }
                  .buttonStyle(.borderless).help("New chat in this project").accessibilityLabel("New chat")
              }
            }.tag(SidebarSelection.project(item.folder)).help(item.title)
            if item.folder == store.folder, let project = store.project {
              ForEach(project.chats.reversed()) { chat in
                Label(chat.title, systemImage: store.runningChatID == chat.id ? "ellipsis.circle" : "bubble.left")
                  .lineLimit(1).padding(.leading, 14).tag(SidebarSelection.chat(chat.id)).help(chat.title)
              }
            }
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
            .id(project.selectedChatID)
            .frame(minWidth: 345, idealWidth: 635, maxWidth: .infinity)
          ImageProjectLibrary(store: store, project: project, folder: folder)
            .frame(minWidth: 220, idealWidth: 285, maxWidth: 440)
        }
        .navigationTitle(project.title)
        .toolbar {
          ToolbarItem { Button { renaming = project } label: { Label("Rename Project…", systemImage: "pencil") }.help("Rename project") }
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
      ImageProjectNameForm(title: "", isRenaming: false) { store.create(title: $0) }
    }
    .sheet(item: $renaming) { project in
      ImageProjectNameForm(title: project.title, isRenaming: true) { title in
        do { try store.rename(projectID: project.id, to: title) }
        catch { store.notice = error.localizedDescription }
      }
    }
    .sheet(isPresented: $preferences) { ImageStudioPreferences(store: store) }
    .sheet(item: $feedback) { ImageFeedbackEditor(store: store, turn: $0) }
    .sheet(item: $store.imageDetail) { item in
      if let project = store.project, let folder = store.folder {
        ImageStudioImageDetail(store: store, project: project, folder: folder, url: item.url, turn: item.turn)
      }
    }
    .alert("Prepare reference embeddings now?", isPresented: Binding(
      get: { store.embeddingQuestion != nil }, set: { _ in }), presenting: store.embeddingQuestion) { item in
      Button("Prepare now") { store.answerEmbeddingQuestion(item, prepare: true) }
      Button("When generating", role: .cancel) { store.answerEmbeddingQuestion(item, prepare: false) }
    } message: { item in
      Text(item.references.count == 1
        ? "Save the visual embedding for \(item.references[0].name) in this project to reuse it in future images."
        : "Save visual embeddings for these \(item.references.count) uploaded references to reuse them in future images.")
    }
    .alert("Image Studio", isPresented: Binding(get: { store.notice != nil }, set: { if !$0 { store.notice = nil } })) {
      Button("OK") { store.notice = nil }
    } message: { Text(store.notice ?? "") }
  }

}

private struct ImageProjectNameForm: View {
  @Environment(\.dismiss) private var dismiss
  @State var title: String
  let isRenaming: Bool
  let submit: (String) -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 18) {
      Text(isRenaming ? "Rename project" : "New image project").font(.title2.weight(.semibold))
      TextField("Project name", text: $title).textFieldStyle(.roundedBorder).onSubmit(save)
      HStack {
        Spacer()
        Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
        Button(isRenaming ? "Rename" : "Create", action: save).keyboardShortcut(.defaultAction)
          .disabled(title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
      }
    }.padding(24).frame(width: 370)
  }

  private func save() {
    guard !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
    submit(title)
    dismiss()
  }
}
