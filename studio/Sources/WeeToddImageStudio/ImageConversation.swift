import SwiftUI

struct ImageConversation: View {
  @ObservedObject var store: ImageStudioStore
  let project: ImageProject
  let folder: URL
  let feedback: (ImageExchange) -> Void
  @State private var settings = false
  @State private var rerun: ImageExchange?
  @FocusState private var composing: Bool

  private enum Part: Hashable { case request, response, generation }
  private struct Row: Identifiable {
    struct ID: Hashable { let turnID: UUID; let part: Part }
    let turn: ImageExchange
    let part: Part
    var id: ID { ID(turnID: turn.id, part: part) }
  }

  private var rows: [Row] {
    project.exchanges.flatMap { turn in
      var parts: [Part] = [.request, .response]
      if turn.imagePath != nil || (turn.id == store.activeTurnID && store.livePreview != nil) {
        parts.append(.generation)
      }
      return parts.map { Row(turn: turn, part: $0) }
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack {
        Text(project.selectedChat.title).font(.headline).lineLimit(1)
        Spacer()
        Label("Local agent", systemImage: "cpu").font(.caption).foregroundStyle(.secondary)
          .help("Qwen3.5-4B chat and H3 image generation")
      }.padding(16)
      Divider()
      if project.exchanges.isEmpty {
        VStack(alignment: .leading, spacing: 8) {
          Text("What would you like to make?").font(.system(.title2, design: .serif))
          Text("Describe an image, ask a question, or add photos in References.").font(.callout).foregroundStyle(.secondary)
        }
        .padding(24).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
      } else {
        transcript
      }
      Divider()
      composer
    }
    .sheet(item: $rerun) { original in
      ImageRegenerationEditor(store: store, original: original, library: project.references, folder: folder)
    }
  }

  private var transcript: some View {
    ScrollViewReader { scroll in
      let visibleRows = rows
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 9) {
          ForEach(visibleRows) { row in
            switch row.part {
            case .request: request(row.turn).padding(.top, 7)
            case .response: response(row.turn)
            case .generation:
              ImageGenerationCard(store: store, turn: row.turn, folder: folder) { rerun = row.turn }
            }
          }
        }.padding(.horizontal, 16).padding(.vertical, 10)
      }
      .defaultScrollAnchor(store.focusedGeneration == nil ? .bottom : nil)
      .onChange(of: visibleRows.last?.id) { _, tail in
        guard let tail, store.focusedGeneration == nil else { return }
        scroll.scrollTo(tail, anchor: .bottom)
      }
      .task(id: store.focusedGeneration?.id) {
        guard let focus = store.focusedGeneration else { return }
        let target = Row.ID(turnID: focus.turnID, part: .generation)
        guard visibleRows.contains(where: { $0.id == target }) else { return }
        await Task.yield()
        guard !Task.isCancelled else { return }
        scroll.scrollTo(target, anchor: .center)
      }
    }
    .id(project.selectedChatID)
  }

  private func request(_ turn: ImageExchange) -> some View {
    VStack(alignment: .leading, spacing: 7) {
      HStack {
        Text("You").font(.caption.weight(.semibold))
        Spacer()
        Text(turn.submitted, style: .time).font(.caption2).foregroundStyle(.secondary)
      }
      Text(turn.user).textSelection(.enabled)
      if !turn.references.isEmpty {
        HStack(spacing: 5) {
          ForEach(Array(turn.references.enumerated()), id: \.element.id) { index, ref in
            Button {
              if let url = try? ImageProject.file(ref.path, in: folder) { store.openImage(url) }
            } label: {
              ReferenceThumbnail(reference: ref, index: index, folder: folder)
            }.buttonStyle(.plain).help(ref.roleDescription ?? ref.name)
          }
        }
      }
    }
    .padding(11).frame(maxWidth: .infinity, alignment: .leading)
    .background(.quaternary.opacity(0.52), in: RoundedRectangle(cornerRadius: 10))
  }

  private func response(_ turn: ImageExchange) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      Label("Image Studio", systemImage: "circle.hexagongrid").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
      switch turn.state {
      case .running:
        HStack {
          ProgressView().controlSize(.small)
          Text(store.activeTurnID == turn.id ? store.progress : "Working…").font(.callout).foregroundStyle(.secondary)
        }
      case .complete:
        if let reply = turn.reply, !reply.isEmpty { Text(reply).textSelection(.enabled) }
        if turn.trainingID != nil, turn.trainingEpoch == store.trainingEpoch {
          Button { feedback(turn) } label: { Label("Review example", systemImage: "checkmark.bubble") }
            .font(.caption).buttonStyle(.link)
        }
      case .failed, .cancelled, .interrupted:
        Text(turn.issue ?? "Turn interrupted.").font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
        Button("Restore request") { store.restore(turn); composing = true }.buttonStyle(.link).disabled(store.busy)
      }
    }.frame(maxWidth: .infinity, alignment: .leading)
  }

  private var composer: some View {
    VStack(alignment: .leading, spacing: 8) {
      if store.busy, store.runningFolder != folder || store.runningChatID != project.selectedChatID {
        Text("The agent is working in another chat.").font(.caption).foregroundStyle(.secondary)
      }
      if store.modelRoot == nil {
        Button("Choose a model library to start…") {
          if let url = ImagePanels.folder(title: "Choose ai-models Library Folder") { store.setModelRoot(url) }
        }.buttonStyle(.link).font(.callout)
      }
      HStack(alignment: .top, spacing: 3) {
        Image(systemName: "chevron.right").font(.caption.bold()).foregroundStyle(.mint)
          .padding(.top, 5).accessibilityHidden(true)
        ZStack(alignment: .topLeading) {
          if project.draft.text.isEmpty {
            Text("Message the agent…").foregroundStyle(.white.opacity(0.58))
              .padding(.leading, 5).allowsHitTesting(false).accessibilityHidden(true)
          }
          TextEditor(text: Binding(get: { project.draft.text }, set: { text in
            store.editDraft(in: project.selectedChatID) { $0.text = text }
          }))
          .scrollContentBackground(.hidden).foregroundStyle(.white).tint(.mint)
          .focused($composing).accessibilityLabel("Message the agent")
        }.font(.system(.body, design: .monospaced))
      }
      .padding(10).frame(height: 84)
      .background(Color.black, in: RoundedRectangle(cornerRadius: 8))
      .environment(\.colorScheme, .dark)
      HStack {
        Button { settings.toggle() } label: {
          Label(project.draft.canvas.label, systemImage: "slider.horizontal.3").font(.caption.monospacedDigit())
        }.buttonStyle(.borderless).help("Canvas size and seed").popover(isPresented: $settings) { renderSettings }
        Spacer()
        if store.runningFolder == folder && store.runningChatID == project.selectedChatID {
          Button { store.cancel() } label: { Label("Stop", systemImage: "stop.fill") }
        } else {
          Button { store.send(in: project.selectedChatID) } label: { Label("Send", systemImage: "arrow.up") }
            .buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command)
            .help("Send message (⌘Return)")
            .disabled(store.busy || store.importing || project.draft.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !project.draft.validSeed)
        }
      }
    }.padding(13).background(.background)
  }

  private var renderSettings: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Image settings").font(.headline)
      ImageCanvasControls(canvas: project.draft.canvas) { canvas in
        store.editDraft(in: project.selectedChatID) { $0.canvas = canvas }
      }
      ImageSeedField(seed: Binding(get: { project.draft.seed }, set: { seed in
        store.editDraft(in: project.selectedChatID) { $0.seed = seed }
      }), valid: project.draft.validSeed)
    }.padding(16).frame(width: 390)
  }
}

struct ImageSeedField: View {
  @Binding var seed: String
  let valid: Bool
  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      HStack {
        Text("Seed")
        TextField("Random", text: $seed).textFieldStyle(.roundedBorder).accessibilityLabel("Seed")
      }
      if !valid { Text("Use a whole number from 0 through 4294967295.").font(.caption).foregroundStyle(.red) }
    }
  }
}
