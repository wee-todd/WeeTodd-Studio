import SwiftUI
import StudioCore

struct ImageConversation: View {
  @ObservedObject var store: ImageStudioStore
  let project: ImageProject
  let folder: URL
  let feedback: (ImageExchange) -> Void
  @State private var settings = false
  @FocusState private var composing: Bool

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack(alignment: .firstTextBaseline) {
        Text(project.selectedChat.title).font(.headline).lineLimit(1); Spacer()
        Label("Local agent", systemImage: "cpu").font(.caption).foregroundStyle(.secondary).help("Qwen3.5-4B chat and H3 image generation")
      }.padding(16)
      Divider()
      if project.exchanges.isEmpty {
        VStack(alignment: .leading, spacing: 10) {
          Spacer()
          Image(systemName: "bubble.left.and.text.bubble.right").font(.title).foregroundStyle(.secondary)
          Text("What would you like to make?").font(.system(.title2, design: .serif)).fixedSize(horizontal: false, vertical: true)
          Text("Describe an image, ask a question, or attach photos to work from.")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
          Spacer()
        }.padding(24)
      } else {
        ScrollViewReader { scroll in
          ScrollView {
            LazyVStack(alignment: .leading, spacing: 18) {
              ForEach(Array(project.exchanges.enumerated()), id: \.element.id) { i, turn in
                VStack(alignment: .leading, spacing: 7) {
                  HStack { Text("You").font(.caption.weight(.semibold)); Spacer(); Text(turn.submitted, style: .time).font(.caption2).foregroundStyle(.secondary) }
                  Text(turn.user).textSelection(.enabled)
                  if !turn.references.isEmpty {
                    HStack(spacing: 5) {
                      ForEach(Array(turn.references.enumerated()), id: \.element.id) { index, ref in
                        ReferenceThumbnail(reference: ref, index: index, folder: folder).help(ref.roleDescription ?? ref.name)
                      }
                    }
                  }
                }.padding(11).frame(maxWidth: .infinity, alignment: .leading)
                  .background(.quaternary.opacity(0.52), in: RoundedRectangle(cornerRadius: 10))
                VStack(alignment: .leading, spacing: 6) {
                  Label("Image Studio", systemImage: "circle.hexagongrid").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                  if turn.state == .running {
                    HStack { ProgressView().controlSize(.small); Text(store.progress).font(.callout).foregroundStyle(.secondary) }
                  } else if turn.state == .complete {
                    if let reply = turn.reply, !reply.isEmpty { Text(reply).textSelection(.enabled) }
                    HStack(spacing: 12) {
                      if turn.imagePath != nil { Button { store.previewID = turn.id } label: { Label("View image", systemImage: "photo") } }
                      if turn.trainingID != nil, turn.trainingEpoch == store.trainingEpoch {
                        Button { feedback(turn) } label: { Label("Review example", systemImage: "checkmark.bubble") }
                      }
                    }.font(.caption).buttonStyle(.link)
                  } else {
                    Text(turn.issue ?? "Turn interrupted.").font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                    Button("Restore request") { store.restore(turn); composing = true }.buttonStyle(.link).disabled(store.busy)
                  }
                }.frame(maxWidth: .infinity, alignment: .leading).padding(.bottom, i + 1 == project.exchanges.count ? 4 : 0)
                  .id("\(turn.id)-\(turn.state.rawValue)")
              }
            }.padding(16)
          }.defaultScrollAnchor(.bottom)
          .onChange(of: project.exchanges.last.map { "\($0.id)-\($0.state.rawValue)" }) { _, tail in
            if let tail { scroll.scrollTo(tail, anchor: .bottom) }
          }
        }
      }
      Divider()
      VStack(alignment: .leading, spacing: 8) {
        if store.busy, store.runningFolder != folder || store.runningChatID != project.selectedChatID {
          Text("The agent is working in another chat.").font(.caption).foregroundStyle(.secondary)
        }
        if store.modelRoot == nil {
          Button("Choose a model library to start…") {
            if let url = ImagePanels.folder(title: "Choose ai-models Library Folder") { store.setModelRoot(url) }
          }.buttonStyle(.link).font(.callout)
        }
        if !project.draft.references.isEmpty {
          ForEach(Array(project.draft.references.enumerated()), id: \.element.id) { i, ref in
            HStack {
              ReferenceThumbnail(reference: ref, index: i, folder: folder).help(ref.name)
              TextField("Role of photo \(i + 1)…", text: Binding(get: { ref.roleDescription ?? "" }, set: { text in
                store.editDraft(in: project.selectedChatID) { draft in
                  if let index = draft.references.firstIndex(where: { $0.id == ref.id }) { draft.references[index].roleDescription = text }
                }
              })).textFieldStyle(.roundedBorder).controlSize(.small)
              Menu {
                Text(ref.name)
                Button("Move earlier") { store.editDraft(in: project.selectedChatID) { $0.references.swapAt(i, i - 1) } }.disabled(i == 0)
                Button("Move later") { store.editDraft(in: project.selectedChatID) { $0.references.swapAt(i, i + 1) } }.disabled(i + 1 >= project.draft.references.count)
                Divider(); Button("Remove") { store.editDraft(in: project.selectedChatID) { $0.references.removeAll { $0.id == ref.id } } }
              } label: { Image(systemName: "ellipsis.circle") }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().help("Reorder or remove photo \(i + 1)")
            }
          }
          Text("The chat agent reads these descriptions. H3 reads the photos in order when it generates an image.")
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        TextField("Message the agent…", text: Binding(get: { project.draft.text }, set: { text in store.editDraft(in: project.selectedChatID) { $0.text = text } }), axis: .vertical)
          .textFieldStyle(.plain).lineLimit(2...7).focused($composing).font(.body).onSubmit { store.send(in: project.selectedChatID) }
        HStack(spacing: 12) {
          Button { let urls = ImagePanels.images(); Task { await store.attach(urls) } }
            label: { Image(systemName: "paperclip") }.help("Attach reference images (up to four)").accessibilityLabel("Attach reference images")
              .disabled(project.draft.references.count == 4 || store.importing)
          Button { settings.toggle() } label: { Label(project.draft.canvas.label, systemImage: "slider.horizontal.3").font(.caption.monospacedDigit()) }
            .help("Canvas size and seed").popover(isPresented: $settings) { renderSettings }
          Spacer()
          if store.runningFolder == folder && store.runningChatID == project.selectedChatID {
            Button { store.cancel() } label: { Label("Stop", systemImage: "stop.fill") }.buttonStyle(.bordered)
          } else {
            Button { store.send(in: project.selectedChatID) } label: { Label("Send", systemImage: "arrow.up") }.buttonStyle(.borderedProminent)
              .keyboardShortcut(.return, modifiers: .command).disabled(store.busy || store.importing || project.draft.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !project.draft.validSeed)
          }
        }.buttonStyle(.borderless)
      }.padding(13).background(.background)
    }
  }

  private var renderSettings: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Image settings").font(.headline)
      ImageCanvasControls(canvas: project.draft.canvas) { canvas in
        store.editDraft(in: project.selectedChatID) { $0.canvas = canvas }
      }
      HStack {
        Text("Seed")
        TextField("Random", text: Binding(get: { project.draft.seed }, set: { seed in store.editDraft(in: project.selectedChatID) { $0.seed = seed } }))
          .textFieldStyle(.roundedBorder).accessibilityLabel("Seed")
      }
      if !project.draft.validSeed { Text("Use a whole number from 0 through 4294967295.").font(.caption).foregroundStyle(.red) }
    }.padding(16).frame(width: 390)
  }
}
