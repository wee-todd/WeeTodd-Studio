import SwiftUI

struct ImageProjectLibrary: View {
  @ObservedObject var store: ImageStudioStore
  let project: ImageProject
  let folder: URL

  @AppStorage("imageStudio.library.showReferences") private var showReferences = true
  @AppStorage("imageStudio.library.showGenerations") private var showGenerations = true
  @AppStorage("imageStudio.library.showPrompts") private var showPrompts = true
  @State private var targetingReferences = false

  private let columns = [GridItem(.adaptive(minimum: 64, maximum: 120), spacing: 8)]

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      Text("Project library").font(.headline).padding(16)
      Divider()
      ScrollView {
        VStack(alignment: .leading, spacing: 0) {
          referenceSection
          Divider()
          generationSection
          Divider()
          promptSection
        }.padding(.horizontal, 14)
      }
    }.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
  }

  private var referenceSection: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack(spacing: 8) {
        header("References", count: project.references.count, expanded: $showReferences)
        Button {
          let files = ImagePanels.images()
          if !files.isEmpty { importFiles(files) }
        } label: { Image(systemName: "plus") }
          .buttonStyle(.borderless).disabled(store.importing)
          .accessibilityLabel("Add reference images").help("Add reference images")
      }
      if showReferences {
        if project.references.isEmpty {
          Text("Drop reference images here.").font(.caption).foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, minHeight: 44)
            .overlay { RoundedRectangle(cornerRadius: 6).strokeBorder(.secondary.opacity(0.45), style: StrokeStyle(dash: [4])) }
        } else {
          LazyVGrid(columns: columns, alignment: .leading, spacing: 10) {
            ForEach(project.references) { reference in
              referenceTile(reference)
            }
          }
        }
        if !project.draft.references.isEmpty { attachmentEditor }
      }
    }.padding(.vertical, 12)
      .frame(maxWidth: .infinity, alignment: .leading)
      .contentShape(Rectangle())
      .overlay { if targetingReferences { RoundedRectangle(cornerRadius: 6).strokeBorder(Color.accentColor, lineWidth: 2).allowsHitTesting(false) } }
      .dropDestination(for: URL.self) { urls, _ in
        guard !store.importing, !urls.isEmpty, urls.allSatisfy(\.isFileURL) else { return false }
        importFiles(urls)
        return true
      } isTargeted: { targetingReferences = $0 }
  }

  private func importFiles(_ files: [URL]) {
    showReferences = true
    Task { await store.attach(files) }
  }

  private func referenceTile(_ ref: ProjectReference) -> some View {
    let attached = project.draft.references.firstIndex { $0.path == ref.path }
    let status = store.embeddingStatus(ref)
    return VStack(alignment: .leading, spacing: 3) {
      ZStack(alignment: .topTrailing) {
        Button { if let url = try? ImageProject.file(ref.path, in: folder) { store.openImage(url) } } label: {
          thumbnail(ref.path)
        }.buttonStyle(.plain).help("Inspect " + ref.name).accessibilityLabel("Inspect " + ref.name)
        Button { store.toggleReference(ref) } label: {
          Group {
            if let attached { Text("\(attached + 1)").font(.caption.bold().monospacedDigit()) }
            else { Image(systemName: "plus").font(.caption.bold()) }
          }.foregroundStyle(.white).frame(width: 22, height: 22)
            .background(attached == nil ? Color.black.opacity(0.65) : Color.accentColor, in: Circle())
        }.buttonStyle(.plain).padding(3)
          .accessibilityLabel(attached == nil ? "Attach " + ref.name : "Detach " + ref.name)
          .help(attached == nil ? "Attach to this chat" : "Detach from this chat")
          .disabled(attached == nil && project.draft.references.count >= 4)
      }
      HStack(spacing: 2) {
        Text(ref.name).lineLimit(1).truncationMode(.middle).font(.caption2)
        Spacer(minLength: 0)
        Menu {
          Text("Embedding · " + status)
          Button(status.hasPrefix("Failed") ? "Retry embedding" : "Create embedding") { store.prepareEmbedding(ref) }
            .disabled(["Ready", "Queued", "Preparing…"].contains(status))
        } label: { Image(systemName: embeddingSymbol(status)) }
          .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
          .accessibilityLabel("Embedding for " + ref.name).accessibilityValue(status).help("Embedding · " + status)
      }
    }
  }

  private func embeddingSymbol(_ status: String) -> String {
    switch status {
    case "Ready": return "checkmark.circle.fill"
    case "Queued", "Preparing…": return "clock"
    case "On demand": return "cpu"
    default: return "exclamationmark.triangle"
    }
  }

  private var attachmentEditor: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text("Attached to this chat").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
      ForEach(Array(project.draft.references.enumerated()), id: \.element.id) { index, ref in
        HStack(spacing: 5) {
          Text("\(index + 1)").font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 12)
          TextField("Role of photo \(index + 1)", text: Binding(get: { ref.roleDescription ?? "" }, set: { text in
            store.editDraft(in: project.selectedChatID) { draft in
              if let current = draft.references.firstIndex(where: { $0.id == ref.id }) { draft.references[current].roleDescription = text }
            }
          })).textFieldStyle(.roundedBorder).controlSize(.small).help(ref.name)
          Menu {
            Text(ref.name)
            Button("Move earlier") { move(ref, by: -1) }.disabled(index == 0)
            Button("Move later") { move(ref, by: 1) }.disabled(index + 1 == project.draft.references.count)
            Divider()
            Button("Detach from chat") { store.toggleReference(ref) }
          } label: { Image(systemName: "ellipsis.circle") }
            .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
            .accessibilityLabel("Reorder or detach photo \(index + 1)").help("Reorder or detach this photo")
        }
      }
    }
  }

  private func move(_ ref: ProjectReference, by offset: Int) {
    store.editDraft(in: project.selectedChatID) { draft in
      guard let index = draft.references.firstIndex(where: { $0.id == ref.id }), draft.references.indices.contains(index + offset) else { return }
      draft.references.swapAt(index, index + offset)
    }
  }

  private var generationSection: some View {
    let generations = project.generations
    return VStack(alignment: .leading, spacing: 10) {
      header("Generations", count: generations.count, expanded: $showGenerations)
      if showGenerations {
        if generations.isEmpty { Text("No generated images yet.").font(.caption).foregroundStyle(.secondary) }
        else {
          LazyVGrid(columns: columns, alignment: .leading, spacing: 8) {
            ForEach(generations) { item in
              Button { store.focusGeneration(chatID: item.chatID, turnID: item.id) } label: {
                VStack(alignment: .leading, spacing: 3) {
                  thumbnail(item.path)
                  Text(item.chatTitle).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                }
              }.buttonStyle(.plain).help("Show “" + item.turn.user + "” in " + item.chatTitle)
                .accessibilityLabel("Show generated image in " + item.chatTitle + ", " + item.turn.user)
            }
          }
        }
      }
    }.padding(.vertical, 12)
  }

  private var promptSection: some View {
    let draft = project.draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
    return VStack(alignment: .leading, spacing: 8) {
      HStack(spacing: 8) {
        header("Saved prompts", count: project.savedPrompts.count, expanded: $showPrompts)
        Button {
          store.savePrompt(draft)
          showPrompts = true
        } label: { Image(systemName: "bookmark.badge.plus") }
          .buttonStyle(.borderless).disabled(draft.isEmpty || project.savedPrompts.contains { $0.text == draft })
          .help("Save the current draft prompt").accessibilityLabel("Save the current draft prompt")
      }
      if showPrompts {
        if project.savedPrompts.isEmpty { Text("No saved prompts yet.").font(.caption).foregroundStyle(.secondary) }
        ForEach(project.savedPrompts) { prompt in
          HStack(alignment: .firstTextBaseline, spacing: 6) {
            Button { store.usePrompt(prompt.text) } label: {
              Text(prompt.text).font(.callout).multilineTextAlignment(.leading).lineLimit(3)
                .frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
            }.buttonStyle(.plain).help("Use this prompt in the current chat")
            Menu {
              Button("Use in this chat") { store.usePrompt(prompt.text) }
              Button("Remove saved prompt") { store.deleteSavedPrompt(prompt.id) }
            } label: { Image(systemName: "ellipsis.circle") }
              .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
              .accessibilityLabel("Saved prompt actions")
          }
        }
      }
    }.padding(.vertical, 12)
  }

  private func thumbnail(_ path: String) -> some View {
    Color.secondary.opacity(0.09).aspectRatio(1, contentMode: .fit)
      .overlay {
        if let url = try? ImageProject.file(path, in: folder) {
          ProjectThumbnail(url: url, pixels: 256, mode: .fill)
        }
      }.clipShape(RoundedRectangle(cornerRadius: 6)).contentShape(Rectangle())
  }

  private func header(_ title: String, count: Int, expanded: Binding<Bool>) -> some View {
    Button { expanded.wrappedValue.toggle() } label: {
      HStack(spacing: 7) {
        Image(systemName: expanded.wrappedValue ? "chevron.down" : "chevron.right")
          .font(.system(size: 10, weight: .semibold)).frame(width: 11).foregroundStyle(.secondary)
        Text(title).font(.subheadline.weight(.semibold))
        Text(String(count)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        Spacer(minLength: 0)
      }.contentShape(Rectangle())
    }.buttonStyle(.plain)
      .accessibilityLabel("\(title), \(count)").accessibilityValue(expanded.wrappedValue ? "Expanded" : "Collapsed")
  }
}
