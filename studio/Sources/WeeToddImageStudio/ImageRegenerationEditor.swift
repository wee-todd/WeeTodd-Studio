import StudioCore
import SwiftUI

/// An editable copy of the recipe. Only the Generate action submits it.
struct ImageRegenerationDraft {
  var inputs: ImageDraft
  var masterFormat: GeneratedStillFormat
  private let originalReferences: [ProjectReference]
  private let originalPrompt: String

  init(original: ImageExchange, masterFormat: GeneratedStillFormat) {
    let prompt = original.renderPrompt.flatMap { text in
      text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : text
    } ?? original.user
    self.inputs = ImageDraft(text: prompt,
                             references: original.references, canvas: original.canvas, seed: String(original.seed))
    self.masterFormat = masterFormat
    originalReferences = original.references
    originalPrompt = prompt
  }

  mutating func editReferences(_ edit: (inout [ProjectReference]) -> Void) {
    let previous = inputs.references
    var next = previous
    edit(&next)
    guard previous != next else { return }

    // Replace the direction lines that this editor wrote, including on a rerun of a rerun.
    let directionBlock = #/\n\nReference directions(?:\n<Picture [1-4]> — [^\n]*)+/#
    var caption = inputs.text.replacing(directionBlock, with: "")
    if previous.map(\.path) != next.map(\.path) {
      let newSlots = Dictionary(uniqueKeysWithValues: next.enumerated().map { ($0.element.path, $0.offset + 1) })
      func remap(_ text: String) -> String {
        text.replacing(#/<Picture ([1-4])>/#) { match in
          guard let oldSlot = Int(match.output.1), previous.indices.contains(oldSlot - 1) else { return String(match.output.0) }
          if let newSlot = newSlots[previous[oldSlot - 1].path] { return "<Picture \(newSlot)>" }
          return "<Picture \(oldSlot) removed>"
        }
      }
      caption = remap(caption)
      for index in next.indices where previous.contains(where: { $0.path == next[index].path }) {
        next[index].roleDescription = next[index].roleDescription.map(remap)
      }
    }
    inputs.references = next
    if next == originalReferences, caption == originalPrompt.replacing(directionBlock, with: "") {
      inputs.text = originalPrompt
    } else if next.isEmpty {
      inputs.text = caption
    } else {
      let lines = next.enumerated().map { index, ref in
        let role = (ref.roleDescription ?? "").split(whereSeparator: \.isNewline).joined(separator: " ")
          .trimmingCharacters(in: .whitespaces)
        return "<Picture \(index + 1)> — " + (role.isEmpty ? "Use as a visual reference." : role)
      }
      inputs.text = caption + "\n\nReference directions\n" + lines.joined(separator: "\n")
    }
  }

  var referenceIssue: String? {
    guard inputs.references != originalReferences || inputs.text != originalPrompt else { return nil }
    let labels = inputs.references.indices.map { "<Picture \($0 + 1)>" }
    let markers = inputs.text.matches(of: #/(?i)<\s*(?:picture|image|video)\s*[^>\n]*(?:>|(?=\n)|$)/#)
      .map { String($0.output) }
    if let stale = markers.first(where: { !labels.contains($0) }) {
      return "Remove or correct \(stale) in the prompt. No selected photo has that label."
    }
    return nil
  }

  mutating func loadSettings(canvas: ImageCanvas, seed: String, masterFormat: GeneratedStillFormat) {
    inputs.canvas = canvas
    inputs.seed = seed
    self.masterFormat = masterFormat
  }
}

struct ImageRegenerationEditor: View {
  @ObservedObject var store: ImageStudioStore
  let original: ImageExchange
  let library: [ProjectReference]
  let folder: URL
  @Environment(\.dismiss) private var dismiss
  @State private var draft: ImageRegenerationDraft
  @State private var issue: String?

  init(store: ImageStudioStore, original: ImageExchange, library: [ProjectReference], folder: URL) {
    self.store = store
    self.original = original
    self.library = library
    self.folder = folder
    _draft = State(initialValue: ImageRegenerationDraft(original: original, masterFormat: store.masterFormat(for: original)))
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      Text("Generate again").font(.title2.weight(.semibold)).padding(16)
      Divider()
      ScrollView {
        VStack(alignment: .leading, spacing: 16) {
          VStack(alignment: .leading, spacing: 5) {
            Text("Prompt sent to H3").font(.headline)
            TextEditor(text: $draft.inputs.text).font(.body)
              .frame(height: 90).accessibilityLabel("Generation prompt")
              .overlay(RoundedRectangle(cornerRadius: 4).strokeBorder(.quaternary))
          }
          references
          Divider()
          HStack {
            Text("Generation settings").font(.headline)
            Spacer()
            Menu("Load settings") {
              Button("From this image") {
                draft.loadSettings(canvas: original.canvas, seed: String(original.seed), masterFormat: store.masterFormat(for: original))
              }
              Button("From global settings") {
                draft.loadSettings(canvas: store.globalCanvas, seed: store.globalSeed, masterFormat: store.globalMasterFormat)
              }
            }.fixedSize()
          }
          ImageCanvasControls(canvas: draft.inputs.canvas) { draft.inputs.canvas = $0 }
          ImageSeedField(seed: $draft.inputs.seed, valid: draft.inputs.validSeed)
          Picker("Image master", selection: $draft.masterFormat) {
            ForEach(GeneratedStillFormat.allCases, id: \.self) { Text($0.label).tag($0) }
          }
        }.padding(16)
      }
      Divider()
      if let issue { Text(issue).font(.callout).foregroundStyle(.red).padding(.horizontal, 14).padding(.top, 8) }
      HStack {
        Spacer()
        Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
        Button("Generate") {
          if store.regenerate(original, prompt: draft.inputs.text, canvas: draft.inputs.canvas, seed: draft.inputs.seed,
                              references: draft.inputs.references, masterFormat: draft.masterFormat) {
            dismiss()
          } else {
            issue = store.notice
            store.notice = nil
          }
        }
        .buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command)
        .disabled(store.busy || store.importing || !draft.inputs.validSeed || draft.referenceIssue != nil || draft.inputs.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
      }.padding(14)
    }
    .frame(minWidth: 440, idealWidth: 510, minHeight: 400, idealHeight: 640)
  }

  private var availableReferences: [ProjectReference] {
    var paths = Set(draft.inputs.references.map(\.path))
    return (original.references + library).filter { paths.insert($0.path).inserted }
  }

  private var references: some View {
    VStack(alignment: .leading, spacing: 7) {
      HStack {
        Text("Ordered references").font(.headline)
        Spacer()
        Menu("Add reference") {
          ForEach(availableReferences) { ref in
            Button(ref.name) { draft.editReferences { $0.append(ref) } }
          }
        }.fixedSize().disabled(draft.inputs.references.count >= 4 || availableReferences.isEmpty)
      }
      if draft.inputs.references.isEmpty {
        Text("No references selected").font(.caption).foregroundStyle(.secondary)
      }
      ForEach(Array(draft.inputs.references.enumerated()), id: \.element.id) { index, ref in
        HStack {
          ReferenceThumbnail(reference: ref, index: index, folder: folder).help(ref.name)
          VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 5) {
              Text("<Picture \(index + 1)>").font(.caption.monospaced())
              Text(ref.name).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            TextField("Role of photo \(index + 1)", text: Binding(get: {
              draft.inputs.references.first { $0.id == ref.id }?.roleDescription ?? ""
            }, set: { role in
              if let row = draft.inputs.references.firstIndex(where: { $0.id == ref.id }) {
                draft.editReferences { $0[row].roleDescription = role }
              }
            })).textFieldStyle(.roundedBorder).accessibilityLabel("Role of photo \(index + 1)")
          }
          Button { move(ref, by: -1) } label: { Image(systemName: "arrow.up") }
            .disabled(index == 0).help("Move earlier").accessibilityLabel("Move \(ref.name) earlier")
          Button { move(ref, by: 1) } label: { Image(systemName: "arrow.down") }
            .disabled(index + 1 == draft.inputs.references.count).help("Move later").accessibilityLabel("Move \(ref.name) later")
          Button { draft.editReferences { $0.removeAll { $0.id == ref.id } } } label: { Image(systemName: "minus.circle") }
            .help("Remove reference").accessibilityLabel("Remove \(ref.name)")
        }.buttonStyle(.borderless).controlSize(.small)
      }
      if let issue = draft.referenceIssue {
        Text(issue).font(.callout).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
      }
    }
  }

  private func move(_ ref: ProjectReference, by offset: Int) {
    guard let index = draft.inputs.references.firstIndex(where: { $0.id == ref.id }),
      draft.inputs.references.indices.contains(index + offset) else { return }
    draft.editReferences { $0.swapAt(index, index + offset) }
  }
}
