import AppKit
import SwiftUI
import StudioCore
import UniformTypeIdentifiers

struct ImageStudioPreferences: View {
  @ObservedObject var store: ImageStudioStore
  @Environment(\.dismiss) private var dismiss
  @State private var confirmClear = false
  @State private var exporting = false
  @AppStorage(GeneratedStillFormat.preference) private var masterFormat = GeneratedStillFormat.quality100.rawValue

  var body: some View {
    VStack(alignment: .leading, spacing: 18) {
      Text("Studio settings").font(.title2.weight(.semibold))
      VStack(alignment: .leading, spacing: 8) {
        Label("Model library", systemImage: "externaldrive").font(.headline)
        Text(store.modelRoot?.path ?? "Choose the ai-models folder containing your H3 components.")
          .font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
        HStack {
          Button("Choose folder…") { if let url = ImagePanels.folder(title: "Choose ai-models Library Folder") { store.setModelRoot(url) } }
          if store.modelRoot != nil { Button("Check again") { store.checkModels() } }
          Link("Model setup guide", destination: URL(string: "https://github.com/wee-todd/WeeTodd-Studio/blob/main/studio/H3-Image-Studio.md")!)
        }
        if store.modelRoot != nil, !store.missingModels.isEmpty {
          DisclosureGroup("Missing model files (\(store.missingModels.count))") {
            ScrollView { Text(store.missingModels.joined(separator: "\n")).font(.caption.monospaced()).textSelection(.enabled)
              .frame(maxWidth: .infinity, alignment: .leading) }.frame(maxHeight: 90)
          }.font(.caption)
        }
      }
      Divider()
      Picker("New image masters", selection: $masterFormat) {
        ForEach(GeneratedStillFormat.allCases, id: \.rawValue) { format in Text(format.label).tag(format.rawValue) }
      }.help("Choose the single full-resolution image retained for each new take.")
      Divider()
      VStack(alignment: .leading, spacing: 9) {
        Label("Training examples", systemImage: "checkmark.bubble").font(.headline)
        Toggle("Record training examples on this Mac", isOn: Binding(get: { store.recording }, set: store.setRecording))
        Text("Capture new turns for action training. Review the reply or generation prompt in the conversation, then export the examples you approve.")
          .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        HStack {
          Button("Export reviewed examples…", action: export)
          Button("Clear local examples…", role: .destructive) { confirmClear = true }
        }
      }
      HStack { Spacer(); Button("Done") { dismiss() }.keyboardShortcut(.defaultAction) }
    }.padding(24).frame(width: 500)
    .disabled(exporting).interactiveDismissDisabled(exporting)
    .onAppear { store.checkModels() }
    .alert("Clear all local training examples?", isPresented: $confirmClear) {
      Button("Cancel", role: .cancel) {}
      Button("Clear examples", role: .destructive) { store.clearTraining() }
    } message: { Text("This permanently removes the training collection and its review edits from this Mac.") }
  }

  private func export() {
    let panel = NSSavePanel(); panel.nameFieldStringValue = "image-agent-reviewed.jsonl"
    panel.allowedContentTypes = [UTType(filenameExtension: "jsonl") ?? .plainText]
    guard panel.runModal() == .OK, let destination = panel.url else { return }
    exporting = true
    Task { await store.exportReviewed(to: destination); exporting = false; dismiss() }
  }
}

struct ImageFeedbackEditor: View {
  @ObservedObject var store: ImageStudioStore
  let turn: ImageExchange
  @Environment(\.dismiss) private var dismiss
  @State private var target: ImageFeedback
  @State private var issue: String?

  init(store: ImageStudioStore, turn: ImageExchange) {
    self.store = store; self.turn = turn
    _target = State(initialValue: ImageFeedback(action: turn.imagePath == nil ? "reply" : "render",
      message: turn.reply ?? "", prompt: turn.renderPrompt ?? ""))
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text("Review training example").font(.title2.weight(.semibold))
      Text(turn.user).font(.callout).foregroundStyle(.secondary).lineLimit(3).textSelection(.enabled)
      Picker("Expected action", selection: $target.action) {
        Text("Reply").tag("reply"); Text("Generate image").tag("render")
      }.pickerStyle(.segmented)
      Text("Desired answer").font(.headline)
      TextEditor(text: $target.message).font(.body).frame(height: 75).border(.quaternary)
      if target.action == "render" {
        Text("Generation prompt").font(.headline)
        TextEditor(text: $target.prompt).font(.body).frame(height: 94).border(.quaternary)
      }
      if let issue { Text(issue).font(.callout).foregroundStyle(.red).textSelection(.enabled) }
      HStack { Spacer(); Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
        Button("Save review") {
          do { try store.saveFeedback(for: turn, feedback: target); dismiss() }
          catch { issue = error.localizedDescription }
        }.keyboardShortcut(.defaultAction)
        .disabled(target.message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
          (target.action == "render" && target.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
      }
    }.padding(24).frame(width: 440)
    .onAppear {
      do { if let saved = try store.priorFeedback(for: turn) { target = saved } }
      catch { issue = error.localizedDescription }
    }
  }
}
