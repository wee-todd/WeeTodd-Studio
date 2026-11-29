import AppKit
import StudioCore
import SwiftUI

struct MOSSPlatoEncoderView: View {
  @EnvironmentObject var store: StudioStore
  let settings: MOSSImageSettings
  @State private var verifying = false

  var body: some View {
    Picker("Text encoder", selection: Binding(get: { settings.platoTextEncoder != nil }, set: { store.selectMOSSProjectedEncoder($0) })) {
      Text("Qwen3.5-9B").tag(false)
      Text("Qwen3.5-2B · Plato’s Key").tag(true)
        .disabled(store.imageDraft?.mossLayout?.sourceReconstruction?.enabled == true || settings.regionalLayout == true)
    }.accessibilityIdentifier("moss-text-encoder").disabled(verifying || store.operationBusy)
    if let links = settings.platoTextEncoder {
      Text("Encodes global prompts from text or a layout. Enforced subject boxes and source reconstruction use Qwen3.5-9B.").font(.caption).foregroundStyle(.secondary)
      LabeledContent("4-bit donor") { fileButton(links.donorDirectory, directory: true) }
      LabeledContent("MOSS ridge key") { fileButton(links.keyPath, directory: false) }
    }
  }

  private func fileButton(_ path: String, directory: Bool) -> some View {
    Button {
      let panel = NSOpenPanel()
      panel.canChooseDirectories = directory; panel.canChooseFiles = !directory
      panel.title = directory ? "Choose the Qwen3.5-2B MLX 4-bit donor" : "Choose the MOSS 2B to 9B ridge key"
      if !path.isEmpty { panel.directoryURL = URL(fileURLWithPath: path).deletingLastPathComponent() }
      guard panel.runModal() == .OK, let url = panel.url else { return }
      let selected = url.standardizedFileURL.resolvingSymlinksInPath()
      let session = store.documentSessionID, draft = store.imageDraft
      verifying = true
      Task {
        defer { verifying = false }
        do {
          try await Task.detached(priority: .userInitiated) {
            if directory { try MOSSPlatoEncoderLinks.verifyDonor(selected) }
            else { try MOSSPlatoEncoderLinks.verifyKey(selected) }
          }.value
          guard store.documentSessionID == session, store.imageDraft == draft,
            var current = store.imageDraft?.mossImage, var links = current.platoTextEncoder else { return }
          if directory { links.donorDirectory = selected.path } else { links.keyPath = selected.path }
          current.platoTextEncoder = links; store.imageDraft?.mossImage = current; store.imageEstimate = nil
          store.rememberMOSSComponents(current)
        } catch { if store.documentSessionID == session, store.imageDraft == draft { store.error = error.localizedDescription } }
      }
    } label: { Text(path.isEmpty ? "Choose…" : path).lineLimit(1).truncationMode(.middle) }
      .help(path).disabled(verifying || store.operationBusy)
  }
}
