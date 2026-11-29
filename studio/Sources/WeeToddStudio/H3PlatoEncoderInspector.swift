import AppKit
import StudioCore
import SwiftUI

struct H3PlatoEncoderInspector: View {
  @EnvironmentObject var store: StudioStore
  let clip: Clip
  let profileLinks: H3PlatoEncoderLinks?
  let canSelect: Bool
  @AppStorage("weetodd.h3PlatoDonor") private var rememberedDonor = ""
  @AppStorage("weetodd.h3PlatoKey") private var rememberedKey = ""
  @AppStorage("weetodd.h3PlatoSink") private var rememberedSink = ""

  private var selected: H3PlatoEncoderLinks? { clip.generationSelection?.h3PlatoEncoder ?? profileLinks }

  private func defaults() -> H3PlatoEncoderLinks {
    func installed(_ relative: String) -> String {
      guard !store.generationLibraryRootDirectory.isEmpty else { return "" }
      let url = URL(fileURLWithPath: store.generationLibraryRootDirectory).appendingPathComponent(relative)
      return FileManager.default.fileExists(atPath: url.path) ? url.path : ""
    }
    let folder = "WeeTodd/PlatoKeys/H3/"
    return .init(donorDirectory: rememberedDonor.isEmpty ? installed("WeeTodd/assistant-qualification/Qwen3.5-4B-MLX-4bit") : rememberedDonor,
      keyPath: rememberedKey.isEmpty ? installed(folder + H3PlatoEncoderLinks.keyFilename) : rememberedKey,
      sinkPath: rememberedSink.isEmpty ? installed(folder + H3PlatoEncoderLinks.sinkFilename) : rememberedSink)
  }

  private func set(_ links: H3PlatoEncoderLinks?) {
    store.editClip { current in
      guard current.id == clip.id, current.engine == .h3 else { return }
      var selection = current.generationSelection ?? GenerationSelection(task: current.inferredTask, preset: .custom)
      selection.h3PlatoEncoder = links
      current.generationSelection = selection
    }
  }

  private func link(_ title: String, _ property: WritableKeyPath<H3PlatoEncoderLinks, String>, directory: Bool = false) -> some View {
    let value = selected?[keyPath: property] ?? ""
    return HStack {
      VStack(alignment: .leading) {
        Text(title)
        Text(value.isEmpty ? "Choose an installed " + (directory ? "folder" : "file") : value)
          .font(.caption2).foregroundStyle(.secondary).lineLimit(2).truncationMode(.middle).textSelection(.enabled)
      }
      Spacer()
      Button("Choose…") {
        let panel = NSOpenPanel()
        panel.title = title
        panel.canChooseDirectories = directory
        panel.canChooseFiles = !directory
        panel.allowsMultipleSelection = false
        if !value.isEmpty { panel.directoryURL = URL(fileURLWithPath: value).deletingLastPathComponent() }
        guard panel.runModal() == .OK, let url = panel.url, var links = selected else { return }
        links[keyPath: property] = url.standardizedFileURL.resolvingSymlinksInPath().path
        if directory { rememberedDonor = links.donorDirectory }
        if property == \.keyPath {
          rememberedKey = links.keyPath
          let sibling = url.deletingLastPathComponent().appendingPathComponent(H3PlatoEncoderLinks.sinkFilename)
          if FileManager.default.isReadableFile(atPath: sibling.path) {
            links.sinkPath = sibling.path
            rememberedSink = sibling.path
          }
        }
        if property == \.sinkPath { rememberedSink = links.sinkPath }
        set(links)
      }.accessibilityLabel("Choose " + title)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 7) {
      Picker("Text encoder", selection: Binding(get: { selected != nil }, set: { enabled in
        set(enabled ? (profileLinks ?? defaults()) : nil)
      })) {
        Text("Qwen3-VL-32B").tag(false).disabled(profileLinks != nil)
        Text("Qwen3.5-4B · Plato’s Key").tag(true).disabled(!canSelect)
      }.accessibilityIdentifier("h3-text-encoder")
      if selected != nil {
        Text("Experimental · Independent text-to-video with generated audio. Use 32B when exact dialogue matters.")
          .font(.caption2).foregroundStyle(.secondary)
        link("4-bit donor", \.donorDirectory, directory: true)
        link("H3 ridge key", \.keyPath)
        link("First-token sink", \.sinkPath)
        if profileLinks != nil {
          Text("Choose a standard H3 model profile to use the 32B encoder.").font(.caption2).foregroundStyle(.secondary)
        }
      }
    }
  }
}
