import AppKit
import InferenceContracts
import StudioCore
import SwiftUI

struct H3PlatoEncoderInspector: View {
  @EnvironmentObject var store: StudioStore
  let clip: Clip
  let profileLinks: H3PlatoEncoderLinks?
  let canSelect: Bool
  @AppStorage("weetodd.h3PlatoDonor") private var rememberedDonor = ""
  @AppStorage("weetodd.h3PlatoKey") private var rememberedKey = ""
  @AppStorage("weetodd.h3PlatoKeySHA256") private var rememberedKeySHA256 = ""
  @AppStorage("weetodd.h3PlatoSink") private var rememberedSink = ""
  @AppStorage("weetodd.h3PlatoTargetTokenizer") private var rememberedTarget = ""
  @AppStorage("weetodd.h3Plato08BLinks") private var remembered08B = Data()
  @AppStorage("weetodd.h3Plato2BLinks") private var remembered2B = Data()
  @State private var checkingKey = false

  private var selected: H3PlatoEncoderLinks? { clip.generationSelection?.h3PlatoEncoder ?? profileLinks }

  private func selectProjectedEncoder(_ donor: H3PlatoKeySelection.Donor) {
    if let profileLinks, profileLinks.variant?.donor == donor { set(profileLinks); return }
    let remembered: H3PlatoEncoderLinks
    switch donor {
    case .qwen08B, .qwen2B:
      let data = donor == .qwen08B ? remembered08B : remembered2B
      remembered = (try? JSONDecoder().decode(H3PlatoEncoderLinks.self, from: data))
        ?? H3PlatoEncoderLinks(keySHA256: donor.ridgeKey.keySHA256)
    case .qwen4B:
      remembered = H3PlatoEncoderLinks(donorDirectory: rememberedDonor, keyPath: rememberedKey, sinkPath: rememberedSink,
        keySHA256: rememberedKey.isEmpty || rememberedKeySHA256.isEmpty ? nil : rememberedKeySHA256,
        targetTokenizerPath: rememberedKey.isEmpty || rememberedTarget.isEmpty ? nil : rememberedTarget)
    }
    let root = store.generationLibraryRootDirectory
    let session = store.documentSessionID, initial = store.selectedClip
    checkingKey = true
    Task {
      defer { checkingKey = false }
      let links = await Task.detached(priority: .userInitiated) {
        H3PlatoEncoderLinks.initialSelection(library: root.isEmpty ? nil : URL(fileURLWithPath: root), remembered: remembered, donor: donor)
      }.value
      guard store.documentSessionID == session, store.selectedClip == initial else { return }
      set(links)
    }
  }

  private func set(_ links: H3PlatoEncoderLinks?) {
    store.editClip { current in
      guard current.id == clip.id, current.engine == .h3 else { return }
      var selection = current.generationSelection ?? GenerationSelection(task: current.inferredTask, preset: .custom)
      selection.h3PlatoEncoder = links
      current.generationSelection = selection
    }
  }

  private func browse(_ title: String, current: String, directory: Bool = false) -> URL? {
    let panel = NSOpenPanel()
    panel.title = title
    panel.canChooseDirectories = directory
    panel.canChooseFiles = !directory
    panel.allowsMultipleSelection = false
    if !current.isEmpty { panel.directoryURL = URL(fileURLWithPath: current).deletingLastPathComponent() }
    guard panel.runModal() == .OK else { return nil }
    return panel.url
  }

  private func rememberAndApply(_ links: H3PlatoEncoderLinks) {
    switch links.variant?.donor {
    case .qwen08B:
      if let data = try? JSONEncoder().encode(links) { remembered08B = data }
    case .qwen2B:
      if let data = try? JSONEncoder().encode(links) { remembered2B = data }
    case .qwen4B:
      rememberedDonor = links.donorDirectory
      rememberedKey = links.keyPath
      rememberedKeySHA256 = links.keySHA256
      rememberedSink = links.sinkPath
      rememberedTarget = links.targetTokenizerPath ?? ""
    case nil: return
    }
    set(links)
  }

  private func chooseKey(_ links: H3PlatoEncoderLinks, variant: H3PlatoKeySelection.Variant? = nil) {
    var candidate: URL?
    if let variant {
      var folders: [URL] = []
      if !links.keyPath.isEmpty { folders.append(URL(fileURLWithPath: links.keyPath).deletingLastPathComponent()) }
      if !store.generationLibraryRootDirectory.isEmpty {
        folders.append(URL(fileURLWithPath: store.generationLibraryRootDirectory).appendingPathComponent("WeeTodd/PlatoKeys/H3"))
      }
      candidate = folders.map { $0.appendingPathComponent(variant.filename) }.first { FileManager.default.isReadableFile(atPath: $0.path) }
    }
    guard let url = candidate ?? browse("H3 projection key", current: links.keyPath) else { return }
    let session = store.documentSessionID, initial = store.selectedClip
    checkingKey = true
    Task {
      defer { checkingKey = false }
      do {
        var updated = try await Task.detached(priority: .userInitiated) { try links.selectingKey(url) }.value
        guard store.documentSessionID == session, store.selectedClip == initial else { return }
        guard variant == nil || updated.variant == variant else {
          throw StudioError.invalid("Choose the published " + H3PlatoEncoderLinks.label(for: variant) + " file.")
        }
        let sibling = url.deletingLastPathComponent().appendingPathComponent(H3PlatoEncoderLinks.sinkFilename)
        if FileManager.default.isReadableFile(atPath: sibling.path) { updated.sinkPath = sibling.path }
        rememberAndApply(updated)
      } catch {
        if store.documentSessionID == session, store.selectedClip == initial { store.error = error.localizedDescription }
      }
    }
  }

  private func link(_ title: String, value: String, choose: @escaping () -> Void) -> some View {
    HStack {
      VStack(alignment: .leading) {
        Text(title)
        Text(value.isEmpty ? "Choose installed component" : value)
          .font(.caption2).foregroundStyle(.secondary).lineLimit(2).truncationMode(.middle).textSelection(.enabled)
      }
      Spacer()
      Button("Choose…", action: choose).accessibilityLabel("Choose " + title)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 7) {
      Picker("Text encoder", selection: Binding(get: { selected?.variant?.donor }, set: { donor in
        if let donor { selectProjectedEncoder(donor) } else { set(nil) }
      })) {
        Text("Qwen3-VL-32B").tag(nil as H3PlatoKeySelection.Donor?).disabled(profileLinks != nil)
        ForEach(H3PlatoKeySelection.Donor.allCases, id: \.self) { donor in
          Text(donor.modelName + " · Plato’s Key").tag(Optional(donor)).disabled(!canSelect)
        }
      }.accessibilityIdentifier("h3-text-encoder")
      if var links = selected {
        Text(links.variant == .textLoRA
          ? "Independent text-to-video with generated audio. This key reproduced the spoken test line. Wording can vary with the prompt and seed."
          : "Independent text-to-video with generated audio.")
          .font(.caption2).foregroundStyle(.secondary)
        link("4-bit donor", value: links.donorDirectory) {
          guard let url = browse("4-bit donor", current: links.donorDirectory, directory: true) else { return }
          guard let family = links.variant?.donor else { return }
          do {
            try H3PlatoEncoderLinks.validateDonor(url, expected: family)
            links.donorDirectory = url.standardizedFileURL.resolvingSymlinksInPath().path
            rememberAndApply(links)
          } catch { store.error = error.localizedDescription }
        }
        Picker("Projection key", selection: Binding(get: { links.variant }, set: { variant in
          if let variant { chooseKey(links, variant: variant) }
        })) {
          ForEach(H3PlatoKeySelection.Variant.allCases.filter { $0.donor == links.variant?.donor }, id: \.self) { variant in
            Text(H3PlatoEncoderLinks.label(for: variant)).tag(Optional(variant))
          }
        }.accessibilityIdentifier("h3-projection-key-variant")
        link(checkingKey ? "Verifying H3 projection key…" : "Key file", value: links.keyPath) { chooseKey(links) }
        if let target = links.targetTokenizerPath {
          link("H3 target tokenizer", value: target) {
            guard let url = browse("Original H3 target tokenizer", current: target) else { return }
            links.targetTokenizerPath = url.standardizedFileURL.resolvingSymlinksInPath().path
            rememberAndApply(links)
          }
        }
        link("First-token sink", value: links.sinkPath) {
          guard let url = browse("First-token sink", current: links.sinkPath) else { return }
          links.sinkPath = url.standardizedFileURL.resolvingSymlinksInPath().path
          rememberAndApply(links)
        }
        if profileLinks != nil {
          Text("Choose a standard H3 model profile to use the 32B encoder.").font(.caption2).foregroundStyle(.secondary)
        }
      }
    }.disabled(checkingKey)
  }
}
