import AppKit
import ImageIO
import SwiftUI

struct ProjectThumbnail: View {
  let url: URL
  let pixels: Int
  var mode: ContentMode = .fit
  @State private var bitmap: CGImage?
  @State private var unavailable = false

  var body: some View {
    Group {
      if let bitmap { Image(decorative: bitmap, scale: 1).resizable().aspectRatio(contentMode: mode) }
      else if unavailable { Image(systemName: "photo.badge.exclamationmark").foregroundStyle(.secondary).accessibilityLabel("Image unavailable") }
      else { ProgressView().controlSize(.small) }
    }
    .task(id: url) {
      bitmap = nil; unavailable = false
      let image = await Task.detached(priority: .utility) { [url, pixels] () -> CGImage? in
        guard let src = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
          kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: pixels,
          kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
      }.value
      guard !Task.isCancelled else { return }
      bitmap = image; unavailable = image == nil
    }
  }
}

struct ReferenceThumbnail: View {
  let reference: ProjectReference
  let index: Int
  let folder: URL
  var body: some View {
    ZStack(alignment: .bottomLeading) {
      if let url = try? ImageProject.file(reference.path, in: folder) {
        ProjectThumbnail(url: url, pixels: 96, mode: .fill).frame(width: 38, height: 32).clipped()
      }
      Text("\(index + 1)").font(.system(size: 9, weight: .bold)).foregroundStyle(.white)
        .padding(.horizontal, 3).background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 2)).padding(2)
    }.frame(width: 38, height: 32).background(.quaternary).clipShape(RoundedRectangle(cornerRadius: 4))
      .accessibilityLabel("Reference \(index + 1), \(reference.name)")
  }
}

struct ImageTakePreview: View {
  @ObservedObject var store: ImageStudioStore
  let project: ImageProject
  let folder: URL
  @State private var details = false
  @State private var saving = false
  private var images: [ImageExchange] { project.exchanges.filter { $0.imagePath != nil } }
  private var selected: ImageExchange? { images.first { $0.id == store.previewID } ?? images.last }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack {
        Text("Image preview").font(.headline); Spacer()
        if store.livePreview == nil, !images.isEmpty {
          Picker("Preview", selection: Binding(get: { selected?.id }, set: { store.previewID = $0 })) {
            ForEach(Array(images.enumerated()), id: \.element.id) { i, turn in Text("Image \(i + 1)").tag(Optional(turn.id)) }
          }.labelsHidden().fixedSize()
        }
      }.padding(16)
      Divider()
      if let live = store.livePreview {
        Image(decorative: live.image, scale: 1)
          .resizable().interpolation(.high).aspectRatio(contentMode: .fit).padding(18)
          .frame(maxWidth: .infinity, maxHeight: .infinity)
          .background(Color(nsColor: .underPageBackgroundColor))
          .accessibilityLabel("Live image preview")
        Divider()
        Group {
          switch live.stage {
          case let .sampling(step, total): Text("Draft preview · Step \(step) of \(total)")
          case .upscaling: Text("Native image · Upscaling with RelayVSR")
          }
        }.font(.caption.monospacedDigit()).foregroundStyle(.secondary).padding(12)
      } else if let turn = selected, let path = turn.imagePath, let url = try? ImageProject.file(path, in: folder) {
        ZStack {
          Color(nsColor: .underPageBackgroundColor)
          ProjectThumbnail(url: url, pixels: 1600).padding(18)
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
        Divider()
        VStack(alignment: .leading, spacing: 10) {
          HStack { Text(turn.canvas.label).font(.caption.monospacedDigit()); Text("·").foregroundStyle(.tertiary)
            Text("Seed \(String(turn.seed))").font(.caption.monospacedDigit()).textSelection(.enabled); Spacer()
            Button { details = true } label: { Label("Prompt", systemImage: "text.alignleft") }
              .buttonStyle(.borderless).help("Inspect the prompt sent to H3 and the original request") }
          HStack {
            Menu("Save As…") {
              ForEach(ImageTakeFileFormat.allCases, id: \.self) { format in
                Button(format.rawValue + "…") { save(turn, stored: url, as: format) }
              }
            }.fixedSize().disabled(saving)
            Button("Open") { NSWorkspace.shared.open(url) }.help("Open the full-resolution image")
            Button("Reveal") { NSWorkspace.shared.activateFileViewerSelecting([url]) }.help("Reveal this image in Finder")
            Spacer()
            Button { store.useAsReference(turn) } label: { Label("Use as reference", systemImage: "paperclip") }
              .disabled(project.draft.references.count >= 4 || project.draft.references.contains { $0.path == path })
          }.controlSize(.small)
        }.padding(12)
        .popover(isPresented: $details) {
          VStack(alignment: .leading, spacing: 12) {
            if let prompt = turn.renderPrompt {
              HStack {
                Text("Prompt sent to H3").font(.headline)
                Spacer()
                Button("Copy") {
                  NSPasteboard.general.clearContents()
                  NSPasteboard.general.setString(prompt, forType: .string)
                }
              }
              ScrollView { Text(prompt).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                .frame(maxHeight: 280)
              Divider()
            }
            Button("Show request in Finder") { NSWorkspace.shared.activateFileViewerSelecting([folder.appendingPathComponent(turn.takePath + "/request.json")]) }
            Button("Restore request in chat") { store.restore(turn); details = false }.disabled(store.busy)
          }.padding(16).frame(width: 370)
        }
      } else {
        VStack(spacing: 10) {
          Image(systemName: "viewfinder").font(.system(size: 44, weight: .ultraLight)).foregroundStyle(.tertiary)
          Text("Your images will appear here").font(.callout).foregroundStyle(.secondary)
        }.frame(maxWidth: .infinity, maxHeight: .infinity).background(Color(nsColor: .underPageBackgroundColor))
      }
    }
  }

  private func save(_ turn: ImageExchange, stored: URL, as format: ImageTakeFileFormat) {
    saving = true
    Task { @MainActor in
      defer { saving = false }
      do {
        let export = try await Task.detached(priority: .userInitiated) { [folder] in
          try ImageTakeExport.resolve(stored: stored, takePath: turn.takePath, projectFolder: folder)
        }.value
        let panel = NSSavePanel()
        panel.title = "Save Image As"
        panel.message = export.panelMessage(for: format)
        panel.allowedContentTypes = [format.type]
        panel.nameFieldStringValue = "Image-" + String(turn.seed) + "." + (format.type.preferredFilenameExtension ?? format.rawValue.lowercased())
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        try await Task.detached(priority: .userInitiated) { try export.save(as: format, to: destination) }.value
      } catch { store.notice = error.localizedDescription }
    }
  }

}
