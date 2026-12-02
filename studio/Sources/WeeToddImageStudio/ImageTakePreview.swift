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

struct ImageGenerationCard: View {
  @ObservedObject var store: ImageStudioStore
  let turn: ImageExchange
  let folder: URL
  let regenerate: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let path = turn.imagePath, let url = try? ImageProject.file(path, in: folder) {
        Button { store.openImage(url, turn: turn) } label: {
          ProjectThumbnail(url: url, pixels: 640)
            .frame(maxWidth: .infinity).frame(height: 150)
            .background(Color(nsColor: .underPageBackgroundColor), in: RoundedRectangle(cornerRadius: 5))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help("View image").accessibilityLabel("View generated image")
        Text("\(turn.canvas.label) · \(turn.canvas.mode == .native ? "Native H3" : "RelayVSR")")
          .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        HStack {
          Button(action: regenerate) { Label("Generate again…", systemImage: "arrow.clockwise") }
            .disabled(store.busy || store.importing)
          Spacer()
          if let prompt = turn.renderPrompt, !prompt.isEmpty {
            Button { store.savePrompt(prompt) } label: { Image(systemName: "bookmark") }
              .buttonStyle(.borderless).help("Save generation prompt").accessibilityLabel("Save generation prompt")
          }
        }.controlSize(.small)
      } else if turn.id == store.activeTurnID, let preview = store.livePreview {
        Image(decorative: preview.image, scale: 1).resizable().aspectRatio(contentMode: .fit)
          .frame(maxWidth: .infinity).frame(height: 150)
          .accessibilityLabel("Live image preview")
        Group {
          switch preview.stage {
          case let .sampling(step, total):
            ProgressView(value: Double(step), total: Double(max(1, total))) {
              Text("Sampling · Step \(step) of \(total)")
            }
          case .upscaling:
            Label("Upscaling with RelayVSR", systemImage: "arrow.up.left.and.arrow.down.right")
          }
        }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
      }
    }
    .padding(9).frame(maxWidth: 280, alignment: .leading)
    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 9))
    .overlay {
      if store.focusedGeneration?.turnID == turn.id {
        RoundedRectangle(cornerRadius: 9).strokeBorder(Color.accentColor, lineWidth: 2).allowsHitTesting(false)
      }
    }
  }
}

struct ImageStudioImageDetail: View {
  @ObservedObject var store: ImageStudioStore
  let project: ImageProject
  let folder: URL
  let url: URL
  let turn: ImageExchange?
  @Environment(\.dismiss) private var dismiss
  @State private var details = false
  @State private var saving = false
  @State private var exportIssue: String?
  @State private var exportTask: Task<Void, Never>?

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack {
        Text(title).font(.headline).lineLimit(1)
        Spacer()
        Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
      }.padding(14)
      Divider()
      ProjectThumbnail(url: url, pixels: 2400)
        .padding(12).frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .underPageBackgroundColor))
        .accessibilityLabel(title)
      Divider()
      VStack(alignment: .leading, spacing: 10) {
        if let turn {
          HStack {
            Text(turn.canvas.label)
            Text("·").foregroundStyle(.tertiary)
            Text("Seed \(String(turn.seed))").textSelection(.enabled)
            Spacer()
            Button { details = true } label: { Label("Prompt", systemImage: "text.alignleft") }
              .buttonStyle(.borderless).popover(isPresented: $details) { promptDetails(turn) }
          }.font(.caption.monospacedDigit())
        }
        HStack {
          Menu("Save As…") {
            ForEach(ImageTakeFileFormat.allCases, id: \.self) { format in
              Button(format.rawValue + "…") { save(as: format) }
            }
          }.fixedSize().disabled(saving)
          Button("Open") { NSWorkspace.shared.open(url) }.help("Open the full-resolution image")
          Button("Discuss in chat") { store.discussImage(url, turn: turn) }
            .help("Attach this picture so the director can inspect it and answer questions")
          Button("Reveal") { NSWorkspace.shared.activateFileViewerSelecting([url]) }.help("Reveal the original in Finder")
          Spacer()
          if let turn, let path = turn.imagePath {
            Button { store.useAsReference(turn) } label: { Label("Use as reference", systemImage: "paperclip") }
              .disabled(project.draft.references.count >= 4 || project.draft.references.contains { $0.path == path })
          }
        }.controlSize(.small)
      }.padding(14)
    }
    .frame(minWidth: 460, idealWidth: 760, minHeight: 320, idealHeight: 580)
    .onDisappear { exportTask?.cancel() }
    .alert("Couldn’t save image", isPresented: Binding(get: { exportIssue != nil }, set: { if !$0 { exportIssue = nil } })) {
      Button("OK") { exportIssue = nil }
    } message: { Text(exportIssue ?? "") }
  }

  private var title: String {
    if turn != nil { return "Generated image" }
    let prefix = folder.standardizedFileURL.path + "/"
    let filePath = url.standardizedFileURL.path
    if filePath.hasPrefix(prefix) {
      let relativePath = String(filePath.dropFirst(prefix.count))
      if let reference = project.references.first(where: { $0.path == relativePath }) { return reference.name }
    }
    return url.lastPathComponent
  }

  private func promptDetails(_ turn: ImageExchange) -> some View {
    VStack(alignment: .leading, spacing: 10) {
      ScrollView {
        VStack(alignment: .leading, spacing: 6) {
          Text("Original request").font(.headline)
          Text(turn.user).textSelection(.enabled)
          if let prompt = turn.renderPrompt, !prompt.isEmpty {
            Divider().padding(.vertical, 4)
            Text("Prompt sent to H3").font(.headline)
            Text(prompt).textSelection(.enabled)
          }
        }.frame(maxWidth: .infinity, alignment: .leading)
      }.frame(maxHeight: 280)
      if let prompt = turn.renderPrompt, !prompt.isEmpty {
        HStack {
          Button("Copy prompt") {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(prompt, forType: .string)
          }
          Button("Save prompt") { store.savePrompt(prompt) }
        }
      }
      Button("Show request in Finder") {
        NSWorkspace.shared.activateFileViewerSelecting([folder.appendingPathComponent(turn.takePath + "/request.json")])
      }
      Button("Restore request in chat") { store.restore(turn); details = false; dismiss() }.disabled(store.busy)
    }.padding(16).frame(width: 370)
  }

  private func save(as format: ImageTakeFileFormat) {
    saving = true
    exportTask = Task { @MainActor in
      defer { saving = false; exportTask = nil }
      do {
        let export = try await Task.detached(priority: .userInitiated) { [folder, url, turn] in
          if let turn { return try ImageTakeExport.resolve(stored: url, takePath: turn.takePath, projectFolder: folder) }
          return ImageTakeExport(source: url, storage: nil)
        }.value
        guard !Task.isCancelled else { return }
        let panel = NSSavePanel()
        panel.title = "Save Image As"
        panel.message = export.panelMessage(for: format)
        panel.allowedContentTypes = [format.type]
        let basename = turn.map { "Image-" + String($0.seed) } ?? (title as NSString).deletingPathExtension
        panel.nameFieldStringValue = basename + "." + (format.type.preferredFilenameExtension ?? format.rawValue.lowercased())
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        try await Task.detached(priority: .userInitiated) { try export.save(as: format, to: destination) }.value
      } catch { exportIssue = error.localizedDescription }
    }
  }
}
