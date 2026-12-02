import Foundation
import ImageIO
import StudioCore

struct ProjectReference: Codable, Identifiable, Equatable {
  let id: UUID
  let name: String
  let path: String
  var roleDescription: String?
}

struct ImageDraft: Codable, Equatable {
  var text = ""
  var references: [ProjectReference] = []
  var canvas = ImageCanvas.square
  var seed = ""
  var fixedSeed: UInt32? { UInt32(seed.trimmingCharacters(in: .whitespacesAndNewlines)) }
  var validSeed: Bool { seed.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || fixedSeed != nil }
}

struct ImageExchange: Codable, Identifiable {
  enum State: String, Codable { case running, complete, failed, cancelled, interrupted }
  let id: UUID
  let submitted: Date
  let user: String
  let references: [ProjectReference]
  let canvas: ImageCanvas
  let seed: UInt32
  var state: State = .running
  var reply: String?
  var assistantHistory: String?
  var renderPrompt: String?
  var imagePath: String?
  var issue: String?
  var trainingID: UUID?
  var trainingEpoch: UUID?
  var regeneratedFrom: UUID?
  var masterFormat: GeneratedStillFormat? = nil
  var takePath: String { "Takes/\(id.uuidString)" }
  var userContent: String {
    guard !references.isEmpty else { return user }
    let roles = references.enumerated().map { i, reference in
      let role = reference.roleDescription?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
      return "<Picture \(i + 1)>: " + (role.isEmpty ? "No role description supplied." : role)
    }
    return ([user, "Attached photo roles"] + roles).joined(separator: "\n")
  }

}

struct ImageTurnRequest: Codable {
  let messages: [H3ImageAgentTurn]
  let references: [ProjectReference]
  let width: Int
  let height: Int
  let seed: UInt32
  let modelRoot: URL
  let resolutionMode: H3ImageResolutionMode?
  var renderPrompt: String? = nil
  var regeneratedFrom: UUID? = nil
  var masterFormat: GeneratedStillFormat? = nil
}

struct ImageChat: Codable, Identifiable {
  let id: UUID
  var draft = ImageDraft()
  var exchanges: [ImageExchange] = []

  var title: String {
    guard let brief = exchanges.first?.user.split(whereSeparator: { $0.isWhitespace }).joined(separator: " "),
      !brief.isEmpty else { return "New chat" }
    return brief.count <= 56 ? brief : String(brief.prefix(55)) + "…"
  }
}

struct SavedImagePrompt: Codable, Identifiable, Equatable {
  let id: UUID
  let text: String

  init(id: UUID = UUID(), text: String) {
    self.id = id
    self.text = text
  }
}

struct ProjectGeneration: Identifiable {
  var id: UUID { turn.id }
  let chatID: UUID
  let chatTitle: String
  let turn: ImageExchange
  let path: String
}

struct ImageProject: Codable, Identifiable {
  let version: Int
  let id: UUID
  var title: String
  var chats: [ImageChat]
  var selectedChatID: UUID
  var references: [ProjectReference] = []
  var savedPrompts: [SavedImagePrompt] = []

  init(title: String) {
    version = 3; id = UUID(); self.title = title
    let chat = ImageChat(id: UUID())
    chats = [chat]; selectedChatID = chat.id
  }

  private enum CodingKeys: String, CodingKey { case version, id, title, chats, selectedChatID, references, savedPrompts }
  private enum LegacyKeys: String, CodingKey { case draft, exchanges }

  init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    let savedVersion = try c.decode(Int.self, forKey: .version)
    id = try c.decode(UUID.self, forKey: .id); title = try c.decode(String.self, forKey: .title)
    version = 3
    switch savedVersion {
    case 1:
      let legacy = try decoder.container(keyedBy: LegacyKeys.self)
      chats = [ImageChat(id: id, draft: try legacy.decode(ImageDraft.self, forKey: .draft),
                         exchanges: try legacy.decode([ImageExchange].self, forKey: .exchanges))]
      selectedChatID = id
    case 2, 3:
      chats = try c.decode([ImageChat].self, forKey: .chats)
      selectedChatID = try c.decode(UUID.self, forKey: .selectedChatID)
      guard chats.contains(where: { $0.id == selectedChatID }), Set(chats.map(\.id)).count == chats.count else {
        throw ProjectIssue("This project's chat list is invalid.")
      }
    default: throw ProjectIssue("This project requires a different version of Image Studio.")
    }
    if savedVersion >= 3 {
      references = try c.decode([ProjectReference].self, forKey: .references)
      savedPrompts = try c.decode([SavedImagePrompt].self, forKey: .savedPrompts)
      guard Set(savedPrompts.map(\.id)).count == savedPrompts.count else {
        throw ProjectIssue("This project contains duplicate saved prompt IDs.")
      }
    }
  }

  private var selectedIndex: Int { chats.firstIndex { $0.id == selectedChatID }! }
  var selectedChat: ImageChat { chats[selectedIndex] }
  var draft: ImageDraft {
    get { chats[selectedIndex].draft }
    set { chats[selectedIndex].draft = newValue }
  }
  var exchanges: [ImageExchange] {
    get { chats[selectedIndex].exchanges }
    set { chats[selectedIndex].exchanges = newValue }
  }

  var generations: [ProjectGeneration] {
    chats.flatMap { chat in
      let title = chat.title
      return chat.exchanges.compactMap { turn in
        turn.imagePath.map { ProjectGeneration(chatID: chat.id, chatTitle: title, turn: turn, path: $0) }
      }
    }.sorted { $0.turn.submitted > $1.turn.submitted }
  }

  var history: [H3ImageAgentTurn] {
    exchanges.flatMap { exchange -> [H3ImageAgentTurn] in
      guard exchange.state == .complete, let reply = exchange.reply else { return [] }
      return [.init(role: "user", content: exchange.userContent), .init(role: "assistant", content: exchange.assistantHistory ??
        H3ImageAgentResult(message: reply, prompt: exchange.renderPrompt, imageURL: nil).historyContent)]
    }
  }

  static func read(_ folder: URL) throws -> Self {
    let manifest = try file("project.json", in: folder)
    var project = try JSONDecoder().decode(Self.self, from: Data(contentsOf: manifest))
    let exchanges = project.chats.flatMap(\.exchanges)
    guard Set(exchanges.map(\.id)).count == exchanges.count else {
      throw ProjectIssue("This project contains duplicate turns.")
    }
    let attachments = project.chats.map(\.draft.references) + exchanges.map(\.references)
    for references in attachments {
      guard references.count <= 4, Set(references.map(\.id)).count == references.count else {
        throw ProjectIssue("This project has an invalid reference list.")
      }
    }
    project.references = try referenceCatalog(project.references + attachments.flatMap { $0 }, in: folder)
    for image in exchanges.compactMap(\.imagePath) { _ = try file(image, in: folder) }
    return project
  }

  func write(_ folder: URL) throws { try Self.write(self, to: Self.file("project.json", in: folder)) }

  static func write<T: Encodable>(_ value: T, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    try encoder.encode(value).write(to: url, options: .atomic)
  }

  static func file(_ relative: String, in folder: URL) throws -> URL {
    let components = relative.split(separator: "/", omittingEmptySubsequences: false)
    guard components.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }), !relative.contains("\0") else {
      throw ProjectIssue("A project file path is invalid.")
    }
    let root = folder.standardizedFileURL.resolvingSymlinksInPath()
    var url = root
    for component in components {
      url = url.appendingPathComponent(String(component)).resolvingSymlinksInPath()
      guard url.path.hasPrefix(root.path + "/") else { throw ProjectIssue("A project file points outside its folder.") }
    }
    return url
  }

  // Older projects stored attachments per turn and left detached uploads in References/.
  // Keep each turn's ordered IDs and roles intact while indexing its assets by project path.
  private static func referenceCatalog(_ records: [ProjectReference], in folder: URL) throws -> [ProjectReference] {
    var result: [ProjectReference] = []
    var pathByID: [UUID: String] = [:]
    var seenPaths = Set<String>()
    for record in records {
      if let previous = pathByID.updateValue(record.path, forKey: record.id), previous != record.path {
        throw ProjectIssue("This project has one reference ID assigned to different files.")
      }
      if seenPaths.insert(record.path).inserted {
        _ = try file(record.path, in: folder)
        result.append(ProjectReference(id: record.id, name: record.name, path: record.path))
      }
    }

    let directory = try file("References", in: folder)
    guard FileManager.default.fileExists(atPath: directory.path) else { return result }
    let files = try FileManager.default.contentsOfDirectory(at: directory,
      includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey], options: [.skipsHiddenFiles])
    for url in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
      let path = "References/" + url.lastPathComponent
      guard !seenPaths.contains(path), let id = UUID(uuidString: url.deletingPathExtension().lastPathComponent),
        pathByID[id] == nil else { continue }
      let properties = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
      guard properties.isRegularFile == true, properties.isSymbolicLink != true,
        isImage(url) else { continue }
      result.append(ProjectReference(id: id, name: "Recovered " + url.lastPathComponent, path: path))
      pathByID[id] = path
    }
    return result
  }

  private static func isImage(_ url: URL) -> Bool {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary)
    else { return false }
    return CGImageSourceGetCount(source) > 0
  }

  static func importReferences(_ urls: [URL], into folder: URL, existing: [ProjectReference] = []) throws -> [ProjectReference] {
    let manager = FileManager.default
    let directory = try file("References", in: folder)
    try manager.createDirectory(at: directory, withIntermediateDirectories: true)
    var bySize: [Int: [(url: URL, reference: ProjectReference)]] = [:]
    for ref in existing {
      let url = try file(ref.path, in: folder)
      if let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize {
        bySize[size, default: []].append((url, ref))
      }
    }
    var created: [URL] = [], result: [ProjectReference] = []
    var included = Set<UUID>()
    do {
      for source in urls {
        guard source.isFileURL else { throw ProjectIssue("Choose a local image file.") }
        let resolved = source.standardizedFileURL.resolvingSymlinksInPath()
        let values = try resolved.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
        guard values.isRegularFile == true, let size = values.fileSize, isImage(resolved) else {
          throw ProjectIssue("Couldn’t read \(source.lastPathComponent) as an image.")
        }
        let reference: ProjectReference
        if let match = bySize[size]?.first(where: {
          $0.url == resolved || manager.contentsEqual(atPath: $0.url.path, andPath: resolved.path)
        }) {
          reference = match.reference
        } else {
          let id = UUID()
          let filename = id.uuidString + (source.pathExtension.isEmpty ? "" : "." + source.pathExtension)
          reference = ProjectReference(id: id, name: source.lastPathComponent, path: "References/" + filename)
          let destination = try file(reference.path, in: folder)
          try manager.copyItem(at: resolved, to: destination)
          created.append(destination)
          bySize[size, default: []].append((destination, reference))
        }
        if included.insert(reference.id).inserted { result.append(reference) }
      }
      return result
    } catch {
      for url in created { try? manager.removeItem(at: url) }
      throw error
    }
  }
}

struct ProjectIssue: LocalizedError {
  var errorDescription: String?
  init(_ description: String) { errorDescription = description }
}

struct ImageFeedback: Codable, Equatable {
  var action: String
  var message: String
  var prompt: String
}
