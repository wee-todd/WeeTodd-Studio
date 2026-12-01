import Foundation
import ImageIO
import StudioCore

enum ImageCanvas: String, CaseIterable, Codable, Identifiable {
  case square, portrait, landscape, largeSquare
  var id: Self { self }
  var size: (width: Int, height: Int) {
    switch self {
    case .square: return (768, 768)
    case .portrait: return (576, 1024)
    case .landscape: return (1024, 576)
    case .largeSquare: return (1024, 1024)
    }
  }
  var label: String { "\(size.width) × \(size.height)" }
}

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
}

struct ImageProject: Codable, Identifiable {
  let version: Int
  let id: UUID
  var title: String
  var draft = ImageDraft()
  var exchanges: [ImageExchange] = []

  init(title: String) { version = 1; id = UUID(); self.title = title }

  var history: [H3ImageAgentTurn] {
    exchanges.flatMap { exchange -> [H3ImageAgentTurn] in
      guard exchange.state == .complete, let reply = exchange.reply else { return [] }
      return [.init(role: "user", content: exchange.userContent), .init(role: "assistant", content: exchange.assistantHistory ??
        H3ImageAgentResult(message: reply, prompt: exchange.renderPrompt, imageURL: nil).historyContent)]
    }
  }

  static func read(_ folder: URL) throws -> Self {
    let manifest = try file("project.json", in: folder)
    let project = try JSONDecoder().decode(Self.self, from: Data(contentsOf: manifest))
    guard project.version == 1 else { throw ProjectIssue("This project requires a different version of Image Studio.") }
    guard Set(project.exchanges.map(\.id)).count == project.exchanges.count else {
      throw ProjectIssue("This project contains duplicate turns.")
    }
    for references in [project.draft.references] + project.exchanges.map(\.references) {
      guard references.count <= 4, Set(references.map(\.id)).count == references.count else {
        throw ProjectIssue("This project has an invalid reference list.")
      }
      for reference in references { _ = try file(reference.path, in: folder) }
    }
    for image in project.exchanges.compactMap(\.imagePath) { _ = try file(image, in: folder) }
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

  static func importReferences(_ urls: [URL], into folder: URL) throws -> [ProjectReference] {
    let referencesFolder = try file("References", in: folder)
    try FileManager.default.createDirectory(at: referencesFolder, withIntermediateDirectories: true)
    var imported: [ProjectReference] = []
    do {
      for source in urls {
        guard let image = CGImageSourceCreateWithURL(source as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
          CGImageSourceGetCount(image) > 0 else { throw ProjectIssue("Couldn’t read \(source.lastPathComponent) as an image.") }
        let id = UUID()
        let filename = id.uuidString + (source.pathExtension.isEmpty ? "" : "." + source.pathExtension)
        let reference = ProjectReference(id: id, name: source.lastPathComponent, path: "References/" + filename)
        try FileManager.default.copyItem(at: source.resolvingSymlinksInPath(), to: try file(reference.path, in: folder))
        imported.append(reference)
      }
      return imported
    } catch {
      for reference in imported { try? FileManager.default.removeItem(at: referencesFolder.appendingPathComponent((reference.path as NSString).lastPathComponent)) }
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
