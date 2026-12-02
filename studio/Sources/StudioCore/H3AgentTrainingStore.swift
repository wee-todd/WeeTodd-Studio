import Foundation
import H3ChatProtocol

public struct H3AgentTrainingStore {
  public let directory: URL
  public init(directory: URL) { self.directory = directory }

  private struct Target: Codable {
    let action: H3DirectorAction
    let message: String
    let prompt: String?
  }
  private struct Sample: Codable {
    let id: UUID
    let created: Date
    let system: String
    let history: [H3DirectorTurn]
    let prediction: Target
    var reviewed: Target?
  }

  private func file(_ id: UUID) -> URL {
    directory.appendingPathComponent(id.uuidString).appendingPathExtension("json")
  }
  private func read(_ id: UUID) throws -> Sample {
    let sample = try JSONDecoder().decode(Sample.self, from: Data(contentsOf: file(id)))
    guard sample.id == id else { throw StudioError.invalid("Training example ID mismatch.") }
    return sample
  }
  private func save(_ sample: Sample) throws {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
      attributes: [.posixPermissions: 0o700])
    try JSONEncoder().encode(sample).write(to: file(sample.id), options: .atomic)
    try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file(sample.id).path)
  }

  public func record(messages: [H3ImageAgentTurn], referenceCount: Int, result: H3ImageAgentResult, referencePixelsAvailable: Bool = false) throws -> UUID {
    guard (0...4).contains(referenceCount), messages.last?.role == "user" else {
      throw StudioError.invalid("A training example needs the original user turn.")
    }
    let turns = try messages.map { turn -> H3DirectorTurn in
      guard let role = H3DirectorTurn.Role(rawValue: turn.role) else { throw StudioError.invalid("Invalid training role.") }
      return .init(role: role, content: turn.content)
    }
    let id = UUID()
    try save(.init(id: id, created: Date(), system: H3DirectorPrompt.system(referenceCount: referenceCount, userRequest: turns.last?.content ?? "", referencePixelsAvailable: referencePixelsAvailable),
      history: H3DirectorPrompt.history(turns), prediction: .init(action: result.prompt == nil ? .reply : .render,
        message: result.message, prompt: result.prompt), reviewed: nil))
    return id
  }

  public func review(id: UUID, action: String, message: String, prompt: String?) throws {
    guard let choice = H3DirectorAction(rawValue: action), !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw StudioError.invalid("Choose a valid action and supply the desired response.")
    }
    _ = try H3DirectorPrompt.target(action: choice, message: message, prompt: prompt)
    var sample = try read(id)
    sample.reviewed = .init(action: choice, message: message, prompt: choice == .render ? prompt : nil)
    try save(sample)
  }

  public func reviewedTarget(id: UUID) throws -> (action: String, message: String, prompt: String?)? {
    guard let target = try read(id).reviewed else { return nil }
    return (target.action.rawValue, target.message, target.prompt)
  }

  private func identifiers() throws -> [UUID] {
    let fm = FileManager.default
    guard fm.fileExists(atPath: directory.path) else { return [] }
    return try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension == "json" }.compactMap { UUID(uuidString: $0.deletingPathExtension().lastPathComponent) }
  }

  public func exportReviewed(to destination: URL) throws -> Int {
    var output = Data()
    var count = 0
    for sample in try identifiers().map(read).sorted(by: { $0.created < $1.created }) {
      guard let target = sample.reviewed else { continue }
      let response = try H3DirectorPrompt.target(action: target.action, message: target.message, prompt: target.prompt)
      let row = [["role": "system", "content": sample.system]] + sample.history.map {
        ["role": $0.role.rawValue, "content": $0.content]
      } + [["role": "assistant", "content": response]]
      let bytes = try JSONSerialization.data(withJSONObject: ["messages": row], options: [.sortedKeys, .withoutEscapingSlashes])
      output.append(bytes); output.append(10)
      count += 1
    }
    guard destination.deletingLastPathComponent().standardizedFileURL != directory.standardizedFileURL else {
      throw StudioError.invalid("Choose an export location outside the example collection.")
    }
    try output.write(to: destination, options: .atomic)
    try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: destination.path)
    return count
  }
  public func removeAll() throws {
    for id in try identifiers() { try FileManager.default.removeItem(at: file(id)) }
  }
}
