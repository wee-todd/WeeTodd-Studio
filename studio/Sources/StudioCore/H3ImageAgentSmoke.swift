import Foundation

public enum H3ImageAgentSmoke {
  private struct Request: Decodable {
    var messages: [H3ImageAgentTurn]
    var referencePaths: [String]
    var modelRoot: String
    var outputDirectory: String
    var width: Int
    var height: Int
    var mode: H3ImageResolutionMode?
    var referenceCacheDirectory: String?
    var renderPrompt: String?
    var seed: UInt64
  }

  /// Exercise the complete bundle using the same public generation entry point as the window.
  public static func runIfRequested() {
    guard CommandLine.arguments.dropFirst().first == "--smoke" else { return }
    guard CommandLine.arguments.count == 3 else { exit(64) }
    let requestURL = URL(fileURLWithPath: CommandLine.arguments[2])
    Task.detached {
      do {
        let input = try JSONDecoder().decode(Request.self, from: Data(contentsOf: requestURL))
        let result = try await H3ImageAgent.run(messages: input.messages, references: input.referencePaths.map { URL(fileURLWithPath: $0) },
          width: input.width, height: input.height, seed: input.seed, modelRoot: URL(fileURLWithPath: input.modelRoot),
          outputDirectory: URL(fileURLWithPath: input.outputDirectory), mode: input.mode ?? .native,
          referenceCacheDirectory: input.referenceCacheDirectory.map { URL(fileURLWithPath: $0, isDirectory: true) },
          renderPrompt: input.renderPrompt, onPreview: { frame in
            if case let .sampling(step, total) = frame.stage {
              FileHandle.standardError.write(Data("Live preview \(step)/\(total) · \(frame.image.width) × \(frame.image.height)\n".utf8))
            }
          }) { progress in
            FileHandle.standardError.write(Data((progress + "\n").utf8))
          }
        var receipt = ["message": result.message]
        receipt["image"] = result.imageURL?.path
        receipt["prompt"] = result.prompt
        print(String(decoding: try JSONEncoder().encode(receipt), as: UTF8.self))
        exit(0)
      } catch {
        FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
        exit(1)
      }
    }
    dispatchMain()
  }
}
