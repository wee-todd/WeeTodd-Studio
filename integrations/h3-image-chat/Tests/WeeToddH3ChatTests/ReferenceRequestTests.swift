import Foundation
import Testing
@testable import H3ChatDirector

@Test func orderedPixelRequestRequiresMatchingLocalPaths() throws {
    let user = ["role": "user", "content": "Describe the two photos."]
    func read(_ paths: [String]?, count: Int) throws -> ChatRequest {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        var body: [String: Any] = ["donorDirectory": "/models/qwen", "messages": [user], "referenceCount": count]
        body["referencePaths"] = paths
        try JSONSerialization.data(withJSONObject: body).write(to: file)
        return try ChatRequest.read(from: file)
    }
    #expect(try read(["/tmp/b.png", "/tmp/a.png"], count: 2).referenceURLs.map(\.lastPathComponent) == ["b.png", "a.png"])
    #expect(try read(nil, count: 2).referenceURLs.isEmpty)
    #expect(throws: (any Error).self) { try read(["/tmp/a.png"], count: 2) }
    #expect(throws: (any Error).self) { try read(["a.png"], count: 1) }
    #expect(throws: (any Error).self) { try read(["/tmp/a.png", "/tmp/./a.png"], count: 2) }
}
