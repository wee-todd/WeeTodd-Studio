import Foundation
import InferenceContracts
import XCTest

final class BridgeInferenceLeaseTests: XCTestCase {
  func testWeightedCommandsQueueAndFinisherPreflightBypassesTheLease() throws {
    let fm = FileManager.default
    let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: root) }
    let bin = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
    let lock = root.appendingPathComponent("Runtime/native-inference.lock")
    // Invalid model fixtures stop each process immediately after admission. No weights execute.
    let spec = root.appendingPathComponent("encode.json")
    try Data(#"{"mode":"encode-rgb","output":"out","videoVAE":"vae","geometry":"geometry.json","rgb":"rgb"}"#.utf8).write(to: spec)
    try Data(#"{"width":64,"height":64,"frames":5,"fps":24}"#.utf8).write(to: root.appendingPathComponent("geometry.json"))
    try Data().write(to: root.appendingPathComponent("vae"))
    let commands: [(String, [String], Bool)] = [
      ("WeeToddH3MLXWorker", ["prepare-ltx-source", "--input", "missing.json", "--upscaler", "missing",
        "--video-vae", "missing", "--width", "64", "--height", "64", "--output", root.appendingPathComponent("prepare").path], true),
      ("WeeToddH3MLXWorker", ["convert-ltx-latent", "--input", "missing.json", "--model", "missing",
        "--frames", "5", "--width", "64", "--height", "64", "--output", root.appendingPathComponent("convert.safetensors").path], true),
      ("WeeToddH3LTXFinish", [spec.path], true),
      ("WeeToddH3LTXFinish", ["--preflight", spec.path], false),
    ]
    for (index, command) in commands.enumerated() {
      let (executable, arguments, shouldQueue) = command
      let lease = try XCTUnwrap(NativeInferenceLease.tryAcquire(at: lock))
      defer { lease.release() }
      let log = root.appendingPathComponent("command-\(index).log")
      XCTAssertTrue(fm.createFile(atPath: log.path, contents: nil))
      let stream = try FileHandle(forWritingTo: log)
      defer { try? stream.close() }
      let process = Process()
      process.currentDirectoryURL = root
      process.executableURL = bin.appendingPathComponent(executable)
      process.environment = ProcessInfo.processInfo.environment.merging(["WEETODD_STUDIO_DATA": root.path]) { _, new in new }
      process.arguments = arguments
      process.standardOutput = stream
      process.standardError = stream
      try process.run()
      defer {
        if process.isRunning { process.terminate() }
        process.waitUntilExit()
      }
      let deadline = Date().addingTimeInterval(5)
      func reportedWait() throws -> Bool {
        try String(contentsOf: log, encoding: .utf8).contains("Waiting for another local inference job")
      }
      while process.isRunning && Date() < deadline {
        if try reportedWait() { break }
        Thread.sleep(forTimeInterval: 0.02)
      }
      XCTAssertEqual(try reportedWait(), shouldQueue, "\(executable) \(arguments[0])")
      XCTAssertEqual(process.isRunning, shouldQueue)
      lease.release()
      let exitDeadline = Date().addingTimeInterval(5)
      while process.isRunning && Date() < exitDeadline { Thread.sleep(forTimeInterval: 0.02) }
      XCTAssertFalse(process.isRunning, "The command must resume when the other worker releases its lease.")
      if !process.isRunning { XCTAssertNotEqual(process.terminationStatus, 0, "Invalid fixtures must fail before inference.") }
      XCTAssertNotNil(try NativeInferenceLease.tryAcquire(at: lock))
    }
  }
}
