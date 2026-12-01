import Foundation
import InferenceContracts
import TensorIO

public enum H3ImageResolutionMode: String, Codable, CaseIterable, Sendable {
  case native, relayVSR

  public func nativeDimensions(width: Int, height: Int) throws -> (width: Int, height: Int) {
    guard (32...16_384).contains(width), (32...16_384).contains(height),
      width.isMultiple(of: 32), height.isMultiple(of: 32) else {
      throw StudioError.invalid("Use dimensions from 32 to 16,384 pixels in multiples of 32.")
    }
    guard let scale = relayScale(width: width, height: height) else { return (width, height) }
    let factor = scale.rawValue * 32
    return ((width + factor - 1) / factor * 32, (height + factor - 1) / factor * 32)
  }

  func relayScale(width: Int, height: Int) -> NativeRelayVSRScale? {
    guard self == .relayVSR else { return nil }
    return max(width, height) <= 8192 ? .x2 : .x4
  }
}

extension H3ImageAgentModelPaths {
  var relayLibrary: URL { root.appendingPathComponent("WeeTodd/RelayVSR", isDirectory: true) }

  public func missingFiles(mode: H3ImageResolutionMode, width: Int, height: Int) -> [String] {
    guard let scale = mode.relayScale(width: width, height: height) else { return missingFiles }
    let dir = relayLibrary.appendingPathComponent("x\(scale.rawValue)")
    return missingFiles + scale.checkpointNames.filter {
      !FileManager.default.isReadableFile(atPath: dir.appendingPathComponent($0).path)
    }
  }
}

/// Captures both immutable inputs to the learned finish before paying for H3.
struct H3ImageRelayFinish {
  let scale: NativeRelayVSRScale
  let folder: URL
  private let files: [(url: URL, header: SafeTensorFile, digest: String)]

  init(scale: NativeRelayVSRScale, root: URL, checkCancellation: () throws -> Void) throws {
    self.scale = scale
    let directory = try scale.resolveDirectory(root)
    folder = directory
    let snapshots = try scale.checkpointNames.map { name in
      try checkCancellation()
      let file = directory.appendingPathComponent(name)
      let header = try SafeTensorFile(url: file)
      let digest = try NativeHeadlessJob.fileHash(file, checkCancellation: checkCancellation)
      try header.checkUnchanged(at: file)
      return (url: file, header: header, digest: digest)
    }
    try scale.validateMetadata(wan: snapshots[0].header.metadata, flash: snapshots[1].header.metadata)
    files = snapshots
  }

  func checkUnchanged() throws {
    for file in files { try file.header.checkUnchanged(at: file.url) }
  }

  func render(native: URL, output: URL, width: Int, height: Int, seed: UInt64,
    execute: ([String]) throws -> [String: Any]) throws -> [String: Any] {
    try checkUnchanged()
    let args = ["--studio", "image", native.path, output.path, "--models", folder.path,
      "--scale", String(scale.rawValue), "--seed", String(seed), "--width", String(width), "--height", String(height)]
    let report = try execute(args)
    try checkUnchanged()
    let base = try H3ImageResolutionMode.relayVSR.nativeDimensions(width: width, height: height)
    guard report["status"] as? String == "ok", let result = report["result"] as? [String: Any],
      result["inference"] as? Bool == true, result["preflight"] as? Bool == false,
      result["image"] as? String == output.path, let plan = result["admission"] as? [String: Any],
      plan["scale"] as? Int == scale.rawValue, plan["sourceWidth"] as? Int == base.width,
      plan["sourceHeight"] as? Int == base.height, plan["outputWidth"] as? Int == width,
      plan["outputHeight"] as? Int == height, let metadata = result["metadata"] as? [String: Any],
      metadata["model"] as? String == "relayvsr-x\(scale.rawValue)", metadata["seed"] as? UInt64 == seed,
      metadata["steps"] as? Int == 4, metadata["detail"] as? Int == 1 else {
      throw StudioError.invalid("The learned RelayVSR finish does not match the requested image.")
    }
    return ["runtime": "swift-mlx", "admission": plan, "settings": metadata,
      "checkpoints": files.map { ["path": $0.url.path, "sha256": $0.digest] },
      "outputSHA256": try NativeHeadlessJob.fileHash(output)]
  }
}
