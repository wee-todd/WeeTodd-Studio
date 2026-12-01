import Darwin
import Foundation
import H3MLX
import InferenceContracts
import MLX

do {
  let args = CommandLine.arguments
  guard args.count == 5, args[1] == "--request", args[3] == "--output" else {
    throw H3CheckpointError.invalid("Usage: WeeToddH3Encode --request input.json --output conditioned.safetensors")
  }
  let input = URL(fileURLWithPath: args[2]).resolvingSymlinksInPath()
  let info = try input.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
  guard info.isRegularFile == true, (1...1024*1024).contains(info.fileSize ?? 0) else {
    throw H3CheckpointError.invalid("The encoder request must be a local regular file under 1 MiB.")
  }
  GPU.metallib = try NativeMLXMetalLibrary.resolve(executable: URL(fileURLWithPath: args[0]))
  let lease = try NativeInferenceLease.acquire()
  defer { lease.release() }
  let receipt = try H3PlatoImageEncoder.encode(requestData: Data(contentsOf: input),
    output: URL(fileURLWithPath: args[4])) { message in FileHandle.standardError.write(Data((message + "\n").utf8)) }
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys]
  print(String(decoding: try encoder.encode(receipt), as: UTF8.self))
} catch {
  FileHandle.standardError.write(Data("\(error)\n".utf8))
  exit(EXIT_FAILURE)
}
