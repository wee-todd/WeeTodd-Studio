import Darwin
import Foundation
import H3MLX
import InferenceContracts
import MLX

do {
  let args = Array(CommandLine.arguments.dropFirst())
  let prepare = args.count == 4 && args[0] == "--prepare-reference" && args[2] == "--reference-cache"
  let encode = (args.count == 4 || (args.count == 6 && args[4] == "--reference-cache"))
    && args[0] == "--request" && args[2] == "--output"
  guard prepare || encode else {
    throw H3CheckpointError.invalid("Use --request input.json --output conditioned.safetensors [--reference-cache directory], or --prepare-reference input.json --reference-cache directory.")
  }
  let input = URL(fileURLWithPath: args[1]).resolvingSymlinksInPath()
  let info = try input.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
  guard info.isRegularFile == true, (1...1024*1024).contains(info.fileSize ?? 0) else {
    throw H3CheckpointError.invalid("The encoder request must be a local regular file under 1 MiB.")
  }
  GPU.metallib = try NativeMLXMetalLibrary.resolve(executable: URL(fileURLWithPath: CommandLine.arguments[0]))
  let lease = try NativeInferenceLease.acquire()
  defer { lease.release() }
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.sortedKeys]
  let data = try Data(contentsOf: input)
  let receipt: Data
  if prepare {
    receipt = try encoder.encode(H3PlatoImageEncoder.prepareReference(requestData: data,
      cacheDirectory: URL(fileURLWithPath: args[3], isDirectory: true)))
  } else {
    let directory = args.count == 6 ? URL(fileURLWithPath: args[5], isDirectory: true) : nil
    receipt = try encoder.encode(H3PlatoImageEncoder.encode(requestData: data, output: URL(fileURLWithPath: args[3]),
      cacheDirectory: directory) { message in FileHandle.standardError.write(Data((message + "\n").utf8)) })
  }
  print(String(decoding: receipt, as: UTF8.self))
} catch {
  FileHandle.standardError.write(Data("\(error)\n".utf8))
  exit(EXIT_FAILURE)
}
