import Foundation
import StudioCore

@MainActor extension StudioStore {
  func runH3BridgeFinish(clip: Clip, plan: H3BridgeFinishPlan, overrides: H3BridgeModels) {
    guard !operationBusy, clip.engine == .h3, plan.source.sceneMembers == nil,
      let artifact = plan.source.jointLatentArtifact, let canvas = plan.scale.canvas(artifact),
      project.clips.first(where: { $0.id == clip.id }) == clip,
      clip.versions.contains(plan.source) else { return }
    let session = documentSessionID, projectID = project.id
    let folder = dataDirectory.appendingPathComponent("Jobs/" + UUID().uuidString)
    let bin = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS")
    let worker = runtime.h3WorkerPath.map(URL.init(fileURLWithPath:)) ?? bin.appendingPathComponent("WeeToddH3MLXWorker")
    let relayWorker = runtime.relayVSRWorkerPath.map(URL.init(fileURLWithPath:))
    let relayModels = runtime.relayVSRModelDirectory.map(URL.init(fileURLWithPath:))
    let finisher = bin.appendingPathComponent("WeeToddH3LTXFinish")
    let ffmpeg = runtime.ffmpegPath.isEmpty ? ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"].first(where: FileManager.default.isExecutableFile(atPath:)) ?? "" : runtime.ffmpegPath
    guard !ffmpeg.isEmpty else { error = "Connect FFmpeg in Studio Settings."; return }
    do {
      try JSONEncoder().encode(overrides).write(to: dataDirectory.appendingPathComponent("h3-bridge-models.json"), options: .atomic)
    } catch { self.error = error.localizedDescription; return }
    let cancellation = NativeHeadlessCancellation()
    videoProcessingCancellation = cancellation; h3BridgeSourceID = plan.source.id
    videoUpscaleBusy = true; videoUpscaleStatus = "Checking the saved H3 take…"
    videoUpscaleTask = Task {
      defer {
        videoUpscaleBusy = false; h3BridgeSourceID = nil; videoProcessingCancellation = nil; videoUpscaleTask = nil
      }
      do {
        let expected = Double(artifact.generatedFrames) / 24
        let sourceInfo = try await Self.inspectNativeMovie(plan.source.path)
        guard sourceInfo["width"] as? Int == artifact.width, sourceInfo["height"] as? Int == artifact.height,
          let sourceFPS = sourceInfo["fps"] as? Double, abs(sourceFPS - 24) < 0.001,
          let sourceDuration = sourceInfo["videoDuration"] as? Double, abs(sourceDuration - expected) < 0.5 / 24 else {
          throw StudioError.invalid("The source movie must match the saved H3 latent canvas, frame count and 24 FPS cadence.")
        }
        let movie = try await Task.detached {
          try plan.run(directory: folder, worker: worker, finisher: finisher, ffmpeg: URL(fileURLWithPath: ffmpeg),
            relayWorker: relayWorker, relayModels: relayModels, cancellation: cancellation) { message in
              Task { @MainActor in if self.h3BridgeSourceID == plan.source.id { self.videoUpscaleStatus = message } }
            }
        }.value
        let info = try await Self.inspectNativeMovie(movie.path, requiresAudio: true)
        guard info["width"] as? Int == canvas.width, info["height"] as? Int == canvas.height,
          let fps = info["fps"] as? Double, abs(fps - 24) < 0.001,
          let duration = info["videoDuration"] as? Double, abs(duration - expected) < 0.5 / 24 else {
          throw StudioError.invalid("The finished movie dimensions, cadence or duration differ from the saved H3 timeline. Inspect \(movie.path).")
        }
        try Task.checkCancellation()
        let receipt = movie.deletingLastPathComponent().appendingPathComponent("receipt.json")
        guard session == documentSessionID, projectID == project.id, project.clips.first(where: { $0.id == clip.id }) == clip else {
          notice = "The destination changed. The finished version is saved at " + movie.path; return
        }
        change { project in
          guard let i = project.clips.firstIndex(where: { $0.id == clip.id }) else { return }
          var version = RenderVersion(path: movie.path, seed: plan.source.seed, prompt: plan.source.prompt,
            recipePath: receipt.path, usableSourceIn: plan.source.usableSourceIn, usableDuration: plan.source.usableDuration ?? duration)
          version.bridgeFinishMode = plan.mode
          version.bridgeSourceVersionID = plan.source.id
          project.clips[i].versions.append(version)
          var asset = MediaAsset(name: clip.name + " · " + plan.mode.label, kind: .video, path: movie.path, scope: .clip, owner: clip.id)
          asset.width = canvas.width; asset.height = canvas.height; asset.fps = fps; asset.duration = duration
          asset.upscaleReceipt = receipt.path
          project.assets.append(asset)
        }
        notice = plan.mode.label + " added to Versions. Select it to use it in the cut."
      } catch is CancellationError { notice = "H3 → LTX finish cancelled." }
      catch { self.error = error.localizedDescription }
    }
  }
}
