import InferenceContracts
import StudioCore
import SwiftUI

struct H3BridgeFinishButton: View {
  @EnvironmentObject private var store: StudioStore
  let clip: Clip
  let source: RenderVersion
  @State private var showing = false

  var body: some View {
    Button("Finish with LTX 2.5…") { showing = true }
      .font(.caption).disabled(store.operationBusy)
      .sheet(isPresented: $showing) {
        H3BridgeFinishView(clip: clip, source: source, close: { showing = false })
      }
  }
}

private struct H3BridgeFinishView: View {
  @EnvironmentObject private var store: StudioStore
  let clip: Clip
  let source: RenderVersion
  let close: () -> Void
  @State private var mode = H3BridgeFinishMode.draft
  @State private var scale = H3BridgeScale.source
  @State private var useFirstFrame = true
  @State private var image = ""
  @State private var upscaleReference = false
  @State private var strength = 1.0
  @State private var useCQ = false
  @State private var cqStrength = 0.5
  @State private var relayScale: NativeRelayVSRScale?
  @State private var refineDetails = false
  @State private var discovered = H3BridgeModels()
  @State private var overrides = H3BridgeModels()
  @State private var ready = false

  private var baseEnhancements: H3BridgeFinishEnhancements {
    .init(cqStrength: mode != .draft && useCQ ? cqStrength : nil, refineDetails: refineDetails)
  }
  private var relayCanvas: (width: Int, height: Int)? {
    guard let artifact = source.jointLatentArtifact, let canvas = scale.canvas(artifact),
      baseEnhancements.offersRelayDelivery(for: mode, canvas: canvas) else { return nil }
    return canvas
  }
  private var enhancements: H3BridgeFinishEnhancements {
    var result = baseEnhancements
    if relayCanvas != nil, let relayScale {
      result.cqStrength = 0.5
      result.relayDelivery = relayScale
    }
    return result
  }
  private var fields: [H3BridgeComponent] {
    H3BridgeComponent.required(for: mode, upscale: scale != .source, enhancements: enhancements)
  }
  private func path(_ field: H3BridgeComponent) -> String {
    overrides[field].isEmpty ? discovered[field] : overrides[field]
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text("Finish H3 take with LTX 2.5").font(.title2)
      if let artifact = source.jointLatentArtifact {
        Text("\(clip.name) · \(artifact.generatedFrames) frames · 24 FPS · original H3 audio").foregroundStyle(.secondary)
        Picker("Finish", selection: $mode) {
          ForEach(H3BridgeFinishMode.allCases, id: \.self) { Text($0.label).tag($0) }
        }
        Text(mode == .draft ? "Decode the converted latent with the LTX Conv VAE."
          : mode == .msr ? "Run three joint refinement steps with one visual subject reference."
          : "Run three joint refinement steps with the saved H3 prompt, seed and audio.")
          .font(.callout).foregroundStyle(.secondary)
        Picker("Canvas", selection: $scale) {
          ForEach(H3BridgeScale.allCases, id: \.self) { value in
            if let canvas = value.canvas(artifact) {
              Text("\(canvas.width) × \(canvas.height) · " + (value == .source ? "source size" : "\(value.rawValue.formatted())× learned upscale")).tag(value)
            }
          }
        }
      }
      if mode == .msr {
        Picker("Subject reference", selection: $useFirstFrame) {
          Text("First frame of this H3 take").tag(true)
          Text("Choose an image").tag(false)
        }
        if !useFirstFrame { PathPicker(label: "Reference image", value: $image) }
        Toggle("Upscale reference with RelayVSR 2×", isOn: $upscaleReference)
        if upscaleReference { RelayVSRModelFolderControl() }
        HStack {
          Text("MSR adapter strength")
          Slider(value: $strength, in: 0.05...3, step: 0.05)
          Text(strength, format: .number.precision(.fractionLength(2)))
        }
      }
      if mode != .draft {
        Toggle("Apply CQ Enhancer V2 during refinement", isOn: $useCQ)
        if useCQ {
          HStack {
            Text("CQ strength")
            Slider(value: $cqStrength, in: 0.05...3, step: 0.05)
              .disabled(enhancements.relayDelivery != nil)
            Text(cqStrength, format: .number.precision(.fractionLength(2)))
          }
        }
      }
      Toggle("Run Lightricks Refine Details as a final pass", isOn: $refineDetails)
      if refineDetails {
        Text("Use the distilled LTX model at the selected canvas and keep the H3 dialogue.")
          .font(.callout).foregroundStyle(.secondary)
      }
      if let canvas = relayCanvas {
        Picker("Upscale finished video", selection: $relayScale) {
          Text("Off").tag(nil as NativeRelayVSRScale?)
          ForEach(NativeRelayVSRScale.allCases, id: \.self) { factor in
            Text("RelayVSR \(factor.label) · \(canvas.width * factor.rawValue) × \(canvas.height * factor.rawValue)")
              .tag(Optional(factor))
          }
        }
        if let relayScale { RelayVSRModelFolderControl(scale: relayScale) }
      }
      DisclosureGroup("Model files") {
        ScrollView {
          ForEach(fields, id: \.self) { field in
            PathPicker(label: field.label, value: Binding(get: { path(field) }, set: { overrides[field] = $0 }),
              directory: field.directory)
          }
        }.frame(maxHeight: 210)
      }
      if ready, let missing = fields.first(where: { path($0).isEmpty }) {
        Text("Link \(missing.label) under Model files.").foregroundStyle(.orange).font(.caption)
      }
      HStack {
        Spacer()
        Button("Cancel", action: close)
        Button("Create version") {
          var models = discovered
          for field in fields { models[field] = path(field) }
          store.runH3BridgeFinish(clip: clip, plan: .init(mode: mode, scale: scale, source: source, models: models,
            referenceImage: useFirstFrame ? nil : image, strength: strength, upscaleReference: mode == .msr && upscaleReference,
            enhancements: enhancements), overrides: overrides)
          close()
        }.buttonStyle(.borderedProminent)
          .disabled(!ready || store.operationBusy || fields.contains(where: { path($0).isEmpty }) || (mode == .msr && !useFirstFrame && image.isEmpty))
      }
    }.padding(22).frame(width: 540)
      .onChange(of: relayCanvas != nil) { _, available in if !available { relayScale = nil } }
      .onChange(of: relayScale) { _, selection in if selection != nil { cqStrength = 0.5 } }
      .task {
        let profiles = URL(fileURLWithPath: store.runtime.profilesDirectory), learned = store.h3TwoStageModels.learnedUpscalerPath
        let library = store.nativeUpscalerModelLibrary, saved = store.dataDirectory.appendingPathComponent("h3-bridge-models.json")
        let result = await Task.detached {
          let found = H3BridgeModels.discover(take: source, profiles: profiles, library: library, learnedUpscaler: learned)
          let linked = (try? JSONDecoder().decode(H3BridgeModels.self, from: Data(contentsOf: saved))) ?? .init()
          return (found, linked)
        }.value
        discovered = result.0; overrides = result.1; ready = true
      }
  }
}
