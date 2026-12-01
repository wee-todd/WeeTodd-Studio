import SwiftUI
import StudioCore

struct ImageCanvasControls: View {
  let canvas: ImageCanvas
  let select: (ImageCanvas) -> Void

  private func setTenths(_ tenths: Int) {
    guard tenths != canvas.tenths else { return }
    select(ImageCanvas(ratio: canvas.ratio, tenths: tenths, mode: canvas.mode))
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      Text("Aspect ratio").font(.subheadline.weight(.medium))
      LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 5), spacing: 4) {
        ForEach(ImageAspectRatio.allCases) { ratio in
          let selected = canvas.ratio == ratio
          Button {
            if !selected { select(ImageCanvas(ratio: ratio, tenths: canvas.tenths, mode: canvas.mode)) }
          } label: {
            VStack(spacing: 3) {
              RoundedRectangle(cornerRadius: 1.5).strokeBorder(lineWidth: 1.4)
                .aspectRatio(ratio.proportion, contentMode: .fit).frame(width: 27, height: 19)
              Text(ratio.rawValue).font(.caption2.monospacedDigit())
            }.frame(maxWidth: .infinity, minHeight: 41)
              .background(selected ? Color.accentColor.opacity(0.17) : Color.secondary.opacity(0.07),
                          in: RoundedRectangle(cornerRadius: 5))
          }.buttonStyle(.plain).accessibilityLabel("Aspect ratio \(ratio.rawValue)")
            .accessibilityAddTraits(selected ? .isSelected : [])
        }
      }
      HStack(spacing: 5) {
        TextField("Megapixels", value: Binding(get: { Double(canvas.tenths) / 10 }, set: { value in
          guard value.isFinite else { return }
          setTenths(Int((min(Double(canvas.ratio.maximumTenths), max(1, value * 10))).rounded()))
        }), format: .number.precision(.fractionLength(1)))
          .textFieldStyle(.roundedBorder).frame(width: 60).accessibilityLabel("Megapixels")
        Text("MP")
        Stepper("Adjust megapixels", value: Binding(get: { canvas.tenths }, set: setTenths),
                in: 1...canvas.ratio.maximumTenths).labelsHidden()
        Button("Max") { setTenths(canvas.ratio.maximumTenths) }
          .help("Use a 16,384-pixel long edge at this ratio")
        Spacer()
        Text(canvas.label).font(.callout.monospacedDigit()).accessibilityLabel("Output width and height: \(canvas.label)")
      }
      Picker("Generation", selection: Binding(get: { canvas.mode }, set: { mode in
        var next = canvas; next.mode = mode; select(next)
      })) {
        Text("Native H3").tag(H3ImageResolutionMode.native)
        Text("RelayVSR upscale").tag(H3ImageResolutionMode.relayVSR)
      }.pickerStyle(.segmented)
      if canvas.mode == .relayVSR, let native = try? canvas.mode.nativeDimensions(width: canvas.width, height: canvas.height) {
        Text("H3 \(String(native.width)) × \(String(native.height)) → RelayVSR \(canvas.label)")
          .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
      }
      if max(canvas.width, canvas.height) == ImageCanvas.maximumEdge {
        Text("The 16,384-pixel master is saved as PNG.").font(.caption).foregroundStyle(.secondary)
      }
    }
  }
}
