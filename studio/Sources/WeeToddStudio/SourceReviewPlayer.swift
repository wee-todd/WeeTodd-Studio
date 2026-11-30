import AVFoundation
import SwiftUI

struct SourceReviewPlayer: View {
  let url: URL
  @Binding var position: CMTime
  @Binding var loop: CMTimeRange?
  @Binding var loopEnabled: Bool
  let marker: CMTimeRange?
  let markerLabel: String?
  @StateObject private var transport = SourceReviewTransport()

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      ZStack {
        Color.black
        NativePlayer(player: transport.player).allowsHitTesting(false)
        if let error = transport.error {
          Text(error).foregroundStyle(.white).padding()
        } else if !transport.isReady {
          ProgressView().controlSize(.small)
        }
      }.frame(minHeight: 128, maxHeight: .infinity)

      HStack {
        Button { transport.step(-1) } label: {
          Label("Previous frame", systemImage: "backward.frame.fill")
        }.help("Previous source frame")
        Button {
          if transport.isPlaying { transport.pause() } else { transport.play() }
        } label: {
          Label(transport.isPlaying ? "Pause source" : "Play source",
            systemImage: transport.isPlaying ? "pause.fill" : "play.fill")
        }
        Button { transport.step(1) } label: {
          Label("Next frame", systemImage: "forward.frame.fill")
        }.help("Next source frame")
        Slider(value: Binding(get: { max(0, transport.position.seconds) }, set: { seconds in
          guard let clock = transport.clock else { return }
          transport.pause()
          transport.seek(to: CMTime(seconds: seconds, preferredTimescale: clock.scale))
        }), in: 0...max(0.001, transport.clock?.duration.seconds ?? 0))
        .accessibilityLabel("Source position")
      }.labelStyle(.iconOnly).disabled(!transport.isReady)

      if let clock = transport.clock {
        HStack {
          if let index = clock.frameIndex(at: transport.position) {
            Text("Frame \(index)").help("Zero-based source frame")
          }
          Text("\(seconds(transport.position)) / \(seconds(clock.duration)) s")
          Text("\(transport.position.value)/\(transport.position.timescale)")
            .foregroundStyle(.secondary).help("Source presentation timestamp in seconds")
        }.font(.caption.monospacedDigit())

        ViewThatFits(in: .horizontal) {
          HStack { rangeControls(clock); markerControl(clock) }
          VStack(alignment: .leading) { HStack { rangeControls(clock) }; markerControl(clock) }
        }.controlSize(.small).disabled(!transport.isReady)
        if let range = clock.boundedLoop(loop) {
          Text("Loop \(seconds(range.start))–\(seconds(range.end)) s")
            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
      }
    }
    .task(id: url) {
      let saved = _position
      await transport.open(url: url, position: saved.wrappedValue, loop: loopEnabled ? loop : nil) {
        saved.wrappedValue = $0
      }
    }
    .onChange(of: loop) { _, _ in transport.setLoop(loopEnabled ? loop : nil) }
    .onChange(of: loopEnabled) { _, enabled in transport.setLoop(enabled ? loop : nil) }
    .onChange(of: position) { _, value in
      guard transport.url == url, value == position, value != transport.position else { return }
      transport.pause()
      transport.seek(to: value)
    }
    .onDisappear { transport.close() }
  }

  @ViewBuilder private func rangeControls(_ clock: SourceReviewClock) -> some View {
    Button("Set In") {
      let start = transport.position
      let end = loop.map { $0.end > start ? $0.end : clock.duration } ?? clock.duration
      loop = clock.boundedLoop(CMTimeRange(start: start, end: end))
    }.help("Start the loop at the current frame")
    Button("Set Out") {
      let nextFrame = clock.frame(at: transport.position, step: 1)
      let end = nextFrame.map { $0 > transport.position ? $0 : clock.duration } ?? transport.position
      let start = loop.map { $0.start < end ? $0.start : .zero } ?? .zero
      loop = clock.boundedLoop(CMTimeRange(start: start, end: end))
    }.help("End the loop after the current frame")
    Toggle("Loop", isOn: $loopEnabled).disabled(clock.boundedLoop(loop) == nil)
  }

  @ViewBuilder private func markerControl(_ clock: SourceReviewClock) -> some View {
    if let range = clock.boundedLoop(marker), let label = markerLabel {
      Button("Loop “\(label)”") {
        loop = range
        loopEnabled = true
        transport.setLoop(range)
        transport.play(from: range.start)
      }
    }
  }

  private func seconds(_ time: CMTime) -> String {
    time.seconds.formatted(.number.precision(.fractionLength(3)))
  }
}
