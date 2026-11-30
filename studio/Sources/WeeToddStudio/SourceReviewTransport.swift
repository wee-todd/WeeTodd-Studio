import AVFoundation
import Combine

@MainActor final class SourceReviewTransport: ObservableObject {
  let player = AVPlayer()
  @Published private(set) var position = CMTime.zero
  @Published private(set) var clock: SourceReviewClock?
  @Published private(set) var isReady = false
  @Published private(set) var isPlaying = false
  @Published private(set) var error: String?
  private(set) var url: URL?
  private var writePosition: ((CMTime) -> Void)?
  private var loop: CMTimeRange?
  private var seekID: UUID?
  private var session = UUID()
  private var status: NSKeyValueObservation?
  private var periodic: Any?
  private var notifications: [NSObjectProtocol] = []
  private var steppingItem = false

  func open(url: URL, position: CMTime, loop: CMTimeRange?, write: @escaping (CMTime) -> Void) async {
    close()
    let active = session
    self.url = url
    self.position = position.isNumeric ? position : .zero
    self.loop = loop
    self.writePosition = write
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
    do {
      let clock = try await SourceReviewClock(asset: asset)
      guard session == active, !Task.isCancelled else { return }
      self.clock = clock
      let item = AVPlayerItem(asset: asset)
      player.actionAtItemEnd = .pause
      player.replaceCurrentItem(with: item)
      status = item.observe(\.status, options: [.initial, .new]) { [weak self, weak item] _, _ in
        Task { @MainActor in
          guard let self, let item, self.session == active else { return }
          switch item.status {
          case .readyToPlay where !self.isReady:
            self.isReady = true
            self.seek(to: self.position)
          case .failed:
            self.pause()
            self.isReady = false
            self.error = item.error?.localizedDescription ?? "The source could not be played."
          default: break
          }
        }
      }
      // All three observers are delivered on the main queue. Capture navigation synchronously
      // so the project saves the displayed frame before its selection or document changes.
      let center = NotificationCenter.default
      notifications.append(center.addObserver(forName: Notification.Name("WeeToddReviewWillNavigate"),
        object: nil, queue: .main) { [weak self] _ in
          MainActor.assumeIsolated { self?.pause() }
        })
      notifications.append(center.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: item,
        queue: .main) { [weak self] _ in
          MainActor.assumeIsolated {
            guard let self, self.session == active, self.isPlaying, self.seekID == nil else { return }
            if let loop = self.activeLoop {
              self.seek(to: loop.start, snapToFrame: false)
            } else {
              self.pause()
            }
          }
        })
      notifications.append(center.addObserver(forName: .AVPlayerItemTimeJumped, object: item,
        queue: .main) { [weak self] _ in
          MainActor.assumeIsolated {
            guard let self, self.session == active, self.steppingItem else { return }
            self.steppingItem = false
            self.capture()
          }
        })
      periodic = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 24),
        queue: .main) { [weak self] _ in
          MainActor.assumeIsolated {
            guard let self, self.session == active, self.isPlaying, self.seekID == nil else { return }
            self.capture()
          }
        }
    } catch {
      if session == active, !Task.isCancelled { self.error = error.localizedDescription }
    }
  }

  private var activeLoop: CMTimeRange? { clock?.boundedLoop(loop) }

  func setLoop(_ range: CMTimeRange?) {
    loop = range
    guard isPlaying else { return }
    player.currentItem?.forwardPlaybackEndTime = activeLoop?.end ?? .invalid
    if let loop = activeLoop, !loop.containsTime(player.currentTime()) {
      seek(to: loop.start, snapToFrame: false)
    }
  }

  func play(from start: CMTime? = nil) {
    guard let clock, isReady else { return }
    isPlaying = true
    player.currentItem?.forwardPlaybackEndTime = activeLoop?.end ?? .invalid
    if let start { seek(to: start, snapToFrame: false) }
    else if let loop = activeLoop, !loop.containsTime(player.currentTime()) {
      seek(to: loop.start, snapToFrame: false)
    } else if player.currentTime() >= clock.duration { seek(to: .zero) }
    else if seekID == nil { player.play() }
  }

  func pause() {
    let wasPlaying = isPlaying
    player.pause()
    isPlaying = false
    if (wasPlaying || steppingItem), seekID == nil { capture() }
    player.currentItem?.forwardPlaybackEndTime = .invalid
  }

  private func capture() {
    if let clock, player.currentTime().isNumeric { publish(clock.position(at: player.currentTime())) }
  }

  private func publish(_ time: CMTime) {
    guard time.isNumeric, time.value != position.value || time.timescale != position.timescale else { return }
    position = time
    writePosition?(time)
  }

  func seek(to time: CMTime, snapToFrame: Bool = true) {
    guard let clock, isReady, let item = player.currentItem, time.isNumeric else { return }
    let frame = clock.position(at: time)
    let target = snapToFrame ? frame : min(clock.duration, max(.zero, time))
    let request = UUID()
    seekID = request
    steppingItem = false
    publish(frame)
    item.cancelPendingSeeks()
    player.seek(to: target, toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] finished in
      Task { @MainActor in
        guard let self, self.seekID == request else { return }
        self.seekID = nil
        if finished, self.isPlaying { self.player.play() }
      }
    }
  }

  func step(_ direction: Int) {
    pause()
    if let time = clock?.frame(at: position, step: Int64(direction)) { seek(to: time) }
    else if let item = player.currentItem, direction > 0 ? item.canStepForward : item.canStepBackward {
      steppingItem = true
      item.step(byCount: direction)
    }
  }

  func close() {
    pause()
    session = UUID()
    seekID = nil
    steppingItem = false
    status?.invalidate()
    status = nil
    if let periodic { player.removeTimeObserver(periodic) }
    periodic = nil
    notifications.forEach(NotificationCenter.default.removeObserver)
    notifications.removeAll()
    player.currentItem?.cancelPendingSeeks()
    player.replaceCurrentItem(with: nil)
    writePosition = nil
    url = nil
    clock = nil
    isReady = false
    error = nil
  }

  deinit {
    if let periodic { player.removeTimeObserver(periodic) }
    notifications.forEach(NotificationCenter.default.removeObserver)
  }
}
