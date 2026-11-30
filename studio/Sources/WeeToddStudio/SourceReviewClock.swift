import AVFoundation

/// AVPlayer addresses the edited movie timeline. A sample cursor addresses the underlying
/// media timeline, which may have a different origin (for example, H.264 with B-frames).
struct SourceReviewClock {
  let duration: CMTime
  let scale: CMTimeScale
  private let track: AVAssetTrack?
  private let edits: [CMTimeMapping]
  private let firstSampleIndex: Int64?

  init(asset: AVURLAsset) async throws {
    duration = try await asset.load(.duration)
    guard duration.isNumeric, duration > .zero else {
      throw CocoaError(.fileReadCorruptFile)
    }
    let video = try await asset.loadTracks(withMediaType: .video).first
    let audio = video == nil ? try await asset.loadTracks(withMediaType: .audio).first : nil
    guard let source = video ?? audio else { throw CocoaError(.fileReadUnknown) }
    scale = max(1, try await source.load(.naturalTimeScale))
    if let video, try await video.load(.canProvideSampleCursors) {
      track = video
      edits = try await video.load(.segments).filter { !$0.isEmpty }.map(\.timeMapping)
      if edits.count == 1, let first = video.makeSampleCursor(presentationTimeStamp: edits[0].source.start) {
        firstSampleIndex = Self.sampleIndex(first)
      } else {
        firstSampleIndex = nil
      }
    } else {
      firstSampleIndex = nil
      track = nil
      edits = []
    }
  }

  func nativeTime(_ time: CMTime) -> CMTime {
    guard time.isNumeric else { return CMTime(value: 0, timescale: scale) }
    return min(duration, max(.zero, time)).convertScale(scale, method: .roundTowardNegativeInfinity)
  }

  private func map(_ time: CMTime, from: CMTimeRange, to: CMTimeRange) -> CMTime {
    // Preserve exact sample fractions when the movie timescale is coarser than the track's.
    if from.duration == to.duration { return to.start + (time - from.start) }
    return CMTimeMapTimeFromRangeToRange(time, fromRange: from, toRange: to)
  }

  /// Returns a real frame start in movie coordinates. Forward stepping crosses cuts and
  /// excludes hidden preroll samples. Exact audio-only positions use the track timescale.
  func frame(at time: CMTime, step: Int64 = 0) -> CMTime? {
    let target = nativeTime(time)
    guard let track else { return nil }
    let tick = CMTime(value: 1, timescale: scale)
    // The soundtrack can outlast the video. At the tail retain its final visible frame.
    guard let lastEdit = edits.last else { return nil }
    let probe = min(target, max(lastEdit.target.start, lastEdit.target.end - tick))
    guard let index = edits.firstIndex(where: { $0.target.containsTime(probe) }) else { return nil }
    let edit = edits[index]
    let sample = map(probe, from: edit.target, to: edit.source)
    guard let cursor = track.makeSampleCursor(presentationTimeStamp: sample) else { return nil }
    let moved = step == 0 ? 0 : cursor.stepInPresentationOrder(byCount: step)
    let result = map(cursor.presentationTimeStamp, from: edit.source, to: edit.target)
    if step > 0, (moved == 0 || result >= edit.target.end), index + 1 < edits.count {
      return frame(at: edits[index + 1].target.start)
    }
    if step < 0, (moved == 0 || result < edit.target.start), index > 0 {
      return frame(at: edits[index - 1].target.end - tick)
    }
    if result >= edit.target.end, step != 0 { return frame(at: target) }
    return nativeTime(max(edit.target.start, result))
  }

  /// Presentation-order sample counts also work for variable-frame-rate video. Multi-edit
  /// tracks retain their exact movie timestamps without claiming a single contiguous ordinal.
  func frameIndex(at time: CMTime) -> Int64? {
    guard let track, let firstSampleIndex, let edit = edits.first,
      edit.target.containsTime(time),
      let cursor = track.makeSampleCursor(presentationTimeStamp: map(time, from: edit.target, to: edit.source))
    else { return nil }
    return Self.sampleIndex(cursor).map { $0 - firstSampleIndex }
  }

  /// A presentation-order walk back to frame zero can scan an entire movie on every playback
  /// tick. Jump to the first decode index, then count only samples reordered across this frame.
  private static func sampleIndex(_ sample: AVSampleCursor) -> Int64? {
    let first = sample.copy() as! AVSampleCursor
    var index = -first.stepInDecodeOrder(byCount: -Int64.max)
    for direction: Int64 in [-1, 1] {
      let cursor = sample.copy() as! AVSampleCursor
      for distance in 0...64 {
        let mayCross = direction < 0
          ? cursor.maySamplesWithEarlierDecodeTimeStampsHavePresentationTimeStamps(laterThan: sample)
          : cursor.maySamplesWithLaterDecodeTimeStampsHavePresentationTimeStamps(earlierThan: sample)
        guard mayCross, cursor.stepInDecodeOrder(byCount: direction) == direction else { break }
        guard distance < 64 else { return nil }
        let order = CMTimeCompare(cursor.presentationTimeStamp, sample.presentationTimeStamp)
        guard order != 0 else { return nil }
        if (direction < 0 && order > 0) || (direction > 0 && order < 0) { index += direction }
      }
    }
    return index
  }

  func position(at time: CMTime) -> CMTime { frame(at: time) ?? nativeTime(time) }

  func boundedLoop(_ range: CMTimeRange?) -> CMTimeRange? {
    guard let range, range.isValid, range.start.isNumeric, range.end.isNumeric else { return nil }
    let start = max(.zero, range.start), end = min(duration, range.end)
    return end > start ? CMTimeRange(start: start, end: end) : nil
  }
}
