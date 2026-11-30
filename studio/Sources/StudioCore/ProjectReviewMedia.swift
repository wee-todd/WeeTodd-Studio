import CoreMedia
import Foundation
import UniformTypeIdentifiers

/// Keep the native timebase, including fractional frame rates and container timestamps.
private struct ReviewTime: Codable, Equatable {
  let value: CMTimeValue
  let timescale: CMTimeScale
  let epoch: CMTimeEpoch?
  let flags: UInt32?

  init(_ time: CMTime) {
    value = time.value
    timescale = time.timescale
    epoch = time.epoch == 0 ? nil : time.epoch
    flags = time.flags == .valid ? nil : time.flags.rawValue
  }

  var time: CMTime {
    CMTime(value: value, timescale: timescale, flags: flags.map(CMTimeFlags.init(rawValue:)) ?? .valid,
      epoch: epoch ?? 0)
  }
}

public struct NamedVideoReviewRange: Codable, Equatable {
  public let name: String
  private let start: ReviewTime
  private let end: ReviewTime

  private enum CodingKeys: String, CodingKey { case name, start = "inPoint", end = "outPoint" }

  public init(name: String, inPoint: CMTime, outPoint: CMTime) {
    self.name = name
    start = ReviewTime(inPoint)
    end = ReviewTime(outPoint)
  }

  public var inPoint: CMTime { start.time }
  public var outPoint: CMTime { end.time }

  fileprivate var isUsable: Bool {
    !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
      inPoint.timescale > 0 && outPoint.timescale > 0 && inPoint.isNumeric && outPoint.isNumeric &&
      inPoint.epoch == outPoint.epoch && inPoint >= .zero && outPoint > inPoint
  }
}

public enum ProjectReviewMediaID: Codable, Hashable {
  case asset(UUID)
  // Split and duplicated clips can share version UUIDs and paths.
  case take(clipID: UUID, versionID: UUID)
  case clipSource(clipID: UUID, path: String)
}

public struct ProjectMediaReview: Codable, Equatable {
  public var mediaID: ProjectReviewMediaID
  public var loopEnabled: Bool
  private var position: ReviewTime
  private var start: ReviewTime?
  private var end: ReviewTime?

  private enum CodingKeys: String, CodingKey {
    case mediaID, loopEnabled, position = "cursor", start = "inPoint", end = "outPoint"
  }

  public var cursor: CMTime {
    get { position.time }
    set { position = ReviewTime(newValue) }
  }
  public var inPoint: CMTime? {
    get { start?.time }
    set { start = newValue.map(ReviewTime.init) }
  }
  public var outPoint: CMTime? {
    get { end?.time }
    set { end = newValue.map(ReviewTime.init) }
  }

  public init(mediaID: ProjectReviewMediaID, cursor: CMTime = .zero, inPoint: CMTime? = nil,
    outPoint: CMTime? = nil, loopEnabled: Bool = false) {
    self.mediaID = mediaID
    position = ReviewTime(cursor)
    start = inPoint.map(ReviewTime.init)
    end = outPoint.map(ReviewTime.init)
    self.loopEnabled = loopEnabled
  }
}

public struct ProjectReviewMedia: Equatable, Identifiable {
  public let id: ProjectReviewMediaID
  public let name: String
  public let kind: AssetKind
  public let path: String
  public let approvedReference: Bool
  public let reviewRanges: [NamedVideoReviewRange]

  public var assetID: UUID? {
    if case .asset(let id) = id { return id }
    return nil
  }
}

extension StudioProject {
  /// Supply the combined asset stores to include global images and movies linked to this project.
  public func reviewMedia(availableAssets: [MediaAsset]? = nil) -> [ProjectReviewMedia] {
    var mediaAssets = assets
    if let availableAssets {
      var linkedIDs = Set(clips.flatMap { $0.attachments.map(\.assetID) })
      for subject in planning?.subjects ?? [] { linkedIDs.formUnion(subject.referenceAssetIDs) }
      for shot in planning?.shots ?? [] {
        linkedIDs.formUnion(shot.referenceAssetIDs)
        if let first = shot.firstAssetID { linkedIDs.insert(first) }
        if let last = shot.lastAssetID { linkedIDs.insert(last) }
      }
      linkedIDs.subtract(assets.map(\.id))
      mediaAssets += availableAssets.filter { linkedIDs.remove($0.id) != nil }
    }

    var approved = Set<UUID>()
    if let planning {
      for subject in planning.subjects where subject.approvedReferenceRevision != nil {
        if planning.areReferencesApproved(subject.id, assets: mediaAssets) {
          approved.formUnion(subject.referenceAssetIDs)
        }
      }
    }

    let assetsByPath = Dictionary(grouping: mediaAssets, by: \.path)
    var rows = mediaAssets.compactMap { asset -> ProjectReviewMedia? in
      guard [.image, .video].contains(asset.kind), !asset.path.isEmpty else { return nil }
      return ProjectReviewMedia(id: .asset(asset.id), name: asset.name, kind: asset.kind, path: asset.path,
        approvedReference: asset.kind == .image && approved.contains(asset.id),
        reviewRanges: asset.kind == .video ? (asset.reviewRanges ?? []).filter(\.isUsable) : [])
    }
    for clip in clips {
      func append(_ id: ProjectReviewMediaID, name: String, path: String) {
        guard !path.isEmpty else { return }
        let matches = assetsByPath[path] ?? []
        let asset = matches.first { $0.owner == clip.id } ?? matches.first
        let type = UTType(filenameExtension: URL(fileURLWithPath: path).pathExtension)
        let kind = asset?.kind ?? (type?.conforms(to: .image) == true ? .image : .video)
        guard [.image, .video].contains(kind), type?.conforms(to: .audio) != true else { return }
        rows.append(ProjectReviewMedia(id: id, name: name, kind: kind, path: path, approvedReference: false,
          reviewRanges: kind == .video ? (asset?.reviewRanges ?? []).filter(\.isUsable) : []))
      }
      for (offset, version) in clip.versions.enumerated() {
        append(.take(clipID: clip.id, versionID: version.id), name: "\(clip.name) · Take \(offset + 1)",
          path: version.path)
      }
      if !clip.versions.contains(where: { $0.path == clip.sourcePath }) {
        append(.clipSource(clipID: clip.id, path: clip.sourcePath), name: clip.name, path: clip.sourcePath)
      }
    }
    return rows
  }
}
