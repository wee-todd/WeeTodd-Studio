import Darwin
import Foundation

/// Unlike a document UUID or pathname alone, this follows a rename and distinguishes Finder copies.
private struct ReviewFileIdentity: Codable, Equatable {
  let volume: String
  let inode: UInt64
  let birthSeconds: Int
  let birthNanoseconds: Int

  init?(_ url: URL) {
    var info = stat()
    guard url.isFileURL, stat(url.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { return nil }
    // Disk device numbers can change after an external drive is reconnected.
    volume = (try? url.resourceValues(forKeys: [.volumeUUIDStringKey]))?.volumeUUIDString ?? "device:\(info.st_dev)"
    inode = info.st_ino
    birthSeconds = info.st_birthtimespec.tv_sec
    birthNanoseconds = info.st_birthtimespec.tv_nsec
  }

  /// Foundation bookmarks can prefer a replacement at the old path. Resolve the original
  /// inode on its mounted filesystem, then check the full identity before offering that path.
  func currentURL(onVolumeContaining folder: URL) -> URL? {
    var filesystem = statfs()
    guard statfs(folder.path, &filesystem) == 0 else { return nil }
    var buffer = [CChar](repeating: 0, count: Int(MAXPATHLEN))
    guard fsgetpath(&buffer, buffer.count, &filesystem.f_fsid, inode) > 0 else { return nil }
    let url = URL(fileURLWithPath: String(cString: buffer))
    return ReviewFileIdentity(url) == self ? url : nil
  }
}

public struct ReviewedProject: Identifiable, Codable, Equatable {
  public let id: UUID
  public let projectID: UUID
  public fileprivate(set) var name: String
  public fileprivate(set) var isPinned = false
  public fileprivate(set) var isArchived = false
  public fileprivate(set) var lastOpened: Date
  fileprivate var location: URL
  private var bookmark: Data?
  fileprivate var file: ReviewFileIdentity?
  fileprivate var reviews: [ProjectMediaReview] = []

  fileprivate init(projectID: UUID, name: String, url: URL) {
    id = UUID()
    self.projectID = projectID
    self.name = name
    location = url
    lastOpened = Date()
    setLocation(url)
  }

  fileprivate mutating func setLocation(_ url: URL) {
    location = url.standardizedFileURL
    file = ReviewFileIdentity(url)
    bookmark = try? url.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
  }

  private var availableURL: URL? {
    guard let file else { return nil }
    if ReviewFileIdentity(location) == file { return location }
    var stale = false
    if let bookmark,
      let moved = try? URL(resolvingBookmarkData: bookmark, options: [.withoutUI, .withoutMounting],
        relativeTo: nil, bookmarkDataIsStale: &stale), ReviewFileIdentity(moved) == file {
      return moved.standardizedFileURL
    }
    return file.currentURL(onVolumeContaining: location.deletingLastPathComponent())
  }

  /// Keep the former location for display and explicit relinking when a volume or file is missing.
  public var url: URL { availableURL ?? location }
  public var isAvailable: Bool { availableURL != nil }
  public var lastReview: ProjectMediaReview? { reviews.first }
  public func review(for mediaID: ProjectReviewMediaID) -> ProjectMediaReview? {
    reviews.first { $0.mediaID == mediaID }
  }
}

/// App-local browsing and playback state. Opening, pinning, or reviewing never writes the movie.
public struct ProjectReviewCatalog: Codable, Equatable {
  private var version = 1
  private var entries: [ReviewedProject] = []
  public var lastOpenedID: UUID?
  public init() {}

  /// entries are stored in most-recent-first order, preserved within each pin group.
  public var projects: [ReviewedProject] {
    entries.filter(\.isPinned) + entries.filter { !$0.isPinned }
  }

  public func match(at url: URL, projectID: UUID) -> ReviewedProject? {
    guard let file = ReviewFileIdentity(url) else { return nil }
    return entries.first { $0.projectID == projectID && $0.file == file }
  }

  @discardableResult
  public mutating func recordOpen(at url: URL, projectID: UUID, name: String) -> UUID {
    let match = match(at: url, projectID: projectID)
    return opened(match?.id, at: url, projectID: projectID, name: name)
  }

  /// Studio saves atomically. Carry history across the inode change only for an explicit save
  /// to the same registered location; Save As and external replacements have independent history.
  @discardableResult
  public mutating func recordSave(at url: URL, projectID: UUID, name: String, previousEntryID: UUID?,
    confirmedEntryID: UUID? = nil) -> UUID {
    let target = url.standardizedFileURL
    let prior = entries.first { $0.id == (confirmedEntryID ?? previousEntryID) && $0.projectID == projectID }
    // A verified in-place save can follow a Finder rename before the atomic write changes the inode.
    if let prior, prior.id == confirmedEntryID || prior.location == target,
      let index = entries.firstIndex(where: { $0.id == prior.id }) {
      entries[index].setLocation(target)
      entries[index].name = name
      return prior.id
    }
    return recordOpen(at: target, projectID: projectID, name: name)
  }

  private mutating func opened(_ id: UUID?, at url: URL, projectID: UUID, name: String) -> UUID {
    var entry: ReviewedProject
    if let index = entries.firstIndex(where: { $0.id == id }) {
      entry = entries.remove(at: index)
      entry.setLocation(url)
      entry.lastOpened = Date()
      entry.name = name
      entry.isArchived = false
    } else {
      entry = ReviewedProject(projectID: projectID, name: name, url: url)
    }
    entries.insert(entry, at: 0)
    lastOpenedID = entry.id
    return entry.id
  }

  public mutating func setPinned(_ pinned: Bool, entryID: UUID) {
    guard let index = entries.firstIndex(where: { $0.id == entryID }) else { return }
    entries[index].isPinned = pinned
  }

  public mutating func setArchived(_ archived: Bool, entryID: UUID) {
    guard let index = entries.firstIndex(where: { $0.id == entryID }) else { return }
    entries[index].isArchived = archived
  }

  public mutating func recordReview(_ review: ProjectMediaReview, entryID: UUID) {
    guard let index = entries.firstIndex(where: { $0.id == entryID }) else { return }
    entries[index].reviews.removeAll { $0.mediaID == review.mediaID }
    entries[index].reviews.insert(review, at: 0)
  }

  /// The caller reads the candidate project first and supplies its persisted UUID.
  public mutating func relocate(entryID: UUID, to url: URL, projectID: UUID) throws {
    guard let index = entries.firstIndex(where: { $0.id == entryID }),
      projectID == entries[index].projectID else {
      throw StudioError.invalid("Choose the original project document for this entry.")
    }
    guard let file = ReviewFileIdentity(url) else {
      throw StudioError.invalid("Choose an available local project file.")
    }
    guard !entries.contains(where: { $0.id != entryID && $0.file == file }) else {
      throw StudioError.invalid("That document already has its own project entry.")
    }
    guard !entries[index].isAvailable || entries[index].file == file else {
      throw StudioError.invalid("The original document is still available at its registered location.")
    }
    entries[index].setLocation(url)
  }

  public static func read(from url: URL) throws -> Self {
    do {
      let catalog = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
      guard catalog.version == 1 else { throw StudioError.invalid("Unsupported project review catalog version.") }
      return catalog
    } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
      return Self()
    }
  }

  public func write(to url: URL) throws {
    let data = try JSONEncoder().encode(self)
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try data.write(to: url, options: .atomic)
  }
}
