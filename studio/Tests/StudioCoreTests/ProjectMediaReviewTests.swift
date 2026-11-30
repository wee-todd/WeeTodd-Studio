import CoreMedia
import Foundation
import StudioCore
import XCTest

final class ProjectMediaReviewTests: XCTestCase {
  private var folder: URL!

  override func setUpWithError() throws {
    folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  }

  override func tearDownWithError() throws {
    try FileManager.default.removeItem(at: folder)
  }

  func testCopiesAtomicSaveAndExternalReplacementKeepSeparateHistories() throws {
    var project = StudioProject()
    let original = folder.appendingPathComponent("Original.weetodd")
    let copy = folder.appendingPathComponent("Copy.weetodd")
    try ProjectStorage.write(project, to: original)
    try FileManager.default.copyItem(at: original, to: copy)
    var catalog = ProjectReviewCatalog()
    let originalID = catalog.recordOpen(at: original, projectID: project.id, name: "Original")
    let image = ProjectMediaReview(mediaID: .asset(UUID()))
    catalog.recordReview(image, entryID: originalID)
    catalog.setPinned(true, entryID: originalID)
    let copyID = catalog.recordOpen(at: copy, projectID: project.id, name: "Copy")
    XCTAssertNotEqual(originalID, copyID)
    XCTAssertEqual(catalog.projects.map(\.id), [originalID, copyID])
    XCTAssertNil(catalog.match(at: copy, projectID: project.id)?.lastReview)

    let originalOpenedAt = catalog.match(at: original, projectID: project.id)?.lastOpened
    catalog.setArchived(true, entryID: originalID)
    project.name = "Renamed movie"
    try ProjectStorage.write(project, to: original)
    XCTAssertEqual(catalog.recordSave(at: original, projectID: project.id, name: project.name,
      previousEntryID: originalID), originalID)
    XCTAssertEqual(catalog.match(at: original, projectID: project.id)?.lastReview, image)
    XCTAssertEqual(catalog.match(at: original, projectID: project.id)?.name, project.name)
    XCTAssertEqual(catalog.match(at: original, projectID: project.id)?.lastOpened, originalOpenedAt)
    XCTAssertEqual(catalog.match(at: original, projectID: project.id)?.isArchived, true)

    let saveAs = folder.appendingPathComponent("Third copy.weetodd")
    try ProjectStorage.write(project, to: saveAs)
    let saveAsID = catalog.recordSave(at: saveAs, projectID: project.id, name: project.name, previousEntryID: originalID)
    XCTAssertNotEqual(saveAsID, originalID)
    XCTAssertEqual(catalog.match(at: saveAs, projectID: project.id)?.isPinned, false)

    // Move the old object aside before copying a different file into the identical pathname.
    let moved = folder.appendingPathComponent("Moved.weetodd")
    try FileManager.default.moveItem(at: original, to: moved)
    try FileManager.default.copyItem(at: copy, to: original)
    let replacementID = catalog.recordOpen(at: original, projectID: project.id, name: project.name)
    XCTAssertNotEqual(replacementID, originalID)
    XCTAssertNil(catalog.match(at: original, projectID: project.id)?.lastReview)
    XCTAssertEqual(catalog.match(at: moved, projectID: project.id)?.lastReview, image)
    XCTAssertEqual(catalog.projects.first { $0.id == originalID }?.url.resolvingSymlinksInPath(),
      moved.resolvingSymlinksInPath())
    XCTAssertEqual(catalog.recordOpen(at: moved, projectID: project.id, name: project.name), originalID)
    XCTAssertEqual(catalog.projects.filter { $0.id == originalID }.count, 1)
  }

  func testLastSelectionAndEveryMediaTimeSurviveReopeningAtOriginalPrecision() throws {
    let url = folder.appendingPathComponent("Movie.weetodd")
    let stateFile = folder.appendingPathComponent("Application Support/ProjectMediaCatalog.json")
    let project = StudioProject()
    try ProjectStorage.write(project, to: url)
    let projectBytes = try Data(contentsOf: url)
    var catalog = try ProjectReviewCatalog.read(from: stateFile)
    let entryID = catalog.recordOpen(at: url, projectID: project.id, name: project.name)
    let video = ProjectMediaReview(mediaID: .take(clipID: UUID(), versionID: UUID()),
      cursor: CMTime(value: 1001 * 107, timescale: 30_000, flags: [.valid, .hasBeenRounded], epoch: 0),
      inPoint: CMTime(value: 1001 * 100, timescale: 30_000),
      outPoint: CMTime(value: 1001 * 119, timescale: 30_000), loopEnabled: true)
    let photo = ProjectMediaReview(mediaID: .asset(UUID()))
    catalog.recordReview(video, entryID: entryID)
    catalog.recordReview(photo, entryID: entryID)
    catalog.setPinned(true, entryID: entryID)
    catalog.setArchived(true, entryID: entryID)
    try catalog.write(to: stateFile)

    var restored = try ProjectReviewCatalog.read(from: stateFile)
    let entry = try XCTUnwrap(restored.match(at: url, projectID: project.id))
    XCTAssertEqual(restored.lastOpenedID, entryID)
    XCTAssertTrue(entry.isPinned)
    XCTAssertTrue(entry.isArchived)
    XCTAssertEqual(entry.lastReview, photo)
    let resumed = try XCTUnwrap(entry.review(for: video.mediaID))
    XCTAssertTrue(resumed.loopEnabled)
    XCTAssertEqual(resumed.cursor.value, video.cursor.value)
    XCTAssertEqual(resumed.cursor.timescale, 30_000)
    XCTAssertEqual(resumed.cursor.flags, [.valid, .hasBeenRounded])
    XCTAssertEqual(resumed.inPoint?.value, 1001 * 100)
    XCTAssertEqual(resumed.outPoint?.value, 1001 * 119)
    XCTAssertEqual(resumed.outPoint?.timescale, 30_000)
    XCTAssertEqual(restored.recordOpen(at: url, projectID: project.id, name: "Movie"), entryID)
    XCTAssertEqual(restored.projects.first?.isArchived, false)
    XCTAssertEqual(try Data(contentsOf: url), projectBytes)
  }

  func testRelocateRequiresSameProjectAndRefusesExistingCopyEntry() throws {
    let document = StudioProject()
    let original = folder.appendingPathComponent("Movie.weetodd")
    let copy = folder.appendingPathComponent("Copy.weetodd")
    let located = folder.appendingPathComponent("Located.weetodd")
    try ProjectStorage.write(document, to: original)
    try FileManager.default.copyItem(at: original, to: copy)
    try FileManager.default.copyItem(at: original, to: located)
    var catalog = ProjectReviewCatalog()
    let id = catalog.recordOpen(at: original, projectID: document.id, name: document.name)
    let photo = ProjectMediaReview(mediaID: .asset(UUID()))
    catalog.recordReview(photo, entryID: id)
    catalog.setPinned(true, entryID: id)
    let copyID = catalog.recordOpen(at: copy, projectID: document.id, name: "Copy")
    XCTAssertThrowsError(try catalog.relocate(entryID: id, to: located, projectID: document.id))
    try FileManager.default.removeItem(at: original)
    XCTAssertFalse(try XCTUnwrap(catalog.projects.first { $0.id == id }).isAvailable)
    XCTAssertThrowsError(try catalog.relocate(entryID: id, to: located, projectID: UUID()))
    XCTAssertThrowsError(try catalog.relocate(entryID: id, to: copy, projectID: document.id))
    try catalog.relocate(entryID: id, to: located, projectID: document.id)
    XCTAssertEqual(catalog.lastOpenedID, copyID)
    let entry = try XCTUnwrap(catalog.match(at: located, projectID: document.id))
    XCTAssertTrue(entry.isAvailable)
    XCTAssertTrue(entry.isPinned)
    XCTAssertEqual(entry.lastReview, photo)
  }

  func testMediaInventoryKeepsDistinctVersionIDsAndOnlyCurrentHumanReferenceApproval() throws {
    var project = StudioProject()
    let photoURL = folder.appendingPathComponent("photo.png")
    try Data([1]).write(to: photoURL)
    let original = MediaAsset(name: "Original", kind: .image, path: photoURL.path)
    let other = MediaAsset(name: "Same file, unapproved asset", kind: .image, path: photoURL.path)
    var plan = ProjectPlanning()
    var subject = PlanningSubject(name: "Cup", kind: .prop)
    subject.details = "A blue cup."
    subject.referenceAssetIDs = [original.id]
    plan.subjects = [subject]
    try plan.approveSubject(subject.id)
    let marker = NamedVideoReviewRange(name: "table", inPoint: CMTime(value: 318, timescale: 100),
      outPoint: CMTime(value: 390, timescale: 100))
    var video = MediaAsset(name: "Retake", kind: .video, path: folder.appendingPathComponent("take.mov").path)
    video.reviewRanges = [marker]
    project.assets = [original, other, video]
    try plan.approveReferences(subject.id, assets: project.assets)
    project.planning = plan
    var clip = Clip(name: "Shot one")
    let version = RenderVersion(path: video.path, seed: 7, prompt: "Look up", recipePath: "")
    clip.sourcePath = version.path
    clip.versions = [version]
    var copiedClip = clip
    copiedClip.id = UUID()
    copiedClip.name = "Shot two"
    project.clips = [clip, copiedClip]
    var rows = project.reviewMedia()
    XCTAssertEqual(rows.count, 5)
    XCTAssertEqual(Set(rows.map(\.id)).count, rows.count)
    XCTAssertEqual(rows.filter(\.approvedReference).map(\.assetID), [original.id])
    for shot in project.clips {
      let take = try XCTUnwrap(rows.first { $0.id == .take(clipID: shot.id, versionID: version.id) })
      XCTAssertEqual(take.reviewRanges, [marker])
    }
    try Data([4, 5]).write(to: photoURL)
    rows = project.reviewMedia()
    XCTAssertFalse(rows.contains(where: \.approvedReference))
  }

  func testNamedRangesAreOptionalPortableAndExcludedFromGeneration() throws {
    let legacy = MediaAsset(name: "Retake", kind: .video, path: "Media/retake.mov")
    let legacyData = try JSONEncoder().encode(legacy)
    var json = try XCTUnwrap(JSONSerialization.jsonObject(with: legacyData) as? [String: Any])
    XCTAssertNil(json["reviewRanges"])
    XCTAssertNil(try JSONDecoder().decode(MediaAsset.self, from: legacyData).reviewRanges)
    json["reviewRanges"] = [["name": "table", "inPoint": ["value": 318, "timescale": 100],
      "outPoint": ["value": 390, "timescale": 100]]]
    let video = try JSONDecoder().decode(MediaAsset.self, from: JSONSerialization.data(withJSONObject: json))
    var project = StudioProject()
    project.assets = [video]
    let url = folder.appendingPathComponent("Movie.weetodd")
    try ProjectStorage.write(project, to: url)
    let restored = try ProjectStorage.read(url)
    let marker = try XCTUnwrap(restored.reviewMedia().first?.reviewRanges.first)
    XCTAssertEqual(marker.name, "table")
    XCTAssertEqual(marker.inPoint.value, 318)
    XCTAssertEqual(marker.outPoint.timescale, 100)
    XCTAssertNil(restored.generationInputProject.assets.first?.reviewRanges)
  }
}
