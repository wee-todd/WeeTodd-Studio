import Foundation
import InferenceContracts
import XCTest
@testable import StudioCore

extension NativeH3PreparationTests {
  /// Studio links files here. Worker tests own pin, tensor and tokenizer admission.
  private func platoLinks(in root: URL) throws -> H3PlatoEncoderLinks {
    let donor = root.appendingPathComponent("donor")
    try FileManager.default.createDirectory(at: donor, withIntermediateDirectories: true)
    let links = H3PlatoEncoderLinks(donorDirectory: donor.path, keyPath: root.appendingPathComponent("key").path,
      sinkPath: root.appendingPathComponent("sink").path)
    for path in links.sourcePaths { try Data([1]).write(to: URL(fileURLWithPath: path)) }
    return links
  }

  func testPlatoCompositionCapturesEncoderIdentityAndPreservesSamplingAndPaths() throws {
    let (root, original, runtime) = try fixture()
    let links = try platoLinks(in: root)
    var project = original
    let full = try NativeH3Preparation.compose(request: request(project, runtime))
    XCTAssertNil((full["recipe"] as? [String: Any])?["plato_text_encoder"])
    project.clips[0].generationSelection?.h3PlatoEncoder = links
    project.clips[0].generationSelection?.steps = 11
    let mismatchedBytes = try JSONSerialization.data(withJSONObject: try XCTUnwrap(full["recipe"]))
    XCTAssertThrowsError(try NativeHeadlessJob(project: project, recipes: [project.clips[0].id.uuidString:
      .init(engine: "h3", bytes: mismatchedBytes, signature: "wrong-encoder")], workers: ["h3": "/usr/bin/true"], ffmpeg: "/usr/bin/true"))
    let prepared = try NativeH3Preparation.compose(request: request(project, runtime))
    let recipe = try XCTUnwrap(prepared["recipe"] as? [String: Any])
    XCTAssertEqual(try H3PlatoEncoderLinks.fromRecipe(recipe["plato_text_encoder"]), links)
    XCTAssertEqual((recipe["plato_text_encoder"] as? [String: String])?["key_sha256"], H3PlatoKeySelection.keySHA256)
    let components = try XCTUnwrap(recipe["components"] as? [String: Any])
    XCTAssertNil(components["text_encoder"])
    XCTAssertNil(components["processor"])
    XCTAssertEqual(components["tokenizer"] as? String, links.donorDirectory + "/tokenizer.json")
    XCTAssertEqual((recipe["config"] as? [String: Any])?["steps"] as? Int, 12)
    XCTAssertEqual((recipe["config"] as? [String: Any])?["seed"] as? Int, 42)
    let description = try NativeH3Preparation.describe(request: request(project, runtime))
    let sources = try XCTUnwrap(description["sourcePaths"] as? [String])
    XCTAssertTrue(Set(links.sourcePaths).isSubset(of: sources))
    XCTAssertFalse(sources.contains("/model/qwen"))
    XCTAssertNotEqual((full["report"] as? [String: Any])?["resolvedFingerprint"] as? String, description["fingerprint"] as? String)
    project = try JSONDecoder().decode(StudioProject.self, from: JSONEncoder().encode(project))
    project.clips[0].selectLocalModel(.ltx25)
    XCTAssertNil(project.clips[0].generationSelection?.h3PlatoEncoder)
    ProjectStorage.mapPaths(&project) { $0.replacingOccurrences(of: root.path, with: "/relinked") }
    project.clips[0].selectLocalModel(.h3)
    XCTAssertEqual(project.clips[0].generationSelection?.h3PlatoEncoder?.sourcePaths,
      links.sourcePaths.map { $0.replacingOccurrences(of: root.path, with: "/relinked") })
    project.clips[0].generationSelection?.resetOverrides()
    XCTAssertNil(project.clips[0].generationSelection?.h3PlatoEncoder)
  }

  func testPlatoOnlyProfileRequiresExplicitChoiceAndRejectsMixedProfile() throws {
    let (root, original, runtime) = try fixture()
    let links = try platoLinks(in: root)
    var project = original
    project.clips[0].generationSelection?.h3PlatoEncoder = links
    let profile = try XCTUnwrap(try NativeH3Preparation.compose(request: request(project, runtime))["recipe"] as? [String: Any])
    let url = root.appendingPathComponent("h3.json")
    try JSONSerialization.data(withJSONObject: profile).write(to: url)
    project.clips[0].profileID = "auto"
    XCTAssertNoThrow(try NativeH3Preparation.compose(request: request(project, runtime)))
    project.clips[0].generationSelection?.h3PlatoEncoder = nil
    XCTAssertThrowsError(try NativeH3Preparation.compose(request: request(project, runtime)))
    project.clips[0].profileID = url.path
    let selected = try XCTUnwrap(try NativeH3Preparation.compose(request: request(project, runtime))["recipe"] as? [String: Any])
    XCTAssertEqual(try H3PlatoEncoderLinks.fromRecipe(selected["plato_text_encoder"]), links)
    let setup = try XCTUnwrap(NativeModelSetup.catalog().first { $0.id == "swift-h3-plato-text" })
    XCTAssertTrue(Set(["text_encoder", "processor", "tokenizer"]).isDisjoint(with: setup.components.map(\.key)))
    for wrappedKey in ["fasth3", "vdn", "two_stage", "continuation", "refinement", "motion_fidelity", "still_image"] {
      var wrapped = profile
      wrapped[wrappedKey] = [:] as [String: Any]
      try JSONSerialization.data(withJSONObject: wrapped).write(to: url)
      XCTAssertTrue(try NativeH3Preparation.catalog(directory: root.path).isEmpty, wrappedKey)
    }
    var wrong = profile
    var components = try XCTUnwrap(profile["components"] as? [String: Any])
    components["text_encoder"] = "/model/qwen"
    wrong["components"] = components
    try JSONSerialization.data(withJSONObject: wrong).write(to: url)
    XCTAssertTrue(try NativeH3Preparation.catalog(directory: root.path).isEmpty)
  }

  func testPlatoEligibilityRejectsExplicitAndDownstreamMotionContext() throws {
    let (_, original, _) = try fixture()
    var project = original
    XCTAssertNoThrow(try H3PlatoEncoderLinks.validateTask(clip: project.clips[0], in: project))
    project.clips[0].continuity = .init(mode: "independent", saveContext: true)
    XCTAssertThrowsError(try H3PlatoEncoderLinks.validateTask(clip: project.clips[0], in: project))
    project.clips[0].continuity = nil
    var next = Clip(engine: .h3)
    next.continuity = .init(mode: "motion", sourceClipID: project.clips[0].id)
    project.clips.append(next)
    XCTAssertThrowsError(try H3PlatoEncoderLinks.validateTask(clip: project.clips[0], in: project))
  }

  func testPlatoRejectsReferencesTwoStageAndMissingLinks() throws {
    let (root, original, runtime) = try fixture()
    let links = try platoLinks(in: root)
    var project = original
    project.clips[0].generationSelection?.h3PlatoEncoder = links
    let selection = project.clips[0].generationSelection
    for task in ["i2v", "fflf", "a2v", "ref2va", "control"] {
      project.clips[0].generationSelection?.task = task
      XCTAssertThrowsError(try NativeH3Preparation.compose(request: request(project, runtime)), task)
    }
    project.clips[0].generationSelection = selection
    var joint = H3JointSettings()
    joint.twoStage = H3TwoStageSettings()
    project.clips[0].generationSelection?.h3Joint = joint
    XCTAssertThrowsError(try NativeH3Preparation.compose(request: request(project, runtime)))
    project.clips[0].generationSelection = selection
    try FileManager.default.removeItem(atPath: links.sinkPath)
    XCTAssertThrowsError(try NativeH3Preparation.compose(request: request(project, runtime))) {
      XCTAssertTrue($0.localizedDescription.contains(links.sinkPath))
    }
  }

  func testInstalledPlatoInputsFreezeForHeadlessGeneration() throws {
    let env = ProcessInfo.processInfo.environment
    guard let donor = env["WEETODD_PLATO_TEST_DONOR"], let key = env["WEETODD_PLATO_TEST_KEY"] else {
      throw XCTSkip("Set WEETODD_PLATO_TEST_DONOR and WEETODD_PLATO_TEST_KEY to check the installed donor and sibling sink.")
    }
    let (_, original, runtime) = try fixture()
    var project = original
    let links = H3PlatoEncoderLinks(donorDirectory: donor, keyPath: key,
      sinkPath: URL(fileURLWithPath: key).deletingLastPathComponent().appendingPathComponent(H3PlatoEncoderLinks.sinkFilename).path)
    project.clips[0].generationSelection?.h3PlatoEncoder = links
    let recipe = try XCTUnwrap(try NativeH3Preparation.compose(request: request(project, runtime))["recipe"] as? [String: Any])
    let bytes = try JSONSerialization.data(withJSONObject: recipe, options: [.sortedKeys])
    let job = try NativeHeadlessJob(project: project, recipes: [project.clips[0].id.uuidString: .init(engine: "h3", bytes: bytes, signature: "plato")],
      workers: ["h3": "/usr/bin/true"], ffmpeg: "/usr/bin/true")
    XCTAssertEqual(Set(job.sources.map(\.path)), Set(links.sourcePaths.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path }))
    XCTAssertTrue(job.sources.allSatisfy { $0.sha256?.count == 64 })
    try job.verifySources()
  }
}
