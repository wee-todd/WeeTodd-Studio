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
    let config: [String: Any] = ["model_type": "qwen3_5", "text_config": ["hidden_size": 2560, "num_hidden_layers": 32],
      "quantization": ["bits": 4, "group_size": 64]]
    try JSONSerialization.data(withJSONObject: config).write(to: donor.appendingPathComponent("config.json"))
    let sparse = try FileHandle(forWritingTo: donor.appendingPathComponent("model.safetensors"))
    defer { try? sparse.close() }
    try sparse.truncate(atOffset: H3PlatoKeySelection.Donor.qwen4B.weightsBytes)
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

  func testPlatoProfileAcceptsDonorDirectorySymlink() throws {
    let (root, _, _) = try fixture()
    var links = try platoLinks(in: root)
    let tokenizer = URL(fileURLWithPath: links.donorDirectory).appendingPathComponent("tokenizer.json")
    let alias = root.appendingPathComponent("linked-donor")
    try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: tokenizer.deletingLastPathComponent())
    links.donorDirectory = alias.path
    XCTAssertTrue(links.matchesProjectedComponents(["components": ["tokenizer": tokenizer.path]]))
    XCTAssertFalse(links.matchesProjectedComponents(["components": ["tokenizer": root.appendingPathComponent("different.json").path]]))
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

  func testPlato08BIndependentClipCannotLeadOrFollowAContinuousScene() throws {
    let (_, original, runtime) = try fixture()
    var project = original
    let links = H3PlatoEncoderLinks(donorDirectory: "/donor", keyPath: "/key", sinkPath: "/sink",
      keySHA256: H3PlatoKeySelection.Variant.ridge08B.keySHA256)
    project.clips[0].generationSelection?.h3PlatoEncoder = links
    var second = project.clips[0]
    second.id = UUID()
    second.continuity = .init(mode: "scene", sourceClipID: project.clips[0].id)
    project.clips.append(second)
    for clip in project.clips {
      XCTAssertThrowsError(try H3PlatoEncoderLinks.validateTask(clip: clip, in: project))
      var inputs = try request(project, runtime)
      inputs["clipID"] = clip.id.uuidString
      XCTAssertThrowsError(try NativeH3Preparation.compose(request: inputs))
    }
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

  func testPlatoOldLinksStillEncodeTheRidgeIdentityAndTrainedLinksRequireAlignment() throws {
    let legacy = Data(#"{"donorDirectory":"/donor","keyPath":"/renamed","sinkPath":"/sink"}"#.utf8)
    let ridge = try JSONDecoder().decode(H3PlatoEncoderLinks.self, from: legacy)
    XCTAssertEqual(ridge.variant, .ridge)
    XCTAssertEqual(try JSONSerialization.jsonObject(with: JSONEncoder().encode(ridge)) as? [String: String],
      try JSONSerialization.jsonObject(with: legacy) as? [String: String])
    XCTAssertEqual(try ridge.resolved().recipe["key_sha256"], H3PlatoKeySelection.Variant.ridge.keySHA256)
    XCTAssertNil(try ridge.resolved().recipe["target_tokenizer_path"])
    var fields = try ridge.resolved().recipe
    fields["key_sha256"] = H3PlatoKeySelection.Variant.textLoRA.keySHA256
    XCTAssertThrowsError(try H3PlatoEncoderLinks.fromRecipe(fields))
    fields["target_tokenizer_path"] = "/shared/target.json"
    let trained = try XCTUnwrap(H3PlatoEncoderLinks.fromRecipe(fields))
    XCTAssertEqual(trained.variant, .textLoRA)
    XCTAssertEqual(trained.keySHA256, H3PlatoKeySelection.Variant.textLoRA.keySHA256)
    XCTAssertEqual(trained.targetTokenizerPath, "/shared/target.json")
    var selection = GenerationSelection(task: "t2v"); selection.h3PlatoEncoder = trained
    let restored = try GenerationPresetFields.applying(["h3PlatoEncoder": .encoded(ridge)], to: selection, allowed: ["h3PlatoEncoder"])
    XCTAssertEqual(restored.h3PlatoEncoder, ridge)
    var project = StudioProject(), clip = Clip(engine: .h3)
    clip.generationSelection = selection; project.clips = [clip]
    ProjectStorage.mapPaths(&project) { $0.replacingOccurrences(of: "/shared", with: "/relinked") }
    XCTAssertEqual(project.clips[0].generationSelection?.h3PlatoEncoder?.targetTokenizerPath, "/relinked/target.json")
    fields["key_sha256"] = "invalid"
    XCTAssertThrowsError(try H3PlatoEncoderLinks.fromRecipe(fields))
  }

  func testPlatoFresh4BDefaultsPreferVerifiedTrainedTextAndPreserveRememberedRidge() throws {
    guard let key = ProcessInfo.processInfo.environment["WEETODD_PLATO_TEST_KEY"] else {
      throw XCTSkip("Set WEETODD_PLATO_TEST_KEY to check initial selection with installed projection assets.")
    }
    let files = URL(fileURLWithPath: key).deletingLastPathComponent()
    let (root, _, _) = try fixture()
    let library = root.appendingPathComponent("library")
    let keys = library.appendingPathComponent("WeeTodd/PlatoKeys/H3")
    let fm = FileManager.default
    try fm.createDirectory(at: keys, withIntermediateDirectories: true)
    for variant in [H3PlatoKeySelection.Variant.ridge, .textLoRA] {
      try fm.createSymbolicLink(at: keys.appendingPathComponent(variant.filename), withDestinationURL: files.appendingPathComponent(variant.filename))
    }
    let sibling = keys.appendingPathComponent(H3PlatoEncoderLinks.targetTokenizerFilename)
    let tokenizer = files.appendingPathComponent(H3PlatoEncoderLinks.targetTokenizerFilename)
    let support = library.appendingPathComponent("WeeTodd/H3/Support/h3-swift-ref2va-support/tokenizer/tokenizer.json")
    func fresh() -> H3PlatoEncoderLinks { .initialSelection(library: library, remembered: .init()) }
    XCTAssertEqual(fresh().variant, .ridge)
    XCTAssertFalse(fresh().keyPath.isEmpty)
    try Data("Wrong tokenizer".utf8).write(to: sibling)
    XCTAssertEqual(fresh().variant, .ridge)
    try fm.createDirectory(at: support.deletingLastPathComponent(), withIntermediateDirectories: true)
    try fm.createSymbolicLink(at: support, withDestinationURL: tokenizer)
    XCTAssertEqual(fresh().variant, .textLoRA)
    XCTAssertEqual(fresh().targetTokenizerPath, support.path)
    try fm.removeItem(at: sibling)
    try fm.createSymbolicLink(at: sibling, withDestinationURL: tokenizer)
    XCTAssertEqual(fresh().targetTokenizerPath, sibling.path)
    let remembered = H3PlatoEncoderLinks(donorDirectory: "/previous/donor", keyPath: "/previous/ridge", sinkPath: "/previous/sink")
    XCTAssertEqual(H3PlatoEncoderLinks.initialSelection(library: library, remembered: remembered), remembered)
    let trained = keys.appendingPathComponent(H3PlatoKeySelection.Variant.textLoRA.filename)
    try fm.removeItem(at: trained)
    try Data("Wrong projection key".utf8).write(to: trained)
    XCTAssertEqual(fresh().variant, .ridge)
  }

  func testInstalledPlatoInputsFreezeForHeadlessGeneration() throws {
    let env = ProcessInfo.processInfo.environment
    guard let donor = env["WEETODD_PLATO_TEST_DONOR"], let key = env["WEETODD_PLATO_TEST_KEY"] else {
      throw XCTSkip("Set WEETODD_PLATO_TEST_DONOR and WEETODD_PLATO_TEST_KEY to check the installed assets.")
    }
    try checkInstalledPlatoInputs(family: .qwen4B, donor: donor, ridge: URL(fileURLWithPath: key))
  }

  func testInstalledPlato2BDisclosureDefaultsAndDonorIsolation() throws {
    let env = ProcessInfo.processInfo.environment
    guard let donor = env["WEETODD_PLATO_TEST_DONOR_2B"], let other = env["WEETODD_PLATO_TEST_DONOR"],
      let key = env["WEETODD_PLATO_TEST_KEY"] else {
      throw XCTSkip("Set both test donor paths and the shared key location to verify the installed 2B profiles.")
    }
    try checkInstalledFamilyIsolation(family: .qwen2B, donor: donor, other: other, key: key)
  }

  func testInstalledPlato08BDefaultsAndDonorIsolation() throws {
    let env = ProcessInfo.processInfo.environment
    guard let donor = env["WEETODD_PLATO_TEST_DONOR_08B"], let other = env["WEETODD_PLATO_TEST_DONOR_2B"],
      let four = env["WEETODD_PLATO_TEST_KEY"] else {
      throw XCTSkip("Set the 0.8B and 2B test donor folders and the shared key location.")
    }
    let key = URL(fileURLWithPath: four).deletingLastPathComponent().appendingPathComponent(H3PlatoKeySelection.Variant.ridge2B.filename)
    try checkInstalledFamilyIsolation(family: .qwen08B, donor: donor, other: other, key: key.path)
  }

  private func checkInstalledFamilyIsolation(family: H3PlatoKeySelection.Donor, donor: String, other: String, key: String) throws {
    let keys = URL(fileURLWithPath: key).deletingLastPathComponent()
    let ridge = keys.appendingPathComponent(family.ridgeKey.filename)
    let library = keys.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let fresh = H3PlatoEncoderLinks.initialSelection(library: library, remembered: .init(), donor: family)
    XCTAssertEqual(fresh.variant, family.trainedTextKey)
    XCTAssertEqual(fresh.donorDirectory, donor)
    let otherFamily = try XCTUnwrap(H3PlatoEncoderLinks.installedDonor(in: URL(fileURLWithPath: other)))
    let legacy = H3PlatoEncoderLinks(donorDirectory: other, keyPath: key, sinkPath: fresh.sinkPath, keySHA256: otherFamily.ridgeKey.keySHA256)
    XCTAssertEqual(H3PlatoEncoderLinks.initialSelection(library: library, remembered: legacy, donor: otherFamily), legacy)
    XCTAssertEqual(H3PlatoEncoderLinks.initialSelection(library: library, remembered: legacy, donor: family), fresh)
    let chosen = try fresh.selectingKey(ridge)
    XCTAssertEqual(H3PlatoEncoderLinks.initialSelection(library: library, remembered: chosen, donor: family), chosen)
    XCTAssertThrowsError(try legacy.selectingKey(ridge))
    XCTAssertThrowsError(try fresh.selectingKey(URL(fileURLWithPath: key)))
    let scan = try NativeModelSetup.scan(presetID: family.modelSetupPresetID, roots: [donor, other, ridge.path, key])
    XCTAssertEqual(scan.candidates["plato_donor"], [donor])
    XCTAssertEqual(scan.candidates["plato_key"], [ridge.path])
    var wrong = fresh; wrong.donorDirectory = other
    XCTAssertThrowsError(try wrong.recipe()) { XCTAssertTrue($0.localizedDescription.contains(family.modelName)) }
    let (root, original, runtime) = try fixture()
    var edit = original
    edit.clips[0].generationSelection?.h3PlatoEncoder = fresh
    var recipe = try XCTUnwrap(try NativeH3Preparation.compose(request: request(edit, runtime))["recipe"] as? [String: Any])
    var editedComponents = try XCTUnwrap(recipe["components"] as? [String: Any])
    editedComponents["tokenizer"] = URL(fileURLWithPath: other).appendingPathComponent("tokenizer.json").path
    recipe["components"] = editedComponents
    let mixed = NativeHeadlessJob.Recipe(engine: "h3", bytes: try JSONSerialization.data(withJSONObject: recipe), signature: "mixed-tokenizer")
    XCTAssertThrowsError(try NativeHeadlessJob(project: edit, recipes: [edit.clips[0].id.uuidString: mixed],
      workers: ["h3": "/usr/bin/true"], ffmpeg: "/usr/bin/true")) { XCTAssertTrue($0.localizedDescription.contains("donor tokenizer")) }
    recipe["plato_text_encoder"] = try wrong.resolved().recipe
    edit.clips[0].generationSelection?.h3PlatoEncoder = wrong
    let frozen = NativeHeadlessJob.Recipe(engine: "h3", bytes: try JSONSerialization.data(withJSONObject: recipe), signature: "mismatch")
    XCTAssertThrowsError(try NativeHeadlessJob(project: edit, recipes: [edit.clips[0].id.uuidString: frozen],
      workers: ["h3": "/usr/bin/true"], ffmpeg: "/usr/bin/true")) { XCTAssertTrue($0.localizedDescription.contains(family.modelName)) }
    let setup = try XCTUnwrap(NativeModelSetup.catalog().first { $0.h3PlatoDonor == family })
    let selected = ["checkpoint": root.path, "transformer": ridge.path, "video_vae": ridge.path, "audio_vae": ridge.path,
      "plato_donor": other, "plato_key": ridge.path, "plato_sink": fresh.sinkPath]
    XCTAssertThrowsError(try NativeModelSetup.recipe(preset: setup, selected: selected, memoryMode: .automatic))
    try checkInstalledPlatoInputs(family: family, donor: donor, ridge: ridge)
  }

  private func checkInstalledPlatoInputs(family: H3PlatoKeySelection.Donor, donor: String, ridge: URL) throws {
    let (root, original, runtime) = try fixture()
    let directory = ridge.deletingLastPathComponent()
    let preset = try XCTUnwrap(NativeModelSetup.catalog().first { $0.id == family.modelSetupPresetID })
    let base = H3PlatoEncoderLinks(donorDirectory: donor, sinkPath: directory.appendingPathComponent(H3PlatoEncoderLinks.sinkFilename).path,
      keySHA256: family.ridgeKey.keySHA256)
    for variant in H3PlatoKeySelection.Variant.allCases where variant.donor == family {
      let file = variant == family.ridgeKey ? ridge : directory.appendingPathComponent(variant.filename)
      // The chooser and setup must identify a renamed file by content.
      let alias = root.appendingPathComponent(UUID().uuidString + ".safetensors")
      try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: file)
      let target = !variant.isTrained ? nil : directory.appendingPathComponent(H3PlatoEncoderLinks.targetTokenizerFilename).path
      let links = try base.selectingKey(alias, targetTokenizer: target)
      XCTAssertEqual(links.variant, variant)
      let selected = ["checkpoint": root.path, "transformer": file.path, "video_vae": file.path, "audio_vae": file.path,
        "plato_donor": donor, "plato_key": alias.path, "plato_sink": base.sinkPath]
      // Setup may remember the previous trained selection's tokenizer when switching to ridge.
      let setupTarget = target ?? directory.appendingPathComponent(H3PlatoEncoderLinks.targetTokenizerFilename).path
      let setup = try NativeModelSetup.recipe(preset: preset, selected: selected, memoryMode: .automatic, platoTargetTokenizer: setupTarget)
      XCTAssertEqual(try H3PlatoEncoderLinks.fromRecipe(setup["plato_text_encoder"]), links)
      let profile = root.appendingPathComponent("projected.json")
      try JSONSerialization.data(withJSONObject: setup).write(to: profile)
      let entry = try XCTUnwrap(NativeH3Preparation.catalog(directory: root.path).first { $0["id"] as? String == profile.path })
      XCTAssertTrue((entry["name"] as? String)?.contains(family.modelName) == true)
      var project = original
      project.clips[0].profileID = profile.path
      let inherited = try XCTUnwrap(try NativeH3Preparation.compose(request: request(project, runtime))["recipe"] as? [String: Any])
      XCTAssertEqual(try H3PlatoEncoderLinks.fromRecipe(inherited["plato_text_encoder"]), links)
      project = original
      project.clips[0].generationSelection?.h3PlatoEncoder = links
      project = try JSONDecoder().decode(StudioProject.self, from: JSONEncoder().encode(project))
      XCTAssertEqual(project.clips[0].generationSelection?.h3PlatoEncoder, links)
      let prepared = try NativeH3Preparation.compose(request: request(project, runtime))
      let recipe = try XCTUnwrap(prepared["recipe"] as? [String: Any])
      XCTAssertEqual((recipe["plato_text_encoder"] as? [String: String])?["format"], family.format)
      XCTAssertEqual((recipe["plato_text_encoder"] as? [String: String])?["key_sha256"], variant.keySHA256)
      let generation = try XCTUnwrap((prepared["report"] as? [String: Any])?["generation"] as? [String: Any])
      let descriptor = try JSONDecoder().decode(GenerationDescriptor.self, from: JSONSerialization.data(withJSONObject: generation))
      XCTAssertEqual(descriptor.h3PlatoEncoder, links)
      let bytes = try JSONSerialization.data(withJSONObject: recipe, options: [.sortedKeys])
      let frozen = NativeHeadlessJob.Recipe(engine: "h3", bytes: bytes, signature: "plato")
      let job = try NativeHeadlessJob(project: project, recipes: [project.clips[0].id.uuidString: frozen],
        workers: ["h3": "/usr/bin/true"], ffmpeg: "/usr/bin/true")
      XCTAssertEqual(Set(job.sources.map(\.path)), Set(links.sourcePaths.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().path }))
      XCTAssertTrue(job.sources.allSatisfy { $0.sha256?.count == 64 })
      for digest in [family.weightsSHA256, family.configSHA256, H3PlatoKeySelection.donorTokenizerSHA256, variant.keySHA256] {
        XCTAssertTrue(job.sources.contains { $0.sha256 == digest })
      }
      if variant.isTrained {
        XCTAssertTrue(job.sources.contains { $0.sha256 == H3PlatoKeySelection.targetTokenizerSHA256 })
        let expectedTarget = file.deletingLastPathComponent().appendingPathComponent(H3PlatoEncoderLinks.targetTokenizerFilename)
        XCTAssertEqual(try base.selectingKey(file).targetTokenizerPath, expectedTarget.path)
        var wrongTarget = links
        wrongTarget.targetTokenizerPath = root.appendingPathComponent("h3.json").path
        XCTAssertThrowsError(try wrongTarget.recipe())
        project.clips[0].generationSelection?.h3PlatoEncoder = H3PlatoEncoderLinks(
          donorDirectory: links.donorDirectory, keyPath: links.keyPath, sinkPath: links.sinkPath)
        XCTAssertThrowsError(try NativeHeadlessJob(project: project, recipes: [project.clips[0].id.uuidString: frozen],
          workers: ["h3": "/usr/bin/true"], ffmpeg: "/usr/bin/true"))
      }
      try job.verifySources()
    }
  }
}
