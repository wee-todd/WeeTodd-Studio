import Foundation
extension GenerationSelection {
  mutating func mapH3CreativePaths(_ transform:(String)->String) {
    if var links = h3PlatoEncoder {
      if !links.donorDirectory.isEmpty { links.donorDirectory = transform(links.donorDirectory) }
      if !links.keyPath.isEmpty { links.keyPath = transform(links.keyPath) }
      if !links.sinkPath.isEmpty { links.sinkPath = transform(links.sinkPath) }
      if let target = links.targetTokenizerPath { links.targetTokenizerPath = transform(target) }
      h3PlatoEncoder = links
    }
    if let source=h3MotionFidelity?.sourceVideo {h3MotionFidelity?.sourceVideo=transform(source)}
    if let model=h3Joint?.refinement?.learnedUpscalerPath {h3Joint?.refinement?.learnedUpscalerPath=transform(model)}
    if let model=h3Joint?.twoStage?.draftTurboPath {h3Joint?.twoStage?.draftTurboPath=transform(model)}
    if let model=h3Joint?.twoStage?.learnedUpscalerPath {h3Joint?.twoStage?.learnedUpscalerPath=transform(model)}
    if let manifest=h3Joint?.refinement?.source.manifest { h3Joint?.refinement?.source.manifest=transform(manifest) }
  }
}
