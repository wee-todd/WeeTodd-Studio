import Foundation
import MLX
import MLXRandom

/// Image-only rectified-flow LCM. H3's raw head predicts dx/d(1-sigma),
/// so x0 = x + sigma * velocity. Only target rows receive fresh noise.
public enum H3ImageLCMSampler {
  public static let pddSigmas: [Float] = [1, 0.9675236940383911, 0.8875485062599182,
    0.75, 0.5327739119529724, 0.23200887441635132, 0]
  /// Six-step BasicScheduler/simple samples the model's 1000-point lookup.
  /// Keep its small interpolation differences from the exact training grid.
  public static let sigmas: [Float] = (0..<6).map { index in
    let lookup = 999 - Int(Double(index) * 1000 / 6)
    let position = Float(lookup + 1) / 1000 * 6
    let lower = min(Int(position), 5)
    let ascending = Array(pddSigmas.reversed())
    let fraction = position - Float(lower)
    return ascending[lower] + fraction * (ascending[lower + 1] - ascending[lower])
  } + [0]

  public static func noiseMultiplier(at index: Int) -> Float {
    1.1 + (Float(0.9) - 1.1) * Float(index) / 5
  }

  public static func step(sample: MLXArray, velocity: MLXArray, sigma: Float,
    nextSigma: Float, noiseMultiplier: Float, noise: MLXArray?, onClean: ((MLXArray) -> Void)? = nil) throws -> MLXArray {
    guard sample.shape == velocity.shape, sample.dtype == .float32,
      velocity.dtype == .float32, sigma.isFinite, nextSigma.isFinite,
      sigma > nextSigma, nextSigma >= 0, sigma <= 1,
      noiseMultiplier.isFinite, noiseMultiplier >= 0,
      nextSigma == 0 || (noise?.shape == sample.shape && noise?.dtype == .float32) else {
      throw H3CheckpointError.invalid("Invalid image LCM prediction, noise or sigma interval.")
    }
    let denoised = sample + sigma * velocity
    onClean?(denoised)
    if nextSigma == 0 { return denoised }
    return (1 - nextSigma) * denoised + nextSigma * noiseMultiplier * noise!
  }

  public static func run(initial: MLXArray, conditionRows: Int, seed: UInt64,
    noise: (([Int], Int) throws -> MLXArray)? = nil,
    onClean: ((Int, Int, MLXArray) -> Void)? = nil,
    predict: (MLXArray, Int) throws -> MLXArray,
    progress: (Int, Int) -> Void = { _,_ in }) throws -> MLXArray {
    guard initial.ndim == 3, initial.shape[0] == 1, initial.dtype == .float32,
      conditionRows >= 0, conditionRows < initial.shape[1] else {
      throw H3CheckpointError.invalid("Image LCM requires target rows after its fixed reference prefix.")
    }
    let target = conditionRows..<initial.shape[1]
    let columns = initial.shape[2]
    let condition = initial[0..<1,0..<conditionRows,0..<columns]
    var sample = initial
    for index in 0..<6 {
      try Task.checkCancellation()
      let velocity = try predict(sample,index)
      guard velocity.shape == sample.shape, velocity.dtype.isFloatingPoint else {
        throw H3CheckpointError.invalid("Image LCM predictor returned mismatched target rows.")
      }
      let current = sample[0..<1,target,0..<columns]
      let fresh: MLXArray?
      if sigmas[index + 1] == 0 { fresh = nil }
      else if let noise { fresh = try noise(current.shape,index) }
      else {
        // Explicit per-evaluation keys avoid global RNG interference and make
        // replay independent of reference encoder/posterior random draws.
        fresh = MLXRandom.normal(current.shape,
          key: MLXRandom.key(seed &+ UInt64(index) &+ 1)).asType(.float32)
      }
      let next = try step(sample: current,
        velocity: velocity[0..<1,target,0..<columns].asType(.float32),
        sigma: sigmas[index],nextSigma: sigmas[index + 1],
        noiseMultiplier: noiseMultiplier(at:index),noise:fresh,
        onClean: onClean.map { callback in { callback(index + 1, 6, $0) } })
      sample = conditionRows > 0 ? concatenated([condition,next],axis:1) : next
      eval(sample)
      guard all(isFinite(sample)).item(Bool.self) else {
        throw H3CheckpointError.invalid("Image LCM produced non-finite latent values.")
      }
      progress(index + 1,6)
    }
    try Task.checkCancellation()
    return sample
  }
}

/// The first PDD bank row is a base head. All later rows are offsets;
/// a step spanning multiple training intervals uses their dt-weighted mean.
public enum H3ImagePDDHead {
  public static func combine(weight: MLXArray, bias: MLXArray, sigmas: [Float],
    sigma: Float, nextSigma: Float) throws -> (weight: MLXArray, bias: MLXArray) {
    let count = sigmas.count - 1
    guard count > 0, weight.ndim == 3, weight.shape[0] == count,
      bias.shape == [count,weight.shape[1]], sigma.isFinite, nextSigma.isFinite,
      sigma > nextSigma, zip(sigmas,sigmas.dropFirst()).allSatisfy({ $0 > $1 }) else {
      throw H3CheckpointError.invalid("Invalid image PDD head bank or sampling interval.")
    }
    func nearest(_ value: Float) -> Int {
      sigmas.indices.min(by: { abs(sigmas[$0] - value) < abs(sigmas[$1] - value) })!
    }
    let start = min(nearest(sigma),count - 1)
    let stop = max(nearest(nextSigma),start + 1)
    let total = sigmas[start] - sigmas[stop]
    var result = weight[0].asType(.float32)
    var offset = bias[0].asType(.float32)
    for index in max(1,start)..<stop {
      let coefficient = (sigmas[index] - sigmas[index + 1]) / total
      result = result + coefficient * weight[index].asType(.float32)
      offset = offset + coefficient * bias[index].asType(.float32)
    }
    return (result,offset)
  }
}
