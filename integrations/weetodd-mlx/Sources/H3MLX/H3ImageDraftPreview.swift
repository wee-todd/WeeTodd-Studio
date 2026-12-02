import Foundation
import MLX

/// A small display transform measured from the selected image VAE before loading the DiT.
/// Only the 25 RGB coefficients survive into sampling. They never enter the sampler.
struct H3ImageDraftPreview {
  let transform: MLXArray
  let bias: MLXArray

  init(checkpoint: URL) throws {
    // 64 orthogonal Walsh swatches estimate the mean and each channel's color response
    // in a single VAE pass. Average the center of each swatch to exclude its border.
    let count = 64, side = 8, cell = 4
    var signs = [Float]()
    for i in 0..<count {
      for c in 1...24 {
        signs.append((i & c).nonzeroBitCount.isMultiple(of: 2) ? 1 : -1)
      }
    }
    let samples = MLXArray(signs, [count, 24])
    let latent = broadcast(samples.reshaped([side, 1, side, 1, 24]),
      to: [side, cell, side, cell, 24]).reshaped([1, 1, side * cell, side * cell, 24])
    let decoded = try H3NativeImageVAE.decode(latent: latent, checkpoint: checkpoint)
    let pixels = try H3LatentCodec.videoPixelsUnitRGB(decoded)
      .reshaped([side, cell * 16, side, cell * 16, 3])
    let colors = pixels[0..<side, 16..<48, 0..<side, 16..<48, 0..<3]
      .mean(axes: [1, 3]).reshaped([count, 3])
    transform = matmul(samples.T, colors) / Float(count)
    bias = colors.mean(axis: 0)
    eval(transform, bias)
  }

  func png(cleanRows: MLXArray, geometry: H3Geometry) throws -> Data {
    let h = geometry.height / 16, w = geometry.width / 16
    // Project in packed order before unpacking: the large canvas stays on the GPU.
    let colors = matmul(cleanRows.reshaped([h / 2, w / 2, 24, 4]).transposed(0, 1, 3, 2),
      transform) + bias
    let grid = colors.reshaped([h / 2, w / 2, 2, 2, 3]).transposed(0, 2, 1, 3, 4)
      .reshaped([h, w, 3])
    let scale = min(1, 256 / Double(max(w, h)))
    let width = max(1, Int((Double(w) * scale).rounded()))
    let height = max(1, Int((Double(h) * scale).rounded()))
    func centers(_ source: Int, _ dest: Int) -> MLXArray {
      MLXArray((0..<dest).map { Int32((2 * $0 + 1) * source / (2 * dest)) })
    }
    let small = grid.take(centers(h, height), axis: 0).take(centers(w, width), axis: 1)
    let rgb = (clip(small, min: 0, max: 1) * Float(255) + Float(0.5)).asType(.uint8)
    return try H3ImageOutput.png(rgb: rgb.asData(access: .copy).data, width: width, height: height)
  }
}
