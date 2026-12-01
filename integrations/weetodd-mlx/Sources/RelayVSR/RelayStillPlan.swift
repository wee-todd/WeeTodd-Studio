import Foundation
import InferenceContracts

/// Each core has an overlapping source margin. Bounds and centers are integral
/// on the learned pixel grid, including the last tile of a row or column.
struct RelayStillPlan {
  struct Axis {
    let origin: Int
    let count: Int
    let core: Range<Int>
  }
  let tiles: [(x: Axis, y: Axis)]
  let tileGeometry: RelayGeometry
  let cropX: Int, cropY: Int
  let width: Int, height: Int
  let margin: Int

  init(source: RelayGeometry, width: Int?, height: Int?) throws {
    guard (width == nil) == (height == nil) else { throw RelayVSRError.invalid("Supply both output dimensions.") }
    self.width = width ?? source.outputWidth
    self.height = height ?? source.outputHeight
    guard (1...source.outputWidth).contains(self.width), (1...source.outputHeight).contains(self.height) else {
      throw RelayVSRError.invalid("The requested crop exceeds the learned RelayVSR raster.")
    }
    cropX = (source.outputWidth - self.width) / 2
    cropY = (source.outputHeight - self.height) / 2
    // The older reference-image route uses its original whole-image geometry.
    // Image Studio bounds each reconstruction to 1024 learned pixels per side.
    let limit = width == nil ? max(source.width, source.height) : 1024 / source.scale.rawValue
    let margin = width == nil ? 0 : 128 / source.scale.rawValue
    self.margin = margin
    let columns = Self.axis(extent: source.width, limit: limit, margin: margin)
    let rows = Self.axis(extent: source.height, limit: limit, margin: margin)
    tiles = rows.flatMap { row in columns.map { ($0, row) } }
    tileGeometry = try RelayGeometry(width: columns[0].count, height: rows[0].count, scale: source.scale)
  }

  private static func axis(extent: Int, limit: Int, margin: Int) -> [Axis] {
    guard extent > limit else { return [Axis(origin: 0, count: extent, core: 0..<extent)] }
    let stride = limit - 2 * margin
    let count = (extent - 2 * margin + stride - 1) / stride
    // Shift whole tiles against the far edge. Split between neighboring
    // tile centers to maximize usable context on both sides of every seam.
    let origins = (0..<count).map { min($0 * stride, extent - limit) }
    return origins.indices.map { i in
      let lo = i == 0 ? 0 : (origins[i - 1] + limit + origins[i]) / 2
      let hi = i + 1 == count ? extent : (origins[i] + limit + origins[i + 1]) / 2
      return Axis(origin: origins[i], count: limit, core: lo..<hi)
    }
  }

  func copyCore(_ pixels: Data, tile index: Int, into destination: inout Data) {
    let tile = tiles[index], factor = tileGeometry.scale.rawValue
    let x0 = max(tile.x.core.lowerBound * factor, cropX)
    let x1 = min(tile.x.core.upperBound * factor, cropX + width)
    let y0 = max(tile.y.core.lowerBound * factor, cropY)
    let y1 = min(tile.y.core.upperBound * factor, cropY + height)
    guard x0 < x1, y0 < y1 else { return }
    pixels.withUnsafeBytes { source in
      destination.withUnsafeMutableBytes { target in
        for y in y0..<y1 {
          let src = ((y - tile.y.origin * factor) * tileGeometry.outputWidth + x0 - tile.x.origin * factor) * 3
          let dst = ((y - cropY) * width + x0 - cropX) * 3
          target.baseAddress!.advanced(by: dst).copyMemory(from: source.baseAddress!.advanced(by: src), byteCount: (x1 - x0) * 3)
        }
      }
    }
  }
}
