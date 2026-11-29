import Foundation
import LTX25Engine
import LTX25MLX
import MLX

/// All coordinates index the normalized FHWC canvas. Origins stay fixed across
/// the eight updates, and a tile always sees the last fully merged canvas.
struct RefineDetailsPlan {
    let geometry: AVGeometry
    let sigmas = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0]
    let tileWidth: Int, tileHeight: Int, tileFrames: Int
    let xOrigins: [Int], yOrigins: [Int], tOrigins: [Int]
    let tiles: [Tile]

    struct Tile {
        let time: Range<Int>, y: Range<Int>, x: Range<Int>
        let weights: [Float]
        var sourcePixels: Range<Int> { time.lowerBound * 8 ..< (time.upperBound - 1) * 8 + 1 }
    }

    init(geometry g: AVGeometry, activationBudget: Int = 16 << 30) throws {
        geometry = g
        let portrait = g.height > g.width
        tileWidth = min(g.latentWidth, portrait ? 18 : 32)
        tileHeight = min(g.latentHeight, portrait ? 32 : 18)
        func admission(_ t: Int, _ h: Int, _ w: Int) throws -> Int {
            let pixels = (t - 1) * 8 + 1
            let c = try AVBlockConfiguration(videoTokens: 2 * t * h * w,
                audioTokens: Int(ceil(Double(pixels) * 25 / g.fps)), textTokens: 1024)
            return try MLXAVBlock.estimatedActivationBytes(configuration: c, perTokenVideo: true)
        }
        // The official whole-clip path uses one causal guide. Long extents or
        // extents outside the admitted workspace use freshly encoded windows.
        let direct = g.frames <= 241 ? try admission(g.latentFrames, tileHeight, tileWidth) : Int.max
        tileFrames = direct <= activationBudget ? g.latentFrames : min(g.latentFrames, 13)
        guard try admission(tileFrames, tileHeight, tileWidth) <= activationBudget else {
            throw BenchmarkError.invalid("A Refine Details working tile exceeds the transformer activation budget.")
        }
        xOrigins = Self.origins(length: g.latentWidth, tile: tileWidth)
        yOrigins = Self.origins(length: g.latentHeight, tile: tileHeight)
        tOrigins = Self.origins(length: g.latentFrames, tile: tileFrames)
        let wx = Self.gaussian(length: tileWidth), wy = Self.gaussian(length: tileHeight)
        let wt = tOrigins.count == 1 ? [Float](repeating: 1, count: tileFrames) : Self.gaussian(length: tileFrames)
        var all: [Tile] = []
        for t in tOrigins {
            var weights: [Float] = []
            for frame in 0..<tileFrames {
                let temporal = t > 0 && frame == 0 ? 0 : wt[frame]
                for row in wy { for col in wx { weights.append(temporal * row * col) } }
            }
            for y in yOrigins {
                for x in xOrigins {
                    all.append(Tile(time: t..<t+tileFrames, y: y..<y+tileHeight, x: x..<x+tileWidth, weights: weights))
                }
            }
        }
        tiles = all
    }

    private static func origins(length: Int, tile: Int) -> [Int] {
        guard tile < length else { return [0] }
        let span = length - tile, stride = max(1, tile - tile / 2)
        let intervals = (span + stride - 1) / stride
        return (0...intervals).map { Int((Double(span * $0) / Double(intervals)).rounded(.toNearestOrEven)) }
    }

    private static func gaussian(length: Int) -> [Float] {
        (0..<length).map {
            let offset = (Double($0) - Double(length - 1) * 0.5) / Double(length)
            return Float(exp(-offset * offset / 0.1))
        }
    }

    func fuse(initial: MLXArray, update: (Int, Tile, MLXArray) throws -> MLXArray) throws -> MLXArray {
        let dims = [geometry.latentFrames, geometry.latentHeight, geometry.latentWidth]
        guard initial.ndim == 4, Array(initial.shape.prefix(3)) == dims, initial.shape[3] > 0,
            initial.dtype == .float32, MLX.isFinite(initial).all().item(Bool.self) else {
            throw BenchmarkError.invalid("The shared Refine Details noise field differs from its canvas.")
        }
        let totals = MLXArray.zeros(dims + [1])
        let weights = tiles.map { MLXArray($0.weights, [tileFrames, tileHeight, tileWidth, 1]) }
        for (index, tile) in tiles.enumerated() {
            totals[tile.time,tile.y,tile.x] = totals[tile.time,tile.y,tile.x] + weights[index]
        }
        guard totals.min().item(Float.self) > 0 else { throw BenchmarkError.invalid("Incomplete Refine Details tile coverage.") }
        var canvas = initial
        for step in 0..<sigmas.count - 1 {
            let sum = MLXArray.zeros(canvas.shape)
            for (index, tile) in tiles.enumerated() {
                try Task.checkCancellation()
                try autoreleasepool {
                    let crop = canvas[tile.time,tile.y,tile.x]
                    let result = try update(step, tile, crop)
                    guard result.shape == crop.shape, result.dtype == .float32, MLX.isFinite(result).all().item(Bool.self) else {
                        throw BenchmarkError.invalid("A Refine Details tile returned an invalid stepped latent.")
                    }
                    sum[tile.time,tile.y,tile.x] = sum[tile.time,tile.y,tile.x] + result * weights[index]
                    eval(sum)
                }
            }
            canvas = sum / totals
            eval(canvas)
            guard MLX.isFinite(canvas).all().item(Bool.self) else { throw BenchmarkError.invalid("Nonfinite Refine Details fusion.") }
        }
        return canvas
    }
}
