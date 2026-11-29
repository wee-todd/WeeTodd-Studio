import Foundation
import LTX25MLX
import MLX

/// A latent starting mid-shot includes earlier causal history. A new model
/// window must encode its own first frame. Decode once, then reread only the
/// 97-frame spans required by the temporal plan, after decoder weights release.
func refineDetailsGuides(guide: MLXArray, plan: RefineDetailsPlan, settings s: Settings, scratch: URL) throws -> [Int: MLXArray] {
    guard plan.tOrigins.count > 1 else { return [0: guide] }
    let rgb = scratch.appendingPathComponent("refine-details-source.rgb24")
    guard FileManager.default.createFile(atPath: rgb.path, contents: nil) else {
        throw BenchmarkError.invalid("Cannot create the temporal guide RGB spool.")
    }
    defer { try? FileManager.default.removeItem(at: rgb) }
    try autoreleasepool {
        let file = try FileHandle(forWritingTo: rgb)
        defer { try? file.close() }
        var lastVisible: Data?, written = 0
        let decoder = try MLXVideoDecoder(checkpoint: s.videoVAE)
        try decoder.decodeRGB8(latent: guide.transposed(3,0,1,2).expandedDimensions(axis: 0), configuration: s.decodeConfig) { index, data in
            guard index == written, data.count == s.width * s.height * 3 else {
                throw BenchmarkError.invalid("Out-of-order source frames during temporal guide preparation.")
            }
            if index < s.frames { lastVisible = data }
            guard let lastVisible else { throw BenchmarkError.invalid("Missing first source frame.") }
            try file.write(contentsOf: lastVisible)
            written += 1
        }
        guard written == s.geometry.frames else { throw BenchmarkError.invalid("Incomplete temporal guide RGB spool.") }
    }
    let frames = (plan.tileFrames - 1) * 8 + 1
    let frameBytes = s.width * s.height * 3
    let file = try FileHandle(forReadingFrom: rgb)
    defer { try? file.close() }
    let encoder = try MLXVideoEncoder(checkpoint: s.videoVAE)
    var windows: [Int: MLXArray] = [:]
    for origin in plan.tOrigins {
        try Task.checkCancellation()
        let values = try autoreleasepool {
            try file.seek(toOffset: UInt64(origin * 8 * frameBytes))
            guard let bytes = try file.read(upToCount: frames * frameBytes), bytes.count == frames * frameBytes else {
                throw BenchmarkError.invalid("Incomplete RGB source window for Refine Details.")
            }
            let pixels = MLXArray(bytes, [frames, s.height, s.width, 3], type: UInt8.self).asType(.float32) / 127.5 - 1
            let value = try encoder.encode(pixels, maximumOwnedBufferBytes: s.rgbBudget)
            guard value.shape == [plan.tileFrames, s.geometry.latentHeight, s.geometry.latentWidth, 128] else {
                throw BenchmarkError.invalid("Causal Refine Details source window has the wrong normalized geometry.")
            }
            eval(value)
            return value
        }
        windows[origin] = values
        try event("refine_details_causal_guide", ["latent_start": origin, "source_frame_start": origin * 8, "frames": frames])
    }
    return windows
}
