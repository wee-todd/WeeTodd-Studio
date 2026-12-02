import CoreImage
import Foundation
import ImageIO
import MLXLMCommon

/// Bounded upright thumbnails for the unadapted Qwen3.5 image tower. Picture labels
/// travel in the same order as the processor's patch grids on every director pass.
struct DirectorVision {
    let images: [UserInput.Image]

    init(urls: [URL], referenceCount: Int) throws {
        guard urls.isEmpty || (urls.count == referenceCount && urls.count <= 4) else {
            throw ChatError("Attach up to four photos in their requested picture order.")
        }
        images = try urls.enumerated().map { index, url in
            try Task.checkCancellation()
            guard url.isFileURL else { throw ChatError("Choose a local reference photo.") }
            let info = try url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard info.isRegularFile == true, (1...1_073_741_824).contains(info.fileSize ?? 0),
                  let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
                  CGImageSourceGetCount(source) == 1,
                  let still = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: 1024,
                    kCGImageSourceShouldCacheImmediately: true
                  ] as CFDictionary) else {
                throw ChatError("Cannot read Picture \(index + 1) as a single still image.")
            }
            let image = CIImage(cgImage: still)
            // Keep a complete narrow panorama or tiny photo when one axis falls below
            // the Qwen processor's minimum 32-pixel spatial merge.
            let extent = CGRect(x: 0, y: 0, width: max(still.width, 32), height: max(still.height, 32))
            let placed = image.transformed(by: .init(translationX: (extent.width - image.extent.width) / 2,
                y: (extent.height - image.extent.height) / 2))
            return .ciImage(placed.composited(over: CIImage(color: .gray).cropped(to: extent)))
        }
    }

    func prepare(messages: [MLXLMCommon.Message], processor: any UserInputProcessor) async throws -> LMInput {
        guard !images.isEmpty, let last = messages.last, last["role"] as? String == "user",
              let text = last["content"] as? String else { throw ChatError("Attach pictures to the current user message.") }
        var parts = [[String: String]]()
        for index in images.indices {
            parts.append(["type": "text", "text": "<Picture \(index + 1)>\n"])
            parts.append(["type": "image"])
        }
        parts.append(["type": "text", "text": "\n" + text])
        var chat = messages
        chat[chat.count - 1]["content"] = parts
        var input = UserInput(messages: chat, images: images, additionalContext: ["enable_thinking": false])
        // A merged visual token covers 32 × 32 pixels. Bound the total image attention
        // workload across pictures while keeping single-photo detail.
        let perPicture = min(256, 512 / images.count)
        input.processing = .init(minPixels: 65_536, maxPixels: perPicture * 32 * 32)
        let prepared = try await processor.prepare(input: input)
        guard let grids = prepared.image?.frames, grids.count == images.count,
              grids.allSatisfy({ $0.t == 1 && $0.product > 0 && $0.product / 4 <= perPicture }) else {
            throw ChatError("The Qwen vision processor could not prepare all the attached photos within its pixel budget.")
        }
        return prepared
    }
}
