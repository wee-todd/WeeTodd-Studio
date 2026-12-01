import Foundation
struct H3PlatoImageTokens {
    let plan: H3QwenRequest
    let ids: [Int32]
    let selected: [Int]
    let positions: [[Int32]]

    init(prompt: String, grids: [H3QwenRequest.Grid], targetURL: URL, donorURL: URL) throws {
        let target = try H3QwenTokenizer(url:targetURL,usePublishedSplit:true)
        let native = try H3QwenRequest.keyframes(prompt:prompt,grids:grids,tokenizer:target,imageModel:true)
        plan = native
        let donor = try H3PlatoKeyEncoder.donorTokenizer(Data(contentsOf: donorURL))
        var donorIDs = [Int32](), last = [Int](), donorTags = [Int32](), ranges = [Range<Int>]()
        for (n,grid) in grids.enumerated() {
            let label = "Picture \(n+1): "
            let labelIDs = try donor.encode(label)
            guard labelIDs.count == (try target.encode(label)).count else { throw H3CheckpointError.invalid("Picture label token boundaries differ") }
            for id in labelIDs { last.append(donorIDs.count);donorIDs.append(id);donorTags.append(1) }
            let lower = donorIDs.count
            let pads = (grid.height / 2) * (grid.width / 2)
            for id in [Int32(248053)] + [Int32](repeating:248056,count:pads) + [248054] {
                last.append(donorIDs.count);donorIDs.append(id);donorTags.append(0)
            }
            ranges.append(lower..<donorIDs.count)
        }
        let targetText = try target.encode(prompt)
        for piece in try target.individualPieces(targetText) {
            let ids = try donor.encode(piece)
            let part = ids.isEmpty ? try donor.encode(" ") : ids
            donorIDs.append(contentsOf:part)
            donorTags.append(contentsOf:repeatElement(1,count:part.count))
            last.append(donorIDs.count-1)
        }
        guard last.count == native.tokenIDs.count, last.map({donorTags[$0]}) == native.tags else { throw H3CheckpointError.invalid("Projection row map differs from native") }
        let layout = H3QwenRequest(tokenIDs:donorIDs,tags:donorTags,visualRanges:ranges)
        positions = try H3QwenMRoPE.positions(request:layout,grids:grids,maximumRows:H3QwenRequest.maximumImageTokenRows)
        ids=donorIDs; selected=last
    }
}
