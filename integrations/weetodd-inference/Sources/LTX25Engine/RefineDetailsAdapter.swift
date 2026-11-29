import AdapterRuntime
import TensorIO

extension LTXAdapterCompatibility {
    /// The released IC-LoRA has the same projection sizes as Ingredients and
    /// distinct reference metadata. Its task path additionally verifies the
    /// publisher's full-file digest before accepting the video guide.
    public static func refineDetailsPlan(file: SafeTensorFile, strength: Float) throws -> LoRAPlan {
        guard file.fileByteCount == 1_308_787_534, file.metadata["model_version"] == "2.5",
            file.metadata["reference_downscale_factor"] == "1", file.metadata["reference_kind"] == "image_frames",
            file.metadata["negative_position_gap"] == "1.0", file.tensors.count == 960,
            file.tensors.values.allSatisfy({ $0.dtype == "BF16" }) else {
            throw LTXError.invalid("Expected the released LTX 2.5 Refine Details IC-LoRA header and complete BF16 factors.")
        }
        let plan = try LoRAPlan(file: file, strength: strength, targetShapes: targetShapes, normalize: normalize)
        let names = ["attn1.to_k", "attn1.to_q", "attn1.to_v", "attn1.to_out",
            "attn2.to_k", "attn2.to_q", "attn2.to_v", "attn2.to_out", "ff.proj_in", "ff.proj_out"]
        let expected = Set((0..<48).flatMap { block in names.map { "transformer_blocks.\(block).\($0)" } })
        guard Set(plan.pairs.map(\.target)) == expected, plan.pairs.allSatisfy({ $0.rank == 128 }) else {
            throw LTXError.invalid("Refine Details requires rank 128 on all 480 trained video projections.")
        }
        return plan
    }
}
