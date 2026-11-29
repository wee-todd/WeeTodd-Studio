# H3 → LTX 2.5 finishing benchmark

Studio offers **Bridge draft**, **Three-step refinement**, and **MSR refinement** for a saved native H3 take with complete latents. See the [Studio controls](../../studio/README.md#finish-a-saved-h3-take-in-ltx-25). To run the same stages from the command line, use Xcode with its Metal toolchain, FFmpeg with FFV1/H.264/AAC, and installed checkpoints. From the repository root, build the native workers and their Metal kernels.

```sh
pkg=integrations/weetodd-mlx
swift build --build-system native --package-path "$pkg" -c release --product WeeToddH3MLXWorker -Xcxx -DNDEBUG
swift build --build-system native --package-path "$pkg" -c release --product WeeToddH3LTXFinish -Xcxx -DNDEBUG
bin=$(swift build --build-system native --package-path "$pkg" -c release --show-bin-path)
"$pkg/scripts/build_mlx_metallib.sh" "$bin"
"$bin/WeeToddH3MLXWorker" prepare-ltx-source --input draft/joint-latents/manifest.json \
  --upscaler "$H3_UPSCALER" --video-vae "$H3_VIDEO_VAE" --width 1344 --height 768 --output prepared --rgb
"$bin/WeeToddH3MLXWorker" convert-ltx-latent --input prepared/upscaled.safetensors --model "$BRIDGE_MODEL_DIR" \
  --frames 124 --width 1344 --height 768 --output converted.safetensors
"$bin/WeeToddH3LTXFinish" --preflight refine.json
"$bin/WeeToddH3LTXFinish" refine.json
```

Set the conversion geometry to the actual H3 input. The converter accepts a saved native H3 joint-latent manifest or a normalized H3 safetensors file. The preparation step runs the learned H3 spatial upscale before conversion. The optional `--rgb` writes `prepared/rgb.f32` and `prepared/geometry.json` for the RGB control. The example paths below are relative to the request file. Replace them with your own inputs and an unused output directory.

```json
{
  "mode": "refine",
  "output": "refined-take",
  "latent": "converted.safetensors",
  "sourcePCM": "draft/audio.wav",
  "sourceRecipe": "draft/studio-recipe.json",
  "videoVAE": "models/vae/ltx-2.5-video-vae-conv-bf16.safetensors",
  "audioVAE": "models/vae/ltx-2.5-audio-vae-bf16.safetensors",
  "gemma": "models/text_encoders/gemma4-12b-with-proj-ltx-2.5-q8-paged",
  "transformer": "models/diffusion_models/ltx-2.5-22b-dev-transformer-q8-paged",
  "connector": "models/diffusion_models/ltx-2.5-22b-dev-transformer-q8-paged/pages/fixed.safetensors",
  "distillLoRA": "models/loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
  "ffmpeg": "bin/ffmpeg"
}
```

- **Decode only.** Set `mode` to `decode`. Supply `output`, `latent`, `sourcePCM`, `videoVAE` and `ffmpeg`. The bridge metadata supplies the canvas and both frame counts.
- **Three joint updates.** The refiner encodes the saved positive prompt with LTX Gemma and both connectors. It encodes the original H3 PCM with the LTX audio VAE, zero-pads or trims its temporal tokens to the internal clock, and adds seeded noise to both modalities. It uses deterministic Euler with sigmas `[0.909375,0.725,0.421875,0]`, CFG 1, development Q8 pages, distillation LoRA strength 0.8 and dense MLX attention. The source H3 recipe supplies the seed. Both refined latent streams are saved in `refined.safetensors`. Swift MLX noise, dense attention and Q8 arithmetic differ from the CUDA Spark implementation.
- **Float RGB control.** Set `mode` to `encode-rgb`. Supply `output`, `videoVAE`, `rgb` and `geometry`. The geometry JSON contains numeric `width`, `height`, `frames` and `fps`. The raw input is signed [-1,1] little-endian Float32, FHWC, emitted by the H3 decoder at the target canvas. The encoder repeats the last RGB frame up to the next 8n+1 frame count, encodes the whole volume, and writes normalized `video.safetensors` for either finish mode.

Each visible video keeps the native H3 frame count and 24 fps. The benchmark preserves the source file, writes the matching original PCM interval to `presentation.wav`, keeps an FFV1 video-only intermediate, and muxes H.264/AAC into `render.mp4`. The refined audio latent participates in joint sampling. The presentation soundtrack comes from the original PCM. The input validation accepts the small native H3 audio rounding difference. The output directory is published only on success. Its `receipt.json` records the request, geometry, model settings, elapsed time and peak MLX allocation.

## Refine with a speaker reference

For a dialogue comparison, keep the source take, prompt, seed and PCM fixed. Add this `msr` object to a `refine` request and choose a new output directory. Use a single portrait or frame zero of the original H3 take.

```json
"msr": {
  "adapter": "models/LTX-2.5-Licon-MSR-V2.safetensors",
  "image": "speaker.png",
  "strength": 1.0
}
```

`strength` controls the MSR adapter. The image occupies subject slot one, uses the complete target canvas, and enters self-attention at a negative time position. The worker checks that the reference tokens are unchanged after the three updates. The original H3 speech still supplies the presentation audio. [Licon MSR V2](https://huggingface.co/LiconStudio/LTX-2.5-Multiple-Subject-Reference/tree/aa19b48f845995525d8ace60cdc89b842e951ce6)

To test learned upscaling, prepare a second reference and submit the same MSR request with just the image path and output directory changed.

```sh
swift build --build-system native --package-path "$pkg" -c release --product WeeToddRelayVSR -Xcxx -DNDEBUG
"$bin/WeeToddRelayVSR" image speaker.png speaker-relay2x.png --models "$RELAYVSR_MODEL_DIR"
```

The PNG is twice the input dimensions. MSR fits it onto the same conditioning canvas as the original. The reference preparation uses four [RelayVSR](../../integrations/weetodd-mlx/RELAYVSR.md) steps with seed 42 and detail gain 1. The video keeps its saved H3 seed.

The [JR adapter and timing contract](https://github.com/Goldlionren/ComfyUI_JR_MiniMaxH3Node/blob/cf8a27ac1b2a433c80a825e35dedde676e91122b/utils/h3_ltx_bridge.py) retains the source timeline. The [Spark checkpoint configuration](https://github.com/NVlabs/Sana/blob/144085566a866f9784f3798d4c8d1603f3adbccf/models/minimax_h3/Sol-H3-Spark/configs/checkpoints.json) identifies the original development transformer and rank-450 distillation adapter.

## Detail adapters on a saved H3 take

To run CQ Enhancer V2 during the three-step development-model finish, add the following field
to a `refine` request. It works with or without the existing `msr` portrait field.

```json
"cq": {
  "adapter": "models/ltx2.5-CQ-enhancer-lora-V2.safetensors",
  "strength": 0.5
}
```

The worker verifies the video V2 checkpoint, appends the clean converted H3 video as a
frame-aligned guide, and applies CQ in all three updates. With MSR enabled, the target
attends to both the video guide and the portrait. The receipt records their token counts
and checks that both guides remain frozen. This Studio recipe uses the saved H3 cadence,
prompt and seed. The publisher’s standalone V2 example uses CQ at 1.0, the distillation
adapter at 0.5, eight Euler ancestral updates, empty text and a 30 fps input setting.
Studio integrates CQ into its three-step dialogue finish so the original performance and
MSR control can be compared at 24 fps. [CQ Enhancer V2 workflow](https://huggingface.co/CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs/tree/069f17ab28a04acb556063e9c6fa055440bade9d/Workflow)

To try Lightricks Refine Details independently, submit a second request with
`mode` set to `refine-details`. Use the preceding finish’s `refined.safetensors` as
`latent` or the normalized `converted.safetensors` for a bridge draft. Set
`detailAdapter` to the published `ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors`,
`transformer` to the **distilled** LTX-2.5 Q8 page directory, and `connector` to its
`pages/fixed.safetensors`. Supply the original `sourceRecipe` and `sourcePCM`, the video VAE,
Gemma, FFmpeg and a new output directory. The soundtrack comes directly from the H3 recording. Leave CQ, MSR and the development-model
distillation adapter out of this second request. The source video latent already contains
the first finish. Run `WeeToddH3LTXFinish --preflight` on each request before rendering.
[Lightricks Refine Details](https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Refine-Details/tree/92ff73686c0d6c69a7202caad7e22d1aaa309b9d)
