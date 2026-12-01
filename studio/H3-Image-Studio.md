# WeeTodd Image Studio

WeeTodd Image Studio is a standalone Apple Silicon app for making H3 stills through a local conversation. A project keeps its turns, original references, image takes and generation settings together. The app runs offline after the model library is installed.

## Install and make an image

1. Download the Apple Silicon ZIP and verify its SHA-256 against the checksum on the [Image Studio release](https://github.com/wee-todd/WeeTodd-Studio/releases/tag/image-studio-v0.1.0). Unzip it and move **WeeTodd Image Studio.app** to Applications. The release is ad-hoc signed and has no Apple notarization. If macOS blocks launch, review the download and use the app-specific **Open Anyway** control in System Settings → Privacy & Security.
2. Open the app and choose your **ai-models** root in Model Library. An existing library can be used in place. A fresh installation needs the [pinned support models](../scripts/h3_image_models/SUPPORT.md) and the [calibrated H3 transformer](../scripts/h3_image_models/README.md). Model weights are installed separately under their publishers’ terms.
3. Create a project. Ask a question to chat, or try “Generate a phone photo of a cobalt ceramic cup on a wet café table, window light catching one bead of water.” Choose a canvas and enter a seed for repeatable noise.
4. For an edit, attach up to four pictures and describe each one’s role. For example, use the first for the subject and the second for clothing. The chat model reads these descriptions. The learned H3 vision encoder processes the actual image pixels in attachment order. Each finished take saves its expanded prompt, seed, reference digests and encoder receipt alongside a quality-100 WebP.

The default canvas is 768 × 768. Other controls offer 576 × 1024, 1024 × 576 and 1024 × 1024. Use **Save As** on a finished take for PNG, JPEG or WebP. Settings offers quality-100 WebP, lossless WebP and original PNG for future take masters. A PNG exported from a lossy master preserves the available decoded pixels. Select a lossless master before rendering when original pixel fidelity matters.

Seed, canvas and references are resolved by the app. The assistant can reply or request one still render.

### How prompt enhancement works

The director uses H3-specific instructions for text-to-image and reference edits. For text-to-image, its instructions include two short examples developed from the actual [MiniMax H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE) teacher. For edits, it assigns ordered picture roles and describes the changes and the parts to keep. The worker checks reference labels before accepting a render proposal. You can inspect the final prompt in the take. When two attempts recognize a render but fail to return a usable structured prompt, the same 4B model gets a plain-caption pass. The app validates that caption and serializes it in Swift. If a complete standalone brief still requires the original wording, the director tells you. A revision that depends on earlier turns requires a complete grounded prompt.

The 4B model embeds these instructions with its existing input embedding table. The 27B teacher runs during development only. The learned adapter used during image encoding is the [H3 Plato text-and-vision key](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3.5). The director's current prompt enhancement uses in-context examples. The [director guide](../integrations/h3-image-chat/README.md) describes the separate training path for an action or prompt-writing LoRA.

## Model and memory

Chat uses the quantized Qwen3.5-4B donor with its Qwen chat template. Image encoding reopens the same installed donor and applies the H3-specific learned key. The encoder validates the donor and key digests, applies 121 text LoRA pairs and, for each reference, 98 vision LoRA pairs. It projects the result into H3 conditioning and exits. The Swift harness continues to own the job and receive progress while Qwen is unloaded.

The renderer performs six LCM evaluations with streamed transformer weights and the Ostris H3 Image VAE. The original Unsloth UD-Q4_K_XL GGUF is 13.61 GB. This renderer reads a 40.23 GB BF16 representation of its decoded values, including calibrated columns in two block-24 projections. Allow space for the installed representation plus the donor, key and VAE. Local preparation needs additional space for the source files. The disk sizes describe storage. Render memory depends on the canvas and number of references.

### Keeping the chat model resident

In a 768 × 768 qualification on an M3 Ultra with 256 GiB of unified memory, the same text-only still was rendered three times with seed 42. The frozen prompt, conditioning, transformer, VAE and image bytes matched. Samples are the sum of live worker physical footprints polled about every 50 ms, in decimal GB. They exclude the app window, macOS and other applications.

| Qwen state during diffusion | Sampled render peak | Render wall time |
| --- | --- | --- |
| Unloaded (shipping default) | 1.92 GB | 32.36 s |
| Model and conversation cache retained after a reply | 4.45 GB | 33.46 s |
| Second chat launched while H3 sampled | 5.20 GB | 30.88 s |

The default whole turn peaked at 3.37 GB during planning. With Qwen kept ready, its footprint during diffusion settled around 2.60 GB. The actively replying case peaked during loading and prompt processing, then reached 4.72 GB while generating tokens. The staged renderer’s own kernel-recorded high-water mark was 2.19 GB. These measurements cover one run per condition. Actual entry-level Mac hardware and simultaneous 4K execution require separate qualification.

## Collect training examples

In Settings enable **Record training examples on this Mac** before sending a test turn. Review a captured turn, choose the desired action and edit the reply or generation prompt. Export reviewed examples as JSONL for supervised fine-tuning. Each row includes the system prompt, conversation context and reviewed assistant action. The export includes the reference descriptions the tester typed. Original photos, generated image files, file paths assigned by the app, and unreviewed turns are excluded as separate data. Clearing the local collection leaves ordinary project history available. There is no automatic upload or online training.

## Build from source

On Apple Silicon with the repository’s full Xcode and Metal toolchain installed, run the following from the repository root. Choose a new output path for each build.

```sh
python3 scripts/build_image_studio.py --output "$PWD/dist/WeeTodd Image Studio.app" --signing-identity -
```

The bundle includes the native chat worker, learned encoder, H3 renderer and their matching Metal libraries. The packaged app can reuse an existing library without installing Python or Xcode on the inference machine.
