# WeeTodd Image Studio

WeeTodd Image Studio is a standalone Apple Silicon app for making H3 stills through a local conversation. A project keeps its turns, original references, image takes and generation settings together. The app runs offline after the model library is installed.

## Install and make an image

1. Download the Apple Silicon ZIP and verify its SHA-256 against the checksum on the [Image Studio release](https://github.com/wee-todd/WeeTodd-Studio/releases/tag/image-studio-v0.2.1). Unzip it and move **WeeTodd Image Studio.app** to Applications. The release is ad-hoc signed and has no Apple notarization. If macOS blocks launch, review the download and use the app-specific **Open Anyway** control in System Settings → Privacy & Security.
2. Open the app and choose your **ai-models** root in Model Library. An existing library can be used in place. A fresh installation needs the [pinned support models](../scripts/h3_image_models/SUPPORT.md) and the [calibrated H3 transformer](../scripts/h3_image_models/README.md). Model weights are installed separately under their publishers’ terms.
3. Create a project. Use **File → Rename Project…** or the toolbar pencil to change its title. Ask a question to chat, or try “Generate a phone photo of a cobalt ceramic cup on a wet café table, window light catching one bead of water.” Use **File → New Chat** (⌘N) to start a separate conversation inside that project. Each chat keeps its draft, references, canvas, and history. Select a chat beneath the project name to return to it.
4. For an edit, use **+** in **References** or drop image files there. The project keeps every upload. Select up to four pictures for a turn, arrange them in order, and describe each one’s role. For example, use the first for the subject and the second for clothing. The local Qwen3.5-4B chat director sees the attached pictures in order and reads your role descriptions. For an image question, attach the picture and ask about it. For a saved generation or reference, open its thumbnail and choose **Discuss in chat**. For a render, the separate H3 Plato encoder processes the original pixels in that same order. Each finished take saves its expanded prompt, seed, reference digests and encoder receipt alongside the image master.

Open the canvas control beside the composer to choose an aspect ratio and a target in 0.1-megapixel increments. The width × height readout shows the actual 32-pixel-aligned dimensions. Switching ratios keeps the target within the new ratio’s range. **Max** sets the long edge to 16,384 pixels. The initial default is 768 × 768. Set the canvas, seed and master format for new chats in Settings.

**Native H3** denoises at the displayed dimensions and uses the Ostris VAE. **RelayVSR upscale** shows the smaller native canvas and the final output size. It uses the learned 2× finish through an 8,192-pixel long edge and 4× above that. Install the matching FlashVSR and Wan weights in the [RelayVSR model layout](../integrations/weetodd-mlx/RELAYVSR.md). Check the displayed H3 source size when selecting RelayVSR. A small source can lose the subject before upscaling. For example, a 640 × 480 output starts from 320 × 256, while a 1,536 × 1,536 output starts from 768 × 768. Very large native images take more memory and compute. The 16,384-pixel edge exceeds WebP’s format limit, so Image Studio keeps that master as PNG.

Use **Save As** on a finished take for PNG, JPEG or WebP. Settings offers quality-100 WebP, lossless WebP and original PNG for future take masters. A PNG exported from a lossy master preserves the available decoded pixels. Select a lossless master before rendering when original pixel fidelity matters.

Seed, canvas and references are resolved by the app. The assistant can reply or request one still render.

### How prompt enhancement works

Open **Help → H3 Image Director Guide** for the offline field guide, including reference edits, typography, photographic framing, and ways to inspect a result. [Read the guide](H3-Image-Director-Guide.md).

The director uses H3-specific instructions for text-to-image and reference edits. For text-to-image, its instructions include two short examples developed from the actual [MiniMax H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE) teacher. For a photographic scene or multi-picture composition, the same local 4B model can make a second pass over the caption to develop physical placement, camera direction, materials and light. Simple graphics stay concise. For a narrowly scoped reference edit, the director describes the receiving object, its finished appearance, and the details to keep. For a lettering change it reads the affected line when visible and writes out the finished line. The worker checks reference labels before accepting a render proposal. Open the prompt on the generation card to read, copy or save the full text that went to the H3 encoder. The conversation displays the director’s summary. When two attempts recognize a render but fail to return a usable structured prompt, the same 4B model gets a plain-caption pass. The app validates that caption and serializes it in Swift. If a complete standalone brief still requires the original wording, the director tells you. A revision that depends on earlier turns requires a complete grounded prompt.

The 4B model embeds these instructions with its existing input embedding table. The 27B teacher runs during development only. The learned adapter used during image encoding is the [H3 Plato text-and-vision key](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/main/qwen3.5). The director's current prompt enhancement uses in-context examples. The [director guide](../integrations/h3-image-chat/README.md) describes the separate training path for an action or prompt-writing LoRA.

### Chat cards and project library

The card in the conversation shows a color draft after each of the six H3 sampling steps. In RelayVSR mode it shows the decoded native image during upscaling. Click a finished image on its card for a larger preview and export controls. **Generate again** opens the exact H3 prompt, ordered pictures, seed, canvas and master format from that take. Edit them or choose **Load settings → From global settings**, then generate a new take. The original remains in its chat.

The right-hand library covers the entire project. Each section shows its item count when collapsed.

- **References** holds the original pictures. Click a thumbnail to inspect it or use its corner control to attach or detach it from the current chat.
- **Generations** takes you directly to the corresponding card in the chat where the image was made.
- **Saved prompts** keeps bookmarked draft and generation prompts. Click an entry to insert it into the current draft.

In Settings, choose whether to ask about embedding preparation on upload, always prepare on upload, or wait until generation. The menu on an individual reference also offers **Create embedding**. The prepared file under the project’s `ReferenceEmbeddings` folder stores the H3 Plato 4B vision features as SafeTensors. A compatible entry can be reused across prompts and picture positions. H3 still uses the original picture for VAE conditioning. Keep original files when moving the project.

## Model and memory

Text-only chat uses the quantized Qwen3.5-4B donor with its Qwen chat template. With pictures attached, the director uses the donor’s visual encoder for conversation. Image encoding reopens the same installed donor and applies the H3-specific learned key. The encoder validates the donor and key digests, applies 121 text LoRA pairs and, for each reference, 98 vision LoRA pairs. It projects the result into H3 conditioning and exits. The Swift harness continues to own the job and receive progress while Qwen is unloaded.

The renderer performs six LCM evaluations with streamed transformer weights and the Ostris H3 Image VAE. The original Unsloth UD-Q4_K_XL GGUF is 13.61 GB. This renderer reads a 40.23 GB BF16 representation of its decoded values, including calibrated columns in two block-24 projections. Allow space for the installed representation plus the donor, key and VAE. Local preparation needs additional space for the source files. The disk sizes describe storage. Render memory depends on the canvas and number of references.

### Visual chat memory

On an M3 Ultra the director answered a visual question from one 320 × 320 picture at a worker peak of **4.11 GB**. With four 320 × 320 pictures the peak was **4.66 GB**. These are process physical-footprint high-water marks in decimal GB. They measure visual chat only. The 4 GB target is approximate, and a four-picture turn exceeded it. The app stages visual chat and H3 generation in separate workers.

### Keeping the chat model resident

In a 768 × 768 qualification on an M3 Ultra with 256 GiB of unified memory, the same text-only still was rendered three times with seed 42. The frozen prompt, conditioning, transformer, VAE and image bytes matched. Samples are the sum of live worker physical footprints polled about every 50 ms, in decimal GB. They exclude the app window, macOS and other applications.

| Qwen state during diffusion | Sampled render peak | Render wall time |
| --- | --- | --- |
| Unloaded (shipping default) | 1.92 GB | 32.36 s |
| Model and conversation cache retained after a reply | 4.45 GB | 33.46 s |
| Second chat launched while H3 sampled | 5.20 GB | 30.88 s |

The default whole turn peaked at 3.37 GB during planning. With Qwen kept ready, its footprint during diffusion settled around 2.60 GB. The actively replying case peaked during loading and prompt processing, then reached 4.72 GB while generating tokens. The staged renderer’s own kernel-recorded high-water mark was 2.19 GB. These measurements cover one run per condition. Actual entry-level Mac hardware and simultaneous 4K execution require separate qualification.

## Collect training examples

In Settings enable **Record training examples on this Mac** before sending a test turn. Review a captured turn, choose the desired action and edit the reply or generation prompt. Export reviewed examples as JSONL for supervised fine-tuning. Each row includes the system prompt, conversation context and reviewed assistant action. The export includes the reference descriptions the tester typed and any image details in reviewed responses. It is a text-only action dataset. It cannot reproduce a vision answer from pixels without a separately paired image dataset. Original photos, generated image files, file paths assigned by the app, and unreviewed turns are excluded as separate data. Clearing the local collection leaves ordinary project history available. There is no automatic upload or online training.

## Build from source

On Apple Silicon with the repository’s full Xcode and Metal toolchain installed, run the following from the repository root. Choose a new output path for each build.

```sh
python3 scripts/build_image_studio.py --output "$PWD/dist/WeeTodd Image Studio.app" --signing-identity -
```

The bundle includes the native chat worker, learned encoder, H3 renderer, RelayVSR worker and their matching Metal libraries. The packaged app can reuse an existing library without installing Python or Xcode on the inference machine.
