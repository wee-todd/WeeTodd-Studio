# WeeTodd Studio implementation status

## December 2 standalone H3 Image Studio

The dedicated image assistant uses one installed 4-bit Qwen3.5-4B donor for text chat, visual questions about attached pictures, and learned H3 reference encoding. Swift workers stage the calibrated Unsloth transformer and Ostris image VAE. Projects group independent chats with their own drafts, image takes and reference roles. The canvas pairs aspect ratio and megapixels with a choice of native H3 or learned RelayVSR finishing. Generation cards in chat show each H3 sampling step, offer a larger image viewer and support editable reruns. The project library indexes references, generations and saved prompts across chats. Project-local H3 Plato vision embeddings can be prepared on upload or during encoding and reused across prompts. Action-training export remains opt-in. [Image Studio](studio/H3-Image-Studio.md)

## November 30 project media review

Studio opens existing project documents into a local project browser with a searchable media list, approved photo references and source-video playback. Review positions and loop ranges are saved separately for each document and take. [Projects and media](studio/README.md#projects-and-media)

## November 29 optional RelayVSR delivery for 768p CQ dialogue

The saved H3 finish sheet offers native RelayVSR 2× and 4× after the 768p CQ-only
three-step finish. Delivery defaults to **Off**. Selecting either scale uses CQ at 0.5,
preflights the selected checkpoints and target dimensions, and feeds the completed lossless
CQ frames and dialogue to the movie upscaler. The version and asset describe the delivered
raster. The delivery receipt records its CQ parent, scale, settings and verified audio digest.
[Saved-take instructions](studio/README.md#finish-a-saved-h3-take-in-ltx-25)

## November 29 optional detail LoRAs for H3 dialogue

The saved-take LTX sheet offers two independent detail controls. CQ Enhancer V2 conditions
the existing three-step finish on the complete converted H3 video. MSR can add the
speaker’s portrait to the same pass. Lightricks Refine Details takes a completed video
latent and runs eight Euler updates on the distilled LTX 2.5 model. Each update blends
overlapping tiles on one shared canvas. It can follow a bridge draft or a refinement.
The source H3 soundtrack supplies the delivered dialogue in every mode.
[Studio controls](studio/README.md#finish-a-saved-h3-take-in-ltx-25) · [Worker recipes](benchmarks/h3_ltx_bridge/README.md#detail-adapters-on-a-saved-h3-take)

On the 124-frame blue-cup take at seed 42817, adding CQ at 0.5 to RelayVSR + MSR 0.5
raised mean time-matched SFace cosine from **0.8510 to 0.9290**. Mouth opening followed
the original performance more closely during the line (correlation **0.783 to 0.963**).
Fixed-portrait cosine fell from 0.7559 to 0.7481 and eye/brow gradient energy fell 22%.
Direct finishing took **677.4 s** with CQ and **287.6 s** for the control, on a 256 GiB M3 Ultra.
The CQ process peaked at **19.43 GiB** of physical footprint. Reopening the saved Studio
take in an isolated signed release reproduced all 124 decoded frames, compressed video and
audio streams, and all 165,333 stereo PCM sample pairs. That full job took **692.3 s**
including reference preparation, spatial upscale and conversion.

Applying Refine Details to the completed control took another **1,739.7 s**, or
**2,027.3 s** including the control. The detail process peaked at **10.90 GiB**. Across
the same frames it gave 0.7524 fixed-portrait cosine, 0.8401 time-matched cosine and
0.828 mouth correlation. High-frequency edge energy (face Laplacian RMS) increased
14.5%. At 3.17 s both the control and Refine Details show a wider mouth than H3. CQ
preserves the smaller opening, with softer teeth later in the line. Both candidates
kept the seven-word recording and all 124 frames. These results cover one speaker,
line, seed and canvas. The detail adapters were evaluated independently.

## November 29 H3 dialogue finishing with a speaker reference

Studio offers **Bridge draft**, **Three-step refinement** and **MSR refinement** on a saved
H3 take with complete latents. MSR accepts a portrait or the take’s first frame. Its optional
**Upscale reference with RelayVSR 2×** control processes the still before LTX encodes it.
Each finish adds a version for review and keeps the original H3 dialogue.
[Studio controls](studio/README.md#finish-a-saved-h3-take-in-ltx-25)

The blue-cup speaker was generated from text at seed 42817. Frame zero of the original
896 × 512 H3 take supplied the reference. All finishes used the same 1344 × 768 canvas,
124 visible frames and 24 fps. The likeness comparison uses the original face across the
remaining 123 frames, including when a 1792 × 1024 upscaled copy conditions the generation.

| Dialogue finish | SFace likeness to frame zero ↑ | SFace likeness to matching H3 frame ↑ | Mouth-motion correlation with H3 during speech ↑ | Finish time |
| --- | ---: | ---: | ---: | ---: |
| Bridge draft | 0.7202 | 0.9286 | 0.917 | 13.45 s |
| Three-step LTX | 0.5119 | 0.6966 | 0.776 | 165.0 s |
| MSR 0.5, original reference | 0.7424 | 0.8527 | 0.837 | 293.1 s |
| MSR 0.5, RelayVSR 2× reference | 0.7559 | 0.8510 | 0.783 | 287.6 s |
| MSR 1.0, original reference | 0.7462 | 0.8564 | 0.854 | 295.9 s |
| MSR 1.0, bicubic 2× reference | 0.7464 | 0.8532 | 0.852 | 296.7 s |
| MSR 1.0, RelayVSR 2× reference | 0.7521 | 0.8526 | 0.834 | 300.4 s |

With MSR at 1.0, RelayVSR sharpened lash and eyelid detail and improved likeness to the
original still on 80 of 123 frames versus the raw reference. Ordinary bicubic enlargement
gave nearly the same fixed-reference score as the raw image. The raw reference tracked the
moving H3 face and mouth slightly more closely. All three retained the speaker, and all
opened the mouth wider than H3 around the word “on.”

With MSR at 0.5, RelayVSR yielded the highest fixed-portrait likeness in the test, improving
96 of 123 frames over the original reference at that strength. It reduced median mouth
opening during speech from 0.141 to 0.115 (original H3 was 0.096), while the timing of that
opening followed the H3 performance less closely. Studio therefore leaves reference upscaling
optional. The packaged saved-take path took **310.0 s** for this finish, including reference
preparation, H3 spatial upscale and latent conversion. The packaged draft took **30.8 s**
end to end and matched all 124 decoded frames and audio packets from the standalone draft.

Table times on the M3 Ultra start with the converted latent. Preparing the RelayVSR image took
another **10.4 s** and peaked at **9.46 GiB** of process physical footprint. Draft decode
peaked at **10.37 GiB**, plain refinement at **10.74 GiB**, and the strength-1 MSR finishes
at **10.93 GiB**. Each finish kept the original 32 kHz stereo PCM over the 124-frame
presentation. Two unprompted recognizers recovered “The blue cup is on the table.” Mouth
correlation measures speech motion across 50 frames. These results cover one take and seed.

## November 29 experimental H3 to LTX-2.5 video finishing

The native H3 worker converts a completed Studio take's saved video latents with the published
22-block adapter. The separate Swift MLX finishing tool can decode that result directly or apply
three joint LTX updates, keeping the H3 soundtrack. Both commands and the floating-point RGB
control are documented in the [benchmark guide](benchmarks/h3_ltx_bridge/README.md).

On a 256 GiB M3 Ultra, two 1344 × 768 takes delivered 124 frames at 24 fps. From the common
upscaled H3 latent, bridge plus LTX took **187 s** on a moving robot (seed 0) and **178 s**
on spoken dialogue (seed 42817). H3 float decoding, LTX encoding and the same LTX finish took
**350 s** on each. Peak process physical footprint was **10.4 GiB** through the bridge and
**19.2–19.3 GiB** through RGB. These figures sum serial stage times for each take and include
conditioning, sampling, decoding and muxing. They exclude the common H3 draft and spatial upscale.

Native H3 took **700 s** on the archived robot refinement and **737 s** on the fresh dialogue
refinement, with peak process footprints of **7.1 GiB** and **6.9 GiB**. Native H3 preserved
sharper robot joints and hand detail. Bridge decode alone delivered both scenes in **14–16 s**,
with visible softening on the moving robot. The LTX presentation WAVs retained the original H3
PCM over the delivered interval. Two recognizers recovered the seven-word dialogue line from
all four finished movies. Mouth opening followed the speech envelope by three frames through
the refined bridge and four through RGB and native H3 on this take. This measures envelope
timing. Phoneme-level sync and quality across more seeds remain unqualified.

A second robot run through the single-process finishing executable reproduced the staged
benchmark's video and audio latents, 124 decoded frames, presentation PCM and MP4 byte for
byte. Starting with the converted LTX latent, this run took **185.5 s** and peaked at
**10.7 GiB** of process physical footprint.

## MOSS-Image with the Qwen3.5-2B ridge key

Studio can use the MLX 4-bit Qwen3.5-2B donor with the MOSS-template ridge key for global image prompts and layouts compiled into a single prompt. The native 9B encoder is the default. Both positive and active negative prompts go through the donor's final normalized layer and a centered 2,048 → 4,096 projection. The transformer and VAE still run normally. Regional subject-box control and source reconstruction use native 9B. [Studio setup](studio/README.md#native-moss-image-and-layout-canvas) · [Published MOSS key](https://huggingface.co/nynxz/PlatoKeys/blob/69c4f73db84c5cde2def8890da1ac06f27355ad0/moss_image/qwen35_2b_to_qwen35_9b_moss_image_ridge.safetensors)

Against an independent Swift implementation of the same quantized donor and published affine projection, the worker matched all 21 positive and 16 negative token IDs. The lowest per-token cosine similarity was 0.99956 for the positive prompt and 0.99960 for the negative prompt. Maximum relative L2 error was 2.98% and 2.84%, respectively. A separate preflight test used a shared directory containing only the VAE, so selecting the 2B path does not require installing the native 9B weights.

The native BF16 9B encoder shards occupy 15.63 GiB on disk. The 4-bit 2B donor and its MOSS key together occupy 1.62 GiB, including the donor file's unused vision tensors. These figures exclude tokenizers, the shared MOSS transformer and the VAE.

In the seed-42 serum poster, both encoders spelled “GLOW SERUM” and “VITAMIN C - 30 ML” exactly in the requested top and bottom regions. Both rendered the centered amber dropper bottle, round stone pedestal and palm shadows. Native 9B followed the requested thin sans-serif lettering. The 2B render used a heavier serif headline, smaller footer and a wider pedestal. The fresh native PNG matched the earlier Studio control byte for byte.

On a second prompt with the same seed, both images showed one glazed ceramic vessel on a wooden table in daylight. The 9B result looked like an upright cup. The 2B result was wider and more bowl-shaped, with a cloth at the lower-left edge. These two scenes show differences in prompt adherence even when the literal poster text is correct.

All six renders ran serially in fresh processes with the same signed worker on an Apple M3 Ultra with 256 GiB of unified memory. The poster used the original 896 × 1,152 Studio layout, dense SFT, 25 ER-SDE steps and CFG 2.5. The cup used a plain 512 × 512 prompt, 50 Euler steps and CFG 3. Both pairs used the same negative prompt within the scene, exact seed 42, and a 16 GiB weight-cache budget. The first poster pair ran 2B then 9B. The repeated pair ran 9B then 2B after reading both sets of weights to warm the filesystem. Each encoder reproduced its first poster PNG byte for byte.

| Scene and encoder | Preflight (s) | Conditioning (s) | Full render (s) | Peak MLX (GiB) | Peak worker RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Poster, first pair · native 9B | 0.93 | 13.91 | 145.65 | 14.87 | 17.20 |
| Poster, first pair · projected 2B | 2.72 | 2.35 | 140.32 | 10.58 | 9.94 |
| Poster, primed repeat · native 9B | 0.89 | 4.09 | 133.78 | 14.87 | 17.21 |
| Poster, primed repeat · projected 2B | 2.65 | 1.38 | 132.70 | 10.58 | 9.94 |
| Cup · native 9B | 0.92 | 3.86 | 64.42 | 14.80 | 17.20 |
| Cup · projected 2B | 2.58 | 1.31 | 62.41 | 9.90 | 9.93 |

Full-render wall time includes in-worker preflight, conditioning, sampling, decoding and PNG publication. The 2B preflight streams and verifies the pinned donor and key. On the primed poster pair the MLX peak through conditioning fell from 14.87 GiB to 0.064 GiB. The later diffusion stage brought the 2B job’s full MLX peak to 10.58 GiB. File-cache state and background CPU builds varied, so small differences in whole-job wall time should be interpreted with the individual runs.

Five additional alternating pairs timed the same signed worker through encoder release on the poster's 236 positive and 23 negative tokens. Both token sequences matched across encoders. With warmed files, median conditioning was **1.291 s for 2B** (1.282–1.377 s) and **3.803 s for native 9B** (3.726–3.848 s). Including launch and preflight, the medians were **3.891 s** and **4.694 s**. The median paired saving through encoder release was 0.783 s, and the 2B worker reached release first in all five pairs. These observations stopped at encoder release. The full-render measurements above ran through PNG output.

### MOSS Fast 4 with native 9B and projected 2B

Studio’s four-step SFT adapter and the 2B MOSS key ran together in the signed release worker. Across 24 fresh-process renders on the same M3 Ultra, Fast 4 with 2B took a median **22.96 s** for the serum poster and **10.80 s** for the ceramic cup. Fast 4 with native 9B took **24.06 s** and **11.86 s**. Changing the sampling recipe accounted for most of the time saved. Choosing 2B also saved about 6.15 GiB of peak process RSS within Fast 4.

| Scene | Standard 9B | Standard 2B | Fast 4 with 9B | Fast 4 with 2B |
| --- | ---: | ---: | ---: | ---: |
| Poster, wall time (s) | 129.33 | 128.81 | 24.06 | 22.96 |
| Poster, peak RSS (GiB) | 17.19 | 9.94 | 18.31 | 12.16 |
| Cup, wall time (s) | 62.52 | 62.04 | 11.86 | 10.80 |
| Cup, peak RSS (GiB) | 17.19 | 9.93 | 18.31 | 12.16 |

Both encoders rendered the exact poster headline on all three seeds. Native 9B placed the exact footer in the lower region on **3/3** seeds under each recipe. Fast 2B did so on **1/3**. It rendered “VITAMIN CD” at seed 42 and “VITAMIN CC” at seed 8675309. Standard 2B spelled the footer correctly on all three seeds and placed it in the lower region on **2/3**. Its seed-1234 footer appeared just beneath the headline. Both Fast encoders added extra bottle lettering on seed 1234. All six Fast cup renders depicted one handled ceramic cup on a wooden table in daylight.

Each encoder pair used identical prompts, seeds (42, 1234 and 8675309), dimensions, dense SFT transformer, VAE and 16 GiB weight-cache budget. Standard used the two previously described scene recipes. Fast 4 used the pinned v2 adapter at strength 1, four Euler steps, the release schedule, shift 5 and CFG 1. The negative prompt is inactive at CFG 1. Files were warmed before the first run. Table entries are medians of three observations per cell. Wall time includes the worker’s own preflight through PNG output. RSS is the process high-water mark at exit. All four Standard seed-42 PNGs matched the prior controls byte for byte. [Fast preset setup](studio/README.md#native-moss-image-and-layout-canvas)

## Qwen3.5-0.8B on the H3 dialogue test

Qwen3.5-0.8B is the smallest donor in the publisher’s Qwen3.5 H3 key collection. Studio can use its 4-bit MLX checkpoint for independent H3 text-to-video clips with generated audio. The ridge key projects a single 1,024-wide state. The trained keys project six states from the 24-block donor into H3’s 5,120-wide text space. All 196 text tensors match byte for byte between the trained files. The larger file contains 103 additional vision tensors. [Published H3 keys](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/973b0fb2c7a758f31c8874982070e94ad2fa1226/qwen3.5) · [Pinned 0.8B donor](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit/tree/5d894f8cc4ef3e6c88537bf3746ed262f549da6a)

The Swift worker was compared with an independently instrumented Qwen3.5 implementation using the same quantized weights. Across five projected rows, ridge had a minimum cosine similarity of 0.999917 and a maximum relative L2 error of 1.47%. Across nine aligned rows, both trained keys had a minimum cosine similarity of 0.999986 and a maximum relative L2 error of 0.57%. The trained files returned byte-identical BF16 text conditioning.

At seed 42817, both trained 0.8B keys produced **“The blue cup is on the table.”** Apple SpeechTranscriber and DictationTranscriber each recovered all seven words from the generated audio without a script hint. Two independent renders with the trained keys produced identical MP4 bytes. The text-only key saves 68.0 MB on disk. Both recognizers transcribed different words from the ridge clip. For this line, choose **Trained text LoRA** in Studio.

The comparison used fresh processes on an M3 Ultra with 80 GPU cores and 256 GiB of unified memory. Every job used the same prompt, seed, BF16 H3 FL2VA transformer, four Turbo Euler evaluations, FP32 video decode, 896 × 512 canvas, 124 frames at 24 fps and 32 kHz stereo output.

| Same prompt and seed | 0.8B trained text | 0.8B text + vision | 0.8B ridge | 2B trained text | Native 32B Q8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SpeechTranscriber word edits out of seven | 0 | 0 | 6 | 0 | 0 |
| Encoder weights, key and sink on disk (GiB) | 0.66 | 0.73 | 0.60 | 1.76 | 25.57 |
| Text encoding after preflight (s) | 1.07 | 0.48 | 0.50 | 1.23 | 8.42 |
| Full render, including preflight (s) | 289.95 | 301.27 | 303.02 | 289.65 | 301.90 |
| Peak worker footprint through encoder release (GiB) | 0.70 | 0.70 | 0.49 | 0.91 | 1.11 |
| Peak worker footprint for the full render (GiB) | 7.27 | 7.28 | 7.25 | 7.45 | 7.32 |

SpeechTranscriber placed the 0.8B trained line at 2.10–4.14 s and the native 32B line at 2.04–4.14 s. The largest word-boundary difference was 60 ms by SpeechTranscriber and 30 ms by DictationTranscriber. Across all 124 frames, the mouth-opening correlation to native was 0.789 for trained 0.8B and 0.815 for trained 2B. For all three, the strongest correlation with the audio energy during speech occurred at a five-frame mouth lag. This measures broad timing. Individual phonemes were not scored.

The full-render table records one observation per key with filesystem caches available and background CPU builds during part of the series. The two trained 0.8B keys delivered identical media 11.32 seconds apart in wall time. On an earlier run of the same native prompt and seed, 32B encoded in 2.05 s and produced the same movie. These runs do not establish a repeatable whole-render speedup.

Five alternating pairs isolated the trained 0.8B and 2B encoders with warm files and a fresh process per observation. Median encoding was **0.444 s for 0.8B** (0.434–0.485 s) and **1.078 s for 2B** (1.064–1.154 s). Including validation and tokenization, the medians were 1.663 s and 2.753 s. Both encoders returned 125 rows of 5,120 BF16 features and each reproduced its own output hash in all five runs. [Studio setup](studio/README.md#models-loras-and-generation-presets)

## Qwen3.5-2B on the H3 dialogue test

Studio’s independent H3 text-to-video path can run the Qwen3.5-2B affine 4-bit donor with the published ridge, trained text, and trained text + vision keys. A saved 2B recipe records the donor family and the selected key’s SHA-256. The worker verifies the pinned donor weights and configuration and projects the donor states into H3’s 5,120-wide text space. Ridge uses the normalized output after all 24 blocks. The trained keys use the original H3 vocabulary to align donor tokens and gather six fitted states at depths 0, 23, 21, 17, 13 and 7. The larger file’s vision weights are unused in these text-only renders. [Pinned 2B donor](https://huggingface.co/mlx-community/Qwen3.5-2B-MLX-4bit/tree/93760be4f1f69842a46bc13dbdc0f19e291392a3) · [Published H3 keys](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/973b0fb2c7a758f31c8874982070e94ad2fa1226/qwen3.5)

Against an independent reference using the same 2B weights, the minimum output-row cosine was 0.999735 for ridge and 0.999979 for both trained keys. Maximum relative L2 error was 2.99% and 0.72%, respectively. All 196 shared text tensors matched byte for byte across the two trained files, and both produced identical text conditioning. The 4B ridge and trained paths also passed their existing reference checks on the same worker.

With the same structured prompt and seed 42817, Apple SpeechTranscriber and DictationTranscriber both recovered **“The blue cup is on the table.”** from the trained 2B text key and the trained 2B text + vision key. The two independently rendered MP4s were byte-identical, as were the decoded video frames and stereo audio. The 2B ridge key lost the opening words. SpeechTranscriber returned “is on the table” and DictationTranscriber returned “Blog is on the table”. Neither recognizer received the script.

All five renders used a fresh instance of the same signed Swift worker on an M3 Ultra with 80 GPU cores and 256 GiB of unified memory. The jobs shared the BF16 H3 FL2VA transformer, four Turbo Euler evaluations, FP32 video decode, 896 × 512 canvas, 124 frames at 24 fps and 32 kHz stereo output. The fresh 4B and native 32B movies each matched their earlier control byte for byte.

| Same prompt and seed | 2B trained text | 2B trained text + vision | 2B ridge | 4B trained text | 32B native Q8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recognizer word edits out of seven (SpeechTranscriber) | 0 | 0 | 3 | 0 | 0 |
| Key size (decimal MB) | 169.53 | 308.46 | 41.97 | 242.29 | — |
| Encoder weights, key and sink on disk (GiB) | 1.76 | 1.89 | 1.64 | 3.05 | 25.57 |
| Encoding after preflight (s) | 3.28 | 1.30 | 1.25 | 2.33 | 2.05 |
| In-worker preflight and complete encoder phase (s) | 5.03 | 3.30 | 2.66 | 4.58 | 2.96 |
| Full render, including preflight (s) | 289.00 | 296.84 | 304.48 | 294.10 | 298.36 |
| Peak worker footprint through encoder release (GiB) | 0.91 | 0.92 | 0.54 | 1.04 | 1.12 |
| Peak worker footprint for full render (GiB) | 7.27 | 7.27 | 7.24 | 7.32 | 7.32 |

For trained 2B, trained 4B and native 32B, SpeechTranscriber placed the line at 2.04–4.14 seconds and gave identical word boundaries. DictationTranscriber measured a maximum difference from native of 60 ms for 2B and 30 ms for 4B. The frame-by-frame mouth-opening correlation to the native clip was 0.815 for 2B and 0.916 for 4B. In the speech window, the strongest correlation between mouth opening and audio energy occurred with mouth movement five frames after audio for all three. These measurements describe broad timing. Individual phoneme alignment was not scored.

Full-render timings represent one run per file with warm filesystem caches and background CPU compilation during parts of the series. The two trained 2B files produced the same movie with a 7.84-second wall-time difference. Differences of that order between full renders require repeated trials to establish a speed advantage. [Studio setup](studio/README.md#models-loras-and-generation-presets)

A separate encoder-only test alternated the 2B and 4B trained text donors across five matched pairs. Each used a fresh process, warmed files, the same production encoder objects and the original 532-byte prompt. Both returned 125 rows of 5,120 BF16 features. Median encoding was **1.14 s for 2B** (range 1.10–3.72) and **2.35 s for 4B** (2.34–3.08). Including validation and tokenization, medians were **2.82 s** (2.74–5.44) and **4.64 s** (4.50–5.34). Each donor reproduced its own output hash across all five observations.

## November 28 H3 trained text keys

The two trained Qwen3.5-4B releases apply rank-32 adapter updates inside the donor. For each original H3 text token, the worker encodes its pieces with the donor tokenizer and takes the last donor row. It projects six layers in the fitted order into H3’s 5,120-wide text space and applies the published first-token sink. The two files share all 260 text tensors byte for byte. The larger release carries 199 additional vision tensors. This comparison exercises text-only generation. [Published keys](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/973b0fb2c7a758f31c8874982070e94ad2fa1226/qwen3.5) · [Publisher’s encoder implementation](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders/tree/dd1d07a4c02fac7a7e31c6055598c9c18a69ac5d)

Both files produced identical BF16 conditioning for a nine-token multilingual test that expands to 11 donor rows. Against an independent same-weight LoRA donor and publisher projection, the lowest row cosine was 0.999969 and the largest relative L2 error was 0.83%. The first-token sink matched exactly.

The requested line was **“The blue cup is on the table.”** At seed 42817 both trained 4B files and the native 32B control reproduced all seven words according to Apple SpeechTranscriber and DictationTranscriber. Both recognizers heard “The work is on the left” in the earlier ridge clip. The trained 4B movies matched each other byte for byte, including decoded audio and video. The fresh 32B movie also matched the original 32B control.

| Same-prompt, same-seed result | Native 32B paged Q8 | Trained 4B text | Trained 4B text + vision |
| --- | ---: | ---: | ---: |
| Recognized words matching the script | 7/7 | 7/7 | 7/7 |
| Key file size (decimal MB) | — | 242.29 | 412.70 |
| Encoder weights, key and sink on disk (GiB) | 25.57 | 3.05 | 3.21 |
| Standalone preflight (s) | 0.47 | 2.23 | 2.33 |
| Text encoding after preflight (s) | 8.56 | 2.34 | 2.62 |
| In-worker preflight and full text stage (s) | 9.47 | 4.58 | 5.04 |
| Full render, including in-worker preflight (s) | 308.39 | 287.05 | 300.95 |
| Peak worker footprint through text release (GiB) | 1.11 | 1.04 | 1.05 |
| Peak worker footprint over the full render (GiB) | 7.28 | 7.32 | 7.32 |

All three spoke from 2.04 to 4.14 seconds according to SpeechTranscriber. The trained 4B word boundaries matched the 32B boundaries in that recognizer and differed by at most 30 ms in DictationTranscriber. Apple Vision tracked all 124 frames. At the strongest full-clip correlation, lip opening followed audio energy by four frames for 4B and five frames for 32B. Within the speech window the offset was five frames for all three. This is a broad mouth-motion measure. Individual phoneme alignment was not evaluated.

Each render used a fresh worker on the same M3 Ultra (80 GPU cores, 256 GiB), 896 × 512 at 24 fps, the BF16 H3 FL2VA transformer, four Turbo Euler evaluations, FP32 video decode and generated stereo audio. Filesystem caches were warm. CPU compilation overlapped parts of the runs. The smaller trained key saved 21.34 seconds end to end in this comparison. The two byte-identical trained outputs took different times, so a single run per file cannot establish a repeatable difference between them. The smaller file is the recommended Studio 4B choice for dialogue. Exact wording on other prompts and seeds requires separate evaluation. [Studio setup](studio/README.md#models-loras-and-generation-presets)

## November 28 H3 text generation with Plato’s Key

Studio can run the released Qwen3.5-4B ridge key for independent native H3 text-to-video with generated audio.
The Swift MLX worker tokenizes the prompt with the pinned 4-bit donor, applies the key to the final normalized
2,560-wide states, restores the publisher’s first-token sink when required, and passes 5,120-wide rows to H3.
The ordinary 32B text encoder remains the default. The saved recipe binds the donor and projection choice.
[Setup and component links](studio/README.md#models-loras-and-generation-presets)

For the five tokens in “A red fox jumps.” the projected BF16 rows had cosine similarity
of 0.99961 to 1.00000 against an independent extraction using the same 4-bit weights and the publisher’s
projection. Maximum relative L2 error was 2.80%. The first-token row matched exactly.
This checks the port against its donor reference. The paired movie comparison below evaluates the change of encoder.

On an 80-core GPU M3 Ultra with 256 GiB unified memory, two fresh instances of the same release worker
rendered a locked close-up with the line “The blue cup is on the table.” and seed 42817. Both recipes
used the same 896 × 512 canvas, BF16 FL2VA transformer, four-evaluation Turbo Euler schedule and FP32
video decode. The five-second request produced 124 frames at 24 fps and 32 kHz stereo audio.

| Metric | Native 32B paged Q8 | Projected 4B MLX Q4 |
| --- | ---: | ---: |
| Standalone preflight | 0.47 s | 2.22 s |
| Text encoding after preflight | 8.28 s | 5.07 s |
| Full render wall time, including its own preflight | 304.57 s | 292.34 s |
| Peak worker footprint through encoder release | 1.12 GiB | 0.58 GiB |
| Peak worker footprint over the full render | 7.29 GiB | 7.31 GiB |
| Peak MLX allocation over the full render | 4.85 GiB | 4.85 GiB |

Both on-device Apple recognizers (SpeechTranscriber and DictationTranscriber) recovered the 32B line exactly
and transcribed the 4B line as “The work is on the left.” Apple Vision
tracked the mouth in all 124 frames of each clip. Lip opening and audio energy correlated at about 0.66
in both clips. The strongest correlation occurred with mouth movement five frames after audio for 32B
and two frames before audio for 4B. This measures broad timing. Phoneme-level lip sync is unverified.

In this earlier ridge comparison, the 4B donor cut post-preflight encoding time by 39%. Its preflight checks the 3.03 GB weight file and
tokenizes the prompt. Each render repeats preflight in its own process. Total wall time was 4% shorter
in this one pair, and peak full-render memory was essentially the same. Filesystem caches were warm,
and other app components compiled on the CPU during part of the test. The trained-key results above cover the same scripted line.

## November 18 shared model library and editable generation presets

Swift library and preset controls now cover the four image providers, native/Draw Things
video clips, continuous LTX scenes, Ripple, source-movie upscaling, standalone restoration
and finishing. Logical references resolve through existing runtime adapters; source media,
creative prompts, layout boxes, geometry and timing stay project-owned. Updates require an
explicit saved/current review. New copies retain the original, supplied presets use persistent
personal overrides, and legacy records are adopted additively. Availability and source pins
prevent stale/offline components from being applied. Library actions add no Python dependency,
weight conversion or sampler implementation.

Focused tests cover transactional apply/undo, precise save states, stale targets/revisions,
file replacement, cancellation, offline persistence, source-clock/scale refusal and request-local
restoration/Ripple bindings. A temporary-data qualification indexed installed models/LoRAs,
applied MOSS Fast 6, updated it to eight through review and restored its override/selection
after restart. The unchanged native BF16 worker completed one 1200×1696 regional-layout render
from noise with exactly six sampling updates. Earlier four/eight-step receipts remain the
qualification for those unchanged recipes; no new twelve-image batch or quality ranking ran.

## November 17 automatic MOSS and analyzer folder links

MOSS folder preferences are stored independently of image drafts. Known library layouts
on mounted model volumes are discovered in the background, including MOSS shared components,
the selected SFT/Base transformer and an installed Gemma/Qwen analyzer. Fresh analyzer
selection prefers Gemma; existing analyzer preferences migrate. Explicit links remain
authoritative when a drive is disconnected, and transformer preferences are separated by
variant and precision. Discovery does not change recipes, load weights or download files.

## November 17 editable image-to-layout recovery

New image analyses create guide-only layouts with regional subject-box control. Native
Swift/MLX analysis uses dense owned regions, overlapping OCR crops and separate pose,
detected-face and heading inspections. Whole-subject edits transform owned detail boxes;
literal lettering is independent of descriptive prose. The native renderer independently
encodes regional conditioning and partitions joint attention while preserving MOSS RoPE
and one model forward per sampling step. Source-image conditioning is excluded from this mode.
Saved-take reopening restores the mode, and settings admission rejects older workers.

The final same-seed movement gate moved the generated face from 48.16% to 75.61% canvas
width, inside the edited subject box, with one detected face per image. The lettering gate
changed VINTAGE to HORIZON with exact whole-page and heading-crop OCR and no old title.
Both pairs started from noise. The actual app then analyzed a source, applied the proposal,
moved its subject and three owned details, changed WHISPERS to HORIZON and generated the edit
with unavailable Python/repository paths. That take moved the face to 75.66% canvas width
and rendered HORIZON; its receipt records eight evaluations and three released native stages.
The published 12-take project reopened with its collected guide and regional control intact.

Detected faces and independent props receive separate regional descriptions; native color
evidence corrects contradictory monochrome descriptions and uniform outer backgrounds.
Dense-v4 uses one family-native coordinate contract for visual and additional text boxes,
retains cropped OCR overshoot and distinguishes missing mastheads from contained subtitles
and split-word duplicates. The previously omitted CLASSIC heading now renders correctly.

All 12 supplied images completed at 1.976832–2.035200 MP, with at most 0.447% aspect error,
11–45 editable regions, and the installed SFT v2 adapter at eight release-Euler steps, CFG 1.
These runs qualify execution and edit control, not faithful reconstruction: visual review
still finds altered faces/skin tones, pose errors, omitted or hallucinated props, wrong
lettering/colors and duplicate OCR. Automatic proposals require review. No comparison
establishes superiority over other tools or exact face-identity retention.
Core and Studio validation passed: 3053 core tests (seven skips), 42 layout tests,
60 native MOSS tests (two skips; the real-source heading fixture ran), and
1218 Studio tests (57 skips). The isolated release app built and its packaged worker's
48 code/data sections match the frozen qualification worker after signing.

## November 16 native source reconstruction (historical experiment)

These measurements evaluated retention of source pixels. They do not demonstrate editable
layout control and are superseded as the default image-to-layout approach by the recovery above.

Local MOSS adds explicit source reconstruction beside editable text and boxes.
The analyzed snapshot is a separate SHA-bound input, encoded locally with the small
FLUX.2 VAE, mixed with seeded noise at an actual starting flow sigma, and denoised
through every requested active step. Encoder, conditioning, transformer and decoder
stages release sequentially. No source overlays, face replacement or text painting
are applied after generation. Text-only and legacy requests retain their behavior.

Review and canvas controls expose source mode and change strength. The explicit
Faithful reconstruction recipe chooses stock SFT/BF16, no active adapters, Euler8,
CFG1 and shift5. Its default sigma0.08 was selected from two difficult sources at
0.08/0.15/0.25; lower sigma preserved the sources more closely. Saved takes retain
the exact bound source and strength, and Collect Media carries source snapshots.
Missing/changed source input fails before expensive work. This experimental latent
initialization is not a publisher-trained image-editing model; low change strength
limits large prompt/box edits and cannot restore detail absent from small originals.

The source-conditioned rerun completed all 12 TestImages at 1.976832–2.035200 MP,
with aspect error below 0.447%. One common Euler8/CFG1/sigma0.08/seed42 recipe used
the unchanged automatic Qwen proposals. Full-resolution SSIM against resized sources
averaged 0.9877 versus 0.3726 for prior text/layout results (range 0.9741–0.9949).
Visual review retains original facial expressions, poses, props and large lettering;
fine texture and small print can soften. These metrics do not certify identity or OCR
accuracy. Resize-only and zero-evaluation VAE controls are separate from the twelve
eight-evaluation generated outputs. A real GUI run with Python/root unavailable matched
its headless PNG exactly; saved-take reopening retained source mode and strength.

## November 16 image-to-layout analysis

Local MOSS adds **Layout from image…**: native Swift MLX Qwen3.5-4B vision analysis
and Apple Vision OCR produce a reviewable proposal for the existing canvas. Applying
it is one undoable change to prompt, dimensions, boxes and source guide. Generation
remains explicit. Strict source/model/result identity, bounded JSON and prompt tokens,
fixed OCR evidence slots and staged cleanup protect the handoff. Typography choices
cannot replace literal OCR text. Changed documents/drafts reject stale proposals.

The analyzer also admits the installed Gemma4-12B unified affine Q8 model through
the same Swift MLX worker. Its turn/image tokens and packed vision tensors have
separate admission rules. Final layout length still uses MOSS's Qwen tokenizer,
whose identity is checked independently of the vision model. Both vision families
completed native analysis of all 12 sources; reconstruction likeness is evaluated
separately from these structural checks.

Fresh cover/action controls compared both analyzers, then Euler50/release with
ER-SDE25/simple on the same Qwen proposals and fixed seed. The qualification uses
Qwen analysis and ER-SDE25: the longer recipe did not consistently improve the
cover palette or action pose. Gemma remains selectable; more parameters did not
eliminate incorrect prop descriptions. These are individual fidelity trials,
rather than a statistical sampler or performance benchmark.

Automatic analysis admitted all 12 supplied sources, including AVIF/WebP and dense
covers. Targets measured 1.976832–2.0352 megapixels with at most 0.44692% aspect error;
all 73 detected OCR lines appeared exactly once. These checks establish layout and
geometry validity, rather than visual reconstruction accuracy. OCR can misread or
miss lettering, and the vision model can misdescribe props or poses.

All 12 automatic Qwen proposals were reconstructed directly near 2 megapixels with
the selected BF16 SFT recipe, preserving the canvas aspect ratios within 0.45%.
Visual review found substantial differences in faces, poses, props, illustration
style, colors and typography. Decorative headings can be missed by OCR, and the
renderer can omit words retained in the prompt. The workflow provides editable
drafts and source guides; automatic source matching still requires manual review
and correction. Geometry and successful generation do not establish close likeness.

An isolated GUI check with Python unavailable completed source selection, native
analysis, review/apply, full-layout undo/redo, description/prompt edits, a user-triggered
1888×1072 render, saved-take reopening with its source guide, and analysis cancellation
without replacing the draft. The GUI generation used the explicit four-step adapter
and edited prompt as a functional check; it is separate from automatic reconstruction
qualification. Installed model files were reused in place.

The final isolated release also passed a Gemma AVIF GUI check with Python and the
repository path unavailable: review/apply, seven-region 1872×1056 canvas, full-layout
undo/redo, and saved subject/scene edits. Applying retained the existing asset count.
Core and Studio validation passed with 3,053 Python tests and zero Swift failures;
the 25 shared-layout and 43 native-MOSS cases include family-specific coordinate,
OCR, tokenizer and bounded-result contracts. Optional external-reference and
installed-model checks remain separate from ordinary validation.

## November 15 native MOSS-Image and layout canvas

Studio includes a dedicated Swift/MLX MOSS-Image Base/SFT route, shared native
model setup, exact layout prompt compilation and an editable composition canvas.
The canvas imports the supplied Pixaroma workflow as layout data, preserves literal
text, supports draw/move/resize/numeric bounds/undo and stores editable layouts with
image takes. Generation details retain the compiled prompt and open a new layout
draft without modifying the original take. Guides are editor overlays.

The native worker implements Qwen3.5-9B prefill, the 42-block MOSS transformer,
publisher release Euler sampling, independent ER-SDE/Comfy simple sampling and the
small VAE. Weighted stages unload in order. Fixed-prefix caches, strict FP32 LoRA
deltas, the pinned four-step SFT adapter and separately converted native affine
Q8/Q4 weights are explicit controls. MOSS setup/conversion/inference/PNG output
do not invoke Python, MFLUX or ComfyUI. Other engines retain their existing routes.

An isolated release bundle passed deep/strict signature verification. Native
generation ran with Python unavailable. Actual cancellation during conditioning,
sampling and decoding exits cleanly with a release event and no PNG; an injected
worker crash also leaves no PNG. Studio cancellation retains the draft and shows
a cancellation notice. Published-worker checks reject missing models, overlong
prompts, stale preflight identities and mismatched precision before weighted work.
The imported 896×1152 serum layout passed actual canvas
move/resize/keyboard/literal-text/undo checks.

Core plus Studio validation passed across recorded checkpoints: 3,053 Python tests
(seven optional skips), 208 inference tests, 1,142 shared MLX tests, 12 layout tests and 1,203 Studio tests. Follow-up native tests cover
32 cases (one optional reference skip); nine focused Studio cases cover cancellation,
routing, immutable preparation and reopening (two optional fixture skips).
Packaging/source-backup/validation checks passed 27 tests; documentation, catalog
and lint checks passed. No Python environment or dependency changes were required.

Matched-policy comparison with an independent pinned Swift implementation produced
identical full conditioning. First transformer prediction RMS error was 0.005518
against reference RMS 1.048953; VAE RMS error was 3.86e-7. This is a measured native
comparison, not exact PyTorch or cross-runtime seed parity. See the
[native MOSS guide](integrations/weetodd-moss-mlx/README.md) for capabilities and limits.

Serialized fresh-process SFT512 qualification on M3 Ultra/256 GB measured
69.34/66.11 seconds with a 16 GiB transformer cache versus 411.10 seconds streaming.
The PNG, conditioning, initial noise, first prediction and final latent payloads
matched exactly. Four-step dense probes also matched at 2/4/8/16 GiB. Filesystem
cache was warm/uncontrolled; these are local measurements rather than cold-disk,
persistent-engine or cross-hardware speed claims.

Controlled SFT896 serum runs retained both literal text lines with dense, native
Q8 and Q4 transformers. Dense took 137.00 seconds at 15.96 GB peak MLX; Q8/Q4
with shared Q8 Qwen took 182.99/180.61 seconds at 9.93 GB. These are memory options;
BF16 was faster on this machine. Two four-step adapter seeds completed in 25.98
seconds each with correct serum text. A 2048-square, eight-step adapter run
completed in 206.10 seconds at 16.66 GB peak MLX/19.67 GB RSS with correct text
and no obvious decode seams. Multiline Chinese/English and accented French text
also rendered correctly at 1024-square; decorative footer rules were added by
the model. These are reviewed examples, not universal typography guarantees.

All 19 serialized outputs passed dimensions, PNG SHA-256, immutable request and
stage-release checks. A 520-token Base prompt rendered without truncation.
Ordinary four-step SFT512 took 13.00 worker seconds/14.45 complete-process seconds;
the synchronized diagnostic profiler produced identical PNG bytes. Its largest
groups were tensor reads/uploads and transformer projections, supporting weight
reuse as the first optimization. Nested profiling groups overlap and must not be
summed or used as ordinary latency measurements.

## November 15 ReCaVSR native RGB isolation and HEVC quality

Complete native 4× synchronous/asynchronous captures on M3 Ultra match every
RGB byte across all 124 frames at 5376 × 3072, along with source sample timing.
Opt-in RGB24 capture now records per-frame/whole-stream hashes before encoding;
capture-off remains the performance path. Both new capture movies also match the
prior canonical output. The historical mismatched control has no native capture,
and its exact trigger remains unproven; a 70-second submission pause did not
reproduce it.

ReCa export now requests explicit VideoToolbox quality 0.9. With identical raw
frames and playback timing, the old unspecified-quality mode changed decoded pixels with
an unset expected-FPS hint versus an explicit 24 FPS hint; the explicit quality mode matched under
both hints and a 70-second pause at frame 60. Against native RGB, it improves
PSNR and MAE on every frame of this clip (47.61 versus 45.65 dB overall RGB PSNR),
at a video-only size of 84.9 versus 34.0 MB. No bitrate/QP clamp or inference
arithmetic change is involved; the qualified async queue remains the default.
The final capture-off pair took 1118.25 seconds synchronously and 963.07 seconds
asynchronously with concurrent GPU activity. These are retained contended
observations, not an updated idle-throughput qualification or a regression
comparison with the earlier campaign.
Other hardware/OS and clips require their own codec qualification. See the
[ReCaVSR guide](integrations/weetodd-mlx/RECAVSR.md#native-rgb-and-hevc-qualification-november-15).

## November 14 RelayVSR and ReCaVSR attention queues

Qualified `g15d` GPUs now submit at most two independent groups of eight
attention tiles, overlapping graph construction with Metal execution. Every
pending group drains on normal return, cancellation and errors before stage
unloading. Relay admission includes conservative gather workspace and falls
back to synchronous execution when the queue exceeds its bound. ReCa retains
its existing two-group workspace admission. Attention arithmetic, masks, keys,
precision and restoration order are preserved. Call-local compiled wrappers
were benchmarked separately and with queues; no consistent added benefit was
established, so compilation remains disabled by default.

Fresh matched complete 124-frame, 24 FPS measurements on M3 Ultra with 256 GiB
used a 1344 × 768 source and exact 2×/native 4× outputs (2688 × 1536 and
5376 × 3072), including checks, loading, inference and export:

| Model | Scale | Current control | Async candidate | Less wall time |
| --- | --- | ---: | ---: | ---: |
| RelayVSR | 2× | 156.37 s | 139.77 s | 10.62% |
| RelayVSR | 4× | 773.81 s | 738.18 s | 4.60% |
| ReCaVSR | 2× | 430.43 s | 406.85 s | 5.48% |
| ReCaVSR | 4× | 994.46 s | 922.42 s | 7.24% |

All selected control/candidate pairs have identical decoded RGB, AAC packet
payloads/timing and source video timestamps/durations. ReCa 4× uses an unchanged
frozen-control repeat: the initial 1033.06-second control movie differed after
HEVC keyframe 60, while the repeat and candidate both match the archived complete
baseline. The inconsistent control is retained and excluded; native pre-encoding
hashes were not collected, so its origin is unresolved. No product code was
changed to obtain the matching repeat.

Balanced 29-frame A/B/B/A means were 41.50 → 37.31 seconds (Relay 2×),
191.17 → 189.10 (Relay 4×), 82.98 → 74.24 (ReCa 2×) and 218.71 → 199.85
(ReCa 4×), with every preview matching. Relay 4× previews are nearly flat;
operator and prefix gains must not be substituted for whole-movie results.
Four-mode native operator trials retained every output word across 160 records.
Core/Studio validation, independent source review, isolated release packaging,
signature and packaged branch traces passed. The review records one minor
validation follow-up in the disabled Relay compiled experiment. Qualification
covers this source/settings on one M3 Ultra; other hardware/precision and CUDA
image parity remain separate. FlashVSR+ 4× was excluded.

## November 14 compiled FlashVSR+ attention scheduling

Qualified `g15d` GPUs now compile the existing attention slab graph and queue
at most two slabs, retaining the original rank-two Float32 QK/PV matmuls,
maximum/sum reductions, eight-key-block slabs, eight-window groups, selected
key order and BF16 output. A per-call owner releases compilation state;
success and cancellation drain queued work. The 53.54 MB scratch bound fits
the existing 64 MiB reserve. Other architectures, custom geometry/slabs and
unsupported dtypes retain the original consumer.

On M3 Ultra, a fresh complete 124-frame 1344 × 768 → 2688 × 1536 Turbo/Tiny
comparison at 24 FPS measured 2547.05 → 1449.70 seconds (43.08% less wall time),
against the frozen GPU-routing app. Transformer time fell from 2404.38 to
1306.60 seconds. Every raw RGB byte before encoding, delivered pixel and
aligned PCM sample matched, along with model/input identities, source frame
timestamps/durations and frame count. Peak MLX allocation remained 61.24 GB;
each weighted-stage release reported zero active bytes.

Full-resolution 17-frame A/B/B/A runs averaged 479.79 → 285.24 seconds
(40.55% less time), with the same complete equality. Four balanced native-size
operator pairs used about 49% less local and 57% less broad attention time;
async-only ablation confirmed compilation contributed a further 15–17%.
Those operator figures are separate from complete movie times. Core/Studio
validation, independent source review, isolated release packaging/signature,
packaged preflight and executed weighted-branch traces passed. One minor
cancellation-test follow-up is recorded in the local review; the implemented
deferred wait drains correctly. Measurements cover this source/profile on
one M3 Ultra; broader source/hardware and CUDA output parity remain unqualified.
FlashVSR+ 4× was excluded.

## November 13 FlashVSR+ GPU routing and RelayVSR block skipping

Qualified `g15d` GPUs now run exact FlashVSR+ draft dot products and threshold
selection on the GPU, retaining host normalization order and the original CPU
fallback for unsafe numeric ranges or unsupported layouts. RelayVSR caches
32-query block visibility classifications and skips provably masked work while
retaining the pinned MLX Steel arithmetic, key order and BF16 stores. A fused
device safety scan disables skipping for unsafe inputs. Admission accounts for
the additional bounded buffers. Shared MIT Metal primitives were lifted
byte-identically from H3 into a leaf module; H3 math and sampler behavior are
unchanged.

On M3 Ultra, complete 124-frame 1344 × 768, 24 FPS Relay jobs measured
156.80 → 155.48 seconds at 2× and 800.18 → 760.99 seconds at native 4×
(5376 × 3072), against fresh controls from the frozen current app. Every decoded
RGB pixel, AAC packet and source frame timing matched. Balanced 29-frame
A/B/B/A runs averaged 40.83 → 40.71 seconds at 2× and 200.42 → 188.92 seconds
at 4×. The 2× difference is within timing noise; 4× used about 4.9% less full-job
time and 5.7% less prefix time. The earlier archived 4× movie did not reproduce
the current control after frame 45 and is excluded from this comparison.

A full-resolution 17-frame FlashVSR+ 2× pair measured 478.08 → 475.56 seconds
(control → candidate; candidate executed first), with every native
RGB byte, delivered RGB pixel and aligned PCM sample unchanged. Both GPU routing
modes were observed. This is about 0.5% less candidate time, despite routing-only
operator speed ratios of 5.7×/9.3×. The complete 124-frame Turbo/Tiny 2× job
measured 2628.26 → 2505.58 seconds against the earlier complete baseline, with
every native RGB byte, delivered pixel and aligned PCM sample unchanged.
That single full-job observation used 4.7% less time, while the newly paired
prefix was effectively flat; a repeatable 4.7% whole-job gain is unestablished.
Peak MLX allocation remained 61.24 GB, with zero active bytes at each weighted
stage release. FlashVSR+ 4× was excluded. Core/Studio validation, H3 shared-header
parity, isolated release packaging/signature and packaged Relay whole/trim routes
passed. Broader hardware, source and CUDA pixel parity remain unqualified.

## November 13 ReCaVSR GPU tile preparation

ReCaVSR now forms bounded Q/K/V tile gathers and temporal masks together on the
GPU using compact reusable spatial descriptors. The existing attention shapes,
precision, visible keys and arithmetic are retained; memory admission includes
the new scratch workspace. On M3 Ultra, the same complete BF16 staged 124-frame
1344 × 768 → 2688 × 1536, 24 FPS job fell from 691.21 to 480.39 seconds (30.5%
less time), with every decoded RGB pixel and AAC packet/timestamp unchanged.
A balanced 29-frame replay averaged 139.68 → 89.00 seconds with the same equality.
The complete native 4× job (5376 × 3072) fell from 1988.80 to 1023.83 seconds
(48.5% less time), using the packaged release worker, with every decoded pixel,
AAC packet and source frame timing unchanged. Peak MLX allocation matched the
old path at both scales. Core/Studio validation, isolated release packaging,
signature verification and packaged whole/trimmed ReCa routing passed. These
measurements cover one source and M3 Ultra. Subsequent FlashVSR/Relay performance
work is reported separately above.

## November 13 native RelayVSR 4× extension

RelayVSR now selects the released 2× or 4× checkpoint pair in the CLI and both Studio
upscale routes. The 4× profile has its own learned LQ input projection, BF16 normalization,
Flash encoder stride and native bicubic reconstruction. Existing jobs retain 2× defaults.
Checkpoint metadata and raster/memory admission are checked before weighted inference;
exact dimensions above 4K are retained. Independent math fixtures and installed-weight
small renders pass. A 124-frame 1344 × 768 source produced 5376 × 3072 at 24 FPS in
817 seconds on M3 Ultra, with every source timestamp and AAC packet payload retained.
CUDA image parity and broader shape/quality qualification remain unverified.

## November 13 experimental native ReCaVSR

Native ReCaVSR now has an isolated Swift/MLX transformer, causal LQ projection,
routed KV/recycled-latent state and its own 12+2-block FlashDecoder. The standalone
worker supports BF16/INT8, staged or explicit resident execution, source intervals,
color correction and exact-clock AVFoundation movie/audio export. Studio has
whole-movie and timeline-copy routes with native setup and a packaged worker.
Initial weighted delivery checks preserve all fractional source timestamps and
AAC payloads; a 101-frame run exercises rolling temporal positions and anchors.
A 124-frame 1344 × 768, 24 FPS source completed at 2688 × 1536 and 5376 × 3072
with BF16 staged execution, in 691 and 1989 seconds respectively on M3 Ultra.
Cross-platform CUDA image parity and broad hardware/shape qualification remain
unverified. See [native ReCaVSR](integrations/weetodd-mlx/RECAVSR.md).


## November 7 native RelayVSR 2× upscaling

Studio exposes RelayVSR 2× for complete source movies and timeline clip intervals. The native
Swift/Metal worker reads the published 2× checkpoint pair, uses sparse Wan keyframes and Flash
reconstruction, and publishes HEVC video with source presentation timing and audio passthrough.
See the [RelayVSR guide](integrations/weetodd-mlx/RELAYVSR.md) for model setup and CLI usage.

Installed-weight qualification covered a trimmed 23.976 FPS Studio render, exact timestamps on a
variable-rate source, an audio lead and byte-identical AAC passthrough for a full source. A local
M3 Ultra one-step run processed 31 synthetic frames from 960 × 540 to 1920 × 1080 in 11.6 seconds,
including loading and encoding. Upstream pixel parity and broader visual quality remain unqualified.

## November 1 optional Pika H3 Flex LoRAs

Native Swift H3 supports the separately installed Pika Flex Comfy-format FL2VA and Ref2VA
adapters through Studio's existing LoRA library, ordered groups and saved recipes. Automatic
import/discovery identifies the released task adapter from a bounded header fingerprint;
explicit task profiles and requirements are visible in the library. Applying Flex without
conflicting clip overrides resolves to six Flex evaluations, strength 1 and immediate activation.
Disabling it restores the underlying profile. Existing recipes and generation defaults are unchanged.
The sampler uses the released seven-point audiovisual ladders, fresh intermediate noise and a
terminal clean prediction. Wrong base partitions/tasks, Turbo mixing and unsupported specialized
routes fail admission. Legacy Python/ComfyUI execution clearly requires the Swift H3 renderer.

Both installed adapters passed complete native 832 × 480, 124-frame, 24 FPS audiovisual jobs
with full FP32 video VAE, stereo audio and staged release. Text/FL and image-reference/Ref jobs
took 337.57 and 369.74 seconds; builds/tests overlapped, so these are observations, not a controlled
speed comparison. Sampled robot motion was coherent in both clips. This does not establish general
face/likeness quality, official Pika pipeline parity or PyTorch seed parity. Endpoint FL has installed
preflight and fixed-conditioning sampler coverage; a complete endpoint render was not run here.
Focused adapter/sampler/import/group/composition and regression tests pass. Combined core/Studio
validation passed: Python 3,050 passed with seven skips; native inference, native MLX and Studio
ran 212/1,086/1,175 tests with 10/184/54 optional skips and zero failures. Isolated release packaging,
signature verification and ten packaged admission checks passed. Live Studio verified both library
entries, automatic individual import, six-evaluation preparation and restoration to the underlying
Euler settings when disabled.

## November 1 reduced-rank Pika Flex comparison

Swift H3 and Studio also recognize the released Kijai reduced-rank BF16 Flex FL2VA/Ref2VA
exports, including after rename. Variable per-target ranks and exact BF16 alpha=rank markers
retain unit scaling and contiguous-QKV conversion. Conflicting extra execution declarations
fail admission. Larger adapters, all existing recipes and generation defaults are retained.

Four serial fresh-process audiovisual jobs used matching seeds, prompts and components within
text and reference pairs at 832 × 480, 124 frames, 24 FPS, with full FP32 video decode. Large/small
text jobs took 332.32/341.13 seconds; reference jobs took 383.79/388.39 seconds. All peaked at
5.167 GB of MLX allocations. These single-run observations establish no speed or peak-memory
benefit; file sizes are about 72% smaller. Sampled frames show similar head turns, blinks and
hand waves, with changed text-generated room detail. Output audio is present, finite and
unclipped; acoustic intelligibility was not independently assessed. Broader likeness, temporal
and perceptual quality remains separate. No default promotion is made from these two cases.
Installed native/import/composition checks and focused contradictory-metadata regressions pass.

## October 31 optional LTX sampling previews

Swift LTX 2.5 has optional TAELTX2.3 Standard/Wide live preview controls in Studio Settings.
They default off and travel in the native job envelope rather than sampling recipes. Approximate
previews use isolated denoised predictions, at most three latent frames and a 384-pixel edge;
parameters release after every update. The viewport distinguishes approximate TAE snapshots from
genuine decoded frames. Final video VAE selection, audio, recipe defaults and existing configs
remain unchanged. Ordinary two-stage Distilled and Dev Euler/HQ are supported; specialized jobs
retain decoded-frame previews and explicitly report the live-preview limitation.

Focused native and Studio contracts pass, including preview mutation transparency for Euler/HQ,
frozen audio/noise order, runtime persistence/render identity and envelope-only transport.
Against the pinned publisher's small Float32 fixtures, Wide RGB output is exact and Standard differs
by at most one 8-bit level. Bounded decode checks retain no active MLX allocations or parameters.
These establish preview implementation behavior, not final VAE equivalence or a whole-generation
speedup. Complete Distilled FFLF and Dev/query8192 audiovisual comparisons preserved every final
decoded video pixel and audio sample against their retained preview-off baselines. Wide's first
approximate snapshots arrived at 13 and 22 seconds, versus 81 and 327 seconds for decoded frames.
These are preview-latency observations, not isolated generation-overhead measurements.

Combined core/Studio validation passed: Python 3,049 passed with seven skips; native inference,
native MLX and Studio ran 212/1,078/1,171 tests with 10/184/54 optional skips and zero failures.
Twelve installed TAELTX checks ran separately without skips. Isolated release packaging and signature
verification passed with the MIT notice included. Live Studio verified Off/Standard/Wide controls,
the approximate-preview image and label, and cancellation clearing the preview without a take.

## October 31 optional LTX Dev Fast config

Studio exposes an explicit guided Dev config with 30 Euler updates, three refinement steps and
a one-step Diffusion VAE using query-tiled Metal decoding. Applying it preserves authored shot
fields. Core and Studio validation, signed release packaging and an isolated Studio UI smoke
passed. The matched worker comparison used one 768 × 448, 49-frame audiovisual fixture. The
recommended presets retain their existing settings.

## October 30 H3 attention scheduling optimization

Native Swift/MLX H3 regeneration now omits four execution-only SIMD fences from its pinned
Steel dense kernel, retaining every shared-memory barrier, full-key traversal, FP32 arithmetic,
BF16 output and the original 256-row output projections. The path is restricted to the tested
g15d / macOS 27.0.1 combination; other software/hardware retains the prior fused or conservative
route. Policy version 3 records the selected kernel. No Python dependency or setup/conversion
requirement was added.

On M3 Ultra / 256 GiB, four balanced warm pairs at 133,718 keys / 8,192 queries measured
1.621835 → 1.540453 seconds median, 5.02% less attention time, with complete raw BF16 equality.
A matched single installed-weight block pair measured 32.813659 → 31.211611 seconds, 4.88% less
time. All 1,437,735,936 output bytes matched SHA256
`e42481bb526f8e765712c37fd67b3ff6ef6508ab34523425ade27fa70c9cb6a4`;
peak MLX allocation remained 14,663,871,488 bytes and final owned allocation returned to zero.
The bounded probe binds the frozen Metal library before device/allocator access, uses the shared
inference lease, checks a 48 GiB admission/phase budget and compares literal bytes including signed
zeros. Tiny regressions include ragged keys/queries, nonzero offsets, subnormals, cancellation-sensitive
values, unsupported precision and insufficient budgets, including the vector tail.

Larger query/key tiles and BF16 Q/K fragments were slower. Split-key execution's small operator
gain did not survive the installed block and failed its declared numerical gate, so it was removed.
These are operator/single-block measurements, not a full restoration speed claim. The full five-second
2K test was not restarted and the production gate above 64,000 packed rows remains closed.

Core/Studio/workflows validation passed: 3,596 development tests with 18 optional skips; Swift
inference/MLX/Studio/Drama 3 suites executed 245/1,273/1,317/25 tests with 11/208/59/3 optional
skips and zero failures. The explicit bounded GPU and installed-block checks above ran separately.
An isolated Release bundle passed deep/strict signature verification. Its packaged H3 worker passed
the short-job preflight with Python environment variables removed and no executable search path,
and rejected the full-size request at the closed large-row gate. Both reported no inference; no
new UI render or full-clip restoration was performed.

## October 30 Flash attention submission optimization

Native FlashVSR+ now groups up to eight equal-length query windows into each GPU submission,
retaining the original rank-two QK/PV operations, selected-key order, online softmax and casts.
The released 128-token/128-channel Float32 and BF16 geometry uses this path with less than
64 MiB scratch; other geometries and custom key slabs retain serial scheduling. Cancellation
is checked between key slabs and before each window's work.

On M3 Ultra, model-free `[1,12,24,128,128]` attention checks with 24/36/48 key windows passed
18 complete output-bit comparisons. Four balanced warm pairs per dtype/key geometry measured
3.32–3.51× operator speedups, with all 24 pairs retaining every output bit. Six additional
production-router-generated synthetic masks passed the same comparison. These are attention
operator measurements, not whole-video speed claims. Rank-three matrix batching changed
rounding and was rejected. Full five-second 2K H3 qualification remains incomplete and its
high-row production gate remains closed; that expensive test has not been restarted.

A rebuilt isolated Release bundle passed deep/strict signature verification. Its native CLI
completed the same 17-frame, 24 FPS Turbo/Tiny, compression-4, seed-42 restoration from
256×144 to 512×288 with Python environment variables removed and no executable search path.
The restoration receipt recorded 26.73 s, excluding initial setup; the complete command took
35.65 s. The prior receipt was 38.91 s, and transformer time changed from 30.04 to 19.91 s.
These are individual short-job observations, not a balanced whole-video benchmark. The movie,
decoded original stereo PCM and native RGB matched the previous result byte-for-byte; all
weighted stages returned active residency to zero. Core/Studio/workflows validation passed:
3,596 development tests and Swift suites of 245/1,269/1,317/25 tests, with only the documented
optional skips and zero failures.

After manual unlock, this rebuilt bundle also completed the same UI-initiated restoration in
32.93 s, excluding initial setup. Its movie, native RGB and original stereo PCM matched the
CLI result exactly, with zero weighted residency after every stage. Comparison playback,
result retention across model-family changes, project saving and explicit saved-file reopening
passed. H3 Fast preflight passed at an admitted 2× target and rejected an unsupported direct
4× target before inference. Drama 3 remained visible in the native voice-family picker.
No H3 generation or full five-second 2K test was started during these checks.

## October 29 native restoration and exact attention optimization

Studio's Upscale Video tool now exposes H3 Regenerate and FlashVSR+ through native Swift/MLX
helpers. Model acquisition, the supported original-checkpoint/archive conversions and inference
do not require a Python environment. Setup reuses verified shared-library components. The
maintained ComfyUI nodes translate their controls into the same native CLI requests.
See the [H3](studio/H3_REGENERATE_SETTINGS.md) and [FlashVSR+](studio/FLASHVSR_SETTINGS.md) guides
for source clocks, model setup, controls and current limits.

H3 uses the released Ref2VA/Refiner/Turbo/Sharp three-step profile, learned latent upscaling,
24 FPS source timing, original source audio and an explicit released/Fast decoder choice.
**Complete five-second 2K restoration remains unqualified; the production gate above 64,000
packed rows remains closed.** An interrupted long trial is not a completed result. Full-size
component/block tests and synthetic decoding do not establish full-clip quality or throughput.

On Apple M3 Ultra / 256 GiB, a matched installed-weight block trial at 133,718 packed rows
improved from 49.751860 to 31.112642 seconds, 37.46% less time. The complete BF16 output was
byte-identical. Peak MLX allocation rose from 11.865 to 14.664 GB decimal. The qualified route
batches 56 heads and up to 8,192 queries in forced fused Metal attention, retaining the original
256-row output projections. Other devices/geometries retain conservative execution. The worker
records the resolved plan. Larger output-projection batches were rejected from this exact path
because they changed rounding. These are single-block measurements, not video speedup figures.
Sparse Sol regeneration remains separate experimental research.

A completed short H3 trial produced 22 frames at 24 FPS in 2560×1440: learned upscaling took
3.97 s, refinement 501.55 s, released decoding 85.77 s and the complete job 647.95 s. Fast H3
decoded those same saved refined latents in 34.21 s while another sampler used the GPU; the
observed 2.51× is decoder-only concurrent timing. Pose/framing/detail differed; equal visual
quality is not established. Low-resolution generative refinement changed identity in a separate
trial. Originals remain available for comparison.

Native Flash qualification covered all 12 Turbo/Base × Tiny/Wan × compression 4/2/1 combinations,
17 frames across multiple groups, and 24 FPS / 30000/1001 FPS source clocks. Signed native service trials
at 512×288 preserved exact original stereo PCM and returned weighted residency to zero between
stages. They establish those functional trials, not arbitrary 4K quality or throughput.

Version 2 sequences support one through eight typed H3/Flash/Pixel stages with verified lossless
RGB handoff, independent completed-prefix caches and one final source-PCM delivery encode.
Known incompatible downstream geometry rejects before an expensive prefix. Changed source,
model or worker identities invalidate affected caches; late results cannot overwrite a changed
project/clip revision. Older jobs and recipes remain readable.

Core, Studio and workflows validation passed: 3,596 development tests passed with 18 optional
skips. The Swift inference/MLX/Studio/Drama 3 suites executed 245/1,261/1,317/25 tests with
11/207/59/3 optional skips and zero failures. The installed-weight block and opt-in attention
proofs above were run separately. Final packaging and app qualification are recorded separately;
this entry does not claim a completed long 2K render.

The optimized isolated Release app built successfully and passed deep/strict signature verification.
Its bundled CLI and Flash worker completed a fresh 17-frame, 512×288, 24 FPS native job; its
restoration receipt recorded 38.91 s with the executable search path unavailable and Python
environment variables removed.
Decoded original stereo PCM matched byte-for-byte; projection, transformer and decoder residency
returned to zero. This verifies that packaged native path without Python.

After the Mac was unlocked, the same app completed a UI-initiated Turbo/Tiny restoration from
256×144 to 512×288: 17 frames at 24 FPS. Its restoration receipt recorded 42.13 s, excluding the
initial setup check. Its output movie and original stereo PCM
matched the native CLI result byte-for-byte, with all weighted-stage residency counters returning
to zero. Original/restored comparison playback, H3 Fast preflight, admission reset when switching
families, retention of the completed Flash result, and Drama 3's visible native-family control
were checked interactively. Saving serialized the result and receipt link; relaunch/autosave
recovery retained the asset. On October 30, explicit saved-file reopening was verified visually:
the app reported the saved project opened, with the Flash result, thumbnail and 512×288 metadata
present in Project media. No long H3 trial was restarted.

## October 26 experimental native FastH3 Omni

Studio and the shared Swift/MLX worker now expose the pinned FastH3 Omni Ref2VA profile,
with eight PDD evaluations, CFG 1 and trained VSA/reference retention. It accepts ordered
image/video/audio conditions, requires a visual reference and rejects unsupported sampler,
motion, timed-anchor, continuation, refinement, LoRA and approximation-cache controls before
weighted work. Existing deterministic image budgets (50–400%), video size policy and full
temporal density are supported; reduced/automatic temporal density is not. Admission retains
12 total references, per-kind limits of nine images/three videos/three audio sources, the
aggregate Qwen visual budget and 40,000 packed rows. Included movie soundtracks count as audio
sources. Ordinary H3, Preview, still-image and saved-document contracts remain separate.

Setup links the exact community affine-Q8 transformer conversion and official pinned inference
contract, then reuses supported Qwen/vision/tokenizer and audio/video VAE components. The original
video VAE architecture is retained; the qualified native video VAE is its existing affine-Q8
conversion with FP32 decoding. Raw source weights without native normalization metadata fail
preflight. No implicit conversion, component substitution or sampler fallback occurs.

The isolated Release app completed an actual 832×480, five-second request with the full
1152×768 appearance sheet (explicit 400% budget), eight evaluations and seed 20261026. Its
exported headless job matched the app's frozen recipe and bundled worker. Actual output was
124 frames at 24 fps, 5.167 s video and 5.175 s non-silent stereo 32 kHz audio. Save/quit/reopen
retained the generated take and playback without another inference job. The 786.05 s run on
Apple M3 Ultra / 256 GiB includes 687.30 s sampling and 47.71 s FP32 video decoding; it is
one sub-training-resolution smoke test, not a warm speed benchmark or full-canvas quality claim.
Audio signal/stream checks passed; semantic listening was unavailable in this qualification.

The first worker also exposed a checksum-lifetime defect: its 43.96 GB physical peak included
roughly 37 GB of retained Foundation read buffers, despite only 5.84 GB peak MLX allocation.
Preflight-only and synthetic checksum tests isolated this from weighted stages. Native admission
and Studio setup now drain temporary checksum buffers per chunk; focused tests preserve exact
SHA256, changed-file rejection and cancellation while bounding synthetic verification storage.
The first memory figure therefore does not characterize the corrected implementation.

The corrected packaged worker then completed the ordered image/silent-video/separate-audio
request in 715.64 s (630.18 s sampling; 45.08 s FP32 video decoding). The original full sheet
remained 1152×768; an explicitly fitted/padded 512×288 excerpt retained all 22 frames and a
separate 29,333-sample audio reference. Admission reported 18,042 packed rows and 1,008 Qwen
visual pads. Output again decoded all 124 frames with non-silent stereo 32 kHz audio and an
8.3 ms AV-duration difference. Sampled frames retained a coherent warrior/goose/courtyard;
requested backward-jog choreography remained limited, with a sustained late pose.

The corrected preflight of the same 37.304 GB pinned source peaked at 516 MB physical memory,
compared with 37.63 GB before the checksum fix. The actual mixed generation peaked at 16.17 GB
physical / 14.76 GB MLX; that MLX peak had already been reached during reference-video encoding.
After mux, active MLX allocation was 68 bytes and worker physical footprint was 597 MB; the
worker then exited. Weighted-stage release and bounded checksum storage do not mean zero process
memory before exit. These two different reference requests and worker builds are functional
qualification, not a controlled speed comparison or full-checkpoint numerical parity result.

Combined core/Studio/workflow validation passed: Python 3,560 tests with seven optional skips;
Swift inference/native/Studio 208/1,109/1,140 tests with 10/188/53 optional skips and no failures.
Portable Swift workflow templates validate without ComfyUI and report unknown runtime readiness;
explicit runtime workflow validation still requires the selected ComfyUI installation.

## October 26 H3 image integration validation

The H3 image and LoRA prompt-guidance changes passed combined core, Studio, remote-adapter
and workflow validation against an isolated commit snapshot. Python passed 3,853 tests with
seven optional skips. Swift inference, native MLX, Studio and Draw Things transport executed
208/1,064/1,122/60 tests with 10/182/52/4 optional skips and zero failures. Portable workflow
and documentation checks passed; runtime model availability remains a separate qualification.

Image-only VAEs are rejected during continuation and shared reference-encoder admission,
before prompt encoding, sampling or encoder weight reads. Three ordinary regression tests use
a complete sparse decoder directory to verify these early failures without installed weights
or GPU execution. Original video/reference VAEs and explicit single-image output retain their
separate contracts. The dated real-image qualifications below retain their measured scopes.

## October 26 native H3 two-stage stills

The Swift H3 image worker accepts explicit two-stage recipes for five-frame quality stills.
It enlarges the draft latents and performs full-size refinement before one final PNG decode.
The receipt records each stage's grid, evaluation count and timing. The packaged worker
completed a matched comparison of six 1920 × 1088 PNGs, with three two-stage runs and
three single-stage controls. The qualified entry point is the explicit native recipe.

## October 25 full-resolution H3 reference contexts

Full 1024×1024 image references now fit alongside their prompts. Native Qwen admission has
separate 1,024-visual-pad and 1,024-text/label/marker budgets, with a 2,048-row combined ceiling.
Request construction, M-RoPE, language layers and H3's downstream text refiner use the same
combined bound. Text-only and aggregate visual limits remain 1,024; media counts, pixel
preparation, checkpoint loading, attention/rotary arithmetic and packed-row admission retain
their contracts. Malformed language shapes/positions fail before checkpoint reads.

The exact previously rejected recipe retained its full 1024×1024 source for both Qwen and the
original reference VAE: 4,096 raw vision patches, 1,024 visual pads, 1,108 combined conditioner
rows and 1,024 VAE condition rows, within 4,196 total packed rows. The real Singularity V2
quality-mode edit completed in 75.415 s on the M3 Ultra at 1024×1024, with Ref2VA Turbo v0.1
strength 1, four Euler evaluations, CFG 1 and seed 745693. It retained the robot/workshop
composition and replaced the cup with a red teapot. Output PNG dimensions and input hash were
verified; audio decoding was skipped. This is a functional trial with existing OS caches.
The updated isolated app passed deep/strict signature verification; its bundled worker repeated
the full-resolution edit in 77.639 s and produced a byte-identical PNG to the 75.415 s trial.

Core/Studio validation passed with 3,049 Python tests, 208 Swift inference tests and 1,159 Studio
tests; optional skips remain. After the final refiner adjustment, the full native suite executed
1,056 tests with 182 optional skips and zero failures. Eight focused tests also passed with
installed weights and the saved full-resolution recipe. They cover exact context boundaries,
preserved source/vision/VAE geometry, malformed admission, a finite 1,108-row two-block refiner
and a 1,056-row Qwen layer's causal prefix within BF16 tolerance (maximum error 0.03125).
These checks do not establish full-checkpoint numerical parity or qualify larger aggregate
visual budgets. No weights, dependencies or ordinary generation defaults changed.

## October 25 native H3 still images

Studio's image workspace now offers **Local H3** with installed model-profile selection,
text-to-image and up to nine ordered Ref2VA image references. The default uses the original
VAE with five-frame sampling and a user-selected first/middle/last still. An optional experimental
single-latent image VAE has pinned, checksum-verified download/Q8 preparation and a separate
decoder link. Image-only decoder metadata survives conversion and ordinary video paths reject it.
Reference encoding continues to use the original VAE. Shared native sampling stays explicit:
ordinary video minimum-duration guards remain unchanged, and image geometry is admitted only
through the still contract. Audio remains part of packed denoising but is not decoded or muxed.

Image drafts persist provider/decoder settings, actual-evaluation steps, native LoRAs/groups and
visible trigger insertion. Valid final dimensions remain user-selected: still canvases use
32-pixel multiples, sides at most 1920 and a 2,088,960-pixel budget. Ordinary video keeps its
existing canvas and duration limits. A frozen seed, input hashes, component identity and runtime fingerprint bind
preflight to completion; late results cannot attach to a replaced movie. H3 still jobs save a
normal PNG asset with normalized request provenance. Headless export and latent previews are
not exposed for this image provider. Existing video and Qwen/Draw Things image routes retain
their contracts.

On an M3 Ultra with 256 GiB unified memory, Singularity V2 plus Ref2VA Turbo v0.1 rendered
512×512 with four Euler evaluations, CFG 1 and seed 745693. Quality text-to-image took 44.645 s,
single-latent text-to-image 37.638 s, and a quality-mode image-reference edit 49.093 s. All three
published complete PNGs and reported no audio decoding. Inspected stills showed the requested
copper/turquoise robot; the edit replaced its cup with a red enamel teapot while retaining the
scene. Different temporal noise geometry makes the modes a practical comparison, not isolated
decoder parity. These are single functional trials with existing OS caches. Other canvases,
nine-reference visual quality, fine text and broader identity/editing quality remain unqualified.
The image VAE's author documents softness/detail limitations. Model weights, recipes, research
and output media remain outside version control.

Final core and Studio validation passed: 3,049 Python tests passed with seven optional skips;
the Swift inference, MLX and Studio suites executed 208/1,048/1,159 tests with 10/179/54 optional
skips and zero failures. Independent review found one text-only profile-admission issue, fixed
with a failing-then-passing regression. Existing video option/geometry admission tests also
retain their behavior. Installed-checkpoint tests use separate opt-in qualification above.
The isolated release app passed deep/strict signature verification. Its bundled H3 worker
repeated the quality render in 52.330 seconds and produced a byte-identical PNG to the first
quality trial, with audio decoding skipped.

Follow-up direct 1024×1024 tests used the same signed worker, model, Turbo strength 1,
four Euler evaluations, CFG 1 and seed 745693. Quality text-to-image took 58.389 s;
single-latent text-to-image took 43.201 s. A quality-mode edit from the earlier 512×512
reference produced a 1024×1024 PNG in 61.851 s and retained the robot/scene while replacing
the cup with a red teapot. All three PNGs decoded at the requested dimensions with no audio
decoding. Small generated lettering remained unreadable. These timings retain uncontrolled OS
cache differences and do not isolate decoder speed.

A 1024×1024 reference at this output size was rejected during preflight: its visual pads fill
the shared Qwen runner's 1,024-row window before prompt tokens. The successful edit explicitly
used the existing 512-pixel reference; the output stayed 1024 pixels. This token budget applies
in addition to the nine-image count limit. No source code or encoder limit changed for those
initial tests. The context repair above now admits a full 1024-pixel reference alongside its
prompt. Multiple references still share the aggregate visual budget.

Direct landscape still qualification used the FL2VA pruned BF16 base and the installed
LarryVRH `larryvrh_4step_pruned` conversion at strength 1, Euler, CFG 1 and seed 745693.
Four/six/eight actual evaluations took 61.354/81.832/101.718 seconds, including sampling of
41.111/60.972/80.992 seconds. Each job sampled the quality five-frame window, selected the
middle still, saved a native 1920×1088 PNG and skipped audio decoding. The reviewed delivery
PNGs were center-cropped to 1920×1080 without scaling. All jobs used the same prompt and
4,173 packed rows; no upscale or refinement pass was used. Six and eight evaluations showed
cleaner mechanical detail in this one scene; fine generated lettering remained unreadable.
These are single functional trials with existing OS caches and concurrent app compilation.

This qualification repaired the former one-megapixel still guard in Studio and the native
worker, with regressions retaining ordinary video admission. It also added strictly recognized
unit-scale pruned LoRA metadata: the native `B @ A` update and interleaved QKV remain intact,
and conflicting scaling/layout declarations fail preflight. Core/Studio validation passed;
the final native MLX suite executed 1,061 tests with 182 optional skips and zero failures.

## October 25 LoRA triggers and prompt notes

Studio's native and Draw Things LoRA library rows expose editable trigger phrases and prompt
notes. Application inserts only missing triggers into the visible prompt, including H3 visual
sections, and preserves notes as metadata. Applied clip/group snapshots retain their guidance;
clip application and prompt insertion are undoable together. Disabled entries add no text until
explicitly enabled. Removing or disabling an entry leaves authored prompt text intact. Managed
Character Director prompts reject incompatible trigger insertion without changing their drafts.

Draw Things discovery includes each admitted LoRA's saved prefix; local overrides can replace or
clear it. Persisted prompt metadata is excluded from remote execution settings. Existing project
and group documents without the optional fields retain their loading behavior and prompts.
Focused fixtures cover persistence, insertion boundaries, H3 sections, snapshots, undo and request
composition. A separate installed-library check read all thirteen H3 headers and matched their
local metadata records without inference. The user's library was populated from the preceding
file-hash-matched research; optional/alternative tokens remain notes by default. User metadata,
model files and research remain outside version control. This is no new LoRA render-quality,
remote-account or performance qualification.

## October 25 H3 second-pass strength control

Enabled native H3 two-stage jobs expose **Second-pass strength** directly in the Generation
inspector, including its basic view. Users can type an exact value or use the slider, with 0.35
retained as the default. Inline guidance explains the effect and reports out-of-range values.
The clip's existing persisted strength flows into the saved job without changing the independent
refinement evaluation count or final canvas. The advanced panel uses the same setting rather than
maintaining a second strength control.
Focused native-field hosting and save/export checks pass. Final core, Studio and workflow
validation passed: 3,545 Python tests passed with seven optional skips; Swift inference, MLX and
Studio suites executed 208/1,036/1,091 tests with 10/177/50 optional skips and zero failures.
Installed-checkpoint and hardware opt-in tests retain their skips. The isolated release bundle
passes deep/strict signature verification.

## October 25 Singularity V2 two-stage qualification

The original `Minimax-h3_Singularity_ref2va_v2_int8.safetensors` checkpoint from
[WarmBloodAban/Minimax-h3_Singularity](https://huggingface.co/WarmBloodAban/Minimax-h3_Singularity/blob/1259cf16cd0b655ba691a32fb46a409142762972/Minimax-h3_Singularity_ref2va_v2_int8.safetensors)
passed download checksum verification and native worker preflight. Its SHA-256 is
`db3ec568863db6f5ec1840210d41653afef73d4df7b0cb489c52ad458b6f8a7f`.
Existing support components and the original checkpoint were reused in place; no renderer change
or checkpoint conversion was required. Both runs used the signed shared worker from `e272856`.

An M3 Ultra with 256 GiB unified memory rendered the same robot-workshop reference/prompt and
seed 0 used for the V1.3 Ref2VA test. The automatic recipe used a 672×384 draft with four Euler
Turbo evaluations at adapter strength 1, learned H3 latent upscale, and three standard refinement
evaluations at strength 0.35 for an exact 1344×768 final canvas. The Ref2VA four-step v0.1 Turbo
adapter was omitted from refinement, with no intermediate decode. All weighted stages released.
The five-second request produced 124 frames at 24 FPS (5.166667 seconds) and 5.175 seconds of
stereo 32 kHz audio.

The independent small draft control took 175.299 seconds (2m55s); the whole two-stage job took
842.770 seconds (14m03s). Its saved audio latent, decoded WAV and decoded MP4 audio matched the
draft control bit for bit, with zero maximum sample difference. WAV samples were finite, with
no full-scale samples. The earlier V1.3 job took 885.721 seconds (14m46s), but used an earlier
binary/build and uncontrolled file-cache conditions; these single trials do not establish an
isolated model-version speedup. No direct full-resolution V2 control was run.

Inspected frames retained recognizable robot/workshop features and readable walking, turning and
waving poses without severe bilinear-style ghosting. Head, hand and limb details vary from the
source and V1.3 take. On October 25, the user approved the visual quality of this retained V2 take.
This acceptance covers one non-dialogue Ref2VA recipe; speech, other task families, broader
identity/temporal quality and repeat-run performance remain separate qualification.

## October 24 automatic H3 two-stage upscale

New Studio two-stage selections use the tested Turbo4 draft + learned upscaler + standard3
refinement preset at strength 0.35. Final dimensions remain user-selected and authoritative.
Separate reusable FL/Ref Turbo links and one learned-upscaler link live in local preferences;
clips freeze their selected components. The fixed draft policy shows 4/Euler in basic controls,
while explicit Current settings mode retains custom sampler/LoRA choices. Saved older settings
preserve their custom draft/interpolation behavior. Task-family selection routes audio-to-video
through the Ref2VA Turbo link without changing the FL link. Task-family validation, contiguous-QKV
admission and document/session/task guards prevent incompatible or stale component selections.
Missing components reject before inference, with no interpolation fallback.

Independent native H3 T2V, keyframe/I2V and Ref2VA jobs have an explicit automatic draft → video-latent
upscale → partial refinement path. Studio keeps arbitrary valid final dimensions authoritative,
rounds only the calculated draft and persists a separate refinement strength/evaluation budget.
Both passes and the optional learned upscaler are admitted before draft inference. Existing task
samplers now also return complete latents without decoding; automatic jobs decode only the final
video and preserved draft audio. Typed/header-identified Turbo adapters are confined to the draft,
while standard creative adapters retain their selected strengths. Legacy single-pass and saved
full-latent refinement contracts remain available.

Focused model-free tests cover custom landscape/portrait/square dimensions, duration-dependent row
limits, exact per-modality refinement schedules, adapter routing, ordered stages, cancellation and
base-audio retention. A real BF16 T2VA comparison on an M3 Ultra with 256 GiB unified memory used
one robot-workshop prompt, seed 0, no LoRAs and 124 frames at 24 FPS. The draft was 672×384 with
20 Euler evaluations; automatic output was 1344×768 with three refinement evaluations at strength
0.35. Separate worker processes ran serially, with file cache primed by the draft control.

| Actual path | End-to-end time | Time saved against direct |
| --- | --- | --- |
| Direct 1344×768, 20 evaluations | 60m53.596s | — |
| Automatic bilinear, 20+3 evaluations | 20m36.721s | 66.15% |
| Automatic learned, 20+3 evaluations | 20m09.266s | 66.90% |

The learned output retained coherent walking/waving frames at 0/24/48/72/96/123 without the
severe doubled edges and wavy ghosting observed in bilinear output. Bilinear fails this visual
check; this bilinear recipe is not a quality-approved preset. In both automatic runs, saved audio
latent bytes, decoded WAV samples and audio decoded from the final MP4 matched the draft control
exactly. Video duration was 5.166667 seconds and stereo 32 kHz audio was 5.175 seconds. All weighted
stages released. This measures actual product paths: ordinary sampling uses eligible verified MPP
projections; initialized refinement remains MLX-only. One ordered trial does not establish a learned
versus bilinear speed difference, general speedup, full temporal/audio quality, dialogue quality or
other task/checkpoint qualification. Full audiovisual acceptance remains a separate review.

A follow-up reused the same prompt, seed, geometry, components and signed worker, adding the
installed FL2V four-step v1.0 BF16 Turbo adapter at strength 1 only to the draft. Four Turbo draft
evaluations plus the same learned upscaler and three standard refinement evaluations at strength
0.35 completed in 14m01.951s: 30.38% less total time than standard learned two-stage and 76.96%
less than the direct control. The receipt confirms Turbo omission from refinement. Draft sampling
took 100.320 seconds, learned upscale 11.527 seconds, refinement sampling 582.450 seconds and
video decode 126.848 seconds. A separately rendered Turbo draft control took 2m21.934s; its audio
latents, decoded WAV and decoded final MP4 audio matched the automatic result exactly, with zero
maximum sample difference and no WAV clipping. Sampled frames at 0/24/48/72/96/123 retained a
readable walk, turn and wave without the severe bilinear ghosting; full-resolution walking/waving
frames were also inspected. Turbo changes the robot design and composition, so this is not pixel
parity with standard generation. This is one additional ordered non-dialogue trial, with previous
controls measured earlier; full temporal/acoustic acceptance and repeat-run timing remain separate.

The new Studio default also completed first/last-frame and one-image Ref2VA qualification recipes
at 1344×768, 124 frames/24 FPS, seed 0 and 4+3 evaluations with learned upscale/strength 0.35.
FFLF used the BF16 FL transformer and FL Turbo, retaining anchors at frames 0 and 119; its
whole-job time was 933.049 seconds (15m33s). Ref2VA used the installed Singularity v1.3 INT8
transformer and matching Ref Turbo; it took 885.721 seconds (14m46s). These exact saved worker
recipes were composed by the updated StudioCore default path. Separate small four-step draft
controls took 172.881/174.472 seconds; no direct full-resolution controls were run. Both automatic
outputs matched their own draft control's audio latents, decoded WAV and decoded MP4 samples
bit for bit, with zero maximum sample difference. FFLF had no full-scale WAV samples; Ref2VA had
15 of 331,200 samples at full scale in both draft and final, so preservation does not certify the
source soundtrack's acoustic quality. Video/audio durations remained 5.166667/5.175 seconds.
Sampled FFLF endpoints closely matched their source images, with coherent inspected intermediate
frames. Ref2VA retained recognizable red-robot/blue-eye/chest-plate/workshop features while limb
and hand detail varied. No severe bilinear-like ghosting was observed in the inspected frames.
The user accepted the quality of these retained FFLF and Ref2VA takes on October 25. This is
one non-dialogue recipe per task, not general identity, speech, or speedup approval. The unchanged
renderer binary used for these jobs was retained from the earlier tests; the updated Studio release
bundle independently passed packaging/signature verification. Final integration validation is
recorded in the October 25 entry above. Broader real hardware and speech qualification remain open.

## October 17 native Drama 3 voice integration

New voice drafts default to Fish Audio Drama 3, with prior explicit family choices preserved.
The Swift/MLX worker shares lightweight contracts with StudioCore and runs without Python.
Conversations default to explicit native line continuation; joint-scene generation remains
experimental and flags mismatched boundaries. Native model setup admits per-layer quantized checkpoints, verifies pinned downloads, and adds
the original scene-separator output row omitted by community conversions. Reusable voice profiles
own lossless sample copies and versioned transcripts; characters pin those profiles independently
of visual approvals. Character exports and collected projects preserve their voice media.

The native interface includes multi-reference and synthetic speech, scene casting and stable
speaker IDs, direct-a-take history, range infilling, deletion, streamed audio and bounded live-text
append/finish. Causal decode retains bounded convolution/attention state; generation state remains
process-local and is released between weighted stages and after cancellation. Real scene and
long-form runs can miss lines or reach token limits; detected failures flag takes for review.
Fine-grained edit quality depends on matching the selected audio range to the full updated
transcript. The available task controls do not imply quality qualification for every checkpoint,
language, character count or direction. Numerical, packaging and real-run qualification records
remain separate from ordinary contract tests.


## October 12 audio-first editing and music extensions consolidation

Studio preserves full voice and music takes on an empty timeline, with independent Voice and
Music tracks. Playback covers audio and title extent while video scheduling retains its existing
clip contract. Clip-attached voice placement offers full-take and explicit trim choices. Optional
waveform/spectrum presentation fills empty video sections and audio tails; preview and export share
one drawing implementation. English caption/lyric generation uses the existing local MLX acoustic
recognizer, retains source-relative measured cues and supports manual correction. Audio export
writes the complete mix as 24-bit WAV. Advanced mixing, music, legacy Fish S2/Qwen speech and caption inference still
use the optional Python runtime; they are outside the accepted H3/LTX Swift migration.

Music models now register once in Runtime Settings and are selected by name. Legacy draft paths
migrate to that registry; recorded takes keep their effective request for replay. Optional YuE2
instrumental AR adapters preserve quantized base weights, support strength 0–2 and record content
identity. Instrumental arrangements support automatic, ordered and timed section guidance.
Independent native MLX SheetSage2 analysis converts a reviewed 1–300-second recording excerpt into
an editable score; applying it to a song remains explicit and late results preserve changed drafts.
YuE2, the instrumental adapter and SheetSage2 weights retain CC-BY-NC-4.0 terms. These are additional
editing and inference contracts, not a new musical-quality or cross-device performance qualification.

Visual H3 RefMods can be imported, linked to approved production objects and deliberately attached
to one clip. Their content identity and prompt slot are validated. Rendering remains legacy Python
H3-only; the default Swift H3 worker and Draw Things do not support them or switch routes silently.
Fish Auto Tag now lets the assistant select supported tags by numbered segment while the host owns
text and insertion offsets. Original wording and existing tags remain intact.

Focused synthetic/numerical tests cover adapter application and artifact replay, reference analysis,
model-location migration, stale results, full-take placement/undo, visualization and caption timing.
Required combined project validation and isolated packaging are recorded by the consolidation run.
This entry claims no new real-model SheetSage2, instrumental-LoRA, RefMod or caption qualification;
existing dated native-video and music measurements below retain their original scopes.

## October 14 installed LoRA discovery

Studio's local library automatically indexes folders linked by saved H3/LTX model setups,
imported LoRAs and saved group members. It reads bounded headers in place, deduplicates paths and
respects explicit disabled folders and discovery opt-outs. Recipe model hints apply only to their
linked files; sibling files retain their own metadata and classification. Discovery preferences
do not change saved generation inputs, and isolated Studio stores own their default profile folder.

Recognized LTX reference/control and refinement adapters have visible library entries. Selecting
one applies its recommended native LTX 2.5 config, pins its file and focuses the required-input
cards without opening Model Setup or writing a new recipe. Config save/reset retains that link;
automatic component resolution reuses compatible shared bindings and revalidates the selected
adapter's header/capabilities before preparation. All asset/input entry points filter their actions
against the selected adapter. Incompatible continuity/tasks preserve the shot. Specialized adapters remain
separate from ordinary LoRA stacks/groups; MSR image-only capability is shown from its header,
and Dev refinement remains an automatic config component. Legacy LTX 2.3 dictionary bindings
are included in folder discovery. No sampler, tensor application or model payload behavior changed.
An opt-in header-only installed-library check found 29 files in six linked folders, including 11
recognized specialized adapters. This does not claim new real-model generation qualification.

## October 14 LTX 2.5 config selection

Swift LTX 2.5 uses built-in Distilled, Dev and Dev HQ configs plus a persistent user config
library. Applying a config replaces execution settings coherently and automatically resolves
registered model component bindings, including shared encoder/VAEs and Dev's refinement adapter.
The inspector removes separate LTX recipe and generation-mode pickers. Save as, reset, modified
state and saved-config deletion preserve captured clip values, prompts, media, LoRAs and timing.
Existing specialist/legacy recipes remain compatible; no sampler or inference algorithm changed.
Saving a legacy recipe-based setup retains its binding and inherited execution policy; applying
a built-in config switches to automatic component resolution.
This is configuration and UI work; no new real-model quality or performance qualification is claimed.

## October 11 generation inspector organization

Studio generation now starts with **Run with**, **Model / Model profile** and LoRAs, followed by
an inline **Prompt** and named **Inputs** with previews and replace/remove controls. **Settings →
Basic / Advanced / All** controls the displayed detail. Raw execution-task overrides, specialist
sampling, attention/decoding, memory and finishing controls remain accessible in Advanced/All;
timeline editing, clip actions and version history retain their existing contracts. Model-profile
selection preserves authored overrides, media and seeds. **Use model defaults** explicitly restores
recipe inheritance. Draw Things lists advertised video models before collecting compatible inputs.

Saved project, recipe, native export and workflow schemas remain unchanged. This is a presentation
change; it introduces no sampler changes or new inference qualification. Test fixtures host the
actual SwiftUI inspector in unshown AppKit windows and optionally publish local PNG captures;
model and server execution are stubbed.

## October 9 H3 and LTX 2.5 Swift migration acceptance

The owner approved the restored ancestral Ingredients clip on October 9. The fixed migration
checklist is now 7/7 closed (100% by acceptance-item count); this approval closes its final 1/1
remaining item. Required H3 and LTX 2.5 paths are integrated within the documented qualification
scopes. No additional required unported task was found in the feature audit. Other Python
components are outside this migration. Failed optional Dev Ingredients experiments retain their
failed or unqualified status. This closure does not claim every prompt/parameter combination,
all-package cold installation, physical smaller-Mac performance or Torch/ComfyUI pixel parity.

## October 8 native LTX controls and guided composition

Studio now persists native DFR mode/strength overrides: inherit profile, off, spatial, and one
or two temporal rounds. Component dependencies, compatible profile selection, 120 fps output
limits and unsupported combinations are checked before weighted inference. All three modes
passed real-component preparation, native export/reopen and packaged preflight; the final app
passed mode/strength editing, save/reopen and reset. Existing DFR sampler render qualifications
are retained; no new DFR sampler or production-size performance claim is introduced.

Single-stage Studio producers now preserve ordinary timed images, generated keyframe slots and
generic LoRAs alongside Union, Motion Track or CrossView guides. Inherited single-stage profiles
retain their sampler and negative schedule. Guides use the active canvas; older two-stage
profiles retain their original sizing, adapter ordering and audio contracts. A packaged Swift
CLI job combined one Canny guide, one photographic first-image anchor and one generated slot
at 512 × 256/33 frames/24 fps, with balanced CFG++ and 12 evaluations. Worker initialization
through media publication took 69.047 seconds; active MLX peak was 1.60 GiB and worker lifetime
physical peak was 2.96 GiB, excluding FFmpeg. Progress, two decoded previews, ordered stage
release, accepted-project reopening and zero-inference resume passed. Cancellation during text
encoding exited 130 with no published take or preview. Python inference was unavailable.

This is a bounded Union composition qualification, not production-size timing or broad
IC/Union audiovisual quality approval. Motion Track/CrossView compositions retain synthetic
contract and native media-preparation coverage. The unchanged sampler is shared with other
routes. A UI check found the former hardcoded 8 + 3 renderer caption; it now reports resolved
single-stage evaluation counts and preserves inherited-profile behavior.

The LTX and H3 release builders now share the same C++ `NDEBUG` setting, avoiding an unnecessary
MLX dependency rebuild when switching worker products. The frozen combined recipe was executed
with both packaged workers: every decoded published RGB24 pixel and PCM Float32 sample matches,
with the same 12 evaluations and 1.60 GiB active MLX peak. The later worker took 57.735 seconds
and peaked at 2.75 GiB physical memory. Serial file/OS caches were uncontrolled; this does not
establish a compiler-flag inference speedup.

The retained checklist closes native DFR editor controls, representative guided/image/generated-slot
composition, remaining representative schedule/decoder execution and the acquisition/memory-policy
audit within their stated scopes. The user approved the retained complete H3 FP16 VSA clip on October 8.
The subsequent October 9 owner approval of the restored ancestral Ingredients clip closes
the final item. The fixed checklist is now 7/7 closed (100% by acceptance-item count).
This count does not estimate engineering effort or qualification of optional Dev experiments.
The acquisition audit includes an actual pinned HTTPS transfer with
checksum verification and 24-package setup coverage; it does not claim first installation of every
large package. Lower-RAM simulation admits the same 512 × 256/49-frame LTX recipe on
16/24/32/64 GiB policies and rejects oversized jobs. Physical smaller-Mac speed and peak memory
remain unmeasured. Final staged integration is recorded separately.
The accepted H3 v18 performance and Singularity qualifications are retained without a rerun.

## October 8 remaining LTX execution checks

Four frozen ordinary single-stage jobs published 49 frames at 512 × 256/24 fps, retaining
first/last images and two generated slots. Independent video and audio completion events match
8 forwards for Euler, 8 ancestral, 15 CFG++ full and 10 CFG++ speed. Timing, finite audio,
progress, decoded previews, ordered stage release and no Python inference pass. Nine sampled
frames show the cup lift and empty-shelf endpoint. Observed launch-to-exit times were
43.107/36.910/59.657/43.446 seconds respectively; unrelated CPU work ran and these are not
isolated speed comparisons. Controls remain explicit and experimental.

A complete Dev Euler/refinement/standard-layout Diffusion VAE job published 49 frames at
768 × 448/24 fps. Independent video/audio events confirm 120 stage-one and three refinement
forwards. Launch-to-exit observation was 613.848 seconds; active MLX peak 9957128452 bytes and
worker physical peak 9697002816 bytes, excluding FFmpeg. Timing, finite audio, two live previews
and ordered release pass. Nine sampled frames show a consistent stationary goblet. This qualifies
representative execution, not Conv pixel parity, broad audiovisual quality or isolated speed.
The Conv default is unchanged.

The older 2.3 Ingredients compatibility test used an unmerged 2.5 Dev base with 30 Euler
updates, CFG 4, video-only STG block 29/scale 1, adapter strength 1.4 and repeated RGB reference
encoding. The strict version-17 developer request reuses the shared guidance runner and skips
refinement. Its 121-frame/768 × 448/24 fps job executed 90 forwards in 2455.971 observed seconds,
with active MLX peak 4163965756 bytes and worker physical peak 5671356696 bytes. Functional,
preview and release checks pass. The board collage disappears, but Hrothgar is omitted from the
two-character scene. Scene adherence failed. This is not the publisher's original 2.3 base recipe;
the older mix remains developer-only and unqualified. The accepted official 2.5 default is unchanged.

Final review reproduced and fixed two saved-control issues: ordinary H3 A2V/external extension
lost the selected transformer-cache budget, and ordinary LTX/movie admission ignored H3-only
precision/cache overrides. Eighteen H3 recipe and 55 LTX preparation regressions pass. Default
H3 sampling/decoding is unchanged. The final separate signed app passes six LTX model preflights,
both Singularity profile preflights and exported endpoint-job admission without Python inference.

Final combined core, Studio and workflow validation passed: 3,488 Python tests passed, six
skipped; inference Swift ran 208 tests with 10 skips, MLX Swift 1,013 with 177 skips, and
Studio Swift 1,004 with 50 skips. All suites reported zero failures. Installed-checkpoint and
other optional qualification tests retain their explicit opt-in skips; the six actual Swift
generation checks above are separate evidence. The separate final app opens the isolated
project, retains its controls and take statistics, and plays the accepted take to its endpoint.
Those October 8 checks did not close the older Ingredients composition failure. The user’s subsequent October 8
visual approval closes the retained complete FP16 VSA review separately.

## October 9 Ingredients schedule correction

The Dev Ingredients adaptive schedule formerly counted 10,752 combined target/reference tokens
instead of 5,376 generated tokens for the frozen 768 × 448/121-frame case. Sampling, preflight
and execution metadata now consistently use the generated grid. Transformer admission still
counts all reference rows. An independent 31-sigma fixture reproduces the original mismatch and
passes after correction; explicit overrides and fixed schedules are unchanged. Thirty focused
Swift tests report zero failures and one installed-weight opt-in skip. The unchanged-input run
executed all 90 audiovisual forwards with the expected 31 sigmas, publishing 121 frames and
finite stereo audio. Two decoded previews, monotonic progress and ordered stage release passed
without Python inference. Observed launch-to-exit time was 2489.976 seconds, active MLX peak
4152005564 bytes and worker physical peak 5586257336 bytes, excluding FFmpeg. The user was working
in the background, so this is not an isolated performance comparison. All nine sampled frames
show one woman instead of Beowulf and Hrothgar: scene quality failed. This Dev mix remains
unqualified and developer-only; the accepted official 2.5 default is unchanged.

Bounded diagnostics recovered the entire positive prompt from its retained token IDs and compared
actual trained positive video/audio contexts with an independent reference. Positive relative L2
errors were below 0.000003. Negative audio missed the predeclared absolute-error limit in four
learned-register elements, so blanket text-encoder parity is not claimed. All sixteen static-guide
latent planes match a separate Swift still encode within Float32 roundoff. The same still latent
also matches the retained independent trained Python encoder, with relative L2 0.000003908.
The complete first-block witness agrees with independent Float32 factorized-LoRA mathematics
(video/audio maximum absolute errors 0.000002623/0.000007153). A subsequent all-48-block complete
positive denoiser witness uses actual Dev Q8 weights and the legacy adapter with small synthetic
latent/text inputs. Against independently aligned Float32 base/factorized-LoRA mathematics,
video/audio maximum absolute errors are 0.000127196/0.000003636 and relative L2 errors
0.000062066/0.000001149, both within the existing generic component limits. This covers full-stack
norm/attention/modulation arithmetic at one timestep; it excludes learned text encoding, guide
VAE, CFG/STG perturbations and the sampling trajectory. It is not composition approval.

Later version-17 corrections preserve raw Float32 sigmas before timestep embedding and
clean-prediction conversion, and match the publisher's Euler Float32/BF16 rounding boundaries.
These corrections are limited to the explicit Dev Ingredients path; previously qualified ordinary
guided defaults remain intact. No new Dev render followed those precision corrections. The earlier
woman/omitted-character failure is retained, and optional Dev compatibility quality stays unresolved.

## October 9 explicit ancestral Ingredients control

The historical positive-only ancestral Ingredients feature is now available in the shared Swift
renderer and Studio's existing **Full-resolution single-stage sampling** override. Explicit
`config.single_stage_sampler: "euler_ancestral"` compiles to version 18, with eight conditional
predictions, eta 1, noise scale 1, split-key seed-plus-10000 noise, BF16 state with Float32 stepping,
and no refinement/upscaler. Its canonical recipe uses eight stage-one updates and zero stage-two
updates. The existing version-11 CFG++ option retains sixteen predictions with fixed empty
unconditional text; the inherited deterministic/version-6 recipe and approved official 2.5
setup default are unchanged. Projects/export retain explicit policy. Negative prompts, partial
CFG++ schedules and timed/generated slots reject before media preparation. Five focused Studio
regressions pass. Final core, Studio and workflow validation passes: 3,488 Python tests passed
with six skips; Swift inference ran 208 tests with ten skips, MLX 1,024 with 177 skips, and Studio
1,009 with 50 skips. All suites report zero failures. Installed-model opt-in checks retain their
explicit skips; the complete generated diner clip is separate runtime evidence.

A complete 768 × 448/121-frame/24-fps job with the supported older adapter executed exactly eight
conditional and zero unconditional forwards. It published finite, nonzero stereo audio and a
live decoded preview, removed that preview on completion, and released text, transformer,
video VAE and audio VAE in order without Python inference. Launch-to-exit was 235.5778 observed
seconds; peak active MLX was 4116960076 bytes and worker physical peak 5471257992 bytes, excluding
FFmpeg. User background work was active, so this is not an isolated performance comparison.
Nine sampled frames retain two distinct aliens throughout the diner scene with changing
mug/espresso actions and no animated reference board. Agent sampled composition review passes;
the owner approved the clip on October 9. This restores a missing supported distilled sampling
feature, separately from the optional Dev experiment. The fixed checklist is now 7/7 closed by
acceptance-item count; no Torch/ComfyUI pixel parity or all-composition quality is claimed.

Typed Studio preparation produces the same ancestral recipe contents as the completed worker
job. Native export/reopen, one actual frozen-worker preflight, retained receipt adoption and
zero-call resume pass with media hashes unchanged. Adoption reuses the existing generation;
it is not a second headless render. The actual shared ComfyUI Swift-worker bridge also passes
preflight for the frozen recipe; no new graph render is claimed. Final test execution exposed a
subprocess fixture startup race: its 150 ms timeout could end before the shell wrote its PID.
The test now checks that timeout separately from a bounded PID/reaping witness. Production
worker deadlines, sampler code and H3 performance policy are unchanged.

The separate final release passes nine actual packaged-worker model preflights, including both
Singularity profiles. Actual cancellation after the first text-encoding event exits 130 with no
sampling, take or preview. The isolated app shows ancestral 8 and CFG++ 16, zero refinement,
save/reopen persistence and reset. The retained take plays to its five-second endpoint with
its original statistics. An export made through the app menu passes the bundled CLI preflight
with Python unavailable. No complete inference was repeated for these packaging checks.

## Current H3 integration and performance

The later signed-v19 retained-FL grouped-Q/K/V candidate took **809.302 seconds** against the
unchanged **793.288-second** Draw Things limit. Every decoded RGB pixel and PCM sample,
progress, previews and stage release passed; the speed gate failed. Its active MLX peak rose
to **45.48 GiB** and worker lifetime physical peak to **49.13 GiB**. WindowServer exceeded the
conservative CPU observer threshold in all 395 samples, versus 11/390 in the prior FF run;
this confounds attribution and does not turn the result into a pass. Grouped preparation was
reverted to the qualified v18 source, with exact source/bundle binding checked. The unsuccessful
attempt stays retained. An interleaved installed-FL feed-forward tile-size screen found no
repeatable warm speed gain and was also not promoted.

October 8 signed-v18 closes the original dense still Ref2VA gate. The unchanged 1376 × 768,
124-frame recipe completed in 942.041 seconds against the fixed 998.675-second limit and
strongest Python control of 951.119 seconds. Sampling took 791.290 seconds and video decoding
120.679 seconds. Whole active MLX peak remained 7.16 GiB; worker lifetime physical peak rose
to 12.07 GiB with allocation reuse, below the frozen memory limits. Complete accepted RGB/PCM,
monotonic progress, live previews, cleanup and stage-release checks passed. All four original
cases now have passing retained qualifications across worker versions; not all were rerun on v18.
The quieter desktop is a timing confound, so the 9.18% reduction from v17 is not attributed
entirely to code. Previous failed attempts stay failed.

V18 uses smaller 1024-row signed-I8 decode windows and a RAM-admitted temporary Metal pool
for eligible prepared ordinary H3 execution. The soft limits are 1/2/4 GiB on 64/128/256+ GiB
hardware when available memory and the recommended GPU working set permit them; other cases
retain the conservative limit. This pool excludes retained weights and active arrays, clears
at evaluation and stage boundaries, and is reported separately. Observed pool use can exceed
the soft limit: the dense test observed 4.40 GiB at a 4 GiB limit. Active-array peaks did not rise.

The v18 exported-Studio first-frame recipe took 797.331 seconds versus the retained Draw Things
793.288 seconds. The strict speed gate failed by 4.043 seconds / 0.51%; exact complete media,
previews, progress and cache release passed. This was a signed packaged-worker CLI generation,
not a GUI generation. Its worker physical peak was 48.02 GiB with the explicit 48 GiB weight
budget, versus DT's differently scoped sampled app footprint of 16.13 GiB. The new app passed
retained-take playback, save/restart/file-reopen and a fresh native headless export/preflight;
that export contained the exact timed recipe and current bundled workers. Installed cancellation
exited gracefully without output, staging, preview or owned-child leftovers. The recorded gate
does not become a pass because the remaining difference is small.

October 8 signed-v17 Studio completed the retained 1344 × 768/124-frame first-frame recipe in
861.363 seconds, versus 891.733 seconds in v15 (30.369 seconds, 3.41% less whole-job time).
Sampling took 707.681 versus 732.259 seconds. The prepared recipes were identical: BF16 FL
weights, full-strength FL Turbo, seed, prompt, first-frame bytes, four Euler evaluations,
Sol policy, 48 GiB transformer cache and FP32 video decoding. Complete decoded RGB and PCM
were byte-exact. The worker reported 2394 actual MPP calls, six verified geometries and no
rejections. Whole MLX peak was 43.92 GiB; worker lifetime physical peak was 45.17 GiB, similar
to v15. Cached weights released before decoding; progress and all 124 decoded-frame totals
passed. This was a real Studio generation. The user approved the exact linked FF take on October 8;
the private review receipt binds that approval to the verified artifact hash.
Draw Things took 793.288 seconds, leaving a 68.075-second/8.58% native gap. This closes 30.85%
of the previously remaining timing deficit, not 30.85% of migration work. Serial timings retain
OS/file-cache and desktop uncertainty; native BF16/Euler and DT Q8/DDIM Trailing differ.

October 8 signed-v17 FastH3 VSA qualification passed the unchanged frozen speed, memory and
complete-media gates. Launch-to-exit time was 133.276 seconds against the 137.793-second limit
and strongest Python control of 131.232 seconds (1.56% slower, within the fixed 5% band).
Whole MLX peak was 4.494 GB; worker lifetime physical peak was 5.285 GB. Every decoded RGB
pixel and PCM sample matched the retained accepted clip. Live previews, progress and preview
cleanup passed. One WebKit CPU-load observation occurred among 65 samples; no build or other
inference ran concurrently. This packaged-worker CLI run closes the VSA gate, not the dense
Ref2VA gate or Draw Things comparison. Three of four frozen cases now have a passing retained
worker qualification; this does not qualify every case on v17. Earlier failed attempts remain
failed, including a 151.534-second v17 run that overlapped a test build.

The subsequent signed-v17 dense still Ref2VA replay took 1037.260 seconds against the unchanged
998.675-second limit: speed failed by 38.585 seconds. Sampling took 887.347 seconds and video
decoding 129.520 seconds. Every accepted decoded RGB pixel and PCM sample remained exact.
Whole MLX peak was 7.693 GB and worker lifetime physical peak 9.216 GB; both memory gates,
monotonic progress, live previews and preview cleanup passed. The conservative activity observer
flagged WindowServer CPU load in all 506 samples. This is a desktop-load confound, not proof of
the cause and not a reason to mark the speed gate passed. No build or second inference ran
alongside the replay. One of the two previously open frozen speed gates closed this turn;
three of four original cases have a retained pass. These percentages count benchmark cases,
not migration effort. Dense Ref2VA and the remaining Draw Things timing gap are still open.

October 8 corrects a missing FF runner flag for the existing hardware-gated MPP projections.
Ordinary FL2VA now uses the same first-use BF16 verification policy as T2VA and still Ref2VA;
refinement and continuation remain excluded. An installed 38937-row FL block with full-strength
Turbo passed complete output bit equality, with six verified geometries and no rejected geometry.
Two alternating repeats measured 3.561/3.564 seconds for ordinary MLX versus 3.441/3.456 for
accelerated execution (about 3.2% lower block time). The Studio result above qualifies complete
execution of this routing fix; the component probe alone does not establish whole-job speed.

October 7 follow-up adds explicit Sol admission for ordinary rank-64 BF16 FL2VA image/keyframe
jobs and a bounded stage-local transformer weight cache. The cache defaults to zero; allowed
budgets are 8/16/32/48/64/96 GiB with available-memory/GPU checks and a separate working reserve.
Installed FL weighted-block execution passed at the real 38937-row geometry, including exact
dense-hook parity and repeatable Sol output. The final corrected Studio FF run completed in
891.733 seconds versus 1007.169 streamed/dense (11.46% lower), with sampling 732.259 versus
861.736 seconds (15.03% lower). Worker lifetime physical peak rose from 8.33 to 45.49 GiB;
retained block weights were 37.64 GiB, with 50 loads and 150 hits. Actual 90 Sol/110 dense
consumers completed; sampling ended with 48 active MLX bytes and 0.505 GiB footprint before
decoding. DT took 793.288 seconds: native remains 12.41% slower, with distinct weight/sampler
and memory-counter scopes. Combined Sol/cache attribution, broader performance and human
review of this new FL clip remain open. The timed result's premature release flag was corrected
separately with installed I8/BF16 retirement tests; no full clip was rerun for that reporting fix.
A failed first attempt exposed an overlooked weighted-block curve-rank guard after
two dense evaluations; the failure is retained and the execution regression now covers that guard.
It is not a successful timing result. No quantization change or Python inference fallback is added.

The explicit Sol attention option is integrated in native recipes and Studio; dense remains the
default. Its fixed version-1 policy admits ordinary independent signed-I8 Ref2VA with one BF16
Turbo adapter at strength 1, four Euler evaluations and Drop AdaLN, within 40000 packed rows.
The final signed v13 app completed the saved-policy 1376 × 768/124-frame Sol job in 841.856
seconds, versus its dense run's 1008.059 seconds (16.487% less whole-job time). Sampling took
697.240 versus 868.743 seconds (19.742% less). Whole MLX peak was unchanged at 7.693 GB;
worker physical peak was 9.058 versus 9.402 GB (3.657% lower). Complete decoded video and
PCM match the human-approved private Sol clip exactly. Actual 90 Sol/110 dense dispatch,
monotonic progress, seven preview revisions and staged release passed. The separate Studio
validation app passed picker, save/reopen, reset and accepted-take reopening checks. Its real
exported job passed packaged native CLI preflight with the matched 39954-row reference layout;
that exported job was not rerendered. Core/Studio validation passed with zero failures.

Sol is approximate and opt-in. These first attempts used the same signed worker and creative
recipe, with uncontrolled OS/file caches and desktop activity. No Draw Things runtime parity is
claimed. Sol does not close an older dense exact-media gate. V13 FastH3 VSA took 142.456 seconds
against the fixed 137.793-second limit; dense Ref2VA took 1008.059 against 998.675 seconds.
Both speed gates failed. Complete accepted RGB/PCM remained exact and both memory peaks passed.
October 7 original speed qualification was two of four cases; memory qualification was four of four.

The correctly bound native Fast diagnostic took 133.015 seconds with exact retained RGB and PCM,
below the unchanged 137.793-second limit. This is worker evidence, not final installed-app
qualification. The older incorrectly bound diagnostic and all earlier failed gates stay excluded
or failed. Do not attribute diagnostic build/runtime differences to a new sampler algorithm.

The retained exact H3 implementation uses staged Swift MLX execution: one Qwen page, one ordinary
or two packed FastH3 transformer blocks, then video and audio decoding. Hardware/task-gated MPP
uses empirical first-use BF16 verification; trained VSA routes are preserved. No automatic Python
inference fallback is added. The retained v10 qualification completed all four frozen FP32 recipes; two speed gates failed.

Earlier signed-worker comparisons remain historical: v7 T2VA took 226.467 seconds versus the
strongest Python control's 301.807 (25.0% faster); Dense took 165.314 versus 218.777 (24.4% faster).
Both retained exact media and lower whole MLX/worker physical peaks. V9 VSA took 138.452 seconds
versus 131.232 and failed its fixed 137.793-second speed limit by 0.659 seconds. Its exact media
and lower peaks do not satisfy the failed speed gate. The C5 four-case qualification does not
qualify a later worker. Failed attempts and comparator scopes remain preserved.

An explicit experimental FP16 video-decoder setting is integrated through Studio and native
recipes. Swift MLX with `low_memory_bf16` is required; FP32 remains the default. One complete
1376 × 768/124-frame saved-latent pair took 110.418 seconds in FP32 and 98.153 in FP16 (11.1%
less decoder time). Peak MLX was effectively unchanged, 5.69967 → 5.69933 GB. Full RGB measured
65.504 dB PSNR and maximum 8-bit channel difference 2. Sampling/audio inference did not run;
this is neither byte-exact output nor a whole-job speed/memory claim. Human review is separate.

October 8 complete FP16 worker check: the accepted FastH3 VSA recipe at 672 × 384/124 frames
was replayed with only decoder precision changed. Memory mode, model, prompt, seed and sampling
remain unchanged. The packaged Swift worker completed in 146.758 seconds with 3.79 GiB active
MLX and 4.34 GiB physical peaks, excluding FFmpeg. Actual decoder precision is FP16; progress,
six live preview revisions, preview cleanup and ordered stage release passed. Complete lossless
and muxed audio match the retained FP32 clip exactly. Published RGB24 measures 39.289 dB PSNR
with maximum channel difference 62; these encoded-video metrics differ from the raw saved-latent
comparison above. Four sampled frames and the largest-error frame show no gross defect in agent
review. The user approved this complete retained clip visually on October 8. This is a representative
functional and visual qualification, not an isolated
speed comparison or all-task quality approval. FP32 remains the default.

The retained signed v10 worker completed all four frozen FP32 recipes. T2VA and Dense passed the fixed strongest-Python
speed band and both lower-peak gates. VSA and Ref2VA failed the unchanged speed gates. All four retained every accepted
software-decoded RGB24 pixel and PCM Float32 audio sample, and both whole-worker memory peaks were lower than all pinned controls.
Exact media and lower memory do not close either v10 failed speed gate. Later v17/v18 retained
qualifications close the four original cases; they do not change these historical outcomes.

| Retained v10 FP32 case | Swift / strongest Python seconds | Swift delta | Whole MLX / worker physical GB | Time + memory gate |
| --- | ---: | ---: | ---: | --- |
| T2VA · 768 × 448 | 223.538 / 301.807 | -25.933% | 4.553 / 5.375 | Passed |
| FastH3 Dense · 672 × 384 | 160.404 / 218.777 | -26.682% | 4.494 / 5.288 | Passed |
| FastH3 VSA · 672 × 384 | 155.320 / 131.232 | +18.355% | 4.494 / 5.226 | Speed failed; both peaks passed |
| Still Ref2VA · 1376 × 768 | 1054.353 / 951.119 | +10.854% | 7.693 / 9.116 | Speed failed; both peaks passed |

| Remaining current-worker check | Status |
| --- | --- |
| Progress, preview, ordered release, cancellation and recovery | v10 cancellation/recovery and ordered release passed; v11 installed continuation progress correction passed |
| Inherited FFLF/initialized/continuation media and context | v10 media/context passed; v11 continuation retained exact media/context and published-frame progress |
| Installed-app save/reopen | v13 Sol picker, save/reopen, reset, accepted take and matched native export/preflight passed; exported job was not rerendered |
| Combined validation and staged commit gate | Final-source core/Studio validation passed; exact staged manual review remains required before commit |

The signed v11 app completed another FastH3 VSA run in 144.081 seconds against the unchanged
137.793-second limit: speed failed; complete decoded media remained exact. Whole MLX peak was
4.494 GB and worker lifetime physical peak 5.332 GB, both below the frozen Python controls. This
observation does not replace or correct v10. V11 continuation completed in 236.723 seconds with
90 raw frames, 22 context frames and 68 published frames; all decode events used the published
68-frame total with monotonic progress. Its media and saved context were exact, and four live
preview revisions were observed. This closes the installed continuation-progress regression,
not a matched performance comparison. The 1 MP Ref2VA recipe was not rerun in v11.

VSA and Ref2VA failures remain failures despite exact media and lower memory. Ref2VA's measured
extra time is in sampling, not video decoding. No corrected timing or source-causation claim is applied.

October 7 component probes did not close those failures. Dense BF16 projections were 3.27% slower
than packed Q8; FP16 projections were 8.68% slower. Guarded half-QK attention was 12.27% slower
than native attention and increased the component MLX peak by 281.8 MB. These probes are not
enabled in Studio. A later kernel-only half-QK test remained 8.76% slower than native attention.
Half-score variants and a local-reduction correction also failed their speed gates; all private
attention prototypes were removed from active source. MPSGraph copy bridges and precompiled Q8
library cache priming also failed their declared component speed gates.

A direct exact-output Qwen diagnostic took 8.229 seconds, followed by an unchanged-binary repeat
at 2.107 seconds. A separately bound instrumented run took 2.093 seconds: 0.861 seconds loading
all 50 layers and 0.718 seconds computing them, plus setup and cleanup. File residency was not
controlled; these diagnostics do not replace either adverse whole-job result. The Ref2VA source
audit also found five 8192-row feed-forward chunks per Swift block versus an unchunked Python
control. Larger feed-forward batching saved only 0.62% in the synthetic two-block test and failed its declared speed gate. The distinct head-sliced attention layout was 18.46% slower than native MLX; paired AdaLN saved 0.085 seconds across all 50 tables, below its 0.5-second gate. A larger Metal command buffer threshold was 0.45% slower. None is promoted; rejected prototypes and diagnostic instrumentation were removed. These 39,309-row synthetic Ref screens do not qualify the 39,954-row installed recipe. The strongest Python Ref control uses one block with prefetch disabled.

The signed v12 worker completed fresh VSA and 1 MP Ref2VA tests with exact accepted RGB24/PCM Float32
media, live previews, actual dispatch checks and ordered stage release. VSA took 145.570 seconds;
Ref2VA took 1,021.472 seconds. Both failed the unchanged historical limits of 137.793 and 998.675
seconds. Whole MLX / worker physical peaks were 4.494 / 5.301 GB for VSA and 7.693 / 9.300 GB for Ref2VA.

Fresh original Python controls on the same current software and recipes took 137.589 seconds for
VSA and 1,016.080 for Ref2VA. Swift was 5.801% and 0.531% slower respectively. Ref2VA Python used
12.142 GB whole MLX and 24.872 GB worker physical memory; Swift used 36.641% and 62.607% less.
These current-condition comparisons do not replace the strongest historical controls or qualify
the failed historical speed gates. Complete decoded media matched the preserved Python output.
A preserved C5 worker also completed the current VSA recipe in 137.718 seconds; that result does
not qualify v12. Desktop activity and OS/file cache residency remain uncontrolled.

First-pass attribution isolated the Fast difference to preparation and evaluation one; later
v12 sampling passes were faster than C5. An all-50 AdaLN test with two fresh process orders
showed deferred loading faster in both orders, so no loader reversal is justified from total
setup time alone. A combined Ref full-feed-forward/cache prototype gained 2.409% in its bounded
fixture, below the declared 3% screen, and increased active MLX by 2.466 GB. It was removed.
No Draw Things or h3.c runtime parity is claimed. Later v13 validation passed; staged review remains required.

See [current H3 policy and measurements](studio/README.md#swift-h3-performance-follow-up).
Whole performance closure, other hardware and Draw Things runtime parity are not claimed.
LTX source and qualification are unchanged. Earlier dated observations below retain their scope.

Earlier October 6 comparison — Swift H3 indexed attention and LTX confirmation: BF16/D=128 trained VSA now
reads selected padded tiles directly in Metal, with unchanged routing, compression and dense
prefix attention. The frozen attention and installed-block outputs remain exact. One fresh
Swift pair retained every video pixel/audio sample and ordered stage release; sampling fell
156.974 → 118.577 seconds. Total time fell 228.504 → 170.406 seconds, partly from unchanged
text/preparation stages warming; do not attribute the entire change to attention. Whole MLX
peak remained 4.611 GB, and worker physical peak was effectively unchanged at 5.254 → 5.262 GB.
The contemporary grouped-SDPA Python control took 142.594 seconds: Swift remains 19.5% slower,
with lower whole MLX/physical peaks than Python's 6.064/14.475 GB. The speed gap remains open.
Current LTX FFLF took 178.540 seconds in Swift versus 180.775 in Python at 1344 × 768,
89 frames, seed 43 and the same first/last images. Its fixed +5% time and lower-memory
confirmation passed; native pixels/audio match the retained accepted take. Swift/Python
peaks were 5.911/12.425 GB MLX and 8.822/12.636 GB physical. This qualifies that fixed
recipe, not every task or hardware. All five full executions passed media verification with
no swap growth; desktop activity and OS caches were uncontrolled. Native jobs had Python
unavailable. Focused tests cover partial tiles, route/feature layouts and cancellation;
no model settings or Automatic selections changed. See
[current measurement scopes](studio/README.md#swift-h3-indexed-attention).

Swift H3 activation ownership, 2026-10-06: consumer-owned timestep gathers and separate
attention/feed scopes preserve arithmetic and evaluation barriers. Three fresh Swift
control/candidate pairs passed exact decoded video/audio equality and ordered stage release
with Python unavailable to inference. At 1376 × 768, five seconds and four Turbo evaluations,
Ref2VA whole MLX peak fell 13.482 → 9.093 GB (32.6%) and worker physical peak fell
14.508 → 9.656 GB (33.4%). Time was effectively unchanged, 1003.068 → 999.702 seconds.
VSA/T2VA sampling allocation fell 12.7%/27.4%; decoder peaks left whole allocation unchanged.
Their total times were 216.731 → 210.200 and 340.108 → 337.196 seconds. These are single
ordered pairs under desktop activity and uncontrolled OS caches. No swap growth occurred.
The fixed installed block retained its frozen output and passed a new 2.6 GiB allocation bound
that failed before the fix. Rejected batching/gather/cache experiments were reverted before
full renders. This qualifies the measured H3 memory reduction, not full speed parity or
other canvases. LTX source and qualification are unchanged; the VSA speed gap remains open.
See [measurement scopes and limitations](studio/README.md#swift-h3-activation-ownership).

Retained audiovisual review, 2026-10-05: the user approved all ten linked review fixtures:
FastH3 Dense, corrected VSA, VDN50, two-character/two-voice MSR V2, Scene V2, LTX learned
movie upscale, H3 initialized refinement, Motion Fidelity, learned 1920 × 1088 spatial
refinement and the nineteen-evaluation Canny Fun boxing clip. This closes motion/audio
review for this ten-fixture packet without another generation.
It does not qualify additional seeds, resolutions, conditioning mixtures or performance.
FastH3 and VDN remain explicit experimental selections outside Automatic.

FastH3 loading follow-up, 2026-10-05: pinned owned Q8 pages now materialize each consumed
factor through lazy MLX file handles. The complete installed-block oracle remained exact
within its fixed speed/allocation bounds. New frozen Dense and VSA runs retained every
decoded video pixel and audio sample. Dense total changed from 206.4 to 178.6 seconds;
VSA sampling changed from the prior optimized 175.6 to 162.4 seconds and total from 248.0
to 237.1 seconds. VSA still exceeds its original 234.1-second Swift result and a fresh
150.2-second Python comparator. Whole MLX peak stayed 4.61 GB; observed lifetime physical
peaks increased to 5.33 GB Dense and 5.84 GB VSA. No memory or universal speed win is claimed.
Initialization varied, and desktop load/OS caches were uncontrolled. A larger attention-batch
candidate missed its complete-block speed target and increased allocation; it was reverted
without generating a movie. Other H3 source formats and attention batching remain unchanged.

Matched performance follow-up, 2026-10-05: seven planned Swift/Python pairs completed with
frozen creative inputs and checkpoint identities, complete media decoding, and separate physical
and MLX peaks. LTX timing differences straddle zero across opposite orders; the H3 T2VA gap
shrinks from 28.3% to 5.5% with different desktop load. Ref2VA is 8.2% slower with 39.7% lower
physical footprint but 11.0% higher MLX allocation. FastH3 Dense is 7.3% faster; original VSA
is 52.2% slower. The exact-output correction reduced sampling to 175.6 s and its MLX peak
to 3.11 GB, but total time was 248.0 s with larger initialization costs. Full speed parity
remains open; every decoded video pixel and audio sample matches the original.
See the [complete measurement conditions](studio/README.md#matched-swiftpython-measurements-october-5-2026).
These comparisons do not close uncontended performance or broad audiovisual acceptance.

Swift feature and host-route qualification, 2026-10-05:

- FastH3 Preview v1 Dense and trained VSA now run through explicit Swift Studio T2VA presets.
  Both reuse the pinned installed affine-Q8 pages in place, execute four Euler evaluations,
  and reject unsupported references, LoRAs and continuation before weighted work.
  Actual new Studio generations passed seven decoded previews, take acceptance and save/reopen
  with Python unavailable. Sampled frames 0/62/123 were coherent. These presets remain experimental
  and excluded from Automatic. The retained Dense/VSA clips received human motion/audio approval
  on October 5; broader seed acceptance remains open.
- VDN50 now has guided Studio setup and explicit selection. Its real 124-frame Studio take passed
  seven previews, acceptance and save/reopen with the fifty-evaluation schedule and only its
  standard strength-1 adapter. VDN8 retains its original-width input grid and two required adapters.
- MSR V2 and VDN8 each completed an actual exported Studio job through the CLI and an actual saved
  ComfyUI API prompt through the recipe-backed Swift node. Every video, audio and muxed movie file
  matched the previously reviewed Studio output byte for byte. Full decoding and read-only
  StudioStore reopening passed. VDN8 also delivered 27 observed live ComfyUI progress updates.
- Scene-v2 completed a real two-shot/five-anchor Studio generation, acceptance and save/reopen.
  The scene leader's strict boundary policy now reaches the worker. Movie upscale completed a
  real Studio learned 2×/three-evaluation refinement, progress, previews, acceptance and save/reopen.
  Both retained their complete frozen workloads and reproduced all three baseline media files
  byte for byte, including source PCM. The scene published 96 frames at 384 × 256/24 fps;
  upscale published 49 frames at 768 × 512/24 fps.
- Native execution retains exact evaluations, streamed weights, activation reuse and staged
  unloading. Python EasyCache, hierarchical BlockCache, trajectory prediction/replay and Python-only
  optimizer switches are explicitly outside the Swift feature set. Native recipes reject those
  settings before weights; maintained composable Python graphs keep their existing contracts.

| New H3 Studio take | Evaluations | Worker seconds | Peak MLX allocation | Peak Swift process footprint |
| --- | --- | --- | --- | --- |
| FastH3 Dense | 4 | 209.049 | 4.391 GB | 5.782 GB |
| FastH3 trained VSA | 4 | 278.324 | 4.391 GB | 5.048 GB |
| VDN50 | 50 | 2505.032 | 4.958 GB | 5.983 GB |

These are functional runs at 672 × 384, 124 frames/24 fps, not matched performance benchmarks.
Memory uses decimal GB and excludes FFmpeg and host processes. All four weighted stages released
in order. VSA's first functional take had visible corruption; it was rejected for quality.
The corrected worker preserves the trained signed, unbounded linear compression gate and a
BF16-compatible attention mask. Focused regressions reproduced both failures before the fixes.
Final H3 feature checks executed 33 tests with two optional skips and zero failures.
Previously completed Dense/VDN proofs are retained: subsequent fixes changed only VSA mathematics.
At this historical checkpoint the original 31-item ledger remained 29/31; matched performance and
broad audiovisual acceptance were not completed by this separate feature/route qualification.
Clean-machine acquisition of all
components remains separate. See [current Swift controls](studio/README.md#current-swift-controls-and-qualification).

Xcode 27 source-build compatibility follow-up, 2026-10-05: app/worker packaging and validation
explicitly retain SwiftPM's `native` build system after Swift 6.4 changed the default to
SwiftBuild. A tiny Metal compile/link preflight now precedes the existing SwiftUI macro probe
and full app build, reporting missing Metal components before expensive compilation.
47 focused tests pass across toolchain selection, app/helper packaging, validation routing
and README contracts. The README now places setup before expandable qualification history.
Standalone worker builders, the optional Draw Things helper and its corresponding-source
rebuild script also retain the native build system and expected artifact paths.
After license and Metal component setup, the release app built successfully with Xcode 27.0,
Swift 6.4 and macOS SDK 27.0 on macOS 27.0. Its packaged signature, isolated GUI launch and
packaged MSR V2 worker preflight passed. Combined core/Studio/remote validation passed:
3,264 Python tests (six skips), 208 shared Swift tests (ten skips), 751 MLX tests (121 skips),
972 Studio tests (47 skips) and 59 Draw Things tests (four skips), with zero failures.
The Swift totals are 1,808 passed and 182 skipped across 1,990 executed tests.
The explicit native build-system option is supported but deprecated in Swift 6.4; future
SwiftBuild adoption needs separate Metal discovery and packaging qualification. This build
and launch check does not establish new model quality, speed, memory or clean-Mac qualification.

Current Swift feature scope 2026-10-04: native H3/LTX defaults and the previously qualified
Studio/CLI/saved-Comfy route/lifecycle evidence remain distinct from new creative contracts.
At that October 4 checkpoint the original 31-item migration ledger had 29 completed checks;
matched performance and broad quality remained open. Its fixed denominator does not absorb the
separate 22-item remaining-feature
inventory or turn CPU/header admission into completed generation. Migration was incomplete at that checkpoint.
A final-app isolated clean-registry reuse check passed in 8.177 seconds: the then-current 23 catalog contracts,
eight setup/header cases, completed Dev-directory adoption, Turbo import and Diffusion VAE
component adoption. Python/runtime were intentionally unavailable; no network, inference,
conversion rerun or weight copies occurred. This qualifies installed-component reuse and header
admission, not fresh clean-machine acquisition of every checkpoint.

New LTX Dev guidance, learned automatic timing and ordinary timed/generated keyframes passed
CPU numerical/contract checks. One real HQ/automatic-duration job with images at frames 0/7
and two stage-one-only slots completed 93 + 3 observed transformer evaluations, 57 output frames
at 768 × 448/24 fps, in 321.427 worker seconds. Its exact causal audio count was 113,760 samples,
2.370 seconds versus 2.375 seconds of video. This is one combined execution, not broad quality
or an isolated performance benchmark. Scene-v2 interior/terminal images (32 global anchors,
256 MiB retained-reference budget), ordinary full-resolution single-stage CFG++ and standalone
movie upscale/refinement have focused CPU tests and current signed-worker headers. Their new
representative functional takes completed: ordinary balanced CFG++ 49 frames, a two-window/five-anchor
source-PCM scene 96 published frames, and learned 2×/three-evaluation movie refinement 49 source frames.
All were game-active functional runs, not clean benchmarks or broad quality/host approval.
A native StudioCore export reproduced all three direct-baseline media files byte for byte;
zero-generation resume and actual StudioStore.load reopen passed without Python model inference. Unsupported scene mixtures
continue to reject; existing ordinary recipes retain the eight-image limit.

H3 now exposes reference pixel budgets/density/placement and soundtrack replacement, signed
ordered eight-adapter stacks with explicit layout/deferred activation, complete joint-latent
saving/refinement and experimental native Motion Fidelity. Focused engine/Studio checks cover
strict sources, compatible task/schedule, publication timing and result acceptance. These new
integrated creative packets completed all eight functional executions; sampled interpolation 03
had severe ghosting and Fun 08 was soft. Corrected learned spatial-v2 also completed 1920 × 1088,
73 frames/three standard suffix evaluations/no LoRA with source PCM exact and staged release.
Its worker time was 1037.097 seconds and MLX/physical peaks were 14.391/15.283 GB excluding FFmpeg.
Sampled frames 0/36/72 were coherent without ghost/checkerboard. The user subsequently approved
this retained learned take's motion/audio on October 5; clean performance remains unqualified.
The older interpolation failure is a separate fixture. Legacy Q8 FL reuse and
`res_multistep` have separate real execution evidence; neither qualifies every paged source,
continuation, reference mixture or new refinement. Saved-tail formats/imports retain their own
source and model identities. Existing composable ComfyUI engines remain separate from the
recipe-backed native Swift worker.

At that checkpoint, native setup offered 23 pinned packages, including Dev source, its rank-450 refinement adapter,
the duration head and one-step Diffusion VAE. Raw Dev-to-Q8 conversion is native, bounded, cancellable and atomic;
one actual installed conversion took 170.4 seconds and Studio adoption checks passed.
Gemma/other source conversion routes and full clean-machine acquisition remain separately qualified.
Learned H3 upscaling is ported and has the scoped functional 2 MP result above. Ordinary H3
retains its 1 MP/40,000-row bound; explicit spatial-v2 has bounded 1920 × 1088/64,000-row/32 GiB
admission and does not promise maximum duration at maximum canvas.
Native Diffusion VAE now has CPU/header/release checks, tiny numerical comparisons and an actual
retained 1344×768, 89-frame decoder-only take with exact source PCM. The experimental tiled Metal
mode passed the same declared tiny numerical limits; it is not BF16/RGB byte parity or a whole-job
benchmark. The default convolutional VAE remains unchanged. Studio, headless and saved-recipe
Swift nodes preserve native DiffVAE selection and settings; the legacy typed composable Comfy generator
still uses its maintained Python model pipeline. Swift MSR V2 supports sparse image-linked
voice prefixes with its full adapter.
V1 remains a separate compatible visual-only contract.
Native VDN now has original Swift hybrid-attention algebra, complete 800-tensor branch admission,
all 208 original/363 Turbo adapter targets, original-width timestep-grid interpolation for pruned
H3 and explicit T2VA worker/recipe routing. Released eight/fifty-evaluation Euler schedules remain
separate; additional controls reject before weighted work. Installed numerical witnesses cover
blocks 0/49 and selected named PEFT projections. One 672 × 384, 124-frame Singularity eight-step
functional worker take completed in 528.85 seconds at 4.73/6.13 GB MLX/process peaks, with staged
release and decoded previews. The original Q8-paged H3 checkpoint, using its original-width SiLU
grid and both released adapters, also completed eight evaluations through the Swift headless route:
480.59 worker seconds, 4.73 GB MLX and 6.04 GB process peaks, 124 frames at 24 fps and
165,600 stereo samples at 32 kHz. Seven decoded previews and all four weighted-stage releases
were observed; full media decoding passed. Actual sampling cancellation returned exit 130,
with no published take or staging/preview residue. The fifty-evaluation variant passed installed
headless preflight but was not generated. Twenty-two focused VDN tests passed, including installed
branch, adapter and pruned-modulation witnesses. Concurrent test/build activity makes these takes
unsuitable for isolated speed comparisons. The original-Q8 eight-step boxing take received
human audiovisual approval on 2026-10-04. Studio now offers an explicit experimental VDN8
T2VA setup with linked pruned Q8 pages, released stage and original-width grid; the fixed
eight Euler evaluations and required strength-1 adapters survive preparation. Automatic
selection excludes VDN. Fifty-step Studio selection, endpoint/reference variants, broader
audiovisual quality and matched performance remain open; no default promotion or full-checkpoint
parity claim.
Packaged Studio VDN8 qualification 2026-10-04: guided setup/header/full-worker preflight passed
with installed weights linked in place. The three VDN-specific setup fields are explicitly
import-only; fresh acquisition is not qualified. The actual StudioStore generation completed 124 frames
and synchronized audio, delivered seven decoded previews, accepted the take and saved/reopened
its project with Python unavailable. Movie, silent video and WAV bytes exactly matched the
human-approved direct-worker take. Worker time was 541.67 seconds, with 4.73 GB MLX and
6.08 GB Swift-worker process peaks, excluding FFmpeg. This is an integration observation,
not an isolated speed comparison. The export retained the fixed recipe and passed actual
packaged CLI preflight; no additional exported CLI or ComfyUI generation was rerun.
The packaged UI showed the explicit preset, fixed 8/Euler controls, T2V-only selection,
page cache Off and inherited-override repair. References and fifty-step Studio admission remain gated.
Validation for this Studio delivery passed 2,951 combined Python tests (five optional skips),
207 shared Swift tests (ten optional skips) and 743 MLX Swift tests (119 optional skips), plus
compilation, lint, catalog and portable-workflow checks. The first Studio run caught four
catalog/acquisition assertions; the correction explicitly marks only the three VDN fields
import-only and retains every ordinary pinned-download check. Its final Studio profile passed
425 Python and 970 Swift tests (46 optional Swift skips), with no failures. Final guided setup
and packaged CLI preflight passed without Python inference. The final isolated package retains
the exact H3 binary from the qualified Studio render and its unchanged MLX Metal library;
no second generation was needed for the UI/catalog-only correction. The earlier separate
22-test installed VDN numerical selection had no skips. This does not change the historical
29/31 migration ledger.
Owner-approved access allowed the official 2.5 Ingredients payload and installed Swift header
preflight to pass. The first 121-frame native take omitted the second character. A prompt-only
follow-up retained both characters; the same prompt also retained both with Studio's unchanged
eight-forward default in 220.86 observer seconds at a 5.22 GB Swift-process peak, excluding FFmpeg.
The official 2.5 default two-character take received human audiovisual approval on 2026-10-04.
Other compositions, checkpoints and CFG++ sample quality remain separate; no general
framing/lighting or Dev-base parity claim. The current authored
2.5 workflow uses supported 2.3 Ingredients 1.3/distilled 8 CFG++; its retained native collage failure
is unapproved and has no proven engine cause. Prefix/one-projection witnesses are not full sampler parity.

Native LTX Diffusion VAE qualification 2026-10-03: default tiny decode passed unchanged
predeclared limits with 0.52145% relative L2, maximum error 0.03125 and RGB mean absolute error
0.0851 against the owned Python reference. Experimental query-tiled Metal passed the same gates
with 0.52469% relative L2 and RGB error 0.08668. Neither is BF16/RGB byte parity. Tiny component
decode time/MLX peak were 23.641 seconds/1.569 GB for staged Swift default, 3.801 seconds/0.390 GB
for experimental Metal and 4.391 seconds/2.456 GB for the resident Python reference. Load and
wrapper costs are separate; these are component measurements, not whole-job benchmarks.
The actual retained 1344 × 768, 89-frame/24-fps latent decoded in 93.4975 seconds, 96.4164 seconds
wall, with 26.140 GB MLX and 23.923 GB process peak excluding FFmpeg. Source PCM was exact;
24 parameter releases and zero retained parameter bytes were reported. Sampled frames 0/44/88
were coherent cup/stone views. No sampler rerun, full-size Python/Conv pixel parity, full-motion
listening review or user-quality approval is claimed. Conv remains the default.
Focused shared tests passed 45 cases with three optional skips, Studio passed 35 with 13 skips,
media passed two, and three installed header/first-block-failure-release/Metal operator checks passed.

Native exported Movie qualification 2026-10-03: an actual StudioCore export and packaged CLI
completed the retained learned/refinement recipe at 768 × 512, 49 frames/24 fps, seed 20261003,
three evaluations and strength 0.35. Worker/pipeline time were 42.236/40.730 seconds, with
2.128 GB MLX and 4.153 GB process peak excluding FFmpeg. The selected sidecar remained exactly
65,333 stereo sample frames at 32 kHz; video duration follows 49/24 independently of AAC padding.
All three take media files matched the retained direct baseline byte for byte. Resume produced
zero new/one resumed generation with media and event archives unchanged. Actual StudioStore.load
reopening invoked no worker. This establishes the tested exported route, not Studio UI generation,
broad quality or an isolated speed comparison. Its already successful header invocation was
validated against the actual CLI result schema without rerunning inference or changing the job.

LTX Ingredients authored sampling 2026-10-03: the explicit recipe option
`config.single_stage_sampler: "euler_ancestral_cfg_pp"` compiles to a separate version-11
Ingredients request. It implements rectified-flow CFG++ at CFG 1/eta 1 with eight updates
and sixteen serial conditional/unconditional transformer evaluations. Learned empty-text
contexts unload with the positive encoder before transformer execution; sampler state stays
Float32 while model input/time features use BF16. Reference restoration, raw unconditional
residuals, maximum-sigma limits, terminal behavior, cancellation/retry and extra activation
admission have focused tests. Saved version-6 recipes retain their previous mathematics.
Native seeded noise does not establish Torch/ComfyUI pixel parity. Real-model identity/scene
quality and matched performance remain open; this option is not enabled by default.
The controlled 768 × 512, 121-frame, seed-20260816 run completed in 559.29 worker
seconds at a 6.294 GB physical peak, excluding FFmpeg. All sixteen predictions, staged
unloading, accepted-project reopening and no-inference resume passed. All 121 reviewed
frames retained the white reference-board layout and invented text instead of the requested
shared hall scene. This is a failed scene-quality result, not a release qualification.
A second 768 × 448, 121-frame test used balanced character/location references on a black
board, the showcased prompt headings and adapter strength 1.3. Accepted-project reopening,
staged unloading and no-inference resume passed, but all 121 reviewed frames still animated
the board layout instead of composing the requested scene. Its 551.95-second worker time
and 5.572 GB physical peak were observed with another GPU application active and are not
an isolated performance comparison. That retained 2.3-adapter Ingredients take remains
experimental and not quality-approved.
The authored sampler now applies the checkpoint's learned marker to the first generated
latent frame, excluding the guide tail and audio. Three focused CPU tests verify row selection,
legacy defaults and trailing-slot arithmetic. This corrects a primary-code discrepancy;
the subsequent marker-corrected 121-frame sample still animated the board with invented text. The scene-quality gate remains failed. The native guide now encodes one RGB still and repeats normalized latents; static repetition itself follows the reference contract. Bounded spatial/temporal VAE context remains a separate numerical issue, not an established quality fix.

Latest LTX default regression 2026-10-03: the authored-sampler app's worker reproduced
the frozen 1344 × 768, 89-frame, seed-43, eight-plus-three-evaluation FFLF take with all
three media files byte-identical to the accepted Swift baseline. It took 172.76 worker
seconds (172.90 through verified publication), with an 8.844 GB physical peak and 5.903 GB
MLX peak, excluding FFmpeg from the physical counter. The earlier current-worker observation
was 203.39 seconds; no cause is established for that difference. The September 24 developer
median of 171.85 seconds and Python controls remain historical, not fresh contemporary controls.

H3 control encoder buffer lifetime 2026-10-03: evaluated normalization/intermediate arrays
now leave their scopes before the following convolution. On the actual 22-frame, 768 × 768
guide witness, the full Float32 latent bytes were unchanged. Peak MLX allocation changed
from 32.698 to 27.564 GB and process-lifetime physical peak from 37.806 to 32.672 GB.
Encoder time changed from 23.35 to 22.80 seconds in one fresh-process pair. This is a
stage-only measurement, not a new full 124-frame or nineteen-step generation benchmark.
The proposed convolution batching changed latent bytes and was rejected.

H3 video decoder materialization 2026-10-03: saved `normal` mode defers projection and
first-residual evaluations within each block; `low_memory_bf16` defers only projections.
Final block, tile and chunk boundaries remain evaluated. Direct Swift APIs with no mode
retain eager behavior. Two separate fresh-process ABBA comparisons on the same saved
124-frame, 768 × 448 latent matched every Float32 chunk and RGB8 hash. Normal mode reduced
mean decoder time from 51.976 to 38.930 seconds (25.10%); peak MLX allocation increased
from 4.455 to 4.801 GB. Projection-only reduced its paired mean from 50.892 to 43.058
seconds (15.39%), with a 4.459 GB MLX peak. These are decoder-only results, not whole-render
gains or qualification of higher-resolution peak memory. Packed weights remain resident only
inside the video stage and release before audio decoding. Worker metadata reports the mode,
evaluation policy, spatial batch and allocation-cache limit; the cache limit is not a total
memory cap. Those stage comparisons do not qualify every task or canvas; the newer functional
creative packets above do not establish broad quality or clean performance.

Swift H3 bounded weight reads 2026-10-03: small quantization metadata, normalization
weights, rotary frequencies, streamed biases and admitted LoRA factors now use buffered
reads. Quantized projection windows assemble at most 88,080,384 bytes through the existing
4 MiB read API; larger optional factors retain their mapped path. Cancellation and file
identity checks remain active between spans. A release probe with the real LightX adapter
preserved every checked BF16 tensor and complete block output: two warm full-block passes
took 2.30–2.41 seconds with mapped reads and 0.449 seconds with the bounded reads. Peak
MLX allocation was identical at 2.131 GB. A subsequent installed-app CLI run preserved
the frozen 608 × 352, 73-frame, four-evaluation recipe and all three original media hashes.
Worker time fell from 680.09 to 167.06 seconds; sampling fell from 516.00 to 95.43 seconds.
Peak worker footprint changed from 4.868 to 5.009 GB, while peak MLX allocation changed
from 4.267 to 4.208 GB. CLI wall time was 191.93 seconds and includes its separate
preflight. These are raw observations on the same generation contract, not a matched
machine-load claim or production-resolution quality approval.

The remaining checkpoint-admission marker reads now use the existing bounded buffered
API, preserving all schema and file-identity checks. An actual CPU-only comparison of
all 250 markers preserved every byte and JSON validation: mapped acquisition took
23.412 seconds versus 0.003689 seconds buffered. A separate decoder small-tensor
comparison saved less than one second and was rejected; decoder acquisition is unchanged.
The installed-app result above predates this admission-only change. The final worker also
completed a 1376 × 768, 124-frame Beowulf recipe in 1016.79 seconds, at a 14.879 GB
physical peak; an independent same-size A2V recipe took 1038.64 seconds and peaked at
15.020 GB. Both used four LightX evaluations and passed previews, acceptance and reopening.
A blind CPU transcription of the A2V output matched the selected source excerpt's recognized
words. These are individual observations, not matched speed comparisons or voice/lip-sync approval.

Swift H3 canvas admission 2026-10-03: the 1 MP 16:9 canvas is 1376 × 768 on the
32-pixel grid. Text/reference request checks, endpoint image loading, native keyframe/control
VAE entry points and Studio Fun preparation now accept that area consistently. The separate
40,000 packed-row guard remains. Focused request/media and Studio preparation tests cover
the admitted canvas and rejection beyond the current implementation budget. These header/media
checks do not constitute a production-resolution generation or quality qualification.

Swift H3 external-after seam preparation 2026-10-03: the timed opening image now
comes from the true final source frame on the same 24 fps grid, before temporal clone
padding. It uses an aspect-preserving 32-pixel grid bounded to a 256-pixel edge;
the square video-reference buffer remains separate. A real non-square CPU media
regression reproduces the former gray-border contamination and now passes, together
with independent seam-image admission and malformed-input checks (11 focused tests).
The prior robot continuation has a visible framing discontinuity and remains rejected
for seamless quality. A corrected 107-frame, 384 × 256 continuation completed in 155.57
worker seconds at an 8.142 GB physical peak. Reviewed frames retain the robot and table
without the former gray-border contamination. Seam texture changes and audio remain
separate quality checks; this does not establish seamless continuation generally.

Swift native defaults and H3 corrections 2026-10-02: absent H3/LTX 2.5 backend
preferences now select Swift; saved explicit false preferences retain legacy Python.
Missing workers and incompatible native tasks fail without fallback. Native LoRA import
and folder scans inspect bounded SafeTensors headers in place without Python or weight
copies. The installed 1.96 GB LightX adapter passed actual Studio import/scan/save tests
using its 73 KB header. Native scene frame-match conversion freezes the last frame strictly
inside the visible source trim and retains source/image hashes. Real-media trim, mutation,
cancellation, no-overwrite and save/reopen tests pass without Python.
H3 standard adapters retain their sampling count. Explicit or metadata-declared Turbo
resolves four evaluations/five sigma points when no editor override exists; incompatible
explicit settings or declared counts fail before weighted work. Studio import/preparation
and all four H3 runner preflights have focused header-admission regressions.

H3 Qwen still normalization now uses mean/std 0.5. Orientation-aware preparation chooses
a 32-pixel canvas close to the source aspect within the existing 65,536-pixel budget.
Ref2VA applies 0.999 visual noise augmentation and restores the owned Python MLX
condition-video/target-video/target-audio draw order; seeded PyTorch parity is not claimed.
Audio-only target initialization and clean saved-latent continuation remain unchanged.
Focused CPU golden tests pass; earlier Ref2VA media do not qualify these corrected algorithms.

H3 video decode now retains packed Q8 weights for one decode stage and releases them before
audio decode, including throwing/cancelled exits. An installed decoder-only comparison on
the same saved 124-frame 768 × 448 latents produced identical float32 chunks and RGB24 bytes.
Legacy/resident decode took 180.705/69.738 seconds, with per-pass MLX peaks 1.832/4.455 GB.
The stage retained 2.582 GB of packed weights; active MLX bytes returned to the prior baseline
after close. This is one debug-test decoder comparison, not a release-worker or whole-render
speedup. A batch-one experiment also preserved exact output but ran alongside another GPU
application; its timing is unqualified and the production spatial batch remains four.
The corrected packaged worker now passed Soundtrack Ref2VA and Fun ControlNet Studio
generation, previews, acceptance and save/reopen with Python unavailable. Their native
CLI and saved, uncached ComfyUI runs matched all three current Studio media files;
sampling cancellation, subsequent weighted retry and zero-new-inference resume also
passed. The same conditioning/decoder worker also passed FFLF, single-image Ref2VA,
independent A2V, external-after and movie Ref2VA across all three hosts, including
cancellation recovery and accepted-take reopening. Standalone audio Ref2VA also passed
these three hosts, sampling cancellation, weighted retry and accepted-take reopening;
its explicit-dialogue take transcribed as the requested “I stand guard.” Remaining
extreme-range and finishing checks are still pending. These functional checks
do not establish voice likeness, intelligibility, Fun control/visual quality or matched
useful-size performance; the broad release gates remain unchanged.

Swift native route qualification 2026-10-02 (experimental): the final packaged MLX
workers completed Studio-exported CLI generation for LTX T2V, I2V, FFLF, A2V,
Ingredients, Union, after-extension, motion continuation, Motion Track, CrossView,
spatial DFR, both temporal DFR round counts, and full/windowed scenes. Accepted CLI
projects reopened through Studio without inference; resume reused their takes with
zero new generations. Current matching Studio/direct baselines retained exact video,
audio and muxed-media hashes. Spatial DFR matches its new Studio execution, while
its older direct baseline differs despite matching request fields; that discrepancy
remains unqualified. Spatial and two-round temporal DFR also passed actual Studio
previews, acceptance, saving and reopening. The six-shot windowed CLI scene retains
one shared take and all five-second shot ranges over 30 seconds. A fresh typed Studio
execution also passed 720 frames, stereo audio, four previews, acceptance and save/reopen,
with all three media files matching the current CLI and saved ComfyUI outputs. Saved I2V, A2V, after/motion and Motion
Track ComfyUI graphs ran uncached and matched their respective frozen media.
Ingredients, Union and LTX after/motion first-block sampling cancellation exited 130
without published output or staging residue; allocator-zero was not measured.

Ordinary H3 T2VA now has a fresh, explicitly typed Studio lifecycle test that rejects
reference/continuation or already accepted inputs before generation. The final packaged
MLX worker produced 124 frames at 768 × 448/24 fps with synchronized 32 kHz audio,
seven decoded previews, acceptance, saving and reopening with Python unavailable.
The requested editorial interval was five seconds; the padded model movie is 124/24
seconds. Worker execution took 515.82 seconds at a 5.31 GB peak footprint, excluding
FFmpeg. This closes the ordinary Studio execution check, not matched speed or broad
quality approval. Success receipts now require all critical acceptance, preview, media
and reopen checks to pass rather than surviving a failed XCTest assertion.

The ordinary T2VA native CLI execution also matched all three new Studio media files,
retained seven decoded previews and complete sampling/release logs, reopened its
accepted project and resumed with zero new inference. Its worker took 518.19 seconds
and peaked at 5.32 GB, excluding FFmpeg. H3 motion-continuation native CLI likewise
matched its original accepted Studio media byte for byte, preserving the source latent
context, five previews, all sampling and applicable release events, accepted-project
reopening and no-inference resume (288.22 seconds, 2.51 GB worker footprint). These
route timings are not isolated matched performance comparisons.

H3 FFLF native CLI also completed, retained anchors at frames 0/119, seven decoded previews,
four full evaluations and all five applicable releases, then passed accepted-project reopening
and zero-new-inference resume. Worker execution took 562.18 seconds at a 5.76 GB process peak,
excluding FFmpeg. Its three media files differ from the older Studio take anchored at frame 123;
exact old parity and matched speed are not established. Visible endpoint review remains open.
All six typed H3 movie/audio/soundtrack Ref2VA, independent A2V, external-after and Fun
cases passed preparation/export checks. A2V, external-after, movie and standalone-audio
Ref2VA additionally passed actual typed Studio generation, previews, acceptance and
save/reopen with Python unavailable. These four runs used the earlier worker; they do not
qualify the subsequent conditioning or decoder changes. Soundtrack and Fun were
preparation-only at that typed-batch checkpoint; the corrected packaged execution checks
at the top now qualify their host/lifecycle routes. Their older direct runs remain separate evidence.

The final packaged one-still H3 Ref2VA CLI run used the installed LightX four-step
adapter at 608 × 352/73 frames, retained four decoded previews and all weighted release
events, and passed accepted-project reopening and no-inference resume. Sampling
still took 566.30 seconds: execution is qualified, performance is not. A bounded
installed QKV diagnostic separates weight decoding, base multiplication and Turbo
application, preserves exact split/combined output, and returns MLX active memory
to zero. Those diagnostic phases are not a render-wide speedup or a matched benchmark.
Actual exporter admission regressions retain the original missing-last-frame and
unsupported H3-profile errors without publishing a job. Removable partial inputs
are cleaned; a cleanup failure preserves the original admission error.
The retained installed H3 fixture confirms the caller receives the intended StudioError;
its earlier uncaught XCTest report misleadingly named a later ignored missing-directory
cleanup error. Explicit-catch qualification distinguishes this test-reporting artifact,
and production cleanup remains unchanged. Full release qualification, useful-size
matched speed/memory and broad audiovisual acceptance remain open.

Swift native worker diagnostics 2026-10-02: H3/LTX render and preflight events now stream
to unique disk archives outside atomic worker outputs while the UI retains its 30,000-character
tail. Archives and diagnostic paths survive success, failure and cancellation. A 64 MiB limit
or disk-write failure explicitly flags truncation without stopping pipe drainage. Large-output,
cancellation, limit and simulated disk-failure fixtures qualify this observability fix; earlier
Studio logs that lost early stages remain historical evidence gaps.

Swift native exported video jobs 2026-10-02 (experimental): Studio now freezes
native H3/LTX recipes into `weetodd-studio-native-job-v1`, and WeeToddCLI executes
them with the existing shared Swift workers without a Python precondition or
inference fallback. Cut-only FFmpeg finishing preserves source intervals, gain,
fit/fill and movie format; unsupported titles/audio/transitions/enhancements fail
explicitly. Full/windowed scene receipts retain shared take identity and ranges;
dependent continuity requires an already accepted source. Pending Ripple edits now freeze the dedicated
native request, editorial interval, guide, source digest and edited references. CLI acceptance retains
a verified `RippleTake`, original source trim and replay artifacts; silent and source-audio policies
are preserved. Applied Ripple sources remain reusable. Dedicated Ripple fixtures and installed-worker
export/preflight passed without Python. Actual exported Ripple inference produced the original
Studio take byte-for-byte (72 frames, 768×448, silent source); `StudioStore.load` reopened its
accepted project, and hash-verified resume generated no new take.
Deterministic worker
and audiovisual fixtures passed immutable recipe transport, all-pending admission,
cancellation, receipt acceptance, finishing, reopening and hash-verified resume.
A saved MSR Studio export and actual CLI installed-worker preflight passed with
Python unavailable, then the same immutable job completed actual native CLI MSR
inference with two decoded previews, complete staged release and movie assembly.
The accepted project reopened and verified resume reported zero new generations and one reused
generation; full worker logs and media hashes were unchanged. This real run
predates optional take-statistics/Clip Assets metadata enrichment; the final path
has separate audiovisual fixture checks. Receipts now distinguish newly generated
takes from resumed generations. Existing Studio/Comfy renders and the older
Python-hosted export qualify separate routes. See the [native export contract](studio/README.md#headless-movie-and-clip-jobs).

Swift LTX Motion Track/CrossView control execution 2026-10-02 (experimental):
native preparation freezes ordered RGB24 guides; dedicated adapters run only in
stage one, followed by clean stage two. Combined CrossView plus Ingredients keeps
the sheet description in the prompt. Unsupported per-reference attention/size
controls fail explicitly. Direct installed-worker 512 × 256, 33-frame/24-fps tests
completed Motion Track/CrossView in 41.92/31.60 seconds with two decoded previews
and complete staged release. Swift-process peaks were 3.09/2.95 GB, excluding
FFmpeg. Native CrossView audio preparation streams float32 PCM; published source
PCM matched all 66,000 stereo 48 kHz sample frames. Warp/source guides were the
same movie for this execution test, so it does not qualify camera-view quality.
Saved recipe-backed CrossView and combined CrossView/Ingredients ComfyUI graphs also
completed real inference. Their published PCM independently matched the true source at
528,000/1,936,000 bytes. Direct/Comfy CrossView video, audio and muxed movies were all
byte-identical. A separate corrected combined CrossView/Ingredients recipe passed Studio
preparation, two previews, acceptance and reopening with Python unavailable at 512 × 256/121
frames (86.45 seconds through render/acceptance, 4.11 GB worker footprint, FFmpeg excluded).
Its native exported CLI job reproduced all three media files byte for byte and resumed with
zero new/one reused generation. The exact corrected frozen recipe also completed as a saved,
uncached ComfyUI graph with all three media files byte-identical across Studio/CLI/ComfyUI.
These are route checks, not a matched performance benchmark. This Studio run preceded durable archival; missing early
UI-log stages remain historical. At this checkpoint, other Studio control routes were pending;
the final-package evidence at the top now covers standalone Motion Track/CrossView Studio
and exported CLI execution. Broad quality and matched production-size performance remain open.
A separate actual combined-worker SIGTERM after the first stage-one transformer block produced
exit 130/cancelled in 0.08 seconds after the signal and no published output. Direct allocator-zero
instrumentation was not collected for that cancellation.

Swift H3 Fun ControlNet execution 2026-10-02 (experimental): the native T2VA
branch accepts one preprocessed Canny/depth/HED/MLSD/pose video. A direct 384 × 256,
73-frame/24-fps Canny test produced synchronized 32 kHz stereo audio, four decoded
previews and staged release in 663.45 seconds at an 11.80 GB Swift-worker peak,
excluding FFmpeg. Four Euler evaluations without Turbo establish route execution;
the output is not quality-approved. Studio lifecycle was open at this direct-worker
checkpoint; the corrected packaged host/lifecycle checks are recorded at the top. Broad
control quality remains open.
A separate same-guide/checkpoint encoder comparison reduced MLX stage peak from 10.71 to
5.48 GB with byte-identical raw latents and zero residual allocations; encoding took 14.17
versus 11.13 seconds. This control-guide-only optimization does not establish a new
whole-generation speed or memory result; the full render above predates it.

Native adapter admission 2026-10-04: the official LTX 2.5 Ingredients package was
retrieved after access approval. Its payload matches the catalog SHA-256. All 960 BF16
tensors form the complete 480-pair rank-128 signature, with model version 2.5 and
full-resolution reference metadata. Installed Swift-worker header preflight passed.
Generated scene quality and Dev-base recipe parity remain separate qualification states.
New 2.5 Ingredients setup now selects the trained 768 × 448 canvas from bounded metadata;
legacy 2.3 setup and saved recipes keep their prior settings. A focused regression reproduced
the generic 512-pixel setup height, then passed for both 2.5 tags and both legacy version tags.
The earlier MSR V2 exclusion was resolved on 2026-10-05 by full Swift adapter admission,
sparse voice slots, absolute negative audio windows and clean reference-prefix sampling.
V1 retains its 480-pair visual-only behavior.

Swift LTX 2.5 MSR V2 2026-10-05 (experimental): released 1,152 rank-128 projection pairs
and ten learned visual/audio-slot tensors are validated before weighted work. Studio binds up
to two explicit audio intervals to stable image-attachment identities; worker request version 16
preserves sparse slot numbering and caps each interval at five seconds. The existing joint
sampler keeps reference audio clean and strips it before target decoding. Staged release,
progress, decoded previews, cancellation, recipe export and saved-take reopening share the
existing Swift runtime. V1, ordinary LoRAs and A2V keep their prior contracts.

A real packaged-worker two-image/two-voice five-second 768 × 448 test with Python unavailable
completed render plus acceptance in 159.01 seconds: sampling 130.12 seconds, voice encoding
2.41 seconds. Two previews and acceptance/save/reopen passed. MLX peak was 3.30 GB and
Swift process-footprint peak 5.50 GB, excluding FFmpeg. CPU speech recognition recovered
"Are you ready? Yes, let us begin." without an expected-text hint. Cancellation during
weighted voice encoding exited 130 without output or temporary media; a separately exported
Studio native job passed actual packaged CLI preflight. No second exported-job generation
was run. Voice likeness, naturalness, lip synchronization, other reference counts and larger
canvases remain unqualified. These figures are functional evidence, not an idle matched
benchmark. Legacy typed Python MSR nodes retain V1; V2 uses recipe-backed Swift execution.

Swift H3 folded audio acquisition 2026-10-02: native Model Setup now offers
a separately pinned 32 kHz stereo audio VAE package with the source license,
NOTICE and conversion modifications. Its exact payload matches the folded VAE
used by the existing Swift generations. An installed-file test verified the full
SHA-256, reused that 605 MB file through a same-inode hard link, retrieved missing
small notices, and rediscovered the native audio component without Python. The
shared setup validator also admitted that package. The merged native catalog supplies
19 pinned packages at that checkpoint with mandatory component fields for ordinary H3/LTX profiles, including direct transformer/support
and supported task adapters. The supported native H3/LTX 2.5 profiles have Swift-ready
sources and need no Python-only weight conversion. Field coverage does not qualify every
checkpoint/task combination. Full clean-machine weight installation, conversion of other
source layouts and complete distribution qualification remain open.

Swift source-audio timeline playback 2026-10-02: source-only cut timelines
now reference their trimmed video and audio through AVFoundation without invoking
the Python audio mixer, preserving clip volumes up to 200%. Source pan, additional
audio regions, overlapping transitions and larger gain retain the canonical mixer.
An actual audiovisual H3/LTX take fixture plays through both trimmed cuts with
Python unavailable and verifies the per-clip mix volumes and timeline end. This
also passed visible signed-app playback of the real H3 source and accepted
extension through the complete 7.75-second timeline with Python unavailable.
The render-review panel now reads native input counts as well as legacy contract
arrays, so a frozen extension source is not displayed as zero media inputs.
This does not migrate advanced audio mixing or establish all-route playback qualification.

Swift H3 external extension Studio routing 2026-10-02 (experimental):
the existing Extend → After action now prepares a 4–15-second Ref2VA request
with a frozen visible audiovisual source tail, at most 175 frames at 24 fps
and a 256-pixel reference edge. Complete continuation prompts are preserved;
plain actions and H3 action/sound/music sections map into the required reference
sections. Extra media, saved latent context and before-extensions fail preparation.
An installed-app worker with Python unavailable produced 107 frames at 384 × 256
and 32 kHz stereo sound in 778.78 seconds, including 642.26 seconds sampling,
at an 8.09 GB peak Swift-worker footprint, excluding FFmpeg. A decoded preview
was observed. The initial Studio acceptance hit a legacy Python inspection path:
it incorrectly treated the result as source-plus-extension. Swift H3 now accepts
the worker's new frames at source offset zero. Replaying the completed render
receipt passed source preservation, acceptance, saving and reopening without
another generation. The corrected final-app end-to-end generation has not been
rerun. These tests do not establish external-extension ComfyUI parity, matched
performance, seam quality or broad audio acceptance.

Swift LTX Union Studio routing 2026-10-02 (experimental): Model Setup offers
a dedicated Union Control preset with bounded rank-64 adapter discovery. Studio
streams one preprocessed Canny, depth or pose movie through AVFoundation/CoreImage
to a frozen quarter-canvas RGB24 guide, resampling VFR timestamps and validating
source coverage, checksums and a final canvas divisible by 128 before generation.
The adapter runs only in stage one of the existing 8 + 3 schedule. An installed-app
33-frame 512 × 256/24 fps job with Python unavailable passed two decoded previews,
acceptance, saving and reopening. Render/acceptance took 33.49 seconds and peaked
at 3.21 GB Swift-worker process footprint, excluding FFmpeg. A saved ComfyUI graph
passed and produced byte-identical video. This closes those Union route subchecks. Later entries add Motion Track, CrossView
and combined-control execution evidence. Standalone Motion Track/CrossView Studio and
exported CLI qualification were pending at this checkpoint; the completed final-package
checks are recorded at the top. Production-size matched speed/memory and broad
audiovisual quality remain open.

Swift H3 Studio continuity and native downloads 2026-10-02 (experimental):
frame matching freezes the accepted source's last visible frame through AVFoundation;
text-only motion continuation prepares the existing Swift v2 latent contract, verifies
source/payload hashes, collects `latents.f32`, and retains the complete terminal frame
grid when saving another context. Installed-app frame/motion tests with Python unavailable
passed previews, acceptance, saving and reopening; reopening the motion take also prepared
the next dependency without generation. The motion take was byte-identical to the matching
headless and saved ComfyUI graph. Frame/motion render-plus-acceptance took 278.06/330.12
seconds; these differently conditioned jobs are not a matched speed comparison. H3 setup
now asks for the required vision tower separately, admits paged text and compatible direct
transformer/folded audio files, and excludes Python-only transformer/support download packs.
Swift URLSession handles compatible LTX 2.5/H3 Qwen/video-VAE/tokenizer downloads with
bounded disk streaming, pinned SHA verification, linked installed-file reuse, range resume,
cancel retention and atomic no-overwrite publication. Focused fixture and real pinned-file
HTTPS tests pass. At this checkpoint, H3 acquisition and external-extension Studio routing
were incomplete; later catalog and extension entries record their implementations. All
mandatory components for supported native tasks now have pinned Swift-ready sources.
At that checkpoint, Image/A2V saved motion context, lifecycle breadth, matched performance and
AV quality remained open. Full migration qualification had not been established. The October 9
acceptance entry records current closure; all-package clean-machine acquisition remains outside
that qualification.

Swift LTX 2.5 Studio references 2026-10-02 (experimental): MSR and Ingredients
now compile Studio's described still-image contract to the existing single-stage
Swift engines. MSR preserves one to five ordered frozen references and their
role/priority/frame-count/sizing/strength/attention controls, placing one background
last. Ingredients needs one frozen described sheet and at least 121 frames. Both
use one dedicated adapter, eight full-resolution evaluations and no spatial
upscaler; mixed ordinary LoRAs, DFR and audio drivers fail before generation.
Native setup has explicit MSR/Ingredients presets and bounded adapter discovery.
Installed-app jobs with Python unavailable each passed preparation, generation,
two decoded previews, acceptance and reopening. Five-second 512 × 256 tests took
83.49/99.38 seconds through render plus acceptance and peaked at 4.03/4.00 GB
Swift-worker process footprint, excluding FFmpeg. MSR kept two subjects distinct;
Ingredients duplicated subjects. These checks do not qualify broad identity/audio
quality, production-size performance or every exported-job route. Saved ComfyUI MSR and
Ingredients graphs also passed through the bundled Swift worker and produced byte-identical
movies to their corresponding Studio takes.

Swift LTX 2.5 temporal DFR 2026-10-02 (experimental direct-worker route):
strict version-9 requests add one or two learned temporal x2 rounds to the
spatial DFR stages. The Swift worker streams the installed BF16 temporal
upscaler, samples disjoint seam tiles from pinned generated-keyframe planes,
starts generated slots at the stage Gaussian noise level, and preserves
stage-one audio. A 49-frame 512×256/24 fps source produced a 97-frame/48 fps
clip and a 193-frame/96 fps clip. The final two-round render took 136.15 seconds
at a 4.06 GB Swift-process peak, excluding FFmpeg. Reviewed frames across all
four seams retained normal color. Its audio was quiet at -66.4 dBFS mean.
Studio's Swift model setup now offers spatial and one-/two-round temporal DFR
presets with bounded header discovery and linked installed weights. An imported
or setup-created profile routes T2V/I2V/FFLF through the same Swift worker. A
two-round Studio-style recipe passed installed-weight preflight at
193 frames/96 fps. An isolated ComfyUI server executed a saved spatial DFR
graph through the Swift worker. A separate one-round 49-frame Swift render
delivered first/final decoded previews, visible temporal sampling progress,
and staged release events; cancelling a second worker during sampling exited
with status 130 without publishing partial media. An installed-app Studio job
also prepared and rendered one-round DFR with Python unavailable, delivered two
previews, accepted the take, and reopened the saved project. Dedicated Studio
DFR controls, broader route parity, higher-resolution memory, matched
performance and broad audiovisual quality were open at this checkpoint. The final-package
evidence at the top adds spatial/two-round Studio lifecycle and both temporal CLI routes;
dedicated editor controls, higher-resolution memory, matched performance and broad quality
remain open.

Swift LTX 2.5 spatial DFR 2026-10-02 (experimental direct-worker route): strict
version-8 requests use the installed distilled Q8 transformer and complete
rank-32 Pixel-Spatial x2 LoRA at strength 0.5 in stage two. Swift generates
seam keyframe slots, applies the checkpoint's learned marker, upscales both
the video and keyframes, and conditions stage two on the clean half-resolution
stage-one latent. Text, first-image and first/last-image requests are admitted;
text and first/last requests produced 49-frame 512 × 256/24 fps MP4s, and a
41-frame request padded internally to 49 frames then published exactly 41
video frames with 82,000 stereo 48 kHz audio samples. The text-only job took
48.49 seconds at a 3.55 GB Swift-process peak; first/last took 42.60 seconds
at 3.15 GB, external FFmpeg excluded. The first/last contact sheet shows the
cup leave the shelf and the final empty shelf. A later padded 41-frame
first/last job also published exactly 41 frames and landed the empty shelf
at the requested last frame. The text-only sample's quiet
ambient track measured -69.5 dBFS mean/-57.8 dBFS peak; broader sound and
visual quality are not accepted. Studio/ComfyUI routing and lifecycle were pending at this
checkpoint; the final-package evidence at the top adds spatial Studio lifecycle and native
CLI execution/reopening/resume. Its CLI matches the new Studio take, while the older direct
baseline differs despite matching request fields. That discrepancy, large geometry, matched
speed/memory and broad audiovisual quality remain open.

Swift native model discovery 2026-10-02 (ordinary profiles): Studio scans user-selected
folders for H3 and LTX 2.5 components with bounded manifest and SafeTensors header reads.
It skips model payloads and known cache/page folders, follows installed symlinked models,
deduplicates candidates, and keeps scanning off the UI thread. The installed ComfyUI model
library supplied complete H3 image/reference and LTX 2.5 text candidate sets in a focused
scan test. Model choice remains explicit when multiple candidates match. Worker preflight
still validates the selected complete stack. Managed downloads and specialized-adapter setup
were open at this checkpoint; later catalog entries supply those implemented native routes.
The scan alone does not establish clean-machine acquisition or full distribution qualification.

Swift native model setup 2026-10-01 (ordinary profiles): when a bundled worker is
enabled, Studio lists H3 text/image/reference and LTX 2.5 text/image Swift presets
without invoking Python. Users link existing components in place; the Swift
profile builder writes bounded headless-v2 recipes and invokes the selected
worker's preflight for text-to-video before retaining a profile. Image and
reference profiles require clip media and run preflight at clip preparation.
Focused tests passed with Python unavailable, and installed H3 and LTX 2.5
component sets each passed the generated profile's worker preflight. Managed downloads and
specialized setup were open at this checkpoint; later native catalog entries record their
implementation. Clean-machine acquisition and full distribution qualification remain separate.

Swift H3 continuation and external extension 2026-10-01 (experimental direct-worker
routes): a version-2 text-to-AV continuation request can save a bounded,
hash-checked normalized video/audio latent tail and feed it into the shared
reference sampler for a following clip. It publishes only new frames and crops
the synchronized 32 kHz stereo output. Installed-weight 384 × 256/24 fps jobs
published a 90-frame source and an 85-frame continuation from its 22-frame
context, with no Python inference. They took 286.30 and 313.18 seconds and
peaked at 2.11 and 2.63 GB Swift-process footprint, respectively (external
FFmpeg excluded). The join preserved the robot/camera but measured 30.54 dB
PSNR versus 42.49 dB between the preceding clip's adjacent frames; a visible
seam remains. The Swift artifact format is separate from Python continuation
v1 and fingerprints installed component metadata rather than hashing all model
weights. A separate Ref2VA external-extension request uses an audio-bearing
source movie plus its true final frame as a target-frame-zero guide. Its
384 × 256/107-frame installed-weight result took 690.70 seconds, including
590.20 seconds sampling, and peaked at 8.13 GB; the first-frame seam measured
28.45 dB PSNR against the source final frame. Longer source preparation now
preserves the complete source tail on the aligned video grid and sparsifies
only Qwen visual samples, but a long-source render has not been qualified.
At this checkpoint, both routes still needed Studio/ComfyUI routing and lifecycle checks.
Later entries record accepted motion-continuation Studio/Comfy/CLI execution and external-after
Studio/export preparation plus completed-render acceptance replay. Corrected final-package
external-after end-to-end Studio/CLI checks, matched speed and visual/audio quality remain open.

Swift LTX 2.5 MSR 2026-10-01 (experimental direct-worker route): a strict
version-7 request freezes one to five ordered image references by SHA-256,
validates the installed rank-128 MSR adapter and its five learned slot tensors,
fits subject images on white or crops backgrounds, and VAE-encodes each bounded
25/33-frame guide separately. The shared Swift sampler applies negative reference
times, learned slot embeddings and compact grouped attention in one full-resolution
eight-evaluation stage. One- and two-image 121-frame renders at 512 × 256/24 fps
both published stereo 48 kHz audio with no Python inference. The two-image
worker took 80.16 seconds, including 60.18 seconds sampling, with a 4.08 GB peak
Swift-process footprint (external FFmpeg excluded). Inspected frames kept the
white and gray aliens distinct while one lifted a mug. Audio was quiet at
-51.6 dBFS mean/-39.4 dBFS peak; audiovisual quality is not accepted from this
sample. The five-image request passed installed-checkpoint memory preflight but
was not rendered. Studio's MSR controls and ComfyUI export still use the Python
route; larger geometry, all five rendered slots, preview/cancellation lifecycle,
route parity and matched performance remain open.

Swift LTX 2.5 Ingredients 2026-09-30 (experimental headless route): a strict
version-6 request freezes one source sheet by SHA-256, validates an installed
full-resolution LTX 2.3 rank-128 Ingredients adapter, repeats the image across
the complete causal guide, and samples video and generated audio in one
full-resolution eight-evaluation stage. A direct Swift worker render published
121 frames at 512 × 256/24 fps with 48 kHz stereo audio. The worker took
129.74 seconds; guide encoding took 26.55 seconds, sampling 81.32 seconds, and
peak Swift-process footprint was 3.98 GB (external FFmpeg excluded). Four
inspected frames retained both alien designs and the diner, but duplicated the
pale character. The generated audio track measured -90.3 dBFS mean and -78.3
dBFS peak, effectively silent, whereas an earlier Python Ingredients sample
with dialogue measured -25.7 dBFS mean and -3.9 dBFS peak. Those prompts differ,
so this is not a matched engine comparison. Identity, audio and visual quality
are not accepted from this sample. Studio's Ingredients controls and ComfyUI export still use Python;
larger geometry, layout variations, preview/cancellation lifecycle, route parity
and matched performance remain open.

Swift LTX 2.5 Union Control 2026-09-30 (experimental headless route): a strict
version-5 request now accepts one hash-frozen, full-timeline RGB24 guide at half
the stage-one canvas resolution. The Swift worker validates the installed LTX 2.3
Union adapter's 48-block, 480-pair rank-64 signature, encodes the guide with its
video VAE, applies the adapter only during the eight stage-one evaluations, and
uses the clean transformer for three stage-two refinement evaluations. A direct Swift render
completed 33 frames at 512 × 256/24 fps with stereo audio in 46.54 seconds;
stage one took 23.05 seconds, stage two 7.82 seconds, and peak Swift-process
footprint was 3.11 GB (external FFmpeg excluded). Sampled output frames showed
a coherent boxer and gym, but the prompt did not identify the source boxer, and
the output changed his appearance; control fidelity and visual quality are not
accepted from this test. The final hash-frozen request passed the shared worker's
installed-checkpoint preflight. Studio's control-attachment UI and ComfyUI export
have not been switched to this Swift route; broader IC-LoRA families, dimensions,
previews, cancellation, quality and matched performance remain open.

Swift H3 independent A2V 2026-09-30 (experimental): Studio can prepare one bounded
audio-driver interval, optionally with an opening image, for a Ref2VA checkpoint. The
shared Swift worker places both at target frame zero, stages Qwen and the audio/video
reference encoders, and generates synchronized video and new audio. The source waveform
conditions the result; it is not copied. Preparation freezes the source hash and exact
interval, and rejects unsupported controls before loading weights. A 384 × 256, 2.5-second
request with a Qwen3-TTS driver excerpt and Beowulf opening image completed as 73 frames
at 24 fps plus 32 kHz stereo sound in 490.47 worker seconds. The Swift process peaked
at 2.47 GB with external FFmpeg excluded; sampling took 411.72 seconds. Three inspected
frames retained the supplied character. Audio-only A2V initially exposed an empty-video-
row MLX array conversion crash; the runner now skips that conversion and video-VAE loading.
The corrected audio-only route then passed a full Studio prepare, preflight, render,
four-preview, accept, save and reopen lifecycle with Python unavailable. It published
73 frames and 32 kHz stereo sound in 557.04 worker seconds at a 2.81 GB Swift-process
peak; sampling took 426.41 seconds. Three inspected frames showed a coherent speaking
subject, and output audio measured -23.0 dBFS mean and -7.2 dBFS peak. These two
different conditioning cases are not an isolated speed comparison. Sound likeness,
intelligibility, lip sync and broader speed/quality remain unqualified.

Swift LTX 2.5 scene conditioning 2026-09-30 (experimental): Studio and the shared
worker now accept a first-frame image on any of two to six compatible shots and one
continuous source-audio interval across the entire scene. A later image replaces the
anchor at its exact aligned shot boundary while compact video/audio history continues.
When a scene has a later image, the worker decodes groups between image cuts separately and joins their
editorial frame ranges; a full-scene VAE decode had visibly pulled the new subject into
frames before the cut. The final 384 × 256 two-shot worker run produced 96 frames at
24 fps and four seconds of source audio in 57.82 seconds at a 3.52 GB Swift process peak,
excluding FFmpeg. Inspected frames 0–47 showed the first subject and frames 48–95 the
second. A three-shot follow-up preserved continuity across two robot shots and cut to
the new subject at frame 96; it published 144 frames and six seconds of audio in
86.78 worker seconds at a 3.71 GB Swift process peak. A full Studio
prepare/render/review/accept/save/reopen run with Python unavailable
accepted both ranges as one take; native scene acceptance no longer calls the Python
description bridge. Dependency reporting includes later-shot image files. Planned
music-video A2V source intervals are checked against their frozen audio attachments,
and a previously prepared timeline mix can drive an independent Swift LTX A2V clip.
Studio's specialized IC-LoRA/MSR/Ingredients/DFR paths and H3 extension controls
have not yet been ported or qualified in Swift. The separate headless Union
Control route is described above. H3 A2V is described above.

Swift LTX 2.5 continuous scenes 2026-09-29 (experimental): the shared Swift worker
now plans two to six shots as aligned overlapping audiovisual windows, retains
compact latent guide tails between windows, then decodes the complete scene once. The
publisher excludes the final causal video frame and trims audio to the exact editorial
duration. Studio prepares compatible shots as one frozen recipe with ordered prompts,
seeds and ordinary LoRAs, returns a scene range report, and uses the existing grouped
review and acceptance flow. One opening image on the first shot uses the existing
I2V encoder at both sampling resolutions; at this checkpoint later image anchors,
audio drivers and specialized adapters remained on the explicitly selected Python
route. The first two were added in the 2026-09-30 entry above; broader scene quality
still needs review.
A first 384 × 256,
four-second, two-shot native worker smoke completed in 84.23 seconds at a 3.76 GB peak
Swift process footprint (FFmpeg excluded); the initial 97-frame output established a
stable join and synchronized audio but included the decoder's causal frame. The corrected
worker run took 74.62 seconds at a 3.77 GB peak Swift process footprint and published
exactly 96 frames at 24 fps with four seconds of stereo AAC audio. The installed-app
scene acceptance lifecycle and broader visual/audio quality still require qualification.
A saved ComfyUI API prompt completed through the signed Swift worker in 64.98 seconds,
publishing 96 frames and four seconds of stereo audio with matching scene ranges. A
six-shot, 30-second recipe at 768 × 448 passed installed-checkpoint preflight: the
full-scene video decode needs 18.25 GB of admitted activation space and the largest
window transformer needs 5.47 GB, below this Mac's 34.36 GB ceiling. That longer
scene had not yet been generated at that checkpoint. The later bounded-window
render and its measured process peak are reported below.
A signed-app worker render with an opening image completed the same four-second scene
in 64.98 worker seconds with a 3.71 GB peak Swift process footprint. It published 96 frames
and four seconds of stereo audio. The first delivered frame measured 33.34 dB PSNR
against the supplied PNG, and inspected contact frames retained the subject and set
across the join. A first-image scene's Studio acceptance lifecycle and broader image
quality remain unqualified.

Experimental Swift LTX 2.5 scene video decoding can now use explicit bounded windows
(`scene.decode_mode: "windowed"` and optional aligned `scene.decode_window_frames`).
Each adjacent decode shares 25 RGB frames and blends them before publication; audio
continues through the unchanged assembled-latent decoder. An undersized interior
window is rejected during preflight. Studio still defaults to one complete video decode;
an experimental scene-inspector control now saves a bounded choice on the scene leader,
freezes a 361-frame cap into the Swift recipe, and shows its mode during take review.
Python preparation rejects that choice rather than ignoring it. A matched 384 × 256,
four-second first-image scene completed in both modes through the same debug worker:
single/windowed total time was 68.57/71.36 seconds,
video decode 1.66/4.15 seconds, and peak Swift-process footprint 3.78/3.46 GB
(external FFmpeg excluded). Both published 96 frames and four seconds of audio;
their WAV files were byte-identical, and framewise video comparison measured
40.60 dB median PSNR, with no obvious cut in inspected join frames. A 30-second,
six-shot 768 × 448 recipe passed preflight: one decode admitted 18.25 GB of
estimated video activation versus 10.28 GB across three bounded windows. That
estimate is not measured peak process memory. The signed worker then rendered that
30-second, six-shot windowed recipe in 552.72 seconds, publishing 720 frames at
24 fps and exactly 30 seconds of stereo audio. The Swift process peaked at 10.84 GB
(external FFmpeg excluded); video decode took 27.46 seconds. Inspected frames retained
the red robot and workshop across all five shot joins. Both decode-window joins had
below-median downscaled frame-to-frame change and no visible cut in the contact frames.
This is one recipe, not broad long-scene quality, memory or speed qualification;
a StudioStore native-route test then used that real MP4 with a six-shot project and a
test bridge for prepare/render. Movie inspection, grouped review, acceptance and project
encode/decode passed. Interactive signed-app review after a new generation and
low-memory hardware remain unqualified.

Swift native audiovisual qualification 2026-09-29: a Qwen3-TTS-driven LTX 2.5 A2V take
with an opening image completed at 1280 × 768, 169 frames/24 fps, two decoded previews,
293.34 worker seconds and 13.67 GB peak Swift process footprint. The accepted Studio take
reopened with Python unavailable; the user reviewed this sample favorably. Separate final-bundle
768 × 448, 121-frame I2V and FFLF Studio lifecycles passed preparation, two previews,
acceptance and reopening with Python unavailable in 78.75/82.60 worker seconds at
5.38/5.13 GB peak process footprint. I2V frame zero matched its supplied still visually;
FFLF first/last output frames measured 31.78/30.84 dB PSNR against center-cropped inputs.
A saved ComfyUI T2V API prompt ran the packaged Swift worker in 72.28 seconds at a 5.38 GB
process peak; its result reports no Python inference. These are individual recipes, not
cross-device speed or general quality guarantees. External FFmpeg memory is excluded.

Swift LTX 2.5 after-extension and per-clip motion continuation now prepare a frozen
constant-rate audiovisual source tail from the visible accepted-take interval. The ordinary
extension uses 25 context frames; motion continuation keeps 49. Both stages encode video
and synchronized audio guides, release them before decoding, and publish only the added
frames with exactly matching audio duration. An installed-checkpoint 384 × 256, 24-frame
after-extension of an existing Studio waterfront take completed in 35.44 worker seconds
with a 2.98 GB peak Swift process footprint, excluding FFmpeg; its published movie has
24 video frames and 48,000 stereo 48 kHz samples. Four sampled frames retained the
woman, denim jacket, waterfront and camera direction across the join; source-last to
output-first measured 24.87 dB PSNR. A synthetic-source run and Studio preparation tests
also passed. The distinct 49-context-frame motion route completed in 44.52 worker seconds
at a 3.68 GB peak Swift process footprint, with exactly one second of video/audio and
25.49 dB source-endpoint to output-first PSNR. Both modes passed installed Studio
prepare, preflight, render, two-preview, accept and reopen lifecycles with Python
unavailable. These short cases do not qualify longer motion continuation, seamless
sound/identity at arbitrary joins, or scene chaining.

H3 FL2VA preparation now accepts one to eight distinct, ordered timed keyframes, including
interior frame positions. It bounds Qwen visual copies when the full-canvas token count
exceeds 1,024, retaining full-canvas VAE conditions. Focused recipe/Studio tests and
installed-checkpoint preflights with three and eight image positions pass. A separate
three-keyframe 768 × 448, 73-frame, four-evaluation run took 399.77 seconds at a
3.98 GB peak Swift process footprint, excluding FFmpeg. Front, interior and final
output frames followed their references at 0.9902/0.9976/0.9956 correlation.
The requested 2.5 seconds aligned to 73 frames and a 3.05-second movie; Studio now
places its last anchor on the final frame of the requested visible interval. This is
one short turn, not broad multi-keyframe quality or performance qualification.
Swift H3 Ref2VA now admits ordered still images, movies and audio references. The worker
decodes at most 175 frames from the start of each movie on a 24 fps grid, trims to
the 5 + 17n VAE grid, and
keeps each source hash frozen through preparation. A mixed Beowulf still plus 73-frame
silent movie run produced 73 output frames and stereo audio at 768 × 448 in 739.99 seconds,
with an 8.10 GB peak Swift process footprint (FFmpeg excluded). Qwen took 21.93 seconds,
reference video encoding 6.41 seconds, and sampling 597.30 seconds. The reviewed output
retained a coherent long-haired, bearded subject, but did not follow the movie's
front-to-profile head turn. Motion transfer quality, longer references, multiple movie
references and matched performance remain unqualified. Standalone audio references and
audio-bearing movies now pass into Swift Ref2VA. Embedded soundtrack samples are bounded to the
trimmed movie interval. The 32 kHz stereo encoder latents passed a two-channel Python-oracle
comparison, but real audio-reference and soundtrack output quality remain unqualified.
An image plus 6.8-second Qwen TTS voice reference produced a 73-frame, 768 × 448 audiovisual
take in 822.33 seconds with a 4.29 GB peak Swift process footprint (FFmpeg excluded). The
audio-reference encoder took 1.68 seconds and sampling 595.46 seconds; the output signal
measured -15.89 dBFS peak and -36.12 dBFS RMS. The sampled frames held a stable character,
but voice likeness and intelligibility require listening review. This and the prior movie-reference
run have different conditioning and are not an isolated memory or speed comparison.
An image plus an audio-bearing 73-frame source movie then completed another 73-frame
768 × 448 Swift Ref2VA take with stereo audio. The worker took 841.25 seconds and peaked
at 8.10 GB process footprint (external FFmpeg excluded); soundtrack-reference encoding
took 0.74 seconds and sampling took 618.73 seconds. Its sampled frames kept a stable
Beowulf identity with one speaking pose, and the output audio measured -15.09 dBFS peak
and -35.82 dBFS RMS. Voice likeness, intelligibility and synchronized lip motion still
need listening and playback review. This distinct source does not establish a matched
performance comparison with the silent-movie or standalone-audio takes.
For H3 still Ref2VA, the corrected packaged worker passed preflight at every ordered count
from one through nine distinct images. A real nine-image, 768 × 448, 124-frame, four-evaluation
boxing take completed in 882.62 seconds at a 6.06 GB peak Swift process footprint. Reviewed
frames retained a recognizable Beowulf. The prior matched one-image take took 750.71 seconds
at 5.73 GB; the workloads were not isolated benchmarks. A same-endpoint FL2VA front-to-profile
turn remained coherent after a stronger sound prompt, but generated audio averaged about
-65 dBFS and remains too quiet for normal playback. A saved ComfyUI H3 T2VA robot shot using
the installed FL2VA checkpoint in text-only mode completed at 768 × 448/124 frames in
579.94 seconds at a 5.23 GB peak process footprint; the visual arm motion was coherent,
while generated sound was subdued (-57.5 dBFS mean). Both H3 sound quality and broader
checkpoint-general quality remain experimental. At that checkpoint, LTX image/audio
continuous scenes and specialized conditioning, H3 audio/video-reference quality,
broader video Ref2VA qualification,
real multi-adapter H3 quality and unsupported LoRA layouts, and complete
Python-free Studio distribution remain open.

Studio now inspects imported MOV/MP4/M4V and MP3/M4A/WAV/AIFF/CAF track metadata
with AVFoundation, without launching Python or decoding media frames. Focused
temporary-file tests import a MOV and WAV into an H3 clip while Python is unavailable.
This closes the standard media-linking dependency for H3 references; worker task,
codec and duration admission remain separate, and text/LoRA/unrecognized imports
still use the inspection bridge.

Swift H3 now also validates the installed projection-only Lightx FL2V four-step
LoRA conversion whose 0.125 training scale is already baked into its B matrices.
It requires the exact conversion metadata and complete A/B pairs, then applies
the baked weights without a second alpha/rank scale. A synthetic numerical test,
a mixed explicit-alpha/baked adapter-stack test, and real-header/projection checks
passed for both installed full-rank and resized-rank FL2V files. The separately
installed user-linked Ref2VA Turbo LoRA retains its existing explicit-alpha route
and passed its installed-file check. A signed-app Swift-worker T2VA render with the
full-rank Lightx FL2V adapter at strength 1 completed in 526.35 seconds at 768 × 448,
124 frames and 32 kHz stereo audio. The Swift process peaked at 6.12 GB with external
FFmpeg excluded, and model state unloaded afterward. Five inspected frames showed a
coherent red robot and arm wave; measured audio mean was -36.8 dBFS. Sound quality,
the resized-rank adapter's solo output and matched speed/memory remain unqualified.
A second signed-worker T2VA recipe stacked the full-rank and resized-rank Lightx
FL2V adapters at strength 0.5 each. Installed-checkpoint preflight passed, and the
73-frame, 768 × 448 output with 32 kHz stereo audio completed in 403.78 worker
seconds at a 4.10 GB peak Swift-process footprint, excluding FFmpeg. Three inspected
frames showed the same red robot progressively raising an arm; this qualifies one
two-adapter execution, not arbitrary adapter combinations or their relative quality.
The 2.5-second request aligned to H3's 73-frame grid and muxed to 3.05 seconds;
its different duration and seed preclude a speed comparison with the earlier
single-adapter run. Audio measured -33.8 dBFS mean and 0.0 dBFS peak after AAC
muxing; listening quality remains unqualified.

H3 INT8 finetunes 2026-09-22 (experimental): standard H3 model setup and shared sampling now
accept supported Comfy `int8_tensorwise` transformer files directly, including Singularity Ref2VA
v1.3 INT8. Bounded active-block decoding reverses ConvRot and maps contiguous Q/K/V rows to native
per-head ordering, including the fixed token refiner. Original weights remain read-only; shared
encoder/VAEs are reused and no converted checkpoint is written. Optional paging retention counts
decoded BF16/FP32 bytes; staged unloading remains the default. This is native BF16/FP32 execution,
not CUDA W8A8 activation-quantization parity.

Installed-checkpoint checks matched the Comfy-kitchen inverse-rotation oracle exactly across
419,328 sampled elements. A native Ref2VA run with 20 schedule points / 19 Euler evaluations,
320×192 output and 2.5-second requested duration produced 73 frames (3.04 seconds) plus stereo
32 kHz audio; sampled frames showed coherent subject/reference content, and all five model stages
reported unloaded. It took 285.5 seconds on M3 Ultra / 256 GiB, with other validation work active;
this is a functional result, not an isolated performance benchmark. Full-resolution creative
quality, finetune-specific A2V/extension behavior and cross-device performance remain unqualified.

Character proposal application 2026-09-21: new analysis batches capture role-specific field and input
fingerprints. Importing a separate style reference no longer blocks character values from being
applied. Source changes and relevant field edits remain guarded, selected values update the saved
document, and unselected/rejected proposals survive partial application and reopening. Apply reports
its count. Older batches retain revision checks and need fresh analysis after being marked stale.

Local assistant sessions and character isolation 2026-09-21 (experimental): related Qwen3.5 4B
calls now share app-owned decoder/vision weights and a content-hashed image cache within one job.
Execution remains serial; attention, convolution and recurrent state start fresh for every request.
The cache holds at most four image sets / 128 MiB of prepared tensors and encoded features,
excluding model weights. Cancellation, failure, model changes and the return to human review unload
the worker; the shared inference lease survives abrupt parent exit until its worker exits.
The 9B text route remains one-shot. Apple Vision isolates one unambiguous face-associated foreground
subject on white before preparing 512-pixel overview/head/torso inputs, with an explicit bounded
fallback when isolation is unavailable. Originals remain intact and source revisions are rechecked.
Character values request supported descriptive clauses while retaining separate evidence; partial
schema repairs preserve valid fields. Physical measurements remain manual or authored-text inputs.
Optional visual records require an observed inventory item, including a single feature slot.
These controls improve preparation and validation, but proposals still require visual review.
Inventory parsing now requests one bounded correction for malformed JSON; both attempts share the
same source guards and deadline. Truncated or still-invalid inventories cannot apply partial records.

Installed 8-bit 4B qualification on M3 Ultra / 256 GiB used the same isolated character inputs and
18-call extraction job: one-shot took 128.8 seconds, session reuse took 84.9 seconds (34% less time).
Sampled helper RSS maxima were 4195 and 3858 MiB respectively; these are not peak physical-footprint
measurements or cross-device memory guarantees. The session loaded each model component once,
encoded three image sets and served 15 image-cache hits, retaining 27.8 MiB of image data. Three
mixed long-text/image/short-text/repeated-image sequences matched the one-shot answers exactly;
median wall time was 13.04 versus 6.43 seconds. The full extraction produced 69 versus 72 proposals,
so these timings do not establish exact full-job output parity. Nine installed-model runtime tests
passed, including long-prefill initialization, fresh request state, cache invalidation, cancellation
and small output budgets. No new image-generation or cross-device quality qualification is claimed.

Structured Character Director 2026-09-20 (experimental): a dedicated movie-independent window and
shared character-reference editor now use typed appearance fields, a deterministic thirteen-section
prompt, forensic Qwen proposals, versioned style presets and separate portable documents. The local
Krea 2 Turbo recipe requests a 1920×1088 four-panel row; Vision proposes actual panel crops for review,
then serial FLUX.2 klein 9B refinement produces a 3840×2176 assembly. Separate head replacement
runs BFS at native panel size before exact 2× Lanczos preparation for HighResolution9B detail.
Reference-head masking retains RGBA and white-matted derivatives. Progress, previews, cancellation,
content-hashed completed-panel reuse and explicit uncertain-submission retry are wired. Assembly
provenance retains panel settings and reference hashes. Follow-up qualification on 2026-09-21:
local Krea generation and the four-panel
Klein/BFS/detail pass have completed with live previews and verified completed-panel reuse. Vision
preserves separate foreground instances and combines body detections to handle unequal panel widths.
New documents now default to separate eight-step BFS-only and HighResolution9B-only passes,
preferring an unambiguous installed 9B KV model; saved recipe settings are preserved. New prompt presets
separate trigger-only BFS from concise HighResolution quality wording. Legacy prompt contexts and
explicit strengths retain their behavior; strength controls show percentages. Qwen wardrobe analysis
uses a bounded torso/lap detail, an initial item inventory and literal condition-evidence checks,
with surface targets tied to observed garments. These checks do not establish visual correctness. A complete
8-bit KV run with native-size BFS before 2× detail took 600.5 seconds with 40 live preview revisions
on an M3 Ultra / 256 GB. The close-up still invented top hair and exaggerated skin texture.
A subsequent minimal-prompt comparison at 0.80 detail strength improved shirt/denim consistency,
but BFS turned the back-view head toward the camera and the close-up still exaggerated skin contrast
and changed lens tint. The back-view error exists before upscaling; this recipe has not passed visual
acceptance. The generic detail-strength default remains 1.0 pending stronger quality evidence.
Qwen character extraction includes bounded Vision head/scalp details and dedicated visible skin texture fields. Head consistency, surface realism and composition
remain experimental; the earlier combined-pass runs do not establish general performance
or peak-memory guarantees. See the
[Character Director guide](studio/README.md#character-director) for current controls and limits.

Native Qwen-Image-2.1 2026-09-20 (experimental): the existing image workspace now selects an
app-owned MLX image engine with up to ten total ordered references, 8-bit model preparation,
approximate live previews, stage/step/layer progress, cancellation, staged unloading and shared
weighted-job admission. Native settings and excess cards survive backend switches. Reference/Ripple
image editing and v4 headless jobs share the same validated renderer. Draw Things retains its
existing transport and limits; future Qwen 2.1 remote support is not claimed.

Official revision `b3179ad355be050328e483a9dfdd9e60cd62adfa` was prepared with its vision tower intact.
Tiny FP32 comparisons against pinned upstream implementations reached maximum absolute errors
of 5.22e-8 for encoder features, 7.38e-7 for transformer trajectories and 1.44e-6 for VAE output.
This does not establish full-checkpoint 8-bit parity. A 512×512, 40-step red-to-blue teapot edit
completed in 51.2 s including initial verification, with 8.82 GiB peak MLX allocation and 14 previews.
A ten-reference 1024×1024, 40-step badge render took 390.4 s inside the renderer, with 34.74 GiB
peak MLX allocation and 40 previews. Both released MLX active allocations to about 1 KiB and
reported no swap growth on the Apple M3 Ultra with 256 GiB unified memory. Process footprint and MLX
allocation are distinct measurements; these single cases are not minimum-RAM recommendations.
All ten badge numbers appeared in order, but some colors changed. Broad identity/text/alpha quality,
lower-memory hardware qualification and full-checkpoint numerical parity remain open. Native LoRAs,
tiled VAE, persistent warm models and dynamic upstream-to-native image bindings are not included.
The checkpoint's noncommercial Qwen Research License requires separate commercial permission.
A follow-up allocator-cache limit during VAE execution preserved a byte-identical 512-pixel test
image and reduced its post-render physical footprint from about 7.0 to 1.2 GiB. A 2048-square
four-step run completed with 45.5 GiB peak active MLX allocation and 40.3 GiB physical footprint;
it qualifies allocation/decode behavior, not final image quality. Memory admission now reserves
16 KiB per output/reference pixel for the untiled VAE working set, provisionally above observed
512–2048 peaks. Ten sequential completed/cancelled jobs returned to 1,068 active MLX bytes each;
five cancellations at stage boundaries released within 0.13 s. Arbitrary mid-kernel cancellation
may take longer and retains the worker termination fallback.

See [native image setup](studio/README.md#native-qwen-image-21--experimental).


LTX Ripple editing 2026-09-19: Studio adds a general clip inspector and a dedicated Ripple
Director with a resizable source preview, frame scrubbing and clickable reference thumbnails.
Frame zero is required; up to eight additional distinct references can be added. The frame editor
opens Draw Things with the extracted source image on its canvas or accepts an existing edited
image. Thumbnail context menus delete additional references while retaining the first-frame slot.
The shared local LTX 2.5 renderer executes the verified v11 IC-LoRA with eight full-resolution
Euler steps. Its editable strength defaults to 1.35, and the editable prompt starts with the
author's recommended propagation instruction. Adapter/component locations are runtime settings.

Source audio is preserved by default, with silent inputs and silent output supported. Source
frame cadence, fractional trim positions, display rotation and pixel aspect are validated;
variable-frame-rate sources are rejected before inference. New takes require explicit application,
retain frozen edited images and receipts, and verify the source identity when replayed. Document
session checks protect late image and video results. See [Ripple Director](studio/README.md#ltx-25-ripple-director).

Qualification: one author-paired source/edited-first-frame example rendered five seconds at
1152×768, 24 fps, seed 42 and strength 1.35. Sampled frames showed the white-fur edit throughout
the kitten's movement; final publication was verified as 120 frames and 5.000 seconds. This source
was silent. Separate real-media tests verify source-audio replacement, leading offsets, silence,
exact frame extraction and trim. Additional timed references are an experimental Studio extension;
nine-reference visual quality and broad edit consistency remain unqualified. Core/Studio validation
passed 2,698 Python tests (three skips) and 505 Swift tests (three skips, zero failures), and release
packaging and isolated Director interactions were checked.

Fish voice direction 2026-09-19: synthetic and sampled voices now expose pitch, pace, timbre,
accent and a short free-form voice description, with per-character settings for conversations.
These compile into visible Fish instructions without changing the spoken script. Direction is
guidance rather than an identity or accent guarantee; reference speech remains the strongest
available identity control. Qwen keeps its model-specific preset/instruction controls.

Native voice and multitrack audio 2026-09-19: Studio's Voice workspace adds independently
implemented local MLX Fish S2 Pro (qualified community 8-bit/BF16 layouts), Qwen3-TTS 12Hz Base
(1.7B/0.6B 8-bit), and Qwen3-TTS CustomVoice (1.7B 8-bit). Fish and Qwen Base accept sampled audio
with a transcript; Qwen Base also supports audio-only speaker identity. Fish supports synthetic
speech. CustomVoice provides nine preset voices and delivery instructions, without sample cloning.
Speech model locations are configured once in Runtime settings; Voice exposes Family → Installed
model, remembering each family's last selection. Legacy draft locations migrate into Runtime
settings; completed takes retain their resolved request and native-rate audio/artifacts.

Fish scripts have clickable delivery tags and reviewed local Qwen3.5 auto-tag suggestions that
preserve spoken words. Both families support sequential multi-character conversations, per-speaker
references or preset voices, per-line performance overrides and pauses. Qwen Base delivery depends
on expressive references; CustomVoice accepts text instructions. Line artifacts and sample-exact
timing remain available. VoiceDesign, speech fine-tuning and speech LoRAs are not supported.

Separate clip-anchored Voice and Music tracks share gain, pan/balance, independent fades, explicit
equal-power crossfades, optional voice-driven music ducking and per-track stereo reverb.
Room/Chamber/Hall/Plate presets expose amount/decay plus advanced tone/pre-delay; tails cross region
boundaries and gaps, ending at the movie boundary. Music ducking also lowers its reverb tail.
One mixer prepares preview, export and Voice/Music/combined drivers for independent native clips.
Older projects preserve their legacy mix policy and open with reverb off. Existing scene and
Director workflows are not rewritten. See [Voice and audio mixing](studio/README.md#native-voice-and-audio-mixing)
for model setup, reference preparation, controls and the separate model licenses.

Real speech qualification: both Fish formats and both Qwen Base sizes generated reference speech.
Qwen's two reference modes and Fish synthetic speech produced seven checked takes; a local English
recognizer recovered the exact target sentence from each. Later Fish tagged and Qwen Base reference
conversations completed, as did a two-speaker CustomVoice conversation from the app. CustomVoice
neutral/excited instructions changed generated codes and duration for the same script/voice/seed.
Recognition recovered the Qwen wording; the whispered Fish line had approximate recognition.
These checks establish execution and short English wording, not subjective voice matching,
emotional quality or general multilingual accuracy.

Native H3 and LTX 2.5 completed combined-driver tests, initially at 384×256 and subsequently at
1280×768. The later exports were exactly 5.000 seconds, 24 fps, stereo 48 kHz AAC. H3 used a full
Larry Turbo v4 adapter at strength 1 with eight evaluations through the existing headless Ref2VA
path; Studio's ordinary Turbo picker retains its task restrictions. LTX used distilled Q8 8+3
sampling with its two-stage upscale. Sampled frames were inspected; measured lip-sync quality
remains unqualified. Voice-only/Music-only driver routing has automated tests; real video tests
used the combined mode.

A four-track, ten-second cached-source mix rebuilt in roughly 350–410 ms on the qualification Mac,
before UI debounce/player replacement. Reverb DSP alone processed 60 seconds of stereo synthetic
audio in approximately 0.083 seconds (Room) or 0.373 seconds (six-second Hall decay), after imports,
with at most about 40 MiB temporary DSP allocation. These exclude media decoding/encoding and are
not long-movie latency guarantees. Preparation uses disk-backed continuous PCM, one-hour input
limits, bounded disposable caches and chunked output verification; effects require mix preparation.
Model-free regressions cover stereo/antiphase preservation, damping, convolution continuity,
bypass, region splits, driver crop parity, ducked tails, cancellation, stale inputs and legacy policy.
The isolated release app exercised presets, advanced controls, bypass retention, saving and playback.
Listening approval, full upstream checkpoint parity and low-memory hardware remain unqualified.

Timeline and export reliability 2026-09-18: native playback now quantizes shared composition
boundaries consistently, preventing black video from sub-frame instruction gaps. Playback ticks
update the playhead without rebuilding the full editor; FF/LF controls seek in movie time, including
transition offsets. Reopening a project refreshes generation descriptions and revalidates saved
takes before production reuse. Movie assembly trims AAC packet padding before concatenation so
cuts retain their planned timing. Fractional-cut, decoded-pixel and frame-order regressions cover
these fixes; live long-movie playback and seeking were also checked.

Lyric-assisted verification 2026-09-17: supplied lyrics now guide short phrase-boundary repairs
and acoustically checked corrections between matching context words. Studio retains raw recognition
and separate lyric-assisted wording, with per-word agreement/assistance/unresolved labels. Missing
or unsupported lyrics remain untimed and are not inserted into the transcript. Acoustic caches
remain reusable when lyrics change. In a small three-excerpt annotated English check (210 words),
word-edit errors dropped from 192 to 177 with the original mix and 166 to 157 after isolation;
mixed-audio words timed within 200 ms rose from 52 to 54, with no additional >1 s onset errors.
The generated song still supported 61/174 words; this is a conservative verification improvement,
not reliable automatic singing alignment. Cached-evidence comparison added roughly 1–4 ms per
excerpt and about 4 ms for that generated song on the test machine.

Resumable production 2026-09-17: Movie → Produce movie and the approved Shot List handoff capture
an immutable edit, render native units serially, prepare predecessor-dependent continuity in order,
and assemble through the existing movie mixer. Complete LTX2.5 scenes are one unit. Local retries
are bounded to 0–3; pause/resume retains verified takes and scene checkpoints. Final publication has
a recoverable journal. Applying takes verifies artifact/source receipts plus the unchanged project
and execution context; prior versions and Music track data remain intact. Self-hosted Draw Things
is explicit with no uncertain resubmission; Cloud API shots retain individual cost confirmation.
Real stereo assembly, failure/cancellation/resume and identity regression tests cover orchestration.

Native audio analysis 2026-09-17: independent MLX Beat This small0 and wav2vec2-base-960h
provide learned beat/downbeat events and English acoustic word evidence. Music-video intake
adds model setup, analysis preview, word/line support and omission/repetition flags, editable
frame-snapped cut markers and locks. Optional native UMX-HQ vocal isolation feeds only word
evidence; original audio remains the beat-analysis source and movie soundtrack. Stem and acoustic
caches are independent of supplied lyrics. Reviewed lyric cuts use explicit source seconds.
Song sections/repetition groups and vocal gaps are provisional programmatic suggestions.

Qualification: model numerical parity, all 16 words of a known spoken sentence aligned, inserted
words/absent lines left untimed. A 159.8-second song took 2.124 seconds cold and 0.184 seconds
cached on the test machine. Beat stage detected 283 beats/71 downbeats. On the same song with
its recovered generation-request lyrics, isolated vocals increased acoustic word coverage from
29/174 to 61/174; neither mode fully timed a line. Full-service timings were 2.09s mixed and 4.38s
isolated on the test machine. This is agreement/support against intended text, without independent
performed-lyric transcription or hand-timed boundaries. Sung timing remains unreliable; no claim
of accurate automatic song lyrics or semantic chorus detection.

Music-video planning and audio-driven scenes 2026-09-16: the new Movie action accepts songs,
supplied/unknown/instrumental lyrics, reference images and reusable production objects. Native
DSP onset/dynamics analysis is cached; bounded frame planning replaces a user-selected fixed clip
length. Shot List combining retains original shots and frame references, and approved shots can
be added to the timeline with the original Music track. LTX 2.5 continuous scenes now support
one shared, contiguous source-audio interval with endpoint/keyframe images. Both stages freeze
source audio; checkpoint resumes include source identity. The native chain intermediate uses ALAC
(up to 24-bit PCM); Studio/headless scene delivery restores the original interval as PCM32.

Real qualification: two shots/two image anchors, four seconds, 384×256/24 FPS, 43.8-second render
and 3.4-second resume. The source interval matched all 192,000 stereo samples exactly, and macOS
AVFoundation decoded it successfully. Scene members require the eight-frame grid and existing
2–6-member/30-second limits. English word alignment and learned beat/downbeat analysis are now available as described above;
singing accuracy, semantic chorus detection and music-video lip-sync quality remain unqualified. Workflow planning retains human reviews and
supports ordinary clip generation or the resumable production handoff after timeline application.

Native YuE2 music 2026-09-16: Studio's Music workspace uses an independently implemented MLX
score/semantic/acoustic/stereo-decoder engine, shared with headless music commands. No external
YuE inference package is installed. Guided musical tags, lyrics/instrumental mode, seed and quality
presets sit alongside explicit advanced samplers, ABC composition, guidance and precision controls.
Takes retain verified tokens/noise/latents and checkpoint content provenance for acoustic resynthesis
and decoder-only replay. Staged unloading covers success, failure and cancellation, including
weights retained by exception frames. PCM export applies global gain only when needed to avoid
clipping. The verified optional download uses the merged npario 8-bit layout; split layouts are
rejected. Weight licensing remains CC BY-NC 4.0, separate from the original engine code.

Generated music can be auditioned and placed on a stereo Music track under source audio, or
prepared as an exact, nonzero-offset excerpt for an existing native A2V clip. Default placement
avoids source-replacement tracks. Async results protect changed documents/drafts; Collect Media
preserves stage artifacts. Guided music-video planning now uses the existing reviewed Director and Shot List workflow; see the music-video qualification above.

Qualification: a real 8-bit, 32-step song ended naturally at 159.8 seconds, generated in 123.2
seconds on M3 Ultra / 256 GiB (approximately 45.2 GB process peak footprint). This single run
predates the final integrity-hashing overhead and is not a general hardware benchmark. Verified
decoder-only replay took 4.26 seconds including 2.14 seconds of source/checkpoint hashing and
2.03 seconds of decoding. A three-second excerpt drove a real LTX 2.5 A2V render; output was
384×256 at 24 FPS with stereo audio. A separate additive Music-track export retained the main
audio and stereo separation; comparison accounted for the existing limiter's 239-sample lookahead.
Native app checks exercised model inspection, generation, truncation labels, decoder replay and
Music-track placement in an isolated app/data directory. Core + Studio validation and release
packaging passed, with focused final regressions for the new controls. M5 attention, lower-memory
hardware, real BF16/4-bit generations and full-model PyTorch parity remain unqualified; measured
audio validity is not a claim of subjective musical quality acceptance.

LoRA library 2026-09-16: Runtime Settings supports multiple linked LoRA folders, enabled/subfolder
controls, an optional training-model fallback and a default app-managed location. Header-only scans
deduplicate linked files, cache unchanged metadata and report missing drives or unsupported adapters.
One searchable library shows local files and Draw Things catalogs with explicit source/compatibility
labels. Clip and image inspectors show applied stacks; Draw Things group management moves into
the library. Image edits target the draft, and folder preferences do not invalidate render inputs.
Folder discovery does not mutate saved clips or groups. Draw Things stores remain connection-owned;
native use requires supported SafeTensors adapters. No conversion/upload or new sampler is introduced.

Reference inputs 2026-09-16: Studio exposes distinct appearance/story, motion/composition and
audio purposes. Local movie preparation creates visible Ingredients sheets or Canny guides with
verified cache reuse. LTX 2.3 setup includes dedicated Ingredients/Union adapters, and automatic
control selection matches the guide family. Draw Things H3 Ref2VA maps ordered image references
through the separate helper; movie/audio references and LTX IC-LoRAs remain native-only in this
integration. Original assets and incompatible attachments are preserved. New software checks use
synthetic media and a local transport fixture; no new real-model visual qualification is claimed.

Timeline playback 2026-09-16: the viewport now plays all timeline clips using movie time, with
click/drag seeking on the ruler and a draggable playhead triangle and vertical line. Blank-area
ruler clicks are ignored; handle drags clamp to the timeline. Scrubbing preserves the previous
playing/paused state and does not change inspector selection. Split uses the shot under the playhead;
keyframe attachment times remain local to the selected shot.

Native playback references trimmed source ranges in an AVFoundation composition, with bounded
preview dimensions, asynchronous metadata loading, still/unfinished-shot timing and active audio
regions. The editing view previews transitions as cuts at incoming shot starts; rendered movie
preview remains the check for actual transitions and the finishing mix. No preview movie needs
encoding for ordinary playback. New tests decode colored source ranges, exercise real playback
across cuts and empty intervals, and cover scrubbing, cancellation, frame offsets and audio fades.
Core/Studio validation passed 2,149 Python tests and 322 Swift tests (two optional skips), plus
release packaging. Live Studio verified ruler clicks, dragging both parts of the playhead,
ignored out-of-bounds clicks and a complete six-shot playback to the edited 28.75-second ending.
Existing movie content was preserved. No model generation or checkpoint parity was run.

Release validation 2026-09-16: the combined core, Studio, workflow and remote profiles passed
2,815 Python tests, 308 Studio Swift tests (two optional skips) and 41 Draw Things transport Swift
tests, plus lint, public-document links, the generated node catalog and portable workflow checks.
The README now introduces the shared continuity controls alongside setup; the Studio guide adds
model-switch, saved-context and boundary-flash troubleshooting. The release app was built and its
H3/LTX 2.5 connection menus verified during the continuity-naming check below. This final audit did
not rerun inference, full checkpoint parity or low-memory hardware qualification.

Continuity naming 2026-09-16: the native connection picker uses **Continue scene** for H3,
LTX 2.3 and LTX 2.5. Help text distinguishes continuation from an accepted take from LTX 2.5's
grouped render. LTX 2.5's separate source-video extension is **Extend previous take**. Experimental
status remains in the help text. Saved mode IDs, render routing and model-switch behavior are
unchanged; this is a presentation update, not cross-model continuation support.
Core/Studio validation passed 2,149 Python tests and 308 Swift tests (two optional skips), plus
release packaging. The rebuilt app's H3 and LTX 2.5 menus both verified **Continue scene**;
project settings were preserved. No inference or full checkpoint parity was run for the rename.

Model-switch scene repair 2026-09-16: changing a continuous-scene member to H3, LTX 2.3 or
Draw Things now separates that shot in the same undoable edit. Remaining LTX 2.5 groups retain
their effective shared sound and boundary-image policy. Images, takes and timeline ranges stay
intact. Saved incompatible native scene connections offer **Separate this shot**, and the picker
explicitly identifies the LTX 2.5-only scene route. Ordinary per-clip continuity is unchanged.
Regression tests cover every shot position, provider restoration, Undo/Redo, saved invalid groups
and unrelated parameter edits. Core/Studio validation passed 2,149 Python tests and 308 Swift tests
(two optional skips), plus lint/docs/catalog/workflows and release packaging. Live Studio repair
cleared the H3 shot's error and retained the preceding five-shot LTX scene. No inference was run
for this UI/state fix; native sampling and model support are unchanged.

LTX 2.5 strobe correction 2026-09-16: the dark pulses at native scene joins were already
present inside sampled continuation windows. Two interacting causes were reproduced: reusing a
sampled terminal video latent as interior history, and applying overlap images again alongside the
history they had already influenced. Both sampling stages now reuse interior history and regenerate
the terminal overlap slot. Studio's default **Automatic** boundary guidance applies each image once
at its requested strength; later windows inherit its influence through motion history. **Strict**
retains repeated overlap guidance. Preparation exposes image ownership without changing attachments,
timestamps or requested strengths. A separate fractional-mask error in noise-free Euler is also fixed.

A complete rerender of the original six-shot scene retained prompts, seeds, all 12 images and native
8+3 sampling. The five original join dips measured 6.91%, 10.39%, 29.72%, 32.80% and 29.02% below
both surrounding brightness medians; all five were absent by that metric after the correction.
Dense frame inspection confirmed removal of the dark pulses without added timeline crossfades or
output brightness correction. Natural motion and gradual exposure variation remain. Export fully
decoded at 30.000 seconds, 720 frames, 24 fps, 768×448 with synchronized stereo 48 kHz audio; the
runtime unloaded. Generation took 700.66 seconds (11:41) with concurrent validation/build activity,
so this is not an isolated speed benchmark or a universal continuity guarantee.

Validation passed 2,149 Python tests plus lint/docs/catalog/workflows and 303 Swift tests (two
optional skips). Release packaging passed and the updated app verified all boundary routing during
scene preparation. Existing user takes and crossfade edits were preserved. Full upstream checkpoint
parity, low-memory hardware and combined MSR scene generation remain unqualified.

Continuous scenes 2026-09-16: Studio now sends a connected group of two to six compatible native
LTX 2.5 shots (up to 30 seconds) through the existing audiovisual latent chain. Variable windows,
per-shot seeds, global first/last/timed images, shared sound, validated window checkpoints, grouped
job export and atomic whole-scene review are implemented. Frame-match conversion can freeze the
previous take's visible ending as an explicit image. Changed documents or inputs cannot accept a
stale candidate; retries preserve earlier candidate files. Preparation flags distinct image files
on consecutive boundary frames. This initial milestone excluded MSR/reference, audio drivers and
control adapters, including control adapters hidden in ordinary LoRA slots. The later music-video
increment above adds shared source audio; MSR/reference and control adapters remain excluded.

A front-end Rill qualification rendered six five-second shots as one scene and accepted all six
source ranges together. Export fully decoded: 30.000 seconds, 720 frames at 24 fps, 768×448,
stereo 48 kHz audio. Models unloaded after publication. The initial full generation took 12:57,
versus 8:55 summed across the earlier independent frame-matched clips; overlapping sampling makes
these different workloads. Story and identity persisted, but framing/appearance changes remain at
several joins. Inspection found those changes already in incoming sampled windows, with distinct
full-strength LF/FF images one frame apart. The controlled conditioning ablations and strobe correction are recorded above. This initial
result did not establish seamless output or music suppression.

That run exposed an unbounded full-volume convolutional-VAE decode: peak MLX allocation was
29.43 GB (27.41 GiB). Staged long scenes now use the existing temporal decoder with bounded
80-frame tiles and 24-frame overlap, then release it before audio decoding. A real decode-only
check using the same saved latents took 102.46 seconds and peaked at 6.87 GB (6.40 GiB) of MLX
allocation. It retained all 720 delivered frames and exact audio duration. Mean frame SSIM against
the full-volume output was 0.9873, with final-frame SSIM 0.9811: visually similar, not bit-identical.
This measures decode memory, not a new complete-generation peak. Ordinary short-clip and diffusion
VAE paths retain their existing behavior. Low-memory hardware and combined MSR scene generation
have not been qualified. Audio timing is verified; listening feedback remains pending.

Final core/Studio validation passed 2,113 Python tests and 302 Swift tests (two optional skips),
plus lint, documentation, catalog and workflow checks. Release packaging passed after saving and
quitting the app. The rebuilt app reopened the saved scene and verified the whole-scene duration
and boundary-image warnings during preparation. Full upstream checkpoint parity was not run.

Fix 2026-09-16: full-movie preview now compares the captured project value and document session,
not independently encoded JSON bytes. Unordered JSON keys could falsely report an edit in an
unchanged six-shot movie. Regression checks preserve rejection of real edits and reopened documents.
Validation passed 274 Swift tests (two optional skips), 55 Python bridge/packaging/README checks,
catalog and release packaging. Live Studio preview of the complete 30-second LTX 2.5 movie passed.

UI and render qualification 2026-09-16: generation now starts with **WeeTodd (local)** or
**Draw Things**. Local users choose H3, LTX 2.3 or LTX 2.5 and adjust task, sampling and LoRA
controls directly. Compatible components are selected automatically; custom recipes and execution
presets remain in Advanced generation. Returning to a provider restores its saved model settings.
Prompt review identifies the effective continuity source, excludes disabled LoRAs and distinguishes
media inputs from active adapters. LTX motion continuation is labelled as video extension.

A Studio-front-end exercise recreated the six-shot Rill movie with local H3 Q8 FL2VA, the
LightX2V Turbo adapter at strength 1, four evaluations, first/last frames and 22-frame synchronized
motion context. The exported movie decoded successfully: 30.000 seconds, 720 frames at 24 fps,
768×448, stereo 48 kHz audio. Each weighted stage unloaded after generation. Visual review found
recognizable action and scene continuity, with some mid-shot exposure variation still visible.

On the tested 256 GiB M3 Ultra, the first shot took 8:59 with lower-memory paging and 4:06 with
larger-workspace paging; sampling took 7:23 and 3:15 respectively. The larger-workspace take was
not byte-identical (whole-video SSIM 0.9741). Other continuing shots took 5:19–5:58. These are
single-scene observations, not Draw Things parity or a low-memory hardware qualification.
Total time also benefited from a new bounded model-checksum cache; warm continuation identity
verification took 0.35 seconds and matched the original full-hash identity. Payloads and manifests
remain fully checked. H3 prompt assembly now preserves native prompts with leading Picture
alignment clauses and shifts continuation anchors into the sampled window. Accepted frame-rounded
durations no longer immediately mark the finished take stale; document/result races remain guarded.

LTX 2.5 comparison on the same Approach shot completed through Studio with Q8 distilled 8+3
evaluations and no H3 adapter: frame matching plus last-frame guidance took 1:38; motion/audio
continuation took 1:59. The latter published 169 frames (49 source + 120 new), and Studio selected
the new five seconds with source-in 49/24 seconds. Both outputs included stereo 48 kHz audio and
decoded without errors. The motion take retained the scene but crouched more than requested.
These comparisons used the accepted H3 predecessor; they do not qualify LTX-to-LTX movie chaining.
Reference + endpoints + motion remains unsupported as one combined route. Final validation passed
271 Swift tests (two optional skips); core Python checks passed 333 tests, focused Studio/packaging
checks passed 117 tests, and cache/continuation checks passed 62 tests. Checkpoint parity and
physical low-memory hardware suites were not run.

Feature 2026-09-16: familiar native generation controls and LoRA stack parity. Native model,
render size and seed are directly accessible, and missing conditioning no longer hides valid
sampling controls. Native and Draw Things LoRA controls retain disabled strengths and expose
explicit Add/Replace group actions. Disabled entries are excluded from renderer requests.
Native H3 Turbo import records profile/layout/auxiliary-grid metadata and resolves a supported
four-evaluation schedule while retaining the user's standard step override for restoration.
Switching backends retains each native engine's selected model and sampling settings. An opt-in
headless H3 continuation contract saves bounded synchronized latent tails with verified provenance
and trims the repeated video/audio prefix. Studio now exposes native **Clip Continuity**: independent,
visible-frame matching, and experimental motion/audio continuation. H3 uses saved native context;
LTX 2.3/2.5 use their compatible source-tail extension adapters. Source take/trim changes invalidate
preparation and late results remain inactive versions. Export retries preserve accepted source
snapshots. Known text-only H3 and LTX model/task limitations are filtered before selection.
Automatic non-Custom model selection prefers matching tasks and compatible distilled LTX profiles.

Earlier continuity validation: combined core/Studio/workflows/remote checks passed 2,677 Python tests,
Studio and Draw Things Swift suites, lint, workflow and catalog checks. Installed-model preflight
passed for H3 four-step Turbo context saving and both frame/motion modes on LTX 2.3 and LTX 2.5.
Live Studio inspection verified context saving, successful preflight and preservation of the movie.
That initial increment did not include native generations; the subsequent exercise is recorded above.

Earlier controls validation: combined core/Studio/remote checks passed 2,285 Python tests and 292 Swift tests
(two optional skips), plus lint, workflow and catalog checks. Final continuation preflight changes
also passed focused regression checks. Release packaging and isolated live UI checks covered four-step
Turbo, restoration of standard Steps, retained strengths, group save/replacement, and controls for
incomplete first/last-frame inputs. Native Turbo render quality, continuity seams, actual performance
and memory fit were not measured in this increment.

Fix 2026-09-16: reimporting a reclassified Director subject now matches its stable workflow source
and item ID, including older kind-bearing keys and aliases retained by object reuse. Existing
project UUIDs, reviewed edits and references are preserved. Ambiguous legacy duplicates stop the
transaction with guidance to merge them first. Regression tests cover reclassification, legacy
keys, merged aliases, separate workflow sources and preservation on ambiguous import.

Fix and qualification 2026-09-16: constant-frame-rate movie export. Final assembly now conforms
the completed video stream to the project frame rate after concatenation and transitions. This
fixes AAC packet-padding/timestamp gaps that could leave a 30-second export with 718 frames
instead of 720 at 24 fps. Regression cases cover six AAC clips with cuts, dissolves, and the
rounded clip/transition durations entered through Studio's UI.

A local end-to-end movie exercise used Director's reviewed plan, the image workspace, seven
accepted endpoint images and six Draw Things H3 first/last-frame clips. The finished export was
verified at 30.000 seconds, 720 frames, 24 fps, 768×448, with stereo audio; full decoding passed.
Collect Media produced an editable project with all referenced media present. Planning, image
review, clip generation and assembly were operated through Studio's front end. This qualifies
that exercised local route, not automatic movie generation or every backend/model combination.

Feature 2026-09-15: Director first-pass correctness and focused review. New guided movies use three
explicit reviews: Brief, Subjects and Shots. A detailed eight-review option remains available;
existing jobs retain their saved approval contracts. Focused cards omit empty groups and collapse
technical notes and source evidence. Unsaved edits block approval/import, batch approval is explicit,
and missing-model setup is the primary next action. Execution details remain in the inspector.

Scoped shot corrections merge only the requested fields, retain before/after evidence and cannot
change host-owned IDs or timing. Successful repairs are consumed so later continuity refreshes
cannot replay a stale correction. Short authored shots are copied directly, avoiding unnecessary
summary calls. Longer summaries validate recognized exact speech, speaker attribution and duplicate
quotes against source and approved answers. Unassigned clarification dialogue stops explicitly.
Full approved character descriptions reach shot planning. Classification receives source evidence,
and relationship requests include legal target IDs; final subject kinds remain human-editable.

A frozen two-movie production evaluation now runs the real guided runner, records full local-model
turns and SQLite checkpoints, and checks exact dialogue, identity, timing and scoped corrections.
Its default validation makes no model calls and is included in the workflow validation profile.
The small text-only suite measures specific regressions; scripted structural approvals are not
human creative acceptance. See `examples/director-production-evaluation/README.md` for limits.

Validation: combined core/Studio/workflow checks passed 2,217 Python tests and 229 Swift tests
(two optional skips, no failures), plus lint, workflow and catalog checks. A separate release bundle
built and passed signature verification. Isolated live UI checks covered setup, focused subject and
shot review, draft guards, manual editing, batch approval, deterministic prompt compilation and
reviewed-plan import. The normal app executable, Info.plist and image workspace remained unchanged.

The final local Qwen run completed one of two initial plans; its completed plan passed the frozen
exact-text/identity/timing checks. The other stopped on extra model-generated timeline fields.
The attempted action correction stopped on changed quotation punctuation and retained saved output.
Whole buildings were still classified as sets. These measured failures remain open: stronger source
preservation does not yet establish reliable first-pass completion, successful correction, or a speed
gain. Separate action/dialogue contracts, more reliable response shapes and broader fresh movie
evaluation are the next priorities. No native video or low-memory qualification was run.

Feature 2026-09-15: Director foundation and independent assistant setup. Director is now a visible
toolbar entry; the Workflows menu and portable execution contracts remain. Intake, navigation and
unfinished typed reviews persist separately from approved output. Opening Director preserves the
movie's restore snapshot, including a never-saved first movie. Saved reference additions, removals
and ordering no longer require a model call. Imports validate their definition, effective inputs and
checkpoint identity before replacing the current session. Failed/cancelled execution retains saved
results, while document-session and input guards reject late results for changed targets.

Repeated interruption cannot make an unfinished coverage review ready. The local helper checks
exact text/image token budgets before loading weights, preserves source on overflow and reports
non-retryable context/model errors. Available preparation/load/prefill/decode metrics reach the
SQLite turn archive. Human review records preserve exact scoped changes, approval states and
revision/model evidence in the same atomic checkpoint; they grant no training consent. Scoped
history avoids repeating the entire inventory for every item approval.

Set up assistant can reuse a configured external checkpoint, locate installed files or download the
pinned 4.89 GB Qwen3.5 4B checkpoint independently of the Draw Things app. Transfers support resume,
cancellation, free-space checks, SHA-256 verification and existing-file protection. Explicit local
text/image health checks are separate from downloading and wait while a Studio job is active.

The new model-free evaluation harness includes 60 synthetic cases across ten task categories,
independent expected answers, source-group splits and versioned reports. Frozen corpus revision 2
with concise output templates passed 34/40 development and 15/20 holdout strict contracts on the
tested 256 GiB Mac. Production prompts differ; these are small-task diagnostic results, not an
app-wide accuracy or low-memory qualification. Remaining failures include exact text/formatting,
one taxonomy choice, one relationship ID and one route label.

A separate bounded Qwen3.5 MLX 4-bit experiment trained a language-only adapter, saved it and
reloaded an identical loss while preserving vision weights. Vision inference failed before training
in the installed MLX-VLM runtime, so alternate-runtime vision, task adapters and training remain
unavailable in the app. No dependency patch, embedding service or resident model service shipped.

Validation: combined core/Studio/workflow/remote profiles passed 2,449 Python tests; 25 targeted
follow-up tests cover subsequent fixture/documentation findings. Final Studio Swift reported 214
tests with two optional skips and no failures; helper Swift passed 41 tests. A separate
release bundle with corresponding helper source passed signature verification. Live isolated UI
checks verified external-model reuse, explicit text/image health, model selection and first-movie
draft recovery after full relaunch. The running app bundle was preserved. No native video render,
checkpoint parity, clean-Mac install or low-memory hardware qualification was performed.

Subsequent priorities: broaden production quality evaluation, measure model/cache reuse with shared
memory coordination, and add a consent-aware SQLite learning data layer. Full generation/timeline
integration and adapter activation require separate validation.

Product direction 2026-09-15: WeeTodd Studio is the primary standalone macOS app; the maintained
ComfyUI nodes are a secondary interface to the shared engines. Draw Things is central to fast
inference and model reuse. Native MLX engines supply additional models and advanced tasks beyond
the current Draw Things integration, with LTX 2.5 an existing example. Additional native models
should address useful feature gaps. Future Draw Things model discovery still requires verified
task/configuration mapping; compatible installed weights are reused only by supported native loaders.

The public project and repository name is WeeTodd Studio / wee-todd/WeeTodd-Studio. The README now
starts with standalone setup, backend choices, shared-model limits and product workflows, while
retaining the full node/native reference and workflow catalog. App, headless, authoring and agent
guidance follow the same direction. Package/import/node IDs, saved projects and existing checkout
paths remain compatible. This is a positioning/documentation change, not new inference support.

Validation: 1,827 Python tests passed across core and Studio; Swift reported 191 tests with two
optional skips and no failures. Markdown lint, 133 local documentation links, the generated node
catalog and portable workflow checks passed. The 33 changed ComfyUI workflow files contain only
installation-prose changes. A separate release build and signature verification passed; the running
app was preserved. GitHub repository naming/description and the local origin URL were updated;
source/documentation edits remain uncommitted. No generation or dependency installation was run.

Fix 2026-09-15: Project review reliability and editor responsiveness pass. Open/New now isolates
undo and document identity, preserves departing dirty work in per-session Recovery snapshots, and
updates the active startup snapshot immediately. Native and Draw Things clip preparation capture
the original document/session and inputs. Late results preserve edited clips as versions and report
saved artifacts when their destination was closed or deleted. Valid reviewed preparation is reused.
Render versions retain usable source intervals; known trims and extension offsets survive version
switches. Ambiguous legacy append offsets cannot be reconstructed and start at the selected known
usable interval. Movie transport uses the complete movie duration.

Attachment hashing now streams off the UI thread, deduplicates reads and caches by file revision;
Draw Things submission rechecks contents and explicit preparation retries transient I/O failures.
ImageIO previews decode to bounded sizes with a shared 64 MiB cache. Main editor controls have
accessible labels, current-shot empty-state guidance and a readable preparation summary.

H3 convenience generation now reuses staged text/sampler/direct AV publication and unloads on
success, failure and cancellation. Changed resident AdaLN schedules reload discarded transformer
weights. LTX sampler wrappers release weighted ownership before component swaps, including DFR;
unsupported chain modes reject before component inspection or prompt encoding.

Public/local guidance now reflects supported Draw Things and planning scope, narrower skill routing,
correct workflow cache semantics, expanded staged review coverage and safe worktree hook resolution.
Tracked validation profiles cover core, Studio, workflows and remote integration without duplicate
checks within an invocation. CI runs those profiles. The owned installed hook was backed up and
migrated through the tested installer. Packaging supports a separate output bundle.

Validation: 2,399 Python tests passed across the four profiles (1,745 core, 369 Studio/remote,
285 workflows); all six shipped Studio definitions validated. Studio Swift reported 191 tests with
two optional skips and no failures; Draw Things Swift passed 38 tests. Local hook/gate tests passed
10 cases. Compilation, broad source lint, Markdown lint, catalog checks and portable H3 API preflight
passed. A separate release bundle built and passed signature verification; the existing app executable
and Info.plist remained byte-identical. No staging or commit was performed.

No real-model renders, checkpoint parity, peak-memory benchmarks, clean-machine installation or
remote CI run were performed. Workflow draft/resume and AI-assistant usability/performance redesign
remain the next review; this pass changes their documentation/validation only.

Feature 2026-09-15: Execution history now includes a full Model turns inspector for each step.
New model requests and cached-response uses retain exact system/input text, returned text, image
references, runtime/settings, elapsed time, errors and recorded JSON/schema validation. Rejected,
cancelled and interrupted attempts remain inspectable; returned text is not treated as approval.
The separate local SQLite archive is capped at 16 MiB (or less under the job's storage budget),
reserves response capacity before generation and stops explicitly when full instead of rotating
away transcripts. Images and weights are not copied. The viewer pages metadata and loads one
selected transcript off the UI thread, with System, Input, Response, Images and Details tabs.
Older checkpoints expose retained full messages and label missing fields and chronology honestly.

Validation: 227 Python workflow/review/bridge/packaging tests passed; 160 Swift tests ran with two
optional skips and no failures. Coverage includes malformed-response retries, cancellation/cache
reuse, interrupted calls, archive limits and read-only SQLite inspection. Release packaging and
signature verification passed. The rebuilt app displayed all 22 retained description-review
responses from the user's current run; full system/input/response text was verified in the UI
without running generation or changing approvals.

Feature 2026-09-15: Workflow Execution history opens a read-only inspector during and after runs.
It explains registered operations, displays stored step durations and recursively counts retained
model responses, including object-level child records. New checkpoints keep bounded activity entries
for execution, explicit/upstream regeneration, changed-input execution, resumption and saved-step
reuse. Activities record real model requests, cached responses, outer step retries, call timings,
short task/system excerpts and errors. Manual description/coverage reviews have separate entries.
Failed and cancelled steps now retain elapsed time. History remains observational and does not
participate in approval or cache decisions.

The inspector reads checkpoints off the UI thread every two seconds and updates live elapsed time
once per second. Retention is capped at 40 activities and 20 details per activity with explicit
omission notices; no model/media copies or unbounded diagnostic files are introduced. Old checkpoints
show their actual saved timing/responses and explicitly lack reconstructed retry/regeneration history.
Returned model text is distinguished from validated step output; outer retries and per-object calls
are not conflated. Process interruptions disclose incomplete timing.

Validation: 222 Python workflow/review/bridge/packaging tests passed; 157 Swift tests ran with two
optional skips. Tests cover retry persistence, cancellation timing, zero-model-call resume, history
bounds, child-record calls, separate manual reviews and backward-compatible decoding. Release app
packaging and signature verification passed. The live UI loaded the user's existing subject-review
checkpoint without rerunning or editing it: extraction 14.0 s, linking 35.7 s, description review
101.6 s (22 retained responses), coverage 70.6 s. New telemetry was exercised with deterministic
backend fixtures; no new real-model render was required for this change.

Fix 2026-09-15: Draw Things Keychain credentials are reused in memory for the Studio session.
Concurrent successful reads share one lookup. Credential writes/removals invalidate cached access,
including failed mutations; denied and missing reads remain retryable. Clear Session Access in
connection settings forgets cached credentials without deleting saved keys. Saves/removals and
session clearing run off the UI executor as reads already did. No new credential file or relaxed
Keychain ACL is introduced.

Packaging accepts --signing-identity or WEETODD_STUDIO_SIGNING_IDENTITY, remembers successful
choices in ignored build settings, signs nested tools before the app, and verifies signatures.
An unavailable configured identity fails without replacing the previous app or falling back to
ad-hoc signing. Ad-hoc builds remain available with an explicit warning. Stable authorization
across updates still requires a suitable installed signing certificate; this development Mac had
zero valid signing identities, so the verified local build remains ad-hoc. Certificate-signed
upgrade authorization and notarization were not tested.

Validation: 154 Swift tests ran with two optional skips; 35 Python Studio bridge/packaging tests
passed. Regression coverage includes concurrent reads, credential changes/removal, failures,
missing entries, session clearing, signing order, saved identity precedence and failed signing.
Release app packaging/signature verification succeeded. Studio reopened and the new Clear Session
Access control was exercised successfully while the saved credential remained available. No live
cloud generation or real-Keychain permission lifecycle test was run for this change.

Fix 2026-09-15: resuming an approval workflow preserves completed documents across runtime-only
changes (including a rebuilt Draw Things helper and changed output-token limits). Previously the
helper's file timestamp participated in the execution key, causing reviewed subject extraction
to rerun and overwrite descriptions/approvals after an app rebuild. A separate content key checks
the saved step definition, resolved inputs, upstream outputs and reference-image contents.
Legacy checkpoints derive that key from their saved metadata before current runtime metadata is
applied. Completed-step execution provenance remains attached to its original runtime. Explicit
regeneration and changes to source content retain normal invalidation behavior.

Validation: 216 Python workflow/review/bridge/packaging tests passed; 151 Swift tests ran with two
optional skips. Regression cases cover edited and partially approved outputs, legacy migration,
runtime/token changes, and reference-content invalidation. An isolated copy of the user's legacy
workflow resumed against the current helper without model calls or lost descriptions. Six lost
object descriptions were recovered by original IDs from previously observed text and saved
image provenance; unverifiable historical approvals/reference assignments were not fabricated.

Feature 2026-09-15: Draw Things image generations display streamed, approximate live previews
and sampling steps in Studio. The helper uses the pinned dependency's lightweight latent
visualization without loading another VAE. Model/channel validation and throttling keep previews
best-effort; unsupported or absent previews leave generation and final-image delivery intact.
One temporary PNG is overwritten per job. Preview revisions refresh the viewport independently
of saved result paths, and previews never become assets or conditioning. Studio clears preview
state/files on success, failure and cancellation; only the active job's preview path is accepted.

Validation: 151 Studio tests (two optional skips), 38 Draw Things transport tests and 86 Python
adapter/client/image/bridge/packaging tests passed. A real local FLUX.2 Klein 9B KV image run at
1280×768, 8 steps showed live previews while sampling, then replaced them with the finished image.
Exactly one asset was added; the temporary preview was removed and the saved draft and timeline
were unchanged. Transport fixtures verify preview delivery before final publication; bridge
fixtures cover success/failure/cancellation cleanup and rejection of unrelated paths. Local
preview rendering is qualified; DT+ preview availability and video previews are not qualified.

Fix 2026-09-14: image regeneration now exposes explicit Random each generation / Fixed seed
modes. The reported duplicate images had identical fixed seeds, requests and file hashes;
the previous Randomize seed button selected a fixed number once. New image drafts default to
random mode (-1), while restored/imported fixed seeds are preserved. New fixed seed is explicitly
a one-time choice. Each generated asset still records the resolved seed for reproduction.

Validation: 149 Swift tests ran with two optional skips; 63 Python adapter/bridge/packaging tests
passed; release packaging passed. Two consecutive local Z Image Turbo generations at 1280×768,
8 steps, with identical prompt and non-seed settings produced different seeds, fingerprints and
image hashes. The saved draft retained -1 and the preview updated to the second image. The active
reference workspace was left in random mode. No cloud generation was used.

UI fix 2026-09-14: after a reported zoom-related unresponsive state, a process sample showed
the main thread idle in the event loop and no active generation. The old transformed image was
visually clipped without explicitly limiting hit testing. It is replaced by a scrollable viewport
with explicit bounds and non-interactive image content. The reference editor opens larger and
allows resizing; reference setup, existing references, the mood board and prompt can collapse.
Tools collects secondary actions. Config and connection dialogs present on the active image
editor instead of competing with the parent approval sheet. New results reset canvas zoom.

Validation: 147 Swift tests ran with two optional skips; 33 Python bridge/packaging tests passed.
Native testing reached 300% zoom, scrolled the image and opened the model/Tools menus without
losing responsiveness. Config and connection dialogs opened above the editor and dismissed cleanly.
The user's movie and saved image drafts/previews compared equal to their pre-update snapshots.
The process sample did not demonstrate a CPU deadlock; this qualifies the zoom interaction fix,
not a claim that every possible source of app unresponsiveness has been eliminated.

Fix 2026-09-14: the image-model picker now discovers its selected connection automatically on
opening and connection changes. Previously an unloaded catalog showed only the saved model as
a fallback; clearing that selection made the picker look empty. Loading, failed discovery,
empty catalogs, missing saved models and incompatible inputs now have distinct messages.
The image list is independent of selected model and inputs. Failed refreshes retain the last
successful catalog. Discovery uses a separate lightweight bridge, combines concurrent requests,
and rejects replies invalidated by connection edits. Restoring/importing drafts no longer runs
picker-change handlers that clear models or LoRAs; explicit edits retain compatibility checks.

Validation: 147 Swift tests ran with two optional skips; 33 Python bridge/packaging tests passed;
release packaging passed. Native testing loaded all nine local image models after restart without
Refresh, selected Klein, cleared the selection and verified all nine remained, reopened Krea with
its selected LoRA intact, then cleared/reselected the connection. The temporary LoRA was removed;
the editor remains on the user's local connection with no model selected. Failure retention,
concurrent discovery and stale replies were tested with injected responses; no cloud or image
generation was submitted for this fix.

Fix 2026-09-14: reference previews use distinct subject/reference-number labels and path-based
accessibility identifiers. Workflow thumbnail rows use file identity instead of array indices;
popup presentation captures an immutable file selection and resets preview state for that file.
This removes duplicate `00000000.png` / subject-only labels and prevents a removed row from
retargeting a neighboring preview. The Candidates menu also numbers results. Existing files,
asset names and reference bindings are preserved. Regression coverage includes duplicate
filenames, label changes and removing the first reference: 141 Swift tests ran with two optional
skips; 33 Python bridge/packaging tests passed.
Native checks opened both numbered subject references, switched to a numbered mood-board
reference, and verified distinct Candidate 1/2 menu entries. Two existing mood-board entries
referenced the same original file; they correctly display the same image and were left intact.

UI 2026-09-14: reference thumbnails now open a large original-image preview with Fit,
Actual Size, zoom (10–400%) and scrolling. Workflow approval, project subjects, reference
generation and mood-board thumbnails share the same accessible preview button. Loading an
unavailable file shows an actionable message; opening or closing a preview does not alter
reference bindings or approval. The original image is loaded only when its preview opens.
Validation: 138 Swift tests ran with two optional skips; 33 Python bridge/packaging tests passed.
Release packaging passed. Native testing opened both saved character candidates independently,
verified original dimensions, Actual Size, zoom and scrolling, and returned with Escape to the
same unapproved subject. No generation was needed for this UI change.

Feature 2026-09-14: object approval now offers **Create reference…**, opening the existing
Draw Things image workspace with editable character, portrait, prop, environment, set,
wardrobe and custom templates. Existing references can be explicitly loaded onto the canvas
or mood board when supported by the selected model. Krea Turbo and Klein starting settings
are optional; model, LoRAs, prompt and generation parameters remain editable. The picker
includes recognized Draw Things image families and registered custom checkpoints. Unknown
future architectures still require transport support. Qwen Edit Plus/2511 supports mood-board
inputs; base Qwen Image does not. Structured pose/ControlNet authoring is not part of this change.

Each candidate is saved in Project Assets with source-object/template provenance. **Use as
reference** attaches it without calling Qwen or approving it. Changed reference bindings invalidate
dependent approvals and mark older image analysis stale. Per-object drafts resume separately from
the ordinary image workspace; references attached to reused library objects remain movie-local.

Validation: 276 focused Python workflow/bridge/packaging tests passed; 138 Swift tests ran with
two optional tests skipped; all 37 Draw Things transport tests passed. Release helper packaging
and the signed Studio app build passed, along with Ruff, compile and README catalog checks.
Native validation completed a local Krea 2 Turbo eight-step 1280×768 character sheet, attached
it during workflow approval, reopened its saved draft, then generated a four-step Klein 9B
candidate using that sheet as a mood-board reference. Both outputs are saved and attached with
approval still pending. Source descriptions and all non-asset movie fields remained unchanged.
The models produced usable three-view layouts but changed appearance details, and ear tips were
cropped; these are review candidates, not qualified identity-perfect sheets. Qwen Edit and the
other template/model combinations have contract coverage but were not live-rendered in this pass.

Fix 2026-09-14: a saved character review failed twice because Qwen cited image zero with no
attached images. No-image design drafting now uses five plain visual fields with host-owned
proposal labels. Legacy-shaped image claims without attachments become unverified proposals;
invalid real source/image citations are never rebased. Reference-image reviews retain their
provenance checks. Initial guided discovery now follows cited-name extraction with a bounded
per-object source-phrase pass, retaining established visual traits and clarification answers.
Classification cards distinguish a source summary from a reviewed appearance proposal. A host
check also flags named inventory objects inserted into another object's appearance, even when
the model critic misses the conflict; explicit object-ID references remain allowed.

Validation: 275 focused Python workflow/bridge/packaging tests passed; 135 Swift tests ran with
two optional tests skipped. Release packaging, Ruff, compile checks and README catalog checks
passed. A real no-image review in the rebuilt app replaced the saved JSON failure with a concrete,
unapproved character design. Both character reviews completed. The named-object guard triggered
a second corgi draft that removed the stolen crystal from its body. Source evidence and object IDs
were preserved, and the autosaved movie compared equal to its pre-test snapshot. Qwen's critic can
still miss vague or inappropriate choices; these results qualify error recovery and useful draft
generation, not automatic design correctness. No new image-conditioned review or video render
was run for this fix.

Follow-up 2026-09-14: Studio now defaults new movie workflows to **Create a movie**. Friendly
creative inputs and consequential identity questions precede extraction. Human gates separate
classification, inventory/library reuse, detailed visual design, coverage, treatment, shots and
H3 prompt drafts. Original source passages and app-issued object/question IDs remain protected.
Saved extraction-only workflows expose a separate guided entry instead of changing their definitions.

Guided extraction uses compact cited-name selections, classification uses bounded local slots,
and treatment uses compact action arrays with host-owned cast records. Guided shot planning receives
approved character/prop/set definitions and creative preferences. Exact approved locations are
checked. Final structural review precedes deterministic H3 prompt compilation; dynamic inventory
links do not force future scenes or hidden held props into earlier shots. Import requires all steps
to complete and all required approvals to remain valid. Compiled subject IDs map to the approved
inventory, including library replacements, and exact prompt drafts are retained in shot direction.

Local Qwen remains fallible: this qualification required explicit review corrections to object
links, an edible canapé described as a replica, invented character hardware, and several story/action
details. Model coverage notes can also be inaccurate. These are human-review gates, not an autonomous
factual-quality guarantee. No frames, movies, image sheets, cloud jobs, adapter training or timeline
generation are enabled by the guided planning milestone.

Qualification: the isolated cat-woman/corgi fixture completed every gate with six reviewed objects
and six five-second shots (720 frames at 24 FPS). The real Python checkpoint passed native Swift
decoding/import with no duplicate objects; shot references and exact H3 prompt text were retained.
135 Swift tests ran with one optional vision test skipped; 266 workflow/bridge/packaging Python
tests and 333 node/runtime/README/workflow regressions passed. Workflow Ruff, compile checks,
example validation and README catalog checks passed. Release packaging passed. This qualifies the
reviewed 30-second path; long-form story quality and automatic frame/video generation were not tested.
Native UI checks verified friendly intake, answer/save/approval gating, the legacy workflow entry,
completed-job reopening, and the full-width H3 review with import available only after its gates.
The original indoor-pool review was restored; autosaved movie JSON matched its pre-test snapshot.

Follow-up 2026-09-13: reviewed subject inventory v1.2.0 adds a final whole-inventory coverage pass
after description enrichment. Validated draft links and exact phrase-to-ID anchors are retained
even when another proposed component is invalid. Approved rows and their dependency closure remain
unchanged; proposals are separate. Missing objects can become movie drafts through an explicit
button. Movie/global library candidates include pinned identity and definition metadata; exact
same-kind name/alias matches are supplied deterministically and semantic matches remain advisory.
Explicit reuse on import checks source freshness and target dependencies, then remaps references
transactionally. Review catalog refresh is separate from frozen execution inputs. No media copies.

Local Qwen3.5 4B qualification: a fresh three-object run completed in 31.49 seconds / six calls,
retaining Mara → jacket (wears), Mara → compass (holds), two indirect phrase anchors, one missing
helmet suggestion on Mara, and one exact jacket library match. The model still emitted rejected
components and inaccurate advisory notes; these remain visible and never authorize reuse or
approval. Native UI verified semantic link navigation, library preview/choice persistence, review
catalog refresh preserving execution inputs, and unapproved missing-object draft creation. The test
draft was undone and the autosaved movie compared equal to its pre-test JSON. Automated qualification: 124 Swift tests
(one optional skip), 227 root-run workflow/bridge/packaging tests; backend review also ran its
252-test regression selection. Ruff and whitespace checks passed. Release packaging passed.

Follow-up 2026-09-13: native description editors now decorate linked object names, aliases and IDs
with inline links and description tooltips. Navigation remains internal to Studio. Presentation does
not insert markup or change approval signatures; ambiguous names stay unlinked. Workflow drafts
remain editable, and approved descriptions remain selectable for link navigation.
Validation: 119 Swift tests ran (one optional skip), including native text-storage tooltip refresh,
internal navigation and plain-text preservation; 33 Python bridge/packaging tests passed. Release
build passed. Native UI confirmed inline appearance and navigation on the isolated Mara/jacket
fixture; the original pool review was reopened without editing its contents.

Follow-up 2026-09-13: production-library foundation is implemented in Studio. Characters,
environments, sets, legacy locations, props, clothing and outfits have stable IDs, tags, typed
relationships and distinct placements. Sets select an environment parent. A metadata-only SQLite
catalog publishes immutable graph packages; movies import pinned snapshots without media copies or
silent replacement of conflicting definitions. Environment publication includes its sets; set/shot
resolution excludes siblings. Movie changes and shot-only appearance notes preserve global identity.
Transitive definition changes invalidate dependent description/reference/shot approvals. Workflow
imports validate IDs and bounds before transactional mapping to project IDs; merges/deletes preserve
reference integrity. The native library supports search, publication, package import/export and
related-object navigation. Shot exports now include linked media metadata and resolved snapshots.

The reviewed builtin v1.1.0 inserts project.link_subjects@1 before description review. It preserves
identity/evidence, proposes known-ID links and flags missing reusable objects without inserting them.
Multiple placements can target the same prop. The workflow editor exposes relationship roles and
placement notes; human approval remains authoritative. Saved old builtin definitions remain pinned.
Initial native qualification verified package import, environment publication, tag search, separate
set/prop grouping, parent selection and two placements navigating to one object ID. The temporary
fixture import was undone and the autosaved movie compared equal to its pre-test JSON; its temporary
catalog row was removed. The empty SQLite catalog occupies 12 KiB. No media/model copies were made.
Validation: 116 Swift tests executed with one optional test skipped and no failures; 184 targeted
Python workflow/bridge/packaging tests passed; Ruff and whitespace checks passed. A local two-subject
Qwen3.5 smoke test first exposed reversed “jacket wears actor” semantics. The direction check now
retries once, then preserves the original description with advisory needs_attention. The corrected
run completed in 12.01 s / three calls, retaining “Mara wears jacket” and rejecting the inverse.
No descriptions or references were automatically approved. This is assisted graph authoring, not
proof of semantic correctness; human review remains necessary.
Automatic sheets, endpoint generation/timeline application, saved appearance presets and explicit
library version reconciliation remain next milestones.


Fix 2026-09-13: corrected the subject approval dead end after a user edits a description.
Human approval now accepts the exact saved text independently of the optional agent report,
matching project-level approval. Failed or older agent notes remain visible; no model call or
rewrite is required. The subject card offers Save & approve description and stops before approval
if saving fails. Empty names/descriptions, incomplete steps and stale checkpoint revisions remain
protected. Existing approvals still lock editing until explicitly unlocked.
Validation: 144 focused Python tests and 106 Swift tests passed (one optional Swift test skipped).
The rebuilt app passed an isolated native UI edit → Save & approve test, preserving the agent
report and locking the saved correction without a model call. The original checkpoint was unchanged.


Follow-up 2026-09-13: subject descriptions now have a bounded drafting/independent-critique
operation, a reviewed subject-inventory builtin, and an individual review action for existing
checkpoints. The workflow UI accepts up to eight reference images, sends them to local Qwen3.5
4B for both stages, displays image observations separately from proposed additions, and links
those images into Project Assets on import without media copies. Existing approvals remain locked;
agent reports remain advisory to explicit human approval (see the approval fix above). Source-labeled visual phrases must
match their cited text; unmatched paraphrases/additions are conservatively reclassified as proposals,
so a valid citation ID cannot certify invented details. Project approval remains an explicit human
decision with the imported report visible. Documentation explains this distinction.

Live qualification on isolated copies of the pool case and an existing warrior portrait confirmed
image transport and useful visual observations (weathered steel, rivets, dark leather, facial hair).
It also exposed false-positive critiques, contradictory details and malformed critic JSON from the
4B model. These remained needs_attention, never automatically approved. The two-round limit is
intentional; this is an initial assisted review, not a guarantee of visual or factual correctness.
Native UI qualification verified the image picker, remove/re-add thumbnail controls, retained image
bindings on job reload, and review execution from Studio. Automated validation: 143 focused Python
tests and 106 Swift tests passed, with one optional Swift test skipped; release bundle rebuilt.
No new image generation, downloads or cloud CU use occurred. Original user checkpoints were not
rewritten by these tests. At that milestone, storage remained portable JSON; the production-library follow-up below adds a separate global SQLite catalog.


Reconciled 2026-09-09 against the local source and saved acceptance evidence.

Follow-up 2026-09-13: subject workflow results now default to native grouped review, ordered as
Characters, Environments and Props, then by name. Names/descriptions can be saved and individually
approved; IDs and source evidence/suggestions are read-only. The shared review backend protects
these fields and approved subjects, including older checkpoints without per-item state. Explicit
approvals transfer to newly imported project subjects; existing project edits remain preserved.
The project subject browser uses the same grouping. JSON remains an optional inspection view.
At that milestone, storage used portable project/checkpoint files. The later global catalog does not migrate or replace those files.
Qualification: 127 focused Python tests and 105 Swift tests passed (one optional Swift test skipped),
and the signed release app was rebuilt. Live native UI checks on a separate copy of the user's
21-subject checkpoint verified grouping, retained drafts across selection, name/description save,
approval locks, approval persistence after reopening and unlock. IDs/evidence/suggestions, other
subjects and the original checkpoint remained unchanged. The original result is reopened for review.

Follow-up 2026-09-13: investigated the reference-image picker showing a beachball without a dialog.
macOS logs show its open/save service exiting on `SecCodeCopyGuestWithAttributes` error 100002;
the running Studio process predates the replaced app bundle. Packaging now checks for the running
destination app before building and again before replacement, preserving it with a quit/retry
message. Regression tests cover a running app and an app launched during packaging. After normal
quit/relaunch, the native file picker opened successfully during subject-review qualification.

Follow-up 2026-09-13: first project-planning milestone adds optional project-owned subjects and
shots, individual description/reference approvals, source preservation, workflow import, native Shot
List editing, reference-image links and JSON export. Reimports preserve user edits and stable IDs;
subject/reference/timing/continuous-ending changes invalidate affected approval signatures. Existing
projects decode without planning data; no timeline clips are modified. Source extraction uses local
Qwen in bounded sections, host-assigned IDs and host-copied numbered source evidence. The original
14,707-character script completed in 78.1 s / 12 calls, producing 21 draft subjects and correctly
preserving the dog's natural brown eye and sapphire optical eye. Semantic duplicates and some
classification choices still need review/merge; neither completeness nor identity is automatically
certified. The checkpoint is about 100 KB. No media/model copies or cloud generation were made.
Dedicated DT sheet workflows, automatic endpoint generation/visual checks and timeline application
remain subsequent milestones. Native UI access timed out, so visual interaction qualification is
still open. The live inventory also passed actual StudioCore import, repeated-import deduplication,
and project save/reopen checks with all subjects left as drafts. Independent review identified and
fixed reference-file changes leaving shots approved, and missing completeness warnings at the
per-section extraction cap. These now have focused regressions.

Follow-up 2026-09-12: reproduced the 14,707-character screenplay failure. Qwen accepted 3,500
input tokens (4,096 limit), returned 142 output tokens without truncation, but omitted the final
object brace. This was malformed model output, not an input-length rejection. Parsing now repairs
only one missing outer closer before normal strict validation; truncated responses and incomplete
strings/inner containers are rejected. The latest rejected response is retained for diagnostics.
Explicit sequential `[Shot N]` scripts are summarized shot by shot, with count/timing validation
before weighted work. The unchanged six-shot script reached story approval in 31.0 s through the
shared runner. Source text and the original failed run remain preserved; summaries still need
human review for visual identity and action fidelity.

Follow-up 2026-09-12: movie planning v2 now uses typed story actions and clip states instead
of splitting prose. It plans exactly one distinct action per clip; longer outlines are expanded
one story phase at a time in batches of at most four actions. Reference images are observed once.
The story and clip-state steps pause for explicit human approval. Studio has native story/clip
editors, approval/unlock controls, and instructed repair of individual clips. The shared CLI
supports the same revision-checked review mutations. Item caches reuse unaffected approved clips;
changed ending states revalidate subsequent continuous clips, while independent cuts can reuse
saved choices. Character IDs, frame layout, JSON types and approvals are checked before saving.
Endpoint descriptions are assembled from reviewed cast/location/states without another model
call. Structure validation is distinct from human review; neither cached nor fresh model prose
is presented as a guarantee of creative correctness. Existing v1 operations/jobs remain supported.
Checkpoints retain new-call prompts/responses and runtime fingerprints without copying weights,
media or unbounded histories. See the workflow authoring guide for bounds and review commands.

Qualification found and rejected two weak approaches: stretching a few broad beats across clips
repeated actions; asking Qwen4B for a large JSON outline produced malformed output. Phase-scoped,
small batches produced a complete 12-action outline in 19.7 s, and the 12-clip state plan in
77.7 s total. This is slower than the earlier 54.4 s prose planner and is not a matched sampling
speed claim. The gain is explicit intermediate control, stricter structure and targeted reuse.
Some generated states still describe motion and one endpoint incorrectly returned to a dungeon;
creative review and correction remain necessary. The instructed repair corrected clip 10 to a warm
cottage interior and revalidated clips 11–12 in 14.5 s / three model calls. Approved clips 1–9
were byte-identical and retained approval. A manual final-state edit used no model call; unchanged
resume added no executions. The resulting plan has 12 distinct last states, 1,440 frames, valid
structure and a ~66 KiB checkpoint. Fixed cast descriptions are excluded from premature-event
warnings, preventing stable clothing from being misreported as a future story event.
Validation: 456 selected Python tests pass, including 21 focused structured/review tests; Swift
ran 93 tests, 92 passed and one opt-in installed-model test skipped. Separate local Qwen runs
qualified story/clip planning, instructed repair and cached resume. Independent review found and
verified fixes for stale approvals on Run next, reverting edits, and repair completion reporting.
Ruff, compileall, portable H3 preflight, README node catalog and the release package pass.
Native app inspection repeatedly timed out, so interactive testing of the new editors remains
open; the existing user app session was not force-closed. No model downloads or video renders ran.

Follow-up 2026-09-12: fixed the dungeon movie-planning regression. The allocator no longer
copies the entire story into every clip. It partitions timed visual/action sections into clip-local
sentences, keeps camera framing attached to actions, excludes audio-only directions, and validates
story time coverage. Untimed stories distribute actions in order; sparse plans are flagged rather
than padded with invented events. Endpoint requests put the assigned action after the starting
frame context. Review now warns about repeated actions/endpoints, early fades, and possible future
story phrases; these are bounded heuristics, not a semantic-quality guarantee. The runner version
invalidates stale cached plans on the next execution. Original user run records remain untouched.
Qualification: eight focused allocation/review tests and 435 selected Python tests pass;
Swift has 89 passing tests and one opt-in skip. A matched run using the user's unchanged dungeon
story and a fresh end-to-end Studio run both restored chronological progression. Studio completed
in 54.4 s (original 67.3 s), with 12 distinct actions/end descriptions, 1,440 frames at 24 FPS,
and valid shared endpoints. The old output has only three distinct last descriptions and is now
flagged for repetition. Live UI verified completion and cached resume without additional calls;
the corrected test job is left open. This supersedes the earlier UI-timeout qualification limit.
The review remains heuristic; generated visual identity/motion and movie rendering were not tested.

Follow-up 2026-09-12: portable workflow contracts now have a shared sequential executor and
handlers for all eight registered operations. Studio exposes built-in/imported definitions,
editable typed inputs and image thumbnails, step results, Run next/remaining, pause/resume,
regeneration and executable local job export. Prompt Assistant links to the staged editor.
The same runner serves the bridge and `scripts/run_studio_workflow.py`, with typed output
validation, bounded retries/calls/time, atomic small JSON checkpoints, exclusive run locks and
dependency invalidation. Existing models/media stay referenced in place.

Movie planning provides exact project-frame allocation and endpoint descriptions, with continuous
clips reusing the preceding last frame. It does not generate images/video or mutate timelines.
Task-adapter metadata supports LoRA/QLoRA declarations; tensor loading, training and dataset
export remain unimplemented. Local 4B testing exposed malformed nested endpoint JSON, so endpoint
writing was split into smaller text tasks and bookkeeping moved into the host. A model-generated
review incorrectly flagged a valid one-sentence edit; reviews remain advisory. Reference evidence
is now supplied only to edits explicitly requesting images, preventing old image subjects from
repeatedly overriding requested changes. See `examples/studio-workflows/README.md`.
Validation: 502 selected Python tests passed, including 21 executor tests and 38 contract tests.
Swift ran 90 tests: 89 passed and the opt-in installed-model XCTest was skipped; separate real
local Qwen text/vision workflow runs were exercised. Ruff, compileall, portable H3 preflight,
README catalog, wheel-only imports/resources, managed-dependency hash dry-run and release app
packaging passed. Live native UI inspection still returns a computer-use timeout, so the new
workflow panel has build/core-test coverage but awaits an interactive smoke test. The running
user session was not force-closed. No new video renders or tensor-training qualification ran.
Fresh final-code runs: staged editing with one reference completed in 27.40 s and produced
“A red fox stands in a snowy forest lit by orange fire.” A two-clip/10-second movie plan
completed in 21.95 s with 240 frames at 24 FPS and an exact shared endpoint. The story test
still advanced to its ending too early despite explicit time windows; semantic pacing and
still-frame prose need human review and further qualification before automated movie generation.
The structural pass is not a story-quality endorsement. Test records are small external JSON files.

Follow-up 2026-09-12: Draw Things requests now accept seed `-1`, resolving it in the shared
adapter before estimation and retaining the actual seed through generation/provenance; saved
Studio drafts and headless jobs keep the sentinel. Invalid seeds produce a specific message.
Prompt assistance sends the latest instructions on every run. Live reproduction found partial
instruction following rather than a stale request; revised prompt rules prioritize requested
edits over source preservation, and unchanged/repeated results are now explicitly identified.
The saved Klein canvas/LoRA setup passed two real local preflights with distinct resolved seeds
and the same 1,795 CU estimate. Two consecutive 4B vision requests through StudioCore's request
builder produced distinct blue-moonlight and golden-sunlight revisions in 10.04 seconds total.
Compound editing remains imperfect. The rebuilt app awaits live UI requalification because
computer-use access timed out during the restart attempt; the running process was idle.

Follow-up 2026-09-12: experimental local Qwen3.5 prompt assistance is wired into Studio's clip
prompt editor and image workspace through the existing optional Draw Things helper. It reads
installed 4B i8x/9B i5x stores in place, previews editable text, and protects changed destinations
before applying. It uses no cloud credentials and releases the request-owned
runtime on completion or cancellation. The 4B path now includes selected images via DT's
vision encoder and multimodal decoder; the 9B path remains text-only pending separate validation.
The assistant shows image thumbnails, role labels and inclusion controls. An existing model was
located in an external DT store, so no new download is required for the live qualification.
Real 4B inference now passes single-image description, two-image endpoint comparison, eight-image
numbered-reference identification, text-only generation and cancellation checks. The eight-image
case selected the correct references (1, 4, 7), took 5.60 seconds and peaked at 4.12 GB physical
footprint on the M3 Ultra. These are smoke tests; the endpoint prose contained some incorrect
pose/setting inferences, so explicit review remains necessary and broad quality is not qualified.

Follow-up 2026-09-12: Studio has explicit timeline First/Last Frame slots, task-before-model
Draw Things selection, and an image workspace with one canvas and separate ordered mood-board
thumbnails. Canvas generation strength, per-reference controls, sampling settings and compatible
LoRAs/groups carry through shared remote requests and headless exports. Drafts persist by asset
store without copying media. Draw Things config import previews supported fields and omissions,
links to official presets, and allows an explicit installed-model replacement. Keychain reads now
wait off the UI thread rather than freezing Studio during OS authorization.

Local image acceptance covered Klein 9B KV canvas plus two references, reference-only input with
two compatible LoRAs, and Krea 2 Turbo I2I at 35% and 75% strength. Studio and the exported CLI
Klein canvas/reference job produced byte-identical PNGs. Cloud image qualification is still open:
the current live refresh waited on a macOS Keychain permission dialog. Existing Cloud video
acceptance is a separate result. Control images, masks and full advanced-config parity remain
unimplemented; unsupported imported fields are never silently presented as applied.
The live config-import, group-save and restart-recovery check also completed generation from
the recovered draft. Validation passed 77 Studio tests, 31 transport-helper tests and 687
selected Python tests, plus the release app build and portable workflow/catalog checks.

Follow-up 2026-09-11: matched LTX 2.5 Q8-paged T2V at 768×448, 121 frames and the
8+3 schedule measured 64.20 seconds on the repeated baseline versus 64.18 seconds with an
experimental one-block GPU-weight lookahead. Both complete video/audio MP4s were byte-identical;
MLX peak remained 8.06 GiB. The first baseline's 72.65 seconds included additional encoder and
compilation warming, so its apparent improvement is not credited to lookahead. First-frame
conditioning measured 70.37 versus 71.35 seconds, and two-subject MSR measured 149.36 versus
148.32 seconds, again with byte-identical paired movies. The rank-450 adapter stress test at
strength 0.3 measured 110.09 versus 107.72 seconds with the same movie hash; that single 2.2%
difference is not a repeat-qualified speed claim. This does not justify changing LTX
acceleration defaults or porting the candidate to LTX 2.3. Tests used an M3 Ultra with 256 GiB,
fresh renderer processes, and unpurged OS caches; they do not qualify a physical 36 GB machine.
Matched LTX 2.3 comparison is now complete: distilled 1.1 Q8, Q8 QAT Gemma, 768×448,
121 frames, 25 fps, eight evaluations, CFG 1/STG 0 and linear trailing Shift 5. Native DT
measured 103.0 s from a fresh process and 87.0 s warm, with its canvas cleared before each run.
WeeTodd's staged/streamed research route measured 90.2/90.3 s; a resident variant measured
89.3/87.7 s but raised process physical-footprint high-water from 21.3 to 128.8 GiB. It is not
promoted as the default. DT peaked at 31.6 GiB on that physical-footprint counter. These are
single pairs with OS caches intact; DT and MLX quantization/RNG differ, so equal seeds do not
establish cross-engine pixel or quality parity.

The validated route is now available as an explicit LTX 2.3 single-pass distilled 1.1 T2V
preset in Studio, headless setup and ComfyUI Generation Config. It selects the actual versioned
checkpoint, requires no Dev alias or upscaler, keeps staged/streamed memory defaults, and exposes
Steps and Shift with fixed audio/video guidance. Existing two-stage and conditioning routes
remain unchanged. The normal headless client completed the matched case in 91.1 s with the
exact same complete MP4 hash as the research route, eight progress callbacks and no retained
runtime. Process peak RSS was 19.0 GiB and MLX allocator peak was 30.1 GiB (different counters
from physical footprint). Tests cover checkpoint selection, task rejection, controls, generic
LoRA target validation, real sampler evaluation counts and staged cleanup on success/failure/
cancellation. Selected Python tests (658), Swift tests (60), packaging and workflow checks pass.
Full-size saved ComfyUI execution and physical 36 GB qualification remain open.

The same validation found and fixed a headless LTX 2.5 LoRA result-serialization error:
inspection paths are now JSON strings, so valid adapter preflight/generation can save `result.json`.
No weights or strengths change. First-frame and ordinary-LoRA recipe examples now document the
existing shared format. Studio managed runtimes need their source refreshed to receive the fix.

Follow-up 2026-09-10: Studio now displays native stage/evaluation progress, elapsed/last-output
time, and measured statistics for new render versions. LTX 2.5 guided setup includes dedicated
IC-LoRA control, Ingredients and MSR routes with compatible attachment controls. H3 head/FFN chunk
settings propagate into deferred blocks. An experimental 0–16 GB retained raw-page budget is shared
by Studio, headless recipes and the composable ComfyUI sampler; default 0 preserves no retention.
Cache budget, quantized/LoRA parity and success/failure/cancellation cleanup have focused tests.
Full-size cache timing and post-fix chunk performance on a physical 36 GB Mac remain unqualified.

Studio generation selection now separates engine, task and preset. Supported sampling controls and
LoRA strengths are visible; unsupported CFG/Shift or fixed schedules are explained rather than
silently ignored. Preparation and export share a content-based recipe resolver, and Generate runs
preflight automatically. Legacy clips preserve their Custom recipe behavior. H3 acceleration
preferences have per-clip overrides, and headless resident sampling now forwards the selected
policy while retaining staged unloading before decode. A matched 512×512, 124-frame, 19-evaluation H3 test on a 256 GiB M3 Ultra completed in
574.7 s with paged weights and normal working buffers versus 1065.8 s for the saved lower-memory
baseline; movies were byte-identical. MLX stage peak rose from 6.64 to 6.98 GiB. Full residency
reduced total time to 535.1 s but raised the stage peak to 32.32 GiB. Studio exposes both choices;
automatic defaults stay conservative pending broader qualification. This does not qualify either
option on a physical 36 GB Mac. See [measurement conditions](studio/README.md#matched-h3-execution-measurements).

Community report, 36 GB M3 Max (user-measured, source artifacts not independently inspected):
LTX 2.5 T2V at 768×448, 121 frames, 8+3 distilled, paged Q8 transformer/Gemma completed in
164.8 s (reported sampling 148.9 s), with reported complete process peak 9.20 GB. H3 first-frame
generation at 768×448 using the Q8 vision encoder completed in 1750 s (sampling 1628 s), with
reported process peak 7.72 GB, staged peak 6.24 GB and 8 ms AV drift. This establishes a reported
baseline for those recipes, not universal physical-36-GB qualification. The older BF16 comparison
used 672×384, so its 552 s timing is not a matched-resolution paging benchmark.

Follow-up 2026-09-10: an experimental native H3 DT-file adapter now reads original row-int8,
palette8, ezm7 and F16 storage without writing converted weights. Guided setup creates metadata
references for H3 T2V; the shared headless/composable-node path reuses the existing sampler and
staged lifecycle. Qwen language layers load sequentially with bounded embedding-row reads. Video
and audio decoders load from the original combined DT VAE. Image/reference/audio-input modes,
other DT model families, accelerators other than verified MPP projections and 36 GB hardware are
not qualified. The complete
DT-weight headless render completed at 512×512/124 frames/19 Euler evaluations in 924.5 seconds
with an 18.07 GiB process-footprint peak and 8.3 ms A/V duration drift. All weighted runtimes
unloaded. Sampled frames were coherent; broad quality and a saved ComfyUI DT-file render remain
open. Block preparation took 320.7 seconds, including 184.7 seconds decoding DT codecs. No DT app
performance parity is claimed.

The subsequent Metal weight-preparation pass reduced that same DT-weight render to 724.5 seconds
(21.6% less time) with an identical MP4 digest. Process footprint fell to 16.35 GiB; transformer
MLX peak rose from 4.94 to 5.31 GiB, with the overall 12.53 GiB MLX peak unchanged. Original weights
remain read-only, one block stays active, and all runtimes unloaded. All 534 mapped native tensors
and the exhaustive finite-half-scale/int8 rounding check matched the CPU decoder. Block preparation
fell from 320.7 to 134.4 seconds; direct packed-int8 projections and physical 36 GB qualification
remain open. Existing DT-file recipes use this preparation path automatically.

Verified Automatic MPP projections subsequently reduced the same render to 651.4 seconds
(10:51), with byte-identical video/audio and unchanged 16.35 GiB process footprint. All four
projection signatures passed the runtime gate. New normal-memory DT recipes select Automatic;
existing clips retain their settings and can opt in through the Projection control.

The next memory pass retains original F16 video decoder weights with FP32 activations, omits
the unused encoder, and evaluates each decoder block before building the next graph. DT transformer
reads use bounded read-only mappings with ordinary-read fallback; no mapped weight cache is kept.
These paths share the same Studio, headless and composable-node renderer. The matched complete
512×512/124-frame/19-evaluation M3 Ultra (256 GiB) render peaks at **9.48 GiB process footprint**
(42.0% below 16.35 GiB) and **6.58 GiB MLX allocation** (previously 12.53 GiB), with a byte-identical
video/audio MP4 and all weighted runtimes unloaded. Total time is effectively unchanged at
649.7 versus 651.4 seconds. Both runs used fresh renderer processes and fresh prompt caches;
OS file caches were not purged. Block preparation fell from 131.9 to 109.4 seconds, but compute
time increased in this desktop run. Do not claim an overall speed improvement from this pass.

The following DT preparation pass batches one cached-modulation block's GPU decoding and native
layout/dtype conversion, retaining eager fixed-weight and initial AdaLN loading. The same complete
recipe finished in **612.7 seconds (10:13)** versus 649.7 seconds, with a byte-identical video/audio
MP4, 950 batches, all weighted stages unloaded and no retained weight cache. Preparation fell from
109.4 to 91.7 seconds. Process footprint stayed effectively flat at **9.51 versus 9.48 GiB**;
transformer/video MLX peaks remained 5.31/6.58 GiB. Total elapsed time was 5.7% lower in this single
desktop comparison; unchanged block computation also ran faster (449.5 versus 463.6 seconds), so
the full elapsed gain is not attributable to batching alone. This does not extend hardware or
saved ComfyUI DT-file workflow qualification.

The subsequent native-layout pass fuses compatible DT int8 Q/K/V and gate/up decoding, ordering,
and BF16 conversion while preserving intermediate FP16 rounding. Other codecs, rounding modes,
fixed weights and initial modulation loading retain the existing path. All 50 real blocks matched
bitwise. Alternating preparation probes fell from 4.10/4.12 to 3.41/3.39 seconds, with temporary
MLX preparation peaks reduced from 1.72 to 1.08 GiB. The same complete M3 Ultra render finished
in **605.3 seconds (10:05)** versus 612.7 seconds, with a byte-identical video/audio MP4, 1,900
fused groups, all stages unloaded, no retained weight cache and no persistent converted weights.
Preparation fell **91.7 to 78.4 seconds**; unchanged compute took 454.0 versus 449.5 seconds.
The observed total improvement is 1.2%, with peak process footprint unchanged at **9.50 GiB**
and transformer/video MLX peaks unchanged at 5.31/6.58 GiB. Qualification limits above still apply.

The next DT-weight pass overlaps preparation of one next block with current-block computation.
It reuses the existing executor and exact native weight values, with a worker-owned Metal stream
and read-only SQLite handles. Normal-memory, resolved-MPP, single-block, cached-modulation runs
with no retained-page budget enable it; low-memory, standard MLX, selected-block windows and
retained-page caches keep sequential preparation. Failure, cancellation and close drain the worker;
source-change errors release prepared arrays even while the exception traceback remains alive.

The integrated matched M3 Ultra render completed in **546.8 seconds (9:07)** versus 605.3 seconds
(10:05), with a byte-identical video/audio MP4, 931 consumed lookahead blocks and all weighted
stages unloaded. Sampling/setup fell **550.5 to 490.8 seconds**. Process footprint was **9.48 GiB**
and overall MLX peak stayed **6.58 GiB**; transformer MLX peak rose **5.31 to 5.91 GiB**. The observed
elapsed improvement is **9.7%**; a same-workload prototype took 570.7 seconds, so desktop variance
remains material. That prototype had a single 13.56 GiB footprint sample at shutdown; the spike
did not recur in the integrated run. Neither new attention tiles nor FP16 attention inputs improved
the measured baseline and neither was promoted. DT sampler parity, a saved ComfyUI DT-file graph
and physical-36-GB qualification remain open. Six I2V/FFLF setup notes now correctly identify
their selected vision encoder and explain the optional Q8 vision-paged selector change.

## 2026-10-02 — Native export route parity

Actual Studio-exported Swift CLI jobs for LTX 2.5 T2V, I2V, FFLF and A2V completed
with `render.mp4`, `video.mp4` and `audio.wav` byte-identical to their existing
Studio takes. The A2V case retained the previously reviewed Qwen voice, opening
image and 1280×768 quality preset. Each accepted project reopened through
`StudioStore.load` with Python unavailable, and each resume reused its take with
zero new generations. Saved, uncached I2V and A2V ComfyUI graphs also matched all three
media files. These are route checks, not matched speed comparisons or new visual
quality approvals. Dedicated Ripple CLI execution, acceptance, reopen and resume
also passed with its original 3-second 768×448 silent-source recipe. Its saved,
uncached ComfyUI graph produced the same MP4, with dedicated native preflight
and verified publication inside ComfyUI’s output folder.


## Shared renderer and ComfyUI

The shared Python/MLX backend runs through ComfyUI or `scripts/render_headless.py`.
The headless process blocks ComfyUI and node-catalog imports. It accepts versioned JSON
recipes and records resolved assets, effective conditioning, results, and runtime unloading.
The catalog contains 131 nodes and 48 UI workflows. Static validation establishes portable
contracts; it does not establish that every workflow has local models and selected input media.

| Engine | Implemented | Qualification limits |
| --- | --- | --- |
| H3 | T2V, endpoint/timed frames, multimodal Ref2VA, audio-driven Ref2VA, external extension, generic LoRAs, FastH3 and VDN variants | Native Ref2VA A2V and extension have real renders. Extension visual quality needs further qualification. Accelerator/task combinations are gated. A2V generates a new soundtrack. |
| H3 Fun ControlNet | Loader, preprocessing boundary, native Swift control execution, nodes and headless transport | One direct 384×256/73-frame Canny native render completed with audio, previews and stage release. Four evaluations without Turbo qualify execution only; corrected packaged Studio/CLI/ComfyUI lifecycle checks are recorded at the top. The retained nineteen-evaluation Canny clip was human-approved October 5; the older probe and broader control branches remain unqualified. Checkpoint terms remain separate. |
| LTX 2.3 | T2V, keyframes, A2V, Ingredients, Union/Motion controls, generic LoRAs, Dev/distilled video extension | Conditioned renders and longer distilled extension have evidence. Generic LoRAs support resident and streamed paths; specialized control combinations remain separately gated. |
| LTX 2.5 | T2V, keyframes, A2V, Ingredients/MSR, IC controls, external extension, refinement/upscaling, LoRAs | Full-length MSR, short extension and direct-worker temporal DFR have route evidence. Temporal DFR is not a production default. Every adapter/precision/task combination is not qualified. |

Ten saved H3/FastH3/VDN/LTX candidate pairs were rehashed on 2026-09-07: all headless MP4s
match their ComfyUI controls byte for byte. These short fixtures establish local adapter parity,
not publisher parity, all-task coverage, perceptual quality, or universal performance.
Newer conditioning integrations have their own evidence and do not inherit this certificate.

The local model library supports inventory, a persistent registry, shared asset references,
recipe import, supported LoRA normalization, and preflight. It does not implement universal
model detection, arbitrary downloads/conversions, DoRA/LyCORIS, or arbitrary missing-file discovery.
Explicit guided setup now discovers supported component layouts and handles pinned catalog downloads
and selected conversions outside graph execution.

## Standalone graphical interface

Draw Things integration is experimental. Studio includes saved gRPC/cloud connections, Keychain
credentials, image generation into the existing asset stores, a Draw Things clip type, CU preflight,
first-frame image inputs, and compatible server-resident LoRAs/groups. One shared adapter serves
Studio, v3 headless jobs, and ComfyUI. The transport preserves separate video/audio tensors and
refuses silent completion for audiovisual models. Headless jobs run sequentially, verify completed
artifact hashes, and require a deliberate new attempt after an uncertain remote submission or loss
of an already-generated artifact.

Synthetic gRPC image and audiovisual generation passed through Studio's native interface. Real
FFmpeg tests establish transport, timing, failure handling, and media publication. A CLI job with
Studio closed also completed image-to-first-frame video generation and movie assembly with an
existing clip, dissolve, title, and supplementary audio. These fixture-based checks do not establish
model quality or live account compatibility. Offline resume reused both remote artifacts and the
same final movie hash after the fixture server stopped. Direct Cloud uses
a read-only free-request/PAYG check and fresh CU policy; unknown allowance stays blocked. The DT+
App Bridge has no verified free-only billing contract and cannot generate in this implementation.
A real LTX 2.3 cloud response exposed a finalization timing assumption: all 121 video frames and
230,880 stereo samples arrived, but the complete causal audio was shorter than the 24 FPS video.
The helper and Python bridge now recognize and independently validate the exact LTX causal count.
Offline recovery produced a verified 768×448 MP4 with all 121 frames and the original 48 kHz audio;
no cloud resubmission was used. A matching gRPC fixture covers the receipt path. This was an earlier
recovery qualification; subsequent fresh-cloud results and remaining live-account limits are listed
in the [current qualification table](studio/README.md#headless-jobs-and-qualification).
Ordered H3 image references and supported image-model mood-board inputs are now available.
Movie/audio references, LTX IC-LoRA conditioning and local LoRA conversion/upload remain unsupported
through this remote integration; see the current Studio guide for supported model/task combinations.
The optional helper distribution includes dependency source and rebuild/replacement instructions.
See [Draw Things setup and qualification](studio/README.md#draw-things--experimental).

WeeTodd Studio now lives in `studio/` as a native Swift macOS application around the shared
renderer. It includes the requested editor layout, full-window prompt editor, native Light/Dark
appearance, clip-state colors and prioritized Actions, three collapsible asset stores, movie/still/
sequence import, multiple audio tracks, titles/transitions, versions, split/extension/bridge tools,
project save/recovery and Collect Media. Movie settings resolve at clip level during finishing.

Movie and clip headless-job export embeds generation and finishing plans. `WeeToddCLI` or
`render_headless.py --job` executes them sequentially with preflight, cancellation, integrity checks
and resumable render/finishing stages. Studio can install a private native Python/MLX runtime using
pinned, hash-verified dependencies. It preserves other environments and shared model files.

Studio also has a model-filtered linked LoRA library and reusable named groups. LTX 2.5 groups
accept both LTX 2.3 and LTX 2.5 members; H3 and LTX 2.3 stay separate. Applying a group snapshots its
members and strengths into the clip; editing a template cannot mutate existing projects or exported
jobs. The shared renderer retains authoritative adapter and task checks. GUI validation uses synthetic
header fixtures and establishes editing/transport behavior, not visual quality.

Guided setup now provides built-in H3/LTX presets, header-based existing-model reuse, validated
recipe creation, memory-policy advisories and explicit pinned downloads/preparation. Interrupted
downloads resume; SHA-256 and staged output publication protect existing models. Final media
preflight remains required for image/reference clips. Published Vayden releases provide the H3 Q8
vision encoder and complete LTX 2.5 distilled Q8 component set. The catalog pins each release and
every file checksum; source conversion remains optional and applicable model terms are retained.
H3 setup also offers the matching text/image or genuine reference transformer, Q8 video VAE and
official task support files (audio VAE, tokenizer, processor and task manifest). Task-specific downloads
are filtered, and explicit downloaded transformer provenance is checked during discovery and recipe
creation. Each model row has **Import…** for a linked local file/folder and **Download…** for a
compatible package, with size/contents/terms reviewed before transfer.

The app is an initial development build. FFmpeg/FFprobe and optional RIFE still need configuration;
retail signing/notarization and clean-Mac qualification remain release work. MetalFX interpolation is
experimental and requires explicit depth/motion/camera guides. See [Studio usage and limits](studio/README.md) for the exact implementation boundary.

## Experimental clip motion enhancement

Motion Fidelity (De-Roping) is implemented for H3 clips through Studio, v2 movie/clip headless jobs
and two ComfyUI nodes. It is off by default. Adaptive latent analysis or uniform holds expands video
and pitch-preserved conditioning audio; same-resolution partial H3 denoising then recovers source
frame timing and remuxes the original soundtrack. Sources are retained and enhancement settings do
not invalidate base generation. Completed enhancement stages can resume after hash verification.

A dense H3 896×512 boxing reference used 19 source evaluations without FastVideo/VDN. Uniform 2×
refinement recovered exactly 124 frames at 24 fps with audio/video duration drift below 1 ms.
Matching frames retain the subject/action, but changes are subtle and fast-glove blur remains.
This is not general motion-fidelity qualification. Plain H3 T2VA repair
recipes only; LTX, imported-movie UI support, long-clip windows and regional edits remain gated.
See [controls, budgets and limits](studio/README.md#motion-fidelity-de-roping--experimental-h3).

## H3 reference paging

Qwen paging v2 retains vision features and releases vision before sequential language layers.
The shared renderer accepts these pages for Ref2VA and FL2VA, with an experimental genuine Ref2VA
Q8-paged Comfy workflow and Studio/headless recipe preparation command. Existing text-only v1
pages remain T2VA-only. Tiny resident/paged tests cover actual image/video execution in FP32 and
BF16, repeated requests, cancellation/failure cleanup and packed Q8 storage preservation.
Transformer preparation from the genuine 13-shard Ref2VA source measured a 5.86GB complete-process
peak. A one-image 640×384 saved Comfy graph completed 19 dense evaluations and published
124 synchronized frames, with a 21.70GB full-process peak on an M3 Ultra/256 GiB host.
The headless output is byte-identical, with a 21.26GB complete-process peak and all runtimes
released. A Studio clip job exported and passed CLI preflight. The final Python suite excluding
optional algorithm search passed 1,407 tests with one skip; all 14 Swift tests passed and the
release application was rebuilt. Physical 36GB Mac and broad reference-quality qualification
remain open. Full BF16-versus-Q8 model parity was not run.

## Source checkpoints

- `e7ddb75`: guided Studio/CLI model setup and both published preconverted Q8 downloads; includes
  `f3168af` for native setup, model discovery, verified preparation and recipe creation.
- `e31a27c`: shared headless renderer and conditioned ComfyUI workflows.
- `4c56ea2`: native Studio editor, managed runtime installation and resumable movie/clip jobs.
- Publication cleanup: shipped Python preflight no longer depends on ignored agent files. App
  packaging verifies a fresh bundle before replacing the previous build. Project/job exports and
  macOS metadata are excluded from Git; user data and existing runtimes are preserved.

## Checkpoint validation and remaining work

H3 download completion (2026-09-09):

- The genuine Ref2VA Q8-extended transformer is published under Vayden at
  `9f339718e571f181b9a4c3043916ec0f2dc24f00`. All 13 native source hashes, 51 page hashes/headers,
  and 114 remote release files were verified before publication.
- The expanded catalog includes text/image and reference transformers, the Q8 video VAE, and
  task support packages. Source terms remain included. Native task/component filtering has focused
  coverage; downloaded provenance rejects conflicting transformer selection.
- 464 selected Python tests and 32 Swift tests passed. The existing text/image transformer, video
  VAE and both support packages passed installation checks; H3 text/image/reference recipes passed
  component preflight. The published Ref2VA package then passed installation, discovery and recipe
  preflight, including exclusion from the incompatible image preset. The release app was rebuilt
  with all catalog entries. These checks do not establish a new generation or physical 36 GB qualification.
- After the Mac was unlocked, native UI checks passed in Light and Dark modes: per-component
  Download expanded/scrolled to the correct package, reference setup excluded the text/image
  transformer, file/folder Import linked the selected paths, and LTX 2.5 clearly displayed its full
  component bundle. LTX 2.3 kept Import available with unsupported downloads disabled. The original
  System appearance was restored. No new download or generation was started during these UI checks.

Earlier model-setup qualification (2026-09-09, `e7ddb75`):

- 431 focused/required Python tests and 30 Swift tests passed; release app rebuilt with both catalogs.
- All 115 Qwen and 207 LTX release files passed remote size/checksum verification. Both packages
  installed through the shared setup service using verified existing weights and downloaded support files.
- The installed Qwen package was recognized as vision-capable. The installed LTX package exposed
  all five components and produced a validated recipe. Native setup was checked in Light/Dark modes,
  including the zero-recipes starting state, real model discovery and recipe creation.
- README/node/workflow checks passed. These setup checks did not include a new generation run,
  full publisher parity, or qualification on a physical 36 GB Mac.

Earlier checkpoint evidence (retain each figure's original scope):

- 1,304 tests passed and one skipped in the suite excluding optional algorithm-search tests.
- The focused node/runtime/headless/library/workflow review passed 468 tests.
- README catalog and portable H3 API preflight passed.
- Full publisher-checkpoint parity and fresh expensive model renders were not run in this review.
- The backend checkpoint is `e31a27c`; its validation figures above retain their original scope.
- Studio adds 10 Swift document tests and 13 Python bridge/job tests, including real media exports.
  At that checkpoint, the full Python suite passed 1,318 tests with one skipped.
- A new LTX 2.5 job completed generation, finishing, title assembly, and verified resume.
- A fresh app-managed native runtime produced byte-identical generated and assembled MP4s for that
  one-second fixture. Both used the existing shared model files.
- MetalFX spatial + RIFE finishing and explicit-guide MetalFX interpolation completed with audio
  and verified output timing/dimensions. No general interpolation-quality claim follows from these tests.
- Publication cleanup adds six packaging/preflight regressions. The full Python suite passed
  1,324 tests with one skipped (optional algorithm search excluded); all 10 Swift tests passed.
- Motion Fidelity adds shared H3 timing/refinement, Studio and headless integration, and two
  experimental ComfyUI nodes. The full suite passed 1,345 Python tests with one skipped; all 12
  Swift tests passed. Real H3 generation/refinement, packaged CLI movie assembly/resume, and the
  Studio Enhance/source-comparison action completed. Broad motion/identity quality remains open.
- Remaining release work: retail packaging, wider model-setup coverage, and qualification on clean,
  lower-memory Macs.
- Qualify additional adapter/task/precision combinations before promoting them in the interface.

Local research and detailed historical reports remain outside version control by project policy.
Historical reports retain their measured scope; this file is the portable current-status entry.

## October 27 standalone FlashVSR+ Turbo integration

The standalone upscaler adds backend-neutral Swift requests, exact movie-clock validation, pinned official Turbo components, Tiny/Full selection, optional vpipe execution, source-audio preservation, reusable receipts, presets and Studio comparison controls. The optional engine has its own supervisor and shares the native inference lease; native Swift/MLX execution remains unavailable. A thin ComfyUI adapter delegates to the same CLI.

Synthetic functional qualification covers both decoders at 1, 16, 17, 24, 25, 49, 120, 121 and 124 visible frames, 24 and 30000/1001 FPS, exact 720p delivery, compression 1/2/4, stream/clips continuity, selected frame intervals and delayed source audio. Model-free regressions cover cancellation, parent death, inference-lease release, component shadow files, symlink changes and stale project/source state. These runs do not qualify broad visual quality, long-video resources, 4K performance or every hardware configuration. More detailed qualification remains local, and the [settings reference](studio/FLASHVSR_SETTINGS.md) states the active constraints.


## October 27 FlashVSR+ H3/LTX processing recipes

Portable clip processing recipes default to Turbo/Tiny with Full available and mandatory source audio. Studio accepts originals before restoration, preserves editorial ranges and prior versions, and provides upscale-only retry. Native H3/LTX 2.5 job v2 separates generation identity from processing and delivery settings, preserves the v1 reader, and reuses verified lossless restoration/PCM during final finishing. Interactive LTX 2.3 and Draw Things videos share the processor; pending steps are explicitly rejected by the legacy headless exporter. Optional vpipe remains behind the Swift backend contract; native FlashVSR MLX execution is not implemented.


Recipe qualification restores 17-frame existing H3 (24 FPS, stereo 32 kHz) and LTX (25 FPS, stereo 48 kHz) takes through both decoders, then reopens and resumes the verified cache. Model-free tests cover generation count one across failure/cancellation/decoder changes, corrupt-output repair, downstream admission before generation, changed source/components, codec-only reuse, document/source/recipe staleness and shared scene ranges. Saved ComfyUI generation-plus-processing execution was not run for this Studio milestone; portable node contracts remain separately validated.


Final review hardened mixed jobs to preserve no-processing clip selections, decoder/codec return to prior verified delivery, admission-time document/source checks, and runtime-only v2 envelope roundtrip. Repeated FlashVSR stages reject explicitly until lossless interstage AV transport exists. Collected result reopening retains the valid local asset when historical comparison paths are unavailable. Direct interactive Ripple apply and the ordinary editor exporter remain separate flows; native headless lossless finishing does not imply universal exporter parity.

## October 28 native Pixel Spatial and CQ recipe integration

H3 and LTX clip processing now has a native Swift/MLX Pixel Spatial x2 plus CQ V2 option.
Newly enabled processing defaults to Pixel strength 1.0, CQ strength 0.5 and refinement 0.75.
Both adapter strengths are editable independently. Existing FlashVSR recipes remain compatible.
The pass preserves the original frame rate/count and copies source audio packets unchanged.
Original-take lineage, upscale-only retry and independent native generation checkpoints apply to both engines.
The shared native movie worker owns inference; Studio adds no sampler or Python model runtime.
See the [native settings reference](studio/NATIVE_PIXEL_CQ_SETTINGS.md) for limits and qualification scope.

Packaged qualification processed a real one-second H3 excerpt into 24 frames at 1344 × 768 and 24 fps, with identical source audio packets.
CLI resume and app retry reused the completed upscale without source generation. Both H3 and LTX inspectors save independent strengths.
Core, Studio and workflow profiles passed with 3,558 Python tests passed; final Swift suites ran 210 inference, 1,067 MLX and 1,188 Studio tests, all with zero failures.
The final signed release app passes its UI history check. A new weighted LTX-source render remains outside this bounded qualification.

## October 28 native-to-Flash processing chain

New H3 and LTX processing recipes default to native Pixel Spatial 1.0 + CQ V2 0.5 (refinement 0.75), followed by FlashVSR+ Turbo/Tiny at 1920 × 1088. Full remains available. Existing single-stage recipes retain their settings. Both stages are admitted before generation; each has independent verified cache identity. Appending Flash preserves the exact saved native prefix. Changing Flash settings or retrying failure reuses a matching native intermediate without regenerating the source.

Final chain delivery copies original audio packets and verifies both encoded and decoded audio hashes. Native and Flash receipts remain immutable; the final delivery has its own receipt and original-source lineage. Current interstage video uses the native worker's encoded movie. Lossless native-to-Flash video transport and native FlashVSR inference remain future work.

Core, Studio and workflow profiles passed with 3,558 Python tests passed, seven skipped; 210 inference, 1,071 MLX and 1,197 Studio tests executed with zero failures. After fixing an exact-range rounding defect in non-chunked movie admission, the final complete MLX suite ran 1,073 tests, 182 skipped, zero failures. New regressions preserve 1/24/120-frame intervals without unwanted partitioning and retain padded audio/video bounds. Chain tests cover H3/LTX failure, cancellation, decoder changes, delivery repair, 25 FPS and 30000/1001 FPS.

A packaged real-source check reused the prior native one-second H3 intermediate, completed Turbo/Tiny at 1920 × 1088/24 FPS, and generated zero sources. The full CLI check took 65.01 seconds; repeat resume reused both stages in 10.35 seconds. Final audio packet and decoded PCM hashes match the original; all 24 frames pass native decoding. This is cached-native chain qualification, not a new LTX-source render or a measured complete fresh-chain latency. Release packaging and signing passed; the subsequent visual check passed for both H3 and LTX, including Tiny/Full, independent strengths, and save/reopen.

The native worker additionally supports explicit same-size `enhance` requests: direct source latent initialization, a frozen full-source guide at spatial factor 1, no learned upscaler and no Pixel Spatial adapter. The CQ-only qualification requests denoise 0.5, CQ V2 amount 1.0 and no extra endpoint anchor, preserving 1920 × 1088/24 FPS. Full five-second guide geometry exceeds the existing 32 GiB activation ceiling; explicit two-window processing admits two 60-frame intervals. The native five-second CQ-only pass completed in 21m52s, retaining 120 frames at 1920 × 1088/24 FPS and identical original audio packets/PCM. All frames decode completely. Sampled facial and join review is coherent; human playback approval remains separate. Source encoding took 5m36s and six refinement evaluations took 15m38s. The one-second quality test took 3m26s. The extra CQ pass remains separate from the default recipe.


## October 28 same-size Pixel Spatial plus CQ experiment

An explicit native `enhance_pixel_spatial` worker mode applies typed Pixel Spatial and CQ at source size without learned upscaler execution or input resizing. Pixel remains a factor-two checkpoint; the mode deliberately uses a factor-one clean guide and records experimental conditioning. Ordinary IC-adapter checks and checkpoint metadata remain unchanged. This mode does not change Studio's default recipe.

The existing FlashVSR five-second source completed at 1920 × 1088, 120 frames and 24 FPS with both adapters at 1.0 and denoise 0.5. A matched one-second test took 3m31s; full worker time was 21m57s, compared with the earlier CQ-only 21m52s. Full timing includes two 60-frame windows and six evaluations. Original audio packets and decoded PCM match; complete native decoding passes. Sampled face and join review is coherent; human playback approval remains separate. The complete native suite ran 1,079 tests with 182 skips and zero failures, and independent reviews found no actionable issue.
