# Prepare the calibrated H3 Image transformer

The H3 Image Agent uses a 40,234,649,896-byte safetensors checkpoint. Its SHA-256 is `be6a3a3938acd682b50ba8359fcd9b4fd15ab1d552ba0cf5b7ddbbd58361800f`. If this file already exists at the destination shown below, choose its model-library root in Image Studio settings.

## Source files

Choose these exact upstream files under the applicable model licenses. Set `H3_MODEL_LIBRARY` to your existing model-library root. The following paths use the Studio family layout.

| File | Pinned upstream release | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `minimax_h3_image_pruned-UD-Q4_K_XL.gguf` | [Unsloth MiniMax-H3-Image-GGUF](https://huggingface.co/unsloth/MiniMax-H3-Image-GGUF/blob/0d25c7349e007529691bbc0f4426b579fce7de01/minimax_h3_image_pruned-UD-Q4_K_XL.gguf) | 13,607,428,832 | `90616d8cef7d4c234485c17ba63db85db1cbe38f50400e66e704060c2494ffdd` |
| `minimax_h3_image_pruned_bf16.safetensors` | [Comfy-Org MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/a70325ac34ca5c0c83df578bb5e02237460c1d8d/diffusion_models/minimax_h3_image_pruned_bf16.safetensors) | 40,234,657,162 | `a767f5325db019588b3491a93d80288d336c826a7aeb87bec67675e554367222` |

## Conversion

Use macOS on Apple Silicon with the Swift toolchain and the ggml C library. The qualified ggml version is 0.18.1. Homebrew installs the library with `brew install ggml`. For a separate installation, set `GGML_PREFIX` to its prefix containing `include/ggml.h`, `include/gguf.h`, and `lib/libggml-base.dylib`. ggml is needed only for this offline conversion.

Run from the repository root, with at least 41 GB of free space on the destination volume. Reuse existing source files in place by setting `gguf` and `teacher` to their installed paths.

```sh
family="${H3_MODEL_LIBRARY:?Set H3_MODEL_LIBRARY to your model library}/WeeTodd/H3/MiniMax-H3-Image"
gguf="$family/GGUF/Unsloth/minimax_h3_image_pruned-UD-Q4_K_XL.gguf"
teacher="$family/diffusion_models/minimax_h3_image_pruned_bf16.safetensors"
destination="$family/GGUF/Unsloth/MLX-BF16-decoded/calibration-v1/minimax_h3_image_pruned-UD-Q4_K_XL-decoded-4k-cal-v1.safetensors"
scripts/h3_image_models/prepare.sh "$gguf" "$teacher" "$destination"
```

The converter checks both source digests. It reads the 528 tensor descriptors, copies the 320 floating-point tensors, and decodes the 208 quantized tensors in bounded row groups. It converts the Q4_K, Q5_K and Q6_K values to BF16 using the ggml conversion functions. It restores 112 input channels of block 24's attention output projection and 224 input channels of its second feed-forward projection from the BF16 teacher. The fitted channel indices are stored in [calibration-v1.json](calibration-v1.json).

The converter writes one temporary checkpoint beside the destination, checks its full digest, and renames it into place. If the destination already exists, the converter checks it and reports whether it matches. To verify the conversion without storing another checkpoint, use `--verify-only` as the final argument. The setup tests run with `scripts/h3_image_models/test.sh`.
