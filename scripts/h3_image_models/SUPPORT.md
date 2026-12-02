# Install H3 Image Studio support files

Use the same model library folder you select in Image Studio. From the repository root, run

```sh
python3 scripts/h3_image_models/fetch_support.py --model-root "/path/to/model-library"
```

The script verifies the Qwen3.5-4B 4-bit donor with its chat template and visual preprocessor configuration, the Plato vision key and token-zero sink, the H3 target tokenizer, and the Ostris FP16 image VAE. A fresh install downloads about 4.64 GB. It searches the selected library for matching files first. Add `--reuse-from "/path/to/existing-library"` to include another model installation. Every asset is checked against its pinned SHA-256. Add `--check` to verify an installed library offline.

Visual chat and text chat use the plain donor. Existing installs can rerun the same command to add the 390-byte vision processor configuration. Reference-conditioned rendering uses the vision key with the same donor. Rendering also requires the calibrated H3 Image denoiser.

Pinned upstream sources are the [MLX donor](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/tree/32f3e8ecf65426fc3306969496342d504bfa13f3), [Plato vision key](https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/tree/973b0fb2c7a758f31c8874982070e94ad2fa1226/qwen3.5), [token-zero sink](https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders/blob/f77980512a84bbd196fa23b30a2aacebc839e214/keys/h3_qwen32b_token0_sink.safetensors), [MiniMax tokenizer](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d/tokenizer), and [Ostris image VAE](https://huggingface.co/ostris/ostris_h3_image_vae/tree/98d01c458011fb20f48c27a81ec260729daf4a3f).
