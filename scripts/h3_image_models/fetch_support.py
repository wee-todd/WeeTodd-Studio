#!/usr/bin/env python3
"""Install or verify the pinned support models for WeeTodd H3 Image Studio."""

from __future__ import annotations

import argparse
import errno
import hashlib
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Asset:
    folder: str
    name: str
    url: str
    size: int
    sha256: str


DONOR = "WeeTodd/assistant-qualification/Qwen3.5-4B-MLX-4bit"
KEYS = "WeeTodd/PlatoKeys/H3"
VAE = "WeeTodd/H3/MiniMax-H3-Image/vae/Ostris"
DONOR_URL = "https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit/resolve/32f3e8ecf65426fc3306969496342d504bfa13f3/"
KEY_URL = "https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/resolve/973b0fb2c7a758f31c8874982070e94ad2fa1226/qwen3.5/"
SINK_URL = "https://raw.githubusercontent.com/alisson-anjos/ComfyUI-H3-Text-Encoders/f77980512a84bbd196fa23b30a2aacebc839e214/keys/"
TARGET_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/resolve/8ced60068623def5b74b4d10558117cb61d6482d/tokenizer/tokenizer.json"
VAE_URL = "https://huggingface.co/ostris/ostris_h3_image_vae/resolve/98d01c458011fb20f48c27a81ec260729daf4a3f/"
KEY = "minimax_h3_32b_pk_lora_vision_qwen3.5_4b.safetensors"
SINK = "h3_qwen32b_token0_sink.safetensors"
VAE_NAME = "ostris_h3_image_vae_fp16.safetensors"
CHUNK = 4 * 1024 * 1024

DONOR_FILES = (
    (
        "model.safetensors",
        3034300695,
        "5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db",
    ),
    ("config.json", 3366, "f3efc81b2ea8d96a45301037d3ccccbcccdef44a961845c87f286aaddbc6eaaa"),
    ("preprocessor_config.json", 390, "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
    (
        "model.safetensors.index.json",
        101944,
        "52e534c41f7b97708329c85f762e5882bf48bd5955a422c6ae74eba321e6048a",
    ),
    (
        "tokenizer.json",
        19989343,
        "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    ),
    (
        "tokenizer_config.json",
        1139,
        "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182",
    ),
    (
        "chat_template.jinja",
        7756,
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    ),
)
ASSETS = (
    *(Asset(DONOR, name, DONOR_URL + name, size, sha) for name, size, sha in DONOR_FILES),
    Asset(
        KEYS,
        KEY,
        KEY_URL + KEY,
        412700188,
        "87b74623938878cdeb1f8dfbc47fa1daf6b803e101eb7627f81a9a3ec771670e",
    ),
    Asset(
        KEYS,
        SINK,
        SINK_URL + SINK,
        20648,
        "164b7dff19ba643afe45664960770e197c39639c29a758d77d1e6df27736f285",
    ),
    Asset(
        KEYS,
        "h3_qwen32b_tokenizer.json",
        TARGET_URL,
        7032403,
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    ),
    Asset(
        VAE,
        VAE_NAME,
        VAE_URL + VAE_NAME,
        1168505512,
        "4df6e2d4f36682c1c3c61bb11fcf862467a1ac261033cd520ec9a873d73a029c",
    ),
)


def matches(path: Path, asset: Asset) -> bool:
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest() == asset.sha256


def candidate_index(roots, missing):
    # A local model can have a different filename or be a content-addressed cache blob.
    # Compare byte lengths first so unrelated multi-gigabyte files are never read for hashing.
    result = {asset.size: [] for asset in missing}
    for root in roots:
        for directory, _, files in os.walk(root):
            for name in files:
                source = Path(directory) / name
                try:
                    size = source.stat().st_size
                except FileNotFoundError:
                    continue
                if size in result:
                    result[size].append(source)
    return result


def reuse(source: Path, destination: Path):
    try:
        os.link(source.resolve(strict=True), destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        destination.symlink_to(os.path.relpath(source.resolve(strict=True), destination.parent))


def download(asset: Asset, destination: Path):
    print(f"Downloading {asset.name} ({asset.size:,} bytes)", flush=True)
    request = Request(asset.url, headers={"User-Agent": "WeeTodd-H3-Image-Studio"})
    # The partial is on the selected model volume. Publish only a complete, verified file.
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix="." + asset.name + "."
    ) as partial:
        digest = hashlib.sha256()
        count = 0
        with urlopen(request, timeout=120) as response:
            while chunk := response.read(CHUNK):
                count += len(chunk)
                if count > asset.size:
                    raise ValueError(f"Download exceeds the pinned size for {asset.name}")
                digest.update(chunk)
                partial.write(chunk)
        if count != asset.size or digest.hexdigest() != asset.sha256:
            raise ValueError(f"Published SHA-256 or size differs for {asset.name}")
        partial.flush()
        os.fsync(partial.fileno())
        os.link(partial.name, destination)


def install(root: Path, *, assets=ASSETS, check=False, reuse_from=()):
    missing = []
    for asset in assets:
        destination = root / asset.folder / asset.name
        if os.path.lexists(destination):
            if not matches(destination, asset):
                raise ValueError(
                    "Existing file differs from the pinned release. "
                    f"Inspect and move it before retrying: {destination}"
                )
            print(f"Verified {destination}")
        else:
            missing.append(asset)
    if not missing:
        return
    if check:
        raise ValueError(
            "Missing files:\n" + "\n".join(str(root / a.folder / a.name) for a in missing)
        )
    candidates = candidate_index((root, *reuse_from), missing)
    for asset in missing:
        destination = root / asset.folder / asset.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = next((p for p in candidates[asset.size] if matches(p, asset)), None)
        try:
            if source:
                reuse(source, destination)
                print(f"Reused {source} for {destination}")
            else:
                download(asset, destination)
        except FileExistsError:
            if not matches(destination, asset):
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root", required=True, type=Path, help="Model library selected in Image Studio"
    )
    parser.add_argument(
        "--reuse-from",
        action="append",
        default=[],
        type=Path,
        help="Additional local model library to search before downloading",
    )
    parser.add_argument("--check", action="store_true", help="Verify installed files offline")
    args = parser.parse_args()
    try:
        root = args.model_root.expanduser().resolve()
        sources = [source.expanduser().resolve(strict=True) for source in args.reuse_from]
        install(root, check=args.check, reuse_from=sources)
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
