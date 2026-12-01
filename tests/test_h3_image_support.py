import hashlib
from pathlib import Path

import pytest

from scripts.h3_image_models import fetch_support as support


def asset_for(payload: bytes, source: Path) -> support.Asset:
    return support.Asset(
        "family", "model.bin", source.as_uri(), len(payload), hashlib.sha256(payload).hexdigest()
    )


def test_installs_checks_and_reuses_verified_files(tmp_path):
    payload = b"support fixture"
    source = tmp_path / "upstream"
    source.write_bytes(payload)
    asset = asset_for(payload, source)
    first = tmp_path / "library-one"
    support.install(first, assets=[asset])
    source.unlink()
    support.install(first, assets=[asset], check=True)
    renamed = (first / "family/model.bin").rename(first / "alternate-name.bin")
    second = tmp_path / "library-two"
    support.install(second, assets=[asset], reuse_from=[first])
    assert (second / "family/model.bin").samefile(renamed)


def test_invalid_download_and_existing_files_are_preserved(tmp_path):
    source = tmp_path / "upstream"
    source.write_bytes(b"bad-data")
    asset = asset_for(b"expected", source)
    root = tmp_path / "models"
    with pytest.raises(ValueError, match="SHA-256"):
        support.install(root, assets=[asset])
    folder = root / "family"
    assert list(folder.iterdir()) == []
    target = folder / "model.bin"
    target.write_bytes(b"mine")
    with pytest.raises(ValueError, match="Existing file differs"):
        support.install(root, assets=[asset])
    assert target.read_bytes() == b"mine"


def test_offline_check_never_creates_model_folder(tmp_path):
    root = tmp_path / "absent"
    with pytest.raises(ValueError, match="Missing files"):
        support.install(root, assets=[asset_for(b"expected", tmp_path / "upstream")], check=True)
    assert not root.exists()
