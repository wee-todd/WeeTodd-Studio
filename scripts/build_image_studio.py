#!/usr/bin/env python3
"""Build and verify the standalone Apple Silicon H3 Image Studio bundle."""

import argparse
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from build_studio_app import prepare_swift_toolchain

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.2.0"


def build(output: Path, identity: str) -> None:
    if output.exists() or output.suffix != ".app":
        raise ValueError("Choose a new .app output path.")
    tc = prepare_swift_toolchain()
    packages = {
        "MacOS": (ROOT / "studio", ["WeeToddImageStudio"]),
        "Helpers/Chat": (ROOT / "integrations/h3-image-chat", ["WeeToddH3Chat"]),
        "Helpers/H3": (
            ROOT / "integrations/weetodd-mlx",
            ["WeeToddH3Encode", "WeeToddH3MLXWorker", "WeeToddRelayVSR"],
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        app = Path(scratch) / output.name
        contents = app / "Contents"
        resources = contents / "Resources"
        resources.mkdir(parents=True)
        shutil.copy2(ROOT / "studio/Resources/AppIcon.icns", resources)
        shutil.copy2(ROOT / "LICENSE", resources)
        shutil.copy2(ROOT / "NOTICE", resources)
        for guide in ("H3-Image-Director-Guide.md", "H3-Image-Studio.md"):
            shutil.copy2(ROOT / "studio" / guide, resources)
        shutil.copytree(ROOT / "studio/Resources/WebP", resources / "WebP")
        for subdir, (package, products) in packages.items():
            dest = contents / subdir
            dest.mkdir(parents=True)
            release = package / ".build/release"
            for product in products:
                cmd = [
                    str(tc.swift),
                    "build",
                    "--package-path",
                    str(package),
                    "-c",
                    "release",
                    "--product",
                    product,
                    *tc.build_arguments,
                ]
                if subdir != "MacOS":
                    cmd += ["-Xcxx", "-DNDEBUG"]
                subprocess.run(cmd, check=True, env=tc.env)
                shutil.copy2(release / product, dest)
            if subdir != "MacOS":
                subprocess.run(
                    [
                        "bash",
                        str(ROOT / "integrations/weetodd-mlx/scripts/build_mlx_metallib.sh"),
                        str(release),
                        str(package / ".build/checkouts/mlx-swift"),
                    ],
                    check=True,
                    env=tc.env,
                )
                # Put resource payloads in Resources, where codesign seals them as data.
                # The colocated relative symlinks support each worker's MLX lookup.
                resource_dir = resources / dest.name
                resource_dir.mkdir(exist_ok=True)
                shutil.copy2(release / "mlx.metallib", resource_dir)
                (dest / "mlx.metallib").symlink_to(
                    Path("../../Resources") / dest.name / "mlx.metallib"
                )
            if subdir == "Helpers/Chat":
                for bundle in release.glob("*.bundle"):
                    shutil.copytree(bundle, resources / dest.name / bundle.name)
                    (dest / bundle.name).symlink_to(
                        Path("../../Resources") / dest.name / bundle.name
                    )
            for repo in (package / ".build/checkouts").glob("*"):
                notices = [
                    p
                    for p in repo.glob("*")
                    if p.is_file() and p.name.upper().startswith(("LICENSE", "NOTICE", "COPYING"))
                ]
                if repo.name == "mlx-swift":
                    notices.extend(repo.glob("Source/Cmlx/*/LICENSE"))
                for notice in notices:
                    label = "-".join(notice.relative_to(repo).parts)
                    target = resources / "ThirdParty" / subdir.split("/")[-1] / repo.name / label
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(notice, target)
            for product in products:
                binary = dest / product
                linked = subprocess.check_output(["otool", "-L", str(binary)], text=True)
                for line in linked.splitlines():
                    name = line.strip().split(" ", 1)[0]
                    if not name.startswith("@rpath/libswift"):
                        continue
                    runtime = Path(name).name
                    # Back-deployment libraries are shipped with the Xcode Swift runtime.
                    matches = sorted((tc.swift.parents[1] / "lib").glob("swift*/macosx/" + runtime))
                    if not matches:
                        raise ValueError("Could not locate " + runtime)
                    shutil.copy2(matches[-1], dest / runtime)
                    subprocess.run(
                        [
                            "install_name_tool",
                            "-change",
                            name,
                            "@loader_path/" + runtime,
                            str(binary),
                        ],
                        check=True,
                    )
                    subprocess.run(
                        ["codesign", "--force", "--sign", identity, str(dest / runtime)], check=True
                    )
                subprocess.run(["codesign", "--force", "--sign", identity, str(binary)], check=True)
        plist = {
            "CFBundleIdentifier": "studio.weetodd.image-studio",
            "CFBundleName": "WeeTodd Image Studio",
            "CFBundlePackageType": "APPL",
            "CFBundleExecutable": "WeeToddImageStudio",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": "4",
            "CFBundleIconFile": "AppIcon",
            "LSMinimumSystemVersion": "14.0",
            "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication",
        }
        (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
        subprocess.run(["codesign", "--force", "--sign", identity, str(app)], check=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
        app.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--signing-identity", required=True, help="Use '-' for an ad-hoc signature."
    )
    args = parser.parse_args()
    build(args.output.resolve(), args.signing_identity)
