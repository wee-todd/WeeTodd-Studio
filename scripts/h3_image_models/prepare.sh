#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
prefix=${GGML_PREFIX:-$(brew --prefix ggml)}
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
swiftc -parse-as-library -O -I "$root/CGGML" -Xcc "-I$prefix/include" -L "$prefix/lib" -lggml-base \
  -Xlinker -rpath -Xlinker "$prefix/lib" "$root/Prepare.swift" -o "$build/prepare"
"$build/prepare" "$root/calibration-v1.json" "$@"
