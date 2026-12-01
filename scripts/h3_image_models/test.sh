#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
prefix=${GGML_PREFIX:-$(brew --prefix ggml)}
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
swiftc -parse-as-library -D H3_MODEL_TESTS -I "$root/CGGML" -Xcc "-I$prefix/include" -L "$prefix/lib" -lggml-base \
  -Xlinker -rpath -Xlinker "$prefix/lib" "$root/Prepare.swift" "$root/PrepareTests.swift" -o "$build/test"
"$build/test" "$root/calibration-v1.json"
