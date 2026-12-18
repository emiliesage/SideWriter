#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p dist
build() {
    echo "Building $1"
    zig cc -target "$1" -std=c11 -O2 editor_graph.c -o "dist/$2" -lm "${@:3}"
}
build x86_64-linux-musl typewriter-linux -static
build aarch64-linux-musl typewriter-linux-arm64 -static
build x86_64-windows-gnu typewriter.exe
build aarch64-macos typewriter-mac-arm64
build x86_64-macos typewriter-mac-intel
