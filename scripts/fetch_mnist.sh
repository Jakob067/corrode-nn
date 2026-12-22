#!/bin/sh
# Download MNIST into data/mnist/, verify checksums, and decompress.
#
# Source: the mirror used by torchvision. The original yann.lecun.com
# links are frequently unavailable. Checksums are torchvision's MD5s.
#
# Usage: scripts/fetch_mnist.sh [target-dir]   (default: data/mnist)
set -eu

BASE="https://ossci-datasets.s3.amazonaws.com/mnist"
DIR="${1:-data/mnist}"
mkdir -p "$DIR"

md5_of() {
    if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1
    else md5 -q "$1"; fi
}

fetch() {
    name="$1"; want="$2"
    if [ -f "$DIR/$name" ]; then
        echo "have   $name"
        return
    fi
    echo "fetch  $name.gz"
    curl -fsSL --retry 3 -o "$DIR/$name.gz" "$BASE/$name.gz"
    got="$(md5_of "$DIR/$name.gz")"
    if [ "$got" != "$want" ]; then
        echo "checksum mismatch for $name.gz: got $got, want $want" >&2
        rm -f "$DIR/$name.gz"
        exit 1
    fi
    gunzip -f "$DIR/$name.gz"
    echo "ok     $name"
}

fetch train-images-idx3-ubyte f68b3c2dcbeaaa9fbdd348bbdeb94873
fetch train-labels-idx1-ubyte d53e105ee54ea40749a09fcbcd1e9432
fetch t10k-images-idx3-ubyte  9fb629c4189551a2d022fa330f9573f3
fetch t10k-labels-idx1-ubyte  ec29112dd5afa0611ce80d1b7f02629c
