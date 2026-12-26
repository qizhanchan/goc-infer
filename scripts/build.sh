#!/bin/bash
# Builds bin/goc-infer.
set -eu
cd "$(dirname "$0")/.."
. scripts/goc.sh
mkdir -p bin
"$GOC" build -o bin/goc-infer ./cmd/goc-infer
