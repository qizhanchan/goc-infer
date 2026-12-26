#!/bin/bash
# Installs LLVM 22 and a released goc on a GitHub runner (macOS 26 arm64), and
# puts both on the PATH of the later steps.
set -euo pipefail
version=0.1.1
sum=b10172eba914868e790403e3089ba07b6e2c2c6a5c85ebf7c659fa9e308bae99
[ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || { echo "goc-infer needs a Mac with Apple silicon" >&2; exit 1; }
HOMEBREW_NO_AUTO_UPDATE=1 brew install -q llvm@22 pkgconf || brew install llvm@22 pkgconf
llvm=$(brew --prefix llvm@22)
dir=${RUNNER_TEMP:-$(mktemp -d)}/goc
mkdir -p "$dir"
curl -fsSL --retry 5 -o "$dir/goc.tar.gz" "https://github.com/qizhanchan/goc/releases/download/v$version/goc-v$version-darwin-arm64.tar.gz"
echo "$sum  $dir/goc.tar.gz" | shasum -a 256 -c -
tar -xzf "$dir/goc.tar.gz" -C "$dir" --strip-components=1
echo "GOC_LLVM_DIR=$llvm" >>"$GITHUB_ENV"
echo "$llvm/bin" >>"$GITHUB_PATH"
echo "$dir/bin" >>"$GITHUB_PATH"
GOC_LLVM_DIR=$llvm "$dir/bin/goc" version
