#!/bin/sh
# acc.sh model tokens refs-prefix vocab: logits against llama.cpp's float reference
set -e
D=$(mktemp -d "$(dirname "$3")/acc.XXXX"); trap 'rm -rf "$D"' EXIT
./bin/goc-infer dump "$1" -tokens "$2" -o "$D/mm" -b "${BATCH:-512}"
./bin/goc-infer dump "$1" -tokens "$2" -o "$D/mv" -b 1
python3 tools/logitcmp.py "$3_cpu.bin" "$3.bin" "$D/mm" "$D/mv" "$4"
