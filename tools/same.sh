#!/bin/bash
# same.sh model.gguf tokens MB: logits with the weights partly on the SSD must
# be the same bytes as with all of them in memory.
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for b in 1 128; do
  ./bin/goc-infer dump "$1" -tokens "$2" -b $b -o $T/a && ./bin/goc-infer dump "$1" -tokens "$2" -b $b -mem "$3" -o $T/b && cmp $T/a $T/b && echo "$(basename "$1") batch $b, $3 MB: identical"
done
