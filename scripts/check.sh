#!/bin/bash
# Everything that must pass: documents, tools, formatting, vet, the build and
# the unit tests, which run a small model where there is a GPU for it.
set -eu
cd "$(dirname "$0")/.."
. scripts/goc.sh
python3 scripts/docs-check.py
for f in tools/*.py; do python3 -c 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1])' "$f"; done
for f in tools/*.sh scripts/*.sh scripts/ci/*.sh; do bash -n "$f"; done
test -z "$("$GOC" fmt -l ./... | tee /dev/stderr)"
"$GOC" vet ./...
scripts/build.sh
"$GOC" test -v ./...
