#!/bin/bash
# codextest.sh URL: lets Codex fix a small bug with the model of a running
# `goc-infer serve` (URL such as http://127.0.0.1:8080/v1), with a config of
# its own, and checks the result.
set -e
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; mkdir "$T/home" "$T/work"
cat > "$T/home/config.toml" <<C
model = "local"
model_provider = "local"
model_context_window = 32768
approval_policy = "never"
sandbox_mode = "workspace-write"
web_search = "disabled"
[model_providers.local]
name = "goc-infer"
base_url = "$1"
wire_api = "responses"
C
cd "$T/work"
cat > interval.py <<'P'
def merge(intervals):
    """Merge overlapping or touching [start, end] intervals, sorted by start."""
    out = []
    for start, end in intervals:
        if out and start < out[-1][1]:
            out[-1][1] = end
        else:
            out.append([start, end])
    return out
P
cat > test_interval.py <<'P'
import unittest
from interval import merge
class T(unittest.TestCase):
    def test_merge(self):
        self.assertEqual(merge([[1, 3], [2, 6], [8, 10]]), [[1, 6], [8, 10]])
        self.assertEqual(merge([[1, 4], [4, 5]]), [[1, 5]])
        self.assertEqual(merge([[1, 10], [2, 3]]), [[1, 10]])
        self.assertEqual(merge([[5, 6], [1, 2]]), [[1, 2], [5, 6]])
P
cp test_interval.py "$T/tests"
CODEX_HOME="$T/home" codex exec --skip-git-repo-check "The tests in test_interval.py fail. Fix interval.py so they pass, without changing the tests, and run them." < /dev/null
cmp test_interval.py "$T/tests" && python3 -m unittest && echo "Codex did it"
