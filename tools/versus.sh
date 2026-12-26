#!/bin/bash
# versus.sh model.gguf [rounds]: goc-infer and llama-bench by turns, so that
# heat and other programs hit both alike. Prints the median of each.
M=$1; R=${2:-5}; LB=${LLAMA_BENCH:-/opt/homebrew/bin/llama-bench}; P=${P:-512}; N=${N:-128}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
for ((i=0;i<R;i++)); do
  $LB -m "$M" -p $P -n $N -r 2 -o json 2>/dev/null | python3 -c "
import json,sys
for t in json.load(sys.stdin): print('pp' if t['n_prompt'] else 'tg', t['avg_ts'])" >> $T/llama; sleep ${COOL:-4}
  ./bin/goc-infer bench "$M" -p $P -n $N -r 2 | awk '/^(pp|tg)/{print substr($1,1,2),$2}' >> $T/goc; sleep ${COOL:-4}
done
python3 - $T <<'PY'
import sys,statistics as s
r={}
for w in ('llama','goc'):
    for l in open(sys.argv[1]+'/'+w):
        k,v=l.split(); r.setdefault((w,k),[]).append(float(v))
for k in ('pp','tg'):
    a,b=r[('llama',k)],r[('goc',k)]
    print(f"{k}: llama.cpp {s.median(a):8.1f} ({min(a):.0f}-{max(a):.0f})   goc-infer {s.median(b):8.1f} ({min(b):.0f}-{max(b):.0f})   {s.median(b)/s.median(a):.2f}x")
PY
