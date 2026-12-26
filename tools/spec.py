"""spec.py model draft|-|mtp [-n N] [-r R] [-only a,b] [-nmax K] [goc-infer flags...]: greedy generation,
speculative when there is a draft (mtp: the one inside the model), against llama-server with the same files and prompt tokens.
The two do not fit in memory together, so they take turns by whole rounds: A B, B A, ..."""
import sys, json, subprocess, urllib.request, time, re, os, tempfile, statistics as st
M, D = sys.argv[1:3]; rest = sys.argv[3:]; PORT = 18099
def opt(k, d):
    if k in rest: i = rest.index(k); v = rest[i+1]; del rest[i:i+2]; return v
    return d
N, R, COOL = int(opt('-n', 256)), int(opt('-r', 2)), float(opt('-cool', 6)); NMAX = opt('-nmax', '15'); ONLY = opt('-only', '')
P = {
 'code':   'Write a Go function that merges two sorted slices of ints, with table-driven tests.',
 'chinese':'用大约三百字介绍杭州的历史、美食和适合游玩的季节。',
 'reason': 'A train leaves at 9:40 and travels 210 km at 84 km/h, then waits 25 minutes and travels 96 km at 64 km/h. When does it arrive? Explain step by step.',
 'essay':  'Write a short story of about 250 words about a lighthouse keeper who finds a message in a bottle.',
 'json':   'Give a JSON array of 12 European countries with name, capital, population in millions and currency.',
}
G = './bin/goc-infer'; res = {}
def llama(ids):
    b = json.dumps(dict(prompt=ids, n_predict=N, temperature=0, top_k=1, cache_prompt=False, return_tokens=True)).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', b, {'Content-Type': 'application/json'}), timeout=900))
    t = r['timings']; return r['tokens'], t['predicted_per_second'], t['prompt_per_second'], t.get('draft_n_accepted', 0), t.get('draft_n', 0)
def goc(p):
    f = tempfile.mktemp()
    r = subprocess.run([G, 'run', M, *(['-draft', D] if D not in ('-', 'mtp') else ['-no-mtp'] if D == '-' else []), '-chat', '-prompt', p, '-n', str(N), '-ctx', '4096', '-o', f, *rest], capture_output=True, text=True)
    m = re.search(r'at ([\d.]+) t/s, (\d+) tokens at ([\d.]+) t/s', r.stderr)
    if not m: sys.exit(r.stderr)
    h = re.search(r'([\d.]+) of', r.stderr.split('t/s')[-1])
    ids = [int(x) for x in open(f)]; os.remove(f); return ids, float(m[3]), float(m[1]), float(h[1]) if h else 0
if ONLY: P = {k: P[k] for k in ONLY.split(',')}
IDS = {k: [int(x) for x in subprocess.run([G, 'tokenize', M, '-prompt', p], capture_output=True, text=True, check=True).stdout.split()] for k, p in P.items()}
A, Bs = {k: [] for k in P}, {k: [] for k in P}
def side_a():
    c = [os.environ.get('LLAMA_SERVER', '/opt/homebrew/bin/llama-server'), '-m', M, '-c', '4096', '-np', '1', '--host', '127.0.0.1', '--port', str(PORT)]
    if D == 'mtp': c += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', NMAX]
    elif D != '-': c += ['-md', D, '--spec-type', 'draft-dflash2', '--spec-draft-n-max', NMAX]
    h = subprocess.Popen(c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                if b'ok' in urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2).read(): break
            except OSError: time.sleep(1)
        for k in P: A[k].append(llama(IDS[k])); time.sleep(COOL)
    finally: h.terminate(); h.wait()
def side_b():
    for k, p in P.items(): Bs[k].append(goc(p)); time.sleep(COOL)
for r in range(R):
    for f in ((side_a, side_b) if r % 2 == 0 else (side_b, side_a)): f()
print(f"{'':8} {'llama.cpp':>10} {'goc-infer':>10}  ratio  same tokens")
for k in P:
    a, b = A[k], Bs[k]
    x, y = a[0][0], b[0][0]; n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
    s, t = st.median(q[1] for q in a), st.median(q[1] for q in b); res[k] = (s, t)
    print(f"{k:8} {s:10.2f} {t:10.2f}  {t/s:5.2f}  {n}/{len(y)}   accepted: llama {a[0][3]}/{a[0][4]}, ours {b[0][3]}/round; prompt {st.median(q[2] for q in a):.0f} vs {st.median(q[2] for q in b):.0f}", flush=True)
gm = lambda i: st.geometric_mean(v[i] for v in res.values()); print(f"{'geomean':8} {gm(0):10.2f} {gm(1):10.2f}  {gm(1)/gm(0):5.2f}")
