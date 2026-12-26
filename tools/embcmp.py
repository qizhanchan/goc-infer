"""embcmp.py reference.bin other.bin...: how far picture embeddings are from a reference.
WIDTH is the width of an embedding, 6656 (Muse) if not set."""
import os, sys, numpy as np
W = int(os.environ.get('WIDTH', 6656))
r = np.fromfile(sys.argv[1], np.float32)
for p in sys.argv[2:]:
    o = np.fromfile(p, np.float32); a, b = r.reshape(-1, W).astype(float), o.reshape(-1, W).astype(float)
    c = (a*b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1); e = np.linalg.norm(a-b, axis=1) / np.linalg.norm(a, axis=1)
    print(f"{p.split('/')[-1]:>14}: {len(a)} rows, relative error median {np.median(e):.2e} mean {e.mean():.2e} max {e.max():.2e}, 1-cos max {(1-c).max():.2e}")
