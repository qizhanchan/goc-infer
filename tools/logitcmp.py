"""logitcmp.py reference.bin other.bin... vocab: how far logits are from a reference."""
import sys, numpy as np
V = int(sys.argv[-1])
def load(p): return np.fromfile(p, np.float32).reshape(-1, V)
def lsm(x):
    x = x.astype(np.float64); x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))
r = load(sys.argv[1]); lr = lsm(r)
for p in sys.argv[2:-1]:
    o = load(p); lo = lsm(o)
    kl = (np.exp(lr) * (lr - lo)).sum(-1)
    print(f"{p.split('/')[-1]:>16}: n={len(o)} top1={np.mean(o.argmax(-1)==r.argmax(-1))*100:.2f}% KL mean={kl.mean():.2e} max={kl.max():.2e} rms={np.sqrt(np.mean((o-r)**2)):.4f} nan={np.isnan(o).sum()}")
