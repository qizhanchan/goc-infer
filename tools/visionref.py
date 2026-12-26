"""visionref.py mmproj.gguf picture out.bin: Muse Glimmer 1.5's vision encoder in float64, written from
its description, not from an engine. The picture's sides must be multiples of 28. Needs LLAMA_CPP for gguf-py."""
import sys, os, math; sys.path.insert(0, os.environ['LLAMA_CPP'] + '/gguf-py')
import numpy as np, gguf
from PIL import Image
G = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}
def W(n):
    t = G[n]; d = np.asarray(t.data)
    if t.tensor_type.name == 'BF16': d = (d.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return d.reshape([int(x) for x in t.shape][::-1]).astype(np.float64)
im = np.asarray(Image.open(sys.argv[2]).convert('RGB')).astype(np.float64) / 255 * 2 - 1
H, Wd = im.shape[0] // 14, im.shape[1] // 14
x = im.reshape(H, 14, Wd, 14, 3).transpose(0, 2, 4, 1, 3).reshape(H * Wd, 588)
x = x @ (W('v.patch_embd.weight') + W('v.patch_embd.weight.1')).reshape(1536, 588).T
P = W('v.position_embd.weight').reshape(32, 32, 1536)
def ax(n):
    y = (np.arange(n) + .5) / (n / 32) - .5; a = np.floor(y).astype(int); return a.clip(0, 31), (a + 1).clip(0, 31), (y - a.clip(0, 31)).clip(0, 1)
a, b, f = ax(H); Q = P[a] * (1 - f)[:, None, None] + P[b] * f[:, None, None]
a, b, f = ax(Wd); Q = Q[:, a] * (1 - f)[None, :, None] + Q[:, b] * f[None, :, None]
x += Q.reshape(H * Wd, 1536)
r, c = np.divmod(np.arange(H * Wd), Wd); win = r // 32 * 1000 + c // 32
fr = 10000.0 ** (-np.arange(24) / 24); ang = np.concatenate([(c + 1)[:, None] * fr, (r + 1)[:, None] * fr], 1); co, si = np.cos(ang), np.sin(ang)
def ln(x, n): m = x - x.mean(-1, keepdims=True); return m / np.sqrt((m * m).mean(-1, keepdims=True) + 1e-5) * W(n + '.weight') + W(n + '.bias')
def lin(x, n): return x @ W(n + '.weight').T + W(n + '.bias')
def rot(q): u, v = q[..., 0::2], q[..., 1::2]; o = np.empty_like(q); o[..., 0::2] = u * co - v * si; o[..., 1::2] = u * si + v * co; return o
g = np.linspace(-6, 6, 120001); ge = np.array([math.erf(v) for v in g]) # interpolated to 1e-9
def erf(x): return np.interp(x, g, ge)
def gelu(x): return .5 * x * (1 + erf(x / math.sqrt(2)))
L = sum(n.endswith('.ln1.weight') for n in G); x = ln(x, 'v.pre_ln')
for i in range(L):
    b = f'v.blk.{i}.'; h = ln(x, b + 'ln1')
    q, k, v = (lin(h, b + n).reshape(-1, 16, 96).transpose(1, 0, 2) for n in ('attn_q', 'attn_k', 'attn_v'))
    s = rot(q) @ rot(k).transpose(0, 2, 1) / math.sqrt(96)
    if (i + 1) % 4 and i + 1 < L: s = np.where(win[:, None] == win[None], s, -np.inf)
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    x = x + lin((s @ v).transpose(1, 0, 2).reshape(-1, 1536), b + 'attn_out')
    x = x + lin(gelu(lin(ln(x, b + 'ln2'), b + 'ffn_up')), b + 'ffn_down')
x = ln(x, 'v.post_ln').reshape(H // 2, 2, Wd // 2, 2, 1536).transpose(0, 2, 4, 1, 3).reshape(-1, 6144)
for i in range(3):
    x = x @ W(f'mm.{i}.weight').T
    if i < 2: x = gelu(x)
x.astype(np.float32).tofile(sys.argv[3])
