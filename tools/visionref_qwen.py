"""visionref_qwen.py mmproj.gguf picture out.bin: the vision encoder of Qwen 3 VL and Qwen 4 in float64, written after
its description in transformers. The picture's sides must be multiples of 32. Needs LLAMA_CPP for gguf-py."""
import sys, os, math; sys.path.insert(0, os.environ['LLAMA_CPP'] + '/gguf-py')
import numpy as np, gguf
from PIL import Image
G = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}
def W(n):
    t = G[n]; d = np.asarray(t.data)
    if t.tensor_type.name == 'BF16': d = (d.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return d.reshape([int(x) for x in t.shape][::-1]).astype(np.float64)
P, D, S = 16, 1152, 72
im = np.asarray(Image.open(sys.argv[2]).convert('RGB')).astype(np.float64) / 255 * 2 - 1
H, V = im.shape[0] // P, im.shape[1] // P
x = im.reshape(H, P, V, P, 3).transpose(0, 2, 4, 1, 3).reshape(H * V, 3 * P * P)
x = x @ (W('v.patch_embd.weight') + W('v.patch_embd.weight.1')).reshape(D, -1).T + W('v.patch_embd.bias')
E = W('v.position_embd.weight'); N = int(math.sqrt(len(E))); E = E.reshape(N, N, D)
def ax(n): y = np.linspace(0, N - 1, n); a = np.floor(y).astype(int); return a, np.minimum(a + 1, N - 1), y - a
a, b, f = ax(H); Q = E[a] * (1 - f)[:, None, None] + E[b] * f[:, None, None]
a, b, f = ax(V); Q = Q[:, a] * (1 - f)[None, :, None] + Q[:, b] * f[None, :, None]
x += Q.reshape(H * V, D)
r, c = np.divmod(np.arange(H * V), V); o = np.lexsort((c % 2, r % 2, c // 2, r // 2)); x, r, c = x[o], r[o], c[o]
fr = 10000.0 ** (-np.arange(S // 4) / (S // 4)); ang = np.concatenate([r[:, None] * fr, c[:, None] * fr], 1); ang = np.concatenate([ang, ang], 1); co, si = np.cos(ang), np.sin(ang)
def ln(x, n): m = x - x.mean(-1, keepdims=True); return m / np.sqrt((m * m).mean(-1, keepdims=True) + 1e-6) * W(n + '.weight') + W(n + '.bias')
def lin(x, n): return x @ W(n + '.weight').T + W(n + '.bias')
def rot(q): return q * co + np.concatenate([-q[..., S // 2:], q[..., :S // 2]], -1) * si
def near(x): return .5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + .044715 * x ** 3)))
g = np.linspace(-6, 6, 120001); ge = np.array([math.erf(v) for v in g])
def gelu(x): return .5 * x * (1 + np.interp(x / math.sqrt(2), g, ge))
for i in range(sum(n.endswith('.ln1.weight') for n in G)):
    b = f'v.blk.{i}.'; q, k, v = (t.reshape(-1, D // S, S).transpose(1, 0, 2) for t in np.split(lin(ln(x, b + 'ln1'), b + 'attn_qkv'), 3, 1))
    s = rot(q) @ rot(k).transpose(0, 2, 1) / math.sqrt(S); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    x = x + lin((s @ v).transpose(1, 0, 2).reshape(-1, D), b + 'attn_out')
    x = x + lin(near(lin(ln(x, b + 'ln2'), b + 'ffn_up')), b + 'ffn_down')
near = near if len(sys.argv) > 4 else gelu # with a 4th argument the merger's gelu is the approximation, as in llama.cpp
lin(near(lin(ln(x, 'v.post_ln').reshape(-1, 4 * D), 'mm.0')), 'mm.2').astype(np.float32).tofile(sys.argv[3])
