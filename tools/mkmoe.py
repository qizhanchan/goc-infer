"""mkmoe.py qwen3.gguf out.gguf: a mixture of experts for tests, made of a Qwen 3 model. Each expert is the layer's
feed-forward part with its own order of neurons, its own scale (up to 10 percent off) and 3 percent of noise, so the
model still makes sense and a wrong expert or row shows as a large error, while a tie between two experts does not ruin
everything after it. The router is random. Writes F16; quantize with llama-quantize. Needs LLAMA_CPP."""
import sys, os; sys.path.insert(0, os.environ['LLAMA_CPP'] + '/gguf-py')
import numpy as np, gguf
from gguf import GGUFValueType as V
E, K = 16, 4
r = gguf.GGUFReader(sys.argv[1]); w = gguf.GGUFWriter(sys.argv[2], 'qwen3moe'); g = np.random.default_rng(1)
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name in ('general.architecture', 'general.file_type'): continue
    n = f.name.replace('qwen3.', 'qwen3moe.'); t = f.types[0]
    if t == V.ARRAY: w.add_key_value(n, f.contents(), V.ARRAY, sub_type=f.types[-1])
    else: w.add_key_value(n, f.contents(), t)
T = {t.name: t for t in r.tensors}; D = lambda n: gguf.quants.dequantize(T[n].data, T[n].tensor_type).reshape([int(x) for x in T[n].shape if x > 1][::-1])
FF = int(T['blk.0.ffn_up.weight'].shape[1]); X = FF
w.add_expert_count(E); w.add_expert_used_count(K); w.add_expert_feed_forward_length(X); w.add_file_type(1)
for n in T:
    if '.ffn_' not in n or 'norm' in n:
        d = D(n); w.add_tensor(n, d if d.ndim == 1 else d.astype(np.float16)); continue
    if not n.endswith('ffn_up.weight'): continue
    b = n[:-len('ffn_up.weight')]; pick = np.stack([g.permutation(FF) for _ in range(E)])
    up, gate, down = D(n), D(b + 'ffn_gate.weight'), D(b + 'ffn_down.weight')
    noisy = lambda x: (x * (1 + .03 * g.standard_normal(x.shape, np.float32))).astype(np.float16)
    w.add_tensor(b + 'ffn_gate_inp.weight', (g.standard_normal((E, up.shape[1])) * .03).astype(np.float32))
    w.add_tensor(b + 'ffn_up_exps.weight', noisy(up[pick])); w.add_tensor(b + 'ffn_gate_exps.weight', noisy(gate[pick]))
    w.add_tensor(b + 'ffn_down_exps.weight', noisy(down[:, pick].transpose(1, 0, 2) * (1 + .2 * (np.arange(E) / (E - 1) - .5))[:, None, None]))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
