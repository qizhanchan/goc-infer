"""mkqwen4.py out.gguf: a small Qwen 4 with random weights, for tests: 6 layers, the block that guesses ahead and 16 experts, but every step of the
real one. The index picks 16 blocks (64 tokens) instead of 512, so that short texts test the choice. Needs LLAMA_CPP."""
import sys, os; sys.path.insert(0, os.environ['LLAMA_CPP'] + '/gguf-py')
import numpy as np, gguf
from gguf import GGMLQuantizationType as Q
D, S, LOW, E, X, V, KIND = 2048, 4, 256, 16, 512, 4096, [1, 1, 1, 0, 1, 0, 0]
g = np.random.default_rng(3); w = gguf.GGUFWriter(sys.argv[1], 'qwen4exp'); A = 'qwen4exp.'
for k, v in dict(block_count=len(KIND), context_length=8192, embedding_length=D, expert_count=E, expert_used_count=8, expert_feed_forward_length=X,
                 expert_shared_feed_forward_length=X, embedding_length_per_layer_input=128).items(): w.add_uint32(A + k, v)
for k, v in {'attention.head_count': 16, 'attention.head_count_kv': 2, 'attention.key_length': 256, 'attention.value_length': 256, 'rope.dimension_count': 64,
             'ssm.conv_kernel': 4, 'ssm.state_size': 128, 'ssm.group_count': 16, 'ssm.time_step_rank': 32, 'ssm.inner_size': 4096, 'hyper_connection.count': S,
             'hyper_connection.low_rank': LOW, 'attention.indexer.head_count': 4, 'attention.indexer.key_length': 128, 'attention.indexer.top_k': 64,
             'ple.ngram_size': 3, 'ple.heads_per_ngram': 8, 'ple.conv_kernel': 4, 'ple.eos_token_id': 5, 'ple.image_token_id': 6, 'nextn_predict_layers': 1}.items(): w.add_uint32(A + k, v)
w.add_float32(A + 'rope.freq_base', 1e7); w.add_float32(A + 'attention.layer_norm_rms_epsilon', 1e-6)
w.add_array(A + 'rope.dimension_sections', [11, 11, 10, 0]); w.add_array(A + 'attention.recurrent_layers', [bool(k) for k in KIND])
w.add_array(A + 'attention.compress_ratios', [0 if k else 4 for k in KIND]); w.add_array(A + 'ple.layers', [1])
w.add_key_value(A + 'ple.layer_multipliers', [23703573157769, 20109073645365, 8052911324071], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
n = [1009 + 6 * i for i in range(16)]; at = [int(x) for x in np.cumsum([0] + n[:-1])]
w.add_key_value(A + 'ple.head_offsets', at, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
w.add_key_value(A + 'ple.head_vocab_sizes', n, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)
w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('qwen4'); w.add_token_list([f't{i}' for i in range(V)]); w.add_token_types([1] * V)
w.add_token_merges(['a b']); w.add_eos_token_id(2)
def m(name, rows, cols, gain=1.0): w.add_tensor(name + '.weight', (g.standard_normal((rows, cols), np.float32) * gain / cols ** .5).astype(np.float16))
def x(name, rows, cols): w.add_tensor(name + '.weight', (g.standard_normal((E, rows, cols), np.float32) * 1.5 / cols ** .5).astype(np.float16))
def v(name, d): w.add_tensor(name, (1 + .2 * g.standard_normal(d)).astype(np.float32))
table = g.standard_normal((sum(n), 128)).astype(np.float32); w.add_tensor('per_layer_token_embd.weight', gguf.quants.quantize(table, Q.Q5_0), raw_dtype=Q.Q5_0)
m('token_embd', V, D, 30); m('output', V, D, 3); v('output_hc_norm.weight', D * S); m('output_hc_down', LOW, D * S, 4); m('output_hc_up', D * S, LOW, 2)
for i, linear in enumerate(KIND):
    b = f'blk.{i}.'
    for h in ('attn', 'ffn'): v(f'{b}hc_{h}_norm.weight', D * S); m(f'{b}hc_{h}_down_inject', LOW + S, D * S, 4); m(f'{b}hc_{h}_up', D * S, LOW, 2)
    if linear:
        m(b + 'attn_qkv_gate', 12288, D, 2); m(b + 'ssm_beta_alpha', 64, D); m(b + 'ssm_out', D, 4096, 2); v(b + 'ssm_norm.weight', 128)
        w.add_tensor(b + 'ssm_conv1d.weight', g.standard_normal((8192, 4)).astype(np.float32)); w.add_tensor(b + 'ssm_dt.bias', (g.uniform(-4, 1, 32)).astype(np.float32))
        w.add_tensor(b + 'ssm_a', -g.uniform(.01, 1, 32).astype(np.float32))
    else:
        m(b + 'attn_q', 8192, D, 3); m(b + 'attn_k', 512, D); m(b + 'attn_v', 512, D, 2); m(b + 'attn_output', D, 4096, 2); v(b + 'attn_q_norm.weight', 256); v(b + 'attn_k_norm.weight', 256)
        m(b + 'indexer.q_proj', 512, D); m(b + 'indexer.k_proj', 128, D); v(b + 'indexer.q_norm.weight', 128); v(b + 'indexer.k_norm.weight', 128)
    if i == 1:
        m(b + 'ple_key', D * S, D); m(b + 'ple_value', D, D); [v(b + f'ple_norm_{k}.weight', D * S) for k in ('key', 'query', 'conv')]
        w.add_tensor(b + 'ple_conv1d.weight', g.standard_normal((D * S, 4)).astype(np.float16))
    w.add_tensor(b + 'ffn_gate_inp.weight', (g.standard_normal((E, D)) * .05).astype(np.float32)); w.add_tensor(b + 'ffn_gate_inp_shexp.weight', (g.standard_normal(D) * .02).astype(np.float32))
    x(b + 'ffn_gate_exps', X, D); x(b + 'ffn_up_exps', X, D); x(b + 'ffn_down_exps', D, X)
    m(b + 'ffn_gate_shexp', X, D, 1.5); m(b + 'ffn_up_shexp', X, D, 1.5); m(b + 'ffn_down_shexp', D, X, 1.5)
b = f'blk.{len(KIND) - 1}.nextn.'
m(b + 'eh_proj', D, 2 * D); v(b + 'enorm.weight', D); v(b + 'hnorm.weight', D * S); v(b + 'hc_head_norm.weight', D * S); m(b + 'hc_head_down', LOW, D * S, 4); m(b + 'hc_head_up', D * S, LOW, 2)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
