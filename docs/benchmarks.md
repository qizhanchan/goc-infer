# Speed and accuracy

> **Language**: English | [中文](benchmarks.zh.md)

Measured on 2026-12-26 on a fanless MacBook Air (M5, 32 GB) against llama.cpp 1.2.0 from Homebrew. No other machine has been measured.

## Speed

Except for the last two rows the engines took turns and the table has the medians. MoE and pictures had only two turns each. Tokens per second unless it says otherwise.

| | llama.cpp | goc-infer | Ratio |
|---|---:|---:|---:|
| 0.6B Q4_K_M, generation / prompt | 222 / 7234 | 259 / 8730 | 1.17 / 1.21 |
| 0.6B Q8_0, generation / prompt | 175 / 7491 | 186 / 8668 | 1.07 / 1.16 |
| 0.6B NVFP4, generation / prompt | 239 / 6268 | 312 / 8983 | 1.30 / 1.43 |
| 0.6B Q4_K_M with sampling, over HTTP | 124 | 146 | 1.18 |
| 30B NVFP4, generation without a draft | 8.01 | 8.04 | 1.00 |
| 30B NVFP4, generation with a draft (geometric mean of 5 texts) | 8.50 | 10.30 | 1.21 |
| MoE test model A, generation / prompt | 67 / 1371 | 80 / 1535 | 1.19 / 1.12 |
| MoE test model B, generation / prompt | 166 / 5610 | 242 / 6510 | 1.45 / 1.16 |
| Muse picture of 975 tokens, seconds (less is better) | 7.8 | 4.0 | 1.9 |
| Muse picture of 88 tokens, seconds (less is better) | 0.44 | 0.31 | 1.4 |
| Qwen4 35B-A3B Q4_K_M without MTP, generation / prompt | 28.9 / 375 | 35.1 / 417 | 1.21 / 1.11 |
| The same, both with MTP (geometric mean of 5 texts) | 41.5 | 54.8 | 1.32 |
| Qwen4 picture of 975 tokens, seconds (less is better) | 1.95 | 0.80 | 2.4 |
| 30B Q8_0 (30.9 GB, more than fits), without a draft | 0.085 | 0.55 | 6.5 |
| The same with a draft, first 32 tokens | 0.26 | 5.8 | 22 |

- The machine was warm for the rows on sampling, MoE and pictures: trust their ratios, not their speeds.
- Without a draft, 30B is limited by the memory's bandwidth (about 15 GB are read for each token), so neither engine can be faster.
- What a draft gains depends on the text: 1.09× (code) to 1.39× (Chinese) over llama.cpp for 30B, 1.19× (arithmetic) to 1.45× (a story) for Qwen4. llama.cpp drafted 3 tokens, its default. For 30B that was the fastest of 1, 2, 3 and 15; for Qwen4 no other length was tried.
- **Models larger than memory**: llama.cpp failed with its defaults and with `-ngl 99`. The table has the best setting tried (`-ngl 24`), measured once. The first 32 tokens mostly repeat the question and are easy to guess. Over 96 tokens of the same reply goc-infer made 2.9 t/s, and 1.35 t/s for a story; llama.cpp was not measured on these.
- **The MoE test models** are made up: A comes from Qwen3-0.6B (`tools/mkmoe.py`; 16 experts, 4 used), B has the shape of Qwen3-30B-A3B with 8 layers and meaningless weights. No real `qwen3moe` model has been tried.
- Homebrew's llama.cpp 1.2.0 does not know Muse 1.5's vision encoder; its pictures were measured with the source of 2026-12-25 (54fa065).

Qwen4 35B-A3B with limited memory (`-mem`), 80 tokens in reply to a question of 74, once each. The text is the same as with everything in memory. llama.cpp was not measured.

| Memory for the weights | With MTP (t/s) | Without MTP (t/s) |
|---|---:|---:|
| 6 GB | 25.2 | 19.6 |
| 10 GB | 30.4 | 19.7 |
| 14 GB | 25.7 | 23.9 |

## Accuracy

KL divergence from llama.cpp's floating-point result on the CPU, over 600 tokens of real text; less is better. NVFP4 was expanded to F32 for the reference, which loses nothing. "Batch" evaluates many tokens at once, "single" one at a time.

| Qwen3-0.6B | llama.cpp Metal | goc-infer, batch | goc-infer, single |
|---|---:|---:|---:|
| Q4_K_M | 2.3e-4 | 4.2e-6 | 2.8e-7 |
| Q8_0 | 8.0e-6 | 5.0e-6 | 3.5e-7 |
| NVFP4 | 7.6e-6 | 4.5e-6 | 4.9e-7 |

MoE test model A (Q4_K_M, 120 tokens, reference on the CPU from an F16 copy): llama.cpp Metal 3.4e-4, goc-infer 3.0e-5 in a batch and 3.2e-5 single.

Qwen4 35B-A3B (Q4_K_M, reference on the CPU with the experts and other matrices expanded to F16):

| Text | llama.cpp Metal | goc-infer, batch | goc-infer, single |
|---|---:|---:|---:|
| 300 tokens | 1.4e-2 | 1.2e-2 | 1.1e-2 |
| last 2900 of 3000 tokens, where attention picks blocks | 7.0e-3 | 4.4e-3 | not measured |

These are much larger than for other models because a tiny rounding difference can send a token to another expert. Greedy replies therefore part from llama.cpp's after some dozens of tokens up to a little over a hundred; both read well. One to four rows give bit for bit what a single row gives, so MTP does not change the output.

30B has no floating-point reference of its own (that would take 100 GB). Against llama.cpp's Metal backend the KL divergence is about 2e-6, the first choice is the same for all of 200 tokens, and greedy replies of 192 tokens to five prompts are identical.

### Pictures

Relative error of the embedding of each picture token, median / mean. The references are separate implementations in double precision (`tools/visionref.py`, `tools/visionref_qwen.py`).

| Picture | llama.cpp Metal | goc-infer |
|---|---:|---:|
| Muse, 308 × 224, 88 tokens | 9.2e-3 / 2.2e-2 | 2.8e-3 / 8.5e-3 |
| Muse, 1064 × 420, 570 tokens | 1.4e-2 / 4.9e-2 | 4.5e-3 / 1.3e-2 |
| Qwen4, 320 × 224, 70 tokens | 9.3e-3 / 1.1e-2 | 5.8e-4 / 7.7e-4 |

- For Qwen4 most of the difference comes from an approximate GELU llama.cpp uses at the last step.
- Scaling matches Pillow pixel for pixel (Lanczos for Muse, bicubic for Qwen4).
- Converting Muse's vision encoder from NVFP4 rounds the `fc1` matrices to BF16, by at most 0.3%; the others lose nothing.
- For one picture and question, 30B's reply was the same as llama.cpp's, word for word.

## Reproducing

The scripts in `tools/` need `bin/goc-infer`. Those written in Python also need numpy; the ones that read or make models take `LLAMA_CPP`, the path of a llama.cpp source tree.

| Script | What it does |
|---|---|
| `versus.sh model.gguf` | speed, by turns with `llama-bench` |
| `spec.py model.gguf draft.gguf` | speculative decoding by turns with `llama-server`, comparing tokens |
| `spec.py qwen4.gguf mtp -nmax 3` | the same with the model's own MTP block |
| `acc.sh`, `logitcmp.py` | compare logits; `refdump.cpp` (links libllama) makes the reference |
| `same.sh model.gguf tokens MB` | logits with weights on the SSD must be the same bytes as in memory |
| `servetest.py URL` | checks a running server |
| `codextest.sh URL` | lets Codex fix a small bug through a running server and checks the result |
| `visionref.py`, `visionref_qwen.py`, `refembd.cpp`, `embcmp.py` | references and comparison for pictures |
| `mkmoe.py`, `mkqwen4.py` | make small MoE and Qwen4 test models |
| `toq8.py` | makes the Q8_0 model that does not fit in memory |

`goc-infer cachetest model.gguf -tokens FILE` compares logits with and without a reused cache.
