# 速度和精度

> **Language**: [English](benchmarks.md) | 中文

2026-12-26 在无风扇的 MacBook Air（M5，32 GB）上测，对比 Homebrew 的 llama.cpp 1.2.0。没有在别的机器上测过。

## 速度

除最后两行外，两边交替跑，取中位数；MoE 和图片只交替了两轮。没有另外说明的，单位都是 t/s。

| | llama.cpp | goc-infer | 倍数 |
|---|---:|---:|---:|
| 0.6B Q4_K_M，生成 / 提示词 | 222 / 7234 | 259 / 8730 | 1.17 / 1.21 |
| 0.6B Q8_0，生成 / 提示词 | 175 / 7491 | 186 / 8668 | 1.07 / 1.16 |
| 0.6B NVFP4，生成 / 提示词 | 239 / 6268 | 312 / 8983 | 1.30 / 1.43 |
| 0.6B Q4_K_M 带采样，经 HTTP 服务 | 124 | 146 | 1.18 |
| 30B NVFP4 生成，不用草稿 | 8.01 | 8.04 | 1.00 |
| 30B NVFP4 生成，用草稿（5 段文本几何平均） | 8.50 | 10.30 | 1.21 |
| MoE 测试模型 A，生成 / 提示词 | 67 / 1371 | 80 / 1535 | 1.19 / 1.12 |
| MoE 测试模型 B，生成 / 提示词 | 166 / 5610 | 242 / 6510 | 1.45 / 1.16 |
| Muse 图片编码，975 个 token（秒，越小越好） | 7.8 | 4.0 | 1.9 |
| Muse 图片编码，88 个 token（秒，越小越好） | 0.44 | 0.31 | 1.4 |
| Qwen4 35B-A3B Q4_K_M 不用 MTP，生成 / 提示词 | 28.9 / 375 | 35.1 / 417 | 1.21 / 1.11 |
| 同上，两边都用 MTP（5 段文本几何平均） | 41.5 | 54.8 | 1.32 |
| Qwen4 图片编码，975 个 token（秒，越小越好） | 1.95 | 0.80 | 2.4 |
| 30B Q8_0（30.9 GB，超出内存），不用草稿 | 0.085 | 0.55 | 6.5 |
| 同上，用草稿，前 32 个 token | 0.26 | 5.8 | 22 |

- 采样、MoE 和图片几行测试时机器较热，只宜看倍数，不宜看绝对速度。
- 30B 不用草稿时，两边都卡在内存带宽上（每个 token 读约 15 GB），没有差距。
- 草稿的收益取决于文本：相对 llama.cpp，30B 是 1.09 倍（代码）到 1.39 倍（中文），Qwen4 是 1.19 倍（算术题）到 1.45 倍（故事）。llama.cpp 用默认草稿长度 3；30B 试过 1、2、3、15，3 最快，Qwen4 没有试别的长度。
- **超出内存的模型**：llama.cpp 默认配置和 `-ngl 99` 都报错，表里是试过的配置里最好的（`-ngl 24`），只测了一次。前 32 个 token 多是复述题目，特别好猜；同一题生成 96 个 token 时 goc-infer 是 2.9 t/s，写故事是 1.35 t/s，llama.cpp 没有测这两种。
- **MoE 测试模型**都是造的：A 由 Qwen3-0.6B 改成（`tools/mkmoe.py`，16 个专家选 4 个），B 是 Qwen3-30B-A3B 的形状、8 层，权重没有意义。还没有用真实的 `qwen3moe` 模型测过。
- Homebrew 的 llama.cpp 1.2.0 不认识 Muse 1.5 的视觉编码器，Muse 图片比的是 2026-12-25 的源码（54fa065）。

Qwen4 35B-A3B 限制内存（`-mem`）时的速度：74 个 token 的题目，生成 80 个 token，各测一次；输出和全部放进内存时相同。llama.cpp 没有测。

| 权重占用的内存 | 用 MTP（t/s） | 不用 MTP（t/s） |
|---|---:|---:|
| 6 GB | 25.2 | 19.6 |
| 10 GB | 30.4 | 19.7 |
| 14 GB | 25.7 | 23.9 |

## 精度

和 llama.cpp 在 CPU 上的浮点结果相比的 KL 散度，600 个 token 的真实文本，越小越好。NVFP4 的参考先无损展开成 F32。“批量”是很多 token 一起算，“逐个”是一次一个。

| Qwen3-0.6B | llama.cpp Metal | goc-infer 批量 | goc-infer 逐个 |
|---|---:|---:|---:|
| Q4_K_M | 2.3e-4 | 4.2e-6 | 2.8e-7 |
| Q8_0 | 8.0e-6 | 5.0e-6 | 3.5e-7 |
| NVFP4 | 7.6e-6 | 4.5e-6 | 4.9e-7 |

MoE 测试模型 A（Q4_K_M，120 个 token，参考是展开成 F16 后的 CPU 结果）：llama.cpp Metal 3.4e-4，goc-infer 批量 3.0e-5，逐个 3.2e-5。

Qwen4 35B-A3B（Q4_K_M，参考是把专家等矩阵展开成 F16 后的 CPU 结果）：

| 文本 | llama.cpp Metal | goc-infer 批量 | goc-infer 逐个 |
|---|---:|---:|---:|
| 300 个 token | 1.4e-2 | 1.2e-2 | 1.1e-2 |
| 3000 个 token 的后 2900 个（注意力开始挑选块） | 7.0e-3 | 4.4e-3 | 没测 |

这里的数字比别的模型大得多，因为很小的舍入差别会让某个 token 换一个专家。所以贪心输出会在几十到一百多个 token 后和 llama.cpp 分开，两边都通顺。1–4 行一起算和逐个算的结果逐位相同，所以用不用 MTP，输出完全一样。

30B 没有独立的浮点参考（展开要 100 GB）。和 llama.cpp 的 Metal 后端比，KL 约 2e-6，200 个 token 的首选全部相同，五个提示词各 192 个 token 的贪心输出逐个相同。

### 图片

每个图片 token 向量的相对误差，中位数 / 平均。参考是另写的双精度实现（`tools/visionref.py`、`tools/visionref_qwen.py`）。

| 图片 | llama.cpp Metal | goc-infer |
|---|---:|---:|
| Muse，308 × 224，88 个 token | 9.2e-3 / 2.2e-2 | 2.8e-3 / 8.5e-3 |
| Muse，1064 × 420，570 个 token | 1.4e-2 / 4.9e-2 | 4.5e-3 / 1.3e-2 |
| Qwen4，320 × 224，70 个 token | 9.3e-3 / 1.1e-2 | 5.8e-4 / 7.7e-4 |

- Qwen4 的差距主要来自 llama.cpp 在最后一步用了近似的 GELU。
- 图片缩放和 Pillow 逐像素相同（Muse 用 Lanczos，Qwen4 用双三次）。
- Muse 的视觉编码器从 NVFP4 转换时，`fc1` 矩阵转成 BF16，有最多 0.3% 的舍入，其余矩阵无损。
- 同一张图、同一个问题，30B 的回答和 llama.cpp 逐字相同（只试了一张）。

## 复现

`tools/` 里的脚本需要 `bin/goc-infer`。Python 脚本还需要 numpy；读取或制造模型的脚本要用 `LLAMA_CPP` 指定 llama.cpp 源码目录。

| 脚本 | 作用 |
|---|---|
| `versus.sh model.gguf` | 和 `llama-bench` 交替测速 |
| `spec.py model.gguf draft.gguf` | 和 `llama-server` 交替比投机解码，并核对 token |
| `spec.py qwen4.gguf mtp -nmax 3` | 同上，用模型自带的 MTP |
| `acc.sh`、`logitcmp.py` | 比较 logits；参考由 `refdump.cpp`（链接 libllama）生成 |
| `same.sh model.gguf tokens MB` | 权重放在 SSD 上和放在内存里，logits 必须逐字节相同 |
| `servetest.py 地址` | 检查运行中的服务 |
| `codextest.sh 地址` | 让 Codex 用运行中的服务修一个小错误，并检查结果 |
| `visionref.py`、`visionref_qwen.py`、`refembd.cpp`、`embcmp.py` | 图片编码的参考和比较 |
| `mkmoe.py`、`mkqwen4.py` | 造 MoE 和 Qwen4 的小测试模型 |
| `toq8.py` | 生成超出内存的 Q8_0 模型 |

`goc-infer cachetest model.gguf -tokens 文件` 比较复用缓存前后的 logits。
