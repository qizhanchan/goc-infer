# goc-infer

用 goc 写的大模型推理引擎，跑在 Apple GPU 上（Metal 4）。加载、分词、调度、投机解码、SSD 流式读取都是 goc；计算内核是 Metal；另有一层很薄的 Objective-C 用来调用 Metal API。不依赖 llama.cpp。

支持的模型：Qwen3、Qwen3 MoE（`qwen3moe`，例如 Qwen3-30B-A3B）、Muse Glimmer 1.5（文本和图片）、Qwen4（`qwen4exp`，例如 Ollama 的 `qwen4:35b-a3b`；文本、图片和自带的 MTP 投机解码）。权重格式：Q4_K、Q6_K、Q8_0、F32、F16、BF16、NVFP4（NVFP4 的专家矩阵除外）。

## 用法

```bash
goc build -o bin/goc-infer ./cmd/goc-infer
```

从 Ollama 已下载的模型转换（`-draft` 是草稿模型，`-vision` 是视觉编码器，都可以省略）：

```bash
./bin/goc-infer import muse-glimmer-1.5 -o muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

本来就是 GGUF 的模型（例如 Qwen4）只建链接，不复制，不多占磁盘：

```bash
./bin/goc-infer import qwen4:35b-a3b-q4_K_M -o qwen4.gguf -vision qwen4-vision.gguf
```

Qwen4 自带 MTP 模块，默认用它投机解码，不需要 `-draft`；`-no-mtp` 关掉，`-guesses` 设一次最多猜几个（默认 3）。

在终端里对话（`/image 文件` 给下一条消息加图片，`/think high` 调整思考强度，`/clear` 重来）：

```bash
./bin/goc-infer chat muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

启动兼容 OpenAI 的服务，默认地址 `http://127.0.0.1:8080/v1`：

```bash
./bin/goc-infer serve muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

只跑一条提示词，默认取最可能的 token（贪心），适合测试：

```bash
./bin/goc-infer run muse.gguf -draft muse-draft.gguf -chat -prompt "介绍一下杭州"
```

内存放不下时加 `-mem`（权重最多占多少 MB），其余的从 SSD 读。

### 采样

`-temp -top-k -top-p -min-p -repeat -last-n -seed`，步骤和顺序同 llama.cpp。`chat` 和 `serve` 默认用模型推荐的参数，`run` 默认贪心。随机数只取决于种子和 token 位置，所以同一个种子用不用草稿模型，结果都一样。

### 服务

- 接口：`/v1/chat/completions`、`/v1/completions`、`/v1/responses`（都支持流式）、`/v1/models`、`/health`。思考过程放在 `reasoning_content`，用 `reasoning_effort` 调强度。
- 图片只收 `data:` 地址里的 PNG、JPEG、GIF。不替客户端去下载网址，免得被用来访问内网。
- 请求一个接一个处理，最多排队 32 个；对话之间共享的开头不重算。
- 工具调用只支持 Qwen4，`chat/completions` 和 `responses` 都可以用，一次可以调用多个。`tool_choice` 只支持 `auto` 和 `none`。
- `/v1/responses` 不保存对话，客户端每次要发完整内容，不支持 `previous_response_id`。`web_search` 这类要由服务端执行的工具这里没有，模型不会知道它的存在。
- 不支持 `logprobs`、`response_format`、`n > 1`；请求里带了会报错，不会悄悄忽略。
- 客户端断开后，流式回复会马上停；非流式的会算完。
- 默认只有本机能访问，也拒绝其他网站的网页发来的请求。要监听别的地址，必须用环境变量 `GOC_INFER_API_KEY` 设一个密钥。

### 给 Codex 用

Codex 的开场提示约 8400 个 token，上下文要设大一些：

```bash
./bin/goc-infer serve qwen4.gguf -vision qwen4-vision.gguf -ctx 65536
```

在 `~/.codex/config.toml` 里加：

```toml
[model_providers.goc-infer]
name = "goc-infer"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
stream_idle_timeout_ms = 600000
```

再新建 `~/.codex/local.config.toml`，这样平时的 Codex 设置不受影响：

```toml
model = "qwen4"
model_provider = "goc-infer"
model_context_window = 65536
web_search = "disabled"
```

```bash
codex -p local
```

第一次请求要处理整段开场提示，约 14 秒；之后每一步只处理新增的内容，新开的会话也能复用开头，约 1.6 秒。Codex 会提示不认识这个模型（`Model metadata not found`），不影响使用。

试过的任务（Codex 0.177.4，各一次，都成功）：修一个有两处错误的 Python 模块，30 秒；从零写一个 `wc` 和 13 个测试，2 分 40 秒；给一个 Go 小项目加两个命令、存盘和测试，不到 2 分钟。

## 和 llama.cpp 的对比

MacBook Air M5，32 GB，无风扇；llama.cpp 是 Homebrew 的 1.2.0。2026-12-26 测。除最后两行外，两边交替跑，取中位数；MoE 和图片只交替了两轮。

| 场景（t/s） | llama.cpp | goc-infer | 倍数 |
|---|---:|---:|---:|
| 0.6B Q4_K_M 生成 / 提示词 | 222 / 7234 | 259 / 8730 | 1.17 / 1.21 |
| 0.6B Q8_0 生成 / 提示词 | 175 / 7491 | 186 / 8668 | 1.07 / 1.16 |
| 0.6B NVFP4 生成 / 提示词 | 239 / 6268 | 312 / 8983 | 1.30 / 1.43 |
| 0.6B Q4_K_M 带采样，经 HTTP 服务 | 124 | 146 | 1.18 |
| 30B NVFP4 生成，不用草稿 | 8.01 | 8.04 | 1.00 |
| 30B NVFP4 生成，用草稿（5 个场景几何平均） | 8.50 | 10.30 | 1.21 |
| MoE 测试模型 A（16 选 4，每个专家 0.94 千万权重）生成 / 提示词 | 67 / 1371 | 80 / 1535 | 1.19 / 1.12 |
| MoE 测试模型 B（Qwen3-30B-A3B 的形状，8 层）生成 / 提示词 | 166 / 5610 | 242 / 6510 | 1.45 / 1.16 |
| 图片编码，975 个 token（秒，越小越好） | 7.8 | 4.0 | 1.9 |
| 图片编码，88 个 token（秒，越小越好） | 0.44 | 0.31 | 1.4 |
| Qwen4 35B-A3B Q4_K_M，不用 MTP，`bench` 生成 / 提示词 | 28.9 / 375 | 35.1 / 417 | 1.21 / 1.11 |
| 同上，两边都用 MTP（5 个场景几何平均） | 41.5 | 54.8 | 1.32 |
| Qwen4 图片编码，975 个 token（秒，越小越好） | 1.95 | 0.80 | 2.4 |
| 30B Q8_0（30.9 GB，超出内存），不用草稿 | 0.085 | 0.55 | 6.5 |
| 同上，用草稿，前 32 个 token | 0.26 | 5.8 | 22 |

- 采样、MoE 和图片几行测试时机器较热，绝对速度偏低，只宜看倍数。
- 不用草稿时，两边都卡在内存带宽上（每个 token 读约 15 GB），没有差距。
- 草稿的收益取决于文本：1.09 倍（代码）到 1.39 倍（中文）。llama.cpp 用的是默认草稿长度 3，在试过的 1、2、3、15 里最快。
- 超出内存的场景，llama.cpp 默认配置和 `-ngl 99` 报计算错误，表里是试过的配置里最好的（`-ngl 24`），只测了一次。前 32 个 token 多是复述题目，特别好猜；同一题生成 96 个 token 时我们是 2.9 t/s，写故事是 1.35 t/s，llama.cpp 没有测这两种。

- Qwen4 用 MTP 的收益也取决于文本：1.19 倍（算术题）到 1.45 倍（故事）。llama.cpp 用 `draft-mtp`，长度 3（它的默认值），没有试别的长度。
- `qwen3moe` 还没有用真实模型测过。两个测试模型都是造的：A 由 Qwen3-0.6B 改成（`tools/mkmoe.py`），B 只有形状是真的，权重没有意义。

Qwen4 35B-A3B 限制内存（`-mem`）时的生成速度，74 个 token 的算术题，生成 80 个 token，各测一次；输出和全部放进内存时逐个相同。llama.cpp 没有对应的测试：

| 权重占用的内存 | 用 MTP（t/s） | 不用 MTP（t/s） |
|---|---:|---:|
| 6 GB | 25.2 | 19.6 |
| 10 GB | 30.4 | 19.7 |
| 14 GB | 25.7 | 23.9 |

- Homebrew 的 llama.cpp 1.2.0 还不认识 Muse 1.5 的视觉编码器，图片编码比的是 2026-12-25 的源码（54fa065）。

## 精度

600 个 token 的真实文本，参考是 llama.cpp 在 CPU 上的浮点结果（NVFP4 先无损展开成 F32）。数字是 KL 散度，越小越好：

| 格式 | llama.cpp Metal | goc-infer 批量 | goc-infer 逐个 |
|---|---:|---:|---:|
| Q4_K_M | 2.3e-4 | 4.2e-6 | 2.8e-7 |
| Q8_0 | 8.0e-6 | 5.0e-6 | 3.5e-7 |
| NVFP4 | 7.6e-6 | 4.5e-6 | 4.9e-7 |

MoE 测试模型 A（Q4_K_M，120 个 token，参考是展开成 F16 后的 CPU 结果）：llama.cpp Metal 3.4e-4，goc-infer 批量 3.0e-5，逐个 3.2e-5。

Qwen4 35B-A3B（Q4_K_M，参考是把专家等矩阵展开成 F16 后的 CPU 结果）：

| 文本 | llama.cpp Metal | goc-infer 批量 | goc-infer 逐个 |
|---|---:|---:|---:|
| 300 个 token | 1.4e-2 | 1.2e-2 | 1.1e-2 |
| 3000 个 token（注意力开始只看一部分块），后 2900 个 | 7.0e-3 | 4.4e-3 | 没测 |

这里的数字比别的模型大得多：很小的舍入差别会让某个 token 换一个专家。所以和 llama.cpp 的贪心输出会在几十到一百多个 token 后分开，两边都通顺。1–4 行一起算和逐个算的结果逐位相同，所以用不用 MTP，输出完全一样。

图片编码的参考是另写的双精度 numpy 实现（`tools/visionref.py`），数字是每个 token 向量的相对误差：

| 图片 | llama.cpp Metal 中位数 / 平均 | goc-infer 中位数 / 平均 |
|---|---:|---:|
| 308 × 224，88 个 token | 9.2e-3 / 2.2e-2 | 2.8e-3 / 8.5e-3 |
| 1064 × 420，570 个 token | 1.4e-2 / 4.9e-2 | 4.5e-3 / 1.3e-2 |

Qwen4 的编码器（320 × 224，70 个 token，参考是 `tools/visionref_qwen.py`）：llama.cpp Metal 9.3e-3 / 1.1e-2，goc-infer 5.8e-4 / 7.7e-4。差距主要来自 llama.cpp 在最后一处用了近似的 GELU。

图片缩放和 Pillow 逐像素相同（Muse 用 Lanczos，Qwen4 用双三次）。同一张图、同一个问题，30B 的回答和 llama.cpp 逐字相同（试了一张）。视觉编码器里 fc1 的权重从 NVFP4 转成 BF16 时有最多 0.3% 的舍入，其余矩阵无损。

30B 没有独立的浮点参考（展开要 100 GB），只和 llama.cpp 的 Metal 后端比：KL 约 2e-6，200 个 token 的首选全部相同；五个场景各 192 个 token 的贪心输出逐个相同。

## 做法

- **矩阵乘**：单行和 2–4 行用 mat-vec，权重只解码一次；更多行用 M5 的神经加速器（`matmul2d`），输入转成 half，省电也就更快。
- **投机解码**：每一步实测各种行数的耗时，按草稿的置信度（先校准成概率）选单位时间期望产出最多的长度；不划算就暂停起草。
- **Qwen4**：n-gram 表（14 GB）留在磁盘映射里，由 CPU 查，趁 GPU 忙的时候查完；线性注意力的状态没法倒退，所以猜的 token 先试算，确认了才写进状态。
- **多轮对话**：缓存按 token 和图片内容比较，只重算不同的部分。复用缓存前后，logits 的 KL 在 3e-5 以内，和换一个批次大小的浮点误差一样；两个词几乎一样可能时，回复会因此不同。
- **工具调用**：按 Qwen4 官方模板写，和 llama.cpp 渲染的结果逐字相同。思考过程随 Responses 的 `reasoning` 项发给客户端再传回，模型在多步任务里能看到自己之前的想法。系统提示之后存一份状态，换了对话也能从那里接着算。
- **MoE**：GPU 自己选专家、把同一专家的 token 排到一起再乘。`-mem` 放不下时，专家按最近使用留在内存里，每层只读缺的那几个。
- **SSD**（非 MoE）：能放下的层常驻内存，其余均匀分布，在三个缓冲里轮换。读线程绕过系统缓存循环预读，GPU 用完一层就还一层。读盘占了大部分时间，所以多验证几个草稿 token 几乎免费。

## 复现

- `tools/versus.sh model.gguf`：和 `llama-bench` 交替测速。
- `tools/spec.py model.gguf draft.gguf`：和 `llama-server` 比投机解码，并核对 token。
- `tools/spec.py qwen4.gguf mtp -nmax 3`：同上，用模型自带的 MTP。
- `tools/acc.sh`、`tools/logitcmp.py`：比较 logits；参考由 `tools/refdump.cpp`（链接 libllama）生成。
- `tools/same.sh model.gguf tokens MB`：流式模式和内存模式的 logits 必须逐字节相同。
- `goc-infer cachetest model.gguf -tokens 文件`：比较复用缓存前后的 logits。
- `tools/servetest.py 地址`：检查运行中的服务。
- `tools/codextest.sh 地址`：让 Codex 用运行中的服务修一个小错误，并检查结果。
- `tools/visionref.py`、`tools/visionref_qwen.py`、`tools/refembd.cpp`、`tools/embcmp.py`：图片编码的参考和比较。
- `tools/mkmoe.py`、`tools/mkqwen4.py`：造 MoE 和 Qwen4 的小测试模型。
- `tools/toq8.py`：生成超出内存的 Q8_0 测试模型（要设 `LLAMA_CPP` 为 llama.cpp 源码目录）。
