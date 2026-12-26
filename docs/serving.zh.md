# 服务

> **Language**: [English](serving.md) | 中文

`goc-infer serve` 以兼容 OpenAI 的 HTTP 接口提供模型。默认地址是 `http://127.0.0.1:8080/v1`，可以用 `-addr` 改。

```bash
./bin/goc-infer serve qwen4.gguf -vision qwen4-vision.gguf
```

## 接口

| 路径 | 说明 |
|---|---|
| `POST /v1/chat/completions` | 流式或非流式；思考过程放在 `reasoning_content` |
| `POST /v1/responses` | 流式或非流式；不保存对话，每次要发完整内容 |
| `POST /v1/completions` | 流式或非流式；直接续写文本 |
| `GET /v1/models` | 当前加载的那个模型 |
| `GET /health` | |

- **思考**：用 `reasoning_effort` 调强度（Responses 里是 `reasoning.effort`）。
- **图片**：只收 `data:` 地址里的 PNG、JPEG、GIF。不替客户端下载网址，免得被用来访问内网。
- **排队**：请求一个接一个处理，最多排队 32 个；和之前请求相同的开头不重算。
- **断开**：客户端断开后，流式回复马上停；非流式的会算完。
- **采样**：默认用模型推荐的参数，命令行参数或请求可以覆盖。

## 工具调用

只支持 Qwen4，`chat/completions` 和 `responses` 都能用，一次可以调用多个工具。

- `tool_choice` 只支持 `auto` 和 `none`，不能强制调用。
- `web_search` 这类要由服务端执行的工具这里没有，会被略过，模型不会知道它的存在。

## 不支持

`logprobs`、`response_format`、大于 1 的 `n`、`previous_response_id`。请求里带了就会报错；除了上面说的那类工具，不会悄悄忽略任何东西。

## 访问控制

默认只有本机能访问，也拒绝其他网站的网页发来的请求。要监听别的地址，必须用环境变量 `GOC_INFER_API_KEY` 设一个密钥，否则服务不启动。见[安全](../SECURITY.zh.md)。

## Codex

Codex 可以用本地的 Qwen4 工作。它的开场提示约 8400 个 token，上下文要设大一些：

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

再新建 `~/.codex/local.config.toml`，平时的 Codex 设置不受影响：

```toml
model = "qwen4"
model_provider = "goc-infer"
model_context_window = 65536
web_search = "disabled"
```

```bash
codex -p local
```

在 M5 MacBook Air 上，第一次请求要处理整段开场提示，约 14 秒。之后每一步只处理新增的内容，新开的会话也能复用开头（约 1.6 秒）。Codex 会提示不认识这个模型（`Model metadata not found`），不影响使用。

用 Codex 0.177.4 试过以下任务，各一次，都成功：

| 任务 | 用时 |
|---|---:|
| 修一个有两处错误的 Python 模块 | 30 秒 |
| 从零写一个 `wc` 命令和 13 个测试 | 2 分 41 秒 |
| 给一个 Go 小项目加两个命令、存盘和测试 | 不到 2 分钟 |

更大的项目和很长的会话还没有试过。
