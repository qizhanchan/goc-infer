# goc-infer

> **Language**: [English](README.md) | 中文

[![CI](https://github.com/qizhanchan/goc-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/qizhanchan/goc-infer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

用 [goc](https://github.com/qizhanchan/goc) 和 Metal 写的大模型推理引擎，跑在 Apple GPU 上。不依赖 llama.cpp，读同样的 GGUF 文件。

- **快**：多数测试里，生成速度是 llama.cpp 的 1.1 到 1.5 倍，没有一项更慢。Qwen4 35B-A3B 在 32 GB 的无风扇 MacBook Air 上每秒生成 55 个 token。见[速度和精度](docs/benchmarks.zh.md)。
- **准**：凡是比过的，都比 llama.cpp 的 Metal 后端更接近浮点参考结果。
- **能跑超出内存的模型**：放不下的权重边算边从 SSD 读。
- **投机解码**：用草稿模型，或者模型自带的 MTP 模块；会随文本和机器温度自动调整。
- **兼容 OpenAI 的服务**：支持 chat completions、Responses、图片和工具调用，[可以给 Codex 用](docs/serving.zh.md#codex)。

> **状态：实验阶段。** 只在一台 M5 MacBook Air 上开发和测试过，没有试过别的 Apple 芯片。

## 模型

| 模型 | GGUF 里的架构名 | 说明 |
|---|---|---|
| Qwen4，例如 Ollama 的 `qwen4:35b-a3b` | `qwen4exp` | 文本、图片、工具调用、MTP |
| Muse Glimmer 1.5 | `muse-glimmer` | 文本、图片、DFlash2 草稿模型 |
| Qwen3 | `qwen3` | 文本 |
| Qwen3 MoE，例如 Qwen3-30B-A3B | `qwen3moe` | 文本；只用造的测试模型试过 |

权重格式：Q4_K、Q6_K、Q8_0、F32、F16、BF16、NVFP4（NVFP4 不支持专家矩阵）。

## 构建

需要 Apple 芯片的 Mac、macOS 26 以上、带 macOS 26 SDK 的 Xcode 或命令行工具，以及 [goc](https://github.com/qizhanchan/goc) 0.1.4 以上：

```bash
brew trust --formula qizhanchan/tap/goc   # 新版 Homebrew 只加载已信任的公式
brew tap qizhanchan/tap
brew install qizhanchan/tap/goc
```

```bash
git clone https://github.com/qizhanchan/goc-infer && cd goc-infer
scripts/build.sh        # bin/goc-infer
```

## 快速开始

使用 Ollama 已下载的模型。本来就是 GGUF 的（例如 Qwen4）只建链接，不多占磁盘：

```bash
ollama pull qwen4:35b-a3b-q4_K_M
```

```bash
./bin/goc-infer import qwen4:35b-a3b-q4_K_M -o qwen4.gguf -vision qwen4-vision.gguf
```

在终端里对话：

```bash
./bin/goc-infer chat qwen4.gguf -vision qwen4-vision.gguf
```

`/image 文件` 给下一条消息加图片，`/think high` 调整思考强度，`/clear` 重新开始。

或者启动[服务](docs/serving.zh.md)：

```bash
./bin/goc-infer serve qwen4.gguf -vision qwen4-vision.gguf
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"你好！"}]}'
```

Muse Glimmer 需要转换，不能只建链接；草稿模型一起转换：

```bash
./bin/goc-infer import muse-glimmer-1.5 -o muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

```bash
./bin/goc-infer chat muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

## 参数

| 参数 | 含义 |
|---|---|
| `-ctx` | 一个对话最多多少 token（8192） |
| `-mem` | 权重最多占多少 MB 内存，其余从 SSD 读 |
| `-draft` | 草稿模型，用于投机解码 |
| `-no-mtp`、`-guesses` | 关掉模型自带的 MTP，或限制一次最多猜几个（3） |
| `-think` | `off`、`low`、`medium`、`high` 或 `max` |
| `-temp`、`-top-k`、`-top-p`、`-min-p`、`-repeat`、`-last-n`、`-seed` | 采样，步骤和顺序同 llama.cpp |

`chat` 和 `serve` 默认用模型推荐的采样参数。`run` 只回答一条提示词，默认总取最可能的 token：

```bash
./bin/goc-infer run qwen4.gguf -chat -prompt "介绍一下杭州"
```

`bench` 像 `llama-bench` 那样测速。`goc-infer run MODEL -h` 列出全部参数。

## 文档

- [服务](docs/serving.zh.md)：接口、工具调用、限制、Codex
- [速度和精度](docs/benchmarks.zh.md)：和 llama.cpp 的对比，以及复现方法
- [设计](docs/design.zh.md)：各个包和做法
- [参与开发](CONTRIBUTING.zh.md)、[安全](SECURITY.zh.md)、[变更记录](CHANGELOG.zh.md)

## 致谢

感谢 [llama.cpp](https://github.com/ggml-org/llama.cpp)：GGUF 格式来自它，这里的所有对比都以它为参考，这些模型的做法也从它那里学到很多。

## 许可证

[MIT](LICENSE)。模型有各自的许可证。
