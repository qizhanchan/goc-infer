# goc-infer

> **Language**: English | [中文](README.zh.md)

[![CI](https://github.com/qizhanchan/goc-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/qizhanchan/goc-infer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An inference engine for large language models on Apple GPUs, written in [goc](https://github.com/qizhanchan/goc) and Metal. It does not use llama.cpp; it reads the same GGUF files.

- **Fast**: 1.1 to 1.5 times the generation speed of llama.cpp in most of our tests, and never slower. Qwen4 35B-A3B makes 55 tokens per second on a fanless MacBook Air with 32 GB. See [speed and accuracy](docs/benchmarks.md).
- **Accurate**: closer to the floating-point reference than llama.cpp's Metal backend wherever we compared the two.
- **Larger than memory**: weights that do not fit are read from the SSD while the model runs.
- **Speculative decoding** with a draft model or the model's own MTP block. It adapts to the text and to the temperature of the machine.
- **An OpenAI-compatible server** with chat completions, Responses, pictures and tool calls. [Codex works with it](docs/serving.md#codex).

> **Status: experimental.** Developed and measured on one machine, an M5 MacBook Air. Other Apple chips have not been tried.

## Models

| Model | Architecture in GGUF | Notes |
|---|---|---|
| Qwen4, such as Ollama's `qwen4:35b-a3b` | `qwen4exp` | text, pictures, tool calls, MTP |
| Muse Glimmer 1.5 | `muse-glimmer` | text, pictures, DFlash2 draft model |
| Qwen3 | `qwen3` | text |
| Qwen3 MoE, such as Qwen3-30B-A3B | `qwen3moe` | text; tried with made-up test models only |

Weights may be Q4_K, Q6_K, Q8_0, F32, F16, BF16 or NVFP4 (NVFP4 not for experts).

## Building

You need a Mac with Apple silicon, macOS 26 or later, Xcode or its command line tools with the macOS 26 SDK, and [goc](https://github.com/qizhanchan/goc) 0.1.4 or later:

```bash
brew trust --formula qizhanchan/tap/goc   # recent versions of Homebrew load only what you trust
brew tap qizhanchan/tap
brew install qizhanchan/tap/goc
```

```bash
git clone https://github.com/qizhanchan/goc-infer && cd goc-infer
scripts/build.sh        # bin/goc-infer
```

## Quick start

Take a model that Ollama has downloaded. One that is already GGUF, such as Qwen4, is only linked and takes no more space:

```bash
ollama pull qwen4:35b-a3b-q4_K_M
```

```bash
./bin/goc-infer import qwen4:35b-a3b-q4_K_M -o qwen4.gguf -vision qwen4-vision.gguf
```

Talk to it in the terminal:

```bash
./bin/goc-infer chat qwen4.gguf -vision qwen4-vision.gguf
```

`/image FILE` adds a picture to the next message, `/think high` changes how much it thinks, `/clear` starts over.

Or start the [server](docs/serving.md):

```bash
./bin/goc-infer serve qwen4.gguf -vision qwen4-vision.gguf
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Hello!"}]}'
```

Muse Glimmer is converted instead of linked, together with its draft model:

```bash
./bin/goc-infer import muse-glimmer-1.5 -o muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

```bash
./bin/goc-infer chat muse.gguf -draft muse-draft.gguf -vision muse-vision.gguf
```

## Options

| Flag | Meaning |
|---|---|
| `-ctx` | most tokens of a conversation (8192) |
| `-mem` | most MB of memory for the weights; the rest is read from the SSD |
| `-draft` | draft model, for speculative decoding |
| `-no-mtp`, `-guesses` | turn off the model's own MTP block, or limit its guesses (3) |
| `-think` | `off`, `low`, `medium`, `high` or `max` |
| `-temp`, `-top-k`, `-top-p`, `-min-p`, `-repeat`, `-last-n`, `-seed` | sampling, in the same steps and order as llama.cpp |

`chat` and `serve` sample the way the model recommends. `run` answers one prompt and always takes the likeliest token unless told otherwise:

```bash
./bin/goc-infer run qwen4.gguf -chat -prompt "Tell me about Hangzhou"
```

`bench` measures speed like `llama-bench`. `goc-infer run MODEL -h` lists every flag.

## Documents

- [Server](docs/serving.md): endpoints, tool calls, limits, Codex
- [Speed and accuracy](docs/benchmarks.md): results against llama.cpp and how to repeat them
- [Design](docs/design.md): packages and techniques
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Changelog](CHANGELOG.md)

## Thanks

To [llama.cpp](https://github.com/ggml-org/llama.cpp) for GGUF, for being the reference of every comparison here, and for showing how these models work.

## License

[MIT](LICENSE). Models have licenses of their own.
