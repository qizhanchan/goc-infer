# 变更记录

> **Language**: [English](CHANGELOG.md) | 中文

格式参照 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循[语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

目前为止的全部内容，还没有打过版本。

### 新增

- 在 Apple GPU 上运行 Qwen3、Qwen3 MoE、Muse Glimmer 1.5 和 Qwen4，读 GGUF 文件或 Ollama 已下载的模型。
- 投机解码：用 DFlash2 草稿模型，或 Qwen4 自带的 MTP。
- 权重超出内存时从 SSD 读。
- Muse Glimmer 和 Qwen4 支持图片。
- 终端对话，以及提供 chat completions、completions 和 Responses 的服务。
- Qwen4 支持工具调用，够 Codex 使用。
