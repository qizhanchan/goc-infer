# 参与开发

> **Language**: [English](CONTRIBUTING.md) | 中文

欢迎提 issue 和 pull request，中英文都可以。较大的改动请先开 issue 讨论。引擎的原理见[设计](docs/design.zh.md)。特别欢迎 M5 以外 Apple 芯片的测试结果。

## 构建和测试

需要 [README](README.zh.md#构建) 里列出的环境，以及 Python 3.9 以上。

```bash
scripts/check.sh                              # CI 跑的全部检查
goc test -v -run AgainstPlain ./engine        # 单个测试
```

`TestAgainstPlain` 在 GPU 上跑一个随机权重的小模型，和一份又慢又直白的实现比较结果。CI 的虚拟机可能没有能跑这些内核的 GPU，那里会跳过这个测试。所以改动引擎的 pull request，**请先在真实的 Mac 上跑 `scripts/check.sh`**。

CI 里也没有真实模型。改了计算内核、缓存或投机解码，请再用真实模型试一下，并写在 pull request 里：

```bash
python3 tools/servetest.py http://127.0.0.1:8080       # 需要先运行 goc-infer serve
tools/versus.sh model.gguf                             # 和 llama-bench 比速度
```

其他工具见[速度和精度](docs/benchmarks.zh.md#复现)。

## 代码规矩

- 精度优先于速度。更快的内核不能离参考结果更远。
- 比较速度要交替测：笔记本热了会变慢。
- 测速时不要同时跑两个用 GPU 的程序。
- 模型文件和请求都不可信，用之前先检查大小和形状。
- 不支持的东西要报错，不能悄悄忽略。
- 修 bug 要带一个不修就会失败的测试。
- 运行 `goc fmt ./...` 和 `goc vet ./...`。

## Pull request

一个 PR 只做一件事，提交信息写清楚为什么要改。文档要同时改两种语言：默认英文（`X.md`），中文是 `X.zh.md`。提交贡献即同意以 [MIT 许可证](LICENSE)授权。
