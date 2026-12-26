# Contributing

> **Language**: English | [中文](CONTRIBUTING.zh.md)

Issues and pull requests are welcome, in English or Chinese. For a larger change, please open an issue first. The [design](docs/design.md) explains how the engine works. Reports from Apple chips other than the M5 are especially useful.

## Building and testing

You need what the [README](README.md#building) lists, and Python 3.9 or later.

```bash
scripts/check.sh                              # everything CI runs
goc test -v -run AgainstPlain ./engine        # one test
```

`TestAgainstPlain` evaluates a small random model on the GPU and compares it with a slow, obvious evaluation. The virtual machines of CI may lack a GPU that can run the kernels; the test is skipped there. So **run `scripts/check.sh` on a real Mac** before a pull request that touches the engine.

CI has no real models either. If you change kernels, the cache or speculation, also try a real one and say so in the pull request:

```bash
python3 tools/servetest.py http://127.0.0.1:8080       # with goc-infer serve running
tools/versus.sh model.gguf                             # speed against llama-bench
```

The other tools are listed in [speed and accuracy](docs/benchmarks.md#reproducing).

## Rules of the code

- Accuracy before speed. A faster kernel must not be further from the reference.
- Measure by turns with what you compare to: a laptop slows down as it warms up.
- Never run two programs on the GPU at once while measuring.
- Model files and requests are untrusted: check sizes and shapes before using them.
- What is not supported is an error, never ignored in silence.
- Fix a bug with a test that fails without the fix.
- Run `goc fmt ./...` and `goc vet ./...`.

## Pull requests

Keep each to one subject, and say in the commit message why the change is needed. Change both languages of a document; English is the default (`X.md`), Chinese is `X.zh.md`. By contributing you agree that your work is under the [MIT license](LICENSE).
