# Security

> **Language**: English | [中文](SECURITY.zh.md)

## Reporting a vulnerability

Please do not open a public issue. Use **Report a vulnerability** on the repository's [Security tab](https://github.com/qizhanchan/goc-infer/security/advisories/new). Say which commit, how to reproduce it and what an attacker gains.

goc-infer is experimental: fixes go to `main` only.

## What to expect of it

- The server listens on this computer only, unless told otherwise. Any program on this computer can then use it, but web pages of other sites cannot.
- On another address it demands an API key (`GOC_INFER_API_KEY`). There is one key and no limit per client.
- Nothing is encrypted. Use a TLS proxy or a private network.
- The server never downloads a URL from a request and never runs a tool call. The client decides whether to run what the model asks for; review what a coding agent may do.
- Model files are checked when they are opened, but take them only from sources you trust.
