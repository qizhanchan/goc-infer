# 安全

> **Language**: [English](SECURITY.md) | 中文

## 报告漏洞

请不要开公开的 issue。在仓库的 [Security 页](https://github.com/qizhanchan/goc-infer/security/advisories/new)点 **Report a vulnerability**，写明提交号、复现方法和影响。

goc-infer 处于实验阶段，只在 `main` 上修复。

## 安全边界

- 服务默认只监听本机。这时本机的任何程序都能使用它，其他网站的网页不能。
- 监听别的地址必须设密钥（`GOC_INFER_API_KEY`）。只有一个密钥，也没有按客户端限流。
- 不加密，请使用 TLS 代理或专用网络。
- 服务不会下载请求里的网址，也不会执行工具调用。模型要求的操作由客户端决定是否执行，请留意你给编程助手的权限。
- 模型文件打开时会做检查，但仍然只应使用可信来源的文件。
