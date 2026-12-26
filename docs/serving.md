# Server

> **Language**: English | [中文](serving.zh.md)

`goc-infer serve` offers a model over HTTP the way OpenAI's API does. The base URL is `http://127.0.0.1:8080/v1` unless `-addr` says otherwise.

```bash
./bin/goc-infer serve qwen4.gguf -vision qwen4-vision.gguf
```

## Endpoints

| Path | Notes |
|---|---|
| `POST /v1/chat/completions` | streaming or not; the model's thoughts are in `reasoning_content` |
| `POST /v1/responses` | streaming or not; nothing is stored, so send the whole conversation each time |
| `POST /v1/completions` | streaming or not; plain continuation of a text |
| `GET /v1/models` | the one model that is loaded |
| `GET /health` | |

- **Thinking**: `reasoning_effort` sets how much the model thinks (`reasoning.effort` in Responses).
- **Pictures**: PNG, JPEG and GIF inside `data:` URLs only. The server never downloads a URL for a client, because that could be used to reach a private network.
- **Queue**: requests are answered one after another; up to 32 wait. The part a request shares with an earlier one is not computed again.
- **Hanging up**: a streamed reply stops at once when the client disconnects. One that is not streamed is computed to the end.
- **Sampling**: the values the model recommends, unless a flag or the request says otherwise.

## Tool calls

Only Qwen4 can call tools, through `chat/completions` and `responses`, several at a time if it likes.

- `tool_choice` may be `auto` or `none`; a call cannot be forced.
- Tools the server would have to run itself, such as `web_search`, do not exist here. They are left out and the model does not hear of them.

## Not supported

`logprobs`, `response_format`, `n` above 1 and `previous_response_id`. A request that has one of them gets an error; nothing is ignored in silence but the tools named above.

## Access

Only this computer can connect by default, and requests from web pages of other sites are refused. To listen on another address, set an API key in the environment variable `GOC_INFER_API_KEY`; the server does not start without one. See [Security](../SECURITY.md).

## Codex

Codex can work with a local Qwen4. Its opening prompt takes about 8,400 tokens, so give the server a larger context:

```bash
./bin/goc-infer serve qwen4.gguf -vision qwen4-vision.gguf -ctx 65536
```

Add the provider to `~/.codex/config.toml`:

```toml
[model_providers.goc-infer]
name = "goc-infer"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
stream_idle_timeout_ms = 600000
```

Create `~/.codex/local.config.toml`, which leaves your usual settings alone:

```toml
model = "qwen4"
model_provider = "goc-infer"
model_context_window = 65536
web_search = "disabled"
```

```bash
codex -p local
```

The first request takes about 14 seconds on an M5 MacBook Air, for the opening prompt. Later steps only compute what is new, and a new session reuses the opening (about 1.6 seconds). Codex warns that it does not know the model (`Model metadata not found`); that does no harm.

Tried with Codex 0.177.4, once each, all successful:

| Task | Time |
|---|---:|
| Fix a Python module with two bugs | 30 s |
| Write a `wc` command and 13 tests from nothing | 2 min 41 s |
| Add two commands, storage and tests to a small Go project | under 2 min |

Larger projects and very long sessions have not been tried.
