# Design

> **Language**: English | [中文](design.zh.md)

Everything but the arithmetic is goc: loading, tokenizing, scheduling, speculative decoding and reading from the SSD. The kernels are Metal. A thin layer of Objective-C (`metal/gm_darwin.m`) passes scalars, bytes and handles to Metal and decides nothing.

## Packages

| Package | What it does |
|---|---|
| `gguf` | reads and writes GGUF files; a model is mapped, not copied |
| `metal` | buffers, kernels and command buffers |
| `engine` | the models, their kernels, the cache, sampling, speculation, streaming from the SSD, vision encoders |
| `token` | tokenizer, chat templates, tool calls |
| `picture` | decodes and scales pictures |
| `chat` | conversations on top of the engine |
| `serve` | the HTTP server |
| `ollama` | converts models that Ollama has downloaded |

## Techniques

- **Matrix products**: one to four rows use matrix-vector kernels that decode the weights once. More rows use the neural accelerators of the M5 (`matmul2d`), with the input as half floats; that saves power, which on a fanless machine means speed.
- **Speculative decoding**: every step measures what each number of rows costs. The draft's confidence, calibrated to a probability, then picks the length with the most expected tokens per second. Drafting pauses while it does not pay.
- **Qwen4**: the n-gram table (14 GB) stays in the mapped file and is looked up by the CPU while the GPU is busy. The state of linear attention cannot go back, so guessed tokens are evaluated on the side and written to the state only once they hold.
- **Conversations**: the cache is compared by token and picture, and only what differs is computed. Logits with and without the cache are within a KL divergence of 3e-5, the same as the rounding of another batch size. Where two words are almost equally likely, a reply can therefore differ.
- **Tool calls**: written after Qwen4's own template, with the same text as llama.cpp renders. Thoughts go to the client in the `reasoning` items of Responses and come back with the next request, so the model sees what it thought earlier in a task. The state after the system prompt is kept, so a new conversation starts from there.
- **Mixture of experts**: the GPU picks the experts itself and sorts the tokens by expert before multiplying. When `-mem` is too small for all, the most recently used experts stay in memory and each layer reads only those it lacks.
- **SSD**, without experts: the layers that fit stay in memory. The others are spread evenly and take turns in three buffers. Threads read ahead in a loop, past the system's cache, and get a buffer back as soon as the GPU is done with its layer. Reading takes most of the time, so checking a few more guesses is almost free.
- **Sampling**: the steps and their order are llama.cpp's. The random numbers depend only on the seed and the position, so a seed gives the same text with and without a draft model.
