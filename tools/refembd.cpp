// refembd text.gguf mmproj.gguf picture.ppm out.bin gpu(0|1): llama.cpp's embeddings of a picture (binary PPM)
#include "llama.h"
#include "mtmd.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
const int width = getenv("WIDTH") ? atoi(getenv("WIDTH")) : 6656; // Muse Glimmer's: a model loaded for its vocabulary does not know
int main(int c, char** v) {
  auto quiet = [](ggml_log_level l, const char* t, void*) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); };
  llama_log_set(quiet, nullptr); mtmd_log_set(quiet, nullptr);
  ggml_backend_load_all(); llama_backend_init();
  auto mp = llama_model_default_params(); mp.vocab_only = true; mp.n_gpu_layers = 0;
  auto* m = llama_model_load_from_file(v[1], mp); if (!m) return 1;
  auto p = mtmd_context_params_default(); p.use_gpu = atoi(v[5]); p.n_threads = 8; p.warmup = false;
  auto* x = mtmd_init_from_file(v[2], m, p); if (!x) return 2;
  FILE* f = fopen(v[3], "rb"); int w, h; if (fscanf(f, "P6 %d %d 255", &w, &h) != 2) return 3; fgetc(f);
  std::vector<unsigned char> d(size_t(w) * h * 3); if (fread(d.data(), 1, d.size(), f) != d.size()) return 3; fclose(f);
  auto* b = mtmd_bitmap_init(w, h, d.data()); const mtmd_bitmap* bs[] = {b};
  auto* ch = mtmd_input_chunks_init(); mtmd_input_text t{}; t.text = mtmd_get_marker(x); t.text_len = strlen(t.text); t.add_special = false; t.parse_special = true;
  if (mtmd_tokenize(x, ch, &t, bs, 1)) return 4;
  for (size_t i = 0; i < mtmd_input_chunks_size(ch); i++) {
    auto* k = mtmd_input_chunks_get(ch, i); if (mtmd_input_chunk_get_type(k) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
    size_t n = mtmd_input_chunk_get_n_tokens(k);
    for (int r = 0; r < (atoi(v[5]) ? 3 : 1); r++) {
      auto t0 = std::chrono::steady_clock::now(); if (mtmd_encode_chunk(x, k)) return 5;
      float* e = mtmd_get_output_embd(x);
      printf("%zu tokens, %.0f ms\n", n, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      if (!r) { FILE* o = fopen(v[4], "wb"); fwrite(e, 4, n * width, o); fclose(o); }
    }
  }
  mtmd_free(x); llama_model_free(m);
}
