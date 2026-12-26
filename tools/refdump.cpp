// refdump model.gguf tokens.txt out.bin [ngl] : writes n_tok*n_vocab float32 logits from llama.cpp
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <string>
#include <iterator>
int main(int c,char**v){
  llama_log_set([](ggml_log_level l,const char*t,void*){ if(l>=GGML_LOG_LEVEL_ERROR) fputs(t,stderr);},nullptr);
  llama_backend_init();
  auto mp=llama_model_default_params(); mp.n_gpu_layers=c>4?atoi(v[4]):99;
  static ggml_backend_dev_t none[]={nullptr}; if(!mp.n_gpu_layers) mp.devices=none;
  mp.vocab_only=std::string(v[2])=="-t";
  auto*m=llama_model_load_from_file(v[1],mp); if(!m) return 1;
  auto*vo=llama_model_get_vocab(m);
  std::vector<llama_token> t;
  if(std::string(v[2])=="-t"){ // refdump model -t text.txt out.tok
    std::ifstream f(v[3],std::ios::binary); std::string s((std::istreambuf_iterator<char>(f)),{});
    t.resize(s.size()+8); int n=llama_tokenize(vo,s.data(),s.size(),t.data(),t.size(),false,true);
    std::ofstream o(v[4]); for(int i=0;i<n;i++) o<<t[i]<<"\n";
    llama_model_free(m); return 0; }
  std::ifstream f(v[2]); int x; while(f>>x) t.push_back(x);
  auto cp=llama_context_default_params(); cp.n_ctx=t.size()+8; const char*ub=getenv("UB"); const size_t B=ub?atoi(ub):512; cp.n_batch=cp.n_ubatch=B; // tokens at once
  if(!mp.n_gpu_layers) cp.op_offload=cp.offload_kqv=false;
  auto*ctx=llama_init_from_model(m,cp); if(!ctx) return 1;
  int nv=llama_vocab_n_tokens(vo); FILE*o=fopen(v[3],"wb");
  for(size_t p=0;p<t.size();p+=B){
    int n=std::min<size_t>(B,t.size()-p); auto b=llama_batch_init(n,0,1); b.n_tokens=n;
    for(int i=0;i<n;i++){b.token[i]=t[p+i];b.pos[i]=p+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=1;}
    if(llama_decode(ctx,b)) return 2;
    for(int i=0;i<n;i++) fwrite(llama_get_logits_ith(ctx,i),4,nv,o);
  }
  fclose(o); llama_free(ctx); llama_model_free(m); printf("%zu tokens, vocab %d\n",t.size(),nv);
}
