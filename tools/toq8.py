"""toq8.py in.gguf out.gguf: NVFP4 matrices to Q8_0, streaming. Tests only."""
import sys; import os; sys.path.insert(0, os.environ['LLAMA_CPP'] + '/gguf-py')
import numpy as np, gguf
from gguf import GGMLQuantizationType as Q, GGUFValueType as V
from concurrent.futures import ThreadPoolExecutor
r=gguf.GGUFReader(sys.argv[1]); w=gguf.GGUFWriter(sys.argv[2],'muse-glimmer')
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name=='general.architecture': continue
    t=f.types[0]
    if t==V.ARRAY: w.add_key_value(f.name,f.contents(),V.ARRAY,sub_type=f.types[-1])
    else: w.add_key_value(f.name,f.contents(),t)
S={t.name:t for t in r.tensors}; L=[t for t in r.tensors if not t.name.endswith('.scale')]
C=np.array([0,.5,1,1.5,2,3,4,6],np.float32); C=np.concatenate([C,-C])
E=np.array([ (1+(b&7)/8)*2.0**((b>>3)-7) if b>>3 else (b&7)/8*2.0**-6 for b in range(128)],np.float32)
def conv(t):
    s=float(S[t.name[:-7]+'.scale'].data[0]); b=np.asarray(t.data).view(np.uint8).reshape(-1,36); cols=int(t.shape[0]); out=np.empty(len(b)*2*34,np.uint8)
    def part(i):
        q=b[i:i+(1<<18)]; n=q[:,4:].reshape(-1,4,8); x=np.concatenate([C[n&15],C[n>>4]],-1)*E[q[:,:4]&127][...,None]*s
        x=x.reshape(-1,32); d=np.abs(x).max(1)/127; h=d.astype(np.float16); inv=np.where(d>0,1/np.where(d>0,d,1),0)
        o=np.empty((len(x),34),np.uint8); o[:,:2]=h.view(np.uint8).reshape(-1,2); o[:,2:]=np.round(x*inv[:,None]).astype(np.int8).view(np.uint8); out[i*68:(i+len(q))*68]=o.ravel()
    with ThreadPoolExecutor(6) as p: list(p.map(part,range(0,len(b),1<<18)))
    return out.reshape(int(t.shape[1]),cols//32*34)
for t in L:
    if t.tensor_type.name=='NVFP4':
        c,n=map(int,t.shape); w.add_tensor_info(t.name,(n,c//32*34),np.dtype(np.uint8),c//32*34*n,raw_dtype=Q.Q8_0)
    else: w.add_tensor_info(t.name,t.data.shape,t.data.dtype,t.data.nbytes,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in L: w.write_tensor_data(conv(t) if t.tensor_type.name=='NVFP4' else np.asarray(t.data))
w.close()
