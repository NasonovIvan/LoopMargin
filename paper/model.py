"""Static BF16 checkpoints. Native recurrent Ouro and a deliberately repeated Qwen3 block."""
import hashlib, os, json, struct
from pathlib import Path
import torch
from noise import perturb
from torch.nn import functional as F

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(16<<20),b''):h.update(b)
    return h.hexdigest()
def load(files,device):
    w={}
    for file in files:
        with file.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]
            assert 0<n<2**26
            m=json.loads(f.read(n))
        raw=torch.from_file(str(file),size=file.stat().st_size//2,dtype=torch.bfloat16)
        assert max(r['data_offsets'][1] for k,r in m.items() if k!='__metadata__')+8+n==file.stat().st_size
        for k,r in m.items():
            if k=='__metadata__':continue
            assert k not in w and r['dtype']=='BF16',(k,r['dtype'])
            a,b=r['data_offsets']
            w[k]=raw[(8+n+a)//2:(8+n+b)//2].reshape(r['shape']).to(device)
    return w

class Model:
    def __init__(self,tag,w):
        self.tag=tag;self.w=w;self.ouro=tag in ('ouro','ouro26')
        self.head=w['lm_head.weight'];self.device=self.head.device;self.width=self.head.shape[-1]
        self.last=47 if tag=="ouro26" else 23
        self.D=4 if self.ouro else 1
        self.start=0 if self.ouro else 24
        self.h=self.width//128
        self.kv=self.h if self.ouro else 8
        self.total=self.last+1
        if not self.ouro:
            self.total = {"qwen8":36,"qwen14":40}[tag]
            self.last = self.total-5
            self.start = self.last-7
        self.layers=[{k[len(f'model.layers.{i}.'):-7]:v for k,v in w.items() if k.startswith(f'model.layers.{i}.') and k.endswith('.weight')} for i in range(self.total)]
        assert all(len(v)>=9 for v in self.layers)
        theta=torch.arange(1024,device=self.device)[:,None]*1e6**(-torch.arange(0,128,2,device=self.device)/128.)
        th=torch.cat((theta,theta),-1)
        self.cs=th.cos().to(self.head.dtype); self.sn=th.sin().to(self.head.dtype)
    def norm(self,x,w):return F.rms_norm(x,(x.shape[-1],),w,1e-6)
    def read(self,x):return self.norm(x,self.w['model.norm.weight'])
    def layer(self,x,i,p=None):
        w=self.layers[i];b,l,h=x.shape;u=self.norm(x,w['input_layernorm'])
        def proj(n):
            z=F.linear(u,w['self_attn.'+n+'_proj']).view(b,l,-1,128).transpose(1,2)
            if n=='v':return z
            if not self.ouro:z=self.norm(z,w['self_attn.'+n+'_norm'])
            a,c=z.chunk(2,-1)
            return z*self.cs[:l]+torch.cat((-c,a),-1)*self.sn[:l]
        q,k,v=[proj(n) for n in 'qkv']
        if self.h!=self.kv:
            k=k.repeat_interleave(self.h//self.kv,1);v=v.repeat_interleave(self.h//self.kv,1)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,l,h)
        y=F.linear(z,w['self_attn.o_proj'])
        if p is not None:y=y+((z.float()@p[0])@p[1]).to(y.dtype)
        x=x+(self.norm(y,w['input_layernorm_2']) if self.ouro else y)
        if i==self.last and getattr(self,'capture',None) is not None:self.capture(x)
        u=self.norm(x,w['post_attention_layernorm'])
        y=F.linear(F.silu(F.linear(u,w['mlp.gate_proj']))*F.linear(u,w['mlp.up_proj']),w['mlp.down_proj'])
        return x+(self.norm(y,w['post_attention_layernorm_2']) if self.ouro else y)
    def prepare(self,ids):
        x=perturb(self.w['model.embed_tokens.weight'][ids])
        for i in range(self.last):x=self.layer(x,i)
        return x
    def steps(self,prepared,p,max_d):
        x=prepared
        for d in range(1,max_d+1):
            if d>1:
                for i in range(self.start,self.last):x=self.layer(x,i)
            x=self.layer(x,self.last,p)
            if self.ouro:
                x=self.read(x);yield x
            else:
                y=x
                for i in range(self.last+1,self.total):y=self.layer(y,i)
                yield self.read(y)
