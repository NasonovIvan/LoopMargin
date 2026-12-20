import torch
from torch.nn import functional as F

class Batch:
    def __init__(self, examples, backend, device):
        _,prep,self.run,self.logits = backend
        seq = [r['x']+r['target_ids'][:-1] for r in examples]
        width = max(map(len,seq))
        ids = torch.tensor([s+[0]*(width-len(s)) for s in seq],device=device)
        self.n = len(seq)
        counts = [len(r['target_ids']) for r in examples]
        self.count = torch.tensor(counts,device=device)
        self.lengths = [len(s) for s in seq]
        self.rows = torch.tensor([i for i,k in enumerate(counts) for _ in range(k)],device=device)
        self.pos = torch.tensor([i for l,k in zip(map(len,seq),counts,strict=True) for i in range(l-k,l)],device=device)
        self.y = torch.tensor([v for r in examples for v in r['target_ids']],device=device)
        self.represented_tokens = len(seq)*width
        with torch.no_grad():
            self.prepared = prep(ids)

    def forward(self, ab, levels):
        h = self.run(self.prepared,self.rows,self.pos,levels,ab)
        return [self.logits(x) for x in h.unbind(1)]

    def avg(self, x):
        return x.new_zeros(self.n).index_add(0,self.rows,x)/self.count

    def ce(self,z):
        return self.avg(F.cross_entropy(z,self.y,reduction='none'))

    def kl(self,z,target):
        token = F.kl_div(z.log_softmax(-1),target,log_target=True,reduction='none').sum(-1)
        return self.avg(token)

    def read(self,z):
        hits = z.argmax(-1)==self.y
        first=self.count.cumsum(0)-self.count
        suffix=hits.clone()
        suffix[first]=True
        return dict(first=hits[first].int().tolist(),suffix=(self.avg(suffix.float())==1).int().tolist(),
                    exact=(self.avg(hits.float())==1).int().tolist(),
                    ce=[round(v,5) for v in self.ce(z).tolist()])


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
