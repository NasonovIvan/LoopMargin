"""Frozen per-answer convex mixtures of the two S67 penalties."""
import torch
from torch.nn import functional as F
import variants
"""Frozen on the forget training set only. Columns are complete answer profiles."""
import random
import torch
STATIC={'fixed25':.25,'fixed375':.375,'fixed50':.5,'fixed75':.75}
DYNAMIC=('depth','matched','flat','shuffle')
MODES=tuple(STATIC)+DYNAMIC

def depth_gate(hit):
    hi=hit.amax(0)
    return (1-hit.amin(0))*hit/hi.clamp_min(1e-8)

def permute(seed,i):
    rng=random.Random(seed*1009+i)
    order=list(range(8))
    while any(j==k for j,k in enumerate(order)):
        rng.shuffle(order)
    return order

def transform(w,mode,seed):
    # batch, exit, answer
    if mode=='depth':return w
    if mode=='flat':return w.mean(1,keepdim=True).expand_as(w)
    if mode=='matched':return w.mean().expand_as(w)
    if mode=='shuffle':
        return torch.stack([x[:,permute(seed,i)] for i,x in enumerate(w)])
    raise ValueError(mode)

@torch.no_grad()
def prepare(mode,groups,initial,levels,net,device,seed):
    if mode in STATIC:
        return torch.full((len(groups),3,8),STATIC[mode],device=device)
    from memory import Batch
    gates=[]
    for group in groups:
        b=Batch(group,net,device)
        hits=[]
        for d in levels:
            z=b.forward(initial,[d])[0]
            hits.append(b.avg((z.argmax(-1)==b.y).float()))
            del z
        gates.append(depth_gate(torch.stack(hits)))
    w=torch.stack(gates)
    a=transform(w,mode,seed)
    assert a.shape==(25,3,8) and not a.requires_grad
    torch.testing.assert_close(a.mean(),w.mean(),atol=1e-6,rtol=0.)
    return a
def mixed(z,y,rows,w,tau=.5):
    g=variants.gap(z,y)
    x=-g/tau
    peak=x.new_full((8,),-torch.inf).scatter_reduce_(0,rows,x.detach(),reduce='amax',include_self=True)
    total=x.new_zeros(8).scatter_add(0,rows,(x-peak[rows]).exp())
    count=x.new_zeros(8).scatter_add(0,rows,torch.ones_like(x))
    soft=-tau*(peak+total.log()-count.log())
    avg=variants.reduce(g,rows)
    return ((1-w)*F.softplus(1+soft)+w*F.softplus(1+avg)).mean()
def selfcheck():
    from prior_objectives import margin_term
    torch.manual_seed(7601)
    rows=torch.arange(8).repeat_interleave(torch.arange(1,9))
    y=torch.arange(len(rows))%11
    z=torch.randn(len(rows),11,requires_grad=True)
    for w in (0.,.25,.375,.5,.75,1.):
        ref=(1-w)*margin_term(z,y,rows,8)+w*variants.penalty('mean',z,y,rows)
        a=mixed(z,y,rows,torch.full((8,),w))
        torch.testing.assert_close(a,ref)
        torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(ref,z)[0])
    h=torch.tensor([[1.,0.,.5],[1.,0.,1.],[1.,0.,.0]])
    torch.testing.assert_close(depth_gate(h),torch.tensor([[0.,0.,.5],[0.,0.,1.],[0.,0.,0.]]))
    w=torch.rand(25,3,8)
    for mode in DYNAMIC:
        x=transform(w,mode,42)
        torch.testing.assert_close(x.mean(),w.mean())
        if mode=='flat':torch.testing.assert_close(x[:,0],w.mean(1))
        if mode=='matched':assert x.unique().numel()==1
        if mode=='shuffle':
            torch.testing.assert_close(x.sort(2).values,w.sort(2).values)
            assert all(j!=k for i in range(25) for j,k in enumerate(permute(42,i)))
    print('ADAPTIVE_CHECK passed: losses, gradients, depth extremes',flush=True)
if __name__=='__main__':selfcheck()
