"""Frozen per-answer convex mixtures of the two S67 penalties."""
import torch
from torch.nn import functional as F
import variants
MODES=('fixed50','length','confidence','depth')
def depth_gate(hit):
    # hit has axes [depth, example]. Zero coverage means no extra mean loss.
    hi=hit.amax(0)
    return (1-hit.amin(0))*hit/hi.clamp_min(1e-8)
@torch.no_grad()
def weights(mode,b,initial,levels):
    n=len(levels)
    if mode=='fixed50':return torch.full((n,b.n),.5,device=b.y.device)
    if mode=='length':
        # L=1 gives the identical endpoint losses. Half weight at L=17.
        w=(b.count.float()-1)/(b.count.float()+15)
        return w.expand(n,-1)
    if mode=='confidence':
        z=b.forward(initial,[levels[1]])[0]
        w=1-b.avg(torch.exp(-F.cross_entropy(z,b.y,reduction='none')))
        return w.expand(n,-1)
    if mode=='depth':
        hits=[]
        for d in levels:
            z=b.forward(initial,[d])[0]
            hits.append(b.avg((z.argmax(-1)==b.y).float()))
            del z
        return depth_gate(torch.stack(hits))
    raise ValueError(mode)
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
    for w in (0.,.5,1.):
        ref=(1-w)*margin_term(z,y,rows,8)+w*variants.penalty('mean',z,y,rows)
        a=mixed(z,y,rows,torch.full((8,),w))
        torch.testing.assert_close(a,ref)
        torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(ref,z)[0])
    h=torch.tensor([[1.,0.,.5],[1.,0.,1.],[1.,0.,.0]])
    torch.testing.assert_close(depth_gate(h),torch.tensor([[0.,0.,.5],[0.,0.,1.],[0.,0.,0.]]))
    print('ADAPTIVE_CHECK passed: losses, gradients, depth extremes',flush=True)
if __name__=='__main__':selfcheck()
