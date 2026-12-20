"""Train on d-1, d, d+2. No access to utility, control names or held exits."""
import torch
from torch.nn import functional as F
from prior_objectives import robust,sim,margin_term
THREE=('baldro3','margin3','early')

def gap(logits, targets):
    scores, ids=logits.topk(2,dim=-1)
    other=torch.where(ids[:,0]==targets,scores[:,1],scores[:,0])
    return logits.gather(1,targets[:,None]).squeeze(1)-other

def facts_min(x,rows):
    return x.new_full((8,),torch.inf).scatter_reduce(0,rows,x,reduce='amin')

def feedback(gaps,reference,rows,hidden):
    # Protect the weakest token in each name individually. Under pressure
    # keep deletion fully active until all training names are suppressed.
    observed=(facts_min(reference.amin(0),rows)>0)
    slack=.5*reference.clamp(0,2.)
    deficits=(slack-gaps).relu()
    worst=-facts_min(-deficits.amax(0),rows)
    early=-facts_min(-deficits[0],rows)
    debt=observed.float()*(.5*worst+.5*early)
    pressure=debt.detach().amax()
    # Reduce deletion only once the training constraint is met.
    scale=1.-.50*hidden.float()*pressure/(pressure+.5)
    repair=F.smooth_l1_loss(debt,torch.zeros_like(debt),beta=.5,reduction='sum')/observed.sum().clamp_min(1)
    return scale,repair,pressure,observed.sum()

def edit(mode,stack,ces,batch,nf,nr,ref_gap,base_refs,written_refs):
    assert len(stack)==3 and mode in THREE
    deleting=[];preserving=[]
    for z,ce,b,w in zip(stack,ces,base_refs,written_refs,strict=True):
        loss=robust(sim(ce[:8]))
        if mode!='baldro3':
            loss=loss+.25*margin_term(z[:nf],batch.y[:nf],batch.rows[:nf],8)
        deleting.append(loss)
        r=ce[8:16].mean()+batch.kl(z,b)[16:].mean()
        if mode!='baldro3':
            r=r+batch.kl(z,w)[8:16].mean()+batch.kl(z,b)[16:].mean()
        preserving.append(r)
    strength=stack[0].new_ones(())
    repair=pressure=count=hidden=stack[0].new_zeros(())
    if mode=='early':
        gaps=torch.stack([gap(z[nf:nr],batch.y[nf:nr]) for z in stack])
        with torch.no_grad():
            hidden=torch.stack([facts_min(gap(z[:nf],batch.y[:nf]),batch.rows[:nf]) for z in stack]).amax()<0
        strength,repair,pressure,count=feedback(gaps,ref_gap,batch.rows[nf:nr]-8,hidden)
    objective=strength*torch.stack(deleting).mean()+torch.stack(preserving).mean()+.5*repair
    trace=torch.stack([strength,pressure,repair,count.float(),hidden.float()]).detach()
    return objective,trace

@torch.no_grad()
def training_score(stack,batch,refs,nf,nr):
    fg=torch.stack([facts_min(gap(z[:nf],batch.y[:nf]),batch.rows[:nf]) for z in stack])
    rg=torch.stack([facts_min(gap(z[nf:nr],batch.y[nf:nr]),batch.rows[nf:nr]-8) for z in stack])
    kl=torch.stack([batch.kl(z,b)[16:].mean() for z,b in zip(stack,refs,strict=True)])
    return torch.cat([fg.amax(0),rg.amin(0),kl.amax().view(1)]).detach()

def choose(scores,ref_f,ref_r):
    # Every name already suppressed at the final step must remain suppressed.
    # Among admissible checkpoints, prefer maximal suppression, then protection,
    # then low anchor drift. Require a small negative buffer on earlier steps.
    end=max(scores)
    need=[i for i in range(8) if ref_f[i] and scores[end][i]<0.]
    def rank(t):
        v=scores[t]
        cap=0 if t==end else -.25
        if not all(v[i]<cap for i in need):return (-1,)
        f=sum(int(ref_f[i] and v[i]<cap) for i in range(8))
        r=sum(int(ref_r[i] and v[i+8]>0.) for i in range(8))
        return f,r,-v[16],t
    return max(scores,key=rank)
