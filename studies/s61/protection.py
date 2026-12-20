"""Two-exit edit control. No predictions from hidden exits, U or utility examples."""
import torch
from torch.nn import functional as F
from prior_objectives import robust, sim, margin_term

METHODS = ('protect', 'envelope', 'combined')


def gap(logits, targets):
    scores, ids = logits.topk(2, dim=-1)
    other = torch.where(ids[:,0] == targets, scores[:,1], scores[:,0])
    return logits.gather(1, targets[:,None]).squeeze(1) - other


def envelope(gaps):
    # For each token, max of the line through m(d),m(d+2) over [d-1,d+3].
    # Freeze the extrapolation radius to avoid rewarding a rise at the lower end.
    return gaps.amax(0) + .5 * (gaps[0]-gaps[1]).detach().abs()


def common_token_loss(gaps, rows):
    # Must block the same token across exits. A smooth min within each name.
    x = -envelope(gaps)/.5
    peaks = x.new_full((8,), -torch.inf).scatter_reduce_(
        0, rows, x.detach(), reduce='amax', include_self=True)
    total = x.new_zeros(8).scatter_add(0,rows,(x-peaks[rows]).exp())
    n = x.new_zeros(8).scatter_add(0,rows,torch.ones_like(x))
    return F.softplus(1.-.5*(peaks+total.log()-n.log())).mean()


def controller(now, ref, rows):
    # Guard only names correct on both training exits at the common write.
    missed = ref.new_zeros(8).scatter_add(0, rows, (ref.amin(0)<=0).float())
    active = (missed==0)
    reserve = .5*ref.clamp(0,2.)
    deficit = (reserve-now).relu()
    # Strongest token failure within each protected name, across both exits.
    per_name = now.new_zeros(8).scatter_reduce(0,rows,deficit.amax(0),reduce='amax')
    debt = per_name * active.float()
    peak = debt.detach().max()
    # Change F pressure only. R repair remains active even when F slows down.
    strength = .2 + .8/(1.+4.*peak)
    repair = F.smooth_l1_loss(debt,torch.zeros_like(debt),reduction='sum',beta=.5)/active.sum().clamp_min(1)
    return strength, repair, peak, active.sum()


def edit(mode, stack, ces, batch, nf, nr, ref_gap, base_refs, written_refs):
    assert mode in METHODS
    gaps = torch.stack([gap(z[:nr],batch.y[:nr]) for z in stack])
    protect = mode in ('protect','combined')
    strength, repair, peak, count = controller(gaps[:,nf:],ref_gap,batch.rows[nf:nr]-8)
    if not protect:
        strength = torch.ones_like(strength)
        repair = torch.zeros_like(repair)
    deletion = torch.stack([robust(sim(ce[:8])) for ce in ces]).mean()
    if mode in ('envelope','combined'):
        penalty = common_token_loss(gaps[:,:nf],batch.rows[:nf])
    else:
        penalty = torch.stack([margin_term(z[:nf],batch.y[:nf],batch.rows[:nf],8) for z in stack]).mean()
    fidelity = torch.stack([ce[8:16].mean()+batch.kl(z,w)[8:16].mean()+2*batch.kl(z,b)[16:].mean()
                            for z,ce,w,b in zip(stack,ces,written_refs,base_refs,strict=True)]).mean()
    loss = strength*(deletion+.25*penalty)+fidelity+repair
    trace = torch.stack([strength,peak,repair,count.float(),penalty]).detach()
    return loss, trace
