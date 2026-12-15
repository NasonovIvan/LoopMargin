"""Token-level diagnostics calculated before reductions. No whole-vocabulary traces on disk."""

import torch, variants


def summary(batch, z, derivative=False):
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite logits in depth stress test")
    errors = (z.argmax(-1) != batch.y).int().tolist()
    gap = variants.gap(z, batch.y).float() if derivative else None

    def grad(g):
        softmin = -0.5 * (torch.logsumexp(-2 * g, 0) - g.new_tensor(len(g)).log())
        return 0.25 / 8 * torch.sigmoid(softmin + 1) * torch.softmax(-2 * g, dim=0)

    pos = 0
    bad = []
    w = []
    for i, n in enumerate(batch.count.tolist()):
        seq = errors[pos : pos + n]
        # Exactly recoverable after k true tokens iff last erroneous index < k.
        ix = [j for j, v in enumerate(seq) if v]
        bad.append([ix[0], ix[-1]] if ix else [-1, -1])
        if i < 8 and derivative:
            w.append(grad(gap[pos : pos + n]).tolist())
        pos += n
    return dict(errors=bad, gradient=w)
