"""Scoped Gaussian perturbation to input embeddings for the noise baseline."""

import torch

_generator = None


class Perturbation:
    def __init__(self, generator):
        self.generator = generator

    def __enter__(self):
        global _generator
        if _generator is not None:
            raise RuntimeError("Nested embedding perturbation")
        _generator = self.generator

    def __exit__(self, *_):
        global _generator
        _generator = None


def perturb(embedding):
    if _generator is None:
        return embedding
    shift = torch.randn(
        embedding.shape,
        device=embedding.device,
        dtype=torch.float32,
        generator=_generator,
    )
    return (embedding.float() + 0.001 * shift).to(embedding.dtype)
