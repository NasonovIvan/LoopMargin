"""Configured once at startup, before importing a study."""

import time
import torch

DEVICE = "cpu"
ROOT = OUT = SEAL = MODEL_HASH = None
EXTRA = ("small", "loopt", "loopq", "llama", "olmo", "parsmall")


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
