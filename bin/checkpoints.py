"""Explicit loading for trusted historical Lightning checkpoints."""
import os
import torch


def load_trusted_state(module, path):
    if os.environ.get("RBPTRACK_TRUST_CHECKPOINT") != "1":
        raise ValueError("Set RBPTRACK_TRUST_CHECKPOINT=1 only for a checkpoint you trust")
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    module.load_state_dict(payload["state_dict"], strict=True)
    del payload
    return module
