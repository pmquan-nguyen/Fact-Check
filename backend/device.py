"""Pick the torch device and dtype once for every model.

DEVICE=auto|mps|cpu   (default auto: mps on Apple Silicon, else cpu)
"""
import os

import torch


def get_device() -> torch.device:
    want = os.getenv("DEVICE", "auto").lower()
    if want == "cpu":
        return torch.device("cpu")
    if want in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if want == "mps":
        raise RuntimeError("DEVICE=mps but torch.backends.mps.is_available() is False")
    return torch.device("cpu")


def get_dtype(device: torch.device, prefer_half: bool = True) -> torch.dtype:
    """fp16 on mps halves memory (spec); cpu stays fp32."""
    if device.type == "mps" and prefer_half:
        return torch.float16
    return torch.float32


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
