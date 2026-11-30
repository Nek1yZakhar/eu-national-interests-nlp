"""CUDA-enforced embedding generator with disk cache (TICKET-05)."""

import torch

from eu_interests.config import AppSettings


def ensure_cuda_available(settings: AppSettings) -> str:
    """Verify NVIDIA CUDA availability when require_cuda is enabled."""
    if settings.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required (REQUIRE_CUDA=true), but torch.cuda.is_available() is False."
        )
    return "cuda" if torch.cuda.is_available() else settings.embedding_device


def run_embedding_pipeline(settings: AppSettings) -> str:
    """Stub for CUDA embedding generation (implemented in TICKET-05)."""
    device = ensure_cuda_available(settings)
    return f"Stub ready (device={device}, model={settings.embedding_model})"
