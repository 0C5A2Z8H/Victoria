import os
import sys

import pytest
import torch
from torch.nn import functional as F


def test_environment():
    assert sys.version_info[:2] == (3, 11)
    assert tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 7)
    assert torch.version.cuda in {"12.8", "13.0"}


@pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "",
    reason="CUDA explicitly disabled for CPU-only run",
)
def test_cuda_bf16_sdpa():
    assert torch.cuda.is_available()
    assert torch.cuda.get_device_capability() == (12, 0)
    assert torch.cuda.is_bf16_supported(including_emulation=False)
    q = torch.randn(
        1, 2, 16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    assert torch.isfinite(q @ q.transpose(-1, -2)).all()
    F.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
    assert torch.isfinite(q.grad).all()
