"""Standalone reference entry points must override the NVIDIA image's TF32 policy."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_precision import configure_reference_precision  # noqa: E402


def test_reference_precision_disables_and_records_tf32():
    original = torch.get_float32_matmul_precision()
    original_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        assert configure_reference_precision() == {
            "matmul_precision": "highest", "torch_matmul_tf32": False, "cudnn_tf32": False}
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.set_float32_matmul_precision(original)
        torch.backends.cudnn.allow_tf32 = original_cudnn
