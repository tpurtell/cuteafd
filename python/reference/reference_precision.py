"""CUDA policy for standalone oracles, including F32 operations in BF16 models."""


def configure_reference_precision():
    """Disable TF32 even outside cuteafd-dev and record the effective settings."""
    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    return {"matmul_precision": torch.get_float32_matmul_precision(),
            "torch_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32}
