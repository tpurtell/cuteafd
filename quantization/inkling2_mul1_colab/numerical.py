"""Explicit MUL1-only use of the existing pinned numerical implementation."""
from inkling2 import numerical as native

fork_module = native.fork_module
covariance_accumulator = native.covariance_accumulator


def quantize_projection(weight, raw_hessian, *, bits=6, seed=787, sigma=.025, device="cuda:0"):
    return native.quantize_projection(weight, raw_hessian, bits=bits, seed=seed,
                                       sigma=sigma, device=device, codebook="mul1")


def reconstruct_projection(packed, logical_shape, *, device="cuda:0", dtype=None):
    kwargs = {"device": device, "codebook": "mul1"}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return native.reconstruct_projection(packed, logical_shape, **kwargs)


def validate_projection(packed, logical_shape):
    return native.validate_projection(packed, logical_shape, codebook="mul1")


def __getattr__(name):
    if name in ("ACCUMULATION_CONTRACT", "mxfp8_qdq"):
        return getattr(native, name)
    raise AttributeError(name)
