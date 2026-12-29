"""Isolated companion worker for experimental #1605 MAGI-2 482B NVFP4 AFD engine.

Hosts pruned Qwen/Qwen3.5-27B-FP8 (Spark 0) and Wan2.2_VAE / MAGI-2-TurboVAED / EAR_VAE
(Spark 1) over M2CP binary/JSON IPC with zero RTX VRAM tax.
See `exp/magi2/NOTICE` for upstream attributions.
"""

__version__ = "0.1.0"
