"""Memory accounting for GLM Flash and Qwen4's BF16 SwiGLU expert pipeline."""
from .. import encode


def bf16_swiglu_bytes(width, intermediate, *, workers, group_size, chunk_rows):
    # GatherBuffers and _Workspace: FP32 gather, BF16 native gather, inputs and outputs
    # (whose combined width * 4 bytes also back stage-0 FP32 scaled_in),
    # BF16 fused (whose leading rows * 4 bytes also back FP32 gamma_sqrt) and activated rows,
    # FP32 scaled rows (GatherBuffers.ones +4 B/row is added in group_bytes).
    row_bytes = width * (4 + 2 + 2 + 2) + intermediate * (4 + 2 + 4)
    owners = encode.group_bytes(width, intermediate, workers=workers, group_size=group_size,
                                chunk_rows=chunk_rows, row_bytes=row_bytes)
    # As in Ling, budget one full gate/up encode in flight. Each slot already has
    # 16 matrices in group_bytes. The measured peaks do not scale as simultaneous
    # full batches across all slots (#1012).
    stage = min(encode.EXPERT_BATCH, 2 * group_size)
    owners["workspace"] += encode.batch_bytes(width, intermediate, max(0, stage - 16))
    # Each slot and the committer replace _gate_up with torch.cat while the old pair is live.
    pair = 2 * width * intermediate * 2
    owners["gate_up"] = (workers + 1) * 2 * pair
    return owners
