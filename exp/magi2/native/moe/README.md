# Experimental MAGI-2 routed experts

This is the isolated Chunk 1A implementation. It needs the sibling MAGI-2 workspace and magi2-core from Chunk 1B. Include crates/magi2-transport and crates/magi2-afd-worker as members there. All examples below run from exp/magi2 in the appropriate build or hardware job. No production build script, runtime registry, or model path selects this code.

## Build and check

Use a CUDA toolkit with SM120a and SM121a support and a CUTLASS tree containing include/cute/tensor.hpp. Supply a private output directory. On the second host architecture run the same exporter with --host-only against a copy of that export. It adds the matching driver DSO. Keep the cubins, drivers and MAGI2_PROGRAMS.json together. The manifest records SHA-256 per binary, preserves unrelated top-level programs and is trusted input.

    python3 tools/export_moe.py --cutlass "$CUTLASS" --out "$MAGI2_AOT"
    cargo test -p magi2-transport
    cargo build --release --bin cuteafd-magi2-worker
    python3 tools/oracle_moe.py --rba "$RBA" --bf16 "$SANDAI" \
      --captures "$SPLIT_SAFETENSORS" --programs "$MAGI2_AOT"

The CUDA Torch oracle needs safetensors and genuine post-split BF16 activations named split.2, split.19 and split.37 with shape [T,16,512], T >= 129. Capture before the remote pack. Run separately on both architectures. The suite checks heads 0, 1 and 15 by default and accepts --heads. Each size uses captured data and a repeat of its first row, hitting 248 empty experts in the skew case. The gate requires stable repeats, valid task counts, sorted distinct selections, at least 99.9% top-eight overlap and cosine >= 0.9998 to independently emulated W4A4. BF16 and W4A16 errors are diagnostics. Omitting --bf16 or --programs produces a partial diagnostic only.

The scale comparison holds checkpoint bytes, FP32 math and BF16 projection boundaries fixed. One arm uses the native row maximum divided by 2688 and fixed hidden multiplier 1/32. The other uses a two-head tensor-wide power-of-two gain with an E4M3 scale floor of 1/64. This independently tests the gain rule from [FlashInfer 5faa8cd](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/flashinfer/fused_moe/multi_head_latent_moe/_nvfp4.py#L174-L228). It does not reproduce that implementation's weight search, interleaving, approximate sigmoid or [device restrictions](https://github.com/flashinfer-ai/flashinfer/blob/5faa8cd5045ca6ba7f0dc0949797a492153a2f17/flashinfer/fused_moe/multi_head_latent_moe/api.py#L92-L112). Warp lane ordering follows the [existing b12x contract](https://github.com/tpurtell/sparkinfer-glmrt/blob/357f945a53029358c7c3730e0199d8b7b3acd259/b12x/_lib/intrinsics.py#L4400-L4449). The native kernel consumes RBA gate rows before up rows, with matching scales, and never expands resident weights.

## Session and integration

Each process serves one agreed finite trajectory. Use a new nonzero session ID for every attempt. Set valid_tokens from the exact packed request. For example, a JSON file for one RTX and four Spark owners could contain

    {"session":7201,"request_id":41,"valid_tokens":57000,"steps":16,
     "wave_rows":8192,"rtx_count":1,"spark_count":4,"heads_rtx":0}

Start one process per owner on trusted, isolated RoCE v2 interfaces. Bind one address per nonempty RTX origin in rank order. With SP2, connect the two origins concurrently in the same owner order. Separate rail addresses are optional.

    cuteafd-magi2-worker --native "$NATIVE_DSO" --programs "$MAGI2_AOT" \
      --checkpoint "$RBA" --session "$SESSION_JSON" --owner "$INDEX" \
      --listen "$ROCE_BIND" --load auto

The checkpoint must be accessible through the mount for header verification and range planning. Each worker owns one complete independent SparkNest group for its packed image. Auto retries that entire image on the mount after a failed push. Required push fails closed. Compare --load mount --audit-arena and --load push --audit-arena SHA-256 values during qualification. Readback is disabled by default.

On RTX, hash the JSON serialization of magi2_core::validate_checkpoint_dir(path,false)?.validated_shards with SHA-256 as lowercase hex. Pass the digest to Session::plan, then use Driver::open_link for an all-remote rank or Driver::open for admitted local compute. Connect one Client per Spark. The coordinator should check next_request() against the current step, layer and origin slice. send_split consumes a ready [rank_rows,16,512] BF16 GPU allocation. receive_merged restores the assigned global heads at the matching row offsets in a separate GPU allocation. Up to three waves may be pending per link. The rank must join every owner before applying its merge projection. Finish the clients in owner order. For local work pass real device spans and head records to Driver::execute. The host-vector reference adapter needs a separate device integration at the coordinator.

The 64-byte header and 16-byte device trailer use magi2-core's wire layout. Sequence numbers start at zero and increase once per nonempty link frame across all layers and steps. Every failure terminates that session. Drop all clients on a failed rank. The endpoint owns MRs through quiescence and aborts the process if safe teardown cannot be established. The initial implementation uses blocking CQ waits and ordered CUDA fences at slot boundaries. Fully overlapped scheduling, cross-RTX local-head dispatch and network fault qualification remain separate work. Hardware throughput and fidelity require real-device measurements.
