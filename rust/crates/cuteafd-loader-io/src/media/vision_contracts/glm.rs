//! The vision tower that GLM-5.3-Flash and GLM-5.4 share. Only the merger's width `out` differs.

/// Every tensor of the tower, by name without `model.visual.`, with its shape.
pub fn tensors(out: usize) -> Vec<(String, Vec<usize>)> {
    let mut tensors = vec![
        ("patch_embed.proj.weight".into(), vec![1024, 3, 2, 14, 14]),
        ("patch_embed.proj.bias".into(), vec![1024]),
    ];
    for layer in 0..24 {
        for (name, shape) in [
            ("attn.qkv.weight", vec![3072, 1024]), ("attn.qkv.bias", vec![3072]),
            ("attn.proj.weight", vec![1024, 1024]), ("attn.proj.bias", vec![1024]),
            ("mlp.gate_proj.weight", vec![4096, 1024]), ("mlp.gate_proj.bias", vec![4096]),
            ("mlp.up_proj.weight", vec![4096, 1024]), ("mlp.up_proj.bias", vec![4096]),
            ("mlp.down_proj.weight", vec![1024, 4096]), ("mlp.down_proj.bias", vec![1024]),
            ("norm1.weight", vec![1024]), ("norm2.weight", vec![1024]),
            ("attn.q_norm.weight", vec![64]), ("attn.k_norm.weight", vec![64]),
        ] { tensors.push((format!("blocks.{layer}.{name}"), shape)); }
    }
    for (name, shape) in [
        ("post_layernorm.weight", vec![1024]), ("downsample.weight", vec![out, 1024, 2, 2]),
        ("downsample.bias", vec![out]), ("merger.proj.weight", vec![out, out]),
        ("merger.post_projection_norm.weight", vec![out]), ("merger.post_projection_norm.bias", vec![out]),
        ("merger.gate_proj.weight", vec![10240, out]), ("merger.up_proj.weight", vec![10240, out]),
        ("merger.down_proj.weight", vec![out, 10240]),
    ] { tensors.push((name.into(), shape)); }
    tensors
}
