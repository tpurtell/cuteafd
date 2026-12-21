use super::*;
use crate::shared::fitq2_staging::HostArenaSink;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

#[test]
#[ignore = "dev-tier: requires the official BF16 Muse-Glimmer snapshot in GLIMMER_SNAPSHOT"]
fn checkpoint_split_staging() -> Result<()> {
    const K: &str = "model.language_model.layers.0.self_attn.k_proj.weight";
    const O: &str = "model.language_model.layers.0.self_attn.o_proj.weight";
    let path = std::path::PathBuf::from(std::env::var("GLIMMER_SNAPSHOT")?);
    let checkpoint = Checkpoint::open(&path)?;
    let stage_rank = |rank, world| -> Result<HostArenaSink> {
        let mut layout = checkpoint.weights(rank, world)?;
        ensure!(layout.dense.is_empty(), "BF16 checkpoint required");
        layout.slices.retain(|name, _| name == K || name == O);
        layout.arena = WeightArenaLayout::new(
            "glimmer/staging-test",
            layout
                .slices
                .iter()
                .map(|(name, s)| (name.clone(), s.rows.len() * s.columns.len())),
        )?;
        let mut sink = HostArenaSink::new(layout.arena.clone());
        stage(&checkpoint, &layout, &mut sink)?;
        sink.verify_complete()?;
        Ok(sink)
    };
    let full = stage_rank(0, 1)?;
    for rank in 0..2 {
        let shard = stage_rank(rank, 2)?;
        let k = shard.view_bytes(K)?;
        ensure!(
            k.len() == 128 * 6656 * 2
                && k == &full.view_bytes(K)?[rank * k.len()..(rank + 1) * k.len()],
            "rank {rank} K row split"
        );
        let o = shard.view_bytes(O)?;
        ensure!(o.len() == 6656 * 2048 * 2, "rank {rank} O extent");
        for (i, row) in full.view_bytes(O)?.chunks_exact(4096 * 2).enumerate() {
            ensure!(
                o[i * 4096..(i + 1) * 4096] == row[rank * 4096..(rank + 1) * 4096],
                "rank {rank} O column split at row {i}"
            );
        }
    }
    Ok(())
}
