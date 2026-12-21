use super::*;
use crate::shared::vision::TowerSpec;
use cuteafd_loader_placement::plan::checkpoint::CoreView;

#[test]
#[ignore = "dev-tier: requires the official Muse-Glimmer snapshot in GLIMMER_SNAPSHOT"]
fn checkpoint_tower_and_markers() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("GLIMMER_SNAPSHOT")?);
    let view = CheckpointView::select(&path, CoreView::Original)?;
    let binding = Binding::from_view(&view, 202048)?;
    let spec = TowerSpec::from_view(&view, 4096)?;
    assert_eq!(spec.processor_from_snapshot(&path)?.max_image_tokens, 4096);
    assert_eq!(spec.native.geometry_reserved, 1);
    assert_eq!(spec.native.output_width, WIDTH as u32);
    assert_eq!(spec.native.weight_bytes, 3_843_691_616);
    assert_eq!(spec.native.blocks.len(), 50);
    assert_eq!(
        spec.native.blocks.iter().filter(|b| b.window == 0).count(),
        13
    );
    assert_eq!(spec.native.norm_eps, 1e-5);
    assert_eq!(spec.native.inv_freq + 24 * 4, spec.native.weight_bytes);
    assert_eq!(binding.image_markers.placeholder, 200092);
    assert_eq!(binding.video, 200091);
    Ok(())
}
