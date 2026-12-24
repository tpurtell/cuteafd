use super::live::{check, error, reference, Mistake, Rows, LIMIT};
use super::*;
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};

/// The error limit of the card tests lies far below what each wiring mistake gives, and rows and values fit FP16.
#[test]
fn the_reference_of_the_card_tests_tells_mistakes_from_rounding() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let rows = Rows::new(3, 0);
    let right = reference(dir.path(), 26, &rows, None)?;
    assert!(right.iter().all(|v| v.abs() < 60_000.0));
    assert_eq!(error(&right, &right), 0.0);
    check("itself", &right, &right)?;
    for mistake in [Mistake::OtherLayer, Mistake::GateForUp, Mistake::ShiftedWeights, Mistake::HalfTheColumns, Mistake::FirstHalfTwice] {
        let wrong = reference(dir.path(), 26, &rows, Some(mistake))?;
        assert!(error(&wrong, &right) > 10.0 * LIMIT, "{mistake:?}: {}", error(&wrong, &right));
        assert!(check("", &wrong, &right).is_err());
    }
    assert!(check("", &vec![f32::NAN; right.len()], &right).is_err());
    Ok(())
}

/// The live package opens like any other, and its live experts hold the codes and signs the reference is computed from.
#[test]
fn the_live_package_holds_the_codes_of_the_reference() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record};
    use std::os::unix::fs::FileExt;
    let dir = tempfile::tempdir()?;
    testing::write_live(dir.path(), &[26]);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    Catalog::open(&view)?.routed_programs(&view)?;
    let file = std::fs::File::open(dir.path().join("model.safetensors"))?;
    let mut length = [0; 8];
    file.read_exact_at(&mut length, 0)?;
    let mut header = vec![0; u64::from_le_bytes(length) as usize];
    file.read_exact_at(&mut header, 8)?;
    let data = 8 + header.len() as u64;
    let header: serde_json::Value = serde_json::from_slice(&header)?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join(cuteafd_loader_io::formats::fitq2::MANIFEST))?)?;
    let stored = |tensor: &str, field: &str| -> anyhow::Result<Vec<u8>> {
        let part = manifest["tensors"][tensor]["parts"][field].as_str().unwrap();
        let offset = |at: usize| header[part]["data_offsets"][at].as_u64().unwrap();
        let mut bytes = vec![0; (offset(1) - offset(0)) as usize];
        file.read_exact_at(&mut bytes, data + offset(0))?;
        Ok(bytes)
    };
    for (operand, name, shape) in [(Operand::Gate, "gate_proj", [2048, 6144]), (Operand::Up, "up_proj", [2048, 6144]),
        (Operand::Down, "down_proj", [6144, 2048])] {
        for expert in [37, 38, 90] {
            let tensor = format!("model.language_model.layers.26.mlp.experts.{expert}.{name}.weight");
            for part in linear_record(live::code(expert), shape, [128, 128], "", live::seed(26, expert, operand)).1 {
                let stored = stored(&tensor, part.0)?;
                if expert == 38 { assert!(stored.iter().all(|&b| b == 0), "{tensor} {}", part.0); }
                else { assert!(stored == part.3, "{tensor} {}", part.0); }
            }
        }
        let signs = signs_record(shape[1], 128, live::sign_seed(26, shape[1])).1.remove(0);
        assert!(stored(&format!("L26.in.experts.k{}", shape[1]), signs.0)? == signs.3);
    }
    Ok(())
}
