//! Physical records of the caches owned by a native golden. Header-only plans use
//! a different label so an unexecuted plan cannot satisfy a paired run.
use serde_json::{json, Value};

/// One actual KV cache in a rank-local bank. The cache index is its layer,
/// shared cache slot, or zero for a single reusable buffer.
pub struct Owner {
    rank: usize,
    bank: &'static str,
    cache: usize,
    split: &'static str,
    record: String,
}

pub fn owner(
    rank: usize,
    bank: &'static str,
    cache: usize,
    split: &'static str,
    record: impl std::fmt::Display,
) -> Owner {
    Owner {
        rank,
        bank,
        cache,
        split,
        record: record.to_string(),
    }
}

pub fn records(target: Vec<Owner>, swa: Vec<Owner>, draft: Vec<Owner>) -> Value {
    manifest("built", target, swa, draft)
}

pub fn planned(target: Vec<Owner>, swa: Vec<Owner>, draft: Vec<Owner>) -> Value {
    manifest("planned", target, swa, draft)
}

fn manifest(source: &str, target: Vec<Owner>, swa: Vec<Owner>, draft: Vec<Owner>) -> Value {
    assert!(!target.is_empty(), "native golden requires a target cache");
    fn group(role: &str, mut owners: Vec<Owner>) -> Value {
        if owners.is_empty() {
            return Value::Null;
        }
        owners.sort_by_key(|o| (o.rank, o.bank, o.cache, o.split));
        assert!(
            owners
                .windows(2)
                .all(|pair| (pair[0].rank, pair[0].bank, pair[0].cache)
                    != (pair[1].rank, pair[1].bank, pair[1].cache)),
            "duplicate native golden cache owner"
        );
        Value::Array(
            owners
                .into_iter()
                .map(|o| {
                    json!({"role":role, "rank":o.rank,
            "bank":o.bank,"cache":o.cache,"split":o.split,"record":o.record})
                })
                .collect(),
        )
    }
    json!({"schema":"cuteafd.kv-records/2", "source":source, "target":group("target",target),
        "swa":group("swa",swa), "draft":group("draft",draft)})
}

fn sidecar(records: &Value, vocab: usize) -> anyhow::Result<Vec<u8>> {
    Ok(serde_json::to_vec(&json!({"kv_records":records, "vocab":vocab}))?)
}

/// One machine-readable runtime header per invocation, including stdout-only diagnostics.
pub fn emit(records: &Value, vocab: usize) -> anyhow::Result<()> {
    println!("golden kv_records {records}");
    if let Some(directory) = std::env::var_os("CUTEAFD_GOLDEN_OUT") {
        // The harness supplies a fresh arm/repeat directory. Reject an ambiguous second producer.
        let path = std::path::Path::new(&directory).join("kv-records.json");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        std::io::Write::write_all(&mut file, &sidecar(records, vocab)?)?;
    }
    Ok(())
}

/// Save the same metadata beside standalone binary/digest dumps that have no result object.
pub fn save(directory: &std::path::Path, records: &Value, vocab: usize) -> anyhow::Result<()> {
    let path = directory.join("kv-records.json");
    let bytes = sidecar(records, vocab)?;
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(mut file) => std::io::Write::write_all(&mut file, &bytes)?,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            anyhow::ensure!(std::fs::read(&path)? == bytes, "conflicting native KV sidecar at {}", path.display());
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{
        DraftRecords, DraftSpecies, GqaPlaneKvLayout, GqaRowServingLayout, KvRecords,
    };

    #[test]
    fn same_root_and_nested_dump_preserve_native_vocabulary() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let nested = root.path().join("logits");
        std::fs::create_dir(&nested)?;
        let manifest = records(vec![owner(0, "kv", 0, "whole", "gqa_rows-fp8-v1[2x128]")], vec![], vec![]);
        std::fs::write(root.path().join("kv-records.json"), sidecar(&manifest, 127)?)?;
        for dir in [root.path(), nested.as_path()] {
            save(dir, &manifest, 127)?;
            let path = dir.join("kv-records.json");
            let before = std::fs::read(&path)?;
            assert_eq!(serde_json::from_slice::<Value>(&before)?, json!({"kv_records":manifest, "vocab":127}));
            assert!(save(dir, &manifest, 128).unwrap_err().to_string().contains("conflicting native KV sidecar"));
            assert_eq!(std::fs::read(path)?, before);
        }
        Ok(())
    }

    #[test]
    fn constructed_owner_examples() {
        let msa = cuteafd_ffi::minimax_m3::KvLayout::Fp8;
        let one = records(
            vec![owner(0, "msa", 0, "whole", msa.records(4))],
            vec![],
            vec![],
        );
        assert_eq!(one["target"][0]["record"], "gqa_page_planes-fp8-v1[4x128]");
        assert_eq!(one["source"], "built");
        assert!(one["swa"].is_null() && one["draft"].is_null());
        let pair = records(
            vec![
                owner(1, "msa", 0, "heads", msa.records(2)),
                owner(0, "msa", 0, "heads", msa.records(2)),
            ],
            vec![],
            vec![],
        );
        assert_eq!(pair["target"].as_array().unwrap().len(), 2);
        for rank in 0..2 {
            assert_eq!(
                pair["target"][rank],
                json!({"role":"target", "rank":rank, "bank":"msa",
                "cache":0, "split":"heads", "record":"gqa_page_planes-fp8-v1[2x128]"})
            );
        }
        let target = || {
            vec![owner(
                0,
                "global_pages",
                5,
                "whole",
                KvRecords::gqa_serving_rows(GqaRowServingLayout::Fp8, 4, 128),
            )]
        };
        let swa = || {
            [10, 2]
                .map(|cache| {
                    owner(
                        0,
                        "ring",
                        cache,
                        "whole",
                        KvRecords::gqa_serving_rows(GqaRowServingLayout::I8, 4, 128),
                    )
                })
                .into()
        };
        let cold = planned(target(), swa(), vec![]);
        let inkling = records(
            target(),
            swa(),
            vec![owner(
                0,
                "window",
                0,
                "whole",
                DraftRecords::new(
                    DraftSpecies::Dflash,
                    KvRecords::gqa_planes(GqaPlaneKvLayout::Fp8, 2, 128),
                ),
            )],
        );
        assert_eq!(inkling["swa"][0]["cache"], 2);
        assert_eq!(inkling["swa"][1]["record"], "gqa_rows-i8-v1[4x128]");
        assert_eq!(
            inkling["draft"][0]["record"],
            "dflash:gqa_planes-fp8-v1[2x128]"
        );
        assert_eq!(cold["source"], "planned");
        assert!(cold["draft"].is_null());
        assert_eq!(cold["swa"], inkling["swa"]);
    }

    #[test]
    #[should_panic(expected = "duplicate native golden cache owner")]
    fn reject_duplicate_owner_even_when_split_and_record_differ() {
        let fmt = cuteafd_ffi::minimax_m3::KvLayout::Fp8;
        records(
            vec![
                owner(0, "msa", 1, "whole", fmt.records(4)),
                owner(0, "msa", 1, "heads", fmt.records(2)),
            ],
            vec![],
            vec![],
        );
    }

    #[test]
    #[should_panic(expected = "native golden requires a target cache")]
    fn reject_absent_target() {
        records(vec![], vec![], vec![]);
    }
}
