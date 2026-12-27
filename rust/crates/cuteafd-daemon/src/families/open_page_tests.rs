//! Every family's prefix layout declares where a BMS open page's staged rows live across a
//! snapshot ([`cuteafd_core::prefix::OpenPageRows`], RFC #402 C6). The compiler requires the
//! field; this keeps each BMS family's declaration tied to its launch and to how its marks are
//! built (#419: GLM 5.3 resumed inside an open page from stale staging).
use std::path::Path;

/// Each BMS family's prefix source and its declaration: the launch's BMS predicate, and whether
/// its marks carry the open page's staging (with where they copy it).
const DECLARATIONS: &[(&str, &str)] = &[
    // Marks carry the staging: its mark segment (cache.rs, `bms_mark_offset`). The predicate is
    // `write_frontier`'s.
    ("families/ernie55_flash/cache.rs", "OpenPageRows::of(first.kv.formats.mla.is_bms(), true)"),
    // Its marks carry one request slot's staging (prefix.rs, `move_bms_staging`), whenever
    // admission gave the cache mark slots (#419).
    ("families/glm5/prefix.rs", "OpenPageRows::of(self.bms(), self.bms_marks.is_some())"),
    // The open page's BF16 staging rides with the KDA state in the mark.
    ("families/glm5_flash/prefix.rs", "OpenPageRows::of(self.engine.bms_pages(), true)"),
    // Marks carry the slot's staging in every bank, those of the loop's second pass included (prefix.rs, `move_window`).
    ("families/glm54/prefix.rs", "OpenPageRows::of(self.open_at.is_some(), true)"),
    // Positional marks keep the slot's staged rows.
    ("families/hy4/cache.rs", "OpenPageRows::of(self.ranks[0].bms.is_some(), true)"),
    // The mark's BMS segment copies the staging slot (cache.rs, bms_marks).
    ("families/hy4_flash/cache.rs", "OpenPageRows::of(self.ranks[0].formats.dsa.is_bms(), true)"),
    // RankBms::copy_mark moves the slot's staging with the mark.
    ("families/inkling2/cache.rs", "OpenPageRows::of(self.bank.layout.kv_format.bms_layout().is_some(), true)"),
    ("families/inkling2_mini/cache.rs", "OpenPageRows::of(self.bank.layout.kv_format.bms_layout().is_some(), true)"),
    ("families/lfm3/prefix.rs", "OpenPageRows::of(first.layout.bms.is_some(), true)"),
    ("families/mimo_v2/prefix.rs", "OpenPageRows::of(self.engine.bms.is_some(), true)"),
    // Marks carry the slot's staging behind its states (prefix.rs, `move_open_page`).
    ("families/ling33/prefix.rs", "OpenPageRows::of(engine.bms_pages(), true)"),
    // Drafter or standalone BMS marks carry every rank's open-page segment (`copy_open_pages`),
    // whenever admission gave the cache mark slots (#493).
    ("families/minimax_m3/prefix.rs", "OpenPageRows::of(bms, mark_slots > 0)"),
    // Sliding marks carry each rank's BMS open-page staging (`move_mark`, `copy_open_page`).
    ("families/muse_glimmer/prefix.rs", "OpenPageRows::of(self.kv[0].layout.open_page.is_some(), true)"),
    ("families/muse_spark/prefix.rs", "OpenPageRows::of(self.bms, true)"),
    ("families/qwen3_5/prefix.rs", "OpenPageRows::of(target.kv_format.bms_layout().is_some(), true)"),
    ("families/qwen4/prefix.rs", "OpenPageRows::of(self.engine.kv_format.bms_layout().is_some(), true)"),
    ("families/step5/prefix.rs", "OpenPageRows::of(ranks[0].borrow().layout().full_format.bms_layout().is_some(), true)"),
];

fn source(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Every Rust source under `dir`, recursively, relative to `root`.
fn sources(root: &Path, dir: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(root, &path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path.strip_prefix(root).unwrap().to_string_lossy().into_owned());
        }
    }
}

#[test]
fn every_bms_family_declares_where_its_open_page_rows_live() {
    let mut files = Vec::new();
    for (family, dir) in crate::shared::source_paths::all_family_src_dirs() {
        let mut family_files = Vec::new();
        sources(&dir, &dir, &mut family_files);
        for rel in family_files {
            files.push((format!("families/{family}/{rel}"), dir.join(&rel)));
        }
    }
    // A family writes BMS pages through the shared write frontier (by any path or import of
    // `cuteafd_core::bms_write_frontier`); each source that calls it is listed.
    let call = ["bms_", "write_frontier("].concat();
    let mut writers: Vec<String> = files
        .iter()
        .filter(|(_, path)| source(path).contains(&call))
        .map(|(rel, _)| rel.clone())
        .collect();
    writers.sort();
    let mut listed: Vec<String> = DECLARATIONS.iter().map(|(file, _)| (*file).to_owned()).collect();
    listed.sort();
    assert_eq!(writers, listed, "every BMS family's prefix source declares its open page rows here");
    for (file, declaration) in DECLARATIONS {
        let path = files
            .iter()
            .find(|(rel, _)| rel == file)
            .map(|(_, path)| path)
            .unwrap_or_else(|| panic!("missing declared BMS source {file}"));
        assert!(source(path).contains(&format!("open_page: cuteafd_core::prefix::{declaration}")),
            "{file} must declare open_page: {declaration}");
    }
}
