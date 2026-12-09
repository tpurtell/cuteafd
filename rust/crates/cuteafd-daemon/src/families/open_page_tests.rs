//! Every family's prefix layout declares where a BMS open page's staged rows live across a
//! snapshot ([`cuteafd_core::prefix::OpenPageRows`], RFC #402 C6). The compiler requires the
//! field; this keeps each BMS family's declaration tied to its launch and to how its marks are
//! built (#419: GLM 5.3 resumed inside an open page from stale staging).
use std::path::Path;

/// Each BMS family's prefix source and its declaration: the launch's BMS predicate, and whether
/// its marks carry the open page's staging (with where they copy it).
const DECLARATIONS: &[(&str, &str)] = &[
    // Marks carry the staging: its mark segment (cache.rs:1155).
    ("ernie55_flash/cache.rs", "OpenPageRows::of(first.kv.bms_mark_segment().is_some(), true)"),
    // No mark carries it: every hit resumes on a sealed page (#419).
    ("glm5/prefix.rs", "OpenPageRows::of(self.bms(), false)"),
    // The open page's BF16 staging rides with the KDA state in the mark.
    ("glm5_flash/prefix.rs", "OpenPageRows::of(self.engine.bms_pages(), true)"),
    // Positional marks keep the slot's staged rows.
    ("hy4/cache.rs", "OpenPageRows::of(self.ranks[0].bms.is_some(), true)"),
    // The mark's BMS segment copies the staging slot (cache.rs, bms_marks).
    ("hy4_flash/cache.rs", "OpenPageRows::of(self.ranks[0].formats.dsa.is_bms(), true)"),
    // RankBms::copy_mark moves the slot's staging with the mark.
    ("inkling2/cache.rs", "OpenPageRows::of(self.bank.layout.kv_format.bms_layout().is_some(), true)"),
    ("inkling2_mini/cache.rs", "OpenPageRows::of(self.bank.layout.kv_format.bms_layout().is_some(), true)"),
    ("lfm3/prefix.rs", "OpenPageRows::of(first.layout.bms.is_some(), true)"),
    ("mimo_v2/prefix.rs", "OpenPageRows::of(self.engine.bms.is_some(), true)"),
    // Only a drafter's exact marks carry the open pages.
    ("minimax_m3/prefix.rs", "OpenPageRows::of(bms, draft.is_some())"),
    ("muse_spark/prefix.rs", "OpenPageRows::of(self.bms, true)"),
    ("qwen3_5/prefix.rs", "OpenPageRows::of(target.kv_format.bms_layout().is_some(), true)"),
    ("qwen4/prefix.rs", "OpenPageRows::of(self.engine.kv_format.bms_layout().is_some(), true)"),
    ("step5/prefix.rs", "OpenPageRows::of(ranks[0].borrow().layout().full_format.bms_layout().is_some(), true)"),
];

fn source(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn every_bms_family_declares_where_its_open_page_rows_live() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/families");
    // A family writes BMS pages through the shared write frontier; each such source is listed.
    let mut writers = Vec::new();
    for dir in std::fs::read_dir(&root).unwrap() {
        let dir = dir.unwrap().path();
        if !dir.is_dir() { continue; }
        for file in std::fs::read_dir(&dir).unwrap() {
            let file = file.unwrap().path();
            if file.extension().is_some_and(|e| e == "rs") && source(&file).contains("cuteafd_core::bms_write_frontier(") {
                writers.push(file.strip_prefix(&root).unwrap().to_string_lossy().into_owned());
            }
        }
    }
    writers.sort();
    let mut listed: Vec<String> = DECLARATIONS.iter().map(|(file, _)| (*file).to_owned()).collect();
    listed.sort();
    assert_eq!(writers, listed, "every BMS family's prefix source declares its open page rows here");
    for (file, declaration) in DECLARATIONS {
        assert!(source(&root.join(file)).contains(&format!("open_page: cuteafd_core::prefix::{declaration}")),
            "{file} must declare open_page: {declaration}");
    }
}
