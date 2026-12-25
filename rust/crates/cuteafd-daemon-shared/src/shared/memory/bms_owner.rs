//! The one allocation path of Design B BMS storage (#495): every family allocates its open
//! pages, seal list, launch rows and staging slots here, under the ledger owner guard of the
//! shared name, so the memory reconciliation's owner rows (`/v1/memory`) and the BMS
//! qualification ledger always see them. A family never takes a BMS owner guard itself.
use super::device::{Allocation, Device};
use anyhow::Result;

/// A BMS storage owner and the shared name `/v1/memory` reports it under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BmsOwner {
    /// Open-page staging ([`cuteafd_core::KV_BMS_STAGING_OWNER`]).
    OpenPages,
    /// Seal list ([`cuteafd_core::KV_BMS_SEAL_LIST_OWNER`]).
    SealList,
    /// Launch rows ([`cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER`]).
    LaunchRows,
    /// Staging slot tables ([`cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER`]).
    StagingSlots,
}

impl BmsOwner {
    pub const ALL: [Self; 4] = [Self::OpenPages, Self::SealList, Self::LaunchRows, Self::StagingSlots];

    /// The shared owner name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::OpenPages => cuteafd_core::KV_BMS_STAGING_OWNER,
            Self::SealList => cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
            Self::LaunchRows => cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
            Self::StagingSlots => cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER,
        }
    }

    /// The owner a plan names `name` (an admitted owner group); `None` for any other group.
    pub fn named(name: &str) -> Option<Self> { Self::ALL.into_iter().find(|owner| owner.name() == name) }

    /// The owner a BMS storage tag label names: its open pages (or staging), seal list, launch
    /// rows or staging slots, by the label's words; `None` for a label that names none.
    pub fn of_label(label: &str) -> Option<Self> {
        let words = label_words(label);
        if !words.iter().any(|word| word == "bms") { return None; }
        let phrases: [(&[&str], Self); 5] = [(&["staging", "slots"], Self::StagingSlots), (&["seal", "list"], Self::SealList),
            (&["launch", "rows"], Self::LaunchRows), (&["open", "pages"], Self::OpenPages), (&["staging"], Self::OpenPages)];
        phrases.into_iter().find(|(phrase, _)| words.windows(phrase.len()).any(|window| window == *phrase))
            .map(|(_, owner)| owner)
    }

    /// This owner's ledger guard for an allocation tagged `tag`: refused unless the tag's label
    /// names exactly this owner, so a family cannot file one BMS buffer under another's owner.
    pub fn guard(self, tag: super::Tag) -> Result<cuteafd_ffi::memory_ledger::Owner> {
        anyhow::ensure!(Self::of_label(tag.owner) == Some(self),
            "BMS allocation tag {} does not name its owner {}", tag.owner, self.name());
        Ok(cuteafd_ffi::memory_ledger::owner(self.name()))
    }
}

/// A tag label's whole words, lower case: split at `-`, `_`, `.`, `/` and spaces.
pub fn label_words(label: &str) -> Vec<String> {
    label.to_ascii_lowercase().split(['-', '_', '.', '/', ' ']).filter(|word| !word.is_empty()).map(String::from).collect()
}

impl<'a> Allocation<'a> {
    /// Device memory on `device` holding `tag`, owned by the BMS `owner` its label names.
    #[track_caller]
    pub fn bms(device: Device<'a>, owner: BmsOwner, bytes: usize, tag: super::Tag) -> Result<Self> {
        let _owner = owner.guard(tag)?;
        Self::new(device, bytes, tag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    /// Every BMS owner reaches `/v1/memory`: allocations made under its guard (as
    /// [`Allocation::bms`] takes it) appear in the reconciliation's owner rows of their device
    /// with their bytes, one row per owner.
    #[test]
    fn bms_owners_publish_their_allocations_in_the_memory_owner_rows() {
        use cuteafd_ffi::memory_ledger::{record_released, record_tagged, Space};
        let tags = [super::super::Tag::kv("test/kv-bms-open-pages"), super::super::Tag::workspace("test/kv-bms-seal-list"),
            super::super::Tag::workspace("test/kv-bms-launch-rows"), super::super::Tag::workspace("test/kv-bms-staging-slots")];
        let device = 49_501;
        let base = 0x4950_0000_0000usize;
        let mut pointers = Vec::new();
        for (at, (owner, tag)) in BmsOwner::ALL.into_iter().zip(tags).enumerate() {
            for copy in 0..2 {
                let pointer = base + at * 16 + copy;
                let _owner = owner.guard(tag).unwrap();
                record_tagged(Space::Device, device, pointer, 4096 * (at + 1), tag);
                pointers.push(pointer);
            }
        }
        let rows = crate::shared::memory_report::reconcile::ledger_owner_rows(
            &cuteafd_ffi::memory_ledger::allocations(), device);
        pointers.into_iter().for_each(record_released);
        let mut expected = BmsOwner::ALL.into_iter().enumerate().map(|(at, owner)| serde_json::json!({
            "owner": owner.name(), "bytes": 2 * 4096 * (at + 1), "allocations": 2})).collect::<Vec<_>>();
        expected.sort_by(|a, b| a["owner"].as_str().cmp(&b["owner"].as_str()));
        assert_eq!(rows, expected);
        assert!(BmsOwner::ALL.into_iter().all(|owner| BmsOwner::named(owner.name()) == Some(owner)));
        assert_eq!(BmsOwner::named("kv bms mark segments"), None);
        assert_eq!(BmsOwner::ALL.map(BmsOwner::name),
            ["kv bms open pages", "kv bms seal list", "kv bms launch rows", "kv bms staging slots"]);
    }

    /// A BMS allocation is refused under any owner but the one its tag names: swapped seal-list
    /// and launch-row owners, or a tag that names no BMS owner, never reach the ledger.
    #[test]
    fn a_bms_allocation_under_another_owner_is_refused() {
        use super::super::Tag;
        for owner in BmsOwner::ALL { assert!(owner.guard(Tag::kv(owner.name())).is_ok(), "{owner:?}"); }
        assert!(BmsOwner::LaunchRows.guard(Tag::kv("step5/kv-bms-seal-list")).is_err());
        assert!(BmsOwner::SealList.guard(Tag::kv("step5/kv-bms-launch-rows")).is_err());
        assert!(BmsOwner::OpenPages.guard(Tag::workspace("qwen4/bms-staging-slots")).is_err());
        assert!(BmsOwner::OpenPages.guard(Tag::kv("minimax/bms")).is_err());
        assert!(BmsOwner::SealList.guard(Tag::kv("step5/kv-pages")).is_err());
        assert_eq!(BmsOwner::of_label("hy4/bms-gathered-seal-list"), Some(BmsOwner::SealList));
        assert_eq!(BmsOwner::of_label("kimi-bms-qual/staging_slots"), Some(BmsOwner::StagingSlots));
        assert_eq!(BmsOwner::of_label("glm/kv-bms-staging"), Some(BmsOwner::OpenPages));
        assert_eq!(BmsOwner::of_label("minimax/bms-marks"), None);
        assert_eq!(BmsOwner::of_label("step5/kv-bms-seal-listener"), None);
        assert_eq!(BmsOwner::of_label("step5/kv-bms-open-page"), None);
        assert_eq!(BmsOwner::of_label("step5/kv-bmsx-seal-list"), None);
        assert!(BmsOwner::SealList.guard(Tag::kv("step5/kv-bms-seal-listener")).is_err());
    }

    /// The families with BMS pages, by the source directories that allocate their storage.
    const BMS_FAMILIES: &[&str] = &["ernie55_flash", "glm5", "glm5_flash", "hy4", "hy4_common", "hy4_flash",
        "inkling2", "kimi_k3", "lfm3", "mimo_v2", "minimax_m3", "muse_spark", "qwen3_5", "qwen4", "step5"];

    /// Owner guards families take for non-BMS owners: `(file, guard argument)`. A new entry is a
    /// review point: BMS storage never takes its guard outside this module.
    const NON_BMS_OWNER_GUARDS: &[(&str, &str)] = &[
        ("deepseek_v41/v41_native_serve/admission.rs", "&label"),
        ("glm5/engine.rs", "\"glm.usage.lookup\""),
        ("glm5/engine.rs", "&format!(\"glm.usage.{kind}.{slot}\")"),
        ("glm5/weights.rs", "\"glm.load.rope_alpha\""),
        // Token I/O and both lane constructors use the admitted demand group.
        ("kimi_k3/admission.rs", "&group"),
        ("kimi_k3/draft.rs", "&demand.group"),
        ("kimi_k3/draft.rs", "K6_DRAFT_HEAD_GROUP"),
        ("kimi_k3/draft.rs", "FP8_DRAFT_HEAD_GROUP"),
        ("lfm3/serve.rs", "\"sidecar/lfm3\""),
        ("mimo_v2/engine.rs", "\"mimo/transport/peer\""),
        ("mimo_v2/engine.rs", "&format!(\"mimo/owner-{rank}/state.prefill_kv_wide\")"),
        ("mimo_v2/engine.rs", "&format!(\"{prefix}.{name}\")"),
        ("mimo_v2/engine.rs", "&table_owner"),
        ("mimo_v2/engine/tp2.rs", "\"mimo/transport/tp2-routes\""),
        ("mimo_v2/mod.rs", "&label"),
    ];

    fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() { sources(&path, out) } else if path.extension().is_some_and(|ext| ext == "rs") { out.push(path) }
        }
    }

    /// `text` without its `#[cfg(test)]` modules (fixtures may build BMS storage directly).
    fn production(text: &str) -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = rest.find("#[cfg(test)]") {
            let after = rest[at + "#[cfg(test)]".len()..].trim_start();
            let after = after.strip_prefix("pub(super) ").or_else(|| after.strip_prefix("pub ")).unwrap_or(after);
            out.push_str(&rest[..at]);
            if !after.starts_with("mod ") {
                out.push_str("#[cfg(test)]");
                rest = &rest[at + "#[cfg(test)]".len()..];
                continue;
            }
            let body = &rest[rest.len() - after.len()..];
            let Some(open) = body.find(['{', ';']) else { break };
            if body.as_bytes()[open] == b';' { rest = &body[open + 1..]; continue; }
            let mut depth = 0usize;
            let mut end = body.len();
            for (offset, byte) in body.bytes().enumerate().skip(open) {
                match byte {
                    b'{' => depth += 1,
                    b'}' => { depth -= 1; if depth == 0 { end = offset + 1; break; } }
                    _ => {}
                }
            }
            rest = &body[end..];
        }
        out.push_str(rest);
        out
    }

    /// BMS-marked tag labels that are not BMS storage, exactly: the MiniMax mark segments, Hy4's
    /// kernel operands and host uploads, and the Kimi qualification harness's non-storage
    /// scratch. Any other label with a `bms` word must name its owner.
    const NON_STORAGE_BMS_LABELS: &[&str] = &["minimax/bms-marks", "hy4/bms-operands", "hy4/bms-uploads",
        "kimi-bms-qual/pool", "kimi-bms-qual/gathered", "kimi-bms-qual/slots", "kimi-bms-qual/table",
        "kimi-bms-qual/lengths", "kimi-bms-qual/offsets", "kimi-bms-qual/attn", "kimi-bms-qual/lse",
        "kimi-bms-qual/q_resid", "kimi-bms-qual/attention_scratch", "kimi-bms-qual/captured_qkv",
        "kimi-bms-qual/captured_q_norm", "kimi-bms-qual/captured_kv_norm", "kimi-bms-qual/captured_query",
        "kimi-bms-qual/commit.before.logical", "kimi-bms-qual/commit.before.physical",
        "kimi-bms-qual/commit.after.logical", "kimi-bms-qual/commit.after.physical"];

    /// The BMS owner a tag's argument names: a BMS storage label, or a shared owner constant.
    fn tagged_owner(argument: &str) -> Option<BmsOwner> {
        [("KV_BMS_STAGING_SLOTS_OWNER", BmsOwner::StagingSlots), ("KV_BMS_STAGING_OWNER", BmsOwner::OpenPages),
            ("KV_BMS_SEAL_LIST_OWNER", BmsOwner::SealList), ("KV_BMS_LAUNCH_ROWS_OWNER", BmsOwner::LaunchRows)]
            .into_iter().find(|(constant, _)| argument.contains(constant)).map(|(_, owner)| owner)
            .or_else(|| argument.split('"').skip(1).step_by(2).find_map(BmsOwner::of_label))
    }

    /// The [`BmsOwner`] variant the tag at byte `at` is allocated under: the last one named after
    /// the statement's start (the previous `;`, `{` or `}`) and after the previous tag, so each
    /// BMS tag of a struct literal or table names its own owner.
    fn owner_before(text: &str, at: usize) -> Option<&str> {
        let start = text[..at].rfind([';', '{', '}']).map_or(0, |at| at + 1);
        let start = text[start..at].rfind("Tag::").map_or(start, |previous| start + previous + "Tag::".len());
        let named = &text[start..at];
        let variant = &named[named.rfind("BmsOwner::")? + "BmsOwner::".len()..];
        Some(&variant[..variant.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(variant.len())])
    }

    /// One production source file's audit problems: a BMS storage tag allocated without the
    /// exact owner it names, or an owner guard outside the BMS owner path and the non-BMS list.
    fn audit(rel: &str, text: &str, guards: &mut Vec<(String, String)>) -> Vec<String> {
        let mut problems = Vec::new();
        for (at, _) in text.match_indices("Tag::") {
            let call = &text[at..];
            let Some(open) = call.find('(') else { continue };
            let close = call[open..].find(')').map_or(call.len(), |close| open + close);
            let argument = &call[open + 1..close];
            let Some(owner) = tagged_owner(argument) else {
                for label in argument.split('"').skip(1).step_by(2) {
                    if label_words(label).iter().any(|word| word == "bms") && !NON_STORAGE_BMS_LABELS.contains(&label) {
                        problems.push(format!("{rel}: BMS-marked tag {label} names no BMS owner and is not exempt"));
                    }
                }
                continue;
            };
            let named = owner_before(text, at);
            if named != Some(format!("{owner:?}").as_str()) {
                problems.push(format!("{rel}: BMS storage tag {argument} ({owner:?}) allocated under {named:?}"));
            }
        }
        for (at, _) in text.match_indices("memory_ledger::owner(") {
            let call = &text[at + "memory_ledger::owner(".len()..];
            let argument = call[..call.find(");").unwrap_or(call.len())].trim();
            guards.push((rel.to_string(), argument.to_string()));
            if !NON_BMS_OWNER_GUARDS.contains(&(rel, argument)) {
                problems.push(format!("{rel}: owner guard ({argument}) outside the BMS owner path and the non-BMS list"));
            }
        }
        problems
    }

    /// The audit fails a family that files a BMS tag under another owner (Step-5's seal list
    /// and launch rows swapped), names no owner, or takes a BMS owner guard itself.
    #[test]
    fn the_audit_refuses_swapped_missing_and_family_owned_bms_allocations() {
        let mut guards = Vec::new();
        let good = r#"let storage = Storage {
            seal_list: Allocation::bms(device, BmsOwner::SealList, list, Tag::kv("step5/kv-bms-seal-list"))?,
            launch_rows: Allocation::bms(device, BmsOwner::LaunchRows, rows, Tag::kv("step5/kv-bms-launch-rows"))? };"#;
        assert!(audit("step5/cache.rs", good, &mut guards).is_empty());
        let swapped = r#"let storage = Storage {
            seal_list: Allocation::bms(device, BmsOwner::LaunchRows, list, Tag::kv("step5/kv-bms-seal-list"))?,
            launch_rows: Allocation::bms(device, BmsOwner::SealList, rows, Tag::kv("step5/kv-bms-launch-rows"))? };"#;
        assert_eq!(audit("step5/cache.rs", swapped, &mut guards).len(), 2);
        let unowned = r#"let list = Allocation::new(device, bytes, Tag::kv(cuteafd_core::KV_BMS_SEAL_LIST_OWNER))?;"#;
        assert_eq!(audit("step5/cache.rs", unowned, &mut guards).len(), 1);
        let guarded = r#"let _owner = cuteafd_ffi::memory_ledger::owner(cuteafd_core::KV_BMS_STAGING_OWNER);"#;
        assert_eq!(audit("hy4/cache.rs", guarded, &mut guards).len(), 1);
        for typo in [r#"let pages = Allocation::new(device, bytes, Tag::kv("step5/kv-bms-open-page"))?;"#,
            r#"let pages = Allocation::bms(device, BmsOwner::OpenPages, bytes, Tag::kv("step5/kv-bms-open-page"))?;"#,
            r#"let list = Allocation::new(device, bytes, Tag::kv("step5/kv-bms-seal-listener"))?;"#] {
            assert_eq!(audit("step5/cache.rs", typo, &mut guards).len(), 1, "{typo}");
        }
        let marks = r#"let marks = Allocation::new(device, bytes, Tag::kv("minimax/bms-marks"))?;"#;
        assert!(audit("minimax_m3/cache.rs", marks, &mut guards).is_empty());
    }

    /// No family can allocate BMS storage the `/v1/memory` owner rows miss or file under the
    /// wrong owner: every BMS storage tag is allocated under exactly the [`BmsOwner`] it names,
    /// every family with BMS pages allocates through it, and no family takes a BMS owner guard
    /// itself.
    #[test]
    fn every_bms_family_allocates_its_storage_through_the_owned_path() {
        let mut problems = Vec::new();
        let mut guards = Vec::new();
        let mut owned = std::collections::BTreeSet::new();
        let mut dirs = crate::shared::source_paths::all_family_src_dirs();
        // `glm5` re-exports shared MLA BMS state from `shared/bms_mla/`.
        dirs.push(("glm5", crate::shared::source_paths::shared_src_dir().join("bms_mla")));
        for (family, dir) in dirs {
            let mut files = Vec::new();
            sources(&dir, &mut files);
            for path in &files {
                let rel = format!(
                    "{family}/{}",
                    path.strip_prefix(&dir).unwrap().to_string_lossy().replace('\\', "/")
                );
                if rel.ends_with("tests.rs") || rel.contains("/tests/") { continue; }
                let text = production(&std::fs::read_to_string(path).unwrap());
                if text.contains("BmsOwner::") { owned.insert(family.to_string()); }
                problems.extend(audit(&rel, &text, &mut guards));
            }
        }
        for family in BMS_FAMILIES {
            if !owned.contains(*family) { problems.push(format!("{family}: allocates no BMS storage through BmsOwner")); }
        }
        for (file, argument) in NON_BMS_OWNER_GUARDS {
            if !guards.iter().any(|(rel, found)| rel == file && found == argument) {
                problems.push(format!("stale non-BMS owner guard entry {file} ({argument})"));
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }
}
