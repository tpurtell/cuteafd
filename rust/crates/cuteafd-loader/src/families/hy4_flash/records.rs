//! Hy4-flash's two MLA record choices and the programs that read or write them, by launch.
//! DSA layers (and the DFly2 drafter, which recalls only DSA layers) use one record, the
//! SWA-512 rings and their prefix marks the other, and each layer kind has its own writer.

use crate::families::hy4_records::{RecordPrograms, RecordScope};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{KvPrecision, MlaKvFormat, MlaKvLayout, PhysicalKvLayout, HY4_FLASH_K2_MLA_KV_SERVING};

/// The records one launch stores: `dsa` on full-history layers, `swa` on the SWA-512 rings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    pub dsa: MlaKvLayout,
    pub swa: MlaKvLayout,
}

/// Shipping KV default for Hy4-flash (`MLA_KV_CACHE=i8`, `SWA_KV_CACHE=i8`).
pub const DEFAULT_KV: KvFormats = KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 };

impl Default for KvFormats {
    fn default() -> Self { DEFAULT_KV }
}

impl KvFormats {
    /// Whether either layer kind stores a v1 integer MLA record.
    pub const fn has_int(self) -> bool {
        self.dsa.int().is_some() || self.swa.int().is_some()
    }

    /// `MLA_KV_CACHE=dsa` with `SWA_KV_CACHE=swa` (`default`: the family's, not named by the
    /// launch). The ring keeps the DSA records' RoPE key. It takes `bf16` or `i8` (a window has
    /// no `i4` record); `fp8` only as the DSA layers' own FP8 record. Non-integer KV requires
    /// strictly matched `(Fp8, Fp8)` or `(Bf16, Bf16)` records (`(Fp8, Bf16)` is unqualified and
    /// refused). Once this build serves Hy4-flash's integer records (`serving`), integer KV
    /// requires integer records on both MLA and SWA layers (only the 4 GPU-qualified integer
    /// pairs: `i8`/`i8`, `i8:i8`/`i8`, `i4`/`i8`, `i4:i8`/`i8`). BMS pages (`i4m`, `i4m:i8`) are
    /// DSA records only and pair the same way (`i4m`/`i8`, `i4m:i8`/`i8`): a window has no BMS.
    pub fn resolve(dsa: MlaKvLayout, swa: KvPrecision, default: bool, serving: bool) -> Result<Self> {
        let rope = dsa.format().rope;
        let dsa = if dsa.is_bms() && serving { dsa.hy4_flash()? } else { dsa.k2_int_with("hy4_flash", serving)? };
        ensure!(!matches!(swa, KvPrecision::I4 | KvPrecision::I4m | KvPrecision::I4mr), "hy4_flash SWA-512 rings have \
            no i4 record (SWA_KV_CACHE: bf16, i8; fp8 with MLA_KV_CACHE=fp8)");
        let ring = MlaKvLayout::resolve(MlaKvFormat { content: swa, rope })
            .with_context(|| format!("hy4_flash SWA_KV_CACHE={swa} keeps MLA_KV_CACHE={dsa}'s {rope} RoPE key"))?
            .k2_int_with("hy4_flash SWA-512", serving)?;
        if ring != dsa {
            ensure!(serving, "hy4_flash sliding-window layers store the MLA_KV_CACHE format today: \
                SWA_KV_CACHE={swa}{} and MLA_KV_CACHE={} must match", if default { " (default)" } else { "" },
                dsa.format().content);
            if swa == KvPrecision::Fp8 {
                let expected = if dsa.int().is_some() { "i8" } else { "bf16" };
                anyhow::bail!(
                    "hy4_flash SWA_KV_CACHE=fp8{} is only the MLA layers' own FP8 record \
                     (set SWA_KV_CACHE={expected} with MLA_KV_CACHE={dsa})",
                    if default { " (default)" } else { "" }
                );
            }
            ensure!(
                dsa.int().is_some() == ring.int().is_some(),
                "hy4_flash integer KV requires integer records on both MLA and SWA layers \
                 (qualified integer pairs: MLA_KV_CACHE=i8|i8:i8|i4|i4:i8 with SWA_KV_CACHE=i8; \
                 got MLA_KV_CACHE={dsa}, SWA_KV_CACHE={swa}{})",
                if default { " (default)" } else { "" }
            );
            ensure!(
                dsa.int().is_some() && ring.int().is_some(),
                "hy4_flash non-integer sliding-window layers must match MLA_KV_CACHE: \
                 SWA_KV_CACHE={swa}{} and MLA_KV_CACHE={} must match \
                 (allowed non-integer pairs: fp8/fp8, bf16/bf16)",
                if default { " (default)" } else { "" },
                dsa.format().content
            );
        }
        Ok(Self { dsa, swa: ring })
    }

    /// Re-validate an already-constructed `(dsa, swa)` pair against the serving contract
    /// (shared by `admission::gather` and `Hy4Engine::new_serving` so direct callers cannot bypass
    /// [`Self::resolve`]).
    pub fn validate(self) -> Result<Self> {
        let resolved = Self::resolve(self.dsa, self.swa.format().content, false, HY4_FLASH_K2_MLA_KV_SERVING)?;
        ensure!(
            resolved == self,
            "hy4_flash SWA-512 record {} must keep MLA record {}'s {} RoPE key (expected {})",
            self.swa,
            self.dsa,
            self.dsa.format().rope,
            resolved.swa
        );
        Ok(resolved)
    }

    /// Refuse 2-GPU `ATTENTION_PLACEMENT=heads` when either layer kind stores an integer KV
    /// record. Single-GPU (`whole`/`heads`) and 2-GPU `context` (ContextSplit, default) are
    /// qualified; 2-GPU `heads` remains allowed for BF16/FP8, and 2-GPU `layers` for every
    /// record but BMS pages, whose two-GPU engine is ContextSplit only (#483).
    pub fn check_attention_placement(self, gpus: usize, attention: crate::placement::AttentionPlacement) -> Result<()> {
        if self.has_int() && gpus == 2 && attention == crate::placement::AttentionPlacement::Heads {
            anyhow::bail!(
                "hy4_flash integer KV (MLA_KV_CACHE={}, SWA_KV_CACHE={}) is not qualified with 2-GPU \
                 ATTENTION_PLACEMENT=heads; use ATTENTION_PLACEMENT=auto/context on 2 GPUs or 1 GPU",
                self.dsa,
                self.swa.format().content
            );
        }
        ensure!(!(self.dsa.is_bms() && gpus == 2 && attention != crate::placement::AttentionPlacement::Context),
            "hy4_flash 2-GPU MLA_KV_CACHE={} (BMS pages) runs ContextSplit only, not ATTENTION_PLACEMENT={attention}; \
             use ATTENTION_PLACEMENT=auto/context on 2 GPUs or 1 GPU", self.dsa);
        Ok(())
    }

    /// Refuse 2-GPU integer KV when DFly2 is active with `TP2_DFLASH=off`.
    /// Qualified 2-GPU integer KV runs with `SPECULATOR=off` or default `TP2_DFLASH=on`;
    /// BF16/FP8 remain allowed with `TP2_DFLASH=off`.
    pub fn check_tp2_dflash(self, gpus: usize, dfly2: bool, tp2_dflash: bool) -> Result<()> {
        if self.has_int() && gpus == 2 && dfly2 && !tp2_dflash {
            anyhow::bail!(
                "hy4_flash 2-GPU integer KV (MLA_KV_CACHE={}, SWA_KV_CACHE={}) with DFly2 does not support TP2_DFLASH=off; \
                 use default TP2_DFLASH=on (split DFly2 across both GPUs), SPECULATOR=off, or fp8/bf16 KV",
                self.dsa,
                self.swa.format().content
            );
        }
        Ok(())
    }

    /// The records of a serve or golden command line: without `--swa-kv-cache` the rings store
    /// the DSA record, so an `i4` DSA record has to name the ring's.
    pub fn launch(dsa: MlaKvLayout, swa: Option<KvPrecision>) -> Result<Self> {
        Self::resolve(dsa, swa.unwrap_or(dsa.format().content), false, HY4_FLASH_K2_MLA_KV_SERVING)
    }
}

fn prefix(tp: usize) -> &'static str { if tp == 1 { "hy4f" } else { "hy4f2" } }

/// Every KV program that a launch of `formats` and `scope` loads, with its record.
pub fn record_programs(formats: KvFormats, scope: RecordScope) -> RecordPrograms {
    record_programs_for_rows(formats, scope, 64)
}

/// [`record_programs`] for an explicit decode-row ceiling: `> 64` selects the `_m128`
/// SWA decode export so 65..=128 verify batches stay within the compiled row capacity.
pub fn record_programs_for_rows(formats: KvFormats, scope: RecordScope, decode_rows: usize) -> RecordPrograms {
    let KvFormats { dsa, swa } = formats;
    let (tag, ring) = (dsa.program_tag(), swa.program_tag());
    let target = prefix(scope.gpus);
    let swa_decode = if decode_rows > 64 {
        format!("{target}_mla_swa_decode_{ring}_m128")
    } else {
        format!("{target}_mla_swa_decode_{ring}")
    };
    // BMS pages on the DSA layers only (the SWA-512 rings never store them, RFC #402 C2): the
    // pre-pass and open-page writer replace the DSA rank pack, and the DSA layers seal.
    let mut names = match crate::families::hy4_bms::BmsPrograms::new(target, dsa) {
        Some(bms) => bms.names().map(|name| (name.clone(), dsa)).to_vec(),
        None => vec![(format!("{target}_mla_rank_norm_pack_{tag}"), dsa)],
    };
    names.extend([
        (format!("{target}_mla_rank_norm_pack_{ring}"), swa),
        (format!("{target}_mla_dsa_decode_{tag}"), dsa),
        (swa_decode, swa),
        (format!("{target}_mla_swa_extend_{ring}"), swa),
    ]);
    if scope.context_split {
        names.extend([0, 16].map(|head| (format!("{target}_mla_dsa_partial_{tag}_h{head}"), dsa)));
        names.push((format!("{target}_paged_staging_gather_kv_{tag}"), dsa));
    }
    if let Some(tp) = scope.draft_tp {
        names.extend(draft_record_programs(dsa, tp));
    }
    names.into_iter().collect()
}

/// The DFly2 drafter's KV programs over `tp` ranks: it recalls, gathers and extends DSA records.
pub fn draft_record_programs(dsa: MlaKvLayout, tp: usize) -> RecordPrograms {
    let (draft, tag) = (prefix(tp), dsa.program_tag());
    // Recall gathers run once per rank from the TP1 set.
    [format!("{draft}_mla_rank_norm_pack_{tag}"), format!("{draft}_draft_attention_{tag}"),
        format!("hy4f_draft_gather_{tag}")].into_iter().map(|name| (name, dsa)).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::families::hy4_records::{assert_each_program_is_required, assert_published};
    use std::collections::BTreeSet;

    /// Every pair this family can store.
    pub(crate) fn pairs() -> Vec<KvFormats> {
        MlaKvLayout::ALL.iter().flat_map(|&dsa| KvPrecision::ALL.into_iter()
            .filter_map(move |swa| KvFormats::resolve(dsa, swa, false, true).ok())).collect()
    }

    fn scopes() -> Vec<RecordScope> {
        [(1, false, 1), (2, false, 1), (2, false, 2), (2, true, 1), (2, true, 2)].into_iter()
            .flat_map(|(gpus, context_split, tp)| [None, Some(tp)].map(|draft_tp| RecordScope { gpus, context_split, draft_tp }))
            .collect()
    }

    /// Every integer program that some launch of this family needs.
    pub(crate) fn integer_programs() -> RecordPrograms {
        pairs().into_iter().flat_map(|formats| scopes().into_iter().flat_map(move |scope| record_programs(formats, scope)))
            .filter(|(_, layout)| layout.int().is_some()).collect()
    }

    #[test]
    fn installed_bf16_and_fp8_programs_record_their_formats() {
        // Today's BF16 and FP8 launches must keep starting under the daemon's record check.
        let mut checked = BTreeSet::new();
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            for scope in scopes() {
                let programs = record_programs(KvFormats { dsa: layout, swa: layout }, scope);
                assert_published(&programs).unwrap_or_else(|error| panic!("{layout:?} {scope:?}: {error:#}"));
                checked.extend(programs.into_keys());
            }
        }
        assert_eq!(checked.len(), 28, "{checked:?}");
    }

    #[test]
    fn only_storable_dsa_and_swa_pairs_resolve() {
        use MlaKvLayout::*;
        let expected = [
            (Bf16, Bf16), (Fp8, Fp8),
            (I8, I8), (I8RopeI8, I8RopeI8), (I4, I8), (I4RopeI8, I8RopeI8),
        ];
        let found = pairs().iter().map(|pair| (pair.dsa, pair.swa)).collect::<Vec<_>>();
        assert_eq!(found, expected);
        // Unqualified mixed float pair (Fp8, Bf16) stays refused fail-closed even when serving=true.
        let fp8_bf16_err = KvFormats::resolve(Fp8, KvPrecision::Bf16, false, true).unwrap_err().to_string();
        assert!(fp8_bf16_err.contains("non-integer sliding-window layers must match"), "{fp8_bf16_err}");
        // Mixed integer/non-integer pairs stay refused fail-closed even when serving=true.
        for (dsa, swa) in [
            (Bf16, KvPrecision::I8), (Fp8, KvPrecision::I8),
            (I8, KvPrecision::Bf16), (I4, KvPrecision::Bf16),
        ] {
            let err = KvFormats::resolve(dsa, swa, false, true).unwrap_err().to_string();
            assert!(err.contains("requires integer records on both MLA and SWA layers"), "{dsa:?} {swa:?}: {err}");
        }
        for (dsa, swa) in [(I8, KvPrecision::Fp8), (I4, KvPrecision::Fp8), (Bf16, KvPrecision::Fp8)] {
            let err = KvFormats::resolve(dsa, swa, false, true).unwrap_err().to_string();
            assert!(err.contains("only the MLA layers' own FP8"), "{dsa:?} {swa:?}: {err}");
        }
        for (dsa, swa) in [(I8RopeI8, KvPrecision::Bf16), (I8RopeI8, KvPrecision::Fp8),
            (I4RopeI8, KvPrecision::Bf16), (I4RopeI8, KvPrecision::Fp8)] {
            assert!(KvFormats::resolve(dsa, swa, false, true).is_err(), "{dsa:?} {swa:?}");
        }
        // Off: one BF16 or FP8 record for both kinds, exactly as before.
        for &dsa in MlaKvLayout::ALL {
            for swa in KvPrecision::ALL {
                let pair = KvFormats::resolve(dsa, swa, false, false).ok().map(|pair| (pair.dsa, pair.swa));
                assert_eq!(pair, (dsa.int().is_none() && dsa.format().content == swa).then_some((dsa, dsa)), "{dsa:?} {swa:?}");
            }
        }
        // A command line that names only the DSA record keeps one record for both.
        for dsa in [Bf16, Fp8] { assert_eq!(KvFormats::launch(dsa, None).unwrap(), KvFormats { dsa, swa: dsa }); }
        assert_eq!(KvFormats::launch(I8, None).unwrap(), KvFormats { dsa: I8, swa: I8 });
        assert_eq!(KvFormats::launch(I8RopeI8, None).unwrap(), KvFormats { dsa: I8RopeI8, swa: I8RopeI8 });
        assert!(KvFormats::launch(I4, None).unwrap_err().to_string().contains("no i4 record"));
        assert!(KvFormats::launch(I4RopeI8, None).unwrap_err().to_string().contains("no i4 record"));
        assert!(KvFormats::resolve(I4, I4.format().content, false, true).unwrap_err().to_string().contains("no i4 record"));
        // validate() catches directly constructed invalid, mixed-float, or RoPE-mismatched pairs.
        for &(dsa, swa) in &expected {
            assert_eq!(KvFormats { dsa, swa }.validate().unwrap(), KvFormats { dsa, swa });
        }
        for (dsa, swa) in [(Fp8, Bf16), (Bf16, Fp8), (Fp8, I8), (Bf16, I8), (I8, Bf16), (I4, Bf16), (I8RopeI8, I8), (I4RopeI8, I8), (I8, I8RopeI8)] {
            assert!(KvFormats { dsa, swa }.validate().is_err(), "{dsa:?} {swa:?}");
        }
    }

    #[test]
    fn attention_placement_and_tp2_dflash_refuse_unqualified_two_gpu_integer_kv() {
        use crate::placement::AttentionPlacement::{Context, Heads, Layers};
        // `pairs()` holds the qualified non-BMS pairs; the direct BMS pairs (#483) join them.
        let bms = [KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 },
            KvFormats { dsa: MlaKvLayout::I4mRopeI8, swa: MlaKvLayout::I8RopeI8 }];
        for formats in bms { assert_eq!(KvFormats::resolve(formats.dsa, KvPrecision::I8, false, true).unwrap(), formats); }
        for formats in pairs().into_iter().chain(bms) {
            // 1 GPU heads (whole) and 2 GPU context are always allowed.
            formats.check_attention_placement(1, Heads).unwrap();
            formats.check_attention_placement(2, Context).unwrap();
            // 2 GPU layers: every record but BMS pages, which run ContextSplit only (#483).
            let layers = formats.check_attention_placement(2, Layers);
            if formats.dsa.is_bms() {
                let err = layers.unwrap_err().to_string();
                assert!(err.contains("runs ContextSplit only, not ATTENTION_PLACEMENT=layers"), "{formats:?}: {err}");
            } else {
                layers.unwrap();
            }
            // 2 GPU heads is refused iff either layer kind is integer; BF16/FP8 stay allowed.
            let res = formats.check_attention_placement(2, Heads);
            if formats.has_int() {
                let err = res.unwrap_err().to_string();
                assert!(err.contains("2-GPU ATTENTION_PLACEMENT=heads"), "{formats:?}: {err}");
            } else {
                res.unwrap();
            }
            // TP2_DFLASH=off with active DFly2 on 2 GPUs is refused iff integer KV;
            // 1 GPU, SPECULATOR=off, TP2_DFLASH=on, and BF16/FP8 stay allowed.
            formats.check_tp2_dflash(1, false, false).unwrap();
            formats.check_tp2_dflash(1, true, false).unwrap();
            formats.check_tp2_dflash(2, false, false).unwrap();
            formats.check_tp2_dflash(2, true, true).unwrap();
            let tp2_off = formats.check_tp2_dflash(2, true, false);
            if formats.has_int() {
                let err = tp2_off.unwrap_err().to_string();
                assert!(err.contains("TP2_DFLASH=off"), "{formats:?}: {err}");
            } else {
                tp2_off.unwrap();
            }
        }
    }

    #[test]
    fn integer_record_programs_match_exact_48_qualified_symbols() {
        // Exact 48 GPU-qualified integer program symbols from data/2026/12/01/hy4f-48-program-and-c1c4-audit.md.
        const QUALIFIED_48: [&str; 48] = [
            "hy4f2_draft_attention_i4",
            "hy4f2_draft_attention_i4_i8",
            "hy4f2_draft_attention_i8",
            "hy4f2_draft_attention_i8_i8",
            "hy4f2_mla_dsa_decode_i4",
            "hy4f2_mla_dsa_decode_i4_i8",
            "hy4f2_mla_dsa_decode_i8",
            "hy4f2_mla_dsa_decode_i8_i8",
            "hy4f2_mla_dsa_partial_i4_h0",
            "hy4f2_mla_dsa_partial_i4_h16",
            "hy4f2_mla_dsa_partial_i4_i8_h0",
            "hy4f2_mla_dsa_partial_i4_i8_h16",
            "hy4f2_mla_dsa_partial_i8_h0",
            "hy4f2_mla_dsa_partial_i8_h16",
            "hy4f2_mla_dsa_partial_i8_i8_h0",
            "hy4f2_mla_dsa_partial_i8_i8_h16",
            "hy4f2_mla_rank_norm_pack_i4",
            "hy4f2_mla_rank_norm_pack_i4_i8",
            "hy4f2_mla_rank_norm_pack_i8",
            "hy4f2_mla_rank_norm_pack_i8_i8",
            "hy4f2_mla_swa_decode_i8",
            "hy4f2_mla_swa_decode_i8_i8",
            "hy4f2_mla_swa_extend_i8",
            "hy4f2_mla_swa_extend_i8_i8",
            "hy4f2_paged_staging_gather_kv_i4",
            "hy4f2_paged_staging_gather_kv_i4_i8",
            "hy4f2_paged_staging_gather_kv_i8",
            "hy4f2_paged_staging_gather_kv_i8_i8",
            "hy4f_draft_attention_i4",
            "hy4f_draft_attention_i4_i8",
            "hy4f_draft_attention_i8",
            "hy4f_draft_attention_i8_i8",
            "hy4f_draft_gather_i4",
            "hy4f_draft_gather_i4_i8",
            "hy4f_draft_gather_i8",
            "hy4f_draft_gather_i8_i8",
            "hy4f_mla_dsa_decode_i4",
            "hy4f_mla_dsa_decode_i4_i8",
            "hy4f_mla_dsa_decode_i8",
            "hy4f_mla_dsa_decode_i8_i8",
            "hy4f_mla_rank_norm_pack_i4",
            "hy4f_mla_rank_norm_pack_i4_i8",
            "hy4f_mla_rank_norm_pack_i8",
            "hy4f_mla_rank_norm_pack_i8_i8",
            "hy4f_mla_swa_decode_i8",
            "hy4f_mla_swa_decode_i8_i8",
            "hy4f_mla_swa_extend_i8",
            "hy4f_mla_swa_extend_i8_i8",
        ];
        let all_names: Vec<String> = integer_programs().into_keys().collect();
        assert_eq!(all_names, QUALIFIED_48);
        // Qualified serving scopes (1-GPU whole + 2-GPU context with TP2 DFly2 or SPECULATOR=off,
        // excluding refused 2-GPU heads and refused 2-GPU TP1 DFly2) cover the exact same 48 integer symbols.
        let qualified_scopes = [(1, false, 1), (2, true, 2)].into_iter()
            .flat_map(|(gpus, context_split, tp)| [None, Some(tp)].map(|draft_tp| RecordScope { gpus, context_split, draft_tp }));
        let qualified_names: Vec<String> = pairs().into_iter()
            .filter(|f| f.has_int())
            .flat_map(|formats| qualified_scopes.clone().flat_map(move |scope| record_programs(formats, scope)))
            .filter(|(_, layout)| layout.int().is_some())
            .map(|(name, _)| name)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(qualified_names, QUALIFIED_48);
    }

    #[test]
    fn record_programs_are_the_exporters_names_and_follow_each_layer_kind() {
        // `export_b12x_hy4_aot.kv_builders` for hy4f and hy4f2: 48 integer programs.
        let mut all = BTreeSet::new();
        for tag in ["i8", "i8_i8", "i4", "i4_i8"] {
            for stem in ["hy4f_mla_rank_norm_pack_T", "hy4f_mla_dsa_decode_T", "hy4f_draft_attention_T", "hy4f_draft_gather_T",
                "hy4f2_mla_rank_norm_pack_T", "hy4f2_mla_dsa_decode_T", "hy4f2_draft_attention_T", "hy4f2_mla_dsa_partial_T_h0",
                "hy4f2_mla_dsa_partial_T_h16", "hy4f2_paged_staging_gather_kv_T"] {
                all.insert(stem.replace('T', tag));
            }
        }
        for tag in ["i8", "i8_i8"] {
            for tp in ["hy4f", "hy4f2"] {
                for mode in ["decode", "extend"] { all.insert(format!("{tp}_mla_swa_{mode}_{tag}")); }
            }
        }
        assert_eq!(all.len(), 48);
        let mut used = BTreeSet::new();
        for formats in pairs() {
            for scope in scopes() {
                let programs = record_programs(formats, scope);
                for (name, &layout) in &programs {
                    // SWA readers take the ring's record; every other reader and gather the DSA one.
                    if name.contains("_swa_") { assert_eq!(layout, formats.swa, "{name}"); }
                    else if !name.contains("rank_norm_pack") { assert_eq!(layout, formats.dsa, "{name}"); }
                    assert!(name.contains(&format!("_{}", layout.program_tag())), "{name} {layout:?}");
                    if layout.int().is_some() { used.insert(name.clone()); }
                }
                // Both layer kinds have a writer of their own record.
                let target = prefix(scope.gpus);
                for layout in [formats.dsa, formats.swa] {
                    assert_eq!(programs.get(&format!("{target}_mla_rank_norm_pack_{}", layout.program_tag())), Some(&layout));
                }
            }
        }
        assert_eq!(used, all);
    }

    #[test]
    fn every_integer_program_of_a_pair_is_required() {
        for formats in pairs() {
            for scope in scopes() { assert_each_program_is_required("Hy4-flash", &record_programs(formats, scope)); }
        }
    }

    /// Design B BMS pages (#421): DSA records only, paired with the integer ring of their RoPE
    /// key; the rings never store them.
    #[test]
    fn bms_dsa_records_pair_with_integer_rings_and_load_a_seal() {
        use MlaKvLayout::*;
        for (dsa, ring) in [(I4m, I8), (I4mRopeI8, I8RopeI8)] {
            assert_eq!(KvFormats::resolve(dsa, KvPrecision::I8, false, true).unwrap(), KvFormats { dsa, swa: ring });
            assert_eq!(KvFormats { dsa, swa: ring }.validate().unwrap(), KvFormats { dsa, swa: ring });
            assert!(KvFormats::launch(dsa, None).unwrap_err().to_string().contains("no i4 record"));
            for swa in [KvPrecision::I4m, KvPrecision::I4mr, KvPrecision::I4] {
                assert!(KvFormats::resolve(dsa, swa, false, true).unwrap_err().to_string().contains("no i4 record"), "{swa}");
            }
            assert!(KvFormats::resolve(dsa, KvPrecision::Bf16, false, true).is_err());
            // Not serving integer records refuses them as every family before its rollout.
            assert!(KvFormats::resolve(dsa, KvPrecision::I8, false, false).is_err());
            let formats = KvFormats { dsa, swa: ring };
            for scope in scopes() {
                let programs = record_programs(formats, scope);
                let target = prefix(scope.gpus);
                let seal = format!("{target}_mla_bms_seal_{}", dsa.program_tag());
                assert_eq!(programs.get(&seal), Some(&dsa), "{scope:?}");
                // Only the SWA programs take the ring's record, and none is a BMS program.
                for (name, layout) in programs.iter().filter(|(name, _)| name.contains("_swa_")) {
                    assert_eq!(*layout, ring, "{name}");
                }
                // Each existing integer record's programs, the pre-pass and open-page writer in
                // place of the DSA rank pack, plus the staging and launch-row seals.
                let plain = record_programs(KvFormats { dsa: if dsa == I4m { I4 } else { I4RopeI8 }, swa: ring }, scope);
                // (A DFly2 drafter on the target's ranks keeps its K1 rank pack name.)
                assert_eq!(programs.len(), plain.len() + if scope.draft_tp == Some(scope.gpus) { 4 } else { 3 }, "{scope:?}");
                assert!(programs.contains_key(&format!("{target}_mla_bms_latent"))
                    && programs.contains_key(&format!("{target}_mla_bms_open_write_{}", dsa.program_tag()))
                    && programs.contains_key(&format!("{target}_mla_bms_seal_from_{}", dsa.program_tag())));
            }
        }
    }

    #[test]
    fn a_bms_launch_without_its_kernels_is_refused_as_not_exported() {
        use crate::families::hy4_records::{exported_manifest, require_in_manifest};
        let formats = KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 };
        for scope in scopes() {
            let programs = record_programs(formats, scope);
            // Today's builds: the i4 and i8 programs, no BMS ones.
            let today = record_programs(KvFormats { dsa: MlaKvLayout::I4, swa: MlaKvLayout::I8 }, scope);
            let error = require_in_manifest("Hy4-flash", &exported_manifest(&today), &programs).unwrap_err().to_string();
            let seal = format!("{}_mla_bms_seal_i4m", prefix(scope.gpus));
            assert!(error.contains("BMS kernels") && error.contains(&seal) && error.contains("MLA_KV_CACHE=i4m"), "{error}");
            // Once exported, every program (the i8 ring's included) is checked as before.
            require_in_manifest("Hy4-flash", &exported_manifest(&programs), &programs).unwrap();
            let mut partial = exported_manifest(&programs);
            partial["programs"].as_array_mut().unwrap().retain(|entry| entry["name"] != seal.as_str());
            let error = require_in_manifest("Hy4-flash", &partial, &programs).unwrap_err().to_string();
            assert!(error.contains(&format!("(absent from PROGRAMS.json: {seal})")), "{error}");
        }
    }
}
