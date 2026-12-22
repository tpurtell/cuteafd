//! Int8 decode of FITQ 2.0 checkpoints (`EXL3_DECODE`, #1057): decode and verify steps run INT8 activations on the
//! INT8 weight codes. It is opt-in, takes the form of [`EXL3_PREFILL`](super::fitq_prefill) without `auto`, and is
//! independent of it. The dense core switches by phase: its decode slot binds an INT8 core of at most [`MAX_ROWS`]
//! rows. The routed experts switch by row count, as they always did: the `m<capacity>-a8-decode` exports serve steps
//! of up to [`MAX_ROWS`] rows and the prefill exports the wider ones. Whatever has no INT8 programs is refused.
use super::fitq_prefill::{Mode, Policy, ROUTED_DECODE_ROWS};
use anyhow::{ensure, Context, Result};
use crate::formats::fitq2::Fitq2SlotsRecord;
use cuteafd_loader_io::{formats::{exl3_storage::{FITQ_Q3K5, FITQ_Q3K5P5}, fitq2::slots::{SlotKernel, C6_MAX_ROWS}}, Exl3Codebook};
use std::{fmt, str::FromStr};

pub const ENV: &str = "CUTEAFD_EXL3_DECODE";
pub const KEY: &str = "EXL3_DECODE";

/// The row cap of the INT8 decode kernels, dense and routed.
pub const MAX_ROWS: u32 = 64;
/// The routed INT8 decode exports, in place of the 16-bit ones up to [`ROUTED_DECODE_ROWS`].
pub const ROUTED_CAPACITIES: [u32; 3] = [1, 16, MAX_ROWS];

/// What a launch asks for, by part. A part not named is exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub core: Policy,
    pub routed: Policy,
}

impl Request {
    pub const EXACT: Self = Self { core: Policy::Exact, routed: Policy::Exact };

    /// Whether any part asks for int8.
    pub fn int8(self) -> bool { self != Self::EXACT }

    /// The check every plan and every engine makes before anything else: int8 is refused, with the name of the model
    /// at `snapshot`, where no package could have the programs for it.
    pub fn check_checkpoint(self, snapshot: &std::path::Path, family: &str, codebook: Option<Exl3Codebook>) -> Result<()> {
        if !self.int8() { return Ok(()); }
        let model = super::checkpoint::model_name(snapshot);
        if matches!(family, "glm5_flash" | "nemochonk") && codebook == Some(Exl3Codebook::FitqF32) {
            ensure!(self.core == Policy::Exact,
                "{model}: {KEY}={self} needs int8 decode programs for the dense core, which CuteAFD has for \
                 qwen4_moe only (not {family}; dense-core int8 decode for {family} waits on stacked-launch \
                 measurements); set {KEY}=rtx:int8 for routed-only int8 decode or {KEY}=exact to decode at 16 bits");
            return Ok(());
        }
        ensure!(family == "qwen4_moe" && codebook == Some(Exl3Codebook::FitqF32),
            "{model}: {KEY}={self} needs int8 decode programs, and CuteAFD has them for the FITQ 2.0 checkpoints of \
             qwen4_moe (core and routed) and glm5_flash / nemochonk (routed-only via {KEY}=rtx:int8), not for this {} \
             checkpoint of {family}; set {KEY} to exact to decode at 16 bits",
            codebook.map_or("non-EXL3".into(), |book| book.marker().to_uppercase()));
        Ok(())
    }

    /// The check of a launch's shape: decode lanes of `decode_rows`, and experts on Sparks (`spark_layers`).
    pub fn check_shape(self, decode_rows: usize, spark_layers: bool) -> Result<()> {
        if !self.int8() { return Ok(()); }
        ensure!((1..=MAX_ROWS as usize).contains(&decode_rows),
            "{KEY}={self} needs DECODE_ROWS of at most {MAX_ROWS}, got {decode_rows}: the int8 decode kernels stop there");
        if self.routed == Policy::Int8 {
            ensure!(!spark_layers, "{KEY}={self} refused: experts on Sparks have no int8 decode path yet; run every \
                layer on the RTX cards, or set the routed part to exact");
        }
        Ok(())
    }

    /// The check of a checkpoint's routed `tiers`: the kernel has no form of the codes whose centre is a half step
    /// off its INT8 weights.
    pub fn check_tiers(self, tiers: &[usize]) -> Result<()> {
        ensure!(self.routed == Policy::Exact || !tiers.iter().any(|tier| [FITQ_Q3K5, FITQ_Q3K5P5].contains(tier)),
            "{KEY}={self} refused: the routed int8 decode kernel has no fq5 or fq5p5 form (this checkpoint's experts \
             use tiers {tiers:?}); set the routed part to exact");
        Ok(())
    }
}

impl Default for Request {
    fn default() -> Self { Self::EXACT }
}
impl FromStr for Request {
    type Err = String;
    /// `exact` or `int8`, or `part:mode` items separated by commas: parts `core`, `rtx` and `sparks`.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let policy = |mode: Option<Mode>| if mode == Some(Mode::Int8) { Policy::Int8 } else { Policy::Exact };
        super::fitq_prefill::parse_parts(KEY, &[Mode::Exact, Mode::Int8], value)
            .map(|(core, routed)| Self { core: policy(core), routed: policy(routed) })
    }
}
impl fmt::Display for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.core == self.routed { self.core.fmt(f) } else { write!(f, "core:{},rtx:{}", self.core, self.routed) }
    }
}

/// The programs a launch's routed experts run on the RTX cards: prefill and decode, each resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedPrograms {
    pub prefill: Policy,
    pub decode: Policy,
    /// 16-bit decode steps of up to [`C6_MAX_ROWS`] rows run a FITQ 2.0 slot package's `m<capacity>-c6` programs
    /// ([`Fitq2RoutedPrograms::rtx`](crate::formats::fitq2::Fitq2RoutedPrograms::rtx) sets it).
    pub c6_decode: bool,
}
impl From<Policy> for RoutedPrograms {
    /// Decode at 16 bits.
    fn from(prefill: Policy) -> Self { Self { prefill, decode: Policy::Exact, c6_decode: false } }
}
impl RoutedPrograms {
    /// Whether a capacity is one of the INT8 decode exports.
    pub fn a8_decode(self, capacity: u32) -> bool { self.decode == Policy::Int8 && capacity <= MAX_ROWS }

    /// Whether a capacity is one of a slot package's C6 decode exports.
    pub fn c6(self, capacity: u32) -> bool {
        self.c6_decode && self.decode == Policy::Exact && capacity <= C6_MAX_ROWS
    }

    /// The slot kernel a capacity runs over a FITQ 2.0 slot package.
    pub fn slot_kernel(self, capacity: u32) -> SlotKernel {
        if self.a8_decode(capacity) { SlotKernel::A8Decode }
        else if self.c6(capacity) { SlotKernel::C6Decode }
        else if capacity <= ROUTED_DECODE_ROWS { SlotKernel::A16Decode }
        else if self.prefill.routed_a8(capacity) { SlotKernel::A8Prefill }
        else { SlotKernel::A16Prefill }
    }

    /// Minimum compiled capacity required for `rows` live rows under these routed programs.
    /// Under INT8 decode, the decode ladder is `[1, 16, 64]` (no `m80`), so capacity lookups
    /// such as `group_rows` match live `rows` directly instead of `GlmFlashK64`'s 16-bit
    /// `2..=16 -> 80` rule. (`ExpertReductionPlan::execution_index` already selects decode
    /// steps up to 64 by live `rows`.)
    pub fn required_capacity(self, ladder: cuteafd_core::Exl3RowPolicy, rows: usize) -> usize {
        if self.decode == Policy::Int8 { rows } else { ladder.required_capacity(rows) }
    }

    /// The capacities an executor of `rows` rows binds, by ascending rows. With INT8 decode, steps above [`MAX_ROWS`]
    /// rows run the prefill programs, so an executor of 65 to [`ROUTED_DECODE_ROWS`] rows (prefill units of 128)
    /// binds the first of those, m256.
    pub fn capacities(self, ladder: cuteafd_core::Exl3RowPolicy, rows: usize) -> Result<Vec<u32>> {
        if self.decode == Policy::Exact { return Ok(ladder.capacities(rows)?); }
        if rows <= MAX_ROWS as usize {
            let top = ROUTED_CAPACITIES.into_iter().find(|&capacity| capacity as usize >= rows)
                .context("no int8 decode capacity")?;
            return Ok(ROUTED_CAPACITIES.into_iter().filter(|&capacity| capacity <= top).collect());
        }
        let prefill = ladder.capacities(rows.max(ROUTED_DECODE_ROWS as usize + 1))?;
        Ok(ROUTED_CAPACITIES.into_iter().chain(prefill.into_iter().filter(|&capacity| capacity > ROUTED_DECODE_ROWS)).collect())
    }

    /// The programs' name in a memory table.
    pub fn label(self) -> String {
        match self.decode {
            Policy::Exact => format!("{:?}", self.prefill),
            Policy::Int8 => format!("{:?}, int8 decode", self.prefill),
        }
    }

    /// The export directory name of a capacity.
    pub fn export(self, capacity: u32) -> String {
        if self.a8_decode(capacity) { format!("m{capacity}-a8-decode") }
        else if self.c6(capacity) { format!("m{capacity}-c6") }
        else { self.prefill.routed_export(capacity) }
    }

    /// The export of a capacity records that capacity, and the activations and the phase it runs.
    pub fn check_export(self, capacity: u32, manifest: &serde_json::Value) -> Result<()> {
        check_capacity(capacity, manifest)?;
        let slots = Fitq2SlotsRecord::export_of(manifest)?;
        ensure!(!self.c6(capacity) || slots.is_some(), "EXL3 {} export is not a FITQ 2.0 slot program", self.export(capacity));
        if let Some(slots) = slots {
            let kernel = self.slot_kernel(capacity);
            ensure!(slots.kernel == kernel, "EXL3 {} export runs the {:?} slot kernel, and the launch needs {kernel:?}",
                self.export(capacity), slots.kernel);
        }
        let decode = manifest_a8_decode(manifest)?;
        ensure!(decode == self.a8_decode(capacity), "EXL3 m{capacity} export {} an int8 decode program, and the launch \
            needs {}", if decode { "is" } else { "is not" }, self.export(capacity));
        if decode { return Ok(()); }
        let a8 = super::fitq_prefill::manifest_a8(manifest)?;
        ensure!(a8 == self.prefill.routed_a8(capacity), "EXL3 m{capacity} export activations differ from routed prefill {}",
            self.prefill);
        super::fitq_prefill::check_a8_form(manifest)
    }
}

/// An export under the name of a capacity is a program of that capacity: another's buffers would be priced, and its
/// kernel skips rows above its own.
pub fn check_capacity(capacity: u32, manifest: &serde_json::Value) -> Result<()> {
    ensure!(manifest["capacity"].as_u64() == Some(capacity.into()), "the EXL3 m{capacity} export records capacity {}",
        manifest["capacity"]);
    Ok(())
}

/// Whether an EXL3 export is a routed INT8 decode program (`a8_decode`). A record that contradicts itself is an error,
/// so placement never sizes an export the engine rejects at startup.
pub fn manifest_a8_decode(manifest: &serde_json::Value) -> Result<bool> {
    let slots = Fitq2SlotsRecord::export_of(manifest)?.map(|slots| slots.kernel);
    match manifest.get("a8_decode") {
        None => {
            ensure!(slots != Some(SlotKernel::A8Decode), "a FITQ 2.0 slot export of the int8 decode path records no a8_decode");
            return Ok(false);
        }
        Some(serde_json::Value::Bool(true)) => {}
        Some(other) => anyhow::bail!("invalid EXL3 a8_decode {other}"),
    }
    ensure!(slots.is_none_or(|kernel| kernel == SlotKernel::A8Decode), "an EXL3 int8 decode export carries the {slots:?} \
        slot kernel");
    let absent = |key: &str| manifest.get(key).is_none_or(|value| value.is_null() || value == false);
    ensure!(manifest["activations"] == "a8" && manifest["codebook"] == "fitq" && manifest["decode_capacity"] == true
        && manifest["direct"] == false && manifest["fitq_abi"] == 1
        && manifest["capacity"].as_u64().is_some_and(|capacity| ROUTED_CAPACITIES.map(u64::from).contains(&capacity))
        && manifest["bits"].as_array().is_some_and(|tiers| !tiers.iter()
            .any(|tier| [FITQ_Q3K5, FITQ_Q3K5P5].iter().any(|&refused| tier.as_u64() == Some(refused as u64))))
        && ["fitq_ws_a8", "fitq_ws_a16_fused_sum", "a8_form", "warp_specialized", "row_addresses",
            "token_major_rotation", "decode_schedule", "route_block"].into_iter().all(absent),
        "an EXL3 int8 decode export must be a packed FITQ 2.0 decode program of {ROUTED_CAPACITIES:?} rows without a \
         prefill contract");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::Exl3RowPolicy;
    use serde_json::json;

    const INT8: Request = Request { core: Policy::Int8, routed: Policy::Int8 };
    const CORE: Request = Request { core: Policy::Int8, routed: Policy::Exact };
    const ROUTED: Request = Request { core: Policy::Exact, routed: Policy::Int8 };

    #[test]
    fn the_key_takes_the_prefill_form_without_auto_and_defaults_to_exact() {
        assert_eq!(Request::default(), Request::EXACT);
        for (value, request, shown) in [("exact", Request::EXACT, "exact"), ("int8", INT8, "int8"),
            ("core:int8", CORE, "core:int8,rtx:exact"), ("rtx:int8", ROUTED, "core:exact,rtx:int8"),
            ("sparks:int8", ROUTED, "core:exact,rtx:int8"), ("core:int8,rtx:int8", INT8, "int8"),
            ("core:exact", Request::EXACT, "exact")] {
            assert_eq!(value.parse::<Request>().unwrap(), request, "{value}");
            assert_eq!(request.to_string(), shown);
            assert_eq!(shown.parse::<Request>().unwrap(), request, "{shown} round trips");
        }
        for (value, why) in [("auto", ""), ("", ""), ("a8", ""), ("core:auto", "unknown mode \"auto\""),
            ("gpu:int8", "unknown part \"gpu\""), ("rtx:int8,sparks:exact", "run one mode"), ("core:int8,core:int8", "given twice")] {
            let error = value.parse::<Request>().unwrap_err();
            assert!(error.starts_with("EXL3_DECODE must be exact or int8, or part:mode items separated by commas \
                (parts core, rtx and sparks; modes exact and int8), got") && error.contains(why), "{value}: {error}");
        }
    }

    #[test]
    fn int8_is_refused_wherever_it_has_no_programs() {
        use Exl3Codebook::{FitqF32, Mcg, Mul1};
        let snapshot = std::path::Path::new("/hub/models--org--Model/snapshots/abc");
        for family in ["qwen4_moe", "glm5_flash", "nemochonk", "deepseek_v41"] {
            for codebook in [None, Some(FitqF32), Some(Mcg), Some(Mul1)] {
                Request::EXACT.check_checkpoint(snapshot, family, codebook).unwrap();
                for request in [INT8, CORE, ROUTED] {
                    let asked = request.check_checkpoint(snapshot, family, codebook);
                    if codebook == Some(FitqF32)
                        && (family == "qwen4_moe"
                            || (matches!(family, "glm5_flash" | "nemochonk") && request == ROUTED))
                    {
                        asked.unwrap();
                        continue;
                    }
                    let error = asked.unwrap_err().to_string();
                    assert!(error.starts_with(&format!("org/Model: EXL3_DECODE={request} needs int8 decode programs"))
                        && error.contains(family), "{error}");
                    if matches!(family, "glm5_flash" | "nemochonk") && codebook == Some(FitqF32) {
                        assert!(error.contains("EXL3_DECODE=rtx:int8") && error.contains("EXL3_DECODE=exact"), "{error}");
                    } else {
                        assert!(error.contains(&format!("checkpoint of {family}")) && error.contains("set EXL3_DECODE to exact"), "{error}");
                    }
                }
            }
        }
        for request in [INT8, CORE, ROUTED] {
            request.check_shape(64, false).unwrap();
            assert!(request.check_shape(65, false).unwrap_err().to_string().contains("DECODE_ROWS of at most 64, got 65"));
            assert_eq!(request.check_shape(64, true).is_err(), request.routed == Policy::Int8, "Spark experts");
            for tier in [1035, 10355] {
                assert_eq!(request.check_tiers(&[10345, tier]).is_err(), request.routed == Policy::Int8);
            }
            request.check_tiers(&[10235, 4]).unwrap();
        }
        Request::EXACT.check_shape(128, true).unwrap();
        Request::EXACT.check_tiers(&[4, 1035]).unwrap();
    }

    #[test]
    fn exact_decode_keeps_every_capacity_and_export_and_int8_replaces_the_decode_ones() {
        for ladder in [Exl3RowPolicy::Nearest, Exl3RowPolicy::GlmFlashK64] {
            for prefill in [Policy::Exact, Policy::Int8] {
                for rows in [1, 2, 16, 64, 80, 128, 129, 1024, 2752, 4096] {
                    let programs = RoutedPrograms::from(prefill);
                    let capacities = programs.capacities(ladder, rows).unwrap();
                    assert_eq!(capacities, ladder.capacities(rows).unwrap());
                    assert_eq!(programs.required_capacity(ladder, rows), ladder.required_capacity(rows));
                    assert!(capacities.iter().all(|&capacity| programs.export(capacity) == prefill.routed_export(capacity)));
                    let int8_prog = RoutedPrograms { decode: Policy::Int8, ..programs };
                    assert_eq!(int8_prog.required_capacity(ladder, rows), rows);
                }
            }
        }
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        let exports = |rows| programs.capacities(Exl3RowPolicy::Nearest, rows).unwrap().into_iter()
            .map(|capacity| programs.export(capacity)).collect::<Vec<_>>();
        assert_eq!(exports(1), ["m1-a8-decode"]);
        assert_eq!(exports(17), ["m1-a8-decode", "m16-a8-decode", "m64-a8-decode"]);
        assert_eq!(exports(1024), ["m1-a8-decode", "m16-a8-decode", "m64-a8-decode", "m256-a8", "m1024-a8"]);
        // Between the INT8 decode programs and the 16-bit decode cap (`PREFILL_ROWS=128`), the next prefill program serves.
        for rows in [65, 80, 100, 128, 129, 256] {
            assert_eq!(exports(rows), ["m1-a8-decode", "m16-a8-decode", "m64-a8-decode", "m256-a8"], "{rows} rows");
        }
        let exact_prefill = RoutedPrograms { decode: Policy::Int8, ..Policy::Exact.into() };
        assert_eq!(exact_prefill.export(256), "m256");
        // A slot package's C6 programs replace the 16-bit decode ones up to 80 rows, and nothing else.
        let c6 = RoutedPrograms { c6_decode: true, ..Policy::Int8.into() };
        let of = |programs: RoutedPrograms| programs.capacities(Exl3RowPolicy::Nearest, 1024).unwrap().into_iter()
            .map(|capacity| programs.export(capacity)).collect::<Vec<_>>();
        assert_eq!(of(c6), ["m1-c6", "m16-c6", "m80-c6", "m128", "m256-a8", "m1024-a8"]);
        assert_eq!(of(RoutedPrograms { decode: Policy::Int8, ..c6 }), of(programs));
    }

    #[test]
    fn a_decode_export_never_passes_for_another_phase_or_precision() {
        let decode = json!({"activations": "a8", "a8_decode": true, "codebook": "fitq", "fitq_abi": 1,
            "decode_capacity": true, "direct": false, "capacity": 16, "bits": [10325, 10235]});
        let a16 = json!({"codebook": "fitq", "capacity": 16, "decode_capacity": true});
        let int8 = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        let exact = RoutedPrograms::from(Policy::Int8);
        int8.check_export(16, &decode).unwrap();
        exact.check_export(16, &a16).unwrap();
        assert!(int8.check_export(16, &a16).is_err() && exact.check_export(16, &decode).is_err());
        for (programs, manifest) in [(int8, &decode), (exact, &a16)] {
            let error = programs.check_export(1, manifest).unwrap_err().to_string();
            assert!(error.contains("m1 export") && error.contains("16"), "another capacity's file: {error}");
        }
        assert!(super::super::fitq_prefill::manifest_a8(&decode).unwrap(), "no 16-bit check may take it");
        for (key, value) in [("a8_decode", json!(1)), ("activations", json!("a16")), ("codebook", json!("mul1")),
            ("fitq_abi", json!(2)), ("decode_capacity", json!(false)), ("direct", json!(true)),
            ("capacity", json!(80)), ("bits", json!([4, 1035])), ("fitq_ws_a8", json!({})), ("warp_specialized", json!(true)),
            ("route_block", json!(64)), ("fitq2_slots", json!({})), ("decode_schedule", json!("l2=1"))] {
            let mut broken = decode.clone();
            broken[key] = value;
            assert!(manifest_a8_decode(&broken).is_err(), "{key}");
        }
    }

    #[test]
    fn every_capacity_of_a_slot_package_takes_its_own_kernel_only() {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        let manifest = |capacity: u32, kernel: SlotKernel| {
            let mut manifest = json!({"capacity": capacity, "codebook": "fitq", "fitq_abi": 1, "direct": false,
                "decode_capacity": !kernel.prefill(), "native_info_version": 4, "bits": SlotClass::H.menu(),
                "fitq2_routed_layout": "option_c_input_major",
                "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": "H", "menu": kernel.menu(SlotClass::H),
                    "fitq_code_menu": kernel.menu_mask(SlotClass::H), "tile_order": "input_major", "path": kernel.path()}});
            if kernel.a8() { manifest["activations"] = json!("a8"); }
            if kernel == SlotKernel::A8Decode { manifest["a8_decode"] = json!(true); }
            if let Some(name) = kernel.kernel() { manifest["fitq2_slots"]["kernel"] = json!(name); }
            manifest
        };
        for prefill in [Policy::Exact, Policy::Int8] {
            for decode in [Policy::Exact, Policy::Int8] {
                for c6_decode in [false, true] {
                    let programs = RoutedPrograms { prefill, decode, c6_decode };
                    for capacity in programs.capacities(Exl3RowPolicy::Nearest, 4096).unwrap() {
                        for kernel in SlotKernel::ALL {
                            assert_eq!(programs.check_export(capacity, &manifest(capacity, kernel)).is_ok(),
                                kernel == programs.slot_kernel(capacity), "{programs:?} m{capacity} {kernel:?}");
                        }
                    }
                }
            }
        }
        let mut unmarked = manifest(16, SlotKernel::A8Decode);
        unmarked.as_object_mut().unwrap().remove("a8_decode");
        assert!(manifest_a8_decode(&unmarked).is_err(), "the path and the flag go together");
        let mut marked = manifest(16, SlotKernel::A16Decode);
        marked["a8_decode"] = json!(true);
        assert!(manifest_a8_decode(&marked).is_err());
        let c6 = RoutedPrograms { c6_decode: true, ..Policy::Exact.into() };
        let pair = json!({"codebook": "fitq", "capacity": 16, "decode_capacity": true});
        assert!(c6.check_export(16, &pair).unwrap_err().to_string().contains("m16-c6"));
    }
}
