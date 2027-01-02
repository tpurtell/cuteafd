//! Int8 decode of FITQ 2.0 checkpoints (`EXL3_DECODE`, #1057): decode and verify steps run INT8 activations on the
//! INT8 weight codes. It takes the form of [`EXL3_PREFILL`](super::fitq_prefill) and is independent of it. The dense
//! core switches by phase: its decode slot binds an INT8 core of at most [`MAX_ROWS`] rows. The routed experts switch
//! by row count: the `m<capacity>-a8-decode` exports serve launches of up to [`MAX_ROWS`] rows and the prefill exports
//! the wider ones. A wider decode step is two launches ([`RoutedPrograms::launches`]). With 16-bit prefill a short
//! prefill step runs a prefill export too ([`RoutedPrograms::short_prefill_capacity`]).
//!
//! A launch asks for a [`Request`]; [`Request::resolve`] makes it the [`Decode`] that is priced and bound, once per
//! launch. `auto` runs int8 where the launch can (#1128) and 16 bits elsewhere, `int8` is refused where it can't run,
//! and `exact` is always 16 bits.
use super::fitq_prefill::{Mode, ROUTED_DECODE_ROWS};
pub use super::fitq_prefill::Policy;
use anyhow::{ensure, Result};
use crate::formats::fitq2::Fitq2SlotsRecord;
use cuteafd_loader_io::{formats::fitq2::slots::{SlotKernel, C6_MAX_ROWS}, Exl3Codebook};
use std::{fmt, ops::Range, str::FromStr};

pub const ENV: &str = "CUTEAFD_EXL3_DECODE";
pub const KEY: &str = "EXL3_DECODE";

/// The row cap of the INT8 decode kernels, dense and routed.
pub const MAX_ROWS: u32 = 64;
/// The most decode/verify rows, dense and routed: two launches of at most [`MAX_ROWS`].
pub const STRIPED_MAX_ROWS: usize = (MAX_ROWS as usize) * 2;
/// The routed INT8 decode exports, in place of the 16-bit ones up to [`ROUTED_DECODE_ROWS`].
pub const ROUTED_CAPACITIES: [u32; 3] = [1, 16, MAX_ROWS];

/// What a launch asks for, by part. A part not named is exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub core: Mode,
    pub routed: Mode,
}

impl Request {
    pub const AUTO: Self = Self { core: Mode::Auto, routed: Mode::Auto };
    pub const EXACT: Self = Self { core: Mode::Exact, routed: Mode::Exact };
    pub const INT8: Self = Self { core: Mode::Int8, routed: Mode::Int8 };
    pub const CORE_INT8: Self = Self { core: Mode::Int8, routed: Mode::Exact };

    /// Whether any part asks for int8. `auto` never does: it takes int8 where it runs.
    pub fn int8(self) -> bool { [self.core, self.routed].contains(&Mode::Int8) }

    /// Check a FITQ 2.0 package before choosing dense or routed decode programs.
    pub fn for_a8_block(self, block: cuteafd_loader_io::formats::fitq2::A8Block) -> Result<Self> {
        if let Err(why) = block.require_a8() {
            ensure!(!self.int8(), "{KEY}={self} refused: {why} (checkpoint declares {block:?})");
            if self != Self::EXACT {
                tracing::warn!("{KEY}={self} resolved to 16-bit decode: {why} (checkpoint declares {block:?})");
            }
            return Ok(Self::EXACT);
        }
        Ok(self)
    }

    /// What the launch decodes with when every `auto` part runs `auto`.
    pub fn with_auto(self, auto: Policy) -> Decode {
        let policy = |mode| match mode { Mode::Auto => auto, Mode::Int8 => Policy::Int8, Mode::Exact => Policy::Exact };
        Decode { core: policy(self.core), routed: policy(self.routed) }
    }

    /// V4.1 FITQ requires INT8 programs for every auto part.
    pub fn v41_fitq2(self) -> Decode { self.with_auto(Policy::Int8) }

    /// What a family decodes with whose INT8 is opt-in: `auto` is 16 bits.
    pub fn opt_in(self) -> Decode { self.with_auto(Policy::Exact) }

    /// The one decision of plan and engine: `launch` checks a decode against everything this launch has (its shape,
    /// the checkpoint's codes and the installed programs) and returns what it found. The `auto` parts run int8 where
    /// it accepts that: both, else the dense core alone, else the experts alone, else neither. The reasons are those of
    /// every [`NoInt8`] refusal on the way. Any other error, such as a package that can't be read, is returned as it
    /// is. What is asked by name is refused where it can't run.
    pub fn resolve<T>(self, launch: impl Fn(Decode) -> Result<T>) -> Result<(T, Option<String>)> {
        let (int8, exact) = (self.with_auto(Policy::Int8), self.with_auto(Policy::Exact));
        let mut tried = Vec::new();
        let mut reasons: Vec<String> = Vec::new();
        for decode in [int8, Decode { routed: exact.routed, ..int8 }, Decode { core: exact.core, ..int8 }] {
            if decode == exact || tried.contains(&decode) { continue; }
            match launch(decode) {
                Ok(found) => return Ok((found, (!reasons.is_empty()).then(|| reasons.join("; and ")))),
                Err(error) => {
                    let NoInt8(why) = error.downcast::<NoInt8>()?;
                    // A mixed form lacks some of what both parts lack: the same programs are named once.
                    let mut parts = why.split("; ").flat_map(|part| part.split(". "));
                    if !parts.all(|part| reasons.iter().any(|known| known.contains(part))) { reasons.push(why); }
                }
            }
            tried.push(decode);
        }
        Ok((launch(exact)?, (!reasons.is_empty()).then(|| reasons.join("; and "))))
    }

    /// Striped dense-core row cap check for opt-in families (`auto` resolves to `exact`; Muse-Glimmer, GLM Flash and NemoChonk).
    pub fn check_dense_rows(self, decode_rows: usize) -> Result<()> {
        self.opt_in().check_dense_rows(decode_rows)
    }

    pub fn check_dense_rows_up_to(self, decode_rows: usize, max_rows: usize) -> Result<()> {
        self.opt_in().check_dense_rows_up_to(decode_rows, max_rows)
    }

    /// The check every plan and every engine makes before anything else: int8 is refused, with the name of the model
    /// at `snapshot`, where no package could have the programs for it.
    pub fn check_checkpoint(self, snapshot: &std::path::Path, family: &str, codebook: Option<Exl3Codebook>) -> Result<()> {
        if !self.int8() { return Ok(()); }
        let model = super::checkpoint::model_name(snapshot);
        if family == "deepseek_v41" && codebook == Some(Exl3Codebook::Mul1)
            && self.core != Mode::Int8 && self.routed == Mode::Int8 {
            return Ok(());
        }
        if family == "muse_glimmer" && codebook == Some(Exl3Codebook::FitqF32) {
            ensure!(
                self.core == Mode::Int8,
                "{model}: {KEY}={self} asks for routed int8 decode, and muse_glimmer is a dense model with no routed \
                 experts; set {KEY} to auto, exact, int8, or core:int8"
            );
            return Ok(());
        }
        if matches!(family, "deepseek_v41" | "nemochonk" | "glm5_flash" | "hy4_flash" | "glm54" | "ling33") && codebook == Some(Exl3Codebook::FitqF32) {
            return Ok(());
        }
        ensure!(family == "qwen4_moe" && codebook == Some(Exl3Codebook::FitqF32),
            "{model}: {KEY}={self} needs int8 decode programs, and CuteAFD has them for the FITQ 2.0 checkpoints of \
             qwen4_moe (core and routed), nemochonk (core and/or routed via {KEY}=core:int8, rtx:int8, or int8), \
             muse_glimmer (core-only via {KEY}=int8 or core:int8), and glm5_flash, hy4_flash, glm54, ling33 and deepseek_v41 FITQ (core and/or routed), \
             plus deepseek_v41 MUL1 (routed only via {KEY}=rtx:int8), not for this {} checkpoint of {family}; set {KEY} to exact to decode at 16 bits",
            codebook.map_or("non-EXL3".into(), |book| book.marker().to_uppercase()));
        Ok(())
    }
}

/// Why a launch can't decode at INT8: `int8` is refused with it, and it is the reason `auto` gives for 16 bits.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{KEY} asks for int8 decode, but {0}; set {KEY}=exact to decode at 16 bits")]
pub struct NoInt8(pub String);

/// What a launch decodes with: a resolved [`Request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decode {
    pub core: Policy,
    pub routed: Policy,
}

impl Decode {
    pub const EXACT: Self = Self { core: Policy::Exact, routed: Policy::Exact };
    pub const INT8: Self = Self { core: Policy::Int8, routed: Policy::Int8 };

    /// Whether any part runs int8.
    pub fn int8(self) -> bool { self != Self::EXACT }

    /// Striped dense-core row cap check (single-stripe `1..=64` or two-stripe `65..=128`; GLM Flash and NemoChonk).
    pub fn check_dense_rows(self, decode_rows: usize) -> Result<()> {
        self.check_dense_rows_up_to(decode_rows, STRIPED_MAX_ROWS)
    }

    /// Striped dense-core row cap check against an explicit family-supported striped ceiling
    /// (e.g. `FITQ_A8_DECODE_STRIPED_MAX_ROWS = 512` for Muse-Glimmer 8-stripe live decode).
    pub fn check_dense_rows_up_to(self, decode_rows: usize, max_rows: usize) -> Result<()> {
        if self.core != Policy::Int8 {
            return Ok(());
        }
        ensure!(
            (1..=max_rows).contains(&decode_rows),
            "{KEY}={self} needs DECODE_ROWS in 1..={max_rows}, got {decode_rows}: \
             the striped dense int8 decode path stops there"
        );
        Ok(())
    }

    /// The check of a launch whose decode lanes run as one INT8 launch each.
    pub fn check_one_launch(self, decode_rows: usize) -> Result<()> {
        ensure!(!self.int8() || (1..=MAX_ROWS as usize).contains(&decode_rows), NoInt8(format!("DECODE_ROWS is \
            {decode_rows} and the int8 decode kernels stop at {MAX_ROWS}")));
        Ok(())
    }

    /// The check of a family whose experts decode in INT8 on the cards only.
    pub fn check_spark_layers(self, spark_layers: bool) -> Result<()> {
        ensure!(self.routed == Policy::Exact || !spark_layers,
            NoInt8("this launch has experts on Sparks, which have no int8 decode path".into()));
        Ok(())
    }

    /// The check of the experts' rows, which run as [`RoutedPrograms::launches`].
    pub fn check_routed_rows(self, decode_rows: usize) -> Result<()> {
        ensure!(self.routed == Policy::Exact || (1..=STRIPED_MAX_ROWS).contains(&decode_rows), NoInt8(format!(
            "DECODE_ROWS is {decode_rows} and int8 decode of the routed experts stops at {STRIPED_MAX_ROWS} rows \
             (lower DECODE_ROWS, or keep the experts at 16 bits with {KEY}={})",
            Self { routed: Policy::Exact, ..self })));
        Ok(())
    }
}

impl Default for Decode {
    fn default() -> Self { Self::EXACT }
}
impl From<Decode> for Request {
    fn from(decode: Decode) -> Self {
        let mode = |policy| if policy == Policy::Int8 { Mode::Int8 } else { Mode::Exact };
        Self { core: mode(decode.core), routed: mode(decode.routed) }
    }
}

/// [`Request::resolve`]d for one launch, as a plan reports it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Decision {
    #[serde(serialize_with = "serialize_shown")]
    pub decode: Decode,
    /// Why an `auto` part runs at 16 bits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub why_exact: Option<String>,
}

/// The reason for 16 bits from the plan, for a server that gets the plan's answer instead of `auto`.
pub const WHY_ENV: &str = "CUTEAFD_EXL3_DECODE_WHY";

impl Decision {
    /// Why `auto` chose 16 bits, whether the server resolved it here or received the plan's answer.
    pub fn fallback_reason(&self) -> Option<String> {
        self.why_16_bits(std::env::var(WHY_ENV).ok())
    }

    /// The server's start line: what decode runs in and, as a warning, why an `auto` part runs at 16 bits.
    pub fn log(&self, requested: Request) {
        match self.fallback_reason() {
            Some(why) => tracing::warn!(%requested, decode = %self.decode, "EXL3 decode: {KEY}=auto takes {}, because {why}", self.exact_part()),
            None => tracing::info!(%requested, decode = %self.decode, "EXL3 decode"),
        }
    }

    /// What `auto` came to, for the plan's report. The launcher takes the reason from it (`scripts/launch/run-family.sh`).
    pub fn rule(&self) -> String {
        self.why_exact.as_ref().map_or("int8, which this launch and its programs can run".into(),
            |why| format!("{}, because {why}", self.exact_part()))
    }

    /// Which part runs at 16 bits. A family may decide on the core and on the experts separately.
    fn exact_part(&self) -> &'static str {
        match (self.decode.core, self.decode.routed) {
            (Policy::Int8, _) => "16 bits for the experts",
            (_, Policy::Int8) => "16 bits for the dense core",
            _ => "16 bits",
        }
    }

    /// The server's own reason, or the one of the plan (`planned`) if the server was started with a part at 16 bits.
    fn why_16_bits(&self, planned: Option<String>) -> Option<String> {
        self.why_exact.clone().or(planned.filter(|why| self.decode != Decode::INT8 && !why.is_empty()))
    }
}

fn serialize_shown<S: serde::Serializer>(decode: &Decode, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(decode)
}

impl Default for Request {
    fn default() -> Self { Self::AUTO }
}
impl FromStr for Request {
    type Err = String;
    /// `auto`, `int8` or `exact`, or `part:mode` items separated by commas: parts `core`, `rtx` and `sparks`.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let mode = |mode: Option<Mode>| mode.unwrap_or(Mode::Exact);
        super::fitq_prefill::parse_parts(KEY, &[Mode::Auto, Mode::Int8, Mode::Exact], value)
            .map(|(core, routed)| Self { core: mode(core), routed: mode(routed) })
    }
}
fn show_parts<T: fmt::Display + PartialEq>(f: &mut fmt::Formatter<'_>, core: T, routed: T) -> fmt::Result {
    if core == routed { core.fmt(f) } else { write!(f, "core:{core},rtx:{routed}") }
}
impl fmt::Display for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { show_parts(f, self.core, self.routed) }
}
impl fmt::Display for Decode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { show_parts(f, self.core, self.routed) }
}

/// The programs a launch's routed experts run: prefill and decode, each resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedPrograms {
    pub prefill: Policy,
    pub decode: Policy,
    /// 16-bit decode steps of up to [`C6_MAX_ROWS`] rows run a FITQ 2.0 slot package's `m<capacity>-c6` programs
    /// (the `c6_decode` of the checkpoint's [`SlotPrograms`](crate::formats::fitq2::SlotPrograms)).
    pub c6_decode: bool,
}
impl From<Policy> for RoutedPrograms {
    /// Decode at 16 bits.
    fn from(prefill: Policy) -> Self { Self { prefill, decode: Policy::Exact, c6_decode: false } }
}
impl RoutedPrograms {
    /// The V4.1 Spark owner ladder. A8 and A16 prefill use the same capacities.
    pub fn v41_int8_exports() -> Result<Vec<u32>> {
        Self { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: false }
            .capacities(cuteafd_core::Exl3RowPolicy::Nearest, 4096)
    }

    /// What the Sparks run beside cards that run these. C6 has programs for the cards only.
    pub fn for_sparks(self) -> Self { Self { c6_decode: false, ..self } }

    /// Staged weights serve both paths, so either INT8 program needs the A8 checkpoint contract.
    pub fn staging_policy(self) -> Policy {
        if self.decode.routed() { Policy::Int8 } else { self.prefill }
    }

    /// Spark workers bind a single shared ladder for all lanes. Never admit a decode
    /// lane wider than its two launches or price an old m80 owner for m64.
    pub fn check_spark_executions(self, executions: &cuteafd_core::SparkExecutions) -> Result<()> {
        ensure!(!self.c6_decode, "the C6 slot kernel requires SM120");
        if self.decode == Policy::Int8 {
            executions.validate()?;
            ensure!(executions.decode.iter().all(|lane| lane.capacity as usize <= STRIPED_MAX_ROWS),
                "Spark INT8 decode and verify lanes stop at {STRIPED_MAX_ROWS} rows");
            let exports = self.capacities(cuteafd_core::Exl3RowPolicy::Nearest, 4096)?;
            for extent in executions.owners() {
                ensure!(exports.iter().find(|&&c| c >= extent.capacity) == Some(&extent.compiled),
                    "Spark INT8 {:?} owner of {} rows has the wrong covering export m{}",
                    extent.owner, extent.capacity, extent.compiled);
            }
        }
        Ok(())
    }

    /// Whether a capacity is one of the INT8 decode exports.
    pub fn a8_decode(self, capacity: u32) -> bool { self.decode == Policy::Int8 && capacity <= MAX_ROWS }

    /// Whether a capacity is one of a slot package's C6 decode exports.
    pub fn c6(self, capacity: u32) -> bool {
        self.c6_decode && self.decode == Policy::Exact && capacity <= C6_MAX_ROWS
    }

    /// The slot kernel a capacity runs over a FITQ 2.0 slot package.
    pub fn slot_kernel(self, capacity: u32) -> SlotKernel {
        self.slot_kernel_for(capacity, false)
    }

    /// The slot kernel a capacity runs over a FITQ 2.0 slot package, accounting for opt-in
    /// ragged siblings (`#1537`, where A16 decode runs the generic kernel, never C6).
    pub fn slot_kernel_for(self, capacity: u32, ragged: bool) -> SlotKernel {
        if self.a8_decode(capacity) { SlotKernel::A8Decode }
        else if !ragged && self.c6(capacity) { SlotKernel::C6Decode }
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

    /// The least capacity a prefill step of `rows` rows needs where its row count would pick an INT8 decode program and
    /// the launch prefills at 16 bits: the first prefill capacity. A prompt's rows then get the same bits alone and
    /// beside other prompts. `None` leaves the step to its row count, and so does an executor of at most [`MAX_ROWS`]
    /// rows, which binds no prefill capacity: all its steps run the INT8 decode programs.
    pub fn short_prefill_capacity(self, rows: usize) -> Option<usize> {
        (self.decode == Policy::Int8 && self.prefill == Policy::Exact && rows <= MAX_ROWS as usize)
            .then_some(ROUTED_DECODE_ROWS as usize + 1)
    }

    /// The rows of each launch of a step, in order. A decode step of 65 to [`STRIPED_MAX_ROWS`] rows has no INT8 program
    /// that holds it and runs as two; every other step is one launch. No row depends on another, so two launches write
    /// the bits of one.
    pub fn launches(self, prefill: bool, rows: usize) -> impl Iterator<Item = Range<usize>> + Clone {
        let split = self.decode == Policy::Int8 && !prefill && rows <= STRIPED_MAX_ROWS;
        let most = if split { MAX_ROWS as usize } else { rows.max(1) };
        (0..rows).step_by(most).map(move |first| first..(first + most).min(rows))
    }

    /// Decode binaries shared by decode lanes and the short steps of prefill lanes.
    pub fn int8_decode_capacities(rows: usize) -> &'static [u32] {
        let smaller = ROUTED_CAPACITIES.partition_point(|&cap| (cap as usize) < rows);
        &ROUTED_CAPACITIES[..(smaller + 1).min(ROUTED_CAPACITIES.len())]
    }

    pub fn int8_decode_export(capacity: u32) -> String {
        format!("m{capacity}-a8-decode")
    }

    /// The capacities an executor of `rows` rows binds, by ascending rows. With INT8 decode, launches above [`MAX_ROWS`]
    /// rows run the prefill programs, so an executor of 65 to [`ROUTED_DECODE_ROWS`] rows binds the first of those, m256.
    /// One that only decodes never runs it and still pays for its scratch.
    pub fn capacities(self, ladder: cuteafd_core::Exl3RowPolicy, rows: usize) -> Result<Vec<u32>> {
        if self.decode == Policy::Exact { return Ok(ladder.capacities(rows)?); }
        if rows <= MAX_ROWS as usize {
            return Ok(Self::int8_decode_capacities(rows).to_vec());
        }
        let prefill = ladder.capacities(rows.max(ROUTED_DECODE_ROWS as usize + 1))?;
        Ok(ROUTED_CAPACITIES.into_iter().chain(prefill.into_iter().filter(|&capacity| capacity > ROUTED_DECODE_ROWS)).collect())
    }

    /// [`Self::capacities`] of one expert package on a card. With `decode_only` it leaves out the FITQ WS A8 prefill
    /// programs, for a package none of whose layers runs them
    /// ([`crate::formats::fitq2::RoutedLayerStaging::runs_ws_a8_prefill`]); what is left are the first capacities.
    pub fn package_capacities(self, ladder: cuteafd_core::Exl3RowPolicy, rows: usize, decode_only: bool) -> Result<Vec<u32>> {
        let mut capacities = self.capacities(ladder, rows)?;
        if decode_only { capacities.retain(|&capacity| self.slot_kernel(capacity) != SlotKernel::A8Prefill); }
        Ok(capacities)
    }

    /// The programs' name in a memory table.
    pub fn label(self) -> String {
        match self.decode {
            Policy::Exact => format!("{:?}", self.prefill),
            Policy::Int8 => format!("{:?}, int8 decode", self.prefill),
        }
    }

    /// The export directory name of a capacity (uniform `ragged = false`).
    pub fn export(self, capacity: u32) -> String {
        self.export_for(capacity, false)
    }

    /// The export directory name of a capacity, selecting `-ragged` sibling directories when
    /// `ragged == true` (`m<c>-ragged`, `m<c>-a8-ragged`, `m<c>-a8-decode-ragged`; never C6).
    pub fn export_for(self, capacity: u32, ragged: bool) -> String {
        if !ragged {
            if self.a8_decode(capacity) { Self::int8_decode_export(capacity) }
            else if self.c6(capacity) { format!("m{capacity}-c6") }
            else { self.prefill.routed_export(capacity) }
        } else if self.a8_decode(capacity) {
            format!("m{capacity}-a8-decode-ragged")
        } else if self.prefill.routed_a8(capacity) {
            format!("m{capacity}-a8-ragged")
        } else {
            format!("m{capacity}-ragged")
        }
    }

    /// The export of a capacity records that capacity, and the activations and the phase it runs.
    pub fn check_export(self, capacity: u32, manifest: &serde_json::Value) -> Result<()> {
        self.check_export_for(capacity, manifest, false)
    }

    /// [`Self::check_export`] enforcing exact `ragged` parity (`manifest["ragged"] == true` iff
    /// `ragged`, absent otherwise) and ragged generic decode (no C6).
    pub fn check_export_for(self, capacity: u32, manifest: &serde_json::Value, ragged: bool) -> Result<()> {
        check_capacity(capacity, manifest)?;
        let export_ragged = manifest_ragged(manifest)?;
        ensure!(
            export_ragged == ragged,
            "EXL3 {} export {} a ragged program, and the launch needs ragged={ragged}",
            self.export_for(capacity, ragged),
            if export_ragged { "is" } else { "is not" }
        );
        let slots = Fitq2SlotsRecord::export_of(manifest)?;
        ensure!(
            !(!ragged && self.c6(capacity)) || slots.is_some(),
            "EXL3 {} export is not a FITQ 2.0 slot program",
            self.export_for(capacity, ragged)
        );
        if ragged {
            ensure!(
                slots.is_some(),
                "EXL3 {} ragged export must be a FITQ 2.0 slot program",
                self.export_for(capacity, ragged)
            );
        }
        if let Some(slots) = slots {
            let kernel = self.slot_kernel_for(capacity, ragged);
            ensure!(
                slots.kernel == kernel,
                "EXL3 {} export runs the {:?} slot kernel, and the launch needs {kernel:?}",
                self.export_for(capacity, ragged),
                slots.kernel
            );
        }
        let decode = manifest_a8_decode(manifest)?;
        ensure!(
            decode == self.a8_decode(capacity),
            "EXL3 m{capacity} export {} an int8 decode program, and the launch needs {}",
            if decode { "is" } else { "is not" },
            self.export_for(capacity, ragged)
        );
        if decode { return Ok(()); }
        let a8 = super::fitq_prefill::manifest_a8(manifest)?;
        ensure!(
            a8 == self.prefill.routed_a8(capacity),
            "EXL3 m{capacity} export activations differ from routed prefill {}",
            self.prefill
        );
        super::fitq_prefill::check_a8_form(manifest)
    }
}

/// Parse the strict optional boolean `ragged` field from an EXL3 export manifest (`#1537`):
/// omitted means `false`, `true` means `true`, any other value (including explicit `false`) is refused.
pub fn manifest_ragged(manifest: &serde_json::Value) -> Result<bool> {
    match manifest.get("ragged") {
        None => Ok(false),
        Some(serde_json::Value::Bool(true)) => Ok(true),
        Some(other) => anyhow::bail!("invalid EXL3 ragged flag {other} (omit unless true)"),
    }
}

/// An export under the name of a capacity is a program of that capacity: another's buffers would be priced, and its
/// kernel skips rows above its own.
pub fn check_capacity(capacity: u32, manifest: &serde_json::Value) -> Result<()> {
    ensure!(manifest["capacity"].as_u64() == Some(capacity.into()), "the EXL3 m{capacity} export records capacity {}",
        manifest["capacity"]);
    Ok(())
}

/// One class covers all of its native widths. Only the activation path changes
/// between a generic decode, a warp-specialized prefill and a MUL1 INT8 decode.
fn native_slot_kernel(manifest: &serde_json::Value) -> Result<Option<SlotKernel>> {
    use cuteafd_loader_io::formats::fitq2::slots::{SLOT_ABI_VERSION, SLOT_COUNT};
    let record = &manifest["exl3_slots"];
    if record.is_null() { return Ok(None); }
    let book = Exl3Codebook::manifest_codebook(manifest)?;
    let menu = book.native_slot_menu().ok_or_else(|| anyhow::anyhow!("invalid native EXL3 slot class"))?;
    let rows = manifest["capacity"].as_u64().unwrap_or_default();
    let kernel = if manifest["a8_decode"] == true {
        ensure!(book == Exl3Codebook::Mul1, "native int8 decode requires MUL1");
        SlotKernel::A8Decode
    } else if rows > u64::from(ROUTED_DECODE_ROWS) {
        SlotKernel::A16Prefill
    } else {
        SlotKernel::A16Decode
    };
    ensure!(manifest["fitq2_slots"].is_null() && manifest["fitq_abi"].is_null()
        && manifest["fitq2_routed_layout"].is_null()
        && manifest["native_info_version"] == cuteafd_ffi::SLOT_NATIVE_INFO_VERSION
        && manifest["bits"] == serde_json::json!(menu)
        && record["abi_version"] == SLOT_ABI_VERSION && record["slot_count"] == SLOT_COUNT
        && record["slot_class"] == book.marker() && record["menu"] == manifest["bits"]
        && record["tile_order"] == "input_major" && record["path"] == kernel.path()
        && record["kernel"] == serde_json::json!(kernel.kernel()) && record["fitq_code_menu"].is_null(),
        "invalid native {} {kernel:?} slot contract", book.marker());
    if !kernel.a8() {
        let prefill = kernel.prefill();
        let block = if prefill { 64 } else { 8 };
        ensure!(rows > 0 && manifest["decode_capacity"] == !prefill && manifest["direct"] == false
            && manifest["requires_route_preparation"] == true
            && (manifest["activations"].is_null() || manifest["activations"] == "a16")
            && (manifest["input_format"].is_null() || manifest["input_format"] == "bf16")
            && (manifest["descriptor_rows"].is_null() || manifest["descriptor_rows"] == 3)
            && (manifest["warp_specialized"] == prefill || !prefill && manifest["warp_specialized"].is_null())
            && (manifest["route_block"] == block || !prefill && manifest["route_block"].is_null())
            && ["fitq_ws_a8", "a8_form", "row_addresses", "token_major_rotation", "decode_schedule",
                "mul1_routed_decode", "segment_geometry", "fc2_dtype"].iter()
                .all(|&key| manifest[key].is_null() || manifest[key] == false),
            "native {} {kernel:?} needs packed BF16 input and ordinary A16 weights at m{rows}", book.marker());
    }
    Ok(Some(kernel))
}

/// An installed standalone A16 rank carries one native menu across decode and
/// prefill. V4.1 INT8 siblings of paired packages remain independent.
pub fn native_a16_package(manifests: &[serde_json::Value]) -> Result<Option<Exl3Codebook>> {
    let native = |m: &serde_json::Value| !m["exl3_slots"].is_null() && m["a8_decode"] != true;
    let Some(first) = manifests.iter().find(|m| native(m)) else { return Ok(None) };
    let book = Exl3Codebook::manifest_codebook(first)?;
    for m in manifests {
        ensure!(native(m), "native EXL3 A16 package mixes slot and other programs");
        book.check_aot_codebook(m)?;
        native_slot_kernel(m)?;
    }
    Ok(Some(book))
}

/// A catalog can require the standalone menu or supply ordinary resident tiers for
/// an explicitly installed slot export. A paired program cannot serve a full menu.
pub fn native_a16_for_tiers(manifests: &[serde_json::Value], tiers: Option<&[usize]>) -> Result<Option<Exl3Codebook>> {
    let book = native_a16_package(manifests)?;
    if let Some(tiers) = tiers {
        if let Some(native) = book {
            ensure!(native.native_slot_menu() == Some(tiers) || native.accepts_native_tiers(tiers),
                "native {} slots cannot bind tiers {tiers:?}", native.marker());
        } else {
            ensure!(![Exl3Codebook::Mul1, Exl3Codebook::Mcg].iter().any(|b| b.native_slot_menu() == Some(tiers)),
                "EXL3 menu {tiers:?} requires standalone native A16 exports");
        }
    }
    Ok(book)
}

/// Whether an EXL3 export is a routed INT8 decode program (`a8_decode`). A record that contradicts itself is an error,
/// so placement never sizes an export the engine rejects at startup.
pub fn manifest_a8_decode(manifest: &serde_json::Value) -> Result<bool> {
    let slots = Fitq2SlotsRecord::export_of(manifest)?.map(|slots| slots.kernel);
    let mul1 = native_slot_kernel(manifest)? == Some(SlotKernel::A8Decode);
    match manifest.get("a8_decode") {
        None => {
            ensure!(slots != Some(SlotKernel::A8Decode), "a FITQ 2.0 slot export of the int8 decode path records no a8_decode");
            return Ok(false);
        }
        Some(serde_json::Value::Bool(true)) => {}
        Some(other) => anyhow::bail!("invalid EXL3 a8_decode {other}"),
    }
    ensure!(mul1 || slots == Some(SlotKernel::A8Decode), "an EXL3 int8 decode export carries the {slots:?} slot kernel");
    let absent = |key: &str| manifest.get(key).is_none_or(|value| value.is_null() || value == false);
    ensure!(manifest["activations"] == "a8" && manifest["decode_capacity"] == true
        && manifest["direct"] == false && (mul1 || manifest["codebook"] == "fitq" && manifest["fitq_abi"] == 1)
        && manifest["capacity"].as_u64().is_some_and(|capacity| ROUTED_CAPACITIES.map(u64::from).contains(&capacity))
        && ["fitq_ws_a8", "a8_form", "warp_specialized", "row_addresses", "token_major_rotation", "decode_schedule",
            "route_block"].into_iter().all(absent),
        "an EXL3 int8 decode export must be a packed slot decode program of {ROUTED_CAPACITIES:?} rows without a \
         prefill contract");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::Exl3RowPolicy;
    use serde_json::json;

    const EXACT: Request = Request { core: Mode::Exact, routed: Mode::Exact };
    const INT8: Request = Request { core: Mode::Int8, routed: Mode::Int8 };
    const CORE: Request = Request { core: Mode::Int8, routed: Mode::Exact };
    const ROUTED: Request = Request { core: Mode::Exact, routed: Mode::Int8 };

    #[test]
    fn a_decode_only_package_leaves_out_exactly_the_int8_prefill_programs() {
        let ladder = cuteafd_core::Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::LING33_UNCLAMPED);
        let programs = |prefill, decode| RoutedPrograms { prefill, decode, c6_decode: false };
        for (rows, all) in [(64, &[1, 16, 64][..]), (128, &[1, 16, 64, 256]), (2752, &[1, 16, 64, 256, 1024, 2048, 2752])] {
            let int8 = programs(Policy::Int8, Policy::Int8);
            assert_eq!(int8.package_capacities(ladder, rows, false).unwrap(), all);
            assert_eq!(int8.package_capacities(ladder, rows, true).unwrap(), [1, 16, 64]);
            // 16-bit prefill programs may run on a partial layer, so they stay.
            assert_eq!(programs(Policy::Exact, Policy::Int8).package_capacities(ladder, rows, true).unwrap(), all);
        }
    }

    #[test]
    fn mul1_decode_slots_are_opt_in_and_require_the_native_contract() {
        let programs = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: false };
        let manifest = json!({
            "capacity": 16, "activations": "a8", "decode_capacity": true, "a8_decode": true,
            "direct": false, "codebook": "mul1", "native_info_version": 4, "bits": [2, 25, 3, 4, 5, 6],
            "exl3_slots": {"abi_version": 1, "slot_count": 4, "slot_class": "mul1",
                "menu": [2, 25, 3, 4, 5, 6], "tile_order": "input_major", "path": "a8_decode"}
        });
        programs.check_export(16, &manifest).unwrap();
        assert!(RoutedPrograms::from(Policy::Exact).check_export(16, &manifest).is_err());
        for path in ["/bits", "/native_info_version", "/a8_decode", "/exl3_slots/menu", "/exl3_slots/path",
            "/exl3_slots/tile_order", "/exl3_slots/slot_count", "/exl3_slots/abi_version", "/exl3_slots/slot_class"] {
            let mut bad = manifest.clone();
            *bad.pointer_mut(path).unwrap() = json!(null);
            assert!(programs.check_export(16, &bad).is_err(), "{path}");
        }
    }

    #[test]
    fn v41_fitq2_decode_defaults_only_auto_parts() {
        for (text, expected) in [
            ("auto", INT8), ("exact", EXACT), ("core:auto", CORE), ("rtx:auto", ROUTED),
            ("core:exact,sparks:auto", ROUTED), ("core:auto,rtx:exact", CORE),
            ("core:int8", CORE), ("rtx:int8", ROUTED),
        ] {
            assert_eq!(text.parse::<Request>().unwrap().v41_fitq2(), expected.opt_in(), "{text}");
        }
    }

    /// The launcher gives the server the plan's answer, so the plan's reason for 16 bits comes with it.
    #[test]
    fn partial_decode_requests_obey_the_mounted_activation_block() {
        use cuteafd_loader_io::formats::fitq2::A8Block::{Default, WholeToken, Block};
        for mode in ["core:auto,rtx:int8", "core:int8,rtx:auto", "core:auto", "rtx:auto"] {
            let request = mode.parse::<Request>().unwrap();
            for block in [Default, Block(128)] {
                assert_eq!(request.for_a8_block(block).unwrap(), request);
            }
            for block in [WholeToken, Block(64)] {
                let resolved = request.for_a8_block(block);
                if mode.contains("int8") {
                    assert!(resolved.unwrap_err().to_string().contains("a8_block_size=128"));
                } else {
                    assert_eq!(resolved.unwrap(), Request::EXACT);
                }
            }
        }
    }

    #[test]
    fn a_server_at_16_bits_has_the_reason_of_the_plan() {
        let core = Decode { core: Policy::Int8, routed: Policy::Exact };
        let decision = |decode, why: Option<&str>| Decision { decode, why_exact: why.map(Into::into) };
        for (decision, planned, want) in [
            (decision(Decode::EXACT, None), Some("no program"), Some("no program")),
            (decision(Decode::EXACT, Some("its own")), Some("no program"), Some("its own")),
            (decision(Decode::EXACT, Some("its own")), None, Some("its own")),
            (decision(Decode::EXACT, None), None, None),
            (decision(Decode::EXACT, None), Some(""), None),
            (decision(core, None), Some("no program"), Some("no program")),
            (decision(core, None), None, None),
            (decision(Decode::INT8, None), Some("no program"), None),
        ] {
            assert_eq!(decision.why_16_bits(planned.map(Into::into)).as_deref(), want, "{decision:?} {planned:?}");
        }
        let experts = Decode { core: Policy::Exact, routed: Policy::Int8 };
        for (decode, rule) in [(Decode::EXACT, "16 bits, because no program"), (core, "16 bits for the experts, because no program"),
            (experts, "16 bits for the dense core, because no program")] {
            assert_eq!(decision(decode, Some("no program")).rule(), rule);
        }
        assert_eq!(decision(Decode::INT8, None).rule(), "int8, which this launch and its programs can run");
    }

    #[test]
    fn the_key_takes_the_prefill_form_and_defaults_to_auto() {
        assert_eq!(Request::default(), Request::AUTO);
        for (value, request, shown) in [("auto", Request::AUTO, "auto"), ("exact", EXACT, "exact"), ("int8", INT8, "int8"),
            ("core:int8", CORE, "core:int8,rtx:exact"), ("rtx:int8", ROUTED, "core:exact,rtx:int8"),
            ("sparks:int8", ROUTED, "core:exact,rtx:int8"), ("core:int8,rtx:int8", INT8, "int8"),
            ("core:auto,rtx:auto", Request::AUTO, "auto"), ("core:exact", EXACT, "exact"),
            ("core:auto", Request { core: Mode::Auto, ..EXACT }, "core:auto,rtx:exact"),
            ("core:int8,rtx:auto", Request { routed: Mode::Auto, ..CORE }, "core:int8,rtx:auto")] {
            assert_eq!(value.parse::<Request>().unwrap(), request, "{value}");
            assert_eq!(request.to_string(), shown);
            assert_eq!(shown.parse::<Request>().unwrap(), request, "{shown} round trips");
        }
        for (value, why) in [("", ""), ("a8", ""), ("core:a8", "unknown mode \"a8\""),
            ("gpu:int8", "unknown part \"gpu\""), ("rtx:int8,sparks:exact", "run one mode"), ("core:int8,core:int8", "given twice")] {
            let error = value.parse::<Request>().unwrap_err();
            assert!(error.starts_with("EXL3_DECODE must be auto, int8 or exact, or part:mode items separated by commas \
                (parts core, rtx and sparks; modes auto, int8 and exact), got") && error.contains(why), "{value}: {error}");
        }
    }

    #[test]
    fn auto_parts_take_int8_where_the_launch_can_and_nothing_else_changes() {
        // A launch by which parts it can run at int8.
        let launch = |core: bool, routed: bool| move |decode: Decode| {
            ensure!(core || decode.core == Policy::Exact, NoInt8("no core program".into()));
            ensure!(routed || decode.routed == Policy::Exact, NoInt8("no routed program".into()));
            Ok(decode)
        };
        for (asked, core, routed, runs, why) in [
            ("auto", true, true, "int8", None),
            ("auto", true, false, "core:int8,rtx:exact", Some("no routed program")),
            ("auto", false, true, "core:exact,rtx:int8", Some("no core program")),
            ("auto", false, false, "exact", Some("no core program; and no routed program")),
            ("core:int8,rtx:auto", true, false, "core:int8,rtx:exact", Some("no routed program")),
            ("core:exact,rtx:auto", true, false, "exact", Some("no routed program")),
            ("exact", true, true, "exact", None),
            ("exact", false, false, "exact", None),
            ("int8", true, true, "int8", None),
            ("rtx:int8", false, true, "core:exact,rtx:int8", None),
            ("core:int8", true, false, "core:int8,rtx:exact", None),
            ("core:auto", true, false, "core:int8,rtx:exact", None),
            ("core:auto,rtx:int8", false, true, "core:exact,rtx:int8", Some("no core program")),
        ] {
            let request: Request = asked.parse().unwrap();
            let (decode, reason) = request.resolve(launch(core, routed)).unwrap();
            assert_eq!((decode.to_string().as_str(), reason.as_deref()), (runs, why), "{asked}, core {core}, routed {routed}");
            // What was resolved, asked for by name, starts and stays what it is.
            let (again, reason) = Request::from(decode).resolve(launch(core, routed)).unwrap();
            assert_eq!((again, reason), (decode, None));
        }
        for (asked, core, routed) in [("int8", true, false), ("int8", false, true), ("rtx:int8", true, false),
            ("core:int8", false, true), ("core:auto,rtx:int8", true, false)] {
            let error = asked.parse::<Request>().unwrap().resolve(launch(core, routed)).unwrap_err();
            assert!(error.is::<NoInt8>() && error.to_string().contains("set EXL3_DECODE=exact"), "{asked}: {error}");
        }
        // Both parts refused for reasons of their own: both are named, and each reason once.
        let (decode, why) = Request::AUTO.resolve(|decode| {
            ensure!(decode.routed == Policy::Exact, NoInt8("fq5 experts".into()));
            ensure!(decode.core == Policy::Exact, NoInt8("two sign records".into()));
            Ok(decode)
        }).unwrap();
        assert_eq!((decode, why.as_deref()), (Decode::EXACT, Some("fq5 experts; and two sign records")));
        // Both lack programs: the first reason names them all.
        let (decode, why) = Request::AUTO.resolve(|decode| {
            let missing = [(decode.routed, "no m1; no m16"), (decode.core, "no core")].into_iter()
                .filter(|(policy, _)| *policy == Policy::Int8).map(|(_, program)| program).collect::<Vec<_>>();
            ensure!(missing.is_empty(), NoInt8(format!("{}. Another build has them", missing.join("; "))));
            Ok(decode)
        }).unwrap();
        assert_eq!((decode, why.as_deref()), (Decode::EXACT, Some("no m1; no m16; no core. Another build has them")));
        // A launch that can't start at all fails with its own error, not with one about int8.
        let error = Request::AUTO.resolve(|decode| -> Result<()> {
            ensure!(!decode.int8(), NoInt8("no program".into()));
            anyhow::bail!("the package is missing")
        }).unwrap_err();
        assert_eq!(error.to_string(), "the package is missing");
        // Nor is an error of one mixed form hidden by the other, which could start.
        for broken in ["core:int8,rtx:exact", "core:exact,rtx:int8"] {
            let error = Request::AUTO.resolve(|decode| {
                ensure!(decode.to_string() != broken, "{broken} can't be read");
                ensure!(decode == Decode::EXACT, NoInt8("no program".into()));
                Ok(())
            }).unwrap_err();
            assert_eq!(error.to_string(), format!("{broken} can't be read"));
        }
        // A broken package is no reason for 16 bits, though they could start.
        let error = Request::AUTO.resolve(|decode| {
            ensure!(!decode.int8(), "m16-a8-decode/v41_exl3.json: EOF while parsing");
            Ok(())
        }).unwrap_err();
        assert!(error.to_string().starts_with("m16-a8-decode/v41_exl3.json"), "{error}");
    }

    #[test]
    fn int8_is_refused_wherever_it_has_no_programs() {
        use Exl3Codebook::{FitqF32, Mcg, Mul1};
        let snapshot = std::path::Path::new("/hub/models--org--Model/snapshots/abc");
        for family in ["qwen4_moe", "muse_glimmer", "glm5_flash", "glm54", "ling33", "nemochonk", "hy4_flash", "deepseek_v41"] {
            for codebook in [None, Some(FitqF32), Some(Mcg), Some(Mul1)] {
                for request in [Request::AUTO, EXACT] { request.check_checkpoint(snapshot, family, codebook).unwrap(); }
                for request in [INT8, CORE, ROUTED] {
                    let asked = request.check_checkpoint(snapshot, family, codebook);
                    if family == "deepseek_v41" && codebook == Some(Mul1) && request == ROUTED {
                        asked.unwrap();
                        continue;
                    }
                    if codebook == Some(FitqF32)
                        && (matches!(family, "qwen4_moe" | "nemochonk" | "glm5_flash" | "hy4_flash" | "glm54" | "ling33")
                            || family == "deepseek_v41"
                            || (family == "muse_glimmer" && matches!(request, INT8 | CORE)))
                    {
                        asked.unwrap();
                        continue;
                    }
                    let error = asked.unwrap_err().to_string();
                    if family == "muse_glimmer" && codebook == Some(FitqF32) {
                        assert!(error.contains("dense model with no routed experts"), "{error}");
                        continue;
                    }
                    assert!(error.starts_with(&format!("org/Model: EXL3_DECODE={request} needs int8 decode programs"))
                        && error.contains(family), "{error}");
                    assert!(error.contains(&format!("checkpoint of {family}")) && error.contains("set EXL3_DECODE to exact"), "{error}");
                }
            }
        }
        for decode in [INT8, CORE, ROUTED].map(|request| request.with_auto(Policy::Exact)) {
            decode.check_one_launch(64).unwrap();
            assert!(decode.check_one_launch(128).unwrap_err().to_string().contains("DECODE_ROWS is 128 and the int8 decode \
                kernels stop at 64"));
            assert_eq!(decode.check_spark_layers(true).is_err(), decode.routed == Policy::Int8, "Spark experts");
            for rows in [1, 64, 65, 128] { decode.check_routed_rows(rows).unwrap(); }
            let wide = decode.check_routed_rows(129);
            assert_eq!(wide.is_err(), decode.routed == Policy::Int8);
            if let Err(error) = wide {
                assert!(error.is::<NoInt8>() && error.to_string().contains("DECODE_ROWS is 129 and int8 decode of the routed \
                    experts stops at 128 rows"), "{error}");
                let exact = Decode { routed: Policy::Exact, ..decode };
                assert!(error.to_string().contains(&format!("EXL3_DECODE={exact})")), "{error}");
            }
        }
        Decode::EXACT.check_one_launch(128).unwrap();
    }

    #[test]
    fn a_wide_int8_decode_step_is_two_launches_of_decode_programs() {
        for prefill in [Policy::Exact, Policy::Int8] {
            for decode in [Policy::Exact, Policy::Int8] {
                let programs = RoutedPrograms { prefill, decode, c6_decode: false };
                for rows in 1..=300 {
                    let of = |prefill| programs.launches(prefill, rows).collect::<Vec<_>>();
                    let two = decode == Policy::Int8 && (65..=128).contains(&rows);
                    assert_eq!(of(false), if two { vec![0..64, 64..rows] } else { vec![0..rows] }, "{rows} decode rows");
                    assert_eq!(of(true), [0..rows], "{rows} prefill rows");
                }
                assert_eq!(programs.launches(false, 0).count(), 0);
            }
        }
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        for rows in 1..=128 {
            // What the decode lane of a Spark or a card binds holds every launch without a prefill program.
            let bound = programs.capacities(Exl3RowPolicy::Nearest, rows).unwrap();
            for launch in programs.launches(false, rows) {
                let capacity = *bound.iter().find(|&&capacity| capacity as usize >= launch.len()).unwrap();
                assert!(programs.a8_decode(capacity), "{rows} rows: {launch:?} runs m{capacity}");
            }
        }
    }

    #[test]
    fn spark_decode_lanes_take_two_launches_and_no_more() {
        let programs = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        let lane = |capacity, compiled| {
            let mut executions = cuteafd_core::SparkExecutions::admit(&[capacity], 256, 256, 1, &[compiled, 256]).unwrap();
            executions.decode[0].compiled_capacity = compiled;
            programs.check_spark_executions(&executions)
        };
        for (rows, compiled) in [(1, 1), (63, 64), (64, 64), (65, 256), (127, 256), (128, 256)] {
            lane(rows, compiled).unwrap();
            // The worker prices what it binds, so a lane that names another program is refused.
            assert!(lane(rows, if compiled == 256 { 128 } else { 256 }).is_err(), "{rows} rows");
        }
        assert!(lane(129, 256).unwrap_err().to_string().contains("stop at 128 rows"));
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
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass::M;
        let kernel = SlotKernel::A8Decode;
        let decode = json!({"activations": "a8", "a8_decode": true, "codebook": "fitq", "fitq_abi": 1,
            "decode_capacity": true, "direct": false, "capacity": 16, "bits": M.menu(), "native_info_version": 4,
            "fitq2_routed_layout": "option_c_input_major",
            "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": M.name(), "menu": kernel.menu(M),
                "fitq_code_menu": kernel.menu_mask(M), "tile_order": "input_major", "path": kernel.path()}});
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
            ("capacity", json!(80)), ("fitq_ws_a8", json!({})), ("warp_specialized", json!(true)),
            ("route_block", json!(64)), ("fitq2_slots", json!({})), ("fitq2_slots", json!(null)),
            ("decode_schedule", json!("l2=1"))] {
            let mut broken = decode.clone();
            broken[key] = value;
            assert!(manifest_a8_decode(&broken).is_err(), "{key}");
        }
    }

    /// A package holds programs of its own class only.
    #[test]
    fn a_slot_export_is_of_the_class_its_bits_name() {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass::{self, M, X};
        let manifest = |package: SlotClass, class: SlotClass| {
            let kernel = SlotKernel::A8Decode;
            json!({"capacity": 16, "codebook": "fitq", "fitq_abi": 1, "direct": false, "decode_capacity": true,
                "native_info_version": 4, "bits": package.menu(), "activations": "a8", "a8_decode": true,
                "fitq2_routed_layout": "option_c_input_major",
                "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": class.name(), "menu": kernel.menu(class),
                    "fitq_code_menu": kernel.menu_mask(class), "tile_order": "input_major", "path": kernel.path()}})
        };
        let int8 = RoutedPrograms { decode: Policy::Int8, ..Policy::Int8.into() };
        for class in [M, X] {
            let manifest = manifest(class, class);
            assert!(manifest_a8_decode(&manifest).unwrap());
            int8.check_export(16, &manifest).unwrap();
            assert_eq!(Fitq2SlotsRecord::export_of(&manifest).unwrap().unwrap().class, class);
        }
        for (package, class) in [(M, X), (X, M)] {
            assert!(manifest_a8_decode(&manifest(package, class)).is_err(), "{package:?} holds {class:?}");
        }
        let mut other = manifest(X, X);
        other["fitq2_slots"]["path"] = json!("a8_prefill");
        assert!(manifest_a8_decode(&other).is_err());
    }

    #[test]
    fn every_capacity_of_a_slot_package_takes_its_own_kernel_only() {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        let manifest = |capacity: u32, kernel: SlotKernel| {
            let mut manifest = json!({"capacity": capacity, "codebook": "fitq", "fitq_abi": 1, "direct": false,
                "decode_capacity": !kernel.prefill(), "native_info_version": 4, "bits": SlotClass::M.menu(),
                "fitq2_routed_layout": "option_c_input_major",
                "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": "M", "menu": kernel.menu(SlotClass::M),
                    "fitq_code_menu": kernel.menu_mask(SlotClass::M), "tile_order": "input_major", "path": kernel.path()}});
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
