//! Int8 prefill of EXL3 checkpoints (`EXL3_PREFILL`, #491, #587, #898): prefill steps run INT8 activations (A8).
//! Decode and verify run exact (A16) unless [`EXL3_DECODE`](super::fitq_decode) asks otherwise. Two places take it: FITQ's dense core (per (row, K128) INT8
//! activations on INT8 IMMA, FITQ weights decoded with no weight error), and the routed experts of every lane
//! (the 2-RTX TP2 ranks, the 1-RTX whole layer and the Spark workers) on a package's `m<capacity>-a8` programs.
//!
//! A launch asks for a [`Request`]; each routed package resolves it to the [`Policy`] that is priced, sealed into
//! the Spark workers' selection and bound ([`Request::routed_for`]). The package, not a width list, decides:
//! `auto` runs int8 where the codebook's quality check has passed ([`AUTO_INT8`]) and the package has the
//! programs, else A16; `int8` refuses a package without them; `exact` is always A16.
//! `core:<mode>,rtx:<mode>` asks for the dense core and the routed experts apart ([`Request::Parts`]); MUL1's dense
//! core runs int8 only when asked for ([`Request::mul1_core`]).
use std::{fmt, str::FromStr};

pub const ENV: &str = "CUTEAFD_EXL3_PREFILL";
pub const KEY: &str = "EXL3_PREFILL";

/// Codebooks whose int8 prefill passed the engine's fidelity check, so `auto` runs it. MUL1's is DeepSeek V4.1's,
/// and only without Sparks ([`Request::for_v41_sparks`], #898).
pub const AUTO_INT8: &[cuteafd_loader_io::Exl3Codebook] =
    &[cuteafd_loader_io::Exl3Codebook::FitqF32, cuteafd_loader_io::Exl3Codebook::Mul1];

/// What a launch asks for: one mode for every part, or `core:<mode>,rtx:<mode>` ([`Request::Parts`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Request {
    #[default]
    Auto,
    Int8,
    Exact,
    /// The dense core and the routed experts asked for apart. Two equal modes only for an explicit `core:int8`,
    /// which also needs a dense int8 path ([`Request::check_checkpoint`]) where plain `int8` does not; any other
    /// equal pair is the plain request ([`Request::of`]).
    Parts { core: Mode, routed: Mode },
}

/// The mode of one part of a [`Request::Parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Auto,
    Int8,
    Exact,
}
impl Mode {
    fn parse(value: &str) -> Option<Self> {
        match value { "auto" => Some(Self::Auto), "int8" => Some(Self::Int8), "exact" => Some(Self::Exact), _ => None }
    }
}
impl fmt::Display for Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self { Self::Auto => "auto", Self::Int8 => "int8", Self::Exact => "exact" })
    }
}

impl FromStr for Request {
    type Err = String;
    /// `auto`, `int8` or `exact`, or `part:mode` items separated by commas: parts `core`, `rtx` and `sparks`, a part
    /// not named is `auto`. The RTX and Spark routed experts run one mode.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (core, routed) = parse_parts(KEY, &[Mode::Auto, Mode::Int8, Mode::Exact], value)?;
        let (core, routed) = (core.unwrap_or(Mode::Auto), routed.unwrap_or(Mode::Auto));
        // Plain `int8` asks less of a checkpoint than an explicit `core:int8` ([`Request::check_checkpoint`]).
        Ok(if core == Mode::Int8 && value.contains(':') { Self::Parts { core, routed } } else { Self::of(core, routed) })
    }
}
/// The core and routed modes `key`'s `value` names: one of `modes`, or `part:mode` items separated by commas. Shared
/// by `EXL3_PREFILL` and [`EXL3_DECODE`](super::fitq_decode), which differ in the modes they take.
pub(super) fn parse_parts(key: &str, modes: &[Mode], value: &str) -> Result<(Option<Mode>, Option<Mode>), String> {
    let names = |last: &str| {
        let (tail, head) = modes.split_last().expect("a key takes modes");
        format!("{} {last} {tail}", head.iter().map(Mode::to_string).collect::<Vec<_>>().join(", "))
    };
    let refused = |why: String| format!("{key} must be {}, or part:mode items separated by commas \
        (parts core, rtx and sparks; modes {}), got {value:?}{why}", names("or"), names("and"));
    let parse = |value: &str| Mode::parse(value).filter(|mode| modes.contains(mode));
    if let Some(mode) = parse(value) { return Ok((Some(mode), Some(mode))); }
    if !value.contains(':') { return Err(refused(String::new())); }
    let (mut core, mut rtx, mut sparks) = (None, None, None);
    for item in value.split(',') {
        let (part, mode) = item.split_once(':').ok_or_else(|| refused(if item.is_empty() { ": an empty item".into() }
            else { format!(": {item:?} is not part:mode") }))?;
        let mode = parse(mode).ok_or_else(|| refused(format!(": unknown mode {mode:?}")))?;
        let slot = match part {
            "core" => &mut core,
            "rtx" => &mut rtx,
            "sparks" => &mut sparks,
            _ => return Err(refused(format!(": unknown part {part:?}"))),
        };
        if slot.replace(mode).is_some() { return Err(refused(format!(": {part} given twice"))); }
    }
    match (rtx, sparks) {
        (Some(rtx), Some(sparks)) if rtx != sparks => Err(refused(format!(": rtx:{rtx} and sparks:{sparks} \
            differ, and the routed experts on RTX and Sparks run one mode"))),
        _ => Ok((core, rtx.or(sparks))),
    }
}
impl fmt::Display for Request {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Int8 => f.write_str("int8"),
            Self::Exact => f.write_str("exact"),
            Self::Parts { core, routed } => write!(f, "core:{core},rtx:{routed}"),
        }
    }
}
impl From<Mode> for Request {
    fn from(mode: Mode) -> Self {
        match mode { Mode::Auto => Self::Auto, Mode::Int8 => Self::Int8, Mode::Exact => Self::Exact }
    }
}
impl Request {
    /// The request of a `core` and a `routed` mode: the plain request when they are equal.
    pub fn of(core: Mode, routed: Mode) -> Self {
        if core == routed { core.into() } else { Self::Parts { core, routed } }
    }
    /// The modes of the dense core and of the routed experts.
    fn modes(self) -> (Mode, Mode) {
        match self {
            Self::Auto => (Mode::Auto, Mode::Auto),
            Self::Int8 => (Mode::Int8, Mode::Int8),
            Self::Exact => (Mode::Exact, Mode::Exact),
            Self::Parts { core, routed } => (core, routed),
        }
    }
    /// The plain request of the dense core.
    pub fn core(self) -> Self { self.modes().0.into() }
    /// The plain request of the routed experts, on the RTX lanes and the Sparks alike.
    pub fn routed(self) -> Self { self.modes().1.into() }
    /// Apply a FITQ 2.0 package's activation contract before choosing dense or routed programs.
    /// An explicit INT8 request on either part cannot be downgraded.
    pub fn for_a8_block(self, block: cuteafd_loader_io::formats::fitq2::A8Block) -> anyhow::Result<Self> {
        if let Err(why) = block.require_a8() {
            anyhow::ensure!(self.core() != Self::Int8 && self.routed() != Self::Int8,
                "{KEY}={self} refused: {why} (checkpoint declares {block:?})");
            if self != Self::Exact {
                tracing::warn!("{KEY}={self} resolved to 16-bit prefill: {why} (checkpoint declares {block:?})");
            }
            return Ok(Self::Exact);
        }
        Ok(self)
    }
    /// What a FITQ dense core runs. No other core has int8 programs.
    pub fn fitq_core(self) -> Policy {
        if self.modes().0 == Mode::Exact { Policy::Exact } else { Policy::Int8 }
    }
    /// What a MUL1 dense core runs: int8 only when asked for, `auto` keeps it at 16 bits on every device.
    pub fn mul1_core(self) -> Policy {
        if self.modes().0 == Mode::Int8 { Policy::Int8 } else { Policy::Exact }
    }
    /// What the dense core's FITQ and MUL1 projections prefill with, over a 16-bit decode.
    pub fn core_prefill(self) -> CorePrecision {
        CorePrecision { fitq: self.fitq_core(), mul1: self.mul1_core(), ..CorePrecision::EXACT }
    }
    /// The request of a launch whose decode lanes are `rows` wide. A package's int8 programs replace its
    /// 16-bit ones above [`ROUTED_DECODE_ROWS`], for every lane on the same weights, and decode always runs at
    /// 16 bits. So a launch with wider decode lanes (V4.1 allows 256 rows) has no int8 prefill, in any part.
    pub fn for_decode_rows(self, rows: u32) -> anyhow::Result<Self> {
        if rows <= ROUTED_DECODE_ROWS { return Ok(self); }
        let (core, routed) = self.modes();
        anyhow::ensure!(core != Mode::Int8 && routed != Mode::Int8, "{KEY}={self} needs DECODE_ROWS of at most \
            {ROUTED_DECODE_ROWS}, got {rows}: above that, decode would run the int8 programs");
        Ok(Self::Exact)
    }
    /// What the routed experts of a checkpoint run: `codebook` of its EXL3 experts (`None`: it has none), from a
    /// package that `ships_a8` (carries `m<capacity>-a8` prefill programs).
    pub fn routed_for(self, codebook: Option<cuteafd_loader_io::Exl3Codebook>, ships_a8: bool) -> anyhow::Result<Policy> {
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mul1};
        // MCG has no int8 form, whatever a package claims.
        let runs = ships_a8 && codebook.is_some_and(|codebook| matches!(codebook, FitqF32 | Mul1));
        match self.modes().1 {
            Mode::Exact => Ok(Policy::Exact),
            Mode::Auto if runs && codebook.is_some_and(|codebook| AUTO_INT8.contains(&codebook)) => Ok(Policy::Int8),
            Mode::Auto => Ok(Policy::Exact),
            Mode::Int8 if runs => Ok(Policy::Int8),
            Mode::Int8 => Err(no_int8(&match codebook {
                Some(codebook) => format!("the {} expert package this layout runs has none", codebook.marker().to_uppercase()),
                None => "this launch runs no EXL3 experts".into(),
            })),
        }
    }
    /// What Spark routed experts run for a specific EXL3 tier pair and activation (#31367, #1194):
    /// - `auto` selects Spark INT8 (`Policy::Int8`) for gated experts whose tier pair is one of
    ///   the 12 native FITQ routed pairs (`FITQ_SPLIT_TIERS` + all 11 native Q-pairs) or MUL1
    ///   when the package ships A8, and falls back to Spark A16 (`Policy::Exact`) when the
    ///   package lacks A8, the tier pair is not a native FITQ pair, or experts are ungated.
    /// - `int8` refuses (`Err`) whenever Spark A8 is unsupported for the pair, activation,
    ///   codebook, or package.
    /// - `exact` is always A16 (`Policy::Exact`).
    pub fn routed_for_spark_tiers(
        self,
        codebook: Option<cuteafd_loader_io::Exl3Codebook>,
        tiers: &[usize],
        is_gated: bool,
        ships_a8: bool,
    ) -> anyhow::Result<Policy> {
        use cuteafd_loader_io::formats::exl3_storage::{fitq_supports_spark_a8, tier_tag};
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mul1};
        let fitq_a8_eligible = !codebook.is_some_and(cuteafd_loader_io::Exl3Codebook::is_fitq)
            || fitq_supports_spark_a8(tiers);
        let runs = ships_a8
            && is_gated
            && fitq_a8_eligible
            && codebook.is_some_and(|c| matches!(c, FitqF32 | Mul1));
        match self.modes().1 {
            Mode::Exact => Ok(Policy::Exact),
            Mode::Auto if runs && codebook.is_some_and(|c| AUTO_INT8.contains(&c)) => {
                Ok(Policy::Int8)
            }
            Mode::Auto => Ok(Policy::Exact),
            Mode::Int8 if runs => Ok(Policy::Int8),
            Mode::Int8 => {
                let why = match codebook {
                    None => "this launch runs no EXL3 experts".into(),
                    Some(FitqF32) if !is_gated => format!(
                        "ungated FITQ K{} Spark routed experts run A16 only (no Spark A8 kernel)",
                        tier_tag(tiers)
                    ),
                    Some(FitqF32) if !fitq_a8_eligible => format!(
                        "FITQ K{} Spark routed experts run A16 only (Spark A8 requires a native FITQ routed pair)",
                        tier_tag(tiers)
                    ),
                    Some(c) if !is_gated => format!(
                        "ungated {} Spark routed experts run A16 only",
                        c.marker().to_uppercase()
                    ),
                    Some(c) => format!(
                        "the {} expert package this layout runs has none",
                        c.marker().to_uppercase()
                    ),
                };
                Err(no_int8(&why))
            }
        }
    }
    /// What Spark routed experts run from a FITQ 2.0 slot package (#1053, #1194): `auto` runs the
    /// package's INT8 programs where gated experts ship them, else A16; `int8` refuses a package
    /// without them or ungated experts; `exact` is always A16.
    pub fn routed_for_spark_slots(self, gated: bool, ships_a8: bool) -> anyhow::Result<Policy> {
        let runs = gated && ships_a8;
        match self.modes().1 {
            Mode::Exact => Ok(Policy::Exact),
            Mode::Auto if runs => Ok(Policy::Int8),
            Mode::Auto => Ok(Policy::Exact),
            Mode::Int8 if runs => Ok(Policy::Int8),
            Mode::Int8 => Err(no_int8(if gated { "the FITQ 2.0 slot package this layout runs has none" }
                else { "ungated FITQ 2.0 slot experts on Sparks run A16 only (no Spark A8 kernel)" })),
        }
    }
    /// V4.1 uses one prefill mode across RTX and Spark experts. With Sparks, `auto` keeps A16
    /// until end-to-end speed and generated-row fidelity qualify INT8 (#961). The GB10 kernel
    /// benchmark alone (#935) measured a 1.0435× geometric mean speedup and a 0.9914× minimum.
    /// `int8` is refused on a number of Sparks without an int8 kernel for every slice ([`V41_INT8_SPARKS`]).
    /// The core part is dropped: V4.1's dense core has no int8 path ([`Self::check_checkpoint`] refuses `core:int8`).
    pub fn for_v41_sparks(self, sparks: usize) -> anyhow::Result<Self> {
        match self.routed() {
            Self::Auto if sparks > 0 => Ok(Self::Exact),
            Self::Int8 if sparks > 0 && !V41_INT8_SPARKS.contains(&sparks) => Err(no_int8(&format!(
                "DeepSeek V4.1 has them for 2, 3 or 6 Sparks, not for {sparks} (the compact expert slices of 4, 5, 7 \
                 and 8 Sparks have no int8 kernel)"))),
            routed => Ok(routed),
        }
    }
    /// The check every plan and every engine makes before anything else (#898): `int8` is refused, with the name of
    /// the model at `snapshot`, where no package could have the programs for it. That is any family without an int8
    /// prefill path and any other `codebook` than the one it has the path for (`None`: no EXL3 experts). Whether the
    /// installed package has them is checked where its programs are read ([`Self::routed_for`]). Of a
    /// [`Request::Parts`], the routed part is checked so, and a `core:int8` needs a dense int8 path
    /// ([`dense_int8`]).
    pub fn check_checkpoint(self, snapshot: &std::path::Path, family: &str,
        codebook: Option<cuteafd_loader_io::Exl3Codebook>) -> anyhow::Result<()> {
        let check = if self == Self::Int8 && dense_only_int8(family) {
            if dense_int8(family, codebook) {
                Ok(())
            } else {
                Err(no_int8(&match codebook {
                    Some(book) => format!("this {} checkpoint of {family} has no FITQ dense core", book.marker().to_uppercase()),
                    None => format!("this non-EXL3 checkpoint of {family} has no FITQ dense core"),
                }))
            }
        } else {
            let routed = self.routed();
            match int8_codebook(family) {
                _ if routed != Self::Int8 => Ok(()),
                None => Err(no_int8(&format!("CuteAFD has none for {family}"))),
                Some(has) => routed.routed_for(codebook, codebook.is_some_and(|book| book == has)).map(drop),
            }
        };
        check.and_then(|()| match self {
            Self::Parts { core: Mode::Int8, .. } if !dense_int8(family, codebook) => Err(anyhow::anyhow!(
                "{KEY}={self} needs an int8 dense core, and CuteAFD has one only for the FITQ and MUL1 checkpoints of \
                 glm5_flash and qwen4_moe and the FITQ checkpoints of muse_glimmer, hy4_flash, glm54 and ling33, not for this {} checkpoint of {family}; \
                 leave the core part at auto or set it to exact",
                codebook.map_or("non-EXL3".into(), |book| book.marker().to_uppercase()))),
            _ => Ok(()),
        }).map_err(|error| anyhow::anyhow!("{}: {error}", super::checkpoint::model_name(snapshot)))
    }
}

/// Families whose int8 prefill path is dense-core only (zero routed experts).
fn dense_only_int8(family: &str) -> bool {
    family == "muse_glimmer"
}

/// Whether `family` runs a dense core of a checkpoint in `codebook` with int8 prefill: FITQ's core and MUL1's dense
/// core of GLM 5.3 Flash and Qwen4 MoE, and FITQ's of Muse-Glimmer (FITQ2-K6), Hy4-flash, GLM-5.4 and Ling-3.3-flash.
pub fn dense_int8(family: &str, codebook: Option<cuteafd_loader_io::Exl3Codebook>) -> bool {
    use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mul1};
    match family {
        "glm5_flash" | "qwen4_moe" => codebook.is_some_and(|book| matches!(book, FitqF32 | Mul1)),
        "muse_glimmer" | "hy4_flash" | "glm54" | "ling33" => codebook.is_some_and(|book| book == FitqF32),
        _ => false,
    }
}

/// The Spark counts on which every expert slice of DeepSeek V4.1 has an int8 prefill kernel (#898): they cut the
/// 2304-wide experts evenly, into 1152, 768 or 384 (`MUL1_K2P5_WS_WIDTHS` of package_exl3_aot.py). Every other
/// count stores compact slices, which have none.
pub const V41_INT8_SPARKS: [usize; 3] = [2, 3, 6];

/// The codebook whose experts `family` can prefill in int8. `None`: it has no int8 prefill path.
pub fn int8_codebook(family: &str) -> Option<cuteafd_loader_io::Exl3Codebook> {
    match family {
        "glm5_flash" | "glm54" | "ling33" | "hy4_flash" | "qwen4_moe" => Some(cuteafd_loader_io::Exl3Codebook::FitqF32),
        "deepseek_v41" => Some(cuteafd_loader_io::Exl3Codebook::Mul1),
        _ => None,
    }
}

/// The codebook of the EXL3 weights a checkpoint's `config.json` declares. `None`: it declares none.
pub fn declared_codebook(config: &serde_json::Value) -> Option<cuteafd_loader_io::Exl3Codebook> {
    if cuteafd_loader_io::formats::fitq2::detected(config) {
        return Some(cuteafd_loader_io::Exl3Codebook::FitqF32);
    }
    let declared = &config["quantization_config"];
    // Checkpoints from before the key are MCG.
    (declared["quant_method"] == "exl3").then(|| declared["codebook"].as_str().unwrap_or("mcg"))
        .and_then(cuteafd_loader_io::Exl3Codebook::from_marker)
        .filter(|book| !book.is_fitq())
}

fn no_int8(why: &str) -> anyhow::Error {
    anyhow::anyhow!("{KEY}=int8 needs int8 prefill programs, and {why}; leave {KEY} at auto or set it to exact to \
        prefill at 16 bits")
}

/// What a server reports for its setting, and for the same launch under `auto`, so that a launch that sets nothing
/// shows no changed option. `parts` names every part of the launch that could prefill in int8 and what it runs under
/// a request: one mode when they agree (`exact` when there is none), else each part's.
pub fn reported(request: Request, parts: impl Fn(Request) -> anyhow::Result<Vec<(&'static str, Policy)>>)
    -> anyhow::Result<(String, String)> {
    let text = |request| parts(request).map(|parts| match parts.split_first() {
        None => Policy::Exact.to_string(),
        Some(((_, first), rest)) if rest.iter().all(|(_, policy)| policy == first) => first.to_string(),
        Some(_) => parts.iter().map(|(part, policy)| format!("{part}:{policy}")).collect::<Vec<_>>().join(","),
    });
    let value = text(request)?;
    // `exact` also serves a package that `auto` refuses. Int8 is what `auto` was looking for there.
    let default = if request == Request::Auto { value.clone() }
        else { text(Request::Auto).unwrap_or_else(|_| Policy::Int8.to_string()) };
    Ok((value, default))
}

/// What a package runs: a resolved [`Request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Policy {
    /// A8 prefill.
    Int8,
    /// Exact A16 prefill.
    Exact,
}

/// What a dense core runs: the prefill of its FITQ projections ([`Request::fitq_core`]) and of its MUL1 ones
/// ([`Request::mul1_core`]), and the decode of its FITQ projections
/// ([`super::fitq_decode::Request::core`]; every other decode is 16-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorePrecision {
    pub fitq: Policy,
    pub mul1: Policy,
    pub fitq_decode: Policy,
}

impl CorePrecision {
    /// 16 bits everywhere.
    pub const EXACT: Self = Self { fitq: Policy::Exact, mul1: Policy::Exact, fitq_decode: Policy::Exact };
}
impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self { Self::Int8 => "int8", Self::Exact => "exact" })
    }
}
impl Policy {
    /// Whether this resolved policy selects INT8 activations.
    pub fn is_int8(self) -> bool { self == Self::Int8 }
    /// Whether FITQ dense core projections (attention, dense and shared FFN; never the LM
    /// head) take the A8 prefill route.
    pub fn dense(self) -> bool { self == Self::Int8 }
    /// Whether routed-expert prefill steps (above [`ROUTED_DECODE_ROWS`]) run the
    /// `m<capacity>-a8` exports, on the coordinator and on the Sparks alike.
    pub fn routed(self) -> bool { self == Self::Int8 }
    /// Whether a routed EXL3 capacity runs its A8 sibling under this resolved policy.
    pub fn routed_a8(self, capacity: u32) -> bool { self.routed() && capacity > ROUTED_DECODE_ROWS }
    /// The export directory name of a routed EXL3 capacity: `m<capacity>` or its A8 sibling.
    pub fn routed_export(self, capacity: u32) -> String {
        if self.routed_a8(capacity) { format!("m{capacity}-a8") } else { format!("m{capacity}") }
    }
}

/// The widest decode or verify step (`--decode-rows 128`): the last routed capacity that is
/// always A16.
pub const ROUTED_DECODE_ROWS: u32 = 128;

/// Whether an EXL3 export manifest (`v41_exl3.json`) records A8 activations, in the
/// encodings the runtime binds: an absent or null field or `"a16"` is A16, `"a8"` is A8.
/// Any other string or type is refused, so placement never sizes an export the engine
/// rejects at startup. A FITQ 2.0 slot-class binary (`fitq2_slots`, #1053) must be one the runtime
/// accepts.
pub fn manifest_a8(manifest: &serde_json::Value) -> anyhow::Result<bool> {
    let a8 = match manifest.get("activations") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::String(value)) if value == "a16" => false,
        Some(serde_json::Value::String(value)) if value == "a8" => true,
        Some(other) => anyhow::bail!("invalid EXL3 export activations {other}"),
    };
    crate::formats::fitq2::Fitq2SlotsRecord::export_of(manifest)?;
    Ok(a8)
}

/// The one form of MUL1 int8 prefill program the engine runs (`a8_form`, #898): its core leaves each route's
/// rotated F16 FC2 row, and the separate top-k sum adds them, as in the A16 programs. A core that sums by itself
/// would need an overflow bound for MUL1's scales, which nothing certifies.
pub const MUL1_A8_FORM: &str = "fc2_rows";

/// A MUL1 A8 manifest names [`MUL1_A8_FORM`], and no other export names a form. FITQ's A8 exports carry their
/// own contract (`fitq_ws_a8`). Shared by placement and the runtime, so a plan never accepts what cannot start.
pub fn check_a8_form(manifest: &serde_json::Value) -> anyhow::Result<()> {
    let form = manifest.get("a8_form").filter(|form| !form.is_null());
    if manifest_a8(manifest)? && manifest["codebook"] == cuteafd_loader_io::Exl3Codebook::Mul1.marker() {
        let found = form.map_or("none".into(), |form| form.as_str().map_or_else(|| form.to_string(), Into::into));
        anyhow::ensure!(found == MUL1_A8_FORM,
            "MUL1 int8 prefill runs programs of the form {MUL1_A8_FORM} only, and this export names {found}; \
             set {KEY}=exact to prefill at 16 bits");
    } else {
        anyhow::ensure!(form.is_none(), "only a MUL1 int8 prefill export names a form (a8_form)");
    }
    Ok(())
}

/// Spark FITQ prefill programs write the token sums in their core and leave no rotated FC2
/// rows, so Spark workers cannot produce a compressed prefill reply from them: the FITQ WS A8
/// fused direct-reduce (`int8`), and on SM121 the FITQ WS A16 arrive-finalize FC2 (#647,
/// `exact`, at the prefill capacities its FC2 fits). MUL1's int8 programs keep their FC2 rows. Shared by the offline plan and engine
/// startup, on the solved placement: a launch whose routed layers all end up on the RTX lanes
/// is not refused.
pub fn check_spark_replies(policy: Request, codebook: Option<cuteafd_loader_io::Exl3Codebook>, spark_layers: bool,
    prefill_reply: cuteafd_core::SparkReplyFormat) -> anyhow::Result<()> {
    let fitq = codebook.is_some_and(cuteafd_loader_io::Exl3Codebook::is_fitq);
    anyhow::ensure!(!(fitq && spark_layers) || prefill_reply == cuteafd_core::SparkReplyFormat::Bf16,
        "SPARK_PREFILL_REPLY_FORMAT compresses Spark prefill replies, which FITQ routed prefill \
         ({KEY}={policy}) cannot produce: its Spark programs write token sums in the core and keep \
         no FC2 rows; leave the prefill reply format unset (BF16)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_blocks_apply_to_both_parts_before_program_selection() {
        use cuteafd_loader_io::formats::fitq2::A8Block;
        for value in ["auto", "exact", "core:exact", "rtx:exact", "int8", "core:int8", "rtx:int8", "core:exact,rtx:int8"] {
            let request: Request = value.parse().unwrap();
            for block in [A8Block::Default, A8Block::Block(128)] {
                assert_eq!(request.for_a8_block(block).unwrap(), request);
            }
            for block in [A8Block::WholeToken, A8Block::Block(64)] {
                let result = request.for_a8_block(block);
                if value.contains("int8") {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains("EXL3_PREFILL=") && error.contains("a8_block_size=128"), "{error}");
                } else {
                    assert_eq!(result.unwrap(), Request::Exact);
                }
            }
        }
    }

    #[test]
    fn auto_runs_int8_only_where_the_codebook_passed_and_the_package_has_it() {
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};
        assert_eq!(Request::default(), Request::Auto);
        for (codebook, ships_a8, auto) in [(Some(FitqF32), true, Policy::Int8), (Some(FitqF32), false, Policy::Exact),
            (Some(Mul1), true, Policy::Int8), (Some(Mul1), false, Policy::Exact),
            (Some(Mcg), true, Policy::Exact), (Some(Mcg), false, Policy::Exact), (None, false, Policy::Exact)] {
            assert_eq!(Request::Auto.routed_for(codebook, ships_a8).unwrap(), auto, "{codebook:?} {ships_a8}");
            assert_eq!(Request::Exact.routed_for(codebook, ships_a8).unwrap(), Policy::Exact, "{codebook:?}");
            let asked = Request::Int8.routed_for(codebook, ships_a8);
            if ships_a8 && codebook != Some(Mcg) { assert_eq!(asked.unwrap(), Policy::Int8, "{codebook:?}"); }
            else {
                let error = asked.unwrap_err().to_string();
                assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs") && error.contains("exact"), "{error}");
                assert!(error.contains(codebook.map_or("no EXL3 experts".into(), |c| c.marker().to_uppercase()).as_str()), "{error}");
            }
        }
        // FITQ's dense core: no package choice, and only `exact` keeps it at 16 bits.
        for (request, core) in [(Request::Auto, Policy::Int8), (Request::Int8, Policy::Int8), (Request::Exact, Policy::Exact)] {
            assert_eq!(request.fitq_core(), core);
            assert_eq!(core.dense(), core == Policy::Int8);
        }
        // Decode capacities keep `m<c>` under every policy.
        for (policy, capacity, directory) in [(Policy::Int8, 256, "m256-a8"), (Policy::Int8, 4096, "m4096-a8"),
            (Policy::Int8, 128, "m128"), (Policy::Int8, 1, "m1"), (Policy::Exact, 4096, "m4096")] {
            assert_eq!(policy.routed_export(capacity), directory);
            assert_eq!(policy.routed_a8(capacity), directory.ends_with("-a8"));
        }
        // Decode never runs int8, so lanes wider than the 16-bit programs rule it out.
        for request in [Request::Auto, Request::Int8, Request::Exact] { assert_eq!(request.for_decode_rows(128).unwrap(), request); }
        for request in [Request::Auto, Request::Exact] { assert_eq!(request.for_decode_rows(129).unwrap(), Request::Exact); }
        let error = Request::Int8.for_decode_rows(256).unwrap_err().to_string();
        assert!(error.contains("needs DECODE_ROWS of at most 128, got 256"), "{error}");
        for value in ["auto", "int8", "exact"] {
            assert_eq!(value.parse::<Request>().unwrap().to_string(), value);
        }
        for value in ["", "on", "off", "INT8", "a8"] {
            assert!(value.parse::<Request>().unwrap_err().contains("EXL3_PREFILL must be auto, int8 or exact"));
        }
    }

    /// `EXL3_PREFILL` takes the per-part grammar that servers report: a part not named is `auto`, `rtx` and `sparks`
    /// set the one routed mode, and equal modes are the plain request, except an explicit `core:int8`.
    #[test]
    fn parts_parse_display_and_resolve_each_part() {
        use Mode as M;
        let parse = |value: &str| value.parse::<Request>();
        for (value, request, shown) in [
            ("core:int8,rtx:exact", Request::Parts { core: M::Int8, routed: M::Exact }, "core:int8,rtx:exact"),
            ("rtx:exact,core:int8", Request::Parts { core: M::Int8, routed: M::Exact }, "core:int8,rtx:exact"),
            ("core:int8,sparks:exact", Request::Parts { core: M::Int8, routed: M::Exact }, "core:int8,rtx:exact"),
            ("core:int8,rtx:exact,sparks:exact", Request::Parts { core: M::Int8, routed: M::Exact }, "core:int8,rtx:exact"),
            ("core:int8", Request::Parts { core: M::Int8, routed: M::Auto }, "core:int8,rtx:auto"),
            ("rtx:int8", Request::Parts { core: M::Auto, routed: M::Int8 }, "core:auto,rtx:int8"),
            ("core:exact,rtx:auto", Request::Parts { core: M::Exact, routed: M::Auto }, "core:exact,rtx:auto"),
            ("core:int8,rtx:int8", Request::Parts { core: M::Int8, routed: M::Int8 }, "core:int8,rtx:int8"),
            ("sparks:int8,core:int8", Request::Parts { core: M::Int8, routed: M::Int8 }, "core:int8,rtx:int8"),
            ("core:exact,sparks:exact", Request::Exact, "exact"),
            ("core:auto", Request::Auto, "auto"),
            ("sparks:auto", Request::Auto, "auto"),
        ] {
            assert_eq!(parse(value).unwrap(), request, "{value}");
            assert_eq!(request.to_string(), shown, "{value}");
            assert_eq!(parse(shown).unwrap(), request, "{shown} round trips");
        }
        for (value, why) in [("core:int8,", "an empty item"), (",core:int8", "an empty item"), ("core:int8,,rtx:exact", "an empty item"),
            ("core", "must be auto, int8 or exact"), ("core:int8,rtx", "\"rtx\" is not part:mode"),
            ("gpu:int8", "unknown part \"gpu\""), ("Core:int8", "unknown part \"Core\""), ("core:on", "unknown mode \"on\""),
            ("core:", "unknown mode \"\""), ("core:int8,core:exact", "core given twice"), ("rtx:exact,rtx:exact", "rtx given twice"),
            ("core:int8, rtx:exact", "unknown part \" rtx\""),
            ("rtx:int8,sparks:exact", "rtx:int8 and sparks:exact differ, and the routed experts on RTX and Sparks run one mode")] {
            let error = parse(value).unwrap_err();
            assert!(error.starts_with("EXL3_PREFILL must be auto, int8 or exact, or part:mode items separated by commas \
                (parts core, rtx and sparks; modes auto, int8 and exact)") && error.contains(why), "{value}: {error}");
        }

        // Each projection is the plain request of its part; plain requests are both.
        let parts = Request::Parts { core: M::Int8, routed: M::Exact };
        assert_eq!((parts.core(), parts.routed()), (Request::Int8, Request::Exact));
        for request in [Request::Auto, Request::Int8, Request::Exact] { assert_eq!((request.core(), request.routed()), (request, request)); }
        // The cores take the core part, the routed experts the routed part.
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mul1};
        assert_eq!((parts.fitq_core(), parts.mul1_core()), (Policy::Int8, Policy::Int8));
        assert_eq!(parts.routed_for(Some(Mul1), true).unwrap(), Policy::Exact);
        assert_eq!(parts.routed_for_spark_tiers(Some(Mul1), &[4, 5], true, true).unwrap(), Policy::Exact);
        let routed_only = Request::Parts { core: M::Exact, routed: M::Int8 };
        assert_eq!((routed_only.fitq_core(), routed_only.mul1_core()), (Policy::Exact, Policy::Exact));
        assert_eq!(routed_only.routed_for(Some(FitqF32), true).unwrap(), Policy::Int8);
        assert!(routed_only.routed_for(Some(FitqF32), false).unwrap_err().to_string().contains("needs int8 prefill programs"));
        // A MUL1 dense core runs int8 only when asked: `auto` keeps it at 16 bits.
        for (request, core) in [(Request::Auto, Policy::Exact), (Request::Exact, Policy::Exact), (Request::Int8, Policy::Int8),
            (Request::Parts { core: M::Auto, routed: M::Int8 }, Policy::Exact)] {
            assert_eq!(request.mul1_core(), core, "{request}");
        }

        // Wide decode lanes: every part follows the plain rule, and an int8 part is refused.
        assert_eq!(parts.for_decode_rows(128).unwrap(), parts);
        assert_eq!(Request::Parts { core: M::Exact, routed: M::Auto }.for_decode_rows(256).unwrap(), Request::Exact);
        for request in [parts, routed_only] {
            let error = request.for_decode_rows(256).unwrap_err().to_string();
            assert!(error.starts_with(&format!("EXL3_PREFILL={request} needs DECODE_ROWS of at most 128, got 256")), "{error}");
        }
        // V4.1 runs the routed part alone.
        assert_eq!(Request::Parts { core: M::Exact, routed: M::Auto }.for_v41_sparks(2).unwrap(), Request::Exact);
        assert_eq!(Request::Parts { core: M::Exact, routed: M::Auto }.for_v41_sparks(0).unwrap(), Request::Auto);
        assert_eq!(routed_only.for_v41_sparks(3).unwrap(), Request::Int8);
        assert!(routed_only.for_v41_sparks(4).unwrap_err().to_string().contains("not for 4"));
    }

    /// Of a per-part request, the routed part takes the plain check and `core:int8` needs a dense int8 core: FITQ's or
    /// MUL1's, of GLM 5.3 Flash and Qwen4 MoE, or FITQ's of Hy4-flash.
    #[test]
    fn parts_are_checked_against_the_checkpoint_each() {
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};
        use Mode as M;
        let snapshot = std::path::Path::new("/hub/models--org--Model/snapshots/abc");
        for family in ["glm5_flash", "qwen4_moe", "hy4_flash", "glm54", "ling33", "deepseek_v41", "kimi_k3"] {
            for codebook in [None, Some(FitqF32), Some(Mcg), Some(Mul1)] {
                let dense = matches!(family, "glm5_flash" | "qwen4_moe") && matches!(codebook, Some(FitqF32 | Mul1))
                    || matches!(family, "hy4_flash" | "glm54" | "ling33") && codebook == Some(FitqF32);
                assert_eq!(dense_int8(family, codebook), dense, "{family} {codebook:?}");
                for routed in [M::Auto, M::Exact] {
                    let asked = Request::Parts { core: M::Int8, routed }.check_checkpoint(snapshot, family, codebook);
                    if dense { asked.unwrap(); continue; }
                    let error = asked.unwrap_err().to_string();
                    assert!(error.starts_with(&format!("org/Model: EXL3_PREFILL=core:int8,rtx:{routed} needs an int8 dense core"))
                        && error.contains(&format!("of {family}")) && error.contains("leave the core part at auto"), "{error}");
                    Request::Parts { core: M::Exact, routed }.check_checkpoint(snapshot, family, codebook).unwrap();
                }
                // An explicit core:int8 with int8 experts takes both checks; plain int8 never needed a dense path.
                let both = Request::Parts { core: M::Int8, routed: M::Int8 }.check_checkpoint(snapshot, family, codebook);
                match Request::Int8.check_checkpoint(snapshot, family, codebook) {
                    Err(plain) => assert_eq!(both.unwrap_err().to_string(), plain.to_string(), "{family} {codebook:?}"),
                    Ok(()) if dense => both.unwrap(),
                    Ok(()) => assert!(both.unwrap_err().to_string().starts_with(
                        "org/Model: EXL3_PREFILL=core:int8,rtx:int8 needs an int8 dense core"), "{family} {codebook:?}"),
                }
                // The routed part answers as the plain request does.
                for core in [M::Auto, M::Exact] {
                    let parts = Request::Parts { core, routed: M::Int8 }.check_checkpoint(snapshot, family, codebook);
                    let plain = Request::Int8.check_checkpoint(snapshot, family, codebook);
                    assert_eq!(parts.map_err(|error| error.to_string()), plain.map_err(|error| error.to_string()), "{family} {codebook:?}");
                }
            }
        }
    }

    /// No family may ignore `int8`: the shared check refuses it by model name for every family without an int8 path
    /// and for every checkpoint of the others without experts in their codebook. `auto` and `exact` pass everywhere.
    #[test]
    fn int8_is_refused_by_model_name_wherever_no_package_could_run_it() {
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};
        let snapshot = std::path::Path::new("/hub/models--org--Model/snapshots/abc");
        let declared = |quant: serde_json::Value| declared_codebook(&serde_json::json!({"quantization_config": quant}));
        use serde_json::json;
        assert_eq!([json!({"quant_method": "exl3", "codebook": "fitq"}), json!({"quant_method": "exl3", "codebook": "mul1"}),
            json!({"quant_method": "exl3"}), json!({"quant_method": "fp8"}), json!(null)].map(declared),
            [None, Some(Mul1), Some(Mcg), None, None]);
        for family in ["glm5_flash", "glm54", "ling33", "qwen4_moe", "qwen4", "kimi_k3", "hy4", "inkling2", "deepseek_v41", "lfm3", "unknown"] {
            let has = match family { "glm5_flash" | "glm54" | "ling33" | "qwen4_moe" => Some(FitqF32), "deepseek_v41" => Some(Mul1), _ => None };
            for codebook in [None, Some(FitqF32), Some(Mcg), Some(Mul1)] {
                for request in [Request::Auto, Request::Exact] { request.check_checkpoint(snapshot, family, codebook).unwrap(); }
                let asked = Request::Int8.check_checkpoint(snapshot, family, codebook);
                if has.is_some() && codebook == has { asked.unwrap(); continue; }
                let error = asked.unwrap_err().to_string();
                assert!(error.starts_with("org/Model: EXL3_PREFILL=int8 needs int8 prefill programs, and ")
                    && error.contains("leave EXL3_PREFILL at auto or set it to exact"), "{error}");
                assert_eq!(error.contains(&format!("CuteAFD has none for {family}")), has.is_none(), "{error}");
            }
        }
    }

    #[test]
    fn v41_auto_is_int8_without_sparks_and_int8_names_the_spark_counts_that_have_it() {
        for sparks in 0..=8 {
            assert_eq!(Request::Auto.for_v41_sparks(sparks).unwrap(), if sparks == 0 { Request::Auto } else { Request::Exact });
            assert_eq!(Request::Exact.for_v41_sparks(sparks).unwrap(), Request::Exact);
            let asked = Request::Int8.for_v41_sparks(sparks);
            if [0, 2, 3, 6].contains(&sparks) { assert_eq!(asked.unwrap(), Request::Int8); continue; }
            let error = asked.unwrap_err().to_string();
            assert!(error.starts_with("EXL3_PREFILL=int8 needs int8 prefill programs, and DeepSeek V4.1 has them for 2, 3 or 6 Sparks")
                && error.contains(&format!("not for {sparks} (the compact expert slices of 4, 5, 7 and 8 Sparks have no int8 kernel)")), "{error}");
        }
    }

    /// The reported setting is what runs, and its default what `auto` runs for the same launch: equal, so no changed
    /// option, when nothing is set, whether or not the package has int8 programs.
    #[test]
    fn the_reported_setting_is_what_runs_beside_what_auto_would_run() {
        let launch = |core: bool, rtx: Option<bool>, sparks: Option<bool>| move |request: Request| -> anyhow::Result<_> {
            let mut parts = Vec::new();
            if core { parts.push(("core", request.fitq_core())); }
            for (part, ships_a8) in [("rtx", rtx), ("sparks", sparks)] {
                if let Some(ships_a8) = ships_a8 {
                    parts.push((part, request.routed_for(Some(cuteafd_loader_io::Exl3Codebook::FitqF32), ships_a8)?));
                }
            }
            Ok(parts)
        };
        let pair = |value: &str, default: &str| (value.to_owned(), default.to_owned());
        for (parts, auto) in [((false, None, None), "exact"), ((true, None, None), "int8"), ((true, Some(true), Some(true)), "int8"),
            ((false, Some(false), None), "exact"), ((true, Some(false), None), "core:int8,rtx:exact"),
            ((false, Some(false), Some(true)), "rtx:exact,sparks:int8")] {
            let parts = launch(parts.0, parts.1, parts.2);
            assert_eq!(reported(Request::Auto, parts).unwrap(), pair(auto, auto));
            assert_eq!(reported(Request::Exact, parts).unwrap(), pair("exact", auto));
        }
        assert_eq!(reported(Request::Int8, launch(true, Some(true), None)).unwrap(), pair("int8", "int8"));
        assert!(reported(Request::Int8, launch(true, Some(false), None)).is_err());
        // A per-part request reports each part, beside what `auto` runs.
        let parts = Request::Parts { core: Mode::Int8, routed: Mode::Exact };
        assert_eq!(reported(parts, launch(true, Some(true), Some(true))).unwrap(), pair("core:int8,rtx:exact,sparks:exact", "int8"));
        assert_eq!(reported(parts, launch(true, Some(false), None)).unwrap(), pair("core:int8,rtx:exact", "core:int8,rtx:exact"));
        // A package `auto` refuses, served with `exact`.
        let refused = |request| if request == Request::Exact { Ok(vec![("rtx", Policy::Exact)]) } else { anyhow::bail!("refused") };
        assert_eq!(reported(Request::Exact, refused).unwrap(), pair("exact", "int8"));
    }

    #[test]
    fn manifest_activations_accept_only_the_runtime_encodings() {
        use serde_json::json;
        for (manifest, a8) in [(json!({}), false), (json!({"activations": null}), false),
            (json!({"activations": "a16"}), false), (json!({"activations": "a8"}), true),
            (json!({"activations": "a8", "fitq2_slots": null}), true)] {
            assert_eq!(manifest_a8(&manifest).unwrap(), a8, "{manifest}");
        }
        // A slot-class binary needs a record the runtime would accept, of a path with these activations.
        use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel};
        let program = |class: SlotClass, kernel: SlotKernel| {
            let mut manifest = json!({"native_info_version": 4, "bits": class.menu(),
                "fitq2_routed_layout": "option_c_input_major",
                "fitq2_slots": {"abi_version": 1, "slot_count": 4, "slot_class": class.name(), "menu": kernel.menu(class),
                    "fitq_code_menu": kernel.menu_mask(class), "tile_order": "input_major", "path": kernel.path()}});
            if kernel.a8() { manifest["activations"] = json!("a8"); }
            if let Some(name) = kernel.kernel() { manifest["fitq2_slots"]["kernel"] = json!(name); }
            manifest
        };
        for class in SlotClass::ALL {
            for kernel in SlotKernel::ALL {
                if !kernel.serves(class) {
                    let error = format!("{:#}", manifest_a8(&program(class, kernel)).unwrap_err());
                    assert!(error.contains(&format!("slot class X has no {kernel:?} program")), "{error}");
                    continue;
                }
                assert_eq!(manifest_a8(&program(class, kernel)).unwrap(), kernel.a8(), "{class:?} {kernel:?}");
                let mut other = program(class, kernel);
                other["activations"] = json!(if kernel.a8() { "a16" } else { "a8" });
                assert!(manifest_a8(&other).unwrap_err().to_string().contains("activations"), "{class:?} {kernel:?}");
            }
        }
        let slots = |class| program(class, SlotKernel::A8Decode);
        // The menu is the program's own, not the package's `bits`.
        let mut c6 = program(SlotClass::L, SlotKernel::C6Decode);
        c6["fitq2_slots"]["menu"] = json!(SlotClass::L.menu());
        assert!(manifest_a8(&c6).is_err());
        let mut broken = Vec::new();
        for (pointer, value) in [("/fitq2_slots", json!(false)), ("/fitq2_slots", json!({"path": "a8_decode"})),
            ("/fitq2_slots/abi_version", json!(2)), ("/fitq2_slots/slot_class", json!("X")),
            ("/fitq2_slots/fitq_code_menu", json!(1)), ("/fitq2_slots/path", json!("prefill")),
            ("/fitq2_slots/menu", json!([4, 1046])), ("/bits", json!([4, 1046])),
            ("/native_info_version", json!(2)), ("/activations", json!("a16")),
            ("/fitq2_routed_layout", json!("option_c_n64_major")), ("/fitq2_routed_layout", json!(null)),
            ("/fitq2_slots/tile_order", json!("n64_major"))] {
            let mut manifest = slots(SlotClass::H);
            *manifest.pointer_mut(pointer).unwrap() = value;
            broken.push(manifest);
        }
        for (key, value) in [("tier_bits", json!([4])), ("kernel", json!("c6"))] {
            let mut extra = slots(SlotClass::H);
            extra["fitq2_slots"][key] = value;
            broken.push(extra);
        }
        let mut unnamed = program(SlotClass::H, SlotKernel::A16Decode);
        unnamed["fitq2_slots"].as_object_mut().unwrap().remove("kernel");
        broken.push(unnamed);
        for manifest in broken {
            assert!(manifest_a8(&manifest).is_err(), "{manifest}");
        }
        for manifest in [json!({"activations": "A8"}), json!({"activations": "int8"}), json!({"activations": ""}),
            json!({"activations": 8}), json!({"activations": true}), json!({"activations": ["a8"]})] {
            assert!(manifest_a8(&manifest).unwrap_err().to_string().contains("invalid EXL3 export activations"), "{manifest}");
        }
    }

    #[test]
    fn mul1_int8_programs_name_the_one_form_the_engine_runs() {
        use serde_json::json;
        let a8 = |form: serde_json::Value| json!({"codebook": "mul1", "activations": "a8", "a8_form": form});
        check_a8_form(&a8("fc2_rows".into())).unwrap();
        for (form, named) in [(json!("fused"), "fused"), (json!(null), "none"), (json!(3), "3"), (json!("FC2_ROWS"), "FC2_ROWS")] {
            let error = check_a8_form(&a8(form)).unwrap_err().to_string();
            assert!(error.contains(&format!("names {named}")) && error.contains("EXL3_PREFILL=exact"), "{error}");
        }
        for codebook in [json!(null), json!("mul1"), json!("fitq")] {
            check_a8_form(&json!({"codebook": codebook})).unwrap();
            let named = json!({"codebook": codebook, "a8_form": "fc2_rows"});
            assert!(check_a8_form(&named).is_err(), "an A16 export with a form");
        }
        check_a8_form(&json!({"codebook": "fitq", "activations": "a8"})).unwrap();
        assert!(check_a8_form(&json!({"codebook": "fitq", "activations": "a8", "a8_form": "fc2_rows"})).is_err());
    }

    /// FITQ with routed layers on the Sparks refuses `SPARK_PREFILL_REPLY_FORMAT=fp8|nvfp4`
    /// before anything starts (plan and engine startup call this on the solved placement), under
    /// both policies: int8 runs the A8 direct-reduce, and exact runs the SM121 A16 programs whose
    /// FC2 finalizes the top-k sum (#647). Neither leaves FC2 rows for a compressed reply.
    #[test]
    fn fitq_refuses_compressed_spark_prefill_replies_only_with_spark_layers() {
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};
        use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
        for format in [Fp8, Nvfp4] {
            for policy in [Request::Auto, Request::Int8, Request::Exact] {
                let error = check_spark_replies(policy, Some(FitqF32), true, format).unwrap_err().to_string();
                assert!(error.contains("SPARK_PREFILL_REPLY_FORMAT") && error.contains(&format!("EXL3_PREFILL={policy}"))
                    && error.contains("no FC2 rows"), "{error}");
                // A placement with no routed layer on a Spark, and other codebooks.
                check_spark_replies(policy, Some(FitqF32), false, format).unwrap();
                for codebook in [Some(Mcg), Some(Mul1), None] {
                    check_spark_replies(policy, codebook, true, format).unwrap();
                }
            }
        }
        for policy in [Request::Auto, Request::Int8, Request::Exact] {
            check_spark_replies(policy, Some(FitqF32), true, Bf16).unwrap();
        }
    }

    /// Locked contract (#31367, #1194): `auto` selects Spark INT8 for all 12 native FITQ routed
    /// pairs (`FITQ_SPLIT_TIERS` + all 11 Q-pairs) when gated and `ships_a8`, falls back to A16
    /// when `ships_a8 = false`, for non-native tier combinations, or for ungated experts
    /// (NemoChonk), and rejects forced `EXL3_PREFILL=int8` wherever unsupported.
    #[test]
    fn spark_a16_auto_for_general_fitq_preserves_legacy_q_and_refuses_forced_a8() {
        use cuteafd_loader_io::formats::exl3_storage::{
            FITQ_FQ1P5, FITQ_FQ2, FITQ_FQ3, FITQ_FQ_TIERS, FITQ_Q2K3P5, FITQ_Q3K2P5,
            FITQ_Q3K2P5_Q2K3P5_TIERS, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_SPLIT_TIERS,
        };
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};

        let book = FitqF32;
        // All 12 native FITQ routed pairs and their single-tier subsets:
        // gated + ships_a8 -> Int8 under auto/int8; gated + !ships_a8 -> A16 under auto, Err under int8;
        // ungated (NemoChonk) -> A16 under auto and Err under int8 regardless of ships_a8.
        let mut native_sets: Vec<Vec<usize>> = cuteafd_ffi::FITQ_ROUTED_PAIRS
            .iter()
            .map(|pair| pair.to_vec())
            .collect();
        native_sets.extend([
            vec![FITQ_FQ2],
            vec![FITQ_FQ3],
            vec![FITQ_Q3K2P5],
            vec![FITQ_Q2K3P5],
            vec![FITQ_Q3K4P5],
            vec![FITQ_Q3K5],
            FITQ_Q3K2P5_Q2K3P5_TIERS.to_vec(),
            FITQ_FQ_TIERS.to_vec(),
            FITQ_SPLIT_TIERS.to_vec(),
        ]);
        for tiers in &native_sets {
            assert_eq!(
                Request::Auto.routed_for_spark_tiers(Some(book), tiers, true, true).unwrap(),
                Policy::Int8,
                "gated native {tiers:?} must select Spark INT8 when ships_a8=true"
            );
            assert_eq!(
                Request::Int8.routed_for_spark_tiers(Some(book), tiers, true, true).unwrap(),
                Policy::Int8,
            );
            assert_eq!(
                Request::Exact.routed_for_spark_tiers(Some(book), tiers, true, true).unwrap(),
                Policy::Exact,
            );
            assert_eq!(
                Request::Auto.routed_for_spark_tiers(Some(book), tiers, true, false).unwrap(),
                Policy::Exact,
            );
            assert!(Request::Int8.routed_for_spark_tiers(Some(book), tiers, true, false).is_err());
            // Ungated (NemoChonk): auto -> A16, forced int8 -> Err even on native pairs.
            for ships_a8 in [true, false] {
                assert_eq!(
                    Request::Auto.routed_for_spark_tiers(Some(book), tiers, false, ships_a8).unwrap(),
                    Policy::Exact,
                    "ungated {tiers:?} must select Spark A16 (ships_a8={ships_a8})"
                );
                let err = Request::Int8
                    .routed_for_spark_tiers(Some(book), tiers, false, ships_a8)
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains("EXL3_PREFILL=int8") && err.contains("ungated") && err.contains("A16 only"),
                    "forced int8 must be refused for ungated {tiers:?}: {err}"
                );
            }
        }

        // Non-native / slot-only / unexported tier combinations: A16 under auto, refused under int8.
        for tiers in [
            &[FITQ_Q3K5P5][..],
            &[FITQ_FQ1P5, FITQ_FQ2][..],
            &[FITQ_FQ2, FITQ_Q3K5][..],
            &[3, 4][..],
            &[][..],
        ] {
            for is_gated in [true, false] {
                for ships_a8 in [true, false] {
                    assert_eq!(
                        Request::Auto.routed_for_spark_tiers(Some(book), tiers, is_gated, ships_a8).unwrap(),
                        Policy::Exact,
                    );
                    let err = Request::Int8
                        .routed_for_spark_tiers(Some(book), tiers, is_gated, ships_a8)
                        .unwrap_err()
                        .to_string();
                    assert!(err.contains("EXL3_PREFILL=int8") && err.contains("A16 only"), "{tiers:?}: {err}");
                }
            }
        }

        // Non-FITQ codebooks on ungated experts also select A16 / refuse forced int8.
        for codebook in [Some(Mul1), Some(Mcg), None] {
            assert_eq!(
                Request::Auto.routed_for_spark_tiers(codebook, &[4, 5], false, true).unwrap(),
                Policy::Exact,
            );
            assert!(Request::Int8.routed_for_spark_tiers(codebook, &[4, 5], false, true).is_err());
        }
    }

    /// #1194: FITQ 2.0 slot packages default to INT8 prefill on Sparks under `auto` whenever
    /// gated experts ship SM121 A8 programs, fall back to A16 when an installed Spark layout
    /// lacks them or for ungated experts, refuse forced `int8`/`sparks:int8` without them, and
    /// honor explicit `exact` / `sparks:exact` / `core:int8,sparks:exact` overrides.
    #[test]
    fn spark_slots_auto_prefers_int8_when_gated_and_shipped_and_respects_parts() {
        for (raw, mode) in [
            ("auto", Mode::Auto),
            ("int8", Mode::Int8),
            ("exact", Mode::Exact),
            ("sparks:auto", Mode::Auto),
            ("sparks:int8", Mode::Int8),
            ("sparks:exact", Mode::Exact),
            ("rtx:auto", Mode::Auto),
            ("rtx:int8", Mode::Int8),
            ("rtx:exact", Mode::Exact),
            ("core:int8,sparks:exact", Mode::Exact),
            ("core:exact,sparks:int8", Mode::Int8),
            ("core:exact,sparks:auto", Mode::Auto),
            ("core:exact", Mode::Auto),
        ] {
            let req: Request = raw.parse().unwrap();
            for gated in [true, false] {
                for ships_a8 in [true, false] {
                    let result = req.routed_for_spark_slots(gated, ships_a8);
                    match mode {
                        Mode::Exact => assert_eq!(result.unwrap(), Policy::Exact, "{raw} gated={gated} a8={ships_a8}"),
                        Mode::Auto => {
                            let expected = if gated && ships_a8 { Policy::Int8 } else { Policy::Exact };
                            assert_eq!(result.unwrap(), expected, "{raw} gated={gated} a8={ships_a8}");
                        }
                        Mode::Int8 if gated && ships_a8 => {
                            assert_eq!(result.unwrap(), Policy::Int8, "{raw} gated={gated} a8={ships_a8}");
                        }
                        Mode::Int8 => {
                            let err = result.unwrap_err().to_string();
                            assert!(err.contains("EXL3_PREFILL=int8 needs int8 prefill programs"), "{raw}: {err}");
                            assert!(
                                err.contains(if gated { "slot package" } else { "ungated FITQ 2.0 slot experts" }),
                                "{raw} gated={gated}: {err}"
                            );
                        }
                    }
                }
            }
        }
        // Wide decode lanes (> 128) turn auto/sparks:auto into Exact and refuse int8/sparks:int8.
        for raw in ["auto", "sparks:auto", "exact", "sparks:exact"] {
            let req: Request = raw.parse().unwrap();
            assert_eq!(req.for_decode_rows(129).unwrap().routed_for_spark_slots(true, true).unwrap(), Policy::Exact, "{raw}");
        }
        for raw in ["int8", "sparks:int8", "core:exact,sparks:int8"] {
            let req: Request = raw.parse().unwrap();
            assert!(req.for_decode_rows(129).unwrap_err().to_string().contains("DECODE_ROWS"), "{raw}");
        }
        // Distinct RTX and Spark routed modes remain refused by the single-routed-mode grammar.
        for bad in ["rtx:int8,sparks:exact", "rtx:exact,sparks:int8", "rtx:auto,sparks:exact"] {
            assert!(bad.parse::<Request>().unwrap_err().contains("run one mode"), "{bad}");
        }
    }

    #[test]
    fn muse_glimmer_accepts_dense_int8_only_on_fitq_and_refuses_routed_int8() {
        use cuteafd_loader_io::Exl3Codebook::{FitqF32, Mcg, Mul1};
        use Mode as M;
        let snapshot = std::path::Path::new("/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/abc");
        let book = Some(FitqF32);
        assert!(dense_int8("muse_glimmer", book));
        for ok in [
            Request::Auto,
            Request::Exact,
            Request::Int8,
            Request::Parts { core: M::Int8, routed: M::Auto },
            Request::Parts { core: M::Int8, routed: M::Exact },
            Request::Parts { core: M::Exact, routed: M::Auto },
        ] {
            ok.check_checkpoint(snapshot, "muse_glimmer", book).unwrap();
        }
        for routed_int8 in [
            Request::Parts { core: M::Auto, routed: M::Int8 },
            Request::Parts { core: M::Exact, routed: M::Int8 },
            Request::Parts { core: M::Int8, routed: M::Int8 },
        ] {
            let err = routed_int8.check_checkpoint(snapshot, "muse_glimmer", book).unwrap_err().to_string();
            assert!(err.contains("CuteAFD has none for muse_glimmer"), "{routed_int8}: {err}");
        }
        for book in [None, Some(Mcg), Some(Mul1)] {
            assert!(!dense_int8("muse_glimmer", book));
            for ok in [Request::Auto, Request::Exact] {
                ok.check_checkpoint(snapshot, "muse_glimmer", book).unwrap();
            }
            for bad in [
                Request::Int8,
                Request::Parts { core: M::Int8, routed: M::Auto },
                Request::Parts { core: M::Int8, routed: M::Exact },
                Request::Parts { core: M::Auto, routed: M::Int8 },
            ] {
                let err = bad.check_checkpoint(snapshot, "muse_glimmer", book).unwrap_err().to_string();
                assert!(err.contains("meta-models/Muse-Glimmer-1.5-30B") && err.contains("muse_glimmer"), "{bad} {book:?}: {err}");
            }
        }
    }
}
