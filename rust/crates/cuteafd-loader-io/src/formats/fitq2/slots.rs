//! The FITQ 2.0 slot ABI of the general routed kernel (#1053, DESIGN-1053 section 1.4(i)).
//!
//! One class binary serves every MoE layer whose 1..=4 codes lie in its width-class menu: each
//! layer binds all [`SLOT_COUNT`] slots (resident slots first, absent slots with code 0, zero
//! counts and the shared sentinel guard) over one `total_experts = E` stride.
//!
//! A slot package holds one class of every routed path: the 16-bit and the INT8 decode, the 16-bit
//! and the INT8 prefill ([`SlotKernel`]). The menus of one class differ a little by kernel, because
//! each kernel groups the codes by its own shared-memory needs. The class letter of a package, its
//! `bits` and so its name are the INT8 decode's ([`SlotClass::menu`]). Class X (fq5p5) has no INT8 decode and
//! no C6 program: its packages are named by the 16-bit decode's menu.
//!
//! The code ladder, the class menus and the default dispatch mirror SparkInfer
//! (`b12x/moe/_shared/kernels/w4a16/fitq2_slots.py`: `FITQ2_CODE_LADDER`, `SLOT_DISPATCH_PATHS`,
//! `FITQ2_SLOTS_FASTER_CELLS`, `fitq2_slots_dispatch`; `fitq2_slots_{a8_decode,c6_decode,a16_decode,ws_a8,ws_a16}.py`:
//! the `*_CLASSES`), mirrored from [`SPARKINFER_SOURCE`]. The exporter records every class binary's
//! menu and bitmask, the loader checks them against these tables, and
//! `scripts/tests/test_fitq2_slots_mirror.py` pins them to the pinned SparkInfer source.
use crate::formats::exl3_storage::{
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3,
    FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6,
};
use anyhow::{bail, ensure, Context, Result};

/// The SparkInfer commit these tables were copied from (#1053 tickets (b) to (f), old programs by default; #1160, #1193).
pub const SPARKINFER_SOURCE: &str = "367687c27fa5";
/// ABI slots every slot-class binary binds (`SLOT_COUNT`).
pub const SLOT_COUNT: usize = 4;
/// `SLOT_ABI_VERSION` of the slot binaries.
pub const SLOT_ABI_VERSION: u32 = 1;
/// The code of an absent slot.
pub const SLOT_ABSENT_CODE: usize = 0;
/// The shared guard every absent slot binds: 64 bytes, 128-byte aligned, zero except the fp32
/// Q unit header in bytes 12..16, so `guard + 16` is a row-scale pointer with a valid header.
pub const SLOT_SENTINEL_BYTES: usize = 64;
pub const SLOT_SENTINEL_ALIGN: usize = 128;
/// The sentinel's unit header (`_SENTINEL_UNIT = 0.5`), any positive finite fp32.
pub const SLOT_SENTINEL_UNIT_BITS: u32 = 0x3f00_0000;

/// Every FITQ 2.0 routed code in ladder order: bit `i` of a menu bitmask is entry `i`.
pub const FITQ2_CODE_LADDER: [(&str, usize); 15] = [
    ("fq0p5", FITQ_FQ0P5),
    ("fq0p75", FITQ_FQ0P75),
    ("fq1", FITQ_FQ1),
    ("fq1p25", FITQ_FQ1P25),
    ("fq1p5", FITQ_FQ1P5),
    ("fq1p75", FITQ_FQ1P75),
    ("fq2", FITQ_FQ2),
    ("fq2p5", FITQ_Q3K2P5),
    ("fq3", FITQ_FQ3),
    ("fq3p5", FITQ_Q2K3P5),
    ("fq4", 4),
    ("fq4p5", FITQ_Q3K4P5),
    ("fq5", FITQ_Q3K5),
    ("fq5p5", FITQ_Q3K5P5),
    ("fq6", FITQ_Q4K6),
];

/// The ladder index of a canonical FITQ 2.0 routed marker.
pub fn ladder_index(marker: usize) -> Option<usize> {
    FITQ2_CODE_LADDER.iter().position(|&(_, code)| code == marker)
}

/// The FITQ 2.0 name of a canonical routed marker (`fq1p25`).
pub fn code_kind(marker: usize) -> Option<&'static str> {
    ladder_index(marker).map(|index| FITQ2_CODE_LADDER[index].0)
}

/// The `fitq_code_menu` bitmask of a set of canonical markers.
pub fn code_menu_mask(markers: &[usize]) -> Result<u32> {
    markers.iter().try_fold(0u32, |mask, &marker| {
        let index = ladder_index(marker)
            .with_context(|| format!("{marker} is not a canonical FITQ 2.0 routed marker"))?;
        Ok(mask | 1 << index)
    })
}

/// A width class of the slot kernels (nested menus in width order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum SlotClass {
    /// fq0p5 ..= fq2p5 (tiles of 20 words or fewer).
    L,
    /// L + fq3, fq3p5.
    M,
    /// M + fq4, fq4p5, fq6, and fq5 except on the INT8 decode, whose fq5 body is in class X.
    H,
    /// Every code, on every kernel but C6.
    X,
}

const CLASS_L: [usize; 8] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5,
];
const CLASS_M: [usize; 10] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5,
    FITQ_FQ3, FITQ_Q2K3P5,
];
const CLASS_H: [usize; 13] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5,
    FITQ_FQ3, FITQ_Q2K3P5, 4, FITQ_Q3K4P5, FITQ_Q4K6,
];
// The SM120 C6 decode, in its kernel's order.
const C6_L: [usize; 7] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2,
];
const C6_M: [usize; 9] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3, FITQ_Q4K6,
];
const C6_H: [usize; 10] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3, FITQ_Q4K6, 4,
];
// Every code: the X of every kernel that has one.
const CLASS_X: [usize; 15] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5,
    FITQ_FQ3, FITQ_Q2K3P5, 4, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6,
];
// The generic 16-bit decode's H; its L and M are the INT8 decode's.
const A16_H: [usize; 14] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5,
    FITQ_FQ3, FITQ_Q2K3P5, 4, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q4K6,
];
// The warp-specialized prefills' M; their L is the INT8 decode's and their H the generic decode's.
const WS_M: [usize; 11] = [
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_Q3K2P5,
    FITQ_FQ3, FITQ_Q2K3P5, 4,
];

/// One of the slot kernels a package holds. An export's `fitq2_slots` record names it by its path
/// and, for the two 16-bit decodes, its `kernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum SlotKernel {
    /// The opt-in INT8 decode (`EXL3_DECODE`).
    A8Decode,
    /// The 16-bit decode with SM120's dedicated kernel (C6): gated experts, steps of up to
    /// [`C6_MAX_ROWS`] rows, no fq2p5, fq3p5, fq4p5 or fq5 body.
    C6Decode,
    /// The 16-bit decode for every code and chip.
    A16Decode,
    /// The INT8 prefill (`EXL3_PREFILL`).
    A8Prefill,
    /// The 16-bit prefill.
    A16Prefill,
}

/// The widest step of the C6 decode kernel.
pub const C6_MAX_ROWS: u32 = 80;

impl SlotKernel {
    pub const ALL: [Self; 5] = [Self::A8Decode, Self::C6Decode, Self::A16Decode, Self::A8Prefill, Self::A16Prefill];

    /// The record's `path`, one of [`SLOT_DISPATCH_PATHS`].
    pub const fn path(self) -> &'static str {
        match self {
            Self::A8Decode => "a8_decode",
            Self::C6Decode | Self::A16Decode => "a16_decode",
            Self::A8Prefill => "a8_prefill",
            Self::A16Prefill => "a16_prefill",
        }
    }

    /// The record's `kernel`, which only the 16-bit decodes name.
    pub const fn kernel(self) -> Option<&'static str> {
        match self {
            Self::C6Decode => Some("c6"),
            Self::A16Decode => Some("generic"),
            _ => None,
        }
    }

    pub fn from_record(path: &str, kernel: Option<&str>) -> Result<Self> {
        Self::ALL.into_iter().find(|found| found.path() == path && found.kernel() == kernel)
            .with_context(|| format!("no FITQ 2.0 slot kernel has path {path:?} and kernel {kernel:?}"))
    }

    pub const fn prefill(self) -> bool { matches!(self, Self::A8Prefill | Self::A16Prefill) }
    pub const fn a8(self) -> bool { matches!(self, Self::A8Decode | Self::A8Prefill) }

    /// Whether there is a program of this kernel for a class.
    pub const fn serves(self, class: SlotClass) -> bool { !self.menu(class).is_empty() }

    /// This kernel's menu of a class, in the order its exporter records; empty where it has no program
    /// ([`Self::serves`]).
    pub const fn menu(self, class: SlotClass) -> &'static [usize] {
        match (self, class) {
            (Self::C6Decode, SlotClass::L) => &C6_L,
            (Self::C6Decode, SlotClass::M) => &C6_M,
            (Self::C6Decode, SlotClass::H) => &C6_H,
            (_, SlotClass::L) => &CLASS_L,
            (Self::A8Prefill | Self::A16Prefill, SlotClass::M) => &WS_M,
            (_, SlotClass::M) => &CLASS_M,
            (Self::A8Decode, SlotClass::H) => &CLASS_H,
            (_, SlotClass::H) => &A16_H,
            (Self::C6Decode, SlotClass::X) => &[],
            (_, SlotClass::X) => &CLASS_X,
        }
    }

    pub fn menu_mask(self, class: SlotClass) -> u32 {
        code_menu_mask(self.menu(class)).expect("class menus hold canonical markers")
    }
}

/// The slot programs a checkpoint runs: its package's class, and which 16-bit decode serves the RTX
/// steps of up to [`C6_MAX_ROWS`] rows. This is the one place that chooses between the two: C6 where it
/// has a body for every routed code of a gated checkpoint, else the generic kernel. The package holds
/// both, and the record of each names its kernel. Sparks have the generic kernel only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub struct SlotPrograms {
    pub class: SlotClass,
    pub c6_decode: bool,
}

impl SlotPrograms {
    /// Refuses, by name, a code that neither 16-bit decode has a body for.
    pub fn for_codes(codes: impl IntoIterator<Item = usize>, gated: bool) -> Result<Self> {
        let codes: Vec<usize> = codes.into_iter().collect();
        let class = SlotClass::for_codes(codes.iter().copied())?;
        let c6 = SlotKernel::C6Decode.menu(class);
        Ok(Self { class, c6_decode: gated && codes.iter().all(|code| c6.contains(code)) })
    }

    /// The 16-bit decode kernel of an RTX export of `capacity` rows.
    pub fn a16_decode_kernel(self, capacity: u32) -> SlotKernel {
        if self.c6_decode && capacity <= C6_MAX_ROWS { SlotKernel::C6Decode } else { SlotKernel::A16Decode }
    }
}

impl SlotClass {
    pub const ALL: [Self; 4] = [Self::L, Self::M, Self::H, Self::X];

    pub const fn name(self) -> &'static str {
        match self {
            Self::L => "L",
            Self::M => "M",
            Self::H => "H",
            Self::X => "X",
        }
    }

    /// The bridge info's `class_id` word.
    pub const fn id(self) -> u32 {
        match self {
            Self::L => 1,
            Self::M => 2,
            Self::H => 3,
            Self::X => 4,
        }
    }

    pub fn from_id(id: u32) -> Result<Self> {
        Self::ALL.into_iter().find(|class| class.id() == id)
            .with_context(|| format!("unknown FITQ 2.0 slot class id {id}"))
    }

    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL.into_iter().find(|class| class.name() == name)
            .with_context(|| format!("unknown FITQ 2.0 slot class {name:?} (expected L, M, H or X)"))
    }

    /// The markers naming this class's package (its exports' `bits`): the INT8 decode's menu, in
    /// width order.
    pub const fn menu(self) -> &'static [usize] {
        match self {
            Self::L => &CLASS_L,
            Self::M => &CLASS_M,
            Self::H => &CLASS_H,
            Self::X => &CLASS_X,
        }
    }

    /// The families with packages of this class (`FITQ_SLOT_CLASS_GEOMETRIES` of
    /// `python/tools/lib/_fitq_aot.py`). GLM-5.4's experts run in INT8 only, so it has none of class X.
    pub const fn families(self) -> &'static [&'static str] {
        match self {
            Self::L | Self::M | Self::H => &["glm5_flash", "qwen4_moe", "nemochonk", "hy4_flash", "glm54", "ling33"],
            Self::X => &["glm5_flash", "hy4_flash", "ling33"],
        }
    }

    /// Refuses a class the family has no packages of, naming the codes that only this class serves.
    pub fn check_family(self, family: &str) -> Result<()> {
        let narrower = Self::ALL.into_iter().filter(|class| *class < self).flat_map(|class| class.codes())
            .collect::<Vec<_>>();
        let own = self.codes().iter().filter(|code| !narrower.contains(code)).filter_map(|&code| code_kind(code))
            .collect::<Vec<_>>();
        ensure!(self.families().contains(&family),
            "FITQ 2.0 slot class {} (for {}) has no {family} packages, only {}", self.name(), own.join(", "),
            self.families().join(" and "));
        Ok(())
    }

    /// Whether a package of this class may hold programs of class `program` on `kernel`: its own, and in a class H
    /// package the INT8 decode of class X, for the families of X (#1193). The other INT8 decode has no fq5 body, and
    /// the package serves fq5 on every other path.
    pub fn holds(self, kernel: SlotKernel, program: Self) -> bool {
        self == program || (self, kernel, program) == (Self::H, SlotKernel::A8Decode, Self::X)
    }

    /// The codes a package of this class serves at 16 bits and on the prefills (C6 where [`SlotPrograms`] picks it).
    /// Its INT8 decode serves the menu its exports record.
    pub const fn codes(self) -> &'static [usize] { SlotKernel::A16Decode.menu(self) }

    /// The smallest class serving every code.
    pub fn for_codes(codes: impl IntoIterator<Item = usize>) -> Result<Self> {
        let codes: Vec<usize> = codes.into_iter().collect();
        ensure!(!codes.is_empty(), "a FITQ 2.0 slot layer needs at least one code");
        for &code in &codes {
            let kind = code_kind(code)
                .with_context(|| format!("{code} is not a canonical FITQ 2.0 routed marker"))?;
            ensure!(Self::X.codes().contains(&code), "FITQ 2.0 code {kind} has no routed slot kernel body");
        }
        Ok(Self::ALL.into_iter()
            .find(|class| codes.iter().all(|code| class.codes().contains(code)))
            .expect("X holds every routed slot code"))
    }
}

/// `SLOT_DISPATCH_PATHS`: the routed paths the dispatch policy covers.
pub const SLOT_DISPATCH_PATHS: [&str; 4] = ["a8_decode", "a16_decode", "a8_prefill", "a16_prefill"];

/// The program of one routed layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum SlotProgram {
    /// The slot class binary.
    General,
    /// The existing one-code program.
    Flat,
    /// The existing two-code program.
    Paired,
}

/// A one- or two-code cell measured more than 2% faster on the slot kernel than on its old
/// program, in the main run and in the placement-swapped run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FasterCell {
    pub path: &'static str,
    /// `[12, 0]` RTX PRO 6000, `[12, 1]` GB10.
    pub compute: [i32; 2],
    /// The layer's code kinds in ladder order.
    pub kinds: &'static [&'static str],
    pub hidden: usize,
    pub intermediate: usize,
    pub capacity: usize,
}

/// `FITQ2_SLOTS_FASTER_CELLS`: no cell is confirmed so far (#1053 (b)).
pub const FITQ2_SLOTS_FASTER_CELLS: [FasterCell; 0] = [];

/// `fitq2_slots_dispatch`: the default program of one routed layer on `path`. TJ Ask #336 lets the
/// slot kernel replace the old programs directly only if it is never slower, which is not
/// established, so one code runs the flat program and two codes the paired one unless
/// [`FITQ2_SLOTS_FASTER_CELLS`] holds the cell. The slot kernel serves layers of 3 or 4 codes and
/// every layer of a slot-class package (`slot_package`), which binds slot programs only.
pub fn default_program(
    path: &str,
    compute: [i32; 2],
    markers: &[usize],
    hidden: usize,
    intermediate: usize,
    capacity: usize,
    slot_package: bool,
) -> Result<SlotProgram> {
    ensure!(SLOT_DISPATCH_PATHS.contains(&path), "unknown FITQ 2.0 routed path {path:?}");
    let mut indices = markers.iter().map(|&marker| ladder_index(marker)
        .with_context(|| format!("{marker} is not a canonical FITQ 2.0 routed marker")))
        .collect::<Result<Vec<_>>>()?;
    indices.sort_unstable();
    indices.dedup();
    let kinds: Vec<&str> = indices.iter().map(|&index| FITQ2_CODE_LADDER[index].0).collect();
    let old = match kinds.len() {
        1 => SlotProgram::Flat,
        2 => SlotProgram::Paired,
        3..=SLOT_COUNT => SlotProgram::General,
        _ => bail!("a FITQ 2.0 slot layer holds 1..={SLOT_COUNT} distinct codes, got {markers:?}"),
    };
    // Refuses codes without a body on this path.
    let kernel = SlotKernel::ALL.into_iter().rev().find(|kernel| kernel.path() == path).expect("every path has a kernel");
    let widest = SlotClass::ALL.into_iter().rev().find(|&class| kernel.serves(class)).expect("every kernel has a class");
    for &index in &indices {
        let (kind, code) = FITQ2_CODE_LADDER[index];
        ensure!(kernel.menu(widest).contains(&code), "FITQ 2.0 code {kind} has no routed {path} slot body");
    }
    // The flat and the paired programs refuse fq5p5 (`FITQ_SLOT_ONLY_KEYS`), and those of the INT8 decode fq5 too
    // (`_SLOT_ONLY_KINDS`).
    let slot_only = |code: &usize| *code == FITQ_Q3K5P5 || *code == FITQ_Q3K5 && path == "a8_decode";
    let old = if markers.iter().any(slot_only) { SlotProgram::General } else { old };
    let faster = FITQ2_SLOTS_FASTER_CELLS.iter().any(|cell| cell.path == path && cell.compute == compute
        && cell.kinds == kinds.as_slice()
        && (cell.hidden, cell.intermediate, cell.capacity) == (hidden, intermediate, capacity));
    Ok(if slot_package || faster { SlotProgram::General } else { old })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The binary's header check must take every class and menu a kernel can have, and no other class for it.
    #[test]
    fn the_native_header_check_takes_every_class_menu() {
        assert_eq!(cuteafd_ffi::SLOT_MENU_CODES, FITQ2_CODE_LADDER.len());
        for kernel in SlotKernel::ALL {
            for class in SlotClass::ALL.into_iter().filter(|&class| kernel.serves(class)) {
                let menu = kernel.menu_mask(class);
                assert!(cuteafd_ffi::slot_class_fits_menu(class.id(), menu), "{kernel:?} {class:?} {menu:#x}");
                assert_eq!(cuteafd_ffi::slot_class_fits_menu(SlotClass::X.id(), menu), class == SlotClass::X);
                assert!(!cuteafd_ffi::slot_class_fits_menu(SlotClass::ALL.len() as u32 + 1, menu));
            }
        }
    }

    #[test]
    fn classes_nest_in_every_kernel_and_refuse_codes_without_a_body() -> Result<()> {
        let mask = |kernel: SlotKernel| SlotClass::ALL.map(|class| kernel.menu_mask(class));
        assert_eq!(mask(SlotKernel::A8Decode), [0xff, 0x3ff, 0x4fff, 0x7fff]);
        assert_eq!(mask(SlotKernel::C6Decode), [0x7f, 0x417f, 0x457f, 0]);
        assert_eq!(mask(SlotKernel::A16Decode), [0xff, 0x3ff, 0x5fff, 0x7fff]);
        assert_eq!(mask(SlotKernel::A8Prefill), [0xff, 0x7ff, 0x5fff, 0x7fff]);
        assert_eq!(mask(SlotKernel::A16Prefill), mask(SlotKernel::A8Prefill));
        for kernel in SlotKernel::ALL {
            assert_eq!(SlotKernel::from_record(kernel.path(), kernel.kernel())?, kernel);
            let [l, m, h, x] = mask(kernel);
            assert!(l & !m == 0 && m & !h == 0 && (h & !x == 0 || !kernel.serves(SlotClass::X)), "{kernel:?} classes nest");
            // A layer's class is chosen once, so each kernel but C6 must decode every code of it.
            for class in SlotClass::ALL.into_iter().filter(|&class| kernel.serves(class)) {
                let holds = |codes: &[usize]| codes.iter().all(|code| kernel.menu(class).contains(code));
                assert_eq!(holds(class.codes()), match kernel {
                    SlotKernel::C6Decode => false,
                    SlotKernel::A8Decode => class != SlotClass::H,
                    _ => true,
                }, "{kernel:?} {class:?}");
                assert!(kernel == SlotKernel::C6Decode || holds(class.menu()));
                for program in SlotClass::ALL {
                    assert_eq!(class.holds(kernel, program), program == class
                        || (class, kernel, program) == (SlotClass::H, SlotKernel::A8Decode, SlotClass::X));
                }
            }
        }
        for (path, kernel) in [("a16_decode", None), ("a8_decode", Some("c6")), ("a16_prefill", Some("generic")), ("decode", None)] {
            assert!(SlotKernel::from_record(path, kernel).is_err(), "{path} {kernel:?}");
        }
        assert_eq!(SlotClass::for_codes([FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2])?, SlotClass::L);
        assert_eq!(SlotClass::for_codes([FITQ_FQ1, FITQ_FQ1P5, FITQ_Q3K2P5])?, SlotClass::L);
        assert_eq!(SlotClass::for_codes([FITQ_FQ0P5, FITQ_FQ1P25, FITQ_FQ2, FITQ_FQ3])?, SlotClass::M);
        // fq4 is in the prefills' M, but the decodes need H for it.
        assert_eq!(SlotClass::for_codes([FITQ_FQ0P75, FITQ_FQ2, 4])?, SlotClass::H);
        assert_eq!(SlotClass::for_codes([FITQ_FQ1P75, FITQ_FQ3, FITQ_Q4K6])?, SlotClass::H);
        assert_eq!(SlotClass::for_codes([FITQ_FQ2, FITQ_Q3K5])?, SlotClass::H);
        for codes in [&[FITQ_Q3K5P5][..], &[FITQ_FQ2, FITQ_Q3K5P5], &[FITQ_FQ0P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6]] {
            assert_eq!(SlotClass::for_codes(codes.iter().copied())?, SlotClass::X);
        }
        for bad in [2, 8] {
            assert!(SlotClass::for_codes([bad]).is_err(), "stored-width aliases and plain8 are not routed markers");
        }
        // One name per class.
        assert_eq!(SlotClass::ALL.map(SlotClass::menu).into_iter().collect::<std::collections::BTreeSet<_>>().len(), 4);
        assert!(SlotKernel::A8Decode.menu(SlotClass::X).iter().all(|code| SlotClass::H.codes().contains(code) || *code == FITQ_Q3K5P5),
            "class X's INT8 decode serves every code of a class H package");
        for family in ["glm5_flash", "hy4_flash", "glm54", "qwen4_moe", "nemochonk", "ling33"] {
            assert!(SlotClass::H.check_family(family).is_ok());
            let checked = SlotClass::X.check_family(family);
            assert_eq!(checked.is_ok(), ["glm5_flash", "hy4_flash", "ling33"].contains(&family), "{family}");
            if let Err(error) = checked {
                assert_eq!(error.to_string(),
                    format!("FITQ 2.0 slot class X (for fq5p5) has no {family} packages, only glm5_flash and hy4_flash and ling33"));
            }
        }
        for class in SlotClass::ALL {
            assert_eq!(SlotClass::from_id(class.id())?, class);
            assert_eq!(SlotClass::from_name(class.name())?, class);
        }
        Ok(())
    }

    #[test]
    fn c6_decodes_gated_checkpoints_whose_codes_all_have_its_body() -> Result<()> {
        let low = [FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2];
        for extra in [None, Some(FITQ_FQ3), Some(4), Some(FITQ_Q4K6), Some(FITQ_Q3K2P5), Some(FITQ_Q2K3P5),
            Some(FITQ_Q3K4P5), Some(FITQ_Q3K5), Some(FITQ_Q3K5P5)] {
            let codes = || low.into_iter().chain(extra);
            let c6 = extra.is_none_or(|code| [FITQ_FQ3, 4, FITQ_Q4K6].contains(&code));
            let gated = SlotPrograms::for_codes(codes(), true)?;
            assert_eq!(gated.c6_decode, c6, "{extra:?}");
            assert_eq!(gated.class, SlotClass::for_codes(codes())?);
            assert!(!SlotPrograms::for_codes(codes(), false)?.c6_decode, "C6 has no ungated body");
            for capacity in [1, 16, 80, 128] {
                assert_eq!(gated.a16_decode_kernel(capacity) == SlotKernel::C6Decode, c6 && capacity <= 80);
            }
        }
        Ok(())
    }

    #[test]
    fn default_dispatch_keeps_the_old_programs_for_one_and_two_codes() -> Result<()> {
        let codes = SlotClass::H.menu();
        for path in SLOT_DISPATCH_PATHS {
            for compute in [[12, 0], [12, 1]] {
                for (hidden, intermediate) in [(2048, 512), (4096, 1024), (4096, 2048)] {
                    for capacity in [1, 8, 16, 64, 256, 4096] {
                        let program = |markers: &[usize], slot_package| default_program(path, compute, markers,
                            hidden, intermediate, capacity, slot_package);
                        for (i, &a) in codes.iter().enumerate() {
                            assert_eq!(program(&[a], false)?, SlotProgram::Flat);
                            for &b in &codes[i + 1..] {
                                assert_eq!(program(&[b, a, b], false)?, SlotProgram::Paired);
                            }
                        }
                        let four = [FITQ_FQ0P5, FITQ_FQ1P25, FITQ_FQ2, FITQ_FQ3];
                        assert_eq!(program(&four[..3], false)?, SlotProgram::General);
                        assert_eq!(program(&four, false)?, SlotProgram::General);
                        // The old programs have no fq5p5, and on the INT8 decode no fq5.
                        for markers in [&[FITQ_Q3K5P5][..], &[4, FITQ_Q3K5P5]] {
                            assert_eq!(program(markers, false)?, SlotProgram::General);
                        }
                        for (markers, old) in [(&[FITQ_Q3K5][..], SlotProgram::Flat), (&[4, FITQ_Q3K5], SlotProgram::Paired)] {
                            assert_eq!(program(markers, false)?, if path == "a8_decode" { SlotProgram::General } else { old });
                        }
                        // A slot-class package binds slot programs for every layer.
                        for count in 1..=four.len() {
                            assert_eq!(program(&four[..count], true)?, SlotProgram::General);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn default_dispatch_refuses_paths_codes_and_layers_it_cannot_serve() {
        let error = |path, markers: &[usize]| format!("{:#}",
            default_program(path, [12, 0], markers, 2048, 512, 8, false).unwrap_err());
        assert!(error("a8d", &[FITQ_FQ2]).contains("unknown FITQ 2.0 routed path"));
        assert!(error("a8_decode", &[2]).contains("not a canonical FITQ 2.0 routed marker"));
        for markers in [&[][..], &[FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ2, FITQ_FQ3]] {
            assert!(error("a8_decode", markers).contains("distinct codes"));
        }
    }
}
