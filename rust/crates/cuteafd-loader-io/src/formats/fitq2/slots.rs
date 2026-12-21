//! The FITQ 2.0 slot ABI of the general routed kernel (#1053, DESIGN-1053 section 1.4(i)).
//!
//! One class binary serves every MoE layer whose 1..=4 codes lie in its width-class menu: each
//! layer binds all [`SLOT_COUNT`] slots (resident slots first, absent slots with code 0, zero
//! counts and the shared sentinel guard) over one `total_experts = E` stride.
//!
//! The code ladder, the class menus and the default dispatch mirror SparkInfer
//! (`b12x/moe/_shared/kernels/w4a16/fitq2_slots.py`: `FITQ2_CODE_LADDER`, `SLOT_DISPATCH_PATHS`,
//! `FITQ2_SLOTS_FASTER_CELLS`, `fitq2_slots_dispatch`; `fitq2_slots_a8_decode.py`: `A8S_CLASSES`), mirrored from [`SPARKINFER_SOURCE`]. The exporter
//! records every class binary's menu and bitmask, the loader checks them against these tables,
//! and `scripts/tests/test_fitq2_slots_mirror.py` pins them to the pinned SparkInfer source.
use crate::formats::exl3_storage::{
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3,
    FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6,
};
use anyhow::{bail, ensure, Context, Result};

/// The SparkInfer commit these tables were copied from (#1053 ticket (b), old programs by default).
pub const SPARKINFER_SOURCE: &str = "91a4112a8d58";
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

/// A width class of the routed INT8 decode slot kernel (nested menus in width order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
pub enum SlotClass {
    /// fq0p5 ..= fq2p5 (tiles of 20 words or fewer).
    L,
    /// L + fq3, fq3p5.
    M,
    /// M + fq4, fq4p5, fq6 (fq5 and fq5p5 have no INT8 routed decoder).
    H,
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

impl SlotClass {
    pub const ALL: [Self; 3] = [Self::L, Self::M, Self::H];

    pub const fn name(self) -> &'static str {
        match self {
            Self::L => "L",
            Self::M => "M",
            Self::H => "H",
        }
    }

    /// The bridge info's `class_id` word.
    pub const fn id(self) -> u32 {
        match self {
            Self::L => 1,
            Self::M => 2,
            Self::H => 3,
        }
    }

    pub fn from_id(id: u32) -> Result<Self> {
        Self::ALL.into_iter().find(|class| class.id() == id)
            .with_context(|| format!("unknown FITQ 2.0 slot class id {id}"))
    }

    pub fn from_name(name: &str) -> Result<Self> {
        Self::ALL.into_iter().find(|class| class.name() == name)
            .with_context(|| format!("unknown FITQ 2.0 slot class {name:?} (expected L, M or H)"))
    }

    /// The class menu's markers, in width order.
    pub const fn menu(self) -> &'static [usize] {
        match self {
            Self::L => &CLASS_L,
            Self::M => &CLASS_M,
            Self::H => &CLASS_H,
        }
    }

    pub fn menu_mask(self) -> u32 {
        code_menu_mask(self.menu()).expect("class menus hold canonical markers")
    }

    /// The smallest class whose menu holds every code.
    pub fn for_codes(codes: impl IntoIterator<Item = usize>) -> Result<Self> {
        let codes: Vec<usize> = codes.into_iter().collect();
        ensure!(!codes.is_empty(), "a FITQ 2.0 slot layer needs at least one code");
        for &code in &codes {
            let kind = code_kind(code)
                .with_context(|| format!("{code} is not a canonical FITQ 2.0 routed marker"))?;
            ensure!(CLASS_H.contains(&code), "FITQ 2.0 code {kind} has no routed INT8 decode slot body");
        }
        Ok(Self::ALL.into_iter()
            .find(|class| codes.iter().all(|code| class.menu().contains(code)))
            .expect("H holds every routed INT8 code"))
    }
}

/// `SLOT_DISPATCH_PATHS`: the routed paths the dispatch policy covers.
pub const SLOT_DISPATCH_PATHS: [&str; 4] = ["a8_decode", "a16_decode", "a8_prefill", "a16_prefill"];
/// The paths whose slot kernel this engine binds; [`default_program`] refuses the others by name.
pub const SLOT_KERNEL_PATHS: [&str; 1] = ["a8_decode"];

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
    ensure!(SLOT_KERNEL_PATHS.contains(&path), "FITQ 2.0 path {path:?} has no slot kernel in this engine");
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
    // Refuses codes without an INT8 decode body.
    SlotClass::for_codes(indices.iter().map(|&index| FITQ2_CODE_LADDER[index].1))?;
    let faster = FITQ2_SLOTS_FASTER_CELLS.iter().any(|cell| cell.path == path && cell.compute == compute
        && cell.kinds == kinds.as_slice()
        && (cell.hidden, cell.intermediate, cell.capacity) == (hidden, intermediate, capacity));
    Ok(if slot_package || faster { SlotProgram::General } else { old })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_nest_in_width_order_and_refuse_codes_without_an_int8_body() -> Result<()> {
        assert_eq!(SlotClass::L.menu_mask(), 0xff);
        assert_eq!(SlotClass::M.menu_mask(), 0x3ff);
        assert_eq!(SlotClass::H.menu_mask(), 0x3ff | 1 << 10 | 1 << 11 | 1 << 14);
        assert_eq!(SlotClass::for_codes([FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2])?, SlotClass::L);
        assert_eq!(SlotClass::for_codes([FITQ_FQ1, FITQ_FQ1P5, FITQ_Q3K2P5])?, SlotClass::L);
        assert_eq!(SlotClass::for_codes([FITQ_FQ0P5, FITQ_FQ1P25, FITQ_FQ2, FITQ_FQ3])?, SlotClass::M);
        assert_eq!(SlotClass::for_codes([FITQ_FQ0P75, FITQ_FQ2, 4])?, SlotClass::H);
        assert_eq!(SlotClass::for_codes([FITQ_FQ1P75, FITQ_FQ3, FITQ_Q4K6])?, SlotClass::H);
        for code in [FITQ_Q3K5, FITQ_Q3K5P5] {
            let error = format!("{:#}", SlotClass::for_codes([FITQ_FQ2, code]).unwrap_err());
            assert!(error.contains("no routed INT8 decode slot body"), "{error}");
        }
        assert!(SlotClass::for_codes([2]).is_err(), "stored-width aliases are not canonical markers");
        for class in SlotClass::ALL {
            assert_eq!(SlotClass::from_id(class.id())?, class);
            assert_eq!(SlotClass::from_name(class.name())?, class);
        }
        Ok(())
    }

    #[test]
    fn default_dispatch_keeps_the_old_programs_for_one_and_two_codes() -> Result<()> {
        let codes = SlotClass::H.menu();
        for compute in [[12, 0], [12, 1]] {
            for (hidden, intermediate) in [(2048, 512), (4096, 1024), (4096, 2048)] {
                for capacity in [1, 8, 16, 64] {
                    let program = |markers: &[usize], slot_package| default_program("a8_decode", compute, markers,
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
                    // A slot-class package binds slot programs for every layer.
                    for count in 1..=four.len() {
                        assert_eq!(program(&four[..count], true)?, SlotProgram::General);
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
        for path in SLOT_DISPATCH_PATHS.into_iter().filter(|path| !SLOT_KERNEL_PATHS.contains(path)) {
            let error = error(path, &[FITQ_FQ2]);
            assert!(error.contains(path) && error.contains("no slot kernel"), "{error}");
        }
        assert!(error("a8d", &[FITQ_FQ2]).contains("unknown FITQ 2.0 routed path"));
        assert!(error("a8_decode", &[FITQ_Q3K5]).contains("no routed INT8 decode slot body"));
        assert!(error("a8_decode", &[2]).contains("not a canonical FITQ 2.0 routed marker"));
        for markers in [&[][..], &[FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ2, FITQ_FQ3]] {
            assert!(error("a8_decode", markers).contains("distinct codes"));
        }
    }
}
