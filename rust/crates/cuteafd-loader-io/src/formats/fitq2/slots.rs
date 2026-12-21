//! The FITQ 2.0 slot ABI of the general routed kernel (#1053, DESIGN-1053 section 1.4(i)).
//!
//! One class binary serves every MoE layer whose 1..=4 codes lie in its width-class menu: each
//! layer binds all [`SLOT_COUNT`] slots (resident slots first, absent slots with code 0, zero
//! counts and the shared sentinel guard) over one `total_experts = E` stride.
//!
//! The code ladder, the class menus and the default dispatch table mirror SparkInfer
//! (`b12x/moe/_shared/kernels/w4a16/fitq2_slots.py`: `FITQ2_CODE_LADDER`, `FITQ2_SLOTS_BASE_CELLS`;
//! `fitq2_slots_a8_decode.py`: `A8S_CLASSES`), mirrored from [`SPARKINFER_SOURCE`]. The exporter
//! records every class binary's menu and bitmask, the loader checks them against these tables,
//! and `scripts/tests/test_fitq2_slots_mirror.py` pins them to the pinned SparkInfer source.
use crate::formats::exl3_storage::{
    FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3,
    FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6,
};
use anyhow::{bail, ensure, Context, Result};

/// The SparkInfer commit these tables were copied from (#1053 ticket (b), master).
pub const SPARKINFER_SOURCE: &str = "d2669d2bba55";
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

/// The default kernel of one routed INT8 decode layer at one capacity (TJ Ask #336).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum SlotProgram {
    /// The slot class binary.
    General,
    /// The existing one-code program.
    Flat,
    /// The existing two-code program.
    Paired,
}

/// A measured cell where the general kernel was confirmed slower than its base in the main and
/// the placement-swapped run: such layers keep the flat or paired program by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseCell {
    /// `[12, 0]` RTX PRO 6000, `[12, 1]` GB10.
    pub compute: [i32; 2],
    /// The layer's code kinds in ladder order.
    pub kinds: &'static [&'static str],
    pub hidden: usize,
    pub intermediate: usize,
    pub capacity: usize,
    /// The measured ratio (general over base), main and swapped runs.
    pub evidence: &'static str,
}

/// `FITQ2_SLOTS_BASE_CELLS` (#1053 (b) retime on 5f5c209a: RTX #30979, Spark #31002).
pub const FITQ2_SLOTS_BASE_CELLS: [BaseCell; 6] = [
    BaseCell { compute: [12, 0], kinds: &["fq6"], hidden: 2048, intermediate: 512, capacity: 8,
        evidence: "q4 T6 one:fq6 vs flat, 8 rows uniform: main 1.0480, swapped 1.0460" },
    BaseCell { compute: [12, 0], kinds: &["fq6"], hidden: 2048, intermediate: 512, capacity: 16,
        evidence: "q4 T6 one:fq6 vs flat, 16 rows zipf: main 1.0324, swapped 1.0281" },
    BaseCell { compute: [12, 1], kinds: &["fq4"], hidden: 4096, intermediate: 1024, capacity: 1,
        evidence: "glmf2 one:fq4 vs flat, 1 row: T4 uniform main 1.0334, swapped 1.0327" },
    BaseCell { compute: [12, 1], kinds: &["fq6"], hidden: 4096, intermediate: 1024, capacity: 1,
        evidence: "glmf2 T6 one:fq6 vs flat, 1 row: uniform main 1.0299, swapped 1.0354" },
    BaseCell { compute: [12, 1], kinds: &["fq3", "fq4"], hidden: 4096, intermediate: 1024, capacity: 1,
        evidence: "glmf2 P:fq3+fq4 vs paired, 1 row: hi75 uniform main 1.0385, swapped 1.0401" },
    BaseCell { compute: [12, 1], kinds: &["fq0p75", "fq4"], hidden: 4096, intermediate: 1024, capacity: 1,
        evidence: "glmf2 T4 subset vs paired, 1 row zipf: main 1.0301, swapped 1.0313" },
];

/// `fitq2_slots_dispatch`: the default program of one routed INT8 decode layer, with the base
/// cell that keeps a flat or paired program.
pub fn default_program(
    compute: [i32; 2],
    markers: &[usize],
    hidden: usize,
    intermediate: usize,
    capacity: usize,
) -> Result<(SlotProgram, Option<&'static BaseCell>)> {
    let mut indices = markers.iter().map(|&marker| ladder_index(marker)
        .with_context(|| format!("{marker} is not a canonical FITQ 2.0 routed marker")))
        .collect::<Result<Vec<_>>>()?;
    indices.sort_unstable();
    indices.dedup();
    if !(1..=SLOT_COUNT).contains(&indices.len()) {
        bail!("a FITQ 2.0 slot layer holds 1..={SLOT_COUNT} distinct codes, got {markers:?}");
    }
    let kinds: Vec<&str> = indices.iter().map(|&index| FITQ2_CODE_LADDER[index].0).collect();
    let cell = FITQ2_SLOTS_BASE_CELLS.iter().find(|cell| cell.compute == compute && cell.kinds == kinds.as_slice()
        && (cell.hidden, cell.intermediate, cell.capacity) == (hidden, intermediate, capacity));
    Ok(match cell {
        Some(cell) if kinds.len() == 1 => (SlotProgram::Flat, Some(cell)),
        Some(cell) => (SlotProgram::Paired, Some(cell)),
        None => (SlotProgram::General, None),
    })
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
    fn default_dispatch_keeps_base_programs_only_on_their_measured_cells() -> Result<()> {
        let general = |compute, markers: &[usize], h, i, cap| -> Result<bool> {
            Ok(default_program(compute, markers, h, i, cap)?.0 == SlotProgram::General)
        };
        assert_eq!(default_program([12, 0], &[FITQ_Q4K6], 2048, 512, 8)?.0, SlotProgram::Flat);
        assert_eq!(default_program([12, 0], &[FITQ_Q4K6], 2048, 512, 16)?.0, SlotProgram::Flat);
        assert_eq!(default_program([12, 1], &[4, FITQ_FQ3], 4096, 1024, 1)?.0, SlotProgram::Paired);
        assert_eq!(default_program([12, 1], &[4, FITQ_FQ0P75], 4096, 1024, 1)?.0, SlotProgram::Paired);
        // Neighbours stay general: other capacities, arches, geometries and supersets.
        assert!(general([12, 0], &[FITQ_Q4K6], 2048, 512, 1)?);
        assert!(general([12, 0], &[FITQ_Q4K6], 2048, 512, 32)?);
        assert!(general([12, 1], &[FITQ_Q4K6], 2048, 512, 8)?);
        assert!(general([12, 0], &[FITQ_Q4K6], 4096, 2048, 8)?);
        assert!(general([12, 1], &[4], 4096, 1024, 2)?);
        assert!(general([12, 1], &[FITQ_FQ3, 4, FITQ_Q4K6], 4096, 1024, 1)?);
        assert!(general([12, 1], &[FITQ_FQ3], 4096, 1024, 1)?);
        assert!(default_program([12, 0], &[FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ2, FITQ_FQ3], 2048, 512, 8)
            .is_err());
        Ok(())
    }
}
