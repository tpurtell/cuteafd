//! Exact-row qualification ABI. The serving selector remains restricted to ordinary KV.
use super::bms_post::{geometry, page, staging_view};
use super::{
    check_program_abi, validate_operands, validate_program_operands, Buffer, OperandCheck, Program,
    ProgramSpec, Programs, Scalar,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsStaging, GqaBmsKvLayout};
use std::ffi::c_void;

const POINTERS: &[&str] = &[
    "q",
    "kv",
    "positions",
    "page_table",
    "out",
    "staging",
    "staging_slots",
    "launch_rows",
];
const PREFIX: &str = "ergo_attention_gqa_h64_full_";

pub(crate) fn candidate(name: &str) -> bool {
    matches!(
        name.strip_suffix("_live")
            .unwrap_or(name)
            .strip_prefix(PREFIX),
        Some("i4m" | "i8_i4m")
    )
}

pub(crate) fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<()> {
    let layout = match spec.geometry["kv_format"].as_str() {
        Some("i4m") => GqaBmsKvLayout::I4m,
        Some("i8:i4m") => GqaBmsKvLayout::I8I4m,
        _ => anyhow::bail!("Ergo reader requires an unrotated BMS layout"),
    };
    ensure!(
        entry.get("card_plans").is_none(),
        "unexpected Ergo BMS reader card plans"
    );
    ensure!(
        entry["op"] == "ergo_gqa" && entry["name"] == spec.name,
        "wrong Ergo BMS operation"
    );
    Reader::validate_manifest(spec, layout)?;
    let c = layout.channels(8, 128, 128);
    crate::programs::validate_typed_record_operands(
        &spec.name,
        entry,
        &[
            ("q", "bfloat16", "[rows,64,128]", "in"),
            (
                "kv",
                "uint8",
                &format!("[pages,{}]", page(layout).stride()),
                "in",
            ),
            ("positions", "int64", "[rows]", "in"),
            ("page_table", "int32", "[rows,table_stride]", "in"),
            ("out", "bfloat16", "[rows,64,128]", "out"),
            (
                "staging",
                "bfloat16",
                &format!("[staging_slots,64,{c}]"),
                "in",
            ),
            ("staging_slots", "int32", "[rows]", "in"),
            ("launch_rows", "bfloat16", &format!("[rows,{c}]"), "in"),
        ],
        &[
            ("rows", "int32"),
            ("table_stride", "int32"),
            ("staging_slot_stride", "int64"),
        ],
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub layout: GqaBmsKvLayout,
    pub rows: usize,
    pub table_stride: usize,
    pub pages: usize,
    /// Admitted full-attention staging bank for this rank.
    pub bank: BmsStaging,
}

pub struct Batch {
    pub shape: Shape,
    pub q: Buffer,
    pub kv: Buffer,
    pub positions: Buffer,
    pub page_table: Buffer,
    pub out: Buffer,
    pub staging: Buffer,
    pub staging_slots: Buffer,
    pub launch_rows: Buffer,
}

impl Batch {
    fn check(&self, program: Option<&Program<'_>>) -> Result<[Scalar; 3]> {
        let Shape {
            layout,
            rows,
            table_stride,
            pages,
            bank,
        } = self.shape;
        ensure!(
            !layout.rotated()
                && (1..=i32::MAX as usize).contains(&rows)
                && (1..=i32::MAX as usize).contains(&pages)
                && (1..=pages).contains(&table_stride),
            "invalid exact Ergo BMS reader shape"
        );
        let table = rows
            .checked_mul(table_stride)
            .and_then(|x| x.checked_mul(4))
            .context("page table overflow")?;
        let q = rows.checked_mul(64 * 128 * 2).context("query overflow")?;
        let pool = pages
            .checked_mul(page(layout).stride())
            .context("pool overflow")?;
        let channels = layout.channels(8, 128, 128);
        let (stride, staged) = staging_view(bank, channels)?;
        let row = channels * 2;
        let ops = [
            OperandCheck::read(self.q, q, 16),
            OperandCheck::dyn_read(self.kv, pool, 16),
            OperandCheck::read(self.positions, rows * 8, 8),
            OperandCheck::read(self.page_table, table, 4),
            OperandCheck::write(self.out, q, 16),
            OperandCheck::dyn_read(self.staging, staged, 16),
            OperandCheck::read(self.staging_slots, rows * 4, 4),
            OperandCheck::read(
                self.launch_rows,
                rows.checked_mul(row).context("packed row overflow")?,
                16,
            ),
        ];
        match program {
            Some(p) => validate_program_operands(p, PREFIX, &ops)?,
            None => validate_operands(PREFIX, &ops)?,
        }
        Ok([
            Scalar::I32(rows as i32),
            Scalar::I32(table_stride as i32),
            Scalar::I64(stride),
        ])
    }

    pub fn validate(&self) -> Result<()> {
        self.check(None).map(drop)
    }
}

pub struct Reader<'a> {
    program: Program<'a>,
    layout: GqaBmsKvLayout,
}

impl<'a> Reader<'a> {
    pub fn validate_manifest(spec: &ProgramSpec, layout: GqaBmsKvLayout) -> Result<()> {
        ensure!(!layout.rotated(), "Ergo P1 has no rotated reader");
        let name = format!("{PREFIX}{}", layout.program_tag());
        check_program_abi(spec, &name, POINTERS, b"iil")?;
        let c = layout.channels(8, 128, 128);
        let g = &spec.geometry;
        ensure!(
            geometry(layout)
                .as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| g[k] == *v)
                && g["mode"] == "attention"
                && g["rows_per_cta"] == 1
                && g.get("staging_slot_stride").is_none()
                && g["launch_rows_stride"] == c
                && g.get("live_rows").is_none()
                && g.get("rht_layout_version").is_none()
                && spec.scratch.is_empty(),
            "{name}: incompatible BMS geometry"
        );
        Ok(())
    }

    pub fn load(programs: &'a Programs<'a>, layout: GqaBmsKvLayout) -> Result<Self> {
        let program = programs.program(&format!("{PREFIX}{}", layout.program_tag()), POINTERS)?;
        Self::validate_manifest(program.spec(), layout)?;
        Ok(Self { program, layout })
    }

    /// Preflight the bound device and every operand before issuing a prepared upload.
    pub fn validate(&self, b: &Batch) -> Result<()> {
        ensure!(self.layout == b.shape.layout, "Ergo reader layout mismatch");
        b.check(Some(&self.program)).map(drop)
    }

    /// # Safety
    /// Use layer-local buffers on the loaded CUDA device, alive through stream completion.
    /// Upload the validated scheduler tables unmodified. Each position indexes its own
    /// allocated page table. Slot -1 requires the complete current page in packed rows.
    /// Earlier pages must have finished sealing and all staging writes precede this read.
    pub unsafe fn launch(&self, b: &Batch, stream: *mut c_void) -> Result<()> {
        ensure!(self.layout == b.shape.layout, "Ergo reader layout mismatch");
        let scalars = b.check(Some(&self.program))?;
        let ptrs = [
            b.q.ptr,
            b.kv.ptr,
            b.positions.ptr,
            b.page_table.ptr,
            b.out.ptr,
            b.staging.ptr,
            b.staging_slots.ptr,
            b.launch_rows.ptr,
        ];
        // SAFETY: caller owns contents and lifetime, check verified extents and disjoint writes.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buf(ptr: usize, bytes: usize) -> Buffer {
        Buffer {
            ptr: ptr as *mut c_void,
            bytes,
            device_id: 0,
            flags: 0,
        }
    }

    #[test]
    fn reader_launch_uses_admitted_bank_and_checks_extents() -> Result<()> {
        // SM120 reader descriptors from TP1 export job 29700.
        let entries: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/ergo_bms_reader_sm120.json"
        ))?;
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let attach = |entries: &[serde_json::Value]| {
            library
                .programs()?
                .with_manifest_value(serde_json::json!({"programs":entries}))
        };
        let programs = attach(&entries)?;
        for layout in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
            let reader = Reader::load(&programs, layout)?;
            let c = layout.channels(8, 128, 128);
            let size = 65 * 64 * 128 * 2;
            let mut batch = Batch {
                shape: Shape {
                    layout,
                    rows: 65,
                    table_stride: 2,
                    pages: 4,
                    bank: BmsStaging::new(3, 16, c, 64)?,
                },
                q: buf(0x1000000, size),
                kv: buf(0x2000000, 4 * page(layout).stride()),
                positions: buf(0x3000000, 65 * 8),
                page_table: buf(0x4000000, 65 * 2 * 4),
                out: buf(0x5000000, size),
                staging: buf(0x6000000, 0),
                staging_slots: buf(0x7000000, 65 * 4),
                launch_rows: buf(0x8000000, 65 * c * 2),
            };
            // Reuse one bound program for different admitted banks. The staging
            // view starts at this layer in slot zero and ends after it in slot two.
            for layers in [2, 16] {
                batch.shape.bank = BmsStaging::new(3, layers, c, 64)?;
                batch.staging.bytes = (2 * layers + 1) * 64 * c * 2;
                fixture.record_program_launches(&library)?;
                reader.validate(&batch)?;
                // SAFETY: the CPU fixture only records arguments, without accessing buffers.
                unsafe { reader.launch(&batch, std::ptr::null_mut())? };
                let launches = fixture.program_launches(&library)?;
                assert_eq!(launches.len(), 1);
                assert_eq!(launches[0].scalars, [65, 2, (layers * 64 * c) as u64]);
                batch.staging.bytes -= 1;
                assert!(reader.validate(&batch).is_err());
                batch.staging.bytes += 1;
            }
            let bank = batch.shape.bank;
            for (layers, channels) in [(0, c), (8, c * 2)] {
                batch.shape.bank = BmsStaging::new(1, layers, channels, 64)?;
                assert!(reader.validate(&batch).is_err());
                assert!(batch.validate().is_err());
            }
            batch.shape.bank = bank;
            let mut bad = entries.clone();
            let index = entries
                .iter()
                .position(|e| e["name"] == reader.program.spec().name)
                .unwrap();
            bad[index]["geometry"]["staging_slot_stride"] = (bank.slot_bytes()? / 2).into();
            assert!(attach(&bad).is_err(), "static staging stride accepted");
            bad[index] = entries[index].clone();
            bad[index]["scalars"][2]["type"] = "int32".into();
            assert!(attach(&bad).is_err(), "narrow stride accepted");
            bad[index]["scalars"].as_array_mut().unwrap().pop();
            assert!(attach(&bad).is_err(), "missing stride accepted");
            let fields: [fn(&mut Batch) -> &mut Buffer; 8] = [
                |b| &mut b.q,
                |b| &mut b.kv,
                |b| &mut b.positions,
                |b| &mut b.page_table,
                |b| &mut b.out,
                |b| &mut b.staging,
                |b| &mut b.staging_slots,
                |b| &mut b.launch_rows,
            ];
            for field in fields {
                field(&mut batch).bytes -= 1;
                assert!(batch.validate().is_err());
                field(&mut batch).bytes += 1;
                field(&mut batch).device_id = 1;
                assert!(batch.validate().is_err());
                field(&mut batch).device_id = 0;
            }
            let original = batch.shape;
            for bad in [
                Shape {
                    table_stride: 0,
                    ..original
                },
                Shape {
                    bank: BmsStaging {
                        slots: 0,
                        ..original.bank
                    },
                    ..original
                },
                Shape {
                    layout: GqaBmsKvLayout::I4mr,
                    ..original
                },
                Shape {
                    pages: 1,
                    ..original
                },
            ] {
                batch.shape = bad;
                assert!(batch.validate().is_err());
            }
            batch.shape = original;
            batch.out.ptr = (batch.staging.ptr as usize + batch.staging.bytes - 16) as *mut c_void;
            assert!(batch.validate().is_err());
        }
        Ok(())
    }
}
