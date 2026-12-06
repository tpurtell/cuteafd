//! GPU row-invariance sweep of the DeepSeek V4 decode and verify programs. `spec == decode`
//! bitwise (AGENTS) needs every row's result to be independent of how many rows share its step.
//!
//! Each op runs every logical unit alone (one decode row, or one verify-shaped sequence of 1..6
//! rows), then units `0..m` together for every width in its sweep: all decode widths 1..=32 (C1
//! verify is 1..=6 rows, C5 verify 5..=30), the C4 compressor's former 24/25 route edge, and up
//! to the 64-row decode capacity. Every unit's output rows, and the state and cache bytes it
//! writes, must equal its alone run bitwise. Inputs are deterministic generated values: row
//! invariance is structural, so values only need to be finite and in range. One GPU (device 0).
//!
//! Run through golden-run `--native-test` against a sealed V4 slot: `CUTEAFD_NATIVE_LIB` (the
//! slot's library), `CUTEAFD_PROGRAM_MANIFEST` (default `/opt/cuteafd/share/PROGRAMS.json`),
//! optional `CUTEAFD_ROW_SWEEP_FAMILY` (`dsv4p`, the default, or `dsv4f`) and
//! `CUTEAFD_ROW_SWEEP_OPS` (comma-separated op names, default all).
use crate::shared::memory::device::{Allocation, Device, Stream};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::programs::Scalar;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::c_void;

/// Exported decode capacity (`_m64` programs, DECODE_ROWS).
const CAPACITY: usize = 64;
/// Rows per verify-shaped unit at most (a drafted block of 5 plus its root).
const UNIT_ROWS: usize = 6;
/// RoPE table rows: every position below (C128 decode reaches 128 * 64).
const ROPE_ROWS: usize = 128 * 66;
/// Bytes that are finite as FP8 E4M3, BF16 pairs and FP32 words alike (cache records).
const SAFE_BYTES: [u8; 6] = [0x3c, 0x40, 0x44, 0xbc, 0xc0, 0xc4];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role { In, Out, InOut, Scratch }

struct Operand { name: String, dtype: String, shape: String, role: Role }

type Ints = Box<dyn Fn(&str, &[usize]) -> Option<Vec<i64>>>;
type Scalars = Box<dyn Fn(&[usize], usize) -> Vec<Scalar>>;
type LaunchSymbols = Box<dyn Fn(&[usize]) -> Vec<(&'static str, usize)>>;

/// One program and how its units, integer operands and scalars are laid out.
struct Case {
    op: String,
    program: String,
    /// Rows a unit contributes (1 for decode, 1..=6 for a verify-shaped sequence).
    unit_rows: fn(usize) -> usize,
    /// Unit counts launched together (each from unit 0).
    widths: Vec<usize>,
    /// Symbol values for allocation (`rows` is the capacity).
    symbols: Vec<(&'static str, usize)>,
    /// Per-launch symbol overrides for row layouts (the indexer's page-table stride).
    launch_symbols: LaunchSymbols,
    /// The whole integer operand for a launch of `units`, row-major; `None` for none.
    ints: Ints,
    scalars: Scalars,
    /// Bytes per row of a scratch prefix holding the op's row output (compressor projection).
    row_scratch: Option<usize>,
}

fn decode_rows(_: usize) -> usize { 1 }
fn verify_rows(unit: usize) -> usize { 1 + unit % UNIT_ROWS }
fn decode_widths() -> Vec<usize> { (1..=32).chain([40, 48, 56, 63, 64]).collect() }
fn no_symbols() -> LaunchSymbols { Box::new(|_| Vec::new()) }
fn rows_scalar() -> Scalars { Box::new(|_, rows| vec![Scalar::I32(rows as i32)]) }
fn no_ints() -> Ints { Box::new(|_, _| None) }

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE5_E9B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn seed(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}
/// Uniform in [-1, 1).
fn unit_value(seed: u64, index: u64) -> f32 {
    (mix(seed ^ mix(index)) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
}
fn bf16_bytes(x: f32) -> [u8; 2] {
    let bits = x.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}
fn element_bytes(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "bfloat16" => 2,
        "float32" | "int32" | "uint32" => 4,
        "int64" => 8,
        "uint8" | "float8_e4m3fn" => 1,
        other => bail!("unhandled dtype {other}"),
    })
}

/// Evaluates a manifest shape (`[rows,4,7168]`, `[rows*5120]`, `[C+1]`) to elements and the
/// elements of one row when its first dimension is `rows`. Named-size shapes return `None`.
fn eval_shape(shape: &str, symbols: &HashMap<&str, usize>) -> Option<(usize, Option<usize>)> {
    let inner = shape.trim().strip_prefix('[')?.strip_suffix(']')?;
    let term = |text: &str| -> Option<usize> {
        let text = text.trim();
        text.parse().ok().or_else(|| symbols.get(text).copied())
    };
    let dim = |text: &str| -> Option<usize> {
        let mut sum = 0;
        for part in text.split('+') {
            let mut product = 1;
            for factor in part.split('*') { product *= term(factor)?; }
            sum += product;
        }
        Some(sum)
    };
    let dims: Vec<&str> = inner.split(',').collect();
    let total = dims.iter().map(|d| dim(d)).product::<Option<usize>>()?;
    let rows = symbols.get("rows").copied()?;
    let row = dims[0].trim().split('*').next().map(str::trim) == Some("rows");
    Some((total, (row && rows > 0).then(|| total / rows)))
}

fn generic_float(name: &str, row_operand: bool, last_dim: usize, s: u64, index: u64) -> f32 {
    let x = unit_value(s, index);
    if name == "cos_sin" {
        let (position, column) = (index / 64, index % 64);
        let angle = position as f32 * 160_000f32.powf(-2.0 * (column % 32) as f32 / 64.0);
        return if column < 32 { angle.cos() } else { angle.sin() };
    }
    if name.ends_with("norm") { return 1.0 + 0.1 * x; }
    if name.contains("state") { return 0.25 + 0.5 * x; }
    if name == "scale" { return 0.5 + 0.25 * x; }
    if name.starts_with("prev_") { return 0.5 + 0.5 * x; }
    if row_operand { x } else { x / (last_dim.max(1) as f32).sqrt() }
}

/// Generated bytes of `count` elements starting at element `first` of operand `name`.
fn generic_bytes(op: &str, operand: &Operand, row_operand: bool, last_dim: usize, first: u64, count: usize)
    -> Result<Vec<u8>> {
    let s = seed(op) ^ mix(seed(&operand.name));
    let mut out = Vec::with_capacity(count * element_bytes(&operand.dtype)?);
    for i in 0..count as u64 {
        let index = first + i;
        match operand.dtype.as_str() {
            "bfloat16" => out.extend(bf16_bytes(generic_float(&operand.name, row_operand, last_dim, s, index))),
            "float32" => out.extend(generic_float(&operand.name, row_operand, last_dim, s, index).to_le_bytes()),
            "float8_e4m3fn" => {
                let h = mix(s ^ mix(index));
                // Exponent 4..=9 (2^-3..2^2): finite, never the 0x7f/0xff NaN codes.
                out.push((((h & 1) as u8) << 7) | ((4 + ((h >> 1) % 6) as u8) << 3) | ((h >> 8) & 7) as u8);
            }
            "uint8" if operand.name.ends_with("_scale") => out.push(120),
            "uint8" => out.push(SAFE_BYTES[(mix(s ^ mix(index)) % SAFE_BYTES.len() as u64) as usize]),
            other => bail!("{op}: no generated values for {} ({other})", operand.name),
        }
    }
    Ok(out)
}

fn encode_ints(dtype: &str, values: &[i64]) -> Result<Vec<u8>> {
    Ok(match dtype {
        "int32" => values.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect(),
        "int64" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        other => bail!("integer operand of dtype {other}"),
    })
}

/// Byte runs where `after` differs from `before`.
fn changed_runs(before: &[u8], after: &[u8]) -> Vec<(usize, Vec<u8>)> {
    let mut runs: Vec<(usize, Vec<u8>)> = Vec::new();
    for (i, (a, b)) in before.iter().zip(after).enumerate() {
        if a == b { continue; }
        match runs.last_mut() {
            Some((start, bytes)) if *start + bytes.len() == i => bytes.push(*b),
            _ => runs.push((i, vec![*b])),
        }
    }
    runs
}

fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then_some(a.len().min(b.len())))
}

struct Sweep<'a> {
    lib: &'a NativeLibrary,
    device: Device<'a>,
    stream: Stream<'a>,
    programs: cuteafd_ffi::programs::Programs<'a>,
    manifest: HashMap<String, Value>,
}

/// What one launch left behind: output rows per unit, and every in/out buffer.
struct Launched { rows: Vec<Vec<Vec<u8>>>, inout: Vec<Vec<u8>> }

impl Sweep<'_> {
    fn entry(&self, program: &str) -> Result<&Value> {
        self.manifest.get(program).with_context(|| format!("manifest lacks {program}"))
    }

    fn run(&self, case: &Case) -> Result<Vec<String>> {
        let entry = self.entry(&case.program)?;
        let operands: Vec<Operand> = entry["pointers"].as_array().context("pointers")?.iter().map(|p| {
            let role = match p["role"].as_str() {
                Some("in") => Role::In, Some("out") => Role::Out,
                Some("inout") => Role::InOut, Some("scratch") => Role::Scratch,
                other => bail!("{}: unknown role {other:?}", case.program),
            };
            Ok(Operand { name: p["name"].as_str().context("name")?.into(),
                dtype: p["dtype"].as_str().context("dtype")?.into(),
                shape: p["shape"].as_str().context("shape")?.into(), role })
        }).collect::<Result<_>>()?;
        let names: Vec<&str> = operands.iter().map(|o| o.name.as_str()).collect();
        let program = self.programs.program(&case.program, &names)?;
        let alloc: HashMap<&str, usize> = std::iter::once(("rows", CAPACITY)).chain(case.symbols.iter().copied()).collect();
        let scratch_at_capacity = &entry["scratch_bytes_at_capacity"];
        let mut buffers = Vec::new();
        for operand in &operands {
            let bytes = match eval_shape(&operand.shape, &alloc) {
                Some((elements, _)) => elements * element_bytes(&operand.dtype)?,
                None => scratch_at_capacity[&operand.name].as_u64()
                    .with_context(|| format!("{}: unsized operand {} {}", case.program, operand.name, operand.shape))? as usize,
            };
            buffers.push(Allocation::new(self.device, bytes.max(256), crate::shared::memory::TEST)?);
        }
        // Shared inputs and the initial in/out contents never change between launches.
        let mut initial: Vec<Option<Vec<u8>>> = Vec::new();
        for (operand, buffer) in operands.iter().zip(&buffers) {
            let row = eval_shape(&operand.shape, &alloc).and_then(|(_, row)| row).is_some();
            let content = match operand.role {
                Role::In | Role::InOut if !row && !operand.dtype.starts_with("int") => {
                    let elements = buffer.buffer.bytes / element_bytes(&operand.dtype)?;
                    let last = eval_shape(&operand.shape, &alloc).map(|_| {
                        operand.shape.trim_matches(|c| c == '[' || c == ']').rsplit(',').next()
                            .and_then(|d| d.trim().parse().ok().or_else(|| alloc.get(d.trim()).copied())).unwrap_or(1)
                    }).unwrap_or(1);
                    Some(generic_bytes(&case.op, operand, false, last, 0, elements)?)
                }
                _ => None,
            };
            if let Some(content) = &content { self.lib.copy_h2d(buffer.buffer, content)?; }
            initial.push(content);
        }
        let launch = |units: &[usize]| -> Result<Launched> {
            let rows: usize = units.iter().map(|&u| (case.unit_rows)(u)).sum();
            ensure!(rows <= CAPACITY, "{}: launch of {rows} rows", case.op);
            let mut symbols = alloc.clone();
            for (name, value) in (case.launch_symbols)(units) { symbols.insert(name, value); }
            let mut layouts = Vec::new();
            for (operand, buffer) in operands.iter().zip(&buffers) {
                let row_elements = eval_shape(&operand.shape, &symbols).and_then(|(_, row)| row);
                layouts.push(row_elements);
                match operand.role {
                    Role::In if operand.dtype.starts_with("int") => {
                        let values = (case.ints)(&operand.name, units)
                            .with_context(|| format!("{}: no values for {}", case.op, operand.name))?;
                        self.lib.copy_h2d(buffer.buffer, &encode_ints(&operand.dtype, &values)?)?;
                    }
                    Role::In if row_elements.is_some() => {
                        let per_row = row_elements.unwrap();
                        let last = operand.shape.trim_matches(|c| c == '[' || c == ']').rsplit(',').next()
                            .and_then(|d| d.trim().parse().ok()).unwrap_or(per_row);
                        let mut bytes = Vec::new();
                        for &u in units {
                            for i in 0..(case.unit_rows)(u) {
                                let logical = (u * UNIT_ROWS + i) as u64;
                                bytes.extend(generic_bytes(&case.op, operand, true, last, logical * per_row as u64, per_row)?);
                            }
                        }
                        self.lib.copy_h2d(buffer.buffer, &bytes)?;
                    }
                    Role::InOut => {
                        self.lib.copy_h2d(buffer.buffer, initial[layouts.len() - 1].as_ref()
                            .with_context(|| format!("{}: row-shaped in/out {}", case.op, operand.name))?)?;
                    }
                    Role::Out | Role::Scratch => {
                        self.lib.copy_h2d(buffer.buffer, &vec![0xa5; buffer.buffer.bytes])?;
                    }
                    Role::In => {}
                }
            }
            let pointers: Vec<*mut c_void> = buffers.iter().map(|b| b.buffer.ptr).collect();
            // SAFETY: every operand is a live device buffer sized for the capacity and this
            // launch's layout; the stream drains before any read.
            unsafe { program.launch(&pointers, &(case.scalars)(units, rows), self.stream.raw)? };
            self.stream.drain()?;
            let read = |buffer: CuteafdDeviceBuffer, bytes: usize| -> Result<Vec<u8>> {
                let mut data = vec![0; bytes];
                self.lib.copy_d2h_quiescent(&mut data, CuteafdDeviceBuffer { bytes, ..buffer })?;
                Ok(data)
            };
            let mut per_unit = vec![Vec::new(); units.len()];
            let mut inout = Vec::new();
            for ((operand, buffer), layout) in operands.iter().zip(&buffers).zip(&layouts) {
                let row_bytes = match (operand.role, layout) {
                    (Role::Out, Some(row)) => Some(row * element_bytes(&operand.dtype)?),
                    (Role::Scratch, _) => case.row_scratch,
                    _ => None,
                };
                if let Some(row_bytes) = row_bytes {
                    let data = read(buffer.buffer, rows * row_bytes)?;
                    let mut offset = 0;
                    for (slot, &u) in units.iter().enumerate() {
                        let n = (case.unit_rows)(u) * row_bytes;
                        per_unit[slot].push(data[offset..offset + n].to_vec());
                        offset += n;
                    }
                } else if operand.role == Role::InOut {
                    inout.push(read(buffer.buffer, buffer.buffer.bytes)?);
                } else if operand.role == Role::Out {
                    bail!("{}: output {} {} is not row-shaped", case.op, operand.name, operand.shape);
                }
            }
            Ok(Launched { rows: per_unit, inout })
        };
        let inout_initial: Vec<&Vec<u8>> = operands.iter().zip(&initial)
            .filter(|(o, _)| o.role == Role::InOut).map(|(_, i)| i.as_ref().unwrap()).collect();
        let units_needed = case.widths.iter().copied().max().unwrap_or(0);
        let mut alone_rows = Vec::new();
        let mut alone_writes = Vec::new();
        for u in 0..units_needed {
            let result = launch(&[u])?;
            alone_rows.push(result.rows.into_iter().next().unwrap());
            alone_writes.push(result.inout.iter().zip(&inout_initial).map(|(after, before)| changed_runs(before, after))
                .collect::<Vec<_>>());
        }
        let outputs: Vec<&str> = operands.iter().filter(|o| match o.role {
            Role::Out => true, Role::Scratch => case.row_scratch.is_some(), _ => false,
        }).map(|o| o.name.as_str()).collect();
        let inouts: Vec<&str> = operands.iter().filter(|o| o.role == Role::InOut).map(|o| o.name.as_str()).collect();
        let mut failures = Vec::new();
        for &width in &case.widths {
            let units: Vec<usize> = (0..width).collect();
            let rows: usize = units.iter().map(|&u| (case.unit_rows)(u)).sum();
            let result = launch(&units)?;
            let mut bad = Vec::new();
            for (slot, &u) in units.iter().enumerate() {
                for (k, name) in outputs.iter().enumerate() {
                    if let Some(at) = first_difference(&result.rows[slot][k], &alone_rows[u][k]) {
                        bad.push(format!("unit {u} {name} byte {at}"));
                    }
                }
            }
            for (k, name) in inouts.iter().enumerate() {
                let mut expected = inout_initial[k].clone();
                for &u in &units {
                    for (start, bytes) in &alone_writes[u][k] { expected[*start..*start + bytes.len()].copy_from_slice(bytes); }
                }
                if let Some(at) = first_difference(&result.inout[k], &expected) { bad.push(format!("{name} byte {at}")); }
            }
            let verdict = if bad.is_empty() { "ok".to_string() } else { format!("{} differ, first {}", bad.len(), bad[0]) };
            println!("row sweep {:<34} units {width:>2} rows {rows:>2}: {verdict}", case.op);
            if !bad.is_empty() { failures.push(format!("{} at {rows} rows ({width} units): {}", case.op, bad.join("; "))); }
        }
        Ok(failures)
    }
}

fn cases(manifest: &HashMap<String, Value>, f: &str) -> Result<Vec<Case>> {
    let mut out = Vec::new();
    let positions = |base: i64, step: i64| -> Ints {
        Box::new(move |name, units| match name {
            "positions" => Some(units.iter().map(|&u| base + step * u as i64).collect()),
            "main_slots" => Some(units.iter().map(|&u| u as i64).collect()),
            _ => None,
        })
    };
    for ratio in [4usize, 128] {
        let joint = if ratio == 4 { 2560 } else { 1024 };
        let r = ratio as i64;
        // Row u is sequence u: every other row completes a group into its own slot u.
        out.push(Case {
            op: format!("compressor_decode_c{ratio}"), program: format!("{f}_compressor_decode_c{ratio}"),
            unit_rows: decode_rows, widths: decode_widths(),
            symbols: vec![("P", ROPE_ROWS), ("pages", if ratio == 4 { 2 } else { CAPACITY / 2 + 1 }), ("S", CAPACITY)],
            launch_symbols: no_symbols(),
            ints: Box::new(move |name, units| Some(match name {
                "positions" => units.iter().map(|&u| r * (u as i64 + 1) - 1 - (u as i64 % 2)).collect(),
                "sequence_ids" | "compressed_slots" => units.iter().map(|&u| u as i64).collect(),
                _ => return None,
            })),
            scalars: rows_scalar(), row_scratch: Some(joint * 2),
        });
        // Verify shape: sequence s continues 1..=6 rows from its own position; together
        // 18 sequences hold 63 rows. Groups write slots 2s and 2s + 1.
        let start = move |s: usize| r * (s as i64 + 1) - 1 - (s as i64 % 3);
        out.push(Case {
            op: format!("compressor_continuation_c{ratio}"), program: format!("{f}_compressor_continuation_c{ratio}"),
            unit_rows: verify_rows, widths: (1..=18).collect(),
            symbols: vec![("P", ROPE_ROWS), ("pages", if ratio == 4 { 3 } else { CAPACITY + 1 }), ("S", CAPACITY),
                ("G", CAPACITY), ("C", CAPACITY)],
            launch_symbols: no_symbols(),
            ints: Box::new(move |name, units| {
                let (mut sequence_slots, mut sources, mut slots, mut offsets) = (Vec::new(), Vec::new(), Vec::new(), vec![0i64]);
                for (index, &s) in units.iter().enumerate() {
                    let n = verify_rows(s) as i64;
                    let completed = (start(s)..start(s) + n).filter(|p| p % r == r - 1);
                    for (k, p) in completed.enumerate() {
                        sequence_slots.push(index as i64);
                        sources.push(p + 1 - r);
                        slots.push(2 * s as i64 + k as i64);
                    }
                    offsets.push(offsets.last().unwrap() + n);
                }
                let groups = sources.len() as i64;
                let pad = |mut v: Vec<i64>| { if v.is_empty() { v.push(0); } v };
                Some(match name {
                    "active_groups" => vec![groups],
                    "group_sequence_slots" => pad(sequence_slots),
                    "group_source_positions" | "group_rope_positions" => pad(sources),
                    "compressed_slots" => pad(slots),
                    "active_sequences" => vec![units.len() as i64],
                    "sequence_offsets" => offsets,
                    "sequence_start_positions" => units.iter().map(|&s| start(s)).collect(),
                    "state_sequence_ids" => units.iter().map(|&s| s as i64).collect(),
                    _ => return None,
                })
            }),
            scalars: Box::new(move |units, rows| {
                let groups: usize = units.iter().map(|&s| (start(s)..start(s) + verify_rows(s) as i64)
                    .filter(|p| p % r == r - 1).count()).sum();
                vec![Scalar::I32(rows as i32), Scalar::I32(groups.max(1) as i32), Scalar::I32(units.len() as i32)]
            }),
            row_scratch: Some(joint * 2),
        });
    }
    out.push(Case { op: "router_scores".into(), program: format!("{f}_router_scores"), unit_rows: decode_rows,
        widths: decode_widths(), symbols: Vec::new(), launch_symbols: no_symbols(), ints: no_ints(),
        scalars: rows_scalar(), row_scratch: None });
    for (op, symbols) in [("shared_ffn_m64", vec![]), ("index_producer_m64", vec![("P", 4096)]),
        ("producer_m64", vec![("P", 4096), ("pages", 1)]), ("wo_m64", vec![("P", 4096)]),
        ("mhc_pre", vec![]), ("mhc_post_pre_m64", vec![]), ("mhc_post", vec![]), ("mhc_head", vec![])] {
        out.push(Case { op: op.into(), program: format!("{f}_{op}"), unit_rows: decode_rows, widths: decode_widths(),
            symbols, launch_symbols: no_symbols(), ints: positions(100, 7), scalars: rows_scalar(), row_scratch: None });
    }
    // Sparse MLA: each row its own window and indexed spans over shared read-only caches.
    for kind in ["win", "c4", "c128"] {
        let program = format!("{f}_sparse_mla_decode_{kind}_m64");
        let geometry = &manifest.get(&program).with_context(|| format!("manifest lacks {program}"))?["geometry"];
        let width = geometry["indexed_width"].as_u64().context("indexed_width")? as usize;
        let page_rows = geometry["indexed_page_rows"].as_u64().unwrap_or(0).max(1) as usize;
        let indexed_slots = width.max(1);
        out.push(Case { op: format!("sparse_mla_decode_{kind}"), program, unit_rows: decode_rows,
            widths: decode_widths(),
            symbols: vec![("pages", 1), ("pages_c", indexed_slots.div_ceil(page_rows))],
            launch_symbols: no_symbols(),
            ints: Box::new(move |name, units| Some(match name {
                "swa_lengths" => units.iter().map(|&u| 1 + (u as i64 * 37) % 128).collect(),
                "swa_indices" => units.iter().flat_map(|&u| {
                    let n = 1 + (u * 37) % 128;
                    (0..128).map(move |t| if t < n { ((u * 5 + t) % 256) as i64 } else { -1 })
                }).collect(),
                "indexed_lengths" => units.iter().map(|&u| if width == 0 { 0 } else { 1 + (u as i64 * 97) % width as i64 }).collect(),
                "indexed_indices" => units.iter().flat_map(|&u| {
                    let n = if width == 0 { 0 } else { 1 + (u * 97) % width };
                    (0..width).map(move |t| if t < n { ((u * 3 + t) % indexed_slots) as i64 } else { -1 })
                }).collect(),
                _ => return None,
            })),
            scalars: rows_scalar(), row_scratch: None });
    }
    // C4 index top-k: the page-table width and stride are the step's class, the next power of
    // two of its longest row (`metadata::c4_width_class`), exactly as a decode step pads them.
    let units_pool = 128usize;
    let pages = |u: usize| (200 + 97 * u).div_ceil(64);
    let class = move |units: &[usize]| super::metadata::c4_width_class(
        units.iter().map(|&u| pages(u)).max().unwrap_or(1), units_pool);
    out.push(Case { op: "index_topk_decode".into(), program: format!("{f}_index_topk_decode_m64"),
        unit_rows: decode_rows, widths: decode_widths(),
        symbols: vec![("pool_pages", units_pool), ("table_stride", units_pool)],
        launch_symbols: Box::new(move |units| vec![("table_stride", class(units))]),
        ints: Box::new(move |name, units| Some(match name {
            "cache_lengths" => units.iter().map(|&u| (200 + 97 * u) as i64).collect(),
            "page_table" => {
                let stride = class(units);
                units.iter().flat_map(|&u| {
                    let live: Vec<i64> = (0..pages(u)).map(|t| ((u * 7 + t) % units_pool) as i64).collect();
                    let last = *live.last().unwrap();
                    (0..stride).map(move |t| live.get(t).copied().unwrap_or(last))
                }).collect()
            }
            _ => return None,
        })),
        scalars: Box::new(move |units, rows| {
            let c = class(units) as i32;
            vec![Scalar::I32(rows as i32), Scalar::I32(c), Scalar::I32(c)]
        }),
        row_scratch: None });
    Ok(out)
}

#[test]
#[ignore = "requires a sealed V4 slot's native library and PROGRAMS.json, and one GPU"]
fn v4_decode_and_verify_programs_are_row_invariant() -> Result<()> {
    let family = std::env::var("CUTEAFD_ROW_SWEEP_FAMILY").unwrap_or_else(|_| "dsv4p".into());
    let geometry = match family.as_str() {
        "dsv4p" => cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO,
        "dsv4f" => cuteafd_core::ExpertGeometry::DEEPSEEK_V4_FLASH,
        other => bail!("CUTEAFD_ROW_SWEEP_FAMILY must be dsv4p or dsv4f, not {other}"),
    };
    let native = std::path::PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
    let manifest_path = std::env::var("CUTEAFD_PROGRAM_MANIFEST")
        .unwrap_or_else(|_| "/opt/cuteafd/share/PROGRAMS.json".into());
    // SAFETY: trusted operator-provided library, retained through every owner below.
    let lib = unsafe { NativeLibrary::load_for_experts(&native, geometry)? };
    lib.cuda_set_device(0)?;
    let device = Device { library: &lib, id: 0 };
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let manifest: HashMap<String, Value> = manifest["programs"].as_array().context("manifest programs")?.iter()
        .filter_map(|p| Some((p["name"].as_str()?.to_string(), p.clone()))).collect();
    let sweep = Sweep { lib: &lib, device, stream: Stream::new(device)?,
        programs: lib.programs()?.with_manifest(std::path::Path::new(&manifest_path))?, manifest };
    let only: Option<Vec<String>> = std::env::var("CUTEAFD_ROW_SWEEP_OPS").ok()
        .map(|ops| ops.split(',').map(|op| op.trim().to_string()).filter(|op| !op.is_empty()).collect());
    let mut failures = Vec::new();
    for case in cases(&sweep.manifest, &family)? {
        if only.as_ref().is_some_and(|ops| !ops.contains(&case.op)) { continue; }
        match sweep.run(&case) {
            Ok(found) => failures.extend(found),
            Err(error) => failures.push(format!("{} could not run: {error:#}", case.op)),
        }
    }
    println!("row sweep {family}: {} failing widths", failures.len());
    ensure!(failures.is_empty(), "V4 programs are not row-invariant:\n{}", failures.join("\n"));
    Ok(())
}

#[test]
fn shapes_evaluate_rows_products_and_named_sizes() {
    let symbols: HashMap<&str, usize> = [("rows", 64), ("C", 64), ("pages", 2)].into_iter().collect();
    assert_eq!(eval_shape("[rows,4,7168]", &symbols), Some((64 * 4 * 7168, Some(4 * 7168))));
    assert_eq!(eval_shape("[rows*5120]", &symbols), Some((64 * 5120, Some(5120))));
    assert_eq!(eval_shape("[C+1]", &symbols), Some((65, None)));
    assert_eq!(eval_shape("[pages,37440]", &symbols), Some((2 * 37440, None)));
    assert_eq!(eval_shape("[producer_scratch_bytes]", &symbols), None);
}

#[test]
fn overlay_runs_cover_exactly_the_changed_bytes() {
    let before = [0u8, 1, 2, 3, 4, 5];
    let after = [0u8, 9, 9, 3, 4, 7];
    assert_eq!(changed_runs(&before, &after), vec![(1, vec![9, 9]), (5, vec![7])]);
    assert_eq!(first_difference(&before, &after), Some(1));
    assert_eq!(first_difference(&before, &before), None);
}

#[test]
fn generated_fp8_and_bf16_values_are_finite() {
    let operand = Operand { name: "w".into(), dtype: "float8_e4m3fn".into(), shape: "[4096]".into(), role: Role::In };
    for byte in generic_bytes("op", &operand, false, 4096, 0, 4096).unwrap() {
        assert!(byte & 0x7f != 0x7f, "E4M3 NaN code {byte:#x}");
    }
    let operand = Operand { name: "x".into(), dtype: "bfloat16".into(), shape: "[rows,64]".into(), role: Role::In };
    let bytes = generic_bytes("op", &operand, true, 64, 0, 64).unwrap();
    for pair in bytes.chunks_exact(2) {
        let value = f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16);
        assert!(value.is_finite() && value.abs() <= 1.0);
    }
}
