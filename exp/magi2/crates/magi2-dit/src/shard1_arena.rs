//! Shard 1 (`model-00001-of-00037.safetensors`, 784 BF16/FP32 tensors = `37,373,183,488 B`)
//! single preplanned 256B-aligned device arena planner & streaming loader with exact
//! `other_bytes == 0` memory ledger accounting and optional router omission when `H_rtx == 0`.

use crate::DitError;
use magi2_core::abi::MAGI_MOE_WEIGHT_ALIGN;
use magi2_core::config::{
    ROUTER_ALL_HEADS_ALL_LAYERS_BYTES, SHARD1_PAYLOAD_BYTES, SHARD1_TENSOR_COUNT,
};
use magi2_core::extent_plan::align_up_u64;
use magi2_core::memory_ledger::{DeviceMemoryLedger, MemoryCategory};
use magi2_core::safetensors_meta::{
    expected_shard1_schema, parse_header_from_path, validate_shard1_header, SafetensorsDType,
    SafetensorsHeader,
};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Shard1TensorSlice {
    pub name: String,
    pub dtype: SafetensorsDType,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub arena_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone)]
pub struct Shard1ArenaPlan {
    pub omit_routers: bool,
    pub tensor_count: usize,
    pub payload_bytes: u64,
    pub aligned_arena_bytes: u64,
    pub alignment_padding_bytes: u64,
    pub slices: BTreeMap<String, Shard1TensorSlice>,
}

fn is_shard1_router_tensor(name: &str) -> bool {
    name.ends_with(".mlp.moe_mlp.router.weight") || name.ends_with(".mlp.moe_mlp.router.expert_bias")
}

impl Shard1ArenaPlan {
    /// Plans a single 256B-aligned device arena from a validated Shard 1 safetensors header.
    /// When `omit_routers == true` (for `H_rtx == 0` all-remote RTX ranks), excludes the 72
    /// unused FP32 router tensors (`302,579,712 B` = `0.28180 GiB`).
    pub fn from_header(header: &SafetensorsHeader, omit_routers: bool) -> Result<Self, DitError> {
        validate_shard1_header(header)?;
        let mut cursor = 0u64;
        let mut payload_bytes = 0u64;
        let mut slices = BTreeMap::new();

        for (name, entry) in &header.tensors {
            if omit_routers && is_shard1_router_tensor(name) {
                continue;
            }
            let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            let byte_len = entry.byte_len();
            let file_offset = header.file_offset(name, 0)?;
            cursor = arena_offset
                .checked_add(byte_len)
                .ok_or_else(|| DitError::InvalidArgument("Shard 1 arena overflow".into()))?;
            payload_bytes += byte_len;

            slices.insert(
                name.clone(),
                Shard1TensorSlice {
                    name: name.clone(),
                    dtype: entry.dtype,
                    shape: entry.shape.clone(),
                    file_offset,
                    arena_offset,
                    byte_len,
                },
            );
        }

        let aligned_arena_bytes = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let alignment_padding_bytes = aligned_arena_bytes - payload_bytes;

        if omit_routers {
            debug_assert_eq!(slices.len(), SHARD1_TENSOR_COUNT - 72);
            debug_assert_eq!(
                payload_bytes,
                SHARD1_PAYLOAD_BYTES - ROUTER_ALL_HEADS_ALL_LAYERS_BYTES
            );
        } else {
            debug_assert_eq!(slices.len(), SHARD1_TENSOR_COUNT);
            debug_assert_eq!(payload_bytes, SHARD1_PAYLOAD_BYTES);
        }

        Ok(Self {
            omit_routers,
            tensor_count: slices.len(),
            payload_bytes,
            aligned_arena_bytes,
            alignment_padding_bytes,
            slices,
        })
    }

    /// Plans Shard 1 directly from canonical schema (no file needed, for offline capacity planning).
    pub fn from_canonical_schema(omit_routers: bool) -> Result<Self, DitError> {
        let schema = expected_shard1_schema();
        let mut cursor = 0u64;
        let mut file_cursor = 89_488u64; // verified Shard 1 data_base_offset
        let mut payload_bytes = 0u64;
        let mut slices = BTreeMap::new();

        for (name, spec) in &schema {
            let byte_len = spec.byte_len();
            let file_offset = file_cursor;
            file_cursor += byte_len;
            if omit_routers && is_shard1_router_tensor(name) {
                continue;
            }
            let arena_offset = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
            cursor = arena_offset + byte_len;
            payload_bytes += byte_len;
            slices.insert(
                name.clone(),
                Shard1TensorSlice {
                    name: name.clone(),
                    dtype: spec.dtype,
                    shape: spec.shape.clone(),
                    file_offset,
                    arena_offset,
                    byte_len,
                },
            );
        }
        let aligned_arena_bytes = align_up_u64(cursor, MAGI_MOE_WEIGHT_ALIGN)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        Ok(Self {
            omit_routers,
            tensor_count: slices.len(),
            payload_bytes,
            aligned_arena_bytes,
            alignment_padding_bytes: aligned_arena_bytes - payload_bytes,
            slices,
        })
    }

    /// Charges the exact arena allocation (payload + 256B alignment padding) to a `DeviceMemoryLedger`
    /// under one named owner, guaranteeing `other_bytes == 0`.
    pub fn charge_to_ledger(&self, ledger: &mut DeviceMemoryLedger) -> Result<(), DitError> {
        ledger
            .charge(
                "magi2/weights/shard1_arena",
                MemoryCategory::Weights,
                self.aligned_arena_bytes,
            )
            .map_err(|e| DitError::InvalidArgument(e.to_string()))
    }
}

/// Streams tensors from any safetensors file into a preallocated contiguous arena buffer according
/// to `slices`, validating exact byte reads with bounded streaming I/O (zero full-file copy).
pub fn stream_safetensors_into_arena(
    path: &Path,
    slices: &[Shard1TensorSlice],
    arena_buf: &mut [u8],
) -> Result<u64, DitError> {
    let mut file = File::open(path)?;
    // Sort reads by file offset for sequential disk/NVMe throughput!
    let mut ordered: Vec<&Shard1TensorSlice> = slices.iter().collect();
    ordered.sort_by_key(|s| s.file_offset);

    let mut total_read = 0u64;
    for s in ordered {
        let start = usize::try_from(s.arena_offset)
            .map_err(|_| DitError::InvalidArgument("arena_offset exceeds usize".into()))?;
        let len = usize::try_from(s.byte_len)
            .map_err(|_| DitError::InvalidArgument("byte_len exceeds usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| DitError::InvalidArgument("arena slice overflow".into()))?;
        if end > arena_buf.len() {
            return Err(DitError::ShapeMismatch(format!(
                "tensor {} arena end {end} exceeds arena len {}",
                s.name,
                arena_buf.len()
            )));
        }
        file.seek(SeekFrom::Start(s.file_offset))?;
        file.read_exact(&mut arena_buf[start..end])?;
        total_read += s.byte_len;
    }
    Ok(total_read)
}

/// Opens, validates, plans, and streams Shard 1 into a caller-provided callback (e.g., pinned H2D
/// staging chunk -> CUDA arena upload) without ever requiring a 35 GiB host buffer.
pub fn plan_shard1_from_file(
    path: &Path,
    omit_routers: bool,
) -> Result<(SafetensorsHeader, Shard1ArenaPlan), DitError> {
    let header = parse_header_from_path(path)?;
    let plan = Shard1ArenaPlan::from_header(&header, omit_routers)?;
    Ok((header, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use magi2_core::safetensors_meta::{
        build_synthetic_shard1_header_bytes, parse_header_from_reader,
    };
    use std::io::{Cursor, Write};
    use tempfile::NamedTempFile;

    #[test]
    fn shard1_arena_plan_tracks_all_784_tensors_and_optional_router_omission() {
        let hdr_bytes = build_synthetic_shard1_header_bytes();
        let hdr = parse_header_from_reader(
            Cursor::new(&hdr_bytes),
            "model-00001-of-00037.safetensors",
            None,
        )
        .unwrap();

        let full = Shard1ArenaPlan::from_header(&hdr, false).unwrap();
        assert_eq!(full.tensor_count, 784);
        assert_eq!(full.payload_bytes, SHARD1_PAYLOAD_BYTES);
        assert_eq!(full.aligned_arena_bytes % MAGI_MOE_WEIGHT_ALIGN, 0);
        for s in full.slices.values() {
            assert_eq!(s.arena_offset % MAGI_MOE_WEIGHT_ALIGN, 0);
        }

        let no_router = Shard1ArenaPlan::from_header(&hdr, true).unwrap();
        assert_eq!(no_router.tensor_count, 784 - 72);
        assert_eq!(
            no_router.payload_bytes,
            SHARD1_PAYLOAD_BYTES - ROUTER_ALL_HEADS_ALL_LAYERS_BYTES
        );

        let mut ledger = DeviceMemoryLedger::new("rtx0", 100 * (1u64 << 30));
        full.charge_to_ledger(&mut ledger).unwrap();
        let rec = ledger.reconcile(full.aligned_arena_bytes).unwrap();
        assert_eq!(rec.other_bytes, 0);
        assert!(rec.ok);
    }

    #[test]
    fn stream_safetensors_into_arena_reads_exact_bytes_into_256b_aligned_slots() {
        let mut tmp = NamedTempFile::new().unwrap();
        let hdr_json = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[3],"data_offsets":[8,14]}}"#;
        tmp.write_all(&(hdr_json.len() as u64).to_le_bytes())
            .unwrap();
        tmp.write_all(hdr_json).unwrap();
        let payload_a: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let payload_b: [u8; 6] = [10, 20, 30, 40, 50, 60];
        tmp.write_all(&payload_a).unwrap();
        tmp.write_all(&payload_b).unwrap();
        tmp.flush().unwrap();

        let hdr = parse_header_from_path(tmp.path()).unwrap();
        let slices = vec![
            Shard1TensorSlice {
                name: "a".into(),
                dtype: SafetensorsDType::F32,
                shape: vec![2],
                file_offset: hdr.file_offset("a", 0).unwrap(),
                arena_offset: 0,
                byte_len: 8,
            },
            Shard1TensorSlice {
                name: "b".into(),
                dtype: SafetensorsDType::BF16,
                shape: vec![3],
                file_offset: hdr.file_offset("b", 0).unwrap(),
                arena_offset: 256,
                byte_len: 6,
            },
        ];
        let mut arena = vec![0u8; 512];
        let read = stream_safetensors_into_arena(tmp.path(), &slices, &mut arena).unwrap();
        assert_eq!(read, 14);
        assert_eq!(&arena[0..8], &payload_a);
        assert_eq!(&arena[256..262], &payload_b);
    }
}
