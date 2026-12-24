//! Thin Hy4-flash binding over `families::hy4_common::native`.
use crate::families::hy4_common::native as shared;
use crate::shared::memory::device::Device;
use crate::shared::memory::weight_arena::DeviceWeightArena;
use anyhow::Result;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_hy4::{families::hy4_flash::weight_layout::fp8_role, families::hy4_flash::weight_layout::CoordinatorWeights};
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::ProjectionScratchLayout};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;

pub use shared::{decode_to_bf16, DecodedOrder, Hy4HeadScratchSpec, Hy4NativeCore, Hy4NativeLinear, Hy4NativeScratch,
    HY4_FLASH_NATIVE_TAGS};
pub(crate) use shared::Int8Decode;

pub fn load_native_core<'a>(
    device: Device<'a>,
    programs: &'a Programs<'a>,
    checkpoint: &Checkpoint,
    layout: &CoordinatorWeights,
    rows: usize,
    decode_rows: usize,
    arena: &DeviceWeightArena<'a>,
) -> Result<Hy4NativeCore<'a>> {
    Hy4NativeCore::load_with(
        device,
        programs,
        checkpoint,
        &layout.core,
        &layout.fp8,
        fp8_role,
        shared::HY4_FLASH_NATIVE_TAGS,
        rows,
        decode_rows,
        arena,
    )
}

pub fn allocate_native_scratch<'a>(
    device: Device<'a>,
    core_layout: Option<&ProjectionScratchLayout>,
    head_spec: Option<&Hy4HeadScratchSpec>,
) -> Result<Hy4NativeScratch<'a>> {
    Hy4NativeScratch::allocate_with(device, shared::HY4_FLASH_NATIVE_TAGS, core_layout, head_spec)
}

#[allow(clippy::too_many_arguments)]
pub fn dequant_kv_b_trellis_absorbed(
    device: Device<'_>,
    programs: &Programs<'_>,
    checkpoint: &Checkpoint,
    proj: &CoreProjection,
    rank: usize,
    gpus: usize,
    local_heads: usize,
    nope: usize,
    v_dim: usize,
    kv_lora: usize,
    destination: Buffer,
) -> Result<()> {
    shared::dequant_kv_b_trellis_absorbed_with(
        device,
        programs,
        checkpoint,
        proj,
        rank,
        gpus,
        local_heads,
        nope,
        v_dim,
        kv_lora,
        shared::HY4_FLASH_NATIVE_TAGS,
        destination,
    )
}
