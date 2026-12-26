//! Safe Rust FFI bindings for the native in-process Qwen3-TTS-12Hz-0.6B CUDA runtime
//! (`native/shared/include/cuteafd_tts.h`, `native/shared/cuda/tts_qwen3.cu`).

use libloading::Library;
use std::{ffi::c_void, fmt, marker::PhantomData, path::Path, rc::Rc, sync::Arc};

pub const TTS_ABI: u32 = 1;
pub const TTS_TALKER_LAYERS: usize = 28;
pub const TTS_CP_LAYERS: usize = 5;
pub const TTS_NUM_CODE_GROUPS: usize = 16;
pub const TTS_PRE_LAYERS: usize = 8;
pub const TTS_UPSAMPLE_BLOCKS: usize = 2;
pub const TTS_DECODER_BLOCKS: usize = 4;
pub const TTS_RESUNITS_PER_BLOCK: usize = 3;
pub const TTS_SAMPLES_PER_FRAME: usize = 1920;
pub const TTS_SAMPLE_RATE: u32 = 24_000;

pub const DEFAULT_MAX_TALKER_POSITIONS: u32 = 4096;
pub const DEFAULT_MAX_PREFILL_TOKENS: u32 = 512;
pub const DEFAULT_MAX_DECODE_FRAMES: u32 = 512;
/// Exact 256 B-aligned static weight arena bytes for official
/// `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (673 BF16/F32 tensors; unused speech encoder omitted).
pub const QWEN3_TTS_WEIGHT_BYTES: u64 = 2_268_872_960;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsTalkerLayerOffsets {
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_proj: u64,
    pub k_proj: u64,
    pub v_proj: u64,
    pub o_proj: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub gate_proj: u64,
    pub up_proj: u64,
    pub down_proj: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsPreLayerOffsets {
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_proj: u64,
    pub k_proj: u64,
    pub v_proj: u64,
    pub o_proj: u64,
    pub self_attn_layer_scale: u64,
    pub mlp_layer_scale: u64,
    pub gate_proj: u64,
    pub up_proj: u64,
    pub down_proj: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsUpsampleBlockOffsets {
    pub transconv_w: u64,
    pub transconv_b: u64,
    pub dwconv_w: u64,
    pub dwconv_b: u64,
    pub norm_w: u64,
    pub norm_b: u64,
    pub pwconv1_w: u64,
    pub pwconv1_b: u64,
    pub pwconv2_w: u64,
    pub pwconv2_b: u64,
    pub gamma: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsResUnitOffsets {
    pub act1_alpha: u64,
    pub act1_beta: u64,
    pub conv1_w: u64,
    pub conv1_b: u64,
    pub act2_alpha: u64,
    pub act2_beta: u64,
    pub conv2_w: u64,
    pub conv2_b: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsDecoderBlockOffsets {
    pub snake_alpha: u64,
    pub snake_beta: u64,
    pub transconv_w: u64,
    pub transconv_b: u64,
    pub res_units: [TtsResUnitOffsets; TTS_RESUNITS_PER_BLOCK],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtsSpec {
    pub abi_version: u32,
    pub max_talker_positions: u32,
    pub max_prefill_tokens: u32,
    pub max_decode_frames: u32,
    pub weight_bytes: u64,

    pub talker_text_embedding: u64,
    pub talker_text_proj_fc1_w: u64,
    pub talker_text_proj_fc1_b: u64,
    pub talker_text_proj_fc2_w: u64,
    pub talker_text_proj_fc2_b: u64,
    pub talker_codec_embedding: u64,
    pub talker_codec_head: u64,
    pub talker_norm: u64,
    pub talker_layers: [TtsTalkerLayerOffsets; TTS_TALKER_LAYERS],

    pub cp_layers: [TtsTalkerLayerOffsets; TTS_CP_LAYERS],
    pub cp_norm: u64,
    pub cp_codec_embedding: [u64; TTS_NUM_CODE_GROUPS - 1],
    pub cp_lm_head: [u64; TTS_NUM_CODE_GROUPS - 1],

    pub rvq_first_input_proj: u64,
    pub rvq_first_output_proj: u64,
    pub rvq_first_cluster_usage: u64,
    pub rvq_first_embedding_sum: u64,
    pub rvq_rest_input_proj: u64,
    pub rvq_rest_output_proj: u64,
    pub rvq_rest_cluster_usage: [u64; TTS_NUM_CODE_GROUPS - 1],
    pub rvq_rest_embedding_sum: [u64; TTS_NUM_CODE_GROUPS - 1],

    pub pre_conv_w: u64,
    pub pre_conv_b: u64,

    pub pre_input_proj_w: u64,
    pub pre_input_proj_b: u64,
    pub pre_layers: [TtsPreLayerOffsets; TTS_PRE_LAYERS],
    pub pre_norm: u64,
    pub pre_output_proj_w: u64,
    pub pre_output_proj_b: u64,

    pub upsample: [TtsUpsampleBlockOffsets; TTS_UPSAMPLE_BLOCKS],

    pub dec_in_conv_w: u64,
    pub dec_in_conv_b: u64,
    pub dec_blocks: [TtsDecoderBlockOffsets; TTS_DECODER_BLOCKS],
    pub dec_out_snake_alpha: u64,
    pub dec_out_snake_beta: u64,
    pub dec_out_conv_w: u64,
    pub dec_out_conv_b: u64,
}

impl Default for TtsSpec {
    fn default() -> Self {
        Self {
            abi_version: TTS_ABI,
            max_talker_positions: DEFAULT_MAX_TALKER_POSITIONS,
            max_prefill_tokens: DEFAULT_MAX_PREFILL_TOKENS,
            max_decode_frames: DEFAULT_MAX_DECODE_FRAMES,
            weight_bytes: 0,
            talker_text_embedding: 0,
            talker_text_proj_fc1_w: 0,
            talker_text_proj_fc1_b: 0,
            talker_text_proj_fc2_w: 0,
            talker_text_proj_fc2_b: 0,
            talker_codec_embedding: 0,
            talker_codec_head: 0,
            talker_norm: 0,
            talker_layers: [TtsTalkerLayerOffsets::default(); TTS_TALKER_LAYERS],
            cp_layers: [TtsTalkerLayerOffsets::default(); TTS_CP_LAYERS],
            cp_norm: 0,
            cp_codec_embedding: [0; TTS_NUM_CODE_GROUPS - 1],
            cp_lm_head: [0; TTS_NUM_CODE_GROUPS - 1],
            rvq_first_input_proj: 0,
            rvq_first_output_proj: 0,
            rvq_first_cluster_usage: 0,
            rvq_first_embedding_sum: 0,
            rvq_rest_input_proj: 0,
            rvq_rest_output_proj: 0,
            rvq_rest_cluster_usage: [0; TTS_NUM_CODE_GROUPS - 1],
            rvq_rest_embedding_sum: [0; TTS_NUM_CODE_GROUPS - 1],
            pre_conv_w: 0,
            pre_conv_b: 0,
            pre_input_proj_w: 0,
            pre_input_proj_b: 0,
            pre_layers: [TtsPreLayerOffsets::default(); TTS_PRE_LAYERS],
            pre_norm: 0,
            pre_output_proj_w: 0,
            pre_output_proj_b: 0,
            upsample: [TtsUpsampleBlockOffsets::default(); TTS_UPSAMPLE_BLOCKS],
            dec_in_conv_w: 0,
            dec_in_conv_b: 0,
            dec_blocks: [TtsDecoderBlockOffsets::default(); TTS_DECODER_BLOCKS],
            dec_out_snake_alpha: 0,
            dec_out_snake_beta: 0,
            dec_out_conv_w: 0,
            dec_out_conv_b: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtsLedger {
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub workspace_bytes: u64,
    pub blas_workspace_bytes: u64,
    pub graphs_bytes: u64,
    pub other_bytes: u64,
    pub device_allocations: u64,
    pub utterances: u64,
    pub frames_generated: u64,
}

impl TtsLedger {
    pub fn total_bytes(&self) -> Result<u64, TtsError> {
        [
            self.weights_bytes,
            self.kv_bytes,
            self.workspace_bytes,
            self.graphs_bytes,
            self.other_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |sum, bytes| sum.checked_add(bytes))
        .ok_or(TtsError::InvalidInput("tts ledger overflow"))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TtsSamplingParams {
    pub do_sample: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub subtalker_do_sample: u32,
    pub subtalker_temperature: f32,
    pub subtalker_top_k: u32,
    pub subtalker_top_p: f32,
    pub min_new_tokens: u32,
    pub max_frames: u32,
    pub utterance_seed: u64,
}

impl Default for TtsSamplingParams {
    fn default() -> Self {
        Self {
            do_sample: 1,
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            subtalker_do_sample: 1,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
            min_new_tokens: 2,
            max_frames: 250,
            utterance_seed: 1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TtsPieceInputRaw {
    pub role_ids: [i32; 3],
    pub meta_codec_ids: [i32; 8],
    pub meta_codec_len: u32,
    pub text_ids: *const i32,
    pub text_len: u32,
    pub tts_bos_id: i32,
    pub tts_eos_id: i32,
    pub tts_pad_id: i32,
    pub codec_pad_id: i32,
    pub codec_bos_id: i32,
    pub codec_eos_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TtsPieceOutputRaw {
    pub out_pcm_i16: *mut i16,
    pub out_pcm_f32: *mut f32,
    pub max_samples: u64,
    pub out_codes: *mut i32,
    pub out_num_frames: u32,
    pub out_hit_max_frames: u32,
}

#[derive(Debug)]
pub enum TtsError {
    Native(i32),
    Failure(anyhow::Error),
    InvalidInput(&'static str),
    Library(libloading::Error),
    /// Elastic VMM slot was evicted under urgent primary KV pressure (cleanly retryable, not a CUDA fault).
    Evicted(String),
}

impl TtsError {
    /// Extract the underlying native CUDA/runtime status code if present.
    pub fn native_status_code(&self) -> Option<i32> {
        match self {
            Self::Native(code) => Some(*code),
            Self::Failure(error) => error
                .chain()
                .find_map(|cause| cause.downcast_ref::<Self>().and_then(Self::native_status_code)),
            Self::InvalidInput(_) | Self::Library(_) | Self::Evicted(_) => None,
        }
    }

    /// True if this error carries a sticky CUDA context fault (`700, 709, 710, 714-719`)
    /// that poisons the owning CUDA context (requiring worker exit on Spark or quarantine on RTX).
    pub fn is_sticky_cuda_fault(&self) -> bool {
        self.native_status_code()
            .is_some_and(crate::memory_ledger::fault::is_sticky_cuda_code)
    }
}

impl fmt::Display for TtsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(code) => write!(f, "qwen3-tts native CUDA status {code}"),
            Self::Failure(error) => fmt::Display::fmt(error, f),
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::Library(err) => write!(f, "qwen3-tts native library: {err}"),
            Self::Evicted(msg) => write!(f, "qwen3-tts evicted for primary KV: {msg}"),
        }
    }
}

impl std::error::Error for TtsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Failure(err) => Some(err.as_ref()),
            _ => None,
        }
    }
}

impl From<libloading::Error> for TtsError {
    fn from(err: libloading::Error) -> Self {
        Self::Library(err)
    }
}

fn check(code: i32) -> Result<(), TtsError> {
    if code == 0 {
        crate::memory_ledger::fault::clear_failure();
        Ok(())
    } else {
        Err(TtsError::Failure(crate::memory_ledger::capture_failure(
            anyhow::Error::new(TtsError::Native(code)),
        )))
    }
}

type RequiredFn = unsafe extern "C" fn(*const TtsSpec, *mut TtsLedger) -> i32;
type CreateFn = unsafe extern "C" fn(*const TtsSpec, i32, u64, *mut *mut c_void) -> i32;
type CreateExternalColdFn = unsafe extern "C" fn(*const TtsSpec, i32, *mut *mut c_void) -> i32;
type BindExternalVaFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
) -> i32;
type CreateExternalFn = unsafe extern "C" fn(
    *const TtsSpec,
    i32,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut *mut c_void,
) -> i32;
type StreamFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type ExternalOpFn = unsafe extern "C" fn(*mut c_void) -> i32;
type UploadFn = unsafe extern "C" fn(*mut c_void, u64, *const u8, u64) -> i32;
type CommitFn = unsafe extern "C" fn(*mut c_void) -> i32;
type LedgerFn = unsafe extern "C" fn(*mut c_void, *mut TtsLedger) -> i32;
type DestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
struct Checkpoint<'a> {
    emit: &'a mut dyn FnMut(&[i16]) -> bool,
    sent: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

struct CheckpointWithGate<'a, G> {
    emit: &'a mut dyn FnMut(&[i16]) -> bool,
    acquire_gate: &'a mut dyn FnMut() -> std::result::Result<G, String>,
    guard: Option<G>,
    evicted: Option<String>,
    sent: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

unsafe extern "C" fn checkpoint_with_gate<G>(
    ctx: *mut c_void,
    pcm: *const i16,
    frames: u32,
) -> i32 {
    // SAFETY: native invokes this synchronously on the calling thread after draining `o->stream`.
    let state = unsafe { &mut *ctx.cast::<CheckpointWithGate<'_, G>>() };
    // Release the LaunchGate guard BEFORE invoking `emit` or re-acquiring so any waiting
    // coordinator `LaunchGate::close_and_drain(15 ms)` observes `active == 0` immediately.
    state.guard = None;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let samples = frames as usize * TTS_SAMPLES_PER_FRAME;
        let tile = if samples == 0 {
            &[][..]
        } else {
            // SAFETY: tile drained before callback and lives in caller's output Vec.
            unsafe { std::slice::from_raw_parts(pcm, samples) }
        };
        state.sent += samples;
        if !(state.emit)(tile) {
            return false;
        }
        match (state.acquire_gate)() {
            Ok(guard) => {
                state.guard = Some(guard);
                true
            }
            Err(reason) => {
                state.evicted = Some(reason);
                false
            }
        }
    }));
    match result {
        Ok(resume) => i32::from(resume),
        Err(payload) => {
            state.guard = None;
            state.panic = Some(payload);
            0
        }
    }
}

unsafe extern "C" fn checkpoint(ctx: *mut c_void, pcm: *const i16, frames: u32) -> i32 {
    // SAFETY: native calls serially on the invoking thread during synthesis only.
    let state = unsafe { &mut *ctx.cast::<Checkpoint<'_>>() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let samples = frames as usize * TTS_SAMPLES_PER_FRAME;
        let tile = if samples == 0 {
            &[][..]
        } else {
            // SAFETY: the complete tile was drained before this callback and remains
            // in the caller's output allocation until the synchronous call returns.
            unsafe { std::slice::from_raw_parts(pcm, samples) }
        };
        state.sent += samples;
        (state.emit)(tile)
    }));
    match result {
        Ok(resume) => i32::from(resume),
        Err(payload) => {
            state.panic = Some(payload);
            0
        }
    }
}

type SynthPieceFn = unsafe extern "C" fn(
    *mut c_void,
    *const TtsPieceInputRaw,
    *const TtsSamplingParams,
    *mut TtsPieceOutputRaw,
    unsafe extern "C" fn(*mut c_void, *const i16, u32) -> i32,
    *mut c_void,
) -> i32;
type DecodeCodesFn =
    unsafe extern "C" fn(*mut c_void, *const i32, u32, *mut f32, *mut i16, u64) -> i32;

/// Pure-CPU deterministic calculation mirroring `cuteafd_tts_required` so tests
/// and admission can compute exact 256B-aligned owner sizes without CUDA.
pub fn required_cpu(spec: &TtsSpec) -> Result<TtsLedger, TtsError> {
    const ALIGN: u64 = 256;
    const BLAS_BYTES: u64 = 4 << 20;
    const TILE_FRAMES: u64 = 16;
    const MAX_TILE_SAMPLES: u64 = TILE_FRAMES * TTS_SAMPLES_PER_FRAME as u64;
    const GEMM_SCRATCH_FLOATS: u64 = 6_291_456;

    let align256 = |n: u64| (n + (ALIGN - 1)) & !(ALIGN - 1);

    if spec.abi_version != TTS_ABI
        || !(64..=8192).contains(&spec.max_talker_positions)
        || !(32..=spec.max_talker_positions).contains(&spec.max_prefill_tokens)
        || !(64..=1024).contains(&spec.max_decode_frames)
        || spec.weight_bytes == 0
        || spec.weight_bytes % ALIGN != 0
        || spec.weight_bytes > (4u64 << 30)
    {
        return Err(TtsError::InvalidInput("invalid TtsSpec geometry"));
    }

    let mp = spec.max_prefill_tokens as u64;
    let md = spec.max_decode_frames as u64;

    let talker_kv_bytes = (TTS_TALKER_LAYERS as u64) * (spec.max_talker_positions as u64) * 8 * 128 * 2;
    let cp_kv_bytes = (TTS_CP_LAYERS as u64) * 16 * 8 * 128 * 2;
    let pre_kv_bytes = md * 16 * 64 * 4;
    let kv_bytes = 2 * align256(talker_kv_bytes) + 2 * align256(cp_kv_bytes) + 2 * align256(pre_kv_bytes);

    let mut work = 0u64;
    for bytes in [
        mp * 1024 * 2,
        mp * 1024 * 2,
        mp * 2048 * 2,
        mp * 1024 * 2,
        mp * 1024 * 2,
        mp * 2048 * 2,
        mp * 1024 * 2,
        mp * 3072 * 2,
        mp * 3072 * 2,
        (mp + 6) * 2048 * 2,
        (mp + 6) * 2048 * 2,
        (mp + 6) * 1024 * 2,
        1024 * 2,
        1024 * 2,
        3072 * 4,
        3072,
        (mp + 6) * 4,
        8 * 4,
        (TTS_NUM_CODE_GROUPS as u64) * 4,
        md * (TTS_NUM_CODE_GROUPS as u64) * 4,
        // Decoder Stage A
        md * 256 * 4,
        md * 512 * 4,
        md * 1024 * 4,
        md * 512 * 4,
        md * 512 * 4,
        md * 1024 * 4,
        md * 1024 * 4,
        md * 512 * 4,
        md * 1024 * 4,
        md * 1024 * 4,
        // Decoder Stage B
        MAX_TILE_SAMPLES * 96 * 4,
        MAX_TILE_SAMPLES * 96 * 4,
        MAX_TILE_SAMPLES * 96 * 4,
        GEMM_SCRATCH_FLOATS * 4,
        TILE_FRAMES * 4 * 4096 * 4,
        MAX_TILE_SAMPLES * 4,
        MAX_TILE_SAMPLES * 2,
        // History rings
        6 * 1024 * 4,
        6 * 1024 * 4,
        6 * 1024 * 4,
        // Decoder blocks: 4 transconv histories + 12 resunit histories
        1536 * 4,
        6 * 768 * 4,
        18 * 768 * 4,
        54 * 768 * 4,
        768 * 4,
        6 * 384 * 4,
        18 * 384 * 4,
        54 * 384 * 4,
        384 * 4,
        6 * 192 * 4,
        18 * 192 * 4,
        54 * 192 * 4,
        192 * 4,
        6 * 96 * 4,
        18 * 96 * 4,
        54 * 96 * 4,
        6 * 96 * 4,
        BLAS_BYTES,
    ] {
        work += align256(bytes);
    }

    let ledger = TtsLedger {
        weights_bytes: spec.weight_bytes,
        kv_bytes,
        workspace_bytes: work,
        blas_workspace_bytes: BLAS_BYTES,
        graphs_bytes: 0,
        other_bytes: 0,
        device_allocations: 0,
        utterances: 0,
        frames_generated: 0,
    };
    ledger.total_bytes()?;
    Ok(ledger)
}

/// Resident in-process Qwen3-TTS CUDA owner (pinned to its creating worker thread).
pub struct NativeTts {
    library: Arc<Library>,
    owner: *mut c_void,
    max_decode_frames: u32,
    max_prefill_tokens: u32,
    max_talker_positions: u32,
    external_backing: bool,
    va_bound: bool,
    upload: UploadFn,
    commit: CommitFn,
    ledger_fn: LedgerFn,
    destroy: DestroyFn,
    synth_piece: SynthPieceFn,
    decode_codes: DecodeCodesFn,
    _thread: PhantomData<Rc<()>>,
}

/// Fail-closed guard rejecting static `upload`/`commit_weights` on external-backed
/// (cold or bound) elastic VMM owners before any native pointer arithmetic runs.
fn validate_static_weight_op(external_backing: bool, va_bound: bool) -> Result<(), TtsError> {
    if external_backing {
        return Err(TtsError::InvalidInput(
            "static weight upload/commit is rejected on external-backed elastic TTS owners",
        ));
    }
    if !va_bound {
        return Err(TtsError::InvalidInput("TTS weight arena is not bound"));
    }
    Ok(())
}

/// Fail-closed guard for [`NativeTts::bind_external_va`].
fn validate_external_bind_op(external_backing: bool, va_bound: bool) -> Result<(), TtsError> {
    if !external_backing {
        return Err(TtsError::InvalidInput(
            "bind_external_va is only valid on external-backed elastic TTS owners",
        ));
    }
    if va_bound {
        return Err(TtsError::InvalidInput(
            "bind_external_va cannot rebind an already-bound elastic TTS owner",
        ));
    }
    Ok(())
}

/// Fail-closed guard for [`NativeTts::reinit_external`].
fn validate_external_reinit_op(external_backing: bool, va_bound: bool) -> Result<(), TtsError> {
    if !external_backing {
        return Err(TtsError::InvalidInput(
            "reinit_external is only valid on external-backed elastic TTS owners",
        ));
    }
    if !va_bound {
        return Err(TtsError::InvalidInput(
            "reinit_external requires bind_external_va before wake staging",
        ));
    }
    Ok(())
}

/// Fail-closed guard for [`NativeTts::invalidate_external`].
fn validate_external_invalidate_op(external_backing: bool) -> Result<(), TtsError> {
    if !external_backing {
        return Err(TtsError::InvalidInput(
            "invalidate_external is only valid on external-backed elastic TTS owners",
        ));
    }
    Ok(())
}

/// Pure-CPU pre-allocation validation for [`NativeTts::synthesize_piece`].
fn validate_synthesize_piece_limits(
    max_decode_frames: u32,
    max_prefill_tokens: u32,
    max_talker_positions: u32,
    meta_codec_len: usize,
    text_len: usize,
    max_frames: u32,
) -> Result<usize, TtsError> {
    if meta_codec_len == 0 || meta_codec_len > 8 {
        return Err(TtsError::InvalidInput("meta_codec_ids length must be 1..=8"));
    }
    if max_frames == 0 || max_frames > max_decode_frames {
        return Err(TtsError::InvalidInput(
            "sampling.max_frames must be in 1..=max_decode_frames",
        ));
    }
    let prefill_len = 6usize
        .checked_add(meta_codec_len)
        .and_then(|v| v.checked_add(text_len))
        .ok_or(TtsError::InvalidInput("prefill token length overflow"))?;
    if prefill_len > max_prefill_tokens as usize {
        return Err(TtsError::InvalidInput(
            "prefill token length exceeds max_prefill_tokens",
        ));
    }
    let total_positions = prefill_len
        .checked_add(max_frames as usize)
        .ok_or(TtsError::InvalidInput("talker position count overflow"))?;
    if total_positions > max_talker_positions as usize {
        return Err(TtsError::InvalidInput(
            "prefill_len + max_frames exceeds max_talker_positions",
        ));
    }
    u32::try_from(text_len).map_err(|_| TtsError::InvalidInput("text_len exceeds u32"))?;
    (max_frames as usize)
        .checked_mul(TTS_SAMPLES_PER_FRAME)
        .ok_or(TtsError::InvalidInput("max_samples overflow"))
}

/// Pure-CPU pre-allocation validation for [`NativeTts::decode_codes_f32`].
/// Checks the slice-derived frame count against `max_decode_frames` BEFORE
/// narrowing `usize -> u32` or allocating host buffers.
fn validate_decode_frames(
    codes_len: usize,
    max_decode_frames: u32,
) -> Result<(u32, usize), TtsError> {
    if codes_len == 0 || codes_len % TTS_NUM_CODE_GROUPS != 0 {
        return Err(TtsError::InvalidInput(
            "codes length must be a positive multiple of 16",
        ));
    }
    let num_frames_usize = codes_len / TTS_NUM_CODE_GROUPS;
    if num_frames_usize > max_decode_frames as usize {
        return Err(TtsError::InvalidInput(
            "decode frame count exceeds owner max_decode_frames",
        ));
    }
    let num_frames = u32::try_from(num_frames_usize)
        .map_err(|_| TtsError::InvalidInput("decode frame count exceeds u32"))?;
    let samples = num_frames_usize
        .checked_mul(TTS_SAMPLES_PER_FRAME)
        .ok_or(TtsError::InvalidInput("decode output sample count overflow"))?;
    Ok((num_frames, samples))
}

impl NativeTts {
    pub fn max_decode_frames(&self) -> u32 {
        self.max_decode_frames
    }

    pub fn max_prefill_tokens(&self) -> u32 {
        self.max_prefill_tokens
    }

    pub fn max_talker_positions(&self) -> u32 {
        self.max_talker_positions
    }
    /// Query exact 256B-aligned runtime memory requirements via `cuteafd_tts_required`.
    pub fn required(path: &Path, spec: &TtsSpec) -> Result<TtsLedger, TtsError> {
        // SAFETY: versioned C ABI (`CUTEAFD_TTS_ABI == 1`), CPU-only, no CUDA context.
        unsafe {
            let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
            crate::memory_ledger::fault::install(&library);
            let func = library.get::<RequiredFn>(b"cuteafd_tts_required")?;
            let mut ledger = TtsLedger::default();
            check(func(spec, &mut ledger))?;
            ledger.total_bytes()?;
            Ok(ledger)
        }
    }

    /// Create resident static weights/KV/workspace arenas on `device`.
    pub fn create(
        path: &Path,
        spec: &TtsSpec,
        device: i32,
        admitted_bytes: u64,
    ) -> Result<Self, TtsError> {
        // SAFETY: versioned C ABI (`CUTEAFD_TTS_ABI == 1`); owner lives only on this thread.
        unsafe {
            let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
            crate::memory_ledger::fault::install(&library);
            let create = *library.get::<CreateFn>(b"cuteafd_tts_create")?;
            let upload = *library.get::<UploadFn>(b"cuteafd_tts_upload")?;
            let commit = *library.get::<CommitFn>(b"cuteafd_tts_commit_weights")?;
            let ledger_fn = *library.get::<LedgerFn>(b"cuteafd_tts_get_ledger")?;
            let destroy = *library.get::<DestroyFn>(b"cuteafd_tts_destroy")?;
            let synth_piece = *library.get::<SynthPieceFn>(b"cuteafd_tts_synthesize_grouped")?;
            let decode_codes = *library.get::<DecodeCodesFn>(b"cuteafd_tts_decode_codes")?;

            let mut owner: *mut c_void = std::ptr::null_mut();
            check(create(spec, device, admitted_bytes, &mut owner))?;
            if owner.is_null() {
                return Err(TtsError::InvalidInput("cuteafd_tts_create returned null owner"));
            }
            Ok(Self {
                library,
                owner,
                max_decode_frames: spec.max_decode_frames,
                max_prefill_tokens: spec.max_prefill_tokens,
                max_talker_positions: spec.max_talker_positions,
                external_backing: false,
                va_bound: true,
                upload,
                commit,
                ledger_fn,
                destroy,
                synth_piece,
                decode_codes,
                _thread: PhantomData,
            })
        }
    }

    /// Track 5 Elastic VMM Phase 1: create a cold external owner that initializes the
    /// worker thread's stream and thread-local cuBLAS handle BEFORE primary baseline sampling
    /// (allocating ZERO sidecar weights/KV/workspace arenas). Call [`bind_external_va`] once
    /// `sidecar_va` is reserved.
    ///
    /// # Safety
    /// Must be called on the dedicated TTS worker OS thread that will later invoke
    /// `bind_external_va`, `reinit_external`, and synthesis.
    pub unsafe fn create_external_cold(
        path: &Path,
        spec: &TtsSpec,
        device: i32,
    ) -> Result<Self, TtsError> {
        let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
        crate::memory_ledger::fault::install(&library);
        let create_cold =
            *library.get::<CreateExternalColdFn>(b"cuteafd_tts_create_external_cold")?;
        let upload = *library.get::<UploadFn>(b"cuteafd_tts_upload")?;
        let commit = *library.get::<CommitFn>(b"cuteafd_tts_commit_weights")?;
        let ledger_fn = *library.get::<LedgerFn>(b"cuteafd_tts_get_ledger")?;
        let destroy = *library.get::<DestroyFn>(b"cuteafd_tts_destroy")?;
        let synth_piece = *library.get::<SynthPieceFn>(b"cuteafd_tts_synthesize_grouped")?;
        let decode_codes = *library.get::<DecodeCodesFn>(b"cuteafd_tts_decode_codes")?;

        let mut owner: *mut c_void = std::ptr::null_mut();
        check(create_cold(spec, device, &mut owner))?;
        if owner.is_null() {
            return Err(TtsError::InvalidInput(
                "cuteafd_tts_create_external_cold returned null owner",
            ));
        }
        Ok(Self {
            library,
            owner,
            max_decode_frames: spec.max_decode_frames,
            max_prefill_tokens: spec.max_prefill_tokens,
            max_talker_positions: spec.max_talker_positions,
            external_backing: true,
            va_bound: false,
            upload,
            commit,
            ledger_fn,
            destroy,
            synth_piece,
            decode_codes,
            _thread: PhantomData,
        })
    }

    /// Track 5 Elastic VMM Phase 2: bind invariant external VA arena slices onto an
    /// already-prewarmed cold owner (`0 B` GPU allocations, zero GPU dereferences while Cold).
    ///
    /// # Safety
    /// All three VAs must remain valid, 256-byte aligned CUDA virtual addresses on this owner's
    /// device for the lifetime of this owner. Before calling [`reinit_external`] or any
    /// inference method, the caller must physically back the VMM slabs behind these VAs, keep
    /// them mapped through the bounded stream fence (and all subsequent kernel launches), and
    /// guard launches and unmaps via the slot's `LaunchGate`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_external_va(
        &mut self,
        weights_va: *mut c_void,
        weights_bytes: u64,
        kv_va: *mut c_void,
        kv_bytes: u64,
        workspace_va: *mut c_void,
        workspace_bytes: u64,
    ) -> Result<(), TtsError> {
        validate_external_bind_op(self.external_backing, self.va_bound)?;
        let bind_fn = *self
            .library
            .get::<BindExternalVaFn>(b"cuteafd_tts_bind_external_va")?;
        check(bind_fn(
            self.owner,
            weights_va,
            weights_bytes,
            kv_va,
            kv_bytes,
            workspace_va,
            workspace_bytes,
        ))?;
        self.va_bound = true;
        Ok(())
    }

    /// Track 5 Elastic VMM: bind Qwen3-TTS onto pre-reserved invariant external VAs
    /// (`weights_va`, `kv_va`, `workspace_va` inside `sidecar_va`) with ZERO GPU
    /// allocations and ZERO GPU dereferences while `Cold`.
    ///
    /// # Safety
    /// All three VAs must remain valid, 256-byte aligned CUDA virtual addresses on `device`
    /// for the lifetime of this owner. Before calling [`reinit_external`], the caller must
    /// physically back the VMM slabs behind these VAs and keep them mapped through the bounded
    /// stream fence (and through every synthesis/decode launch, guarded by the slot's
    /// `LaunchGate` with weights uploaded and `reinit_external()` completed).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_external(
        path: &Path,
        spec: &TtsSpec,
        device: i32,
        weights_va: *mut c_void,
        weights_bytes: u64,
        kv_va: *mut c_void,
        kv_bytes: u64,
        workspace_va: *mut c_void,
        workspace_bytes: u64,
    ) -> Result<Self, TtsError> {
        let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
        crate::memory_ledger::fault::install(&library);
        let create_ext = *library.get::<CreateExternalFn>(b"cuteafd_tts_create_external")?;
        let upload = *library.get::<UploadFn>(b"cuteafd_tts_upload")?;
        let commit = *library.get::<CommitFn>(b"cuteafd_tts_commit_weights")?;
        let ledger_fn = *library.get::<LedgerFn>(b"cuteafd_tts_get_ledger")?;
        let destroy = *library.get::<DestroyFn>(b"cuteafd_tts_destroy")?;
        let synth_piece = *library.get::<SynthPieceFn>(b"cuteafd_tts_synthesize_grouped")?;
        let decode_codes = *library.get::<DecodeCodesFn>(b"cuteafd_tts_decode_codes")?;

        let mut owner: *mut c_void = std::ptr::null_mut();
        check(create_ext(
            spec,
            device,
            weights_va,
            weights_bytes,
            kv_va,
            kv_bytes,
            workspace_va,
            workspace_bytes,
            &mut owner,
        ))?;
        if owner.is_null() {
            return Err(TtsError::InvalidInput(
                "cuteafd_tts_create_external returned null owner",
            ));
        }
        Ok(Self {
            library,
            owner,
            max_decode_frames: spec.max_decode_frames,
            max_prefill_tokens: spec.max_prefill_tokens,
            max_talker_positions: spec.max_talker_positions,
            external_backing: true,
            va_bound: true,
            upload,
            commit,
            ledger_fn,
            destroy,
            synth_piece,
            decode_codes,
            _thread: PhantomData,
        })
    }

    pub fn stream(&self) -> Result<*mut c_void, TtsError> {
        // SAFETY: live thread-confined owner.
        unsafe {
            let f = *self.library.get::<StreamFn>(b"cuteafd_tts_stream")?;
            let mut stream = std::ptr::null_mut();
            check(f(self.owner, &mut stream))?;
            Ok(stream)
        }
    }

    pub fn invalidate_external(&mut self) -> Result<(), TtsError> {
        validate_external_invalidate_op(self.external_backing)?;
        // SAFETY: live external-backed owner.
        unsafe {
            let f = *self
                .library
                .get::<ExternalOpFn>(b"cuteafd_tts_invalidate_external")?;
            check(f(self.owner))
        }
    }

    /// Re-initialize transient KV/workspace arenas on the bound external VAs after wake H2D
    /// staging. Relies on the `unsafe` external-VA contract from [`bind_external_va`] /
    /// [`create_external`]: VMM slabs must already be physically backed, remain mapped through
    /// the caller's bounded stream fence, and be serialized against eviction via `LaunchGate`.
    pub fn reinit_external(&mut self) -> Result<(), TtsError> {
        validate_external_reinit_op(self.external_backing, self.va_bound)?;
        // SAFETY: live bound external-backed owner with mapped slabs under LaunchGate(Waking).
        unsafe {
            let f = *self
                .library
                .get::<ExternalOpFn>(b"cuteafd_tts_reinit_external")?;
            check(f(self.owner))
        }
    }

    pub fn upload(&mut self, offset: u64, data: &[u8]) -> Result<(), TtsError> {
        validate_static_weight_op(self.external_backing, self.va_bound)?;
        if data.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.owner` is live, static-backed, and `data` is valid for `data.len()` bytes; upload drains before return.
        unsafe { check((self.upload)(self.owner, offset, data.as_ptr(), data.len() as u64)) }
    }

    pub fn commit_weights(&mut self) -> Result<(), TtsError> {
        validate_static_weight_op(self.external_backing, self.va_bound)?;
        // SAFETY: `self.owner` is live and static-backed.
        unsafe { check((self.commit)(self.owner)) }
    }

    pub fn ledger(&self) -> Result<TtsLedger, TtsError> {
        let mut out = TtsLedger::default();
        // SAFETY: `self.owner` is live and `out` is valid.
        unsafe { check((self.ledger_fn)(self.owner, &mut out))? };
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_piece(
        &mut self,
        role_ids: [i32; 3],
        meta_codec_ids: &[i32],
        text_ids: &[i32],
        tts_bos_id: i32,
        tts_eos_id: i32,
        tts_pad_id: i32,
        codec_pad_id: i32,
        codec_bos_id: i32,
        codec_eos_id: i32,
        sampling: &TtsSamplingParams,
        emit: &mut dyn FnMut(&[i16]) -> bool,
    ) -> Result<(Vec<i16>, u32, bool), TtsError> {
        let max_samples = validate_synthesize_piece_limits(
            self.max_decode_frames,
            self.max_prefill_tokens,
            self.max_talker_positions,
            meta_codec_ids.len(),
            text_ids.len(),
            sampling.max_frames,
        )?;
        let mut meta_buf = [0i32; 8];
        meta_buf[..meta_codec_ids.len()].copy_from_slice(meta_codec_ids);

        let mut pcm = vec![0i16; max_samples];

        let raw_in = TtsPieceInputRaw {
            role_ids,
            meta_codec_ids: meta_buf,
            meta_codec_len: meta_codec_ids.len() as u32,
            text_ids: if text_ids.is_empty() {
                std::ptr::null()
            } else {
                text_ids.as_ptr()
            },
            text_len: text_ids.len() as u32,
            tts_bos_id,
            tts_eos_id,
            tts_pad_id,
            codec_pad_id,
            codec_bos_id,
            codec_eos_id,
        };
        let mut raw_out = TtsPieceOutputRaw {
            out_pcm_i16: pcm.as_mut_ptr(),
            out_pcm_f32: std::ptr::null_mut(),
            max_samples: max_samples as u64,
            out_codes: std::ptr::null_mut(),
            out_num_frames: 0,
            out_hit_max_frames: 0,
        };

        let mut state = Checkpoint {
            emit,
            sent: 0,
            panic: None,
        };
        // SAFETY: inputs, output and callback context outlive this synchronous call.
        unsafe {
            check((self.synth_piece)(
                self.owner,
                &raw_in,
                sampling,
                &mut raw_out,
                checkpoint,
                (&mut state as *mut Checkpoint<'_>).cast(),
            ))?
        };
        if let Some(payload) = state.panic {
            std::panic::resume_unwind(payload);
        }
        let actual_samples = (raw_out.out_num_frames as usize) * TTS_SAMPLES_PER_FRAME;
        pcm.truncate(actual_samples);
        // On cancellation native reports zero frames even after partial delivery.
        let tail = pcm.split_off(state.sent.min(actual_samples));
        let frames = (tail.len() / TTS_SAMPLES_PER_FRAME) as u32;
        Ok((tail, frames, raw_out.out_hit_max_frames != 0))
    }

    /// Synthesize one piece while releasing & re-acquiring a generation-bound elastic
    /// `LaunchGate` guard (`G`) at every Talker frame (~7.3 ms) and every 16-frame waveform
    /// tile (~3.8 ms). If `acquire_gate` rejects re-entry due to urgent primary KV eviction,
    /// stops cleanly with ZERO further CUDA calls and returns `Err(TtsError::Evicted(...))`.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_piece_with_gate<G>(
        &mut self,
        role_ids: [i32; 3],
        meta_codec_ids: &[i32],
        text_ids: &[i32],
        tts_bos_id: i32,
        tts_eos_id: i32,
        tts_pad_id: i32,
        codec_pad_id: i32,
        codec_bos_id: i32,
        codec_eos_id: i32,
        sampling: &TtsSamplingParams,
        emit: &mut dyn FnMut(&[i16]) -> bool,
        acquire_gate: &mut dyn FnMut() -> std::result::Result<G, String>,
    ) -> Result<(Vec<i16>, u32, bool), TtsError> {
        let max_samples = validate_synthesize_piece_limits(
            self.max_decode_frames,
            self.max_prefill_tokens,
            self.max_talker_positions,
            meta_codec_ids.len(),
            text_ids.len(),
            sampling.max_frames,
        )?;
        let initial_guard = acquire_gate().map_err(TtsError::Evicted)?;
        let mut meta_buf = [0i32; 8];
        meta_buf[..meta_codec_ids.len()].copy_from_slice(meta_codec_ids);

        let mut pcm = vec![0i16; max_samples];
        let raw_in = TtsPieceInputRaw {
            role_ids,
            meta_codec_ids: meta_buf,
            meta_codec_len: meta_codec_ids.len() as u32,
            text_ids: if text_ids.is_empty() {
                std::ptr::null()
            } else {
                text_ids.as_ptr()
            },
            text_len: text_ids.len() as u32,
            tts_bos_id,
            tts_eos_id,
            tts_pad_id,
            codec_pad_id,
            codec_bos_id,
            codec_eos_id,
        };
        let mut raw_out = TtsPieceOutputRaw {
            out_pcm_i16: pcm.as_mut_ptr(),
            out_pcm_f32: std::ptr::null_mut(),
            max_samples: max_samples as u64,
            out_codes: std::ptr::null_mut(),
            out_num_frames: 0,
            out_hit_max_frames: 0,
        };
        let mut state = CheckpointWithGate {
            emit,
            acquire_gate,
            guard: Some(initial_guard),
            evicted: None,
            sent: 0,
            panic: None,
        };
        // SAFETY: inputs, output and callback context outlive this synchronous call;
        // `state.guard` stays held across every CUDA launch and is released at every drained checkpoint.
        let status = unsafe {
            (self.synth_piece)(
                self.owner,
                &raw_in,
                sampling,
                &mut raw_out,
                checkpoint_with_gate::<G>,
                (&mut state as *mut CheckpointWithGate<'_, G>).cast(),
            )
        };
        state.guard = None;
        if let Some(payload) = state.panic {
            std::panic::resume_unwind(payload);
        }
        if let Some(reason) = state.evicted {
            return Err(TtsError::Evicted(reason));
        }
        check(status)?;
        let actual_samples = (raw_out.out_num_frames as usize) * TTS_SAMPLES_PER_FRAME;
        pcm.truncate(actual_samples);
        let tail = pcm.split_off(state.sent.min(actual_samples));
        let frames = (tail.len() / TTS_SAMPLES_PER_FRAME) as u32;
        Ok((tail, frames, raw_out.out_hit_max_frames != 0))
    }

    pub fn decode_codes_f32(&mut self, codes: &[i32]) -> Result<Vec<f32>, TtsError> {
        let (num_frames, samples) = validate_decode_frames(codes.len(), self.max_decode_frames)?;
        let mut out = vec![0.0f32; samples];
        // SAFETY: `codes` and `out` are valid for the exact frame/sample extents.
        unsafe {
            check((self.decode_codes)(
                self.owner,
                codes.as_ptr(),
                num_frames,
                out.as_mut_ptr(),
                std::ptr::null_mut(),
                samples as u64,
            ))?;
        }
        Ok(out)
    }
}

impl Drop for NativeTts {
    fn drop(&mut self) {
        if !self.owner.is_null() {
            // SAFETY: destroy consumes `self.owner` (quarantines on stream drain fault).
            let err = unsafe { (self.destroy)(self.owner) };
            self.owner = std::ptr::null_mut();
            if err != 0 {
                tracing::error!(status = err, "cuteafd_tts_destroy reported device fault (arenas quarantined)");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_cpu_matches_exact_256b_aligned_pr1_budget_with_zero_other_bytes() {
        let spec = TtsSpec {
            weight_bytes: 2_268_872_960, // exact 256B-aligned sum of 673 native BF16+F32 tensors
            ..TtsSpec::default()
        };
        let ledger = required_cpu(&spec).unwrap();
        assert_eq!(ledger.weights_bytes, 2_268_872_960);
        assert_eq!(ledger.weights_bytes % 256, 0);
        assert_eq!(ledger.kv_bytes % 256, 0);
        assert_eq!(ledger.workspace_bytes % 256, 0);
        assert_eq!(ledger.graphs_bytes, 0);
        assert_eq!(ledger.other_bytes, 0);
        // Verify PR 1 budget matches RFC §1.2 & §6.4 (< 2.90 GiB total)
        let total = ledger.total_bytes().unwrap();
        assert!(
            total < (2_900u64 << 20),
            "PR 1 total {} MiB exceeds 2.90 GiB stop bar",
            total / (1 << 20)
        );
        // Exact 256B-aligned PR 1 owner sizes:
        // - KV: 474,284,032 B (448.00 MiB Talker + 0.31 MiB CP + 4.00 MiB Decoder SWA)
        // - Workspace: 102,811,648 B (98.05 MiB incl. 4 MiB cuBLAS scratch)
        // - Total: 2,845,968,640 B (2.651 GiB < 2.90 GiB RFC §6.4 stop bar)
        assert_eq!(ledger.kv_bytes, 474_284_032);
        assert_eq!(ledger.workspace_bytes, 102_811_648);
        assert_eq!(total, 2_845_968_640);
    }

    #[test]
    fn preallocation_frame_limits_reject_oversized_and_wrapping_requests_before_allocating() {
        // synthesize_piece rejects 0, max_decode_frames + 1, u32::MAX, and oversized prefill BEFORE allocating!
        assert_eq!(
            validate_synthesize_piece_limits(512, 512, 4096, 5, 10, 512).unwrap(),
            512 * TTS_SAMPLES_PER_FRAME
        );
        assert!(matches!(
            validate_synthesize_piece_limits(512, 512, 4096, 5, 10, 0),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_synthesize_piece_limits(512, 512, 4096, 5, 10, 513),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_synthesize_piece_limits(512, 512, 4096, 5, 10, u32::MAX),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_synthesize_piece_limits(512, 512, 4096, 5, 502, 10),
            Err(TtsError::InvalidInput(_))
        ));

        // decode_codes_f32 rejects 0, non-multiples, > max_decode_frames, and u32-wrapping lengths BEFORE narrowing!
        assert_eq!(
            validate_decode_frames(512 * TTS_NUM_CODE_GROUPS, 512).unwrap(),
            (512, 512 * TTS_SAMPLES_PER_FRAME)
        );
        assert!(matches!(
            validate_decode_frames(0, 512),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_decode_frames(15, 512),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_decode_frames(513 * TTS_NUM_CODE_GROUPS, 512),
            Err(TtsError::InvalidInput(_))
        ));
        #[cfg(target_pointer_width = "64")]
        {
            // (u32::MAX + 1) frames would narrow to 0 as u32 if checked after truncation!
            let wrapping_codes_len = ((u32::MAX as usize) + 1) * TTS_NUM_CODE_GROUPS;
            assert!(matches!(
                validate_decode_frames(wrapping_codes_len, 512),
                Err(TtsError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn external_and_cold_tts_owners_reject_static_upload_commit_and_pre_bind_reinit() {
        // Static owner allows static upload/commit, rejects external-only ops.
        assert!(validate_static_weight_op(false, true).is_ok());
        assert!(matches!(
            validate_external_bind_op(false, true),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_external_reinit_op(false, true),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_external_invalidate_op(false),
            Err(TtsError::InvalidInput(_))
        ));

        // Cold (unbound) external owner rejects upload, commit, and reinit; allows bind & invalidate.
        assert!(matches!(
            validate_static_weight_op(true, false),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_external_reinit_op(true, false),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(validate_external_bind_op(true, false).is_ok());
        assert!(validate_external_invalidate_op(true).is_ok());

        // Bound external owner still rejects static upload/commit and double-bind, allows reinit.
        assert!(matches!(
            validate_static_weight_op(true, true),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_external_bind_op(true, true),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(validate_external_reinit_op(true, true).is_ok());

        // Exercise real `NativeTts` methods with panicking FFI stubs to prove the guards fire
        // BEFORE any native call (including empty-slice `upload`!).
        unsafe extern "C" fn stub_upload(_: *mut c_void, _: u64, _: *const u8, _: u64) -> i32 {
            panic!("upload FFI must never be called on external-backed NativeTts");
        }
        unsafe extern "C" fn stub_commit(_: *mut c_void) -> i32 {
            panic!("commit_weights FFI must never be called on external-backed NativeTts");
        }
        unsafe extern "C" fn stub_ledger(_: *mut c_void, _: *mut TtsLedger) -> i32 {
            0
        }
        unsafe extern "C" fn stub_destroy(_: *mut c_void) -> i32 {
            0
        }
        unsafe extern "C" fn stub_synth(
            _: *mut c_void,
            _: *const TtsPieceInputRaw,
            _: *const TtsSamplingParams,
            _: *mut TtsPieceOutputRaw,
            _: unsafe extern "C" fn(*mut c_void, *const i16, u32) -> i32,
            _: *mut c_void,
        ) -> i32 {
            0
        }
        unsafe extern "C" fn stub_decode(
            _: *mut c_void,
            _: *const i32,
            _: u32,
            _: *mut f32,
            _: *mut i16,
            _: u64,
        ) -> i32 {
            0
        }

        let make_stub = |external_backing: bool, va_bound: bool| NativeTts {
            library: Arc::new(libloading::os::unix::Library::this().into()),
            owner: std::ptr::null_mut(),
            max_decode_frames: 512,
            max_prefill_tokens: 512,
            max_talker_positions: 4096,
            external_backing,
            va_bound,
            upload: stub_upload,
            commit: stub_commit,
            ledger_fn: stub_ledger,
            destroy: stub_destroy,
            synth_piece: stub_synth,
            decode_codes: stub_decode,
            _thread: PhantomData,
        };

        let mut cold_tts = make_stub(true, false);
        assert!(matches!(
            cold_tts.upload(0, &[1, 2, 3, 4]),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            cold_tts.upload(0, &[]),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            cold_tts.commit_weights(),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            cold_tts.reinit_external(),
            Err(TtsError::InvalidInput(_))
        ));

        let mut bound_tts = make_stub(true, true);
        assert!(matches!(
            bound_tts.upload(0, &[1, 2, 3, 4]),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            bound_tts.commit_weights(),
            Err(TtsError::InvalidInput(_))
        ));
        // Double-bind rejected before reaching FFI.
        assert!(matches!(
            unsafe {
                bound_tts.bind_external_va(
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                )
            },
            Err(TtsError::InvalidInput(_))
        ));

        let mut static_tts = make_stub(false, true);
        assert!(matches!(
            static_tts.reinit_external(),
            Err(TtsError::InvalidInput(_))
        ));
        assert!(matches!(
            static_tts.invalidate_external(),
            Err(TtsError::InvalidInput(_))
        ));
    }
}
