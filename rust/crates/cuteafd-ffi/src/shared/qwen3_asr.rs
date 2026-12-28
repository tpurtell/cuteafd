//! Native Qwen3-ASR AuT audio encoder and Qwen3-0.6B BF16 decoder FFI bindings.
//! Every backing (weights, KV, workspace) is recorded in `memory_ledger` under
//! explicit `sidecar/qwen3-asr/*` tags and retired only on confirmed native free.
use crate::memory_ledger::{self, MediaTags, MemoryKind, Space, Tag};
use libloading::Library;
use std::{
    ffi::{c_char, c_void, CString},
    fmt,
    marker::PhantomData,
    path::Path,
    rc::Rc,
    sync::Arc,
};

pub const QWEN3_ASR_AUDIO_ABI: u32 = 1;
pub const QWEN3_ASR_DECODER_ABI: u32 = 1;
pub const QWEN3_ASR_AUT_LAYERS: usize = 18;
pub const QWEN3_ASR_DEC_LAYERS: usize = 28;
pub const QWEN3_ASR_DEC_HIDDEN: usize = 1024;
pub const QWEN3_ASR_DEC_INTERMEDIATE: usize = 3072;
pub const QWEN3_ASR_DEC_Q_HEADS: usize = 16;
pub const QWEN3_ASR_DEC_KV_HEADS: usize = 8;
pub const QWEN3_ASR_DEC_HEAD_DIM: usize = 128;
pub const QWEN3_ASR_DEC_VOCAB: usize = 151_936;
pub const QWEN3_ASR_DEC_PAGE_SIZE: usize = 64;
pub const QWEN3_ASR_DEC_MAX_PREFILL_ROWS: usize = 512;
pub const QWEN3_ASR_DEC_MAX_DECODE_ROWS: usize = 4;
pub const QWEN3_ASR_MAX_SAMPLES: u32 = 4_800_000;
pub const QWEN3_ASR_MIN_SAMPLES: u32 = 160;
pub const QWEN3_ASR_BLAS_WORKSPACE_BYTES: u64 = 8 << 20;

#[inline]
pub const fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

/// Exact tail CNN downsampling output count for `r = mel_frames % 100`.
/// Avoids the Rust/C++ signed `-1 / 2 == 0` pitfall vs Python floor division.
#[inline]
pub const fn cnn_tail_out(r: usize) -> usize {
    if r == 0 {
        0
    } else {
        let a = r.div_ceil(2);
        let b = a.div_ceil(2);
        b.div_ceil(2)
    }
}

/// Exact WhisperFeatureExtractor mel frame count for 16 kHz PCM samples:
/// center-padded STFT (`n_fft=400, hop=160`) dropping final frame (`stft[..., :-1]`).
#[inline]
pub const fn mel_frames_for_samples(samples: usize) -> usize {
    samples / 160
}

/// Exact AuT output token count `T_out = (T / 100) * 13 + tail(T % 100)`.
#[inline]
pub const fn output_tokens_for_mel_frames(mel_frames: usize) -> usize {
    (mel_frames / 100) * 13 + cnn_tail_out(mel_frames % 100)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen3AsrAutLayer {
    pub self_attn_ln_w: u64,
    pub self_attn_ln_b: u64,
    pub q_w: u64,
    pub q_b: u64,
    pub k_w: u64,
    pub k_b: u64,
    pub v_w: u64,
    pub v_b: u64,
    pub o_w: u64,
    pub o_b: u64,
    pub final_ln_w: u64,
    pub final_ln_b: u64,
    pub fc1_w: u64,
    pub fc1_b: u64,
    pub fc2_w: u64,
    pub fc2_b: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen3AsrAudioSpec {
    pub abi_version: u32,
    pub max_samples: u32,
    pub weight_bytes: u64,
    pub conv2d1_w: u64,
    pub conv2d1_b: u64,
    pub conv2d2_w: u64,
    pub conv2d2_b: u64,
    pub conv2d3_w: u64,
    pub conv2d3_b: u64,
    pub conv_out_w: u64,
    pub layers: [Qwen3AsrAutLayer; QWEN3_ASR_AUT_LAYERS],
    pub ln_post_w: u64,
    pub ln_post_b: u64,
    pub proj1_w: u64,
    pub proj1_b: u64,
    pub proj2_w: u64,
    pub proj2_b: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen3AsrAudioLedger {
    pub weights: u64,
    pub persistent_scratch: u64,
    pub stage_a_bytes: u64,
    pub stage_b_bytes: u64,
    pub stage_c_bytes: u64,
    pub aliased_slab_bytes: u64,
    pub blas_workspace: u64,
    pub fft_workspace: u64,
    pub workspace_total: u64,
    pub device_allocations: u64,
    pub encodes: u64,
}

impl Qwen3AsrAudioLedger {
    pub fn total_bytes(&self) -> Result<u64, Qwen3AsrError> {
        self.weights
            .checked_add(self.workspace_total)
            .ok_or(Qwen3AsrError::InvalidInput("audio ledger overflow"))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen3AsrDecLayer {
    pub input_ln_w: u64,
    pub post_ln_w: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub q_w: u64,
    pub k_w: u64,
    pub v_w: u64,
    pub o_w: u64,
    pub gate_w: u64,
    pub up_w: u64,
    pub down_w: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3AsrDecoderSpec {
    pub abi_version: u32,
    pub pool_tokens: u32,
    pub tied_lm_head: u32,
    pub reserved: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub weight_bytes: u64,
    pub embed_tokens_w: u64,
    pub lm_head_w: u64,
    pub final_norm_w: u64,
    pub layers: [Qwen3AsrDecLayer; QWEN3_ASR_DEC_LAYERS],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen3AsrDecoderLedger {
    pub weights: u64,
    pub kv: u64,
    pub scratch: u64,
    pub blas_workspace: u64,
    pub workspace_total: u64,
    pub device_allocations: u64,
}

impl Qwen3AsrDecoderLedger {
    pub fn total_bytes(&self) -> Result<u64, Qwen3AsrError> {
        self.weights
            .checked_add(self.kv)
            .and_then(|v| v.checked_add(self.workspace_total))
            .ok_or(Qwen3AsrError::InvalidInput("decoder ledger overflow"))
    }
}

/// Build the exact 256 B-aligned AuT weight arena layout.
pub fn build_audio_spec(max_samples: u32) -> Qwen3AsrAudioSpec {
    let mut cursor = 0u64;
    let mut alloc = |bytes: u64| -> u64 {
        let off = cursor;
        cursor += align256(bytes);
        off
    };

    let conv2d1_w = alloc(480 * 9 * 2);
    let conv2d1_b = alloc(480 * 2);
    let conv2d2_w = alloc(480 * 480 * 9 * 2);
    let conv2d2_b = alloc(480 * 2);
    let conv2d3_w = alloc(480 * 480 * 9 * 2);
    let conv2d3_b = alloc(480 * 2);
    let conv_out_w = alloc(896 * 7680 * 2);

    let mut layers = [Qwen3AsrAutLayer::default(); QWEN3_ASR_AUT_LAYERS];
    for layer in &mut layers {
        layer.self_attn_ln_w = alloc(896 * 2);
        layer.self_attn_ln_b = alloc(896 * 2);
        layer.q_w = alloc(896 * 896 * 2);
        layer.q_b = alloc(896 * 2);
        layer.k_w = alloc(896 * 896 * 2);
        layer.k_b = alloc(896 * 2);
        layer.v_w = alloc(896 * 896 * 2);
        layer.v_b = alloc(896 * 2);
        layer.o_w = alloc(896 * 896 * 2);
        layer.o_b = alloc(896 * 2);
        layer.final_ln_w = alloc(896 * 2);
        layer.final_ln_b = alloc(896 * 2);
        layer.fc1_w = alloc(3584 * 896 * 2);
        layer.fc1_b = alloc(3584 * 2);
        layer.fc2_w = alloc(896 * 3584 * 2);
        layer.fc2_b = alloc(896 * 2);
    }

    let ln_post_w = alloc(896 * 2);
    let ln_post_b = alloc(896 * 2);
    let proj1_w = alloc(896 * 896 * 2);
    let proj1_b = alloc(896 * 2);
    let proj2_w = alloc(1024 * 896 * 2);
    let proj2_b = alloc(1024 * 2);

    Qwen3AsrAudioSpec {
        abi_version: QWEN3_ASR_AUDIO_ABI,
        max_samples,
        weight_bytes: cursor,
        conv2d1_w,
        conv2d1_b,
        conv2d2_w,
        conv2d2_b,
        conv2d3_w,
        conv2d3_b,
        conv_out_w,
        layers,
        ln_post_w,
        ln_post_b,
        proj1_w,
        proj1_b,
        proj2_w,
        proj2_b,
    }
}

/// Build the exact 256 B-aligned Qwen3-0.6B decoder weight arena layout.
/// When `tied_lm_head` is true, `lm_head_w == embed_tokens_w` (saving 296.75 MiB).
pub fn build_decoder_spec(
    pool_tokens: u32,
    tied_lm_head: bool,
    rms_eps: f32,
    rope_theta: f32,
) -> Qwen3AsrDecoderSpec {
    let mut cursor = 0u64;
    let mut alloc = |bytes: u64| -> u64 {
        let off = cursor;
        cursor += align256(bytes);
        off
    };

    let emb_bytes = (QWEN3_ASR_DEC_VOCAB * QWEN3_ASR_DEC_HIDDEN * 2) as u64;
    let embed_tokens_w = alloc(emb_bytes);
    let lm_head_w = if tied_lm_head {
        embed_tokens_w
    } else {
        alloc(emb_bytes)
    };
    let final_norm_w = alloc((QWEN3_ASR_DEC_HIDDEN * 2) as u64);

    let mut layers = [Qwen3AsrDecLayer::default(); QWEN3_ASR_DEC_LAYERS];
    for layer in &mut layers {
        layer.input_ln_w = alloc((QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.post_ln_w = alloc((QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.q_norm_w = alloc((QWEN3_ASR_DEC_HEAD_DIM * 2) as u64);
        layer.k_norm_w = alloc((QWEN3_ASR_DEC_HEAD_DIM * 2) as u64);
        layer.q_w = alloc((2048 * QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.k_w = alloc((1024 * QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.v_w = alloc((1024 * QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.o_w = alloc((QWEN3_ASR_DEC_HIDDEN * 2048 * 2) as u64);
        layer.gate_w = alloc((QWEN3_ASR_DEC_INTERMEDIATE * QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.up_w = alloc((QWEN3_ASR_DEC_INTERMEDIATE * QWEN3_ASR_DEC_HIDDEN * 2) as u64);
        layer.down_w = alloc((QWEN3_ASR_DEC_HIDDEN * QWEN3_ASR_DEC_INTERMEDIATE * 2) as u64);
    }

    Qwen3AsrDecoderSpec {
        abi_version: QWEN3_ASR_DECODER_ABI,
        pool_tokens,
        tied_lm_head: u32::from(tied_lm_head),
        reserved: 0,
        rms_eps,
        rope_theta,
        weight_bytes: cursor,
        embed_tokens_w,
        lm_head_w,
        final_norm_w,
        layers,
    }
}

/// Exact CPU mirror of `layout_workspace` in `qwen3_asr_audio_runtime.cu`
/// (given `fft_workspace_aligned`, measured via `cufftEstimateMany` at runtime).
pub fn expected_audio_ledger(
    spec: &Qwen3AsrAudioSpec,
    fft_workspace_aligned: u64,
) -> Qwen3AsrAudioLedger {
    let max_mel = mel_frames_for_samples(spec.max_samples as usize) as u64;
    let max_tokens = output_tokens_for_mel_frames(max_mel as usize) as u64;
    let stft_tile = max_mel.min(3000);

    let persistent_scratch = align256(400 * 4)
        + align256(201 * 128 * 4)
        + align256(13 * 896 * 2)
        + align256(max_tokens * 896 * 2)
        + align256(max_tokens * 1024 * 2)
        + align256(4);

    let after_mel = align256(max_mel * 128 * 4);
    let stage_a_bytes = after_mel
        + align256(u64::from(spec.max_samples) * 4)
        + align256(stft_tile * 400 * 4)
        + align256(stft_tile * 201 * 8)
        + align256(stft_tile * 201 * 4);

    let max_cw = max_mel.min(100);
    let max_w1 = max_cw.div_ceil(2);
    let max_w2 = max_w1.div_ceil(2);
    let max_w3 = max_w2.div_ceil(2);
    let after_out1 = after_mel + align256(2 * 64 * max_w1 * 480 * 2);
    let cur_b1 = after_out1 + align256(2 * 64 * max_w1 * 9 * 2) + align256(2 * 64 * max_w1 * 480 * 4);
    let after_out2 = after_out1 + align256(2 * 32 * max_w2 * 480 * 2);
    let cur_b2 = after_out2
        + align256(2 * 32 * max_w2 * (480 * 9) * 2)
        + align256(2 * 32 * max_w2 * 480 * 4);
    let cur_b3 = after_out2
        + align256(2 * 16 * max_w3 * (480 * 9) * 2)
        + align256(2 * 16 * max_w3 * 480 * 4)
        + align256(2 * 16 * max_w3 * 480 * 2)
        + align256(2 * max_w3 * (480 * 16) * 2)
        + align256(2 * max_w3 * 896 * 4);
    let stage_b_bytes = cur_b1.max(cur_b2).max(cur_b3);

    let attn_tile = max_tokens.min(416);
    let ffn_tile = max_tokens.min(512);
    let max_win = max_tokens.min(104);
    let max_win_in_tile = 4u64.min(attn_tile.div_ceil(104));
    let stage_c_bytes = align256(max_tokens * 896 * 2) * 2
        + align256(attn_tile * 896 * 2) * 7
        + align256(max_win_in_tile * 14 * max_win * max_win * 4)
        + align256(max_win_in_tile * 14 * max_win * max_win * 2)
        + align256(attn_tile.max(ffn_tile) * 1024 * 4)
        + align256(ffn_tile * 3584 * 4)
        + align256(ffn_tile * 3584 * 2);

    let aliased_slab_bytes = stage_a_bytes.max(stage_b_bytes).max(stage_c_bytes);
    let fft_aligned = align256(fft_workspace_aligned.max(256));
    let workspace_total =
        persistent_scratch + aliased_slab_bytes + QWEN3_ASR_BLAS_WORKSPACE_BYTES + fft_aligned;

    Qwen3AsrAudioLedger {
        weights: spec.weight_bytes,
        persistent_scratch,
        stage_a_bytes,
        stage_b_bytes,
        stage_c_bytes,
        aliased_slab_bytes,
        blas_workspace: QWEN3_ASR_BLAS_WORKSPACE_BYTES,
        fft_workspace: fft_aligned,
        workspace_total,
        device_allocations: 0,
        encodes: 0,
    }
}

/// Exact CPU mirror of `layout_decoder` in `qwen3_asr_decoder.cu`.
pub fn expected_decoder_ledger(spec: &Qwen3AsrDecoderSpec) -> Qwen3AsrDecoderLedger {
    let max_pages = u64::from(spec.pool_tokens) / QWEN3_ASR_DEC_PAGE_SIZE as u64;
    let kv = (QWEN3_ASR_DEC_LAYERS as u64)
        * 2
        * max_pages
        * (QWEN3_ASR_DEC_KV_HEADS as u64)
        * (QWEN3_ASR_DEC_PAGE_SIZE as u64)
        * (QWEN3_ASR_DEC_HEAD_DIM as u64)
        * 2;

    let scratch = align256((QWEN3_ASR_DEC_MAX_PREFILL_ROWS * QWEN3_ASR_DEC_HIDDEN * 2) as u64) * 3
        + align256((QWEN3_ASR_DEC_MAX_PREFILL_ROWS * 2048 * 2) as u64) * 2
        + align256((QWEN3_ASR_DEC_MAX_PREFILL_ROWS * 1024 * 2) as u64) * 2
        + align256((QWEN3_ASR_DEC_MAX_PREFILL_ROWS * QWEN3_ASR_DEC_INTERMEDIATE * 2) as u64) * 3
        + align256((QWEN3_ASR_DEC_MAX_DECODE_ROWS * QWEN3_ASR_DEC_VOCAB * 4) as u64)
        + align256((QWEN3_ASR_DEC_MAX_PREFILL_ROWS * 4) as u64) * 4
        + align256((QWEN3_ASR_DEC_MAX_DECODE_ROWS as u64) * max_pages * 4)
        + align256((QWEN3_ASR_DEC_MAX_DECODE_ROWS * 4) as u64);

    let workspace_total = scratch + QWEN3_ASR_BLAS_WORKSPACE_BYTES;
    Qwen3AsrDecoderLedger {
        weights: spec.weight_bytes,
        kv,
        scratch,
        blas_workspace: QWEN3_ASR_BLAS_WORKSPACE_BYTES,
        workspace_total,
        device_allocations: 0,
    }
}

#[derive(Debug)]
pub enum Qwen3AsrError {
    Native(i32),
    Failure(anyhow::Error),
    InvalidInput(&'static str),
    Library(libloading::Error),
}

impl Qwen3AsrError {
    /// Extract the underlying native CUDA/status code when this error originated
    /// from a native call (including wrapped `Failure(anyhow::Error)` chains).
    pub fn native_status_code(&self) -> Option<i32> {
        match self {
            Self::Native(code) => Some(*code),
            Self::Failure(err) => err.chain().find_map(|cause| {
                cause.downcast_ref::<Self>().and_then(|inner| match inner {
                    Self::Native(code) => Some(*code),
                    _ => None,
                })
            }),
            Self::InvalidInput(_) | Self::Library(_) => None,
        }
    }

    /// Whether this error carries a sticky CUDA context fault code (`700, 709, 710, 714-719`)
    /// that permanently poisons the shared CUDA context.
    pub fn is_sticky_cuda_fault(&self) -> bool {
        self.native_status_code()
            .is_some_and(crate::memory_ledger::fault::is_sticky_cuda_code)
    }
}

impl fmt::Display for Qwen3AsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failure(error) => fmt::Display::fmt(error, f),
            Self::Native(code) => write!(f, "qwen3-asr native status {code}"),
            Self::InvalidInput(reason) => f.write_str(reason),
            Self::Library(error) => write!(f, "qwen3-asr library: {error}"),
        }
    }
}

impl std::error::Error for Qwen3AsrError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Failure(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<libloading::Error> for Qwen3AsrError {
    fn from(error: libloading::Error) -> Self {
        Self::Library(error)
    }
}

fn check(code: i32) -> Result<(), Qwen3AsrError> {
    if code == 0 {
        crate::memory_ledger::fault::clear_failure();
        Ok(())
    } else {
        Err(Qwen3AsrError::Failure(crate::memory_ledger::capture_failure(
            anyhow::Error::new(Qwen3AsrError::Native(code)),
        )))
    }
}

type AudioRequiredFn =
    unsafe extern "C" fn(*const Qwen3AsrAudioSpec, *mut Qwen3AsrAudioLedger) -> i32;
type AudioCreateFn = unsafe extern "C" fn(
    *const Qwen3AsrAudioSpec,
    i32,
    u64,
    *const super::media_backings::RawTags,
    *mut *mut c_void,
) -> i32;
type AudioCreateExternalFn = unsafe extern "C" fn(
    *const Qwen3AsrAudioSpec,
    i32,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut *mut c_void,
) -> i32;
type AudioStreamFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type AudioExternalOpFn = unsafe extern "C" fn(*mut c_void) -> i32;
type AudioDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type AudioUploadFn = unsafe extern "C" fn(*mut c_void, *const u8, u64) -> i32;
type AudioObserver =
    unsafe extern "C" fn(*mut c_void, i32, *const c_void, i32, i32, i32) -> i32;
type AudioEncodeFn = unsafe extern "C" fn(
    *mut c_void,
    *const f32,
    u32,
    *mut u16,
    u64,
    Option<AudioObserver>,
    *mut c_void,
) -> i32;
type AudioOutputPtrFn =
    unsafe extern "C" fn(*mut c_void, *mut *const u16, *mut *mut c_void) -> i32;
type AudioCreateExternalColdFn =
    unsafe extern "C" fn(*const Qwen3AsrAudioSpec, i32, *mut *mut c_void) -> i32;
type AudioBindExternalVaFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64) -> i32;
type AudioLedgerFn = unsafe extern "C" fn(*mut c_void, *mut Qwen3AsrAudioLedger) -> i32;

/// Borrowed handle to device-resident BF16 AuT embeddings `[token_count, 1024]`
/// produced by [`NativeQwen3AsrAudio::encode_to_device`].
///
/// Ties the device buffer's lifetime to `&'a NativeQwen3AsrAudio` so safe Rust cannot
/// drop the encoder, overwrite its output buffer with a subsequent `encode_to_device`,
/// or pass an out-of-range token count or wrong device to [`NativeQwen3AsrDecoder::prefill`].
pub struct EncodedAudio<'a> {
    _owner: &'a NativeQwen3AsrAudio,
    device_ptr: *const u16,
    stream: *mut c_void,
    token_count: usize,
    device: i32,
}

impl<'a> EncodedAudio<'a> {
    #[inline]
    pub fn token_count(&self) -> usize {
        self.token_count
    }

    #[inline]
    pub fn device(&self) -> i32 {
        self.device
    }
}

/// Thread-confined native CUDA owner for Qwen3-ASR's AuT audio encoder.
pub struct NativeQwen3AsrAudio {
    library: Arc<Library>,
    owner: *mut c_void,
    encode_fn: AudioEncodeFn,
    output_ptr_fn: AudioOutputPtrFn,
    ledger_fn: AudioLedgerFn,
    backings: super::media_backings::MediaBackings,
    external_backing: bool,
    va_bound: bool,
    device: i32,
    max_samples: usize,
    _thread: PhantomData<Rc<()>>,
}

fn validate_asr_external_bind(
    external_backing: bool,
    va_bound: bool,
) -> Result<(), Qwen3AsrError> {
    if !external_backing {
        return Err(Qwen3AsrError::InvalidInput(
            "bind_external_va is only valid on external-backed elastic ASR owners",
        ));
    }
    if va_bound {
        return Err(Qwen3AsrError::InvalidInput(
            "bind_external_va cannot rebind an already-bound elastic ASR owner",
        ));
    }
    Ok(())
}

fn validate_asr_external_reinit(
    external_backing: bool,
    va_bound: bool,
) -> Result<(), Qwen3AsrError> {
    if !external_backing {
        return Err(Qwen3AsrError::InvalidInput(
            "reinit_external is only valid on external-backed elastic ASR owners",
        ));
    }
    if !va_bound {
        return Err(Qwen3AsrError::InvalidInput(
            "reinit_external requires bind_external_va before wake staging",
        ));
    }
    Ok(())
}

fn validate_asr_external_invalidate(external_backing: bool) -> Result<(), Qwen3AsrError> {
    if !external_backing {
        return Err(Qwen3AsrError::InvalidInput(
            "invalidate_external is only valid on external-backed elastic ASR owners",
        ));
    }
    Ok(())
}

impl NativeQwen3AsrAudio {
    pub fn required(
        path: &Path,
        spec: &Qwen3AsrAudioSpec,
    ) -> Result<Qwen3AsrAudioLedger, Qwen3AsrError> {
        // SAFETY: versioned native ABI; queries layout + cufftEstimateMany without allocating device memory.
        unsafe {
            let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
            crate::memory_ledger::fault::install(&library);
            let required = library.get::<AudioRequiredFn>(b"cuteafd_qwen3_asr_audio_required\0")?;
            let mut ledger = Qwen3AsrAudioLedger::default();
            check(required(spec, &mut ledger))?;
            ledger.total_bytes()?;
            Ok(ledger)
        }
    }

    pub fn load(
        path: &Path,
        spec: &Qwen3AsrAudioSpec,
        device: i32,
        admitted_bytes: u64,
        weights: &[u8],
        tags: MediaTags,
    ) -> Result<Self, Qwen3AsrError> {
        if weights.len() as u64 != spec.weight_bytes {
            return Err(Qwen3AsrError::InvalidInput("AuT weight arena length mismatch"));
        }
        // SAFETY: trusted versioned C ABI; Library stays alive until Drop frees owner.
        unsafe {
            let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
            crate::memory_ledger::fault::install(&library);
            let required = *library.get::<AudioRequiredFn>(b"cuteafd_qwen3_asr_audio_required\0")?;
            let create = *library.get::<AudioCreateFn>(b"cuteafd_qwen3_asr_audio_create\0")?;
            let upload = *library.get::<AudioUploadFn>(b"cuteafd_qwen3_asr_audio_upload_weights\0")?;
            let encode_fn = *library.get::<AudioEncodeFn>(b"cuteafd_qwen3_asr_audio_encode\0")?;
            let output_ptr_fn =
                *library.get::<AudioOutputPtrFn>(b"cuteafd_qwen3_asr_audio_output_ptr\0")?;
            let ledger_fn =
                *library.get::<AudioLedgerFn>(b"cuteafd_qwen3_asr_audio_get_ledger\0")?;

            let mut ledger = Qwen3AsrAudioLedger::default();
            check(required(spec, &mut ledger))?;
            if ledger.total_bytes()? > admitted_bytes {
                return Err(Qwen3AsrError::InvalidInput(
                    "AuT admission below native requirement",
                ));
            }
            let native_tags =
                super::media_backings::NativeTags::new(tags).map_err(Qwen3AsrError::Native)?;
            let mut owner = std::ptr::null_mut();
            let status = create(spec, device, admitted_bytes, &native_tags.raw(), &mut owner);
            let mut result = Self {
                library,
                owner,
                encode_fn,
                output_ptr_fn,
                ledger_fn,
                backings: Default::default(),
                external_backing: false,
                va_bound: true,
                device,
                max_samples: spec.max_samples as usize,
                _thread: PhantomData,
            };
            match super::media_backings::MediaBackings::created(
                &result.library,
                "cuteafd_qwen3_asr_audio",
                status,
                result.owner,
                device,
                tags,
            ) {
                Ok(backings) => result.backings = backings,
                Err((status, backings)) => {
                    result.backings = backings;
                    return Err(Qwen3AsrError::Native(status));
                }
            }
            check(upload(result.owner, weights.as_ptr(), weights.len() as u64))?;
            Ok(result)
        }
    }

    /// Track 5 Elastic VMM Phase 1: create a cold external AuT owner that precomputes CPU
    /// constants, creates the stream, and pre-warms cuBLAS + `cufftSetAutoAllocation(0)` cuFFT
    /// plan BEFORE primary baseline sampling (`0 B` sidecar weight/workspace arenas).
    ///
    /// # Safety
    /// Must run on the dedicated ASR worker OS thread that later invokes `bind_external_va`
    /// and inference.
    pub unsafe fn open_external_cold(
        path: &Path,
        spec: &Qwen3AsrAudioSpec,
        device: i32,
    ) -> Result<Self, Qwen3AsrError> {
        let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
        crate::memory_ledger::fault::install(&library);
        let create_cold = *library
            .get::<AudioCreateExternalColdFn>(b"cuteafd_qwen3_asr_audio_create_external_cold\0")?;
        let encode_fn = *library.get::<AudioEncodeFn>(b"cuteafd_qwen3_asr_audio_encode\0")?;
        let output_ptr_fn =
            *library.get::<AudioOutputPtrFn>(b"cuteafd_qwen3_asr_audio_output_ptr\0")?;
        let ledger_fn = *library.get::<AudioLedgerFn>(b"cuteafd_qwen3_asr_audio_get_ledger\0")?;
        let mut owner = std::ptr::null_mut();
        check(create_cold(spec, device, &mut owner))?;
        if owner.is_null() {
            return Err(Qwen3AsrError::InvalidInput(
                "cuteafd_qwen3_asr_audio_create_external_cold returned null owner",
            ));
        }
        Ok(Self {
            library,
            owner,
            encode_fn,
            output_ptr_fn,
            ledger_fn,
            backings: Default::default(),
            external_backing: true,
            va_bound: false,
            device,
            max_samples: spec.max_samples as usize,
            _thread: PhantomData,
        })
    }

    /// Track 5 Elastic VMM Phase 2: bind invariant `weights_va` / `workspace_va` slices onto
    /// an already-prewarmed cold AuT owner (`0 B` GPU allocations, zero GPU dereferences).
    ///
    /// # Safety
    /// `weights_va` and `workspace_va` must remain valid, 256-byte aligned CUDA virtual
    /// addresses on `self.device` for the lifetime of this owner. Before calling
    /// [`reinit_external`] or `encode_to_device`, the caller must physically back the VMM slabs
    /// behind these VAs, keep them mapped through the bounded stream fence (and all subsequent
    /// kernel launches), and guard launches and unmaps via the slot's `LaunchGate`.
    pub unsafe fn bind_external_va(
        &mut self,
        weights_va: *mut c_void,
        weights_bytes: u64,
        workspace_va: *mut c_void,
        workspace_bytes: u64,
    ) -> Result<(), Qwen3AsrError> {
        validate_asr_external_bind(self.external_backing, self.va_bound)?;
        let bind_fn = *self
            .library
            .get::<AudioBindExternalVaFn>(b"cuteafd_qwen3_asr_audio_bind_external_va\0")?;
        check(bind_fn(
            self.owner,
            weights_va,
            weights_bytes,
            workspace_va,
            workspace_bytes,
        ))?;
        self.va_bound = true;
        Ok(())
    }

    /// Track 5 Elastic VMM: bind AuT encoder onto pre-reserved invariant external VAs
    /// (`weights_va`, `workspace_va` inside `sidecar_va`) with ZERO GPU allocations and
    /// ZERO GPU dereferences while `Cold`.
    ///
    /// # Safety
    /// `weights_va` and `workspace_va` must remain valid, 256-byte aligned CUDA virtual
    /// addresses on `device` for the lifetime of this owner. Before calling [`reinit_external`],
    /// the caller must physically back the VMM slabs behind these VAs and keep them mapped
    /// through the bounded stream fence (and through every `encode_to_device` launch, guarded
    /// by the slot's `LaunchGate` with weights uploaded and `reinit_external()` completed).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_external(
        path: &Path,
        spec: &Qwen3AsrAudioSpec,
        device: i32,
        weights_va: *mut c_void,
        weights_bytes: u64,
        workspace_va: *mut c_void,
        workspace_bytes: u64,
    ) -> Result<Self, Qwen3AsrError> {
        let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
        crate::memory_ledger::fault::install(&library);
        let create_ext =
            *library.get::<AudioCreateExternalFn>(b"cuteafd_qwen3_asr_audio_create_external\0")?;
        let encode_fn = *library.get::<AudioEncodeFn>(b"cuteafd_qwen3_asr_audio_encode\0")?;
        let output_ptr_fn =
            *library.get::<AudioOutputPtrFn>(b"cuteafd_qwen3_asr_audio_output_ptr\0")?;
        let ledger_fn = *library.get::<AudioLedgerFn>(b"cuteafd_qwen3_asr_audio_get_ledger\0")?;
        let mut owner = std::ptr::null_mut();
        check(create_ext(
            spec,
            device,
            weights_va,
            weights_bytes,
            workspace_va,
            workspace_bytes,
            &mut owner,
        ))?;
        if owner.is_null() {
            return Err(Qwen3AsrError::InvalidInput(
                "cuteafd_qwen3_asr_audio_create_external returned null owner",
            ));
        }
        Ok(Self {
            library,
            owner,
            encode_fn,
            output_ptr_fn,
            ledger_fn,
            backings: Default::default(),
            external_backing: true,
            va_bound: true,
            device,
            max_samples: spec.max_samples as usize,
            _thread: PhantomData,
        })
    }

    pub fn stream(&self) -> Result<*mut c_void, Qwen3AsrError> {
        // SAFETY: live thread-confined owner.
        unsafe {
            let f = *self
                .library
                .get::<AudioStreamFn>(b"cuteafd_qwen3_asr_audio_stream\0")?;
            let mut stream = std::ptr::null_mut();
            check(f(self.owner, &mut stream))?;
            Ok(stream)
        }
    }

    pub fn invalidate_external(&mut self) -> Result<(), Qwen3AsrError> {
        validate_asr_external_invalidate(self.external_backing)?;
        // SAFETY: live external-backed owner.
        unsafe {
            let f = *self
                .library
                .get::<AudioExternalOpFn>(b"cuteafd_qwen3_asr_audio_invalidate_external\0")?;
            check(f(self.owner))
        }
    }

    /// Re-bind cuBLAS/cuFFT workspace and re-upload constant tables onto bound external VAs
    /// after wake H2D staging. Relies on the `unsafe` external-VA contract from
    /// [`bind_external_va`] / [`open_external`]: VMM slabs must already be physically backed,
    /// remain mapped through the caller's bounded stream fence, and be serialized against
    /// eviction via `LaunchGate`.
    pub fn reinit_external(&mut self) -> Result<(), Qwen3AsrError> {
        validate_asr_external_reinit(self.external_backing, self.va_bound)?;
        // SAFETY: live bound external-backed owner with mapped slabs under LaunchGate(Waking).
        unsafe {
            let f = *self
                .library
                .get::<AudioExternalOpFn>(b"cuteafd_qwen3_asr_audio_reinit_external\0")?;
            check(f(self.owner))
        }
    }

    pub fn ledger(&self) -> Result<Qwen3AsrAudioLedger, Qwen3AsrError> {
        let mut out = Qwen3AsrAudioLedger::default();
        // SAFETY: live thread-confined owner.
        unsafe {
            check((self.ledger_fn)(self.owner, &mut out))?;
        }
        Ok(out)
    }

    /// Encode 16 kHz mono finite f32 PCM onto device (`aut_out` BF16 `[T_out, 1024]`),
    /// returning a lifetime-bound [`EncodedAudio`] handle tied to this encoder.
    pub fn encode_to_device(
        &mut self,
        pcm_16k: &[f32],
    ) -> Result<EncodedAudio<'_>, Qwen3AsrError> {
        if pcm_16k.len() < QWEN3_ASR_MIN_SAMPLES as usize || pcm_16k.len() > self.max_samples {
            return Err(Qwen3AsrError::InvalidInput(
                "AuT PCM length out of 160..=max_samples bounds",
            ));
        }
        let mel_frames = mel_frames_for_samples(pcm_16k.len());
        let tokens = output_tokens_for_mel_frames(mel_frames);
        // SAFETY: live owner, bounded PCM slice, null host_out keeps output on device.
        unsafe {
            check((self.encode_fn)(
                self.owner,
                pcm_16k.as_ptr(),
                pcm_16k.len() as u32,
                std::ptr::null_mut(),
                0,
                None,
                std::ptr::null_mut(),
            ))?;
            let mut ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            check((self.output_ptr_fn)(self.owner, &mut ptr, &mut stream))?;
            Ok(EncodedAudio {
                _owner: self,
                device_ptr: ptr,
                stream,
                token_count: tokens,
                device: self.device,
            })
        }
    }
}

impl Drop for NativeQwen3AsrAudio {
    fn drop(&mut self) {
        if !self.owner.is_null() {
            // SAFETY: exclusive thread-confined owner, destroyed once.
            unsafe {
                if self.external_backing {
                    if let Ok(destroy) = self
                        .library
                        .get::<AudioDestroyFn>(b"cuteafd_qwen3_asr_audio_destroy\0")
                    {
                        let _ = destroy(self.owner);
                    }
                } else {
                    let _ = self
                        .backings
                        .destroy(&self.library, "cuteafd_qwen3_asr_audio", self.owner);
                }
            }
            self.owner = std::ptr::null_mut();
        }
    }
}

#[repr(C)]
struct RawDecoderTags {
    weight_kind: u32,
    weight_owner: *const c_char,
    kv_kind: u32,
    kv_owner: *const c_char,
    workspace_kind: u32,
    workspace_owner: *const c_char,
}

#[repr(C)]
#[derive(Default)]
struct RawDecoderBackings {
    weights: *mut c_void,
    weight_bytes: u64,
    kv: *mut c_void,
    kv_bytes: u64,
    workspace: *mut c_void,
    workspace_bytes: u64,
}

const DEC_RELEASED_WEIGHTS: u32 = 1;
const DEC_RELEASED_KV: u32 = 2;
const DEC_RELEASED_WORKSPACE: u32 = 4;

type DecRequiredFn =
    unsafe extern "C" fn(*const Qwen3AsrDecoderSpec, *mut Qwen3AsrDecoderLedger) -> i32;
type DecCreateFn = unsafe extern "C" fn(
    *const Qwen3AsrDecoderSpec,
    i32,
    u64,
    *const RawDecoderTags,
    *mut *mut c_void,
) -> i32;
type DecCreateExternalFn = unsafe extern "C" fn(
    *const Qwen3AsrDecoderSpec,
    i32,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut *mut c_void,
) -> i32;
type DecStreamFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type DecExternalOpFn = unsafe extern "C" fn(*mut c_void) -> i32;
type DecDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type DecUploadFn = unsafe extern "C" fn(*mut c_void, *const u8, u64) -> i32;
type DecPrefillFn = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    u32,
    u32,
    *const u16,
    u32,
    *mut c_void,
    *const i32,
    u32,
    *mut u32,
    *mut f32,
) -> i32;
type DecPrefillChunkFn = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    u32,
    u32,
    u32,
    *const u16,
    u32,
    u32,
    *mut c_void,
    *const i32,
    u32,
    u32,
    *mut u32,
    *mut f32,
) -> i32;
type DecDecodeBatchFn = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    *const i32,
    *const i32,
    u32,
    u32,
    *mut u32,
    *mut f32,
) -> i32;
type DecCreateExternalColdFn =
    unsafe extern "C" fn(*const Qwen3AsrDecoderSpec, i32, *mut *mut c_void) -> i32;
type DecBindExternalVaFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
    *mut c_void,
    u64,
) -> i32;
type DecLedgerFn = unsafe extern "C" fn(*mut c_void, *mut Qwen3AsrDecoderLedger) -> i32;
type DecGetBackingsFn = unsafe extern "C" fn(*mut c_void, *mut RawDecoderBackings) -> i32;
type DecDestroyBackingsFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;

#[derive(Default)]
struct DecoderBackings {
    weights: usize,
    kv: usize,
    workspace: usize,
}

/// Thread-confined native CUDA owner for Qwen3-ASR-0.6B's BF16 text decoder + paged KV cache.
pub struct NativeQwen3AsrDecoder {
    library: Arc<Library>,
    owner: *mut c_void,
    prefill_fn: DecPrefillFn,
    prefill_chunk_fn: DecPrefillChunkFn,
    decode_batch_fn: DecDecodeBatchFn,
    ledger_fn: DecLedgerFn,
    backings: DecoderBackings,
    external_backing: bool,
    va_bound: bool,
    device: i32,
    pool_tokens: usize,
    _thread: PhantomData<Rc<()>>,
}

impl NativeQwen3AsrDecoder {
    pub fn required(
        path: &Path,
        spec: &Qwen3AsrDecoderSpec,
    ) -> Result<Qwen3AsrDecoderLedger, Qwen3AsrError> {
        // SAFETY: versioned native ABI; pure layout calculation without CUDA allocation.
        unsafe {
            let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
            crate::memory_ledger::fault::install(&library);
            let required =
                library.get::<DecRequiredFn>(b"cuteafd_qwen3_asr_decoder_required\0")?;
            let mut ledger = Qwen3AsrDecoderLedger::default();
            check(required(spec, &mut ledger))?;
            ledger.total_bytes()?;
            Ok(ledger)
        }
    }

    pub fn load(
        path: &Path,
        spec: &Qwen3AsrDecoderSpec,
        device: i32,
        admitted_bytes: u64,
        weights: &[u8],
    ) -> Result<Self, Qwen3AsrError> {
        if weights.len() as u64 != spec.weight_bytes {
            return Err(Qwen3AsrError::InvalidInput(
                "decoder weight arena length mismatch",
            ));
        }
        let weight_tag = Tag::new(MemoryKind::Weights, "sidecar/qwen3-asr/weights");
        let kv_tag = Tag::new(MemoryKind::Kv, "sidecar/qwen3-asr/kv");
        let work_tag = Tag::new(MemoryKind::Workspace, "sidecar/qwen3-asr/workspace");
        let c_w = CString::new(weight_tag.owner).map_err(|_| Qwen3AsrError::InvalidInput("tag"))?;
        let c_kv = CString::new(kv_tag.owner).map_err(|_| Qwen3AsrError::InvalidInput("tag"))?;
        let c_wk = CString::new(work_tag.owner).map_err(|_| Qwen3AsrError::InvalidInput("tag"))?;
        let raw_tags = RawDecoderTags {
            weight_kind: weight_tag.kind.as_raw(),
            weight_owner: c_w.as_ptr(),
            kv_kind: kv_tag.kind.as_raw(),
            kv_owner: c_kv.as_ptr(),
            workspace_kind: work_tag.kind.as_raw(),
            workspace_owner: c_wk.as_ptr(),
        };

        // SAFETY: versioned C ABI; Library outlives owner and Drop retires every freed backing.
        unsafe {
            let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
            crate::memory_ledger::fault::install(&library);
            let required =
                *library.get::<DecRequiredFn>(b"cuteafd_qwen3_asr_decoder_required\0")?;
            let create = *library.get::<DecCreateFn>(b"cuteafd_qwen3_asr_decoder_create\0")?;
            let upload =
                *library.get::<DecUploadFn>(b"cuteafd_qwen3_asr_decoder_upload_weights\0")?;
            let prefill_fn =
                *library.get::<DecPrefillFn>(b"cuteafd_qwen3_asr_decoder_prefill\0")?;
            let prefill_chunk_fn =
                *library.get::<DecPrefillChunkFn>(b"cuteafd_qwen3_asr_decoder_prefill_chunk\0")?;
            let decode_batch_fn =
                *library.get::<DecDecodeBatchFn>(b"cuteafd_qwen3_asr_decoder_decode_batch\0")?;
            let ledger_fn =
                *library.get::<DecLedgerFn>(b"cuteafd_qwen3_asr_decoder_get_ledger\0")?;
            let get_backings =
                *library.get::<DecGetBackingsFn>(b"cuteafd_qwen3_asr_decoder_get_backings\0")?;

            let mut ledger = Qwen3AsrDecoderLedger::default();
            check(required(spec, &mut ledger))?;
            if ledger.total_bytes()? > admitted_bytes {
                return Err(Qwen3AsrError::InvalidInput(
                    "decoder admission below native requirement",
                ));
            }
            let mut owner = std::ptr::null_mut();
            let status = create(spec, device, admitted_bytes, &raw_tags, &mut owner);
            let mut result = Self {
                library,
                owner,
                prefill_fn,
                prefill_chunk_fn,
                decode_batch_fn,
                ledger_fn,
                backings: DecoderBackings::default(),
                external_backing: false,
                va_bound: true,
                device,
                pool_tokens: spec.pool_tokens as usize,
                _thread: PhantomData,
            };
            if !result.owner.is_null() {
                let mut raw = RawDecoderBackings::default();
                if get_backings(result.owner, &mut raw) == 0 {
                    let w = raw.weights as usize;
                    let kv = raw.kv as usize;
                    let wk = raw.workspace as usize;
                    memory_ledger::record_tagged(
                        Space::Device,
                        device,
                        w,
                        raw.weight_bytes as usize,
                        weight_tag,
                    );
                    memory_ledger::record_tagged(
                        Space::Device,
                        device,
                        kv,
                        raw.kv_bytes as usize,
                        kv_tag,
                    );
                    memory_ledger::record_tagged(
                        Space::Device,
                        device,
                        wk,
                        raw.workspace_bytes as usize,
                        work_tag,
                    );
                    result.backings = DecoderBackings {
                        weights: w,
                        kv,
                        workspace: wk,
                    };
                }
            }
            check(status)?;
            check(upload(result.owner, weights.as_ptr(), weights.len() as u64))?;
            Ok(result)
        }
    }

    /// Track 5 Elastic VMM Phase 1: create a cold external decoder owner that creates stream/event
    /// and pre-warms the thread-local cuBLAS handle BEFORE primary baseline sampling (`0 B`
    /// sidecar weight/KV/workspace arenas).
    ///
    /// # Safety
    /// Must run on the dedicated ASR worker OS thread that later invokes `bind_external_va`
    /// and inference.
    pub unsafe fn open_external_cold(
        path: &Path,
        spec: &Qwen3AsrDecoderSpec,
        device: i32,
    ) -> Result<Self, Qwen3AsrError> {
        let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
        crate::memory_ledger::fault::install(&library);
        let create_cold = *library.get::<DecCreateExternalColdFn>(
            b"cuteafd_qwen3_asr_decoder_create_external_cold\0",
        )?;
        let prefill_fn = *library.get::<DecPrefillFn>(b"cuteafd_qwen3_asr_decoder_prefill\0")?;
        let prefill_chunk_fn =
            *library.get::<DecPrefillChunkFn>(b"cuteafd_qwen3_asr_decoder_prefill_chunk\0")?;
        let decode_batch_fn =
            *library.get::<DecDecodeBatchFn>(b"cuteafd_qwen3_asr_decoder_decode_batch\0")?;
        let ledger_fn =
            *library.get::<DecLedgerFn>(b"cuteafd_qwen3_asr_decoder_get_ledger\0")?;
        let mut owner = std::ptr::null_mut();
        check(create_cold(spec, device, &mut owner))?;
        if owner.is_null() {
            return Err(Qwen3AsrError::InvalidInput(
                "cuteafd_qwen3_asr_decoder_create_external_cold returned null owner",
            ));
        }
        Ok(Self {
            library,
            owner,
            prefill_fn,
            prefill_chunk_fn,
            decode_batch_fn,
            ledger_fn,
            backings: DecoderBackings::default(),
            external_backing: true,
            va_bound: false,
            device,
            pool_tokens: spec.pool_tokens as usize,
            _thread: PhantomData,
        })
    }

    /// Track 5 Elastic VMM Phase 2: bind invariant `weights_va`/`kv_va`/`workspace_va` slices
    /// onto an already-prewarmed cold decoder owner (`0 B` GPU allocations).
    ///
    /// # Safety
    /// All three VAs must remain valid, 256-byte aligned CUDA virtual addresses on `self.device`
    /// for the lifetime of this owner. Before calling [`reinit_external`] or any inference
    /// method, the caller must physically back the VMM slabs behind these VAs, keep them mapped
    /// through the bounded stream fence (and all subsequent kernel launches), and guard launches
    /// and unmaps via the slot's `LaunchGate`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bind_external_va(
        &mut self,
        weights_va: *mut c_void,
        weights_bytes: u64,
        kv_va: *mut c_void,
        kv_bytes: u64,
        workspace_va: *mut c_void,
        workspace_bytes: u64,
    ) -> Result<(), Qwen3AsrError> {
        validate_asr_external_bind(self.external_backing, self.va_bound)?;
        let bind_fn = *self
            .library
            .get::<DecBindExternalVaFn>(b"cuteafd_qwen3_asr_decoder_bind_external_va\0")?;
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

    /// Track 5 Elastic VMM: bind Qwen3-ASR decoder onto pre-reserved invariant external VAs
    /// (`weights_va`, `kv_va`, `workspace_va` inside `sidecar_va`) with ZERO GPU allocations and
    /// ZERO GPU dereferences while `Cold`.
    ///
    /// # Safety
    /// All three VAs must remain valid, 256-byte aligned CUDA virtual addresses on `device` for
    /// the lifetime of this owner. Before calling [`reinit_external`], the caller must
    /// physically back the VMM slabs behind these VAs and keep them mapped through the bounded
    /// stream fence (and through every `prefill`, `prefill_chunk`, and `decode_one` launch,
    /// guarded by the slot's `LaunchGate` with weights uploaded and `reinit_external()`
    /// completed).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_external(
        path: &Path,
        spec: &Qwen3AsrDecoderSpec,
        device: i32,
        weights_va: *mut c_void,
        weights_bytes: u64,
        kv_va: *mut c_void,
        kv_bytes: u64,
        workspace_va: *mut c_void,
        workspace_bytes: u64,
    ) -> Result<Self, Qwen3AsrError> {
        let library = Arc::new(Library::new(crate::host_isa::native_library(path))?);
        crate::memory_ledger::fault::install(&library);
        let create_ext =
            *library.get::<DecCreateExternalFn>(b"cuteafd_qwen3_asr_decoder_create_external\0")?;
        let prefill_fn = *library.get::<DecPrefillFn>(b"cuteafd_qwen3_asr_decoder_prefill\0")?;
        let prefill_chunk_fn =
            *library.get::<DecPrefillChunkFn>(b"cuteafd_qwen3_asr_decoder_prefill_chunk\0")?;
        let decode_batch_fn =
            *library.get::<DecDecodeBatchFn>(b"cuteafd_qwen3_asr_decoder_decode_batch\0")?;
        let ledger_fn =
            *library.get::<DecLedgerFn>(b"cuteafd_qwen3_asr_decoder_get_ledger\0")?;
        let mut owner = std::ptr::null_mut();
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
            return Err(Qwen3AsrError::InvalidInput(
                "cuteafd_qwen3_asr_decoder_create_external returned null owner",
            ));
        }
        Ok(Self {
            library,
            owner,
            prefill_fn,
            prefill_chunk_fn,
            decode_batch_fn,
            ledger_fn,
            backings: DecoderBackings::default(),
            external_backing: true,
            va_bound: true,
            device,
            pool_tokens: spec.pool_tokens as usize,
            _thread: PhantomData,
        })
    }

    pub fn stream(&self) -> Result<*mut c_void, Qwen3AsrError> {
        // SAFETY: live thread-confined owner.
        unsafe {
            let f = *self
                .library
                .get::<DecStreamFn>(b"cuteafd_qwen3_asr_decoder_stream\0")?;
            let mut stream = std::ptr::null_mut();
            check(f(self.owner, &mut stream))?;
            Ok(stream)
        }
    }

    pub fn invalidate_external(&mut self) -> Result<(), Qwen3AsrError> {
        validate_asr_external_invalidate(self.external_backing)?;
        // SAFETY: live external-backed owner.
        unsafe {
            let f = *self
                .library
                .get::<DecExternalOpFn>(b"cuteafd_qwen3_asr_decoder_invalidate_external\0")?;
            check(f(self.owner))
        }
    }

    /// Re-bind cuBLAS workspace and zero KV/workspace arenas on bound external VAs after wake
    /// H2D staging. Relies on the `unsafe` external-VA contract from [`bind_external_va`] /
    /// [`open_external`]: VMM slabs must already be physically backed, remain mapped through
    /// the caller's bounded stream fence, and be serialized against eviction via `LaunchGate`.
    pub fn reinit_external(&mut self) -> Result<(), Qwen3AsrError> {
        validate_asr_external_reinit(self.external_backing, self.va_bound)?;
        // SAFETY: live bound external-backed owner with mapped slabs under LaunchGate(Waking).
        unsafe {
            let f = *self
                .library
                .get::<DecExternalOpFn>(b"cuteafd_qwen3_asr_decoder_reinit_external\0")?;
            check(f(self.owner))
        }
    }

    pub fn ledger(&self) -> Result<Qwen3AsrDecoderLedger, Qwen3AsrError> {
        let mut out = Qwen3AsrDecoderLedger::default();
        // SAFETY: live thread-confined owner.
        unsafe {
            check((self.ledger_fn)(self.owner, &mut out))?;
        }
        Ok(out)
    }

    /// Raw device backing for the paged BF16 KV cache (`[28 * 2, max_pages, 8, 64, 128]`),
    /// used by GPU equivalence tests to verify written KV cache contents via `copy_d2h_quiescent`.
    pub fn kv_device_buffer(&self) -> Result<crate::CuteafdDeviceBuffer, Qwen3AsrError> {
        let ledger = self.ledger()?;
        if self.backings.kv == 0 || ledger.kv == 0 {
            return Err(Qwen3AsrError::InvalidInput("decoder KV backing unavailable"));
        }
        Ok(crate::CuteafdDeviceBuffer {
            ptr: self.backings.kv as *mut c_void,
            bytes: ledger.kv as usize,
            device_id: self.device,
            flags: 0,
        })
    }

    /// Prefill prompt tokens with optional lifetime-bound device-resident BF16 `audio`
    /// embeddings injected into `<|audio_pad|>` slots. Returns greedy argmax token ID and
    /// optionally fills `logits_out` (must have len `QWEN3_ASR_DEC_VOCAB` when `Some`).
    pub fn prefill(
        &mut self,
        token_ids: &[u32],
        audio_pad_token_id: u32,
        audio: Option<&EncodedAudio<'_>>,
        page_table: &[i32],
        mut logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError> {
        if token_ids.is_empty() || token_ids.len() > self.pool_tokens {
            return Err(Qwen3AsrError::InvalidInput("prefill seq_len out of pool bounds"));
        }
        if let Some(logits) = logits_out.as_ref() {
            if logits.len() != QWEN3_ASR_DEC_VOCAB {
                return Err(Qwen3AsrError::InvalidInput("logits_out length mismatch"));
            }
        }
        let (device_audio_embeds, audio_token_count, audio_stream) = match audio {
            Some(encoded) => {
                if encoded.device != self.device {
                    return Err(Qwen3AsrError::InvalidInput(
                        "audio embeddings and decoder reside on different CUDA devices",
                    ));
                }
                (encoded.device_ptr, encoded.token_count, encoded.stream)
            }
            None => (std::ptr::null(), 0, std::ptr::null_mut()),
        };
        let mut next_token = 0u32;
        let logits_ptr = logits_out
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        // SAFETY: live owner, verified slice lengths; `EncodedAudio<'_>` borrows `NativeQwen3AsrAudio`
        // so `device_audio_embeds`, `audio_token_count`, `audio_stream`, and `device` are guaranteed valid.
        unsafe {
            check((self.prefill_fn)(
                self.owner,
                token_ids.as_ptr(),
                token_ids.len() as u32,
                audio_pad_token_id,
                device_audio_embeds,
                audio_token_count as u32,
                audio_stream,
                page_table.as_ptr(),
                page_table.len() as u32,
                &mut next_token,
                logits_ptr,
            ))?;
        }
        Ok(next_token)
    }

    /// Run one bounded prefill chunk (`1..=QWEN3_ASR_DEC_MAX_PREFILL_ROWS`) starting at
    /// `start_pos`, draining the CUDA stream before returning so 2-GPU TP2 callers can
    /// release/re-acquire `GpuTurn` and check cancellation cleanly between chunks.
    /// Returns `Ok(Some(next_token))` when `finalize == true`, else `Ok(None)`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunk(
        &mut self,
        chunk_token_ids: &[u32],
        start_pos: usize,
        audio_pad_token_id: u32,
        audio: Option<&EncodedAudio<'_>>,
        audio_offset: usize,
        page_table: &[i32],
        finalize: bool,
        mut logits_out: Option<&mut [f32]>,
    ) -> Result<Option<u32>, Qwen3AsrError> {
        if chunk_token_ids.is_empty()
            || chunk_token_ids.len() > QWEN3_ASR_DEC_MAX_PREFILL_ROWS
            || start_pos.saturating_add(chunk_token_ids.len()) > self.pool_tokens
        {
            return Err(Qwen3AsrError::InvalidInput(
                "prefill_chunk range out of bounds",
            ));
        }
        if let Some(logits) = logits_out.as_ref() {
            if !finalize || logits.len() != QWEN3_ASR_DEC_VOCAB {
                return Err(Qwen3AsrError::InvalidInput("logits_out length mismatch"));
            }
        }
        let (device_audio_embeds, audio_total_tokens, audio_stream) = match audio {
            Some(encoded) => {
                if encoded.device != self.device {
                    return Err(Qwen3AsrError::InvalidInput(
                        "audio embeddings and decoder reside on different CUDA devices",
                    ));
                }
                (encoded.device_ptr, encoded.token_count, encoded.stream)
            }
            None => (std::ptr::null(), 0, std::ptr::null_mut()),
        };
        let mut next_token = 0u32;
        let out_tok_ptr = if finalize {
            &mut next_token as *mut u32
        } else {
            std::ptr::null_mut()
        };
        let logits_ptr = logits_out
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
        // SAFETY: live owner, verified slice & pool bounds; `EncodedAudio<'_>` keeps
        // device embeddings alive across the synchronous chunk call.
        unsafe {
            check((self.prefill_chunk_fn)(
                self.owner,
                chunk_token_ids.as_ptr(),
                start_pos as u32,
                chunk_token_ids.len() as u32,
                audio_pad_token_id,
                device_audio_embeds,
                audio_offset as u32,
                audio_total_tokens as u32,
                audio_stream,
                page_table.as_ptr(),
                page_table.len() as u32,
                u32::from(finalize),
                out_tok_ptr,
                logits_ptr,
            ))?;
        }
        Ok(finalize.then_some(next_token))
    }

    /// Single-row decode step at `position` using `page_table`.
    pub fn decode_one(
        &mut self,
        token_id: u32,
        position: i32,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError> {
        let mut out = [0];
        self.decode_batch(&[token_id], &[position], page_table, &mut out, logits_out)?;
        Ok(out[0])
    }

    /// Decode one token per sequence. Tables are row-major, padded to a common
    /// stride. Callers must reserve disjoint writable KV pages for live rows.
    pub fn decode_batch(
        &mut self,
        token_ids: &[u32],
        positions: &[i32],
        page_tables: &[i32],
        out_tokens: &mut [u32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<(), Qwen3AsrError> {
        let rows = token_ids.len();
        if !(1..=QWEN3_ASR_DEC_MAX_DECODE_ROWS).contains(&rows)
            || positions.len() != rows
            || out_tokens.len() != rows
            || page_tables.is_empty()
            || page_tables.len() % rows != 0
            || page_tables.len() / rows > self.pool_tokens / QWEN3_ASR_DEC_PAGE_SIZE
        {
            return Err(Qwen3AsrError::InvalidInput("invalid decode batch shape"));
        }
        let stride = page_tables.len() / rows;
        if positions.iter().any(|&pos| pos < 0 || pos as usize / QWEN3_ASR_DEC_PAGE_SIZE >= stride) {
            return Err(Qwen3AsrError::InvalidInput("decode position outside row page table"));
        }
        if logits_out.as_ref().is_some_and(|s| s.len() != rows * QWEN3_ASR_DEC_VOCAB) {
            return Err(Qwen3AsrError::InvalidInput("logits_out length mismatch"));
        }
        // SAFETY: all extents and logical positions checked above. The native ABI
        // must validate every used physical page before launch and drain before return.
        unsafe {
            check((self.decode_batch_fn)(
                self.owner,
                token_ids.as_ptr(),
                positions.as_ptr(),
                page_tables.as_ptr(),
                rows as u32,
                stride as u32,
                out_tokens.as_mut_ptr(),
                logits_out.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
            ))
        }
    }
}

impl Drop for NativeQwen3AsrDecoder {
    fn drop(&mut self) {
        if !self.owner.is_null() {
            // SAFETY: exclusive thread-confined owner; detach ledger entries before cudaFree.
            unsafe {
                if self.external_backing {
                    if let Ok(destroy) = self
                        .library
                        .get::<DecDestroyFn>(b"cuteafd_qwen3_asr_decoder_destroy\0")
                    {
                        let _ = destroy(self.owner);
                    }
                } else if let Ok(destroy) = self
                    .library
                    .get::<DecDestroyBackingsFn>(b"cuteafd_qwen3_asr_decoder_destroy_backings\0")
                {
                    let pw = memory_ledger::begin_free(self.backings.weights);
                    let pkv = memory_ledger::begin_free(self.backings.kv);
                    let pwk = memory_ledger::begin_free(self.backings.workspace);
                    let mut released = 0u32;
                    let _ = destroy(self.owner, &mut released);
                    if released & DEC_RELEASED_WEIGHTS != 0 && self.backings.weights != 0 {
                        self.backings.weights = 0;
                        pw.commit();
                    } else {
                        pw.restore();
                    }
                    if released & DEC_RELEASED_KV != 0 && self.backings.kv != 0 {
                        self.backings.kv = 0;
                        pkv.commit();
                    } else {
                        pkv.restore();
                    }
                    if released & DEC_RELEASED_WORKSPACE != 0 && self.backings.workspace != 0 {
                        self.backings.workspace = 0;
                        pwk.commit();
                    } else {
                        pwk.restore();
                    }
                }
            }
            self.owner = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_t_out_formula_across_chunk_and_window_boundaries() {
        // Matches Python _get_feat_extract_output_lengths across every boundary
        // without falling into the Rust/C++ signed `-1 / 2 == 0` pitfall.
        let cases = [
            (0usize, 0usize),
            (1, 1),
            (2, 1),
            (8, 1),
            (9, 2),
            (99, 13),
            (100, 13),
            (101, 14),
            (799, 104),
            (800, 104),
            (801, 105),
            (3000, 390),
            (30000, 3900),
        ];
        for (mel_frames, expected) in cases {
            assert_eq!(
                output_tokens_for_mel_frames(mel_frames),
                expected,
                "mel_frames={mel_frames}"
            );
        }
        assert_eq!(mel_frames_for_samples(160), 1);
        assert_eq!(mel_frames_for_samples(480_000), 3000);
        assert_eq!(mel_frames_for_samples(4_800_000), 30_000);
    }

    #[test]
    fn exact_256b_aligned_weight_kv_and_workspace_arithmetic() {
        let audio_spec = build_audio_spec(QWEN3_ASR_MAX_SAMPLES);
        assert_eq!(audio_spec.weight_bytes % 256, 0);
        // Raw AuT weights = 372,752,384 B; 4 small conv2d tensors add 4 * 64 = 256 B alignment padding.
        assert_eq!(audio_spec.weight_bytes, 372_752_640);

        let dec_tied = build_decoder_spec(8192, true, 1e-6, 1e6);
        let dec_untied = build_decoder_spec(8192, false, 1e-6, 1e6);
        assert_eq!(dec_tied.embed_tokens_w, dec_tied.lm_head_w);
        assert_ne!(dec_untied.embed_tokens_w, dec_untied.lm_head_w);
        // Exact tied-weight savings = 151,936 * 1024 * 2 B = 311,164,928 B (296.75 MiB).
        assert_eq!(dec_untied.weight_bytes - dec_tied.weight_bytes, 311_164_928);
        assert_eq!(dec_tied.weight_bytes, 1_192_099_840);
        // Total tied weights = 372,752,640 + 1,192,099,840 = 1,564,852,480 B (~1,492.36 MiB).
        assert_eq!(audio_spec.weight_bytes + dec_tied.weight_bytes, 1_564_852_480);

        // Exact 8,192-token BF16 KV cache = 939,524,096 B (896.00 MiB exact).
        let dec_ledger = expected_decoder_ledger(&dec_tied);
        assert_eq!(dec_ledger.kv, 939_524_096);
        assert_eq!(dec_ledger.kv, 896 * 1024 * 1024);
        assert_eq!(dec_ledger.blas_workspace, 8 * 1024 * 1024);
        assert_eq!(dec_ledger.workspace_total % 256, 0);

        // Stage A/B/C slab peaks stay well under 48 MiB with exact aligned accounting.
        let audio_ledger = expected_audio_ledger(&audio_spec, 4 << 20);
        assert!(audio_ledger.stage_a_bytes < 48 * 1024 * 1024);
        assert!(audio_ledger.stage_b_bytes < 48 * 1024 * 1024);
        assert!(audio_ledger.stage_c_bytes < 48 * 1024 * 1024);
        assert_eq!(
            audio_ledger.aliased_slab_bytes,
            audio_ledger
                .stage_a_bytes
                .max(audio_ledger.stage_b_bytes)
                .max(audio_ledger.stage_c_bytes)
        );
        assert_eq!(
            audio_ledger.workspace_total,
            audio_ledger.persistent_scratch
                + audio_ledger.aliased_slab_bytes
                + audio_ledger.blas_workspace
                + audio_ledger.fft_workspace
        );
        assert_eq!(audio_ledger.workspace_total % 256, 0);
    }

    #[test]
    fn external_and_cold_asr_owners_reject_pre_bind_reinit_double_bind_and_static_external_ops() {
        assert!(matches!(
            validate_asr_external_bind(false, true),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_asr_external_reinit(false, true),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        assert!(matches!(
            validate_asr_external_invalidate(false),
            Err(Qwen3AsrError::InvalidInput(_))
        ));

        assert!(validate_asr_external_bind(true, false).is_ok());
        assert!(matches!(
            validate_asr_external_reinit(true, false),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        assert!(validate_asr_external_invalidate(true).is_ok());

        assert!(matches!(
            validate_asr_external_bind(true, true),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        assert!(validate_asr_external_reinit(true, true).is_ok());

        unsafe extern "C" fn stub_encode(
            _: *mut c_void,
            _: *const f32,
            _: u32,
            _: *mut u16,
            _: u64,
            _: Option<AudioObserver>,
            _: *mut c_void,
        ) -> i32 {
            panic!("encode FFI must not run in lifecycle guard test");
        }
        unsafe extern "C" fn stub_output_ptr(
            _: *mut c_void,
            _: *mut *const u16,
            _: *mut *mut c_void,
        ) -> i32 {
            panic!("output_ptr FFI must not run in lifecycle guard test");
        }
        unsafe extern "C" fn stub_audio_ledger(
            _: *mut c_void,
            _: *mut Qwen3AsrAudioLedger,
        ) -> i32 {
            0
        }
        unsafe extern "C" fn stub_prefill(
            _: *mut c_void,
            _: *const u32,
            _: u32,
            _: u32,
            _: *const u16,
            _: u32,
            _: *mut c_void,
            _: *const i32,
            _: u32,
            _: *mut u32,
            _: *mut f32,
        ) -> i32 {
            panic!("prefill FFI must not run in lifecycle guard test");
        }
        unsafe extern "C" fn stub_prefill_chunk(
            _: *mut c_void,
            _: *const u32,
            _: u32,
            _: u32,
            _: u32,
            _: *const u16,
            _: u32,
            _: u32,
            _: *mut c_void,
            _: *const i32,
            _: u32,
            _: u32,
            _: *mut u32,
            _: *mut f32,
        ) -> i32 {
            panic!("prefill_chunk FFI must not run in lifecycle guard test");
        }
        unsafe extern "C" fn stub_decode_batch(
            _: *mut c_void,
            _: *const u32,
            _: *const i32,
            _: *const i32,
            _: u32,
            _: u32,
            _: *mut u32,
            _: *mut f32,
        ) -> i32 {
            panic!("decode_batch FFI must not run in lifecycle guard test");
        }
        unsafe extern "C" fn stub_dec_ledger(
            _: *mut c_void,
            _: *mut Qwen3AsrDecoderLedger,
        ) -> i32 {
            0
        }

        let make_audio = |external_backing: bool, va_bound: bool| NativeQwen3AsrAudio {
            library: Arc::new(libloading::os::unix::Library::this().into()),
            owner: std::ptr::null_mut(),
            encode_fn: stub_encode,
            output_ptr_fn: stub_output_ptr,
            ledger_fn: stub_audio_ledger,
            backings: Default::default(),
            external_backing,
            va_bound,
            device: 0,
            max_samples: QWEN3_ASR_MAX_SAMPLES as usize,
            _thread: PhantomData,
        };
        let make_dec = |external_backing: bool, va_bound: bool| NativeQwen3AsrDecoder {
            library: Arc::new(libloading::os::unix::Library::this().into()),
            owner: std::ptr::null_mut(),
            prefill_fn: stub_prefill,
            prefill_chunk_fn: stub_prefill_chunk,
            decode_batch_fn: stub_decode_batch,
            ledger_fn: stub_dec_ledger,
            backings: DecoderBackings::default(),
            external_backing,
            va_bound,
            device: 0,
            pool_tokens: 8192,
            _thread: PhantomData,
        };

        let mut cold_audio = make_audio(true, false);
        assert!(matches!(
            cold_audio.reinit_external(),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        let mut bound_audio = make_audio(true, true);
        assert!(matches!(
            unsafe {
                bound_audio.bind_external_va(
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                )
            },
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        let mut static_audio = make_audio(false, true);
        assert!(matches!(
            static_audio.reinit_external(),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        assert!(matches!(
            static_audio.invalidate_external(),
            Err(Qwen3AsrError::InvalidInput(_))
        ));

        let mut cold_dec = make_dec(true, false);
        assert!(matches!(
            cold_dec.reinit_external(),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        let mut bound_dec = make_dec(true, true);
        assert!(matches!(
            unsafe {
                bound_dec.bind_external_va(
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                )
            },
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        let mut static_dec = make_dec(false, true);
        // Each malformed extent must fail in Rust before reaching the ABI stub.
        assert!(static_dec.decode_batch(&[], &[], &[], &mut [], None).is_err());
        assert!(static_dec.decode_batch(&[1; 2], &[0, -1], &[0; 2], &mut [0; 2], None).is_err());
        assert!(static_dec.decode_batch(&[1; 2], &[0, 64], &[0; 2], &mut [0; 2], None).is_err());
        assert!(static_dec.decode_one(1, 8192, &[0; 128], None).is_err());
        assert!(static_dec.decode_batch(&[1; 5], &[0; 5], &[0; 5], &mut [0; 5], None).is_err());
        assert!(static_dec.decode_batch(&[1; 2], &[0], &[0; 2], &mut [0; 2], None).is_err());
        assert!(static_dec.decode_batch(&[1; 2], &[0; 2], &[0; 3], &mut [0; 2], None).is_err());
        assert!(static_dec.decode_batch(&[1; 2], &[0; 2], &[0; 2], &mut [0], None).is_err());
        assert!(static_dec.decode_batch(&[1; 2], &[0; 2], &[0; 2], &mut [0; 2], Some(&mut [0.0])).is_err());
        assert!(matches!(
            static_dec.reinit_external(),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
        assert!(matches!(
            static_dec.invalidate_external(),
            Err(Qwen3AsrError::InvalidInput(_))
        ));
    }

    #[test]
    #[ignore = "requires native CUDA library (set CUTEAFD_NATIVE_LIB)"]
    fn native_required_ledgers_match_rust_layout_mirrors() {
        let lib_path = std::env::var_os("CUTEAFD_NATIVE_LIB")
            .map(std::path::PathBuf::from)
            .expect("set CUTEAFD_NATIVE_LIB to libcuteafd_native.so");

        for max_samples in [480_000u32, QWEN3_ASR_MAX_SAMPLES] {
            let audio_spec = build_audio_spec(max_samples);
            let native_audio = NativeQwen3AsrAudio::required(&lib_path, &audio_spec)
                .expect("cuteafd_qwen3_asr_audio_required failed");
            let mirrored_audio = expected_audio_ledger(&audio_spec, native_audio.fft_workspace);
            assert_eq!(
                native_audio, mirrored_audio,
                "audio ledger drift for max_samples={max_samples}"
            );
        }

        for (pool_tokens, tied) in [(4096u32, true), (8192, true), (8192, false)] {
            let dec_spec = build_decoder_spec(pool_tokens, tied, 1e-6, 1e6);
            let native_dec = NativeQwen3AsrDecoder::required(&lib_path, &dec_spec)
                .expect("cuteafd_qwen3_asr_decoder_required failed");
            let mirrored_dec = expected_decoder_ledger(&dec_spec);
            assert_eq!(
                native_dec, mirrored_dec,
                "decoder ledger drift for pool_tokens={pool_tokens} tied={tied}"
            );
        }
    }
}
