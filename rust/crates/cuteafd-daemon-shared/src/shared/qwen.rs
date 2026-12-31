//! Owner-local recurrent state, prefix marks, and exact verify replay/commit
//! for hybrid GDN (`rank = 1`, Qwen4/Qwen3.5) and rank-`H` Householder GDP
//! (`rank = 3`, NemoChonk) families.
pub mod weights;
pub mod scheduler;
pub mod packed_check;
use crate::shared::memory::device::{Allocation, Device};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::programs::{ProgramSpec, Programs, Scalar};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_io::{qwen::GdnGeometry, qwen::HybridAttention};
use std::{ffi::c_void, rc::Rc};
use crate::shared::memory::Tag;

pub enum Encoder {
    Local(crate::shared::vision::local::LocalEncoder),
    Remote(crate::shared::vision::remote::RemoteEncoder),
    Split { image: Box<Encoder>, audio: Box<Encoder> },
    #[cfg(any(test, feature = "test-support"))]
    Fixture(cuteafd_engine::media::FakeEncoder, std::sync::Arc<std::sync::atomic::AtomicBool>),
    Off,
}
impl Encoder {
    pub fn split(image: Self, audio: Self) -> Self {
        Self::Split { image: Box::new(image), audio: Box::new(audio) }
    }
    pub fn health_handle_for(&self, audio_job: bool) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        match self {
            Self::Remote(client) => Some(client.health_handle()), Self::Local(client) => Some(client.health_handle()),
            Self::Split { image, audio } => if audio_job { audio } else { image }.health_handle_for(audio_job),
            #[cfg(any(test, feature = "test-support"))]
            Self::Fixture(_, health) => Some(health.clone()),
            Self::Off => None,
        }
    }
    pub fn available_for(&self, audio_job: bool) -> bool {
        match self {
            Self::Remote(client) => client.healthy(), Self::Local(client) => client.healthy(),
            Self::Split { image, audio } => if audio_job { audio } else { image }.available_for(audio_job),
            #[cfg(any(test, feature = "test-support"))]
            Self::Fixture(_, health) => health.load(std::sync::atomic::Ordering::Acquire),
            Self::Off => false,
        }
    }
}
impl Encoder {
    pub fn health_handle(&self) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        self.health_handle_for(false).or_else(|| self.health_handle_for(true))
    }
    pub fn available(&self) -> bool { self.available_for(false) || self.available_for(true) }
}
impl cuteafd_engine::media::EncoderClient for Encoder {
    fn submit(&mut self, job: cuteafd_engine::media::EncodeJob) -> std::result::Result<cuteafd_engine::media::EncoderTicket, cuteafd_engine::media::MediaError> {
        use cuteafd_engine::media::MediaError;
        match self {
            Self::Local(client) => client.submit(job), Self::Remote(client) => client.submit(job),
            Self::Split { image, audio } => {
                let is_audio = job.key.is_audio();
                let owner = if is_audio { audio } else { image };
                let ticket = owner.submit(job)?;
                // Each owner starts at ticket zero. Reserve the low bit for modality.
                match ticket.0.checked_mul(2).and_then(|id| id.checked_add(u64::from(is_audio))) {
                    Some(id) => Ok(cuteafd_engine::media::EncoderTicket(id)),
                    None => { owner.cancel(ticket); Err(MediaError::QueueFull) },
                }
            },
            #[cfg(any(test, feature = "test-support"))]
            Self::Fixture(client, _) => client.submit(job),
            Self::Off => Err(MediaError::Encoder("encoder not loaded".into())),
        }
    }
    fn poll(&mut self, ticket: cuteafd_engine::media::EncoderTicket) -> Option<std::result::Result<cuteafd_engine::media::EncodeOutput, cuteafd_engine::media::MediaError>> {
        match self {
            Self::Local(client) => client.poll(ticket), Self::Remote(client) => client.poll(ticket),
            Self::Split { image, audio } => if ticket.0 & 1 == 1 { audio } else { image }
                .poll(cuteafd_engine::media::EncoderTicket(ticket.0 / 2)),
            #[cfg(any(test, feature = "test-support"))]
            Self::Fixture(client, _) => client.poll(ticket),
            Self::Off => None,
        }
    }
    fn cancel(&mut self, ticket: cuteafd_engine::media::EncoderTicket) {
        match self {
            Self::Local(client) => client.cancel(ticket), Self::Remote(client) => client.cancel(ticket),
            Self::Split { image, audio } => if ticket.0 & 1 == 1 { audio } else { image }
                .cancel(cuteafd_engine::media::EncoderTicket(ticket.0 / 2)),
            #[cfg(any(test, feature = "test-support"))]
            Self::Fixture(client, _) => client.cancel(ticket),
            Self::Off => (),
        }
    }
}
impl Encoder {
    pub fn gpu_turn(&self) -> Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>> {
        match self {
            Self::Local(client) => client.gpu_turn(),
            Self::Split { image, audio } => image.gpu_turn().or_else(|| audio.gpu_turn()),
            _ => None,
        }
    }
}

impl scheduler::Encoder for Encoder {
    fn video_burst_encoder(&mut self) -> Option<&mut crate::shared::vision::local::LocalEncoder> {
        match self {
            Self::Local(client) if client.video_burst => Some(client),
            _ => None,
        }
    }
    fn available(&self) -> bool { self.available() }
    fn gpu_turn(&self) -> Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>> { self.gpu_turn() }
}

type Dev<'a> = Rc<Allocation<'a>>;

/// Default rows recorded by the shared GDN/GDP replay ABI in the fork.
pub const REPLAY_ROWS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerStateHome {
    pub owner: usize,
    pub gdn_ordinal: Option<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LayerStateMap {
    pub layers: Vec<LayerStateHome>,
    pub gdn_layers: Vec<usize>,
}

impl LayerStateMap {
    /// Build a layer-to-owner state map from Qwen [`HybridAttention`] tags.
    pub fn new(kinds: &[HybridAttention], owners: &[usize], devices: usize) -> Result<Self> {
        let is_recurrent: Vec<bool> = kinds.iter().map(|&kind| kind == HybridAttention::Gdn).collect();
        Self::from_recurrent(&is_recurrent, owners, devices)
    }

    /// Build a layer-to-owner state map from any hybrid family's per-layer
    /// recurrent flag (`true` for GDN/GDP layers, `false` for full/DSA layers).
    pub fn from_recurrent(is_recurrent: &[bool], owners: &[usize], devices: usize) -> Result<Self> {
        ensure!(
            devices > 0 && is_recurrent.len() == owners.len(),
            "invalid recurrent layer ownership map"
        );
        let mut gdn_layers = vec![0; devices];
        let mut layers = Vec::with_capacity(is_recurrent.len());
        for (&recurrent, &owner) in is_recurrent.iter().zip(owners) {
            ensure!(owner < devices, "recurrent layer owner {owner} outside {devices} devices");
            let gdn_ordinal = if recurrent {
                let ordinal = gdn_layers[owner];
                gdn_layers[owner] += 1;
                Some(ordinal)
            } else {
                None
            };
            layers.push(LayerStateHome { owner, gdn_ordinal });
        }
        Ok(Self { layers, gdn_layers })
    }

    /// Count of recurrent layers owned by `owner`.
    pub fn recurrent_layers(&self, owner: usize) -> usize {
        self.gdn_layers.get(owner).copied().unwrap_or(0)
    }

    /// Total recurrent layers across all owners.
    pub fn total_recurrent_layers(&self) -> usize {
        self.gdn_layers.iter().sum()
    }

    /// Every layer on every device (a head split): the same ordinal in each bank. `owner` is the entry device.
    pub fn replicated(kinds: &[HybridAttention], devices: usize) -> Result<Self> {
        ensure!(devices > 0, "invalid Qwen layer ownership map");
        let entry = Self::new(kinds, &vec![0; kinds.len()], 1)?;
        Ok(Self { gdn_layers: vec![entry.gdn_layers[0]; devices], layers: entry.layers })
    }
}

/// Geometry of a rank-`H` GDN/GDP recurrent linear-attention layer.
///
/// - Qwen4 / Qwen3.5 GDN uses `rank = 1` (`key_dim = 128`, `value_dim = 128`, `conv_kernel = 4`).
/// - NemoChonk Rank-3 Householder GDP uses `rank = 3` (`key_heads = value_heads = H`,
///   `key_dim = 128`, `value_dim = 64`, `conv_kernel = 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentGeometry {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    /// Householder / delta-rule update rank per token (`1` for GDN, `3` for NemoChonk GDP).
    pub rank: usize,
}

impl From<GdnGeometry> for RecurrentGeometry {
    fn from(g: GdnGeometry) -> Self {
        Self::rank_one(g)
    }
}

impl RecurrentGeometry {
    /// Lift a rank-1 [`GdnGeometry`] into a [`RecurrentGeometry`].
    pub const fn rank_one(g: GdnGeometry) -> Self {
        Self {
            key_heads: g.key_heads,
            value_heads: g.value_heads,
            key_dim: g.key_dim,
            value_dim: g.value_dim,
            conv_kernel: g.conv_kernel,
            rank: 1,
        }
    }

    /// Construct a symmetric-head rank-`rank` Householder GDP geometry
    /// (`key_heads == value_heads == heads`).
    pub const fn householder(
        heads: usize,
        key_dim: usize,
        value_dim: usize,
        conv_kernel: usize,
        rank: usize,
    ) -> Self {
        Self {
            key_heads: heads,
            value_heads: heads,
            key_dim,
            value_dim,
            conv_kernel,
            rank,
        }
    }

    /// Validate all geometry dimensions before sizing pools or replay records.
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.key_heads > 0
                && self.value_heads > 0
                && self.key_dim > 0
                && self.value_dim > 0
                && self.conv_kernel > 0
                && self.rank > 0
                && self.value_heads % self.key_heads == 0,
            "invalid recurrent GDN/GDP geometry: {self:?}"
        );
        Ok(())
    }

    /// Concatenated `[q | k | v]` short-convolution channel count:
    /// `q (key_heads * key_dim) + k (key_heads * rank * key_dim) + v (value_heads * rank * value_dim)`.
    ///
    /// Reduces to `2 * key_heads * key_dim + value_heads * value_dim` at `rank = 1`
    /// and `H * (128 + 3*128 + 3*64) = H * 704` for NemoChonk GDP (`rank = 3`, `dk = 128`, `dv = 64`).
    pub fn conv_width(self) -> Result<usize> {
        self.validate()?;
        let mul = |a: usize, b: usize| a.checked_mul(b).context("recurrent conv_width overflow");
        let add = |a: usize, b: usize| a.checked_add(b).context("recurrent conv_width overflow");
        let qk_mult = add(1, self.rank)?;
        let qk = mul(mul(qk_mult, self.key_heads)?, self.key_dim)?;
        let v = mul(mul(self.rank, self.value_heads)?, self.value_dim)?;
        add(qk, v)
    }

    /// Output/gate value width (`value_heads * value_dim`).
    pub fn value_width(self) -> Result<usize> {
        self.validate()?;
        self.value_heads
            .checked_mul(self.value_dim)
            .context("recurrent value_width overflow")
    }

    /// Exact per-layer per-slot state bytes (`conv_slot_bytes + state_slot_bytes`).
    pub fn state_bytes(self) -> Result<usize> {
        let layout = GdnLayout::for_geometry(self, 1)?;
        layout.slot_bytes()
    }
}

/// Exact byte offsets within one layer's verify-by-replay record, matching
/// SparkInfer's `gdn_replay_layout` (`rank = 1`) and `gdp_replay_layout` (`rank = 3`):
/// - `k`:     FP32 `[replay_rows, key_heads, rank, key_dim]` (L2-normalized keys)
/// - `v`:     FP32 `[replay_rows, value_heads, rank, value_dim]` (convolved values)
/// - `gates`: FP32 `[replay_rows, value_heads, 1 + rank]` (`decay, beta_0..beta_{rank-1}`)
/// - `proj`:  BF16 `[replay_rows, conv_width]` (raw pre-conv `[q | k | v]`)
/// - `bytes`: total record size rounded up to a 1024-byte boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayRecordOffsets {
    pub k: usize,
    pub v: usize,
    pub gates: usize,
    pub proj: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnLayout {
    pub conv_slot_bytes: usize,
    pub state_slot_bytes: usize,
    pub replay_layer_bytes: usize,
}

impl GdnLayout {
    /// Rank-1 GDN layout at the default [`REPLAY_ROWS`] (64) replay capacity.
    pub fn new(g: GdnGeometry) -> Result<Self> {
        Self::with_replay_rows(g, REPLAY_ROWS)
    }

    /// Rank-1 GDN layout at an explicit `replay_rows` capacity.
    pub fn with_replay_rows(g: GdnGeometry, replay_rows: usize) -> Result<Self> {
        Self::for_geometry(RecurrentGeometry::from(g), replay_rows)
    }

    /// Generalized rank-`H` GDN/GDP layout for `g` at `replay_rows` replay capacity.
    pub fn for_geometry(g: RecurrentGeometry, replay_rows: usize) -> Result<Self> {
        let mul = |a: usize, b: usize| a.checked_mul(b).context("recurrent GDN/GDP layout size overflow");
        g.validate()?;
        ensure!(replay_rows > 0, "invalid recurrent replay_rows: 0");
        let conv = g.conv_width()?;
        let value = g.value_width()?;
        let conv_slot_bytes = mul(mul(g.conv_kernel - 1, conv)?, 2)?;
        let state_slot_bytes = mul(mul(value, g.key_dim)?, 4)?;
        let replay = Self::replay_offsets(g, replay_rows)?;
        Ok(Self {
            conv_slot_bytes,
            state_slot_bytes,
            replay_layer_bytes: replay.bytes,
        })
    }

    /// Compute exact byte offsets of every section in one layer's replay record.
    pub fn replay_offsets(g: RecurrentGeometry, replay_rows: usize) -> Result<ReplayRecordOffsets> {
        let mul = |a: usize, b: usize| a.checked_mul(b).context("recurrent replay layout size overflow");
        let add = |a: usize, b: usize| a.checked_add(b).context("recurrent replay layout size overflow");
        g.validate()?;
        ensure!(replay_rows > 0, "invalid recurrent replay_rows: 0");
        let conv = g.conv_width()?;
        let k_elems = mul(mul(g.key_heads, g.rank)?, g.key_dim)?;
        let v_elems = mul(mul(g.value_heads, g.rank)?, g.value_dim)?;
        let gate_elems = mul(g.value_heads, add(1, g.rank)?)?;
        let k = 0usize;
        let k_bytes = mul(mul(replay_rows, k_elems)?, 4)?;
        let v = add(k, k_bytes)?;
        let v_bytes = mul(mul(replay_rows, v_elems)?, 4)?;
        let gates = add(v, v_bytes)?;
        let gates_bytes = mul(mul(replay_rows, gate_elems)?, 4)?;
        let proj = add(gates, gates_bytes)?;
        let proj_bytes = mul(mul(replay_rows, conv)?, 2)?;
        let total = add(proj, proj_bytes)?;
        let bytes = mul(add(total, 1023)? / 1024, 1024)?;
        Ok(ReplayRecordOffsets { k, v, gates, proj, bytes })
    }

    /// Total committed state bytes per layer per sequence slot (`conv + S`).
    pub fn slot_bytes(self) -> Result<usize> {
        self.conv_slot_bytes
            .checked_add(self.state_slot_bytes)
            .context("recurrent slot state bytes overflow")
    }

    /// Total prefix-cache mark bytes across `layers` recurrent layers (`layers * slot_bytes`).
    pub fn mark_bytes(self, layers: usize) -> Result<usize> {
        layers
            .checked_mul(self.slot_bytes()?)
            .context("recurrent mark bytes overflow")
    }

    /// Total pool bytes `[conv_pool_bytes, state_pool_bytes, replay_pool_bytes]`
    /// for `layers` owner-local recurrent layers and `slots` active sequence slots.
    pub fn pool_bytes(self, layers: usize, slots: usize) -> Result<[usize; 3]> {
        let records = layers.checked_mul(slots).context("recurrent pool size overflow")?;
        Ok([
            records.checked_mul(self.conv_slot_bytes).context("recurrent conv pool size overflow")?,
            records.checked_mul(self.state_slot_bytes).context("recurrent state pool size overflow")?,
            layers.checked_mul(self.replay_layer_bytes).context("recurrent replay pool size overflow")?,
        ])
    }
}

/// Validated pairing between one or more recurrent decode programs (`m64`/`m128`,
/// including optional `*_live` twins) and their shared commit program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedReplayPairing {
    pub geometry: RecurrentGeometry,
    pub replay_rows: usize,
    pub layout: GdnLayout,
}

fn parse_positive_usize(spec_name: &str, geometry: &serde_json::Value, field: &str) -> Result<usize> {
    let value = geometry
        .get(field)
        .with_context(|| format!("{spec_name}: missing recurrent metadata field '{field}'"))?;
    let raw = value
        .as_u64()
        .with_context(|| format!("{spec_name}: recurrent metadata field '{field}' must be a positive integer (got {value})"))?;
    let parsed = usize::try_from(raw)
        .with_context(|| format!("{spec_name}: recurrent metadata field '{field}' overflows usize ({raw})"))?;
    ensure!(parsed > 0, "{spec_name}: recurrent metadata field '{field}' must be positive");
    Ok(parsed)
}

fn validate_spec_heads(spec: &ProgramSpec, geometry: RecurrentGeometry) -> Result<()> {
    let has_sym = spec.geometry.get("heads").is_some();
    let has_split = spec.geometry.get("key_heads").is_some() || spec.geometry.get("value_heads").is_some();
    ensure!(
        has_sym || has_split,
        "{}: missing recurrent head metadata (expected 'heads' or 'key_heads'+'value_heads')",
        spec.name
    );
    if has_sym {
        let heads = parse_positive_usize(&spec.name, &spec.geometry, "heads")?;
        ensure!(
            heads == geometry.key_heads && heads == geometry.value_heads,
            "{}: recurrent heads={heads} disagrees with geometry (key_heads={}, value_heads={})",
            spec.name,
            geometry.key_heads,
            geometry.value_heads
        );
    }
    if has_split {
        let kh = parse_positive_usize(&spec.name, &spec.geometry, "key_heads")?;
        let vh = parse_positive_usize(&spec.name, &spec.geometry, "value_heads")?;
        ensure!(
            kh == geometry.key_heads && vh == geometry.value_heads,
            "{}: recurrent heads (key_heads={kh}, value_heads={vh}) disagree with geometry (key_heads={}, value_heads={})",
            spec.name,
            geometry.key_heads,
            geometry.value_heads
        );
    }
    Ok(())
}

fn validate_spec_dims(spec: &ProgramSpec, geometry: RecurrentGeometry, require_explicit_rank: bool) -> Result<()> {
    if require_explicit_rank || spec.geometry.get("householder").is_some() {
        let rank = parse_positive_usize(&spec.name, &spec.geometry, "householder")?;
        ensure!(
            rank == geometry.rank,
            "{}: householder rank={rank} disagrees with geometry rank={}",
            spec.name,
            geometry.rank
        );
    }
    if require_explicit_rank || spec.geometry.get("k_dim").is_some() {
        let k_dim = parse_positive_usize(&spec.name, &spec.geometry, "k_dim")?;
        ensure!(
            k_dim == geometry.key_dim,
            "{}: k_dim={k_dim} disagrees with geometry key_dim={}",
            spec.name,
            geometry.key_dim
        );
    }
    if require_explicit_rank || spec.geometry.get("v_dim").is_some() {
        let v_dim = parse_positive_usize(&spec.name, &spec.geometry, "v_dim")?;
        ensure!(
            v_dim == geometry.value_dim,
            "{}: v_dim={v_dim} disagrees with geometry value_dim={}",
            spec.name,
            geometry.value_dim
        );
    }
    if spec.geometry.get("head_dim").is_some() {
        let head_dim = parse_positive_usize(&spec.name, &spec.geometry, "head_dim")?;
        ensure!(
            head_dim == geometry.key_dim && head_dim == geometry.value_dim,
            "{}: head_dim={head_dim} disagrees with geometry (key_dim={}, value_dim={})",
            spec.name,
            geometry.key_dim,
            geometry.value_dim
        );
    }
    if spec.geometry.get("conv_kernel").is_some() {
        let conv_kernel = parse_positive_usize(&spec.name, &spec.geometry, "conv_kernel")?;
        ensure!(
            conv_kernel == geometry.conv_kernel,
            "{}: conv_kernel={conv_kernel} disagrees with geometry conv_kernel={}",
            spec.name,
            geometry.conv_kernel
        );
    }
    Ok(())
}

/// Fail-closed validation of a single commit program's metadata against the
/// bank's `geometry`, `expected_replay_rows`, and `expected_layout`.
pub fn validate_commit_spec(
    geometry: RecurrentGeometry,
    expected_replay_rows: usize,
    expected_layout: GdnLayout,
    commit_spec: &ProgramSpec,
) -> Result<()> {
    geometry.validate()?;
    ensure!(expected_replay_rows > 0, "expected_replay_rows must be positive");
    let expected_conv_width = geometry.conv_width()?;
    ensure!(
        commit_spec.geometry.is_object(),
        "{}: commit program lacks manifest geometry metadata",
        commit_spec.name
    );
    if !commit_spec.pointers.is_empty() {
        const EXPECTED_POINTERS: [&str; 4] = ["state", "conv_state", "replay", "tables"];
        ensure!(
            commit_spec.pointers.iter().map(String::as_str).eq(EXPECTED_POINTERS),
            "{}: commit pointer ABI {:?} differs from {EXPECTED_POINTERS:?}",
            commit_spec.name,
            commit_spec.pointers
        );
    }
    if !commit_spec.scalar_kinds.is_empty() {
        ensure!(
            commit_spec.scalar_kinds == [b'i', b'i', b'i'],
            "{}: commit scalar ABI {:?} differs from [i32, i32, i32]",
            commit_spec.name,
            commit_spec.scalar_kinds
        );
    }
    validate_spec_heads(commit_spec, geometry)?;
    validate_spec_dims(commit_spec, geometry, geometry.rank > 1)?;
    let channels = parse_positive_usize(&commit_spec.name, &commit_spec.geometry, "channels")?;
    ensure!(
        channels == expected_conv_width,
        "{}: commit channels={channels} disagrees with geometry conv_width={expected_conv_width}",
        commit_spec.name
    );
    let commit_replay_rows = parse_positive_usize(&commit_spec.name, &commit_spec.geometry, "replay_rows")?;
    let commit_replay_bytes = parse_positive_usize(&commit_spec.name, &commit_spec.geometry, "replay_bytes")?;
    ensure!(
        commit_replay_rows == expected_replay_rows,
        "{}: commit replay_rows={commit_replay_rows} disagrees with expected replay_rows={expected_replay_rows}",
        commit_spec.name
    );
    ensure!(
        commit_replay_bytes == expected_layout.replay_layer_bytes,
        "{}: commit replay_bytes={commit_replay_bytes} disagrees with expected layout replay_layer_bytes={}",
        commit_spec.name,
        expected_layout.replay_layer_bytes
    );
    Ok(())
}

/// Fail-closed pairing validation between every loaded recurrent decode program
/// (`m64`/`m128`, including `*_live` twins) and the paired commit program.
///
/// Enforces exact agreement on:
/// - `replay_rows` and `replay_bytes` across every decode program, the commit
///   program, and [`GdnLayout::for_geometry`],
/// - `replay_rows >= max_rows` on every decode program (allowing shared
///   `m64(replay_rows=128) + m128(replay_rows=128) + commit128` while rejecting
///   undersized replay buffers like `m128` with `replay_rows=64`),
/// - `heads` / `(key_heads, value_heads)`, `conv_width` / `channels`, and (for
///   rank > 1 or whenever present) `k_dim`, `v_dim`, `householder`, `conv_kernel`.
pub fn validate_replay_pairing(
    geometry: RecurrentGeometry,
    decode_specs: &[&ProgramSpec],
    commit_spec: &ProgramSpec,
) -> Result<ValidatedReplayPairing> {
    geometry.validate()?;
    ensure!(
        !decode_specs.is_empty(),
        "recurrent replay pairing requires at least one decode program"
    );
    ensure!(
        commit_spec.geometry.is_object(),
        "{}: commit program lacks manifest geometry metadata",
        commit_spec.name
    );
    let commit_replay_rows = parse_positive_usize(&commit_spec.name, &commit_spec.geometry, "replay_rows")?;
    let commit_replay_bytes = parse_positive_usize(&commit_spec.name, &commit_spec.geometry, "replay_bytes")?;
    let layout = GdnLayout::for_geometry(geometry, commit_replay_rows)?;
    validate_commit_spec(geometry, commit_replay_rows, layout, commit_spec)?;
    let expected_conv_width = geometry.conv_width()?;

    for &decode_spec in decode_specs {
        ensure!(
            decode_spec.geometry.is_object(),
            "{}: decode program lacks manifest geometry metadata",
            decode_spec.name
        );
        validate_spec_heads(decode_spec, geometry)?;
        validate_spec_dims(decode_spec, geometry, geometry.rank > 1)?;
        if geometry.rank > 1 || decode_spec.geometry.get("conv_width").is_some() {
            let conv_width = parse_positive_usize(&decode_spec.name, &decode_spec.geometry, "conv_width")?;
            ensure!(
                conv_width == expected_conv_width,
                "{}: decode conv_width={conv_width} disagrees with geometry conv_width={expected_conv_width}",
                decode_spec.name
            );
        }
        if geometry.rank > 1 {
            let conv_kernel = parse_positive_usize(&decode_spec.name, &decode_spec.geometry, "conv_kernel")?;
            ensure!(
                conv_kernel == geometry.conv_kernel,
                "{}: decode conv_kernel={conv_kernel} disagrees with geometry conv_kernel={}",
                decode_spec.name,
                geometry.conv_kernel
            );
        }
        if !decode_spec.pointers.is_empty() {
            ensure!(
                decode_spec.pointers.iter().any(|p| p == "replay"),
                "{}: decode program paired with {} has no 'replay' operand",
                decode_spec.name,
                commit_spec.name
            );
        }
        if decode_spec.name.ends_with("_live") {
            ensure!(
                decode_spec.geometry.get("live_rows") == Some(&serde_json::Value::Bool(true)),
                "{}: *_live decode program must declare geometry.live_rows == true",
                decode_spec.name
            );
            if !decode_spec.pointers.is_empty() {
                ensure!(
                    decode_spec.pointers.last().map(String::as_str) == Some("live_rows_ptr"),
                    "{}: *_live decode program must end with live_rows_ptr",
                    decode_spec.name
                );
            }
        } else {
            ensure!(
                decode_spec.geometry.get("live_rows").is_none_or(|v| v == false),
                "{}: non-*_live decode program must not declare live_rows == true",
                decode_spec.name
            );
        }

        let dec_replay_rows = parse_positive_usize(&decode_spec.name, &decode_spec.geometry, "replay_rows")?;
        let dec_replay_bytes = parse_positive_usize(&decode_spec.name, &decode_spec.geometry, "replay_bytes")?;

        let geom_max_rows = if decode_spec.geometry.get("max_rows").is_some() {
            Some(parse_positive_usize(&decode_spec.name, &decode_spec.geometry, "max_rows")?)
        } else {
            None
        };
        let cap_rows = (decode_spec.capacity_rows > 0).then_some(decode_spec.capacity_rows as usize);
        if let (Some(g_rows), Some(c_rows)) = (geom_max_rows, cap_rows) {
            ensure!(
                g_rows == c_rows,
                "{}: geometry.max_rows={g_rows} disagrees with capacity_rows={c_rows}",
                decode_spec.name
            );
        }
        let max_rows = geom_max_rows
            .or(cap_rows)
            .with_context(|| format!("{}: decode program lacks max_rows / capacity_rows", decode_spec.name))?;
        ensure!(
            dec_replay_rows >= max_rows,
            "{}: decode replay_rows={dec_replay_rows} is smaller than max_rows={max_rows}",
            decode_spec.name
        );

        ensure!(
            dec_replay_rows == commit_replay_rows,
            "recurrent replay_rows mismatch: decode program {} uses replay_rows={dec_replay_rows} while commit program {} uses replay_rows={commit_replay_rows}",
            decode_spec.name,
            commit_spec.name
        );
        ensure!(
            dec_replay_bytes == commit_replay_bytes,
            "recurrent replay_bytes mismatch: decode program {} uses replay_bytes={dec_replay_bytes} ({dec_replay_rows} rows) while commit program {} uses replay_bytes={commit_replay_bytes} ({commit_replay_rows} rows)",
            decode_spec.name,
            commit_spec.name
        );
        ensure!(
            dec_replay_bytes == layout.replay_layer_bytes,
            "{}: decode replay_bytes={dec_replay_bytes} disagrees with expected layout replay_layer_bytes={}",
            decode_spec.name,
            layout.replay_layer_bytes
        );
    }

    Ok(ValidatedReplayPairing {
        geometry,
        replay_rows: commit_replay_rows,
        layout,
    })
}

/// Resolve program specs by name from [`Programs`] and enforce
/// [`validate_replay_pairing`] fail-closed.
pub fn validate_programs_replay_pairing(
    programs: &Programs<'_>,
    geometry: RecurrentGeometry,
    decode_programs: &[&str],
    commit_program: &str,
) -> Result<ValidatedReplayPairing> {
    let commit_spec = programs.spec(commit_program)?;
    let decode_specs = decode_programs
        .iter()
        .map(|&name| programs.spec(name))
        .collect::<Result<Vec<_>>>()?;
    validate_replay_pairing(geometry, &decode_specs, commit_spec)
}

/// Validate a `[3, sequences]` commit table (`[slots.., first.., keep..]`)
/// against pool `slots` and `replay_rows`, rejecting out-of-range rows and
/// duplicate active (`keep > 0`) slot writes.
pub fn validate_commit_table(
    table: &[i32],
    sequences: usize,
    slots: usize,
    replay_rows: usize,
) -> Result<()> {
    ensure!(
        sequences <= replay_rows && sequences.checked_mul(3) == Some(table.len()),
        "invalid recurrent commit table: sequences={sequences}, len={}, replay_rows={replay_rows}",
        table.len()
    );
    let (slot_ids, rest) = table.split_at(sequences);
    let (first_rows, keep_counts) = rest.split_at(sequences);
    for i in 0..sequences {
        let slot = usize::try_from(slot_ids[i])
            .with_context(|| format!("recurrent commit sequence {i} has negative slot {}", slot_ids[i]))?;
        let first = usize::try_from(first_rows[i])
            .with_context(|| format!("recurrent commit sequence {i} has negative first row {}", first_rows[i]))?;
        let keep = usize::try_from(keep_counts[i])
            .with_context(|| format!("recurrent commit sequence {i} has negative keep count {}", keep_counts[i]))?;
        ensure!(
            slot < slots && first.checked_add(keep).is_some_and(|end| end <= replay_rows),
            "recurrent commit outside replay or state pool: seq={i}, slot={slot}/{slots}, rows={first}..+{keep} (replay_rows={replay_rows})"
        );
        if keep > 0 {
            for prev in 0..i {
                if keep_counts[prev] > 0 && slot_ids[prev] == slot_ids[i] {
                    bail!(
                        "recurrent commit aliases active slot {slot} at sequences {prev} and {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Exact prefix marks retain global state order while packing each owner's arena.
#[derive(Debug, PartialEq, Eq)]
pub struct MarkLayout {
    pub owners: Vec<(i32, usize)>,
    /// Owner arena, byte offset, byte length, in global state-region order.
    pub regions: Vec<(usize, usize, usize)>,
    pub bytes: usize,
}

impl MarkLayout {
    pub fn new(regions: &[(i32, usize)]) -> Result<Self> {
        let mut layout = Self { owners: Vec::new(), regions: Vec::new(), bytes: 0 };
        for &(device, bytes) in regions {
            let owner = layout.owners.iter().position(|&(id, _)| id == device).unwrap_or_else(|| {
                layout.owners.push((device, 0));
                layout.owners.len() - 1
            });
            let offset = layout.owners[owner].1;
            layout.owners[owner].1 = offset.checked_add(bytes).context("recurrent owner mark size overflow")?;
            layout.bytes = layout.bytes.checked_add(bytes).context("recurrent logical mark size overflow")?;
            layout.regions.push((owner, offset, bytes));
        }
        Ok(layout)
    }

    /// Build a prefix-cache [`MarkLayout`] directly from a [`LayerStateMap`],
    /// physical `owner_devices`, and a [`GdnLayout`] (recording `(conv_slot_bytes,
    /// state_slot_bytes)` in global recurrent-layer order to match
    /// [`GdnBank::slot_regions`]), followed by any `extra_regions`.
    pub fn for_recurrent_layers(
        state_map: &LayerStateMap,
        owner_devices: &[i32],
        layout: GdnLayout,
        extra_regions: &[(i32, usize)],
    ) -> Result<Self> {
        ensure!(
            owner_devices.len() == state_map.gdn_layers.len(),
            "mark layout owner device count {} disagrees with state map owners {}",
            owner_devices.len(),
            state_map.gdn_layers.len()
        );
        let recurrent_layers = state_map
            .layers
            .iter()
            .filter(|home| home.gdn_ordinal.is_some())
            .count();
        let region_count = recurrent_layers
            .checked_mul(2)
            .and_then(|n| n.checked_add(extra_regions.len()))
            .context("recurrent mark region count overflow")?;
        let mut regions = Vec::with_capacity(region_count);
        for home in &state_map.layers {
            if home.gdn_ordinal.is_some() {
                let device = *owner_devices
                    .get(home.owner)
                    .with_context(|| format!("state map owner {} outside owner_devices", home.owner))?;
                regions.push((device, layout.conv_slot_bytes));
                regions.push((device, layout.state_slot_bytes));
            }
        }
        regions.extend_from_slice(extra_regions);
        Self::new(&regions)
    }
}

/// Compact pools on one owner; global layer ids never index them directly.
/// Supports both rank-1 GDN (Qwen4/Qwen3.5) and rank-`H` Householder GDP
/// (NemoChonk). The enclosing engine drains its streams before releasing this bank.
pub struct GdnBank<'a> {
    library: &'a NativeLibrary,
    pub programs: &'a Programs<'a>,
    pub stream: *mut c_void,
    geometry: RecurrentGeometry,
    layers: usize,
    slots: usize,
    replay_rows: usize,
    layout: GdnLayout,
    commit_program: &'static str,
    pub conv: Option<Dev<'a>>,
    pub state: Option<Dev<'a>>,
    replay: Option<Dev<'a>>,
    pub commit_tables: Dev<'a>,
}

impl<'a> GdnBank<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, programs: &'a Programs<'a>, stream: *mut c_void,
        geometry: GdnGeometry, layers: usize, slots: usize, commit_program: &'static str) -> Result<Self> {
        Self::new_with_replay_rows(library, programs, stream, geometry, layers, slots, commit_program, REPLAY_ROWS)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_replay_rows(library: &'a NativeLibrary, programs: &'a Programs<'a>, stream: *mut c_void,
        geometry: GdnGeometry, layers: usize, slots: usize, commit_program: &'static str, replay_rows: usize) -> Result<Self> {
        Self::new_for_geometry(
            library,
            programs,
            stream,
            RecurrentGeometry::from(geometry),
            layers,
            slots,
            commit_program,
            replay_rows,
        )
    }

    /// Construct a bank for any generalized rank-`H` [`RecurrentGeometry`]
    /// using an explicit `replay_rows` capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_geometry(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        stream: *mut c_void,
        geometry: RecurrentGeometry,
        layers: usize,
        slots: usize,
        commit_program: &'static str,
        replay_rows: usize,
    ) -> Result<Self> {
        let layout = GdnLayout::for_geometry(geometry, replay_rows)?;
        let [conv_bytes, state_bytes, replay_bytes] = layout.pool_bytes(layers, slots)?;
        let zeroed = |bytes: usize| -> Result<Dev<'a>> {
            let allocation = Rc::new(Allocation::new(Device { library, id: library.cuda_get_device()? }, bytes.max(256), Tag::kv("shared/gdn-bank"))?);
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        let (conv, state, replay) = if layers > 0 {
            (Some(zeroed(conv_bytes)?), Some(zeroed(state_bytes)?), Some(zeroed(replay_bytes)?))
        } else { (None, None, None) };
        let commit_table_bytes = replay_rows
            .checked_mul(12)
            .context("recurrent commit table byte size overflow")?;
        let commit_tables = zeroed(commit_table_bytes)?;
        // SAFETY: the bank's live table and stream; reserving before readiness keeps
        // every later ordered commit upload free of pinned allocation.
        unsafe { library.reserve_h2d_ordered(commit_tables.buffer, stream)? };
        Ok(Self {
            library,
            programs,
            stream,
            geometry,
            layers,
            slots,
            replay_rows,
            layout,
            commit_program,
            conv,
            state,
            replay,
            commit_tables,
        })
    }

    /// Fail-closed constructor that validates `replay_rows`, `replay_bytes`, and
    /// recurrent geometry pairing between every loaded decode program
    /// (`m64`/`m128`, including `*_live` twins) and `commit_program` before
    /// allocating any GPU memory.
    #[allow(clippy::too_many_arguments)]
    pub fn new_paired(
        library: &'a NativeLibrary,
        programs: &'a Programs<'a>,
        stream: *mut c_void,
        geometry: RecurrentGeometry,
        layers: usize,
        slots: usize,
        decode_programs: &[&str],
        commit_program: &'static str,
    ) -> Result<Self> {
        let pairing = validate_programs_replay_pairing(programs, geometry, decode_programs, commit_program)?;
        Self::new_for_geometry(
            library,
            programs,
            stream,
            pairing.geometry,
            layers,
            slots,
            commit_program,
            pairing.replay_rows,
        )
    }

    pub fn geometry(&self) -> RecurrentGeometry { self.geometry }
    pub fn layout(&self) -> GdnLayout { self.layout }
    pub fn layers(&self) -> usize { self.layers }
    pub fn slots(&self) -> usize { self.slots }
    pub fn replay_rows(&self) -> usize { self.replay_rows }
    pub fn commit_program(&self) -> &'static str { self.commit_program }

    pub fn allocated_bytes(&self) -> [usize; 3] {
        [self.conv.as_ref().map_or(0, |a| a.buffer.bytes)
            + self.state.as_ref().map_or(0, |a| a.buffer.bytes),
            self.replay.as_ref().map_or(0, |a| a.buffer.bytes), self.commit_tables.buffer.bytes]
    }

    fn region(pool: &Dev<'_>, offset: usize, bytes: usize) -> CuteafdDeviceBuffer {
        debug_assert!(offset + bytes <= pool.buffer.bytes);
        CuteafdDeviceBuffer { ptr: pool.buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..pool.buffer }
    }

    pub fn slot_regions(&self, ordinal: usize, slot: usize) -> [CuteafdDeviceBuffer; 2] {
        assert!(ordinal < self.layers && slot < self.slots);
        let record = ordinal * self.slots + slot;
        [Self::region(self.conv.as_ref().unwrap(), record * self.layout.conv_slot_bytes, self.layout.conv_slot_bytes),
            Self::region(self.state.as_ref().unwrap(), record * self.layout.state_slot_bytes, self.layout.state_slot_bytes)]
    }

    pub fn pools(&self, ordinal: usize) -> Result<[*mut c_void; 3]> {
        ensure!(ordinal < self.layers, "GDN owner-local layer out of range");
        let (Some(conv), Some(state), Some(replay)) = (&self.conv, &self.state, &self.replay) else {
            anyhow::bail!("GDN layer without state pools")
        };
        Ok([Self::region(conv, ordinal * self.slots * self.layout.conv_slot_bytes, 0).ptr,
            Self::region(state, ordinal * self.slots * self.layout.state_slot_bytes, 0).ptr,
            Self::region(replay, ordinal * self.layout.replay_layer_bytes, 0).ptr])
    }

    pub fn commit(&self, table: &[i32], sequences: usize) -> Result<()> {
        validate_commit_table(table, sequences, self.slots, self.replay_rows)?;
        if sequences == 0 {
            return Ok(());
        }
        let bytes: Vec<u8> = table.iter().flat_map(|value| value.to_ne_bytes()).collect();
        // SAFETY: every reader of the commit table (this commit, Qwen4's PLE commit)
        // runs on this bank's stream, so the ordered upload follows the previous
        // step's readers and precedes this launch without a host wait.
        unsafe { self.library.copy_h2d_ordered(self.commit_tables.buffer, &bytes, self.stream)? };
        if let (Some(conv), Some(state), Some(replay)) = (&self.conv, &self.state, &self.replay) {
            let program = self.programs.program(self.commit_program, &["state", "conv_state", "replay", "tables"])?;
            // Fail closed if manifest metadata disagrees with this bank's layout
            // (and require manifest metadata unconditionally for rank > 1 GDP).
            if program.spec().geometry.is_object() || self.geometry.rank > 1 {
                validate_commit_spec(self.geometry, self.replay_rows, self.layout, program.spec())?;
            }
            let scalars = [sequences, self.layers, self.slots].map(|n| i32::try_from(n).map(Scalar::I32));
            let scalars = scalars.into_iter().collect::<std::result::Result<Vec<_>, _>>()?;
            // SAFETY: live owner-local pools match the validated layer/slot/replay geometry.
            unsafe { program.launch(&[state.buffer.ptr, conv.buffer.ptr, replay.buffer.ptr,
                self.commit_tables.buffer.ptr], &scalars, self.stream)? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::qwen::GdnOutputGate;
    use serde_json::json;

    const MIB: f64 = (1usize << 20) as f64;
    const GIB: f64 = (1usize << 30) as f64;

    fn nemochonk_nano_gdp() -> RecurrentGeometry {
        RecurrentGeometry::householder(24, 128, 64, 4, 3)
    }

    fn nemochonk_flash_gdp() -> RecurrentGeometry {
        RecurrentGeometry::householder(40, 128, 64, 4, 3)
    }

    fn gdp_decode_spec(
        name: &str,
        g: RecurrentGeometry,
        max_rows: usize,
        replay_rows: Option<usize>,
        replay_bytes: Option<usize>,
        live: bool,
    ) -> ProgramSpec {
        let mut geom = json!({
            "heads": g.value_heads,
            "k_dim": g.key_dim,
            "v_dim": g.value_dim,
            "householder": g.rank,
            "conv_kernel": g.conv_kernel,
            "conv_width": g.conv_width().unwrap(),
            "max_rows": max_rows,
            "replay_rows": replay_rows,
            "replay_bytes": replay_bytes,
        });
        let mut pointers = vec![
            "x", "w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out",
            "conv_state", "state", "slots", "seq_first", "out",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        if replay_rows.is_some() {
            pointers.push("replay".into());
        }
        pointers.push("scratch".into());
        if live {
            geom["live_rows"] = json!(true);
            pointers.push("live_rows_ptr".into());
        }
        ProgramSpec {
            name: name.into(),
            pointers,
            scalar_kinds: if replay_rows.is_some() { vec![b'i', b'i'] } else { vec![b'i'] },
            scratch: Default::default(),
            capacity_rows: max_rows as u32,
            geometry: geom,
        }
    }

    fn gdp_commit_spec(
        name: &str,
        g: RecurrentGeometry,
        replay_rows: Option<usize>,
        replay_bytes: Option<usize>,
    ) -> ProgramSpec {
        ProgramSpec {
            name: name.into(),
            pointers: ["state", "conv_state", "replay", "tables"].into_iter().map(String::from).collect(),
            scalar_kinds: vec![b'i', b'i', b'i'],
            scratch: Default::default(),
            capacity_rows: 0,
            geometry: json!({
                "heads": g.value_heads,
                "k_dim": g.key_dim,
                "v_dim": g.value_dim,
                "householder": g.rank,
                "channels": g.conv_width().unwrap(),
                "replay_rows": replay_rows,
                "replay_bytes": replay_bytes,
            }),
        }
    }

    #[test]
    fn global_layers_use_owner_local_gdn_ordinals() -> Result<()> {
        use HybridAttention::{Full, Gdn};
        let kinds = [Gdn, Gdn, Full, Gdn, Full, Gdn, Gdn, Full];
        for cutover in 1..kinds.len() {
            let owners: Vec<_> = (0..kinds.len()).map(|i| usize::from(i >= cutover)).collect();
            let map = LayerStateMap::new(&kinds, &owners, 2)?;
            let mut counts = [0; 2];
            for (global, home) in map.layers.iter().enumerate() {
                assert_eq!(home.owner, owners[global]);
                if kinds[global] == Gdn {
                    assert_eq!(home.gdn_ordinal, Some(counts[home.owner]));
                    counts[home.owner] += 1;
                } else { assert_eq!(home.gdn_ordinal, None); }
            }
            assert_eq!(map.gdn_layers, counts);
            assert_eq!(counts.iter().sum::<usize>(), 5);
        }
        assert!(LayerStateMap::new(&kinds, &[0], 2).is_err());
        assert!(LayerStateMap::replicated(&kinds, 0).is_err());
        assert!(LayerStateMap::new(&[Gdn], &[2], 2).is_err());
        Ok(())
    }

    #[test]
    fn invalid_and_overflowing_gdn_geometry_is_rejected() {
        let geometry = GdnGeometry { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: GdnOutputGate::Silu };
        for invalid in [GdnGeometry { key_heads: 0, ..geometry },
            GdnGeometry { value_heads: 31, ..geometry }, GdnGeometry { key_dim: 0, ..geometry },
            GdnGeometry { value_dim: 0, ..geometry }, GdnGeometry { conv_kernel: 0, ..geometry },
            GdnGeometry { key_dim: usize::MAX, ..geometry }] {
            assert!(GdnLayout::new(invalid).is_err());
        }
        let gdp = nemochonk_nano_gdp();
        assert!(GdnLayout::for_geometry(RecurrentGeometry { rank: 0, ..gdp }, 64).is_err());
        assert!(GdnLayout::for_geometry(gdp, 0).is_err());
        assert!(GdnLayout::for_geometry(RecurrentGeometry { rank: usize::MAX, ..gdp }, 64).is_err());
    }

    #[test]
    fn dense_and_flash_next_layouts_preserve_native_replay_abi() -> Result<()> {
        for (kh, vh, gate) in [(16, 32, GdnOutputGate::Silu), (16, 48, GdnOutputGate::Silu),
            (16, 48, GdnOutputGate::Sigmoid)] {
            let g = GdnGeometry { key_heads: kh, value_heads: vh, key_dim: 128, value_dim: 128,
                conv_kernel: 4, output_gate: gate };
            let layout = GdnLayout::new(g)?;
            assert_eq!(layout.conv_slot_bytes + layout.state_slot_bytes, g.state_bytes());
            let old_replay = (REPLAY_ROWS * (kh * 128 * 4 + vh * 128 * 4 + vh * 8 + g.conv_width() * 2)).div_ceil(1024) * 1024;
            assert_eq!(layout.replay_layer_bytes, old_replay);
            let offsets = GdnLayout::replay_offsets(RecurrentGeometry::from(g), REPLAY_ROWS)?;
            assert_eq!(offsets.k, 0);
            assert_eq!(offsets.v, REPLAY_ROWS * kh * 128 * 4);
            assert_eq!(offsets.gates, offsets.v + REPLAY_ROWS * vh * 128 * 4);
            assert_eq!(offsets.proj, offsets.gates + REPLAY_ROWS * vh * 2 * 4);
            assert_eq!(offsets.bytes, old_replay);
            assert_eq!(layout.pool_bytes(5, 7)?, [35 * layout.conv_slot_bytes,
                35 * layout.state_slot_bytes, 5 * old_replay]);
            assert!(layout.pool_bytes(usize::MAX, 2).is_err());
        }
        Ok(())
    }

    #[test]
    fn nemochonk_nano_and_flash_rank3_gdp_bytes_match_rfc_4_2b_and_sparkinfer() -> Result<()> {
        // --- Nano: 32 GDP layers, H=24, dk=128, dv=64, R=3, conv_k=4 ---
        let nano = nemochonk_nano_gdp();
        assert_eq!(nano.conv_width()?, 24 * 704); // 16,896
        let nano_128 = GdnLayout::for_geometry(nano, 128)?;
        let nano_64 = GdnLayout::for_geometry(nano, 64)?;
        assert_eq!(nano_128.state_slot_bytes, 24 * 64 * 128 * 4); // 786,432 B (768 KiB/layer)
        assert_eq!(nano_128.conv_slot_bytes, 3 * (24 * 704) * 2); // 101,376 B (99 KiB/layer)

        let nano_s_slot = 32 * nano_128.state_slot_bytes;
        let nano_conv_slot = 32 * nano_128.conv_slot_bytes;
        let nano_total_slot = nano_128.mark_bytes(32)?;
        assert_eq!(nano_s_slot, 24 * (1 << 20)); // 24.00 MiB/slot exact
        assert_eq!(nano_conv_slot, 3_244_032);   // 3.09375 MiB/slot -> 3.09 MiB/slot
        assert_eq!(nano_total_slot, 28_409_856); // 27.09375 MiB/slot -> 27.09 MiB/slot
        assert_eq!(format!("{:.2}", nano_s_slot as f64 / MIB), "24.00");
        assert_eq!(format!("{:.2}", nano_conv_slot as f64 / MIB), "3.09");
        assert_eq!(format!("{:.2}", nano_total_slot as f64 / MIB), "27.09");
        assert_eq!(format!("{:.2}", (16 * nano_total_slot) as f64 / GIB), "0.42"); // C16
        assert_eq!(format!("{:.2}", (64 * nano_total_slot) as f64 / GIB), "1.69"); // C64

        // Exact SparkInfer gdp_replay_layout offsets for Nano @ 128 & 64 rows:
        let nano_off_128 = GdnLayout::replay_offsets(nano, 128)?;
        assert_eq!(nano_off_128.k, 0);
        assert_eq!(nano_off_128.v, 128 * 24 * 3 * 128 * 4);
        assert_eq!(nano_off_128.gates, nano_off_128.v + 128 * 24 * 3 * 64 * 4);
        assert_eq!(nano_off_128.proj, nano_off_128.gates + 128 * 24 * 4 * 4);
        assert_eq!(nano_off_128.bytes, 11_452_416);
        assert_eq!(nano_off_128.v % 16, 0);
        assert_eq!(nano_off_128.gates % 16, 0);
        assert_eq!(nano_off_128.proj % 16, 0);
        assert_eq!(nano_off_128.bytes % 1024, 0);
        assert_eq!(nano_128.replay_layer_bytes, 11_452_416);
        assert_eq!(nano_64.replay_layer_bytes, 5_726_208);
        let [nano_c16_conv, nano_c16_state, nano_replay_128] = nano_128.pool_bytes(32, 16)?;
        assert_eq!(nano_c16_conv + nano_c16_state, 16 * nano_total_slot);
        assert_eq!(nano_replay_128, 366_477_312); // exact 349.5 MiB
        assert_eq!(format!("{:.1}", nano_replay_128 as f64 / MIB), "349.5");
        assert_eq!(format!("{:.2}", nano_replay_128 as f64 / GIB), "0.34");
        assert_eq!(format!("{:.2}", (32 * nano_64.replay_layer_bytes) as f64 / GIB), "0.17");

        // MarkLayout for Nano (32 GDP + 8 DSA = 40 blocks, 1 GPU):
        let nano_flags: Vec<bool> = (0..40).map(|i| i % 5 != 4).collect(); // 32 true, 8 false
        let nano_map = LayerStateMap::from_recurrent(&nano_flags, &vec![0; 40], 1)?;
        assert_eq!(nano_map.gdn_layers, [32]);
        assert_eq!(nano_map.total_recurrent_layers(), 32);
        let nano_mark = MarkLayout::for_recurrent_layers(&nano_map, &[0], nano_128, &[])?;
        assert_eq!(nano_mark.bytes, nano_total_slot);
        assert_eq!(nano_mark.owners, [(0, nano_total_slot)]);
        assert_eq!(nano_mark.regions.len(), 64);

        // --- Flash: 40 GDP layers, H=40, dk=128, dv=64, R=3, conv_k=4 ---
        let flash = nemochonk_flash_gdp();
        assert_eq!(flash.conv_width()?, 40 * 704); // 28,160
        let flash_128 = GdnLayout::for_geometry(flash, 128)?;
        let flash_64 = GdnLayout::for_geometry(flash, 64)?;
        assert_eq!(flash_128.state_slot_bytes, 40 * 64 * 128 * 4); // 1,310,720 B (1.25 MiB/layer)
        assert_eq!(flash_128.conv_slot_bytes, 3 * (40 * 704) * 2); // 168,960 B (165 KiB/layer)

        let flash_s_slot = 40 * flash_128.state_slot_bytes;
        let flash_conv_slot = 40 * flash_128.conv_slot_bytes;
        let flash_total_slot = flash_128.mark_bytes(40)?;
        assert_eq!(flash_s_slot, 50 * (1 << 20)); // 50.00 MiB/slot exact
        assert_eq!(flash_conv_slot, 6_758_400);   // 6.4453125 MiB/slot -> 6.45 MiB/slot
        assert_eq!(flash_total_slot, 59_187_200); // 56.4453125 MiB/slot -> 56.45 MiB/slot
        assert_eq!(format!("{:.2}", flash_s_slot as f64 / MIB), "50.00");
        assert_eq!(format!("{:.2}", flash_conv_slot as f64 / MIB), "6.45");
        assert_eq!(format!("{:.2}", flash_total_slot as f64 / MIB), "56.45");
        assert_eq!(format!("{:.2}", (16 * flash_total_slot) as f64 / GIB), "0.88"); // C16
        assert_eq!(format!("{:.2}", (64 * flash_total_slot) as f64 / GIB), "3.53"); // C64

        // Exact SparkInfer gdp_replay_layout offsets for Flash @ 128 & 64 rows:
        let flash_off_128 = GdnLayout::replay_offsets(flash, 128)?;
        assert_eq!(flash_off_128.k, 0);
        assert_eq!(flash_off_128.v, 128 * 40 * 3 * 128 * 4);
        assert_eq!(flash_off_128.gates, flash_off_128.v + 128 * 40 * 3 * 64 * 4);
        assert_eq!(flash_off_128.proj, flash_off_128.gates + 128 * 40 * 4 * 4);
        assert_eq!(flash_off_128.bytes, 19_087_360);
        assert_eq!(flash_128.replay_layer_bytes, 19_087_360);
        assert_eq!(flash_64.replay_layer_bytes, 9_543_680);
        let [flash_c64_conv, flash_c64_state, flash_replay_128] = flash_128.pool_bytes(40, 64)?;
        assert_eq!(flash_c64_conv + flash_c64_state, 64 * flash_total_slot);
        assert_eq!(flash_replay_128, 763_494_400); // 728.125 MiB -> 728.1 MiB / 0.71 GiB
        assert_eq!(format!("{:.1}", flash_replay_128 as f64 / MIB), "728.1");
        assert_eq!(format!("{:.2}", flash_replay_128 as f64 / GIB), "0.71");
        assert_eq!(format!("{:.2}", (40 * flash_64.replay_layer_bytes) as f64 / GIB), "0.36");

        // MarkLayout for Flash split across 2 GPUs (20 GDP layers each, 52 total blocks):
        let flash_flags: Vec<bool> = (0..52).map(|i| i < 40).collect();
        let flash_owners: Vec<usize> = (0..52).map(|i| usize::from(i >= 20 && i < 40 || i >= 46)).collect();
        let flash_map = LayerStateMap::from_recurrent(&flash_flags, &flash_owners, 2)?;
        assert_eq!(flash_map.gdn_layers, [20, 20]);
        let flash_mark = MarkLayout::for_recurrent_layers(&flash_map, &[0, 1], flash_128, &[])?;
        assert_eq!(flash_mark.bytes, flash_total_slot);
        assert_eq!(flash_mark.owners, [(0, flash_total_slot / 2), (1, flash_total_slot / 2)]);
        assert_eq!(flash_mark.regions.len(), 80);
        Ok(())
    }

    #[test]
    fn gdp_replay_rows_and_bytes_pairing_succeeds_for_valid_combinations_and_fails_closed_on_mismatch() -> Result<()> {
        for (tag, g) in [("nano", nemochonk_nano_gdp()), ("flash", nemochonk_flash_gdp())] {
            let l64 = GdnLayout::for_geometry(g, 64)?;
            let l128 = GdnLayout::for_geometry(g, 128)?;

            let m64_r64 = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m64"), g, 64, Some(64), Some(l64.replay_layer_bytes), false);
            let m64_r64_live = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m64_live"), g, 64, Some(64), Some(l64.replay_layer_bytes), true);
            let commit64 = gdp_commit_spec(&format!("nemochonk_{tag}_gdp_commit_m64"), g, Some(64), Some(l64.replay_layer_bytes));

            let m128_r128 = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m128"), g, 128, Some(128), Some(l128.replay_layer_bytes), false);
            let m128_r128_live = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m128_live"), g, 128, Some(128), Some(l128.replay_layer_bytes), true);
            let m64_r128 = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m64"), g, 64, Some(128), Some(l128.replay_layer_bytes), false);
            let m64_r128_live = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m64_live"), g, 64, Some(128), Some(l128.replay_layer_bytes), true);
            let commit128 = gdp_commit_spec(&format!("nemochonk_{tag}_gdp_commit_m128"), g, Some(128), Some(l128.replay_layer_bytes));

            // 1. Matched m64 + commit64 (with and without _live twin)
            let p64 = validate_replay_pairing(g, &[&m64_r64, &m64_r64_live], &commit64)?;
            assert_eq!((p64.replay_rows, p64.layout), (64, l64));

            // 2. Matched m128 + commit128 (with and without _live twin)
            let p128 = validate_replay_pairing(g, &[&m128_r128, &m128_r128_live], &commit128)?;
            assert_eq!((p128.replay_rows, p128.layout), (128, l128));

            // 3. Shared m64(replay_rows=128) + m128(replay_rows=128) + commit128 (with _live twins)
            let p_shared = validate_replay_pairing(
                g,
                &[&m64_r128, &m64_r128_live, &m128_r128, &m128_r128_live],
                &commit128,
            )?;
            assert_eq!((p_shared.replay_rows, p_shared.layout), (128, l128));

            // 4. Mismatched replay_rows: m64(64) + commit128, m128(128) + commit64, mixed m64(64)+m128(128)+commit128
            assert!(validate_replay_pairing(g, &[&m64_r64], &commit128).is_err());
            assert!(validate_replay_pairing(g, &[&m128_r128], &commit64).is_err());
            assert!(validate_replay_pairing(g, &[&m64_r64, &m128_r128], &commit128).is_err());

            // 5. Mismatched replay_bytes (decode corrupted, commit corrupted, or both corrupted vs GdnLayout)
            let m64_bad_bytes = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m64"), g, 64, Some(64), Some(l64.replay_layer_bytes + 1024), false);
            let commit64_bad_bytes = gdp_commit_spec(&format!("nemochonk_{tag}_gdp_commit_m64"), g, Some(64), Some(l64.replay_layer_bytes + 1024));
            assert!(validate_replay_pairing(g, &[&m64_bad_bytes], &commit64).is_err());
            assert!(validate_replay_pairing(g, &[&m64_r64], &commit64_bad_bytes).is_err());
            assert!(validate_replay_pairing(g, &[&m64_bad_bytes], &commit64_bad_bytes).is_err());

            // 6. Undersized replay buffer (m128 with replay_rows=64) fails closed!
            let m128_undersized = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m128"), g, 128, Some(64), Some(l64.replay_layer_bytes), false);
            assert!(validate_replay_pairing(g, &[&m128_undersized], &commit64).is_err());

            // 7. Prefill program (null replay_rows/replay_bytes) or missing commit replay metadata fails closed!
            let prefill = gdp_decode_spec(&format!("nemochonk_{tag}_gdp_m4096"), g, 4096, None, None, false);
            let commit_missing = gdp_commit_spec(&format!("nemochonk_{tag}_gdp_commit"), g, None, None);
            assert!(validate_replay_pairing(g, &[&prefill], &commit64).is_err());
            assert!(validate_replay_pairing(g, &[&m64_r64], &commit_missing).is_err());

            // 8. Empty decode slice fails closed!
            assert!(validate_replay_pairing(g, &[], &commit64).is_err());

            // 9. Rank / dim / conv_kernel / live_rows mismatches fail closed!
            for (field, wrong) in [
                ("householder", json!(1)),
                ("k_dim", json!(64)),
                ("v_dim", json!(128)),
                ("conv_width", json!(g.conv_width()? + 64)),
                ("conv_kernel", json!(3)),
            ] {
                let mut bad = m64_r64.clone();
                bad.geometry[field] = wrong;
                assert!(validate_replay_pairing(g, &[&bad], &commit64).is_err(), "{tag} decode {field}");
            }
            let mut bad_live = m64_r64_live.clone();
            bad_live.geometry["live_rows"] = json!(false);
            assert!(validate_replay_pairing(g, &[&bad_live], &commit64).is_err());
            let mut bad_non_live = m64_r64.clone();
            bad_non_live.geometry["live_rows"] = json!(true);
            assert!(validate_replay_pairing(g, &[&bad_non_live], &commit64).is_err());
        }

        // Cross-variant (Nano decode + Flash commit) fails closed!
        let nano = nemochonk_nano_gdp();
        let flash = nemochonk_flash_gdp();
        let nano_l64 = GdnLayout::for_geometry(nano, 64)?;
        let flash_l64 = GdnLayout::for_geometry(flash, 64)?;
        let nano_m64 = gdp_decode_spec("nemochonk_nano_gdp_m64", nano, 64, Some(64), Some(nano_l64.replay_layer_bytes), false);
        let flash_c64 = gdp_commit_spec("nemochonk_flash_gdp_commit_m64", flash, Some(64), Some(flash_l64.replay_layer_bytes));
        assert!(validate_replay_pairing(nano, &[&nano_m64], &flash_c64).is_err());
        assert!(validate_replay_pairing(flash, &[&nano_m64], &flash_c64).is_err());

        // Rank-1 Qwen4 pairing also validates cleanly under the same shared validator!
        let q4 = RecurrentGeometry::rank_one(GdnGeometry {
            key_heads: 16,
            value_heads: 48,
            key_dim: 128,
            value_dim: 128,
            conv_kernel: 4,
            output_gate: GdnOutputGate::Sigmoid,
        });
        let q4_l128 = GdnLayout::for_geometry(q4, 128)?;
        let q4_m64 = ProgramSpec {
            name: "qwen4moe_gdn_m64".into(),
            pointers: vec!["x".into(), "replay".into(), "scratch".into()],
            scalar_kinds: vec![b'i', b'i'],
            scratch: Default::default(),
            capacity_rows: 64,
            geometry: json!({
                "key_heads": 16, "value_heads": 48, "head_dim": 128, "max_rows": 64,
                "replay_rows": 128, "replay_bytes": q4_l128.replay_layer_bytes
            }),
        };
        let q4_c128 = ProgramSpec {
            name: "qwen4moe_gdn_commit_m128".into(),
            pointers: ["state", "conv_state", "replay", "tables"].into_iter().map(String::from).collect(),
            scalar_kinds: vec![b'i', b'i', b'i'],
            scratch: Default::default(),
            capacity_rows: 0,
            geometry: json!({
                "key_heads": 16, "value_heads": 48, "channels": q4.conv_width()?,
                "replay_rows": 128, "replay_bytes": q4_l128.replay_layer_bytes
            }),
        };
        assert_eq!(validate_replay_pairing(q4, &[&q4_m64], &q4_c128)?.replay_rows, 128);
        Ok(())
    }

    #[test]
    fn commit_table_validation_rejects_out_of_bounds_and_aliased_active_slots() -> Result<()> {
        // Empty commit is legal.
        validate_commit_table(&[], 0, 16, 128)?;
        // Valid 3-sequence commit including keep=0 no-op sharing a slot with an active entry.
        validate_commit_table(&[0, 1, 0, 0, 4, 8, 4, 3, 0], 3, 16, 128)?;
        // Full 128-row boundary is legal.
        validate_commit_table(&[15, 124, 4], 1, 16, 128)?;
        // Duplicate active (keep > 0) slot must fail closed (concurrent CTA race!).
        assert!(validate_commit_table(&[2, 2, 0, 4, 3, 2], 2, 16, 128).is_err());
        // Out of replay bounds, out of slot bounds, negative fields, wrong table length all fail closed.
        assert!(validate_commit_table(&[0, 125, 4], 1, 16, 128).is_err());
        assert!(validate_commit_table(&[16, 0, 1], 1, 16, 128).is_err());
        assert!(validate_commit_table(&[-1, 0, 1], 1, 16, 128).is_err());
        assert!(validate_commit_table(&[0, -1, 1], 1, 16, 128).is_err());
        assert!(validate_commit_table(&[0, 0, -1], 1, 16, 128).is_err());
        assert!(validate_commit_table(&[0, 0], 1, 16, 128).is_err());

        // Oversized `sequences` whose `3 * sequences` would overflow (and wrap in release)
        // must be rejected cleanly with Err, never panic.
        let overflow_seq = (usize::MAX / 3) + 1;
        let wrapped_len = overflow_seq.wrapping_mul(3);
        let wrapped_table = vec![0i32; wrapped_len];
        assert!(validate_commit_table(&wrapped_table, overflow_seq, 16, usize::MAX).is_err());
        assert!(validate_commit_table(&[], overflow_seq, 16, usize::MAX).is_err());
        let overflow_seq_2 = (usize::MAX / 3) + 2;
        let wrapped_table_2 = vec![0i32; overflow_seq_2.wrapping_mul(3)];
        assert!(validate_commit_table(&wrapped_table_2, overflow_seq_2, 16, usize::MAX).is_err());
        assert!(validate_commit_table(&[], usize::MAX, 16, usize::MAX).is_err());
        assert!(validate_commit_table(&[], usize::MAX / 2, 16, usize::MAX).is_err());
        assert!(validate_commit_table(&[0, i32::MAX, 1], 1, 16, i32::MAX as usize).is_err());

        // MarkLayout::for_recurrent_layers must not panic if gdn_layers carries an oversized count.
        let skewed_map = LayerStateMap {
            layers: vec![LayerStateHome { owner: 0, gdn_ordinal: Some(0) }],
            gdn_layers: vec![usize::MAX],
        };
        let nano_l64 = GdnLayout::for_geometry(nemochonk_nano_gdp(), 64)?;
        let mark = MarkLayout::for_recurrent_layers(&skewed_map, &[0], nano_l64, &[])?;
        assert_eq!(mark.regions.len(), 2);
        Ok(())
    }

    #[test]
    fn encoder_off_does_not_attach_to_process_gpu_turn() {
        let _lock = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        let primary_turn = std::sync::Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let _guard = crate::shared::gpu_turn::install_process_paired_turn(primary_turn);
        assert!(
            Encoder::Off.gpu_turn().is_none(),
            "Encoder::Off must never fall back to the process-wide primary GpuTurn"
        );
    }
}
