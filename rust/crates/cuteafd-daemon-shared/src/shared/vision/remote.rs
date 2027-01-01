//! Bounded cold-path RGB8/BF16 TCP channel; no CUDA work runs on the scheduler.
use super::{EncodeJob as NativeJob, EncoderService};
use cuteafd_core::{AudioKey, ImageKey};
use cuteafd_engine::media::{EncodeJob, EncodeOutput, EncoderClient, EncoderTicket, MediaError};
use cuteafd_loader_io::media::EncoderId;
use std::{
    collections::HashMap,
    io::{Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
// All image descriptors use explicit source/canvas/content metadata. Older
// peers reject this magic before reading a frame with the new field layout.
const MAGIC: &[u8; 8] = b"CAFDVI03";
const MAX_PATCHES: u32 = cuteafd_core::media::MAX_DECLARED_IMAGE_PATCHES;
const MAX_OUTPUT_ROWS: u32 = cuteafd_core::media::MAX_DECLARED_IMAGE_OUTPUT_ROWS;
const MAX_CANVAS_PIXELS: u64 = 64 << 20;
const MAX_WIDTH: u32 = 16_384;
const MAX_ERROR: usize = 1024;
type Result<T> = std::result::Result<T, MediaError>;
fn error(value: impl std::fmt::Display) -> MediaError {
    MediaError::Encoder(value.to_string())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderHandshake {
    pub encoder_id: EncoderId,
    pub max_patches: u32,
    pub max_output_rows: u32,
    pub max_canvas_pixels: u64,
    pub output_width: u32,
    pub patch_size: u32,
    pub merge_size: u32,
    /// Marker rows the encoder writes after each merged row of image rows (0, or 1 for
    /// a span-writing tower: Mistral's `[IMG_BREAK]`/`[IMG_END]`); merge 2 only.
    pub row_markers: u32,
    /// The placement contract, shared by coordinator and every replica.
    pub plan_hash: [u8; 32],
}
impl EncoderHandshake {
    fn validate(&self) -> Result<()> {
        if self.max_patches == 0
            || self.max_patches > MAX_PATCHES
            || self.max_output_rows == 0
            || self.max_output_rows > MAX_OUTPUT_ROWS
            || self.max_canvas_pixels == 0
            || self.max_canvas_pixels > MAX_CANVAS_PIXELS
            || self.output_width == 0
            || self.output_width > MAX_WIDTH
            || ![14, 16, 20].contains(&self.patch_size)
            || ![2, 3, 4].contains(&self.merge_size)
            || (self.merge_size == 3 && (self.patch_size != 14 || self.output_width != 5120))
            || self.row_markers > 1
            || (self.row_markers == 1 && self.merge_size != 2)
        {
            return Err(error("invalid encoder capacity/geometry"));
        }
        Ok(())
    }
    fn compatible(&self, expected: &Self) -> Result<()> {
        self.validate()?;
        expected.validate()?;
        if self.encoder_id != expected.encoder_id
            || self.plan_hash != expected.plan_hash
            || self.output_width != expected.output_width
            || self.patch_size != expected.patch_size
            || self.merge_size != expected.merge_size
            || self.row_markers != expected.row_markers
            || self.max_output_rows < expected.max_output_rows
            || self.max_canvas_pixels < expected.max_canvas_pixels
            || self.max_patches < expected.max_patches
        {
            return Err(error("vision encoder identity/placement/capacity mismatch"));
        }
        Ok(())
    }
    fn write(&self, stream: &mut Wire) -> Result<()> {
        stream.write_all(MAGIC).map_err(error)?;
        stream.write_all(&self.encoder_id.0).map_err(error)?;
        stream.write_all(&self.plan_hash).map_err(error)?;
        for value in [
            self.max_patches,
            self.output_width,
            self.patch_size,
            self.merge_size,
        ] {
            put_u32(stream, value)?;
        }
        put_u32(stream, self.row_markers)?;
        put_u32(stream, self.max_output_rows)?;
        put_u64(stream, self.max_canvas_pixels)?;
        Ok(())
    }
    fn tokens(&self, h: u32, w: u32) -> u64 {
        if self.merge_size == 3 {
            u64::from(h.div_ceil(3)) * (u64::from(w.div_ceil(3)) + 1) + 2
        } else {
            cuteafd_core::media::ImageTokenGeometry {
                merge: self.merge_size,
                row_markers: self.row_markers,
            }
            .extent([1, h, w])
            .map_or(0, |(_, _, rows)| rows as u64)
        }
    }
    pub(super) fn image_limits(&self) -> cuteafd_core::media::ImageEncodeLimits {
        cuteafd_core::media::ImageEncodeLimits {
            max_patches: self.max_patches,
            max_output_rows: self.max_output_rows,
            max_canvas_pixels: self.max_canvas_pixels,
            geometry: cuteafd_core::media::ImageTokenGeometry {
                merge: self.merge_size,
                row_markers: self.row_markers,
            },
        }
    }
    fn validate_frame(
        &self,
        grid: [u32; 3],
        pixels: cuteafd_core::media::ImagePixels,
        tokens: u64,
        bytes: u64,
    ) -> Result<()> {
        if self.merge_size != 3 {
            return self
                .image_limits()
                .validate(grid, pixels, tokens, bytes)
                .map_err(|_| MediaError::Features);
        }
        let [t, h, w] = grid;
        let patches = u64::from(h) * u64::from(w);
        let canvas = u64::from(pixels.canvas[0]) * u64::from(pixels.canvas[1]);
        let payload = canvas
            .checked_mul(3)
            .and_then(|n| n.checked_mul(if self.merge_size == 3 { 2 } else { 1 }));
        if t != 1
            || h == 0
            || w == 0
            || patches > u64::from(self.max_patches)
            || (self.merge_size != 3 && (h % self.merge_size != 0 || w % self.merge_size != 0))
            || !pixels.valid()
            || canvas > self.max_canvas_pixels
            || payload != Some(bytes)
            || tokens == 0
            || tokens > u64::from(self.max_output_rows)
            || tokens != self.tokens(h, w)
        {
            return Err(MediaError::Features);
        }
        Ok(())
    }
    fn validate_job(&self, job: &EncodeJob) -> Result<usize> {
        if self.merge_size != 3 {
            job.validate()?;
        }
        let (grid, rgb8) = job.image_input()?;
        self.validate_frame(
            grid,
            job.pixels(self.patch_size)?,
            job.tokens as u64,
            rgb8.len() as u64,
        )?;
        if job.hidden_width != self.output_width as usize {
            return Err(MediaError::Features);
        }
        job.feature_bytes()
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioHandshake {
    pub encoder_id: EncoderId,
    pub plan_hash: [u8; 32],
    pub max_samples: u32,
    pub output_width: u32,
    pub geometry: cuteafd_core::media::AudioTokenGeometry,
}
#[derive(Clone, Debug)]
enum Handshake {
    Image(EncoderHandshake),
    Audio(AudioHandshake),
}
impl From<EncoderHandshake> for Handshake {
    fn from(value: EncoderHandshake) -> Self {
        Self::Image(value)
    }
}
impl From<AudioHandshake> for Handshake {
    fn from(value: AudioHandshake) -> Self {
        Self::Audio(value)
    }
}
impl Handshake {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Image(value) => value.validate(),
            Self::Audio(value) => {
                cuteafd_loader_io::media::audio::AudioGeometry::for_policy(
                    value.max_samples as usize,
                    value.geometry,
                )
                .map_err(error)?;
                let valid_width = match value.geometry {
                    cuteafd_core::media::AudioTokenGeometry::MimoRvq => {
                        [4096, 6144].contains(&value.output_width)
                    }
                    cuteafd_core::media::AudioTokenGeometry::PcmPatches {
                        samples_per_token: 1920,
                    } => value.output_width == 8192,
                    _ => false,
                };
                if !valid_width {
                    return Err(error("invalid audio output width"));
                }
                Ok(())
            }
        }
    }
    fn compatible(&self, expected: &Self) -> Result<()> {
        self.validate()?;
        expected.validate()?;
        match (self, expected) {
            (Self::Image(actual), Self::Image(expected)) => actual.compatible(expected),
            (Self::Audio(actual), Self::Audio(expected))
                if actual.encoder_id == expected.encoder_id
                    && actual.plan_hash == expected.plan_hash
                    && actual.output_width == expected.output_width
                    && actual.geometry == expected.geometry
                    && actual.max_samples >= expected.max_samples =>
            {
                Ok(())
            }
            _ => Err(error(
                "encoder modality/identity/placement/capacity mismatch",
            )),
        }
    }
    fn write(&self, stream: &mut Wire) -> Result<()> {
        match self {
            Self::Image(value) => value.write(stream),
            Self::Audio(value) => {
                stream.write_all(b"CAFDAU01").map_err(error)?;
                stream.write_all(&value.encoder_id.0).map_err(error)?;
                stream.write_all(&value.plan_hash).map_err(error)?;
                let policy = match value.geometry {
                    cuteafd_core::media::AudioTokenGeometry::MimoRvq => 4,
                    cuteafd_core::media::AudioTokenGeometry::PcmPatches { samples_per_token } => {
                        samples_per_token as u32
                    }
                };
                for n in [value.max_samples, value.output_width, 24000, policy] {
                    put_u32(stream, n)?;
                }
                Ok(())
            }
        }
    }
    fn read(stream: &mut Wire) -> Result<Self> {
        let magic = read_array::<8>(stream)?;
        if &magic != MAGIC && &magic != b"CAFDAU01" {
            return Err(error("unsupported encoder wire version"));
        }
        let encoder_id = EncoderId(read_array(stream)?);
        let plan_hash = read_array(stream)?;
        let [capacity, output_width, patch, merge] = [
            get_u32(stream)?,
            get_u32(stream)?,
            get_u32(stream)?,
            get_u32(stream)?,
        ];
        let value = if &magic == MAGIC {
            let row_markers = get_u32(stream)?;
            let max_output_rows = get_u32(stream)?;
            let max_canvas_pixels = get_u64(stream)?;
            Self::Image(EncoderHandshake {
                encoder_id,
                plan_hash,
                max_patches: capacity,
                output_width,
                patch_size: patch,
                merge_size: merge,
                row_markers,
                max_output_rows,
                max_canvas_pixels,
            })
        } else if &magic == b"CAFDAU01" && patch == 24000 && [4, 1920].contains(&merge) {
            Self::Audio(AudioHandshake {
                encoder_id,
                plan_hash,
                max_samples: capacity,
                output_width,
                geometry: if merge == 4 {
                    cuteafd_core::media::AudioTokenGeometry::MimoRvq
                } else {
                    cuteafd_core::media::AudioTokenGeometry::PcmPatches {
                        samples_per_token: merge as usize,
                    }
                },
            })
        } else {
            return Err(error("unsupported encoder wire version/geometry"));
        };
        value.validate()?;
        Ok(value)
    }
    fn validate_job(&self, job: &EncodeJob) -> Result<usize> {
        match self {
            Self::Image(value) => value.validate_job(job),
            Self::Audio(value) => {
                let cuteafd_engine::media::EncodeInput::Audio { pcm, .. } = &job.input else {
                    return Err(error("audio peer refuses image"));
                };
                let geometry = cuteafd_loader_io::media::audio::AudioGeometry::for_policy(
                    pcm.len(),
                    value.geometry,
                )
                .map_err(error)?;
                if !matches!(&job.input, cuteafd_engine::media::EncodeInput::Audio { geometry, .. } if *geometry == value.geometry)
                    || !job.key.is_audio()
                    || pcm.len() > value.max_samples as usize
                    || pcm.iter().any(|v| !v.is_finite())
                    || job.tokens != geometry.tokens
                    || job.hidden_width != value.output_width as usize
                {
                    return Err(error("invalid canonical audio PCM/output geometry"));
                }
                job.feature_bytes()
            }
        }
    }
}
fn read_array<const N: usize>(s: &mut Wire) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    s.read_exact(&mut bytes).map_err(error)?;
    Ok(bytes)
}
fn get_u32(s: &mut Wire) -> Result<u32> {
    Ok(u32::from_le_bytes(read_array(s)?))
}
fn get_u64(s: &mut Wire) -> Result<u64> {
    Ok(u64::from_le_bytes(read_array(s)?))
}
fn put_u32(s: &mut Wire, n: u32) -> Result<()> {
    s.write_all(&n.to_le_bytes()).map_err(error)
}
fn put_u64(s: &mut Wire, n: u64) -> Result<()> {
    s.write_all(&n.to_le_bytes()).map_err(error)
}
// Each handshake/frame has one absolute deadline, even when bytes trickle in.
struct Wire {
    socket: TcpStream,
    timeout: Duration,
    deadline: Instant,
}
impl Wire {
    fn new(socket: TcpStream, timeout: Duration) -> Result<Self> {
        configure(&socket, timeout)?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| error("vision timeout too large"))?;
        Ok(Self {
            socket,
            timeout,
            deadline,
        })
    }
    fn frame(&mut self) {
        self.deadline = Instant::now() + self.timeout;
    }
    fn remaining(&self) -> std::io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::TimedOut, "vision frame deadline")
            })
    }
}
impl Read for Wire {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.socket.set_read_timeout(Some(self.remaining()?))?;
        self.socket.read(bytes)
    }
}
impl Write for Wire {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.socket.set_write_timeout(Some(self.remaining()?))?;
        self.socket.write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.socket.flush()
    }
}
fn configure(s: &TcpStream, timeout: Duration) -> Result<()> {
    if timeout.is_zero() {
        return Err(error("vision timeout must be positive"));
    }
    s.set_nodelay(true).map_err(error)?;
    s.set_read_timeout(Some(timeout)).map_err(error)?;
    s.set_write_timeout(Some(timeout)).map_err(error)
}
mod ling;
enum Queued { Media(Work), Clip(ling::Clip) }
struct Work {
    job: EncodeJob,
    reply: mpsc::SyncSender<Result<EncodeOutput>>,
    cancelled: Arc<AtomicBool>,
}
struct Replica {
    queue: Option<mpsc::SyncSender<Queued>>,
    clip: Arc<()>,
    socket: TcpStream,
    failed: Arc<AtomicBool>,
    owner: Option<JoinHandle<()>>,
}
struct OwnerHealth(Arc<AtomicBool>);
impl Drop for OwnerHealth {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
struct Pending {
    result: mpsc::Receiver<Result<EncodeOutput>>,
    cancelled: Arc<AtomicBool>,
}
/// A persistent connection and bounded owner queue per replica. The constructor
/// is a readiness barrier: all EncoderIds are verified before API vision is enabled.
pub struct RemoteEncoder {
    healthy: Arc<AtomicBool>,
    handshake: Handshake,
    replicas: Vec<Replica>,
    pending: HashMap<EncoderTicket, Pending>,
    next: u64,
    round_robin: usize,
}
impl RemoteEncoder {
    pub fn connect(
        addresses: Vec<SocketAddr>,
        expected: EncoderHandshake,
        timeout: Duration,
    ) -> Result<Self> {
        Self::connect_peer(addresses, expected.into(), timeout)
    }
    pub fn connect_audio(
        addresses: Vec<SocketAddr>,
        expected: AudioHandshake,
        timeout: Duration,
    ) -> Result<Self> {
        Self::connect_peer(addresses, expected.into(), timeout)
    }
    fn connect_peer(
        addresses: Vec<SocketAddr>,
        expected: Handshake,
        timeout: Duration,
    ) -> Result<Self> {
        expected.validate()?;
        if addresses.is_empty() || addresses.len() > 8 {
            return Err(error("vision needs 1..8 replicas"));
        }
        let mut this = Self {
            healthy: Arc::new(AtomicBool::new(true)),
            handshake: expected.clone(),
            replicas: vec![],
            pending: HashMap::new(),
            next: 0,
            round_robin: 0,
        };
        for address in addresses {
            let mut stream = Wire::new(
                TcpStream::connect_timeout(&address, timeout).map_err(error)?,
                timeout,
            )?;
            Handshake::read(&mut stream)?.compatible(&expected)?;
            expected.write(&mut stream)?;
            if get_u32(&mut stream)? != 0 {
                return Err(error("vision encoder rejected handshake"));
            }
            let socket = stream.socket.try_clone().map_err(error)?;
            let failed = Arc::new(AtomicBool::new(false));
            let failure = failed.clone();
            let health = this.healthy.clone();
            let (queue, jobs) = mpsc::sync_channel::<Queued>(128);
            let expected = expected.clone();
            let owner = thread::Builder::new()
                .name("remote-vision-owner".into())
                .spawn(move || {
                    // Any owner exit (including panic) permanently closes vision admission.
                    let _health = OwnerHealth(health);
                    loop {
                        let work = match jobs.recv_timeout(Duration::from_secs(2)) {
                            Ok(work) => work,
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if !failure.load(Ordering::Acquire) {
                                    if let Err(error) = ping(&mut stream) {
                                        tracing::warn!(%address, %error, "vision encoder heartbeat failed");
                                        failure.store(true, Ordering::Release);
                                        _health.0.store(false, Ordering::Release);
                                    }
                                }
                                continue;
                            }
                        };
                        let work = match work {
                            Queued::Media(work)=>work,
                            Queued::Clip(clip)=>{
                                if failure.load(Ordering::Acquire) { continue; }
                                if let Err(error)=clip.exchange(&mut stream) {
                                    tracing::warn!(%address,%error,"Ling clip exchange failed");
                                    failure.store(true, Ordering::Release);
                                    _health.0.store(false, Ordering::Release);
                                    break;
                                }
                                continue;
                            }
                        };
                        if work.cancelled.load(Ordering::Acquire) {
                            continue;
                        }
                        let result = if failure.load(Ordering::Acquire) {
                            Err(error("vision encoder unavailable"))
                        } else {
                            exchange(&mut stream, &work.job, &expected)
                        };
                        if let Err(error) = &result {
                            tracing::warn!(%address, %error, "vision encoder exchange failed");
                            failure.store(true, Ordering::Release);
                            _health.0.store(false, Ordering::Release);
                        }
                        if !work.cancelled.load(Ordering::Acquire) {
                            let _ = work.reply.send(result);
                        }
                    }
                })
                .map_err(error)?;
            this.replicas.push(Replica {
                queue: Some(queue),
                clip: Arc::new(()),
                socket,
                failed,
                owner: Some(owner),
            });
        }
        Ok(this)
    }
    /// Image requests fail closed after a wire error; text needs no encoder.
    pub fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }
    /// Live health without a scheduler lock, including while it sleeps.
    pub fn health_handle(&self) -> Arc<AtomicBool> {
        self.healthy.clone()
    }
    pub fn ready(&self) -> bool {
        !self.replicas.is_empty() && self.healthy()
    }
}
impl EncoderClient for RemoteEncoder {
    fn submit(&mut self, job: EncodeJob) -> Result<EncoderTicket> {
        if !self.healthy() {
            return Err(error("vision encoder unavailable"));
        }
        self.handshake.validate_job(&job)?;
        let replica = self.round_robin % self.replicas.len();
        self.round_robin = self.round_robin.wrapping_add(1);
        let replica = &self.replicas[replica];
        if replica.failed.load(Ordering::Acquire) {
            return Err(error("vision encoder unavailable"));
        }
        let ticket = EncoderTicket(self.next);
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| error("vision ticket exhausted"))?;
        let (reply, result) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        replica
            .queue
            .as_ref()
            .ok_or_else(|| error("vision encoder stopped"))?
            .try_send(Queued::Media(Work {
                job,
                reply,
                cancelled: cancelled.clone(),
            }))
            .map_err(|failure| match failure {
                mpsc::TrySendError::Full(_) => MediaError::QueueFull,
                mpsc::TrySendError::Disconnected(_) => error("vision encoder unavailable"),
            })?;
        self.pending.insert(ticket, Pending { result, cancelled });
        Ok(ticket)
    }
    fn poll(&mut self, ticket: EncoderTicket) -> Option<Result<EncodeOutput>> {
        let result = match self.pending.get(&ticket)?.result.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err(error("vision encoder unavailable")),
        };
        self.pending.remove(&ticket);
        Some(result)
    }
    fn cancel(&mut self, ticket: EncoderTicket) {
        if let Some(pending) = self.pending.remove(&ticket) {
            pending.cancelled.store(true, Ordering::Release);
        }
    }
}
impl Drop for RemoteEncoder {
    fn drop(&mut self) {
        for pending in self.pending.values() {
            pending.cancelled.store(true, Ordering::Release);
        }
        for r in &mut self.replicas {
            r.queue.take();
            let _ = r.socket.shutdown(Shutdown::Both);
        }
        for r in &mut self.replicas {
            if let Some(owner) = r.owner.take() {
                let _ = owner.join();
            }
        }
    }
}
fn ping(s: &mut Wire) -> Result<()> {
    s.frame();
    put_u32(s, 0)?;
    if get_u32(s)? != 0 {
        return Err(error("vision heartbeat failed"));
    }
    Ok(())
}
fn exchange(s: &mut Wire, job: &EncodeJob, handshake: &Handshake) -> Result<EncodeOutput> {
    s.frame();
    match &job.input {
        cuteafd_engine::media::EncodeInput::Image { grid, rgb8, .. } => {
            put_u32(s, 1)?;
            s.write_all(job.key.bytes()).map_err(error)?;
            for &n in grid {
                put_u32(s, n)?;
            }
            let Handshake::Image(handshake) = handshake else {
                return Err(error("image job on audio wire"));
            };
            let pixels = job.pixels(handshake.patch_size)?;
            for value in pixels
                .source
                .into_iter()
                .chain(pixels.canvas)
                .chain(pixels.content)
            {
                put_u32(s, value)?;
            }
            put_u64(s, job.tokens as u64)?;
            put_u64(s, rgb8.len() as u64)?;
            s.write_all(rgb8).map_err(error)?;
        }
        cuteafd_engine::media::EncodeInput::Audio { pcm, .. } => {
            put_u32(s, 2)?;
            s.write_all(job.key.bytes()).map_err(error)?;
            put_u32(s, pcm.len() as u32)?;
            put_u64(s, job.tokens as u64)?;
            put_u64(s, pcm.len() as u64 * 4)?;
            let bytes = pcm.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            s.write_all(&bytes).map_err(error)?;
        }
    }
    let status = get_u32(s)?;
    let bytes = read_array(s)?;
    let key: cuteafd_core::MediaKey = if job.key.is_audio() {
        AudioKey(bytes).into()
    } else {
        ImageKey(bytes).into()
    };
    let elapsed_ms = get_u64(s)? as f64 / 1_000_000.0;
    let len = get_u64(s)?;
    if key != job.key {
        return Err(error("vision reply key mismatch"));
    }
    let expected = job.feature_bytes()?;
    if status == 0 && len != expected as u64 || status != 0 && len > MAX_ERROR as u64 {
        return Err(error("vision reply length mismatch"));
    }
    let mut bytes = vec![0; len as usize];
    s.read_exact(&mut bytes).map_err(error)?;
    if status != 0 {
        return Err(error(String::from_utf8_lossy(&bytes)));
    }
    Ok(EncodeOutput {
        key,
        features: bytes.into(),
        elapsed_ms,
    })
}

/// Network owner is separate from the resident CUDA owner; same process/context.
/// Shutdown interrupts sockets, joins the network thread, then drains CUDA work.
pub struct EncoderServer {
    stop: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<TcpStream>>>,
    owner: Option<JoinHandle<()>>,
    pub address: SocketAddr,
}
impl EncoderServer {
    pub fn start(
        address: SocketAddr,
        handshake: EncoderHandshake,
        service: EncoderService,
        lut: Arc<[f32; 768]>,
        timeout: Duration,
    ) -> Result<Self> {
        Self::start_shared(address, handshake, Arc::new(service), lut, timeout)
    }
    pub fn start_shared(
        address: SocketAddr,
        handshake: EncoderHandshake,
        service: Arc<EncoderService>,
        lut: Arc<[f32; 768]>,
        timeout: Duration,
    ) -> Result<Self> {
        Self::start_vision(address,handshake,service,lut,timeout,false)
    }
    pub(super) fn start_vision(
        address: SocketAddr,
        handshake: EncoderHandshake,
        service: Arc<EncoderService>,
        lut: Arc<[f32; 768]>,
        timeout: Duration,
        ling_video:bool,
    ) -> Result<Self> {
        handshake.validate()?;
        let health = service.clone();
        let patch_size = handshake.patch_size;
        Self::start_with_video(
            ling_video.then(||(service.clone(),lut.clone())),
            address,
            handshake.into(),
            timeout,
            move || health.healthy(),
            move |job| {
                let (grid, rgb8) = job.image_input()?;
                let ticket = service
                    .submit(NativeJob {
                        rgb: rgb8.clone(),
                        grid: [grid[1] as usize, grid[2] as usize],
                        pixels: Some(job.pixels(patch_size)?),
                        lut: lut.clone(),
                        output: vec![0; job.tokens * job.hidden_width],
                    })
                    .map_err(error)?;
                // The owner retains all buffers until its stream has drained, even
                // when a peer disappears. A deadline closes TCP, not CUDA lifetimes.
                let output = loop {
                    match ticket.poll().map_err(error)? {
                        Some(output) => break output,
                        None => thread::sleep(Duration::from_millis(1)),
                    }
                };
                let mut bytes = Vec::with_capacity(output.len() * 2);
                for n in output {
                    bytes.extend_from_slice(&n.to_le_bytes());
                }
                Ok(EncodeOutput {
                    key: job.key,
                    features: bytes.into(),
                    elapsed_ms: ticket.encode_ms(),
                })
            },
        )
    }
    pub fn start_audio(
        address: SocketAddr,
        handshake: AudioHandshake,
        service: EncoderService,
        timeout: Duration,
    ) -> Result<Self> {
        Self::start_audio_shared(address, handshake, Arc::new(service), timeout)
    }
    pub fn start_audio_shared(
        address: SocketAddr,
        handshake: AudioHandshake,
        service: Arc<EncoderService>,
        timeout: Duration,
    ) -> Result<Self> {
        let health = service.clone();
        Self::start_backend(
            address,
            handshake.into(),
            timeout,
            move || health.healthy(),
            move |job| {
                let cuteafd_engine::media::EncodeInput::Audio { pcm, .. } = &job.input else {
                    return Err(error("audio peer refuses image"));
                };
                let rows = job.tokens * job.hidden_width;
                let ticket = service
                    .submit_audio(super::audio::AudioEncodeJob {
                        pcm: pcm.clone(),
                        output: vec![0; rows],
                        fp32_scratch: if service.audio_geometry().is_some_and(|g| g.is_mimo()) {
                            vec![0.0; rows]
                        } else {
                            Vec::new()
                        },
                    })
                    .map_err(error)?;
                let output = loop {
                    match ticket.poll().map_err(error)? {
                        Some(output) => break output,
                        None => thread::sleep(Duration::from_millis(1)),
                    }
                };
                let bytes = output
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>();
                Ok(EncodeOutput {
                    key: job.key,
                    features: bytes.into(),
                    elapsed_ms: ticket.encode_ms(),
                })
            },
        )
    }
    /// Family edge backend; transport, heartbeat and bounded frames stay shared.
    pub fn start_image_backend<F, H>(
        address: SocketAddr,
        handshake: EncoderHandshake,
        timeout: Duration,
        healthy: H,
        encode: F,
    ) -> Result<Self>
    where
        F: FnMut(&EncodeJob) -> Result<EncodeOutput> + Send + 'static,
        H: Fn() -> bool + Send + 'static,
    {
        Self::start_backend(address, handshake.into(), timeout, healthy, encode)
    }

    fn start_backend<F, H>(
        address: SocketAddr,
        handshake: Handshake,
        timeout: Duration,
        healthy: H,
        encode: F,
    ) -> Result<Self>
    where
        F: FnMut(&EncodeJob) -> Result<EncodeOutput> + Send + 'static,
        H: Fn() -> bool + Send + 'static,
    {
        Self::start_with_video(None,address,handshake,timeout,healthy,encode)
    }
    fn start_with_video<F, H>(
        video: Option<ling::Owner>,
        address: SocketAddr,
        handshake: Handshake,
        timeout: Duration,
        healthy: H,
        mut encode: F,
    ) -> Result<Self>
    where
        F: FnMut(&EncodeJob) -> Result<EncodeOutput> + Send + 'static,
        H: Fn() -> bool + Send + 'static,
    {
        handshake.validate()?;
        let listener = TcpListener::bind(address).map_err(error)?;
        listener.set_nonblocking(true).map_err(error)?;
        let address = listener.local_addr().map_err(error)?;
        let stop = Arc::new(AtomicBool::new(false));
        let socket = Arc::new(Mutex::new(None));
        let stopped = stop.clone();
        let active = socket.clone();
        let owner = thread::Builder::new()
            .name("vision-tcp-server".into())
            .spawn(move || {
                while !stopped.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if let Ok(copy) = stream.try_clone() {
                                *active.lock().unwrap() = Some(copy);
                            }
                            let result = Wire::new(stream, timeout).and_then(|mut stream| {
                                handshake
                                    .write(&mut stream)
                                    .and_then(|()| Handshake::read(&mut stream))
                                    .and_then(|expected| handshake.compatible(&expected))
                                    .and_then(|()| {
                                        if !healthy() {
                                            return Err(error("vision encoder unavailable"));
                                        }
                                        put_u32(&mut stream, 0)
                                    })
                                    .and_then(|()| {
                                        serve_connection(
                                            &mut stream,
                                            &handshake,
                                            &stopped,
                                            &healthy,
                                            &mut encode,
                                            video.as_ref(),
                                        )
                                    })
                            });
                            if let Err(e) = result {
                                tracing::warn!(%e, "vision peer closed/failed");
                            }
                            active.lock().unwrap().take();
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2))
                        }
                        Err(e) => {
                            tracing::error!(%e, "vision listener failed");
                            break;
                        }
                    }
                }
            })
            .map_err(error)?;
        Ok(Self {
            stop,
            socket,
            owner: Some(owner),
            address,
        })
    }
}
impl Drop for EncoderServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(s) = self.socket.lock().unwrap().as_ref() {
            let _ = s.shutdown(Shutdown::Both);
        }
        if let Some(owner) = self.owner.take() {
            let _ = owner.join();
        }
    }
}
fn serve_connection<F, H>(
    s: &mut Wire,
    handshake: &Handshake,
    stop: &AtomicBool,
    healthy: &H,
    encode: &mut F,
    video: Option<&ling::Owner>,
) -> Result<()>
where
    F: FnMut(&EncodeJob) -> Result<EncodeOutput>,
    H: Fn() -> bool,
{
    while !stop.load(Ordering::Acquire) {
        s.frame();
        let opcode = get_u32(s)?;
        if !healthy() {
            return Err(error("vision encoder unavailable"));
        }
        if opcode == 0 {
            put_u32(s, 0)?;
            continue;
        }
        if let (ling::GRID,Handshake::Image(hs),Some(owner))=(opcode,handshake,video) {
            ling::serve(s,hs,owner)?;
            continue;
        }
        let job = match (opcode, handshake) {
            (1, Handshake::Image(handshake)) => {
                let key: cuteafd_core::MediaKey = ImageKey(read_array(s)?).into();
                let grid = [get_u32(s)?, get_u32(s)?, get_u32(s)?];
                let pixels = cuteafd_core::media::ImagePixels {
                    source: [get_u32(s)?, get_u32(s)?],
                    canvas: [get_u32(s)?, get_u32(s)?],
                    content: [get_u32(s)?, get_u32(s)?, get_u32(s)?, get_u32(s)?],
                };
                let tokens = get_u64(s)?;
                let len = get_u64(s)?;
                handshake.validate_frame(grid, pixels, tokens, len)?;
                let mut rgb = vec![0; len as usize];
                s.read_exact(&mut rgb).map_err(error)?;
                let mut job = EncodeJob::image_with_pixels(
                    match key {
                        cuteafd_core::MediaKey::Image(key) => key,
                        _ => unreachable!(),
                    },
                    grid,
                    rgb.into(),
                    pixels,
                    tokens as usize,
                    handshake.output_width as usize,
                );
                // V4.1 carries normalized BF16 patch bytes, not an RGB8 canvas.
                if handshake.merge_size == 3 {
                    if pixels
                        != cuteafd_core::media::ImagePixels::full(
                            grid[2] * handshake.patch_size,
                            grid[1] * handshake.patch_size,
                        )
                    {
                        return Err(error("V4.1 patch frames cannot carry pixel padding"));
                    }
                    if let cuteafd_engine::media::EncodeInput::Image { pixels, .. } = &mut job.input
                    {
                        *pixels = None;
                    }
                }
                job
            }
            (2, Handshake::Audio(handshake)) => {
                let key = AudioKey(read_array(s)?);
                let samples = get_u32(s)? as usize;
                let tokens = get_u64(s)?;
                let len = get_u64(s)?;
                let geometry = cuteafd_loader_io::media::audio::AudioGeometry::for_policy(
                    samples,
                    handshake.geometry,
                )
                .map_err(error)?;
                if samples > handshake.max_samples as usize
                    || tokens != geometry.tokens as u64
                    || len != samples as u64 * 4
                {
                    return Err(error("invalid audio frame before allocation"));
                }
                let mut bytes = vec![0; len as usize];
                s.read_exact(&mut bytes).map_err(error)?;
                let pcm = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                EncodeJob::audio_with_geometry(
                    key,
                    pcm.into(),
                    tokens as usize,
                    handshake.output_width as usize,
                    handshake.geometry,
                )
            }
            _ => return Err(error("encoder peer refuses job modality")),
        };
        handshake.validate_job(&job)?;
        let key = job.key;
        let result = encode(&job).and_then(|output| {
            if output.key != key
                || output.features.len() != job.feature_bytes()?
                || !output.elapsed_ms.is_finite()
                || output.elapsed_ms < 0.0
            {
                Err(error("invalid vision backend output"))
            } else {
                Ok(output)
            }
        });
        // Encoding drains independently of the wire deadline; sending gets a fresh bound.
        s.frame();
        let (status, elapsed, bytes) = match result {
            Ok(output) => (0, (output.elapsed_ms * 1_000_000.0) as u64, output.features),
            Err(e) => (
                1,
                0,
                Arc::from(
                    e.to_string()
                        .as_bytes()
                        .iter()
                        .take(MAX_ERROR)
                        .copied()
                        .collect::<Vec<_>>(),
                ),
            ),
        };
        put_u32(s, status)?;
        s.write_all(key.bytes()).map_err(error)?;
        put_u64(s, elapsed)?;
        put_u64(s, bytes.len() as u64)?;
        s.write_all(&bytes).map_err(error)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_engine::media::FakeEncoder;
    /// Wire, connect and poll bounds for exchanges that succeed or fail by
    /// content: generous so a loaded host never turns them into timeouts.
    const IO: Duration = Duration::from_secs(30);
    #[test]
    fn exact_declared_kimi_padding_capacity_roundtrips_without_wire_change() {
        use cuteafd_loader_io::media::vision_contracts::kimi::{MAX_IMAGE_PATCHES,MAX_IMAGE_TOKENS,MAX_IMAGE_CANVAS_PIXELS};
        assert_eq!(MAGIC,b"CAFDVI03");
        assert_eq!(MAX_PATCHES,MAX_IMAGE_PATCHES);assert_eq!(MAX_OUTPUT_ROWS,MAX_IMAGE_TOKENS);
        let mut declared=handshake();declared.max_patches=MAX_IMAGE_PATCHES;
        declared.max_output_rows=MAX_IMAGE_TOKENS;declared.max_canvas_pixels=MAX_IMAGE_CANVAS_PIXELS;
        declared.patch_size=14;declared.merge_size=2;declared.output_width=7168;declared.validate().unwrap();
        let geometry=cuteafd_core::media::ImagePixels {source:[7069,1833],canvas:[7084,1848],content:[0,0,7069,1833]};
        let job=EncodeJob::image_with_pixels(ImageKey([8;32]),[1,132,506],
            vec![0;7084*1848*3].into(),geometry,MAX_IMAGE_TOKENS as usize,7168);
        declared.validate_job(&job).unwrap();
        let mut smaller=declared.clone();smaller.max_patches=65536;smaller.max_output_rows=16384;
        assert!(smaller.validate_job(&job).is_err());
        declared.max_output_rows+=1;assert!(declared.validate().is_err());
    }
    #[test]
    fn source_geometry_roundtrips_and_declared_capacity_is_enforced() {
        let mut h = handshake();
        h.max_patches = 65536;
        h.max_output_rows = 16384;
        h.max_canvas_pixels = 64 << 20;
        h.validate().unwrap();
        let pixels = cuteafd_core::media::ImagePixels {
            source: [896, 812],
            canvas: [32, 32],
            content: [1, 2, 29, 28],
        };
        let job = EncodeJob::image_with_pixels(
            ImageKey([8; 32]),
            [1, 256, 256],
            vec![1; 32 * 32 * 3].into(),
            pixels,
            16384,
            4096,
        );
        h.validate_job(&job).unwrap();
        let expected = pixels;
        let server = EncoderServer::start_image_backend(
            "127.0.0.1:0".parse().unwrap(),
            h.clone(),
            IO,
            || true,
            move |job| {
                assert_eq!(job.pixels(16).unwrap(), expected);
                Ok(EncodeOutput {
                    key: job.key,
                    features: vec![0; job.feature_bytes()?].into(),
                    elapsed_ms: 0.0,
                })
            },
        )
        .unwrap();
        // Small explicit row count exercises actual transport without a large feature allocation.
        let job = EncodeJob::image_with_pixels(
            ImageKey([8; 32]),
            [1, 4, 4],
            vec![1; 32 * 32 * 3].into(),
            pixels,
            4,
            4096,
        );
        let mut client =
            RemoteEncoder::connect(vec![server.address], h.clone(), IO)
                .unwrap();
        let ticket = client.submit(job).unwrap();
        let end = Instant::now() + IO;
        loop {
            if let Some(result) = client.poll(ticket) {
                result.unwrap();
                break;
            }
            assert!(Instant::now() < end);
            thread::yield_now();
        }
        let mut too_small = h.clone();
        too_small.max_output_rows = 3;
        assert!(h.compatible(&too_small).is_ok());
        assert!(too_small.compatible(&h).is_err());
        assert!(h.validate_frame([1, 4, 4], pixels, 4, 1).is_err());
        let mut invalid = pixels;
        invalid.content = [u32::MAX, 0, 1, 1];
        assert!(h
            .validate_frame([1, 4, 4], invalid, 4, 32 * 32 * 3)
            .is_err());
        assert!(h.validate_frame([2, 4, 4], pixels, 4, 32 * 32 * 3).is_err());
    }
    #[test]
    fn old_image_wire_versions_fail_before_frame_fields_are_read() {
        for magic in [b"CAFDVI01", b"CAFDVI02", b"CAFDV401"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (peer, _) = listener.accept().unwrap();
            socket.write_all(magic).unwrap();
            let mut wire = Wire::new(peer, IO).unwrap();
            assert!(Handshake::read(&mut wire)
                .unwrap_err()
                .to_string()
                .contains("wire version"));
        }
    }
    #[test]
    fn rgb_wire_handshake_and_payload_remain_identical() {
        // Every RGB tower uses the same versioned pixel descriptor.
        for patch in [16u32, 14] {
            let mut h = handshake();
            h.patch_size = patch;
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut peer, _) = listener.accept().unwrap();
            let mut wire = Wire::new(socket, IO).unwrap();
            h.write(&mut wire).unwrap();
            let mut actual = vec![0; 104];
            peer.read_exact(&mut actual).unwrap();
            let mut expected = b"CAFDVI03".to_vec();
            expected.extend_from_slice(&[7; 32]);
            expected.extend_from_slice(&[9; 32]);
            for n in [16384u32, 4096, patch, 2, 0, 4096] {
                expected.extend_from_slice(&n.to_le_bytes());
            }
            expected.extend_from_slice(&(16384u64 * 16 * 16).to_le_bytes());
            assert_eq!(actual, expected);
            let job = EncodeJob::image(
                ImageKey([3; 32]),
                [1, 2, 2],
                vec![11; (4 * patch * patch * 3) as usize].into(),
                1,
                4096,
            );
            let mut expected = 1u32.to_le_bytes().to_vec();
            expected.extend_from_slice(&[3; 32]);
            for n in [1u32, 2, 2] {
                expected.extend_from_slice(&n.to_le_bytes());
            }
            for n in [
                2 * patch,
                2 * patch,
                2 * patch,
                2 * patch,
                0,
                0,
                2 * patch,
                2 * patch,
            ] {
                expected.extend_from_slice(&n.to_le_bytes());
            }
            expected.extend_from_slice(&1u64.to_le_bytes());
            expected.extend_from_slice(&(4u64 * u64::from(patch).pow(2) * 3).to_le_bytes());
            expected.extend_from_slice(&vec![11; (4 * patch * patch * 3) as usize]);
            let owner = thread::spawn(move || {
                let mut actual = vec![0; expected.len()];
                peer.read_exact(&mut actual).unwrap();
                assert_eq!(actual, expected);
                peer.write_all(&0u32.to_le_bytes()).unwrap();
                peer.write_all(&[3; 32]).unwrap();
                peer.write_all(&0u64.to_le_bytes()).unwrap();
                peer.write_all(&8192u64.to_le_bytes()).unwrap();
                peer.write_all(&vec![0; 8192]).unwrap();
            });
            exchange(&mut wire, &job, &Handshake::Image(h)).unwrap();
            owner.join().unwrap();
        }
    }
    /// Mistral's Pixtral span: (h/2) x (w/2 + 1) rows on its own wire tag; existing towers keep
    /// the common descriptor carries row-marker geometry explicitly.
    #[test]
    fn row_marker_spans_count_their_breaks_on_their_own_wire_tag() {
        let mut h = handshake();
        h.patch_size = 14;
        h.output_width = 6144;
        h.max_patches = 12_100;
        h.row_markers = 1;
        h.validate().unwrap();
        assert_eq!(h.tokens(110, 110), 55 * 56);
        assert_eq!(h.tokens(6, 4), 3 * 3);
        let job = EncodeJob::image(
            ImageKey([3; 32]),
            [1, 6, 4],
            vec![0; 24 * 588].into(),
            9,
            6144,
        );
        assert_eq!(h.validate_job(&job).unwrap(), 9 * 6144 * 2);
        let merged_only = EncodeJob::image(
            ImageKey([3; 32]),
            [1, 6, 4],
            vec![0; 24 * 588].into(),
            6,
            6144,
        );
        assert!(h.validate_job(&merged_only).is_err());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (peer, _) = listener.accept().unwrap();
        let mut writer = Wire::new(socket, IO).unwrap();
        let mut reader = Wire::new(peer, IO).unwrap();
        h.write(&mut writer).unwrap();
        assert!(
            matches!(Handshake::read(&mut reader).unwrap(), Handshake::Image(back) if back == h)
        );
        let plain = handshake();
        plain.write(&mut writer).unwrap();
        assert!(
            matches!(Handshake::read(&mut reader).unwrap(), Handshake::Image(back) if back.row_markers == 0)
        );
        assert!(plain.compatible(&h).is_err() && h.compatible(&plain).is_err());
        let mut bad = h.clone();
        bad.merge_size = 3;
        bad.output_width = 5120;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn v41_bf16_patch_frames_count_complete_spans_and_refuse_1058() {
        let mut h = handshake();
        h.max_output_rows = 1024;
        h.merge_size = 3;
        h.patch_size = 14;
        h.output_width = 5120;
        h.max_patches = 9216;
        let job = EncodeJob::image(
            ImageKey([1; 32]),
            [1, 93, 93],
            vec![0; 93 * 93 * 588 * 2].into(),
            994,
            5120,
        );
        assert_eq!(h.validate_job(&job).unwrap(), 994 * 10240);
        let rejected = EncodeJob::image(
            ImageKey([1; 32]),
            [1, 96, 96],
            vec![0; 96 * 96 * 588 * 2].into(),
            1058,
            5120,
        );
        assert!(h.validate_job(&rejected).is_err());
        let oversized = EncodeJob::image(
            ImageKey([2; 32]),
            [1, u32::MAX, u32::MAX],
            vec![].into(),
            1,
            5120,
        );
        assert!(h.validate_job(&oversized).is_err());
        let server = EncoderServer::start_image_backend(
            "127.0.0.1:0".parse().unwrap(),
            h.clone(),
            IO,
            || true,
            |job| {
                Ok(EncodeOutput {
                    key: job.key,
                    features: FakeEncoder::features(job)?,
                    elapsed_ms: 0.0,
                })
            },
        )
        .unwrap();
        let mut client =
            RemoteEncoder::connect(vec![server.address], h, IO).unwrap();
        let expected = FakeEncoder::features(&job).unwrap();
        let ticket = client.submit(job).unwrap();
        let end = Instant::now() + IO;
        loop {
            if let Some(result) = client.poll(ticket) {
                assert_eq!(result.unwrap().features, expected);
                break;
            }
            assert!(Instant::now() < end);
            thread::sleep(Duration::from_millis(1));
        }
    }
    fn handshake() -> EncoderHandshake {
        EncoderHandshake {
            encoder_id: EncoderId([7; 32]),
            max_patches: 16_384,
            max_output_rows: 4096,
            max_canvas_pixels: 16_384 * 16 * 16,
            output_width: 4096,
            patch_size: 16,
            merge_size: 2,
            row_markers: 0,
            plan_hash: [9; 32],
        }
    }
    fn job(value: u8) -> EncodeJob {
        EncodeJob::image(
            ImageKey([value; 32]),
            [1, 4, 4],
            vec![value; 4 * 4 * 768].into(),
            4,
            4096,
        )
    }
    #[test]
    fn ling33_remote_clip_preserves_temporal_pairs_and_odd_tail() {
        let (service, reply) = EncoderService::clip_queue_for_test();
        let server = EncoderServer::start_vision(
            "127.0.0.1:0".parse().unwrap(), handshake(), Arc::new(service),
            Arc::new([0.;768]), IO, true,
        ).unwrap();
        let mut client = RemoteEncoder::connect(vec![server.address], handshake(), IO).unwrap();
        let rgb = Arc::new((0..3*32*32*3).map(|v|v as u8).collect::<Vec<_>>());
        let submit = |client:&mut RemoteEncoder| client.submit_ling_clip(rgb.clone(),[3,2,2],vec![0;8192]);
        assert!(client.submit_ling_clip(rgb.clone(), [3,1,4],vec![0;8192]).is_err());
        let first=submit(&mut client).unwrap();
        assert!(matches!(submit(&mut client), Err(MediaError::QueueFull)));
        let output: Vec<u16> = (0..8192).collect();
        for (pair, expected) in rgb.chunks(2*32*32*3).zip(output.chunks(4096)) {
            let (received,cancelled)=reply(Ok(expected.to_vec()));
            assert!(!cancelled);
            assert_eq!(received.as_slice(),pair);
        }
        assert_eq!(first.wait().unwrap(), output);
    }

    #[test]
    fn ling33_grid_refuses_invalid_frame_before_payload() {
        for (enabled,frames,h,w) in [(true,0,2,2),(true,3,2,2),(true,2,130,128),(false,1,2,2)] {
            let (service,_reply)=EncoderService::clip_queue_for_test();
            let server = EncoderServer::start_vision("127.0.0.1:0".parse().unwrap(), handshake(),
                Arc::new(service), Arc::new([0.;768]), IO, enabled).unwrap();
            let mut wire=Wire::new(TcpStream::connect(server.address).unwrap(),IO).unwrap();
            let hs=Handshake::Image(handshake());
            Handshake::read(&mut wire).unwrap().compatible(&hs).unwrap();
            hs.write(&mut wire).unwrap();
            assert_eq!(get_u32(&mut wire).unwrap(),0);
            let header=[ling::GRID,frames,h,w].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            wire.write_all(&header).unwrap();
            let result=wire.read(&mut [0u8;1]);
            assert!(matches!(result,Ok(0)) || result.is_err_and(|e|e.kind()==std::io::ErrorKind::ConnectionReset));
        }
    }

    #[test]
    fn ling33_clip_skips_busy_replica_and_fails_closed_on_owner_failure() {
        let make=|service| EncoderServer::start_vision("127.0.0.1:0".parse().unwrap(),handshake(),
            Arc::new(service),Arc::new([0.;768]),IO,true).unwrap();
        let (first,finish_first)=EncoderService::clip_queue_for_test();
        let (second,finish_second)=EncoderService::clip_queue_for_test();
        let (a,b)=(make(first),make(second));
        let mut client=RemoteEncoder::connect(vec![a.address,b.address],handshake(),IO).unwrap();
        let submit=|client:&mut RemoteEncoder,value|client.submit_ling_clip(Arc::new(vec![value;32*32*3]),[1,2,2],vec![0;4096]);
        let one=submit(&mut client,1).unwrap();
        client.round_robin=0;
        let two=submit(&mut client,2).unwrap();
        assert_eq!(client.round_robin,0);
        assert!(matches!(submit(&mut client,3),Err(MediaError::QueueFull)));
        assert_eq!(finish_second(Ok(vec![2;4096])).0[0],2);
        assert_eq!(two.wait().unwrap()[0],2);
        assert_eq!(finish_first(Ok(vec![1;4096])).0[0],1);
        assert_eq!(one.wait().unwrap()[0],1);
        client.replicas[0].failed.store(true,Ordering::Release);
        assert!(matches!(submit(&mut client,4),Err(MediaError::Encoder(_))));
    }

    fn server() -> EncoderServer {
        EncoderServer::start_backend(
            "127.0.0.1:0".parse().unwrap(),
            handshake().into(),
            IO,
            || true,
            |job| {
                Ok(EncodeOutput {
                    key: job.key,
                    features: FakeEncoder::features(job)?,
                    elapsed_ms: 1.0,
                })
            },
        )
        .unwrap()
    }
    fn wait(client: &mut RemoteEncoder, ticket: EncoderTicket) -> Result<EncodeOutput> {
        let started = Instant::now();
        loop {
            if let Some(result) = client.poll(ticket) {
                return result;
            }
            assert!(started.elapsed() < IO);
            thread::sleep(Duration::from_millis(1));
        }
    }
    #[test]
    fn glimmer_still_and_temporal_pair_share_one_remote_tower() -> Result<()> {
        let h = EncoderHandshake {
            output_width: 6656,
            patch_size: 14,
            max_canvas_pixels: 16_384 * 14 * 14,
            ..handshake()
        };
        let (send, received) = mpsc::channel();
        let server = EncoderServer::start_image_backend(
            "127.0.0.1:0".parse().unwrap(),
            h.clone(),
            IO,
            || true,
            move |job| {
                let (grid, bytes) = job.image_input()?;
                let height = job.pixels(14)?.canvas[1];
                send.send((grid, height, bytes.len(), bytes.first().copied(), bytes.last().copied()))
                    .map_err(error)?;
                Ok(EncodeOutput {
                    key: job.key,
                    features: FakeEncoder::features(job)?,
                    elapsed_ms: 1.0,
                })
            },
        )?;
        let mut client = RemoteEncoder::connect(vec![server.address], h, IO)?;
        for frames in [1, 2] {
            let pixels = cuteafd_core::media::ImagePixels::full(448, 448 * frames);
            let rgb = (1..=frames).flat_map(|n| std::iter::repeat_n(n as u8, 448 * 448 * 3));
            let job = EncodeJob::image_with_pixels(
                ImageKey([frames as u8; 32]), [1, 32, 32], rgb.collect::<Vec<_>>().into(),
                pixels, 256, 6656,
            );
            let expected = FakeEncoder::features(&job)?;
            let ticket = client.submit(job)?;
            assert_eq!(wait(&mut client, ticket)?.features, expected);
            let (grid, height, len, first, last) = received.try_recv().map_err(error)?;
            assert_eq!(grid, [1, 32, 32]);
            assert_eq!(height, 448 * frames);
            assert_eq!(len, 448 * 448 * 3 * frames as usize);
            assert_eq!((first, last), (Some(1), Some(frames as u8)));
        }
        Ok(())
    }
    #[test]
    fn loopback_replicas_are_byte_exact_cancel_and_drain() {
        let a = server();
        let b = server();
        let mut client = RemoteEncoder::connect(
            vec![a.address, b.address],
            handshake(),
            IO,
        )
        .unwrap();
        assert!(client.ready());
        let first = client.submit(job(1)).unwrap();
        let second = client.submit(job(2)).unwrap();
        assert_eq!(
            wait(&mut client, first).unwrap().features,
            FakeEncoder::features(&job(1)).unwrap()
        );
        assert_eq!(
            wait(&mut client, second).unwrap().features,
            FakeEncoder::features(&job(2)).unwrap()
        );
        let cancel = client.submit(job(3)).unwrap();
        client.cancel(cancel);
        assert!(client.poll(cancel).is_none());
        let next = client.submit(job(4)).unwrap();
        assert_eq!(
            wait(&mut client, next).unwrap().features,
            FakeEncoder::features(&job(4)).unwrap()
        );
    }
    fn audio_handshake() -> AudioHandshake {
        AudioHandshake {
            geometry: cuteafd_core::media::AudioTokenGeometry::MimoRvq,
            encoder_id: EncoderId([3; 32]),
            plan_hash: [9; 32],
            max_samples: 7200000,
            output_width: 4096,
        }
    }
    fn audio_job() -> EncodeJob {
        EncodeJob::audio(AudioKey([4; 32]), vec![0.25; 24000].into(), 7, 4096)
    }
    #[test]
    fn pcm_audio_loopback_preserves_policy_and_exact_rows() {
        use cuteafd_core::media::AudioTokenGeometry;
        let geometry = AudioTokenGeometry::PcmPatches {
            samples_per_token: 1920,
        };
        let handshake = AudioHandshake {
            geometry,
            output_width: 8192,
            ..audio_handshake()
        };
        let server = EncoderServer::start_backend(
            "127.0.0.1:0".parse().unwrap(),
            handshake.clone().into(),
            IO,
            || true,
            |job| {
                Ok(EncodeOutput {
                    key: job.key,
                    features: FakeEncoder::features(job)?,
                    elapsed_ms: 1.0,
                })
            },
        )
        .unwrap();
        let mut client =
            RemoteEncoder::connect_audio(vec![server.address], handshake, IO)
                .unwrap();
        assert!(client.submit(audio_job()).is_err());
        for samples in [1usize, 1919, 1920, 1921, 30721] {
            let job = EncodeJob::audio_with_geometry(
                AudioKey([samples as u8; 32]),
                vec![0.25; samples].into(),
                samples.div_ceil(1920),
                8192,
                geometry,
            );
            let expected = FakeEncoder::features(&job).unwrap();
            let id = client.submit(job).unwrap();
            assert_eq!(wait(&mut client, id).unwrap().features, expected);
        }
    }
    #[test]
    fn audio_loopback_is_byte_exact_bounded_and_modality_checked() {
        let server = EncoderServer::start_backend(
            "127.0.0.1:0".parse().unwrap(),
            audio_handshake().into(),
            IO,
            || true,
            |job| {
                Ok(EncodeOutput {
                    key: job.key,
                    features: FakeEncoder::features(job)?,
                    elapsed_ms: 1.0,
                })
            },
        )
        .unwrap();
        let mut client = RemoteEncoder::connect_audio(
            vec![server.address],
            audio_handshake(),
            IO,
        )
        .unwrap();
        assert!(client.submit(job(1)).is_err());
        let mut invalid = audio_job();
        invalid.tokens += 1;
        assert!(client.submit(invalid).is_err());
        let mut invalid = audio_job();
        if let cuteafd_engine::media::EncodeInput::Audio { pcm, .. } = &mut invalid.input {
            *pcm = vec![f32::NAN; 24000].into();
        }
        assert!(client.submit(invalid).is_err());
        let first = client.submit(audio_job()).unwrap();
        assert_eq!(
            wait(&mut client, first).unwrap().features,
            FakeEncoder::features(&audio_job()).unwrap()
        );
        let cancelled = client.submit(audio_job()).unwrap();
        client.cancel(cancelled);
        assert!(client.poll(cancelled).is_none());
        let next = client.submit(audio_job()).unwrap();
        assert_eq!(
            wait(&mut client, next).unwrap().key,
            AudioKey([4; 32]).into()
        );
        drop(client);
        assert!(
            RemoteEncoder::connect(vec![server.address], handshake(), IO)
                .is_err()
        );
        let image_server = self::server();
        assert!(RemoteEncoder::connect_audio(
            vec![image_server.address],
            audio_handshake(),
            IO
        )
        .is_err());
    }
    #[test]
    fn audio_identity_capacity_and_placement_are_readiness_barriers() {
        for field in 0..4 {
            let server = EncoderServer::start_backend(
                "127.0.0.1:0".parse().unwrap(),
                audio_handshake().into(),
                IO,
                || true,
                |_| panic!("must not encode"),
            )
            .unwrap();
            let mut expected = audio_handshake();
            match field {
                0 => expected.encoder_id.0[0] ^= 1,
                1 => expected.plan_hash[0] ^= 1,
                2 => expected.output_width = 6144,
                _ => expected.max_samples = 7200001,
            }
            assert!(RemoteEncoder::connect_audio(
                vec![server.address],
                expected,
                IO
            )
            .is_err());
        }
    }
    #[test]
    fn malformed_audio_frame_and_vision_only_audio_opcode_close_before_encoding() {
        for audio in [false, true] {
            let hs: Handshake = if audio {
                audio_handshake().into()
            } else {
                handshake().into()
            };
            let server = EncoderServer::start_backend(
                "127.0.0.1:0".parse().unwrap(),
                hs.clone(),
                IO,
                || true,
                |_| panic!("must not encode invalid frame"),
            )
            .unwrap();
            let mut wire = Wire::new(
                TcpStream::connect(server.address).unwrap(),
                IO,
            )
            .unwrap();
            Handshake::read(&mut wire).unwrap().compatible(&hs).unwrap();
            hs.write(&mut wire).unwrap();
            assert_eq!(get_u32(&mut wire).unwrap(), 0);
            put_u32(&mut wire, 2).unwrap();
            if audio {
                wire.write_all(&[0; 32]).unwrap();
                put_u32(&mut wire, 24000).unwrap();
                put_u64(&mut wire, 7).unwrap();
                put_u64(&mut wire, u64::MAX).unwrap();
            }
            assert!(get_u32(&mut wire).is_err());
        }
    }
    #[test]
    fn vision_handshake_and_job_frame_remain_byte_identical() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut headers = [0; 104];
            socket.read_exact(&mut headers).unwrap();
            let mut expected = b"CAFDVI03".to_vec();
            expected.extend([7; 32]);
            expected.extend([9; 32]);
            for n in [16384u32, 4096, 16, 2, 0, 4096] {
                expected.extend(n.to_le_bytes());
            }
            expected.extend((16384u64 * 16 * 16).to_le_bytes());
            assert_eq!(headers.as_slice(), expected);
            let mut frame = vec![0; 96 + 4 * 4 * 768];
            socket.read_exact(&mut frame).unwrap();
            let mut expected = 1u32.to_le_bytes().to_vec();
            expected.extend([5; 32]);
            for n in [1u32, 4, 4] {
                expected.extend(n.to_le_bytes());
            }
            for n in [64u32, 64, 64, 64, 0, 0, 64, 64] {
                expected.extend(n.to_le_bytes());
            }
            expected.extend(4u64.to_le_bytes());
            expected.extend(12288u64.to_le_bytes());
            expected.extend(vec![5; 12288]);
            assert_eq!(frame, expected);
            socket.write_all(&0u32.to_le_bytes()).unwrap();
            socket.write_all(&[5; 32]).unwrap();
            socket.write_all(&0u64.to_le_bytes()).unwrap();
            socket.write_all(&32768u64.to_le_bytes()).unwrap();
            socket.write_all(&vec![0; 32768]).unwrap();
        });
        let mut wire =
            Wire::new(TcpStream::connect(address).unwrap(), IO).unwrap();
        Handshake::Image(handshake()).write(&mut wire).unwrap();
        assert_eq!(
            exchange(&mut wire, &job(5), &Handshake::Image(handshake()))
                .unwrap()
                .features
                .len(),
            32768
        );
        peer.join().unwrap();
    }
    #[test]
    fn trickle_reads_do_not_extend_frame_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            for _ in 0..20 {
                if socket.write_all(&[0]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
        });
        let socket = TcpStream::connect(address).unwrap();
        let mut wire = Wire::new(socket, Duration::from_millis(100)).unwrap();
        let started = Instant::now();
        // Each byte arrives well inside 100 ms of the last: a per-read
        // deadline would complete all 20 (in ~400 ms). The error alone proves
        // the frame deadline holds; the upper bound is only a hang guard.
        assert!(read_array::<20>(&mut wire).is_err());
        assert!(started.elapsed() < IO);
        drop(wire);
        peer.join().unwrap();
    }
    #[test]
    fn identity_placement_and_capacity_mismatches_fail_readiness() {
        for field in 0..3 {
            let server = server();
            let mut expected = handshake();
            match field {
                0 => expected.encoder_id.0[0] ^= 1,
                1 => expected.plan_hash[0] ^= 1,
                _ => expected.output_width += 1,
            }
            assert!(
                RemoteEncoder::connect(vec![server.address], expected, IO)
                    .is_err()
            );
        }
    }
    #[test]
    fn idle_replica_failure_reaches_shared_health_and_fails_all_images() {
        let a = server();
        let b = server();
        let mut client = RemoteEncoder::connect(
            vec![a.address, b.address],
            handshake(),
            IO,
        )
        .unwrap();
        let health = client.health_handle();
        assert!(health.load(Ordering::Acquire));
        drop(b);
        let start = Instant::now();
        while health.load(Ordering::Acquire) {
            assert!(start.elapsed() < IO);
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!client.ready());
        assert!(
            client.submit(job(1)).is_err(),
            "the surviving replica cannot reopen image admission"
        );
    }
    #[test]
    fn native_owner_failure_closes_idle_heartbeat() {
        let alive = Arc::new(AtomicBool::new(true));
        let server_alive = alive.clone();
        let server = EncoderServer::start_backend(
            "127.0.0.1:0".parse().unwrap(),
            handshake().into(),
            IO,
            move || server_alive.load(Ordering::Acquire),
            |job| {
                Ok(EncodeOutput {
                    key: job.key,
                    features: FakeEncoder::features(job)?,
                    elapsed_ms: 1.0,
                })
            },
        )
        .unwrap();
        let client = RemoteEncoder::connect(
            vec![server.address],
            handshake(),
            IO,
        )
        .unwrap();
        let health = client.health_handle();
        alive.store(false, Ordering::Release);
        let start = Instant::now();
        while health.load(Ordering::Acquire) {
            assert!(start.elapsed() < IO);
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!client.ready());
    }
    #[test]
    fn owner_exit_and_panic_fail_closed() {
        for panic in [false, true] {
            let health = Arc::new(AtomicBool::new(true));
            let owner_health = health.clone();
            let result = thread::spawn(move || {
                let _health = OwnerHealth(owner_health);
                if panic {
                    panic!("injected owner failure");
                }
            })
            .join();
            assert_eq!(result.is_err(), panic);
            assert!(!health.load(Ordering::Acquire));
        }
    }
    #[test]
    fn saturated_owner_queue_is_transient_without_poisoning_health() {
        let server = server();
        let mut client =
            RemoteEncoder::connect(vec![server.address], handshake(), IO)
                .unwrap();
        // Detach a bounded queue from its worker so saturation is deterministic.
        let (queue, receiver) = mpsc::sync_channel(1);
        let original = client.replicas[0].queue.replace(queue);
        let ticket = client.submit(job(0)).unwrap();
        assert!(matches!(client.submit(job(1)), Err(MediaError::QueueFull)));
        assert!(client.healthy());
        client.cancel(ticket);
        assert!(client.pending.is_empty());
        drop(receiver);
        client.replicas[0].queue = original;
    }
    #[test]
    fn invalid_geometry_rejected_before_queue_and_rank_failure_visible() {
        let server = server();
        let mut client =
            RemoteEncoder::connect(vec![server.address], handshake(), IO)
                .unwrap();
        let mut invalid = job(0);
        if let cuteafd_engine::media::EncodeInput::Image { grid, .. } = &mut invalid.input {
            grid[1] = u32::MAX;
        }
        assert!(client
            .submit(EncodeJob::audio(
                cuteafd_core::AudioKey([0; 32]),
                vec![0.0; 481].into(),
                1,
                4096
            ))
            .is_err());
        assert!(client.submit(invalid).is_err());
        drop(server);
        let ticket = client.submit(job(1)).unwrap();
        assert!(wait(&mut client, ticket).is_err());
        assert!(!client.healthy());
        assert!(client.submit(job(2)).is_err());
    }
}
