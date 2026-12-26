//! One Ling temporal grid at a time on the existing replica connection.
//! Validated shape determines both payload sizes. No full-clip Spark buffer.
use super::*;
use crate::shared::vision::{EncoderTicket as ClipTicket, VisionError};
use std::sync::atomic::AtomicU64;
pub(super) const GRID: u32 = 3;
pub(super) type Owner = (Arc<EncoderService>, Arc<[f32; 768]>);

fn sizes(hs: &EncoderHandshake, h: usize, w: usize) -> Result<(usize, usize)> {
    if hs.patch_size != 16
        || hs.merge_size != 2
        || hs.row_markers != 0
        || hs.output_width != 4096
        || h == 0
        || w == 0
        || h % 2 != 0
        || w % 2 != 0
    {
        return Err(MediaError::Features);
    }
    let n = h
        .checked_mul(w)
        .filter(|&n| {
            n <= hs.max_patches as usize
                && n / 4 <= hs.max_output_rows as usize
                && n <= hs.max_canvas_pixels as usize / 256
        })
        .ok_or(MediaError::Features)?;
    Ok((n * 256 * 3, n / 4 * 4096))
}

pub(super) struct Clip {
    rgb: Arc<Vec<u8>>,
    shape: [usize; 3],
    out: Vec<u16>,
    reply: mpsc::SyncSender<super::super::Result<Vec<u16>>>,
    cancelled: Arc<AtomicBool>,
    elapsed: Arc<AtomicU64>,
    _slot: Arc<()>,
}

impl RemoteEncoder {
    pub(in crate::shared::vision) fn submit_ling_clip(
        &mut self,
        rgb: Arc<Vec<u8>>,
        shape: [usize; 3],
        out: Vec<u16>,
    ) -> Result<ClipTicket> {
        if !self.healthy() {
            return Err(error("Ling encoder unavailable"));
        }
        let Handshake::Image(hs) = &self.handshake else {
            return Err(MediaError::Features);
        };
        let [frames, h, w] = shape;
        let (frame, elements) = sizes(hs, h, w)?;
        if !(1..=512).contains(&frames)
            || rgb.len() != frame * frames
            || out.len() != elements * frames.div_ceil(2)
        {
            return Err(MediaError::Features);
        }
        let replica = &self.replicas[self.round_robin % self.replicas.len()];
        // A clip can be much larger than a still. Bound retained clips to one
        // per link including the active exchange, independently of stills.
        if Arc::strong_count(&replica.clip) > 1 {
            return Err(MediaError::QueueFull);
        }
        let (reply, result) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let encode_ns = Arc::new(AtomicU64::new(0));
        let clip = Clip {
            rgb,
            shape,
            out,
            reply,
            cancelled: cancelled.clone(),
            elapsed: encode_ns.clone(),
            _slot: replica.clip.clone(),
        };
        replica
            .queue
            .as_ref()
            .ok_or_else(|| error("Ling encoder stopped"))?
            .try_send(Queued::Clip(clip))
            .map_err(|e| match e {
                mpsc::TrySendError::Full(_) => MediaError::QueueFull,
                mpsc::TrySendError::Disconnected(_) => error("Ling encoder unavailable"),
            })?;
        self.round_robin = self.round_robin.wrapping_add(1);
        Ok(ClipTicket {
            result,
            cancelled,
            encode_ns,
        })
    }
}

impl Clip {
    pub(super) fn exchange(mut self, s: &mut Wire) -> Result<()> {
        let [_, h, w] = self.shape;
        let frame = h * w * 256 * 3;
        let elements = h * w / 4 * 4096;
        let mut bytes = vec![0; elements * 2];
        for (pair, out) in self
            .rgb
            .chunks(frame * 2)
            .zip(self.out.chunks_exact_mut(elements))
        {
            if self.cancelled.load(Ordering::Acquire) {
                return Ok(());
            }
            s.frame();
            for v in [GRID, (pair.len() / frame) as u32, h as u32, w as u32] {
                put_u32(s, v)?;
            }
            s.write_all(pair).map_err(error)?;
            let ns = get_u64(s)?;
            s.read_exact(&mut bytes).map_err(error)?;
            self.elapsed.fetch_add(ns, Ordering::Relaxed);
            for (v, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *v = u16::from_le_bytes([b[0], b[1]]);
            }
        }
        let _ = self.reply.send(Ok(self.out));
        Ok(())
    }
}

pub(super) fn serve(s: &mut Wire, hs: &EncoderHandshake, (service, lut): &Owner) -> Result<()> {
    let [frames, h, w] = [
        get_u32(s)? as usize,
        get_u32(s)? as usize,
        get_u32(s)? as usize,
    ];
    if !(1..=2).contains(&frames) {
        return Err(MediaError::Features);
    }
    let (frame, elements) = sizes(hs, h, w)?;
    let mut rgb = vec![0; frame * frames];
    s.read_exact(&mut rgb).map_err(error)?;
    let ticket = service
        .submit_ling_clip(Arc::new(rgb), [frames, h, w], **lut, vec![0; elements])
        .map_err(error)?;
    let ns = ticket.encode_ns.clone();
    let output = ticket.wait().map_err(error)?;
    if output.len() != elements {
        return Err(error(VisionError::Unavailable));
    }
    s.frame();
    put_u64(s, ns.load(Ordering::Acquire))?;
    for chunk in output.chunks(32768) {
        let bytes = chunk
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        s.write_all(&bytes).map_err(error)?;
    }
    Ok(())
}
