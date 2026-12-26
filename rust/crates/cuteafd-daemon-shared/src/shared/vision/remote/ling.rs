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
        // One failed link invalidates the peer set. Check the individual
        // flags as well as the shared owner health during failure publication.
        if self
            .replicas
            .iter()
            .any(|r| r.failed.load(Ordering::Acquire))
        {
            return Err(error("Ling encoder unavailable"));
        }
        let (reply, result) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        let encode_ns = Arc::new(AtomicU64::new(0));
        let mut clip = Clip {
            rgb,
            shape,
            out,
            reply,
            cancelled: cancelled.clone(),
            elapsed: encode_ns.clone(),
            _slot: Arc::new(()),
        };
        let n = self.replicas.len();
        for offset in 0..n {
            let idx = (self.round_robin % n + offset) % n;
            let replica = &self.replicas[idx];
            // One retained clip per link, including its active exchange.
            if Arc::strong_count(&replica.clip) > 1 {
                continue;
            }
            clip._slot = replica.clip.clone();
            match replica
                .queue
                .as_ref()
                .ok_or_else(|| error("Ling encoder stopped"))?
                .try_send(Queued::Clip(clip))
            {
                Ok(()) => {
                    self.round_robin = (idx + 1) % n;
                    return Ok(ClipTicket {
                        result,
                        cancelled,
                        encode_ns,
                    });
                }
                Err(mpsc::TrySendError::Full(Queued::Clip(work))) => clip = work,
                Err(mpsc::TrySendError::Full(_)) => unreachable!(),
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err(error("Ling encoder unavailable"));
                }
            }
        }
        Err(MediaError::QueueFull)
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

#[test]
fn ling33_cancel_mid_clip_drains_reply_before_next_opcode() {
    let timeout = Duration::from_secs(5);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut wire = Wire::new(
        TcpStream::connect(listener.local_addr().unwrap()).unwrap(),
        timeout,
    )
    .unwrap();
    let cancelled = Arc::new(AtomicBool::new(false));
    let signal = cancelled.clone();
    let server = thread::spawn(move || {
        let mut wire = Wire::new(listener.accept().unwrap().0, timeout).unwrap();
        for expected in [GRID, 2, 2, 2] {
            assert_eq!(get_u32(&mut wire).unwrap(), expected);
        }
        wire.read_exact(&mut vec![0; 2 * 32 * 32 * 3]).unwrap();
        signal.store(true, Ordering::Release);
        put_u64(&mut wire, 11).unwrap();
        wire.write_all(&[9; 8192]).unwrap();
        // No odd tail after cancellation. A ping must follow the completed pair.
        assert_eq!(get_u32(&mut wire).unwrap(), 0);
        put_u32(&mut wire, 0).unwrap();
    });
    let (reply, result) = mpsc::sync_channel(1);
    Clip {
        rgb: Arc::new(vec![1; 3 * 32 * 32 * 3]),
        shape: [3, 2, 2],
        out: vec![0; 8192],
        reply,
        cancelled,
        elapsed: Arc::new(AtomicU64::new(0)),
        _slot: Arc::new(()),
    }
    .exchange(&mut wire)
    .unwrap();
    assert!(result.recv().is_err());
    ping(&mut wire).unwrap();
    server.join().unwrap();
}
