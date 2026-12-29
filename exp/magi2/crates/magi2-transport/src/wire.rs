//! RC endpoint ownership. Only bootstrap metadata crosses the TCP socket.
//! Each RX or TX credit covers one whole frame, including the device trailer.
use crate::{driver::Allocation, Driver, Frames, Plan};
use anyhow::{ensure, Result};
use cuteafd_ffi::{
    memory_ledger::Tag, CuteafdRdmaRcEndpointBufferView as View, CuteafdRdmaRcEndpointInfo as Info,
    NativeLibrary as Native, CUTEAFD_HOST_BUFFER_FLAG_MAPPED as MAPPED,
    CUTEAFD_HOST_BUFFER_FLAG_PINNED as PINNED,
};
use cuteafd_transport::fabric;
use magi2_core::{
    m2af::M2AF_RING_DEPTH, M2afHeader as Header, MagiMoeV1RowSpan as Span,
    M2AF_HEADER_BYTES as HEAD, M2AF_TRAILER_BYTES as TAIL,
};
use std::{
    ffi::c_void,
    io::{Read, Write},
    net::TcpStream,
    time::Duration,
};
const DEPTH: u64 = M2AF_RING_DEPTH as u64;
const TIMEOUT: u32 = 120_000;

struct Endpoint<'a>(&'a Native, Info);
impl Drop for Endpoint<'_> {
    fn drop(&mut self) {
        let handle = self.1.handle;
        if self.0.rdma_rc_endpoint_quiesce(handle).is_err()
            || self.0.rdma_rc_endpoint_destroy(handle).is_err()
        {
            // DMA may still be live. Do not unwind through registered allocations.
            std::process::abort();
        }
    }
}

struct GpuSlots<'a> {
    tx: Allocation<'a>,
    rx: Allocation<'a>,
    region: u32,
}
pub(crate) struct Link<'a> {
    // Field order destroys the endpoint and its MRs before either GPU ring.
    qp: Endpoint<'a>,
    gpu: Option<GpuSlots<'a>>,
    tx: View,
    rx: View,
    pitch: usize,
    frames: Frames,
    worker: bool,
    control: TcpStream,
    sent: u64,
    completed: u64,
    consumed: u64,
}

fn hello(info: &Info, frames: &Frames, worker: bool) -> [u8; 84] {
    let mut data = [0u8; 84];
    data[0..4].copy_from_slice(b"M2AF");
    data[4..8].copy_from_slice(&[1, worker as u8, frames.origin, frames.owner]);
    data[8..40].copy_from_slice(&frames.digest);
    data[40..44].copy_from_slice(&info.qp_num.to_le_bytes());
    data[44..48].copy_from_slice(&info.psn.to_le_bytes());
    data[48..52].copy_from_slice(&info.lid.to_le_bytes());
    for (b, &c) in data[52..].iter_mut().zip(&info.gid_hex) {
        *b = c as u8;
    }
    data
}

impl<'a> Link<'a> {
    pub(crate) fn open(
        driver: &Driver<'a>,
        mut control: TcpStream,
        frames: Frames,
        worker: bool,
    ) -> Result<Self> {
        let timeout = Some(Duration::from_millis(TIMEOUT.into()));
        control.set_read_timeout(timeout)?;
        control.set_write_timeout(timeout)?;
        control.set_nodelay(true)?;
        let rail = fabric::select_rdma_for_stream(&fabric::discover()?.ports, &control)?;
        let lib = driver.lib;
        lib.rdma_rc_endpoint_quiesce_available()?;
        let frame = HEAD + frames.max_bytes as usize + TAIL;
        // RX and TX slot starts are page-aligned for the GPU dma-buf export.
        let pitch = if worker {
            frame
        } else {
            let alignment = lib.dmabuf_allocation_granularity()?;
            ensure!(
                alignment.is_power_of_two() && alignment >= 16,
                "invalid dma-buf alignment"
            );
            frame
                .checked_next_multiple_of(alignment)
                .ok_or_else(|| anyhow::anyhow!("slot overflow"))?
        };
        let bytes = pitch * DEPTH as usize;
        let psn = (u32::from_le_bytes(frames.digest[8..12].try_into()?)
            ^ (worker as u32)
            ^ (u32::from(frames.origin) << 8)
            ^ (u32::from(frames.owner) << 16))
            & 0xffffff;
        let flags = if worker { PINNED | MAPPED } else { 0 };
        let info = lib.rdma_rc_endpoint_create_on_gid_with_buffer_flags(
            &rail.device,
            rail.port,
            rail.gid_index,
            psn,
            frame,
            frame,
            bytes,
            bytes,
            3,
            3,
            2,
            flags,
        )?;
        let qp = Endpoint(lib, info);
        let tx = lib.rdma_rc_endpoint_buffer_view(info.handle, false)?;
        let rx = lib.rdma_rc_endpoint_buffer_view(info.handle, true)?;
        for view in [tx, rx] {
            ensure!(
                view.bytes >= bytes && !view.host_ptr.is_null(),
                "missing endpoint host view"
            );
            if worker {
                ensure!(
                    !view.device_ptr.is_null() && view.host_flags & flags == flags,
                    "Spark requires GPU-mapped unified memory"
                );
            }
        }
        let local = hello(&info, &frames, worker);
        control.write_all(&local)?;
        let mut remote = [0; 84];
        control.read_exact(&mut remote)?;
        ensure!(
            remote[..40] == hello(&info, &frames, !worker)[..40],
            "wrong M2AF plan or peer"
        );
        let gid = std::str::from_utf8(&remote[52..])?;
        ensure!(gid.bytes().all(|c| c.is_ascii_hexdigit()), "invalid GID");
        lib.rdma_rc_endpoint_connect(
            info.handle,
            u32::from_le_bytes(remote[40..44].try_into()?),
            u32::from_le_bytes(remote[44..48].try_into()?),
            u32::from_le_bytes(remote[48..52].try_into()?),
            gid,
        )?;
        let mut link = Self {
            qp,
            gpu: None,
            tx,
            rx,
            pitch,
            frames,
            worker,
            control,
            sent: 0,
            consumed: 0,
            completed: 0,
        };
        if !worker {
            link.gpu = Some(GpuSlots {
                tx: Allocation::new(lib, bytes, Tag::workspace("magi2/m2af-out"))?,
                rx: Allocation::new(lib, bytes, Tag::workspace("magi2/m2af-in"))?,
                region: 0,
            });
            let slots = link.gpu.as_mut().unwrap();
            // SAFETY: the link owns all referenced storage through QP teardown.
            // A post targets only a released slot and never a live CUDA reader.
            unsafe {
                slots.region = lib.rdma_rc_endpoint_register_device_region(
                    info.handle,
                    slots.tx.1.ptr,
                    bytes,
                )?;
                lib.rdma_rc_endpoint_set_recv_landing(
                    info.handle,
                    Some(slots.rx.view(0, bytes)?),
                    HEAD,
                    pitch,
                )?;
            }
        }
        for seq in 0..DEPTH.min(link.frames.count()) {
            link.post(driver, seq)?;
        }
        link.barrier(b'R')?;
        Ok(link)
    }
    fn barrier(&mut self, code: u8) -> Result<()> {
        self.control.write_all(&[code])?;
        let mut response = [0];
        self.control.read_exact(&mut response)?;
        ensure!(response == [code], "peer phase mismatch");
        Ok(())
    }
    fn offset(&self, h: Header) -> usize {
        h.slot as usize * self.pitch
    }
    fn payload(&self, h: Header, send: bool) -> usize {
        let base = match &self.gpu {
            Some(g) => (if send { g.tx.1.ptr } else { g.rx.1.ptr }) as usize,
            None => {
                (if send {
                    self.tx.device_ptr
                } else {
                    self.rx.device_ptr
                }) as usize
                    + HEAD
            }
        };
        base + self.offset(h)
    }
    fn trailer(&self, h: Header, send: bool) -> usize {
        self.payload(h, send) + h.tensor_bytes as usize
    }

    fn post(&self, driver: &Driver<'_>, seq: u64) -> Result<()> {
        if seq >= self.frames.count() {
            return Ok(());
        }
        let h = self.frames.at(seq)?;
        driver.mark(self.trailer(h, false), seq, 0)?;
        let offset = self.offset(h);
        let lib = self.qp.0;
        let handle = self.qp.1.handle;
        if self.gpu.is_some() {
            // SAFETY: the previous consumer completed before this FIFO repost.
            unsafe {
                lib.rdma_rc_endpoint_post_recv_landing_at(
                    handle,
                    offset,
                    HEAD,
                    seq,
                    offset,
                    h.tensor_bytes as usize + TAIL,
                )?;
            }
        } else {
            lib.rdma_rc_endpoint_post_recv_at(handle, offset, h.total_wire_bytes() as usize, seq)?;
        }
        Ok(())
    }

    fn wait(&self, send: u32, recv: u32) -> Result<()> {
        let s = self
            .qp
            .0
            .rdma_rc_endpoint_poll(self.qp.1.handle, send, recv, u32::MAX, TIMEOUT)?;
        ensure!(
            s.send_completions == send && s.recv_completions == recv,
            "incomplete CQ retirement"
        );
        Ok(())
    }
    fn receive(&mut self, driver: &Driver<'_>) -> Result<Header> {
        let mut h = self.frames.at(self.consumed)?;
        if !self.worker {
            h = h.into_reply();
        }
        self.wait(0, 1)?;
        let mut raw = [0; HEAD];
        // SAFETY: CQ completion transfers the FIFO receive credit to this owner.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.rx.host_ptr.cast::<u8>().add(self.offset(h)),
                raw.as_mut_ptr(),
                HEAD,
            );
        }
        ensure!(
            Header::decode(&raw, Some(self.frames.max_bytes))? == h,
            "unexpected or stale frame"
        );
        driver.mark(self.trailer(h, false), h.seq, 2)?;
        Ok(h)
    }
    fn retire(&mut self) -> Result<()> {
        ensure!(self.completed < self.sent, "missing send");
        self.wait(1, 0)?;
        self.completed += 1;
        Ok(())
    }
    fn issue(&mut self, driver: &Driver<'_>, h: Header) -> Result<()> {
        ensure!(
            h.seq == self.sent && self.sent - self.completed < DEPTH,
            "TX credit exhausted"
        );
        driver.mark(self.trailer(h, true), h.seq, 1)?;
        let raw = h.encode();
        let offset = self.offset(h);
        // SAFETY: send credit is held until SEND completion, payload stays on device.
        unsafe {
            std::ptr::copy_nonoverlapping(
                raw.as_ptr(),
                self.tx.host_ptr.cast::<u8>().add(offset),
                HEAD,
            );
        }
        let handle = self.qp.1.handle;
        if let Some(g) = &self.gpu {
            self.qp.0.rdma_rc_endpoint_post_send_slot_region(
                handle,
                offset,
                HEAD,
                g.region,
                offset,
                h.tensor_bytes as usize + TAIL,
                h.seq,
            )?;
        } else {
            self.qp.0.rdma_rc_endpoint_post_send_at(
                handle,
                offset,
                h.total_wire_bytes() as usize,
                h.seq,
            )?;
        }
        self.sent += 1;
        Ok(())
    }
    pub(crate) fn request(&mut self, driver: &Driver<'_>) -> Result<(Header, Span)> {
        ensure!(self.sent == self.consumed, "unanswered request");
        let h = self.receive(driver)?;
        if self.sent - self.completed == DEPTH {
            self.retire()?;
        }
        Ok((
            h,
            Span {
                input_ptr: self.payload(h, false) as u64,
                output_ptr: self.payload(h, true) as u64,
                live_rows: h.live_rows,
                row_start: h.row_start,
                origin_rank: h.origin,
                ..Default::default()
            },
        ))
    }
    pub(crate) fn reply(&mut self, driver: &Driver<'_>) -> Result<()> {
        let h = self.frames.at(self.consumed)?;
        self.post(driver, h.seq + DEPTH)?;
        self.issue(driver, h.into_reply())?;
        self.consumed += 1;
        Ok(())
    }
    pub(crate) fn finish(&mut self) -> Result<()> {
        ensure!(
            self.sent == self.frames.count() && self.consumed == self.sent,
            "unconsumed frames"
        );
        if self.sent > self.completed {
            self.wait((self.sent - self.completed) as u32, 0)?;
            self.completed = self.sent;
        }
        self.barrier(b'F')
    }
}

/// RTX side. Up to three sends can precede the oldest reply. Any failure
/// poisons this session. Drop the entire session and restart in a fresh epoch.
pub struct Client<'a> {
    link: Link<'a>,
    poisoned: bool,
}
impl<'a> Client<'a> {
    pub fn connect(
        driver: &Driver<'a>,
        stream: TcpStream,
        plan: &Plan,
        origin: u8,
        owner: u8,
    ) -> Result<Self> {
        Ok(Self {
            link: Link::open(driver, stream, plan.link(owner, origin)?, false)?,
            poisoned: false,
        })
    }
    /// # Safety
    /// The callback must write exactly tensor_bytes contiguous BF16 bytes to
    /// the supplied GPU address on the supplied stream, without retaining it.
    pub unsafe fn send(
        &mut self,
        driver: &mut Driver<'a>,
        produce: impl FnOnce(Header, usize, *mut c_void) -> Result<()>,
    ) -> Result<()> {
        ensure!(!self.poisoned, "closed M2AF client");
        self.poisoned = true;
        let l = &mut self.link;
        ensure!(
            std::ptr::eq(l.qp.0, driver.lib) && l.sent - l.consumed < DEPTH,
            "no free send credit"
        );
        let h = l.frames.at(l.sent)?;
        let result = produce(h, l.payload(h, true), driver.stream);
        driver.synchronize()?;
        result?;
        l.issue(driver, h)?;
        self.poisoned = false;
        Ok(())
    }
    /// # Safety
    /// The callback reads the reply on this stream only. Finish using the
    /// address inside the callback. Its slot is recycled after ordered completion.
    pub unsafe fn receive(
        &mut self,
        driver: &mut Driver<'a>,
        consume: impl FnOnce(Header, usize, *mut c_void) -> Result<()>,
    ) -> Result<()> {
        ensure!(!self.poisoned, "closed M2AF client");
        self.poisoned = true;
        let l = &mut self.link;
        ensure!(
            std::ptr::eq(l.qp.0, driver.lib) && l.sent > l.consumed,
            "no pending request"
        );
        let h = l.receive(driver)?;
        let result = consume(h, l.payload(h, false), driver.stream);
        driver.synchronize()?;
        result?;
        l.retire()?;
        l.post(driver, h.seq + DEPTH)?;
        l.consumed += 1;
        self.poisoned = false;
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        ensure!(!self.poisoned, "poisoned M2AF client");
        self.link.finish()
    }
}

use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;

/// Copy contiguous runs of ascending head IDs. Pitched copies preserve
/// [local token][global head][feature] without a CPU payload staging hop.
unsafe fn transfer(
    lib: &Native,
    full: Buffer,
    h: Header,
    slot: usize,
    stream: *mut c_void,
    pack: bool,
) -> Result<()> {
    let device = lib.cuda_get_device()?;
    ensure!(
        full.device_id == device && !full.ptr.is_null() && full.flags == 0,
        "invalid split buffer"
    );
    let pitch = 16 * 1024;
    let packed_pitch = usize::from(h.h) * 1024;
    let rows = h.live_rows as usize;
    let mut mask = u32::from(h.head_mask);
    let mut local = 0usize;
    while mask != 0 {
        let first = mask.trailing_zeros() as usize;
        let count = (mask >> first).trailing_ones() as usize;
        let width = count * 1024;
        let offset = h.row_start as usize * pitch + first * 1024;
        ensure!(
            offset + (rows - 1) * pitch + width <= full.bytes,
            "split/merge buffer too small"
        );
        let whole = Buffer {
            ptr: full.ptr.wrapping_byte_add(offset),
            bytes: full.bytes - offset,
            ..full
        };
        let packed = Buffer {
            ptr: (slot + local) as *mut c_void,
            bytes: h.tensor_bytes as usize - local,
            flags: 0,
            device_id: device,
        };
        // SAFETY: span geometry checked above. Slot and full-buffer ownership
        // lasts through ordered stream completion before any credit is returned.
        unsafe {
            if pack {
                lib.copy_device_rows_async(
                    packed,
                    whole,
                    width,
                    rows,
                    packed_pitch,
                    pitch,
                    stream,
                )?;
            } else {
                lib.copy_device_rows_async(
                    whole,
                    packed,
                    width,
                    rows,
                    pitch,
                    packed_pitch,
                    stream,
                )?;
            }
        }
        local += width;
        mask &= !(((1u32 << count) - 1) << first);
    }
    ensure!(local == packed_pitch, "head mask changed");
    Ok(())
}

impl<'a> Client<'a> {
    pub fn next_request(&self) -> Result<Header> {
        self.link.frames.at(self.link.sent)
    }
    /// # Safety
    /// split is a live, ready [rank_rows,16,512] BF16 allocation on this GPU.
    /// No writer may access it until return.
    pub unsafe fn send_split(&mut self, driver: &mut Driver<'a>, split: Buffer) -> Result<()> {
        let lib = driver.lib;
        // SAFETY: the caller grants read access and send owns its slot until SEND completion.
        unsafe { self.send(driver, |h, p, s| transfer(lib, split, h, p, s, true)) }
    }
    /// # Safety
    /// merged is a live [rank_rows,16,512] BF16 allocation on this GPU.
    /// This owner has exclusive access to its assigned global head slices.
    pub unsafe fn receive_merged(&mut self, driver: &mut Driver<'a>, merged: Buffer) -> Result<()> {
        let lib = driver.lib;
        // SAFETY: the caller grants write access and receive orders slot reuse.
        unsafe { self.receive(driver, |h, p, s| transfer(lib, merged, h, p, s, false)) }
    }
}
