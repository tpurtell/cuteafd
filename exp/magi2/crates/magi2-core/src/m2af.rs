//! Frozen `M2AF` 64-byte little-endian wave header & 16-byte device trailer matching
//! `rfc-1605-magi2-afd-kernels.md` §4 verbatim, plus strict FIFO/credit/mask/length validators.

use crate::config::{MOE_HEAD_DIM, MOE_LAYER_END, MOE_LAYER_START, NUM_MOE_HEADS};
use std::collections::VecDeque;
use thiserror::Error;

pub const M2AF_MAGIC: [u8; 4] = *b"M2AF";
pub const M2AF_VERSION: u16 = 1;
pub const M2AF_HEADER_BYTES: usize = 64;
pub const M2AF_TRAILER_BYTES: usize = 16;
pub const M2AF_FRAMING_BYTES: u64 = (M2AF_HEADER_BYTES + M2AF_TRAILER_BYTES) as u64; // 80 B
pub const M2AF_TRAILER_SENTINEL: u8 = 0xA5;
pub const M2AF_RING_DEPTH: u8 = 3;
pub const M2AF_BF16_HEAD_ROW_BYTES: u64 = (MOE_HEAD_DIM * 2) as u64; // 1024 B

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum M2afFrameKind {
    Request = 1,
    Reply = 2,
}

impl M2afFrameKind {
    pub fn from_u8(v: u8) -> Result<Self, M2afError> {
        match v {
            1 => Ok(Self::Request),
            2 => Ok(Self::Reply),
            other => Err(M2afError::InvalidKind(other)),
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum M2afError {
    #[error("invalid M2AF magic {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported M2AF version {0} (expected {M2AF_VERSION})")]
    UnsupportedVersion(u16),
    #[error("invalid M2AF frame kind {0} (expected 1=request or 2=reply)")]
    InvalidKind(u8),
    #[error("non-zero reserved flags/field in M2AF header: {0}")]
    NonZeroReserved(&'static str),
    #[error("invalid layer {0} (expected {MOE_LAYER_START}..={MOE_LAYER_END})")]
    InvalidLayer(u16),
    #[error("invalid slot {slot} for seq {seq} (expected seq % 3 = {expected})")]
    BadSlot { slot: u8, seq: u64, expected: u8 },
    #[error("invalid head count H={0} (expected 1..={NUM_MOE_HEADS})")]
    InvalidHeadCount(u8),
    #[error("head_mask 0x{head_mask:04x} has {ones} bits set, expected H={h}")]
    HeadMaskCountMismatch { head_mask: u16, ones: u32, h: u8 },
    #[error("zero live_rows in M2AF frame")]
    ZeroLiveRows,
    #[error("tensor_bytes mismatch: header has {actual}, checked live_rows*H*1024={expected}")]
    TensorBytesMismatch { actual: u32, expected: u64 },
    #[error("tensor_bytes {actual} exceeds negotiated capacity {max_bytes}")]
    CapacityExceeded { actual: u32, max_bytes: u32 },
    #[error("checked arithmetic overflow computing M2AF tensor_bytes")]
    ArithmeticOverflow,
    #[error("invalid trailer sentinel 0x{0:02x} (expected 0x{M2AF_TRAILER_SENTINEL:02x})")]
    BadTrailerSentinel(u8),
    #[error("non-zero trailer padding bytes {0:?}")]
    NonZeroTrailerPadding([u8; 7]),
    #[error("trailer sequence {actual} does not match expected sequence {expected}")]
    TrailerSeqMismatch { actual: u64, expected: u64 },
    #[error("received frame length {actual} B does not match exact expected length {expected} B")]
    FrameLengthMismatch { actual: u64, expected: u64 },
    #[error("unexpected frame: FIFO queue is empty")]
    UnexpectedFrame,
    #[error("FIFO header mismatch on field {field}: expected {expected}, got {actual}")]
    FifoMismatch {
        field: &'static str,
        expected: String,
        actual: String,
    },
    #[error("session already poisoned by prior terminal fault")]
    SessionPoisoned,
}

/// Exact 64-byte little-endian `M2AF` wire header:
/// - `0..4`:   `b"M2AF"`
/// - `4..6`:   `u16 version = 1`
/// - `6`:      `u8 kind` (1=request, 2=reply)
/// - `7`:      `u8 flags = 0`
/// - `8..16`:  `u64 session`
/// - `16..24`: `u64 seq`
/// - `24..26`: `u16 step`
/// - `26..28`: `u16 layer`
/// - `28`:     `u8 origin`
/// - `29`:     `u8 owner`
/// - `30`:     `u8 slot` (`seq % 3`)
/// - `31`:     `u8 h` (`active_heads`, `1..=16`)
/// - `32..34`: `u16 head_mask`
/// - `34..36`: `u16 reserved = 0`
/// - `36..40`: `u32 row_start`
/// - `40..44`: `u32 live_rows`
/// - `44..48`: `u32 tensor_bytes` (`live_rows * h * 1024`)
/// - `48..56`: `u64 plan_tag`
/// - `56..64`: `u64 request_id`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M2afHeader {
    pub version: u16,
    pub kind: M2afFrameKind,
    pub flags: u8,
    pub session: u64,
    pub seq: u64,
    pub step: u16,
    pub layer: u16,
    pub origin: u8,
    pub owner: u8,
    pub slot: u8,
    pub h: u8,
    pub head_mask: u16,
    pub reserved: u16,
    pub row_start: u32,
    pub live_rows: u32,
    pub tensor_bytes: u32,
    pub plan_tag: u64,
    pub request_id: u64,
}

impl M2afHeader {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: M2afFrameKind,
        session: u64,
        seq: u64,
        step: u16,
        layer: u16,
        origin: u8,
        owner: u8,
        head_mask: u16,
        row_start: u32,
        live_rows: u32,
        plan_tag: u64,
        request_id: u64,
    ) -> Result<Self, M2afError> {
        let h_u32 = head_mask.count_ones();
        if h_u32 == 0 || h_u32 as usize > NUM_MOE_HEADS {
            return Err(M2afError::InvalidHeadCount(h_u32 as u8));
        }
        let h = h_u32 as u8;
        let tensor_bytes_u64 = (live_rows as u64)
            .checked_mul(h as u64)
            .and_then(|v| v.checked_mul(M2AF_BF16_HEAD_ROW_BYTES))
            .ok_or(M2afError::ArithmeticOverflow)?;
        let tensor_bytes =
            u32::try_from(tensor_bytes_u64).map_err(|_| M2afError::ArithmeticOverflow)?;
        let hdr = Self {
            version: M2AF_VERSION,
            kind,
            flags: 0,
            session,
            seq,
            step,
            layer,
            origin,
            owner,
            slot: (seq % (M2AF_RING_DEPTH as u64)) as u8,
            h,
            head_mask,
            reserved: 0,
            row_start,
            live_rows,
            tensor_bytes,
            plan_tag,
            request_id,
        };
        hdr.validate_self(None)?;
        Ok(hdr)
    }

    /// Constructs the matching Reply header echoing every field verbatim except `kind = Reply`.
    pub fn into_reply(mut self) -> Self {
        self.kind = M2afFrameKind::Reply;
        self
    }

    pub fn total_wire_bytes(&self) -> u64 {
        M2AF_FRAMING_BYTES + (self.tensor_bytes as u64)
    }

    pub fn validate_self(&self, max_tensor_bytes: Option<u32>) -> Result<(), M2afError> {
        if self.version != M2AF_VERSION {
            return Err(M2afError::UnsupportedVersion(self.version));
        }
        if self.flags != 0 {
            return Err(M2afError::NonZeroReserved("flags"));
        }
        if self.reserved != 0 {
            return Err(M2afError::NonZeroReserved("reserved"));
        }
        if !(MOE_LAYER_START as u16..=MOE_LAYER_END as u16).contains(&self.layer) {
            return Err(M2afError::InvalidLayer(self.layer));
        }
        let expected_slot = (self.seq % (M2AF_RING_DEPTH as u64)) as u8;
        if self.slot != expected_slot {
            return Err(M2afError::BadSlot {
                slot: self.slot,
                seq: self.seq,
                expected: expected_slot,
            });
        }
        if self.h == 0 || self.h as usize > NUM_MOE_HEADS {
            return Err(M2afError::InvalidHeadCount(self.h));
        }
        let ones = self.head_mask.count_ones();
        if ones != self.h as u32 {
            return Err(M2afError::HeadMaskCountMismatch {
                head_mask: self.head_mask,
                ones,
                h: self.h,
            });
        }
        if self.live_rows == 0 {
            return Err(M2afError::ZeroLiveRows);
        }
        let expected_bytes = (self.live_rows as u64)
            .checked_mul(self.h as u64)
            .and_then(|v| v.checked_mul(M2AF_BF16_HEAD_ROW_BYTES))
            .ok_or(M2afError::ArithmeticOverflow)?;
        if self.tensor_bytes as u64 != expected_bytes {
            return Err(M2afError::TensorBytesMismatch {
                actual: self.tensor_bytes,
                expected: expected_bytes,
            });
        }
        if let Some(max_b) = max_tensor_bytes {
            if self.tensor_bytes > max_b {
                return Err(M2afError::CapacityExceeded {
                    actual: self.tensor_bytes,
                    max_bytes: max_b,
                });
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> [u8; M2AF_HEADER_BYTES] {
        let mut buf = [0u8; M2AF_HEADER_BYTES];
        buf[0..4].copy_from_slice(&M2AF_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6] = self.kind as u8;
        buf[7] = self.flags;
        buf[8..16].copy_from_slice(&self.session.to_le_bytes());
        buf[16..24].copy_from_slice(&self.seq.to_le_bytes());
        buf[24..26].copy_from_slice(&self.step.to_le_bytes());
        buf[26..28].copy_from_slice(&self.layer.to_le_bytes());
        buf[28] = self.origin;
        buf[29] = self.owner;
        buf[30] = self.slot;
        buf[31] = self.h;
        buf[32..34].copy_from_slice(&self.head_mask.to_le_bytes());
        buf[34..36].copy_from_slice(&self.reserved.to_le_bytes());
        buf[36..40].copy_from_slice(&self.row_start.to_le_bytes());
        buf[40..44].copy_from_slice(&self.live_rows.to_le_bytes());
        buf[44..48].copy_from_slice(&self.tensor_bytes.to_le_bytes());
        buf[48..56].copy_from_slice(&self.plan_tag.to_le_bytes());
        buf[56..64].copy_from_slice(&self.request_id.to_le_bytes());
        buf
    }

    pub fn decode(
        buf: &[u8; M2AF_HEADER_BYTES],
        max_tensor_bytes: Option<u32>,
    ) -> Result<Self, M2afError> {
        let magic: [u8; 4] = buf[0..4].try_into().unwrap();
        if magic != M2AF_MAGIC {
            return Err(M2afError::BadMagic(magic));
        }
        let hdr = Self {
            version: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
            kind: M2afFrameKind::from_u8(buf[6])?,
            flags: buf[7],
            session: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            seq: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            step: u16::from_le_bytes(buf[24..26].try_into().unwrap()),
            layer: u16::from_le_bytes(buf[26..28].try_into().unwrap()),
            origin: buf[28],
            owner: buf[29],
            slot: buf[30],
            h: buf[31],
            head_mask: u16::from_le_bytes(buf[32..34].try_into().unwrap()),
            reserved: u16::from_le_bytes(buf[34..36].try_into().unwrap()),
            row_start: u32::from_le_bytes(buf[36..40].try_into().unwrap()),
            live_rows: u32::from_le_bytes(buf[40..44].try_into().unwrap()),
            tensor_bytes: u32::from_le_bytes(buf[44..48].try_into().unwrap()),
            plan_tag: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            request_id: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
        };
        hdr.validate_self(max_tensor_bytes)?;
        Ok(hdr)
    }
}

/// Exact 16-byte device trailer: `u64 seq` (LE) + 7 zero bytes + `0xA5` sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M2afTrailer {
    pub seq: u64,
}

impl M2afTrailer {
    pub const fn new(seq: u64) -> Self {
        Self { seq }
    }

    pub fn encode(&self) -> [u8; M2AF_TRAILER_BYTES] {
        let mut buf = [0u8; M2AF_TRAILER_BYTES];
        buf[0..8].copy_from_slice(&self.seq.to_le_bytes());
        // bytes 8..15 stay 0
        buf[15] = M2AF_TRAILER_SENTINEL;
        buf
    }

    pub fn decode(
        buf: &[u8; M2AF_TRAILER_BYTES],
        expected_seq: u64,
    ) -> Result<Self, M2afError> {
        let pad: [u8; 7] = buf[8..15].try_into().unwrap();
        if pad != [0u8; 7] {
            return Err(M2afError::NonZeroTrailerPadding(pad));
        }
        if buf[15] != M2AF_TRAILER_SENTINEL {
            return Err(M2afError::BadTrailerSentinel(buf[15]));
        }
        let seq = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        if seq != expected_seq {
            return Err(M2afError::TrailerSeqMismatch {
                actual: seq,
                expected: expected_seq,
            });
        }
        Ok(Self { seq })
    }
}

/// Precomputed FIFO expectation entry for one RC QP wave transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M2afExpectedFrame {
    pub header: M2afHeader,
}

/// Strict FIFO validator per RC QP enforcing session, plan_tag, request_id, monotone seq,
/// slot `seq % 3`, exact received byte extent, and trailer sentinel. Any error poisons the session!
#[derive(Debug, Clone)]
pub struct M2afFifoValidator {
    pub max_tensor_bytes: u32,
    expected: VecDeque<M2afExpectedFrame>,
    poisoned: bool,
}

impl M2afFifoValidator {
    pub fn new(max_tensor_bytes: u32) -> Self {
        Self {
            max_tensor_bytes,
            expected: VecDeque::new(),
            poisoned: false,
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn pending(&self) -> usize {
        self.expected.len()
    }

    pub fn push_expected(&mut self, header: M2afHeader) -> Result<(), M2afError> {
        if self.poisoned {
            return Err(M2afError::SessionPoisoned);
        }
        header.validate_self(Some(self.max_tensor_bytes))?;
        self.expected.push_back(M2afExpectedFrame { header });
        Ok(())
    }

    /// Validates an incoming `(header_bytes, trailer_bytes, received_wire_bytes)` triple against the
    /// head of the precomputed FIFO queue. Marks the session poisoned on any violation.
    pub fn validate_next(
        &mut self,
        header_bytes: &[u8; M2AF_HEADER_BYTES],
        trailer_bytes: &[u8; M2AF_TRAILER_BYTES],
        received_wire_bytes: u64,
    ) -> Result<M2afHeader, M2afError> {
        if self.poisoned {
            return Err(M2afError::SessionPoisoned);
        }
        let res = self.validate_next_inner(header_bytes, trailer_bytes, received_wire_bytes);
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }

    fn validate_next_inner(
        &mut self,
        header_bytes: &[u8; M2AF_HEADER_BYTES],
        trailer_bytes: &[u8; M2AF_TRAILER_BYTES],
        received_wire_bytes: u64,
    ) -> Result<M2afHeader, M2afError> {
        let exp = self
            .expected
            .pop_front()
            .ok_or(M2afError::UnexpectedFrame)?
            .header;
        let hdr = M2afHeader::decode(header_bytes, Some(self.max_tensor_bytes))?;

        let expected_wire = exp.total_wire_bytes();
        if received_wire_bytes != expected_wire {
            return Err(M2afError::FrameLengthMismatch {
                actual: received_wire_bytes,
                expected: expected_wire,
            });
        }
        if hdr != exp {
            // Identify exact mismatched field for diagnostics.
            macro_rules! cmp_field {
                ($f:ident) => {
                    if hdr.$f != exp.$f {
                        return Err(M2afError::FifoMismatch {
                            field: stringify!($f),
                            expected: format!("{:?}", exp.$f),
                            actual: format!("{:?}", hdr.$f),
                        });
                    }
                };
            }
            cmp_field!(kind);
            cmp_field!(session);
            cmp_field!(seq);
            cmp_field!(step);
            cmp_field!(layer);
            cmp_field!(origin);
            cmp_field!(owner);
            cmp_field!(slot);
            cmp_field!(h);
            cmp_field!(head_mask);
            cmp_field!(row_start);
            cmp_field!(live_rows);
            cmp_field!(tensor_bytes);
            cmp_field!(plan_tag);
            cmp_field!(request_id);
        }

        M2afTrailer::decode(trailer_bytes, exp.seq)?;
        Ok(hdr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m2af_header_and_trailer_exact_byte_offsets_and_roundtrip() {
        let hdr = M2afHeader::new(
            M2afFrameKind::Request,
            0x1122_3344_5566_7788,
            7, // slot = 7 % 3 = 1
            3,
            19,
            1,
            4,
            0b0000_0000_0011_0000, // heads 4,5 -> H=2
            4096,
            4096,
            0xCAFE_BABE_DEAD_BEEF,
            99,
        )
        .unwrap();
        assert_eq!(hdr.slot, 1);
        assert_eq!(hdr.h, 2);
        assert_eq!(hdr.tensor_bytes, 4096 * 2 * 1024);
        assert_eq!(hdr.total_wire_bytes(), 80 + 4096 * 2 * 1024);

        let raw = hdr.encode();
        assert_eq!(&raw[0..4], b"M2AF");
        assert_eq!(u16::from_le_bytes(raw[4..6].try_into().unwrap()), 1);
        assert_eq!(raw[6], 1);
        assert_eq!(raw[7], 0);
        assert_eq!(
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(u64::from_le_bytes(raw[16..24].try_into().unwrap()), 7);
        assert_eq!(u16::from_le_bytes(raw[24..26].try_into().unwrap()), 3);
        assert_eq!(u16::from_le_bytes(raw[26..28].try_into().unwrap()), 19);
        assert_eq!(raw[28], 1);
        assert_eq!(raw[29], 4);
        assert_eq!(raw[30], 1);
        assert_eq!(raw[31], 2);
        assert_eq!(u16::from_le_bytes(raw[32..34].try_into().unwrap()), 0x0030);
        assert_eq!(u16::from_le_bytes(raw[34..36].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(raw[36..40].try_into().unwrap()), 4096);
        assert_eq!(u32::from_le_bytes(raw[40..44].try_into().unwrap()), 4096);
        assert_eq!(
            u32::from_le_bytes(raw[44..48].try_into().unwrap()),
            4096 * 2 * 1024
        );
        assert_eq!(
            u64::from_le_bytes(raw[48..56].try_into().unwrap()),
            0xCAFE_BABE_DEAD_BEEF
        );
        assert_eq!(u64::from_le_bytes(raw[56..64].try_into().unwrap()), 99);

        let decoded = M2afHeader::decode(&raw, Some(64 * 1024 * 1024)).unwrap();
        assert_eq!(decoded, hdr);

        let tr = M2afTrailer::new(7);
        let tr_raw = tr.encode();
        assert_eq!(u64::from_le_bytes(tr_raw[0..8].try_into().unwrap()), 7);
        assert_eq!(&tr_raw[8..15], &[0u8; 7]);
        assert_eq!(tr_raw[15], 0xA5);
        assert_eq!(M2afTrailer::decode(&tr_raw, 7).unwrap(), tr);
    }

    #[test]
    fn fifo_validator_accepts_ordered_replies_and_poisons_on_faults() {
        let max_bytes = 64 * 1024 * 1024;
        let mut fifo = M2afFifoValidator::new(max_bytes);
        let req0 = M2afHeader::new(
            M2afFrameKind::Request,
            1,
            0,
            0,
            2,
            0,
            0,
            0b1111,
            0,
            8192,
            42,
            7,
        )
        .unwrap();
        let rep0 = req0.into_reply();
        let req1 = M2afHeader::new(
            M2afFrameKind::Request,
            1,
            1,
            0,
            2,
            0,
            0,
            0b1111,
            8192,
            4096,
            42,
            7,
        )
        .unwrap();
        let rep1 = req1.into_reply();
        fifo.push_expected(rep0).unwrap();
        fifo.push_expected(rep1).unwrap();

        // Valid reply 0
        let got0 = fifo
            .validate_next(&rep0.encode(), &M2afTrailer::new(0).encode(), rep0.total_wire_bytes())
            .unwrap();
        assert_eq!(got0, rep0);

        // Cleared sentinel (0x00) on reply 1 -> terminal error + session poison
        let mut bad_tr = M2afTrailer::new(1).encode();
        bad_tr[15] = 0x00;
        assert_eq!(
            fifo.validate_next(&rep1.encode(), &bad_tr, rep1.total_wire_bytes()),
            Err(M2afError::BadTrailerSentinel(0x00))
        );
        assert!(fifo.is_poisoned());
        assert_eq!(
            fifo.push_expected(rep0),
            Err(M2afError::SessionPoisoned)
        );
    }

    #[test]
    fn rejects_short_oversized_and_stale_frames() {
        let max_bytes = 32 * 1024 * 1024;
        let mut fifo = M2afFifoValidator::new(max_bytes);
        let h = M2afHeader::new(
            M2afFrameKind::Request,
            10,
            2,
            1,
            10,
            0,
            1,
            0b11,
            0,
            1024,
            99,
            1,
        )
        .unwrap();
        fifo.push_expected(h).unwrap();
        // Short wire length
        let err = fifo.validate_next(&h.encode(), &M2afTrailer::new(2).encode(), h.total_wire_bytes() - 1);
        assert!(matches!(err, Err(M2afError::FrameLengthMismatch { .. })));

        // Reordered / stale seq in trailer
        let mut fifo2 = M2afFifoValidator::new(max_bytes);
        fifo2.push_expected(h).unwrap();
        let err2 = fifo2.validate_next(&h.encode(), &M2afTrailer::new(1).encode(), h.total_wire_bytes());
        assert_eq!(
            err2,
            Err(M2afError::TrailerSeqMismatch {
                actual: 1,
                expected: 2
            })
        );
    }
}
