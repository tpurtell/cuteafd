//! Static decode/verify step plan for NemoChonk (`1×RTX` and balanced `2×RTX` TP2).
//!
//! Splits a full trunk decode/verify step into maximal rank-local compute sections
//! ([`StepChunk::Section`]) separated by host/transport joins ([`StepChunk::Join`]:
//! `PeerExchange` push/signal/wait and Spark RDMA dispatch/land) and DSA boundaries
//! (so non-DSA GDP/FFN sections never duplicate across DSA page-table strides).
//!
//! Final `readout_final + lm_head` is fused directly into the final block's epilogue
//! on `head_rank` so it always satisfies CUDA's `>= 3` node capture threshold. With a split head
//! the plan ends at the readout, and the head pass of `split_head` follows it.
use super::graphs::{Key, Route};
use crate::shared::decode_graph::GraphGeometry;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache,
    config::{BlockFfn, BlockMixer, NemoChonkConfig},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerSlot {
    Attn,
    Ffn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerPayload {
    PartialF32,
    DeltaBf16,
    Tp2RoutedLatent,
    LatentSumBf16,
}

/// One host/transport join strictly outside CUDA graph capture (skipped during startup warming).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinOp {
    PeerPush {
        from: usize,
        slot: PeerSlot,
        payload: PeerPayload,
    },
    PeerSignal {
        from: usize,
        slot: PeerSlot,
    },
    PeerWait {
        at: usize,
        slot: PeerSlot,
    },
    SparkDispatch {
        block: usize,
        sublayer: usize,
    },
    /// Rank 1 half of a 2×RTX partial-cached routed MoE layer (`split_routes_by_bitset` +
    /// `Exl3Tp2[1]` into rank 1's persistent FP32 output buffer, outside CUDA graph capture).
    PartialTp2Dispatch {
        block: usize,
        sublayer: usize,
    },
    SparkLand {
        block: usize,
        sublayer: usize,
        partial_tp2: bool,
    },
}

/// One strictly rank-local GPU launch group inside a decode/verify step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalOp {
    WideReadMixer {
        block: usize,
    },
    GdpBody {
        block: usize,
        f32_out: bool,
    },
    DsaBody {
        block: usize,
        has_indexer: bool,
        indexer_source: usize,
    },
    ReduceAttnToDelta {
        sublayer: usize,
    },
    WideWriteMixer {
        block: usize,
        from_peer: bool,
    },
    DenseBody {
        block: usize,
        f32_out: bool,
    },
    ReduceFfnToDelta {
        sublayer: usize,
    },
    WideWriteDense {
        block: usize,
    },
    MoeOnboardedTp1 {
        block: usize,
    },
    MoeWideRead {
        sublayer: usize,
    },
    MoeRouteAndDown {
        sublayer: usize,
        from_shortcut: bool,
    },
    MoeSharedBody {
        sublayer: usize,
        f32_out: bool,
    },
    ReduceSharedFfn {
        sublayer: usize,
    },
    MoeTp2Routed {
        sublayer: usize,
    },
    ReduceLatentAttn,
    MoePostLatent {
        block: usize,
        sublayer: usize,
        from_peer_attn: bool,
    },
    ReadoutAndHead,
    /// Final hidden rows only, for a head split over both cards.
    Readout,
}

impl LocalOp {
    /// Conservative lower bound on native CUDA kernel nodes launched by this op.
    pub fn min_nodes(self, latent_rms_norm: bool) -> usize {
        match self {
            Self::WideReadMixer { .. }
            | Self::WideWriteMixer { .. }
            | Self::WideWriteDense { .. }
            | Self::MoeWideRead { .. }
            | Self::Readout => 1,
            Self::ReduceAttnToDelta { .. }
            | Self::ReduceFfnToDelta { .. }
            | Self::ReduceSharedFfn { .. }
            | Self::ReduceLatentAttn
            | Self::ReadoutAndHead => 2,
            Self::MoeRouteAndDown { .. } | Self::MoeSharedBody { .. } => 3,
            Self::MoePostLatent { .. } => 2 + usize::from(latent_rms_norm),
            Self::DenseBody { .. } | Self::MoeTp2Routed { .. } => 4,
            Self::GdpBody { .. } => 6,
            Self::DsaBody { has_indexer, .. } => if has_indexer { 13 } else { 6 },
            Self::MoeOnboardedTp1 { .. } => 11 + usize::from(latent_rms_norm),
        }
    }

    /// Which peer receive slot (if any) this local op reads on its executing rank.
    pub fn reads_peer_slot(self) -> Option<PeerSlot> {
        match self {
            Self::ReduceAttnToDelta { .. }
            | Self::WideWriteMixer { from_peer: true, .. }
            | Self::ReduceLatentAttn
            | Self::MoePostLatent { from_peer_attn: true, .. } => Some(PeerSlot::Attn),
            Self::ReduceFfnToDelta { .. } | Self::ReduceSharedFfn { .. } => Some(PeerSlot::Ffn),
            _ => None,
        }
    }
}

/// One contiguous rank-local section of a decode/verify step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub id: usize,
    pub rank: usize,
    pub ops: Vec<LocalOp>,
    pub has_gdp: bool,
    pub has_dsa: bool,
    pub has_head: bool,
    /// When `has_dsa`, `(block_idx, has_indexer, indexer_source_block)` for host invariant tracking.
    pub dsa_indexer: Option<(usize, bool, usize)>,
    /// True when conservative native node count is `>= 3` (eligible for CUDA graph capture).
    pub capturable: bool,
}

impl Section {
    pub fn key(&self, rows: usize, width: usize, speculative: bool) -> Key {
        let route = if self.has_gdp {
            if speculative {
                Route::Verify
            } else {
                Route::Decode
            }
        } else if self.has_head {
            Route::Head
        } else {
            Route::Shared
        };
        Key {
            section: self.id,
            rows,
            route,
            geometry: GraphGeometry::paged(width, width, self.has_dsa),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepChunk {
    Section(Section),
    Join(JoinOp),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPlan {
    pub chunks: Vec<StepChunk>,
}

#[derive(Debug, Clone, Copy)]
enum RawItem {
    Local { rank: usize, op: LocalOp },
    Join(JoinOp),
    /// Explicit section boundary (separates DSA mixers from non-DSA GDP/FFN runs on 1×RTX).
    Break,
}

/// Rank 0 starts a prefill mixer. If rank 1 owns DSA, signal it before dispatch
/// so its delta can arrive while rank 0 stages the request, as in the decode plan.
#[derive(Debug, Clone, Copy)]
pub(super) enum PrefillStart {
    Mixer,
    Spark { signal: bool },
}

pub(super) fn prefill_start(
    cfg: &NemoChonkConfig,
    block_idx: usize,
    ranks: usize,
    spark: bool,
) -> PrefillStart {
    if spark && cfg.moe.shortcut_moe_pos1 {
        PrefillStart::Spark { signal: cache::dsa_owner(cfg, block_idx, ranks) == Some(1) }
    } else {
        PrefillStart::Mixer
    }
}

/// Rank 0 routes and projects one Spark layer's rows and sends them. The send copies its sources in
/// stream order, so whatever follows may reuse `stage`.
fn push_spark_send(raw: &mut Vec<RawItem>, block: usize, sublayer: usize, from_shortcut: bool) {
    raw.push(RawItem::Local {
        rank: 0,
        op: LocalOp::MoeRouteAndDown { sublayer, from_shortcut },
    });
    raw.push(RawItem::Join(JoinOp::SparkDispatch { block, sublayer }));
}

/// Rank 1 routes and projects one 2×RTX partial-cached layer's rows and launches its local TP2
/// hot-expert shard into `Exl3Tp2[1].output()` (independent of `stage`, so the mixer may reuse
/// `stage` right after).
fn push_partial_tp2_r1(raw: &mut Vec<RawItem>, block: usize, sublayer: usize, from_shortcut: bool) {
    raw.push(RawItem::Local {
        rank: 1,
        op: LocalOp::MoeRouteAndDown { sublayer, from_shortcut },
    });
    raw.push(RawItem::Join(JoinOp::PartialTp2Dispatch { block, sublayer }));
}

impl StepPlan {
    pub fn build(
        cfg: &NemoChonkConfig,
        ranks: usize,
        split_head: bool,
        is_onboarded: impl Fn(usize) -> bool,
    ) -> Result<Self> {
        Self::build_with_partial(cfg, ranks, split_head, is_onboarded, |_| false)
    }

    pub fn build_with_partial(
        cfg: &NemoChonkConfig,
        ranks: usize,
        split_head: bool,
        is_onboarded: impl Fn(usize) -> bool,
        is_partial: impl Fn(usize) -> bool,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && (ranks == 2 || !split_head),
            "NemoChonk step plan supports 1 or 2 ranks and splits the head over 2, got {ranks}"
        );
        ensure!(!cfg.blocks.is_empty(), "NemoChonk config has zero blocks");
        let mut raw = Vec::with_capacity(cfg.blocks.len() * 12);
        let last_block = cfg.blocks.len() - 1;
        let shortcut = cfg.moe.shortcut_moe_pos1;
        // The shortcut input is read from the residual before the mixer, so a Spark layer's wave
        // departs ahead of the mixer and the Sparks work behind it.
        let send_first = |ffn: BlockFfn| match ffn {
            BlockFfn::Moe { sublayer } if shortcut && !is_onboarded(sublayer) => Some(sublayer),
            _ => None,
        };
        let send_partial_r1 = |ffn: BlockFfn| match ffn {
            BlockFfn::Moe { sublayer }
                if shortcut && !is_onboarded(sublayer) && is_partial(sublayer) =>
            {
                Some(sublayer)
            }
            _ => None,
        };

        if ranks == 1 {
            for (block_idx, block) in cfg.blocks.iter().enumerate() {
                match block.mixer {
                    BlockMixer::Gdp => {
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::WideReadMixer { block: block_idx },
                        });
                        if let Some(sublayer) = send_first(block.ffn) {
                            push_spark_send(&mut raw, block_idx, sublayer, true);
                        }
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::GdpBody {
                                block: block_idx,
                                f32_out: false,
                            },
                        });
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::WideWriteMixer {
                                block: block_idx,
                                from_peer: false,
                            },
                        });
                    }
                    BlockMixer::Dsa {
                        has_indexer,
                        indexer_source_block,
                    } => {
                        raw.push(RawItem::Break);
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::WideReadMixer { block: block_idx },
                        });
                        if let Some(sublayer) = send_first(block.ffn) {
                            push_spark_send(&mut raw, block_idx, sublayer, true);
                        }
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::DsaBody {
                                block: block_idx,
                                has_indexer,
                                indexer_source: indexer_source_block,
                            },
                        });
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::WideWriteMixer {
                                block: block_idx,
                                from_peer: false,
                            },
                        });
                        raw.push(RawItem::Break);
                    }
                }
                match block.ffn {
                    BlockFfn::None => {}
                    BlockFfn::Dense { .. } => {
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::DenseBody {
                                block: block_idx,
                                f32_out: false,
                            },
                        });
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::WideWriteDense { block: block_idx },
                        });
                    }
                    BlockFfn::Moe { sublayer } if is_onboarded(sublayer) => {
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeOnboardedTp1 { block: block_idx },
                        });
                    }
                    BlockFfn::Moe { sublayer } => {
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeWideRead { sublayer },
                        });
                        if !shortcut {
                            push_spark_send(&mut raw, block_idx, sublayer, false);
                        }
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeSharedBody {
                                sublayer,
                                f32_out: false,
                            },
                        });
                        raw.push(RawItem::Join(JoinOp::SparkLand {
                            block: block_idx,
                            sublayer,
                            partial_tp2: false,
                        }));
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoePostLatent {
                                block: block_idx,
                                sublayer,
                                from_peer_attn: false,
                            },
                        });
                    }
                }
            }
            raw.push(RawItem::Local {
                rank: 0,
                op: LocalOp::ReadoutAndHead,
            });
        } else {
            let mut head_emitted = false;
            // Inter-block TP2 epilogue buffer: keeps block `b`'s post-FFN epilogue fused into
            // block `b+1`'s GDP mixer prologue (eliminating ~54–70 tiny 5-node sections/step and
            // overlapping GDP behind the cross-rank `Attn`-reuse fence).
            let mut post_ffn: [Vec<RawItem>; 2] = [Vec::new(), Vec::new()];
            // `attn_fence[r] == true` means rank `r`'s buffered `post_ffn[r]` reads `recv[r, Attn]`
            // and must emit `PeerSignal(r, Ffn)` after consuming it so peer `1-r` can `PeerWait(1-r, Ffn)`
            // before overwriting `recv[r, Attn]` on its next `PeerPush(1-r, Attn)`.
            let mut attn_fence = [false; 2];

            for (block_idx, block) in cfg.blocks.iter().enumerate() {
                let is_last = block_idx == last_block;
                let mut post_mixer: [Vec<RawItem>; 2] = [Vec::new(), Vec::new()];
                match block.mixer {
                    BlockMixer::Gdp => {
                        for r in 0..2 {
                            raw.extend(post_ffn[r].drain(..));
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::WideReadMixer { block: block_idx },
                            });
                            if let (0, Some(sublayer)) = (r, send_first(block.ffn)) {
                                push_spark_send(&mut raw, block_idx, sublayer, true);
                            }
                            if let (1, Some(sublayer)) = (r, send_partial_r1(block.ffn)) {
                                push_partial_tp2_r1(&mut raw, block_idx, sublayer, true);
                            }
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::GdpBody {
                                    block: block_idx,
                                    f32_out: true,
                                },
                            });
                            if attn_fence[r] {
                                raw.push(RawItem::Join(JoinOp::PeerSignal {
                                    from: r,
                                    slot: PeerSlot::Ffn,
                                }));
                            }
                        }
                        for r in 0..2 {
                            if attn_fence[1 - r] {
                                raw.push(RawItem::Join(JoinOp::PeerWait {
                                    at: r,
                                    slot: PeerSlot::Ffn,
                                }));
                            }
                            raw.push(RawItem::Join(JoinOp::PeerPush {
                                from: r,
                                slot: PeerSlot::Attn,
                                payload: PeerPayload::PartialF32,
                            }));
                        }
                        for r in 0..2 {
                            post_mixer[r].push(RawItem::Join(JoinOp::PeerWait {
                                at: r,
                                slot: PeerSlot::Attn,
                            }));
                            post_mixer[r].push(RawItem::Local {
                                rank: r,
                                op: LocalOp::ReduceAttnToDelta {
                                    sublayer: block.mixer_sublayer,
                                },
                            });
                            post_mixer[r].push(RawItem::Local {
                                rank: r,
                                op: LocalOp::WideWriteMixer {
                                    block: block_idx,
                                    from_peer: false,
                                },
                            });
                        }
                    }
                    BlockMixer::Dsa {
                        has_indexer,
                        indexer_source_block,
                    } => {
                        let owner = cache::dsa_owner(cfg, block_idx, 2)
                            .with_context(|| format!("NemoChonk DSA block {block_idx} lacks TP2 owner"))?;
                        let other = 1 - owner;
                        let has_shortcut = matches!(block.ffn, BlockFfn::Moe { .. }) && shortcut;
                        // Drain buffered post-FFN epilogues before DSA so `DsaBody` stays isolated
                        // (preventing non-DSA ops from duplicating across DSA width buckets), while
                        // fusing `other`'s 1-node shortcut `WideReadMixer` into `post_ffn[other]`.
                        raw.extend(post_ffn[other].drain(..));
                        if has_shortcut {
                            raw.push(RawItem::Local {
                                rank: other,
                                op: LocalOp::WideReadMixer { block: block_idx },
                            });
                        }
                        if attn_fence[other] {
                            raw.push(RawItem::Join(JoinOp::PeerSignal {
                                from: other,
                                slot: PeerSlot::Ffn,
                            }));
                        }
                        raw.push(RawItem::Join(JoinOp::PeerSignal {
                            from: other,
                            slot: PeerSlot::Attn,
                        }));
                        // After the signals, so the owner's DSA does not wait for the send.
                        if let (0, Some(sublayer)) = (other, send_first(block.ffn)) {
                            push_spark_send(&mut raw, block_idx, sublayer, true);
                        }
                        if let (1, Some(sublayer)) = (other, send_partial_r1(block.ffn)) {
                            push_partial_tp2_r1(&mut raw, block_idx, sublayer, true);
                        }
                        raw.extend(post_ffn[owner].drain(..));
                        if attn_fence[owner] {
                            raw.push(RawItem::Join(JoinOp::PeerSignal {
                                from: owner,
                                slot: PeerSlot::Ffn,
                            }));
                        }
                        if attn_fence[other] {
                            raw.push(RawItem::Join(JoinOp::PeerWait {
                                at: owner,
                                slot: PeerSlot::Ffn,
                            }));
                        }
                        if attn_fence[owner] {
                            raw.push(RawItem::Join(JoinOp::PeerWait {
                                at: other,
                                slot: PeerSlot::Ffn,
                            }));
                        }
                        raw.push(RawItem::Break);
                        raw.push(RawItem::Local {
                            rank: owner,
                            op: LocalOp::WideReadMixer { block: block_idx },
                        });
                        if let (0, Some(sublayer)) = (owner, send_first(block.ffn)) {
                            push_spark_send(&mut raw, block_idx, sublayer, true);
                        }
                        if let (1, Some(sublayer)) = (owner, send_partial_r1(block.ffn)) {
                            push_partial_tp2_r1(&mut raw, block_idx, sublayer, true);
                        }
                        raw.push(RawItem::Local {
                            rank: owner,
                            op: LocalOp::DsaBody {
                                block: block_idx,
                                has_indexer,
                                indexer_source: indexer_source_block,
                            },
                        });
                        raw.push(RawItem::Join(JoinOp::PeerWait {
                            at: owner,
                            slot: PeerSlot::Attn,
                        }));
                        raw.push(RawItem::Join(JoinOp::PeerPush {
                            from: owner,
                            slot: PeerSlot::Attn,
                            payload: PeerPayload::DeltaBf16,
                        }));
                        post_mixer[owner].push(RawItem::Local {
                            rank: owner,
                            op: LocalOp::WideWriteMixer {
                                block: block_idx,
                                from_peer: false,
                            },
                        });
                        post_mixer[other].push(RawItem::Join(JoinOp::PeerWait {
                            at: other,
                            slot: PeerSlot::Attn,
                        }));
                        post_mixer[other].push(RawItem::Local {
                            rank: other,
                            op: LocalOp::WideWriteMixer {
                                block: block_idx,
                                from_peer: true,
                            },
                        });
                    }
                }

                match block.ffn {
                    BlockFfn::None => {
                        post_ffn[0].extend(post_mixer[0].drain(..));
                        post_ffn[1].extend(post_mixer[1].drain(..));
                        attn_fence = [true, true];
                    }
                    BlockFfn::Dense { sublayer } => {
                        for r in 0..2 {
                            raw.extend(post_mixer[r].drain(..));
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::DenseBody {
                                    block: block_idx,
                                    f32_out: true,
                                },
                            });
                            raw.push(RawItem::Join(JoinOp::PeerPush {
                                from: r,
                                slot: PeerSlot::Ffn,
                                payload: PeerPayload::PartialF32,
                            }));
                        }
                        for r in 0..2 {
                            post_ffn[r].push(RawItem::Join(JoinOp::PeerWait {
                                at: r,
                                slot: PeerSlot::Ffn,
                            }));
                            post_ffn[r].push(RawItem::Local {
                                rank: r,
                                op: LocalOp::ReduceFfnToDelta { sublayer },
                            });
                            post_ffn[r].push(RawItem::Local {
                                rank: r,
                                op: LocalOp::WideWriteDense { block: block_idx },
                            });
                        }
                        attn_fence = [false; 2];
                    }
                    BlockFfn::Moe { sublayer } if is_onboarded(sublayer) => {
                        for r in 0..2 {
                            raw.extend(post_mixer[r].drain(..));
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::MoeWideRead { sublayer },
                            });
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::MoeSharedBody {
                                    sublayer,
                                    f32_out: true,
                                },
                            });
                            raw.push(RawItem::Join(JoinOp::PeerPush {
                                from: r,
                                slot: PeerSlot::Ffn,
                                payload: PeerPayload::PartialF32,
                            }));
                        }
                        for r in 0..2 {
                            raw.push(RawItem::Join(JoinOp::PeerWait {
                                at: r,
                                slot: PeerSlot::Ffn,
                            }));
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::ReduceSharedFfn { sublayer },
                            });
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::MoeRouteAndDown {
                                    sublayer,
                                    from_shortcut: shortcut,
                                },
                            });
                            raw.push(RawItem::Local {
                                rank: r,
                                op: LocalOp::MoeTp2Routed { sublayer },
                            });
                            raw.push(RawItem::Join(JoinOp::PeerPush {
                                from: r,
                                slot: PeerSlot::Attn,
                                payload: PeerPayload::Tp2RoutedLatent,
                            }));
                        }
                        for r in 0..2 {
                            post_ffn[r].push(RawItem::Join(JoinOp::PeerWait {
                                at: r,
                                slot: PeerSlot::Attn,
                            }));
                            post_ffn[r].push(RawItem::Local {
                                rank: r,
                                op: LocalOp::ReduceLatentAttn,
                            });
                            post_ffn[r].push(RawItem::Local {
                                rank: r,
                                op: LocalOp::MoePostLatent {
                                    block: block_idx,
                                    sublayer,
                                    from_peer_attn: false,
                                },
                            });
                        }
                        attn_fence = [true, true];
                    }
                    BlockFfn::Moe { sublayer } => {
                        // Spark-hosted TP2 MoE: R0's wave is in flight (from before the mixer with a
                        // shortcut input, else from here); both ranks overlap split shared experts; R0 lands Spark & pushes latent sum to R1;
                        // both ranks fold shared F32 reduce into their post-latent epilogue fused
                        // into the next block's GDP mixer prologue.
                        raw.extend(post_mixer[0].drain(..));
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeWideRead { sublayer },
                        });
                        if !shortcut {
                            push_spark_send(&mut raw, block_idx, sublayer, false);
                        }
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeSharedBody {
                                sublayer,
                                f32_out: true,
                            },
                        });
                        raw.push(RawItem::Join(JoinOp::PeerPush {
                            from: 0,
                            slot: PeerSlot::Ffn,
                            payload: PeerPayload::PartialF32,
                        }));

                        let partial = is_partial(sublayer);
                        raw.extend(post_mixer[1].drain(..));
                        raw.push(RawItem::Local {
                            rank: 1,
                            op: LocalOp::MoeWideRead { sublayer },
                        });
                        if !shortcut && partial {
                            push_partial_tp2_r1(&mut raw, block_idx, sublayer, false);
                        }
                        raw.push(RawItem::Local {
                            rank: 1,
                            op: LocalOp::MoeSharedBody {
                                sublayer,
                                f32_out: true,
                            },
                        });
                        raw.push(RawItem::Join(JoinOp::PeerPush {
                            from: 1,
                            slot: PeerSlot::Ffn,
                            payload: PeerPayload::PartialF32,
                        }));

                        raw.push(RawItem::Join(JoinOp::PeerWait {
                            at: 0,
                            slot: PeerSlot::Ffn,
                        }));
                        raw.push(RawItem::Join(JoinOp::PeerWait {
                            at: 1,
                            slot: PeerSlot::Ffn,
                        }));
                        if partial {
                            // `PeerWait(0/1, Ffn)` guarantees `attn` is causally free on both
                            // ranks: rank 1 pushes its FP32 TP2 hot-expert partial into
                            // `recv[0, Attn]`, and rank 0 reduces it with `Exl3Tp2[0]` before
                            // landing the masked Spark wave and pushing `LatentSumBf16` back.
                            raw.push(RawItem::Join(JoinOp::PeerPush {
                                from: 1,
                                slot: PeerSlot::Attn,
                                payload: PeerPayload::Tp2RoutedLatent,
                            }));
                            raw.push(RawItem::Join(JoinOp::PeerWait {
                                at: 0,
                                slot: PeerSlot::Attn,
                            }));
                        }
                        raw.push(RawItem::Join(JoinOp::SparkLand {
                            block: block_idx,
                            sublayer,
                            partial_tp2: partial,
                        }));
                        raw.push(RawItem::Join(JoinOp::PeerPush {
                            from: 0,
                            slot: PeerSlot::Attn,
                            payload: PeerPayload::LatentSumBf16,
                        }));

                        post_ffn[1].push(RawItem::Join(JoinOp::PeerWait {
                            at: 1,
                            slot: PeerSlot::Attn,
                        }));
                        post_ffn[1].push(RawItem::Local {
                            rank: 1,
                            op: LocalOp::ReduceSharedFfn { sublayer },
                        });
                        post_ffn[1].push(RawItem::Local {
                            rank: 1,
                            op: LocalOp::MoePostLatent {
                                block: block_idx,
                                sublayer,
                                from_peer_attn: true,
                            },
                        });

                        post_ffn[0].push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::ReduceSharedFfn { sublayer },
                        });
                        post_ffn[0].push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoePostLatent {
                                block: block_idx,
                                sublayer,
                                from_peer_attn: false,
                            },
                        });
                        attn_fence = [false, true];
                    }
                }

                if is_last {
                    // Drain final block epilogues and fuse the readout (and a whole head) onto rank 1.
                    raw.extend(post_ffn[0].drain(..));
                    raw.extend(post_ffn[1].drain(..));
                    raw.push(RawItem::Local {
                        rank: 1,
                        op: if split_head { LocalOp::Readout } else { LocalOp::ReadoutAndHead },
                    });
                    head_emitted = true;
                    for r in 0..2 {
                        if attn_fence[r] {
                            raw.push(RawItem::Join(JoinOp::PeerSignal {
                                from: r,
                                slot: PeerSlot::Ffn,
                            }));
                        }
                    }
                    for r in 0..2 {
                        if attn_fence[1 - r] {
                            raw.push(RawItem::Join(JoinOp::PeerWait {
                                at: r,
                                slot: PeerSlot::Ffn,
                            }));
                        }
                    }
                    attn_fence = [false; 2];
                }
            }
            ensure!(head_emitted, "NemoChonk TP2 step plan did not emit ReadoutAndHead");
            // Exit fence proves rank 1 finished reading the last block's `ffn` slot before
            // rank 0 reuses `ffn` in the next step's `embed_wide` or MTP step 0. A split head pass starts
            // with the same edge: rank 1 pushes the readout's rows on `attn`.
            if !split_head {
                raw.push(RawItem::Join(JoinOp::PeerSignal {
                    from: 1,
                    slot: PeerSlot::Attn,
                }));
                raw.push(RawItem::Join(JoinOp::PeerWait {
                    at: 0,
                    slot: PeerSlot::Attn,
                }));
            }
        }

        // Merge consecutive local ops on the same rank into maximal rank-local sections.
        let latent_norm = cfg.moe.expert_latent_rms_norm;
        let mut chunks = Vec::new();
        let mut cur_rank: Option<usize> = None;
        let mut cur_ops: Vec<LocalOp> = Vec::new();
        let mut next_id = 0usize;

        let flush = |chunks: &mut Vec<StepChunk>,
                     cur_rank: &mut Option<usize>,
                     cur_ops: &mut Vec<LocalOp>,
                     next_id: &mut usize| {
            let Some(rank) = cur_rank.take() else {
                return;
            };
            if cur_ops.is_empty() {
                return;
            }
            let ops = std::mem::take(cur_ops);
            let has_gdp = ops.iter().any(|op| matches!(op, LocalOp::GdpBody { .. }));
            let dsa_indexer = ops.iter().find_map(|op| match *op {
                LocalOp::DsaBody {
                    block,
                    has_indexer,
                    indexer_source,
                } => Some((block, has_indexer, indexer_source)),
                _ => None,
            });
            let has_dsa = dsa_indexer.is_some();
            let has_head = ops.iter().any(|op| matches!(op, LocalOp::ReadoutAndHead | LocalOp::Readout));
            let min_nodes: usize = ops.iter().map(|op| op.min_nodes(latent_norm)).sum();
            let id = *next_id;
            *next_id += 1;
            chunks.push(StepChunk::Section(Section {
                id,
                rank,
                ops,
                has_gdp,
                has_dsa,
                has_head,
                dsa_indexer,
                capturable: min_nodes >= 3,
            }));
        };

        for item in raw {
            match item {
                RawItem::Break => flush(&mut chunks, &mut cur_rank, &mut cur_ops, &mut next_id),
                RawItem::Join(join) => {
                    flush(&mut chunks, &mut cur_rank, &mut cur_ops, &mut next_id);
                    chunks.push(StepChunk::Join(join));
                }
                RawItem::Local { rank, op } => {
                    if cur_rank != Some(rank) {
                        flush(&mut chunks, &mut cur_rank, &mut cur_ops, &mut next_id);
                        cur_rank = Some(rank);
                    }
                    cur_ops.push(op);
                }
            }
        }
        flush(&mut chunks, &mut cur_rank, &mut cur_ops, &mut next_id);

        Ok(Self { chunks })
    }

    pub fn sections(&self) -> impl Iterator<Item = &Section> {
        self.chunks.iter().filter_map(|c| match c {
            StepChunk::Section(s) => Some(s),
            StepChunk::Join(_) => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemochonk::execution::tests::Tp2ProtocolSim;
    use crate::families::nemochonk::options::tests::{flash_config, nano_config};

    #[test]
    fn nano_1x_plan_fuses_into_compact_capturable_sections_with_isolated_dsa() -> Result<()> {
        let cfg = nano_config();
        let plan = StepPlan::build(&cfg, 1, false, |_| true)?;
        let sections: Vec<&Section> = plan.sections().collect();
        let dsa: Vec<_> = sections.iter().filter(|s| s.has_dsa).collect();
        let non_dsa: Vec<_> = sections.iter().filter(|s| !s.has_dsa).collect();
        assert_eq!(dsa.len(), cfg.dsa_blocks().len());
        assert!(
            sections.iter().all(|s| s.capturable),
            "every 1x Nano section must have >= 3 nodes"
        );
        assert!(
            dsa.iter().all(|s| !s.has_gdp),
            "DSA sections must never mix with GDP"
        );
        assert_eq!(
            sections.iter().filter(|s| s.has_head).count(),
            1,
            "ReadoutAndHead emitted once inside final section"
        );
        // 8 DSA blocks split the 30-block trunk into at most 9 non-DSA runs (<= 17 total sections!).
        assert!(
            non_dsa.len() <= 9 && sections.len() <= 17,
            "expected compact fused Nano 1x plan, got {} total ({} non-DSA, {} DSA)",
            sections.len(),
            non_dsa.len(),
            dsa.len()
        );
        Ok(())
    }

    #[test]
    fn flash_1x_and_2x_plans_have_zero_two_node_sections_and_fused_head() -> Result<()> {
        for (name, cfg, ranks, split_head, onboard_count) in [
            ("nano-1x", nano_config(), 1, false, 28usize),
            ("nano-2x", nano_config(), 2, false, 28),
            ("nano-2x-split-head", nano_config(), 2, true, 28),
            ("flash-1x-spark", flash_config(), 1, false, 4),
            ("flash-2x-spark", flash_config(), 2, false, 22),
            ("flash-2x-split-head", flash_config(), 2, true, 22),
            ("flash-2x-all-spark", flash_config(), 2, false, 0),
            ("flash-2x-all-spark-split-head", flash_config(), 2, true, 0),
        ] {
            let moe_subs: Vec<usize> = cfg
                .moe_blocks()
                .into_iter()
                .map(|b| cfg.blocks[b].mixer_sublayer)
                .collect();
            for cfg in cache::dsa_splits(&cfg, ranks == 2) {
                let plan = StepPlan::build(&cfg, ranks, split_head, |sub| {
                    moe_subs.iter().position(|&s| s == sub).is_some_and(|i| i < onboard_count)
                })?;
                let on_card1 = plan.sections().filter(|s| s.has_dsa && s.rank == 1).count();
                assert_eq!(on_card1, if ranks == 2 { cache::dsa_layers_per_card(&cfg)[1] } else { 0 }, "{name}");
                let mut head_sections = 0usize;
                for sec in plan.sections() {
                    let min_nodes: usize = sec
                        .ops
                        .iter()
                        .map(|op| op.min_nodes(cfg.moe.expert_latent_rms_norm))
                        .sum();
                    if !sec.capturable {
                        // Only the 1-node non-owner TP2 DSA shortcut wide_read is intentionally eager.
                        assert!(
                            ranks == 2
                                && min_nodes == 1
                                && sec.ops.len() == 1
                                && matches!(sec.ops[0], LocalOp::WideReadMixer { .. }),
                            "{name}: unexpected uncapturable section (nodes={min_nodes}): {:?}",
                            sec.ops
                        );
                    } else {
                        assert!(min_nodes >= 3, "{name}: capturable section has {min_nodes} < 3 nodes");
                    }
                    if sec.has_head {
                        head_sections += 1;
                        assert!(sec.capturable, "{name}: the readout must be fused into a capturable section");
                        assert_eq!(sec.ops.contains(&LocalOp::ReadoutAndHead), !split_head, "{name}");
                    }
                }
                assert_eq!(head_sections, 1, "{name}: expected exactly one readout section");
            }
        }
        Ok(())
    }

    fn slot_idx(slot: PeerSlot) -> usize {
        match slot {
            PeerSlot::Attn => 0,
            PeerSlot::Ffn => 1,
        }
    }

    fn emit_entry(sim: &mut Tp2ProtocolSim) {
        sim.push(0, 1);
        sim.wait(1, 1);
        sim.read(1, 1);
        sim.signal(1, 1);
        sim.wait(0, 1);
    }

    fn emit_step_plan(sim: &mut Tp2ProtocolSim, plan: &StepPlan) {
        for chunk in &plan.chunks {
            match chunk {
                StepChunk::Section(sec) => {
                    for op in &sec.ops {
                        if let Some(slot) = op.reads_peer_slot() {
                            sim.read(sec.rank, slot_idx(slot));
                        }
                    }
                }
                StepChunk::Join(join) => match *join {
                    JoinOp::PeerPush { from, slot, .. } => sim.push(from, slot_idx(slot)),
                    JoinOp::PeerSignal { from, slot } => sim.signal(from, slot_idx(slot)),
                    JoinOp::PeerWait { at, slot } => sim.wait(at, slot_idx(slot)),
                    JoinOp::SparkDispatch { .. } | JoinOp::PartialTp2Dispatch { .. } => {}
                    JoinOp::SparkLand { partial_tp2, .. } => {
                        if partial_tp2 {
                            sim.read(0, slot_idx(PeerSlot::Attn));
                        }
                    }
                },
            }
        }
    }

    /// MTP step 0: host tokens embedded on rank 0 -> pushed to rank 1 on `ffn`.
    fn emit_mtp_host_embed(sim: &mut Tp2ProtocolSim) {
        emit_entry(sim);
    }

    /// MTP step `s > 0`: device `draft.argmax` on rank 1 -> pushed to rank 0 on `attn` ->
    /// rank 0 embeds via `embed_device_ids` -> pushed back to rank 1 on `ffn` -> ack `ffn`.
    fn emit_mtp_device_embed(sim: &mut Tp2ProtocolSim) {
        sim.push(1, 0);
        sim.wait(0, 0);
        sim.read(0, 0);
        sim.push(0, 1);
        sim.wait(1, 1);
        sim.read(1, 1);
        sim.signal(1, 1);
        sim.wait(0, 1);
    }

    /// A split head pass, target or drafter: hidden rows to rank 0 on `attn`, its winners back on `ffn`.
    fn emit_split_head(sim: &mut Tp2ProtocolSim) {
        use crate::shared::distributed_head::{HeadSlot, HeadStep, HEAD_STEPS};
        let slot = |s: HeadSlot| slot_idx(if s == HeadSlot::Hidden { PeerSlot::Attn } else { PeerSlot::Ffn });
        for step in HEAD_STEPS {
            match step {
                HeadStep::Push { from, slot: s } => sim.push(from, slot(s)),
                HeadStep::Wait { at, slot: s } => sim.wait(at, slot(s)),
                HeadStep::Signal { from, slot: s } => sim.signal(from, slot(s)),
                HeadStep::Half { card: 0 } => sim.read(0, slot(HeadSlot::Hidden)),
                HeadStep::Half { .. } => {}
                HeadStep::Join => sim.read(1, slot(HeadSlot::Winners)),
            }
        }
    }

    #[test]
    fn step_plan_protocol_sim_rejects_overwrite_signal_read_and_double_read_hazards() {

        // 1. Two payload pushes to the same slot before its first read -> SLOT OVERWRITE HAZARD.
        let mut sim = Tp2ProtocolSim::new(0);
        sim.push(0, 0);
        sim.push(0, 0);
        sim.signal(0, 1);
        sim.wait(1, 1);
        sim.wait(1, 0);
        sim.read(1, 0);
        sim.wait(1, 0);
        sim.read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("SLOT OVERWRITE HAZARD"),
            "expected unread slot overwrite rejection, got: {err:#}"
        );

        // 2. Signal-only wait MUST NOT mark the receive slot readable.
        let mut sim = Tp2ProtocolSim::new(0);
        sim.signal(0, 0);
        sim.wait(1, 0);
        sim.read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("READ WITHOUT PAYLOAD WAIT"),
            "expected signal-only wait to reject read, got: {err:#}"
        );

        // 3. First read MUST clear readiness so a second read without a new payload fails.
        let mut sim = Tp2ProtocolSim::new(0);
        sim.push(0, 0);
        sim.wait(1, 0);
        sim.read(1, 0);
        sim.read(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("READ WITHOUT PAYLOAD WAIT"),
            "expected double read without new payload to fail, got: {err:#}"
        );

        // 4. Waiting on a payload publication without reading it leaves unread occupancy.
        let mut sim = Tp2ProtocolSim::new(0);
        sim.push(0, 0);
        sim.wait(1, 0);
        let err = sim.try_verify().unwrap_err();
        assert!(
            err.to_string().contains("UNREAD payload"),
            "expected unread awaited payload rejection, got: {err:#}"
        );
    }

    #[test]
    fn generated_tp2_step_plan_and_device_mtp_are_deadlock_and_reuse_race_free() -> Result<()> {
        for (cfg, onboard_count, split_head) in [
            (nano_config(), 28usize, false),
            (flash_config(), 22, false),
            (flash_config(), 0, false),
            (nano_config(), 28, true),
            (flash_config(), 22, true),
            (flash_config(), 0, true),
        ] {
            let moe_subs: Vec<usize> = cfg
                .moe_blocks()
                .into_iter()
                .map(|b| cfg.blocks[b].mixer_sublayer)
                .collect();
            let plan = StepPlan::build(&cfg, 2, split_head, |sub| {
                moe_subs.iter().position(|&s| s == sub).is_some_and(|i| i < onboard_count)
            })?;
            let mut sim = Tp2ProtocolSim::new(0);
            for _ in 0..3 {
                emit_entry(&mut sim);
                emit_step_plan(&mut sim, &plan);
                let head = |sim: &mut Tp2ProtocolSim| if split_head { emit_split_head(sim) };
                head(&mut sim);
                // MTP catch-up records (host tokens) + 3-step device-side MTP chain (1 host + 2 device embeds)
                emit_mtp_host_embed(&mut sim);
                emit_mtp_host_embed(&mut sim);
                head(&mut sim);
                emit_mtp_device_embed(&mut sim);
                head(&mut sim);
                emit_mtp_device_embed(&mut sim);
                head(&mut sim);
            }
            sim.verify();
        }
        Ok(())
    }

    /// One symbolic value: the operation that made it and the values it read.
    fn val(op: &str, id: usize, inputs: &[u64]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (op, id, inputs).hash(&mut h);
        h.finish()
    }

    /// Planes `carve_ffn_stage` lays over the one `stage` region that both mixers also use.
    const STAGE: [&str; 5] = ["act", "shared_out", "latent_down", "latent_sum", "routes"];

    /// Runs a plan's ops in order over symbolic planes, with `stage` lost to whatever reuses it.
    struct Dataflow<'c> {
        cfg: &'c NemoChonkConfig,
        planes: [std::collections::HashMap<&'static str, u64>; 2],
        recv: [[Option<u64>; 2]; 2],
        wave: Option<(usize, u64)>,
        logits: Option<u64>,
    }

    impl Dataflow<'_> {
        fn get(&self, r: usize, plane: &'static str) -> u64 {
            *self.planes[r].get(plane).unwrap_or_else(|| panic!("rank {r} reads lost plane {plane}"))
        }

        fn set(&mut self, r: usize, plane: &'static str, value: u64) {
            self.planes[r].insert(plane, value);
        }

        fn lose_stage(&mut self, r: usize) {
            for plane in STAGE {
                self.planes[r].remove(plane);
            }
        }

        fn sum(&self, r: usize, local: &'static str, slot: PeerSlot) -> u64 {
            let peer = self.recv[r][slot_idx(slot)].expect("peer partial");
            let own = self.get(r, local);
            let parts = if r == 0 { [own, peer] } else { [peer, own] };
            val("sum", 0, &parts)
        }

        fn local(&mut self, r: usize, op: LocalOp) {
            let part = |f32_out: bool| if f32_out { r + 1 } else { 0 };
            match op {
                LocalOp::WideReadMixer { block } => {
                    let w = self.get(r, "residual");
                    self.set(r, "x", val("read", block, &[w]));
                    if matches!(self.cfg.blocks[block].ffn, BlockFfn::Moe { .. })
                        && self.cfg.moe.shortcut_moe_pos1
                    {
                        self.set(r, "update", val("read.shortcut", block, &[w]));
                    }
                }
                LocalOp::GdpBody { block, f32_out } => {
                    let v = val("mixer", block, &[self.get(r, "x"), part(f32_out) as u64]);
                    self.lose_stage(r);
                    self.set(r, if f32_out { "partial" } else { "delta" }, v);
                }
                LocalOp::DsaBody { block, .. } => {
                    let v = val("mixer", block, &[self.get(r, "x"), 0]);
                    self.lose_stage(r);
                    self.set(r, "delta", v);
                }
                LocalOp::ReduceAttnToDelta { .. } => {
                    let v = self.sum(r, "partial", PeerSlot::Attn);
                    self.set(r, "delta", v);
                }
                LocalOp::WideWriteMixer { block, from_peer } => {
                    let delta = if from_peer {
                        self.recv[r][0].expect("peer delta")
                    } else {
                        self.get(r, "delta")
                    };
                    let w = val("write.mixer", block, &[self.get(r, "residual"), delta]);
                    self.set(r, "residual", w);
                }
                LocalOp::DenseBody { block, f32_out } => {
                    let x = val("read.dense", block, &[self.get(r, "residual")]);
                    self.set(r, "x", x);
                    self.lose_stage(r);
                    let v = val("dense", block, &[x, part(f32_out) as u64]);
                    self.set(r, if f32_out { "partial" } else { "delta" }, v);
                }
                LocalOp::ReduceFfnToDelta { .. } => {
                    let v = self.sum(r, "partial", PeerSlot::Ffn);
                    self.set(r, "delta", v);
                }
                LocalOp::WideWriteDense { block } => {
                    let w = val("write.ffn", block, &[self.get(r, "residual"), self.get(r, "delta")]);
                    self.set(r, "residual", w);
                }
                LocalOp::MoeOnboardedTp1 { block } => {
                    let BlockFfn::Moe { sublayer } = self.cfg.blocks[block].ffn else {
                        panic!("onboarded op on non-MoE block {block}")
                    };
                    self.local(r, LocalOp::MoeWideRead { sublayer });
                    let from_shortcut = self.cfg.moe.shortcut_moe_pos1;
                    self.local(r, LocalOp::MoeRouteAndDown { sublayer, from_shortcut });
                    let experts = val("experts", sublayer, &[self.get(r, "latent_down"), self.get(r, "routes")]);
                    self.set(r, "latent_sum", experts);
                    self.local(r, LocalOp::MoeSharedBody { sublayer, f32_out: false });
                    self.local(r, LocalOp::MoePostLatent { block, sublayer, from_peer_attn: false });
                }
                LocalOp::MoeWideRead { sublayer } => {
                    let v = val("read.ffn", sublayer, &[self.get(r, "residual")]);
                    self.set(r, "x", v);
                }
                LocalOp::MoeRouteAndDown { sublayer, from_shortcut } => {
                    let input = self.get(r, if from_shortcut { "update" } else { "x" });
                    self.set(r, "routes", val("route", sublayer, &[input]));
                    self.set(r, "latent_down", val("down", sublayer, &[input]));
                }
                LocalOp::MoeSharedBody { sublayer, f32_out } => {
                    let v = val("shared", sublayer, &[self.get(r, "x"), part(f32_out) as u64]);
                    self.set(r, "act", 0);
                    self.set(r, if f32_out { "partial" } else { "shared_out" }, v);
                }
                LocalOp::ReduceSharedFfn { .. } => {
                    let v = self.sum(r, "partial", PeerSlot::Ffn);
                    self.set(r, "shared_out", v);
                }
                LocalOp::MoeTp2Routed { sublayer } => {
                    let v = [self.get(r, "latent_down"), self.get(r, "routes"), r as u64 + 1];
                    self.set(r, "trunk_out", val("experts", sublayer, &v));
                }
                LocalOp::ReduceLatentAttn => {
                    let v = self.sum(r, "trunk_out", PeerSlot::Attn);
                    self.set(r, "latent_sum", v);
                }
                LocalOp::MoePostLatent { block, from_peer_attn, .. } => {
                    let latent = if from_peer_attn {
                        self.recv[r][0].expect("peer latent")
                    } else {
                        self.get(r, "latent_sum")
                    };
                    let delta = val("up", block, &[latent]);
                    let w = [self.get(r, "residual"), delta, self.get(r, "shared_out")];
                    self.set(r, "delta", delta);
                    self.set(r, "residual", val("write.ffn", block, &w));
                }
                // The split pass itself is checked in `shared::distributed_head`.
                LocalOp::ReadoutAndHead | LocalOp::Readout => {
                    self.logits = Some(val("head", 0, &[self.get(r, "residual")]));
                }
            }
        }

        fn join(&mut self, join: JoinOp) {
            match join {
                JoinOp::PeerPush { from, slot, payload } => {
                    let plane = match payload {
                        PeerPayload::PartialF32 => "partial",
                        PeerPayload::DeltaBf16 => "delta",
                        PeerPayload::Tp2RoutedLatent => "trunk_out",
                        PeerPayload::LatentSumBf16 => "latent_sum",
                    };
                    self.recv[1 - from][slot_idx(slot)] = Some(self.get(from, plane));
                }
                JoinOp::PeerSignal { .. } | JoinOp::PeerWait { .. } => {}
                // The send copies the rows, so the wave no longer depends on the stage.
                JoinOp::SparkDispatch { sublayer, .. } => {
                    assert!(self.wave.is_none(), "two waves in flight");
                    let sent = [self.get(0, "latent_down"), self.get(0, "routes")];
                    self.wave = Some((sublayer, val("experts", sublayer, &sent)));
                }
                JoinOp::PartialTp2Dispatch { sublayer, .. } => {
                    let v = [self.get(1, "latent_down"), self.get(1, "routes"), 2];
                    self.set(1, "trunk_out", val("experts", sublayer, &v));
                }
                JoinOp::SparkLand { sublayer, partial_tp2, .. } => {
                    let (sent, sum) = self.wave.take().expect("land without a wave");
                    assert_eq!(sent, sublayer);
                    let landed = if partial_tp2 {
                        let peer = self.recv[0][slot_idx(PeerSlot::Attn)]
                            .expect("partial_tp2 SparkLand without rank-1 partial");
                        val("partial_tp2_land", sublayer, &[sum, peer])
                    } else {
                        sum
                    };
                    self.set(0, "latent_sum", landed);
                }
            }
        }
    }

    /// The layer formula itself: mixer, then FFN, with the routed rows read before the mixer when
    /// the model has the shortcut input.
    fn reference_logits(cfg: &NemoChonkConfig, ranks: usize, onboarded: impl Fn(usize) -> bool) -> u64 {
        reference_logits_with_partial(cfg, ranks, onboarded, |_| false)
    }

    fn reference_logits_with_partial(
        cfg: &NemoChonkConfig,
        ranks: usize,
        onboarded: impl Fn(usize) -> bool,
        partial: impl Fn(usize) -> bool,
    ) -> u64 {
        let split = |op: &str, id: usize, inputs: &[u64], split: bool| {
            let part = |p: u64| val(op, id, &[inputs, &[p]].concat());
            if split { val("sum", 0, &[part(1), part(2)]) } else { part(0) }
        };
        let tp2 = ranks == 2;
        let mut w = 1;
        for (b, block) in cfg.blocks.iter().enumerate() {
            let shortcut = val("read.shortcut", b, &[w]);
            let gdp = matches!(block.mixer, BlockMixer::Gdp);
            let mixed = split("mixer", b, &[val("read", b, &[w])], tp2 && gdp);
            w = val("write.mixer", b, &[w, mixed]);
            match block.ffn {
                BlockFfn::None => {}
                BlockFfn::Dense { .. } => {
                    let dense = split("dense", b, &[val("read.dense", b, &[w])], tp2);
                    w = val("write.ffn", b, &[w, dense]);
                }
                BlockFfn::Moe { sublayer } => {
                    let x = val("read.ffn", sublayer, &[w]);
                    let input = if cfg.moe.shortcut_moe_pos1 { shortcut } else { x };
                    let rows = [val("down", sublayer, &[input]), val("route", sublayer, &[input])];
                    let latent = if tp2 && onboarded(sublayer) {
                        split("experts", sublayer, &rows, true)
                    } else if tp2 && partial(sublayer) {
                        let r0_wave = val("experts", sublayer, &rows);
                        let r1_hot = val("experts", sublayer, &[rows[0], rows[1], 2]);
                        val("partial_tp2_land", sublayer, &[r0_wave, r1_hot])
                    } else {
                        val("experts", sublayer, &rows)
                    };
                    let shared = split("shared", sublayer, &[x], tp2);
                    w = val("write.ffn", b, &[w, val("up", b, &[latent]), shared]);
                }
            }
        }
        val("head", 0, &[w])
    }

    fn plan_cases() -> Vec<(NemoChonkConfig, usize, usize)> {
        let mut cases = Vec::new();
        for mut cfg in [nano_config(), flash_config()] {
            for shortcut in [true, false] {
                cfg.moe.shortcut_moe_pos1 = shortcut;
                let layers = cfg.moe_blocks().len();
                for ranks in [1, 2] {
                    for onboard in [0, 12, layers] {
                        cases.push((cfg.clone(), ranks, onboard));
                    }
                }
            }
        }
        cases
    }

    fn onboarded_first(cfg: &NemoChonkConfig, count: usize) -> impl Fn(usize) -> bool {
        let first: Vec<usize> =
            cfg.moe_blocks().into_iter().take(count).map(|b| cfg.blocks[b].mixer_sublayer).collect();
        move |sublayer| first.contains(&sublayer)
    }

    #[test]
    fn every_plan_computes_the_layer_formula_over_one_shared_stage() -> Result<()> {
        for (cfg, ranks, onboard) in plan_cases() {
            let onboarded = onboarded_first(&cfg, onboard);
            for split_head in [false, true].into_iter().take(ranks) {
                let plan = StepPlan::build(&cfg, ranks, split_head, &onboarded)?;
                let mut flow = Dataflow {
                    cfg: &cfg,
                    planes: Default::default(),
                    recv: Default::default(),
                    wave: None,
                    logits: None,
                };
                for r in 0..ranks {
                    flow.set(r, "residual", 1);
                }
                for chunk in &plan.chunks {
                    match chunk {
                        StepChunk::Section(sec) => sec.ops.iter().for_each(|&op| flow.local(sec.rank, op)),
                        StepChunk::Join(join) => flow.join(*join),
                    }
                }
                assert!(flow.wave.is_none());
                assert_eq!(flow.logits, Some(reference_logits(&cfg, ranks, &onboarded)));
            }
        }
        Ok(())
    }

    #[test]
    fn prefill_dispatch_matches_decode_for_both_dsa_owners_and_gdp() -> Result<()> {
        let mut covered = [false; 3];
        for (cfg, ranks, onboard) in plan_cases() {
            let onboarded = onboarded_first(&cfg, onboard);
            let plan = StepPlan::build(&cfg, ranks, ranks == 2, &onboarded)?;
            for (b, block) in cfg.blocks.iter().enumerate() {
                let spark = matches!(block.ffn, BlockFfn::Moe { sublayer } if !onboarded(sublayer));
                let first = plan.chunks.iter().find_map(|chunk| match chunk {
                    StepChunk::Join(JoinOp::SparkDispatch { block, .. }) if *block == b => Some(true),
                    StepChunk::Section(s) if s.ops.iter().any(|op| matches!(
                        op, LocalOp::GdpBody { block, .. } | LocalOp::DsaBody { block, .. } if *block == b
                    )) => Some(false),
                    _ => None,
                }).context("block without mixer or send")?;
                match prefill_start(&cfg, b, ranks, spark) {
                    PrefillStart::Mixer => assert!(!first),
                    PrefillStart::Spark { signal } => {
                        assert!(first);
                        let owner = cache::dsa_owner(&cfg, b, ranks);
                        assert_eq!(signal, ranks == 2 && owner == Some(1));
                        if ranks == 2 {
                            covered[owner.unwrap_or(2)] = true;
                        }
                    }
                }
            }
        }
        assert_eq!(covered, [true; 3]);
        Ok(())
    }

    /// The send runs between two sections, so its copies are ordered on the stream after the graph
    /// that routes and before the graph that rewrites the stage, in capture, replay and eager runs.
    #[test]
    fn spark_layers_send_before_the_mixer_and_outside_graph_sections() -> Result<()> {
        for (cfg, ranks, onboard) in plan_cases() {
            let onboarded = onboarded_first(&cfg, onboard);
            let plan = StepPlan::build(&cfg, ranks, ranks == 2, &onboarded)?;
            let at = |rank: usize, want: &dyn Fn(LocalOp) -> bool| {
                plan.chunks.iter().position(|c| match c {
                    StepChunk::Section(s) => s.rank == rank && s.ops.iter().any(|&op| want(op)),
                    StepChunk::Join(_) => false,
                })
            };
            for (b, block) in cfg.blocks.iter().enumerate() {
                let BlockFfn::Moe { sublayer } = block.ffn else { continue };
                let send = plan.chunks.iter().position(
                    |c| matches!(c, StepChunk::Join(JoinOp::SparkDispatch { block, .. }) if *block == b),
                );
                assert_eq!(send.is_none(), onboarded(sublayer));
                let Some(send) = send else { continue };
                let StepChunk::Section(routed) = &plan.chunks[send - 1] else {
                    panic!("block {b}: nothing routed right before the send")
                };
                assert!(routed.rank == 0
                    && matches!(routed.ops.last(), Some(LocalOp::MoeRouteAndDown { sublayer: s, .. }) if *s == sublayer));
                let mixer = (0..ranks)
                    .filter_map(|r| at(r, &|op| {
                        matches!(op, LocalOp::GdpBody { block, .. } | LocalOp::DsaBody { block, .. } if block == b)
                    }))
                    .min()
                    .context("block without a mixer")?;
                assert_eq!(send < mixer, cfg.moe.shortcut_moe_pos1, "block {b} on {ranks} RTX");
                assert!(at(0, &|op| matches!(op, LocalOp::MoeSharedBody { sublayer: s, .. } if s == sublayer)) > Some(send));
            }
        }
        Ok(())
    }

    #[test]
    fn tp2_partial_step_plans_are_capturable_protocol_safe_and_dataflow_exact() -> Result<()> {
        for base_cfg in [nano_config(), flash_config()] {
            let moe_subs: Vec<usize> = base_cfg
                .moe_blocks()
                .into_iter()
                .map(|b| base_cfg.blocks[b].mixer_sublayer)
                .collect();
            for shortcut in [true, false] {
                let mut cfg = base_cfg.clone();
                cfg.moe.shortcut_moe_pos1 = shortcut;
                for cfg_split in cache::dsa_splits(&cfg, true) {
                    for (onboard_count, partial_kind) in [
                        (0usize, "all"),
                        (4, "tail"),
                        (moe_subs.len() - 1, "last_only"),
                        (0, "alternating"),
                    ] {
                        let onboarded = |sub: usize| {
                            moe_subs
                                .iter()
                                .position(|&s| s == sub)
                                .is_some_and(|i| i < onboard_count)
                        };
                        let partial = |sub: usize| match partial_kind {
                            "all" | "tail" | "last_only" => !onboarded(sub),
                            "alternating" => moe_subs
                                .iter()
                                .position(|&s| s == sub)
                                .is_some_and(|i| i % 2 == 0),
                            _ => unreachable!(),
                        };
                        for split_head in [false, true] {
                            let plan = StepPlan::build_with_partial(
                                &cfg_split, 2, split_head, onboarded, partial,
                            )?;

                            // 1. Zero 2-node sections, isolated DSA, fused capturable head.
                            let mut head_sections = 0usize;
                            for sec in plan.sections() {
                                let min_nodes: usize = sec
                                    .ops
                                    .iter()
                                    .map(|op| op.min_nodes(cfg_split.moe.expert_latent_rms_norm))
                                    .sum();
                                if !sec.capturable {
                                    assert!(
                                        min_nodes == 1
                                            && sec.ops.len() == 1
                                            && matches!(sec.ops[0], LocalOp::WideReadMixer { .. }),
                                        "unexpected uncapturable TP2 partial section ({partial_kind}, shortcut={shortcut}): {:?}",
                                        sec.ops
                                    );
                                } else {
                                    assert!(min_nodes >= 3);
                                }
                                if sec.has_dsa {
                                    assert!(!sec.has_gdp, "DSA section mixed with GDP");
                                }
                                if sec.has_head {
                                    head_sections += 1;
                                    assert!(sec.capturable);
                                }
                            }
                            assert_eq!(head_sections, 1);

                            // 2. Every partial layer emits both `PartialTp2Dispatch` and `SparkLand(partial_tp2: true)`.
                            let partial_dispatches = plan
                                .chunks
                                .iter()
                                .filter(|c| matches!(c, StepChunk::Join(JoinOp::PartialTp2Dispatch { .. })))
                                .count();
                            let partial_lands = plan
                                .chunks
                                .iter()
                                .filter(|c| matches!(c, StepChunk::Join(JoinOp::SparkLand { partial_tp2: true, .. })))
                                .count();
                            let expected_partials =
                                moe_subs.iter().copied().filter(|&s| partial(s)).count();
                            assert_eq!(partial_dispatches, expected_partials);
                            assert_eq!(partial_lands, expected_partials);

                            // 3. Vector-clock TP2 protocol simulator proves deadlock + slot-reuse safety
                            //    across 3 consecutive steps + MTP host/device embeds + split head.
                            let mut sim = Tp2ProtocolSim::new(0);
                            for _ in 0..3 {
                                emit_entry(&mut sim);
                                emit_step_plan(&mut sim, &plan);
                                if split_head {
                                    emit_split_head(&mut sim);
                                }
                                emit_mtp_host_embed(&mut sim);
                                if split_head {
                                    emit_split_head(&mut sim);
                                }
                                emit_mtp_device_embed(&mut sim);
                                if split_head {
                                    emit_split_head(&mut sim);
                                }
                            }
                            sim.verify();

                            // 4. Symbolic stage dataflow proves rank 0 & rank 1 preserve every
                            //    stage/shortcut/partial plane without clobbering across mixers.
                            let mut flow = Dataflow {
                                cfg: &cfg_split,
                                planes: Default::default(),
                                recv: Default::default(),
                                wave: None,
                                logits: None,
                            };
                            for r in 0..2 {
                                flow.set(r, "residual", 1);
                            }
                            for chunk in &plan.chunks {
                                match chunk {
                                    StepChunk::Section(sec) => {
                                        sec.ops.iter().for_each(|&op| flow.local(sec.rank, op))
                                    }
                                    StepChunk::Join(join) => flow.join(*join),
                                }
                            }
                            assert!(flow.wave.is_none());
                            assert_eq!(
                                flow.logits,
                                Some(reference_logits_with_partial(
                                    &cfg_split, 2, onboarded, partial
                                ))
                            );

                            // 5. Every `SparkLand(partial_tp2: true)` sits on rank 1's exact
                            //    post-work / pre-Spark-wait boundary: rank 1's immediately
                            //    preceding op is `PeerPush(1, Attn, Tp2RoutedLatent)` and rank 1's
                            //    immediately following op is `PeerWait(1, Attn)` so card 1's
                            //    `Waves::card_done(&ticket, 1, r1_stream)` measures card 1's full
                            //    local layer work without waiting for Sparks (#1657 / #1667).
                            let touches_rank1 = |chunk: &StepChunk| match chunk {
                                StepChunk::Section(sec) => sec.rank == 1,
                                StepChunk::Join(
                                    JoinOp::PeerPush { from: 1, .. }
                                    | JoinOp::PeerSignal { from: 1, .. }
                                    | JoinOp::PeerWait { at: 1, .. }
                                    | JoinOp::PartialTp2Dispatch { .. },
                                ) => true,
                                _ => false,
                            };
                            for (idx, chunk) in plan.chunks.iter().enumerate() {
                                if matches!(
                                    chunk,
                                    StepChunk::Join(JoinOp::SparkLand { partial_tp2: true, .. })
                                ) {
                                    let prev_r1 = plan.chunks[..idx]
                                        .iter()
                                        .rev()
                                        .find(|c| touches_rank1(c))
                                        .expect("rank 1 op before partial_tp2 SparkLand");
                                    assert_eq!(
                                        *prev_r1,
                                        StepChunk::Join(JoinOp::PeerPush {
                                            from: 1,
                                            slot: PeerSlot::Attn,
                                            payload: PeerPayload::Tp2RoutedLatent,
                                        }),
                                        "rank 1 must finish pushing its TP2 hot partial right before partial_tp2 SparkLand"
                                    );
                                    let next_r1 = plan.chunks[idx + 1..]
                                        .iter()
                                        .find(|c| touches_rank1(c))
                                        .expect("rank 1 op after partial_tp2 SparkLand");
                                    assert_eq!(
                                        *next_r1,
                                        StepChunk::Join(JoinOp::PeerWait {
                                            at: 1,
                                            slot: PeerSlot::Attn,
                                        }),
                                        "rank 1's next op after partial_tp2 SparkLand must be PeerWait(1, Attn) for Sparks"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
