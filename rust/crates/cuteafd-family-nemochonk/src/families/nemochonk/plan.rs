//! Static decode/verify step plan for NemoChonk (`1×RTX` and balanced `2×RTX` TP2).
//!
//! Splits a full trunk decode/verify step into maximal rank-local compute sections
//! ([`StepChunk::Section`]) separated by host/transport joins ([`StepChunk::Join`]:
//! `PeerExchange` push/signal/wait and Spark RDMA dispatch/land) and DSA boundaries
//! (so non-DSA GDP/FFN sections never duplicate across DSA page-table strides).
//!
//! Final `readout_final + lm_head` is fused directly into the final block's epilogue
//! on `head_rank` so it always satisfies CUDA's `>= 3` node capture threshold.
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
    SparkLand {
        block: usize,
        sublayer: usize,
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
    ReduceAttnToDelta,
    WideWriteMixer {
        block: usize,
        from_peer: bool,
    },
    DenseBody {
        block: usize,
        f32_out: bool,
    },
    ReduceFfnToDelta,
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
    ReduceSharedFfn,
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
}

impl LocalOp {
    /// Conservative lower bound on native CUDA kernel nodes launched by this op.
    pub fn min_nodes(self, latent_rms_norm: bool) -> usize {
        match self {
            Self::WideReadMixer { .. }
            | Self::WideWriteMixer { .. }
            | Self::WideWriteDense { .. }
            | Self::MoeWideRead { .. } => 1,
            Self::ReduceAttnToDelta
            | Self::ReduceFfnToDelta
            | Self::ReduceSharedFfn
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
            Self::ReduceAttnToDelta
            | Self::WideWriteMixer { from_peer: true, .. }
            | Self::ReduceLatentAttn
            | Self::MoePostLatent { from_peer_attn: true, .. } => Some(PeerSlot::Attn),
            Self::ReduceFfnToDelta | Self::ReduceSharedFfn => Some(PeerSlot::Ffn),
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

impl StepPlan {
    pub fn build(
        cfg: &NemoChonkConfig,
        ranks: usize,
        is_onboarded: impl Fn(usize) -> bool,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2),
            "NemoChonk step plan supports 1 or 2 ranks, got {ranks}"
        );
        ensure!(!cfg.blocks.is_empty(), "NemoChonk config has zero blocks");
        let mut raw = Vec::with_capacity(cfg.blocks.len() * 12);
        let last_block = cfg.blocks.len() - 1;
        let shortcut = cfg.moe.shortcut_moe_pos1;

        if ranks == 1 {
            for (block_idx, block) in cfg.blocks.iter().enumerate() {
                match block.mixer {
                    BlockMixer::Gdp => {
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::WideReadMixer { block: block_idx },
                        });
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
                        if !shortcut {
                            raw.push(RawItem::Local {
                                rank: 0,
                                op: LocalOp::MoeWideRead { sublayer },
                            });
                        }
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeRouteAndDown {
                                sublayer,
                                from_shortcut: shortcut,
                            },
                        });
                        raw.push(RawItem::Join(JoinOp::SparkDispatch {
                            block: block_idx,
                            sublayer,
                        }));
                        if shortcut {
                            raw.push(RawItem::Local {
                                rank: 0,
                                op: LocalOp::MoeWideRead { sublayer },
                            });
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
                                op: LocalOp::ReduceAttnToDelta,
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
                    BlockFfn::Dense { .. } => {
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
                                op: LocalOp::ReduceFfnToDelta,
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
                                op: LocalOp::ReduceSharedFfn,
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
                        // Spark-hosted TP2 MoE: R0 launches Spark RDMA immediately; both ranks
                        // overlap split shared experts; R0 lands Spark & pushes latent sum to R1;
                        // both ranks fold shared F32 reduce into their post-latent epilogue fused
                        // into the next block's GDP mixer prologue.
                        raw.extend(post_mixer[0].drain(..));
                        if !shortcut {
                            raw.push(RawItem::Local {
                                rank: 0,
                                op: LocalOp::MoeWideRead { sublayer },
                            });
                        }
                        raw.push(RawItem::Local {
                            rank: 0,
                            op: LocalOp::MoeRouteAndDown {
                                sublayer,
                                from_shortcut: shortcut,
                            },
                        });
                        raw.push(RawItem::Join(JoinOp::SparkDispatch {
                            block: block_idx,
                            sublayer,
                        }));
                        if shortcut {
                            raw.push(RawItem::Local {
                                rank: 0,
                                op: LocalOp::MoeWideRead { sublayer },
                            });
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

                        raw.extend(post_mixer[1].drain(..));
                        raw.push(RawItem::Local {
                            rank: 1,
                            op: LocalOp::MoeWideRead { sublayer },
                        });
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
                        raw.push(RawItem::Join(JoinOp::SparkLand {
                            block: block_idx,
                            sublayer,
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
                            op: LocalOp::ReduceSharedFfn,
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
                            op: LocalOp::ReduceSharedFfn,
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
                    // Drain final block epilogues and fuse `ReadoutAndHead` onto rank 1.
                    raw.extend(post_ffn[0].drain(..));
                    raw.extend(post_ffn[1].drain(..));
                    raw.push(RawItem::Local {
                        rank: 1,
                        op: LocalOp::ReadoutAndHead,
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
            // rank 0 reuses `ffn` in the next step's `embed_wide` or MTP step 0.
            raw.push(RawItem::Join(JoinOp::PeerSignal {
                from: 1,
                slot: PeerSlot::Attn,
            }));
            raw.push(RawItem::Join(JoinOp::PeerWait {
                at: 0,
                slot: PeerSlot::Attn,
            }));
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
            let has_head = ops.iter().any(|op| matches!(op, LocalOp::ReadoutAndHead));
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
    use crate::families::nemochonk::options::tests::{flash_config, nano_config};
    use std::collections::VecDeque;

    #[test]
    fn nano_1x_plan_fuses_into_compact_capturable_sections_with_isolated_dsa() -> Result<()> {
        let cfg = nano_config();
        let plan = StepPlan::build(&cfg, 1, |_| true)?;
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
        for (name, cfg, ranks, onboard_count) in [
            ("nano-1x", nano_config(), 1, 28usize),
            ("nano-2x", nano_config(), 2, 28),
            ("flash-1x-spark", flash_config(), 1, 4),
            ("flash-2x-spark", flash_config(), 2, 22),
            ("flash-2x-all-spark", flash_config(), 2, 0),
        ] {
            let moe_subs: Vec<usize> = cfg
                .moe_blocks()
                .into_iter()
                .map(|b| cfg.blocks[b].mixer_sublayer)
                .collect();
            let plan = StepPlan::build(&cfg, ranks, |sub| {
                moe_subs.iter().position(|&s| s == sub).is_some_and(|i| i < onboard_count)
            })?;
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
                    assert!(sec.capturable, "{name}: ReadoutAndHead must be fused into a capturable section");
                }
            }
            assert_eq!(head_sections, 1, "{name}: expected exactly one ReadoutAndHead section");
        }
        Ok(())
    }

    #[derive(Debug, Clone, Copy)]
    enum SimOp {
        Push { slot: usize, payload: bool },
        Wait { slot: usize },
        Read { slot: usize },
    }

    /// Formal FIFO dual-stream vector-clock verifier running directly over generated `StepPlan`
    /// chunks AND device-side MTP embedding exchanges.
    struct PlanProtocolSim {
        streams: [Vec<SimOp>; 2],
    }

    impl PlanProtocolSim {
        fn new() -> Self {
            Self {
                streams: [Vec::new(), Vec::new()],
            }
        }

        fn slot_idx(slot: PeerSlot) -> usize {
            match slot {
                PeerSlot::Attn => 0,
                PeerSlot::Ffn => 1,
            }
        }

        fn emit_entry(&mut self) {
            self.streams[0].push(SimOp::Push { slot: 1, payload: true });
            self.streams[1].push(SimOp::Wait { slot: 1 });
            self.streams[1].push(SimOp::Read { slot: 1 });
            self.streams[1].push(SimOp::Push { slot: 1, payload: false });
            self.streams[0].push(SimOp::Wait { slot: 1 });
        }

        fn emit_step_plan(&mut self, plan: &StepPlan) {
            for chunk in &plan.chunks {
                match chunk {
                    StepChunk::Section(sec) => {
                        for op in &sec.ops {
                            if let Some(slot) = op.reads_peer_slot() {
                                self.streams[sec.rank].push(SimOp::Read {
                                    slot: Self::slot_idx(slot),
                                });
                            }
                        }
                    }
                    StepChunk::Join(join) => match *join {
                        JoinOp::PeerPush { from, slot, .. } => {
                            self.streams[from].push(SimOp::Push {
                                slot: Self::slot_idx(slot),
                                payload: true,
                            });
                        }
                        JoinOp::PeerSignal { from, slot } => {
                            self.streams[from].push(SimOp::Push {
                                slot: Self::slot_idx(slot),
                                payload: false,
                            });
                        }
                        JoinOp::PeerWait { at, slot } => {
                            self.streams[at].push(SimOp::Wait {
                                slot: Self::slot_idx(slot),
                            });
                        }
                        JoinOp::SparkDispatch { .. } | JoinOp::SparkLand { .. } => {}
                    },
                }
            }
        }

        /// MTP step 0: host tokens embedded on rank 0 -> pushed to rank 1 on `ffn`.
        fn emit_mtp_host_embed(&mut self) {
            self.emit_entry();
        }

        /// MTP step `s > 0`: device `draft.argmax` on rank 1 -> pushed to rank 0 on `attn` ->
        /// rank 0 embeds via `embed_device_ids` -> pushed back to rank 1 on `ffn` -> ack `ffn`.
        fn emit_mtp_device_embed(&mut self) {
            self.streams[1].push(SimOp::Push { slot: 0, payload: true });
            self.streams[0].push(SimOp::Wait { slot: 0 });
            self.streams[0].push(SimOp::Read { slot: 0 });
            self.streams[0].push(SimOp::Push { slot: 1, payload: true });
            self.streams[1].push(SimOp::Wait { slot: 1 });
            self.streams[1].push(SimOp::Read { slot: 1 });
            self.streams[1].push(SimOp::Push { slot: 1, payload: false });
            self.streams[0].push(SimOp::Wait { slot: 1 });
        }

        fn verify(self) {
            let mut pc = [0usize; 2];
            let mut clk = [[0u64; 2]; 2];
            let mut published: [[VecDeque<[u64; 2]>; 2]; 2] = Default::default();
            let mut last_read: [[Option<[u64; 2]>; 2]; 2] = [[None; 2]; 2];
            let mut ready_to_read: [[bool; 2]; 2] = [[false; 2]; 2];
            let happens_before = |a: [u64; 2], b: [u64; 2]| a[0] <= b[0] && a[1] <= b[1];

            while pc[0] < self.streams[0].len() || pc[1] < self.streams[1].len() {
                let mut progressed = false;
                for r in 0..2 {
                    if pc[r] >= self.streams[r].len() {
                        continue;
                    }
                    match self.streams[r][pc[r]] {
                        SimOp::Push { slot, payload } => {
                            let dst = 1 - r;
                            clk[r][r] += 1;
                            if payload {
                                if let Some(reader_clk) = last_read[dst][slot] {
                                    assert!(
                                        happens_before(reader_clk, clk[r]),
                                        "SLOT REUSE HAZARD: rank {r} overwrote recv[{dst}][{slot}] at clk={:?} \
                                         without causal ordering after prior read at {:?}",
                                        clk[r],
                                        reader_clk
                                    );
                                }
                            }
                            published[dst][slot].push_back(clk[r]);
                            pc[r] += 1;
                            progressed = true;
                        }
                        SimOp::Wait { slot } => {
                            if let Some(sender_clk) = published[r][slot].pop_front() {
                                clk[r][r] += 1;
                                clk[r][0] = clk[r][0].max(sender_clk[0]);
                                clk[r][1] = clk[r][1].max(sender_clk[1]);
                                ready_to_read[r][slot] = true;
                                pc[r] += 1;
                                progressed = true;
                            }
                        }
                        SimOp::Read { slot } => {
                            assert!(
                                ready_to_read[r][slot],
                                "READ WITHOUT WAIT: rank {r} read recv[{r}][{slot}] before waiting"
                            );
                            clk[r][r] += 1;
                            last_read[r][slot] = Some(clk[r]);
                            pc[r] += 1;
                            progressed = true;
                        }
                    }
                }
                assert!(
                    progressed,
                    "DEADLOCK in StepPlan TP2 protocol at pc={pc:?} (r0={:?}, r1={:?})",
                    self.streams[0].get(pc[0]),
                    self.streams[1].get(pc[1])
                );
            }
            for dst in 0..2 {
                for slot in 0..2 {
                    assert!(
                        published[dst][slot].is_empty(),
                        "UNCONSUMED peer publication on dst={dst} slot={slot}"
                    );
                }
            }
        }
    }

    #[test]
    fn generated_tp2_step_plan_and_device_mtp_are_deadlock_and_reuse_race_free() -> Result<()> {
        for (cfg, onboard_count) in [
            (nano_config(), 28usize),
            (flash_config(), 22usize),
            (flash_config(), 0usize),
        ] {
            let moe_subs: Vec<usize> = cfg
                .moe_blocks()
                .into_iter()
                .map(|b| cfg.blocks[b].mixer_sublayer)
                .collect();
            let plan = StepPlan::build(&cfg, 2, |sub| {
                moe_subs.iter().position(|&s| s == sub).is_some_and(|i| i < onboard_count)
            })?;
            let mut sim = PlanProtocolSim::new();
            for _ in 0..3 {
                sim.emit_entry();
                sim.emit_step_plan(&plan);
                // MTP catch-up records (host tokens) + 3-step device-side MTP chain (1 host + 2 device embeds)
                sim.emit_mtp_host_embed();
                sim.emit_mtp_host_embed();
                sim.emit_mtp_device_embed();
                sim.emit_mtp_device_embed();
            }
            sim.verify();
        }
        Ok(())
    }
}
