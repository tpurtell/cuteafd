//! FITQ capped residency seal. Construction and independent verification do
//! not authorize a load. WorkerSelection::validate_handshake gates both ends.
use super::{push, AdmissionCancel, PendingModelAdmission, WorkerSelection, CONTROL_LIMIT};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, SparkPoolLayout},
    placement::expert_cache::Writeback,
    serving_capacity::WeightArenaLayout,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, net::TcpStream};

type Membership = BTreeSet<(usize, usize)>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitqPool {
    version: u32,
    pinned_layers: u32,
    tile_order: ExpertTileOrder,
    stride: u64,
    card_only: String,
    layout_digests: Vec<String>,
}

pub(super) fn deserialize_present<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<FitqPool>, D::Error> {
    FitqPool::deserialize(d).map(Some)
}

/// The coordinator supplies physical layouts in rank order. The worker
/// independently reconstructs its own entry from checkpoint headers.
#[derive(Clone, Copy)]
pub struct RankLayout<'a> {
    pub resident: &'a SparkPoolLayout,
    pub repack: &'a WeightArenaLayout,
    pub writeback: &'a Writeback,
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"0123456789abcdef";
    let mut text = String::with_capacity(2 * bytes.len());
    for &byte in bytes {
        text.push(DIGITS[(byte >> 4) as usize] as char);
        text.push(DIGITS[(byte & 15) as usize] as char);
    }
    text
}

fn lower_hex(text: &str) -> bool {
    text.bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

// Bound the expansion before collecting absolute layer IDs, even on a
// malformed range spanning the entire u32 domain.
fn shape(selection: &WorkerSelection) -> Result<(Vec<usize>, usize)> {
    let g = selection.geometry();
    let world = selection.identity.world as usize;
    let split = cuteafd_core::tp_units::fitq_spark_split(world, g.intermediate as usize)?;
    ensure!(
        split.ep == 1 && (1..=1024).contains(&g.experts) && g.topk <= g.experts,
        "invalid EP1 Spark pool geometry"
    );
    let width = (g.experts as usize).div_ceil(8);
    let count = selection
        .ranges
        .iter()
        .try_fold(0usize, |n, r| {
            n.checked_add(r.end.checked_sub(r.first)? as usize)
        })
        .context("Spark pool layer count overflow")?;
    ensure!(
        count > 0 && count <= CONTROL_LIMIT / (2 * width),
        "invalid Spark pool membership size"
    );
    Ok((selection.layers(), width))
}

fn encode(selection: &WorkerSelection, members: &Membership) -> Result<String> {
    let (layers, width) = shape(selection)?;
    let mut bytes = vec![0u8; layers.len() * width];
    for &(id, e) in members {
        let row = layers
            .binary_search(&id)
            .map_err(|_| anyhow::anyhow!("unselected Spark pool layer {id}"))?;
        ensure!(
            e < selection.geometry().experts as usize,
            "Spark pool expert outside geometry"
        );
        bytes[row * width + e / 8] |= 1 << (e % 8);
    }
    Ok(hex(&bytes))
}

impl FitqPool {
    pub fn pinned_layers(&self) -> usize {
        self.pinned_layers as usize
    }
    pub fn tile_order(&self) -> ExpertTileOrder {
        self.tile_order
    }
    pub fn stride(&self) -> u64 {
        self.stride
    }

    fn bytes(&self, selection: &WorkerSelection) -> Result<(Vec<usize>, Vec<u8>)> {
        let (layers, width) = shape(selection)?;
        ensure!(
            self.pinned_layers() <= layers[0],
            "invalid pinned Spark pool prefix"
        );
        ensure!(
            self.card_only.len() == layers.len() * width * 2 && lower_hex(&self.card_only),
            "noncanonical Spark pool membership"
        );
        let bytes = (0..self.card_only.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&self.card_only[i..i + 2], 16))
            .collect::<Result<Vec<_>, _>>()?;
        let tail = selection.geometry().experts % 8;
        ensure!(
            bytes.iter().any(|&b| b != 0)
                && (tail == 0
                    || bytes
                        .chunks_exact(width)
                        .all(|row| row[width - 1] >> tail == 0)),
            "empty or padded Spark pool membership"
        );
        Ok((layers, bytes))
    }

    pub(super) fn validate(&self, selection: &WorkerSelection) -> Result<()> {
        ensure!(
            self.version == 1 && self.tile_order == ExpertTileOrder::InputMajor,
            "unsupported Spark pool version or tile order"
        );
        ensure!(
            selection.model.is_some()
                && selection.fitq_programs().is_some()
                && selection.expected_worker_sessions.is_some()
                && selection.remote_engram.is_none(),
            "Spark pool requires FITQ model admission and worker sessions"
        );
        ensure!(
            Writeback::price(self.stride, 1)?.stride == self.stride,
            "invalid Spark pool stride"
        );
        ensure!(
            self.layout_digests.len() == selection.identity.world as usize
                && self
                    .layout_digests
                    .iter()
                    .all(|d| d.len() == 64 && lower_hex(d)),
            "invalid Spark pool layout digests"
        );
        self.bytes(selection)?;
        Ok(())
    }

    fn rank_digest(
        &self,
        selection: &WorkerSelection,
        rank: usize,
        physical: RankLayout<'_>,
        members: &Membership,
    ) -> Result<String> {
        let world = selection.identity.world as usize;
        let g = selection.geometry();
        ensure!(
            rank < world && *physical.writeback == Writeback::price(self.stride, 1)?,
            "Spark pool requires one uniform writeback image per rank"
        );
        let image = physical
            .repack
            .view("image.0")
            .context("missing Spark repack image")?;
        ensure!(
            physical.repack.views().len() == 1
                && image.offset() == 0
                && image.bytes() == physical.repack.bytes()
                && image.bytes() as u64 == self.stride,
            "Spark pool repack layout mismatch"
        );
        let layers = physical.resident.layers();
        ensure!(
            layers.keys().copied().eq(selection.layers()),
            "Spark pool layer mismatch"
        );
        let mut hash = Sha256::new();
        hash.update(b"fitq-spark-pool-v1\0");
        hash.update(serde_json::to_vec(&(world, rank, layers.len()))?);
        for (&id, layer) in layers {
            layer.validate_rank(g, world, rank, self.tile_order)?;
            let resident = layer.resident();
            for e in 0..g.experts as usize {
                let cold = members.contains(&(id, e));
                ensure!(
                    (resident[e / 64] & (1 << (e % 64)) == 0) == cold
                        && !(cold && layer.is_ragged()),
                    "Spark pool residency mismatch at layer {id} expert {e}"
                );
            }
            hash.update(serde_json::to_vec(&(
                id,
                layer.tiers(),
                layer.descriptor_map(),
                layer.ragged_map(),
                resident,
            ))?);
        }
        for arena in [physical.resident.arena(), physical.repack] {
            hash_arena(&mut hash, arena)?;
        }
        Ok(format!("{:x}", hash.finalize()))
    }
}

// JSON tuples delimit IDs unambiguously. Arena views are sorted by member
// ID, independent of insertion order or the host's snapshot mount path.
fn hash_arena(hash: &mut Sha256, arena: &WeightArenaLayout) -> Result<()> {
    hash.update(serde_json::to_vec(&(
        arena.id(),
        arena.bytes(),
        arena.base_align(),
        arena.views().len(),
    ))?);
    for (id, view) in arena.views() {
        hash.update(serde_json::to_vec(&(id, view.offset(), view.bytes()))?);
    }
    Ok(())
}

impl WorkerSelection {
    pub fn with_fitq_pool(
        mut self,
        pinned_layers: usize,
        tile_order: ExpertTileOrder,
        card_only: &Membership,
        ranks: &[RankLayout<'_>],
    ) -> Result<Self> {
        self.validate()?;
        ensure!(
            self.fitq_pool.is_none() && ranks.len() == self.identity.world as usize,
            "Spark pool already sealed or missing ranks"
        );
        let mut pool = FitqPool {
            version: 1,
            pinned_layers: pinned_layers.try_into()?,
            tile_order,
            stride: ranks[0].writeback.stride,
            card_only: encode(&self, card_only)?,
            layout_digests: Vec::with_capacity(ranks.len()),
        };
        for (rank, &layout) in ranks.iter().enumerate() {
            let digest = pool.rank_digest(&self, rank, layout, card_only)?;
            pool.layout_digests.push(digest);
        }
        self.fitq_pool = Some(pool);
        self.validate()?;
        Ok(self)
    }

    pub fn fitq_pool(&self) -> Option<&FitqPool> {
        self.fitq_pool.as_ref()
    }

    pub fn pool_card_only(&self) -> Result<Membership> {
        self.validate()?;
        let (layers, bytes) = self
            .fitq_pool()
            .context("missing Spark pool")?
            .bytes(self)?;
        let width = bytes.len() / layers.len();
        let mut members = Membership::new();
        for (id, row) in layers.into_iter().zip(bytes.chunks_exact(width)) {
            for e in 0..self.geometry().experts as usize {
                if row[e / 8] & (1 << (e % 8)) != 0 {
                    members.insert((id, e));
                }
            }
        }
        Ok(members)
    }

    pub fn verify_pool_rank(
        &self,
        rank: usize,
        live_session: u64,
        layout: RankLayout<'_>,
    ) -> Result<()> {
        self.validate_session(rank, Some(live_session))?;
        let members = self.pool_card_only()?;
        let pool = self.fitq_pool().context("missing Spark pool")?;
        let actual = pool.rank_digest(self, rank, layout, &members)?;
        ensure!(
            actual == pool.layout_digests[rank],
            "Spark pool rank {rank} layout digest mismatch"
        );
        Ok(())
    }
}

/// Borrow precisely the selection and rank streams that went through Start.
/// A pool group never includes coordinator loopback ranks. It cannot publish
/// a Ready seal or grant the caller access to the underlying streams.
pub struct PoolPush<'a> {
    selection: &'a WorkerSelection,
    streams: &'a mut [TcpStream],
    cancel: AdmissionCancel,
}

impl PendingModelAdmission {
    pub fn pool_push(&mut self) -> PoolPush<'_> {
        PoolPush {
            selection: &self.selection,
            streams: &mut self.streams,
            cancel: self.cancel.clone(),
        }
    }
}

impl<'a> PoolPush<'a> {
    /// Only the weight phase can be exercised without admitting capped Start.
    #[cfg(feature = "test-support")]
    pub fn for_test(
        selection: &'a WorkerSelection,
        streams: &'a mut [TcpStream],
    ) -> Result<(Self, impl Fn() -> bool)> {
        let cancel = AdmissionCancel::default();
        for stream in streams.iter() {
            cancel.register(stream)?;
        }
        let parent = cancel.clone();
        Ok((
            Self {
                selection,
                streams,
                cancel,
            },
            move || parent.check().is_err(),
        ))
    }

    /// Abort the parent admission on every unsuccessful transaction, including
    /// a clean drain. The ordinary optional push may instead permit mount.
    pub fn coordinate(
        self,
        prepare: impl FnOnce(
            &WorkerSelection,
            &[push::Offer],
        ) -> Result<cuteafd_loader_placement::push_load::PushGroup>,
    ) -> Result<cuteafd_core::push_outcome::Outcome> {
        use cuteafd_core::push_outcome::Outcome;
        let Self {
            selection,
            streams,
            cancel,
        } = self;
        cancel
            .run(|| {
                cancel.check()?;
                ensure!(
                    selection.fitq_pool().is_some()
                        && selection.push_weights()
                        && (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&streams.len())
                        && streams.len() == selection.identity.world as usize,
                    "expected one control stream per capped Spark push rank"
                );
                let outcome = push::coordinate_outcome(streams, |offers| {
                    cancel.check()?;
                    prepare(selection, offers)
                })?;
                if matches!(outcome, Outcome::Fallback { .. }) {
                    cancel.cancel();
                } else {
                    cancel.check()?;
                }
                Ok(outcome)
            })
            .0
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        control_frame, tests::admission_selection, InstalledModelAdmission, LayerRange, Policy,
        Start,
    };
    use super::*;
    use serde_json::json;

    fn selection() -> Result<WorkerSelection> {
        let mut s = admission_selection();
        s.identity.geometry = [256, 10, 2, 256, 6];
        s.ranges = vec![LayerRange { first: 3, end: 4 }];
        s.with_fitq_prefill(Policy::Exact)
            .with_expected_worker_sessions(vec![7])
    }

    #[test]
    fn exact_membership_and_strict_wire() -> Result<()> {
        let mut s = selection()?;
        s.ranges.push(LayerRange { first: 5, end: 6 });
        let complete = serde_json::to_value(&s)?;
        assert!(complete.get("fitq_pool").is_none());
        let members = Membership::from([(3, 0), (3, 7), (3, 9), (5, 8)]);
        assert_eq!(encode(&s, &members)?, "81020001");
        for member in [(4, 2), (5, 10)] {
            assert!(encode(&s, &Membership::from([member])).is_err());
        }
        let mut wire = complete;
        wire["fitq_pool"] = json!({"version":1, "pinned_layers":1, "tile_order":"input_major",
            "stride":4096,"card_only":"81020001","layout_digests":["f".repeat(64)]});
        let parsed: WorkerSelection = serde_json::from_value(wire.clone())?;
        assert_eq!(parsed.pool_card_only()?, members);
        assert_ne!(parsed.digest()?, s.digest()?);
        assert!(parsed.validate_for(s.identity()).is_err());
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let start = super::super::start_model_admission(
            &[listener.local_addr()?],
            &parsed.clone().with_push_weights(),
            std::time::Duration::from_secs(3),
        );
        let error = start.err().context("admitted capped push")?;
        assert!(
            error
                .to_string()
                .contains("capped Spark pool admission is disabled"),
            "{error:#}"
        );
        let mut client = std::net::TcpStream::connect(listener.local_addr()?)?;
        let (worker, _) = listener.accept()?;
        super::super::write(
            &mut client,
            &Start {
                message: "worker_selection_start".into(),
                rank: 0,
                selection: parsed.clone(),
                digest: parsed.digest()?,
                admission_timeout_ms: 1000,
            },
        )?;
        let rejection = super::super::receive_worker_selection_with_preweight(
            &worker,
            0,
            1,
            Some(7),
            std::time::Duration::from_secs(3),
            None::<fn() -> Result<super::super::PreweightMemorySample>>,
        )
        .unwrap_err();
        assert!(
            rejection
                .to_string()
                .contains("capped Spark pool admission is disabled"),
            "{rejection}"
        );
        assert!(InstalledModelAdmission::new(0, parsed, None).is_err());
        for (field, value) in [
            ("version", json!(2)),
            ("tile_order", json!("n64_major")),
            ("pinned_layers", json!(4)),
            ("stride", json!(4095)),
            ("unexpected", json!(true)),
            ("layout_digests", json!([])),
            ("layout_digests", json!(["A".repeat(64)])),
            ("card_only", json!("8102000100")),
            ("card_only", json!("810200")),
            ("card_only", json!("81040001")),
            ("card_only", json!("FF020001")),
            ("card_only", json!("00000000")),
            ("card_only", json!("zz020001")),
        ] {
            let mut bad = wire.clone();
            bad["fitq_pool"][field] = value;
            assert!(
                serde_json::from_value::<WorkerSelection>(bad)
                    .map_or(true, |v| v.validate().is_err()),
                "{field}"
            );
        }
        for sessions in [json!(null), json!([]), json!([0]), json!([1, 2])] {
            let mut bad = wire.clone();
            bad["expected_worker_sessions"] = sessions;
            assert!(serde_json::from_value::<WorkerSelection>(bad)?
                .validate()
                .is_err());
        }
        wire["fitq_pool"] = json!(null);
        assert!(serde_json::from_value::<WorkerSelection>(wire).is_err());
        Ok(())
    }

    #[test]
    fn start_limit_includes_envelope_and_newline() -> Result<()> {
        let mut s = selection()?;
        let make = |s: &WorkerSelection| -> Result<Start> {
            Ok(Start {
                message: "worker_selection_start".into(),
                rank: 0,
                selection: s.clone(),
                digest: s.digest()?,
                admission_timeout_ms: 1000,
            })
        };
        let used = control_frame(&make(&s)?)?.len();
        s.identity
            .checkpoint
            .push_str(&"x".repeat(CONTROL_LIMIT - used));
        assert_eq!(control_frame(&make(&s)?)?.len(), CONTROL_LIMIT);
        s.identity.checkpoint.push('x');
        assert!(control_frame(&make(&s)?).is_err());
        Ok(())
    }

    #[test]
    fn independent_header_layout_matches_only_its_seal() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{
            linear_record, signs_record, write_package,
        };
        use cuteafd_loader_placement::{
            formats::fitq2::spark_pool_layout,
            plan::checkpoint::{CheckpointView, CoreView},
        };
        let dir = tempfile::tempdir()?;
        let mut records = vec![("L3.in".to_owned(), 3, signs_record(256, 128, 1))];
        for e in 0..10 {
            let down = format!("L3.e{e}.in");
            records.push((down.clone(), 3, signs_record(256, 128, 10 + e)));
            for (proj, sign) in [("gate_up", "L3.in"), ("down", down.as_str())] {
                records.push((
                    format!("layers.3.experts.{e}.{proj}"),
                    3,
                    linear_record("fq4", [256, 256], [128, 128], sign, 100 + e),
                ));
            }
        }
        write_package(
            dir.path(),
            json!({"dim":256,"n_layers":6,"hybrid_layer_pattern":"M-M*EM",
            "gdp":{},"residual":{"wide_residual":{}},"moe":{"expert_latent_dim":256,
            "expert_hidden_dim":256,"num_experts":10}}),
            records,
            |root| {
                root["meta"]["names"] = json!({"embedding":"tok_embeddings.weight","head":"output.weight",
                "layers":"layers.","experts":"experts"});
            },
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let order = ExpertTileOrder::InputMajor;
        let plan = |members: &Membership| spark_pool_layout(&view, 1, 0, order, 10, &[3], members);
        let members = Membership::from([(3, 1), (3, 9)]);
        let resident = plan(&members)?;
        let writeback = Writeback::price(1 << 18, 1)?;
        let (repack, _) = writeback.layout("nemochonk.spark0.experts.1.migration", 0)?;
        let rank = RankLayout {
            resident: &resident,
            repack: &repack,
            writeback: &writeback,
        };
        let sealed = selection()?.with_fitq_pool(1, order, &members, &[rank])?;
        let mut received: WorkerSelection = serde_json::from_slice(&serde_json::to_vec(&sealed)?)?;
        let rebuilt = plan(&received.pool_card_only()?)?;
        received.verify_pool_rank(
            0,
            7,
            RankLayout {
                resident: &rebuilt,
                ..rank
            },
        )?;
        let swapped = plan(&Membership::from([(3, 2), (3, 9)]))?;
        for (session, local, rejection) in [
            (7, &resident, None),
            (8, &resident, Some("session_id mismatch")),
            (7, &swapped, Some("Spark pool residency mismatch")),
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let mut client = std::net::TcpStream::connect(listener.local_addr()?)?;
            let (worker, _) = listener.accept()?;
            super::super::write(
                &mut client,
                &Start {
                    message: "worker_selection_start".into(),
                    rank: 0,
                    selection: sealed.clone(),
                    digest: sealed.digest()?,
                    admission_timeout_ms: 1000,
                },
            )?;
            let mut inspected = false;
            let result = super::super::receive_worker_start(
                &worker,
                0,
                1,
                Some(session),
                std::time::Duration::from_secs(3),
                None::<fn() -> Result<super::super::PreweightMemorySample>>,
                |selection| {
                    inspected = true;
                    selection.verify_pool_rank(
                        0,
                        session,
                        RankLayout {
                            resident: local,
                            ..rank
                        },
                    )?;
                    Ok(local)
                },
            );
            assert_eq!(inspected, session == 7);
            if let Some(reason) = rejection {
                let error = result.unwrap_err();
                assert!(error.to_string().contains(reason), "{error:#}");
                client.set_read_timeout(Some(std::time::Duration::from_secs(3)))?;
                let reply: serde_json::Value =
                    serde_json::from_slice(&super::super::read_control_line(&client, None)?)?;
                assert_eq!(reply["message"], "protocol_v2_bootstrap_error");
                assert_eq!(reply["error"], format!("{error:#}"));
            } else {
                let super::super::WorkerStart::Pool(layout) = result? else {
                    anyhow::bail!("capped Start reached the complete loader");
                };
                assert!(std::ptr::eq(layout, rank.resident));
            }
        }
        assert!(received.verify_pool_rank(1, 7, rank).is_err());
        assert!(received.verify_pool_rank(0, 8, rank).is_err());
        let mut wrong = received.clone();
        wrong.identity.geometry[3] = 512;
        assert!(wrong.verify_pool_rank(0, 7, rank).is_err());
        received.fitq_pool.as_mut().unwrap().layout_digests[0] = "0".repeat(64);
        assert!(received.verify_pool_rank(0, 7, rank).is_err());
        Ok(())
    }
}
