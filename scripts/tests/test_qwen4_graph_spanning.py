"""Qwen4 graph attachment and observation use the reviewed site classification."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "rust/crates/cuteafd-family-qwen4/src/families/qwen4"


def test_qwen4_site_flags_match_checked_in_classification():
    classification = (FAMILY / "graph_spanning.rs").read_text()
    classes = dict(re.findall(r'\("([^"]+)", Scope::(Local|Declared|Spanning),', classification))
    assert classes == {"qwen4.segment": "Local", "qwen4_moe.segment": "Local", "qwen4_moe.segment.live": "Local"}
    engine = (FAMILY / "engine.rs").read_text()
    configure = engine.split("pub fn configure_graph_cache(", 1)[1].split("fn visit_graphs(", 1)[0]
    observer = engine.split("fn visit_graphs(", 1)[1].split("fn graph_completed(", 1)[0]
    selector = classification.split("fn segment(", 1)[1].split("fn spans(", 1)[0]
    assert set(re.findall(r'Site \{ name: "([^"]+)"', selector)) == set(classes)
    assert '(Qwen4Architecture::Moe, true) => Site { name: "qwen4_moe.segment.live"' in selector
    assert "site.spans_devices = spans(site.name)" in selector
    selection = "super::graph_spanning::segment(self.cfg.architecture, self.bucketed)"
    assert f"let mut site = {selection}" in configure
    assert "resolved.bytes, site)?" in configure
    assert f"let site = {selection}" in observer
    assert "site.name, site.spans_devices, bank)?" in observer
    assert "self.gdn_banks.len() > 1" not in configure + observer
    assert 'assert!(super::spans("new-unreviewed-site"))' in classification


def test_qwen4_peer_operations_stay_outside_replay():
    engine = (FAMILY / "engine.rs").read_text()
    placed = engine.split("fn decode_placed(", 1)[1].split("fn mix_head(", 1)[0]
    attention = placed.split("self.replay_layer(w, layer_key, || {", 1)[1].split("})?;", 1)[0]
    assert not any(peer in attention for peer in ("hops.", "moe_experts", "wave_send", "wave_land"))
    assert placed.index("hops.send(0,") < placed.index("hops.land(ticket)") < placed.index("self.replay_layer(w, layer_key")
    assert placed.index("self.replay_layer(w, layer_key") < placed.index("self.moe_experts(")
    assert placed.index("hops.send(1,") < placed.rindex("hops.land(ticket)") < placed.index("self.replay(key(n)")
    from daemon_sources import shared_dir
    hop = (shared_dir(ROOT) / "peer_split/hop.rs").read_text()
    send = hop.split("pub fn send_into(", 1)[1].split("pub fn land(", 1)[0]
    assert "peer_push_signal" in send and "peer_wait(" not in send
    experts = (shared_dir(ROOT) / "experts/rtx/owner_tp2.rs").read_text()
    enqueue = experts.split("unsafe fn enqueue_live(", 1)[1].split("impl Drop", 1)[0]
    assert enqueue.index("self.exchange.push(owner, 0") < enqueue.index("self.exchange.wait(peer, 0")
    assert (enqueue.index("self.exchange.wait(peer, 0")
            < enqueue.index("for (rank, input, routes) in [(owner, local_input, local_routes), (peer, peer_input, peer_routes)]")
            < enqueue.index("Some(phase) => expert.enqueue_phase(phase,")
            < enqueue.index("None => expert.enqueue(")
            < enqueue.index("self.exchange.push(peer, 1")
            < enqueue.index("self.exchange.wait(owner, 1"))



def test_only_bucketed_decode_writes_the_rank_header():
    engine = (FAMILY / "engine.rs").read_text()
    stage = engine.split("fn stage_step_tables(", 1)[1].split("fn step_placed(", 1)[0]
    # The step's tables land as one batched upload; the rank header is the
    # index_metadata plane only when the bucketed decode built one, and the
    # cache-length plane takes that buffer only for prefill.
    header_arm = stage.split("if let Some(header) = &tables.header {", 1)[1].split("} else if !tables.decode {", 1)[0]
    prefill_arm = stage.split("} else if !tables.decode {", 1)[1].split("}", 1)[0]
    assert [line.strip() for line in header_arm.splitlines() if "planes.push(" in line] == [
        "planes.push((w.index_metadata.buffer, &header.as_bytes()[..]));"]
    assert prefill_arm.strip() == "planes.push((w.index_metadata.buffer, bytes_of(&tables.cache_lengths)));"
    assert stage.count("w.index_metadata") == 2 and engine.count("header.as_bytes()") == 1
    assert stage.index("} else if !tables.decode {") < stage.index("upload_batch(&planes,")
    assert "self.stage(" not in stage and "self.stage_table(" not in stage
    mtp = engine.split("fn mtp_step_with_tables(", 1)[1].split("fn inject_media(", 1)[0]
    assert "if !decode { self.stage_table(w, &w.index_metadata," in mtp
    refs = [line for line in engine.splitlines() if "w.index_metadata" in line]
    assert len(refs) == 4
    assert any("if key.live { w.index_metadata.buffer.ptr }" in line for line in refs)
