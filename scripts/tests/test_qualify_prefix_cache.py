import hashlib
import io
import importlib.util
import json
import re
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPT = Path(__file__).parents[1] / "qualify/qualify-prefix-cache.py"


def load():
    spec = importlib.util.spec_from_file_location("qualify_prefix_cache", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeServer:
    """Greedy replies are a function of the prompt; the cache reports the longest seen prefix."""

    def __init__(self, cache=True, corrupt=()):
        self.cache, self.seen, self.corrupt, self.calls = cache, [], set(corrupt), 0

    def __call__(self, base, body, cancel_after_s=None, cancel_on_output=False):
        self.calls += 1
        text = json.dumps(body["messages"])[:-1]  # an open list: earlier prompts are string prefixes
        tokens = len(text) // 4
        hit = max((len(p) for p in self.seen if text.startswith(p)), default=0) // 4 if self.cache else 0
        digest = hashlib.sha256(text.encode()).hexdigest()
        if self.calls in self.corrupt:
            digest = digest[::-1]
        reply = dict(reasoning="r" + digest[:8], content="c" + digest[8:24], finish_reason="stop", cancelled=False,
                     usage=dict(prompt_tokens=tokens, prompt_cache_hit_tokens=hit, completion_tokens=9))
        if cancel_after_s is not None or cancel_on_output:
            reply["cancelled"] = True
        self.seen.append(text)
        return reply


def args(module, **extra):
    namespace = type("A", (), {})()
    defaults = dict(base_url="u", model="m", max_tokens=16, reasoning_effort="high", turns=3, workers=3,
                    torture_requests=12, settle_s=0, seed=1, cancel_min_s=0.02, cancel_max_s=0.6, doc_chars=0)
    for key, value in {**defaults, **extra}.items():
        setattr(namespace, key, value)
    return namespace


def test_exact_cache_passes_and_a_divergence_is_reported():
    q = load()
    a = args(q)
    reference = [q.conversation(a, c, send=FakeServer(cache=False)) for c in range(2)]
    server = FakeServer()
    observed = [q.conversation(a, c, send=server) for c in range(2)]
    assert q.compare(reference, observed) == ([], [])
    # A reply that differs from the cache-off reference is informational (FP order); a repeat that
    # differs from its own first reply is a failure.
    # Calls: 1 turn 0, 2 its repeat, 3 turn 1, 4 turn 2.
    corrupted = [q.conversation(a, c, send=FakeServer(corrupt={2, 3})) for c in range(2)]
    problems, notes = q.compare(reference, corrupted)
    assert "cache-off reference" in notes[0]
    assert "first differing turn, same request" in notes[0]
    assert "history differs since turn 1, different request" in notes[2]
    assert any("repeated prompt" in p for p in problems)


def test_repeat_without_a_full_hit_is_a_failure():
    q = load()
    a = args(q)
    reference = [q.conversation(a, 0, send=FakeServer(cache=False))]
    observed = [q.conversation(a, 0, send=FakeServer(cache=False))]
    problems, _ = q.compare(reference, observed)
    assert any("repeated prompt hit 0" in p for p in problems)
    assert any("below the previous prompt" in p for p in problems)


def test_missing_prefix_evidence_fails():
    q = load()
    a = args(q)
    reference = [q.conversation(a, 0, send=FakeServer(cache=False))]
    observed = [q.conversation(a, 0, send=FakeServer())]
    assert q.compare([], observed)[0]
    assert q.compare(reference, [observed[0][:1]])[0]
    observed[0][0]["repeat"]["usage"] = {}
    assert q.compare(reference, observed)[0]
    del observed[0][0]["repeat"]
    assert q.compare(reference, observed)[0]
    report = q.torture(a, reference, send=FakeServer(), get_stats=lambda base: {})
    assert len(report["results"]) == a.torture_requests
    assert "/v1/stats has no prefix_cache section" in report["problems"]


def test_torture_checks_probes_and_idle_accounting():
    q = load()
    a = args(q)
    reference = [q.conversation(a, c, send=FakeServer(cache=False)) for c in range(4)]
    good = dict(prefix_cache=dict(pages=100, pages_free=60, pages_retained=40, marks_in_use=3, entries_prompt=2,
                                  entries_turn=1))
    server = FakeServer()
    snapshots = []

    def get_stats(base):
        snapshots.append(server.calls)
        return good

    with patch.object(q, "cache_failures", wraps=q.cache_failures) as check:
        report = q.torture(a, reference, send=server, get_stats=get_stats)
        assert snapshots == [0, a.torture_requests]
        check.assert_called_once_with(good["prefix_cache"], good["prefix_cache"])
        # Even an empty baseline supplied by the CLI must not be replaced after conversations.
        snapshots.clear()
        q.torture(a, reference, send=server, get_stats=get_stats, before={})
        assert snapshots == [2 * a.torture_requests]
        check.assert_called_with({}, good["prefix_cache"])

    assert report["problems"] == [] and report["notes"] == [] and len(report["results"]) == 12
    assert any(r["mode"] == "probe" and r["exact"] for r in report["results"])
    leaked = dict(prefix_cache=dict(good["prefix_cache"], pages_free=59))
    report = q.torture(a, reference, send=FakeServer(), get_stats=lambda base: leaked)
    assert any("idle pages leaked" in p for p in report["problems"])
    # A pages-only family (GLM 5.3) has no mark arena and holds no marks.
    pages_only = dict(prefix_cache=dict(good["prefix_cache"], mark_slots=0, marks_in_use=0))
    assert q.torture(a, reference, send=FakeServer(), get_stats=lambda base: pages_only)["problems"] == []
    stray = dict(prefix_cache=dict(good["prefix_cache"], mark_slots=8, marks_in_use=4))
    report = q.torture(a, reference, send=FakeServer(), get_stats=lambda base: stray)
    assert any("idle marks do not match" in p for p in report["problems"])
    # Host tier on: two staging slots, settled marks live on the host (#2582). Every entry still
    # holds exactly one mark; a lost one (neither tier) or a surplus one fails.
    staged = dict(good["prefix_cache"], mark_family=True, mark_slots=2)
    for device, host, ok in [(0, 3, True), (1, 2, True), (2, 1, True), (0, 2, False), (2, 2, False)]:
        idle = dict(prefix_cache=dict(staged, marks_in_use=device, marks_on_host=host))
        problems = q.torture(a, reference, send=FakeServer(), get_stats=lambda base: idle)["problems"]
        assert (problems == []) == ok, (device, host, problems)
    pages_family = dict(prefix_cache=dict(good["prefix_cache"], mark_family=False, mark_slots=0, marks_in_use=0,
                                          marks_on_host=0))
    assert q.torture(a, reference, send=FakeServer(), get_stats=lambda base: pages_family)["problems"] == []


def test_a_prefill_cancel_hangs_up_while_the_server_is_silent():
    """The client hangs up during a silent prefill; the server never completes the response.

    The handler blocks until the peer closes. It writes no body and does not close on its
    own, so the call cannot end because a sleep loop finished the response first.
    """
    import http.server
    import select
    import socketserver
    q = load()
    silent = threading.Event()
    gone = threading.Event()
    server_gave_up = threading.Event()

    class Silent(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.flush()
            silent.set()
            # Peer shutdown makes this readable. Nothing is written after the headers.
            readable, _, _ = select.select([self.connection], [], [], 120)
            if not readable:
                server_gave_up.set()
                return
            try:
                peer_closed = self.connection.recv(1) == b""
            except OSError:
                peer_closed = True
            if peer_closed:
                gone.set()

        def log_message(self, *args):
            pass

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True

    with Server(("127.0.0.1", 0), Silent) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        result = q.stream(base, {"messages": []}, cancel_after_s=0.1)
        assert result["cancelled"]
        assert result["finish_reason"] is None
        assert result["content"] == "" and result["reasoning"] == ""
        # The handler sets this just after flushing headers; under load it may lag the hang-up.
        assert silent.wait(60)
        assert not server_gave_up.is_set()
        assert gone.wait(60), "the server saw the hang-up"
        server.shutdown()


def test_every_pooled_draft_family_overrides_live_binding_quarantine():
    from daemon_sources import all_family_dirs, daemon_src_roots
    root = Path(__file__).resolve().parents[2]
    pooled = set()
    # A pooled drafter's family layout names nonzero full-context draft pages (match struct init
    # `draft_page_bytes: ...` or assignment `draft_page_bytes = ...`, never equality `== 0`).
    pooled_layout = re.compile(r"draft_page_bytes(?::(?!\s*0\s*[,}])|\s*=(?!=)\s*(?!0\s*;))")
    for fam_dir in all_family_dirs(root):
        for source in fam_dir.rglob("*.rs"):
            text = source.read_text()
            if "PrefixFamily" not in text:
                continue
            # A file its parent module declares under #[cfg(test)] is a fixture as a whole.
            parents = (source.parent.with_suffix(".rs"), source.parent / "mod.rs")
            if any(parent.is_file() and f"#[cfg(test)]\nmod {source.stem};" in parent.read_text() for parent in parents):
                continue
            # Ignore test-only fixtures: inspect the production adapter before its first test module.
            text = re.split(r"(?m)^#\[cfg\(test\)\]\nmod ", text, maxsplit=1)[0]
            if not pooled_layout.search(text):
                continue
            pooled.add(f"{fam_dir.name}/{source.relative_to(fam_dir).as_posix()}")
            assert "fn quarantine_draft_pages(&self" in text, source
    assert pooled == {"glm5/prefix.rs", "kimi_k3/prefix.rs", "qwen3_5/prefix.rs", "inkling2/cache.rs", "inkling2_mini/cache.rs",
                      "ergo/prefix.rs"}
    # Fixed draft rings/arrays are not DraftPagePool owners. A new owner must extend this audit.
    owners = set()
    for src_root in daemon_src_roots(root):
        for source in src_root.rglob("*.rs"):
            text = source.read_text()
            if re.search(r"(?m)^\s+(?:pub(?:\([^)]*\))?\s+)?pool:\s*(?:cuteafd_engine::prefix::)?DraftPagePool,", text):
                owners.add(source.relative_to(src_root).as_posix())
    assert owners == {"shared/speculation/dflash.rs", "shared/speculation/block_dspark.rs",
                      "shared/speculation/recurrent_cache.rs", "shared/speculation/nextn.rs",
                      "families/qwen3_5/mtp.rs"}
    trait = (root / "rust/crates/cuteafd-engine/src/prefix/family.rs").read_text()
    default = trait.split("fn quarantine_draft_pages", 1)[1].split("\n    }", 1)[0]
    assert "debug_assert_eq!(self.layout().draft_page_bytes, 0" in default


def test_nemo_shared_start_uses_first_tekken_user_header():
    qualifier = load()
    fixture = SCRIPT.parents[2] / "rust/crates/cuteafd-api/src/openai/chat/mistral/fixtures/tekken_v15.json"
    golden = json.loads(fixture.read_text())
    for name in ("system", "history"):
        ids = golden["cases"][name]["tokens"]
        assert qualifier.nemo_shared_start(ids) == ids.index(golden["controls"]["[INST]"])
    system, first, followup = qualifier.nemo_prompts()
    assert first != followup
    assert (qualifier.FIXTURE / "README.md").read_text() in system
    assert (qualifier.FIXTURE / "README.md").read_text() in followup


@pytest.mark.parametrize("fault, expected", [
    (None, None),
    ("cut", "restore exactly to the first user header"),
    ("hash", "differ at generated offset 63"),
    ("drafts", "restored: no drafts proposed"),
    ("online", "need a fixed expert map"),
])
def test_nemo_shared_qualification(tmp_path, fault, expected):
    q = load()
    fixture = SCRIPT.parents[2] / "rust/crates/cuteafd-api/src/openai/chat/mistral/fixtures/tekken_v15.json"
    golden = json.loads(fixture.read_text())
    cases = golden["cases"]
    cut = cases["system"]["tokens"].index(golden["controls"]["[INST]"])
    boundary = "on" if fault == "online" else "static"
    requests = drafts = 0

    def serve(req, timeout):
        nonlocal requests, drafts
        if req.selector == "/v1/console/snapshot":
            return dict(config=dict(family="nemochonk", model="m", extra=dict(spark_routed_layers=1)))
        if req.selector == "/v1/bench/status":
            settings = {"mtp": "1", "prefill-waves": "2", "prefill-rows": "16", "expert-swap-boundary": boundary}
            return dict(settings=[dict(source="resolved", name=k, value=v) for k, v in settings.items()])
        if req.selector == "/v1/stats":
            return dict(active=0, prefilling=0, requests=requests, verify=dict(drafted_tokens=drafts))
        assert req.selector == "/v1/bench/probe"
        requests += 1
        spec = json.loads(req.data)["spec"]
        restored = requests == 3
        assert spec["cold"] == (requests == 2)
        assert spec["record_rows"] == (1 if requests == 1 else 64)
        ids = cases["system" if requests == 1 else "history"]["tokens"]
        generated = cases["literal"]["tokens"][:spec["record_rows"]]
        # Protocol-only digests derived from the fixture, no model logits required.
        rows = [dict(position=len(ids) + i, finite=True, hash=hashlib.sha256(str(token).encode()).hexdigest()[:16])
                for i, token in enumerate(generated)]
        if restored and fault == "hash":
            rows[-1]["hash"] = rows[-1]["hash"][::-1]
        if requests > 1 and not (restored and fault == "drafts"):
            drafts += 1
        return dict(probe=dict(error=None, engine="nemochonk", cold=spec["cold"], no_speculation=spec["no_speculation"],
                               prompt_ids=ids, generated=generated, rows=rows,
                               cached_tokens=cut + (fault == "cut") if restored else 0,
                               prefill_steps=([] if restored else [cut]) + [len(ids) - cut]))

    output = tmp_path / "report.json"
    with patch.object(q.urllib.request, "urlopen", lambda *a, **kw: io.StringIO(json.dumps(serve(*a, **kw)))):
        result = q.main(["nemo-shared", "--base-url", "http://test", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["expert_swap_boundary"] == boundary
    assert requests == (0 if fault == "online" else 3)
    assert result == int(expected is not None)
    assert report["passed"] == (expected is None)
    if expected:
        assert expected in report["problems"][0]
    else:
        assert report["restored"]["cached_tokens"] == cut
        assert len(report["restored"]["hashes"]) == 64
