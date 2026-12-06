"""Fail-closed orchestration-upgrade continuation lineage for Ergo MC production runs.

Old receipts, stage manifests, writer states, transfer ACKs, and ``identity.json``
are never rewritten or forged. An authorized orchestration upgrade appends an
immutable transition to ``lineage.json`` bound to the exact prior attempt, its
verified diagnosis, and unchanged numerical/source/corpus/recipe invariants.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import mc_package as mc
from ernie55_flash.identity import check_diagnosis, digest
from hy4_flash.storage import Stages
from inkling2.publish import regular
from kimi_k3.uniform_k2.storage import atomic_json, canonical, fsync_directory, verify_receipt
from . import down_qualification, recipe


SCHEMA = "ergo-orchestration-lineage-v1"
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
LINEAGE_WRITER_RE = re.compile(r"^(?P<label>.+)\.lineage-(?P<short>[0-9a-f]{12})$")
GPTQ_LOCK_FILE = "third_party/gptqmodel.lock.json"
GPTQ_REPOSITORY = "https://github.com/tpurtell/GPTQModel.git"

UPGRADEABLE_IDENTITY_KEYS = frozenset((
    "code",
    "gptqmodel",
    "extension",
    "down_qualification_sha256",
))

REQUIRED_FIXED_KEYS = (
    "source_repo",
    "source_revision",
    "corpus_sha256",
    "seed",
    "sigma_reg",
    "codebook",
    "codebook_multiplier",
    "down_objective",
    "upstream_activations",
    "core_bits",
    "expert_bits",
)

# Narrow allowlist of explicitly reviewed orchestration, hardening, transfer,
# lineage, and post-production files permitted to change across an
# orchestration-only continuation. Every other file tracked in identity["code"]
# (including production_core.py, recipe.py, forward.py, preflight.py, routing.py,
# hessian.py, norm_objective.py, prepare_corpus.py, resplit.py, export.py,
# down_qualification.py, panel_corpus.py, inkling2/*, hy4_flash/*, ernie55_flash/*,
# kimi_k3/*, mc_package.py, etc.) is strictly immutable and fails closed on any change.
ORCHESTRATION_UPGRADE_ALLOWLIST = frozenset((
    "quantization/ergo/run.py",
    "quantization/ergo/dataflow.py",
    "quantization/ergo/experts.py",
    "quantization/ergo/lineage.py",
    "quantization/ergo/transfer.py",
    "quantization/ergo/finish.py",
    "quantization/ergo/finish_job.py",
    "quantization/ergo/provenance.py",
    "quantization/ergo/run-maxq.sh",
))


# Exactly one reviewed memory-scheduling patch, not a general permission to
# change production_core. The restoration is scoped to the final head only;
# qualification reuse cannot traverse this exception.
HEAD_SERIAL_CORE = "quantization/ergo/production_core.py"
HEAD_SERIAL_BEFORE = "1fd89da8ceaee082a19ef17f2530c2383e816fd790e96909884798bdde6ddd39"
HEAD_SERIAL_AFTER = "75433cde9610929b97d23f5b66e96468446d944303e34e38535b1cd1f55aa1dd"
HEAD_SERIAL_SCOPE = "ergo-final-head-host-serialization-v1"


def _head_serialization_upgrade(old_code: dict, new_code: dict) -> bool:
    return (isinstance(old_code, dict) and isinstance(new_code, dict)
            and old_code.get(HEAD_SERIAL_CORE) == HEAD_SERIAL_BEFORE
            and new_code.get(HEAD_SERIAL_CORE) == HEAD_SERIAL_AFTER)


def _head_expected_frontier(parent_key: str) -> dict:
    return dict(identity_sha256=parent_key, phase="head", next_layer=recipe.LAYERS,
                stage=f"boundary-{recipe.LAYERS:03d}", retire=[])


def _head_metric_names() -> set[str]:
    return {f"layer-{i:03d}" for i in range(recipe.LAYERS)}


def _head_group_names() -> set[str]:
    return (_head_metric_names()
            | {f"layer-{i:03d}-experts-{first:03d}-{first+8:03d}"
               for i in range(1, recipe.LAYERS) for first in range(0, recipe.EXPERTS, 8)})


def _head_stage_names() -> set[str]:
    return {f"boundary-{recipe.LAYERS:03d}-{split}" for split in ("calibration", "heldout")}


def _head_serialization_diagnosis(diag: dict, parent_key: str) -> dict:
    """Persisted scope for the exact old/new production_core SHA exception.

    Historical lineage can be loaded after the final frontier has advanced.
    Its immutable original diagnosis must still carry the audited head scope.
    """
    witness = diag.get("head_serialization")
    expected_fields = {"frontier", "frontier_sha256", "boundary_manifest_sha256",
                       "decoder_metrics_sha256", "decoder_transfer_digest",
                       "decoder_metric_count", "decoder_group_count",
                       "producer_audit_sha256", "receiver_audit_sha256"}
    if (diag.get("scope") != HEAD_SERIAL_SCOPE or not isinstance(witness, dict)
            or set(witness) != expected_fields or witness["frontier"] != _head_expected_frontier(parent_key)
            or witness["decoder_metric_count"] != 32768 or witness["decoder_group_count"] != 2080):
        raise ValueError("head serialization upgrade requires the exact boundary-064 scope")
    for key in ("frontier_sha256", "decoder_transfer_digest", "producer_audit_sha256", "receiver_audit_sha256"):
        if not isinstance(witness[key], str) or not HEX64.fullmatch(witness[key]):
            raise ValueError("head serialization scope has an invalid audit digest")
    for key, names in (("boundary_manifest_sha256", _head_stage_names()),
                       ("decoder_metrics_sha256", _head_metric_names())):
        mapping = witness[key]
        if (not isinstance(mapping, dict) or mapping.keys() != names
                or any(not isinstance(sha, str) or not HEX64.fullmatch(sha) for sha in mapping.values())):
            raise ValueError("head serialization scope has an incomplete sealed decoder inventory")
    return witness


def _verify_head_serialization_frontier(root: Path, diag: dict, parent_key: str, prior_attempt: dict) -> None:
    """Read-only check before creating the narrow final-head transition."""
    witness = _head_serialization_diagnosis(diag, parent_key)
    root = Path(root)
    frontier_raw = regular(root / "frontier.json").read_bytes()
    if (prior_attempt.get("status") not in ("running", "failed")
            or hashlib.sha256(frontier_raw).hexdigest() != witness["frontier_sha256"]
            or json.loads(frontier_raw) != witness["frontier"]
            or (root / "encoding-complete.json").exists()
            or (root / "writers" / "outer").exists()):
        raise ValueError("head serialization upgrade requires an interrupted final-head frontier")
    metrics = root / "metrics"
    expected_metrics = _head_metric_names()
    if {p.name for p in metrics.iterdir()} != {name + ".json" for name in expected_metrics}:
        raise ValueError("head serialization upgrade requires all 64 sealed decoder metrics and no head fit")
    for name in sorted(expected_metrics):
        raw = regular(metrics / (name + ".json")).read_bytes()
        rows = json.loads(raw)
        if (hashlib.sha256(raw).hexdigest() != witness["decoder_metrics_sha256"][name]
                or not isinstance(rows, list) or len(rows) != (8 if name == "layer-000" else 520)):
            raise ValueError("head serialization sealed decoder metric differs: " + name)
    stages = root / "stages"
    if {p.name for p in stages.iterdir()} != _head_stage_names():
        raise ValueError("head serialization requires only the two sealed boundary-064 stages")
    for name in sorted(_head_stage_names()):
        directory = stages / name
        raw = regular(directory / "manifest.json").read_bytes()
        doc = json.loads(raw)
        if (hashlib.sha256(raw).hexdigest() != witness["boundary_manifest_sha256"][name]
                or doc.get("identity") != parent_key or doc.get("stage") != name
                or not doc.get("entries")):
            raise ValueError("head serialization boundary manifest differs: " + name)
        for entry in doc["entries"]:
            path = regular(directory / entry["filename"])
            verify_receipt(path, entry)
    # The preflight separately verifies actual remote ACKs and all numerical
    # metrics. Bind its complete local manifest census here before mutation.
    groups = []
    labels = set()
    for directory in sorted((root / "writers").iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("head serialization foreign writer directory")
        state = json.loads(regular(directory / "direct-write-state.json").read_bytes())
        for label, group in state["groups"].items():
            if label in labels or not group.get("complete"):
                raise ValueError("head serialization incomplete or duplicate decoder group")
            raw = regular(directory / ".transfer-manifests" / (label + ".json")).read_bytes()
            manifest = json.loads(raw)
            if manifest.get("label") != label or manifest.get("group") != group:
                raise ValueError("head serialization producer seal differs: " + label)
            groups.append(dict(writer=digest(manifest["identity"]), label=label,
                               seal=digest(manifest), manifest_sha256=hashlib.sha256(raw).hexdigest()))
            labels.add(label)
    if labels != _head_group_names() or digest(sorted(groups, key=lambda row: row["label"])) != witness["decoder_transfer_digest"]:
        raise ValueError("head serialization sealed decoder transfer inventory differs")


def _atomic_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".bytes-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _check_code_upgrade_only(
    old_code: dict,
    new_code: dict,
    *,
    for_qualification: bool = False,
    allow_gptq_lock_change: bool = False,
) -> None:
    """Fail closed if any file outside ORCHESTRATION_UPGRADE_ALLOWLIST changed, was added, or was removed.

    ``third_party/gptqmodel.lock.json`` is never in ``ORCHESTRATION_UPGRADE_ALLOWLIST`` and
    may never be added or dropped; its digest may change only when ``allow_gptq_lock_change``
    is explicitly granted for an audited GPTQModel fork upgrade and never during qualification reuse.
    """
    if for_qualification and allow_gptq_lock_change:
        raise ValueError(
            f"qualification reuse cannot allow {GPTQ_LOCK_FILE} to change; re-run ergo.down_qualification"
        )
    if not isinstance(old_code, dict) or not isinstance(new_code, dict) or not old_code or not new_code:
        raise ValueError("orchestration lineage code inventory must be a non-empty mapping")
    for mapping in (old_code, new_code):
        for path, sha in mapping.items():
            if not isinstance(path, str) or not path or not isinstance(sha, str) or not HEX64.fullmatch(sha):
                raise ValueError(f"invalid orchestration lineage code entry: {path!r}")
    for path in sorted(set(old_code) | set(new_code)):
        if path in ORCHESTRATION_UPGRADE_ALLOWLIST:
            if path in old_code and path not in new_code:
                raise ValueError(f"orchestration upgrade cannot drop tracked orchestration file: {path}")
            continue
        if (path == HEAD_SERIAL_CORE and not for_qualification
                and _head_serialization_upgrade(old_code, new_code)):
            continue  # Exact SHA pair; record_transition also enforces final-head scope.
        if path == GPTQ_LOCK_FILE:
            if path not in old_code or path not in new_code:
                if for_qualification:
                    raise ValueError(
                        f"immutable numerical file {path} changed; re-run ergo.down_qualification"
                    )
                raise ValueError(
                    f"orchestration upgrade cannot add or drop tracked lock file: {path}"
                )
            if old_code[path] != new_code[path]:
                if allow_gptq_lock_change and not for_qualification:
                    continue
                if for_qualification:
                    raise ValueError(
                        f"immutable numerical file {path} changed; re-run ergo.down_qualification"
                    )
                raise ValueError(
                    f"orchestration upgrade cannot modify {path} without an audited GPTQModel fork upgrade"
                )
            continue
        if path not in old_code or path not in new_code or old_code[path] != new_code[path]:
            if for_qualification:
                raise ValueError(
                    f"immutable numerical file {path} changed; re-run ergo.down_qualification"
                )
            raise ValueError(f"orchestration upgrade cannot modify immutable numerical file: {path}")


def _validate_fork_provenance(fork: object, label: str) -> dict:
    if not isinstance(fork, dict):
        raise ValueError(f"orchestration lineage {label} fork provenance must be a mapping")
    if fork.get("repository") != GPTQ_REPOSITORY:
        raise ValueError(f"orchestration lineage {label} GPTQModel repository differs from pinned fork")
    rev = fork.get("revision")
    if not isinstance(rev, str) or not HEX40.fullmatch(rev) or rev == down_qualification.OLD_FORK:
        raise ValueError(f"orchestration upgrade requires a valid fixed {label} GPTQModel revision")
    tree_sha = fork.get("source_tree_sha256")
    if not isinstance(tree_sha, str) or not HEX64.fullmatch(tree_sha):
        raise ValueError(f"orchestration lineage {label} GPTQModel source_tree_sha256 is invalid")
    return fork


def _read_committed_gptq_lock_bytes(repo: Path, head: str | None, *, label: str) -> bytes:
    repo = Path(repo)
    if head is None:
        raise ValueError(f"{label}_head is required to verify committed {GPTQ_LOCK_FILE}")
    if not isinstance(head, str) or not HEX40.fullmatch(head):
        raise ValueError(f"invalid {label}_head in lineage.json")
    tree_proc = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-z", head, "--", GPTQ_LOCK_FILE],
        capture_output=True,
        check=False,
    )
    if tree_proc.returncode != 0:
        raise ValueError(f"unable to inspect committed {GPTQ_LOCK_FILE} at {label}_head {head}")
    entries = [entry for entry in tree_proc.stdout.split(b"\0") if entry]
    if len(entries) != 1:
        raise ValueError(f"committed {GPTQ_LOCK_FILE} missing at {label}_head {head}")
    info, name = entries[0].split(b"\t", 1)
    mode, kind, _blob = info.decode().split()
    if name.decode() != GPTQ_LOCK_FILE or kind != "blob" or mode not in ("100644", "100755"):
        raise ValueError(f"unexpected committed {GPTQ_LOCK_FILE} entry at {label}_head {head}")
    blob_proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{head}:{GPTQ_LOCK_FILE}"],
        capture_output=True,
        check=False,
    )
    if blob_proc.returncode != 0:
        raise ValueError(f"unable to read committed {GPTQ_LOCK_FILE} at {label}_head {head}")
    return blob_proc.stdout


def _verify_committed_gptq_lock(repo: Path, head: str | None, identity: dict, *, label: str) -> None:
    code = identity.get("code")
    expected_sha = code.get(GPTQ_LOCK_FILE) if isinstance(code, dict) else None
    expected_fork = identity.get("gptqmodel")
    if not isinstance(expected_sha, str) or not HEX64.fullmatch(expected_sha) or not isinstance(expected_fork, dict):
        raise ValueError(f"{label} identity missing {GPTQ_LOCK_FILE} or gptqmodel provenance")
    blob = _read_committed_gptq_lock_bytes(repo, head, label=label)
    if hashlib.sha256(blob).hexdigest() != expected_sha:
        raise ValueError(
            f"committed {GPTQ_LOCK_FILE} digest for {label} differs from identity code inventory"
        )
    try:
        parsed = json.loads(blob)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"committed {GPTQ_LOCK_FILE} for {label} is not valid JSON") from exc
    if parsed != expected_fork:
        raise ValueError(
            f"committed {GPTQ_LOCK_FILE} contents for {label} differ from identity gptqmodel provenance"
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def writer_identity(identity: dict) -> dict:
    """Return the exact canonical DirectMCWriter identity dict for an Ergo producer identity."""
    if (identity.get("codebook", "mul1") != "mul1"
            or identity.get("codebook_multiplier", mc.MUL1) != mc.MUL1):
        raise ValueError("Ergo encodes require the pinned MUL1 codebook")
    frozen = dict(
        deepcopy(identity),
        codebook="mul1",
        codebook_multiplier=mc.MUL1,
        schema="cuteafd-core-package-v1",
        family="ergo",
        source_repo=recipe.SOURCE_REPO,
        source_revision=recipe.SOURCE_REVISION,
    )
    return json.loads(canonical(frozen))


def check_compatible_identities(parent: dict, child: dict) -> None:
    """Fail closed unless parent and child preserve every numerical, corpus, and recipe invariant."""
    if not isinstance(parent, dict) or not isinstance(child, dict):
        raise ValueError("orchestration lineage requires mapping identities")
    if digest(parent) == digest(child):
        raise ValueError("orchestration upgrade requires a distinct child identity")
    for key in REQUIRED_FIXED_KEYS:
        if key not in parent or key not in child:
            raise ValueError(f"orchestration lineage identity missing required invariant: {key}")
    if parent["source_repo"] != recipe.SOURCE_REPO or child["source_repo"] != recipe.SOURCE_REPO:
        raise ValueError("orchestration lineage source repository differs from pinned Ergo recipe")
    if parent["source_revision"] != recipe.SOURCE_REVISION or child["source_revision"] != recipe.SOURCE_REVISION:
        raise ValueError("orchestration lineage source revision differs from pinned Ergo recipe")
    if (parent["codebook"] != "mul1" or parent["codebook_multiplier"] != mc.MUL1
            or parent["core_bits"] != [8, 6] or parent["expert_bits"] != 4):
        raise ValueError("orchestration lineage codebook or bitwidth differs from pinned Ergo recipe")
    p_fixed = {k: v for k, v in parent.items() if k not in UPGRADEABLE_IDENTITY_KEYS}
    c_fixed = {k: v for k, v in child.items() if k not in UPGRADEABLE_IDENTITY_KEYS}
    if p_fixed != c_fixed:
        raise ValueError("orchestration upgrade cannot change source, corpus, recipe, bitwidths, or runtime")
    has_fork = "gptqmodel" in parent or "gptqmodel" in child
    fork_changed = False
    p_fork = c_fork = None
    if has_fork:
        if "gptqmodel" not in parent or "gptqmodel" not in child:
            raise ValueError("orchestration lineage fork provenance must be present on both parent and child")
        p_fork = _validate_fork_provenance(parent["gptqmodel"], "parent")
        c_fork = _validate_fork_provenance(child["gptqmodel"], "child")
        if p_fork["repository"] != c_fork["repository"]:
            raise ValueError("orchestration upgrade cannot change GPTQModel repository")
        fork_changed = p_fork != c_fork
    ext_changed = False
    if "extension" in parent or "extension" in child:
        p_ext, c_ext = parent.get("extension"), child.get("extension")
        if not isinstance(p_ext, dict) or not isinstance(c_ext, dict):
            raise ValueError("orchestration lineage extension receipt must be a mapping")
        for field in ("torch", "cuda", "architecture"):
            if p_ext.get(field) != c_ext.get(field):
                raise ValueError(f"orchestration upgrade cannot change extension {field}")
        if c_ext.get("architecture") != "12.0":
            raise ValueError("orchestration upgrade requires SM120 extension architecture")
        if has_fork:
            if p_ext.get("fork") != p_fork["revision"] or c_ext.get("fork") != c_fork["revision"]:
                raise ValueError("orchestration lineage extension fork differs from gptqmodel revision")
        ext_changed = p_ext != c_ext
    if "down_qualification_sha256" in parent or "down_qualification_sha256" in child:
        p_qual = parent.get("down_qualification_sha256")
        c_qual = child.get("down_qualification_sha256")
        if (not isinstance(p_qual, str) or not HEX64.fullmatch(p_qual)
                or not isinstance(c_qual, str) or not HEX64.fullmatch(c_qual)):
            raise ValueError("orchestration lineage requires valid down_qualification_sha256 digests")
    if fork_changed or ext_changed:
        p_qual = parent.get("down_qualification_sha256")
        c_qual = child.get("down_qualification_sha256")
        if (not isinstance(p_qual, str) or not HEX64.fullmatch(p_qual)
                or not isinstance(c_qual, str) or not HEX64.fullmatch(c_qual)):
            raise ValueError("GPTQModel fork/extension upgrade requires valid down_qualification_sha256 receipts")
        if c_qual == p_qual:
            raise ValueError(
                "GPTQModel fork/extension upgrade requires a fresh down_qualification_sha256 receipt"
            )
    if _head_serialization_upgrade(parent.get("code"), child.get("code")):
        p_code, c_code = parent["code"], child["code"]
        changed = {path for path in set(p_code) | set(c_code) if p_code.get(path) != c_code.get(path)}
        if (fork_changed or ext_changed or parent.get("down_qualification_sha256") == child.get("down_qualification_sha256")
                or changed != {HEAD_SERIAL_CORE, "quantization/ergo/lineage.py"}
                or "quantization/ergo/lineage.py" not in p_code or "quantization/ergo/lineage.py" not in c_code):
            raise ValueError("head serialization permits only the exact core/lineage patch and a fresh qualification")
    _check_code_upgrade_only(
        parent.get("code"),
        child.get("code"),
        for_qualification=False,
        allow_gptq_lock_change=fork_changed,
    )
    if fork_changed:
        p_code, c_code = parent["code"], child["code"]
        if (GPTQ_LOCK_FILE not in p_code
                or GPTQ_LOCK_FILE not in c_code
                or p_code[GPTQ_LOCK_FILE] == c_code[GPTQ_LOCK_FILE]):
            raise ValueError(
                f"GPTQModel fork upgrade requires {GPTQ_LOCK_FILE} digest in code inventory to change"
            )


@dataclass(frozen=True)
class RunLineage:
    root_key: str
    active_key: str
    identities: dict[str, dict]
    transitions: tuple[dict, ...]
    raw: dict

    @property
    def root_identity(self) -> dict:
        return self.identities[self.root_key]

    @property
    def active_identity(self) -> dict:
        return self.identities[self.active_key]

    @property
    def ordered_keys(self) -> tuple[str, ...]:
        return (self.root_key, *(t["child_identity_sha256"] for t in self.transitions))

    @property
    def accepted_keys(self) -> frozenset[str]:
        return frozenset(self.ordered_keys)

    @property
    def predecessor_keys(self) -> frozenset[str]:
        return self.accepted_keys - {self.active_key}

    @property
    def writer_identity_list(self) -> list[dict]:
        return [writer_identity(self.identities[k]) for k in self.ordered_keys]

    @property
    def writer_identities_by_digest(self) -> dict[str, dict]:
        result = {}
        for k in self.ordered_keys:
            wid = writer_identity(self.identities[k])
            result[digest(wid)] = wid
        return result


def _expected_reason(diag: dict) -> str:
    reason = diag.get("reason")
    if isinstance(reason, str) and reason.strip():
        return reason
    return f"{diag['cause'].strip()} -> {diag['resolution'].strip()}"


def _load_verified_diagnosis_bytes(
    root: Path,
    diag_sha: str,
    *,
    pending_diagnoses: dict[str, bytes] | None = None,
) -> bytes:
    diag_path = root / "diagnoses" / f"{diag_sha}.json"
    pending_raw = pending_diagnoses.get(diag_sha) if pending_diagnoses else None
    if diag_path.exists() or diag_path.is_symlink():
        disk_raw = regular(diag_path).read_bytes()
        if pending_raw is not None and disk_raw != pending_raw:
            raise ValueError("persisted diagnosis file differs from candidate diagnosis")
        raw = disk_raw
    elif pending_raw is not None:
        raw = pending_raw
    else:
        raise ValueError("lineage transition missing persisted diagnosis evidence")
    if hashlib.sha256(raw).hexdigest() != diag_sha:
        raise ValueError("persisted diagnosis bytes differ from diagnosis_sha256")
    return raw


def _load_verified_predecessor_attempt(
    root: Path,
    failure_sha: str,
    *,
    is_last: bool,
    pending_attempts: dict[str, dict] | None = None,
) -> dict:
    archived_path = root / "failures" / f"{failure_sha}.json"
    pending_attempt = pending_attempts.get(failure_sha) if pending_attempts else None
    if archived_path.exists() or archived_path.is_symlink():
        disk_attempt = json.loads(regular(archived_path).read_bytes())
        if pending_attempt is not None and disk_attempt != pending_attempt:
            raise ValueError("archived predecessor attempt differs from candidate failure")
        attempt = disk_attempt
    elif pending_attempt is not None:
        attempt = pending_attempt
    elif is_last and ((root / "attempt.json").exists() or (root / "attempt.json").is_symlink()):
        # Crash recovery window: lineage.json was committed right before failures/<sha>.json
        # or attempt.json was updated, so attempt.json still holds the exact predecessor attempt.
        current_attempt = json.loads(regular(root / "attempt.json").read_bytes())
        if not isinstance(current_attempt, dict) or digest(current_attempt) != failure_sha:
            raise ValueError("lineage transition failure_sha256 does not match archived or current attempt")
        attempt = current_attempt
    else:
        raise ValueError("lineage transition missing archived predecessor attempt")
    if (not isinstance(attempt, dict)
            or attempt.get("status") not in ("running", "failed", "closed")
            or digest(attempt) != failure_sha):
        raise ValueError("archived predecessor attempt differs from failure_sha256")
    return attempt


def _validate_lineage_document(
    root: Path,
    data: dict,
    root_identity: dict,
    *,
    pending_attempts: dict[str, dict] | None = None,
    pending_diagnoses: dict[str, bytes] | None = None,
) -> RunLineage:
    root = Path(root)
    root_key = digest(root_identity)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("invalid Ergo orchestration lineage schema")
    if data.get("root_identity_sha256") != root_key:
        raise ValueError("lineage root identity differs from frozen identity.json")
    identities = data.get("identities")
    if not isinstance(identities, dict) or root_key not in identities:
        raise ValueError("lineage missing frozen root identity")
    if identities[root_key] != root_identity:
        raise ValueError("lineage root identity body differs from frozen identity.json")
    for k, ident in identities.items():
        if not isinstance(k, str) or not HEX64.fullmatch(k) or not isinstance(ident, dict) or digest(ident) != k:
            raise ValueError("corrupted identity entry in lineage.json")
    transitions = data.get("transitions")
    if not isinstance(transitions, list) or not transitions:
        raise ValueError("lineage.json must contain at least one transition")
    prev_key = root_key
    seen = {root_key}
    last_idx = len(transitions) - 1
    for idx, tr in enumerate(transitions):
        if not isinstance(tr, dict):
            raise ValueError("invalid lineage transition record")
        parent_key = tr.get("parent_identity_sha256")
        child_key = tr.get("child_identity_sha256")
        if parent_key != prev_key:
            raise ValueError("discontinuous orchestration lineage transition chain")
        if not isinstance(child_key, str) or child_key not in identities or child_key in seen:
            raise ValueError("unknown or cyclic child identity in lineage.json")
        check_compatible_identities(identities[parent_key], identities[child_key])
        failure_sha = tr.get("failure_sha256")
        diag_sha = tr.get("diagnosis_sha256")
        diag = tr.get("diagnosis")
        if (not isinstance(failure_sha, str) or not HEX64.fullmatch(failure_sha)
                or not isinstance(diag_sha, str) or not HEX64.fullmatch(diag_sha)
                or not isinstance(diag, dict)):
            raise ValueError("lineage transition missing failure or diagnosis provenance")
        if (diag.get("identity_sha256") != parent_key
                or diag.get("failure_sha256") != failure_sha
                or not all(isinstance(diag.get(f), str) and diag[f].strip() for f in ("cause", "resolution"))):
            raise ValueError("lineage transition diagnosis does not bind parent failure")
        is_last = idx == last_idx
        diag_raw = _load_verified_diagnosis_bytes(
            root,
            diag_sha,
            pending_diagnoses=pending_diagnoses if is_last else None,
        )
        if json.loads(diag_raw) != diag:
            raise ValueError("lineage transition diagnosis differs from persisted diagnosis_sha256")
        prior_attempt = _load_verified_predecessor_attempt(
            root,
            failure_sha,
            is_last=is_last,
            pending_attempts=pending_attempts if is_last else None,
        )
        check_diagnosis(prior_attempt, diag, parent_key)
        if _head_serialization_upgrade(identities[parent_key]["code"], identities[child_key]["code"]):
            _head_serialization_diagnosis(diag, parent_key)
        target = diag.get("target_identity_sha256")
        if target is not None and target != child_key:
            raise ValueError("lineage transition diagnosis target differs from child identity")
        if not isinstance(tr.get("reason"), str) or not tr["reason"].strip():
            raise ValueError("lineage transition missing reason")
        if tr["reason"] != _expected_reason(diag):
            raise ValueError("lineage transition reason differs from diagnosis")
        if not isinstance(tr.get("recorded_at"), str) or not tr["recorded_at"].strip():
            raise ValueError("lineage transition missing timestamp")
        for head_field in ("parent_head", "child_head"):
            head = tr.get(head_field)
            if head is not None and (not isinstance(head, str) or not HEX40.fullmatch(head)):
                raise ValueError(f"invalid {head_field} in lineage.json")
        if diag.get("parent_head") is not None and tr.get("parent_head") != diag.get("parent_head"):
            raise ValueError("lineage transition parent_head differs from diagnosis")
        seen.add(child_key)
        prev_key = child_key
    if set(identities) != seen:
        raise ValueError("unreferenced identity present in lineage.json")
    if data.get("active_identity_sha256") != prev_key:
        raise ValueError("lineage active_identity_sha256 differs from chain tail")
    return RunLineage(
        root_key=root_key,
        active_key=prev_key,
        identities=identities,
        transitions=tuple(transitions),
        raw=data,
    )


def load_lineage(root: Path) -> RunLineage | None:
    """Load and strictly verify ``root/lineage.json`` against ``root/identity.json``."""
    root = Path(root)
    path = root / "lineage.json"
    if not path.exists() and not path.is_symlink():
        return None
    frozen_path = regular(root / "identity.json")
    lineage_path = regular(path)
    root_identity = json.loads(frozen_path.read_bytes())
    data = json.loads(lineage_path.read_bytes())
    return _validate_lineage_document(root, data, root_identity)


def active_identity_for_root(root: Path) -> tuple[dict, str, RunLineage | None]:
    """Return ``(active_identity, active_key, lineage_or_None)`` for a production root."""
    root = Path(root)
    lineage = load_lineage(root)
    if lineage is not None:
        return lineage.active_identity, lineage.active_key, lineage
    ident = json.loads(regular(root / "identity.json").read_bytes())
    return ident, digest(ident), None


def record_transition(
    root: Path,
    *,
    parent_identity: dict,
    child_identity: dict,
    prior_attempt: dict,
    diagnosis_path: Path,
    diagnosis: dict,
    parent_head: str | None = None,
    child_head: str | None = None,
    repo: Path | None = None,
) -> RunLineage:
    """Validate and atomically record an orchestration-upgrade transition in ``root/lineage.json``."""
    root = Path(root)
    if not isinstance(prior_attempt, dict) or not isinstance(diagnosis, dict):
        raise ValueError("orchestration lineage requires mapping attempt and diagnosis records")
    diag_raw = regular(diagnosis_path).read_bytes()
    if json.loads(diag_raw) != diagnosis:
        raise ValueError("diagnosis payload differs from diagnosis file")
    diag_sha = hashlib.sha256(diag_raw).hexdigest()
    parent_key = digest(parent_identity)
    child_key = digest(child_identity)
    failure_sha = digest(prior_attempt)
    check_compatible_identities(parent_identity, child_identity)
    check_diagnosis(prior_attempt, diagnosis, parent_key)
    if _head_serialization_upgrade(parent_identity["code"], child_identity["code"]):
        _verify_head_serialization_frontier(root, diagnosis, parent_key, prior_attempt)
    target = diagnosis.get("target_identity_sha256")
    if target is not None and target != child_key:
        raise ValueError("diagnosis target_identity_sha256 differs from upgraded producer identity")
    existing = load_lineage(root)
    if existing is None:
        root_identity = json.loads(regular(root / "identity.json").read_bytes())
        if digest(root_identity) != parent_key or root_identity != parent_identity:
            raise ValueError("parent identity differs from frozen identity.json")
        identities = {parent_key: deepcopy(parent_identity)}
        transitions = []
        root_key = parent_key
    else:
        if existing.active_key != parent_key or existing.active_identity != parent_identity:
            raise ValueError("parent identity differs from active lineage head")
        root_identity = existing.root_identity
        identities = deepcopy(existing.identities)
        transitions = deepcopy(list(existing.transitions))
        root_key = existing.root_key
    if child_key in identities:
        raise ValueError("refusing cyclic orchestration upgrade to an already-recorded identity")
    transition = dict(
        parent_identity_sha256=parent_key,
        parent_head=parent_head,
        child_identity_sha256=child_key,
        child_head=child_head,
        failure_sha256=failure_sha,
        diagnosis_sha256=diag_sha,
        diagnosis=deepcopy(diagnosis),
        reason=_expected_reason(diagnosis),
        recorded_at=_now_iso(),
    )
    identities[child_key] = deepcopy(child_identity)
    transitions.append(transition)
    document = dict(
        schema=SCHEMA,
        root_identity_sha256=root_key,
        active_identity_sha256=child_key,
        identities=identities,
        transitions=transitions,
    )
    # Strictly validate the complete candidate document before mutating any file on disk.
    _validate_lineage_document(
        root,
        document,
        root_identity,
        pending_attempts={failure_sha: prior_attempt},
        pending_diagnoses={diag_sha: diag_raw},
    )
    if parent_identity.get("gptqmodel") != child_identity.get("gptqmodel"):
        if repo is None:
            raise ValueError(
                f"repo checkout is required to verify committed {GPTQ_LOCK_FILE} across a GPTQModel fork upgrade"
            )
        _verify_committed_gptq_lock(repo, child_head, child_identity, label="child")
        _verify_committed_gptq_lock(repo, parent_head, parent_identity, label="parent")
    failure_archive = root / "failures" / f"{failure_sha}.json"
    if failure_archive.exists() or failure_archive.is_symlink():
        if json.loads(regular(failure_archive).read_bytes()) != prior_attempt:
            raise ValueError("existing archived predecessor attempt differs from failure_sha256")
    else:
        atomic_json(failure_archive, prior_attempt)
    diag_archive = root / "diagnoses" / f"{diag_sha}.json"
    if diag_archive.exists() or diag_archive.is_symlink():
        if regular(diag_archive).read_bytes() != diag_raw:
            raise ValueError("existing persisted diagnosis differs from diagnosis_sha256")
    else:
        _atomic_bytes(diag_archive, diag_raw)
    atomic_json(root / "lineage.json", document)
    return load_lineage(root)


def _find_qualified_ancestor(
    identities: list[dict],
    *,
    expected_sha: str,
    receipt_code_sha: str,
    current_code: dict,
    current_fork: dict,
    current_extension: dict,
) -> dict:
    """Locate the attested ancestor identity whose exact code/fork/extension produced the receipt."""
    for candidate in reversed(identities):
        if candidate.get("down_qualification_sha256") != expected_sha:
            continue
        if candidate.get("gptqmodel") != current_fork or candidate.get("extension") != current_extension:
            continue
        cand_code = candidate.get("code")
        if not isinstance(cand_code, dict):
            continue
        if down_qualification.digest(cand_code) != receipt_code_sha:
            continue
        _check_code_upgrade_only(cand_code, current_code, for_qualification=True)
        return candidate
    raise ValueError(
        "down qualification receipt does not bind upgraded code/fork/extension; "
        "re-run ergo.down_qualification"
    )


def validate_orchestration_upgrade_qualification(
    *,
    root: Path,
    resume_from_identity: str | None,
    receipt_path: Path,
    expected_sha: str,
    current_bound: dict,
    current_code: dict,
    current_fork: dict,
    current_extension: dict,
    norm_eps: float,
) -> str:
    """Allow reusing an attested ancestor's down-qualification receipt ONLY on orchestration-only upgrades.

    Supports both the initial ``--resume-from-identity`` transition and subsequent
    same-identity resumes of an already-recorded ``lineage.json``. If the GPTQModel
    fork, compiled extension, or any immutable numerical file changed, callers must
    provide a fresh down-qualification receipt bound to the upgraded code/binary.
    """
    root = Path(root)
    parent_identity, parent_key, existing_lineage = active_identity_for_root(root)
    if resume_from_identity is not None:
        if not isinstance(resume_from_identity, str) or not HEX64.fullmatch(resume_from_identity):
            raise ValueError("invalid --resume-from-identity digest")
        if parent_key != resume_from_identity:
            raise ValueError("requested --resume-from-identity differs from the active recorded identity")
        if expected_sha != parent_identity.get("down_qualification_sha256"):
            raise ValueError("down qualification receipt differs from both current binding and parent run")
        chain = (
            [existing_lineage.identities[k] for k in existing_lineage.ordered_keys]
            if existing_lineage is not None
            else [parent_identity]
        )
    else:
        if existing_lineage is None:
            raise ValueError("down qualification receipt differs from current binding")
        if (parent_identity.get("code") != current_code
                or parent_identity.get("gptqmodel") != current_fork
                or parent_identity.get("extension") != current_extension
                or parent_identity.get("down_qualification_sha256") != expected_sha):
            raise ValueError("current checkout differs from active lineage identity")
        chain = [existing_lineage.identities[k] for k in existing_lineage.ordered_keys]
    if current_fork != parent_identity.get("gptqmodel") or current_extension != parent_identity.get("extension"):
        raise ValueError(
            "down qualification receipt does not bind upgraded GPTQModel fork/extension; "
            "re-run ergo.down_qualification"
        )
    receipt = down_qualification.sealed_json(receipt_path, expected_sha)
    receipt_binding = receipt.get("binding")
    if not isinstance(receipt_binding, dict):
        raise ValueError("parent down qualification receipt missing binding")
    parent_rev = receipt_binding.get("producer_revision")
    parent_ext_sha = receipt_binding.get("extension_receipt_sha256")
    receipt_code_sha = receipt_binding.get("code_sha256")
    if (not isinstance(parent_rev, str) or not HEX40.fullmatch(parent_rev)
            or not isinstance(parent_ext_sha, str) or not HEX64.fullmatch(parent_ext_sha)
            or not isinstance(receipt_code_sha, str) or not HEX64.fullmatch(receipt_code_sha)):
        raise ValueError("parent down qualification receipt has invalid revision, code, or extension digest")
    ancestor = _find_qualified_ancestor(
        chain,
        expected_sha=expected_sha,
        receipt_code_sha=receipt_code_sha,
        current_code=current_code,
        current_fork=current_fork,
        current_extension=current_extension,
    )
    parent_bound = dict(
        current_bound,
        producer_revision=parent_rev,
        code_sha256=down_qualification.digest(ancestor["code"]),
        fork=ancestor["gptqmodel"],
        extension=ancestor["extension"],
        extension_receipt_sha256=parent_ext_sha,
    )
    return down_qualification.validate_receipt(receipt_path, expected_sha, parent_bound, norm_eps=norm_eps)


def block_writer_dirs(writers_root: Path, label: str, *, allow_lineage: bool = True) -> list[Path]:
    """Return ordered existing writer directories for one block (``label`` plus ``label.lineage-*``)."""
    writers_root = Path(writers_root)
    primary = writers_root / label
    dirs = []
    if primary.exists():
        if primary.is_symlink() or not primary.is_dir():
            raise ValueError(f"invalid writer directory for {label}")
        dirs.append(primary)
    continuations = []
    if writers_root.exists():
        prefix = label + ".lineage-"
        for entry in sorted(writers_root.iterdir()):
            if entry.name.startswith(prefix):
                match = LINEAGE_WRITER_RE.fullmatch(entry.name)
                if not allow_lineage or match is None or match.group("label") != label:
                    raise ValueError(f"unexpected lineage writer directory: {entry.name}")
                if entry.is_symlink() or not entry.is_dir():
                    raise ValueError(f"invalid lineage writer directory: {entry.name}")
                continuations.append(entry)
    if continuations and not dirs:
        raise ValueError(f"lineage continuation writer exists without primary writer for {label}")
    dirs.extend(continuations)
    return dirs


class ErgoStages(Stages):
    """StageStore that writes under the active identity and checksum-verifies predecessor stages."""

    def __init__(self, root, identity, *, predecessor_identities=()):
        super().__init__(root, identity)
        self.predecessor_identities = frozenset(predecessor_identities) - {identity}
        self._verified_predecessors: set[str] = set()

    def load(self, name, *, checksum=False):
        directory = self.directory(name)
        path = directory / "manifest.json"
        if not path.exists():
            return None
        manifest = json.loads(path.read_text())
        stage_identity = manifest.get("identity")
        if stage_identity == self.identity:
            return super().load(name, checksum=checksum)
        if stage_identity not in self.predecessor_identities or manifest.get("stage") != name:
            raise ValueError("phase identity differs")
        self._validate_entries(manifest["entries"])
        must_hash = checksum or (name not in self._verified_predecessors)
        for entry in manifest["entries"]:
            target = directory / entry["filename"]
            if target.is_symlink():
                raise ValueError("refuse symlink phase payload")
            verify_receipt(target, entry, checksum=must_hash)
        if must_hash:
            self._verified_predecessors.add(name)
        self._manifests[name] = manifest
        return manifest
