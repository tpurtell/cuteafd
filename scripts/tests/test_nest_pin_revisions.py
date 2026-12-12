"""scripts/nest/pin_revisions.py: pin extraction and refs/keep writing on a fake HF hub."""
from __future__ import annotations

import importlib.util
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("pin_revisions", REPO / "scripts/nest/pin_revisions.py")
pins = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pins  # dataclasses resolve annotations through sys.modules
SPEC.loader.exec_module(pins)

SHA_A = "a" * 39 + "1"
SHA_B = "b" * 39 + "2"
SHA_C = "c" * 39 + "3"
SHA_D = "d" * 39 + "4"
SHA_E = "e" * 39 + "5"
SHA_F = "f" * 39 + "6"


def snapshot(hub: Path, repo: str, sha: str, *, kind: str = "models", state: str = "complete") -> Path:
    directory = hub / f"{kind}--{repo.replace('/', '--')}"
    snap = directory / "snapshots" / sha
    snap.mkdir(parents=True)
    (directory / "blobs").mkdir(exist_ok=True)
    if state == "empty":
        return snap
    blob = directory / "blobs" / f"blob-{sha[:6]}"
    blob.write_text("{}")
    (snap / "config.json").symlink_to(os.path.relpath(blob, snap))
    if state == "broken":
        (snap / "model.safetensors").symlink_to("../../blobs/never-restored")
    return snap


def write_tree(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def run(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out):
        code = pins.main(argv)
    return code, out.getvalue()


@pytest.fixture
def tree(tmp_path):
    root = write_tree(tmp_path / "checkout", {
        "examples/configs/a.config": f"# a config\nMODEL_ID=org/model-a\nMODEL_REVISION={SHA_A}\n"
                                     f"SPECULATOR_MODEL_ID=org/drafter\nSPECULATOR_MODEL_REVISION={SHA_B}  # pinned\n",
        "examples/configs/b.config": f"MODEL_ID=org/broken\nMODEL_REVISION={SHA_C}\n",
        "examples/configs/c.config": f"MODEL_ID=org/empty\nMODEL_REVISION={SHA_D}\n",
        "examples/configs/d.config": f"MODEL_ID=org/gone\nMODEL_REVISION={SHA_E}\n",
    })
    hub = tmp_path / "hub"
    snapshot(hub, "org/model-a", SHA_A)
    snapshot(hub, "org/drafter", SHA_B)
    snapshot(hub, "org/broken", SHA_C, state="broken")
    snapshot(hub, "org/empty", SHA_D, state="empty")
    return root, hub


def keep_refs(hub: Path) -> dict[str, bytes]:
    return {str(path.relative_to(hub)): path.read_bytes() for path in hub.glob("*/refs/keep/*")}


def test_check_reports_unnamed_and_apply_writes_exact_pins(tree):
    root, hub = tree
    code, out = run(["--check", "--root", str(root), "--hub", str(hub)])
    assert code == 1
    assert "pinned + unnamed (complete snapshot, no ref): 2" in out
    assert "snapshot incomplete (skipped): 2" in out
    assert f"org/gone@{SHA_E}" in out and "missing from nest: 1" in out

    code, out = run(["--apply", "--root", str(root), "--hub", str(hub)])
    assert code == 0
    assert keep_refs(hub) == {
        f"models--org--model-a/refs/keep/cuteafd-{SHA_A[:8]}": SHA_A.encode(),
        f"models--org--drafter/refs/keep/cuteafd-{SHA_B[:8]}": SHA_B.encode(),
    }  # full sha, no trailing newline; nothing for the incomplete or missing snapshots
    assert not (hub / "models--org--broken/refs").exists()
    assert not (hub / "models--org--empty/refs").exists()
    assert not (hub / "models--org--gone").exists()


def test_apply_is_idempotent(tree):
    root, hub = tree
    run(["--apply", "--root", str(root), "--hub", str(hub)])
    first = keep_refs(hub)
    code, out = run(["--apply", "--root", str(root), "--hub", str(hub)])
    assert code == 0 and "wrote" not in out
    assert keep_refs(hub) == first
    code, out = run(["--check", "--root", str(root), "--hub", str(hub)])
    assert "pinned + unnamed (complete snapshot, no ref): 0" in out
    assert code == 1  # the incomplete snapshots stay unnamed until they are restored


def test_any_ref_naming_the_sha_counts(tmp_path):
    root = write_tree(tmp_path / "checkout", {
        "examples/configs/a.config": f"MODEL_ID=org/a\nMODEL_REVISION={SHA_A}\n",
        "examples/configs/b.config": f"MODEL_ID=org/b\nMODEL_REVISION={SHA_B}\n"})
    hub = tmp_path / "hub"
    snapshot(hub, "org/a", SHA_A)
    snapshot(hub, "org/b", SHA_B)
    (hub / "models--org--a/refs").mkdir()
    (hub / "models--org--a/refs" / SHA_A[:7]).write_text(SHA_A)
    (hub / "models--org--b/refs/keep").mkdir(parents=True)
    (hub / "models--org--b/refs/keep/someone-else").write_text(SHA_B + "\n")
    code, out = run(["--check", "--root", str(root), "--hub", str(hub)])
    assert code == 0 and "pinned + named: 2" in out


def test_named_by_main_only_is_unpinned_and_apply_pins_it(tmp_path):
    root = write_tree(tmp_path / "checkout", {
        "examples/configs/a.config": f"MODEL_ID=org/a\nMODEL_REVISION={SHA_A}\n",
        "examples/configs/b.config": f"MODEL_ID=org/b\nMODEL_REVISION={SHA_B}\n"})
    hub = tmp_path / "hub"
    snapshot(hub, "org/a", SHA_A)
    snapshot(hub, "org/b", SHA_B, state="broken")
    for repo, sha in (("a", SHA_A), ("b", SHA_B)):
        (hub / f"models--org--{repo}/refs").mkdir()
        (hub / f"models--org--{repo}/refs/main").write_text(sha)
    code, out = run(["--check", "--root", str(root), "--hub", str(hub)])
    assert code == 1
    assert "named by refs/main only (unpinned): 1" in out and f"org/a@{SHA_A}  [main]" in out
    assert "snapshot incomplete (skipped): 1" in out  # main naming a broken snapshot gets no pin either

    code, out = run(["--apply", "--root", str(root), "--hub", str(hub)])
    assert code == 0
    assert keep_refs(hub) == {f"models--org--a/refs/keep/cuteafd-{SHA_A[:8]}": SHA_A.encode()}
    assert (hub / "models--org--a/refs/main").read_text() == SHA_A
    code, out = run(["--check", "--root", str(root), "--hub", str(hub)])
    assert "named by refs/main only (unpinned): 0" in out and "pinned + named: 1" in out


def test_never_overwrites_a_conflicting_pin(tree):
    root, hub = tree
    keep = hub / "models--org--model-a/refs/keep"
    keep.mkdir(parents=True)
    (keep / f"cuteafd-{SHA_A[:8]}").write_text(SHA_F)
    code, _ = run(["--apply", "--root", str(root), "--hub", str(hub)])
    assert code == 1
    assert (keep / f"cuteafd-{SHA_A[:8]}").read_text() == SHA_F


def test_write_pin_refuses_incomplete_and_missing(tree):
    _, hub = tree
    for repo, sha in (("org/broken", SHA_C), ("org/empty", SHA_D), ("org/gone", SHA_E)):
        with pytest.raises(ValueError):
            pins.write_pin(hub, pins.Pin(repo, "model", sha))
    assert keep_refs(hub) == {}


def test_extraction_from_sample_sources(tmp_path):
    root = write_tree(tmp_path / "checkout", {
        "rust/crates/demo/src/lib.rs": f'''
pub const REPOSITORY: &str = "org/fidelity";
pub const REVISION: &str = "{SHA_A}";
pub const FAM_REVISION: &str = "{SHA_B}";
const FAM_ROOT: &str = "org/fam-root";
const FAM_ROOT_REVISION: &str = "{SHA_C}";
const FAM_UPSTREAM: &str = "{SHA_D}";
const DRAFT: &str = "org/drafter";
const DRAFT_REVISION: &str = "{SHA_E}";
/// org/commented-repo, immutable published revision.
const CORE_REVISION: &str = "{"1" * 40}";
fn pick(model: &str) -> Option<&str> {{
    if model == "org/default-drafter" {{
        return Some("{"2" * 40}");
    }}
    None
}}
#[cfg(test)]
mod tests {{
    const FAKE_REVISION: &str = "{"3" * 40}";
}}
''',
        "rust/crates/demo/src/tests.rs": f'const X_REVISION: &str = "{"4" * 40}";\n',
        "quantization/panel.py": f'P = PanelPin("org/panel", "{"5" * 40}", "{"6" * 64}", ())\n'
                                 f'SOURCE_REPO = "org/source"\nSOURCE_REVISION = (\n    "{"7" * 40}"\n)\n'
                                 f'TRANSFORMERS_REVISION = "{"8" * 40}"\n',
        "python/reference/families/fam/reference-lock.json":
            f'{{"checkpoint": "org/locked", "snapshot_revision": "{"9" * 40}", "transformers_revision": "{"0" * 40}"}}',
        "scripts/bench/kits/gate/matrix.json": f'[{{"MODEL_ID": "org/kit", "MODEL_REVISION": "{SHA_F}"}}]',
        "docs/quant-reproduction-pins.md": f'''Panels: v1 = `org/panel-v1@{"ab" * 20}`,
v2 = `...-v2@{"cd" * 20}`

## Table

| # | HF repo@revision | x | source |
|---|---|---|---|
| 1 | org/live-quant@{"ef" * 20} | x | org/base@1234abcd |
| 2 | org/retired-quant@{"fe" * 20} (not in cache) | x | x |

## Per-row notes

- org/notes@{"dc" * 20}
''',
    })
    hub = tmp_path / "hub"
    snapshot(hub, "org/base", "1234abcd" + "0" * 32)
    found = {(ref.repo, ref.revision) for ref in pins.collect(root)}
    assert {
        ("org/fidelity", SHA_A), ("org/fidelity", SHA_B), ("org/fam-root", SHA_C), ("org/drafter", SHA_E),
        ("org/commented-repo", "1" * 40), ("org/default-drafter", "2" * 40), ("org/panel", "5" * 40),
        ("org/source", "7" * 40), ("org/locked", "9" * 40), ("org/kit", SHA_F),
        ("org/panel-v1", "ab" * 20), ("org/panel-v2", "cd" * 20), ("org/live-quant", "ef" * 20),
        ("org/base", "1234abcd"),
    } <= found
    revisions = {revision for _, revision in found}
    for absent in (SHA_D, "3" * 40, "4" * 40, "8" * 40, "0" * 40, "fe" * 20, "dc" * 20):
        assert absent not in revisions

    resolved = {(pin.repo, pin.revision): pin for pin in pins.resolve(pins.collect(root), hub)}
    assert resolved[("org/base", "1234abcd" + "0" * 32)].state == "unnamed"  # short sha resolved by snapshot name
    assert resolved[("org/fidelity", SHA_A)].state == "missing"


def test_every_example_config_revision_is_collected():
    """New config pins come with the check: each MODEL_REVISION/SPECULATOR_MODEL_REVISION is extracted."""
    expected = set()
    for path in sorted((REPO / "examples/configs").glob("*.config")):
        values = dict(line.split("=", 1) for line in path.read_text().splitlines()
                      if "=" in line and not line.lstrip().startswith("#"))
        values = {key.strip(): value.split("#")[0].strip() for key, value in values.items()}
        for prefix in ("MODEL_", "SPECULATOR_MODEL_"):
            if values.get(prefix + "REVISION"):
                expected.add((values[prefix + "ID"], values[prefix + "REVISION"]))
    assert expected
    found = {(ref.repo, ref.revision) for path in (REPO / "examples/configs").glob("*.config")
             for ref in pins.from_config(path, REPO)}
    assert expected <= found


def test_dataset_revision_is_distinct_from_model_provenance(tmp_path):
    source = tmp_path / "fidelity_dataset.rs"
    source.write_text(f'''
pub const REPOSITORY: &str = "org/fidelity";
pub const FAM_REVISION: &str = "{SHA_A}";
pub(crate) const FAM_ROOT: &str = "org/base";
const FAM_SCORING_SOURCE_REVISION: &str = "{SHA_B}";
const FAM_TARGET_ROOT_REVISION: &str = "{SHA_C}";
''')
    refs = pins.from_code(source, tmp_path)
    assert [(ref.repo, ref.revision) for ref in refs] == [
        ("org/fidelity", SHA_A), ("org/base", SHA_B), ("org/base", SHA_C),
    ]


def test_graph_eager_comment_does_not_invent_repo(tmp_path):
    source = tmp_path / "planner.rs"
    source.write_text(f'// strict graph/eager parity and matched speed pair.\nconst SNAPSHOT: &str = "{SHA_A}";')
    hub = tmp_path / "hub"
    snapshot(hub, "org/actual", SHA_A)
    found = pins.identify(pins.from_code(source, tmp_path), hub)
    assert [(p.repo, p.revision) for p in found] == [("org/actual", SHA_A)]


def test_missing_commented_pin_still_reported(tmp_path):
    source = tmp_path / "planner.rs"
    source.write_text(f'// Measured against org/absent yesterday.\nconst SNAPSHOT: &str = "{SHA_A}";')
    found = pins.resolve(pins.from_code(source, tmp_path), tmp_path / "hub")
    assert [(p.repo, p.state) for p in found] == [("org/absent", "missing")]
