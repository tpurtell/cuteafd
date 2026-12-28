"""Contract tests for the amd64 MKL 2021.4.0 pin (#825) and dev-toolchain identity."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILES = (
    ROOT / "docker/Dockerfile.dev",
    ROOT / "docker/Dockerfile.release",
)
PINNED_MKL_PACKAGES = ("mkl", "mkl-devel", "mkl-include")
PINNED_MKL_VERSION = "2021.4.0"
EXPECTED_MKL_SPECS = tuple(f"{pkg}=={PINNED_MKL_VERSION}" for pkg in PINNED_MKL_PACKAGES)
DEV_TOOLCHAIN_SCRIPT = ROOT / "scripts/build/dev-toolchain.py"
PLACEMENT_TOOLCHAIN_LOCK = ROOT / "scripts/build/placement-toolchain.lock.json"


def _load_dev_toolchain():
    spec = importlib.util.spec_from_file_location("test_dev_toolchain_module", DEV_TOOLCHAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dockerfile_instructions(path: Path) -> list[tuple[str, str]]:
    """Return logical (INSTRUCTION, body) pairs with backslash continuations joined."""
    instructions: list[tuple[str, str]] = []
    buf: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            # BuildKit ignores comment lines inside a line continuation.
            continue
        continued = raw.rstrip().endswith("\\")
        piece = raw.rstrip()[:-1] if continued else raw
        buf.append(piece)
        if not continued:
            joined = " ".join(part.strip() for part in buf if part.strip())
            buf.clear()
            parts = joined.split(None, 1)
            if parts:
                instructions.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))
    assert not buf, f"{path.name}: unterminated line continuation"
    return instructions


def _strip_run_flags(run_body: str) -> str:
    """Strip leading BuildKit RUN flags (--mount=..., --network=..., etc.)."""
    rest = run_body.lstrip()
    while rest.startswith("--"):
        parts = rest.split(None, 1)
        rest = parts[1].lstrip() if len(parts) > 1 else ""
    return rest


def _find_mkl_pin_runs(path: Path) -> list[tuple[int, str]]:
    runs = []
    for idx, (op, body) in enumerate(_dockerfile_instructions(path)):
        if op != "RUN":
            continue
        cmd = _strip_run_flags(body)
        if re.search(r"(?<![A-Za-z0-9_-])mkl(?:-devel|-include)?(?:==|>=|<=|!=|~=|>|<|\b)", cmd):
            runs.append((idx, cmd))
    return runs


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.name)
def test_dockerfiles_pin_mkl_2021_4_0_and_never_bump_abi(dockerfile: Path):
    instructions = _dockerfile_instructions(dockerfile)
    mkl_runs = _find_mkl_pin_runs(dockerfile)
    assert len(mkl_runs) == 1, f"{dockerfile.name}: expected exactly one MKL pin RUN, got {len(mkl_runs)}"
    mkl_idx, cmd = mkl_runs[0]

    # Every MKL package specification anywhere in the instruction must be strictly ==2021.4.0.
    # mkl>=2022 ships libmkl_*.so.2 and breaks NGC PyTorch's libmkl_gnu_thread.so.1 DT_NEEDED.
    spec_matches = re.findall(
        r'"(mkl(?:-devel|-include)?[^"]*)"|\'(mkl(?:-devel|-include)?[^\']*)\'',
        cmd,
    )
    quoted_mkl = [a or b for a, b in spec_matches]
    install_specs = [token for token in quoted_mkl if any(op in token for op in ("==", ">=", "<=", "!=", "~=", ">", "<"))]
    assert install_specs == list(EXPECTED_MKL_SPECS), (
        f"{dockerfile.name}: MKL pin specs must be exactly {EXPECTED_MKL_SPECS}, got {install_specs}"
    )
    assert not re.search(r"\bmkl(?:-devel|-include)?\s*(?:>=|==|~=)\s*202[2-9]", cmd), (
        f"{dockerfile.name}: mkl>=2022 breaks .so.1 SONAME ABI"
    )
    assert "--no-deps" in cmd, f"{dockerfile.name}: MKL pin must pass --no-deps to preserve base intel-openmp/tbb"
    py_snippets = re.findall(r"python3\s+-c\s+'([^']+)'", cmd)
    assert len(py_snippets) == 1, f"{dockerfile.name}: MKL pin must run a python3 -c verification snippet"
    imported = {
        alias.name
        for node in ast.walk(ast.parse(py_snippets[0]))
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "torch" in imported, f"{dockerfile.name}: MKL pin verification must import torch (.so.1 ABI)"

    # Ordering: after uv installation and before global `uv pip check`.
    uv_install_indices = [
        i for i, (op, body) in enumerate(instructions)
        if op == "RUN" and "pip install" in body and "uv" in body and i != mkl_idx
    ]
    uv_check_indices = [
        i for i, (op, body) in enumerate(instructions)
        if op == "RUN" and "uv pip check" in body
    ]
    assert uv_install_indices and min(uv_install_indices) < mkl_idx, (
        f"{dockerfile.name}: MKL pin must run after uv is installed"
    )
    assert any(i > mkl_idx for i in uv_check_indices), (
        f"{dockerfile.name}: uv pip check must run after the MKL pin"
    )


@pytest.mark.parametrize("dockerfile", DOCKERFILES, ids=lambda p: p.name)
@pytest.mark.parametrize(
    "targetarch,fake_uname,expect_install,expect_ok",
    [
        ("amd64", "x86_64", True, True),
        ("arm64", "aarch64", False, True),
        ("", "x86_64", True, True),
        ("", "aarch64", False, True),
        ("arm64", "x86_64", False, True),
        ("riscv64", "riscv64", False, False),
    ],
)
def test_dockerfile_mkl_pin_arch_guard_behavior(
    dockerfile: Path,
    tmp_path: Path,
    targetarch: str,
    fake_uname: str,
    expect_install: bool,
    expect_ok: bool,
):
    """Execute the actual Dockerfile MKL pin RUN shell block with stubbed uv/python3/uname."""
    mkl_runs = _find_mkl_pin_runs(dockerfile)
    assert len(mkl_runs) == 1
    cmd = mkl_runs[0][1]

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log_path = tmp_path / "calls.jsonl"

    for tool in ("uv", "python3"):
        stub = fake_bin / tool
        stub.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['CALL_LOG'], 'a', encoding='utf-8') as f:\n"
            f"    f.write(json.dumps([{tool!r}, sys.argv[1:]]) + '\\n')\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

    uname_stub = fake_bin / "uname"
    uname_stub.write_text(
        f"#!/bin/sh\necho {shlex.quote(fake_uname)}\n",
        encoding="utf-8",
    )
    uname_stub.chmod(0o755)

    env = {
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "CALL_LOG": str(log_path),
        "TARGETARCH": targetarch,
    }
    res = subprocess.run(["/bin/sh", "-ec", cmd], env=env, capture_output=True, text=True, timeout=30)

    calls = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        if log_path.exists()
        else []
    )
    if not expect_ok:
        assert res.returncode != 0, f"expected non-zero exit for TARGETARCH={targetarch!r}"
        assert calls == []
        return

    assert res.returncode == 0, f"{dockerfile.name} failed for TARGETARCH={targetarch!r}: {res.stderr}"
    if not expect_install:
        assert calls == [], f"{dockerfile.name} must not install MKL on {targetarch or fake_uname}: {calls}"
        return

    assert len(calls) == 2, f"expected [uv, python3] calls, got {calls}"
    assert calls[0] == [
        "uv",
        [
            "pip",
            "install",
            "--system",
            "--break-system-packages",
            "--no-deps",
            *EXPECTED_MKL_SPECS,
        ],
    ]
    assert calls[1][0] == "python3"
    assert calls[1][1][0] == "-c"
    assert "import" in calls[1][1][1] and "torch" in calls[1][1][1] and PINNED_MKL_VERSION in calls[1][1][1]


def test_dev_toolchain_tracks_dockerfile_dev_and_matches_lock(tmp_path: Path):
    mod = _load_dev_toolchain()
    current = mod.identity(ROOT)
    assert re.fullmatch(r"[0-9a-f]{16}", current), f"invalid toolchain hash: {current!r}"

    cli_out = subprocess.check_output([sys.executable, str(DEV_TOOLCHAIN_SCRIPT)], text=True).strip()
    assert cli_out == current

    for arch in ("amd64", "arm64"):
        digest = mod.BASE_DIGESTS[arch]
        assert re.fullmatch(r"[0-9a-f]{64}", digest), (arch, digest)
        arch_out = subprocess.check_output([sys.executable, str(DEV_TOOLCHAIN_SCRIPT), arch], text=True).strip()
        assert arch_out == mod.BASE + digest

    # Copy all INPUTS into tmp_path and verify Dockerfile.dev mutation changes tc-<hash>.
    for rel in mod.INPUTS:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    assert mod.identity(tmp_path) == current

    df = tmp_path / "docker/Dockerfile.dev"
    df.write_bytes(df.read_bytes() + b"\n# synthetic toolchain sensitivity probe\n")
    assert mod.identity(tmp_path) != current

    # Keep placement-toolchain.lock.json in lockstep with Dockerfile.dev and dev-toolchain.py.
    lock = json.loads(PLACEMENT_TOOLCHAIN_LOCK.read_text(encoding="utf-8"))
    assert lock["source"]["dev_toolchain"] == current
    expected_df_sha = hashlib.sha256((ROOT / "docker/Dockerfile.dev").read_bytes()).hexdigest()
    assert lock["source"]["inputs_sha256"]["docker/Dockerfile.dev"] == expected_df_sha
