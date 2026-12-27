#!/usr/bin/env python3
"""Shared WIP family scopes for cards and direct config builds."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

SPEC = importlib.util.spec_from_file_location('checkpoint_family', Path(__file__).with_name('checkpoint-family.py'))
checkpoint_family = importlib.util.module_from_spec(SPEC)
if SPEC is not None and SPEC.loader is not None and Path(SPEC.origin).is_file():
    SPEC.loader.exec_module(checkpoint_family)
# The launcher's default checkpoint when a config names none (release-common.sh).
_SPARK_PACKAGES_PATH = Path(__file__).resolve().parents[2] / 'python/tools/lib/spark_packages.py'
if _SPARK_PACKAGES_PATH.is_file():
    SPARK_SPEC = importlib.util.spec_from_file_location('wip_spark_packages', _SPARK_PACKAGES_PATH)
    spark_packages = importlib.util.module_from_spec(SPARK_SPEC)
    SPARK_SPEC.loader.exec_module(spark_packages)
    native_spark_artifacts = spark_packages.native_spark_artifacts
else:
    spark_packages = None
    native_spark_artifacts = None

DEFAULT_MODEL_ID = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
# Official V4.1 releases, for builds whose checkpoint metadata is not local.
V41_EXL3_RELEASES = (
    'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw',
    'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000',
)
V41_RELEASES = ('deepseek-ai/DeepSeek-V4.1-Flash', 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
                'deepseek-ai/DeepSeek-V4.1-Flash-1214', *V41_EXL3_RELEASES)
LFM3_RELEASES = ('LiquidAI/LFM3-1.7B-NVFP4',)
# Official and draft Ergo checkpoints, for offline scope derivation without local config.json.
ERGO_RELEASES = ('Amazon-FMR/Ergo', 'wrldsuksgo2mars/Ergo-EXL3-K4-MC')
# Official Qwen4-35B-A3B releases, for offline scope derivation without local config.json.
QWEN4_MOE_RELEASES = ('Qwen/Qwen4-35B-A3B-FP8', 'wrldsuksgo2mars/Qwen4-35B-A3B-MUL1-K4-MC')
QWEN4_MOE_RELEASE_BITS = {
    'wrldsuksgo2mars/Qwen4-35B-A3B-MUL1-K4-MC': 4,
}
MUSE_GLIMMER_RELEASES = (
    'meta-models/Muse-Glimmer-1.5-30B',
    'wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6',
)
PROGRAM_SWITCHES = dict(deepseek_v4='DSV4', glm5='GLM', glm54='GLM54', glm5_flash='GLMF', mimo_v2='MIMO', qwen4='QWEN4',
                        qwen4_moe='QWEN4_MOE', qwen3_5='QWEN_DENSE', step5='STEP5', kimi_k3='KIMIK3',
                        muse_spark='MUSE', muse_glimmer='MUSE_GLIMMER', mistral_large4='ML4', minimax_m3='MINIMAX',
                        inkling2='INKLING2', inkling2_mini='INKLING2_MINI', hy4_flash='HY4F', hy4='HY4',
                        ernie55_flash='ERNIE55F', lfm3='LFM3', ling3='LING3', ling33='LING33', ergo='ERGO',
                        nemochonk='NEMOCHONK')
# Families whose bundled vision tower runs the shared BF16 attention exports
# (native/shared/cuda/vision_runtime.cu shared-runtime towers, including PE and
# independent still towers). MiMo's ABI-1 tower and V4.1's own tower need none.
VISION_ATTENTION_FAMILIES = {'qwen4', 'qwen4_moe', 'glm5_flash', 'glm54', 'muse_spark', 'muse_glimmer', 'mistral_large4',
                             'minimax_m3', 'kimi_k3', 'inkling2', 'inkling2_mini', 'step5', 'hy4_flash', 'hy4',
                             'ling33', 'nemochonk'}
NATIVE_FAMILY_TOKENS = {'deepseek', 'glm', 'glmf', 'mimo', 'mimof', 'mimop', 'qwen', 'qwen4', 'step', 'step5'}
NATIVE_FP8_SLUGS = {
    'deepseek-v4-flash', 'deepseek-v4-flash-0731', 'deepseek-v4-pro',
    'deepseek-v4.1-flash', 'deepseek-v4.1-flash-1017', 'deepseek-v4.1-flash-1214',
    'glm-5.3', 'glm-5.3-flash',
    'mimo-v2.6-flash', 'mimo-v2.6-flash-mopd', 'mimo-v2.6-pro', 'mimo-v2.6-pro-mopd',
    'step-5-preview', 'ling-3.3-flash',
}


def require_mapping(family):
    if family not in ('deepseek_v41', 'hy4_flash') and family not in PROGRAM_SWITCHES:
        raise ValueError(f'no WIP AOT scope mapping for {family}')


_REPO_ID_RE = re.compile(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z')
_HEX_REV_RE = re.compile(r'[0-9a-f]{40,64}\Z')
_HUB_REMOTE_MAIN_CODE = """
import os, re, sys
from huggingface_hub import HfApi
model = sys.argv[1]
endpoint = os.environ.get("HF_ENDPOINT") or None
info = HfApi(endpoint=endpoint).model_info(model, revision="main")
exact = str(getattr(info, "sha", "") or "").strip()
if not re.fullmatch(r"[0-9a-f]{40,64}", exact):
    raise SystemExit(f"unresolvable commit SHA for {model}@main")
print(exact)
"""
_HUB_INDEX_DOWNLOAD_CODE = """
import os, pathlib, sys
from huggingface_hub import hf_hub_download
model, exact, hub = sys.argv[1], sys.argv[2], sys.argv[3]
endpoint = os.environ.get("HF_ENDPOINT") or None
print(pathlib.Path(hf_hub_download(
    repo_id=model, filename="model.safetensors.index.json",
    repo_type="model", revision=exact, cache_dir=hub,
    local_files_only=False, endpoint=endpoint,
)))
"""


def _is_hf_offline() -> bool:
    return str(os.environ.get('HF_HUB_OFFLINE', '')).strip().lower() in ('1', 'true', 'yes', 'on')


def resolve_hf_home(explicit_hf_home: str | Path | None = None) -> Path:
    if explicit_hf_home is not None and str(explicit_hf_home).strip():
        return Path(str(explicit_hf_home).strip()).expanduser()
    ns_raw = os.environ.get('CUTEAFD_NAMESPACE_ROOT')
    if ns_raw is not None and ns_raw.strip():
        ns_hf = Path(ns_raw.strip()).expanduser().resolve() / 'hf-home'
        if ns_hf.is_dir():
            return ns_hf
    hf_raw = os.environ.get('HF_HOME')
    if hf_raw is not None and hf_raw.strip():
        return Path(hf_raw.strip()).expanduser()
    default_ns = Path(ns_raw.strip() if ns_raw is not None and ns_raw.strip() else '/mnt/sparknest').expanduser().resolve() / 'hf-home'
    if default_ns.is_dir():
        return default_ns
    return (Path.home() / '.cache/huggingface').expanduser()


def _validate_revision_token(revision: str, source: str) -> str:
    rev = revision.strip()
    if (not rev or '/' in rev or '\\' in rev or rev in ('.', '..')
            or Path(rev).parts != (rev,)):
        raise ValueError(f'{source} contains invalid revision {revision!r}')
    return rev


class HubPythonError(ValueError):
    """A configured interpreter cannot run."""


def _hub_helper_python() -> Path | None:
    # Called only when the current interpreter lacks the Hub dependency.
    for setting, suffix in (('CUTEAFD_TEST_PYTHON', ''), ('CUTEAFD_GATE_VENV', '/bin/python')):
        if value := os.environ.get(setting):
            candidate = Path(value + suffix).expanduser()
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
            raise HubPythonError(f'{setting} is set, but its Python is not a file that can be run')
    # Anchor linked worktrees to the common checkout, including peer worktrees
    # outside peerswarm.state. Explicit cache roots still win in cache_root().
    repo = Path(__file__).resolve().parents[2]
    common = repo
    if (repo / '.git').exists():
        try:
            git = subprocess.run(
                ['git', '-C', str(repo), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                text=True, capture_output=True, timeout=10,
            )
            if git.returncode == 0 and git.stdout.strip():
                common = Path(git.stdout.strip()).resolve().parent
        except (OSError, subprocess.TimeoutExpired):
            pass
    paths_spec = importlib.util.spec_from_file_location('wip_cuteafd_paths', Path(__file__).with_name('cuteafd_paths.py'))
    paths = importlib.util.module_from_spec(paths_spec)
    paths_spec.loader.exec_module(paths)
    candidates = [paths.cache_root(common) / 'gate-venv/bin/python']
    # Legacy checkout venvs remain usable, but both main and linked checkouts
    # choose the common checkout's venv. A private HOME must not reach a real one.
    if common.is_relative_to(Path.home().resolve()):
        candidates.append(common / '.venv/bin/python')
    return next((path for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)



def _resolve_remote_main_sha(model: str) -> str:
    if not _REPO_ID_RE.fullmatch(model) or '..' in model:
        raise ValueError(f'invalid Hugging Face model id {model!r}')
    if _is_hf_offline():
        raise ValueError(f'no local refs/main for {model} and HF_HUB_OFFLINE is enabled')
    try:
        from huggingface_hub import HfApi
    except ModuleNotFoundError as import_err:
        helper = _hub_helper_python()
        if helper is None:
            raise ValueError(f"ModuleNotFoundError: {import_err}") from import_err
        proc = subprocess.run(
            [str(helper), '-c', _HUB_REMOTE_MAIN_CODE, model],
            text=True, capture_output=True, timeout=120,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ['hub main resolution failed']
            raise ValueError(detail[0])
        return proc.stdout.strip()
    try:
        endpoint = os.environ.get('HF_ENDPOINT') or None
        info = HfApi(endpoint=endpoint).model_info(model, revision='main')
        exact = str(getattr(info, 'sha', '') or '').strip()
        if not _HEX_REV_RE.fullmatch(exact):
            raise ValueError(f'could not resolve exact 40..64-hex commit revision for {model}@main')
        return exact
    except Exception as error:
        raise ValueError(str(error)) from error


def resolve_model_revision(
    model: str,
    explicit_revision: str = '',
    *,
    hf_home: str | Path | None = None,
    allow_remote: bool = True,
) -> tuple[str, str]:
    """Shared launcher/scope revision resolver: explicit MODEL_REVISION -> local refs/main -> remote main."""
    explicit = str(explicit_revision or '').strip()
    if explicit:
        return _validate_revision_token(explicit, 'MODEL_REVISION'), 'explicit'
    resolved_hf = resolve_hf_home(hf_home)
    if resolved_hf.exists() and not resolved_hf.is_dir():
        raise ValueError(f'HF_HOME={resolved_hf} is not a writable cache directory')
    root = resolved_hf / 'hub' / ('models--' + model.replace('/', '--'))
    ref_path = root / 'refs/main'
    if os.path.lexists(ref_path):
        if os.path.islink(ref_path) and not ref_path.exists():
            raise ValueError(f'Hugging Face main ref {ref_path} is a dangling symlink')
        if not ref_path.is_file():
            raise ValueError(f'Hugging Face main ref {ref_path} is not a regular file')
        return _validate_revision_token(ref_path.read_text(), f'Hugging Face main ref {ref_path}'), 'local_ref'
    if not allow_remote:
        raise ValueError(f'{model} has no local refs/main under {root}')
    return _resolve_remote_main_sha(model), 'remote_main'


def checkpoint_snapshot(values, default_model=DEFAULT_MODEL_ID):
    model = values.get('MODEL_ID', values.get('MODEL', default_model))
    if not model:
        return None
    direct = Path(model).expanduser()
    if direct.is_dir():
        return direct
    hf_home = resolve_hf_home()
    if hf_home.exists() and not hf_home.is_dir():
        return None
    root = hf_home / 'hub' / ('models--' + model.replace('/', '--'))
    try:
        revision, _ = resolve_model_revision(
            model, values.get('MODEL_REVISION', ''), hf_home=hf_home, allow_remote=not _is_hf_offline(),
        )
    except HubPythonError:
        raise
    except (OSError, ValueError):
        return None
    path = root / 'snapshots' / revision
    return path if revision and path.is_dir() else None


def checkpoint_config(values, default_model=DEFAULT_MODEL_ID):
    snapshot = checkpoint_snapshot(values, default_model=default_model)
    if snapshot is None:
        return None
    for name in ('config.json', 'params.json'):
        path = snapshot / name
        if path.is_file():
            return json.loads(path.read_text())
    return None


def _local_checkpoint_config(values):
    """Read local config.json/params.json without ever performing a remote Hub lookup."""
    model = values.get('MODEL_ID', values.get('MODEL', ''))
    if not model:
        return None
    direct = Path(model).expanduser()
    if direct.is_dir():
        snapshot = direct
    else:
        hf_home = resolve_hf_home()
        if hf_home.exists() and not hf_home.is_dir():
            return None
        try:
            revision, _ = resolve_model_revision(
                model, values.get('MODEL_REVISION', ''), hf_home=hf_home, allow_remote=False,
            )
        except (OSError, ValueError):
            return None
        snapshot = hf_home / 'hub' / ('models--' + model.replace('/', '--')) / 'snapshots' / revision
        if not revision or not snapshot.is_dir():
            return None
    for name in ('config.json', 'params.json'):
        path = snapshot / name
        if path.is_file():
            return json.loads(path.read_text())
    return None


def is_routed_tensor(name):
    if '.experts.' not in name:
        return False
    expert, sep, rest = name.split('.experts.', 1)[1].partition('.')
    return bool(sep and rest) and expert.isdigit()


def _download_checkpoint_index_at_sha(model: str, exact_sha: str, hub: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as import_err:
        helper = _hub_helper_python()
        if helper is None:
            raise ValueError(f"ModuleNotFoundError: {import_err}") from import_err
        proc = subprocess.run(
            [str(helper), '-c', _HUB_INDEX_DOWNLOAD_CODE, model, exact_sha, str(hub)],
            text=True, capture_output=True, timeout=120,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ['hub index download failed']
            raise ValueError(detail[0])
        return Path(proc.stdout.strip())

    try:
        endpoint = os.environ.get('HF_ENDPOINT') or None
        return Path(hf_hub_download(
            repo_id=model,
            filename='model.safetensors.index.json',
            repo_type='model',
            revision=exact_sha,
            cache_dir=str(hub),
            local_files_only=False,
            endpoint=endpoint,
        ))
    except Exception as error:
        raise ValueError(str(error)) from error


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def _read_safetensors_header_names(path: Path) -> list[str]:
    try:
        with open(path, 'rb') as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f'truncated safetensors header prefix in {path}')
            header_len = int.from_bytes(prefix, 'little')
            if header_len <= 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                raise ValueError(f'invalid safetensors header length {header_len} in {path}')
            raw_header = handle.read(header_len)
            if len(raw_header) != header_len:
                raise ValueError(f'truncated safetensors header body in {path}')
        header = json.loads(raw_header.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f'invalid model.safetensors header in {path}: {error}') from error
    if not isinstance(header, dict):
        raise ValueError(f'safetensors header in {path} is not a JSON object')
    names = []
    for key, meta in header.items():
        if key == '__metadata__':
            continue
        if not isinstance(key, str) or not isinstance(meta, dict):
            raise ValueError(f'invalid safetensors tensor header {key!r} in {path}')
        names.append(key)
    if not names:
        raise ValueError(f'safetensors header in {path} has no tensors')
    return names


def _single_file_safetensors_in_snapshot(snapshot: Path) -> Path | None:
    single = snapshot / 'model.safetensors'
    if not single.is_file():
        return None
    if any(snapshot.glob('model-*-of-*.safetensors')):
        return None
    return single


def resolve_checkpoint_index(family, values) -> Path:
    model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
    if not model:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} (missing MODEL_ID): '
                         'checkpoint model.safetensors.index.json is missing')
    direct = Path(model).expanduser()
    if direct.is_dir():
        index_path = direct / 'model.safetensors.index.json'
        if not index_path.is_file():
            raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                             'checkpoint model.safetensors.index.json is missing')
        return index_path
    hf_home = resolve_hf_home()
    if hf_home.exists() and not hf_home.is_dir():
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'HF_HOME={hf_home} is not a writable cache directory')
    try:
        revision, rev_source = resolve_model_revision(
            model, values.get('MODEL_REVISION', ''), hf_home=hf_home, allow_remote=True,
        )
    except (OSError, ValueError) as error:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'checkpoint model.safetensors.index.json is missing: {error}') from error
    hub = hf_home / 'hub'
    root = hub / ('models--' + model.replace('/', '--'))
    local_index = root / 'snapshots' / revision / 'model.safetensors.index.json'
    if local_index.is_file():
        return local_index
    if not _REPO_ID_RE.fullmatch(model) or '..' in model:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         'checkpoint model.safetensors.index.json is missing')
    if not _HEX_REV_RE.fullmatch(revision):
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'exact 40..64-hex commit revision required to fetch missing index, '
                         f'got {revision!r} from {rev_source}')
    if _is_hf_offline():
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         'checkpoint model.safetensors.index.json is missing in offline cache')
    try:
        fetched = _download_checkpoint_index_at_sha(model, revision, hub)
    except (OSError, ValueError) as error:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'could not fetch exact checkpoint model.safetensors.index.json: {error}') from error
    if not fetched.is_file():
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         'checkpoint model.safetensors.index.json is missing')
    return fetched


def _read_index_tensor_names(family, model, index_path: Path) -> list[str]:
    try:
        weight_map = json.loads(index_path.read_text()).get('weight_map')
    except (OSError, ValueError, AttributeError) as error:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'invalid model.safetensors.index.json: {error}') from error
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         'checkpoint model.safetensors.index.json has no weight_map')
    return [name for name in weight_map if isinstance(name, str)]


def resolve_checkpoint_tensor_names(family, values) -> tuple[Path, list[str]]:
    model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
    if not model:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} (missing MODEL_ID): '
                         'checkpoint model.safetensors.index.json is missing')
    direct = Path(model).expanduser()
    if direct.is_dir():
        index_path = direct / 'model.safetensors.index.json'
        if index_path.is_file():
            return index_path, _read_index_tensor_names(family, model, index_path)
        single = _single_file_safetensors_in_snapshot(direct)
        if single is not None:
            try:
                return single, _read_safetensors_header_names(single)
            except ValueError as error:
                raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): {error}') from error
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         'checkpoint model.safetensors.index.json is missing')
    hf_home = resolve_hf_home()
    if hf_home.exists() and not hf_home.is_dir():
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'HF_HOME={hf_home} is not a writable cache directory')
    try:
        revision, _ = resolve_model_revision(
            model, values.get('MODEL_REVISION', ''), hf_home=hf_home, allow_remote=False,
        )
    except (OSError, ValueError):
        revision = ''
    if revision:
        snap = hf_home / 'hub' / ('models--' + model.replace('/', '--')) / 'snapshots' / revision
        local_index = snap / 'model.safetensors.index.json'
        if local_index.is_file():
            return local_index, _read_index_tensor_names(family, model, local_index)
        single = _single_file_safetensors_in_snapshot(snap)
        if single is not None:
            try:
                return single, _read_safetensors_header_names(single)
            except ValueError as error:
                raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): {error}') from error
    index_path = resolve_checkpoint_index(family, values)
    return index_path, _read_index_tensor_names(family, model, index_path)


def exl3_codebook_suffix(family, values):
    if 'EXPERT_CODEBOOK' in values:
        raise ValueError(f'EXPERT_CODEBOOK override is not supported for {family}; '
                         'EXL3 codebook is derived from checkpoint tensor inventory')
    model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
    source_path, tensor_names = resolve_checkpoint_tensor_names(family, values)
    trellis_stems, mcg_stems, mul1_stems, unknown_markers = set(), set(), set(), set()
    for name in tensor_names:
        if not isinstance(name, str) or not is_routed_tensor(name):
            continue
        # ERNIE's bundled dSpark has its own routed weights. E2 scopes only
        # the target backbone, never model.mtp.* or its codebook inventory.
        if family == 'ernie55_flash' and not re.match(r'^model\.layers\.\d+\.block_sparse_moe\.experts\.\d+\.', name):
            continue
        stem, sep, suffix = name.rpartition('.')
        if not sep:
            continue
        if suffix == 'trellis':
            trellis_stems.add(stem)
        elif suffix == 'mcg':
            mcg_stems.add(stem)
        elif suffix == 'mul1':
            mul1_stems.add(stem)
        elif suffix in ('3inst', 'fitq', 'fitq_srow'):
            unknown_markers.add(name)
    if unknown_markers:
        raise ValueError(f'unsupported routed EXL3 codebook marker in {source_path}: {sorted(unknown_markers)[0]}')
    present = [name for name, stems in (('.mcg', mcg_stems), ('.mul1', mul1_stems)) if stems]
    if len(present) > 1:
        raise ValueError(f'mixed routed EXL3 codebooks ({" and ".join(present)}) in {source_path}')
    if not present:
        raise ValueError(f'cannot derive WIP AOT EXL3 codebook for {family} ({model}): '
                         f'{source_path} has no routed .mcg or .mul1 markers')
    if not trellis_stems or trellis_stems != (mcg_stems | mul1_stems):
        raise ValueError(f'incomplete routed EXL3 codebook markers in {source_path}')
    return {'.mcg': '', '.mul1': '-mul1'}[present[0]]


def _safetensors_metadata(path: Path) -> dict:
    with path.open('rb') as handle:
        size = struct.unpack('<Q', handle.read(8))[0]
        if size > 64 * 1024 * 1024:
            raise ValueError(f'oversized safetensors header: {path}')
        header = json.loads(handle.read(size))
    meta = header.get('__metadata__')
    return meta if isinstance(meta, dict) else {}


def _is_native_kimi_exlr8_v4(snapshot: Path) -> bool:
    experts = snapshot / 'experts'
    if not experts.is_dir():
        return False
    probe = experts / 'exlr8-layer-001.index.safetensors'
    if not probe.is_file():
        candidates = sorted(experts.glob('exlr8-layer-*.index.safetensors'))
        if not candidates:
            return False
        probe = candidates[0]
    meta = _safetensors_metadata(probe)
    return (meta.get('format') == 'exlr8-v4'
            and meta.get('scheme') == 'exlr8-trellis-v4'
            and meta.get('model') == 'KimiK31ForConditionalGeneration')


def kimi_pmul_scope(values):
    """Select the routed build input from native EXLR8 v4 or MC-bound Kimi PMUL metadata."""
    snapshot = checkpoint_snapshot(values)
    selected_manifest = (values.get('EXLR8_MANIFEST') or '').strip()
    if snapshot is None:
        if not selected_manifest:
            return False
        if not re.fullmatch(r'[A-Za-z0-9_-]+', selected_manifest):
            raise ValueError('EXLR8_MANIFEST must be a published name, not a path')
        if (values.get('CORE_VIEW') or 'original') != 'original':
            raise ValueError('native EXLR8 v4 Kimi requires CORE_VIEW=original')
        return True
    manifest_path = snapshot / 'cuteafd-mc.json'
    if _is_native_kimi_exlr8_v4(snapshot):
        if manifest_path.is_file():
            raise ValueError('native EXLR8 v4 Kimi cannot also carry cuteafd-mc.json')
        if not selected_manifest or not re.fullmatch(r'[A-Za-z0-9_-]+', selected_manifest):
            raise ValueError('native EXLR8 v4 Kimi requires EXLR8_MANIFEST=<name>')
        if (values.get('CORE_VIEW') or 'original') != 'original':
            raise ValueError('native EXLR8 v4 Kimi requires CORE_VIEW=original')
        v4_path = snapshot / 'manifests' / f'exlr8-manifest-{selected_manifest}.json'
        if not v4_path.is_file():
            raise ValueError(f'missing EXLR8 v4 manifest: {v4_path.name}')
        v4 = json.loads(v4_path.read_bytes())
        requires = v4.get('requires') if isinstance(v4, dict) else None
        if (not isinstance(v4, dict) or v4.get('format') != 'exlr8-v4-manifest'
                or v4.get('name') != selected_manifest or v4.get('version') != '1'
                or not isinstance(requires, dict)
                or requires.get('trellis') != ['k1p5 pmul1x-f16', 'k2 pmul1x-f16']):
            raise ValueError(f'invalid EXLR8 v4 Kimi manifest: {v4_path.name}')
        return True
    def declarations(config):
        return [parent['quantization_config'] for parent in (config, config.get('text_config') or {})
                if 'quantization_config' in parent]
    def marked(q):
        if not isinstance(q, dict):
            return False
        r = q.get('routed_experts')
        return (q.get('checkpoint_format') == 'exlr8-v4' or q.get('format') == 'exlr8-v4'
                or isinstance(r, dict) and (r.get('format') == 'exlr8-v4'
                    or r.get('codebook') == 'pmul1x-f16' or r.get('width') == 'k1p5'))
    original = checkpoint_config(values) or {}
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
    feature = 'exlr8-pmul1x-f16-k1p5' in manifest.get('required_features', [])
    declared = any(marked(q) for q in declarations(original))
    if not feature and not declared:
        if selected_manifest:
            raise ValueError('EXLR8_MANIFEST requires a native EXLR8 v4 Kimi checkpoint')
        return False
    if not feature or not declared or values.get('EXLR8_MANIFEST'):
        raise ValueError('Kimi PMUL requires its MC feature and typed EXLR8-v4 config without a v2 manifest')
    from mc_manifest import view_fingerprint
    if manifest['required_features'] != ['exlr8-pmul1x-f16-k1p5']:
        raise ValueError('unsupported required feature in Kimi PMUL MC')
    view = values.get('CORE_VIEW') or 'original'
    stored = 'original' if view == 'fp8-compact' else view
    configs = {'original': 'config.json', 'k6-compact': 'config.k6.json', 'k8-compact': 'config.k8.json'}
    variants = {v['name']: v for v in manifest['variants']}
    for selected in dict.fromkeys(('original', stored)):
        if selected not in configs or selected not in variants:
            raise ValueError('unknown Kimi PMUL core view')
        name = configs[selected]
        variant = variants[selected]
        raw = (snapshot / name).read_bytes()
        digests = variant.get('metadata_sha256', {})
        if (variant.get('config') != name or hashlib.sha256(raw).hexdigest() != digests.get(name)
                or variant.get('fingerprint') != view_fingerprint(selected, manifest['shared_inventory_sha256'], digests)):
            raise ValueError('Kimi PMUL MC config digest mismatch')
        qs = declarations(json.loads(raw))
        if not qs:
            raise ValueError('missing Kimi PMUL routed codec')
        for q in qs:
            routed = q.get('routed_experts', {}) if isinstance(q, dict) else {}
            # HF expects integer generic bits, so the published hybrid omits that field.
            # Its required routed_experts.bits owns the width. A supplied generic width must agree.
            if (not isinstance(routed, dict) or not isinstance(q, dict) or
                    q.get('quant_method') != 'exlr8' or q.get('format') != 'exlr8-v4' or
                    q.get('checkpoint_format') != 'exlr8-v4' or ('bits' in q and q['bits'] != 1.5) or
                    routed.get('format') != 'exlr8-v4' or routed.get('bits') != 1.5 or
                    routed.get('width') != 'k1p5' or routed.get('codebook') != 'pmul1x-f16' or
                    routed.get('layout') != 'native-unit' or routed.get('tensor_namespace') !=
                    'language_model.model.layers.{layer}.block_sparse_moe.experts.exlr8.'):
                raise ValueError('invalid Kimi PMUL routed codec declaration')
    return True


_FITQ2_MANIFEST = 'fitq_manifest.json'
_FITQ2_TILE_ORDER = 'input_major'
_FITQ2_ROTATION = 128
_FITQ2_FAMILIES = frozenset({'glm5_flash', 'glm54', 'qwen4_moe', 'nemochonk', 'hy4_flash', 'ling33'})
_FITQ2_DENSE_FAMILIES = frozenset({'muse_glimmer'})
# The families whose loader binds the FITQ 2.0 slot packages (#1053, #1106).
# Each with a geometry of its packages, which has the family's slot classes (both NemoChonk sizes and both activations of Ling-3.3 have the same).
_FITQ2_SLOT_GEOMETRIES = {'glm5_flash': 'glmf', 'glm54': 'glm', 'qwen4_moe': 'qwen4moe', 'nemochonk': 'nemochonk_nano',
                          'hy4_flash': 'hy4f', 'ling33': 'ling33_unclamped'}
# The families whose loader binds slot packages only, also for one or two codes.
_FITQ2_SLOT_ONLY_FAMILIES = frozenset({'glm54', 'hy4_flash', 'ling33'})
# Stock fitq v2.0.1 Forms::decoded patterns for Ling-3.3-flash (#1404, T4 #1394 / T9 #1401):
# 9 kv_a matrices (plain8 rot_in=128 rot_out=64) + 111 vision matrices (fq6 rot_out=1).
_LING33_KVA_RE = re.compile(r'^model\.layers\.\d+\.attention\.kv_a_proj_with_mqa\.weight\Z')
_LING33_VISION_DECODED_RE = re.compile(
    r'^(?:model\.visual\.pos_embed\.weight'
    r'|model\.visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])\.weight'
    r'|linear_proj\.[02]\.weight)\Z'
)
# Families whose core linears may have a code that the build adds on request; without one it has fq6 and plain8.
_FITQ2_DENSE_CODE_FAMILIES = {'glm5_flash': 'GLM 5.3 Flash', 'glm54': 'GLM-5.4', 'hy4_flash': 'Hy4-flash',
                              'ling33': 'Ling-3.3-flash', 'qwen4_moe': 'Qwen4 MoE', 'nemochonk': 'NemoChonk',
                              'muse_glimmer': 'Muse-Glimmer'}
_FITQ2_DENSE_CODES_KEY = 'CUTEAFD_WIP_FITQ_DENSE_CODES'
# The engine takes Hy4-flash vision from another checkpoint, so its records need no program here.
_HY4F_VISION_PREFIX = 'vit.'
_FITQ2_NAME_KEYS = frozenset({'embedding', 'experts', 'head', 'layers'})
_FITQ2_ROUTED_MARKERS = {
    'fq0p5': 20050,
    'fq0p75': 20075,
    'fq1': 20100,
    'fq1p25': 20125,
    'fq1p5': 20150,
    'fq1p75': 20175,
    'fq2': 2020,
    'fq2p5': 10325,
    'fq3': 2030,
    'fq3p5': 10235,
    'fq4': 4,
    'fq4p5': 10345,
    'fq5': 1035,
    'fq5p5': 10355,
    'fq6': 1046,
}
# Mirror placement's FITQ_UNIFORM_PAIRS by manifest code. Pair order is
# the export ABI, even when only the second tier is populated. Low codes and fq5p5 use slots.
_FITQ2_UNIFORM_PAIRS = {
    _FITQ2_ROUTED_MARKERS[code]: (_FITQ2_ROUTED_MARKERS[first], _FITQ2_ROUTED_MARKERS[second])
    for code, first, second in (
        ('fq2', 'fq2', 'fq3'),
        ('fq3', 'fq2', 'fq3'),
        ('fq4', 'fq4', 'fq6'),
        ('fq6', 'fq4', 'fq6'),
        ('fq2p5', 'fq2p5', 'fq3'),
        ('fq3p5', 'fq3p5', 'fq4'),
        ('fq4p5', 'fq4', 'fq4p5'),
        ('fq5', 'fq4', 'fq5'),
    )
}


def _unique_json_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate JSON key {key!r}')
        out[key] = value
    return out


def _load_fitq_aot_registry():
    spec = importlib.util.spec_from_file_location('wip_fitq_aot', _SPARK_PACKAGES_PATH.with_name('_fitq_aot.py'))
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    return registry


def _is_fitq2_quant_dict(quant) -> bool:
    return isinstance(quant, dict) and str(quant.get('quant_method') or '').strip().lower() == 'fitq'


def _validate_fitq2_config(config) -> dict | None:
    """Validate a native FITQ 2.0 quantization_config block, or return None if not FITQ 2.0."""
    if not isinstance(config, dict):
        return None
    top = config.get('quantization_config')
    text = config.get('text_config')
    nested = text.get('quantization_config') if isinstance(text, dict) else None
    if not _is_fitq2_quant_dict(top) and not _is_fitq2_quant_dict(nested):
        return None
    if not isinstance(top, dict) or top.get('quant_method') != 'fitq':
        raise ValueError(
            'FITQ 2.0 checkpoint requires top-level quantization_config with quant_method="fitq"'
        )
    version = top.get('version')
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f'FITQ 2.0 quantization_config requires non-empty string version, got {version!r}')
    if top.get('tile_order') != _FITQ2_TILE_ORDER:
        raise ValueError(
            f'FITQ 2.0 quantization_config requires tile_order={_FITQ2_TILE_ORDER!r}, '
            f'got {top.get("tile_order")!r}'
        )
    if top.get('manifest') != _FITQ2_MANIFEST:
        raise ValueError(
            f'FITQ 2.0 quantization_config requires manifest={_FITQ2_MANIFEST!r}, '
            f'got {top.get("manifest")!r}'
        )
    if nested is not None:
        if not isinstance(nested, dict):
            raise ValueError('conflicting FITQ 2.0 text_config.quantization_config: expected object')
        for field in ('quant_method', 'tile_order', 'manifest'):
            if nested.get(field) != top.get(field):
                raise ValueError(
                    f'conflicting FITQ 2.0 text_config.quantization_config.{field}: '
                    f'{nested.get(field)!r} != {top.get(field)!r}'
                )
        if 'version' in nested and nested.get('version') != version:
            raise ValueError(
                f'conflicting FITQ 2.0 text_config.quantization_config.version: '
                f'{nested.get("version")!r} != {version!r}'
            )
    return top


def _backbone_layer_count(config: dict) -> int | None:
    text = config.get('text_config') if isinstance(config.get('text_config'), dict) else config
    raw = text.get('num_hidden_layers')
    if raw is None:
        raw = config.get('n_layers')
    if raw is None:
        return None
    if type(raw) is not int or raw <= 0:
        raise ValueError(f'invalid FITQ 2.0 backbone layer count {raw!r}')
    return raw


def _layer_index_of(name: str) -> int | None:
    tail = None
    if name.startswith('layers.'):
        tail = name[len('layers.'):]
    elif '.layers.' in name:
        tail = name.split('.layers.', 1)[1]
    if tail is None:
        return None
    first = tail.split('.', 1)[0]
    return int(first) if first.isdigit() else None


def _is_mtp_tensor(name: str, backbone_layers: int | None) -> bool:
    if (name.startswith(('mtp.', 'mtp_dspark.', 'mtp_layers.', 'model.dfly_layers.'))
            or '.mtp.' in name):
        return True
    if backbone_layers is not None:
        layer = _layer_index_of(name)
        if layer is not None and layer >= backbone_layers:
            return True
    return False


def config_quant_format(config):
    if _validate_fitq2_config(config) is not None:
        return 'fitq'
    quant = config.get('quantization_config') or (config.get('text_config') or {}).get('quantization_config')
    if not isinstance(quant, dict) or not quant:
        mistral_quant = config.get('quantization')
        if isinstance(mistral_quant, dict) and str(mistral_quant.get('qformat_weight') or '').strip().lower() == 'mxfp4':
            return 'fp8'
        return None
    for key in ('quant_method', 'method', 'format', 'checkpoint_format'):
        value = str(quant.get(key, '')).strip().lower()
        if value in ('exl3', 'tr3'):
            return 'exl3'
    method = str(quant.get('quant_method') or quant.get('method') or '').strip().lower()
    algo = str(quant.get('moe_quant_algo') or quant.get('quant_algo') or '').strip().lower()
    store = str(quant.get('store_dtype') or '').strip().lower()
    if method in ('nvfp4', 'modelopt') or algo == 'nvfp4':
        return 'nvfp4'
    if method in ('fp8', 'mxfp8', 'mxfp4', 'bf16', 'compressed-tensors') or algo in ('fp8', 'mxfp4') or store in ('fp8', 'mxfp4', 'bf16'):
        return 'fp8'
    raise ValueError(f'unsupported checkpoint quantization_config: {quant}')


def model_id_format(model):
    found = spark_packages.checkpoint_expert_format(model)
    if found is not None:
        return found
    slug = model.strip().rsplit('/', 1)[-1].lower()
    tokens = set(re.split(r'[^a-z0-9.]+', slug)) - {''}
    if 'fitq2' in tokens:
        return 'fitq'
    if tokens & {'exl3', 'tr3', 'fitqp'} or 'exl3' in slug:
        return 'exl3'
    if 'nvfp4' in tokens or 'nvfp4' in slug:
        return 'nvfp4'
    if tokens & ({'fp8', 'mxfp4', 'bf16'} | NATIVE_FAMILY_TOKENS) or slug in NATIVE_FP8_SLUGS:
        return 'fp8'
    return None


def qwen4_moe_exl3_bits(values):
    """Routed width a Qwen4 MoE MC checkpoint declares (`quantization_config.bits`):
    4 (#610), or 2/3 from the K2/K3 pass (#619). Without local config.json, uses the
    recorded width for known releases and fails closed for unknown checkpoints."""
    config = checkpoint_config(values, default_model='')
    if config is not None:
        quant = config.get('quantization_config') or (config.get('text_config') or {}).get('quantization_config') or {}
        if 'bits' in quant:
            bits = quant['bits']
        else:
            bits = 4
    else:
        model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
        if model not in QWEN4_MOE_RELEASE_BITS:
            raise ValueError(
                f'cannot derive Qwen4 MoE EXL3 width for {model or "missing MODEL_ID"}: '
                'checkpoint config.json is missing; download its metadata')
        bits = QWEN4_MOE_RELEASE_BITS[model]
    if bits not in (2, 3, 4):
        raise ValueError(f'Qwen4 MoE MC EXL3 experts are K2, K3 or K4, not bits={bits!r}')
    return bits


def _load_fitq2_manifest_container(manifest_path: Path, *, require_tile_order: bool) -> dict:
    """Load and validate the shared FITQ 2.0 manifest container header and required_features."""
    if os.path.islink(manifest_path) and not manifest_path.exists():
        raise ValueError(f'FITQ 2.0 manifest {manifest_path} is a dangling symlink')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'), object_pairs_hook=_unique_json_object)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f'invalid FITQ 2.0 manifest {manifest_path}: {error}') from error
    if not isinstance(manifest, dict):
        raise ValueError(f'invalid FITQ 2.0 manifest {manifest_path}: expected JSON object')
    if (manifest.get('format') != 'FITQ'
            or type(manifest.get('version')) is not int or manifest.get('version') != 2
            or (require_tile_order and manifest.get('tile_order') != _FITQ2_TILE_ORDER)):
        raise ValueError(
            f'unsupported FITQ manifest container (invalid FITQ 2.0 manifest header) in {manifest_path}: '
            f'format={manifest.get("format")!r} version={manifest.get("version")!r} '
            f'tile_order={manifest.get("tile_order")!r}'
        )
    meta = manifest.get('meta')
    if not isinstance(meta, dict):
        raise ValueError(f'invalid FITQ 2.0 manifest {manifest_path}: missing meta object')
    req_features = meta.get('required_features')
    if req_features is not None and (not isinstance(req_features, list) or len(req_features) > 0):
        raise ValueError(f'unsupported FITQ required_features in {manifest_path}: {req_features!r}')
    return manifest


def _check_dense_code(family, manifest_path, name, code, dense_codes):
    if not isinstance(code, str) or code not in _FITQ2_ROUTED_MARKERS:
        raise ValueError(f'unsupported FITQ 2.0 core linear code {code!r} for {name} in {manifest_path}')
    if code not in dense_codes:
        raise ValueError(f'{_FITQ2_DENSE_CODE_FAMILIES[family]} core linear {name} in {manifest_path} has '
                         f'code {code!r}, which needs {_FITQ2_DENSE_CODES_KEY} to name it')


def _validate_dense_fitq2(family, values):
    config = checkpoint_config(values, default_model='')
    if config is None or _validate_fitq2_config(config) is None:
        return
    snapshot = checkpoint_snapshot(values, default_model='')
    if snapshot is not None:
        manifest_path = snapshot / _FITQ2_MANIFEST
        if manifest_path.is_file() or manifest_path.is_symlink():
            manifest = _load_fitq2_manifest_container(manifest_path, require_tile_order=False)
            dense_codes = {'fq6', *os.environ.get(_FITQ2_DENSE_CODES_KEY, '').split(';')}
            tensors = manifest.get('tensors', {})
            if not isinstance(tensors, dict):
                raise ValueError(f'invalid FITQ 2.0 manifest {manifest_path}: expected tensors map')
            for name, record in tensors.items():
                if isinstance(record, dict) and record.get('kind') == 'packed':
                    _check_dense_code(family, manifest_path, name, record.get('code'), dense_codes)


def fitq2_native_scopes(family, values) -> tuple[str, str | None]:
    """Return independent target and optional RTX draft package suffixes."""
    if family not in _FITQ2_FAMILIES:
        raise ValueError(
            f'FITQ 2.0 checkpoints run on GLM 5.3 Flash, GLM-5.4, Qwen4 MoE, NemoChonk, Hy4-flash and Ling-3.3-flash only, not {family}'
        )
    if 'EXPERT_CODEBOOK' in values:
        raise ValueError(
            f'EXPERT_CODEBOOK override is not supported for {family}; '
            'FITQ 2.0 routed codes are derived from fitq_manifest.json'
        )
    core_view = str(values.get('CORE_VIEW') or '').strip()
    if core_view and core_view != 'original':
        raise ValueError(
            f'FITQ 2.0 checkpoint for {family} has no MC views; '
            f'CORE_VIEW={core_view!r} is unsupported (use original or omit CORE_VIEW)'
        )
    if str(values.get('EXLR8_MANIFEST') or '').strip():
        raise ValueError(f'FITQ 2.0 checkpoint for {family} cannot also set EXLR8_MANIFEST')
    model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
    snapshot = checkpoint_snapshot(values, default_model='')
    if snapshot is None:
        raise ValueError(
            f'cannot derive FITQ 2.0 WIP AOT scope for {family} ({model or "missing MODEL_ID"}): '
            'checkpoint snapshot with config.json and fitq_manifest.json is missing'
        )
    if os.path.lexists(snapshot / 'cuteafd-mc.json'):
        raise ValueError(f'FITQ 2.0 checkpoint {snapshot} cannot also carry cuteafd-mc.json')
    config = checkpoint_config(values, default_model='')
    if config is None:
        raise ValueError(
            f'cannot derive FITQ 2.0 WIP AOT scope for {family} ({model or snapshot}): '
            'checkpoint config.json is missing'
        )
    if _validate_fitq2_config(config) is None:
        raise ValueError(
            f'FITQ 2.0 scope derivation requires quant_method="fitq" in {snapshot / "config.json"}'
        )
    backbone_layers = _backbone_layer_count(config)
    manifest_path = snapshot / _FITQ2_MANIFEST
    if os.path.islink(manifest_path) and not manifest_path.exists():
        raise ValueError(f'FITQ 2.0 manifest {manifest_path} is a dangling symlink')
    if not manifest_path.is_file():
        raise ValueError(
            f'cannot derive FITQ 2.0 WIP AOT scope for {family} ({model or snapshot}): '
            f'checkpoint {_FITQ2_MANIFEST} is missing'
        )
    manifest = _load_fitq2_manifest_container(manifest_path, require_tile_order=True)
    meta = manifest['meta']
    if not isinstance(meta.get('snapshot'), str) or not meta['snapshot'].strip():
        raise ValueError(f'invalid FITQ 2.0 manifest {manifest_path}: missing meta.snapshot')
    if 'partial' not in meta or meta['partial'] is not None or meta.get('trim') is not None:
        raise ValueError(f'partial or trimmed FITQ 2.0 checkpoint in {manifest_path} is unsupported')
    if 'sizes' in meta or 'stats' in meta:
        raise ValueError(f'forbidden sizes/stats metadata in FITQ 2.0 manifest {manifest_path}')
    if 'a8_block_size' in meta and meta['a8_block_size'] is not None:
        a8 = meta['a8_block_size']
        if type(a8) is not int or a8 < 16 or (a8 & (a8 - 1)) != 0:
            raise ValueError(f'invalid a8_block_size {a8!r} in FITQ 2.0 manifest {manifest_path}')
    names = meta.get('names')
    if (not isinstance(names, dict) or set(names) != _FITQ2_NAME_KEYS
            or any(not isinstance(names[k], str) or not names[k] for k in _FITQ2_NAME_KEYS)):
        raise ValueError(f'invalid meta.names in FITQ 2.0 manifest {manifest_path}')
    tensors = manifest.get('tensors')
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError(f'invalid FITQ 2.0 manifest {manifest_path}: missing or empty tensors map')

    # DenseRank::mtp binds a single NextN bank after the GLM Flash backbone.
    text = config.get('text_config') or config
    draft_prefix = None
    if family == 'glm5_flash' and backbone_layers and text.get('num_nextn_predict_layers') == 1:
        draft_prefix = f'model.language_model.layers.{backbone_layers}.mlp.experts.'
    registry = _load_fitq_aot_registry()
    dense_codes = {'fq6', *os.environ.get(_FITQ2_DENSE_CODES_KEY, '').split(';')}
    draft_codes: dict[str, set[str]] = {}
    layer_codes: dict[str, set[str]] = {}
    for name, record in tensors.items():
        if not isinstance(name, str) or not name or not isinstance(record, dict):
            raise ValueError(f'invalid tensor record {name!r} in FITQ 2.0 manifest {manifest_path}')
        kind = record.get('kind')
        draft = draft_prefix is not None and name.startswith(draft_prefix)
        if kind == 'signs':
            continue
        # NemoChonk binds the drafter's dense projections from this same bank.
        # Keep its routed MTP experts out of trunk package selection.
        routed = is_routed_tensor(name)
        dense_mtp = family == 'nemochonk' and name.startswith('mtp_layers.') and not routed
        if not draft and not dense_mtp and _is_mtp_tensor(name, backbone_layers):
            continue
        if family == 'hy4_flash' and name.startswith(_HY4F_VISION_PREFIX):
            continue
        # Stock fitq v2.0.1 Forms::decoded tensors for Ling-3.3-flash (#1404):
        # kv_a (plain8 rot_in=128 rot_out=64) and all 111 vision matrices (fq6 rot_in in {16,128} rot_out=1).
        if family == 'ling33' and not routed and kind in ('packed', 'plain8'):
            if _LING33_KVA_RE.match(name):
                shape = record.get('shape')
                if (kind != 'plain8' or record.get('rot_in') != _FITQ2_ROTATION or record.get('rot_out') != 64
                        or not isinstance(shape, list) or len(shape) != 2
                        or any(type(d) is not int or d <= 0 for d in shape)
                        or shape[0] % 64 != 0 or shape[1] % _FITQ2_ROTATION != 0):
                    raise ValueError(
                        f'Ling-3.3-flash decoded kv_a {name} in {manifest_path} requires plain8 '
                        f'rot_in={_FITQ2_ROTATION} rot_out=64 with [64*, 128*] shape, got {record!r}'
                    )
                parts = record.get('parts')
                if (not isinstance(parts, dict)
                        or any(not isinstance(parts.get(k), str) or not parts[k] for k in ('u8', 's_row', 'out_signs'))):
                    raise ValueError(f'Ling-3.3-flash decoded kv_a {name} in {manifest_path} is missing required parts')
                continue
            if _LING33_VISION_DECODED_RE.match(name):
                shape = record.get('shape')
                rot_in = record.get('rot_in')
                expected_rot_in = 16 if name.endswith('mlp.linear_fc2.weight') else _FITQ2_ROTATION
                if (rot_in != expected_rot_in or record.get('rot_out') != 1
                        or not isinstance(shape, list) or len(shape) != 2
                        or any(type(d) is not int or d <= 0 for d in shape)
                        or shape[0] % 16 != 0 or shape[1] % rot_in != 0):
                    raise ValueError(
                        f'Ling-3.3-flash decoded vision matrix {name} in {manifest_path} requires '
                        f'rot_in={expected_rot_in} rot_out=1, got ({rot_in!r}, {record.get("rot_out")!r}) shape={shape!r}'
                    )
                parts = record.get('parts')
                req = ('streams' if kind == 'packed' else 'u8', 's_row')
                if not isinstance(parts, dict) or any(not isinstance(parts.get(k), str) or not parts[k] for k in req):
                    raise ValueError(f'Ling-3.3-flash decoded vision matrix {name} in {manifest_path} is missing required parts {req}')
                if kind == 'packed' and record.get('tile_order') != _FITQ2_TILE_ORDER:
                    raise ValueError(
                        f'Ling-3.3-flash decoded vision matrix {name} in {manifest_path} requires tile_order={_FITQ2_TILE_ORDER!r}'
                    )
                continue
        # These loaders decode input-only rotated heads to BF16 at load time.
        plain_output = (family in ('hy4_flash', 'glm5_flash', 'ling33') and name == names['head']
                        and record.get('rot_out') == 1)
        if kind in ('packed', 'plain8'):
            shape = record.get('shape')
            if (not isinstance(shape, list) or len(shape) != 2
                    or any(type(d) is not int or d <= 0 or d % _FITQ2_ROTATION != 0 for d in shape)):
                raise ValueError(
                    f'FITQ 2.0 linear {name} in {manifest_path} requires 2D shape multiples of '
                    f'{_FITQ2_ROTATION}, got {shape!r}'
                )
            if record.get('rot_in') != _FITQ2_ROTATION or (
                    record.get('rot_out') != _FITQ2_ROTATION and not plain_output):
                raise ValueError(
                    f'FITQ 2.0 linear {name} in {manifest_path} requires '
                    f'rot_in=rot_out={_FITQ2_ROTATION}, '
                    f'got ({record.get("rot_in")!r}, {record.get("rot_out")!r})'
                )
            parts = record.get('parts')
            req_parts = ('streams' if kind == 'packed' else 'u8', 's_row', *(() if plain_output else ('out_signs',)))
            if (not isinstance(parts, dict)
                    or any(not isinstance(parts.get(k), str) or not parts[k] for k in req_parts)):
                raise ValueError(
                    f'FITQ 2.0 linear {name} in {manifest_path} is missing required parts {req_parts}'
                )
            if kind == 'packed':
                if record.get('tile_order') != _FITQ2_TILE_ORDER:
                    raise ValueError(
                        f'FITQ 2.0 linear {name} in {manifest_path} requires tile_order={_FITQ2_TILE_ORDER!r}, '
                        f'got {record.get("tile_order")!r}'
                    )
                code = record.get('code')
                if not isinstance(code, str) or not code:
                    raise ValueError(f'FITQ 2.0 packed linear {name} in {manifest_path} is missing code')
                if family in _FITQ2_DENSE_CODE_FAMILIES and not routed:
                    if family == 'qwen4_moe' and code != 'fq6' and code not in registry.QWEN4_MOE_EXTRA_DENSE_CODES:
                        raise ValueError(f'unsupported Qwen4 MoE core linear code {code!r} for {name} in {manifest_path}')
                    _check_dense_code(family, manifest_path, name, code, dense_codes)
        if not routed:
            continue
        if kind != 'packed':
            raise ValueError(
                f'FITQ 2.0 routed expert {name} in {manifest_path} must have kind="packed", got {kind!r}'
            )
        bank = draft_codes if draft else layer_codes
        bank.setdefault(name.split('.experts.')[0], set()).add(record['code'])

    target = _fitq2_bank_scope(family, manifest_path, layer_codes, registry)
    draft_scope = _fitq2_bank_scope(family, manifest_path, draft_codes, registry) if draft_codes else None
    return target, draft_scope


def _fitq2_bank_scope(family, manifest_path, layer_codes, registry) -> str:
    routed_codes = set().union(*layer_codes.values())
    if not routed_codes:
        raise ValueError(f'FITQ 2.0 manifest {manifest_path} has no active backbone routed experts')
    unknown = sorted(code for code in routed_codes if code not in _FITQ2_ROUTED_MARKERS)
    if unknown:
        raise ValueError(f'unsupported FITQ 2.0 routed expert code(s) {unknown} in {manifest_path}')
    if family == 'glm54' and routed_codes & {'fq5', 'fq5p5'}:
        raise ValueError(f'FITQ 2.0 manifest {manifest_path} has routed experts in {sorted(routed_codes & {"fq5", "fq5p5"})}, '
                         "and GLM-5.4's experts run in INT8 only, which has no decode for fq5 and fq5p5")
    markers = {_FITQ2_ROUTED_MARKERS[code] for code in routed_codes}
    # As fitq2_routed_abi in cuteafd-loader-placement: a pair package serves every layer, or the slot package of
    # the smallest class that holds every code does (#1053). Some families never take a pair.
    pairs = [_FITQ2_UNIFORM_PAIRS[code] for code in markers if code in _FITQ2_UNIFORM_PAIRS] if len(markers) == 1 else [
        pair for pair in registry.FITQ_NATIVE_TAGS if set(pair) == markers]
    if family in _FITQ2_SLOT_ONLY_FAMILIES:
        pairs = []
    if pairs:
        tag = registry.FITQ_NATIVE_TAGS[pairs[0]]
    else:
        crowded = sorted(layer for layer, codes in layer_codes.items() if len(codes) > 4)
        if crowded:
            raise ValueError(f'FITQ 2.0 manifest {manifest_path} uses more than 4 routed codes in {crowded[0]}')
        # Class H also serves fq5, at 16 bits and via class X INT8 decode on X-capable families.
        fq5 = {_FITQ2_ROUTED_MARKERS['fq5']}
        menu = next((menu for name, menu in registry.fitq_slot_classes(_FITQ2_SLOT_GEOMETRIES.get(family)).items()
                     if markers <= set(menu) | (fq5 if name == 'H' else set())), None)
        if menu is None:
            raise ValueError(f'no exported FITQ 2.0 routed AOT package holds the codes {sorted(routed_codes)} '
                             f'of {manifest_path} for {family}')
        tag = registry.FITQ_SLOT_TAGS[menu]
    return f':exl3-k{tag}-fitq'


def qwen4_moe_exl3_package(values, suffix):
    """Select the conventional two-tier package when no native pair was recorded."""
    bits = qwen4_moe_exl3_bits(values)
    if bits == 4:
        return 'qwen4moe:exl3-k45' + suffix
    return 'qwen4moe:exl3-k23' + suffix


def expert_format(family, values):
    model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
    config = checkpoint_config(values, default_model='')
    if config is not None:
        quant_fmt = config_quant_format(config)
        if quant_fmt is not None:
            return quant_fmt
    if model:
        from_model = model_id_format(model)
        if from_model is not None:
            return from_model
    raise ValueError(f'cannot derive WIP AOT expert format for {family} ({model or "missing MODEL_ID"}): '
                     'download checkpoint config.json with supported quantization metadata')


def is_pro_variant(values, pro_hidden):
    config = checkpoint_config(values, default_model='')
    if config is not None:
        text = config.get('text_config', config)
        hidden = text.get('hidden_size', text.get('dim'))
        if hidden in (4096, pro_hidden):
            return hidden == pro_hidden
    model = str(values.get('MODEL_ID') or values.get('MODEL') or '').lower()
    return 'pro' in model.rsplit('/', 1)[-1]


def dense_switch(values):
    config = checkpoint_config(values)
    if config is None:
        raise ValueError('dense Qwen WIP AOT scopes require checkpoint config.json')
    if checkpoint_family.describe(config)[0] != 'qwen3_5':
        raise ValueError('dense Qwen WIP AOT scopes require qwen3_5 checkpoint geometry')
    text = config.get('text_config', config)
    geometry = tuple(text.get(key) for key in ('hidden_size', 'intermediate_size', 'num_hidden_layers',
                                              'num_attention_heads', 'num_key_value_heads',
                                              'linear_num_key_heads', 'linear_num_value_heads'))
    switches = {(4096, 12288, 32, 16, 4, 16, 32): 'QWEN_DENSE',
                (5120, 17408, 64, 24, 4, 16, 48): 'QWEN_DENSE'}
    if geometry not in switches:
        raise ValueError(f'unsupported dense Qwen WIP AOT checkpoint geometry {geometry}')
    return switches[geometry]


def exl3_spark_layouts(scope, tp):
    if not 1 <= tp <= 8:
        raise ValueError(f'invalid Spark TP {tp}')
    family, _ = scope.split(':', 1)
    if family in ('ling33_unclamped', 'ling33_clamp10'):
        if tp == 6:
            raise ValueError(
                'Ling-3.3-flash FITQ 2.0 Spark experts cannot run on 6 Sparks '
                '(1280 % 6 != 0 && 512 % 6 != 0); use 2 or 4 Sparks'
            )
        if tp not in (1, 2, 4):
            raise ValueError(f'Ling-3.3-flash FITQ 2.0 Spark experts need 1, 2 or 4 Sparks, not {tp}')
        # EP1xTP1 (I=1280), EP1xTP2 (I=640), EP2xTP2 (E=256, I=640): all even 128-col blocks (no -compact).
        return [f'tp{tp}-rank{rank}/m1' for rank in range(tp)]
    try:
        intermediate = spark_packages.package_entry(family, 'exl3')['intermediate']
    except KeyError:
        if family == 'nemochonk_nano':
            intermediate = 4096
        elif family == 'nemochonk_flash':
            intermediate = 7168
        else:
            raise
    compact = '-compact' if intermediate // 128 % tp else ''
    return [f'tp{tp}{compact}-rank{rank}/m1' for rank in range(tp)]


def family_scopes(cards, config_reader):
    # Derived per card: a card with no Sparks (local experts) contributes only
    # coordinator scopes, and a Spark card's TP count is keyed to its own family
    # (FAMILY=COUNT, read by native/cmake/shared/{exl3,fp8_moe}.cmake), so one
    # card's geometry is never exported at another card's TP.
    ling_worlds = set()
    scopes, spark_scopes, roles, counts, env = set(), set(), set(), set(), {}
    for card in cards:
        family = card.get('family')
        require_mapping(family)
        values = card['resolved_values'] if 'resolved_values' in card else {**config_reader(card['config']), **card.get('set', {})}
        count = int(values.get('SPARK_COUNT', len(card.get('sparks', []))))
        card_config = _local_checkpoint_config(values)
        card_model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
        is_fitq2_card = (
            _validate_fitq2_config(card_config) is not None
            if card_config is not None
            else bool(card_model) and not Path(card_model).expanduser().is_dir() and model_id_format(card_model) == 'fitq'
        )
        if is_fitq2_card and family not in (_FITQ2_FAMILIES | _FITQ2_DENSE_FAMILIES):
            raise ValueError(
                f'FITQ 2.0 checkpoints run on GLM 5.3 Flash, GLM-5.4, Qwen4 MoE, NemoChonk, Hy4-flash, Ling-3.3-flash and Muse-Glimmer only, '
                f'not {family}'
            )
        if family == 'qwen3_5':
            if count or values.get('SPARK_HOSTS') or values.get('EXPERT_BACKEND') == 'spark':
                raise ValueError('dense Qwen has no Spark layout or dense-FFN offboarding')
            env['CUTEAFD_WIP_' + dense_switch(values) + '_AOT'] = 'ON'
        if family == 'lfm3':
            if count or values.get('SPARK_HOSTS') or values.get('EXPERT_BACKEND') == 'spark':
                raise ValueError('LFM3 is RTX-only and has no Spark layout')
            env['CUTEAFD_WIP_LFM3_AOT'] = 'ON'
        if family == 'muse_glimmer':
            if count or values.get('SPARK_HOSTS') or values.get('EXPERT_BACKEND') == 'spark':
                raise ValueError('Muse-Glimmer is a 0-Spark dense model and has no Spark expert layout')
            env['CUTEAFD_WIP_MUSE_GLIMMER_AOT'] = 'ON'
            _validate_dense_fitq2(family, values)
        if family == 'ling3':
            env['CUTEAFD_WIP_LING3_AOT'] = 'ON'
            if not 0 <= count <= 8:
                raise ValueError(f'invalid Ling Spark TP {count}')
            if count:
                ling_worlds.add(count)
        scopes_before = set(scopes)
        scopes = set()
        if family == 'deepseek_v41':
            # The V4.1 coordinator and expert exports (native, NVFP4, FP8, attention, EXL3).
            env['CUTEAFD_WIP_V41_AOT'] = 'ON'
            model = str(values.get('MODEL_ID') or values.get('MODEL') or '').strip()
            model_fmt = None if not model or Path(model).expanduser().is_dir() else model_id_format(model)
            is_exl3 = (
                model_fmt == 'exl3' if model_fmt is not None
                else config_quant_format(checkpoint_config(values, default_model='') or {}) == 'exl3'
            )
            if is_exl3:
                if exl3_codebook_suffix(family, values) != '-mul1':
                    raise ValueError('deepseek_v41 routed EXL3 checkpoints ship MUL1 only')
                scopes.update(('v41:exl3-k2p53-mul1', 'v41_dspark:exl3-k34-mul1'))
                if count:
                    if not 2 <= count <= 8:
                        raise ValueError(f'DeepSeek V4.1 EXL3 Spark experts need 2..8 Sparks, not {count}')
                    counts.add(f'v41:exl3={count}')
            elif count != 4 and count in native_spark_artifacts('v41'):
                roles.add('tp' + str(count))
        if family in VISION_ATTENTION_FAMILIES and values.get('VISION', 'auto') != 'off':
            env['CUTEAFD_WIP_VISION_ATTENTION_AOT'] = 'ON'
        if family == 'deepseek_v4':
            tag = 'dsv4p' if is_pro_variant(values, 7168) else 'dsv4f'
            scopes.update({tag + ':rtx_backbone', tag + (f':spark_tp{count}' if count != 4 and count in native_spark_artifacts(tag) else ':spark')})
            if int(values.get('RTX_GPUS', len(card.get('gpus', [0])))) == 2:
                scopes.add(tag + ':rtx_tp2')
            env['CUTEAFD_WIP_' + PROGRAM_SWITCHES[family] + '_AOT'] = 'ON'
            if tag == 'dsv4p' and expert_format(family, values) == 'exl3':
                scopes.add(tag + ':exl3-k23' + exl3_codebook_suffix(family, values))
        if family == 'kimi_k3':
            tp = count
            env['CUTEAFD_WIP_' + PROGRAM_SWITCHES[family] + '_AOT'] = 'ON'
            if kimi_pmul_scope(values):
                env['CUTEAFD_WIP_REQUIRES_PMUL'] = '1'
            else:
                scopes.add('kimik3:exl3-k23' + exl3_codebook_suffix(family, values))
                if count:
                    counts.add(f'kimik3={tp}')
        if family == 'muse_spark':
            # EXL3 K4 experts, intermediate-sliced on the Sparks (partial replies) and
            # whole or TP2 on onboarded RTX layers: one package on both roles.
            env['CUTEAFD_WIP_' + PROGRAM_SWITCHES[family] + '_AOT'] = 'ON'
            scopes.add('muse:exl3-k45' + exl3_codebook_suffix(family, values))
            if values.get('AUDIO', 'auto') != 'off':
                env['CUTEAFD_WIP_AUDIO_AOT'] = 'ON'
            if count:
                counts.add(f"muse={count}")
        if family == 'minimax_m3':
            env['CUTEAFD_WIP_MINIMAX_AOT'] = 'ON'
            scopes.add('minimax:nvfp4a4')
            if count:
                counts.add(f'minimax={count}')
        if family == 'inkling2':
            # Biased-sink GQA attention programs, and the MXFP8 W8A8 expert package every
            # non-EXL3 checkpoint needs (all layers of the MXFP8 release, 40-47 of the
            # official one, whose layers 0-39 are native dynamic-amax NVFP4 W4A4).
            env['CUTEAFD_WIP_INKLING2_AOT'] = 'ON'
            model = str(values.get('MODEL_ID') or values.get('MODEL') or '')
            if model_id_format(model) == 'exl3' or config_quant_format(checkpoint_config(values, default_model='') or {}) == 'exl3':
                scopes.add('inkling2:exl3-k45' + exl3_codebook_suffix(family, values))
            else:
                scopes.add('inkling2:mxfp8')
                if 'mxfp8' not in model.lower():
                    scopes.add('inkling2:nvfp4a4')
            if count:
                counts.add(f'inkling2={count}')
        if family == 'inkling2_mini':
            # TP1-only looped transformer (0 Sparks): native NVFP4 (layers 0-19) + MXFP8 (layers 20-23).
            env['CUTEAFD_WIP_INKLING2_MINI_AOT'] = 'ON'
            scopes.add('inkling2_mini:nvfp4a4')
            scopes.add('inkling2_mini:mxfp8')
        if family == 'mistral_large4':
            # The GLM engine's ml4 variant: its own coordinator programs and K6
            # core (ML4_AOT), EXL3 K4/K5 experts at the card's Spark TP.
            env['CUTEAFD_WIP_' + PROGRAM_SWITCHES[family] + '_AOT'] = 'ON'
            scopes.add('ml4:exl3-k45' + exl3_codebook_suffix(family, values))
            if count:
                counts.add(f"ml4={count}")
        if family == 'hy4_flash':
            env['CUTEAFD_WIP_HY4F_AOT'] = 'ON'
            if is_fitq2_card:
                native, _ = fitq2_native_scopes(family, values)
                scopes.add('hy4f' + native)
                if count:
                    if count not in (1, 2, 4):
                        raise ValueError(f'Hy4-flash FITQ 2.0 Spark experts need 1, 2 or 4 Sparks, not {count}')
                    counts.add(f'hy4f:fitq={count}')
            else:
                suffix = exl3_codebook_suffix(family, values)
                if suffix != '-mul1':
                    raise ValueError('hy4_flash routed EXL3 checkpoints ship MUL1 only')
                scopes.add('hy4f:exl3-k45-mul1')
                if count:
                    counts.add(f"hy4f={count}")
        if family == 'glm54':
            # Its coordinator programs, and slot packages of the FITQ 2.0 experts.
            env['CUTEAFD_WIP_GLM54_AOT'] = 'ON'
            if not is_fitq2_card:
                raise ValueError('GLM-5.4 runs FITQ 2.0 checkpoints only')
            native, _ = fitq2_native_scopes(family, values)
            scopes.add('glm' + native)
            if count:
                if count not in (2, 4):
                    raise ValueError(f'GLM-5.4 Spark experts need 2 or 4 Sparks, not {count}')
                counts.add(f'glm:fitq={count}')
        if family == 'ling33':
            env['CUTEAFD_WIP_LING33_AOT'] = 'ON'
            if is_fitq2_card:
                native, _ = fitq2_native_scopes(family, values)
                scopes.update(('ling33_unclamped' + native, 'ling33_clamp10' + native))
                if count:
                    if count == 6:
                        raise ValueError(
                            'Ling-3.3-flash FITQ 2.0 Spark experts cannot run on 6 Sparks '
                            '(1280 % 6 != 0 && 512 % 6 != 0); use 2 or 4 Sparks'
                        )
                    if count not in (1, 2, 4):
                        raise ValueError(f'Ling-3.3-flash FITQ 2.0 Spark experts need 0, 1, 2 or 4 Sparks, not {count}')
                    counts.update((f'ling33_unclamped:fitq={count}', f'ling33_clamp10:fitq={count}'))
            else:
                fmt = config_quant_format(card_config) if card_config is not None else model_id_format(card_model)
                if fmt != 'fp8' or not 0 <= count <= 8:
                    raise ValueError('Ling-3.3-flash requires FITQ 2.0 or native FP8 (0..8 Sparks)')
                scopes.update(f'{g}:fp8' for g in spark_packages.LING33_FP8_GEOMETRIES)
                if count:
                    counts.update(f'{scope}={count}' for scope in scopes)
        if family == 'hy4':
            env['CUTEAFD_WIP_HY4_AOT'] = 'ON'
            suffix = exl3_codebook_suffix(family, values)
            if suffix != '-mul1':
                raise ValueError('hy4 routed EXL3 checkpoints ship MUL1 only')
            scopes.add('hy4:exl3-k45-mul1')
            if count:
                counts.add(f"hy4={count}")
        if family == 'ernie55_flash':
            # The explicitly selected candidate uses the target-only E2 AOT
            # table, not a dSpark build. E1's K4 MUL1 expert inventory lives in
            # the standard two-tier K4/K5 package on both device roles.
            config = checkpoint_config(values, default_model='') or {}
            if (config_quant_format(config) != 'exl3'
                    or config.get('quantization_config', {}).get('bits') != 4):
                raise ValueError('ernie55_flash target AOT requires published EXL3 K4 expert metadata')
            if exl3_codebook_suffix(family, values) != '-mul1':
                raise ValueError('ernie55_flash target routed EXL3 checkpoints ship MUL1 only')
            env['CUTEAFD_WIP_ERNIE55F_AOT'] = 'ON'
            scopes.add('ernie55f:exl3-k45-mul1')
            if count:
                if not 1 <= count <= 8:
                    raise ValueError(f'invalid Spark TP {count}')
                counts.add(f"ernie55f={count}")
        if family == 'ergo':
            # Ergo coordinator and Spark programs live in the union PROGRAMS.json
            # table (ergo_attention, ergo_mxfp4, ergo_exl3, ergo_tp, dense_trellis_k6
            # on SM120; ergo_mxfp4, ergo_exl3 on SM121). On EXL3 TP6 configs,
            # ERGO_SPARK_EXL3 defaults to grouped (ERGO_SPARK_EXL3=rank opts out),
            # so the Spark role additionally builds exl3-ergo-k45-mul1 while the
            # coordinator retains its local ergo_exl3_grouped operator.
            if not 0 <= count <= 8:
                raise ValueError(f'invalid Spark TP {count}')
            env['CUTEAFD_WIP_ERGO_AOT'] = 'ON'
            raw_spark_exl3 = values.get('ERGO_SPARK_EXL3', '')
            if raw_spark_exl3 not in ('', 'rank', 'grouped'):
                raise ValueError(f'ERGO_SPARK_EXL3 must be rank or grouped, got {raw_spark_exl3!r}')
            if raw_spark_exl3 == 'rank':
                effective_grouped = False
            elif raw_spark_exl3 == 'grouped':
                model = values.get('MODEL_ID', '')
                is_exl3 = (model_id_format(model) == 'exl3'
                           or config_quant_format(checkpoint_config(values, default_model='') or {}) == 'exl3')
                if not is_exl3:
                    raise ValueError('ERGO_SPARK_EXL3=grouped requires an EXL3 Ergo checkpoint')
                if count != 6:
                    raise ValueError(f'ERGO_SPARK_EXL3=grouped qualifies TP6 only, got Spark TP {count}')
                effective_grouped = True
            elif count == 6:
                model = values.get('MODEL_ID', '')
                effective_grouped = (model_id_format(model) == 'exl3'
                                     or config_quant_format(checkpoint_config(values, default_model='') or {}) == 'exl3')
            else:
                effective_grouped = False
            if effective_grouped:
                spark_scopes.add('ergo:exl3-k45-mul1')
                counts.add(f'ergo:exl3={count}')
        if family == 'nemochonk':
            if not 0 <= count <= 8:
                raise ValueError(f'invalid Spark TP {count}')
            env['CUTEAFD_WIP_NEMOCHONK_AOT'] = 'ON'
            cfg = checkpoint_config(values, default_model='') or {}
            moe = cfg.get('moe') if isinstance(cfg.get('moe'), dict) else {}
            inter = moe.get('expert_hidden_dim')
            if inter is None:
                slug = str(values.get('MODEL_ID') or values.get('MODEL') or '').rsplit('/', 1)[-1].lower()
                if 'nano' in slug:
                    geom = 'nemochonk_nano'
                elif 'flash' in slug:
                    geom = 'nemochonk_flash'
                else:
                    raise ValueError(
                        'cannot derive NemoChonk geometry (nemochonk_nano vs nemochonk_flash): '
                        'checkpoint config.json/params.json lacks moe.expert_hidden_dim (4096 or 7168)'
                    )
            elif isinstance(inter, int) and not isinstance(inter, bool) and inter == 4096:
                geom = 'nemochonk_nano'
            elif isinstance(inter, int) and not isinstance(inter, bool) and inter == 7168:
                geom = 'nemochonk_flash'
            else:
                raise ValueError(
                    f'unsupported NemoChonk moe.expert_hidden_dim={inter!r} '
                    '(supported widths: 4096 for nemochonk_nano, 7168 for nemochonk_flash)'
                )
            fmt = expert_format(family, values)
            if fmt == 'fitq':
                native, _ = fitq2_native_scopes(family, values)
                scopes.add(geom + native)
                if count:
                    blocks = (4096 if geom == 'nemochonk_nano' else 7168) // 128
                    if blocks % count != 0:
                        raise ValueError(
                            f'NemoChonk {geom} FITQ Spark experts require an even H128 world '
                            f'(dividing {blocks} blocks), not {count}'
                        )
                    counts.add(f'{geom}:fitq={count}')
            elif fmt == 'exl3':
                raise ValueError('NemoChonk EXL3 WIP AOT scopes require FITQ 2.0 checkpoints')
            else:
                scopes.add(geom + ':mxfp4')
                if count:
                    counts.add(f'{geom}={count}')
        if family == 'qwen4_moe':
            # Qwen4-35B-A3B-FP8 coordinator (BF16 core templates + widened SM120
            # routed W8A8 programs) and Spark (widened SM121 routed W8A8 programs)
            # live in the union PROGRAMS.json table, with no external fp8/ or exl3/
            # expert packages. Native FITQ 2.0 and MC EXL3 quants (#610, #614, #726,
            # #930) add their routed exl3-qwen4moe package. K4 MCG/MUL1 and native
            # FITQ pairs run on the coordinator and, at an even Spark world
            # (1, 2 or 4: no compact storage), on the Spark workers. MCG/MUL1 K2
            # stay on the coordinator only (no Spark layouts yet, #630).
            if not 0 <= count <= 8:
                raise ValueError(f'invalid Spark TP {count}')
            env['CUTEAFD_WIP_QWEN4_MOE_AOT'] = 'ON'
            fmt = expert_format(family, values)
            if fmt == 'fitq':
                native, _ = fitq2_native_scopes(family, values)
                scopes.add('qwen4moe' + native)
                if count:
                    if count not in (1, 2, 4):
                        raise ValueError(f'Qwen4 MoE FITQ 2.0 Spark experts need 1, 2 or 4 Sparks, not {count}')
                    counts.add(f'qwen4moe={count}')
            elif fmt == 'exl3':
                suffix = exl3_codebook_suffix(family, values)
                package = qwen4_moe_exl3_package(values, suffix)
                scopes.add(package)
                if count:
                    if package not in ('qwen4moe:exl3-k45', 'qwen4moe:exl3-k45-mul1'):
                        raise ValueError(f'Qwen4 MoE MC {package} experts have no Spark layout yet (#630; Spark TP {count})')
                    if count not in (1, 2, 4):
                        raise ValueError(f'Qwen4 MoE MC EXL3 Spark experts need 1, 2 or 4 Sparks, not {count}')
                    counts.add(f'qwen4moe={count}')
        # EXLR8 v2 checkpoints retain family coordinator programs without expert packages;
        # Kimi EXLR8 v4 uses PMUL programs (CUTEAFD_WIP_REQUIRES_PMUL), not GLM EXLR8 v2 AOT.
        exlr8 = bool(values.get('EXLR8_MANIFEST')) and family != 'kimi_k3'
        if exlr8 and is_fitq2_card:
            raise ValueError(f'FITQ 2.0 checkpoint for {family} cannot also set EXLR8_MANIFEST')
        if exlr8:
            env['CUTEAFD_WIP_EXLR8_AOT'] = 'ON'
        for fam, tag, switch in [('glm5', 'glm', 'GLM'), ('glm5_flash', 'glmf', 'GLMF'), ('mimo_v2', 'mimof', 'MIMO'), ('qwen4', 'qwen4', 'QWEN4'), ('step5', 'step5', 'STEP5')]:
            if family == fam:
                if fam == 'mimo_v2' and is_pro_variant(values, 6144):
                    tag = 'mimop'
                env['CUTEAFD_WIP_' + switch + '_AOT'] = 'ON'
                if exlr8:
                    families = set(filter(None, env.get('CUTEAFD_WIP_EXLR8_FAMILIES', '').split(';')))
                    families.add(tag)
                    env['CUTEAFD_WIP_EXLR8_FAMILIES'] = ';'.join(sorted(families))
                    continue
                fmt = expert_format(family, values)
                if fam == 'glm5_flash' and fmt == 'fitq':
                    if not 0 <= count <= 8:
                        raise ValueError(f'invalid Spark TP {count}')
                    native, draft = fitq2_native_scopes(family, values)
                    scopes.add('glmf' + native)
                    if draft:
                        # The draft stays on RTX even when the target spans Sparks.
                        scopes_before.add('glmf' + draft)
                    if count:
                        blocks = 2048 // 128
                        if blocks % count != 0:
                            raise ValueError(
                                f'GLM 5.3 Flash FITQ 2.0 Spark experts require an even H128 world '
                                f'(dividing {blocks} blocks), not {count}'
                            )
                        counts.add(f'glmf:fitq={count}')
                    continue
                if fam == 'mimo_v2' and fmt == 'exl3':
                    raise ValueError(f'MiMo V2 ({tag}) routed EXL3 AOT scopes are not supported')
                if count and fam != 'step5':
                    counts.add(f"{tag}={count}")
                # Qwen's FP8 package has no Spark TP layout (intermediate 640): request the NVFP4 family,
                # which CMake expands to nvfp4, nvfp4a4 and, on the coordinator only, the FP8 MTP sibling
                # (fp8_moe.cmake), as the release image ships them.
                nvfp4 = fmt == 'nvfp4'
                if fam == 'step5' and fmt == 'exl3':
                    # EXL3 K4 experts with K6 tails (layers 88-90) as one two-tier package;
                    # the K6 core and K4 MTP run the shared dense trellis programs.
                    scopes.add('step5:exl3-k46' + exl3_codebook_suffix(family, values))
                    if count:
                        counts.add(f"step5:exl3={count}")
                    card_scopes, scopes = scopes, scopes_before | scopes
                    if count:
                        spark_scopes |= card_scopes
                    continue
                scopes.add(tag + (':nvfp4' if tag == 'qwen4' or nvfp4 else ':fp8'))
                if fam == 'step5':
                    # Both official quants retain native BF16 routed layers.
                    # Format keys keep the min/max card TP layouts independent.
                    scopes.add('step5:bf16')
                    if count:
                        counts.update(f"{scope}={count}" for scope in scopes)
                if fam == 'glm5_flash' and nvfp4:
                    scopes.add('glmfdense:nvfp4')
                if fmt == 'exl3':
                    suffix = exl3_codebook_suffix(family, values)
                    tiers = ':exl3-k34' if tag == 'glmf' else ':exl3-k45'
                    scopes.add(tag + tiers + suffix)
                if fam == 'mimo_v2':
                    # MiMo places its audio tower unless the card turns audio off.
                    if values.get('AUDIO', 'auto') != 'off':
                        env['CUTEAFD_WIP_AUDIO_AOT'] = 'ON'
                    # Two RTX cards run the head-split programs (mimof2/mimop2).
                    wanted = {tag, tag + '2'} if int(values.get('RTX_GPUS', len(card.get('gpus', [0])))) == 2 else {tag}
                    env['CUTEAFD_WIP_MIMO_GEOMETRIES'] = ';'.join(sorted(set(env.get('CUTEAFD_WIP_MIMO_GEOMETRIES', '').split(';')) - {''} | wanted))
        card_scopes, scopes = scopes, scopes_before | scopes
        if count:
            spark_scopes |= {scope for scope in card_scopes if not scope.startswith(('glmfdense:', 'inkling2_mini:', 'v41_dspark:'))}
    if ling_worlds:
        env['CUTEAFD_WIP_LING3_SPARK_WORLDS'] = ','.join(map(str, sorted(ling_worlds)))
    env.update(CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES=';'.join(sorted(scopes)),
               CUTEAFD_WIP_GENERIC_SPARK_COUNTS=';'.join(sorted(counts)),
               CUTEAFD_WIP_EXPERT_FAMILIES=';'.join(sorted(spark_scopes)),
               CUTEAFD_WIP_SPARK_TP_ROLES=';'.join(sorted(roles)))
    return env


def read_config(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if '=' in line:
            key, value = line.split('=', 1)
            values[key.strip()] = value.strip().strip('\"\'')
    return values


def _is_ling33_config(config: dict) -> bool:
    if not isinstance(config, dict):
        return False
    text = config.get('text_config') if isinstance(config.get('text_config'), dict) else config
    if config.get('model_type') != 'bailing_moe_v3_vl' and text.get('model_type') != 'bailing_hybrid':
        return False
    return bool(text.get('index_topk') or text.get('index_n_heads'))


def config_family(values):
    declared = values.get('FAMILY', '')
    if declared:
        require_mapping(declared)
    model = values.get('MODEL_ID', DEFAULT_MODEL_ID)
    config = checkpoint_config(values)
    if config is not None:
        # Match ERNIE, Muse-Glimmer and Ling-3.3-flash directly so offline WIP
        # build-scope derivation works even on minimal metadata-only configs.
        detected = ('ernie55_flash' if config.get('model_type') == 'ernie5_5_moe'
                    else 'muse_glimmer' if config.get('model_type') == 'muse_glimmer'
                    else 'ling33' if _is_ling33_config(config)
                    else checkpoint_family.describe(config)[0])
        require_mapping(detected)
        if declared and declared != detected:
            raise ValueError(f'FAMILY={declared} does not match checkpoint family {detected}')
        return detected
    if declared:
        return declared
    if model in V41_RELEASES:
        return 'deepseek_v41'
    if model in LFM3_RELEASES:
        return 'lfm3'
    if model in ERGO_RELEASES:
        return 'ergo'
    if model in QWEN4_MOE_RELEASES:
        return 'qwen4_moe'
    if model in MUSE_GLIMMER_RELEASES:
        return 'muse_glimmer'
    raise ValueError(f'cannot derive WIP AOT family for {model}: checkpoint config.json is missing; '
                     'download its metadata or set FAMILY in the build config')


def config_scopes(values):
    family = config_family(values)
    resolved = dict(values)
    # Auto exports both coordinator shapes without probing a GPU. Explicit 1/2
    # stays narrow, as on cards; the launcher chooses placement at run time.
    if resolved.get('RTX_GPUS') == 'auto':
        resolved['RTX_GPUS'] = '2'
    if 'SPARK_COUNT' not in resolved:
        resolved['SPARK_COUNT'] = str(sum(bool(values.get(f'SPARK_{i}_HOST')) for i in range(8)))
    card = dict(family=family, name='', config=None)
    scopes = family_scopes([card], lambda _: resolved)
    if family in ('glm5', 'glm54', 'glm5_flash'):
        scopes['CUTEAFD_WIP_CONTEXT_SPLIT_AOT'] = 'ON'
    return family, scopes


def ernie55_target_manifest_ok(manifest):
    """Seal only the qualified E2 coordinator inventory, including shared aliases, plus
    either no ERNIE `*_live` twins or exactly the twins the ernie55f live-rows namespace exports.

    The expected keys are the isolated target receipt's contract, independent
    of the combined exporter (which can select an earlier family's name for a
    shared dense geometry). Do not import CUDA or candidate fork code here.
    """
    programs = manifest.get('programs', [])
    live = lambda p: bool((p.get('params') or {}).get('live_rows'))
    target = [p for p in programs if p.get('family') == 'ernie55f' and not live(p)]
    expected = {'mhc_pre', 'mhc_post', 'mhc_post_pre', 'mhc_head', 'swa', 'pool', 'commit', 'phase_target', 'router', 'multimax'}
    expected.update(f'hca{heads}' for heads in (64, 32))
    expected.update(f'vha_{op}_{heads}_{dim}' for op in ('partial', 'apply')
                    for heads in (64, 32) for dim in (512, 256))
    expected.update(f'gate{width}' for width in (4096, 8192, 16384))
    # #437 DECODE_ROWS=128 split-K HCA decode programs, exported with every ERNIE target.
    wide = {f'hca{heads}_m128' for heads in (64, 32)}
    expected |= wide
    families = manifest.get('families', {})
    dense = families.get('dense_trellis_k6', {})
    required_shapes = {(4096, 1024, 1), (4096, 512, 1), (4096, 640, 1),
                       (1024, 32768, 1), (1024, 16384, 1), (1024, 8192, 1), (1024, 4096, 1),
                       (8192, 4096, 1), (4096, 4096, 2), (16384, 4096, 1),
                       (4096, 2048, 1), (2048, 4096, 1), (1024, 4096, 2),
                       (4096, 14336, 1), (14336, 4096, 1), (4096, 7168, 1), (7168, 4096, 2)}
    dense_programs = {p.get('name') for p in manifest.get('programs', []) if p.get('family') == 'dense_trellis_k6'}
    present = {(p.get('input_features'), p.get('output_features'), p.get('sharded_side'), p.get('bits', 6))
               for p in dense.get('row_policies', []) if p.get('codebook') == 'mul1'
               and all(f'dense_trellis_k6_{p.get(member)}' in dense_programs
                       for member in ('native_program', 'native_input', 'output_program'))}
    # A CUTEAFD_LIVE_ROW_FAMILIES=...,ernie55f build (#314) adds exactly one `*_live` twin
    # (params.live_rows) of every ernie55f and ernie55 (MLA/DSA, HCA query) program except
    # the phase tables, context-split programs, BMS MLA programs (#418: BMS stays exact-row) and
    # the #437 `*_m128` wide-decode programs (live buckets refuse decode capacities above 64);
    # any other build adds none.
    mla = [p for p in programs if p.get('family') == 'ernie55' and not live(p)]
    twins = ({f'ernie55f_{name}_live' for name in expected - {'phase_target'} - wide}
             | {f"{p.get('name')}_live" for p in mla if p.get('name') != 'ernie55_mla_phase'
                and not str(p.get('name')).startswith(('ernie55_context_', 'ernie55_mla_bms_'))
                and not str(p.get('name')).endswith(('_i4m', '_i4m_i8', '_m128'))})
    live_names = [p.get('name') for p in programs if p.get('family') in ('ernie55f', 'ernie55') and live(p)]
    return (len(target) == len(expected) == 25
            and {p.get('name') for p in target} == {f'ernie55f_{name}' for name in expected}
            and len(live_names) == len(set(live_names)) and set(live_names) in (set(), twins)
            and families.get('ernie55f', {}).get('target_only') is True
            and 'ernie55f' in dense.get('architectures', [])
            and {(*shape, bits) for shape in required_shapes for bits in (6, 8)} <= present)


def v41_exl3_dense_manifest_ok(manifest):
    """Seal the exact 28 DeepSeek V4.1 Mia EXL3 dense MUL1 shapes in PROGRAMS.json (#887).

    Independent of the dense trellis exporter: checks `families.dense_trellis_k6.architectures`
    and every required `(K, N, side, bits)` MUL1 row policy plus its `dense_trellis_k6_*`
    native/input/output program names so an `all` release cannot silently omit V4.1 shapes.
    """
    dense = manifest.get('families', {}).get('dense_trellis_k6', {})
    if 'v41' not in dense.get('architectures', []):
        return False
    mtp_tp1 = (
        (15360, 5120, 1), (5120, 1280, 1), (5120, 512, 1), (1280, 32768, 1),
        (4096, 1024, 1), (8192, 5120, 1), (5120, 2304, 1), (2304, 5120, 1),
    )
    required = {
        (5120, 129280, 1, 6), (5120, 64640, 1, 6), (1280, 4096, 1, 6),
        (5120, 1280, 1, 5), (5120, 512, 1, 5), (1280, 32768, 1, 5),
        (4096, 1024, 1, 5), (8192, 5120, 1, 5),
        (5120, 2304, 1, 5), (5120, 1152, 1, 5), (2304, 5120, 1, 5), (1152, 5120, 2, 5),
        *((*shape, bits) for bits in (4, 3) for shape in mtp_tp1),
    }
    dense_programs = {p.get('name') for p in manifest.get('programs', []) if p.get('family') == 'dense_trellis_k6'}
    present = {
        (p.get('input_features'), p.get('output_features'), p.get('sharded_side'), p.get('bits', 6))
        for p in dense.get('row_policies', [])
        if p.get('codebook') == 'mul1'
        and all(f'dense_trellis_k6_{p.get(member)}' in dense_programs
                for member in ('native_program', 'native_input', 'output_program'))
        and (p.get('output_features') not in (129280, 64640) or str(p.get('output_program', '')).endswith('_f32'))
    }
    return required <= present


MIMO_NAMESPACES = ('mimo', 'mimo2', 'mimof', 'mimof2', 'mimop', 'mimop2')
MIMO_LIVE_NAMESPACES = ('mimop', 'mimop2')
MIMO_LIVE_OPS = frozenset({'norm', 'router_scores', 'expert_input_quant', 'qkv_projection', 'qkv_post',
                           'attention', 'o', 'ffn'})


MIMO_BMS_KV = frozenset({'i4m', 'i8:i4m', 'i4mr', 'i8:i4mr'})


def mimo_live_manifest_ok(manifest, decode_rows=64):
    """Seal either no MiMo `*_live` twins or exactly the twins the `mimo` live-rows namespace exports.

    A CUTEAFD_WIP_LIVE_ROW_FAMILIES=...,mimo build (#312) adds one twin (params.live_rows,
    name `{exact}_live`) of every MiMo V2.6 Pro (mimop, mimop2) decode program of the
    norm, router_scores, expert_input_quant, qkv_projection, qkv_post, attention, o and
    ffn ops: never a prefill program (route or fp8_only prefill, the BF16 prefill o), the
    E4M3 head, or a V2 / V2.6 Flash program, and never a BMS page program (`kv` `i4m` /
    `i8:i4m`, #416: BMS launches stay exact-row). Each twin carries its exact program's params
    plus live_rows (qkv_post at the decode capacity). This contract is independent of the
    exporter's live namespace; do not import it here.
    """
    programs = [p for p in manifest.get('programs', []) if isinstance(p, dict)]
    live = lambda p: bool((p.get('params') or {}).get('live_rows'))
    mimo = [p for p in programs if p.get('family') in MIMO_NAMESPACES]
    twins = [p for p in mimo if live(p)]
    if not twins:
        return True
    expected = {}
    for p in mimo:
        params = p.get('params') or {}
        if (live(p) or p.get('family') not in MIMO_LIVE_NAMESPACES or p.get('op') not in MIMO_LIVE_OPS
                or params.get('route') == 'prefill' or params.get('fp8_only') == 'prefill'
                or (p.get('op') == 'o' and params.get('fp8') is False)
                or params.get('kv') in MIMO_BMS_KV):
            continue
        twin = {**params, 'live_rows': True}
        if p.get('op') == 'qkv_post':
            twin['max_rows'] = decode_rows
        expected[f"{p.get('name')}_live"] = (p.get('family'), p.get('op'), twin)
    names = [p.get('name') for p in twins]
    return (bool(expected) and len(names) == len(set(names)) and set(names) == set(expected)
            and all((p.get('family'), p.get('op'), p.get('params')) == expected[p.get('name')] for p in twins))


# Mirror of python/tools/aot/live_programs/_hy4.py (_OPS, _RECORD_OPS, _twinned): the exact
# Hy4 / Hy4-flash programs whose `*_live` twin the hy4 / hy4f live-rows namespaces export.
HY4_LIVE_OPS = frozenset("""
    ihc_pre ihc_post ihc_post_pre engram_head_norm engram_gate_add
    indexer_query_rope indexer_pool_group indexer_score_groups indexer_topk_expand
    indexer_scored_topk indexer_merge_expand_owned index_post index_topk_decode
    scored_index_topk_decode dsa_candidate_merge lse_combine2 mla_gate_uv_dsa
    post_silu_split_dense post_silu_split_shared rms_norm_3072 rms_norm_128 rms_norm_6144
    route_weights router expert_input_quant q_a kv_a q_b_dsa q_b_swa linear_gate_dsa linear_gate_swa
    o_proj_dsa o_proj_swa indexer_wq_b indexer_wk indexer_weights engram_key
    engram_value latent_down latent_up dense_gate_up dense_down shared_gate_up shared_down
""".split())
HY4_LIVE_RECORD_OPS = ("mla_rank_norm_pack_", "mla_dsa_decode_", "mla_dsa_partial_", "mla_swa_decode_",
                       "mla_q_absorb_", "mla_sink_gate_uv_")
HY4_PROGRAM_FAMILIES = {'hy4': ('hy4', 'hy42'), 'hy4_flash': ('hy4f', 'hy4f2')}


def hy4_live_twinned(suffix, params):
    """Whether the exact Hy4 program `suffix` (family prefix removed) has a live twin: BMS
    pages (`i4m` records) and the `*_m128` wide decode exports have none."""
    if suffix.endswith('_live') or suffix.endswith('_m128') or suffix.startswith('mla_bms_'):
        return False
    if str((params or {}).get('kv_cache', '')).startswith('i4m'):
        return False
    return suffix in HY4_LIVE_OPS or suffix.startswith(HY4_LIVE_RECORD_OPS)


def hy4_live_manifest_ok(manifest, family):
    """Seal a Hy4 / Hy4-flash coordinator with either no `*_live` twins of the family's
    TP1/TP2 programs or exactly the twins its live-rows namespace exports (#648).

    A CUTEAFD_LIVE_ROW_FAMILIES=...,hy4,hy4f build adds one twin (params.live_rows) of every
    exact program `hy4_live_twinned` names; any other build adds none. Each twin must be its
    exact program's ABI plus the trailing live-rows pointer: the same op, capacity and scalars,
    the exact params plus `live_rows: True`, and the exact pointers plus one trailing `int32[1]`
    input. A twin without its exact program, a duplicate, a twin of any other program or a
    twin whose payload differs refuses the seal. Do not import CUDA or exporter code here.
    """
    programs = [p for p in manifest.get('programs', []) if p.get('family') in HY4_PROGRAM_FAMILIES[family]]
    live = lambda p: bool((p.get('params') or {}).get('live_rows'))
    # Per program family: a TP2 launch also ships the TP1 drafter programs, which take no twins.
    for group in {p.get('family') for p in programs}:
        members = [p for p in programs if p.get('family') == group]
        twins = {}
        for p in members:
            name = str(p.get('name'))
            suffix = name[len(group) + 1:] if name.startswith(f'{group}_') else None
            if not live(p) and suffix and hy4_live_twinned(suffix, p.get('params')):
                twins[f'{name}_live'] = p
        live_programs = [p for p in members if live(p)]
        live_names = [p.get('name') for p in live_programs]
        if len(live_names) != len(set(live_names)) or set(live_names) not in (set(), set(twins)):
            return False
        if any(not _hy4_live_twin_of(twins[p.get('name')], p) for p in live_programs):
            return False
    return bool(programs)


def _hy4_live_twin_of(exact, twin):
    """Whether `twin` is `exact`'s ABI plus the trailing live-rows pointer (#648)."""
    pointers = exact.get('pointers')
    twin_pointers = twin.get('pointers')
    if not isinstance(pointers, list) or not isinstance(twin_pointers, list) or len(twin_pointers) != len(pointers) + 1:
        return False
    tail = twin_pointers[-1] if isinstance(twin_pointers[-1], dict) else {}
    return (twin.get('op') == exact.get('op')
        and twin.get('capacity_rows') == exact.get('capacity_rows')
        and twin.get('scalars') == exact.get('scalars')
        and twin.get('params') == {**(exact.get('params') or {}), 'live_rows': True}
        and twin_pointers[:-1] == pointers
        and (tail.get('dtype'), tail.get('shape'), tail.get('role')) == ('int32', '[1]', 'in'))


def lfm3_manifest_ok(manifest):
    """Seal only the fused SM120 LFM3 coordinator program inventory: the 50 base exact-row
    programs plus the 16 private BMS page programs (#413: writer, reader and both seals for
    `i8:i4m`/`i4m` across TP1/TP2), plus, when the build lists lfm3 in
    CUTEAFD_LIVE_ROW_FAMILIES (#322), exactly one zero-waste `*_live` twin (params.live_rows)
    of each non-BMS program except the rope tables (49; BMS stays exact-row with zero twins)."""
    every = [p for p in manifest.get('programs', []) if p.get('family') == 'lfm3']
    target = [p for p in every if not (p.get('params') or {}).get('live_rows')]
    live = {p.get('name') for p in every if (p.get('params') or {}).get('live_rows')}
    base_expected = {'rope_tables', 'rms_norm', 'post_norm_residual', 'post_norm_residual_pre_norm'}
    bms_expected = set()
    for world in (1, 2):
        base_expected.update(f'tp{world}_{op}' for op in ('embed', 'conv', 'ffn'))
        for kind, fmts in (('full', ('bf16', 'fp8', 'i8', 'i8_i4', 'i4')), ('swa', ('bf16', 'fp8', 'i8'))):
            for fmt in fmts:
                base_expected.add(f'tp{world}_qkvg_post_{kind}_{fmt}')
                base_expected.add(f'tp{world}_{kind}_gated_{fmt}')
        for fmt in ('i8_i4m', 'i4m'):
            bms_expected.add(f'tp{world}_qkvg_post_full_{fmt}')
            bms_expected.add(f'tp{world}_full_gated_{fmt}')
            bms_expected.add(f'tp{world}_bms_seal_kv_{fmt}')
            bms_expected.add(f'tp{world}_bms_seal_from_kv_{fmt}')
    for k, n in ((1024, 2048), (2048, 1544), (2048, 2048), (2048, 3072),
                 (2048, 3088), (2048, 6144), (2048, 64000), (2048, 128000)):
        base_expected.add(f'linear_{k}_{n}')
    expected = base_expected | bms_expected
    meta = manifest.get('families', {}).get('lfm3', {})
    twins = {f'lfm3_{name}_live' for name in base_expected - {'rope_tables'}}
    return (len(target) == len(expected) == 66
            and {p.get('name') for p in target} == {f'lfm3_{name}' for name in expected}
            and len(every) - len(target) == len(live) and live in (set(), twins)
            and isinstance(meta, dict)
            and isinstance(meta.get('decode_rows'), int) and meta['decode_rows'] > 0
            and isinstance(meta.get('prefill_rows'), int) and meta['prefill_rows'] > 0)


_QWEN4_MOE_KIT_MODULE = None


def _qwen4_moe_kit_module():
    global _QWEN4_MOE_KIT_MODULE
    if _QWEN4_MOE_KIT_MODULE is None:
        helper = Path(__file__).resolve().parents[1] / 'build' / 'package-qwen4moe-program-kit.py'
        spec = importlib.util.spec_from_file_location('qwen4moe_program_kit', helper)
        if spec is None or spec.loader is None or not helper.is_file():
            raise ValueError(f'missing Qwen4 MoE ProgramKit helper at {helper}')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _QWEN4_MOE_KIT_MODULE = module
    return _QWEN4_MOE_KIT_MODULE


def qwen4_moe_kit_contract():
    """What a Qwen4 MoE ProgramKit holds, from the packager's own inventory: each role's SM and routed
    program count, and the core programs every coordinator kit has (BMS, live and compact ones come on top)."""
    kit = _qwen4_moe_kit_module()
    return {'schema': kit.KIT_SCHEMA, 'sm': {role: spec['sm'] for role, spec in kit.ROLES.items()},
            'routed': kit.EXPECTED_ROUTED_PROGRAMS, 'routed_prefix': kit.ROUTED_PREFIX,
            'core': sorted(kit.EXPECTED_CORE_SET)}


def verify_qwen4_moe_kit(
    manifest_path: Path,
    *,
    role: str = 'coordinator',
    kit_dir: Path | None = None,
    native_lib: Path | None = None,
    sparkinfer_lock: Path | None = None,
    require_spark: bool = False,
) -> dict:
    """Fail-closed verification of the union-role Qwen4 MoE ProgramKit sidecar beside PROGRAMS.json."""
    manifest_path = Path(manifest_path)
    resolved_kit = Path(kit_dir) if kit_dir is not None else manifest_path.parent / 'qwen4moe'
    return _qwen4_moe_kit_module().verify_kit(
        role=role,
        manifest_path=manifest_path,
        kit_dir=resolved_kit,
        native_lib_path=Path(native_lib) if native_lib is not None else None,
        sparkinfer_lock_path=Path(sparkinfer_lock) if sparkinfer_lock is not None else None,
        require_spark=require_spark,
    )


def muse_glimmer_manifest_ok(manifest):
    """Seal the SM120 Muse-Glimmer Stage B coordinator attention + BMS program inventory (#1085).

    Requires all 53 exact programs per TP rank (``glimmer`` and ``glimmer2``, 106 exact total),
    their family metadata entries, plus either 0 or all 34 ``*_live`` twins per TP rank (68 total).
    """
    programs = [p for p in manifest.get('programs', []) if isinstance(p, dict)]
    families = manifest.get('families', {})
    if not isinstance(families, dict):
        return False
    full_tags = ('bf16', 'fp8', 'i8', 'i8_i4', 'i4', 'i8_i4m', 'i4m', 'i8_i4mr', 'i4mr')
    swa_tags = ('bf16', 'fp8', 'i8')
    bms_tags = ('i4m', 'i8_i4m')
    ring_suffixes = ('', '_r2176')
    exact_stems = {'attn_gate'}
    live_stems = {'attn_gate_live'}
    for tag in full_tags:
        exact_stems.update((
            f'qk_norm_nope_full_kv_{tag}',
            f'attention_full_prefill_kv_{tag}',
            f'attention_full_decode_kv_{tag}',
        ))
        live_stems.update((
            f'qk_norm_nope_full_kv_{tag}_live',
            f'attention_full_decode_kv_{tag}_live',
        ))
    for tag in swa_tags:
        exact_stems.add(f'qk_norm_rope_swa_kv_{tag}')
        live_stems.add(f'qk_norm_rope_swa_kv_{tag}_live')
        for rs in ring_suffixes:
            exact_stems.update((
                f'attention_swa_prefill_kv_{tag}{rs}',
                f'attention_swa_decode_kv_{tag}{rs}',
                f'swa_commit_kv_{tag}{rs}',
            ))
            live_stems.update((
                f'attention_swa_decode_kv_{tag}{rs}_live',
                f'swa_commit_kv_{tag}{rs}_live',
            ))
    for tag in bms_tags:
        exact_stems.update((f'bms_seal_kv_{tag}', f'bms_seal_from_kv_{tag}'))

    for group in ('glimmer', 'glimmer2'):
        if not isinstance(families.get(group), dict):
            return False
        members = [p for p in programs if p.get('family') == group]
        exact = [p for p in members if not (p.get('params') or {}).get('live_rows')]
        live = [p for p in members if (p.get('params') or {}).get('live_rows')]
        expected_exact = {f'{group}_{stem}' for stem in exact_stems}
        expected_live = {f'{group}_{stem}' for stem in live_stems}
        if len(exact) != len(expected_exact) or {p.get('name') for p in exact} != expected_exact:
            return False
        if len(live) not in (0, len(expected_live)) or {p.get('name') for p in live} not in (set(), expected_live):
            return False
    return True


def ling33_manifest_ok(manifest):
    """Seal the SM120 Ling-3.3-flash coordinator program inventory (T2 e8b8acac + shared Ling FFN/router).

    Requires:
    - Core KDA, CSA index producer/top-k/expand, pre-absorbed MLA Q-absorb & Gate-UV, Rank-Norm-Pack,
      fused Add+RMSNorm (H=4096), Sparse MLA prefill, and shared Ling FFN/router programs (`ling3_*` and `ling32_*`).
    - Both ``m64`` and ``m128`` decode step programs (including ``ling33_kda_core_m128_live``,
      ``ling33_kda_commit_c_m128``, TP2 ``ling332_*`` twins, ``ling33_index_producer_c_m128_live``,
      ``ling33_index_topk_decode_m128_live``, and SM120 card-planned ``ling33_sparse_mla_decode_h64_fp8_m128_live``)
      so ``DECODE_ROWS=128`` never passes seal only to fail at startup.
    - Explicit SM120 `_sm170` AND `_sm188` card plans on every non-BMS `ling33_sparse_mla_decode_*` program
      (either via `card_plans` or explicit `<base>_sm170` + `<base>_sm188` entries).
    - Zero `m128` FITQ INT8 dense decode programs (INT8 decode caps at `FITQ_A8_DECODE_MAX_ROWS = 64`).
    """
    programs = [p for p in manifest.get('programs', []) if isinstance(p, dict)]
    if not programs:
        return False
    by_name = {p.get('name'): p for p in programs if isinstance(p.get('name'), str)}

    # Reject any m128 INT8 dense decode program (65..=128 runs as two 64-row launches).
    for p in programs:
        name = str(p.get('name') or '')
        if p.get('family') == 'dense_trellis_k6' and 'a8_decode' in name:
            cap = p.get('capacity_rows')
            max_rows = (p.get('params') or {}).get('max_rows')
            if (isinstance(cap, int) and cap > 64) or (isinstance(max_rows, int) and max_rows > 64):
                return False

    # Required base program names (for at least fp8 KV + FP32 KDA state at m64 and m128 on TP1 & TP2).
    required_exact = {
        'ling33_add_rmsnorm_h4096',
        'ling33_add_rmsnorm_h4096_live',
        'ling33_index_expand',
        'ling33_index_expand_live',
        'ling33_index_producer_c_m4096',
        'ling33_index_producer_c_m64_live',
        'ling33_index_producer_c_m128_live',
        'ling33_index_topk_decode_m64_live',
        'ling33_index_topk_decode_m128_live',
        'ling33_index_topk_prefill_m4096',
        'ling33_kda_commit_c_m64',
        'ling33_kda_commit_c_m128',
        'ling33_kda_core_m4096',
        'ling33_kda_core_m64_live',
        'ling33_kda_core_m128_live',
        'ling332_kda_commit_c_m64',
        'ling332_kda_commit_c_m128',
        'ling332_kda_core_m4096',
        'ling332_kda_core_m64_live',
        'ling332_kda_core_m128_live',
        'ling33_mla_gate_uv_bf16_h64_decode_live',
        'ling33_mla_gate_uv_bf16_h64_prefill',
        'ling33_mla_q_absorb_bf16_h64_decode_live',
        'ling33_mla_q_absorb_bf16_h64_prefill',
        'ling33_mla_rank_norm_pack_fp8',
        'ling33_mla_rank_norm_pack_fp8_live',
        'ling33_sparse_mla_prefill_h64_fp8_m4096',
        'ling3_bf16_projection_k4096_n512_f32_comp',
        'ling3_bf16_projection_k4096_n512_f32_comp_live',
        'ling3_expert_input_quant',
        'ling3_post_silu_split_w1280_c10',
        'ling3_post_silu_split_w1280_c10_live',
        'ling3_swiglu_split_i10240',
        'ling3_swiglu_split_i10240_live',
        'ling3_swiglu_split_i1280',
        'ling3_swiglu_split_i1280_live',
        'ling32_bf16_projection_k4096_n512_f32_comp',
        'ling32_bf16_projection_k4096_n512_f32_comp_live',
        'ling32_expert_input_quant',
        'ling32_post_silu_split_w640_c10',
        'ling32_post_silu_split_w640_c10_live',
        'ling32_swiglu_split_i5120',
        'ling32_swiglu_split_i5120_live',
        'ling32_swiglu_split_i640',
        'ling32_swiglu_split_i640_live',
    }
    if not required_exact <= set(by_name):
        return False

    # Every non-BMS ling33_sparse_mla_decode_* base program must ship BOTH SM120 card plans (170 and 188).
    card_planned: dict[str, set[int]] = {}
    for p in programs:
        name = str(p.get('name') or '')
        base = str(p.get('base_program') or '')
        if name.startswith('ling33_sparse_mla_decode_') and '_i4m' not in name:
            plans = p.get('card_plans')
            if isinstance(plans, list):
                sms = {plan.get('sm_count') for plan in plans if isinstance(plan, dict)}
                card_planned.setdefault(name, set()).update(s for s in sms if isinstance(s, int))
                continue
            for suffix, sm in (('_sm170', 170), ('_sm188', 188)):
                if name.endswith(suffix):
                    logical = base or name[:-len(suffix)]
                    card_planned.setdefault(logical, set()).add(sm)
                    break
            else:
                # Non-BMS sparse MLA decode without SM120 card plans is invalid on One-SM120-Build.
                return False

    required_decodes = {
        'ling33_sparse_mla_decode_h64_fp8_m64_live',
        'ling33_sparse_mla_decode_h64_fp8_m128_live',
    }
    if not required_decodes <= set(card_planned):
        return False
    return all({170, 188} <= sms for sms in card_planned.values())


def ling33_missing_fp8_programs(manifest):
    """What the official FP8 checkpoint of Ling-3.3-flash needs and ``manifest`` lacks, by the exporter's own list."""
    tools = str(Path(__file__).resolve().parents[2] / 'python/tools/aot')
    sys.path.insert(0, tools)
    try:
        from live_programs.ling33 import fp8_program_names
        wanted = fp8_program_names()
    finally:
        sys.path.remove(tools)
    return sorted(wanted - {p.get('name') for p in manifest.get('programs', []) if isinstance(p, dict)})


def check_programs(family, path, role='coordinator', *,
                   require_spark: bool = False,
                   native_lib: Path | None = None,
                   sparkinfer_lock: Path | None = None):
    require_mapping(family)
    switch = PROGRAM_SWITCHES.get(family)
    if switch is None:
        return  # V4.1 uses separate native manifests, not PROGRAMS.json.
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text())
        programs = manifest.get('programs')
    except (OSError, ValueError, AttributeError):
        programs = None
    slot_label = 'Spark expert' if role in ('spark', 'expert', 'spark-expert') else 'coordinator'
    if family == 'ling3' and slot_label == 'Spark expert':
        # A Ling-only Spark union can have an empty native program table.
        if not isinstance(programs, list):
            raise ValueError(f'cannot seal Ling Spark slot: invalid manifest {path}')
        try:
            worlds = os.environ.get('CUTEAFD_WIP_LING3_SPARK_WORLDS')
            if not worlds:
                worlds = ','.join(sorted({str(b['key']['world']) for b in manifest['ling3_spark']['banks']}))
            tool = Path(__file__).resolve().parents[1] / 'build/package-ling3-spark.py'
            subprocess.run([sys.executable, str(tool), '--verify', '--worlds', worlds,
                            '--manifest', str(path)], check=True)
        except (KeyError, TypeError, subprocess.CalledProcessError) as error:
            raise ValueError(f'cannot seal Ling Spark slot: missing or invalid banks in {path}') from error
        return
    if not isinstance(programs, list) or not programs:
        raise ValueError(f'cannot seal {slot_label} slot for {family}: {path} has no programs; '
                         f'enable CUTEAFD_WIP_{switch}_AOT=ON (or remove its OFF override) and rebuild')
    if family == 'ernie55_flash' and not ernie55_target_manifest_ok(manifest):
        raise ValueError(f'cannot seal coordinator slot for {family}: {path} lacks the target-only ERNIE programs and dense scope')
    if family == 'mimo_v2' and not mimo_live_manifest_ok(manifest):
        raise ValueError(f'cannot seal coordinator slot for {family}: {path} carries MiMo *_live twins other than '
                         'exactly the V2.6 Pro decode twins of the mimo live-rows namespace')
    if family in HY4_PROGRAM_FAMILIES and not hy4_live_manifest_ok(manifest, family):
        raise ValueError(f'cannot seal coordinator slot for {family}: {path} carries {family} *_live '
                         f'twins other than exactly the hy4/hy4f live-rows namespace set')
    if family == 'lfm3' and not lfm3_manifest_ok(manifest):
        raise ValueError(f'cannot seal coordinator slot for {family}: {path} lacks the fused SM120 LFM3 programs')
    if family == 'muse_glimmer' and not muse_glimmer_manifest_ok(manifest):
        raise ValueError(
            f'cannot seal coordinator slot for {family}: {path} lacks the SM120 Muse-Glimmer Stage B '
            f'attention/BMS programs (glimmer/glimmer2); enable CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON and rebuild'
        )
    if family == 'ling33' and slot_label == 'coordinator' and not ling33_manifest_ok(manifest):
        raise ValueError(
            f'cannot seal coordinator slot for {family}: {path} lacks the SM120 Ling-3.3-flash '
            f'T2/shared programs, SM120 _sm170/_sm188 sparse MLA decode card plans, or carries '
            f'unsupported m128 INT8 decode programs; enable CUTEAFD_WIP_LING33_AOT=ON and rebuild'
        )
    # Every Ling-3.3 slot has the FITQ programs, so only the build's scope says that it has to run the FP8 checkpoint.
    if (family == 'ling33' and slot_label == 'coordinator'
            and 'ling33:fp8' in os.environ.get('CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES', '').split(';')):
        missing = ling33_missing_fp8_programs(manifest)
        if missing:
            raise ValueError(f'cannot seal coordinator slot for {family}: {path} lacks FP8 programs {missing}')
    if family == 'ling3':
        present = {p.get('family') for p in programs if isinstance(p, dict)}
        missing = {'ling3', 'ling32'} - present
        if missing:
            raise ValueError(
                f'cannot seal coordinator slot for {family}: {path} lacks Ling-3.2-flash program families '
                f'{sorted(missing)}; enable CUTEAFD_WIP_LING3_AOT=ON and rebuild'
            )
        tool = Path(__file__).resolve().parents[1] / 'build/package-ling3-spark.py'
        if subprocess.run([sys.executable, str(tool), '--verify', '--rtx', '--manifest', str(path)]).returncode:
            raise ValueError(f'cannot seal coordinator slot for {family}: missing or invalid RTX kit beside {path}')
    if family == 'ergo':
        present = {p.get('family') for p in programs if isinstance(p, dict)}
        missing = {'ergo_attention', 'ergo_mxfp4', 'ergo_exl3', 'ergo_tp', 'dense_trellis_k6'} - present
        if missing:
            raise ValueError(
                f'cannot seal coordinator slot for {family}: {path} lacks Ergo program families '
                f'{sorted(missing)}; enable CUTEAFD_WIP_ERGO_AOT=ON and rebuild'
            )
    if family == 'qwen4_moe':
        try:
            verify_qwen4_moe_kit(
                manifest_path,
                role=role,
                native_lib=native_lib,
                sparkinfer_lock=sparkinfer_lock,
                require_spark=require_spark,
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise ValueError(
                f'cannot seal {slot_label} slot for {family}: {path} failed its ProgramKit sidecar binding '
                f'({error}); enable CUTEAFD_WIP_{switch}_AOT=ON and rebuild'
            ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--set', action='append', default=[])
    family_choices = sorted(set(getattr(checkpoint_family, 'FAMILIES', {}).values()) | {'ernie55_flash', 'qwen4_moe', 'nemochonk', 'muse_glimmer', 'ling33'}) or None
    parser.add_argument('--family', choices=family_choices)
    parser.add_argument('--role', choices=('coordinator', 'spark'), default='coordinator')
    parser.add_argument('--check-programs', type=Path)
    parser.add_argument('--require-spark', action='store_true')
    parser.add_argument('--native-lib', type=Path)
    parser.add_argument('--sparkinfer-lock', type=Path)
    parser.add_argument('--print-hf-home', action='store_true')
    parser.add_argument('--resolve-revision', action='store_true')
    parser.add_argument('--model', default='')
    parser.add_argument('--revision', default='')
    parser.add_argument('--hf-home', default='')
    args = parser.parse_args()
    try:
        if args.print_hf_home:
            print(resolve_hf_home(args.hf_home or None))
        elif args.resolve_revision:
            if not args.model:
                parser.error('--resolve-revision requires --model')
            resolved, _ = resolve_model_revision(
                args.model, args.revision, hf_home=args.hf_home or None, allow_remote=True,
            )
            print(resolved)
        elif args.check_programs:
            if not args.family:
                parser.error('--check-programs requires --family')
            check_programs(
                args.family,
                args.check_programs,
                role=args.role,
                require_spark=args.require_spark,
                native_lib=args.native_lib,
                sparkinfer_lock=args.sparkinfer_lock,
            )
        else:
            if not args.config:
                parser.error('--config is required')
            values = read_config(args.config)
            values.update(setting.split('=', 1) for setting in args.set)
            family, scopes = config_scopes(values)
            print('CUTEAFD_WIP_PROGRAM_FAMILY=' + family)
            for key, value in sorted(scopes.items()):
                print(key + '=' + value)
    except (OSError, ValueError) as error:
        parser.exit(2, f'WIP AOT: {error}\n')


if __name__ == '__main__':
    main()
