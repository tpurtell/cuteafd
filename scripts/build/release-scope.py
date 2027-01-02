#!/usr/bin/env python3
"""Derive release exports from shipping cards and verify image inventories (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import io
import re
import runpy
import tarfile
import types

PREFIX = 'CUTEAFD_RELEASE_'
SWITCHES = ('DSV4', 'GLM', 'GLM54', 'GLMF', 'MIMO', 'QWEN4', 'QWEN4_MOE', 'QWEN_DENSE', 'STEP5', 'KIMIK3', 'MUSE', 'MUSE_GLIMMER', 'ML4', 'NEMOCHONK', 'AUDIO', 'CONTEXT_SPLIT', 'MINIMAX', 'INKLING2', 'INKLING2_MINI', 'HY4F', 'HY4', 'ERNIE55F', 'LFM3', 'LING33', 'ERGO')
LISTS = ('EXPERT_FAMILIES', 'GENERIC_SPARK_COUNTS', 'SPARK_TP_ROLES', 'MIMO_GEOMETRIES',
         'FP8_MOE_BF16_FAMILIES', 'FITQ_DENSE_CODES')
# The codes besides fq6 and plain8 that a release and the placement export (export-placement-inputs.py) have dense core
# programs of, and the families that have them. FITQ picks the code of each core matrix, so a package can hold any.
FITQ_DENSE_CODES = ('fq0p5', 'fq0p75', 'fq1', 'fq1p25', 'fq1p5', 'fq1p75', 'fq2', 'fq2p5', 'fq3', 'fq3p5',
                    'fq4', 'fq4p5', 'fq5', 'fq5p5')
FITQ_DENSE_CODE_SWITCHES = ('HY4F_AOT', 'GLMF_AOT', 'GLM54_AOT', 'LING33_AOT', 'QWEN4_MOE_AOT', 'NEMOCHONK_AOT', 'MUSE_GLIMMER_AOT')
# v2.0.0 shipped set: complete releases retain this previous-release floor.
PREVIOUS_RELEASE_FLOOR = {
    'EXPERT_FAMILIES': {'dsv4p:exl3-k23', 'glm:exl3-k45', 'glmf:exl3-k34', 'qwen4:exl3-k45',
                        'glm:fp8', 'glmf:fp8', 'mimo:fp8', 'mimof:fp8', 'mimop:fp8',
                        'glm:nvfp4', 'glmf:nvfp4', 'glmfdense:nvfp4', 'qwen4:nvfp4'},
    'FP8_MOE_BF16_FAMILIES': {'mimo'},
    'MIMO_GEOMETRIES': {'mimo', 'mimo2', 'mimof', 'mimof2', 'mimop', 'mimop2'},
    'MIMO_AOT': {'ON'},
    'GLM_AOT': {'ON'},
    'GLMF_AOT': {'ON'},
    'QWEN4_AOT': {'ON'},
    'SPARK_TP_ROLES': {'tp2', 'tp3', 'tp6'},
    'GENERIC_SPARK_COUNTS': {
        f'{family}={count}'
        for family, counts in {
            'dsv4f': (2, 3, 4, 6), 'dsv4p': (2, 3, 4, 6),
            'glm': (2, 3, 4, 6), 'glmf': (2, 3, 4, 6),
            'mimo': (2, 4, 6), 'mimof': (2, 4), 'mimop': (2, 6),
            'qwen4': (1, 2, 3, 4),
        }.items() for count in counts
    } | {'qwen4:nvfp4=6', 'qwen4:nvfp4a4=6'},
}
DEFAULT_MATRIX = 'scripts/bench/release-smoke-v10.json'
V7_MATRIX = 'scripts/bench/release-smoke-v7.json'
V6_MATRIX = 'scripts/bench/release-smoke-v6.json'
COMPLETE_RELEASE_MATRICES = (DEFAULT_MATRIX, V7_MATRIX)
# WIP scope switches with no release key: release images always build V4.1 and vision
# (CUTEAFD_RELEASE_FITQ2_VISION_AOT is resolved by build.sh from release expert scope).
WIP_ONLY = {'V41_AOT', 'VISION_ATTENTION_AOT', 'FITQ2_VISION_AOT'}


# Retained package/layout floor from the stopped v2.0.0 images.
def previous_release_packages():
    packages = {'coordinator': {}, 'expert': {}}
    for name in ('dsv4p-k23', 'glm-k45', 'glmf-k34', 'qwen4-k45'):
        qwen = name.startswith('qwen4')
        path = f'exl3/exl3-{name}'
        packages['coordinator'][path] = ['rtx-tp1', 'rtx-tp2-rank0', 'rtx-tp2-rank1'] if qwen else ['rtx-tp1', 'rtx-tp2']
        packages['expert'][path] = [f'tp{tp}-rank{rank}' for tp in ((1, 2, 3, 4) if qwen else (2, 3, 4, 6))
                                    for rank in range(tp)]
    for family in ('glm', 'glmf', 'glmfdense', 'mimo', 'mimof', 'mimop', 'qwen4'):
        kinds = ('nvfp4', 'nvfp4a4') if family == 'glmfdense' else ('fp8', 'nvfp4', 'nvfp4a4') if family in ('glm', 'glmf', 'qwen4') else ('fp8',)
        for kind in kinds:
            path = f'fp8/fp8-{family}' + ('' if kind == 'fp8' else f'-{kind}')
            packages['coordinator'][path] = ['tp1'] if family == 'glmfdense' or (family == 'qwen4' and kind == 'fp8') else ['tp1', 'tp2']
            if family == 'qwen4' and kind.startswith('nvfp4'):
                packages['coordinator'][path].extend(['tp2-w256', 'tp2-w384'])
            if family == 'glmfdense' or (family == 'qwen4' and kind == 'fp8'):
                continue
            counts = sorted({int(item.split('=')[1]) for item in PREVIOUS_RELEASE_FLOOR['GENERIC_SPARK_COUNTS']
                             if item.split('=')[0] in (family, f'{family}:{kind}')})
            layouts = [f'tp{tp}' for tp in counts]
            intermediate = 640 if family == 'qwen4' else 2048
            for tp in counts:
                blocks = intermediate // 128
                if blocks >= tp and blocks % tp:
                    layouts.extend(f'tp{tp}-w{width}' for width in sorted({blocks // tp * 128, (blocks // tp + 1) * 128}))
            packages['expert'][path] = layouts
    packages['expert']['fp8/fp8-mimo-bf16'] = packages['expert']['fp8/fp8-mimo'][:]
    return packages


def scopes_module(repo):
    spec = importlib.util.spec_from_file_location('wip_aot_scopes', repo / 'scripts/lib/wip_aot_scopes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spark_packages_module():
    path = Path(__file__).resolve().parents[2] / 'python/tools/lib/spark_packages.py'
    spec = importlib.util.spec_from_file_location('release_spark_packages', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entries_for(repo, matrix, scope):
    payload = json.loads(matrix.read_text())
    defaults = payload.get('defaults', {})
    entries = []
    def effective(raw, defaults):
        return {**defaults, **raw, 'set': {**defaults.get('set', {}), **raw.get('set', {})}}

    entries = [effective(raw, defaults) for raw in payload['entries']]
    if not entries:
        raise ValueError('release matrix must contain nonempty, uniquely named entries')
    # Newly enabled families need complete exports before the final timed
    # cards exist. These recipes affect export/inventory only, never smoke or
    # published card selection. A final release matrix may replace them with
    # the measured card entries; historical matrices without this field retain
    # their exact previous export requirements.
    entries += [effective(raw, {}) for raw in payload.get('export_only_entries', [])]
    if len({e['name'] for e in entries}) != len(entries):
        raise ValueError('release matrix and export-only recipes must have unique names')
    if scope == 'explicit':
        return []
    if scope == 'all':
        # Package coverage belongs to this release matrix, independent of any
        # checkpoint or timed card. Older matrices and selectors stay narrow.
        if payload.get('export_qwen4_moe_fitq') is True:
            packages = qwen4_fitq_packages(repo)
            for world in fitq_worlds(spark_packages_module(), 'qwen4moe'):
                entries.append(dict(name=f'qwen4-moe-fitq-export-tp{world}', family='qwen4_moe',
                                    fitq_packages=packages, set={'RTX_GPUS': '2', 'SPARK_COUNT': str(world)}))
        if payload.get('export_glmf_fitq2') is True:
            # The 4bpw cal-v5 and auto targets both use class X, on the cards and the Sparks.
            registry = scopes_module(repo)._load_fitq_aot_registry()
            target = f"glmf:exl3-k{registry.FITQ_SLOT_TAGS[registry.FITQ_SLOT_CLASSES['X']]}-fitq"
            for world in FITQ_SPARK_WORLDS:
                entries.append(dict(name=f'glmf-fitq2-export-tp{world}', family='glm5_flash',
                                    coordinator_only=[target], spark_experts=target,
                                    set={'RTX_GPUS': '2', 'SPARK_COUNT': str(world)}))
        # Card retirement does not drop previously released programs. Preserve
        # the v6 export recipes for retired checkpoints in complete releases.
        floor = matrix.with_name(Path(V6_MATRIX).name)
        if matrix.name in {Path(path).name for path in COMPLETE_RELEASE_MATRICES} and floor.is_file():
            old = json.loads(floor.read_text())
            retired = {entry['name'] for entry in payload.get('retired', [])}
            entries += [effective(raw, old.get('defaults', {})) for raw in old['entries']
                        if raw['name'] in retired]
        return entries
    selectors = scope.split(',')
    selected = []
    for selector in selectors:
        matches = [e for e in entries if selector in (e['name'], e.get('family'))]
        if not selector or not matches:
            raise ValueError(f'unknown release scope selector {selector!r}')
        selected.extend(e for e in matches if e not in selected)
    return selected


from contextlib import contextmanager


@contextmanager
def _release_card_environ(environ):
    # A mounted checkpoint goes through the WIP reader before we know the release's family union.
    # Use the release catalog for that check. The reader still checks the checkpoint's own family.
    overrides = {'CUTEAFD_WIP_FITQ_DENSE_CODES': ';'.join(FITQ_DENSE_CODES)}
    if environ is not None and environ is not os.environ:
        overrides.update({key: str(val) for key, val in environ.items()
                          if key.startswith('HF_') or key == 'CUTEAFD_NAMESPACE_ROOT'})
    saved = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


# Offline release and placement inventories may lack the retired v9 snapshot
# and the v10 calibration snapshot. Use only the recorded immutable revisions.
QWEN4_MOE_OFFLINE_PACKAGES = {
    ('wrldsuksgo2mars/Qwen4-35B-A3B-MUL1-K4-MC', '037120cc1c8e7da51d4e30f6d0073008990ee775'):
        'qwen4moe:exl3-k45-mul1',
    ('wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5', '20df8664d80b3b835c69abedce838dc501358ecf'):
        'qwen4moe:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq',    # fq2 and fq3: slot class M
}
# Offline release inventories may lack the retired Mistral Large 4 EXL3-K4 snapshot (#1370).
ML4_OFFLINE_PACKAGES = {
    ('wrldsuksgo2mars/Mistral-Large-4-EXL3-K4', '9c354cee78cd6feddb057549b8edde6e3b319822'):
        'ml4:exl3-k45',
}
# Offline release inventories may lack the retired Hy4-flash EXL3-K4-MC snapshot (#1621).
HY4_FLASH_OFFLINE_PACKAGES = {
    ('wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC', 'cc72179113573d751ed3245e3e58d3640694378d'):
        'hy4f:exl3-k45-mul1',
}
# Offline release inventories may lack the retired Mia 2.9bpw EXL3 snapshot (#1625)
# or the kept Mia 2x RTX PRO 6000 EXL3 snapshot. Use only the recorded immutable revisions.
V41_EXL3_OFFLINE_PACKAGES = {
    ('Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw', 'deadcf390b3057d7d4b359ba26dc42fb9a071635'):
        ('v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1', 'v41:exl3-k2p53-mul1'),
    ('Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000', '49a6c3634382ef9d707419d9491aefce83f7256e'):
        ('v41:exl3-k2p53-mul1;v41_dspark:exl3-k34-mul1', 'v41:exl3-k2p53-mul1'),
}
# Likewise the FITQ 2.0 packages of V4.1, Hy4.1-flash, GLM 5.3 Flash, GLM-5.4, and NemoChonk:
# their family and the slot package of their experts (python/tools/lib/_fitq_aot.py).
FITQ2_OFFLINE_PACKAGES = {
    ('Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw', '7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1'):
        ('deepseek_v41', 'v41:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq'),
    ('AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw', '4deced772d8aba18858917de3540c6965f528b1a'):
        ('deepseek_v41', 'v41:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto', '85c792a3c4798ea453ea621cba9c46cfd12b8af5'):
        ('glm5_flash', 'glmf:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw', '7d8bc1ba62b9ca38286f9c8467dc73ff64d5e779'):
        ('hy4_flash', 'hy4f:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5', '9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8'):
        ('hy4_flash', 'hy4f:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4', '8ab5aa979c8e5c3a5dc2fa8e96fd5f84f189be0f'):
        ('hy4_flash', 'hy4f:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw', '7ca84673ccba6d65e125d8b5fe0998dc9a3d120e'):
        ('glm54', 'glm:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq'),
    ('wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw', '7b071cf34c70d23d9783f1adf40b6d1cd6ce5970'):
        ('glm54', 'glm:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/GLM-5.4-FITQ2-K4', '56c2f29778262b091d4d3301fa5a3486037de7a3'):
        ('glm54', 'glm:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto', 'd9014ea143c2160c2828ef3272be6edfbad21106'):
        ('nemochonk', 'nemochonk_nano:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros', 'a659b4786b26c18dcf028e117ac506f8d60a574d'):
        ('nemochonk', 'nemochonk_flash:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq'),
    ('wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw', '6a2e33b5684de8168d2b7b1916f2088895a8d2af'):
        ('nemochonk', 'nemochonk_flash:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq'),
}
# Pinned FITQ 2.0 checkpoints whose bundled MTP routed experts run a different
# slot class than the trunk (coordinator-only rtx-tp1; never exported to Sparks, #1740).
FITQ2_MTP_OFFLINE_PACKAGES = {
    ('wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto', 'd9014ea143c2160c2828ef3272be6edfbad21106'):
        'nemochonk_nano:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq',
}
# Pinned FITQ 2.0 checkpoints whose manifests require ragged routed-expert sibling exports (#1537).
FITQ2_RAGGED_OFFLINE_PACKAGES = {
    ('wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros', 'a659b4786b26c18dcf028e117ac506f8d60a574d'):
        'nemochonk_flash',
}
# Pinned EXL3 checkpoints whose routed codebook suffix (.mcg -> '', .mul1 -> '-mul1') is recorded for
# offline release/placement scope derivation without local model.safetensors.index.json (#1625).
EXL3_OFFLINE_CODEBOOKS = {
    ('wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1', '7a63f24905223aff19212d65226be708950823ac'):
        ('deepseek_v4', ''),
    ('wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC', '1455b31b0acc53f36df916864fb541d9f536b3f8'):
        ('kimi_k3', ''),
    ('wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6', '1a28050d2954426a43a3db705e53ca120e5f2b47'):
        ('kimi_k3', ''),
    ('wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC', '2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e'):
        ('glm5', ''),
    ('wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1', '1bca67feffab2747e0e489e571185bc06336ee26'):
        ('glm5_flash', '-mul1'),
    ('wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC', '175fb98fab962a07f9ec77d51c0f7505eb0091b6'):
        ('glm5_flash', ''),
    ('wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1', '73a050c27b8c488c65acd6d1c74e45ff02be5fab'):
        ('qwen4', ''),
    ('wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC', 'cc5dc2537083177e3f02ea0b2d9dfc179d40425c'):
        ('muse_spark', ''),
    ('wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC', 'aedda90d25bd02bb6520bcaf88e06e6c9bc932c4'):
        ('step5', ''),
    ('wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC', '6caa0ba08eb564ddc88b98df06ac73e853cc559e'):
        ('inkling2', ''),
    ('wrldsuksgo2mars/Hy4-EXL3-K4-MC', '67346c4bdee2d8694606b4b4db9a96442e8667b7'):
        ('hy4', '-mul1'),
    ('wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC', '09ff8d43b2f40f687082bb4b6e5eb316bc7ee423'):
        ('ernie55_flash', '-mul1'),
}
# Pinned dense Qwen checkpoints from the retired v6 floor whose geometry maps to QWEN_DENSE offline.
QWEN_DENSE_OFFLINE_REVISIONS = frozenset({
    ('Qwen/Qwen3.5-9B', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
    ('Qwen/Qwen3.8-27B', '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0'),
    ('Qwen/Qwen3.8-27B-FP8', '017b9c7af6b5689d5dd426a76e0bc077eb5ca20a'),
})
# Pinned Kimi K3.1 checkpoint revisions that additionally require the `kimik31` DSA program family offline.
KIMI_K31_OFFLINE_REVISIONS = frozenset({
    ('wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC', '1455b31b0acc53f36df916864fb541d9f536b3f8'),
})
# Pinned FITQ 2.0 checkpoints whose bundled vision tower is quantized in fq6 and maps to a
# `fitq2_<tag>` vision owner in libcuteafd_native.so (CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON).
FITQ2_VISION_OFFLINE_PACKAGES = {
    ('wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto', 'd9014ea143c2160c2828ef3272be6edfbad21106'): 'nemochonk',
    ('wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros', 'a659b4786b26c18dcf028e117ac506f8d60a574d'): 'nemochonk',
    ('wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5', '9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8'): 'hy4f',
    ('wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw', '7ca84673ccba6d65e125d8b5fe0998dc9a3d120e'): 'glm54',
    ('wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw', '7b071cf34c70d23d9783f1adf40b6d1cd6ce5970'): 'glm54',
    ('wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw', 'f78b2e2ac20f2be625be2769e4263cfcb3ee728c'): 'ling33',
    ('wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw', 'd2cce50ec4e5444227e3de2d3407719bfbc4fdba'): 'ling33',
}
# Release family -> (vision_attention.cmake fitq2_<tag>, fitq_manifest.json vision tensor prefixes).
FITQ2_VISION_FAMILIES = {
    'nemochonk': ('nemochonk', ('vision_encoder.', 'patch_merger.', 'vision_language_adapter.')),
    'hy4_flash': ('hy4f', ('vit.',)),
    'glm54': ('glm54', ('model.visual.',)),
    'ling33': ('ling33', ('model.visual.', 'linear_proj.')),
}
# The two Ling-3.3 activation geometries share the routed slot class of each
# published width map (scripts/tests/fixtures/fitq2-core-codes.json).
LING33_OFFLINE_SLOTS = {
    ('wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw', 'f78b2e2ac20f2be625be2769e4263cfcb3ee728c'): 'M',
    ('wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw', 'd2cce50ec4e5444227e3de2d3407719bfbc4fdba'): 'X',
}
LING33_EXPERTS = ('ling33_unclamped', 'ling33_clamp10')
# Every FITQ 2.0 family serves 1..8 Sparks by one rule (#1505): tp = gcd(N, U), ep = N // tp.
FITQ_SPARK_WORLDS = (1, 2, 3, 4, 5, 6, 7, 8)
# FITQ 2.0 geometries that fit on coordinator RTX cards alone stay out of Spark
# width expansion and SM121 builds unless an entry explicitly requests Spark ranks.
COORDINATOR_ONLY_FITQ_GEOMETRIES = frozenset({'nemochonk_nano'})


def entry_scopes(repo, entry, environ=None):
    wip = scopes_module(repo)
    if 'coordinator_only' in entry:
        scopes = wip.family_scopes([], wip.read_config)
        scopes['CUTEAFD_WIP_GLMF_AOT'] = 'ON'
        scopes['CUTEAFD_WIP_CONTEXT_SPLIT_AOT'] = 'ON'
        scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = ';'.join(entry['coordinator_only'])
        scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = entry['spark_experts']
        scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = f"glmf:fitq={entry['set']['SPARK_COUNT']}"
        return entry['family'], entry['set'], scopes
    if 'fitq_packages' in entry:
        scopes = wip.family_scopes([], wip.read_config)
        scopes['CUTEAFD_WIP_QWEN4_MOE_AOT'] = 'ON'
        experts = ';'.join(entry['fitq_packages'])
        scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = experts
        scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = experts
        return entry['family'], entry['set'], scopes
    values = wip.read_config(repo / entry.get('config', 'cuteafd.config'))
    values.update({key: str(value) for key, value in entry['set'].items()})
    # Resource reservations do not override smoke's config/set topology.
    if entry.get('family'):
        values['FAMILY'] = entry['family']
    with _release_card_environ(environ):
        package = QWEN4_MOE_OFFLINE_PACKAGES.get((values.get('MODEL_ID'), values.get('MODEL_REVISION')))
        if package and wip.checkpoint_snapshot(values) is None:
            require(values.get('FAMILY', 'qwen4_moe') == 'qwen4_moe', 'conflicting pinned Qwen4 family')
            scopes = wip.family_scopes([], wip.read_config)
            scopes['CUTEAFD_WIP_QWEN4_MOE_AOT'] = 'ON'
            if values.get('VISION', 'auto') != 'off':
                scopes['CUTEAFD_WIP_VISION_ATTENTION_AOT'] = 'ON'
            scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = package
            count = int(values.get('SPARK_COUNT', '0'))
            if count:
                if package.endswith('-fitq'):
                    require(count in FITQ_SPARK_WORLDS,
                            f'Qwen4 MoE FITQ 2.0 packages require Spark TP in {FITQ_SPARK_WORLDS}')
                    scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = f'qwen4moe:fitq={count}'
                else:
                    require(count in (1, 2, 4), 'Qwen4 MoE expert packages require Spark TP 1, 2 or 4')
                    scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = f'qwen4moe={count}'
                scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = package
            return 'qwen4_moe', values, scopes
        package = ML4_OFFLINE_PACKAGES.get((values.get('MODEL_ID'), values.get('MODEL_REVISION')))
        if package and wip.checkpoint_snapshot(values) is None:
            require(values.get('FAMILY', 'mistral_large4') == 'mistral_large4', 'conflicting pinned ML4 family')
            scopes = wip.family_scopes([], wip.read_config)
            scopes['CUTEAFD_WIP_ML4_AOT'] = 'ON'
            if values.get('VISION', 'auto') != 'off':
                scopes['CUTEAFD_WIP_VISION_ATTENTION_AOT'] = 'ON'
            scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = package
            count = int(values.get('SPARK_COUNT', '0'))
            if count:
                require(count in (5, 6, 7, 8), 'Mistral Large 4 EXL3 expert packages require Spark TP in (5, 6, 7, 8)')
                scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = f'ml4={count}'
                scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = package
            return 'mistral_large4', values, scopes
        package = HY4_FLASH_OFFLINE_PACKAGES.get((values.get('MODEL_ID'), values.get('MODEL_REVISION')))
        if package and wip.checkpoint_snapshot(values) is None:
            require(values.get('FAMILY', 'hy4_flash') == 'hy4_flash', 'conflicting pinned Hy4-flash family')
            scopes = wip.family_scopes([], wip.read_config)
            scopes['CUTEAFD_WIP_HY4F_AOT'] = 'ON'
            if values.get('VISION', 'auto') != 'off':
                scopes['CUTEAFD_WIP_VISION_ATTENTION_AOT'] = 'ON'
            scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = package
            count = int(values.get('SPARK_COUNT', '0'))
            if count:
                require(count in (1, 2, 3, 4, 5, 6), 'Hy4-flash EXL3 expert packages require Spark TP in (1, 2, 3, 4, 5, 6)')
                scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = f'hy4f={count}'
                scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = package
            return 'hy4_flash', values, scopes
        v41_exl3 = V41_EXL3_OFFLINE_PACKAGES.get((values.get('MODEL_ID'), values.get('MODEL_REVISION')))
        if v41_exl3 and wip.checkpoint_snapshot(values) is None:
            require(values.get('FAMILY', 'deepseek_v41') == 'deepseek_v41', 'conflicting pinned V4.1 EXL3 family')
            coordinator_experts, spark_experts = v41_exl3
            scopes = wip.family_scopes([], wip.read_config)
            scopes['CUTEAFD_WIP_V41_AOT'] = 'ON'
            scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = coordinator_experts
            count = int(values.get('SPARK_COUNT', '0'))
            if count:
                require(2 <= count <= 8, f'DeepSeek V4.1 EXL3 Spark experts need 2..8 Sparks, not {count}')
                scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = f'v41:exl3={count}'
                scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = spark_experts
            return 'deepseek_v41', values, scopes
        pin = values.get('MODEL_ID'), values.get('MODEL_REVISION')
        family, package = FITQ2_OFFLINE_PACKAGES.get(pin, (None, None))
        if pin in LING33_OFFLINE_SLOTS:
            family = 'ling33'
            registry = wip._load_fitq_aot_registry()
            menu = registry.FITQ_SLOT_CLASSES[LING33_OFFLINE_SLOTS[pin]]
            tag = registry.FITQ_SLOT_TAGS[menu]
            package = ';'.join(f'{g}:exl3-k{tag}-fitq' for g in sorted(LING33_EXPERTS))
        if package and wip.checkpoint_snapshot(values) is None:
            require(values.get('FAMILY', family) == family, f'{values["MODEL_ID"]} is a {family} package')
            scopes = wip.family_scopes([], wip.read_config)
            switch = 'V41' if family == 'deepseek_v41' else wip.PROGRAM_SWITCHES[family]
            scopes[f'CUTEAFD_WIP_{switch}_AOT'] = 'ON'
            if family in ('glm54', 'glm5_flash'):  # As config_scopes.
                scopes['CUTEAFD_WIP_CONTEXT_SPLIT_AOT'] = 'ON'
            if family in wip.VISION_ATTENTION_FAMILIES and values.get('VISION', 'auto') != 'off':
                scopes['CUTEAFD_WIP_VISION_ATTENTION_AOT'] = 'ON'
            if ragged := FITQ2_RAGGED_OFFLINE_PACKAGES.get(pin):
                scopes['CUTEAFD_WIP_FITQ_RAGGED'] = ragged
            coord_packages = tokens(package)
            if (mtp_pkg := FITQ2_MTP_OFFLINE_PACKAGES.get(pin)) and _speculator_enables_mtp(values):
                coord_packages.add(mtp_pkg)
            scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = ';'.join(sorted(coord_packages))
            count = int(values.get('SPARK_COUNT', '0'))
            if count:
                geometries = sorted({pkg.split(':')[0] for pkg in tokens(package)})
                require(count in FITQ_SPARK_WORLDS,
                        f'{family} FITQ 2.0 packages require Spark TP in {FITQ_SPARK_WORLDS}')
                scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] = ';'.join(f'{g}:fitq={count}' for g in geometries)
                scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] = package
            return family, values, scopes
        exl3_pin = EXL3_OFFLINE_CODEBOOKS.get(pin)
        if exl3_pin and wip.checkpoint_snapshot(values) is None:
            pinned_family, pinned_suffix = exl3_pin
            require(values.get('FAMILY', pinned_family) == pinned_family,
                    f'{values["MODEL_ID"]} is a {pinned_family} package')
            def _pinned_exl3_suffix(fam, vals, _pf=pinned_family, _ps=pinned_suffix):
                if 'EXPERT_CODEBOOK' in vals:
                    raise ValueError(f'EXPERT_CODEBOOK override is not supported for {fam}; '
                                     'EXL3 codebook is derived from checkpoint tensor inventory')
                require(fam == _pf, f'{vals.get("MODEL_ID")} is a {_pf} package')
                return _ps
            wip.exl3_codebook_suffix = _pinned_exl3_suffix
            if pinned_family == 'ernie55_flash':
                wip.checkpoint_config = lambda vals, default_model=wip.DEFAULT_MODEL_ID: {
                    'model_type': 'ernie5_5_moe',
                    'quantization_config': {'quant_method': 'exl3', 'bits': 4},
                }
            family, scopes = wip.config_scopes({**values, 'FAMILY': pinned_family})
            return family, values, scopes
        if pin in QWEN_DENSE_OFFLINE_REVISIONS and wip.checkpoint_snapshot(values) is None:
            require(values.get('FAMILY', 'qwen3_5') == 'qwen3_5', f'{values["MODEL_ID"]} is a qwen3_5 package')
            wip.dense_switch = lambda vals: 'QWEN_DENSE'
            family, scopes = wip.config_scopes({**values, 'FAMILY': 'qwen3_5'})
            return family, values, scopes
        # The pinned local Nano qualification profiles also feed offline placement
        # inventories. Only this exact checkpoint can supply a missing config.
        if ((values.get('MODEL_ID'), values.get('MODEL_REVISION')) ==
                ('mistralai/NemoChonk-Nano-95B-A7B-Preview', '734979ee6f2e51b194a223139ce58b00f7a6dde2')
                and values.get('RTX_GPUS') in ('1', '2') and values.get('SPARK_COUNT') == '0'
                and values.get('EXPERT_BACKEND') == 'local' and values.get('VISION') == 'off'):
            require(values.get('FAMILY', 'nemochonk') == 'nemochonk', 'conflicting pinned Nano family')
            snapshot = wip.checkpoint_snapshot(values)
            if snapshot is not None:
                for name in ('config.json', 'params.json'):
                    if (snapshot / name).is_file():
                        cfg = json.loads((snapshot / name).read_text())
                        require(isinstance(cfg, dict) and wip.checkpoint_family._is_nemochonk_config(cfg)
                                and cfg.get('dim') == 3072 and cfg['moe'].get('expert_hidden_dim') == 4096
                                and cfg['moe']['expert_latent_dim'] == 768
                                and cfg['moe'].get('experts_fake_quant') == 'mxfp4',
                                'pinned Nano metadata conflicts with the MXFP4 profile')
                        break
            scopes = wip.family_scopes([], wip.read_config)
            scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] = 'nemochonk_nano:mxfp4'
            scopes['CUTEAFD_WIP_NEMOCHONK_AOT'] = 'ON'
            return 'nemochonk', values, scopes
        family, scopes = wip.config_scopes(values)
    return family, values, scopes


def tokens(value):
    return set(filter(None, value.split(';')))


def qwen4_fitq_packages(repo):
    """The FITQ 2.0 slot package of every class, for Qwen4 MoE."""
    registry = scopes_module(repo)._load_fitq_aot_registry()
    return sorted(f'qwen4moe:exl3-k{tag}-fitq' for tag in registry.FITQ_SLOT_TAGS.values())


def fitq_worlds(_packages, _family):
    """FITQ 2.0 Spark worlds for any family (#1505): 1..8 via tp = gcd(N, U), ep = N // tp (or exact contiguous TP for V4.1)."""
    return list(FITQ_SPARK_WORLDS)


# The capacities of every EXL3 package of a regular build (CUTEAFD_EXL3_CAPACITIES in native/cmake/shared/exl3.cmake).
EXL3_CAPACITIES = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096)


def fitq_slot_packages(repo, experts, ragged=()):
    """The geometry, codes and programs of each FITQ 2.0 slot package among `experts`, as the packager of the build revision
    lists them. The engine never replaces a missing one with a program of another package."""
    registry = scopes_module(repo)._load_fitq_aot_registry()
    ragged_set = set(ragged)
    result, packager = {}, None
    for item in sorted(experts):
        geometry, kind = item.split(':', 1)
        if not kind.endswith('-fitq'):
            continue
        tag = kind.removeprefix('exl3-k').removesuffix('-fitq')
        name, menu = next(((name, menu) for name, menu in registry.FITQ_SLOT_CLASSES.items()
                           if registry.FITQ_SLOT_TAGS[menu] == tag), (None, None))
        require(name is not None and geometry in registry.FITQ_SLOT_GEOMETRIES,
                f'{item} is not a FITQ 2.0 slot package of {geometry}')
        packager = packager or expert_packager(repo)
        want_ragged = geometry in ragged_set
        # Every rank width of a role has the same programs; only their options differ.
        record = dict(geometry=geometry, bits=list(menu), programs={role: [
            f'm{capacity}' + (f'-{schedule}' if schedule else '') for capacity, schedule, _ in packager['slot_exports'](
                geometry, 'spark' if role == 'expert' else role, 128, name, EXL3_CAPACITIES,
                a8_decode=True, ragged=want_ragged)]
            for role in ('coordinator', 'expert')})
        if want_ragged:
            record['ragged'] = True
        result[item] = record
    return result


def _speculator_enables_mtp(values) -> bool:
    return str(values.get('SPECULATOR') or 'auto').strip().lower() != 'off'


def _entry_fitq2_mtp_only(repo, family, values, scopes, environ):
    """FITQ 2.0 MTP-only coordinator packages that must not expand to Spark builds."""
    if family != 'nemochonk':
        return set()
    coord_fitq = {item for item in tokens(scopes.get('CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES', ''))
                  if item.endswith('-fitq')}
    if len(coord_fitq) <= 1:
        return set()
    spark_fitq = {item for item in tokens(scopes.get('CUTEAFD_WIP_EXPERT_FAMILIES', ''))
                  if item.endswith('-fitq')}
    if spark_fitq:
        return coord_fitq - spark_fitq
    if all(item.split(':', 1)[0] in COORDINATOR_ONLY_FITQ_GEOMETRIES for item in coord_fitq):
        return set()
    wip = scopes_module(repo)
    with _release_card_environ(environ):
        if wip.checkpoint_snapshot(values) is None:
            pin = (values.get('MODEL_ID'), values.get('MODEL_REVISION'))
            trunk = FITQ2_OFFLINE_PACKAGES.get(pin, (None, None))[1]
            return {item for item in coord_fitq if item != trunk} if trunk else set()
        geom = next(iter(coord_fitq)).split(':', 1)[0]
        trunk = geom + wip.fitq2_native_scope(family, values)
        return {item for item in coord_fitq if item != trunk}


def derive(repo, matrix, scope='all', environ=None):
    environ = os.environ if environ is None else environ
    entries = entries_for(repo, matrix, scope)
    result = {PREFIX + key + '_AOT': 'OFF' for key in SWITCHES}
    result.update({PREFIX + key: '' for key in LISTS})
    coordinator_only = set()
    for entry in entries:
        family, values, scopes = entry_scopes(repo, entry, environ)
        mtp_coord_only = _entry_fitq2_mtp_only(repo, family, values, scopes, environ)
        for key, value in scopes.items():
            suffix = key.removeprefix('CUTEAFD_WIP_')
            if suffix == 'COORDINATOR_EXPERT_FAMILIES':
                if 'coordinator_only' in entry:
                    coordinator_only.update(tokens(value))
                    continue
                coord_tokens = tokens(value)
                local_only = {item for item in coord_tokens
                              if item.endswith('-fitq')
                              and item.split(':', 1)[0] in COORDINATOR_ONLY_FITQ_GEOMETRIES}
                local_only |= (coord_tokens & mtp_coord_only)
                if local_only:
                    coordinator_only.update(local_only)
                    value = ';'.join(sorted(coord_tokens - local_only))
                    if not value:
                        continue
                suffix = 'EXPERT_FAMILIES'
            target = PREFIX + suffix
            if suffix in WIP_ONLY:
                continue
            if suffix.endswith('_AOT') and value == 'ON':
                result[target] = 'ON'
            elif suffix in LISTS:
                result[target] = ';'.join(sorted(tokens(result[target]) | tokens(value)))
    # TP4 is the always-built unsuffixed V4.1 Spark shard, not a supplemental role.
    if scope == 'all':
        for key, floor in PREVIOUS_RELEASE_FLOOR.items():
            target = PREFIX + key
            if key.endswith('_AOT'):
                result[target] = 'ON'
            else:
                result[target] = ';'.join(sorted(tokens(result[target]) | floor))
    # Context-split programs are required by V4 as well as GLM's config scope.
    if result[PREFIX + 'DSV4_AOT'] == 'ON':
        result[PREFIX + 'CONTEXT_SPLIT_AOT'] = 'ON'
    for key in result:
        if key not in environ:
            continue
        value = environ[key]
        if scope == 'explicit':
            result[key] = value
        elif key.endswith('_AOT'):
            if value not in ('ON', 'OFF'):
                raise ValueError(f'{key} must be ON or OFF')
            result[key] = 'ON' if 'ON' in (result[key], value) else 'OFF'
        else:
            if key.endswith('MIMO_GEOMETRIES'):
                value = value.replace(',', ';')
            result[key] = ';'.join(sorted(tokens(result[key]) | tokens(value)))
    # An explicit scope names its own codes. CMake refuses codes in a build without one of the families.
    active = {switch for switch in FITQ_DENSE_CODE_SWITCHES if result[PREFIX + switch] == 'ON'}
    if scope != 'explicit' and active:
        codes = FITQ_DENSE_CODES
        unowned = sorted(tokens(result[PREFIX + 'FITQ_DENSE_CODES']) - set(codes))
        if unowned:
            raise ValueError(f"extra dense FITQ codes {', '.join(unowned)} have no program in the selected release families")
        result[PREFIX + 'FITQ_DENSE_CODES'] = ';'.join(codes)
    if scope == 'all':
        # Card scopes are intentionally narrow. A complete release must instead
        # expose every alias backed by its enabled families' width-class objects.
        packages = spark_packages_module()
        counts = tokens(result[PREFIX + 'GENERIC_SPARK_COUNTS'])
        experts = tokens(result[PREFIX + 'EXPERT_FAMILIES'])
        for expert in tuple(experts):
            family, kind = expert.split(':', 1)
            if family in ('dsv4f', 'dsv4p') and kind.startswith('spark'):
                experts.update(f'{family}:spark' + ('' if world == 4 else f'_tp{world}')
                               for world in packages.package_worlds(family, 'mxfp4'))
                continue
            if (expert != 'nemochonk_flash:mxfp4' and not kind.startswith('exl3-k')
                    and kind not in ('fp8', 'bf16', 'nvfp4', 'nvfp4a4', 'mxfp8')):
                continue
            if family in ('glmfdense', 'inkling2_mini', 'v41_dspark'):
                continue  # Dense-only / local-only families have no Spark package.
            format = 'exl3' if kind.startswith('exl3-k') else kind
            formats = (format, 'nvfp4a4') if format == 'nvfp4' and family != 'step5' else (format,)
            if kind.endswith('-fitq'):
                formats, worlds = ('fitq',), fitq_worlds(packages, family)
            else:
                worlds = [6] if family == 'ergo' and format == 'exl3' else packages.package_worlds(family, format)
            counts.update(f'{family}:{alias}={world}' for alias in formats
                          for world in worlds)
        result[PREFIX + 'EXPERT_FAMILIES'] = ';'.join(sorted(experts))
        result[PREFIX + 'GENERIC_SPARK_COUNTS'] = ';'.join(sorted(counts))
        result[PREFIX + 'SPARK_TP_ROLES'] = ';'.join(sorted(tokens(
            result[PREFIX + 'SPARK_TP_ROLES']) | {
                f'tp{world}' for world in packages.package_worlds('v41', 'mxfp4') if world != 4}))
    # Keep RTX-only packages out of Spark width expansion and the remote build.
    result[PREFIX + 'COORDINATOR_ONLY_EXPERT_FAMILIES'] = ';'.join(sorted(
        coordinator_only - tokens(result[PREFIX + 'EXPERT_FAMILIES'])))
    return result, entries


QWEN4_MOE_KIT = 'scripts/build/package-qwen4moe-program-kit.py'
EXPERT_PACKAGER = 'python/tools/aot/package_exl3_aot.py'
DENSE_EXPORTER = 'python/tools/aot/export_b12x_dense_trellis_k6_aot.py'
VISION_EXPORTER = 'python/tools/aot/export_b12x_vision_aot.py'


def fitq2_vision_symbols(repo, tag):
    """The libcuteafd_native.so dynamic init symbols for one CUTEAFD_ENABLE_FITQ2_VISION_AOT family."""
    path = repo / VISION_EXPORTER
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location('release_vision_exporter', path)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    if not hasattr(exporter, 'fitq2_vision_names'):
        return None
    return [f'cuteafd_{name}_cuda_init' for name in exporter.fitq2_vision_names(tag)]


def entry_fitq2_vision_family(repo, family, values):
    """The `vision_attention.cmake` fitq2_<tag> family required by `values`, or None."""
    if values.get('VISION', 'auto') == 'off' or family not in FITQ2_VISION_FAMILIES:
        return None
    tag, prefixes = FITQ2_VISION_FAMILIES[family]
    wip = scopes_module(repo)
    snapshot = wip.checkpoint_snapshot(values)
    if snapshot is not None:
        manifest_path = snapshot / 'fitq_manifest.json'
        if not manifest_path.is_file():
            return None
        tensors = json.loads(manifest_path.read_text(encoding='utf-8')).get('tensors', {})
        if any(isinstance(rec, dict) and name.startswith(prefixes)
               and rec.get('kind') == 'packed' and rec.get('code') == 'fq6' and rec.get('rot_out') == 1
               for name, rec in tensors.items()):
            return tag
        return None
    pin = (values.get('MODEL_ID'), values.get('MODEL_REVISION'))
    return tag if FITQ2_VISION_OFFLINE_PACKAGES.get(pin) == tag else None


def expert_packager(repo):
    # Its CUDA-free tables, from the build revision, never from the image under test.
    search_path = sys.path[:]
    cached_fitq_aot = sys.modules.pop('_fitq_aot', None)
    try:
        return runpy.run_path(str(repo / EXPERT_PACKAGER))
    finally:
        sys.path[:] = search_path
        if cached_fitq_aot is None:
            sys.modules.pop('_fitq_aot', None)
        else:
            sys.modules['_fitq_aot'] = cached_fitq_aot


def flash_reply_geometry(repo):
    # The same latent experts serve MXFP4 and EXL3.
    packager = expert_packager(repo)
    hidden, intermediate, experts, top_k = packager['GEOMETRIES']['nemochonk_flash']
    return dict(hidden=hidden, top_k=top_k, intermediate=intermediate, experts=experts,
                activation=packager['ACTIVATIONS']['nemochonk_flash'])


def fitq_dense_int8_decode(repo):
    """The dense INT8 decode programs each family needs, from the exporter tables of the build revision, or None if
    that revision has no such table. Never from the build under test: it lists only what it has."""
    path = repo / DENSE_EXPORTER
    if not path.is_file():
        return None
    search_path = sys.path[:]
    pinned = sys.modules.get('_pinned_sparkinfer')
    cached_caps = sys.modules.pop('_sparkinfer_capabilities', None)
    # Read the code ladder independently of compiler probes. The optional
    # H64 extension reads its explicit capability marker from the checkout.
    sys.modules['_pinned_sparkinfer'] = types.ModuleType('_pinned_sparkinfer')
    try:
        spec = importlib.util.spec_from_file_location('release_dense_exporter', path)
        exporter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exporter)
        if not hasattr(exporter, 'fitq_a8_decode_needs'):
            return None
        exporter._probed = lambda name: True
        needs = exporter.fitq_a8_decode_needs()
        for family, need in needs.items():
            need['codes'] = [list(exporter.FITQ_EXTRA_CODES[code][::-1]) for code in FITQ_DENSE_CODES
                             if code in exporter.fitq_extra_codes(family)]
        return needs
    finally:
        sys.path[:] = search_path
        if pinned is None:
            del sys.modules['_pinned_sparkinfer']
        else:
            sys.modules['_pinned_sparkinfer'] = pinned
        if cached_caps is None:
            sys.modules.pop('_sparkinfer_capabilities', None)
        else:
            sys.modules['_sparkinfer_capabilities'] = cached_caps


def requirements(repo, matrix, scope):
    packages = spark_packages_module()
    result = []
    decode = fitq_dense_int8_decode(repo)
    for entry in entries_for(repo, matrix, scope):
        family, values, scopes = entry_scopes(repo, entry)
        experts = tokens(scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'])
        dual = int(values.get('RTX_GPUS', '1').replace('auto', '2')) == 2
        count = int(values.get('SPARK_COUNT', '0'))
        tp = count or 1
        programs = set()
        if family == 'deepseek_v41':
            if any(s.startswith('v41:exl3-') for s in experts):
                programs = {'dense_trellis_k6'}
                if any(s.endswith('-fitq') for s in experts) and values.get('VISION', 'auto') != 'off':
                    programs.add('fitq2_fq6_vision')
        elif family == 'deepseek_v4':
            tag = 'dsv4p' if any(s.startswith('dsv4p:') for s in experts) else 'dsv4f'
            programs = {tag, tag + '2'} if dual else {tag}
        elif family == 'glm5':
            programs = {'glm', 'dense_trellis_k6', 'glm_stage'}
            if dual:
                programs |= {'glm2', 'glm2_stage'}
        elif family == 'glm54':
            programs = {'glm54', 'dense_trellis_k6'} | ({'glm54_tp2'} if dual else set())
        elif family == 'glm5_flash':
            programs = {'glmf', 'dense_trellis_k6', 'glmf_stage'}
            if dual:
                programs |= {'glmf2', 'glmf2_stage'}
        elif family == 'mimo_v2':
            programs = tokens(scopes['CUTEAFD_WIP_MIMO_GEOMETRIES'])
        elif family == 'qwen4':
            programs = {'qwen4'}
        elif family == 'qwen4_moe':
            programs = {'qwen4moe', 'dense_trellis_k6'}
        elif family == 'qwen3_5':
            programs = {'qwen35' if '9b' in values['MODEL_ID'].lower() else 'qwen38'}
        elif family == 'step5':
            programs = {'step5', 'step52'} if dual else {'step5'}
        elif family == 'kimi_k3':
            programs = {'kimik3', 'dense_trellis_k6', 'kimi_split'}
            checkpoint = scopes_module(repo).checkpoint_config(values) or {}
            text = checkpoint.get('text_config', checkpoint)
            if (checkpoint.get('model_type') == 'kimi_k31'
                    or 'KimiK31ForConditionalGeneration' in checkpoint.get('architectures', [])
                    or 'dsa_config' in text
                    or (not checkpoint and (values.get('MODEL_ID'), values.get('MODEL_REVISION')) in KIMI_K31_OFFLINE_REVISIONS)):
                programs.add('kimik31')
        elif family == 'mistral_large4':
            programs = {'ml4', 'dense_trellis_k6'} | ({'ml42'} if dual else set())
        elif family == 'minimax_m3':
            programs = {'minimax'}
        elif family == 'inkling2':
            programs = {'inkling2', 'dense_trellis_k6', 'native_attention'}
        elif family == 'inkling2_mini':
            programs = {'inkling2_mini'}
        elif family == 'hy4_flash':
            programs = {'hy4f', 'dense_trellis_k6'} | ({'hy4f2'} if dual else set())
        elif family == 'hy4':
            programs = {'hy4', 'dense_trellis_k6'} | ({'hy42'} if dual else set())
        elif family == 'ernie55_flash':
            # Both HCA head geometries share the ERNIE target/drafter table.
            programs = {'ernie55f', 'dense_trellis_k6'}
        elif family == 'nemochonk':
            programs = {'nemochonk', 'dense_trellis_k6'}
        elif family == 'lfm3':
            programs = {'lfm3'}
        elif family == 'ling33':
            programs = {'ling33', 'ling332', 'ling3', 'ling32'}
            if experts == {f'{g}:fp8' for g in packages.LING33_FP8_GEOMETRIES}:
                programs.add('native_attention')
            else:
                programs.add('dense_trellis_k6')
                slots = fitq_slot_packages(repo, experts)
                require({p['geometry'] for p in slots.values()} == set(LING33_EXPERTS)
                        and len(slots) == 2 and len({tuple(p['bits']) for p in slots.values()}) == 1,
                        'Ling-3.3 requires both activation packages with the same FITQ 2.0 slot class')
        elif family == 'ergo':
            programs = {'ergo_attention', 'ergo_mxfp4', 'ergo_exl3', 'ergo_tp', 'dense_trellis_k6'}
        elif family == 'muse_glimmer':
            wip = scopes_module(repo)
            config = wip.checkpoint_config(values, default_model='')
            fmt = (wip.config_quant_format(config) if config is not None else
                   wip.model_id_format(values.get('MODEL_ID') or values.get('MODEL') or ''))
            if fmt == 'fitq':
                programs = {'dense_trellis_k6'}
        elif family == 'muse_spark':
            programs = {'muse', 'dense_trellis_k6', 'expert_partial'} | ({'muse2'} if dual else set())
        spark_experts = sorted(tokens(scopes['CUTEAFD_WIP_EXPERT_FAMILIES']))
        if family == 'ling33' and count:
            require(set(spark_experts) == experts
                    and ('ling33:fp8' in experts or count in FITQ_SPARK_WORLDS),
                    'Ling-3.3 Spark experts require both coordinator packages at a supported TP degree')
        spark_layouts = {item: [layout.removesuffix('/m1') for layout in scopes_module(repo).exl3_spark_layouts(item, tp)]
                         for item in spark_experts if ':exl3-' in item}
        native_spark_symbols = {}
        for item in spark_experts:
            tag, kind = item.split(':')
            if tag in ('dsv4f', 'dsv4p') and kind.startswith('spark'):
                world = 4 if kind == 'spark' else int(kind.removeprefix('spark_tp'))
                artifacts = packages.native_spark_artifacts(tag)[world]
                native_spark_symbols[item] = [artifact.prefix(tag) + 'launch' for artifact in artifacts]
        entry_record = dict(name=entry['name'], family=family, programs=sorted(programs),
                            experts=sorted(experts), spark_experts=spark_experts, spark_layouts=spark_layouts,
                            native_spark_symbols=native_spark_symbols,
                            spark_count=count, spark_tp=tp, dual=dual,
                            roles=sorted(tokens(scopes['CUTEAFD_WIP_SPARK_TP_ROLES'])),
                            nvfp4='nvfp4' in values.get('MODEL_ID', '').lower(),
                            audio=scopes.get('CUTEAFD_WIP_AUDIO_AOT') == 'ON',
                            context_split=family in ('deepseek_v4', 'glm5', 'glm54', 'glm5_flash') and dual)
        if 'nemochonk_flash:mxfp4' in spark_experts:
            # The Spark inventory checker runs over stdin without a checkout.
            entry_record['flash_reply_geometry'] = flash_reply_geometry(repo)
        if family == 'qwen4_moe':
            entry_record['qwen4_moe_kit'] = scopes_module(repo).qwen4_moe_kit_contract()
        ragged_geoms = tokens(scopes.get('CUTEAFD_WIP_FITQ_RAGGED', ''))
        if slots := fitq_slot_packages(repo, experts | set(spark_experts), ragged=ragged_geoms):
            # The Spark inventory checker runs over stdin without a checkout.
            entry_record['fitq_slot_packages'] = slots
        if vision_tag := entry_fitq2_vision_family(repo, family, values):
            if vision_syms := fitq2_vision_symbols(repo, vision_tag):
                entry_record['fitq2_vision_group'] = f'fitq2_{vision_tag}'
                entry_record['fitq2_vision_symbols'] = vision_syms
        if (decode is not None and 'dense_trellis_k6' in programs and family in FITQ_DENSE_A8_DECODE_INVENTORY
                and (family != 'deepseek_v41' or any(item.endswith('-fitq') for item in experts))):
            name = FITQ_DENSE_A8_DECODE_INVENTORY[family]
            entry_record['fitq_dense_int8_decode'] = {name: decode[name]}
        result.append(entry_record)
    if scope == 'all':
        vision_union = sorted({sym for rec in result for sym in rec.get('fitq2_vision_symbols', ())})
        if vision_union:
            # Complete releases ship native fq6 vision AOT on both coordinator and Spark
            # (e.g. Hy4.1-flash 1 RTX + 1 Spark may place the vision tower on the Spark even
            # when the release cards run on RTX only).
            result.append(dict(name='fitq2-vision-aot', family='fitq2_vision', programs=[], experts=[],
                               spark_experts=[], spark_count=1, context_split=False, audio=False,
                               fitq2_vision_group='fitq2_vision', fitq2_vision_symbols=vision_union))
        if decode is not None:
            result.append(dict(name='fitq-dense-int8-decode', family='fitq_dense_int8_decode', programs=[], experts=[],
                               spark_experts=[], spark_count=0, context_split=False, audio=False,
                               fitq_dense_int8_decode=decode))
        result.append(dict(name='v2.0.0-export-floor', family='release_floor', programs=sorted(PREVIOUS_RELEASE_FLOOR['MIMO_GEOMETRIES']),
                           experts=[], spark_experts=[], spark_count=1, context_split=False, audio=False,
                           packages=previous_release_packages()))
        # v2.0.0 shipped native (MXFP4) V4.1 Spark roles only; NVFP4 Spark roles are
        # new in v3 and come from the matrix entries that use them.
        for tp in (2, 3, 4, 6):
            result.append(dict(name=f'v2.0.0-v41-tp{tp}-floor', family='deepseek_v41', programs=[],
                               experts=[], spark_experts=[], spark_count=tp, spark_tp=tp, dual=True,
                               roles=[] if tp == 4 else [f'tp{tp}'], nvfp4=False, audio=False, context_split=False))
    return result


def read_json(path):
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError('not an object')
        return value
    except (OSError, ValueError) as error:
        raise ValueError(f'missing or invalid {path.name}: {error}') from error


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def native_symbols(root):
    return library_symbols(root / 'lib/libcuteafd_native.so')


def library_symbols(library, *, dynamic=True):
    flags = ['-D'] if dynamic else []
    output = subprocess.run(['nm', *flags, '--defined-only', str(library)], check=True,
                            capture_output=True, text=True).stdout
    return {line.split()[-1] for line in output.splitlines() if line.split()}


def check_flash_reply_producers(layout, info, geometry):
    """The Spark bridge dispatches distinct core-only programs before the reply epilogue."""
    require((info['weights'], info['input']) == ('mxfp4', 'wire') and
            all(info[field] == geometry[field] for field in ('hidden', 'top_k', 'intermediate', 'experts', 'activation')),
            f'{layout}: wrong Flash MXFP4 Spark geometry')
    prefix = f"fp8moe_nemochonk_flash_w{info['slice']}_m"
    required = {f"{prefix}{cap['capacity']}_core" for cap in info['capacities']}
    require(required, f'{layout}: no Flash MXFP4 capacities')
    for form, capacities in info['prefill_forms'].items():
        required.update(f'{prefix}{cap}_{form}_core' for cap in capacities)
    require([(s['capacity'], s['form']) for s in info['segments']] == [(8192, 'auto')],
            f'{layout}: wrong Flash MXFP4 segmented program')
    required.add(f'{prefix}8192_segments_core')
    missing = required - set(info.get('reply_producers', []))
    require(not missing, f'{layout}: missing Flash MXFP4 reply producers {sorted(missing)}')


def check_package(root, package, layouts, role, verified=None, *, flash_geometry=None):
    path = root / 'lib' / package
    manifest = read_json(path / 'manifest.json')
    require(manifest.get('role') == ('spark' if role == 'expert' else role), f'{package}: wrong role')
    int8_only = package.endswith('-fitq') and package.split('-')[1] in FITQ_INT8_ONLY_GEOMETRIES
    smallest = '/m1-a8-decode' if int8_only else '/m1'  # of an EXL3 package for a Spark
    if package.startswith('exl3/'):
        require(manifest.get('schema') == 'cuteafd.exl3-package.v1', f'{package}: invalid EXL3 schema')
        variants = {v['directory'] for v in manifest.get('variants', [])}
        present = {directory.split('/')[0] for directory in variants}
        if role == 'expert':
            missing = sorted(layout + smallest for layout in layouts if layout + smallest not in variants)
            require(not missing, f'{package}: missing required variants {missing}')
    else:
        present = set(manifest.get('layouts', {}))
        # Both Spark and coordinator H128 slices require exact-width siblings.
        exact = []
        for layout in layouts:
            if '-w' in layout:
                continue
            info = manifest.get('layouts', {}).get(layout, {})
            intermediate = info.get('intermediate', 0)
            world = int(layout.removeprefix('tp'))
            if intermediate and intermediate % 128 == 0 and intermediate // 128 >= world:
                blocks = intermediate // 128
                widths = {(blocks // world + int(rank < blocks % world)) * 128 for rank in range(world)}
                if len(widths) > 1:
                    exact.extend(f'{layout}-w{width}' for width in widths)
        layouts = [*layouts, *exact]
    require(set(layouts) <= present, f'{package}: missing layouts {sorted(set(layouts) - present)}')
    if package == 'fp8/fp8-nemochonk_flash':
        require(manifest.get('geometry') == 'nemochonk_flash', 'wrong Flash MXFP4 package')
        if role == 'expert':
            require(flash_geometry, 'missing Flash reply geometry')
            # Include the K32 exact slice siblings that coexist with H128.
            for layout, info in manifest['layouts'].items():
                check_flash_reply_producers(layout, info, flash_geometry)
    files = manifest.get('files', {})
    require(bool(files), f'{package}: empty file inventory')
    for name, record in ([] if verified is not None and path in verified else files.items()):
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts, f'{package}: unsafe file {name}')
        file = path / relative
        require(file.is_file(), f'{package}: missing file {name}')
        require(file.stat().st_size == record['bytes'] and hashlib.sha256(file.read_bytes()).hexdigest() == record['sha256'],
                f'{package}: file hash mismatch {name}')
    for layout in layouts:
        prefix = layout + (smallest if package.startswith('exl3/') and role == 'expert' else '') + '/'
        require(any(name.startswith(prefix) and name.endswith('.so') for name in files),
                f'{package}: missing library for {layout}')
    if verified is not None:
        verified.add(path)


def check_qwen4_moe_kit(root, role, contract):
    """The image's Qwen4 MoE ProgramKit: its receipts and the PROGRAMS.json and native library it was
    packaged with. The build ran the full verify of package-qwen4moe-program-kit.py on the same bytes;
    this one needs no checkout, so it also runs over stdin on a Spark."""
    role = 'spark' if role == 'expert' else role
    share, digest = root / 'share', lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    kit = read_json(share / 'qwen4moe/kit.json')
    roles = kit.get('roles', {})
    receipts = {f'roles/{role}/role-receipt.json': roles.get(role) or {}}
    if role == 'coordinator':
        # FP8 experts on a Spark need the Spark build's receipt, which build.sh attaches.
        require(roles.get('spark'), 'qwen4moe coordinator kit has no Spark receipt')
        receipts['roles/spark/role-receipt.json'] = roles['spark']
        receipts['core/core-receipt.json'] = kit.get('core') or {}
    require((kit.get('schema'), kit.get('role'), kit.get('sm')) == (contract['schema'], role, contract['sm'][role]),
            f'qwen4moe kit is not a {contract["schema"]} {role} kit')
    require(kit.get('manifest_sha256') == digest(share / 'PROGRAMS.json'),
            'qwen4moe kit was packaged with another PROGRAMS.json')
    require(kit.get('library_sha256') == digest(root / 'lib/libcuteafd_native.so'),
            'qwen4moe kit was packaged with another native library')
    for name, record in receipts.items():
        path = share / 'qwen4moe' / name
        require(record.get('receipt') == name and path.is_file() and digest(path) == record.get('receipt_sha256'),
                f'qwen4moe kit: {name} receipt mismatch')
    names = {p.get('name') for p in read_json(share / 'PROGRAMS.json').get('programs', [])
             if p.get('family') == 'qwen4moe'}
    routed = {name for name in names if name.startswith(contract['routed_prefix'])}
    require(len(routed) == contract['routed'],
            f'PROGRAMS.json has {len(routed)} routed Qwen4 MoE programs, not {contract["routed"]}')
    missing = set(contract['core']) - names if role == 'coordinator' else set()
    require(not missing, f'PROGRAMS.json missing Qwen4 MoE core programs {sorted(missing)}')


# Release family -> its name in the dense exporter.
FITQ_DENSE_A8_DECODE_INVENTORY = {'qwen4_moe': 'qwen4moe', 'glm5_flash': 'glmf', 'nemochonk': 'nemochonk',
                                  'muse_glimmer': 'glimmer', 'hy4_flash': 'hy4f', 'glm54': 'glm54', 'ling33': 'ling33',
                                  'deepseek_v41': 'v41_fitq'}
# python/tools/lib/_fitq_aot.py; this file also runs without a checkout.
FITQ_ROUTED_A8_DECODE_CAPACITIES = (1, 16, 64)


def check_default_fitq_dense_a8_decode(family, needs, dense, programs):
    """A build of this family alone: all that INT8 decode needs, and complete programs for all that the build lists."""
    prefix = FITQ_DENSE_A8_DECODE_INVENTORY[family]
    require(dense.get('fitq_abi') == 1, 'PROGRAMS.json FITQ ABI mismatch')
    names = {p.get('name') for p in programs if p.get('family') == 'dense_trellis_k6' and isinstance(p.get('name'), str)}
    stacks = [stack for stack in dense.get('a8_decode_stacks', []) if stack['core_program'].startswith(f'trellis_{prefix}_')]
    policies = [row for row in dense.get('row_policies', [])
                if row.get('shape', '').startswith(prefix + '_')
                and not row.get('shape', '').endswith(('_lm_head', '_lm_head_tp2'))
                and not row.get('shape', '').startswith('hy4f_kv_b_')  # decoded while loading
                and str(row.get('codebook', '')).startswith('fitq_')]
    # A code beyond those that the release has to have is there for all of the family, or not at all.
    need = needs[prefix]
    codes = {(stack['bits'], stack['codebook']) for stack in stacks} | {(row.get('bits', 6), row['codebook']) for row in policies}
    extra = codes - {tuple(code) for code in need['codes']} - {tuple(matrix[3:]) for matrix in need['matrices']}
    need = {**need, 'codes': need['codes'] + [list(code) for code in sorted(extra)]}
    known = fitq_dense_in_codes(need)['matrices']
    # Every matrix of a listed stack also runs alone; the engine stacks matrices of side 1 only.
    alone = [[stack['input_features'], width, 1, stack['bits'], stack['codebook']] for stack in stacks for width in stack['output_widths']]
    check_fitq_dense_int8_decode({prefix: dict(
        need, matrices=need['matrices'] + [matrix for matrix in alone if matrix not in known])}, dense, programs, (prefix,))
    # Their 16-bit and INT8 prefill programs have no list of their own; the exporter writes them with the matrix.
    for row in policies:
        if [row.get('bits', 6), row['codebook']] in need['codes']:
            missing = [row.get(key) for key in ('native_program', 'native_input', 'output_program', 'a8_program')
                       if f'dense_trellis_k6_{row.get(key)}' not in names]
            require(not missing, f"PROGRAMS.json lacks programs of {row['shape']} in {row['codebook']}: {missing}")
    for stack in stacks:
        if prefix == 'glimmer':
            require(stack.get('planar') is True, 'PROGRAMS.json missing Glimmer planar attention output')
        require(all('dense_trellis_k6_' + stack[key] in names for key in ('input_program', 'core_program', 'output_program')),
                f'PROGRAMS.json missing {prefix} FITQ dense INT8 decode programs')
    for row in policies:
        require(all(row.get(key) and 'dense_trellis_k6_' + row[key] in names for key in ('a8_decode_input', 'a8_decode_program')),
                f'PROGRAMS.json missing {prefix} FITQ dense INT8 decode programs')
    # Only Muse-Glimmer's bucketed decode graphs run live twins of them.
    if prefix == 'glimmer' and any(name.startswith('dense_trellis_k6_trellis_glimmer_') and name.endswith('_live') for name in names):
        for stack in stacks:
            for key in ('input_program', 'core_program', 'output_program'):
                require('dense_trellis_k6_' + stack[key] + '_live' in names,
                        'PROGRAMS.json missing glimmer FITQ dense INT8 decode live twin')
        for row in policies:
            for key in ('a8_decode_input', 'a8_decode_program'):
                require('dense_trellis_k6_' + row[key] + '_live' in names,
                        'PROGRAMS.json missing glimmer FITQ dense INT8 decode live twin')


# Its decode graphs run only live twins of the dense INT8 decode programs; the engine refuses a build without one.
FITQ_DENSE_A8_DECODE_LIVE_ONLY = ('glm54', 'ling33')


def fitq_dense_in_codes(need):
    """The matrices and stacks of a family in fq6 and plain8, and each one of fq6 in all of its `codes` too."""
    codes, fq6 = need['codes'], [6, 'fitq_q4k6']
    return {**need,
            'matrices': need['matrices'] + need.get('draft_matrices', []) + [[*matrix[:3], *code] for code in codes for matrix in need['matrices'] if matrix[3:] == fq6],
            'stacks': need['stacks'] + [[*stack[:2], *code] for code in codes for stack in need['stacks'] if stack[2:] == fq6]}


def check_fitq_dense_int8_decode(needs, dense, programs, families=None):
    """Every family of the build, or each one of `families`, has all dense INT8 decode programs it needs. Its cards don't
    matter, and an entry counts by its size and code, as in the engine: families with an equal matrix share one, under
    any of their names. A family in FITQ_DENSE_A8_DECODE_LIVE_ONLY also needs the live twin of all three steps."""
    names = {p.get('name') for p in programs if p.get('family') == 'dense_trellis_k6'}

    def complete(row, *keys, twin):
        return all(row.get(key) and f'dense_trellis_k6_{row[key]}{twin}' in names for key in keys)

    def listed(twin):
        matrices = {(row.get('input_features'), row.get('output_features'), row.get('sharded_side'), row.get('bits', 6),
                     row.get('codebook')) for row in dense.get('row_policies', [])
                    if complete(row, 'a8_decode_input', 'a8_decode_program', 'output_program', twin=twin)}
        stacks = {(row['input_features'], tuple(row['output_widths']), row['bits'], row['codebook'])
                  for row in dense.get('a8_decode_stacks', [])
                  if complete(row, 'input_program', 'core_program', 'output_program', twin=twin)}
        return matrices, stacks

    exact, live = listed(''), listed('_live')
    built = {(row.get('bits', 6), row.get('codebook')) for row in dense.get('row_policies', [])}
    problems = []
    for family in [name for name in dense.get('architectures', []) if name in needs] if families is None else families:
        lacks = [book for bits, book in needs[family]['codes'] if (bits, book) not in built]
        if lacks:
            problems.append(f'{family} has no core program in {", ".join(lacks)}')
            continue
        need = fitq_dense_in_codes(needs[family])
        absent = []
        for (matrices, stacks), twin in ((exact, ''), (live, 'live twin of '))[:1 + (family in FITQ_DENSE_A8_DECODE_LIVE_ONLY)]:
            absent += [f'{twin}{k} x {n} side {side} {bits} bits {book}' for k, n, side, bits, book in need['matrices']
                       if (k, n, side, bits, book) not in matrices]
            absent += [f'{twin}stack {k} x {"+".join(map(str, widths))} {bits} bits {book}'
                       for k, widths, bits, book in need['stacks'] if (k, tuple(widths), bits, book) not in stacks]
        absent += [name for name in need['companions'] if 'dense_trellis_k6_' + name not in names]
        if need.get('draft_h64'):
            h64 = {p.get('name') for p in programs if p.get('family') == 'fitq2'}
            absent += [name for name in need['draft_h64'] if name not in h64]
        if absent:
            problems.append(f'{family} ({len(absent)}): {"; ".join(absent)}')
    require(not problems, f'PROGRAMS.json lacks dense INT8 decode programs that its families need: {" | ".join(problems)}')


# What package_exl3_aot.py ships for one FITQ 2.0 program; the engine reads all of it.
FITQ_PROGRAM_FILES = ('v41_exl3.json', 'trellis_lut.bin', 'libcuteafd_exl3.so',
                      'routes/v41_exl3_routes.json', 'routes/libv41_exl3_routes.so')


# Their experts run in INT8 only (FITQ_SLOT_ONLY_GEOMETRIES of the packager): their packages have no 16-bit program.
FITQ_INT8_ONLY_GEOMETRIES = ('glm',)


def check_fitq_program_files(package, geometry, metadata, layouts):
    """Every rank has a 16-bit program of each capacity, or for an INT8-only `geometry` every INT8 program, and every
    listed program is whole. The checks below ask for the other INT8 programs and the codes."""
    listed = {v['directory'] for v in metadata['variants']}
    kind, programs = '16-bit', [f'm{capacity}' for capacity in EXL3_CAPACITIES]
    if geometry in FITQ_INT8_ONLY_GEOMETRIES:
        kind, programs = 'INT8', [*(f'm{capacity}-a8' for capacity in EXL3_CAPACITIES if capacity > 128),
                                  *(f'm{capacity}-a8-decode' for capacity in FITQ_ROUTED_A8_DECODE_CAPACITIES)]
    missing = [f'{layout}/{program}' for layout in layouts for program in programs if f'{layout}/{program}' not in listed]
    require(not missing, f'{package}: missing {kind} FITQ 2.0 programs {missing}')
    missing = [f"{v['directory']}/{file}" for v in metadata['variants'] for file in FITQ_PROGRAM_FILES
               if f"{v['directory']}/{file}" not in metadata['files']]
    require(not missing, f'{package}: missing FITQ 2.0 program files {missing}')


def check_fitq_slot_package(package, metadata, contract, layouts, role):
    """Every rank of the entry has every program of the slot package, for this model: another geometry of the same class
    has the same codes and program names."""
    require((metadata.get('geometry'), metadata.get('codebook')) == (contract['geometry'], 'fitq'),
            f'{package}: wrong FITQ 2.0 slot geometry or codebook')
    if contract.get('ragged'):
        require(metadata.get('fitq_ragged') is True,
                f'{package}: missing FITQ 2.0 ragged sibling exports (fitq_ragged=true)')
    variants = {v['directory']: v for v in metadata['variants']}
    wanted = [f'{layout}/{program}' for layout in layouts for program in contract['programs'][role]]
    missing = [name for name in wanted if name not in variants]
    require(not missing, f'{package}: missing FITQ 2.0 slot programs {missing}')
    wrong = [name for name in wanted if (variants[name].get('fitq_abi'), variants[name].get('codebook'),
                                         variants[name].get('bits')) != (1, 'fitq', contract['bits'])]
    require(not wrong, f'{package}: wrong FITQ 2.0 slot ABI or codes {wrong}')
    if contract.get('ragged'):
        wrong_ragged = [name for name in wanted if name.endswith('-ragged') and variants[name].get('ragged') is not True]
        require(not wrong_ragged, f'{package}: FITQ 2.0 ragged variants missing ragged=true {wrong_ragged}')


def check_inventory(root, role, wanted, symbols=None):
    symbols = native_symbols(root) if symbols is None else symbols
    share = root / 'share'
    verified = set()
    for entry in wanted:
        if role == 'expert' and not entry['spark_count']:
            continue
        try:
            for package, layouts in entry.get('packages', {}).get(role, {}).items():
                check_package(root, package, layouts, role, verified)
            if role == 'coordinator' and entry['family'] == 'fitq_dense_int8_decode' and (share / 'PROGRAMS.json').is_file():
                manifest = read_json(share / 'PROGRAMS.json')
                check_fitq_dense_int8_decode(entry['fitq_dense_int8_decode'],
                                             manifest.get('families', {}).get('dense_trellis_k6', {}), manifest.get('programs', []))
            if role == 'coordinator' and entry['programs']:
                manifest = read_json(share / 'PROGRAMS.json')
                dense = manifest.get('families', {}).get('dense_trellis_k6', {})
                if (any(item.endswith('-fitq') for item in entry['experts'])
                        or (entry['family'] == 'muse_glimmer' and 'dense_trellis_k6' in entry['programs'])):
                    require(dense.get('fitq_abi') == 1,
                            'PROGRAMS.json FITQ ABI mismatch')
                programs = manifest.get('programs', [])
                if ('dense_trellis_k6' in entry['programs'] and entry['family'] in FITQ_DENSE_A8_DECODE_INVENTORY
                        and (entry['family'] != 'deepseek_v41'
                             or any(item.endswith('-fitq') for item in entry['experts'])
                             or 'fitq_dense_int8_decode' in entry)):
                    check_default_fitq_dense_a8_decode(entry['family'], entry['fitq_dense_int8_decode'], dense, programs)
                present = {p.get('family') for p in programs}
                missing = set(entry['programs']) - present
                require(not missing, f'PROGRAMS.json missing program families {sorted(missing)}')
                if any(item.startswith('nemochonk_nano:') for item in entry['experts']):
                    names = {p.get('name') for p in programs if p.get('family') == 'nemochonk'
                             and p.get('geometry', {}).get('route') == 'narrow_fused'}
                    require({'nemochonk_index_topk_decode_h4_m64', 'nemochonk_index_topk_decode_h4_m128'} <= names,
                            'PROGRAMS.json lacks NemoChonk Nano narrow decode at m64 or m128')
                if entry['family'] == 'ernie55_flash':
                    # This shared checker is needed only by the local
                    # coordinator inventory, never the stdin-only Spark leg.
                    require(scopes_module(Path(__file__).resolve().parents[2]).ernie55_target_manifest_ok(manifest),
                            'PROGRAMS.json lacks the target-only ERNIE programs and dense scope')
                if entry['family'] == 'ling33':
                    scopes = scopes_module(Path(__file__).resolve().parents[2])
                    require(scopes.ling33_manifest_ok(manifest),
                            'PROGRAMS.json fails the SM120 Ling-3.3 program and card plan checks')
                    if 'ling33:fp8' in entry['experts']:
                        missing = scopes.ling33_missing_fp8_programs(manifest)
                        require(not missing, f'PROGRAMS.json lacks Ling-3.3 FP8 programs {missing}')
                if entry['family'] == 'lfm3':
                    require(scopes_module(Path(__file__).resolve().parents[2]).lfm3_manifest_ok(manifest),
                            'PROGRAMS.json lacks the fused SM120 LFM3 programs')
                if (entry['family'] == 'deepseek_v41' and 'dense_trellis_k6' in entry['programs']
                        and (any(item.startswith('v41:exl3-') and not item.endswith('-fitq') for item in entry['experts'])
                             or (not entry['experts'] and 'fitq_dense_int8_decode' not in entry))):
                    require(scopes_module(Path(__file__).resolve().parents[2]).v41_exl3_dense_manifest_ok(manifest),
                            'PROGRAMS.json lacks the V4.1 EXL3 dense trellis programs and scope')
                if entry['context_split']:
                    context_families = set(entry['programs']) & {'dsv4f', 'dsv4p', 'glm', 'glm54', 'glmf'}
                    require(any(p.get('op') == 'scored_index_topk'
                                for p in programs if p.get('family') in context_families),
                            'PROGRAMS.json missing context-split programs')
            # Flash uses the latent width on the wire. Both reply formats
            # need direct and row-addressed Spark epilogues, plus one RTX reducer.
            if 'nemochonk_flash:mxfp4' in entry.get('spark_experts', []):
                names = {p.get('name') for p in read_json(share / 'PROGRAMS.json')['programs']
                         if p.get('family') == 'expert_reply'}
                geometry = entry['flash_reply_geometry']
                required = {'expert_reply_reduce'} if role == 'coordinator' else {
                    f"expert_reply_fp8_h{geometry['hidden']}_k{geometry['top_k']}_{fmt}{suffix}"
                    for fmt in (1, 2) for suffix in ('', '_segmented')}
                require(required <= names, f'missing Flash reply programs {sorted(required - names)}')
            if role == 'expert' and 'fitq2_fq6_vision' in entry['programs']:
                manifest = read_json(share / 'PROGRAMS.json')
                present = {p.get('family') for p in manifest.get('programs', [])}
                require('fitq2_fq6_vision' in present,
                        'PROGRAMS.json missing V4.1 FITQ 2.0 vision program family fitq2_fq6_vision')
            if role == 'expert' and entry['family'] == 'ergo':
                manifest = read_json(share / 'PROGRAMS.json')
                present = {p.get('family') for p in manifest.get('programs', [])}
                missing = {'ergo_mxfp4', 'ergo_exl3'} - present
                require(not missing, f'PROGRAMS.json missing Ergo Spark program families {sorted(missing)}')
            if entry['family'] == 'qwen4_moe':
                contract = json.dumps(entry['qwen4_moe_kit'], sort_keys=True)
                if contract not in verified:
                    check_qwen4_moe_kit(root, role, entry['qwen4_moe_kit'])
                    verified.add(contract)
            if entry['family'] == 'deepseek_v41':
                require(bool(read_json(share / 'V41_EXPERT_AOT.json').get('variants')), 'V41_EXPERT_AOT.json has no variants')
                if role == 'expert':
                    roles = read_json(share / 'V41_EXPERT_TP_AOT.json')
                    require(set(entry['roles']) <= set(roles.get('spark_tp_roles', [])),
                            f'V41_EXPERT_TP_AOT.json missing roles {entry["roles"]}')
                    symbol_role = '' if entry['spark_tp'] == 4 else '_spark_tp' + str(entry['spark_tp'])
                    if not any(s.startswith('v41:exl3-') for s in entry['experts']):
                        require(f'cuteafd_v41{symbol_role}_expert_launch' in symbols,
                                f'missing V4.1 Spark TP{entry["spark_tp"]} native package')
                    if entry['nvfp4']:
                        suffix = '' if entry['spark_tp'] == 4 else '_spark_tp' + str(entry['spark_tp'])
                        require(f'cuteafd_v41_nvfp4{suffix}_expert_launch' in symbols,
                                f'missing V4.1 NVFP4 Spark TP{entry["spark_tp"]} package')
                else:
                    require(bool(read_json(share / 'V41_FP8_AOT.json').get('variants')), 'V41_FP8_AOT.json has no variants')
                    for local in ('rtx_backbone', 'rtx_tp2') if entry['dual'] else ('rtx_backbone',):
                        require(bool(read_json(share / f'V41_EXPERT_WORKSPACES/mxfp4_{local}.json').get('variants')),
                                f'V41_EXPERT_WORKSPACES missing {local}')
                        if entry['nvfp4']:
                            require(bool(read_json(share / f'V41_EXPERT_WORKSPACES/nvfp4_{local}.json').get('variants')),
                                    f'V41_EXPERT_WORKSPACES missing NVFP4 {local}')
            scopes = entry['experts'] if role == 'coordinator' else entry['spark_experts']
            for item in scopes:
                family, kind = item.split(':')
                if kind.startswith('exl3-'):
                    layouts = entry['spark_layouts'][item] if role == 'expert' else ['rtx-tp1']
                    if role == 'coordinator' and entry['dual']:
                        layouts.extend(['rtx-tp2-rank0', 'rtx-tp2-rank1'] if family == 'qwen4' else ['rtx-tp2'])
                    package = f'exl3/exl3-{family}-{kind[5:]}'
                    check_package(root, package, layouts, role, verified)
                    if kind.endswith('-fitq'):
                        metadata = read_json(root / 'lib' / package / 'manifest.json')
                        require(metadata.get('fitq_abi') == 1,
                                f'{package}: FITQ ABI mismatch')
                        check_fitq_program_files(package, family, metadata, layouts)
                        check_fitq_slot_package(package, metadata, entry['fitq_slot_packages'][item], layouts, role)
                elif kind in ('fp8', 'nvfp4', 'nvfp4a4', 'mxfp8') or item in (
                        'step5:bf16', 'nemochonk_nano:mxfp4', 'nemochonk_flash:mxfp4'):
                    suffix = '-bf16-weights' if item == 'step5:bf16' else '' if kind in ('fp8', 'mxfp4') else '-' + kind
                    if item == 'step5:nvfp4':
                        suffix = '-nvfp4a4'
                    layouts = [f'tp{entry["spark_tp"]}'] if role == 'expert' else ['tp1']
                    if role == 'coordinator' and entry['dual'] and family not in ('glmfdense', 'inkling2_mini'):
                        layouts.append('tp2')
                        if family == 'qwen4' and kind.startswith('nvfp4'):
                            layouts.extend(['tp2-w384', 'tp2-w256'])
                    check_package(root, f'fp8/fp8-{family}{suffix}', layouts, role, verified,
                                  flash_geometry=entry.get('flash_reply_geometry'))
                    if kind == 'nvfp4' and family != 'step5':
                        check_package(root, f'fp8/fp8-{family}-nvfp4a4', layouts, role, verified)
                    if family == 'qwen4' and kind.startswith('nvfp4') and role == 'coordinator':
                        check_package(root, 'fp8/fp8-qwen4', ['tp1'], role, verified)
                elif (role == 'coordinator') == kind.startswith('rtx_'):
                    if role == 'expert':
                        required = entry['native_spark_symbols'][item]
                        require(bool(required), f'empty native expert symbol inventory {item}')
                    else:
                        tag = {'rtx_backbone': '_local', 'rtx_tp2': '_tp2'}[kind]
                        required = [f'cuteafd_{family}{tag}_expert_launch']
                        # Runtime selects by the manifest key, not just the linked
                        # launch symbol. A retired card cannot drop that package.
                        if family in ('dsv4f', 'dsv4p'):
                            record = read_json(share / 'V41_EXPERT_TP_AOT.json').get('native_packages', {}).get(item, {})
                            require(record.get('family') == family and record.get('role') == kind
                                    and bool(record.get('variants')),
                                    f'V41_EXPERT_TP_AOT.json missing native expert package {item}')
                    for symbol in required:
                        require(symbol in symbols, f'missing native expert package {item} ({symbol})')
            if vision_symbols := entry.get('fitq2_vision_symbols'):
                group = entry.get('fitq2_vision_group', 'fitq2_vision')
                missing = [sym for sym in vision_symbols if sym not in symbols]
                require(not missing,
                        f'libcuteafd_native.so lacks {group} vision AOT symbols {missing} '
                        '(rebuild with CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON and CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON)')
            if entry['audio']:
                require('cuteafd_audio_required' in symbols, 'missing audio tower package (cuteafd_audio_required)')
                if entry['family'] == 'muse_spark':
                    require('cuteafd_pcm_required' in symbols, 'missing Muse audio tower package (cuteafd_pcm_required)')
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f'entry {entry["name"]} ({role}): {error}') from error


def check_image(image, role, wanted, parent):
    """Copy the image's inventory under `parent` and check it. Runs standalone
    (sent over stdin to a Spark), so the caller names the scratch parent."""
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        root = Path(directory)
        container = subprocess.check_output(['docker', 'create', image], text=True).strip()
        try:
            for name in ('share', 'lib'):
                subprocess.run(['docker', 'cp', f'{container}:/opt/cuteafd/{name}', str(root / name)], check=True)
            check_inventory(root, role, wanted)
        finally:
            subprocess.run(['docker', 'rm', '-f', container], check=True, stdout=subprocess.DEVNULL)


def revision_requirements(repo, revision):
    require(re.fullmatch(r'[0-9a-f]{40}', revision) is not None,
            'release publication requires a clean full Git revision')
    # Materialize the build revision's matrix, config and shared derivation, not
    # the publisher's potentially different checkout or environment override.
    policy_path = 'scripts/build/spark-package-ranges.json'
    policy = json.loads(subprocess.check_output(
        ['git', '-C', str(repo), 'show', f'{revision}:{policy_path}']))
    matrices = [path for path in (DEFAULT_MATRIX, V7_MATRIX, V6_MATRIX) if subprocess.run(
        ['git', '-C', str(repo), 'cat-file', '-e', f'{revision}:{path}'], capture_output=True).returncode == 0]
    require(matrices, 'build revision is missing its shipping matrix')
    family_inputs = subprocess.check_output([
        'git', '-C', str(repo), 'ls-tree', '--name-only', revision, '--',
        QWEN4_MOE_KIT, EXPERT_PACKAGER, DENSE_EXPORTER, VISION_EXPORTER,
        'python/tools/lib/_fitq_aot.py', 'python/tools/lib/_sparkinfer_capabilities.py',
        'third_party/sparkinfer.lock.json'], text=True).splitlines()
    archive = subprocess.check_output(['git', '-C', str(repo), 'archive', revision, '--',
                                       'scripts/lib', 'examples/configs', 'cuteafd.config', *matrices,
                                       *policy['shared_inputs'], *family_inputs])
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
            tree.extractall(root, filter='data')
        return requirements(root, root / matrices[0], 'all')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('default-matrix', 'derive', 'requirements', 'check-image', 'check-files'))
    parser.add_argument('--repo', type=Path, default=None)
    parser.add_argument('--matrix', type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--scope', default=os.environ.get(PREFIX + 'SCOPE', 'all'))
    parser.add_argument('--shell', action='store_true')
    parser.add_argument('--role', choices=('coordinator', 'expert'))
    parser.add_argument('--image')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--requirements', help='inventory requirements as JSON, or - to read JSON from stdin')
    parser.add_argument('--scratch', type=Path,
                        help="check-image: parent of the copied image inventory (the host's builds/release-inventory)")
    args = parser.parse_args()
    if args.action == 'default-matrix':
        print(DEFAULT_MATRIX)
        return
    try:
        # Inventory checks supplied with requirements work when sent over stdin,
        # without resolving __file__ or assuming a remote working directory.
        if args.action in ('derive', 'requirements') or not args.requirements:
            args.repo = args.repo or Path(__file__).resolve().parents[2]
        matrix = args.matrix or Path(os.environ.get(PREFIX + 'MATRIX', str(args.repo / DEFAULT_MATRIX) if args.repo else DEFAULT_MATRIX))
        if args.action == 'derive':
            env, entries = derive(args.repo, matrix, args.scope)
            print(f'Release scope: {args.scope}; {len(entries)} matrix entries', file=sys.stderr)
            if args.scope != 'all':
                print('NON-RELEASE scope: full shipping matrix coverage is not claimed', file=sys.stderr)
            if args.shell:
                for key, value in sorted(env.items()):
                    print(f'export {key}={shlex.quote(value)}')
            else:
                print(json.dumps(env, indent=2, sort_keys=True))
        elif args.action == 'requirements':
            wanted = revision_requirements(args.repo, args.revision) if args.revision else requirements(args.repo, matrix, args.scope)
            print(json.dumps(wanted, separators=(',', ':')))
        else:
            if args.requirements == '-':
                wanted = json.load(sys.stdin)
            elif args.requirements:
                wanted = json.loads(args.requirements)
            else:
                wanted = requirements(args.repo, matrix, args.scope)
            require(args.role is not None, '--role is required')
            if args.action == 'check-image':
                require(args.scratch is not None, '--scratch is required')
                check_image(args.image, args.role, wanted, args.scratch)
            else:
                check_inventory(args.root, args.role, wanted)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f'Release scope: {error}\n')


if __name__ == '__main__':
    main()
