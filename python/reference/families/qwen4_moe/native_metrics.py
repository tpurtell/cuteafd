"""Versioned Qwen4 native F32 metric and immutable cross-length reference operands."""
import ctypes
import hashlib
import json
import platform
import math
from pathlib import Path

import numpy as np

from . import sources

GEOMETRY = "qwen4-native-f32-v1"
SCHEMA = "cuteafd.qwen4_moe.native-f32-qualification/1"
VOCAB = 248320
METRIC = "f64-sequential-row-vocab-max-logsumexp-v1"
LIMITS = {"argmax_disagreements": 0, "kl_max": 1e-6, "relative_logit_l2_max": 1e-4}
ARCHIVE_SEAL = "57890db6caff9168724e8bd0facea4f97f34646284cddd99244d716f9521c94b"
RAW_DESCRIPTOR = "810edf5bf6fe8506776cb3602389fd92782e6b2acd9219382d8eb71103b29ff5"
SHORT_LOGITS = "74ef876c17f2741673d2947746a0034737bfc4c33557c72037af14da6a653a9a"
SHORT_HIDDEN = "8162ab3de2ef2f28d30a47b2c1b9240201209139c08672bf87ae804f0ddc844a"
SHORT_TOKENS = "2a343dd38f36f6b974ecf8a68b54d2ec3c2f92f12fc42c8642cce9fff7889541"
ARCHIVE = {"official_short": (512, 1, SHORT_LOGITS, SHORT_TOKENS),
           "adapted_short": (512, 1, SHORT_LOGITS, SHORT_TOKENS),
           "prefix_short": (576, 64, "e240792885c09e517351a28e24536038a38b2e6122c8d6223adb35059c86b994",
                            "b3043f0fe5d6d4a45b3991c853a3148e538fcd55a6f7edea598e4e5ae8efe613"),
           "prefix_extended": (640, 64, "55704d740c3493ec9cda34638779d6c3dd7aab5f1058f3543dca3c8f17004a3d",
                               "63e1893c7fa45a4c2810755d791b96f7ba7d4eb87eb7fe88bb8edfe457758ed6")}


def checked_file(root, name):
    root = Path(root)
    path = root / name
    if not path.is_file() or path.resolve() != root.resolve() / name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"invalid native evidence path: {name}")
    return path


def archived_arrays(root):
    # The source archive has its terminal seal two directories above the raws;
    # the staged copy carries those exact inventory bytes beside the selected files.
    root = Path(root)
    original = root.parent.parent / "SHA256SUMS"
    inventory = checked_file(root,"archive-SHA256SUMS") if (root/"archive-SHA256SUMS").exists() else original
    if sources.sha256(inventory) != ARCHIVE_SEAL:
        raise ValueError("incorrect #10616 terminal inventory")
    for name, expected in (("natural-routes-l22.json","eac482740d9596fbced5903e5b5346a059624f96fc652e5af808c674d7a17dad"),
                           ("native-short.json","b0d4f768beeb4a922590bcd29c3af66b1be7853365a0f1a01254f74d31500e30"),
                           ("native-cross-length.json","123bbd7939f41bb2496a911a51f38b1d690e2397d2affd75b70c22aa56c0ca31"),
                           ("original-hidden.json","33ffdb4db18d98c265e224cb40ccf7331a6716527bccabd8fcf8f899fad7073f")):
        sources.sealed_json(checked_file(root,name), expected)
    descriptor = sources.sealed_json(checked_file(root, "raw-windows.json"), RAW_DESCRIPTOR)
    values = {}
    for name, (length, start, sha, tokens) in ARCHIVE.items():
        d = descriptor[name]
        shape = (length - start, VOCAB)
        path = checked_file(root, name + ".f32")
        if (d["shape"] != list(shape) or d["tokens_sha256"] != tokens or d["sha256"] != sha
                or d["path"] != path.name or d["input_length"] != length or d["score_from"] != start
                or d["dtype"] != "<f4" or path.stat().st_size != math.prod(shape) * 4 or sources.sha256(path) != sha):
            raise ValueError("archived native descriptor/raw differs")
        values[name] = np.memmap(path, mode="r", dtype="<f4", shape=shape)
    return values


def normalized_kl(value):
    if not math.isfinite(value) or value < -1e-12:
        raise ValueError("invalid native F64 KL")
    return max(0.0, value)


def ordered_sum(values):
    # np.sum may use a pairwise tree. Accumulate realizes the frozen left fold.
    return float(np.add.accumulate(values, dtype=np.float64)[-1])


def log_prob(row):
    shifted = row - float(row.max())
    return shifted - math.log(ordered_sum(np.exp(shifted)))


def metrics(reference, candidate):
    if (reference.ndim != 2 or candidate.ndim != 2 or reference.shape[1] != candidate.shape[1]
            or not 0 < len(reference) <= len(candidate) or not reference.shape[1]
            or any(rows.dtype != np.dtype("<f4") for rows in (reference, candidate))):
        raise ValueError("invalid native F32 metric shape or dtype")
    for rows in (reference, candidate):
        for first in range(0, len(rows), 32):
            if not np.isfinite(rows[first:first+32]).all():
                raise ValueError("nonfinite native F32 logits")
    kl_total = sq_delta = sq_ref = 0.
    minimum = math.inf
    flips = words = changed = 0
    for index, ref in enumerate(reference):
        other = candidate[index]
        unequal = int(np.count_nonzero(ref.view("<u4") != other.view("<u4")))
        words += unequal
        changed += int(unequal != 0)
        flips += int(ref.argmax() != other.argmax())
        a, b = ref.astype(np.float64), other.astype(np.float64)
        p, q = log_prob(a), log_prob(b)
        row_kl = ordered_sum(np.exp(p) * (p - q))
        minimum = min(minimum, row_kl)
        kl_total += normalized_kl(row_kl)
        sq_delta += ordered_sum(np.square(a-b))
        sq_ref += ordered_sum(np.square(a))
    if not sq_ref or not math.isfinite(sq_ref) or not math.isfinite(sq_delta):
        raise ValueError("invalid native F64 reference norm")
    return {"rows": len(reference), "extended_rows": len(candidate), "vocab": reference.shape[1],
            "finite": True, "argmax_disagreements": flips, "different_rows": changed, "different_words": words,
            "raw_min_kl": minimum, "kl": normalized_kl(kl_total / len(reference)),
            "relative_logit_l2": math.sqrt(sq_delta / sq_ref)}


def bounded(result):
    return (result["finite"] is True and type(result["argmax_disagreements"]) is int
            and result["argmax_disagreements"] == 0 and all(
                math.isfinite(result[key]) and math.copysign(1., result[key]) > 0 and result[key] <= limit
                for key, limit in (("kl", LIMITS["kl_max"]), ("relative_logit_l2", LIMITS["relative_logit_l2_max"]))))


def metric_runtime():
    """Bind the offline archive job's actual IEEE mode and executable math libraries."""
    from numpy._core import _multiarray_umath
    libm = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if line.split()[-1].endswith("/libm.so.6")}
    if len(libm) != 1 or ctypes.CDLL(None).fegetround() != 0:
        raise ValueError("native metric requires known libm and round-to-nearest")
    return {"numpy":np.__version__, "python":platform.python_version(), "arch":platform.machine(),
            "rounding":"nearest-even", "libm_sha256":sources.sha256(libm.pop()),
            "numpy_core_sha256":sources.sha256(_multiarray_umath.__file__),
            "enabled_simd":sorted(k for k,v in _multiarray_umath.__cpu_features__.items() if v),
            "metric_source_sha256":sources.sha256(__file__)}


def staged_agreement(root):
    """A different architecture may consume the reviewed metric receipt without re-running the math."""
    path = checked_file(root, "agreement.json")
    proof = json.loads(path.read_bytes())
    if proof.get("metric_runtime", {}).get("metric_source_sha256") != sources.sha256(__file__) or not bounded(proof):
        raise ValueError("archived native numerical receipt differs")
    return proof


def archived_agreement(root):
    arrays = archived_arrays(root)
    result = metrics(arrays["prefix_short"], arrays["prefix_extended"])
    if not bounded(result):
        raise ValueError("archived native cross-length numerical gate failed")
    return {"schema": "cuteafd.qwen4_moe.native-cross-length/1", "archive_seal_sha256": ARCHIVE_SEAL,
            "descriptor_sha256": RAW_DESCRIPTOR, "archive_source":"2397092089010313f2837a68d13721fc440573af",
            "archive_packet_sha256":"9dde522166dbb1bf48fbdf6c252ce4aa8664bf4850115b60e72fe1db004447a0",
            "archive_runner_sha256":"01dc6cefc47a3602e95d31c9b3f1600c978e8e3f3eade26de9b6d8533308a1fe",
            "lengths": [576, 640], "score_from": 64,
            "tokens_sha256": [ARCHIVE[key][3] for key in ("prefix_short", "prefix_extended")],
            "logits_sha256": [ARCHIVE[key][2] for key in ("prefix_short", "prefix_extended")],
            "metric_spec": METRIC, "metric_runtime": metric_runtime(), **result, "passed": True}


def first_different_word(reference, actual):
    for index, (left, right) in enumerate(zip(reference, actual, strict=True)):
        a, b = left.view("<u4"), right.view("<u4")
        ids = np.flatnonzero(a != b)
        if ids.size:
            vocab = int(ids[0])
            return {"scored_row":index, "vocab_id":vocab, "expected_bits":int(a[vocab]), "actual_bits":int(b[vocab])}
    return None


def same_length_bytes(raw, hidden_sha, logits):
    if logits.dtype != np.dtype("<f4") or logits.shape != raw.shape:
        raise ValueError("production native S512 replay differs in dtype or shape")
    first = first_different_word(raw, logits)
    if hidden_sha != SHORT_HIDDEN or first is not None:
        raise ValueError(f"production native S512 replay differs: hidden={hidden_sha} first_word={first}")
    sha = hashlib.sha256(memoryview(np.ascontiguousarray(logits))).hexdigest()
    if sha != SHORT_LOGITS:
        raise ValueError("production native S512 logit hash differs")
    return sha


def verify_canary(root, hidden_sha, layer_hashes, logits):
    if (len(layer_hashes) != 40 or any(not sources.digest_is_sha256(s) for s in layer_hashes)
            or layer_hashes[-1] != hidden_sha):
        raise ValueError("production native S512 layer replay differs")
    raw = archived_arrays(root)["official_short"]
    sha = same_length_bytes(raw, hidden_sha, logits)
    return {"schema": "cuteafd.qwen4_moe.native-same-length/1", "passed": True, "finite": True,
            "input_length": 512, "head_rows": 512, "rows": 511, "vocab": VOCAB,
            "tokens_sha256": SHORT_TOKENS, "hidden_sha256": hidden_sha, "layer_hidden_sha256": layer_hashes,
            "logits_sha256": sha, "kl": 0., "relative_logit_l2": 0., "argmax_disagreements": 0}
