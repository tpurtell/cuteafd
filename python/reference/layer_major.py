"""Layer-major F32 fidelity golden runner shared by families built on model.py adapters.

One decoder layer is resident at a time; every window's residual stream (and any
cross-layer family state) is a durable NVMe file. Only an atomic, fsynced
``latest.json`` advances resume, so an interruption loses at most one layer.
Prefix qualification runs this same loop on two prefixes of one window first
(shared ``qualify_prefix``), plus an independent untiled official-geometry arm on a
short window whose logits must agree with the fixed-geometry arm.

A family supplies a ``Family`` object:
  name, config, checkpoint, layers (count),
  layer_tensors(index) -> checkpoint tensor names the layer reads,
  load_layer(index) -> module, release_layer(module),
  embed(tokens) -> [1, T, H] F32, forward(module, index, hidden, carry) -> (hidden, carry),
  carry_reads(index) -> optional: the only carried tensors this layer loads (default all);
  forward still returns every live name, with the unread ones listed in ``reuse``,
  final(hidden), official_final(hidden) -> F32 logits rows,
  geometry() context, official_geometry() context,
  provenance() -> dict, observe(module, index) -> context yielding per-window extras.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from fidelity_windows import (admit_reference_memory, canonical, finish_golden, load_set,
                              log_reference_cuda_memory, verify_snapshot, write_scored_logits)

HEADROOM = 100 * 2 ** 30
# Reference device; CPU only for the synthetic contract tests.
DEVICE = "cuda"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 2 ** 20), b""):
            value.update(block)
    return value.hexdigest()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


class LayerState:
    """Durable per-window tensors after each committed layer (hidden + family carry)."""

    def __init__(self, root, binding):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        latest = self.root / "latest.json"
        self.latest = json.loads(latest.read_bytes()) if latest.exists() else None
        if self.latest and self.latest["binding"] != binding:
            raise ValueError("resume source, set, arithmetic or runtime differs")
        self.binding = binding
        if self.latest:
            for entry in self.latest["windows"].values():
                for blob in entry.values():
                    self.verify(blob)
            # A crash between the last commit and its cleanup must not cost begin() its headroom.
            self.prune()
        else:
            # Without a committed state, a run can only have died while writing the first one:
            # its windows' files in layer000. Anything else here is not known to be ours.
            for path in (self.root / "layer000").glob("*.bin"):
                if any(path.name.startswith(f"{wid}.") for wid in binding.get("windows", ())):
                    path.unlink()

    def contained(self, name):
        path = self.root / name
        if not path.resolve().is_relative_to(self.root.resolve()) or path.is_symlink():
            raise ValueError("unsafe reference state path")
        return path

    def verify(self, blob):
        path = self.contained(blob["path"])
        if path.stat().st_size != blob["bytes"] or digest(path) != blob["sha256"]:
            raise ValueError("reference state blob differs")
        return path

    def load(self, wid, device=None, names=None):
        import numpy as np
        import torch
        values = {}
        for name, blob in self.latest["windows"][wid].items():
            if names is not None and name not in names:
                continue
            raw = np.fromfile(self.contained(blob["path"]), dtype=np.dtype(blob["dtype"]))
            values[name] = torch.from_numpy(raw.reshape(blob["shape"])).to(device or DEVICE)
        return values

    def begin(self, layer):
        if shutil.disk_usage(self.root).free < self.binding["state_bytes_per_layer"] + HEADROOM:
            raise ValueError("reference state write would violate 100 GiB NVMe headroom")
        folder = self.root / ("layer%03d" % (layer + 1))
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir()
        previous = self.latest["checks"] if self.latest else []
        return {"schema": "cuteafd.layer-major.state/1", "binding": self.binding, "layer": layer,
                "folder": folder.name, "windows": {}, "checks": list(previous),
                "seconds_per_layer": list(self.latest.get("seconds_per_layer", [])) if self.latest else []}

    def save(self, pending, wid, values, reuse=()):
        """Write this window's tensors; names in ``reuse`` keep the previous layer's blob."""
        import torch
        entry = {}
        for name, value in values.items():
            if name in reuse:
                entry[name] = self.latest["windows"][wid][name]
                continue
            if value.dtype == torch.float32 and not torch.isfinite(value).all():
                raise ValueError(f"reference state {name} must remain finite")
            array = value.detach().cpu().contiguous().numpy()
            path = self.root / pending["folder"] / f"{wid}.{name}.bin"
            with path.open("wb") as stream:
                array.tofile(stream)
                stream.flush()
                os.fsync(stream.fileno())
            entry[name] = {"path": str(path.relative_to(self.root)), "bytes": path.stat().st_size,
                           "sha256": digest(path), "dtype": array.dtype.str, "shape": list(array.shape)}
        pending["windows"][wid] = entry

    def commit(self, pending):
        sync_directory(self.root / pending["folder"])
        atomic_json(self.root / "latest.json", pending)
        self.latest = pending
        self.prune()

    def prune(self):
        """Delete what the committed state does not reference; a folder kept alive by a
        carried tensor still gives up its other files (the residual stream of that layer)."""
        live = {b["path"] for w in self.latest["windows"].values() for b in w.values()}
        folders = {Path(path).parts[0] for path in live}
        for folder in self.root.glob("layer*"):
            if not folder.is_dir():
                continue
            if folder.name not in folders:
                shutil.rmtree(folder)
                continue
            for path in folder.iterdir():
                if str(path.relative_to(self.root)) not in live:
                    path.unlink()


def window_tokens(window):
    return len(window["tokens"])


def trace_window(manifest, window_id, tokens):
    """Select the identical prefix used by native diagnostics, never alter the source set."""
    matches = [w for w in manifest["windows"] if w["id"] == window_id]
    if len(matches) != 1:
        raise ValueError(f"activation trace needs one matching window id: {window_id}")
    if tokens < 1 or tokens > len(matches[0]["tokens"]):
        raise ValueError("activation trace token count exceeds the selected window")
    window = copy.deepcopy(matches[0])
    window["tokens"] = window["tokens"][:tokens]
    window["roles"] = window.get("roles", ["ctx"] * tokens)[:tokens]
    return window


def run_trace(a, family, manifest):
    """Diagnostic-only single prefix: no golden or resumable layer-state publication."""
    if getattr(a, "prefix_only", False) or getattr(a, "_prefix_probe", False):
        raise ValueError("activation trace cannot run with golden prefix qualification")
    if a.out.exists():
        raise ValueError("activation trace refuses a normal golden output directory")
    window = trace_window(manifest, os.environ["CUTEAFD_ACTIVATION_TRACE_WINDOW"],
                          int(os.environ["CUTEAFD_ACTIVATION_TRACE_TOKENS"]))
    position = int(os.environ["CUTEAFD_ACTIVATION_TRACE_POSITION"])
    if not 0 <= position < len(window["tokens"]):
        raise ValueError("activation trace position is outside the selected prefix")
    if Path(os.environ["CUTEAFD_ACTIVATION_TRACE_DIR"]).resolve() != a.out.resolve():
        raise ValueError("activation trace output must equal CUTEAFD_ACTIVATION_TRACE_DIR")
    import torch
    family.configure()
    torch.manual_seed(0)
    with torch.inference_mode():
        wait_for_tensors(family, family.outer_tensors("embed"), getattr(a, "wait_shards", 0))
        hidden = family.embed(window["tokens"])
        family.release_outer()
        for index in range(family.layers):
            wait_for_shards(family, index, getattr(a, "wait_shards", 0))
            family.check_layer(index)
            if DEVICE == "cuda":
                admit_reference_memory(torch.cuda, family.layer_bytes(index) + family.work_bytes(len(window["tokens"])))
            module = family.load_layer(index)
            with family.geometry():
                hidden, _, _ = family.forward(module, index, hidden, {})
            family.release_layer(module)
            del module
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        if hasattr(family, "finish_trace"):
            wait_for_tensors(family, family.outer_tensors("final"), getattr(a, "wait_shards", 0))
            family.finish_trace(hidden, position, a.out)
    return {"diagnostic": True, "window": window["id"], "tokens": len(window["tokens"])}


def reference_geometry(a, family, manifest):
    geometry = getattr(a, "geometry", "tiled")
    if geometry == "auto":
        topk = getattr(family.config, "index_topk", None)
        geometry = ("official-full" if topk is not None and any(
            w.get("media") and window_tokens(w) > topk for w in manifest["windows"]) else "tiled")
    if geometry == "independent-windows" and family.name == "ergo":
        if getattr(a, "prefix_only", False) or getattr(a, "_prefix_probe", False):
            raise ValueError("independent windows do not use tiled qualification")
        return geometry
    if geometry not in ("tiled", "official-full"):
        raise ValueError("unsupported reference geometry")
    if geometry == "official-full" and (getattr(a, "prefix_only", False) or getattr(a, "_prefix_probe", False)):
        raise ValueError("official-full does not use a tiled prefix qualification")
    if geometry != "official-full" and getattr(a, "official_state", None):
        raise ValueError("official state equality requires official-full")
    return geometry


def official_state_equality(path, state, manifest, snapshot):
    """Compare against the retained ground-truth stream, not a reconstructed state."""
    import numpy as np
    saved = json.loads(Path(path).read_bytes())
    if (saved["binding"]["snapshot_identity"] != snapshot or saved["layer"] != state.latest["layer"]
            or len(manifest["windows"]) != 1):
        raise ValueError("official equality snapshot, layer or window count differs")
    window = manifest["windows"][0]
    if saved["binding"]["windows"].get("official_short") != hashlib.sha256(canonical(window["tokens"])).hexdigest():
        raise ValueError("official equality tokens differ")
    old = saved["windows"]["official_short"]["hidden"]
    root = Path(path).parent.resolve()
    blob = (root / old["path"]).resolve()
    if not blob.is_relative_to(root) or blob.stat().st_size != old["bytes"] or digest(blob) != old["sha256"]:
        raise ValueError("saved official hidden state differs")
    new = state.latest["windows"][window["id"]]["hidden"]
    passed = all(new[k] == old[k] for k in ("bytes", "sha256", "dtype", "shape"))
    proof = {"schema": "cuteafd.reference.official-equality/1", "passed": passed,
             "saved_state_sha256": digest(path), "saved_hidden_sha256": old["sha256"],
             "actual_hidden_sha256": new["sha256"], "shape": new["shape"],
             "snapshot_identity": snapshot, "tokens": len(window["tokens"])}
    if not passed:
        proof["different_values"] = int(np.count_nonzero(
            np.fromfile(blob, dtype=old["dtype"]) != np.fromfile(state.contained(new["path"]), dtype=new["dtype"])))
    return proof


def exit_token_bytes(window):
    """`window`'s tokens as the int32 little-endian bytes of an exit's `tokens.bin`."""
    import array
    import sys

    values = array.array("i", window["tokens"])
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def check_exit_tokens(path, window):
    """Refuse an existing `tokens.bin` that holds other tokens than `window`'s: a reused
    output folder must not pair new exits with an old window's anchors."""
    if Path(path).read_bytes() != exit_token_bytes(window):
        raise ValueError(f"{path} holds other tokens than window {window['id']}; use a fresh --out")


def require_resumed_exits(root, windows, exits, completed):
    """On resume, every requested exit layer at or below `completed` ran in an earlier run:
    its capture must already exist for every window, beside matching tokens, or the run
    refuses instead of finishing without it."""
    for layer in sorted(layer for layer in exits if layer <= completed):
        for window in windows:
            folder = Path(root) / window["id"]
            if not (folder / f"layer{layer:02d}.bin").is_file() or not (folder / "tokens.bin").is_file():
                raise ValueError(f"exit layer {layer} of window {window['id']} completed in an earlier run "
                                 f"without its capture; rerun with a fresh --out")
            check_exit_tokens(folder / "tokens.bin", window)


def write_exit(root, window, layer, hidden):
    """Residual exit of `layer` for `window` as `root/<id>/layerNN.bin` [T, hidden] BF16
    (round to nearest even) beside its `tokens.bin` (int32): the engine's tap layout.
    Written atomically, so a resumed run never leaves a torn exit."""
    import torch

    folder = Path(root) / window["id"]
    folder.mkdir(parents=True, exist_ok=True)
    tokens = folder / "tokens.bin"
    if tokens.exists():
        check_exit_tokens(tokens, window)
    else:
        partial = tokens.with_suffix(".partial")
        torch.tensor(window["tokens"], dtype=torch.int32).numpy().tofile(partial)
        os.replace(partial, tokens)
    rows = hidden.reshape(-1, hidden.shape[-1])
    if rows.shape[0] != len(window["tokens"]):
        raise ValueError(f"exit of layer {layer} has {rows.shape[0]} rows for {len(window['tokens'])} tokens")
    path = folder / f"layer{layer:02d}.bin"
    partial = path.with_suffix(".partial")
    rows.float().to(torch.bfloat16).view(torch.int16).cpu().numpy().tofile(partial)
    os.replace(partial, path)
    return path


def embed_window(family, window, features=None):
    """Replace only native image span rows before any decoder layer runs."""
    if hasattr(family, "embed_media"):
        # Families whose embedding expands to residual streams inject before expansion.
        return family.embed_media(window, features)
    hidden = family.embed(window["tokens"])
    for span in window.get("media", []):
        if features is None or span["key"] not in features:
            raise ValueError("missing official image features")
        value = features[span["key"]]
        start, stop = span["start"], span["start"] + span["len"]
        if (start < 0 or stop > hidden.shape[1]
                or tuple(value.shape) != (span["len"], hidden.shape[-1])):
            raise ValueError("official image features differ from native span extent")
        hidden[0, start:stop].copy_(value.to(device=hidden.device, dtype=hidden.dtype))
    return hidden


def run(a, family, *, extras_root=None, media_adapter=None):
    """Full layer-major panel (or a nested prefix probe) for one family."""
    import numpy as np
    import torch
    import tokenizers
    if getattr(family, "standalone_torch", False):
        transformers_version = None
    else:
        import transformers
        transformers_version = transformers.__version__
    from shape_invariant import qualify

    trace = os.environ.get("CUTEAFD_ACTIVATION_TRACE_POSITION") is not None
    trace_selection = (os.environ.get("CUTEAFD_ACTIVATION_TRACE_WINDOW"),
                       os.environ.get("CUTEAFD_ACTIVATION_TRACE_TOKENS"))
    if trace or any(value is not None for value in trace_selection):
        if not trace or not all(value is not None for value in trace_selection):
            raise ValueError("activation trace requires position, window id and token count together")
        manifest = load_set(a.windows)
        if manifest["family"] != family.name or any(w.get("media") for w in manifest["windows"]):
            raise ValueError("activation trace requires the family's own text panel")
        verify_snapshot(manifest, a.snapshot)
        return run_trace(a, family, manifest)

    checking = getattr(a, "_prefix_probe", False)
    pilot_layers = getattr(a, "pilot_layers", None)
    # The prefix probe inherits the panel's arguments; exits belong to the panel only.
    exits = set() if checking else set(getattr(a, "exits", None) or ())
    if not all(0 <= layer < family.layers for layer in exits):
        raise ValueError(f"exit layers {sorted(exits)} must lie inside 0..{family.layers - 1}")
    started = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    arithmetic = family.configure()
    torch.manual_seed(0)
    manifest = load_set(a.windows)
    geometry = reference_geometry(a, family, manifest)
    official_full = geometry == "official-full"
    if manifest["family"] != family.name:
        raise ValueError(f"{family.name} golden supports only its own panel")
    media_present = any(w.get("media") for w in manifest["windows"])
    if media_present and (media_adapter is None or not getattr(a, "media", False)):
        raise ValueError(f"{family.name} media requires an official adapter and explicit --media")
    if media_present:
        media_adapter.validate_spans(manifest, a.snapshot)
    snapshot = verify_snapshot(manifest, a.snapshot)
    independent = None
    if geometry == "independent-windows":
        from families.ergo.window_reference import IndependentWindows, independent_geometry
        independent = IndependentWindows(a, family, manifest, snapshot)
    # Header-only preflight for every layer already downloaded; the rest are
    # checked right after their shards complete, before any of their bytes load.
    present = [i for i in range(family.layers) if not pending_shards(family, i)]
    for index in present:
        family.check_layer(index)
    print(f"native shape preflight passed for {len(present)}/{family.layers} downloaded layers", flush=True)
    pins = family.provenance()
    if media_present:
        pins = {**pins, "media": media_adapter.provenance(a, manifest)}
    marker = a.out / "qualified-gate.json"
    if official_full or independent or pilot_layers is not None:
        proof = None
    elif not checking and marker.exists():
        # Resume: the prefix proof and official arm already passed for this exact binding.
        gate = json.loads(marker.read_bytes())
        proof = json.loads((a.out / "prefix-qualification.json").read_bytes())
        if (gate.get("set_sha256") != manifest["set_sha256"] or gate.get("source_pin") != pins
                or hashlib.sha256(canonical(proof)).hexdigest() != gate.get("proof_sha256")):
            raise ValueError("stale prefix qualification; remove the output directory to requalify")
        print(f"reusing prefix qualification {gate['gate']}", flush=True)
    else:
        proof = qualify(a, manifest, lambda probe: run(probe, family, extras_root=None, media_adapter=media_adapter))
        if not checking:
            gates = [g for g in a.out.glob("prefix-gate-*") if g.is_dir()
                     and (g / "qualification.json").exists()
                     and json.loads((g / "qualification.json").read_bytes()) == proof]
            if len(gates) != 1 or not (gates[0] / "official-forward.json").exists():
                raise ValueError("cannot identify the passing prefix gate")
            atomic_json(marker, {"gate": gates[0].name, "set_sha256": manifest["set_sha256"], "source_pin": pins,
                                 "proof_sha256": hashlib.sha256(canonical(proof)).hexdigest()})
    if getattr(a, "prefix_only", False) and not checking:
        print("prefix qualification only; no full panel", flush=True)
        return proof
    windows = copy.deepcopy(manifest["windows"])
    if independent:
        windows.append(independent.anchor)
    if checking:
        # Independent unmodified-geometry arm on a short official window.
        source = copy.deepcopy(windows[0])
        media_end = max([0] + [s["start"] + s["len"] for s in source.get("media", [])])
        length = min(len(source["tokens"]), max(getattr(a, "official_tokens", 512), media_end + 1))
        for name in ("official_short", "adapted_short"):
            short = copy.deepcopy(source)
            short.update(id=name, tokens=source["tokens"][:length], score_from=1, roles=["ctx"] * length)
            windows.append(short)
    state_root = a.out.parent / (a.out.name + "-layer-state")
    binding = {"set_sha256": manifest["set_sha256"], "source_pin": pins, "snapshot_identity": snapshot,
               "torch": torch.__version__, "transformers": transformers_version,
               "compute_capability": list(torch.cuda.get_device_capability()) if DEVICE == "cuda" else [],
               "image_sha256": os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", ""),
               "arithmetic": arithmetic, "state_dtype": "float32",
               **({"geometry": geometry} if official_full or independent else {}),
               **(independent.bindings if independent else {}),
               **({"taps": family.taps} if getattr(family, "taps", None) else {}),
               "state_bytes_per_layer": sum(family.state_bytes(window_tokens(w)) for w in windows),
               "windows": {w["id"]: hashlib.sha256(canonical(w["tokens"])).hexdigest() for w in windows}}
    state = LayerState(state_root, binding)
    with torch.inference_mode():
        if state.latest is None:
            wait_for_tensors(family, family.outer_tensors("embed"), getattr(a, "wait_shards", 0))
            features = None
            if media_present:
                # Export/release the tower before loading the LM embedding table.
                features, media_identity = media_adapter.window_features(a, manifest)
                atomic_json(a.out / "media-reference.json", media_identity)
            pending = state.begin(-1)
            for window in windows:
                carry = family.initial_carry(window) if hasattr(family, "initial_carry") else {}
                state.save(pending, window["id"], {"hidden": embed_window(family, window, features), **carry})
            del features
            family.release_outer()
            state.commit(pending)
        print(f"resume after layer {state.latest['layer']}; {len(windows)} windows", flush=True)
        require_resumed_exits(a.out / "exits", windows, exits, state.latest["layer"])
        stop = family.layers if pilot_layers is None else pilot_layers
        for index in range(state.latest["layer"] + 1, stop):
            if pilot_layers is None and hasattr(family, "begin_layer_memory"):
                family.begin_layer_memory()
            tick = time.monotonic()
            read_before, read_seconds_before = family.checkpoint.read_bytes, family.checkpoint.read_seconds
            wait_for_shards(family, index, getattr(a, "wait_shards", 0))
            family.check_layer(index)
            if DEVICE == "cuda":
                tokens = max(window_tokens(w) for w in windows)
                work = family.work_bytes(tokens)
                if independent:
                    work = max(independent.work_bytes(family, window_tokens(w)) for w in windows)
                elif official_full:
                    # Conservative live bound: eager attention and DSA score buffers.
                    heads = family.config.num_attention_heads
                    index_heads = getattr(family.config, "index_n_heads", 0)
                    work += tokens * tokens * 4 * (3 * heads + 2 * index_heads)
                admit_reference_memory(torch.cuda, family.layer_bytes(index) + work)
            module = family.load_layer(index)
            load_seconds = time.monotonic() - tick
            pending = state.begin(index)
            short = {}
            extras = {}
            for window in windows:
                wid = window["id"]
                reads = {"hidden", *family.carry_reads(index)} if hasattr(family, "carry_reads") else None
                values = state.load(wid, names=reads)
                hidden = values.pop("hidden")
                official = official_full or wid == "official_short"
                context = family.official_geometry() if official else family.geometry()
                if independent:
                    context = independent_geometry(family.vendor, window_tokens(window))
                with context, family.observe(module, index) as observed:
                    hidden, carry, reuse = family.forward(module, index, hidden, values)
                state.save(pending, wid, {"hidden": hidden, **carry}, reuse=reuse)
                if index in exits:
                    write_exit(a.out / "exits", window, index, hidden)
                if getattr(family, "taps", None) and not checking:
                    family.tap(a.out / "taps", window, index, hidden)
                if observed is not None and extras_root is not None and not checking:
                    extras[wid] = observed
                if checking and wid in ("official_short", "adapted_short"):
                    short[wid] = hidden.float().cpu()
                del hidden, carry, values
                if DEVICE == "cuda":
                    # GB10 shares memory with the host: return cached blocks between windows.
                    torch.cuda.empty_cache()
            if short:
                difference = short["official_short"] - short["adapted_short"]
                pending["checks"].append({"layer": index, "max_abs_hidden_difference": difference.abs().max().item(),
                                          "relative_hidden_l2": (difference.norm() /
                                              short["official_short"].norm().clamp_min(1e-30)).item()})
            if extras:
                family.write_extras(extras_root, index, extras, windows)
            seconds = time.monotonic() - tick
            pending["seconds_per_layer"].append({
                "layer": index, "seconds": seconds, "load_seconds": load_seconds,
                "read_bytes": family.checkpoint.read_bytes - read_before,
                "read_seconds": family.checkpoint.read_seconds - read_seconds_before})
            state.commit(pending)
            family.release_layer(module)
            del module
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
                log_reference_cuda_memory(torch.cuda, f"after layer {index}")
            print(f"layer {index + 1}/{family.layers} committed; {seconds:.1f}s (load {load_seconds:.1f}s); "
                  f"read {(family.checkpoint.read_bytes - read_before) / 1e9:.2f} GB", flush=True)
            if pilot_layers is None and hasattr(family, "end_layer_memory"):
                family.end_layer_memory("prefix" if checking else "panel", index)
        if pilot_layers is not None:
            return state.latest["seconds_per_layer"]
        wait_for_tensors(family, family.outer_tensors("final"), getattr(a, "wait_shards", 0))
        equality = None
        if official_full and getattr(a, "official_state", None):
            equality = official_state_equality(a.official_state, state, manifest, snapshot)
            atomic_json(a.out / "official-equality.json", equality)
            if not equality["passed"]:
                raise ValueError("official-full hidden state is not byte-identical to saved official arm")
        family.load_final()
        entries, short_logits = [], {}
        total_nll, total_rows = 0.0, 0
        for window in windows:
            wid = window["id"]
            hidden = state.load(wid, names={"hidden"})["hidden"]
            if independent and wid == independent.anchor_id:
                native_anchor = independent.compare_anchor(family, hidden, state, a.out / "native-anchor")
                del hidden
                continue
            start = window["score_from"]
            selected = hidden[0, start - 1:len(window["tokens"]) - 1]
            if official_full or independent:
                full_logits = family.official_final(hidden[0]).float().cpu().numpy()
                logits = full_logits[start - 1:len(window["tokens"]) - 1].copy()
                if equality is not None:
                    tiled_logits = family.final(hidden[0, :-1]).float().cpu().numpy()
                    equality["head_comparison"] = {"rows": len(tiled_logits),
                        **logit_comparison(full_logits[:-1], tiled_logits)}
                    atomic_json(a.out / "official-equality.json", equality)
                    del tiled_logits
                del full_logits
            else:
                use_official_head = wid == "official_short" and getattr(family, "compare_official_head", False)
                head = family.official_final if use_official_head else family.final
                logits = head(selected).float().cpu().numpy()
            if not np.isfinite(logits).all():
                raise ValueError("non-finite reference logits")
            if wid in ("official_short", "adapted_short"):
                short_logits[wid] = logits
            else:
                entry = write_scored_logits(a.out, window, logits)
                atomic_json(a.out / entry["path"] / "meta.json", entry)
                entries.append(entry)
                total_nll += entry["nll"] * entry["scored_tokens"]
                total_rows += entry["scored_tokens"]
            del hidden, selected, logits
        family.release_final()
    if official_full or independent:
        comparison = None
    elif checking:
        comparison = official_check(a.out, short_logits, state.latest["checks"], getattr(family, "geometry_comparison", None))
    else:
        evidence = a.out / json.loads(marker.read_bytes())["gate"] / "official-forward.json"
        if not evidence.exists():
            raise ValueError("missing independent official-geometry evidence")
        comparison = json.loads(evidence.read_bytes())
        shutil.copyfile(evidence, a.out / "official-forward.json")
    geometry_meta = ({"geometry": geometry, "official_full": {
        "schema": "cuteafd.reference.official-full/1", "family": family.name,
        "set_sha256": manifest["set_sha256"], "snapshot_identity": snapshot,
        "layers": family.layers, "completed_layers": state.latest["layer"] + 1,
        "tiling": False, "head": "full-length",
        "windows": {w["id"]: {"tokens": window_tokens(w),
            "tokens_sha256": hashlib.sha256(canonical(w["tokens"])).hexdigest()} for w in windows}}}
        if official_full else {"prefix_qualification": proof, "fixed_rows": 128, "official_forward": comparison})
    golden_meta = family.golden_meta()
    if independent:
        geometry_meta = {"geometry":geometry, "independent_windows":independent.proof(state.latest["layer"] + 1, native_anchor)}
        atomic_json(a.out / "attention-qualification.json", independent.receipt)
        atomic_json(a.out / "official-anchor.json", native_anchor)
        golden_meta["reference"] = "Independent checkpoint-native BF16 windows with full-length router, expert and vocabulary-head arithmetic"
    elif official_full:
        golden_meta["reference"] = "official-full: unchanged official decoder layers and full-length head; layer-streamed weights"
        golden_meta["root_arithmetic"] = {**golden_meta["root_arithmetic"], "geometry": "official-full",
            "arithmetic": arithmetic, "tiling": False}
    finish_golden(a.out, manifest, entries, snapshot_identity=snapshot, source_pin=pins,
                  nll=total_nll / total_rows, scored_tokens=total_rows, seconds=time.monotonic() - started,
                  seconds_per_layer=state.latest["seconds_per_layer"],
                  torch=torch.__version__, transformers=transformers_version, tokenizers=tokenizers.__version__,
                  attention="eager", mtp=False, use_cache=False, **geometry_meta,
                  arithmetic=arithmetic, **golden_meta,
                  harness_commit=os.environ.get("CUTEAFD_REFERENCE_HARNESS_COMMIT", ""),
                  platform={"capability": list(torch.cuda.get_device_capability()),
                            "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}
                  if DEVICE == "cuda" else {"device": DEVICE})
    print(f"reference NLL {total_nll / total_rows:.12f}; {total_rows} scored rows", flush=True)
    return proof


def shard_complete(path):
    """A shard is readable once its size reaches the header's declared data extent."""
    import struct
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            count = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(count))
    except (OSError, ValueError, struct.error):
        return False
    end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    return size == 8 + count + end


def pending_shards(family, index):
    return missing_shards(family, family.tensors(index))


def missing_shards(family, names):
    shards = sorted({family.checkpoint.index[n] for n in names})
    return [s for s in shards if not shard_complete(family.checkpoint.snapshot / s)]


def wait_for_tensors(family, names, timeout):
    deadline = time.monotonic() + timeout
    while missing_shards(family, names):
        if time.monotonic() >= deadline:
            raise ValueError(f"outer tensors not downloaded: {missing_shards(family, names)[:4]}")
        time.sleep(120)


def wait_for_shards(family, index, timeout):
    """Block (sleeping, not spinning) until every shard the layer reads is complete."""
    deadline = time.monotonic() + timeout
    announced = False
    while True:
        pending = pending_shards(family, index)
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise ValueError(f"layer {index} shards not complete: {pending[:4]}")
        if not announced:
            print(f"layer {index} waiting for {len(pending)} shard(s): {pending[:4]}", flush=True)
            announced = True
        time.sleep(120)


def logit_comparison(native, adapted):
    """Bound host workspaces while comparing full-vocabulary head outputs."""
    import numpy as np
    kl, max_kl, disagreements, square_error, square_norm, maximum = 0.0, 0.0, 0, 0.0, 0.0, 0.0
    for start in range(0, len(native), 32):
        left = native[start:start + 32].astype(np.float64)
        right = adapted[start:start + 32].astype(np.float64)
        difference = left - right
        maximum = max(maximum, float(np.abs(difference).max()))
        square_error += float(np.square(difference).sum())
        square_norm += float(np.square(left).sum())
        disagreements += int(np.count_nonzero(left.argmax(-1) != right.argmax(-1)))
        left -= np.logaddexp.reduce(left, axis=-1, keepdims=True)
        right -= np.logaddexp.reduce(right, axis=-1, keepdims=True)
        rows = (np.exp(left) * (left - right)).sum(-1)
        kl += float(rows.sum())
        max_kl = max(max_kl, float(rows.max()))
    return {"kl": kl / len(native), "max_kl": max_kl, "top1": 1 - disagreements / len(native),
            "relative_logit_l2": (square_error / max(square_norm, 1e-60)) ** .5,
            "max_abs_logit_difference": maximum}


def official_check(out, logits, per_layer, comparison=None):
    """Untiled official geometry vs fixed geometry on the same short window."""
    import numpy as np
    native, adapted = logits["official_short"], logits["adapted_short"]
    logp = native.astype(np.float64)
    candidate = adapted.astype(np.float64)
    logp -= np.logaddexp.reduce(logp, axis=-1, keepdims=True)
    candidate -= np.logaddexp.reduce(candidate, axis=-1, keepdims=True)
    kl = float((np.exp(logp) * (logp - candidate)).sum(-1).mean())
    top1 = float(np.mean(native.argmax(-1) == adapted.argmax(-1)))
    relative = float(np.linalg.norm(native - adapted) / max(np.linalg.norm(native), 1e-30))
    result = {"schema": "cuteafd.layer-major.official-forward/1", "tokens": len(native),
              "top1": top1, "kl": kl, "relative_logit_l2": relative,
              "max_abs_logit_difference": float(np.abs(native - adapted).max()),
              "comparison": comparison or "independent streams: official eager attention, official linears, official indexer "
                            "versus fixed-M128 linears and 128-row causal tiles; same checkpoint weights and family arithmetic",
              "passed": top1 >= .99 and kl <= 1e-4 and relative <= .01,
              "limits": {"top1_min": .99, "kl_max": 1e-4, "relative_logit_l2_max": .01},
              "layers": per_layer}
    atomic_json(out / "official-forward.json", result)
    print(f"official-geometry check: top1 {top1:.4f} kl {kl:.3e} rel {relative:.3e}", flush=True)
    if not result["passed"]:
        raise ValueError("official-geometry numerical check failed")
    return result


def no_observation(module, index):
    return nullcontext(None)
