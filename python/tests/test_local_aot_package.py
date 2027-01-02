"""CPU dev-image integration gate with CUTEAFD_TEST_AOT_RESOLVER=/path/to/cuteafd-aot-resolve.

Build cuteafd-aot-cache-gc beside the resolver and run with a build slot.
Uses actual exporter predictions, worker slots, DSOs, dense objects, the Rust
single-flight path and a Python-free offline reuse check.
Set CUTEAFD_TEST_AOT_LINK_IMAGE to the matching installed coordinator image root
(e.g. /opt/cuteafd) with share/SOURCE_HASHES.json for dense replay, exact/live + V4.1 linking, ABI and L1 group reuse.
"""
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pytest


def check_dense_replay(image, args, env):
    # Exercise the installed recorder and Rust evaluator on the same real
    # prediction. Mutate a private copy of the index, never the installed kit.
    resolver, root, _, _, family, role, metadata, program, *options = args
    l1 = root / "replay"
    staged = root / "image"
    l1.mkdir()
    (staged / "share").mkdir(parents=True)
    (staged / "python").symlink_to(image / "python")
    index = staged / "share/SOURCE_HASHES.json"
    for file in [index.name, "AOT_TOOLCHAIN_IDENTITY.json"]:
        shutil.copyfile(image / "share" / file, staged / "share" / file)
    command = [resolver, l1, "installed", staged, family, role, metadata, program]
    with (root / "replay.log").open("w+") as log:
        def launch():
            return subprocess.Popen([*command, *options], env=env, stdout=subprocess.PIPE, stderr=log, text=True)

        with launch() as first, launch() as second:
            a, _ = first.communicate()
            b, _ = second.communicate()
            log.seek(0)
            progress = log.read()
            assert first.returncode == second.returncode == 0, progress
            assert a == b and progress.count("[aot] compiling dense ") == 1
    package = Path(a.strip())
    receipt, = (l1 / "identities").glob("*/*/*.json")
    assert receipt.stem == package.parent.name
    inputs = json.loads(receipt.read_bytes())
    assert inputs["object_sha256"] == hashlib.sha256((package / f"{program}.o").read_bytes()).hexdigest()
    assert not any((l1 / ".tmp").iterdir())
    offline = dict(env, PATH="", PYTHON="/nonexistent/python", CUTEAFD_AOT_OFFLINE="1")
    assert subprocess.check_output(command, env=offline, text=True) == a

    def refuse(reason, **settings):
        result = subprocess.run(command, env={**offline, **settings}, text=True, capture_output=True)
        assert result.returncode and reason in result.stderr, result.stderr

    refuse("offline dense inputs miss", NVCC_APPEND_FLAGS="--generate-line-info")
    identity = staged / "share/AOT_TOOLCHAIN_IDENTITY.json"
    toolchain = json.loads(identity.read_bytes())
    identity.write_text(json.dumps(dict(toolchain, toolchain_key=hashlib.sha256(b"other toolchain").hexdigest())))
    refuse("offline dense inputs miss")
    shutil.copyfile(image / "share" / identity.name, identity)
    sources = json.loads(index.read_bytes())
    checks = inputs["checks"]
    unrelated = next(k for k in sources["files"] if k.startswith("src:python/") and "file|" + k not in checks)
    changed = hashlib.sha256(b"changed source").hexdigest()
    sources["files"][unrelated] = changed
    index.write_text(json.dumps(sources))
    assert subprocess.check_output(command, env=offline, text=True) == a
    observed = next(key for key in checks if key.startswith("file|src:third_party/sparkinfer/b12x/")
                    and key.endswith(".py") and checks[key])
    sources["files"][observed.removeprefix("file|")] = changed
    index.write_text(json.dumps(sources))
    refuse(observed)
    shutil.copyfile(image / "share" / index.name, index)
    receipt.write_text(json.dumps(dict(inputs, checks={**checks, "unknown|dependency": None})))
    refuse("unknown|dependency")
    receipt.write_text(json.dumps(dict(inputs, identity=dict(inputs["identity"], recipe=None))))
    refuse("dense compiler inputs disagree with prediction")
    legacy = dict(inputs["identity"])
    settings = legacy.pop("static_environment")
    receipt.write_text(json.dumps(dict(inputs, identity=legacy)))
    refuse("dense compiler environment mismatch")
    legacy["static_environment"] = dict(settings, NVCC_APPEND_FLAGS=changed)
    receipt.write_text(json.dumps(dict(inputs, identity=legacy)))
    refuse("dense compiler environment mismatch")
    receipt.write_text(json.dumps(inputs))
    # A symlink to the correct bytes is still an invalid receipt. Count
    # only names that could address a recorded entry.
    saved = receipt.rename(receipt.with_name("saved.json"))
    receipt.symlink_to(saved.name)
    refuse("skipped 1 receipts")
    refuse(f"{receipt.name}: dense inputs file is a symlink")
    saved.replace(receipt)
    # A rollback must skip newer schemas and truncated files. Diagnosis
    # includes the path, with no stale-receipt spam on a later warm hit.
    future = receipt.with_name(changed + ".json")
    future.write_text(json.dumps(dict(inputs, schema=2, new_field=True)))
    warm = subprocess.run(command, env=offline, capture_output=True, text=True)
    assert warm.returncode == 0 and warm.stdout == a and not warm.stderr, warm.stderr
    receipt.write_bytes(b"{")
    refuse("skipped 2 receipts")
    future.unlink()
    refuse(receipt.name)

    def recover():
        # Reordered selectors yield the same prediction and recipe.
        reordered = ["glmf,glimmer" if x == "glimmer,glmf" else x for x in options]
        result = subprocess.run([*command, *reordered], env=env, capture_output=True, text=True)
        assert result.returncode == 0 and result.stdout == a, result.stderr
        assert result.stderr.count("[aot] compiling dense ") == 1
        assert subprocess.check_output(command, env=offline, text=True) == a
        return json.loads(receipt.read_bytes())

    assert recover() == inputs

    # Simulate a previous valid publication with different object bytes
    # whose writer died before replacing its receipt. Appending padding
    # leaves the real ELF sections and their offsets unchanged.
    artifact = package / f"{program}.o"
    with artifact.open("ab") as stream:
        stream.write(b"\0")
    sha = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = package / "manifest.json"
    doc = json.loads(manifest.read_bytes())
    doc["program"]["object_sha256"] = sha
    doc["files"][artifact.name].update(bytes=artifact.stat().st_size, sha256=sha)
    content = json.dumps(doc).encode()
    manifest.write_bytes(content)
    (package.parent / "manifest.sha256").write_text(hashlib.sha256(receipt.stem.encode() + content).hexdigest())
    refuse("dense object disagrees with compiler inputs")
    assert recover() == dict(inputs, object_sha256=sha)
    return l1, package


def check_dense_link(image, args, env, selected, plan):
    resolver, root, key, _, _, role, metadata, _, *options = args
    l1, package = check_dense_replay(image, args, env)
    other = next(p for p in plan["programs"] if p["name"] == selected["name"].removesuffix("_live"))
    v41_name = "dense_trellis_k6_v41_h128_ingress_bf16"
    names = sorted([selected["name"], other["name"], v41_name])
    command = [resolver, l1, "installed", image, "dense-link", role, metadata]
    legacy = subprocess.run([resolver, l1, key, *command[3:], "bad", *names], env=env, text=True, capture_output=True)
    assert legacy.returncode and "requires installed" in legacy.stderr
    for programs in ([], names * 2):
        result = subprocess.run([*command, "bad", *programs], env=env, text=True, capture_output=True)
        assert result.returncode and ("empty dense" in result.stderr or "duplicate dense" in result.stderr)
        assert not (l1 / "groups").exists()
    offline = dict(env, PATH="", PYTHON="/nonexistent/python", CUTEAFD_AOT_OFFLINE="1")
    probe = [*command, "probe", *names]
    miss = subprocess.run(probe, env=offline, text=True, capture_output=True)
    assert miss.returncode and "offline dense inputs miss" in miss.stderr
    assert not (l1 / "groups").exists() and not (l1 / "locks/group").exists()

    assert list((l1 / "entries").glob("*/*/package")) == [package]

    # Discovery single-flights the two missing inputs before group publication.
    with (l1 / "link.log").open("w+") as log:
        def link(pin, order):
            return subprocess.Popen([*command, pin, *order, "--", *options], env=env, stdout=subprocess.PIPE, stderr=log)

        with link("first", names) as first, link("second", reversed(names)) as second_link:
            a, _ = first.communicate()
            b, _ = second_link.communicate()
            log.seek(0)
            progress = log.read()
            assert first.returncode == second_link.returncode == 0, progress
            assert progress.count("[aot] linking 3 dense programs") == 1
            assert progress.count("[aot] compiling dense ") == 2
            for name in (other["name"], v41_name):
                assert progress.count(f"[aot] compiling {name}\n") == 1

    records = sorted([(json.loads((p / "manifest.json").read_bytes())["program"], p.parent.name)
                      for p in (l1 / "entries").glob("*/*/package")], key=lambda pair: pair[0]["name"])
    entries = [[record["name"], entry] for record, entry in records]
    assert [name for name, _ in entries] == names
    identity = json.loads((image / "share/AOT_TOOLCHAIN_IDENTITY.json").read_bytes())
    fields = ["cuteafd dense group sm120 v1", entries, identity["link_kit_sha256"],
              identity["toolchain_key"], "sm_120f"]
    group = hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()
    stage = l1 / "groups" / group[:2] / group
    linked = stage / "package"
    launch = {"stage_a_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
              "group_key": group, "package_at_validation": str(linked)}
    receipts = {p.stem: p for p in (l1 / "identities").glob("*/*/*.json")}
    assert set(receipts) == {entry for _, entry in entries}
    for record, entry in records:
        inputs = json.loads(receipts[entry].read_bytes())
        assert inputs["identity"]["label"] == record["name"]
        assert inputs["object_sha256"] == record["object_sha256"]
    assert json.loads(a) == json.loads(b) == launch

    lib = linked / f"libcuteafd_launch_{group}.so"
    assert set(linked.iterdir()) == {lib, linked / "manifest.json"}
    raw = (linked / "manifest.json").read_bytes()
    assert hashlib.sha256(group.encode() + raw).hexdigest() == (stage / "manifest.sha256").read_text()
    doc = json.loads(raw)
    assert doc["group"]["entries"] == entries and doc["group"]["library"] == lib.name
    assert doc["families"]["dense_trellis_k6"]["v41_programs"] == ["v41_h128_ingress_bf16"]
    assert doc["programs"] == [record for record, _ in records]
    assert doc["files"] == {lib.name: {"bytes": lib.stat().st_size, "sha256": hashlib.sha256(lib.read_bytes()).hexdigest()}}
    assert not any((l1 / ".tmp").iterdir())

    # The pin only lives through CLI validation. A warm launch needs no
    # .o entries, even when the full Stage A candidate bundle changes.
    entries_dir = l1 / "entries"
    evicted = entries_dir.rename(l1 / "evicted")
    try:
        # A warm online resolver must pin first, even while another
        # process holds the publication lock. It cannot relink here.
        with (l1 / "locks/group" / group[:2] / f"{group}.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert json.loads(subprocess.check_output(probe, env=env, timeout=10)) == launch
        assert json.loads(subprocess.check_output(probe, env=offline)) == launch
        pin = json.loads((l1 / "pins/probe.pin").read_bytes())
        assert pin == {"group_keys": [group], "entry_keys": []}
        subset = l1 / "dense-subset.json"
        subset.write_text(json.dumps(dict(plan, programs=[p for p in plan["programs"] if p["name"] in names])))
        narrowed = [subset if x == metadata else x for x in probe]
        assert json.loads(subprocess.check_output(narrowed, env=offline)) == dict(
            launch, stage_a_sha256=hashlib.sha256(subset.read_bytes()).hexdigest())
        # Replayed dependencies remain mandatory on warm hits, even with
        # no object tree to inspect.
        index = root / "image/share/SOURCE_HASHES.json"
        sources = json.loads(index.read_bytes())
        receipt = receipts[entries[0][1]]
        saved = receipt.read_bytes()
        inputs = json.loads(saved)
        observed = next(k for k in inputs["checks"] if k.startswith("file|src:third_party/sparkinfer/b12x/")
                        and k.endswith(".py") and inputs["checks"][k])
        changed = hashlib.sha256(b"changed dependency").hexdigest()
        sources["files"][observed.removeprefix("file|")] = changed
        index.write_text(json.dumps(sources))
        staged = [root / "image" if arg == image else arg for arg in probe]
        result = subprocess.run(staged, env=offline, text=True, capture_output=True)
        assert result.returncode and observed in result.stderr and "offline dense inputs miss" in result.stderr
        receipt.write_text(json.dumps(dict(inputs, object_sha256=changed)))
        # Another generation of the same inputs may have different bytes.
        # Its receipt cannot invalidate an already sealed DSO.
        assert json.loads(subprocess.check_output(probe, env=offline)) == launch
        receipt.write_bytes(saved)
        assert not entries_dir.exists()
    finally:
        evicted.rename(entries_dir)

    # Losing both a group and one input must rediscover only that entry,
    # then take a fresh pin and link from verified snapshots.
    stage.rename(l1 / "old-group")
    package.parent.rename(l1 / "old-entry")
    missing = subprocess.run(probe, env=offline, text=True, capture_output=True)
    assert missing.returncode and f"offline dense group {group}" in missing.stderr
    rebuild = subprocess.run([*probe, "--", *options], env=env, text=True, capture_output=True, timeout=300)
    assert rebuild.returncode == 0 and json.loads(rebuild.stdout) == launch, rebuild.stderr
    assert rebuild.stderr.count("[aot] compiling dense ") == 1
    assert rebuild.stderr.count("[aot] linking 3 dense programs") == 1
    assert package.is_dir() and json.loads(subprocess.check_output(probe, env=offline)) == launch
    raw = (linked / "manifest.json").read_bytes()

    # Reject a resealed but inconsistent Stage B record and group owner.
    for field in ("programs", "group", "extra"):
        changed = json.loads(raw)
        if field == "programs":
            changed["programs"][0]["params"]["counter_owner"] = not changed["programs"][0]["params"].get("counter_owner")
        elif field == "group":
            changed["group"]["entries"].reverse()
        else:
            changed["stage_a_sha256"] = launch["stage_a_sha256"]
        content = json.dumps(changed).encode()
        (linked / "manifest.json").write_bytes(content)
        (stage / "manifest.sha256").write_text(hashlib.sha256(group.encode() + content).hexdigest())
        error = subprocess.run(probe, env=offline, text=True, capture_output=True)
        reason = "prediction mismatch" if field == "programs" else "ownership mismatch"
        assert error.returncode and reason in error.stderr, error.stderr
        online = subprocess.run(probe, env=env, text=True, capture_output=True)
        assert online.returncode and reason in online.stderr and str(stage) in online.stderr, online.stderr
    (linked / "manifest.json").write_bytes(raw)
    (stage / "manifest.sha256").write_text(hashlib.sha256(group.encode() + raw).hexdigest())

    # Offline probes leave damage in place, with no quarantine or relink.
    with lib.open("r+b") as stream:
        assert stream.read(4) == b"\x7fELF"
        stream.seek(0)
        stream.write(b"!")
    error = subprocess.run(probe, env=offline, text=True, capture_output=True)
    assert error.returncode and f"damaged dense group {group}" in error.stderr
    assert lib.exists() and not any((l1 / ".tmp").iterdir())

    # Starting with just the receipt must repair corrupt entries too.
    for i, suffix in enumerate((".o", ".h")):
        stage.rename(l1 / f"old-group-{i}")
        member = package / (selected["name"] + suffix)
        if suffix == ".o":
            with member.open("r+b") as stream:
                stream.truncate(1)
        else:
            member.unlink()
        repaired = subprocess.run([*probe, "--", *options], env=env, text=True, capture_output=True, timeout=300)
        assert repaired.returncode == 0 and json.loads(repaired.stdout) == launch, repaired.stderr
        assert repaired.stderr.count("[aot] compiling dense ") == 1
        assert member.stat().st_size > 1
        assert json.loads(subprocess.check_output(probe, env=offline)) == launch


@pytest.mark.dev
@pytest.mark.skipif(not os.getenv("CUTEAFD_TEST_AOT_RESOLVER"), reason="requires real AOT build and Rust resolver")
@pytest.mark.parametrize("family", ["exl3", "fp8", "dense"])
def test_local_package(family):
    from cutlass.cute.export.aot_config import get_libdir

    root = Path(__file__).resolve().parents[2]
    if source := os.getenv("CUTEAFD_SPARKINFER_SOURCE_DIR"):
        root = Path(source).parents[1]
    image = os.getenv("CUTEAFD_TEST_AOT_LINK_IMAGE") if family == "dense" else None
    if image:
        root = Path(image).resolve(strict=True)
    tools = root / "python/tools/aot"
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    runtime = Path(get_libdir()) / "libcute_dsl_runtime.so"
    resolver = Path(os.environ["CUTEAFD_TEST_AOT_RESOLVER"]).resolve(strict=True)
    linker = ["--cuda-include", cuda / "include", "--cuda-libdir", cuda / "lib64"]
    if family == "exl3":
        exporter = tools / "package_exl3_aot.py"
        options = ["--geometry", "v41", "--profile", "rtx-tp1", "--capacities", "1",
                   "--codebook", "mul1", "--bits", "25", "3"]
        linker.extend(["--cuda-driver", cuda / "lib64/stubs/libcuda.so", "--cxx", "g++"])
    elif family == "dense":
        exporter = tools / "export_b12x_dsv4_aot.py"
        options = ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "glimmer",
                   "--live-rows", "glimmer", "--fitq-a8-decode", "--fitq-a8-decode-families", "glimmer"]
        if image:
            options[options.index("glimmer")] = "glimmer,glmf"
    else:
        exporter = tools / "package_fp8_moe_aot.py"
        options = ["--geometry", "glm", "--layouts", "tp2", "--capacities", "1,128,4096"]

    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        l1 = Path(tmp)
        slots = l1 / "slots"
        slots.mkdir()
        env = dict(os.environ, PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release",
                   CUTEAFD_EXPORT_JOBS="1", CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots),
                   CUTEAFD_EXPORT_CACHE="off", CUTEAFD_AOT_OFFLINE="0")
        prediction = l1 / "prediction"
        mode, output = ([], "--output-dir") if family == "dense" else (["build", "--role", "coordinator"], "--output")
        subprocess.run([sys.executable, exporter, *mode, *options,
                        "--metadata-only", output, prediction], env=env, check=True)
        metadata, = prediction.glob("*.json")
        # Private cache for this one exporter and pinned dev image.
        identity = ((root / "share/AOT_TOOLCHAIN_IDENTITY.json").read_bytes() if image
                    else env["CUTEAFD_EXPORT_IMAGE_ID"].encode())
        key = hashlib.sha256(exporter.read_bytes() + identity).hexdigest()
        plan = json.loads(metadata.read_bytes())
        if family == "dense":
            selected = next(p for p in plan["programs"] if p["op"] == "trellis_linear_fitq_a8_decode_prequant"
                            and p["params"].get("live_rows") and p["params"]["counter_owner"])
            tail = [selected["name"], *options]
        else:
            tail = [runtime, *options, *linker]
        args = [resolver, l1, key, tools, family, "coordinator", metadata, *tail]
        with (l1 / "compile.log").open("w+") as log:
            def launch():
                return subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=log, text=True)

            with launch() as first, launch() as second:
                a, _ = first.communicate()
                b, _ = second.communicate()
                log.seek(0)
                progress = log.read()
                assert first.returncode == second.returncode == 0, progress
                assert progress.count(f"[aot] compiling {family} ") == 1
                assert a == b
        package = Path(a.strip())
        assert package.is_relative_to(l1 / ("entries" if family == "dense" else "groups"))
        assert {p.name for p in package.parent.iterdir()} == {"package", "manifest.sha256"}
        assert not any((l1 / ".tmp").iterdir())
        if family == "dense":
            name = selected["name"]
            assert {p.name for p in package.iterdir()} == {
                f"{name}.o", f"{name}.h", "dsv4_programs.h", "manifest.json",
            }
            artifact, = package.glob("*.o")
            assert not list(package.rglob("*.so"))
            record = json.loads((package / "manifest.json").read_bytes())["program"]
            assert record.pop("object_sha256") == hashlib.sha256(artifact.read_bytes()).hexdigest()
            assert record.pop("entry") and record == selected
            assert artifact.stem == selected["name"]
            # The GC byte census assumes a single object. Linking adds two
            # further entries and a group to this same cache.
            check_dense_gc(resolver.with_name("cuteafd-aot-cache-gc"), l1, package.parent, artifact)
            assert subprocess.check_output(args, env=dict(env, CUTEAFD_AOT_OFFLINE="1"), text=True) == a
            if image:
                check_dense_link(root, args, env, selected, plan)
            assert artifact.with_suffix(".h").is_file() and (package / "dsv4_programs.h").is_file()
        else:
            assert not list(package.rglob("*.o"))
            artifact = next(package.rglob("*.so"))
            subprocess.run([sys.executable, exporter, "verify", "--package", package,
                            "--verify-metadata", metadata], env=env, check=True)
        offline = dict(env, PATH="", PYTHON="/nonexistent/python", CUTEAFD_AOT_OFFLINE="1")
        assert subprocess.check_output(args, env=offline, text=True) == a

        # A different prediction misses without quarantining the admitted package.
        changed = l1 / "changed.json"
        if family == "exl3":
            next(iter(plan.values()))["unique_execution_buffer_bytes"] += 1
        elif family == "dense":
            # Worklist membership never changes a program's cache identity.
            plan["programs"] = [selected]
            changed.write_text(json.dumps(plan))
            subset = [changed if x == metadata else x for x in args]
            assert subprocess.check_output(subset, env=offline, text=True) == a
            for extra in ["--cap=121", "--program=other", "--output-d", "--only"]:
                refused = subprocess.run([*subset, extra], env=offline, text=True, capture_output=True)
                assert refused.returncode and "reserved" in refused.stderr
            selected["params"]["counter_owner"] = False
        else:
            plan["manifest"]["sms"] += 1
        changed.write_text(json.dumps(plan))
        miss = subprocess.run([changed if x == metadata else x for x in args],
                              env=offline, text=True, capture_output=True)
        message = "offline AOT object miss" if family == "dense" else "offline AOT package miss"
        assert miss.returncode and message in miss.stderr
        assert subprocess.check_output(args, env=offline, text=True) == a
        assert not any((l1 / ".tmp").iterdir())

        # An unreadable member must leave the original group in place.
        # Keep ownership of the cache under UID 0 but drop permission bypass.
        prefix = ["/usr/bin/setpriv", "--bounding-set=-dac_override,-dac_read_search", "--"] if os.geteuid() == 0 else []
        mode = artifact.stat().st_mode
        artifact.chmod(0)
        try:
            error = subprocess.run([*prefix, *args], env=offline, text=True, capture_output=True)
            assert error.returncode and "Permission denied" in error.stderr, error.stderr
            assert not any((l1 / ".tmp").iterdir())
        finally:
            artifact.chmod(mode)
        assert subprocess.check_output(args, env=offline, text=True) == a

        # Same-size damage must be detected even when the stored manifest is unchanged.
        with artifact.open("r+b") as stream:
            assert stream.read(4) == b"\x7fELF"
            stream.seek(0)
            stream.write(b"!")
        damaged = subprocess.run(args, env=offline, text=True, capture_output=True)
        assert damaged.returncode and message in damaged.stderr
        assert not package.exists()
        quarantine, = (l1 / ".tmp").glob("damaged-*")
        assert (quarantine / package.parent.name / "package" / artifact.relative_to(package)).is_file()


def check_dense_gc(gc, l1, tree, artifact):
    # Exercise GC against the published object, including its headers and both manifests.
    # Save the verified tree for the subsequent resolver damage checks.
    backup = shutil.copytree(tree, l1 / "backup")
    size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
    old = time.time() - 48 * 3600
    for member in [tree, *tree.rglob("*")]:
        os.utime(member, (old, old))

    def collect(mode):
        result = json.loads(subprocess.check_output([gc, mode, l1, "0"]))
        assert result["report"]["scanned_bytes"] == size
        return result["report"]

    artifact.touch()
    assert collect("--apply")["selected_bytes"] == 0
    os.utime(artifact, (old, old))
    for mode in ["--dry-run", "--apply"]:
        report = collect(mode)
        assert report["selected_bytes"] == size
        assert report["selected_entries"] == [tree.name] and not report["selected_groups"]
        assert tree.exists() == (mode == "--dry-run")
    assert not any((l1 / ".tmp").iterdir())
    backup.rename(tree)


def check_expert_source_replay(l1, image, launch, offline, result, family, symbol):
    # Mutate only a private index to prove the installed source checks
    # participate in warm replay, independently of DSO/entry integrity.
    staged = l1 / "image"
    (staged / "share").mkdir(parents=True)
    (staged / "python").symlink_to(image / "python")
    (staged / "share/aot-link-kit").symlink_to(image / "share/aot-link-kit")
    (staged / "share/AOT_TOOLCHAIN_IDENTITY.json").symlink_to(image / "share/AOT_TOOLCHAIN_IDENTITY.json")
    index = staged / "share/SOURCE_HASHES.json"
    source = json.loads((image / "share" / index.name).read_bytes())
    probe = [*launch[:3], staged, *launch[4:]]
    index.write_text(json.dumps(source))
    assert subprocess.check_output(probe, env=offline, text=True) == result.stdout
    source["pydefs"][symbol] = hashlib.sha256(b"changed definition").hexdigest()
    index.write_text(json.dumps(source))
    stale = subprocess.run(probe, env=offline, text=True, capture_output=True)
    assert stale.returncode and f"offline {family} package miss" in stale.stderr and symbol in stale.stderr


@pytest.mark.dev
@pytest.mark.skipif(not (os.getenv("CUTEAFD_TEST_AOT_LINK_IMAGE") and os.getenv("CUTEAFD_TEST_AOT_RESOLVER")),
                    reason="requires installed EXL3 image and Rust resolver")
def test_installed_exl3():
    image = Path(os.environ["CUTEAFD_TEST_AOT_LINK_IMAGE"])
    resolver = os.environ["CUTEAFD_TEST_AOT_RESOLVER"]
    role = "spark" if os.environ["CUTEAFD_ROLE"] == "expert" else "coordinator"
    profile = "rtx-tp1" if role == "coordinator" else "tp2-width1152"
    options = ["--geometry", "v41", "--profile", profile, "--capacities", "1,16",
               "--codebook", "mul1", "--bits", "25", "3"]
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        l1 = Path(tmp)
        slots = l1 / "slots"
        slots.mkdir()
        env = dict(os.environ, PYTHON=sys.executable, CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots),
                   CUTEAFD_AOT_OFFLINE="0", CUTEAFD_EXPORT_JOBS="1")
        offline = dict(env, CUTEAFD_AOT_OFFLINE="1", PYTHON="/nonexistent-interpreter")
        plan = l1 / "plan"
        subprocess.run([sys.executable, image / "python/tools/aot/package_exl3_aot.py",
                        "build", "--role", role, "--metadata-only", "--output", plan, *options],
                       env=env, check=True)
        launch = [resolver, l1, "installed", image, "exl3", role, plan / "exl3.metadata.json",
                  "installed", *options]
        result = subprocess.run(launch, env=env, text=True, capture_output=True)
        print(result.stderr)
        assert result.returncode == 0, result.stderr
        assert subprocess.check_output(launch, env=offline, text=True) == result.stdout
        check_expert_source_replay(l1, image, launch, offline, result, "EXL3",
                                   "src:python/tools/aot/package_exl3_aot.py|_compile_exl3_variant")
        receipt, = (l1 / "identities").rglob("*.link")
        records = json.loads(receipt.read_bytes())
        assert len(records) == 2  # Two compilations in one long-lived worker.
        receipt.write_text(json.dumps(records[:-1]))
        failed = subprocess.run(launch, env=offline, text=True, capture_output=True)
        assert failed.returncode and "offline EXL3 package miss" in failed.stderr


@pytest.mark.dev
@pytest.mark.skipif(not (os.getenv("CUTEAFD_TEST_AOT_LINK_IMAGE") and os.getenv("CUTEAFD_TEST_AOT_RESOLVER")),
                    reason="requires installed FP8 image and Rust resolver")
def test_installed_fp8():
    image = Path(os.environ["CUTEAFD_TEST_AOT_LINK_IMAGE"])
    resolver = os.environ["CUTEAFD_TEST_AOT_RESOLVER"]
    role = "spark" if os.environ["CUTEAFD_ROLE"] == "expert" else "coordinator"
    options = ["--geometry", "glm", "--layouts", "tp2"]
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        l1 = Path(tmp)
        slots = l1 / "slots"
        slots.mkdir()
        env = dict(os.environ, PYTHON=sys.executable, CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots),
                   CUTEAFD_AOT_OFFLINE="0", CUTEAFD_EXPORT_JOBS="1")
        offline = dict(env, CUTEAFD_AOT_OFFLINE="1", PYTHON="/nonexistent-interpreter")
        for capacities in ("1", "1,128"):
            plan = l1 / capacities
            args = [*options, "--capacities", capacities]
            subprocess.run([sys.executable, image / "python/tools/aot/package_fp8_moe_aot.py",
                            "build", "--role", role, "--metadata-only", "--output", plan, *args],
                           env=env, check=True)
            launch = [resolver, l1, "installed", image, "fp8", role, plan / "metadata.json", "installed", *args]
            result = subprocess.run(launch, env=env, text=True, capture_output=True)
            print(result.stderr)
            assert result.returncode == 0, result.stderr
            assert ("[aot] reused fp8moe_glm_w1024_m1\n" in result.stderr) == (capacities != "1")
            assert subprocess.check_output(launch, env=offline, text=True) == result.stdout
        group = Path(result.stdout.strip())
        assert group.is_relative_to(l1 / "groups")
        assert subprocess.check_output(launch, env=dict(offline, CUTEAFD_ENGINE_COMMIT="next"),
                                       text=True) == result.stdout
        check_expert_source_replay(l1, image, launch, offline, result, "FP8",
                                   "src:python/tools/aot/package_fp8_moe_aot.py|_compile_fp8_moe_program")
        objects = sorted((l1 / "entries").rglob("*.o"))
        assert len(objects) >= 2
        victim = next(p for p in objects if p.stem.endswith("_m128"))
        victim.write_bytes(b"damaged")
        # Published groups do not depend on retained input objects.
        assert subprocess.check_output(launch, env=offline, text=True) == result.stdout
        (group / "tp2/libcuteafd_fp8moe.so").unlink()
        failed = subprocess.run(launch, env=offline, text=True, capture_output=True)
        assert failed.returncode != 0 and "offline FP8 package miss" in failed.stderr
        repaired = subprocess.run(launch, env=env, text=True, capture_output=True)
        print(repaired.stderr)
        assert repaired.returncode == 0, repaired.stderr
        assert "[aot] reused fp8moe_glm_w1024_m1\n" in repaired.stderr
        assert "[aot] reused fp8moe_glm_w1024_m128\n" not in repaired.stderr
        assert subprocess.check_output(launch, env=offline, text=True) == repaired.stdout


@pytest.mark.dev
@pytest.mark.skipif(not (os.getenv("CUTEAFD_TEST_AOT_LINK_IMAGE") and os.getenv("CUTEAFD_TEST_AOT_RESOLVER")),
                    reason="requires installed FP8 image and Rust resolver")
def test_installed_fp8_shared_width():
    """TP4/5 have the same GLM H512 program, including TP5's exact wide slice."""
    image = Path(os.environ["CUTEAFD_TEST_AOT_LINK_IMAGE"])
    resolver = os.environ["CUTEAFD_TEST_AOT_RESOLVER"]
    role = "spark" if os.environ["CUTEAFD_ROLE"] == "expert" else "coordinator"
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        l1 = Path(tmp)
        slots = l1 / "slots"
        slots.mkdir()
        env = dict(os.environ, PYTHON=sys.executable, CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots),
                   CUTEAFD_AOT_OFFLINE="0", CUTEAFD_EXPORT_JOBS="1", CUTEAFD_MAX_CONTEXT_TOKENS="8192")
        offline = dict(env, PYTHON="/no-python", CUTEAFD_AOT_OFFLINE="1", CUTEAFD_MAX_CONTEXT_TOKENS="16384")
        commands = {}
        groups = {}
        stem = "fp8moe_glm_w512_m1"
        for layout in ("tp4", "tp5", "tp5-w512"):
            out = l1 / layout
            args = ["--geometry", "glm", "--layouts", layout, "--capacities", "1"]
            subprocess.run([sys.executable, image / "python/tools/aot/package_fp8_moe_aot.py",
                            "build", "--role", role, "--metadata-only", "--output", out, *args],
                           check=True, env=env)
            plan = out / "metadata.json"
            commands[layout] = [resolver, l1, "installed", image, "fp8", role, plan, "installed", *args]
            result = subprocess.run(commands[layout], env=env, capture_output=True, text=True)
            print(result.stderr)
            assert result.returncode == 0, result.stderr
            assert (f"[aot] reused {stem}\n" in result.stderr) == (layout != "tp4")
            groups[layout] = Path(result.stdout.strip())
            for previous in reversed(commands):
                assert Path(subprocess.check_output(commands[previous], env=offline, text=True).strip()) == groups[previous]

        receipts = list((l1 / "identities").rglob("*.json"))
        receipt, = [p for p in receipts if json.loads(p.read_bytes())["program"]["stem"] == stem]
        original = receipt.read_bytes()
        for field, value in (("device", [12, 1, 1]), ("capacity", 127), ("recipe", {"slice": 512})):
            changed = json.loads(original)
            changed["identity"][field] = value
            receipt.write_text(json.dumps(changed))
            miss = subprocess.run(commands["tp4"], env=offline, text=True, capture_output=True)
            assert miss.returncode and "incomplete FP8 receipt" in miss.stderr, miss.stderr
        receipt.write_bytes(original)
        wrong = receipt.with_name(hashlib.sha256(b"wrong address").hexdigest() + ".json")
        receipt.rename(wrong)
        miss = subprocess.run(commands["tp4"], env=offline, text=True, capture_output=True)
        assert miss.returncode and "receipt address mismatch" in miss.stderr, miss.stderr
        wrong.rename(receipt)
        for damage in ("extra", "symlink"):
            # Resolve the current entry each time. Recompiles can change object bytes.
            link, = (l1 / "identities").rglob(groups["tp4"].parent.name + ".link")
            chosen = json.loads(link.read_bytes())
            victim, = [p for p in (l1 / "entries").rglob(stem + ".o")
                       if p.parent.parent.name in chosen]
            external = l1 / "unrelated"
            external.write_bytes(b"keep")
            if damage == "extra":
                (victim.parent / "extra").write_bytes(b"stray")
            else:
                victim.unlink()
                victim.symlink_to(external)
            (groups["tp4"] / "tp4/libcuteafd_fp8moe.so").unlink()
            repaired = subprocess.run(commands["tp4"], env=env, text=True, capture_output=True)
            print(repaired.stderr)
            assert repaired.returncode == 0, repaired.stderr
            assert f"[aot] reused {stem}\n" not in repaired.stderr
            assert external.read_bytes() == b"keep"
            groups["tp4"] = Path(repaired.stdout.strip())
            assert subprocess.check_output(commands["tp4"], env=offline, text=True) == repaired.stdout


@pytest.mark.dev
@pytest.mark.skipif(not (os.getenv("CUTEAFD_TEST_AOT_LINK_IMAGE") and os.getenv("CUTEAFD_TEST_AOT_RESOLVER")),
                    reason="requires installed FP8 image and Rust resolver")
def test_installed_fp8_multiple_receipts():
    """A valid old receipt may lack an object and still serve a different live package."""
    image = Path(os.environ["CUTEAFD_TEST_AOT_LINK_IMAGE"])
    role = "spark" if os.environ["CUTEAFD_ROLE"] == "expert" else "coordinator"
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        l1 = Path(tmp)
        slots = l1 / "slots"
        slots.mkdir()
        env = dict(os.environ, PYTHON=sys.executable, CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots),
                   CUTEAFD_AOT_OFFLINE="0", CUTEAFD_EXPORT_JOBS="1")
        commands = {}
        groups = {}
        for layout in ("tp4", "tp5", "tp5-w512"):
            args = ["--geometry", "glm", "--layouts", layout, "--capacities", "1,128"]
            out = l1 / layout
            subprocess.run([sys.executable, image / "python/tools/aot/package_fp8_moe_aot.py",
                            "build", "--role", role, "--metadata-only", "--output", out, *args],
                           check=True, env=env)
            commands[layout] = [os.environ["CUTEAFD_TEST_AOT_RESOLVER"], l1, "installed", image,
                                "fp8", role, out / "metadata.json", "installed", *args]

        def start(layout, *, reused=()):
            result = subprocess.run(commands[layout], env=env, text=True, capture_output=True)
            print(layout, result.stderr)
            assert result.returncode == 0, result.stderr
            assert result.stderr.count("[aot] compiling fp8") == 1
            for capacity in (1, 128):
                assert (f"[aot] reused fp8moe_glm_w512_m{capacity}\n" in result.stderr) == (capacity in reused)
            groups[layout] = Path(result.stdout.strip())
            # Second online start must be Python-free, as must every surviving offline package.
            for offline, layouts in (("0", [layout]), ("1", list(groups))):
                for previous in layouts:
                    warm = subprocess.run(commands[previous], text=True, capture_output=True,
                                          env=dict(env, PYTHON="/no-python", CUTEAFD_AOT_OFFLINE=offline))
                    assert warm.returncode == 0 and not warm.stderr, warm.stderr
                    assert Path(warm.stdout.strip()) == groups[previous]

        def receipts(stem):
            entries = {}
            for path in (l1 / "identities").rglob("*.json"):
                doc = json.loads(path.read_bytes())
                if doc["program"]["stem"] == stem:
                    entries[path.stem] = set(doc["checks"])
            return entries

        start("tp4")
        start("tp5", reused=(1, 128))
        stem = "fp8moe_glm_w512_m128"
        original, = receipts(stem).values()
        victim, = (l1 / "entries").rglob(stem + ".o")
        shutil.rmtree(victim.parent.parent)
        shutil.rmtree(groups["tp4"].parent)
        start("tp4", reused=(1,))
        later = receipts(stem)
        print("m128 after compiling second then alone", [(len(c), sorted(c ^ original)) for c in later.values()])

        # The exact geometry adds dependencies while sharing the stored width.
        # Retain both linked packages, then lose every input object.
        shutil.rmtree(l1 / "entries")
        start("tp5-w512")
        records = receipts(stem)
        print("m128 after exact-slice compile", [(len(c), sorted(c ^ original)) for c in records.values()])
        assert len(records) >= 2 and set(later) < set(records)
        assert any(any(k.endswith("|with_width") for k in checks) for checks in records.values())

        # The only remaining objects belong to the exact layout. Relinking
        # TP5 must bypass missing entries without stealing TP4's offline hit.
        shutil.rmtree(groups["tp5"].parent)
        start("tp5", reused=(1, 128))
        shutil.rmtree(l1 / "entries")
        for layout, group in groups.items():
            assert Path(subprocess.check_output(commands[layout], text=True,
                        env=dict(env, PYTHON="/no-python", CUTEAFD_AOT_OFFLINE="1")).strip()) == group


@pytest.mark.dev
@pytest.mark.skipif(not os.getenv("CUTEAFD_TEST_AOT_PLANNER"),
                    reason="requires installed coordinator, V4.1 MUL1 checkpoint and placement publication")
def test_installed_expert_plan():
    """Plan the same real V4.1 checkpoint on published inputs and a private linked slice."""
    image = Path("/opt/cuteafd")
    planner = os.environ["CUTEAFD_TEST_AOT_PLANNER"]
    command = [planner, "plan", "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000",
               "--layout", "--json", "--require-ready", "--rtx", "2", "--spark-ranks", "0", "--speculator", "off",
               "--prefill-rows", "256", "--exl3-prefill", "exact", "--exl3-decode", "exact",
               "--workspace-manifest", os.environ["CUTEAFD_TEST_AOT_PROGRAMS"]]
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        root = Path(tmp)
        scratch = root / "scratch"
        scratch.mkdir()
        env = dict(os.environ, CUTEAFD_KERNEL_CACHE_DIR=tmp, TMPDIR=str(scratch), CUTEAFD_AOT_OFFLINE="0",
                   PYTHON=sys.executable, CUTEAFD_EXPORT_JOBS="1")
        # The isolated TMPDIR no longer includes HOME. Keep Triton's default
        # cache visible to the worker's input recorder as a tool-owned cache.
        env.setdefault("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))
        offline = dict(env, PYTHON="/no-python", CUTEAFD_AOT_OFFLINE="1")
        def plan(mode):
            report = json.loads(subprocess.check_output(command, env=mode))
            # Container MemAvailable changes across launches. Verify each dependent
            # value against its live sample before comparing every placement decision.
            host = report["host_ledger"]
            available = host.pop("available_bytes")
            # V4.1 admission::host_ledger_from_solved uses the solved host phase peak.
            peak = host["host_budget_bytes"] + host["resident_bytes"]
            assert host["shortfall_bytes"] == 0
            assert host.pop("headroom_bytes") == available - peak
            placement = report["host_cache_placement"]
            reason = placement["reason"]
            match = re.search(r"[(](\d+) B headroom after (\d+) B fixed owners[)]", reason)
            assert match and int(match[1]) + int(match[2]) == available, reason
            print("host fit", available, reason)
            placement["reason"] = reason.replace(match[1] + " B headroom", "<live> B headroom")
            ledger = report["phase_ledger"]
            budget, = (b for b in ledger["budgets"] if b["id"] == "coordinator host RAM")
            assert budget["baseline"]["Sampled"].pop("free") == available
            for phase in ledger["phases"]:
                if phase["budget"] == budget["id"]:
                    assert phase.pop("available") == available
            # Keep the exact deduction for fixed owners in the mapped-table budget.
            mapped = report["mapped_placement"]
            allowance = mapped.pop("host_budget_bytes")
            mapped["deduction_bytes"] = available - allowance
            layout = report["memory_layout"]
            layout["notes"] = [note.replace(reason, placement["reason"]).replace(
                f"against {allowance} available bytes", "against <live> available bytes")
                for note in layout["notes"]]
            return report

        reference = plan(env)
        packages = []
        for family, script, output, options in [
            ("exl3", "package_exl3_aot.py", "exl3.metadata.json",
             ["--geometry", "v41", "--profile", "rtx-tp2", "--capacities", "1,16,80,128,256",
              "--codebook", "mul1", "--bits", "25", "3"]),
            ("fp8", "package_fp8_moe_aot.py", "metadata.json",
             ["--geometry", "glm", "--layouts", "tp2", "--capacities", "1"]),
        ]:
            subprocess.run([sys.executable, image / "python/tools/aot" / script, "build",
                            "--role", "coordinator", "--metadata-only", "--output", root / family,
                            *options], check=True, env=env)
            packages.append(dict(family=family, options=options,
                                 metadata=json.loads((root / family / output).read_bytes())))
        discovered = root / "discovered.json"
        command.extend(["--expert-aot-discover", str(discovered)])
        # This checkpoint does not fit on one 96 GiB card. A failed solve
        # must never create an installed group or publish the replay bundle.
        single = list(command)
        single[single.index("--rtx") + 1] = "1"
        refused = subprocess.run(single, env=env, capture_output=True, text=True)
        assert refused.returncode and "expert admission refused before compilation" in refused.stderr, refused.stderr
        assert not discovered.exists() and not (root / "pins").exists()
        assert not list(root.rglob("*.so"))
        missing = subprocess.run(command, env=offline, capture_output=True, text=True)
        assert missing.returncode and "offline planning requires" in missing.stderr, missing.stderr
        cold = root / "cold.json"
        cold.write_text(json.dumps(dict(schema=1, packages=packages[:1])))
        missing = subprocess.run([*command[:-2], "--expert-aot-bundle", str(cold)],
                                 env=offline, capture_output=True, text=True)
        assert missing.returncode and "offline EXL3 package miss" in missing.stderr, missing.stderr
        assert plan(env) == reference
        command[-2] = "--expert-aot-bundle"
        assert plan(offline) == reference
        del command[-2:]
        assert json.loads(discovered.read_bytes()) == dict(schema=1, packages=packages[:1])
        bundle = root / "bundle.json"
        bundle.write_text(json.dumps(dict(schema=1, packages=packages)))
        command.extend(["--expert-aot-bundle", str(bundle)])
        missing = subprocess.run(command, env=offline, capture_output=True, text=True)
        assert missing.returncode and "offline FP8 package miss" in missing.stderr, missing.stderr
        for mode in (env, offline):
            actual = plan(mode)
            assert actual == reference
            assert not list(root.glob("plan-*"))
            assert not list(scratch.glob("plan-*"))
        pins = list((root / "pins").glob("plan-*.pin"))
        assert sorted(len(json.loads(pin.read_bytes())["group_keys"]) for pin in pins) == [1, 1, 2, 2]
        for pin in pins:
            with pin.open() as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        packages[1]["options"][-1] = "1,128"
        bundle.write_text(json.dumps(dict(schema=1, packages=packages)))
        missing = subprocess.run(command, env=offline, capture_output=True, text=True)
        assert missing.returncode and "offline FP8 package miss" in missing.stderr, missing.stderr
