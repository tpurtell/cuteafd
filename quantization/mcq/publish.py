"""``python -m quantization.mcq publish OUTPUT --repo ORG/NAME --baseline SHA256FILE --root ROOT``

Uploads a finished MCQ package through the shared verified, resumable HTTP LFS
publisher (``hub_lfs.upload_folder``); nothing here moves bytes itself. Weight
SHA256s come from the package's sha256sum baseline, never from rereading the
weights (except a relocated curve stage, rehashed in full); the small files are hashed once (and cached under the run root) and
checked against the same baseline before anything is sent. The run ends with a
Hub-side check of every file's size and LFS oid (or Git blob id) at the final
revision and a receipt JSON in the run root.

Environment: no torch, numpy or xxhash; only ``huggingface-hub==1.33.0`` (pinned
in ``scripts/dev/gate-requirements.txt`` and ``docker/Dockerfile.dev``) and the
standard library. Not the dev container (offline, no token). Run on a host with
network and the token at ``~/.cache/huggingface/token`` (never printed) from the
checkout root, with the gate venv, which has the pinned hub::

    PEERSWARM_STATE=<root>/peerswarm.state
    $PEERSWARM_STATE/caches/gate-venv/bin/python -m quantization.mcq publish \
        <package-dir> --repo ORG/NAME --baseline <package>.sha256 --root <run-root> --dry-run
    # then the same without --dry-run

Repositories are public: a repository that exists and is private is refused.
``python -m quantization.mcq release`` runs this step with the rest of the release.

A FITQ 2.0 package (``cuteafd.json`` schema ``cuteafd-fitq-v1``) is verified by the run's ``verify-fitq2.json``
instead (``require_fitq2_verified``): ``mcq verify`` does not cover FITQ 2.0, and no GPU is needed.

--root is the MCQ run root: it must hold the verification.json of this package with every package check passed; the loader check (``verify --planner``) is not required, and the receipt records whether it ran (run verify with --baseline FILE: it records every file's size and sha256, weights from the baseline; publish recomputes them and refuses any added, missing or changed file; a report without an inventory needs verify re-run) (publish state and receipt go under root/publish). Run it detached (``peerswarm job run --host maxq``), and repeat the same command
to resume; ``HF_HUB_OFFLINE`` must be unset.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

from . import hub_lfs, naming
from .hub_requirements import use_http_lfs
from .mc_postpublish import package_fence

IGNORE_PATTERNS = (".cache/**", "*.partial", ".*.partial", "*-receipt.json")
COMMIT_MESSAGE = "Publish MCQ package"
SCHEMA = "cuteafd-mcq-publish-v1"
MIN_BATCH_FILES, MAX_BATCH_FILES = 32, 64


def read_baseline(path):
    """{name: sha256} from a ``sha256sum`` file."""
    digests = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if match is None:
            raise ValueError(f"malformed baseline line: {line[:80]!r}")
        name = os.path.normpath(match[2])
        if name in digests:
            raise ValueError(f"repeated baseline name: {name}")
        digests[name] = match[1]
    return digests


def package_files(output, ignore=IGNORE_PATTERNS):
    return hub_lfs.folder_files(output, ignore)


def plan(output, baseline, options, *, ignore=IGNORE_PATTERNS):
    """The upload plan from local sizes and the baseline only: reads no file content."""
    paths = package_files(output, ignore)
    digests = read_baseline(baseline)
    extra = sorted(set(digests) - set(paths))
    weights = sorted(name for name in paths if name.endswith(".safetensors"))
    missing = [name for name in weights if name not in digests]
    if extra or missing:
        raise ValueError(f"the baseline must name exactly the package files it covers; absent from the package: "
                         f"{extra[:4]}; weights without a baseline sha256: {missing[:4]}")
    rows = {name: dict(bytes=path.stat().st_size) for name, path in paths.items()}
    order = hub_lfs.upload_order(rows)
    batches = [order[i:i + options.batch_files] for i in range(0, len(order), options.batch_files)]
    return dict(files=[dict(name=name, bytes=rows[name]["bytes"], sha256=digests.get(name)) for name in order],
                total_bytes=sum(row["bytes"] for row in rows.values()), workers=options.workers,
                batches=[dict(files=len(batch), bytes=sum(rows[name]["bytes"] for name in batch), first=batch[0])
                         for batch in batches]), paths, digests


def check_small_files(paths, digests, state, workers):
    """Hash every file the baseline covers that is not a weight shard, once, and refuse a mismatch."""
    small = {name: path for name, path in paths.items() if not name.endswith(".safetensors")}
    rows = hub_lfs.hashed_rows(small, Path(state) / "upload-hashes.json", workers=workers)
    for name, row in rows.items():
        if name in digests and row["sha256"] != digests[name]:
            raise ValueError(f"sha256 differs from the baseline: {name}")
    return rows


def verify_remote(api, repo, revision, paths, digests, small):
    """Every published file's size and LFS oid (Git blob for regular files) equals the package's."""
    tree = hub_lfs.remote_tree(api, repo, revision)
    names = set(paths) - {".gitattributes"}  # The Hub rewrites its attributes file.
    if set(tree) - {".gitattributes"} != names:
        raise ValueError(f"the Hub tree differs from the package: {sorted(set(tree) ^ names)[:4]}")
    files = {}
    for name in sorted(names):
        row = dict(bytes=paths[name].stat().st_size, sha256=digests.get(name) or small[name]["sha256"],
                   git_blob=small[name].get("git_blob") if name in small else None)
        files[name] = dict(hub_lfs.resolved(tree[name], row, name), sha256=row["sha256"])
    return files


def inventory(output, baseline, ignore=IGNORE_PATTERNS):
    """Every package file as {name: {bytes, sha256}}: non-weight files hashed now (they are small),
    weights as their size plus the export's baseline sha256 (never reread). No timestamps."""
    paths, digests = package_files(output, ignore), read_baseline(baseline)
    missing = sorted(name for name in paths if name.endswith(".safetensors") and name not in digests)
    if missing:
        raise ValueError(f"weights without a baseline sha256: {missing[:4]}")
    files = {}
    for name, path in sorted(paths.items()):
        if name.endswith(".safetensors"):
            sha256 = digests[name]
        else:
            with path.open("rb") as stream:
                sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        files[name] = dict(bytes=path.stat().st_size, sha256=sha256)
    return files


# What ``verify`` writes: "passed" with the loader check, "loader-pending" when every package check
# passed and the planner was not run. Anything else (a pilot, an absent or failed report) is refused.
VERIFIED = ("passed", "loader-pending")
PACKAGE_CHECKS = ("heldout", "package", "golden_decode")     # the sections a complete verification holds


def require_verified(root, output, baseline, ignore=IGNORE_PATTERNS, *, repo=None, curve_receipts=None):
    """The run root holds a verification of exactly this package with every package check passed:
    the same files, sizes, non-weight sha256s and weight baseline sha256s. The loader check is not
    required; a report that says a loader ran must also say it passed. Returns the verification
    status and the loader's state for the receipt. A FITQ 2.0 package is held to its run's
    ``verify-fitq2.json`` instead (``require_fitq2_verified``), never to a ``verification.json``."""
    if fitq2_package(output):
        return require_fitq2_verified(root, output, baseline, ignore, repo=repo, curve_receipts=curve_receipts)
    if curve_receipts is not None or (repo and repo.endswith(naming.CAL_V5)):
        raise ValueError("Panel v5 publication requires a FITQ 2.0 package")
    path = Path(root) / "verification.json"
    report = json.loads(path.read_text()) if path.is_file() else {}
    status, loader = report.get("status"), report.get("loader", "not run")
    if status not in VERIFIED or Path(report.get("output", "")).resolve() != Path(output).resolve():
        raise ValueError("publish needs a verification of this package with every package check passed "
                         f"in the run root ({path}: status {status!r})")
    absent = [name for name in PACKAGE_CHECKS if not report.get(name)]
    if status == "loader-pending" and (absent or loader != "not run"):
        raise ValueError(f"the loader-pending verification in {path} is not a complete package verification: "
                         f"absent checks {absent}, loader {str(loader)[:80]!r}")
    recorded, current = report.get("inventory"), inventory(output, baseline, ignore)
    if recorded != current:
        names = set(recorded or {}) | set(current)
        changed = sorted(name for name in names if (recorded or {}).get(name) != current.get(name))
        raise ValueError("the package differs from the one verified (re-run verify with --baseline): "
                         f"{changed[:4] or 'no recorded inventory'}")
    return dict(status=status, loader="passed" if status == "passed" else "not run")


FITQ2_SCHEMA = "cuteafd-fitq-v1"         # ``fitq2.ADDENDUM_SCHEMA`` (fitq2 imports numpy; publish does not)
FITQ2_RECEIPT = "verify-fitq2.json"      # ``cli.FITQ2_RECEIPT``: under the package's receipts, written by the MCQ run
FITQ2_MANIFEST, FITQ2_ADDENDUM, INDEX = "fitq_manifest.json", "cuteafd.json", "model.safetensors.index.json"
CARD = "README.md"                       # written by ``release``'s card step after the run's verify


def _document(path, what):
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"{what} {path} is not readable JSON: {error}") from None
    if not isinstance(document, dict):
        raise ValueError(f"{what} {path} is not a JSON object")
    return document


def fitq2_package(output):
    """The package is a FITQ 2.0 checkpoint: its ``cuteafd.json`` names the FITQ 2.0 addendum schema."""
    path = Path(output) / FITQ2_ADDENDUM
    return path.is_file() and _document(path, "the addendum").get("schema") == FITQ2_SCHEMA


def fitq2_inventory(output, ignore=IGNORE_PATTERNS):
    """The verify-time inventory of a FITQ 2.0 package, every file but the card as {name: {bytes, sha256}}: a weight
    file's sha256 is the one the writer computed and recorded in the manifest (``meta.shards``; never read again),
    every other file is hashed now (they are small). ``verify-fitq2`` records it beside its report."""
    output = Path(output)
    meta = _document(output / FITQ2_MANIFEST, "the manifest").get("meta")
    shards = {row.get("file"): row for row in (meta.get("shards") or []) if isinstance(row, dict)} \
        if isinstance(meta, dict) else {}
    files = {}
    for name, path in sorted(package_files(output, ignore).items()):
        if name == CARD:
            continue
        size = path.stat().st_size
        if name in shards:
            if size != shards[name].get("bytes") or not isinstance(shards[name].get("sha256"), str):
                raise ValueError(f"{name} is not the {shards[name].get('bytes')} bytes the manifest records")
            files[name] = dict(bytes=size, sha256=shards[name]["sha256"])
        else:
            with path.open("rb") as stream:
                files[name] = dict(bytes=size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    missing = sorted(set(shards) - set(files))
    if missing:
        raise ValueError(f"weight files the manifest names are absent: {missing[:4]}")
    return files


_NATIVE_V5_RUN_PROVENANCE_KEYS = (
    "schema", "identity", "source", "recipe", "dataset", "components", "activations", "tool",
)


def _check_fork_decode(proof):
    decoded = proof.get("decode")
    if (not isinstance(decoded, list) or not decoded or not isinstance(proof.get("codes"), list)
            or not all(isinstance(r, dict) and isinstance(r.get("code"), str)
                       and "fork-v2-decoder-exact" in str(r.get("comparison")).split("+") for r in decoded)
            or sorted({r["code"] for r in decoded}) != proof["codes"]):
        raise ValueError("Panel v5 verification needs the fork decode sample for each code")


def _check_native_v5_run(run, row, addendum, report):
    provenance = addendum.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("native Panel v5 addendum has no provenance object")
    identity = provenance.get("identity")
    run_provenance = run.get("provenance")
    if (run.get("status") != "complete" or run.get("identity") != identity
            or not isinstance(run_provenance, dict)
            or any(run_provenance.get(k) != provenance.get(k) for k in _NATIVE_V5_RUN_PROVENANCE_KEYS)
            or row.get("status") != "complete" or row.get("kind") != "fitq2"
            or row.get("verify_fitq2") != "passed"
            or not isinstance(report.get("addendum"), dict)
            or report["addendum"].get("source") != addendum.get("source")):
        raise ValueError("run.json provenance or package row disagrees with native Panel v5 package")


def _check_curve_receipts(directory, output, report, addendum, kind):
    """A relocated Panel v5 encode needs *both* the original completion/run and a fresh staged verification."""
    directory = Path(directory)
    original = _document(directory / "packages" / output.name / FITQ2_RECEIPT, "the original Panel v5 verification")
    provenance = addendum.get("provenance")
    identity = provenance.get("identity") if isinstance(provenance, dict) else None
    if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{32}", identity):
        raise ValueError("wrong Panel v5 identity")
    if kind == "curve":
        complete = _document(directory / "complete.json", "the curve completion")
        if (complete.get("status") != "complete" or complete.get("kind") != "fitq2"
                or complete.get("variant") != "V" or complete.get("verification") != "passed"
                or complete.get("identity") != identity or complete.get("output") != original.get("output")
                or not isinstance(original.get("output"), str) or not Path(original["output"]).is_absolute()
                or Path(original["output"]).parts[-2:] != ("weights", output.name)
                or Path(original["output"]).resolve() == output):
            raise ValueError("wrong Panel v5 curve completion, identity or original output")
        row = complete
    elif kind == "native":
        run = _document(directory / "run.json", "the original run result")
        packages = run.get("packages")
        row = packages.get(output.name) if isinstance(packages, dict) else None
        if not isinstance(row, dict):
            raise ValueError(f"original run.json has no package row for {output.name}")
        _check_native_v5_run(run, row, addendum, original)
        if (row.get("output") != original.get("output")
                or not isinstance(original.get("output"), str) or not Path(original["output"]).is_absolute()
                or Path(original["output"]).name != output.name
                or Path(original["output"]).resolve() == output
                or not isinstance(run.get("output"), str) or not Path(run["output"]).is_absolute()
                or Path(run["output"]) != Path(original["output"]).parent
                or not isinstance(row.get("receipts"), str) or not Path(row["receipts"]).is_absolute()
                or Path(row["receipts"]).parts[-2:] != ("packages", output.name)):
            raise ValueError("wrong original native Panel v5 run output or receipts path")
    else:
        raise ValueError(f"unsupported Panel v5 provenance kind {kind!r}")
    fields = ("status", "name", "weights_sha256", "shards", "bytes", "inventory", "codes", "addendum")
    if (any(original.get(k) != report.get(k) for k in fields) or not isinstance(report.get("addendum"), dict)
            or report["addendum"].get("source") != addendum["source"]):
        raise ValueError("original Panel v5 verification and fresh staged verification disagree")
    for proof in (original, report):
        _check_fork_decode(proof)
    return row


def require_fitq2_verified(root, output, baseline, ignore=IGNORE_PATTERNS, *, repo=None, curve_receipts=None):
    """The receipts root ``root`` (``RUN_ROOT/packages/NAME``) holds the run's passed ``verify-fitq2.json`` of exactly
    this package, and nothing in the package changed since. Fails closed on any of:

    - the report: status ``passed``, its ``name`` the package directory's name, its ``output`` this package;
    - the weights: the index and the manifest's ``meta.shards`` name the same files, each the size the manifest
      records, and their count and total are the report's ``shards`` and ``bytes``;
    - ``weights_sha256``: the report, the manifest, ``cuteafd.json`` (``base``) and ``run.json`` agree;
    - ``run.json`` (``RUN_ROOT/run.json``): a complete run whose row for this package names these receipts and this
      output, says ``verify_fitq2: passed`` and records the same weight file count and bytes;
    - the report's ``inventory`` (``fitq2_inventory``, recorded at verify time) names exactly the package's files
      but ``README.md`` (the release's card), each at its size now;
    - the baseline (the LFS ids ``publish`` uploads by, the release's one hash pass) names exactly the package's
      files, and each one's sha256 there is the inventory's, so a weight file's is the one the writer recorded in the
      manifest. A relocated Panel v5 run (legacy curve with ``complete.json`` or native MCQ with ``run.json``)
      uses ``--curve-receipts`` with its original receipts plus a fresh staged verification, and its relocated files
      are hashed against the baseline. An in-place native Panel v5 run verifies directly against ``run.json``.

    Returns the verification for the publish receipt."""
    root, output = Path(root).resolve(), Path(output).resolve()
    path = root / FITQ2_RECEIPT

    def refuse(why):
        raise ValueError(f"publish needs the run's passed verify-fitq2 of exactly this FITQ 2.0 package ({path}): {why}")

    if not path.is_file():
        refuse("no report")
    report = _document(path, "the verify-fitq2 report")
    if report.get("status") != "passed":
        refuse(f"status {report.get('status')!r}")
    if report.get("name") != output.name:
        refuse(f"it names the package {report.get('name')!r}, not {output.name!r}")
    if not isinstance(report.get("output"), str) or Path(report["output"]).resolve() != output:
        refuse(f"it verified {report.get('output')!r}, not {output}")
    manifest = _document(output / FITQ2_MANIFEST, "the manifest")
    meta = manifest.get("meta")
    shards = meta.get("shards") if isinstance(meta, dict) else None
    if not (isinstance(shards, list) and shards and all(isinstance(row, dict) and isinstance(row.get("file"), str)
                                                        and type(row.get("bytes")) is int for row in shards)):
        refuse("the manifest has no meta.shards with file and bytes")
    weight_map = _document(output / INDEX, "the index").get("weight_map")
    files = [row["file"] for row in shards]
    if not isinstance(weight_map, dict) or sorted(set(weight_map.values())) != sorted(files) or len(set(files)) != len(files):
        refuse(f"the index and the manifest name other weight files: {sorted(set(files) ^ set((weight_map or {}).values()))[:4]}")
    for row in shards:
        weight = output / row["file"]
        if weight.is_symlink() or not weight.is_file() or weight.stat().st_size != row["bytes"]:
            refuse(f"{row['file']} is not a regular file of the {row['bytes']} bytes the manifest records")
    count, total = len(shards), sum(row["bytes"] for row in shards)
    if count != report.get("shards") or total != report.get("bytes"):
        refuse(f"the package has {count} weight files of {total} bytes, the report {report.get('shards')!r} of "
               f"{report.get('bytes')!r}")
    addendum = _document(output / FITQ2_ADDENDUM, "the addendum")
    try:
        naming.fitq2_core(output.name, addendum["source"]["repo"], manifest["tensors"])
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        refuse(f"cannot match the package name to its core: {error}")
    public = naming.fitq2_public_name(output.name, repo, addendum)
    v5_kind = naming.panel_v5_provenance_kind(addendum) if public != output.name else None
    if curve_receipts is not None:
        if (public == output.name or root.name != output.name or root.parent.name != "packages"
                or (root.parent.parent / "run.json").exists() or root.is_relative_to(Path(curve_receipts).resolve())):
            refuse("--curve-receipts needs a separate Panel v5 stage and the -cal-v5 repository")
        row = _check_curve_receipts(curve_receipts, output, report, addendum, v5_kind)
    else:
        run_path = root.parent.parent / "run.json"
        run = _document(run_path, "the run result") if run_path.is_file() else {}
        packages = run.get("packages")
        row = packages.get(output.name) if isinstance(packages, dict) else None
        if run.get("status") != "complete" or not isinstance(row, dict):
            refuse(f"{run_path} is not a complete run with this package")
        if (row.get("verify_fitq2") != "passed" or not isinstance(row.get("receipts"), str)
                or Path(row["receipts"]).resolve() != root or not isinstance(row.get("output"), str)
                or Path(row["output"]).resolve() != output):
            refuse(f"run.json's row for {output.name} is not this package's passed verify-fitq2")
        if public != output.name:
            if v5_kind != "native":
                refuse("a legacy Panel v5 curve needs --curve-receipts with its original complete.json")
            _check_native_v5_run(run, row, addendum, report)
            _check_fork_decode(report)
    base = addendum.get("base")
    digests = (report.get("weights_sha256"), meta.get("weights_sha256"),
               base.get("weights_sha256") if isinstance(base, dict) else None, row.get("weights_sha256"))
    if len(set(digests)) != 1 or not re.fullmatch(r"[0-9a-f]{64}", str(digests[0])):
        refuse(f"weights_sha256 differs between the report, manifest, cuteafd.json and completion: {digests}")
    if row.get("weight_files") != count or row.get("weight_bytes") != total:
        refuse(f"completion row for {output.name} differs from verify-fitq2 ({count} files, {total} bytes)")
    inventory = report.get("inventory")
    if not isinstance(inventory, dict) or not all(isinstance(row, dict) for row in inventory.values()):
        refuse("it records no file inventory (a report from before #1065): rerun "
               "`python -m quantization.mcq verify-fitq2 PACKAGE --name NAME --receipts RUN_ROOT/packages/NAME`")
    present = package_files(output, ignore)
    files = {name: entry for name, entry in present.items() if name != CARD}
    if set(files) != set(inventory):
        refuse(f"the package holds other files than it verified: {sorted(set(files) ^ set(inventory))[:4]}")
    resized = sorted(name for name, entry in files.items() if entry.stat().st_size != inventory[name].get("bytes"))
    if resized:
        refuse(f"package files changed size since it: {resized[:4]}")
    differ = [row["file"] for row in shards if inventory[row["file"]].get("sha256") != row.get("sha256")]
    if differ:
        refuse(f"its inventory's sha256 of {differ[:4]} is not the one the manifest records")
    recorded = read_baseline(baseline)
    if set(recorded) != set(present):
        refuse(f"the baseline {baseline} names other files than the package: {sorted(set(recorded) ^ set(present))[:4]}")
    changed = sorted(name for name in files if recorded[name] != inventory[name].get("sha256"))
    if changed:
        refuse(f"package files changed since it (the baseline's sha256 is not the verified one): {changed[:4]}")
    if public != output.name:
        from . import release
        if CARD not in present:
            refuse("missing Panel v5 card")
        release.check_card(present[CARD], output, output.name)
        card = present[CARD].read_text()
        if (f"# {public.replace('-FITQ2-', ' FITQ2 ', 1)}" not in card.splitlines()
                or release.front_matter(card).get("datasets") != [naming.PANEL_V5_DATASET]):
            refuse("the card must name the -cal-v5 repository and Panel v5 dataset")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(status="passed", loader="not run", check="verify-fitq2", report=str(path), report_sha256=digest)
    if public != output.name:
        for name in present if curve_receipts is not None else (FITQ2_ADDENDUM, CARD):
            with present[name].open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != recorded[name]:
                    refuse(f"staged file differs from baseline: {name}")
        result["identity"] = addendum["provenance"]["identity"]
    if curve_receipts is not None:
        result["curve_receipts"] = str(Path(curve_receipts).resolve())
    return result


def publish(output, repo, baseline, root, *, options=None, api=None, ignore=IGNORE_PATTERNS, curve_receipts=None):
    """Create the public repository if needed, upload every batch, verify on the Hub, write the receipt."""
    output = Path(output).resolve(strict=True)
    with package_fence(output.parent):
        return _publish(output, repo, baseline, root, options, api, ignore, curve_receipts)


def _publish(output, repo, baseline, root, options, api, ignore, curve_receipts):
    use_http_lfs()  # HF_HUB_DISABLE_XET=1 before the SDK is imported or used.
    options = options or hub_lfs.UploadOptions()
    root = Path(root).resolve()
    if root == output or output in root.parents:
        raise ValueError("the run root must lie outside the package")
    verification = require_verified(root, output, baseline, ignore, repo=repo, curve_receipts=curve_receipts)
    summary, paths, digests = plan(output, baseline, options, ignore=ignore)
    state = root / "publish"
    state.mkdir(parents=True, exist_ok=True)
    small = check_small_files(paths, digests, state, options.workers)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True, private=False)
    weights = {name: digest for name, digest in digests.items() if name.endswith(".safetensors")}
    hub_lfs.upload_folder(api, repo, output, ignore_patterns=list(ignore), state=state, digests=weights,
                          commit_message=COMMIT_MESSAGE, options=options, private=False)
    info = api.repo_info(repo, repo_type="model")
    if info.private:
        raise ValueError("the repository is private; quant repositories are public")
    verified = verify_remote(api, repo, info.sha, paths, digests, small)
    receipt = dict(schema=SCHEMA, status="passed", repo=repo, private=False, revision=info.sha,
                   workers=options.workers, batch_files=options.batch_files, xet=False,
                   files=len(verified), total_bytes=summary["total_bytes"], verification=verification,
                   baseline=str(Path(baseline).resolve()),
                   baseline_sha256=hashlib.sha256(Path(baseline).read_bytes()).hexdigest(), manifest=verified)
    target = root / "publish-receipt.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, target)
    return receipt


def main(args):
    if os.environ.get("HF_HUB_OFFLINE") and not args.dry_run:
        raise ValueError("publish needs the network: unset HF_HUB_OFFLINE")
    options = hub_lfs.UploadOptions(args.upload_workers, args.upload_batch_files)
    if not MIN_BATCH_FILES <= options.batch_files <= MAX_BATCH_FILES:
        raise ValueError(f"publish batches hold {MIN_BATCH_FILES} to {MAX_BATCH_FILES} files")
    curve_receipts = getattr(args, "curve_receipts", None)
    if args.dry_run:
        with package_fence(Path(args.output).resolve().parent):
            verification = require_verified(args.root, args.output, args.baseline, repo=args.repo,
                                            curve_receipts=curve_receipts)
            summary = plan(args.output, args.baseline, options)[0]
        return dict(status="dry-run", repo=args.repo, xet=False, verification=verification, **summary)
    receipt = publish(args.output, args.repo, args.baseline, args.root, options=options, curve_receipts=curve_receipts)
    return {key: value for key, value in receipt.items() if key != "manifest"}
