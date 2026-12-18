"""``python -m quantization.mcq publish OUTPUT --repo ORG/NAME --baseline SHA256FILE --root ROOT``

Uploads a finished MCQ package through the shared verified, resumable HTTP LFS
publisher (``hub_lfs.upload_folder``); nothing here moves bytes itself. Weight
SHA256s come from the package's sha256sum baseline, never from rereading the
weights; the small files are hashed once (and cached under the run root) and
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
    # then the same without --dry-run (add --private for a private repository)

--root is the MCQ run root: it must hold the verification.json of this package with every package check passed; the loader check (``verify --planner``) is not required, and the receipt records whether it ran (run verify with --baseline FILE: it records every file's size and sha256, weights from the baseline; publish recomputes them and refuses any added, missing or changed file; a report without an inventory needs verify re-run) (publish state and receipt go under root/publish). Run it detached (``peerswarm job run --host maxq``), and repeat the same command
to resume; ``HF_HUB_OFFLINE`` must be unset.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hub_lfs
from mc_postpublish import package_fence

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


def require_verified(root, output, baseline, ignore=IGNORE_PATTERNS):
    """The run root holds a verification of exactly this package with every package check passed:
    the same files, sizes, non-weight sha256s and weight baseline sha256s. The loader check is not
    required; a report that says a loader ran must also say it passed. Returns the verification
    status and the loader's state for the receipt."""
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


def publish(output, repo, baseline, root, *, private=False, options=None, api=None, ignore=IGNORE_PATTERNS):
    """Create the repository if needed, upload every batch, verify on the Hub, write the receipt."""
    output = Path(output).resolve(strict=True)
    with package_fence(output.parent):
        return _publish(output, repo, baseline, root, private, options, api, ignore)


def _publish(output, repo, baseline, root, private, options, api, ignore):
    from hub_requirements import use_http_lfs
    use_http_lfs()  # HF_HUB_DISABLE_XET=1 before the SDK is imported or used.
    options = options or hub_lfs.UploadOptions()
    root = Path(root).resolve()
    if root == output or output in root.parents:
        raise ValueError("the run root must lie outside the package")
    verification = require_verified(root, output, baseline, ignore)
    summary, paths, digests = plan(output, baseline, options, ignore=ignore)
    state = root / "publish"
    state.mkdir(parents=True, exist_ok=True)
    small = check_small_files(paths, digests, state, options.workers)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True, private=private)
    weights = {name: digest for name, digest in digests.items() if name.endswith(".safetensors")}
    hub_lfs.upload_folder(api, repo, output, ignore_patterns=list(ignore), state=state, digests=weights,
                          commit_message=COMMIT_MESSAGE, options=options, private=private)
    info = api.repo_info(repo, repo_type="model")
    if bool(info.private) != private:
        raise ValueError("the repository's visibility differs from the request")
    verified = verify_remote(api, repo, info.sha, paths, digests, small)
    receipt = dict(schema=SCHEMA, status="passed", repo=repo, private=private, revision=info.sha,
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
    if args.dry_run:
        with package_fence(Path(args.output).resolve().parent):
            verification = require_verified(args.root, args.output, args.baseline)
            summary = plan(args.output, args.baseline, options)[0]
        return dict(status="dry-run", repo=args.repo, private=args.private, xet=False, verification=verification,
                    **summary)
    receipt = publish(args.output, args.repo, args.baseline, args.root, private=args.private, options=options)
    return {key: value for key, value in receipt.items() if key != "manifest"}
