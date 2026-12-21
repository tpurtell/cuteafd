"""``python -m quantization.mcq release --recipe RECIPE --root RUN_ROOT --package NAME --repo ORG/NAME --card CARD.md
[--baseline FILE] [--discard OTHER ...] [--dry-run]``

A finished MCQ package to a public, verified, imported, pinned release, and the removal of what its run owns, in
one command. Each step checks its own receipt first and runs only when that check fails, so the same command
resumes after a crash at any point:

1. ``card``: the approved card becomes the package's ``README.md`` (front matter: ``library_name: cuteafd``,
   ``base_model``, ``license``, tags ``exl3`` and ``mixture-of-experts``, or for a FITQ 2.0 package (``cuteafd.json``)
   ``fitq``, ``fitq2`` and ``mixture-of-experts`` with ``base_model`` its source repository, a ``<Model>-FITQ2-K<width>``
   or ``<Model>-FITQ2-<bpw>bpw`` name (append ``-<core_code>`` unless fq6), no ``FITQp`` or ``-MC`` in the card, the FITQ 2.0 loader named and the engine
   fidelity stated (``python -m quantization.mcq fitq2-card`` writes such a card, ``fitq2_card.py``);
   the source's license file, ``LICENSE`` or
   ``LICENSE.<ext>`` such as NemoChonk's ``LICENSE.md``, is a regular, non-empty package file). A different
   ``README.md`` already there is refused.
2. ``baseline``: ``sha256sum`` of every package file, niced, one file at a time, into
   ``RUN_ROOT/packages/NAME/NAME.sha256`` (or ``--baseline``, outside the package), the LFS ids ``publish`` uses.
3. ``verify``: ``mcq verify --baseline`` in the dev container, until the verification of exactly this package
   passes (``publish.require_verified``). It needs the job to hold this host's GPU lock (``GPU_LOCKS``); a job that
   holds it stops once ``verify`` is done, and the same command, run again as a job without locks, does the rest.
   A FITQ 2.0 package's verification is its run's passed ``verify-fitq2.json``, checked against the package
   (``publish.require_fitq2_verified``: name, path, weight files and bytes, ``weights_sha256``, nothing changed
   since); nothing is started and no lock is needed, and a check that fails stops the release.
4. ``publish``: public HTTP LFS with its receipt; an interrupted upload never sends a committed file again.
5. ``inputs``: ``postpublish-inputs``, the token-free Hub audit of this repository.
6. ``stage``: hard links into an HF cache under ``RUN_ROOT/packages/NAME/stage`` with ``refs/keep/cuteafd-<sha8>``.
7. ``import``: ``nest hf import --offline --no-copy``; a rerun waits on the job it started.
8. ``hub``: every SparkNest snapshot file's size and sha256 through the mount, every blob in the hub, sealed on a
   host with its size and written by no host, and the keep ref naming the published commit. A keep ref the import
   did not carry is refused (a nest fix).
9. ``cleanup``: exact paths the run owns, each logged in the release record before it is renamed to
   ``.<name>.release-removing`` beside itself and removed; a crash finishes only that logged path. In order: the
   package, the stage, the outputs of packages named with ``--discard``, the run root (once every package of the
   run is released from this run root or discarded, after its receipts and logs are copied into the record), and
   the output directory when it is empty (``rmdir``). Before any of them, steps 1-8 hold again and the SparkNest
   snapshot is hashed again in this same run; right before each one, under the package directory's fence for a
   package, its inventory, a single device without mount points, and no job or process using it are checked again.
   Nothing outside ``peerswarm.state/work/scratch`` and nothing else is removed, except for a FITQ 2.0 run under
   ``peerswarm.state/work/data/<YYYY>/<MM>/<DD>/<run>`` (``out/`` and a run root beside it, or ``out/`` inside a
   run root directly in it): there its packages in
   ``out/``, ``out/`` once empty and this package's stage under the run root go, and the run root itself, with its
   receipts, sha256 lists and logs, stays. A failed check stops the release with nothing removed by that step.

The record (``peerswarm.state/work/data/mcq-releases/NAME``) holds ``release.json`` (each step, each removal and
its plan) and the copied evidence; it outlives the run root. ``--dry-run`` prints the steps' states, the GPU lock
the verify step needs, the upload plan and every removal with its files and bytes, and changes nothing. It and the
release itself first refuse, before anything is published, a layout whose removals are not the run's own.

Environment: as ``publish`` (the gate venv with the pinned hub, network, ``HF_HUB_OFFLINE`` unset, the token in
``~/.cache/huggingface/token``), on the host that holds the package and is a SparkNest node, as a ``peerswarm job
run`` (with this host's GPU lock while ``verify`` is pending, without locks after it).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
import tomllib

from . import hub_lfs, mc_postpublish as post, postpublish_inputs, publish as publishing

SCHEMA = "cuteafd-mcq-release-v1"
STEPS = ("card", "baseline", "verify", "publish", "inputs", "stage", "import", "hub")
KINDS = ("package", "stage", "discarded", "run-root", "empty-dir")
STATUSES = ("planned", "renamed", "removed")
CARD_TAGS = ("exl3", "mixture-of-experts")
FITQ2_CARD_TAGS = ("fitq", "fitq2", "mixture-of-experts")
FITQ2_DENSE_CARD_TAGS = ("fitq", "fitq2")
FITQ2_LOADER = "FITQ 2.0 loader"          # a FITQ 2.0 card says the package needs CuteAFD's FITQ 2.0 loader
FITQ2_FIDELITY = "Engine fidelity"         # and states the engine fidelity, "not measured yet" without a receipt
FORK_LOADER_LIBRARIES = ("pypcre==0.6.6", "logbar==0.4.16")   # The fork's extension loader; not in the dev images.
VERIFY_MAX_RUN = 4 * 3600
# The PeerSwarm locks a verify on each quant host takes (peerswarm.toml [resources]); the last one is its GPU. A
# GB10 build host's GPU lock goes with its host lock, and the job takes both with --exclusive.
GPU_LOCKS = {"maxq": ("maxq",), "kakapo": ("kakapo", "kakapo-gpu"), "cassowary": ("cassowary", "cassowary-gpu")}
# What the record keeps of a run root before it is removed: the run result, the probe, the attempts and the
# journal's identity, frontier, progress and events. Every receipt under ``packages/`` is kept as well, except the
# stages (hard links of whole packages).
RUN_EVIDENCE = ("run.json", "probe.json", "attempts.jsonl", "journal/identity.json", "journal/frontier.json",
                "journal/progress.json", "journal/events.jsonl")
PACKAGE_EVIDENCE = ("per-module-errors.csv", "README.md")
FITQ2_EVIDENCE = (*PACKAGE_EVIDENCE, "cuteafd.json")


class Refused(ValueError):
    """A check failed: the release stops and removes nothing more."""


def state_root():
    return Path.home() / "Developer/cuteafd/peerswarm.state"


def records_root():
    return state_root() / "work/data/mcq-releases"


def scratch_root():
    return state_root() / "work/scratch"


def data_root():
    return state_root() / "work/data"


def data_run(path):
    """The dated run directory ``work/data/<YYYY>/<MM>/<DD>/<run>`` strictly holding ``path``, else None."""
    data, path = data_root(), Path(path)
    if not post.contained(path, data):
        return None
    parts = path.relative_to(data).parts
    if len(parts) < 5 or not all(re.fullmatch(rf"\d{{{width}}}", part) for part, width in zip(parts, (4, 2, 2))):
        return None
    return data.joinpath(*parts[:4])


def log(message):
    print(f"[mcq release {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def quant_host():
    """This host's PeerSwarm name: the job's ``PEERSWARM_REMOTE_HOST``, else the host name through the telemetry
    aliases of ``peerswarm.toml`` (maxq's WSL name is ``oliver``)."""
    named = os.environ.get("PEERSWARM_REMOTE_HOST", "").strip()
    if named:
        return named
    config = tomllib.loads((Path(__file__).resolve().parents[2] / "peerswarm.toml").read_text())
    name = socket.gethostname()
    return config.get("telemetry", {}).get("host_aliases", {}).get(name, name)


def held_locks():
    return {lock.strip() for lock in os.environ.get("PEERSWARM_LOCKS_HELD", "").split(",") if lock.strip()}


def gpu_lock_held():
    """The job holds this host's GPU lock: the steps after ``verify`` do not run under it."""
    held = held_locks()
    locks = GPU_LOCKS.get(quant_host()) if held else None
    return bool(locks) and locks[-1] in held


def require_gpu_lock():
    host = quant_host()
    locks = GPU_LOCKS.get(host)
    if locks is None:
        raise Refused(f"verify runs on a quant host with a GPU lock ({', '.join(GPU_LOCKS)}), not on {host}")
    if not set(locks) <= held_locks():
        exclusive = " --exclusive" if len(locks) > 1 else ""
        raise Refused(f"verify needs this job to hold {','.join(locks)}: run the same command as `peerswarm job run "
                      f"--host {host} --locks {','.join(locks)}{exclusive} ...`; it stops after verify, and a job "
                      f"without locks then does the rest")


def front_matter(text):
    """The card's YAML front matter as {key: value or [items]}; only the flat form cards use."""
    lines = text.splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise Refused("the card has no front matter")
    keys, current = {}, None
    for line in lines[1:lines.index("---", 1)]:
        if line.lstrip().startswith("- ") and current is not None:
            keys.setdefault(current, []).append(line.lstrip()[2:].strip())
        elif line.strip():
            key, _, value = line.partition(":")
            current = key.strip()
            if value.strip():
                keys[current] = value.strip()
    return keys


def fitq2_source(package):
    """A FITQ 2.0 package's source ``{repo, revision}`` from its ``cuteafd.json``; None for any other package.
    Once the addendum names the FITQ 2.0 schema, a missing or malformed source (repo and revision) is refused, never read as legacy."""
    path = Path(package) / "cuteafd.json"
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text())
    except ValueError as error:
        raise Refused(f"{path} is not JSON: {error}") from None
    if not isinstance(document, dict) or document.get("schema") != "cuteafd-fitq-v1":
        return None
    source = document.get("source")
    if not isinstance(source, dict) or not all(isinstance(source.get(key), str) and source[key]
                                               for key in ("repo", "revision")):
        raise Refused(f"{path} names the FITQ 2.0 schema but no source.repo and source.revision: {source!r}")
    return source


def fitq2_has_experts(package):
    """Whether a FITQ 2.0 package's manifest contains routed expert records; fails closed if the manifest is missing or malformed."""
    manifest = Path(package) / "fitq_manifest.json"
    if not manifest.is_file():
        raise Refused(f"{manifest} is missing")
    try:
        document = json.loads(manifest.read_text())
    except (OSError, ValueError) as error:
        raise Refused(f"{manifest} is not readable JSON: {error}") from None
    tensors = document.get("tensors") if isinstance(document, dict) else None
    if not isinstance(tensors, dict):
        raise Refused(f"{manifest} has no tensors object")
    return any(isinstance(record, dict) and record.get("role") == "expert" for record in tensors.values())


def check_card(card, package=None, name=None):
    """The card's front matter; for a FITQ 2.0 package also ``base_model`` = its source and its 2.0 name."""
    keys = front_matter(Path(card).read_text())
    tags = keys.get("tags") if isinstance(keys.get("tags"), list) else []
    source = fitq2_source(package) if package is not None else None
    if source is not None:
        wanted = FITQ2_CARD_TAGS if fitq2_has_experts(package) else FITQ2_DENSE_CARD_TAGS
    else:
        wanted = CARD_TAGS
    missing = [key for key in ("base_model", "license") if not isinstance(keys.get(key), str)]
    if keys.get("library_name") != "cuteafd" or missing or not set(wanted) <= set(tags):
        raise Refused(f"the card's front matter needs library_name: cuteafd, base_model, license and the tags "
                      f"{', '.join(wanted)} (missing {missing or 'library_name or tags'})")
    if source is None:
        return
    if keys["base_model"] != source["repo"]:
        raise Refused(f"the card's base_model {keys['base_model']!r} is not the package's source {source['repo']!r}")
    if name is not None:
        from . import naming
        if not re.fullmatch(naming.fitq2_name_pattern(naming.model_name(source["repo"])), name):
            raise Refused(f"a FITQ 2.0 package is named <Model>-FITQ2-K<width> or <Model>-FITQ2-<bpw>bpw "
                          f"with a -<core_code> suffix unless fq6 (no -MC): {name!r}")
    text = Path(card).read_text()
    wrong = sorted(set(re.findall(r"FITQp|-MC\b", text)))
    if wrong:
        raise Refused(f"a FITQ 2.0 card names its packages FITQ2 only, never {' or '.join(wrong)}")
    if FITQ2_LOADER not in text or FITQ2_FIDELITY not in text:
        raise Refused(f"a FITQ 2.0 card says the package needs CuteAFD's {FITQ2_LOADER} and states the engine fidelity "
                      f"({FITQ2_FIDELITY!r}; 'not measured yet' without a fidelity receipt)")


def tree(path):
    """{(device, inode): (bytes, links, seen)} of the regular files below ``path`` and its entry count (links
    included); for sizes only."""
    inodes, entries = {}, 0
    for base, names, leaves in os.walk(path, followlinks=False):
        for name in leaves + [n for n in names if (Path(base) / n).is_symlink()]:
            md = os.lstat(Path(base) / name)
            entries += 1
            if stat.S_ISREG(md.st_mode):
                key = (md.st_dev, md.st_ino)
                size, links, seen = inodes.get(key, (md.st_size, md.st_nlink, 0))
                inodes[key] = (size, links, seen + 1)
    return inodes, entries


def measure(paths):
    """Entries and apparent bytes of each path, and the bytes whose every link lies inside the paths."""
    rows, inodes = [], {}
    for path in paths:
        found, entries = tree(path) if path.is_dir() else ({}, 0)
        rows.append(dict(entries=entries, bytes=sum(size * seen for size, _, seen in found.values())))
        for key, (size, links, seen) in found.items():
            inodes[key] = (size, links, inodes.get(key, (0, 0, 0))[2] + seen)
    last = sum(size for size, links, seen in inodes.values() if seen >= links)
    return rows, last


def mount_points():
    """Every mount point of this process's namespace (``/proc/self/mountinfo``, octal escapes decoded)."""
    points = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        field = line.split()[4]
        points.append(Path(field.encode().decode("unicode_escape")))
    return points


def single_tree(root, *, links=False, empty_dirs=False):
    """Every entry below ``root``, which is a directory on one device with no mount point at or below it, as
    {relative name: lstat} of the entries that are not directories. Refused: a symlink (unless ``links``), any
    other special file, and a directory that leads to no file (unless ``empty_dirs``)."""
    root = Path(root)
    md = os.lstat(root)
    if not stat.S_ISDIR(md.st_mode) or os.path.ismount(root):
        raise Refused(f"not a plain directory: {root}")
    mounted = [point for point in mount_points() if post.contained(point, root)]
    if mounted:
        raise Refused(f"a mount point is at or below {root}: {mounted[0]}")
    device, entries, directories = md.st_dev, {}, set()

    def fail(error):
        raise error

    for base, names, leaves in os.walk(root, followlinks=False, onerror=fail):
        for name in names + leaves:
            path = Path(base) / name
            md = os.lstat(path)
            if md.st_dev != device or os.path.ismount(path):
                raise Refused(f"another device or a mount point below {root}: {path}")
            if stat.S_ISDIR(md.st_mode):
                directories.add(path)
            elif stat.S_ISREG(md.st_mode) or (links and stat.S_ISLNK(md.st_mode)):
                entries[path.relative_to(root).as_posix()] = md
            else:
                raise Refused(f"a symlink or special file below {root}: {path}")
    if not empty_dirs:
        needed = {parent for name in entries for parent in (root / name).parents
                  if parent != root and post.contained(parent, root)}
        if directories != needed:
            raise Refused(f"an unexpected empty directory below {root}: {sorted(directories - needed)[:2]}")
    return entries


def copy_tree_files(root, names, target):
    """Copy ``root``'s regular files ``names`` into the directory ``target`` at once: into a temporary directory
    beside it, each file synced and checked, then renamed into place. Returns the names copied."""
    target = Path(target)
    partial = target.with_name("." + target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    copied = []
    for name in names:
        source = Path(root) / name
        if source.is_symlink() or not source.is_file():
            continue
        destination = partial / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        with destination.open("rb+") as file:
            os.fsync(file.fileno())
        if post.sha256_file(destination) != post.sha256_file(source):
            raise Refused(f"the evidence copy differs: {source}")
        copied.append(name)
    partial.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)       # a copy a crash left before the record named it
    os.replace(partial, target)
    post.fsync_directory(target.parent)
    return copied


class Release:
    """One package's release. ``api`` (the Hub client, for publish and the token-free audit), ``fetch`` (the Hub's
    attributes file), ``run_verify``, ``nest``, ``hub`` and ``options`` are injected by tests."""

    def __init__(self, recipe, root, name, repo, card, *, baseline=None, discard=(), api=None, fetch=None,
                 run_verify=None, nest="nest", hub=None, options=None):
        if not name or Path(name).name != name or name in (".", ".."):
            raise Refused(f"a package name is one path component: {name!r}")
        self.recipe, self.root, self.name, self.repo = Path(recipe).resolve(), Path(root).resolve(), name, repo
        self.card, self.discard = Path(card).resolve(), sorted(set(discard))
        self.api, self.fetch, self.nest = api, fetch, nest
        self.run_verify = run_verify or container_verify
        self.hub = Path(hub) if hub is not None else post.SPARKNEST_HUB
        self.options = options or hub_lfs.UploadOptions()
        self.record_dir = records_root() / name
        self.record_path = self.record_dir / "release.json"
        self.proved = False
        if self.record_path.exists():
            self.record = post.load(self.record_path)
            mine = dict(schema=SCHEMA, package=name, repo=repo, root=str(self.root))
            if any(self.record.get(key) != value for key, value in mine.items()):
                raise Refused(f"the release record {self.record_path} is of another release: "
                              f"{ {key: self.record.get(key) for key in mine} }")
            if baseline is not None and str(Path(baseline).resolve()) != self.record["baseline"]:
                raise Refused(f"--baseline {baseline} is not the baseline of this release: {self.record['baseline']}")
        else:
            self.record = self._new_record(baseline)
        self.output, self.output_dir = Path(self.record["output"]), Path(self.record["output_dir"])
        self.receipts, self.baseline = Path(self.record["receipts"]), Path(self.record["baseline"])
        self.post = self.receipts / "postpublish"
        if "fitq2" not in self.record:        # a record from before FITQ 2.0 releases: read from the package
            self.record["fitq2"] = self.output.is_dir() and fitq2_source(self.output) is not None
        if post.contained(self.baseline, self.output):
            raise Refused(f"the baseline {self.baseline} is inside the package")
        unknown = sorted(set(self.discard) - set(self.record["run_packages"]) | ({name} & set(self.discard)))
        if unknown:
            raise Refused(f"--discard names a package that is not another package of this run: {unknown}")
        self.check_record()

    def _new_record(self, baseline):
        path = self.root / "run.json"
        run = json.loads(path.read_text()) if path.is_file() else {}
        packages = run.get("packages") or {}
        if run.get("status") != "complete" or self.name not in packages:
            raise Refused(f"release needs a complete run with the package {self.name} ({path}: status "
                          f"{run.get('status')!r}, packages {sorted(packages)})")
        row = packages[self.name]
        receipts = Path(row["receipts"])
        fitq2 = fitq2_source(row["output"]) is not None if Path(row["output"]).is_dir() else False
        return dict(schema=SCHEMA, status="running", package=self.name, repo=self.repo, root=str(self.root), fitq2=fitq2,
                    recipe=str(self.recipe), card=str(self.card), output=row["output"], output_dir=run["output"],
                    receipts=str(receipts),
                    baseline=str(Path(baseline).resolve() if baseline else receipts / f"{self.name}.sha256"),
                    run_packages={key: dict(output=value["output"], receipts=value["receipts"])
                                  for key, value in packages.items()},
                    steps={}, removals=[])

    def save(self):
        post.atomic_json(self.record_path, self.record)

    @property
    def fitq2(self):
        return self.record.get("fitq2") is True

    def data_layout(self):
        """For a FITQ 2.0 release of a run under ``work/data``: ``(out, stage)``, the output directory and the stage
        (under the run root); else None. ``out`` is the dated run directory's ``out/`` beside the run root, or the
        ``out/`` inside a run root that is a direct child of that directory. Only these paths are ever removed
        there."""
        run = data_run(self.output_dir)
        if (not self.fitq2 or run is None or data_run(self.root) != run
                or post.contained(self.root, self.output_dir) or self.output.parent != self.output_dir):
            return None
        nested = self.root.parent == run and self.output_dir == self.root / "out"
        if self.output_dir != run / "out" and not nested:
            return None
        stage = self.stage_dir()
        return self.output_dir, (stage if post.contained(stage, self.root) and stage != self.root else None)

    def keeps_run_root(self):
        """A run root under ``work/data`` is never removed: its receipts, sha256 lists and logs stay there."""
        return post.contained(self.root, data_root())

    def check_record(self):
        """The record's own paths agree with each other, and each logged removal is one this release plans: a known
        kind at its one path, with its one trash name (none for the output directory) and a known status."""
        packages = self.record["run_packages"]
        if packages.get(self.name, {}).get("output") != str(self.output) or not isinstance(self.record["removals"], list):
            raise Refused(f"the release record {self.record_path} does not name this package's output")
        for row in self.record["removals"]:
            self.check_row(row)

    def removal_paths(self, kind):
        if kind == "package":
            return {str(self.output)}
        if kind == "stage":
            return {self.record["stage"]} if self.record.get("stage") else set()
        if kind == "discarded":
            return {row["output"] for key, row in self.record["run_packages"].items() if key != self.name}
        return {str(self.root)} if kind == "run-root" else {str(self.output_dir)}

    def check_row(self, row):
        kind, path = row.get("kind"), row.get("path")
        if kind not in KINDS or not isinstance(path, str):
            raise Refused(f"the release record {self.record_path} logs a removal this release does not plan: {row}")
        trash = None if kind == "empty-dir" else str(trash_of(Path(path)))
        if (path not in self.removal_paths(kind) or row.get("trash") != trash
                or row.get("status") not in STATUSES or (kind == "empty-dir" and row["status"] == "renamed")):
            raise Refused(f"the release record {self.record_path} logs a removal this release does not plan: {row}")

    # ---- the steps: ``check_<step>`` returns None when its receipt is valid, else why not; ``do_<step>`` runs it.

    def check_card(self):
        check_card(self.card, self.output, self.name)
        top = {name: path for name, path in publishing.package_files(self.output).items() if "/" not in name}
        licenses = [path for name, path in top.items() if Path(name).stem == "LICENSE"
                    and stat.S_ISREG(path.lstat().st_mode) and path.lstat().st_size > 0]
        if not licenses:
            raise Refused(f"the package has no published, non-empty license file (LICENSE or LICENSE.<ext>): "
                          f"{self.output}")
        readme = self.output / "README.md"
        if readme.is_symlink():
            raise Refused(f"the package's README.md is a symlink: {readme}")
        if not readme.is_file():
            return "README.md is not in the package"
        if readme.read_bytes() != self.card.read_bytes():
            raise Refused(f"another README.md is in the package: {readme}")
        return None

    def do_card(self):
        post.atomic_bytes(self.output / "README.md", self.card.read_bytes(), fixed=True)

    def check_baseline(self):
        if not self.baseline.is_file():
            return "no baseline"
        names, files = set(publishing.read_baseline(self.baseline)), set(publishing.package_files(self.output))
        if names != files:
            raise Refused(f"the baseline {self.baseline} names other files than the package: "
                          f"{sorted(names ^ files)[:4]}")
        return None

    def do_baseline(self):
        lines = []
        for name in sorted(publishing.package_files(self.output)):
            result = subprocess.run(["nice", "-n", "19", "ionice", "-c3", "sha256sum", "-b", "--", name],
                                    cwd=self.output, capture_output=True, text=True, check=True)
            lines.append(result.stdout.splitlines()[0] + "\n")
        post.atomic_bytes(self.baseline, "".join(lines).encode(), fixed=True)

    def check_verify(self):
        try:
            publishing.require_verified(self.receipts, self.output, self.baseline, repo=self.repo)
        except ValueError as error:
            return str(error)
        return None

    def do_verify(self):
        if self.fitq2:
            raise Refused(f"a FITQ 2.0 package's verification is its run's passed {publishing.FITQ2_RECEIPT}, checked "
                          f"against the package, and it does not hold: {self.check_verify()}; mcq verify does not "
                          f"cover FITQ 2.0 and is not started (rerun verify-fitq2 in the MCQ run)")
        self.run_verify(self)

    def check_publish(self):
        path = self.receipts / "publish-receipt.json"
        if not path.is_file():
            return "no publish receipt"
        receipt = post.load(path)
        if (receipt.get("schema") != publishing.SCHEMA or receipt.get("status") != "passed"
                or receipt.get("repo") != self.repo or receipt.get("private") is not False
                or receipt.get("baseline_sha256") != post.sha256_file(self.baseline)):
            return f"the publish receipt is not a passed public publication of {self.repo} with this baseline"
        return None

    def do_publish(self):
        if os.environ.get("HF_HUB_OFFLINE"):
            raise Refused("publishing needs the network: unset HF_HUB_OFFLINE")
        publishing.publish(self.output, self.repo, self.baseline, self.receipts, options=self.options, api=self.api)

    def check_inputs(self):
        packet_path, audit_path = self.post / "packet.json", self.post / "audit.json"
        if not (packet_path.is_file() and audit_path.is_file() and (self.post / "gitattributes").is_file()):
            return "no packet and audit"
        packet, audit = post.verified_inputs(packet_path, audit_path)
        if (packet.get("repo_id") != self.repo or audit.get("repo_id") != self.repo or audit.get("token") is not False
                or packet.get("copies") or packet.get("copy_files")):
            raise Refused(f"the post-publish packet is not a token-free audit of {self.repo} without copies")
        receipt = self.receipts / "publish-receipt.json"
        if (packet.get("receipt_sha256") != post.sha256_file(receipt)
                or audit["commit"] != post.load(receipt)["revision"]):
            return "the packet is of another publication"
        return None

    def do_inputs(self):
        if os.environ.get("HF_HUB_OFFLINE"):
            raise Refused("the token-free audit reads the Hub: unset HF_HUB_OFFLINE")
        postpublish_inputs.build(self.receipts, api=self.api, fetch=self.fetch)

    @property
    def stage_receipt(self):
        return self.post / "stage-receipt.json"

    def stage_dir(self):
        """The stage of this release: as the record names it once staged, else where its receipt says, else
        ``packages/NAME/stage``."""
        if self.record.get("stage"):
            return Path(self.record["stage"])
        if self.stage_receipt.is_file():
            return Path(post.load(self.stage_receipt)["repo"]).parent
        return self.receipts / "stage"

    def check_stage(self):
        if not self.stage_receipt.is_file():
            return "no stage receipt"
        staged = post.load(self.stage_receipt)
        if (staged.get("status") != "hardlinks-staged" or staged.get("repo_id") != self.repo
                or staged.get("packet_sha256") != post.sha256_file(self.post / "packet.json")
                or staged.get("audit_sha256") != post.sha256_file(self.post / "audit.json")
                or staged.get("package") != str(self.output.resolve())):
            return "the stage receipt is of another publication or package"
        if self.record.get("stage") not in (None, str(Path(staged["repo"]).parent)):
            raise Refused(f"the stage receipt names another stage than the record: {staged['repo']}")
        return None

    def do_stage(self):
        post.stage(self.output, self.stage_dir(), self.post / "packet.json", self.post / "audit.json",
                   self.post / "gitattributes", self.stage_receipt)

    @property
    def import_receipt(self):
        return self.post / "import-receipt.json"

    def check_import(self):
        if not self.import_receipt.is_file():
            return "no import receipt"
        imported = post.load(self.import_receipt)
        if imported.get("stage_sha256") != post.sha256_file(self.stage_receipt):
            return "the import receipt is of another stage"
        if imported.get("status") != "offline-no-copy-imported":
            return f"import {imported.get('status')}"
        return None

    def do_import(self):
        post.import_staged(self.stage_receipt, self.import_receipt, nest=self.nest)

    @property
    def verify_receipt(self):
        return self.post / "verify-receipt.json"

    def snapshot(self):
        staged = post.load(self.stage_receipt)
        return self.hub / ("models--" + staged["repo_id"].replace("/", "--")) / "snapshots" / staged["commit"]

    def check_hub(self):
        if not self.verify_receipt.is_file():
            return "no SparkNest verification"
        verified = post.load(self.verify_receipt)
        if (verified.get("status") not in post.VERIFIED
                or verified.get("stage_sha256") != post.sha256_file(self.stage_receipt)
                or verified.get("import_sha256") != post.sha256_file(self.import_receipt)
                or verified.get("snapshot") != str(self.snapshot())):
            return "the SparkNest verification is of another import"
        post.verified_loader(verified)
        self.check_pinned_and_sealed()
        return None

    def do_hub(self):
        post.verify(self.stage_receipt, self.import_receipt, self.hub, receipt_path=self.verify_receipt)

    def check_pinned_and_sealed(self):
        """The keep ref names the published commit, and every snapshot file's blob is in the hub, sealed on a host
        with its size and written by none."""
        snapshot = self.snapshot()
        commit, repo = snapshot.name, snapshot.parent.parent
        ref = repo / "refs" / post.keep_ref(commit)
        if not ref.is_file() or ref.read_text() != commit:
            raise Refused(f"SparkNest has no {post.keep_ref(commit)} naming {commit} ({ref}): the import did not "
                          f"carry the stage's keep ref, which is a nest fix")
        hub = self.hub.resolve()
        files = post.load(self.stage_receipt)["files"]
        for name, row in sorted(files.items()):
            blob = Path(os.path.realpath(snapshot / name))
            if not post.contained(blob, hub):
                raise Refused(f"the SparkNest snapshot file {name} resolves outside the hub: {blob}")
            listing = json.loads(subprocess.run([self.nest, "--json", "ls", str(blob)], capture_output=True, text=True,
                                                check=True, timeout=120).stdout)
            entries = listing.get("entries") or []
            entry = entries[0] if len(entries) == 1 else {}
            if (entry.get("name") != blob.name or entry.get("kind") != "regular" or entry.get("sealed") is not True
                    or not entry.get("hosts") or entry.get("size") != row["bytes"] or entry.get("writing_on") is not None):
                raise Refused(f"SparkNest blob of {name} is not one sealed file on a host with its size: {entries}")

    # ---- the run.

    def states(self):
        """Each step's state, in order, checked now; a step after a pending one is not checked."""
        rows = {}
        for step in STEPS:
            if any(state != "done" for state in rows.values()):
                rows[step] = "after an earlier step"
                continue
            reason = getattr(self, "check_" + step)()
            rows[step] = "done" if reason is None else f"pending: {reason}"
        return rows

    def stopped(self):
        log("verify is done; this job holds the GPU lock: run the same command again as a job without locks")
        return dict(self.summary(), status="verified",
                    next="run the same command again as a peerswarm job without locks: publish, import and cleanup")

    def run(self):
        if self.record.get("status") == "released" and not self.cleanup_candidates(planned=False):
            return self.summary()
        self.require_owned()
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.save()
        if not self.record["removals"]:
            for step in STEPS:
                if STEPS.index(step) > STEPS.index("verify") and gpu_lock_held():
                    return self.stopped()
                reason = getattr(self, "check_" + step)()
                if reason is not None:
                    log(f"{step}: {reason}; running it")
                    getattr(self, "do_" + step)()
                    reason = getattr(self, "check_" + step)()
                    if reason is not None:
                        raise Refused(f"{step} ran and its check still fails: {reason}")
                if step == "stage" and not self.record.get("stage"):
                    self.record["stage"] = str(self.stage_dir())
                self.record["steps"][step] = dict(status="done", at=time.time())
                self.save()
                log(f"{step}: done")
        elif gpu_lock_held():
            return self.stopped()
        self.cleanup()
        return self.summary()

    def summary(self):
        return dict(status=self.record["status"], package=self.name, repo=self.repo,
                    removed=[row["path"] for row in self.record["removals"] if row["status"] == "removed"],
                    kept=self.record.get("kept", []), record=str(self.record_path))

    def dry_run(self):
        if self.record.get("status") == "released" and not self.cleanup_candidates(planned=False):
            return dict(self.summary(), status="dry-run: released")
        self.require_owned()
        steps = self.states() if not self.record["removals"] else {step: "done" for step in STEPS}
        host = quant_host()
        locks = [] if self.fitq2 else list(GPU_LOCKS.get(host, ()))
        result = dict(status="dry-run", package=self.name, repo=self.repo, output=str(self.output),
                      record=str(self.record_path), steps=steps,
                      verify_locks=dict(host=host, locks=locks, held=sorted(held_locks())))
        if self.fitq2:
            result["verify_locks"]["check"] = publishing.FITQ2_RECEIPT
        if steps["publish"] != "done" and steps["baseline"] == "done":
            plan = publishing.plan(self.output, self.baseline, self.options)[0]
            result["upload"] = dict(files=len(plan["files"]), total_bytes=plan["total_bytes"],
                                    batches=len(plan["batches"]), workers=plan["workers"])
        logged = [dict(row, state="logged") for row in self.record["removals"] if row["status"] != "removed"]
        planned = self.cleanup_candidates(planned=True)
        trees = [row for row in planned if row["kind"] != "empty-dir"]   # an empty directory is removed last, alone
        rows, last = measure([Path(row["path"]) for row in trees])
        sizes = {row["path"]: size for row, size in zip(trees, rows)}
        removals = logged + [dict(kind=row["kind"], path=row["path"], **sizes.get(row["path"], dict(entries=0, bytes=0)))
                             for row in planned]
        result.update(removals=removals, bytes=sum(row.get("bytes", 0) for row in removals),
                      last_link_bytes=last, kept=self.kept(planned))
        return result

    # ---- cleanup.

    def other_released(self, name):
        """Another package of the run is done with: removed by this release as discarded, or released from this
        same run root with its output gone."""
        output = self.record["run_packages"][name]["output"]
        if any(row["kind"] == "discarded" and row["path"] == output and row["status"] == "removed"
               for row in self.record["removals"]):
            return True
        path = records_root() / name / "release.json"
        if not path.is_file():
            return False
        other = post.load(path)
        return (other.get("schema") == SCHEMA and other.get("status") == "released"
                and other.get("root") == str(self.root) and other.get("output") == output
                and not os.path.lexists(output))

    def pending_packages(self):
        return [name for name in self.record["run_packages"]
                if name != self.name and name not in self.discard and not self.other_released(name)]

    def kept(self, planned):
        kinds = {row["kind"] for row in planned} | {row["kind"] for row in self.record["removals"]}
        if "run-root" in kinds or not self.root.exists():
            return []
        if self.keeps_run_root():
            return [dict(path=str(self.root), reason="the run root under work/data stays: its receipts, sha256 lists "
                                                     "and logs")]
        return [dict(path=str(self.root), reason=f"packages of the run not released or discarded: "
                                                 f"{self.pending_packages()}")]

    def cleanup_candidates(self, *, planned):
        """The removals still to plan, in order, as {kind, path}: each one an exact path the run owns that exists
        and is not in the record yet. With ``planned`` the paths a removal before it takes away count as gone."""
        logged = {row["path"] for row in self.record["removals"]}
        rows = []
        stage = self.stage_dir() if (self.record.get("stage") or self.stage_receipt.is_file()) else None

        def add(kind, path):
            if path is not None and str(path) not in logged and os.path.lexists(path):
                rows.append(dict(kind=kind, path=str(path)))

        add("package", self.output)
        add("stage", stage)
        for name in self.discard:
            add("discarded", Path(self.record["run_packages"][name]["output"]))
        if not self.keeps_run_root() and not self.pending_packages():
            add("run-root", self.root)
        if self.output_dir.is_dir() and str(self.output_dir) not in logged:
            entries = set(self.output_dir.iterdir())
            if planned:
                entries -= {Path(row["path"]) for row in rows}
                entries -= {Path(row[key]) for row in self.record["removals"] for key in ("path", "trash") if row[key]}
            if not entries:
                rows.append(dict(kind="empty-dir", path=str(self.output_dir)))
        return rows

    def owned(self, path):
        """A removal path (or its trash name) must be canonical, hold neither the record nor the scratch root, and
        be inside the scratch root and not the scratch root itself; or, for a FITQ 2.0 run under ``work/data``
        (``data_layout``), be its ``out/``, a package directly in it, or this package's stage under the run root,
        or one of their trash names."""
        scratch = scratch_root()
        if not path.is_symlink() and path.resolve() == path and not post.contained(self.record_dir, path):
            if path != scratch and post.contained(path, scratch):
                return
            layout = self.data_layout()
            if layout is not None:
                out, stage = layout
                stages = {stage, trash_of(stage)} if stage is not None else set()
                if path == out or (path.parent == out and path.name not in ("", ".", "..")) or path in stages:
                    return
        raise Refused(f"not a path this run owns inside {scratch} (or, for a FITQ 2.0 run, its out/ or stage under "
                      f"{data_root()}/<YYYY>/<MM>/<DD>/<run>): {path}")

    def require_owned(self):
        """Every removal this release still has to make passes ``owned``, the stage it has yet to make included, so
        a layout it cannot clean up is refused before anything is published."""
        paths = [row["path"] for row in self.record["removals"] if row["status"] != "removed"]
        paths += [row["path"] for row in self.cleanup_candidates(planned=True)]
        for path in (*paths, self.stage_dir()):
            self.owned(Path(path))

    def boundary(self, path):
        """The directory below which every parent of ``path`` counts as the path for the job check: the scratch
        root, or the dated directory of a FITQ 2.0 run under ``work/data`` (so the run directory itself counts)."""
        run = data_run(path)
        return run.parent if run is not None and not post.contained(path, scratch_root()) else scratch_root()

    def prove_published(self):
        """Steps 1-8 hold now (from ``publish`` on once the package is renamed or removed), and the SparkNest
        snapshot hashes again equal the publication, in this run."""
        if self.proved:
            return
        package_gone = any(row["kind"] == "package" and row["status"] in ("renamed", "removed")
                           for row in self.record["removals"])
        for step in STEPS[STEPS.index("publish"):] if package_gone else STEPS:
            reason = getattr(self, "check_" + step)()
            if reason is not None:
                raise Refused(f"cleanup needs every step done: {step}: {reason}")
        fresh = post.verify(self.stage_receipt, self.import_receipt, self.hub,
                            receipt_path=self.post / "release-verify-receipt.json")
        if fresh["verified_files"] != len(post.load(self.stage_receipt)["files"]):
            raise Refused("the SparkNest snapshot differs from the stage")
        self.proved = True

    def check_package(self, path):
        self.prove_published()
        published = {name: row["bytes"] for name, row in post.load(self.post / "audit.json")["files"].items()
                     if name != ".gitattributes"}
        found = {name: md.st_size for name, md in single_tree(path).items()}
        if found != published:
            raise Refused(f"the package holds other files than the publication: "
                          f"{sorted(set(found) ^ set(published))[:4] or 'sizes differ'}")

    def check_stage_dir(self, path):
        self.prove_published()
        staged = post.load(self.stage_receipt)
        repo = Path(staged["repo"])
        snapshot = Path("snapshots") / staged["commit"]
        allowed = ({Path("blobs") / row["oid"] for row in staged["files"].values()}
                   | {snapshot / name for name in staged["files"]}
                   | {Path("refs/main"), Path("refs") / post.keep_ref(staged["commit"])})
        for name, md in single_tree(path, links=True).items():
            entry = path / name
            if (not post.contained(entry, repo) or entry.relative_to(repo) not in allowed
                    or stat.S_ISLNK(md.st_mode) != (entry.relative_to(repo).parts[0] == "snapshots")):
                raise Refused(f"the stage holds something it did not create: {entry}")

    def check_discarded(self, path):
        self.prove_published()
        single_tree(path)

    def run_evidence_names(self):
        """The run root's files the record keeps: ``RUN_EVIDENCE`` and every regular file under ``packages/`` that
        is not in a stage (``packages/*/stage`` or this release's stage)."""
        stage = self.stage_dir()
        receipts = [entry.relative_to(self.root).as_posix() for entry in sorted((self.root / "packages").rglob("*"))
                    if entry.is_file() and not entry.is_symlink() and not post.contained(entry, stage)
                    and entry.relative_to(self.root).parts[2:3] != ("stage",)]
        return (*RUN_EVIDENCE, *receipts)

    def check_run_root(self, path):
        self.prove_published()
        pending = self.pending_packages()
        if pending:
            raise Refused(f"packages of the run are neither released nor discarded: {pending}")
        single_tree(path, links=True, empty_dirs=True)

    def checks(self, kind):
        return dict(package=self.check_package, stage=self.check_stage_dir, discarded=self.check_discarded,
                    **{"run-root": self.check_run_root})[kind]

    def no_users(self, path):
        """No active job and no visible process references the path, and none holds one of its files open."""
        post.check_jobs(path, self.boundary(path))
        inodes = set(tree(path)[0]) if path.is_dir() else set()
        post.check_processes([path], inodes)

    def fence(self, row):
        """The package directory's fence for a package's removal (MCQ run, verify, publish and stage take it)."""
        if row["kind"] in ("package", "discarded"):
            return post.package_fence(Path(row["path"]).parent, cleanup=True)
        return _nothing()

    def remove(self, row):
        self.check_row(row)
        path = Path(row["path"])
        if row["kind"] == "empty-dir":
            if row["status"] == "planned" and os.path.lexists(path):
                self.owned(path)
                try:
                    path.rmdir()
                except OSError as error:
                    raise Refused(f"the output directory is not empty: {path}") from error
                log(f"removed the empty directory {path}")
            row.update(status="removed", at=time.time())
            self.save()
            return
        trash = Path(row["trash"])
        self.owned(path)
        self.owned(trash)
        if row["status"] == "planned":
            if os.path.lexists(path):
                with self.fence(row) as check_fence:
                    if check_fence is not None:
                        check_fence()
                    self.checks(row["kind"])(path)
                    self.no_users(path)
                    if os.path.lexists(trash):
                        raise Refused(f"the removal name is taken: {trash}")
                    if check_fence is not None:
                        check_fence()
                    log(f"removing {row['kind']} {path}: {row['entries']} entries, {row['bytes']} bytes")
                    os.rename(path, trash)
                row["status"] = "renamed"
                self.save()
            elif os.path.lexists(trash):
                row["status"] = "renamed"       # renamed by a run that ended before it saved the record
            else:
                row.update(status="removed", at=time.time())
                self.save()
                return
        if row["status"] == "renamed":
            if os.path.lexists(trash):
                single_tree(trash, links=True, empty_dirs=True)
                self.no_users(trash)
                shutil.rmtree(trash)
            row.update(status="removed", at=time.time())
            self.save()
            log(f"removed {path}")

    def keep_evidence(self, key, root, names, target):
        """Copy evidence into the record once: a record that names it already holds it."""
        if key in self.record and Path(target).is_dir():
            return
        self.record_dir.mkdir(parents=True, exist_ok=True)
        self.record[key] = copy_tree_files(root, names, target)
        self.save()

    def cleanup(self):
        for row in self.record["removals"]:
            if row["status"] != "removed":
                self.remove(row)
        candidates = self.cleanup_candidates(planned=True)
        # Every path's own checks pass before the first one goes (read only); each is checked again, under its
        # fence, right before its removal.
        for candidate in candidates:
            path = Path(candidate["path"])
            self.owned(path)
            if candidate["kind"] != "empty-dir":
                self.checks(candidate["kind"])(path)
                self.no_users(path)
        if any(row["kind"] == "package" for row in candidates):
            evidence = self.record_dir / "evidence"
            self.keep_evidence("evidence_package", self.output, FITQ2_EVIDENCE if self.fitq2 else PACKAGE_EVIDENCE,
                               evidence / "package")
            self.keep_evidence("evidence_baseline", self.baseline.parent, (self.baseline.name,), evidence / "baseline")
            self.keep_evidence("evidence_card", self.card.parent, (self.card.name,), evidence / "card")
        while candidates := self.cleanup_candidates(planned=False):
            candidate = candidates[0]
            path = Path(candidate["path"])
            if candidate["kind"] == "run-root":
                self.check_run_root(path)
                self.keep_evidence("evidence_run", self.root, self.run_evidence_names(), self.record_dir / "evidence/run")
            size = measure([path])[0][0] if candidate["kind"] != "empty-dir" else dict(entries=0, bytes=0)
            trash = None if candidate["kind"] == "empty-dir" else str(trash_of(path))
            row = dict(candidate, trash=trash, status="planned", **size)
            self.record["removals"].append(row)
            self.save()
            self.remove(row)
        done = {row["kind"] for row in self.record["removals"] if row["status"] == "removed"}
        stage = self.stage_dir() if self.record.get("stage") else None
        if "package" in done and not os.path.lexists(self.output) and not (stage and os.path.lexists(stage)):
            self.record["status"] = "released"
        self.record["kept"] = self.kept([])
        self.save()


def trash_of(path):
    return path.with_name(f".{path.name}.release-removing")


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def container_verify(release):
    """``mcq verify --baseline`` in the dev container, under this host's GPU lock that the job holds, with the
    container environment of the operator page: TF32 off, the pinned Transformers, the fork's build directory and
    its loader libraries under ``RUN_ROOT/.release``, and a named container that is stopped when the step ends. The
    container sees the checkout and ``peerswarm.state/work`` at their own paths, so every path the verify reads
    must be inside ``peerswarm.state/work``."""
    require_gpu_lock()
    checkout = Path(__file__).resolve().parents[2]
    work = (state_root() / "work").resolve()
    for label, path in (("recipe", release.recipe), ("run root", release.root), ("baseline", release.baseline),
                        ("package", release.output)):
        if not post.contained(path.resolve(), work):
            raise Refused(f"the container verify sees only {work}: the {label} {path} is outside it")
    host_class = tomllib.loads(release.recipe.read_text())["numerics"]["host_class"]
    role = {"rtx": "dev", "gb10": "expert"}[host_class]
    scratch = release.root / ".release"
    pylib, build, home = scratch / "pylib", scratch / "build", scratch / "home"
    for directory in (pylib, build, home):
        directory.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    exports = dict(NVIDIA_TF32_OVERRIDE="0", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0", TOKENIZERS_PARALLELISM="false",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   MAX_JOBS="8", GPTQMODEL_EXLLAMAV3_BUILD_ROOT=str(build), MCQ_TOOL_COMMIT=commit)
    if host_class == "rtx":
        exports["TORCH_CUDA_ARCH_LIST"] = "12.0"
    verify = ["python3", "-m", "quantization.mcq", "verify", "--recipe", str(release.recipe), "--root",
              str(release.root), "--codebook", release.name, "--baseline", str(release.baseline)]
    installed = " && ".join(f"[ -d {shlex.quote(str(pylib / (spec.replace('==', '-') + '.dist-info')))} ]"
                            for spec in FORK_LOADER_LIBRARIES)
    script = "; ".join((
        "set -euo pipefail", "cd /workspace/cuteafd",
        "unset NVCC_APPEND_FLAGS RUSTC_WRAPPER CMAKE_C_COMPILER_LAUNCHER CMAKE_CXX_COMPILER_LAUNCHER "
        "CMAKE_CUDA_COMPILER_LAUNCHER",
        "export " + " ".join(f"{key}={shlex.quote(value)}" for key, value in exports.items()),
        f"export PYTHONPATH=$PWD/third_party/transformers/src:{shlex.quote(str(pylib))}",
        f"{{ {installed}; }} || python3 -m pip install --no-deps --target {shlex.quote(str(pylib))} "
        f"{' '.join(FORK_LOADER_LIBRARIES)}",
        shlex.join(verify)))
    name = f"mcq-release-{os.environ.get('PEERSWARM_JOB_ID', os.getpid())}-verify"
    command = [str(checkout / "scripts/build/cuteafd-dev.sh"), role, "--", "bash", "-c", script]
    env = dict(os.environ, CUTEAFD_DEV_CONTAINER_HOME=str(home), CUTEAFD_DEV_CONTAINER_NAME=name,
               HF_HOME="/mnt/sparknest/hf-home", CUTEAFD_DEV_MEMORY="60g", PEERSWARM_ROOT=str(state_root().parent))
    log(f"verify in the dev container {name} under the held {','.join(GPU_LOCKS[quant_host()])} lock")
    try:
        subprocess.run(command, cwd=checkout, env=env, check=True, timeout=VERIFY_MAX_RUN)
    finally:
        subprocess.run(["docker", "stop", "-t", "30", name], capture_output=True)


def main(args):
    options = hub_lfs.UploadOptions(args.upload_workers, args.upload_batch_files)
    if not publishing.MIN_BATCH_FILES <= options.batch_files <= publishing.MAX_BATCH_FILES:
        raise ValueError(f"publish batches hold {publishing.MIN_BATCH_FILES} to {publishing.MAX_BATCH_FILES} files")
    release = Release(args.recipe, args.root, args.package, args.repo, args.card, baseline=args.baseline,
                      discard=args.discard, options=options)
    return release.dry_run() if args.dry_run else release.run()
