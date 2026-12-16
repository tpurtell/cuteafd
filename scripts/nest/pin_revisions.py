#!/usr/bin/env python3
"""Keep every Hugging Face revision this tree pins named in the SparkNest HF cache.

SparkNest's Tidy hub (hf cache prune) deletes every cached revision that no ref
names. A download by commit writes no ref, so pinning those revisions is our job.

The script collects every (repo, kind, revision) the tree pins, from:

- examples/configs/*.config: <X>_REVISION with its <X>_ID (MODEL_*, SPECULATOR_MODEL_*,
  DRAFT_MODEL_*);
- JSON pins: python/reference/families/*/reference-lock.json and the bench kits
  (scripts/bench/kits/**/*.json): objects that pair a repo key with a revision key;
- code (rust/crates/*/src, python/, quantization/, scripts/; tests and fixtures excluded):
  string constants <P>_REVISION / <P>_SNAPSHOT paired with a sibling repo constant
  (<P>_MODEL_ID, <P>_REPO, <P>, ...), the repo named in the comment just above, or the
  file's REPOSITORY constant; ORG/NAME@SHA and models--ORG--NAME/snapshots/SHA text;
  "ORG/NAME", "SHA" pairs; and a SHA literal whose nearest repo literal sits at most
  three lines above it;
- quantization/README.md (the MCQ recipe pins);
- docs/quant-reproduction-pins.md: the live table rows (rows not marked "not in cache")
  and the panel line.

A SHA with no repo in its source is kept only when exactly one cache repo holds a
snapshot of that name. Short revisions (docs) are resolved against snapshot names.

A revision named only by refs/main is unpinned: the next download of the repo's main
moves refs/main and leaves it for the next prune.

--check reports pinned+named, pinned+named-by-main-only, pinned+unnamed and
pinned+missing-from-nest and exits 1 when any pinned snapshot is unnamed or named by main
only. --apply writes refs/keep/cuteafd-<sha[:8]> (the full 40-char sha, no trailing
newline) for each such pinned snapshot that is
complete. An incomplete snapshot (empty, or any broken symlink) is never pinned: a ref
to a snapshot the cache cannot serve makes hf ignore the whole repo. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HUB = Path(os.environ.get("HF_HOME", "/mnt/sparknest/hf-home")) / "hub"
PIN_PREFIX = "cuteafd-"

HEX40 = r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])"
# HF owners are letters, digits, - and _ (no dots); names may also hold dots.
REPO = r"[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9._-]*"
SHA_RE = re.compile(HEX40)
FULL_SHA_RE = re.compile(r"[0-9a-f]{40}")
REPO_AT_RE = re.compile(rf"(?<![\w./-])({REPO})@([0-9a-f]{{7,40}})(?![0-9a-f])")
HUB_PATH_RE = re.compile(rf"(models|datasets)--([A-Za-z0-9][A-Za-z0-9._-]*?)--([A-Za-z0-9][A-Za-z0-9._-]*)/snapshots/({HEX40})")
PAIR_RE = re.compile(rf"[\"']({REPO})[\"']\s*,\s*[\"']({HEX40})[\"']")
REPO_LITERAL_RE = re.compile(rf"[\"']({REPO})[\"']")
SHA_LITERAL_RE = re.compile(rf"[\"']({HEX40})[\"']")
IDENT_RE = re.compile(r"\b([A-Z][A-Z0-9_]*)\b")
RUST_CONST_RE = re.compile(r"\bconst\s+([A-Z][A-Z0-9_]*)\s*:\s*&(?:'static\s+)?str\s*=\s*\"([^\"\n]*)\"")
PY_CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]*)\s*(?::\s*[\w\[\], .]+)?=\s*\(?\s*[\"']([^\"'\n]*)[\"']", re.M)
REPO_ONLY_RE = re.compile(rf"{REPO}")
# Names whose SHAs are git commits of source trees, never HF revisions.
NOT_HF = re.compile(r"vllm|sglang|transformers|exllama|github|gptqmodel|sparkinfer|angelslim|commit", re.I)

JSON_REPO_KEYS = ("MODEL_ID", "SPECULATOR_MODEL_ID", "DRAFT_MODEL_ID", "ENGRAM_MODEL_ID", "checkpoint", "model_id", "repo_id", "repo", "id")
JSON_REV_KEYS = ("MODEL_REVISION", "SPECULATOR_MODEL_REVISION", "DRAFT_MODEL_REVISION", "ENGRAM_MODEL_REVISION", "snapshot_revision", "revision")


@dataclass
class Ref:
    """A (repo, revision) the tree names; repo is None when only the cache can attribute it."""
    repo: str | None
    revision: str
    source: str
    kind: str | None = None
    weak: bool = False         # repo inferred from a nearby line; the cache's attribution wins
    comment: bool = False      # preserve the guess if no cached revision can disambiguate it


@dataclass
class Pin:
    repo: str
    kind: str
    revision: str
    sources: list[str] = field(default_factory=list)
    state: str = ""            # named | main-only | unnamed | incomplete | missing
    refs: list[str] = field(default_factory=list)
    written: str = ""


def is_repo(value: str) -> bool:
    return bool(re.fullmatch(REPO, value)) and not value.startswith(("/", ".")) and "//" not in value


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- extraction

def from_config(path: Path, root: Path) -> list[Ref]:
    values: dict[str, tuple[str, int]] = {}
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            values[key] = (value.strip("\"'"), number)
    refs = []
    for key, (value, number) in values.items():
        if key.endswith("_REVISION") and FULL_SHA_RE.fullmatch(value):
            repo = values.get(key[: -len("REVISION")] + "ID", ("", 0))[0]
            refs.append(Ref(repo if is_repo(repo) else None, value, f"{rel(path, root)}:{number}"))
    return refs


def from_json(path: Path, root: Path) -> list[Ref]:
    text = path.read_text(errors="replace")
    try:
        document = json.loads(text)
    except ValueError:
        return []
    lines = text.splitlines()

    def line_of(sha: str) -> int:
        return next((n for n, line in enumerate(lines, 1) if sha in line), 0)

    refs: list[Ref] = []

    def walk(node):
        if isinstance(node, dict):
            repo = next((node[k] for k in JSON_REPO_KEYS if isinstance(node.get(k), str) and is_repo(node[k])), None)
            for key in JSON_REV_KEYS:
                value = node.get(key)
                if isinstance(value, str) and FULL_SHA_RE.fullmatch(value) and repo:
                    refs.append(Ref(repo, value, f"{rel(path, root)}:{line_of(value)}"))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, str):
            for match in REPO_AT_RE.finditer(node):
                if len(match.group(2)) == 40:
                    refs.append(Ref(match.group(1), match.group(2), f"{rel(path, root)}:{line_of(match.group(2))}"))

    walk(document)
    return refs


def strip_rust_tests(text: str) -> str:
    """Drop a trailing #[cfg(test)] module (Rust test modules sit at the end of a file)."""
    match = re.search(r"^\s*#\[cfg\(test\)\]\s*\n?\s*(?:pub(?:\([a-z]+\))?\s+)?mod\s+\w+\s*\{", text, re.M)
    return text[: match.start()] if match else text


def line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def const_repo(name: str, consts: dict[str, str], lines: list[str], line: int) -> tuple[str | None, bool]:
    """The repo a <P>_REVISION / <P>_SNAPSHOT constant belongs to, from its own file."""
    stem = re.sub(r"(REVISION|SNAPSHOT|REV)$", "", name)
    bases = [stem]
    # Both physical scoring provenance and equivalent target name the model
    # root, even in a file whose REPOSITORY names a reference dataset.
    for suffix in ("SCORING_SOURCE_", "TARGET_ROOT_"):
        if stem.endswith(suffix):
            bases.append(stem.removesuffix(suffix) + "ROOT_")
    for base in bases:
        for suffix in ("MODEL_ID", "MODEL", "REPO_ID", "REPO", "REPOSITORY", "ID"):
            value = consts.get(base + suffix)
            if value and is_repo(value):
                return value, False
        value = consts.get(base.rstrip("_")) if base else None
        if value and is_repo(value):
            return value, False
    for previous in reversed(lines[max(0, line - 3): line - 1]):
        stripped = previous.strip()
        if not stripped.startswith(("//", "#")):
            break
        # A slash in prose ("strict graph/eager parity") may be incidental.
        # Prefer a unique cache match, but still report missing commented pins.
        found = REPO_ONLY_RE.findall(stripped)
        if len(found) == 1 and is_repo(found[0]):
            return found[0], True
    for fallback in ("REPOSITORY", "REPO", "REPO_ID"):
        value = consts.get(fallback)
        if value and is_repo(value):
            return value, False
    return None, False


def from_code(path: Path, root: Path) -> list[Ref]:
    text = path.read_text(errors="replace")
    if path.suffix == ".rs":
        text = strip_rust_tests(text)
        found = [(m.group(1), m.group(2), m.start(2)) for m in RUST_CONST_RE.finditer(text)]
    elif path.suffix == ".py":
        found = [(m.group(1), m.group(2), m.start(2)) for m in PY_CONST_RE.finditer(text)]
    else:
        found = []
    consts = {name: value for name, value, _ in found}
    lines = text.splitlines()
    where = rel(path, root)
    refs: list[Ref] = []
    claimed: set[tuple[int, str]] = set()

    def add(repo: str | None, sha: str, line: int, weak: bool = False, comment: bool = False):
        refs.append(Ref(repo, sha, f"{where}:{line}", weak=weak, comment=comment))
        claimed.add((line, sha))

    for name, value, offset in found:
        if not FULL_SHA_RE.fullmatch(value):
            continue
        line = line_number(text, offset)
        if re.search(r"(REVISION|SNAPSHOT|REV)$", name) and not NOT_HF.search(name):
            repo, comment = const_repo(name, consts, lines, line)
            add(repo, value, line, comment=comment)
        else:
            claimed.add((line, value))  # a git commit or a blob id (FOO_UPSTREAM, ORACLE_BLOB)

    for number, line in enumerate(lines, 1):
        for match in HUB_PATH_RE.finditer(line):
            kind = "dataset" if match.group(1) == "datasets" else "model"
            refs.append(Ref(f"{match.group(2)}/{match.group(3)}", match.group(4), f"{where}:{number}", kind))
            claimed.add((number, match.group(4)))
        for match in REPO_AT_RE.finditer(line):
            if len(match.group(2)) == 40 and not NOT_HF.search(match.group(1)):
                add(match.group(1), match.group(2), number)
        for match in PAIR_RE.finditer(line):
            if not NOT_HF.search(match.group(1)):
                add(match.group(1), match.group(2), number)

    def repo_on(line: str) -> str | None:
        """The last repo named on a line, as a literal or a repo-valued constant."""
        hits = [(m.start(), m.group(1)) for m in REPO_LITERAL_RE.finditer(line) if is_repo(m.group(1))]
        hits += [(m.start(), consts[m.group(1)]) for m in IDENT_RE.finditer(line)
                 if is_repo(consts.get(m.group(1), ""))]
        return max(hits)[1] if hits else None

    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith(("//", "#")):
            continue
        for match in SHA_LITERAL_RE.finditer(line):
            sha = match.group(1)
            if (number, sha) in claimed or NOT_HF.search(line):
                continue
            repo = repo_on(line[: match.start()])
            for previous in range(number - 1, max(0, number - 4), -1):
                if repo:
                    break
                if NOT_HF.search(lines[previous - 1]):
                    break
                repo = repo_on(lines[previous - 1])
            add(repo, sha, number, weak=True)
    return refs


def from_reproduction_pins(path: Path, root: Path) -> list[Ref]:
    refs: list[Ref] = []
    where = rel(path, root)
    in_table = in_panels = False
    panel_base = None
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        if line.startswith("## "):
            in_table = line.strip() == "## Table"
            continue
        in_panels = line.startswith("Panels:") or (in_panels and bool(line.strip()))
        live = in_table and re.match(r"\|\s*\d+\s*\|", line) and "not in cache" not in line.split("|")[2]
        if not (live or in_panels):
            continue
        for match in REPO_AT_RE.finditer(line):
            refs.append(Ref(match.group(1), match.group(2), f"{where}:{number}"))
            panel_base = match.group(1).rsplit("-", 1)[0] if in_panels else panel_base
        # The panel paragraph abbreviates later panels: v2 = `...-v2@<sha>`.
        for match in re.finditer(r"`\.\.\.(-[A-Za-z0-9._-]+)@([0-9a-f]{40})`", line):
            if in_panels and panel_base:
                refs.append(Ref(panel_base + match.group(1), match.group(2), f"{where}:{number}"))
    return refs


def code_files(root: Path) -> list[Path]:
    globs = ["rust/crates/*/src/**/*.rs", "python/**/*.py", "quantization/**/*.py", "scripts/**/*.py",
             "scripts/**/*.sh"]
    files: set[Path] = set()
    for pattern in globs:
        files.update(root.glob(pattern))
    skipped = []
    for path in files:
        parts = set(path.relative_to(root).parts)
        name = path.name
        if (parts & {"tests", "testing", "fixtures", "__pycache__", "target", "third_party"}
                or name.startswith("test_") or name.endswith(("_tests.rs", "_test.rs"))
                or name in {"tests.rs", "testing.rs", "conftest.py"}):
            skipped.append(path)
    files.difference_update(skipped)
    files.discard(Path(__file__).resolve())
    return sorted(files)


def collect(root: Path) -> list[Ref]:
    refs: list[Ref] = []
    for path in sorted(root.glob("examples/configs/*.config")):
        refs += from_config(path, root)
    for path in sorted(root.glob("python/reference/families/*/reference-lock.json")) + \
            sorted(root.glob("scripts/bench/kits/**/*.json")):
        refs += from_json(path, root)
    for path in code_files(root):
        refs += from_code(path, root)
    readme = root / "quantization/README.md"
    if readme.exists():
        refs += from_code(readme, root)
    pins_doc = root / "docs/quant-reproduction-pins.md"
    if pins_doc.exists():
        refs += from_reproduction_pins(pins_doc, root)
    return refs


# ---------------------------------------------------------------- the cache

def repo_dir(hub: Path, kind: str, repo: str) -> Path:
    return hub / f"{kind}s--{repo.replace('/', '--')}"


def snapshot_names(directory: Path) -> list[str]:
    try:
        return sorted(entry.name for entry in (directory / "snapshots").iterdir() if entry.is_dir())
    except OSError:
        return []


def complete(snapshot: Path) -> bool:
    """A snapshot hf can serve: at least one file and no broken symlink."""
    files = 0
    for current, dirs, names in os.walk(snapshot):
        for name in dirs + names:
            entry = Path(current, name)
            if entry.is_symlink() and not entry.exists():
                return False
        files += len(names)
    return files > 0


def ref_names(directory: Path) -> dict[str, list[str]]:
    """revision -> the refs (relative to refs/) that name it."""
    names: dict[str, list[str]] = {}
    refs = directory / "refs"
    for current, _, files in os.walk(refs):
        for name in files:
            path = Path(current, name)
            try:
                revision = path.read_text().strip()
            except OSError:
                continue
            names.setdefault(revision, []).append(str(path.relative_to(refs)))
    return names


def identify(refs: list[Ref], hub: Path) -> list[Pin]:
    """Attribute kind and full revision without opening refs or snapshot files."""
    by_sha: dict[str, list[tuple[str, str]]] = {}
    for directory in sorted(hub.glob("*--*")):
        kind = "dataset" if directory.name.startswith("datasets--") else "model"
        repo = directory.name.split("--", 1)[1].replace("--", "/", 1)
        for name in snapshot_names(directory):
            by_sha.setdefault(name, []).append((kind, repo))

    pins: dict[tuple[str, str, str], Pin] = {}
    for ref in refs:
        candidates = by_sha.get(ref.revision, [])
        if ref.weak and ref.repo and len(candidates) != 1 and not any(
                repo_dir(hub, kind, ref.repo).is_dir() for kind in ("model", "dataset")):
            continue  # a nearby-line guess for a repo the cache has never held: too weak to report
        if ref.repo is None or ((ref.weak or ref.comment) and len(candidates) == 1):
            if len(candidates) != 1:
                continue  # not an HF revision the cache can attribute
            kind, repo = candidates[0]
        else:
            repo = ref.repo
            kind = ref.kind or ("dataset" if repo_dir(hub, "dataset", repo).exists()
                                and not repo_dir(hub, "model", repo).exists() else "model")
        revision = ref.revision
        if len(revision) < 40:
            matches = [name for name in snapshot_names(repo_dir(hub, kind, repo)) if name.startswith(revision)]
            if len(matches) == 1:
                revision = matches[0]
        pin = pins.setdefault((kind, repo, revision), Pin(repo, kind, revision))
        if ref.source not in pin.sources:
            pin.sources.append(ref.source)

    # A short revision that never resolved is the same pin as a full one with that prefix.
    for key, pin in list(pins.items()):
        if len(pin.revision) < 40:
            full = [p for p in pins.values() if p.repo == pin.repo and p.kind == pin.kind
                    and len(p.revision) == 40 and p.revision.startswith(pin.revision)]
            if len(full) == 1:
                full[0].sources += [s for s in pin.sources if s not in full[0].sources]
                del pins[key]

    return list(pins.values())


def resolve(refs: list[Ref], hub: Path) -> list[Pin]:
    """Group the tree's refs into pins, attributing kind, full revision and cache state."""
    pins = identify(refs, hub)
    for pin in pins:
        directory = repo_dir(hub, pin.kind, pin.repo)
        snapshot = directory / "snapshots" / pin.revision
        pin.refs = sorted(ref_names(directory).get(pin.revision, []))
        if len(pin.revision) < 40 or not snapshot.is_dir():
            pin.state = "missing"
        elif set(pin.refs) - {"main"}:
            pin.state = "named"
        elif not complete(snapshot):
            pin.state = "incomplete"
        else:
            pin.state = "main-only" if pin.refs else "unnamed"
    return sorted(pins, key=lambda p: (p.state, p.kind, p.repo.lower(), p.revision))


def write_pin(hub: Path, pin: Pin) -> str:
    """Write refs/keep/cuteafd-<sha[:8]> naming the pin; returns the ref written."""
    if len(pin.revision) != 40 or not FULL_SHA_RE.fullmatch(pin.revision):
        raise ValueError(f"not a full revision: {pin.revision}")
    directory = repo_dir(hub, pin.kind, pin.repo)
    snapshot = directory / "snapshots" / pin.revision
    if not snapshot.is_dir() or not complete(snapshot):
        raise ValueError(f"snapshot {pin.repo}@{pin.revision} is missing or incomplete")
    keep = directory / "refs" / "keep"
    keep.mkdir(parents=True, exist_ok=True)
    path = keep / f"{PIN_PREFIX}{pin.revision[:8]}"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        if path.read_text().strip() == pin.revision:
            return str(path.relative_to(directory / "refs"))
        raise ValueError(f"{path} already names another revision") from None
    with os.fdopen(fd, "w") as handle:
        handle.write(pin.revision)
    return str(path.relative_to(directory / "refs"))


# ---------------------------------------------------------------- report

LABELS = {
    "named": "pinned + named",
    "main-only": "pinned + named by refs/main only (unpinned)",
    "unnamed": "pinned + unnamed (complete snapshot, no ref)",
    "incomplete": "pinned + unpinned, snapshot incomplete (skipped)",
    "missing": "pinned + missing from nest",
}


def report(pins: list[Pin], verbose: bool, out=None) -> None:
    out = out or sys.stdout
    for state in ("named", "main-only", "unnamed", "incomplete", "missing"):
        group = [pin for pin in pins if pin.state == state]
        print(f"== {LABELS[state]}: {len(group)}", file=out)
        if state == "named" and not verbose:
            continue
        for pin in group:
            extra = f"  [{', '.join(pin.refs)}]" if pin.refs else ""
            extra += f"  wrote {pin.written}" if pin.written else ""
            more = f" (+{len(pin.sources) - 2})" if len(pin.sources) > 2 else ""
            print(f"  {pin.kind:7} {pin.repo}@{pin.revision}{extra}  <- {', '.join(pin.sources[:2])}{more}",
                  file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="report; exit 1 if any pinned snapshot is unnamed or named by main only")
    mode.add_argument("--apply", action="store_true", help="write refs/keep/cuteafd-<short> for complete pins that are unnamed or named by main only")
    parser.add_argument("--hub", type=Path, default=DEFAULT_HUB, help=f"HF hub cache (default {DEFAULT_HUB})")
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout to read pins from")
    parser.add_argument("--verbose", "-v", action="store_true", help="also list the named pins")
    args = parser.parse_args(argv)
    if not args.hub.is_dir():
        print(f"pin_revisions: no HF hub at {args.hub}", file=sys.stderr)
        return 2
    pins = resolve(collect(args.root), args.hub)
    failed = False
    if args.apply:
        for pin in pins:
            if pin.state not in ("unnamed", "main-only"):
                continue
            try:
                pin.written = write_pin(args.hub, pin)
            except (OSError, ValueError) as error:
                print(f"pin_revisions: {pin.repo}@{pin.revision}: {error}", file=sys.stderr)
                failed = True
                continue
            pin.refs, pin.state = sorted(pin.refs + [pin.written]), "named"
    report(pins, args.verbose or args.apply)
    if args.apply:
        return 1 if failed else 0
    return 1 if any(pin.state in ("main-only", "unnamed", "incomplete") for pin in pins) else 0


if __name__ == "__main__":
    sys.exit(main())
