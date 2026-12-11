"""Prepare/verify immutable CPU-only inputs for Qwen4 native qualification."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from fidelity_windows import canonical

from fidelity_windows import load_set
from . import native_contract as contract, native_metrics as nm, sources


def stage_archive(original, destination):
    manifest=nm.checked_file(original,"SHA256SUMS")
    if sources.sha256(manifest)!=nm.ARCHIVE_SEAL:
        raise ValueError("incorrect #10616 terminal inventory")
    folder=original/"terminal/native"
    nm.archived_arrays(folder)
    if destination.exists():
        raise ValueError("native archive destination exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"native-archive"
        stage.mkdir()
        shutil.copyfile(manifest, stage/"archive-SHA256SUMS")
        for name in ("raw-windows.json", "native-short.json", "original-hidden.json", "native-cross-length.json", "natural-routes-l22.json",
                     *(arm + ".f32" for arm in nm.ARCHIVE)):
            shutil.copyfile(nm.checked_file(folder, name), stage/name)
        proof = nm.archived_agreement(stage)
        (stage/"agreement.json").write_bytes(canonical(proof) + b"\n")
        stage.rename(destination)
    return proof


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    archive=sub.add_parser("stage-archive")
    archive.add_argument("original",type=Path)
    archive.add_argument("destination",type=Path)
    seal=sub.add_parser("seal-inputs")
    seal.add_argument("root",type=Path)
    seal.add_argument("windows",type=Path)
    args=parser.parse_args()
    if args.action=="stage-archive":
        print(json.dumps(stage_archive(args.original,args.destination),sort_keys=True))
    else:
        from .native_runner import stage_seal
        print(stage_seal(args.root,load_set(args.windows,"qwen4_moe")))


if __name__=="__main__":
    main()
