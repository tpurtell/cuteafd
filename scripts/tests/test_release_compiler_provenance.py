"""Contract checks for release COMPILER_PROVENANCE.json generation and packaging."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
WRITER = ROOT / "scripts/build/write-compiler-provenance.py"
BUILD_SH = ROOT / "build.sh"
BUILD_RELEASE_ARTIFACTS = ROOT / "scripts/build/build-release-artifacts.sh"
DOCKERFILE_RELEASE = ROOT / "docker/Dockerfile.release"


def test_writer_reads_release_build_identity_without_git(tmp_path):
    source = tmp_path / "staged"
    identity = source / ".cuteafd-release" / "BUILD_IDENTITY.json"
    identity.parent.mkdir(parents=True)
    commit = "0ed03836808c660bef30dc8078928d065b66c913"
    identity.write_text(json.dumps({"commit": commit, "dirty": True}) + "\n", encoding="utf-8")
    binary = tmp_path / "cuteafd"
    binary.write_bytes(b"fake-release-daemon")
    out = tmp_path / "COMPILER_PROVENANCE.json"

    subprocess.run([sys.executable, str(WRITER), str(source), str(binary), str(out)], check=True)
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["source"] == {"commit": commit, "dirty": True}
    assert "remote" not in doc["source"]


def test_release_build_writes_and_packages_compiler_provenance():
    artifacts_sh = BUILD_RELEASE_ARTIFACTS.read_text(encoding="utf-8")
    before_writer = "\n".join(artifacts_sh.split("write-compiler-provenance.py", 1)[0].splitlines()[-5:])
    assert "CUTEAFD_KACHE" not in before_writer
    assert 'mktemp "$output_dir/.COMPILER_PROVENANCE.json.XXXXXX"' in artifacts_sh
    assert 'mv -f "$prov_tmp" "$output_dir/COMPILER_PROVENANCE.json"' in artifacts_sh

    dockerfile = DOCKERFILE_RELEASE.read_text(encoding="utf-8")
    assert "COPY .cuteafd-release-image/COMPILER_PROVENANCE.json /opt/cuteafd/share/COMPILER_PROVENANCE.json" in dockerfile
    assert "jq -e" not in "\n".join(line for line in dockerfile.splitlines() if "COMPILER_PROVENANCE.json" in line)

    build_sh = BUILD_SH.read_text(encoding="utf-8")
    assert "$release_source_dir/.cuteafd-release/BUILD_IDENTITY.json" in build_sh
    assert "$remote_dir/.cuteafd-release/BUILD_IDENTITY.json" in build_sh
