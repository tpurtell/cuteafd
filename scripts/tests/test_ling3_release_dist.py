"""Exercise both sides of build.sh's release extraction without starting containers."""
from pathlib import Path
import subprocess

import pytest

BUILD = (Path(__file__).resolve().parents[2] / "build.sh").read_text()


@pytest.mark.parametrize("ling", ["ON", "OFF"])
def test_dist_role_unions_and_bank_checksums(tmp_path, ling):
    dist = tmp_path / "dist"
    (dist / "coordinator").mkdir(parents=True)
    # Run the actual SSH heredoc locally. Stand in only for container access,
    # with one nested file per bank directory to exercise recursive hashing.
    start = BUILD.index("dist_share=()")
    extraction = BUILD[start:BUILD.index("release_sync --delete -H", start)]
    start = BUILD.index(">SHA256SUMS\n", start) + len(">SHA256SUMS\n")
    checksums = BUILD[start:BUILD.index("  sha256sum -c SHA256SUMS\n)", start)]
    script = r"""
set -euo pipefail
repo_root=$PWD artifact_dir=$PWD remote_dir=$PWD seed_host=seed
coordinator_container=coordinator SPARK_EXPERT_DOCKER_INFERENCE=spark
CUTEAFD_RELEASE_LING3_AOT=$1
release_ssh() { shift; "$@"; }
docker() {
  case "$1" in
    create) echo spark-expert ;;
    cp)
      case "$2" in
        */share/PROGRAMS*.json) echo "$2" >"$3" ;;
        */share/ling3) mkdir -p "$3/nested"; echo "$2" >"$3/nested/bank.so" ;;
      esac ;;
  esac
}
export -f docker
""" + extraction + r"""
cd dist
: > SHA256SUMS
""" + checksums
    subprocess.run(["bash", "-c", script, "extract", ling], cwd=tmp_path, check=True)
    expected = set()
    for role in ("coordinator", "spark-expert"):
        if ling == "ON":
            expected.add(f"{role}/share/PROGRAMS.json")
            expected.add(f"{role}/share/ling3/nested/bank.so")
    paths = [line.split("  ")[1] for line in (dist / "SHA256SUMS").read_text().splitlines()]
    assert sorted(paths) == sorted(expected)
    assert {str(p.relative_to(dist)) for p in dist.rglob("*") if p.is_file()} == expected | {"SHA256SUMS"}
    if expected:
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=dist, check=True)
        # Losing either the Spark bank tree or a required union must stop packaging,
        # including when the other role still produces a partial checksum list.
        (dist / "spark-expert/share/ling3").rename(tmp_path / "missing")
        repeat = "set -euo pipefail\nCUTEAFD_RELEASE_LING3_AOT=$1\n"
        repeat += 'dist_unions=(coordinator/share/PROGRAMS.json spark-expert/share/PROGRAMS.json)\n'
        done = subprocess.run(["bash", "-c", repeat + checksums, "check", ling], cwd=dist)
        assert done.returncode != 0
