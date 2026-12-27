"""Lean mocked stop.sh contract tests: exact host/process scope and fail-closed validation."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when run without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
STOP = ROOT / "stop.sh"
SIX_HOSTS = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"]
FOUR_HOSTS = SIX_HOSTS[:4]

SSH_STUB = """#!/usr/bin/env bash
args=("$@"); host=""; i=0
while (( i < ${#args[@]} )); do
  a="${args[$i]}"
  case "$a" in
    -o|-i|-p|-l|-F|-E|-c|-m|-Q|-S|-b|-w) i=$((i+2)); continue ;;
    -*) i=$((i+1)); continue ;;
    *) host="$a"; break ;;
  esac
done
printf 'ssh host=%s args=%s\\n' "$host" "$*" >> "${MOCK_LOG:?}"
if [[ -n "${MOCK_FAIL_HOST:-}" && "$host" == "$MOCK_FAIL_HOST" ]]; then
  exit 255
fi
exit 0
"""

STATEFUL_DOCKER_STUB = """#!/usr/bin/env bash
set -euo pipefail
[[ -n "${MOCK_DOCKER_LOG:-}" ]] && printf '%s\\n' "$*" >> "$MOCK_DOCKER_LOG"
state_dir="${MOCK_DOCKER_STATE:?}"
case "${1:-}" in
  info) exit 0 ;;
  container)
    [[ "${2:-}" == inspect && -n "${3:-}" && -f "$state_dir/$3" ]]
    ;;
  inspect)
    fmt=""
    name=""
    shift
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -f|--format) fmt="${2:-}"; shift 2 ;;
        *) name="$1"; shift ;;
      esac
    done
    [[ -n "$name" && -f "$state_dir/$name" ]] || exit 1
    case "$fmt" in
      *State.Running*)
        [[ "$(cat "$state_dir/$name")" == running ]] && printf 'true\\n' || printf 'false\\n'
        ;;
      *cuteafd.graceful-stop*)
        printf '0\\n'
        ;;
      *)
        printf '\\n'
        ;;
    esac
    ;;
  stop)
    name="${@: -1}"
    [[ -f "$state_dir/$name" ]] && printf 'stopped\\n' > "$state_dir/$name"
    exit 0
    ;;
  rm)
    name="${@: -1}"
    rm -f "$state_dir/$name"
    exit 0
    ;;
  *)
    exit 0
    ;;
esac
"""

NOOP_STUB = "#!/usr/bin/env bash\nexit 0\n"


def write_config(path, hosts, *, spark_count=None, extra=""):
    lines = ["MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash"]
    if spark_count is not None:
        lines.append(f"SPARK_COUNT={spark_count}")
    for index, host in enumerate(hosts):
        lines.append(f"SPARK_{index}_HOST={host}")
        lines.append(f"SPARK_{index}_LANE_A=10.55.0.{index + 1}")
    if extra:
        lines.append(extra)
    path.write_text("\n".join(lines) + "\n")
    return path


class StopSafetyContractTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.docker_state = self.root / "fake-docker"
        self.docker_state.mkdir()
        for name, body in (
            ("ssh", SSH_STUB),
            ("docker", STATEFUL_DOCKER_STUB),
            ("ss", NOOP_STUB),
            ("ps", NOOP_STUB),
        ):
            stub = self.bin / name
            stub.write_text(body)
            stub.chmod(0o755)
        self.ssh_log = self.root / "ssh.log"
        self.docker_log = self.root / "docker.log"

    def seed_containers(self, *names):
        for path in self.docker_state.iterdir():
            path.unlink()
        for name in names:
            (self.docker_state / name).write_text("running\n")

    def live_containers(self):
        return {p.name: p.read_text().strip() for p in self.docker_state.iterdir()}

    def run_stop(self, *args, fail_host=None):
        self.ssh_log.write_text("")
        self.docker_log.write_text("")
        env = minimal_env()
        env["PATH"] = str(self.bin) + os.pathsep + env["PATH"]
        env["MOCK_LOG"] = str(self.ssh_log)
        env["MOCK_DOCKER_LOG"] = str(self.docker_log)
        env["MOCK_DOCKER_STATE"] = str(self.docker_state)
        if fail_host:
            env["MOCK_FAIL_HOST"] = fail_host
        result = subprocess.run(
            ["bash", str(STOP), *args],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
        )
        lines = [line for line in self.ssh_log.read_text().splitlines() if line]
        return result, lines, self.docker_log.read_text()

    @staticmethod
    def hosts(lines):
        return [line.split("host=", 1)[1].split(" ", 1)[0] for line in lines]

    def assert_no_side_effects(self, docker_log):
        self.assertFalse(
            [line for line in docker_log.splitlines() if line.startswith(("stop ", "rm ", "rm -f"))],
            docker_log,
        )

    def test_host_scope_covers_all_named_and_pool_hosts_and_skips_blanks_or_zero_sparks(self):
        six_cfg = write_config(self.root / "six.config", SIX_HOSTS, spark_count=4)
        res, lines, _ = self.run_stop("--config", str(six_cfg))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

        pool_cfg = write_config(self.root / "pool.config", FOUR_HOSTS, spark_count=4, extra="SPARK_HOSTS=moa")
        res, lines, _ = self.run_stop("--config", str(pool_cfg))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(set(self.hosts(lines)), set(FOUR_HOSTS + ["moa"]))

        dup_cfg = self.root / "dup-blank.config"
        dup_cfg.write_text(
            "SPARK_COUNT=2\nSPARK_0_HOST=ostrich\nSPARK_1_HOST=ostrich\nSPARK_2_HOST=\nSPARK_3_HOST=moa\n"
        )
        res, lines, _ = self.run_stop("--config", str(dup_cfg))
        self.assertEqual(res.returncode, 0, res.stderr)
        counts = {host: self.hosts(lines).count(host) for host in set(self.hosts(lines))}
        self.assertEqual(set(counts), {"ostrich", "moa"})
        self.assertEqual(counts["ostrich"], counts["moa"])

        zero_cfg = self.root / "zero.config"
        zero_cfg.write_text("SPARK_COUNT=0\nRTX_EXPERT_LAYERS=40\n")
        res, lines, _ = self.run_stop("--config", str(zero_cfg))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(lines, [])

    def test_local_snapshot_name_does_not_block_scoped_stop(self):
        cfg = self.root / "local.config"
        cfg.write_text(
            "MODEL_ID=local/flash\nMODEL_REVISION=bringup-standin\n"
            "INSTANCE=own\nEXPERT_PORT=19555\n"
            "SPARK_COUNT=1\nSPARK_0_HOST=ostrich\nSPARK_0_LANE_A=10.55.0.1\n"
        )
        self.seed_containers("cuteafd-coordinator-own", "cuteafd-coordinator-other")
        res, ssh_lines, _ = self.run_stop("--config", str(cfg))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.live_containers(), {"cuteafd-coordinator-other": "running"})
        self.assertEqual(set(self.hosts(ssh_lines)), {"ostrich"})
        self.assertTrue(any("cuteafd-spark-expert-ostrich-19555" in line for line in ssh_lines))

        # The release loader still validates explicit pins outside stop mode.
        env = minimal_env()
        env.update(HF_HOME=str(self.root / "hf"), CUTEAFD_NAMESPACE_ROOT=str(self.root / "namespace"))
        launch = subprocess.run(
            ["bash", "-euc", 'source scripts/lib/release-common.sh; release_load_config "$1" dry-run',
             "test", str(cfg)],
            cwd=ROOT, env=env, text=True, capture_output=True,
        )
        self.assertEqual(launch.returncode, 2, launch.stderr)
        self.assertIn("MODEL_REVISION must be empty or a 40..64 lowercase hex revision", launch.stderr)

    def test_default_stop_preserves_unmatched_containers_wip_containers_and_other_ports(self):
        unmatched = (
            "cuteafd-coordinator",
            "cuteafd-coordinator-other",
            "cuteafd-coordinator-own-extra",
            "cuteafd-coordinator-wip",
        )
        self.seed_containers("cuteafd-coordinator-own", *unmatched)
        cfg = write_config(
            self.root / "own.config",
            FOUR_HOSTS,
            spark_count=4,
            extra="INSTANCE=own\nADDR=127.0.0.1:19500\nEXPERT_PORT=19555",
        )
        res, ssh_lines, docker_log = self.run_stop("--config", str(cfg))
        self.assertEqual(res.returncode, 0, res.stderr)
        docker_lines = docker_log.splitlines()
        self.assertIn("exec -i cuteafd-coordinator-wip bash -s -- coordinator-19500", docker_lines)
        self.assertEqual(
            [line for line in docker_lines if line.startswith(("stop ", "rm "))],
            ["stop -t 30 cuteafd-coordinator-own", "rm -f cuteafd-coordinator-own"],
        )
        self.assertEqual(self.live_containers(), {name: "running" for name in unmatched})
        self.assertFalse(any("docker ps -aq" in line for line in ssh_lines))
        self.assertFalse(any("bash -s --" in line and "cuteafd-spark-expert-wip" in line for line in ssh_lines))
        for host in FOUR_HOSTS:
            self.assertTrue(any(f"cuteafd-spark-expert-{host}-19555" in line for line in ssh_lines))
            self.assertFalse(any(f"cuteafd-spark-expert-{host}-19441" in line for line in ssh_lines))

        # --all explicitly tears down WIP containers on every named host.
        six_cfg = write_config(self.root / "six-all.config", SIX_HOSTS, spark_count=4)
        res, ssh_lines, _ = self.run_stop("--config", str(six_cfg), "--all")
        self.assertEqual(res.returncode, 0, res.stderr)
        for host in SIX_HOSTS:
            self.assertTrue(
                any(f"host={host}" in line and "cuteafd-spark-expert-wip" in line for line in ssh_lines),
                f"WIP container not stopped on {host}",
            )

    def test_missing_malformed_or_unsafe_config_fails_closed_before_side_effects(self):
        containers = ("cuteafd-coordinator-own", "cuteafd-coordinator", "cuteafd-coordinator-wip")
        cases = [
            ("missing", None, "configuration file not found"),
            ("unknown-key", "SPARK_0_HOST=ostrich\nBOGUS_KEY=1\n", "unknown configuration key"),
            ("unsafe-host", "SPARK_COUNT=2\nSPARK_0_HOST=ostrich\nSPARK_1_HOST='$(id)'\n", "not a safe host token"),
            ("bad-audio", "SPARK_COUNT=1\nSPARK_0_HOST=ostrich\nINSTANCE=own\nAUDIO=auto:0\n",
             "AUDIO must be auto, off, rtx[:gpu] or spark[:rank]"),
        ]
        for label, body, expected in cases:
            with self.subTest(case=label):
                self.seed_containers(*containers)
                cfg = self.root / f"{label}.config"
                if body is not None:
                    cfg.write_text(body)
                res, ssh_lines, docker_log = self.run_stop("--config", str(cfg))
                self.assertEqual(res.returncode, 2, res.stdout)
                self.assertIn(expected, res.stderr)
                self.assertEqual(ssh_lines, [])
                self.assert_no_side_effects(docker_log)
                self.assertEqual(self.live_containers(), {name: "running" for name in containers})

    def test_unreachable_host_reports_failure_without_skipping_remaining_hosts_or_phases(self):
        cfg = write_config(self.root / "six.config", SIX_HOSTS, spark_count=4)
        res, ssh_lines, _ = self.run_stop("--config", str(cfg), fail_host="rhea")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(sorted(set(self.hosts(ssh_lines))), sorted(SIX_HOSTS))
        for host in SIX_HOSTS:
            self.assertTrue(
                any(f"host={host}" in line and f"cuteafd-spark-expert-{host}-19441" in line for line in ssh_lines),
                f"release phase skipped for {host}",
            )
        self.assertIn("could not be stopped", res.stderr)
        self.assertIn("rhea", res.stderr)


if __name__ == "__main__":
    unittest.main()
