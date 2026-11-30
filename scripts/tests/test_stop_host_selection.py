"""Mocked stop.sh lifecycle: cleanup host scope and failure aggregation.

CPU-only and non-disruptive. Every external command stop.sh touches (docker,
ssh, ss, ps) is replaced by a logging stub on PATH, so no container, process,
host or GPU is ever contacted. These tests pin the stop-side contract:

* cleanup covers every Spark host the configuration names, independent of
  SPARK_COUNT, so stale containers on the fifth/sixth hosts are not missed;
* launch/restart helpers keep cleaning only the active ranks;
* a missing or malformed configuration fails before any side effect;
* one failing host or phase never prevents the remaining hosts or phases.
"""
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STOP = ROOT / "stop.sh"
COMMON = ROOT / "scripts" / "lib" / "release-common.sh"
EXAMPLES = ROOT / "examples" / "configs"
SIX_HOSTS = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"]
FOUR_HOSTS = SIX_HOSTS[:4]

# Log the host operand and the whole argument vector. The full vector lets a
# test tell a release-container stop from a WIP-container stop.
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

DOCKER_STUB = """#!/usr/bin/env bash
[[ -n "${MOCK_DOCKER_LOG:-}" ]] && printf '%s\\n' "$*" >> "$MOCK_DOCKER_LOG"
case "${1:-}" in
  info) exit 0 ;;
  container) exit 1 ;;                 # no local container present
  inspect) printf 'false\\n'; exit 0 ;;
  *) exit 0 ;;
esac
"""

NOOP_STUB = """#!/usr/bin/env bash
exit 0
"""


def write_config(path, hosts, *, spark_count=None, extra=""):
    lines = [
        "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
    ]
    if spark_count is not None:
        lines.append(f"SPARK_COUNT={spark_count}")
    for index, host in enumerate(hosts):
        lines.append(f"SPARK_{index}_HOST={host}")
        lines.append(f"SPARK_{index}_LANE_A=10.55.0.{index + 1}")
    if extra:
        lines.append(extra)
    path.write_text("\n".join(lines) + "\n")
    return path


class StopHarness(unittest.TestCase):
    """Run the real stop.sh against logging stubs on PATH."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, body in (("ssh", SSH_STUB), ("docker", DOCKER_STUB),
                           ("ss", NOOP_STUB), ("ps", NOOP_STUB)):
            stub = self.bin / name
            stub.write_text(body)
            stub.chmod(0o755)
        self.ssh_log = self.root / "ssh.log"
        self.docker_log = self.root / "docker.log"

    def run_stop(self, *args, fail_host=None):
        ssh_log = self.ssh_log
        ssh_log.write_text("")
        docker_log = self.docker_log
        docker_log.write_text("")
        env = dict(os.environ)
        env["PATH"] = str(self.bin) + os.pathsep + env["PATH"]
        env["MOCK_LOG"] = str(ssh_log)
        env["MOCK_DOCKER_LOG"] = str(docker_log)
        if fail_host:
            env["MOCK_FAIL_HOST"] = fail_host
        result = subprocess.run(
            ["bash", str(STOP), *args], cwd=ROOT, env=env,
            text=True, capture_output=True,
        )
        return result, self.ssh_lines(), docker_log.read_text()

    def ssh_lines(self):
        return [line for line in self.ssh_log.read_text().splitlines() if line]

    @staticmethod
    def hosts(lines):
        return [line.split("host=", 1)[1].split(" ", 1)[0] for line in lines]

    def assert_no_side_effects(self, docker_log):
        self.assertFalse(
            [line for line in docker_log.splitlines()
             if line.startswith(("stop ", "rm ", "rm -f"))],
            docker_log,
        )


class StopHostScopeTest(StopHarness):
    def test_explicit_pool_host_stops_without_legacy_rank_keys(self):
        config = self.root / "moa.config"
        config.write_text("SPARK_COUNT=1\nSPARK_HOSTS=moa\n")
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(self.hosts(lines)), {"moa"})

    def test_explicit_pool_hosts_preserve_legacy_cleanup_scope(self):
        config = write_config(self.root / "override.config", FOUR_HOSTS,
                              spark_count=4, extra="SPARK_HOSTS=moa")
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(self.hosts(lines)), set(FOUR_HOSTS + ["moa"]))

    def test_family_launch_limits_do_not_block_stop(self):
        for family in ["GLM-5.3", "GLM-5.3-Flash", "MiMo-V2.6-Pro", "Qwen3.8-Flash-Next", "DeepSeek-V4-Flash"]:
            config = self.root / "family.config"
            config.write_text(f"MODEL_ID=test/{family}\nSPARK_HOSTS=moa\nSPARK_COUNT=1\n"
                              "CONCURRENCY=32\nRTX_EXPERT_LAYERS=70\nPREFILL_BATCH_TOKENS=32\n"
                              "MAX_CONTEXT_TOKENS=2097152\n")
            result, lines, _ = self.run_stop("--config", str(config))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(set(self.hosts(lines)), {"moa"})

    def test_mimo_dflash_config_stops_every_named_host(self):
        config = write_config(self.root / "mimo.config", SIX_HOSTS, spark_count=6,
                              extra="SPECULATOR=dflash2\n"
                                    "SPECULATOR_MODEL_ID=test/drafter\n"
                                    "SPECULATOR_FP8=auto\nPOOL_TOKENS=auto\n"
                                    "COORDINATOR_SPLIT=head\nMIMO_FP8_HEAD=on")
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_all_named_hosts_stop_even_when_spark_count_is_smaller(self):
        """Six hosts named, SPARK_COUNT=4: all six are cleaned."""
        config = write_config(self.root / "six-hosts-count4.config",
                              SIX_HOSTS, spark_count=4)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_six_host_config_without_spark_count_stops_all_six(self):
        """A six-host file that omits SPARK_COUNT still cleans all six hosts."""
        config = write_config(self.root / "six-hosts-no-count.config", SIX_HOSTS)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_four_named_hosts_stay_four(self):
        """A genuinely four-host configuration does not invent extra ranks."""
        config = write_config(self.root / "four.config", FOUR_HOSTS, spark_count=4)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(FOUR_HOSTS))

    def test_default_stop_keeps_persistent_wip_containers_and_other_ports(self):
        config = write_config(self.root / "own.config", FOUR_HOSTS, spark_count=4,
                              extra="INSTANCE=own\nEXPERT_PORT=19555")
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("docker ps -aq" in line for line in lines))
        self.assertFalse(any("bash -s --" in line and "cuteafd-spark-expert-wip" in line for line in lines))
        for host in FOUR_HOSTS:
            self.assertTrue(any(f"cuteafd-spark-expert-{host}-19555" in line for line in lines))
            self.assertFalse(any(f"cuteafd-spark-expert-{host}-19441" in line for line in lines))

    def test_default_stop_terminates_only_port_tracked_local_wip_process(self):
        docker = self.bin / "docker"
        docker.write_text(DOCKER_STUB.replace("container) exit 1", "container) exit 0")
                          .replace("printf 'false", "printf 'true"))
        config = write_config(self.root / "own.config", FOUR_HOSTS, spark_count=4,
                              extra="INSTANCE=own\nADDR=127.0.0.1:19500\nEXPERT_PORT=19555")
        result, _, log = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exec -i cuteafd-coordinator-wip bash -s -- coordinator-19500", log)
        self.assertNotIn("stop -t 30 cuteafd-coordinator-wip", log)
        self.assertNotIn("rm -f cuteafd-coordinator-wip", log)
        self.assertIn("stop -t 30 cuteafd-coordinator-own", log)

    def test_all_stops_wip_container_on_every_named_host(self):
        config = write_config(self.root / "six.config", SIX_HOSTS, spark_count=4)
        result, lines, _ = self.run_stop("--config", str(config), "--all")
        self.assertEqual(result.returncode, 0, result.stderr)
        for host in SIX_HOSTS:
            self.assertTrue(
                any(f"host={host}" in line and "cuteafd-spark-expert-wip" in line
                    for line in lines),
                f"WIP container not stopped on {host}: {lines}",
            )

    def test_repeated_host_names_are_contacted_once_per_phase(self):
        config = write_config(
            self.root / "duplicate.config",
            ["ostrich", "dodo", "emu", "kiwi", "ostrich", "ostrich"],
            spark_count=4,
        )
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        counts = {host: self.hosts(lines).count(host) for host in set(self.hosts(lines))}
        self.assertEqual(set(counts), {"ostrich", "dodo", "emu", "kiwi"})
        # ostrich is named three times but must not be contacted more often
        # than any other single host.
        self.assertEqual(counts["ostrich"], counts["dodo"], counts)

    def test_blank_inactive_host_key_is_skipped(self):
        """A blank rank between named hosts must not become an SSH target."""
        config = self.root / "blank.config"
        config.write_text(
            "SPARK_COUNT=4\n"
            + "".join(
                f"SPARK_{index}_HOST={host}\nSPARK_{index}_LANE_A=10.55.0.{index + 1}\n"
                for index, host in enumerate(FOUR_HOSTS)
            )
            + "SPARK_4_HOST=\nSPARK_5_HOST=moa\nSPARK_5_LANE_A=10.55.0.6\n"
        )
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(self.hosts(lines)), set(FOUR_HOSTS + ["moa"]))
        self.assertNotIn("", self.hosts(lines))

    def test_zero_spark_config_stops_only_the_coordinator(self):
        config = self.root / "zero.config"
        config.write_text("SPARK_COUNT=0\nRTX_EXPERT_LAYERS=40\n")
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(lines, [])


class StopConfigSafetyTest(StopHarness):
    def test_missing_config_fails_before_any_side_effect(self):
        result, lines, docker_log = self.run_stop(
            "--config", str(self.root / "does-not-exist.config"))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("configuration file not found", result.stderr)
        self.assertEqual(lines, [])
        self.assert_no_side_effects(docker_log)

    def test_malformed_config_fails_before_any_side_effect(self):
        config = self.root / "malformed.config"
        config.write_text("SPARK_0_HOST=ostrich\nBOGUS_KEY=1\n")
        result, lines, docker_log = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unknown configuration key", result.stderr)
        self.assertEqual(lines, [])
        self.assert_no_side_effects(docker_log)

    def test_incomplete_launch_host_set_still_cleans_named_hosts(self):
        """Stop does not require the active rank count to be fully named."""
        config = self.root / "partial-hosts.config"
        config.write_text("SPARK_COUNT=4\nSPARK_0_HOST=ostrich\n")
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(self.hosts(lines)), {"ostrich"})

    def test_config_path_with_spaces_is_honored(self):
        directory = self.root / "dir with spaces"
        directory.mkdir()
        config = write_config(directory / "six hosts.config", SIX_HOSTS,
                              spark_count=4)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_config_without_value_is_rejected(self):
        result, lines, docker_log = self.run_stop("--config")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--config requires a configuration file", result.stderr)
        self.assertEqual(lines, [])
        self.assert_no_side_effects(docker_log)

    def test_unknown_argument_is_rejected(self):
        result, lines, docker_log = self.run_stop("--bogus")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unknown stop argument", result.stderr)
        self.assertEqual(lines, [])
        self.assert_no_side_effects(docker_log)


class StopFailureAggregationTest(StopHarness):
    def test_one_unreachable_host_does_not_skip_other_hosts_or_phases(self):
        config = write_config(self.root / "six.config", SIX_HOSTS, spark_count=4)
        result, lines, _ = self.run_stop("--config", str(config), fail_host="rhea")
        self.assertNotEqual(result.returncode, 0)
        # Every configured host was still attempted.
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))
        # Every phase reached the failing host and the healthy hosts. The
        # release-container stop names the per-host container, so its presence
        # proves the release phase ran after the WIP phase failed.
        for host in SIX_HOSTS:
            self.assertTrue(
                any(f"host={host}" in line and
                    f"cuteafd-spark-expert-{host}-19441" in line for line in lines),
                f"release phase skipped for {host}: {lines}",
            )
        self.assertIn("could not be stopped", result.stderr)

    def test_every_configured_host_is_reported_on_failure(self):
        config = write_config(self.root / "six.config", SIX_HOSTS, spark_count=4)
        result, lines, _ = self.run_stop("--config", str(config), fail_host="moa")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("moa", result.stderr)


class StopConfigModeTest(StopHarness):
    """Stop mode drops launch usability but never syntax or value safety."""

    def load(self, config, mode=""):
        suffix = f" {mode}" if mode else ""
        return subprocess.run(
            ["bash", "-euc",
             f'source scripts/lib/release-common.sh; release_load_config "$1"{suffix}; '
             'printf "loaded\\n"',
             "test", str(config)],
            cwd=ROOT, text=True, capture_output=True,
        )

    def raw_config(self, name, body):
        config = self.root / name
        config.write_text(body)
        return config

    def host_lines(self, hosts, *, lanes=True):
        return "".join(
            f"SPARK_{index}_HOST={host}\n"
            + (f"SPARK_{index}_LANE_A=10.55.0.{index + 1}\n" if lanes else "")
            for index, host in enumerate(hosts)
        )

    def test_default_mode_keeps_the_strict_launch_contract(self):
        config = self.raw_config(
            "six-no-topology.config",
            "SPARK_COUNT=6\n" + self.host_lines(SIX_HOSTS),
        )
        strict = self.load(config)
        self.assertEqual(strict.returncode, 0, strict.stderr)

    def test_six_hosts_without_topology_stop_all_six(self):
        """The parent's usability case: launch-invalid, cleanup-complete."""
        config = self.raw_config(
            "six-no-topology.config",
            "SPARK_COUNT=6\n" + self.host_lines(SIX_HOSTS),
        )
        relaxed = self.load(config, "stop")
        self.assertEqual(relaxed.returncode, 0, relaxed.stderr)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_unsupported_count_is_launch_invalid_but_stop_safe(self):
        config = self.raw_config(
            "count-nine.config",
            "SPARK_COUNT=9\n" + self.host_lines(SIX_HOSTS),
        )
        self.assertEqual(self.load(config).returncode, 2)
        self.assertEqual(self.load(config, "stop").returncode, 0)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_missing_rails_are_launch_invalid_but_stop_safe(self):
        """Rails are launch-only; cleanup must not need LANE_A/B."""
        config = self.raw_config(
            "no-rails.config",
            "SPARK_COUNT=6\n" + self.host_lines(SIX_HOSTS, lanes=False),
        )
        strict = self.load(config)
        self.assertEqual(strict.returncode, 2, strict.stdout)
        self.assertIn("LANE_A must be an IPv4 address", strict.stderr)
        self.assertEqual(self.load(config, "stop").returncode, 0)
        result, lines, _ = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(set(self.hosts(lines))), sorted(SIX_HOSTS))

    def test_missing_hosts_for_the_count_still_clean_what_is_named(self):
        config = self.raw_config("partial.config", "SPARK_COUNT=4\nSPARK_0_HOST=ostrich\n")
        self.assertEqual(self.load(config).returncode, 2)
        self.assertEqual(self.load(config, "stop").returncode, 0)

    def test_stop_mode_rejects_malformed_syntax(self):
        for name, body, message in (
            ("unknown.config", "SPARK_0_HOST=ostrich\nBOGUS_KEY=1\n", "unknown configuration key"),
            ("no-equals.config", "SPARK_0_HOST\n", "invalid configuration line"),
            ("whitespace.config", "SPARK_0_HOST=two words\n", "unquoted whitespace"),
        ):
            with self.subTest(name=name):
                config = self.raw_config(name, body)
                result = self.load(config, "stop")
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn(message, result.stderr)

    def test_stop_mode_rejects_bad_value_domains(self):
        for name, body in (
            ("port.config", "SPARK_0_HOST=ostrich\nEXPERT_PORT=99999\n"),
            ("gpus.config", "SPARK_0_HOST=ostrich\nRTX_GPUS=3\n"),
            ("count-type.config", "SPARK_0_HOST=ostrich\nSPARK_COUNT=abc\n"),
        ):
            with self.subTest(name=name):
                config = self.raw_config(name, body)
                result = self.load(config, "stop")
                self.assertEqual(result.returncode, 2, result.stdout)

    def test_stop_mode_rejects_unsafe_host_tokens_before_any_effect(self):
        for token in ('"bad host"', "'$(id)'", "a;b", "-leading",
                      "user@host", "2001:db8::1"):
            with self.subTest(token=token):
                config = self.raw_config(
                    "unsafe.config",
                    f'SPARK_COUNT=4\nSPARK_0_HOST=ostrich\nSPARK_5_HOST={token}\n',
                )
                result = self.load(config, "stop")
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("not a safe host token", result.stderr)
                outcome, lines, docker_log = self.run_stop("--config", str(config))
                self.assertEqual(outcome.returncode, 2, outcome.stderr)
                self.assertEqual(lines, [])
                self.assert_no_side_effects(docker_log)

    def test_stop_mode_accepts_trailing_separator_aliases(self):
        """Docker-name-valid aliases the launcher accepts must stay stoppable."""
        for token in ("host_", "host-", "host."):
            with self.subTest(token=token):
                config = self.raw_config(
                    "trailing.config",
                    "SPARK_COUNT=4\n"
                    f"SPARK_0_HOST={token}\n"
                    "SPARK_1_HOST=dodo\nSPARK_2_HOST=emu\nSPARK_3_HOST=kiwi\n"
                    "SPARK_0_LANE_A=10.55.0.1\nSPARK_1_LANE_A=10.55.0.2\n"
                    "SPARK_2_LANE_A=10.55.0.3\nSPARK_3_LANE_A=10.55.0.4\n",
                )
                # Parity: the existing launcher already accepts the alias ...
                self.assertEqual(self.load(config).returncode, 0)
                # ... so stopping must not reject it either.
                self.assertEqual(self.load(config, "stop").returncode, 0)
                outcome, lines, _ = self.run_stop("--config", str(config))
                self.assertEqual(outcome.returncode, 0, outcome.stderr)
                self.assertIn(token, self.hosts(lines))

    def test_unknown_load_mode_is_rejected(self):
        config = self.raw_config("plain.config", "SPARK_0_HOST=ostrich\n")
        result = self.load(config, "bogus")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("unknown release_load_config mode", result.stderr)


class StopHelperScopeTest(unittest.TestCase):
    """Direct helper coverage: the widened scope is opt-in, not global."""

    def run_common(self, setup, command):
        return subprocess.run(
            ["bash", "-euc", f'source scripts/lib/release-common.sh\n{setup}\n{command}',
             "test"],
            cwd=ROOT, text=True, capture_output=True,
        )

    HOST_VARS = textwrap.dedent("""\
        SPARK_COUNT=4
        SPARK_0_HOST=ostrich
        SPARK_1_HOST=dodo
        SPARK_2_HOST=emu
        SPARK_3_HOST=kiwi
        SPARK_4_HOST=rhea
        SPARK_5_HOST=moa
        EXPERT_PORT=19441
        ADDR=127.0.0.1:18000
        """)

    def test_active_rank_helpers_ignore_inactive_hosts(self):
        result = self.run_common(
            self.HOST_VARS,
            'release_hosts_csv; release_lane_a_csv',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], "ostrich,dodo,emu,kiwi")

    def test_select_stop_hosts_includes_every_named_host_in_rank_order(self):
        result = self.run_common(
            self.HOST_VARS,
            'release_select_stop_hosts; release_stop_hosts | paste -sd, -',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "ostrich,dodo,emu,kiwi,rhea,moa\n")

    def test_out_of_range_host_key_fails_clearly(self):
        """A rank key the grammar cannot represent is reported, not skipped."""
        result = self.run_common(
            self.HOST_VARS + "SPARK_8_HOST=extra\n",
            'release_select_stop_hosts; echo "reached"',
        )
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("unsupported Spark host key SPARK_8_HOST", result.stderr)
        self.assertNotIn("reached", result.stdout)

    def test_non_canonical_rank_key_fails_clearly(self):
        result = self.run_common(
            self.HOST_VARS + "SPARK_00_HOST=extra\n",
            "release_select_stop_hosts",
        )
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("unsupported Spark host key SPARK_00_HOST", result.stderr)

    def test_stop_hosts_fall_back_to_active_ranks_without_selection(self):
        result = self.run_common(
            self.HOST_VARS,
            'release_stop_hosts | paste -sd, -',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "ostrich,dodo,emu,kiwi\n")

    def test_zero_spark_configuration_has_empty_stop_scope(self):
        result = self.run_common(
            "SPARK_COUNT=0\n",
            "release_select_stop_hosts; release_stop_hosts",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_stop_services_uses_active_ranks_for_launch_restart_callers(self):
        command = textwrap.dedent("""\
            release_stop_local_container() { :; }
            release_stop_host_api() { :; }
            release_stop_remote_containers() { echo "release:$1"; }
            release_stop_persistent_local_container() { :; }
            release_stop_persistent_remote_container() { echo "persistent:$1"; }
            release_stop_services coord spark
            release_stop_wip_containers
            """)
        result = self.run_common(self.HOST_VARS, command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            set(result.stdout.splitlines()),
            {"release:ostrich", "release:dodo", "release:emu", "release:kiwi",
             "persistent:ostrich", "persistent:dodo", "persistent:emu",
             "persistent:kiwi"},
        )

    def test_stop_services_uses_selected_hosts_for_stop_path(self):
        command = textwrap.dedent("""\
            release_select_stop_hosts
            release_stop_local_container() { :; }
            release_stop_host_api() { :; }
            release_stop_remote_containers() { echo "release:$1"; }
            release_stop_persistent_local_container() { :; }
            release_stop_persistent_remote_container() { echo "persistent:$1"; }
            release_stop_services coord spark
            release_stop_wip_containers
            """)
        result = self.run_common(self.HOST_VARS, command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            set(result.stdout.splitlines()),
            {"release:ostrich", "release:dodo", "release:emu", "release:kiwi",
             "release:rhea", "release:moa",
             "persistent:ostrich", "persistent:dodo", "persistent:emu",
             "persistent:kiwi", "persistent:rhea", "persistent:moa"},
        )

    def test_stop_wip_services_reports_unreachable_host(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ssh = root / "ssh"
            ssh.write_text("#!/usr/bin/env bash\nexit 255\n")
            ssh.chmod(0o755)
            script = textwrap.dedent("""\
                source scripts/lib/release-common.sh
                SPARK_COUNT=1
                SPARK_0_HOST=ostrich
                EXPERT_PORT=19441
                ADDR=127.0.0.1:18000
                release_stop_wip_coordinator() { :; }
                release_stop_wip_services
                """)
            result = subprocess.run(
                ["bash", "-euc", script, "test"], cwd=ROOT, text=True,
                capture_output=True,
                env=dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"]),
            )
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("failed to stop WIP process", result.stderr)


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
        if [[ "$(cat "$state_dir/$name")" == running ]]; then
          printf 'true\\n'
        else
          printf 'false\\n'
        fi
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
  exec)
    exit 0
    ;;
  *)
    exit 0
    ;;
esac
"""


class StopAudioPlacementTest(StopHarness):
    """Unified AUDIO/VISION placement validation and container scoping in stop mode."""

    VALID_MEDIA_VALUES = (
        "auto", "off", "rtx", "rtx:0", "rtx:1", "spark", "spark:0", "spark:3", "spark:12",
    )
    INVALID_MEDIA_VALUES = (
        "auto:0", "auto:1", "off:0", "off:1", "auto:", "off:",
        "spark:", "rtx:", "spark:-1", "rtx:abc", "spark:0:1",
        "cpu", "host", "SPARK:0", "",
    )

    def setUp(self):
        super().setUp()
        self.docker_state = self.root / "fake-docker"
        self.docker_state.mkdir()
        docker = self.bin / "docker"
        docker.write_text(STATEFUL_DOCKER_STUB)
        docker.chmod(0o755)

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
        env = dict(os.environ)
        env["PATH"] = str(self.bin) + os.pathsep + env["PATH"]
        env["MOCK_LOG"] = str(self.ssh_log)
        env["MOCK_DOCKER_LOG"] = str(self.docker_log)
        env["MOCK_DOCKER_STATE"] = str(self.docker_state)
        if fail_host:
            env["MOCK_FAIL_HOST"] = fail_host
        result = subprocess.run(
            ["bash", str(STOP), *args], cwd=ROOT, env=env,
            text=True, capture_output=True,
        )
        return result, self.ssh_lines(), self.docker_log.read_text()

    def load_config(self, config, mode="stop"):
        return subprocess.run(
            ["bash", "-euc",
             f'source scripts/lib/release-common.sh; release_load_config "$1" {mode}; '
             'printf "%s\\n" "$AUDIO"',
             "test", str(config)],
            cwd=ROOT, text=True, capture_output=True,
        )

    def test_stop_accepts_all_valid_launcher_audio_values_and_only_removes_matching_container(self):
        unmatched = (
            "cuteafd-coordinator",
            "cuteafd-coordinator-other",
            "cuteafd-coordinator-other-nonce",
            "cuteafd-coordinator-wip",
        )
        for audio in self.VALID_MEDIA_VALUES:
            with self.subTest(audio=audio):
                self.seed_containers("cuteafd-coordinator-own", *unmatched)
                config = write_config(
                    self.root / "audio-valid.config",
                    ["ostrich"],
                    spark_count=1,
                    extra=f"INSTANCE=own\nEXPERT_PORT=19555\nAUDIO={audio}",
                )
                for mode in ("stop", "launch"):
                    loaded = self.load_config(config, mode)
                    self.assertEqual(loaded.returncode, 0, loaded.stderr)
                    self.assertEqual(loaded.stdout.strip(), audio)

                result, ssh_lines, docker_log = self.run_stop("--config", str(config))
                self.assertEqual(result.returncode, 0, result.stderr)
                docker_lines = docker_log.splitlines()
                self.assertIn("stop -t 30 cuteafd-coordinator-own", docker_lines)
                self.assertIn("rm -f cuteafd-coordinator-own", docker_lines)
                stop_or_rm = [
                    line for line in docker_lines
                    if line.startswith(("stop ", "rm "))
                ]
                self.assertEqual(
                    stop_or_rm,
                    ["stop -t 30 cuteafd-coordinator-own", "rm -f cuteafd-coordinator-own"],
                )
                self.assertEqual(
                    self.live_containers(),
                    {name: "running" for name in unmatched},
                )
                self.assertTrue(
                    any("cuteafd-spark-expert-ostrich-19555" in line for line in ssh_lines),
                    ssh_lines,
                )
                self.assertFalse(
                    any("19441" in line or ("bash -s --" in line and "cuteafd-spark-expert-wip" in line)
                        for line in ssh_lines),
                    ssh_lines,
                )

    def test_stop_refuses_auto_with_index_and_invalid_audio_before_any_side_effect(self):
        containers = (
            "cuteafd-coordinator-own",
            "cuteafd-coordinator",
            "cuteafd-coordinator-other",
            "cuteafd-coordinator-wip",
        )
        for audio in self.INVALID_MEDIA_VALUES:
            with self.subTest(audio=audio):
                self.seed_containers(*containers)
                config = write_config(
                    self.root / "audio-invalid.config",
                    ["ostrich"],
                    spark_count=1,
                    extra=f"INSTANCE=own\nAUDIO={audio}",
                )
                for mode in ("stop", "launch"):
                    loaded = self.load_config(config, mode)
                    self.assertEqual(loaded.returncode, 2, loaded.stdout)
                    self.assertIn("AUDIO must be auto, off, rtx[:gpu] or spark[:rank]", loaded.stderr)

                result, ssh_lines, docker_log = self.run_stop("--config", str(config))
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("AUDIO must be auto, off, rtx[:gpu] or spark[:rank]", result.stderr)
                self.assertEqual(ssh_lines, [])
                self.assert_no_side_effects(docker_log)
                self.assertEqual(
                    self.live_containers(),
                    {name: "running" for name in containers},
                )

    def test_stop_audio_spark0_never_removes_non_matching_containers(self):
        config = write_config(
            self.root / "audio-spark0.config",
            ["ostrich"],
            spark_count=1,
            extra="INSTANCE=job-alpha\nEXPERT_PORT=19666\nAUDIO=spark:0",
        )
        # Non-matching containers (including a prefix-similar name and another owner)
        # must remain running whether or not the target container exists.
        unmatched = (
            "cuteafd-coordinator",
            "cuteafd-coordinator-job-beta",
            "cuteafd-coordinator-job-alpha-extra",
            "cuteafd-coordinator-wip",
        )
        self.seed_containers("cuteafd-coordinator-job-alpha", *unmatched)
        result, _, docker_log = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.live_containers(),
            {name: "running" for name in unmatched},
        )
        self.assertIn("rm -f cuteafd-coordinator-job-alpha", docker_log.splitlines())

        # When only non-matching containers exist, stop makes zero stop/rm calls.
        self.seed_containers(*unmatched)
        result, _, docker_log = self.run_stop("--config", str(config))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_no_side_effects(docker_log)
        self.assertEqual(
            self.live_containers(),
            {name: "running" for name in unmatched},
        )

    def test_release_common_and_run_family_share_media_placement_validator(self):
        common_text = COMMON.read_text()
        launcher_text = (ROOT / "scripts" / "launch" / "run-family.sh").read_text()
        self.assertIn('release_validate_media_placement VISION "$VISION"', common_text)
        self.assertIn('release_validate_media_placement AUDIO "$AUDIO"', common_text)
        self.assertIn('release_validate_media_placement VISION "$vision"', launcher_text)
        self.assertIn('release_validate_media_placement AUDIO "$audio"', launcher_text)

        for value in self.VALID_MEDIA_VALUES:
            with self.subTest(vision_valid=value):
                result = subprocess.run(
                    ["bash", "-euc",
                     'source scripts/lib/release-common.sh; release_validate_media_placement VISION "$1"',
                     "test", value],
                    cwd=ROOT, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

        for value in self.INVALID_MEDIA_VALUES:
            with self.subTest(vision_invalid=value):
                result = subprocess.run(
                    ["bash", "-euc",
                     'source scripts/lib/release-common.sh; release_validate_media_placement VISION "$1"',
                     "test", value],
                    cwd=ROOT, text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("VISION must be auto, off, rtx[:gpu] or spark[:rank]", result.stderr)


if __name__ == "__main__":
    unittest.main()
