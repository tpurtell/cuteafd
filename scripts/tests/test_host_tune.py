"""Host policy fixtures: no host writes, privileges, or hardware required."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment


SCRIPT = Path(__file__).resolve().parents[1] / "host/tune.sh"
SYSCTL_CONFIG = ("# TJ 2026-10-23: background proactive compaction on GB10 unified memory stalls serving.\n"
                 "vm.compaction_proactiveness = 0\nvm.zone_reclaim_mode = 0")
# Obsolete policy is input only, to exercise upgrades without restoring live TCP values.
LEGACY_TCP_CONFIG = """net.core.default_qdisc = fq
net.ipv4.tcp_congestion_control = bbr
net.core.rmem_max = 134217728
net.core.wmem_max = 134217728
net.ipv4.tcp_rmem = 4096 87380 134217728
net.ipv4.tcp_wmem = 4096 65536 134217728
net.core.netdev_max_backlog = 500000
net.core.somaxconn = 65535"""


def put(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(value) + "\n")
    return target


def fixture(root, role):
    policy = "devices/system/cpu/cpufreq/policy0"
    put(root, f"{policy}/scaling_governor", "powersave")
    put(root, f"{policy}/energy_performance_preference", "balance_performance")
    # Names deliberately do not encode ordering or the latency policy.
    latencies = [0, 1, 49, 50, 100] if role == "coordinator" else [1, 165, 199, 200, 231, 433]
    for cpu in (0, 1):
        for index, latency in enumerate(latencies):
            state = f"devices/system/cpu/cpu{cpu}/cpuidle/state{index}"
            for name, value in {"name": f"arbitrary-{index}", "latency": latency,
                                "disable": 0, "usage": 123}.items():
                put(root, f"{state}/{name}", value)
    put(root, "etc/sysctl.d/90-cuteafd.conf", SYSCTL_CONFIG)
    put(root, "proc/sys/vm/compaction_proactiveness", 20)
    put(root, "proc/sys/vm/swappiness", 60)
    put(root, "proc/sys/vm/zone_reclaim_mode", 0)
    put(root, "swapon.txt", "")
    put(root, "swap-units.txt", "swap.img.swap")
    put(root, "etc/fstab", "# /swap.img none swap sw 0 0")
    units = root / "etc/systemd/system"
    units.mkdir(parents=True)
    (units / "swap.img.swap").symlink_to("/dev/null")
    put(root, "lscpu.csv", "# CPU,MAXMHZ\n0,2800.0000\n1,3900.0000")
    for name in ("enabled", "defrag"):
        put(root, f"kernel/mm/transparent_hugepage/{name}", "always [madvise] never")
    put(root, "class/infiniband/mlx5_0/ports/1/rate", "200 Gb/sec (4X HDR)")
    put(root, "class/infiniband/mlx5_0/ports/1/gid_attrs/ndevs/0", "roce0")
    put(root, "class/net/roce0/device/msi_irqs/42", "")
    put(root, "proc/irq/42/smp_affinity_list", "0-3")
    return latencies


def run(root, *args, unprivileged=False):
    env = dict(minimal_env(), TUNE_SYSFS_ROOT=str(root))
    # A caller must not be able to forge bash's readonly EUID through env.
    env["EUID"] = "0"
    kwargs = {}
    if unprivileged and os.geteuid() == 0:
        kwargs.update(user=65534, group=65534, extra_groups=[])
    return subprocess.run(["bash", str(SCRIPT), *args], env=env,
                          text=True, capture_output=True, timeout=120, **kwargs)


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("role,threshold", [("coordinator", 50), ("spark", None)])
def test_report_and_dry_run_select_by_latency(tmp_path, role, threshold):
    latencies = fixture(tmp_path, role)
    before = snapshot(tmp_path)
    report = run(tmp_path, "report", "--role", role)
    assert report.returncode == 0, report.stderr
    for cpu in (0, 1):
        for index, latency in enumerate(latencies):
            expected = "inspect-only" if threshold is None else int(latency >= threshold)
            marker = {"inspect-only": "unknown", 1: "differs", 0: "pass"}[expected]
            assert (f"[{marker}] cpu{cpu}/state{index} "
                    f"name=arbitrary-{index} latency_us={latency} usage=123 disable: 0 "
                    f"| target={expected}") in report.stdout
    assert "[pass] kernel/mm/transparent_hugepage/enabled: madvise | target=madvise" in report.stdout
    assert "[pass] proc/sys/vm/zone_reclaim_mode: 0 | target=0" in report.stdout
    assert "[pass] active swap (swapon --show): none | target=none" in report.stdout
    assert "[pass] fstab active swap entries: none | target=none" in report.stdout
    assert "[pass] swap unit swap.img.swap: masked | target=masked" in report.stdout
    if role == "spark":
        assert "P=1 (3900MHz) E=0 (2800MHz)" in report.stdout
    assert "200 Gb/sec" in report.stdout
    assert "IRQs 42 affinity_list: 0-3" in report.stdout
    assert "[unknown] roce0 PFC" in report.stdout
    assert "[unknown] GPU performance / clocks-event reasons" in report.stdout

    dry = run(tmp_path, "apply", "--role", role, "--dry-run")
    assert dry.returncode == 0, dry.stderr
    writes = {line.split(" <- ")[0].removeprefix("DRY-RUN write ")
              for line in dry.stdout.splitlines() if line.startswith("DRY-RUN write ")}
    expected = {str(tmp_path / "devices/system/cpu/cpufreq/policy0/scaling_governor"),
                str(tmp_path / "proc/sys/vm/compaction_proactiveness")}
    if role == "coordinator":
        expected.add(str(tmp_path / "devices/system/cpu/cpufreq/policy0/energy_performance_preference"))
    for cpu in (0, 1):
        for index, latency in enumerate(latencies):
            if threshold is not None and latency >= threshold:
                expected.add(str(tmp_path / f"devices/system/cpu/cpu{cpu}/cpuidle/state{index}/disable"))
    assert writes == expected
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("role", ["coordinator", "spark"])
def test_idempotent_preview_and_shallow_state_preserved(tmp_path, role):
    latencies = fixture(tmp_path, role)
    put(tmp_path, "devices/system/cpu/cpufreq/policy0/scaling_governor", "performance")
    put(tmp_path, "devices/system/cpu/cpufreq/policy0/energy_performance_preference", "performance")
    put(tmp_path, "proc/sys/vm/compaction_proactiveness", 0)
    put(tmp_path, "proc/sys/vm/swappiness", 10)
    for cpu in (0, 1):
        for index, latency in enumerate(latencies):
            # On a Spark, apply clears a disabled deep state: tested below.
            disabled = int(role == "coordinator" or latency < 200)
            put(tmp_path, f"devices/system/cpu/cpu{cpu}/cpuidle/state{index}/disable", disabled)
    result = run(tmp_path, "apply", "--role", role, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "write " not in result.stdout
    header = "idle_disable_latency_us>=50" if role == "coordinator" else "idle states: no policy"
    assert result.stdout == f"role={role} {header} mode=apply\n"


def test_spark_install_clears_only_the_old_deep_idle_bits(tmp_path):
    latencies = fixture(tmp_path, "spark")
    states = [(tmp_path / f"devices/system/cpu/cpu{cpu}/cpuidle/state{index}/disable", latency)
              for cpu in (0, 1) for index, latency in enumerate(latencies)]
    for path, _ in states:
        path.write_text("1\n")
    put(tmp_path, "devices/system/cpu/cpu0/cpuidle/state5/latency", "unavailable")
    unknown = states[5][0]
    cleared = {path for path, latency in states if latency >= 200 and path != unknown}

    dry = run(tmp_path, "install", "--role", "spark", "--dry-run")
    assert dry.returncode == 0, dry.stderr
    assert {line for line in dry.stdout.splitlines() if "cpuidle" in line} == {
        f"DRY-RUN write {path} <- 0 (was 1)" for path in cleared}
    result = run(tmp_path, "install", "--role", "spark")
    assert result.returncode == 0, result.stderr
    assert all(path.read_text() == ("0\n" if path in cleared else "1\n") for path, _ in states)
    assert "cpuidle" not in run(tmp_path, "install", "--role", "spark", "--dry-run").stdout


def test_refuses_apply_without_root(tmp_path):
    result = run(tmp_path, "apply", "--role", "spark", unprivileged=True)
    assert result.returncode == 1
    assert "apply requires root (EUID 0)" in result.stderr
    assert not list(tmp_path.iterdir())


def test_fixture_report_never_runs_host_probes(tmp_path):
    fixture(tmp_path, "spark")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "host-probe-ran"
    for name in ("lscpu", "ps", "taskset", "ethtool", "dcb", "rdma", "nvidia-smi", "systemctl", "swapon", "swapoff"):
        stub = bin_dir / name
        stub.write_text(f'#!/bin/sh\ntouch "{marker}"\nexit 1\n')
        stub.chmod(0o755)
    env = dict(minimal_env(), PATH=f"{bin_dir}:{os.environ['PATH']}",
               TUNE_SYSFS_ROOT=str(tmp_path))
    result = subprocess.run(["bash", str(SCRIPT), "report", "--role", "spark"],
                            env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert not marker.exists()


def test_swap_disable_preview_and_default_enforcement(tmp_path):
    fixture(tmp_path, "spark")
    put(tmp_path, "swapon.txt", "/swap.img file 16G 0B -2")
    put(tmp_path, "etc/fstab", "/dev/root / ext4 defaults 0 1\n/swap.img none swap sw 0 0\n# /old none swap sw 0 0")
    (tmp_path / "etc/systemd/system/swap.img.swap").unlink()
    for name in ("enabled", "defrag"):
        put(tmp_path, f"kernel/mm/transparent_hugepage/{name}", "[always] madvise never")
    put(tmp_path, "proc/sys/vm/zone_reclaim_mode", 1)
    before = snapshot(tmp_path)
    result = run(tmp_path, "apply", "--role", "spark", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "DRY-RUN command swapoff -a" in result.stdout
    assert f"DRY-RUN backup {tmp_path}/etc/fstab" in result.stdout
    assert f"DRY-RUN comment active swap entries in {tmp_path}/etc/fstab" in result.stdout
    assert "DRY-RUN command systemctl --no-reload mask -- swap.img.swap" in result.stdout
    assert f"{tmp_path}/proc/sys/vm/zone_reclaim_mode <- 0" in result.stdout
    for name in ("enabled", "defrag"):
        assert f"{tmp_path}/kernel/mm/transparent_hugepage/{name} <- madvise" in result.stdout
    assert "swappiness" not in result.stdout
    assert snapshot(tmp_path) == before


def test_sysctl_policy_removal_preview(tmp_path):
    fixture(tmp_path, "spark")
    put(tmp_path, "etc/sysctl.d/90-cuteafd.conf", SYSCTL_CONFIG + "\n" + LEGACY_TCP_CONFIG)
    put(tmp_path, "etc/modules-load.d/90-cuteafd.conf", "tcp_bbr")
    before = snapshot(tmp_path)
    report = run(tmp_path, "report", "--role", "spark")
    assert report.returncode == 0, report.stderr
    assert "[differs] persistent sysctl policy" in report.stdout
    assert "[differs] obsolete module policy" in report.stdout
    result = run(tmp_path, "apply", "--role", "spark", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert (f"DRY-RUN write config {tmp_path}/etc/sysctl.d/90-cuteafd.conf <- "
            + SYSCTL_CONFIG.replace("\n", "; ")) in result.stdout
    assert f"DRY-RUN backup {tmp_path}/etc/modules-load.d/90-cuteafd.conf" in result.stdout
    assert f"DRY-RUN remove config {tmp_path}/etc/modules-load.d/90-cuteafd.conf" in result.stdout
    for forbidden in ("/proc/sys/net/", "modinfo", "modprobe", "tcp_bbr", "net.core.", "net.ipv4."):
        assert forbidden not in result.stdout
    assert snapshot(tmp_path) == before


def apply_sysctl_fixture(root):
    # Exercise the production file helpers without root or the full host apply path.
    script = SCRIPT.read_text()
    read_value = script.split("read_value() {", 1)[1].split("\nrow() {", 1)[0]
    policy = script.split("sysctl_policy() {", 1)[1].split("\nprobe() {", 1)[0]
    command = ("set -euo pipefail\nACTION=apply\nDRY_RUN=0\n"
               'ETC="$TUNE_SYSFS_ROOT/etc"\nread_value() {' + read_value
               + "\nsysctl_policy() {" + policy + "\nsysctl_policy\n")
    return subprocess.run(["bash", "-c", command], text=True, capture_output=True,
                          env=dict(minimal_env(), TUNE_SYSFS_ROOT=str(root)), timeout=120)


@pytest.mark.parametrize("existing_backup", [False, True])
def test_sysctl_policy_removes_legacy_files_and_preserves_backups(tmp_path, existing_backup):
    old_config = SYSCTL_CONFIG + "\n" + LEGACY_TCP_CONFIG + "\n"
    sysctl = put(tmp_path, "etc/sysctl.d/90-cuteafd.conf", old_config.rstrip("\n"))
    module = put(tmp_path, "etc/modules-load.d/90-cuteafd.conf", "tcp_bbr")
    originals = {sysctl: old_config, module: "tcp_bbr\n"}
    if existing_backup:
        for path in originals:
            path.with_name(path.name + ".cuteafd.bak").write_text("original site policy\n")
    result = apply_sysctl_fixture(tmp_path)
    assert result.returncode == 0, result.stderr
    assert sysctl.read_text() == SYSCTL_CONFIG + "\n"
    assert not module.exists()
    for path, original in originals.items():
        expected = "original site policy\n" if existing_backup else original
        assert path.with_name(path.name + ".cuteafd.bak").read_text() == expected
    before = snapshot(tmp_path)
    second = apply_sysctl_fixture(tmp_path)
    assert second.returncode == 0, second.stderr
    assert second.stdout == ""
    assert snapshot(tmp_path) == before


def test_sysctl_policy_fresh_install_has_no_module_file(tmp_path):
    result = apply_sysctl_fixture(tmp_path)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "etc/sysctl.d/90-cuteafd.conf").read_text() == SYSCTL_CONFIG + "\n"
    assert not (tmp_path / "etc/modules-load.d").exists()
    assert not list(tmp_path.rglob("*.cuteafd.bak"))


def test_unknown_latency_is_never_written(tmp_path):
    fixture(tmp_path, "coordinator")
    state = "devices/system/cpu/cpu0/cpuidle/state4"
    put(tmp_path, f"{state}/latency", "unavailable")
    result = run(tmp_path, "apply", "--role", "coordinator", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert f"{state}/disable" not in result.stdout


def test_missing_interfaces_report_unknown(tmp_path):
    result = run(tmp_path, "--role", "spark")
    assert result.returncode == 0, result.stderr
    for label in ("CPU governor", "CPU energy_performance_preference", "cpuidle",
                  "kernel/mm/transparent_hugepage/enabled", "rdma link", "RoCE port rate", "RoCE NIC diagnostics",
                  "memlock", "irqbalance", "GB10 P/E cores", "active swap", "fstab active swap", "swap units"):
        assert f"[unknown] {label}" in result.stdout


def test_persist_prints_only_unit(tmp_path):
    result = run(tmp_path, "persist", "--role", "spark")
    assert result.returncode == 0, result.stderr
    assert "[Unit]" in result.stdout
    assert "ExecStart=/usr/local/sbin/cuteafd-host-tune apply --role spark" in result.stdout
    assert str(tmp_path) not in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("role,threshold", [("coordinator", 50), ("spark", None)])
def test_install_applies_persists_and_uninstalls(tmp_path, role, threshold):
    latencies = fixture(tmp_path, role)
    original = snapshot(tmp_path)
    deep = [tmp_path / f"devices/system/cpu/cpu{cpu}/cpuidle/state{index}/disable"
            for cpu in (0, 1) for index, latency in enumerate(latencies)
            if threshold is not None and latency >= threshold]
    script = tmp_path / "usr/local/sbin/cuteafd-host-tune"
    unit = tmp_path / "etc/systemd/system/cuteafd-host-tune.service"
    link = tmp_path / "etc/systemd/system/multi-user.target.wants/cuteafd-host-tune.service"

    dry = run(tmp_path, "install", "--role", role, "--dry-run", unprivileged=True)
    assert dry.returncode == 0, dry.stderr
    assert snapshot(tmp_path) == original
    for path in [*deep, script, unit, link]:
        assert str(path) in dry.stdout
    assert all(line.startswith(("DRY-RUN ", "role=")) for line in dry.stdout.splitlines())

    assert "[differs] boot unit" in run(tmp_path, "report", "--role", role).stdout
    result = run(tmp_path, "install", "--role", role)
    assert result.returncode == 0, result.stderr
    assert "[pass] boot unit" in result.stdout
    assert "disable: 0 | target=1" not in result.stdout
    assert script.read_bytes() == SCRIPT.read_bytes()
    assert script.stat().st_mode & 0o777 == 0o755
    assert unit.read_text() == run(tmp_path, "persist", "--role", role).stdout.split("\n", 1)[1]
    assert link.resolve() == unit
    assert all(path.read_text() == "1\n" for path in deep)
    installed = snapshot(tmp_path)
    script.chmod(0o644)  # same content, wrong mode
    assert run(tmp_path, "install", "--role", role).returncode == 0
    assert script.stat().st_mode & 0o777 == 0o755
    assert snapshot(tmp_path) == installed

    assert run(tmp_path, "uninstall", "--role", role, "--dry-run").returncode == 0
    assert snapshot(tmp_path) == installed
    result = run(tmp_path, "uninstall", "--role", role)
    assert result.returncode == 0, result.stderr
    assert not script.exists() and not unit.exists() and not link.is_symlink()
    assert "Stays: runtime settings" in result.stdout
    boot_files = {str(path.relative_to(tmp_path)) for path in (script, unit, link)}
    assert snapshot(tmp_path) == {k: v for k, v in installed.items() if k not in boot_files}


def test_failed_install_says_so_and_a_second_run_completes_it(tmp_path):
    fixture(tmp_path, "spark")
    blocker = put(tmp_path, "etc/systemd/system/multi-user.target.wants", "not a directory")
    result = run(tmp_path, "install", "--role", "spark")
    assert result.returncode != 0
    assert "The policy is active now, but it is NOT installed for the next boot" in result.stderr
    assert "[differs] boot unit" in run(tmp_path, "report", "--role", "spark").stdout
    blocker.unlink()
    result = run(tmp_path, "install", "--role", "spark")
    assert result.returncode == 0 and result.stderr == ""
    assert "[pass] boot unit" in result.stdout


@pytest.mark.parametrize("root", ["/", "//", "/."])
def test_refuses_the_real_root_as_fixture(root):
    # A dry run, so that even a broken check writes nothing.
    result = run(root, "install", "--role", "spark", "--dry-run")
    assert result.returncode == 2 and result.stdout == ""
    assert "must not be the root directory" in result.stderr


def test_masking_swap_units_never_reloads_systemd(tmp_path):
    # Run the live branch of swap_policy with every host command replaced by a stub.
    etc = tmp_path / "etc"
    (etc / "systemd/system").mkdir(parents=True)
    (etc / "fstab").write_text("")
    stubs = tmp_path / "bin"
    stubs.mkdir()
    log = tmp_path / "systemctl.log"
    for name, body in {"swapon": "", "swapoff": "", "systemd-escape": "",
                       "systemctl": f'echo "$*" >> "{log}"\ncase $1 in list-unit*) echo dev-sda2.swap;; esac'}.items():
        (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
        (stubs / name).chmod(0o755)
    source = SCRIPT.read_text()
    functions = "read_value() {" + source.split("read_value() {", 1)[1].split("\nsysctl_policy() {", 1)[0]
    command = f"set -euo pipefail\nLIVE=1 DRY_RUN=0 ACTION=apply SYSFS=/sys ETC='{etc}'\n{functions}\nswap_policy\n"
    result = subprocess.run(["bash", "-c", command], text=True, capture_output=True, timeout=120,
                            env=dict(minimal_env(), PATH=f"{stubs}:{os.environ['PATH']}"))
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert "--no-reload mask -- dev-sda2.swap" in calls
    assert all(call.startswith(("--no-reload ", "list-unit", "is-enabled ")) for call in calls)


def test_failed_apply_installs_nothing(tmp_path):
    fixture(tmp_path, "spark")
    (tmp_path / "swapon.txt").unlink()
    result = run(tmp_path, "install", "--role", "spark")
    assert result.returncode == 1
    assert "Cannot safely apply swap policy" in result.stderr
    assert not (tmp_path / "usr").exists()
    assert not (tmp_path / "etc/systemd/system/cuteafd-host-tune.service").exists()


@pytest.mark.parametrize("args", [("--role", "invalid"), ("--role",), ("report", "apply"),
                                   ("report", "--dry-run"), ("--unknown",)])
def test_invalid_arguments(tmp_path, args):
    assert run(tmp_path, *args).returncode == 2


QOS = '''DCBX mode: OS controlled
Priority trust state: pcp
Receive buffer size (bytes): 0,459360,0,0,0,0,0,0,max_buffer_size=2039616
PFC configuration:
 priority    0 1 2 3 4 5 6 7
 enabled     0 0 0 0 0 0 0 0
 buffer      1 1 1 1 1 1 1 1
tc: 3 ratelimit: unlimited, tsa: vendor
 priority:  3
tc: 6 ratelimit: unlimited, tsa: vendor
 priority:  6
'''


def fabric_fixture(root):
    import json
    base = 'class/infiniband/rocep1s0f0/ports/1'
    put(root, base + '/state', '4: ACTIVE')
    put(root, base + '/link_layer', 'Ethernet')
    put(root, base + '/gid_attrs/ndevs/3', 'roce0')
    (root / 'class/infiniband/rocep1s0f0/device/net/roce0').mkdir(parents=True)
    put(root, 'class/net/roce0/ip.json', json.dumps([
        {'addr_info': [{'local': '10.55.0.1'}]}]))
    put(root, 'class/net/roce0/mlnx_qos.txt', QOS)
    put(root, 'class/net/roce0/app.json', '{}')
    put(root, 'class/net/roce0/pause.txt', 'Autonegotiate: off\nRX: on\nTX: on')


@pytest.mark.parametrize('role', ['coordinator', 'spark'])
def test_fabric_preview_is_explicit_and_read_only(tmp_path, role):
    fabric_fixture(tmp_path)
    before = snapshot(tmp_path)
    check = run(tmp_path, 'fabric-lossless', 'check', '--role', role)
    assert check.returncode == 0, check.stderr
    assert 'traffic_class=absent' in check.stdout
    preview = run(tmp_path, 'fabric-lossless', 'apply', '--role', role, '--dry-run')
    assert preview.returncode == 0, preview.stderr
    assert 'command mlnx_qos -i roce0 --trust dscp' in preview.stdout
    assert '--pfc 0,0,0,1,0,0,0,0' in preview.stdout
    assert '--prio2buffer 0,0,0,1,0,0,0,0' in preview.stdout
    assert '--dscp2prio=set,26,3' in preview.stdout
    assert '--dscp2prio=set,48,6' in preview.stdout
    assert '--dscp2prio=set,0,0' in preview.stdout
    assert '--dscp2prio=set,24,0' in preview.stdout
    for line in preview.stdout.splitlines():
        assert not ('--trust' in line and '--dscp2prio' in line)
    assert before == snapshot(tmp_path)


def test_fabric_preflight_refuses_conflicts_and_rootless_writes(tmp_path):
    fabric_fixture(tmp_path)
    result = run(tmp_path, 'fabric-lossless', 'apply', '--role', 'spark')
    assert result.returncode != 0
    assert 'requires root' in result.stderr or 'fixture writes are forbidden' in result.stderr
    put(tmp_path, 'class/net/roce0/mlnx_qos.txt', QOS.replace('OS controlled', 'Firmware controlled'))
    before = snapshot(tmp_path)
    result = run(tmp_path, 'fabric-lossless', 'apply', '--role', 'spark', '--dry-run')
    assert result.returncode != 0 and 'OS-controlled' in result.stderr
    assert 'DRY-RUN command' not in result.stdout
    assert before == snapshot(tmp_path)


def test_fabric_rollback_uses_original_state(tmp_path):
    import json
    fabric_fixture(tmp_path)
    saved = {'netdev': 'roce0', 'rdma': ['rocep1s0f0', '1'],
             'buffers': ['1'] * 8, 'sizes': ['0', '459360'] + ['0'] * 6,
             'pfc': ['0'] * 8, 'trust': 'pcp', 'app': {'dscp_prio': [[7, 2]]},
             'pause': {'autoneg': 'off', 'rx': 'on', 'tx': 'on'}}
    put(tmp_path, 'var/lib/cuteafd/fabric-lossless/roce0.json', json.dumps(saved))
    before = snapshot(tmp_path)
    result = run(tmp_path, 'fabric-lossless', 'rollback', '--role', 'spark', '--dry-run')
    assert result.returncode == 0, result.stderr
    assert '--buffer_size 0,459360,0,0,0,0,0,0' in result.stdout
    assert 'dscp-prio 7:2' in result.stdout
    assert '--trust pcp' in result.stdout
    assert before == snapshot(tmp_path)


def fabric_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('fabric_lossless', SCRIPT.with_name('fabric-lossless.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def saved_nic(root, netdev):
    import json
    state = {'netdev': netdev, 'rdma': ['rdma_' + netdev, '1'],
             'buffers': ['1'] * 8, 'sizes': ['0', '459360'] + ['0'] * 6,
             'pfc': ['0'] * 8, 'trust': 'pcp', 'app': {'dscp_prio': [[7, 2]]},
             'pause': {'autoneg': 'off', 'rx': 'on', 'tx': 'on'}}
    put(root, f'class/infiniband/rdma_{netdev}/ports/1/state', '4: ACTIVE')
    (root / f'class/infiniband/rdma_{netdev}/device/net/{netdev}').mkdir(parents=True)
    return put(root, f'var/lib/cuteafd/fabric-lossless/{netdev}.json', json.dumps(state))


def test_fabric_rollback_partial_failure_retry_skips_restored_down_link(tmp_path, monkeypatch):
    module = fabric_module()
    monkeypatch.setattr(module, 'command', lambda *args: pytest.fail('live host command forbidden'))
    first, second = [saved_nic(tmp_path, name) for name in ('roce0', 'roce1')]
    originals = {p.name: p.read_bytes() for p in (first, second)}
    commands = []

    def mutate(*argv):
        commands.append(argv)
        if 'roce1' in argv:
            raise subprocess.CalledProcessError(1, argv)

    with pytest.raises(subprocess.CalledProcessError):
        module.restore_backups(module.rollback_plan(tmp_path, first.parent), mutate, lambda *a: 'mock qos', False)
    assert not first.exists() and second.exists()
    receipt, = first.parent.glob('roce0.restored.*.json')
    assert receipt.read_bytes() == originals[first.name]
    assert second.read_bytes() == originals[second.name]
    put(tmp_path, 'class/infiniband/rdma_roce1/ports/1/state', '1: DOWN')
    commands.clear()
    module.restore_backups(module.rollback_plan(tmp_path, first.parent),
                           lambda *a: commands.append(a), lambda *a: 'mock qos', False)
    assert commands and all('roce0' not in argv for argv in commands)
    assert not second.exists()
    assert module.rollback_plan(tmp_path, first.parent) == []
    receipt2, = first.parent.glob('roce1.restored.*.json')
    assert receipt2.read_bytes() == originals[second.name]


def test_fabric_rollback_down_link_preview_and_empty_noop(tmp_path):
    backup = saved_nic(tmp_path, 'roce0')
    put(tmp_path, 'class/infiniband/rdma_roce0/ports/1/state', '1: DOWN')
    before = snapshot(tmp_path)
    result = run(tmp_path, 'fabric-lossless', 'rollback', '--role', 'spark', '--dry-run')
    assert result.returncode == 0, result.stderr
    assert 'DRY-RUN command mlnx_qos -i roce0' in result.stdout
    assert before == snapshot(tmp_path)
    backup.rename(backup.with_name('roce0.restored.123.json'))
    result = run(tmp_path, 'fabric-lossless', 'rollback', '--role', 'spark', '--dry-run')
    assert result.returncode == 0 and 'nothing to restore' in result.stdout
    assert 'DRY-RUN command' not in result.stdout


@pytest.mark.parametrize('bad', [{'pause': {}}, {'app': []}, {'sizes': ['1']},
                                  {'rdma': ['rdma_roce1', 1]}, {'netdev': '../bad'}])
def test_fabric_rollback_validates_all_backups_before_mutation(tmp_path, bad):
    import json
    saved_nic(tmp_path, 'roce0')
    backup = saved_nic(tmp_path, 'roce1')
    backup.write_text(json.dumps({**json.loads(backup.read_text()), **bad}))
    before = snapshot(tmp_path)
    result = run(tmp_path, 'fabric-lossless', 'rollback', '--role', 'spark', '--dry-run')
    assert result.returncode != 0 and 'malformed backup' in result.stderr
    assert 'DRY-RUN command' not in result.stdout
    assert before == snapshot(tmp_path)
