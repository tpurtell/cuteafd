# Host tuning

One inventory for host policy: `scripts/host/tune.sh`. Run outside containers.
Auto-detection maps x86-64 to coordinator and ARM64 to Spark; other sites
should pass `--role coordinator|spark` explicitly. ARM64 is not proof of GB10.

## Applied policy

| Setting | Role | Recommended value | Reason |
| --- | --- | --- | --- |
| CPU governor | Both | `performance` | Avoid frequency ramp-up on short host phases. |
| Swap | Both | Off; fstab swap entries commented, swap units masked | Avoid reclaim-to-disk stalls in serving. Leave the backing file intact. |
| THP `enabled` / `defrag` | Both | `madvise` | Keep hugepages opt-in and avoid unsolicited compaction. |
| `vm.zone_reclaim_mode` | Both | `0` | Avoid local-zone reclaim stalls. |
| Energy-performance preference (EPP) | Coordinator, where exposed | `performance` | Prefer responsiveness over energy saving. |
| cpuidle `disable` | Coordinator | `1` when exit `latency >= 50` microseconds | Avoid deep-idle wake latency between waves; retain shallow states. |
| cpuidle `disable` | Spark | None: all idle states stay available | No measured gain from disabling the deep ones, and the Sparks' firmware handles long heat badly (TJ 2026-12-27, Ask #430). |
| `vm.compaction_proactiveness` | Both | `0` | TJ's 2026-10-23 Spark policy, extended to both roles: stop proactive background compaction competing with serving. This does not disable allocation-time compaction. |
| `kernel.perf_event_paranoid` | Coordinator | `1` (`/etc/sysctl.d/91-cuteafd-perf.conf`) | TJ 2026-11-08: lets agents CPU-sample their own processes with nsys (`--sample=process-tree --cpuctxsw=process-tree`) to find host-side stalls. System-wide sampling stays off. Not yet applied by tune.sh. |

The coordinator cutoff is a variable at the top of the script. Selection uses
each state's measured sysfs `latency`, never its name. On raptor this excludes
C2 (100 microseconds), retaining POLL/C1. The script never re-enables a shallow
state an operator deliberately disabled. Governor and EPP apply per cpufreq policy.

**Sparks have no idle policy since 27 December 2026.** Before, the script
disabled LPI-2 (231 microseconds) and LPI-3 (433 microseconds) on GB10, at every
boot since 23 December.
TJ ended that (Ask #430): it had no measured gain, and the Sparks' firmware
handles long heat badly, so idle cores should be able to save power. For hosts
that still have the old bits, `apply` and `install --role spark` set `disable`
back to `0` on states with exit latency of at least 200 microseconds. The script
cannot tell who set a bit, so it also clears one an operator set on such a deep
state. It leaves LPI-0/LPI-1 alone.

**Measured evidence:** [#717](https://github.com/tpurtell/cuteafd/issues/717)
profiles identify per-wave host gaps: V4.1 had 11.8 seconds host-late in a
25.2-second window, with 9.1 seconds in gaps at least 200 microseconds.
Other families show route/exchange waits. These establish latency-sensitive
host work, not that idle exit caused every gap.

**Recommended, not measured speedups:** the idle cutoff is TJ's
2026-10-25 decision, approved without an A/B. It trades idle power for
wake responsiveness. Governor/EPP performance and Spark compaction zero
were already cluster policy; the script enforces them. No throughput gain
is claimed for this host-tuning change.

## Read-only inventory

- CPU: governor/EPP and every CPU's idle-state name, exit latency, disable
  bit and usage counter. `[pass]` matches a recommendation, `[differs]`
  does not, `[unknown]` means unavailable or no universal recommendation.
- THP `enabled`/`defrag` `madvise` and `vm.zone_reclaim_mode=0`: likely
  Spark/DGX OS defaults, already set here; apply enforces them nonetheless.
- Unlimited memlock and inactive irqbalance: established cluster settings,
  not assumed universal OS defaults; report only. Memlock is the report process's limit;
  a running expert worker's limits are also shown. Service/container limits
  can differ from an interactive shell. For a human-installed
  `/etc/security/limits.d/90-cuteafd.conf`, use `* - memlock unlimited`
  (add `root - memlock unlimited` if needed); systemd services need
  `LimitMEMLOCK=infinity`, containers `--ulimit memlock=-1:-1`. New login or
  service restart is required. Review IRQ placement before disabling an
  active irqbalance service; the script does not stop it.
- RoCE netdev IRQ CPU lists and `ethtool -c` coalescing: report only.
  Affinities are grouped by identical CPU list, retaining every IRQ ID.
  Choose IRQ/NUMA placement and coalescing against the site's topology and
  traffic; this script does not set them.
- `rdma link` and each RDMA port's sysfs `rate`: negotiated rates, not
  assumed hardware maxima. Check the actual rails before interpreting runs.
- PFC and DCB ETS/application/DCBX state via `dcb`: report only. Missing
  tools, unsupported drivers or insufficient privileges yield unknown.
  No generic PFC/DCB/ECN recommendation; coordinate with the fabric owner.
- `nvidia-smi -q -d PERFORMANCE`: GPU clocks-event reasons, read-only.
  GPU power is gpu-powerd's job on our cluster. Never change GPU limits or
  clocks or NIC firmware with this script. Ordinary report/apply never changes
  the fabric; only the explicit operator mode below prepares PFC policy.

## GB10 core placement

GB10 has 10 Cortex-X925 performance cores (3.9 GHz) and 10 Cortex-A725
efficiency cores (about 2.8 GHz; ostrich reports 2808 MHz). Report derives the P/E sets from `lscpu`
`MAXMHZ`, never fixed CPU ranges. Missing or uniform frequencies yield
unknown. Recommend pinning the Spark expert worker to the reported P
cores; do not copy another machine's CPU IDs. The
[NVIDIA discussion](https://forums.developer.nvidia.com/t/fine-tune-kernel-level/372645)
is guidance, not a cuteafd performance measurement.

For a visible `cuteafd expertd`, report lists thread IDs, last CPUs and
`taskset -p` masks. It labels the highest lifetime-%CPU thread's placement
P/E/unknown. This is a snapshot heuristic, not proof of which thread is
currently hot or where it spends all its time. Pinning is a recommendation
only; this PR does not change launcher affinity.

## Considered and not applied

- `nohz_full`/`rcu_nocbs`/`isolcpus`: reduce tick/RCU-callback jitter on
  dedicated cores, but require boot parameters/reboot, one hot task per
  core, and can slightly slow syscalls. Try P-core placement first; use
  only if a profile shows tick jitter on a spinning hot thread. Device-side
  decode exchange removes most engine-thread spinning.
- `processor.max_cstate=1`: needs a reboot; use the latency-selected sysfs
  idle policy instead.
- NCCL: not used by design; serving uses our verbs/P2P collectives.

## GB10 memory

CUDA allocations reclaim page cache. Size from `/proc/meminfo`'s
`MemAvailable`, not `MemFree` or `nvidia-smi`'s unavailable GB10 memory
reading. Never drop caches. Keep headroom and bound simultaneous CUDA
context creation: [#730](https://github.com/tpurtell/cuteafd/issues/730)
records context-creation OOMs despite high MemAvailable; reclaimable bytes
are not a guarantee that parallel contexts can allocate immediately.

## TCP policy (both roles)

Cuteafd does not prescribe TCP congestion control, qdiscs, socket-buffer
limits or listen/backlog limits. Serving exchange uses RDMA verbs, and no
HTTP/gateway code requires the former enlarged buffers or queues. SparkNest
chooses CUBIC per socket. Apply rewrites `/etc/sysctl.d/90-cuteafd.conf` with
only the VM policy and removes a stale `/etc/modules-load.d/90-cuteafd.conf`.
Existing files get a one-time `.cuteafd.bak` backup before replacement or
removal; existing backups are never overwritten:

```ini
# TJ 2026-10-23: background proactive compaction on GB10 unified memory stalls serving.
vm.compaction_proactiveness = 0
vm.zone_reclaim_mode = 0
```

Removing persistent TCP settings does not reset their live values. A human
operator can restore the distro congestion-control/qdisc policy as root:

```bash
sysctl -w net.ipv4.tcp_congestion_control=cubic net.core.default_qdisc=fq_codel
tc qdisc replace dev <LAN NIC> root fq_codel
```

Substitute the actual LAN interface. Changing `default_qdisc` alone does not
replace an existing interface's qdisc. Restore any former buffer/backlog
overrides from the site's distro configuration or reboot after removing
them; simply reloading sysctls does not reset omitted keys. The script never
sets CUBIC or fq_codel, runs `tc`, or unloads a module in active use.

## Swap policy

Report checks `swapon --show`, active swap lines in `/etc/fstab`, and
installed/generated/loaded swap-unit masks. Apply runs `swapoff -a` only
when needed, backs up fstab once to `/etc/fstab.cuteafd.bak`, comments active
swap entries, and masks discovered swap units. It never deletes backing
files or uses force to overwrite a local unit. A conflicting local swap
unit must be reviewed by the human. Fstab must be readable and systemd
inventory available; unknown inventory refuses swap apply. Swapoff may
need substantial memory headroom: review report and available RAM first.
Apply with serving stopped. Units are masked with `--no-reload`, because a systemd
reload can invalidate running GPU containers on our cluster.

On raptor/ostrich/kakapo, `/swap.img` is commented in fstab,
`swap.img.swap` is masked and no swap is active. Ostrich still has its
16 GB `/swap.img`; an operator may remove it after confirming swap is off.
`vm.swappiness` is reported for context but never set: it is irrelevant
once swap is disabled. Disable any external zram/swap generator separately
if it recreates units after boot. No swap file is deleted by this script.

## Run and persist

```bash
scripts/host/tune.sh report --role coordinator
scripts/host/tune.sh install --role coordinator --dry-run
# After reviewing the proposed writes, one root command per machine:
agent-sudo --agent-context "Apply the CuteAFD host policy now and at every boot" \
  scripts/host/tune.sh install --role coordinator
```

Use `--role spark` on GB10, where `tune.sh` has to be copied to the machine
first (it runs from a file, not from stdin). Default action is `report`; no root
needed. `apply`, `install` and `uninstall` refuse non-root callers; `--dry-run` is
an unprivileged preview that prints only proposed writes and changes nothing.
Values already correct are skipped. Writes fail visibly rather than claiming
success when the kernel rejects them.

- `apply` sets the whole policy table above except `perf_event_paranoid`. Idle-state
  `disable`, governor and EPP reset on reboot; the sysctl file and the swap changes
  stay.
- `install` runs `apply`, copies the script to `/usr/local/sbin/cuteafd-host-tune`
  (root, 0755), writes and enables `/etc/systemd/system/cuteafd-host-tune.service`,
  and prints the report. If `apply` fails, nothing is installed. If a later step
  fails, it says that the policy is active but not installed for the next boot;
  running it again completes it. Neither action reloads systemd, because a reload
  on raptor cuts running containers off from the GPU; the unit is read at the next
  boot. Run it again after changing the script.
- `uninstall` only removes the script, the unit and its boot link. Runtime settings
  (idle states, governor and so on) stay until the next reboot; the sysctl file,
  fstab changes and masked swap units stay for good.
- `persist` only prints the unit.

Apply only in a gap between timed runs. `report` says whether the boot unit is
installed: the first rollout (October 2026) was lost at a reboot because it was not.
This is a boot oneshot, not a watchdog: CPU hotplug or later policy changes may
require reapplying.

On raptor, `power-profiles-daemon` does not start at boot, but any client that asks
for it over D-Bus (even `powerprofilesctl get`) starts it, and it then applies its
saved profile over the governor and EPP. It never touches idle states. The saved
profile is `performance`, which sets the same values as this policy; selecting
another profile would override the policy until the next `apply`. To inspect, read
`/sys/devices/system/cpu/cpufreq` instead.

Tests use `TUNE_SYSFS_ROOT=PATH`: sysfs files live under PATH, proc files
under PATH/proc, and external hardware probes are suppressed. Do not set
this fixture override for real host tuning.

## Lossless RoCE and results

A lossless RoCE class maps the engine's DSCP marking to a dedicated switch
priority, with Priority Flow Control (PFC) enabled for that priority on the
switch and NICs. PFC pauses that class under pressure instead of dropping its
packets. It reduces retransmits and their goodput cost, not numerical errors:
**cuteafd works correctly without lossless RoCE and results remain valid**.

Consider it when retransmits exceed about 0.5% of packets under sustained load
(at least 2 GB moved per measured port). Go-back-N resends recover the data but
may lower throughput. Check cabling and link errors too. Pause counts alone do
not establish a pause storm. With switch ECN on, ECN marks and CNPs under load are
normal congestion signalling, not errors; judge health by retransmits and sequence errors.
See [#759](https://github.com/tpurtell/cuteafd/pull/759) for this cluster's
DSCP 26 / priority 3 switch and NIC configuration and measured evidence.

## Kernel logs on headless Sparks

A Spark that boots from USB, with no BMC or serial console, leaves no evidence of a hard
lockup unless its logs leave the box first. JigglypAI's recipe on
[#948](https://github.com/tpurtell/cuteafd/issues/948#issuecomment-6605321994)
combines three sinks: persistent journald bind-mounted onto NVMe, netconsole over UDP
with a pinned receiver MAC, and a 1 s host-state sampler. It also covers running the
container log driver as non-blocking `json-file`, so a journald stall on a slow root
cannot freeze the engine's stdout.

## MikroTik CRS8xx lossless RoCE

Applied on this cluster (PFC since 2026-10-25, TC3 ECN since 2026-11-04). Stop all
serving before changing the fabric. The rollback baseline is TJ's 2026-10-25
post-06:54Z configuration: all eight queues have `ecn=no wred=no`. Never turn on WRED.
The rollback was generated from a fresh read-only verbose QoS export, not
inferred defaults. It restores every exported field and removes only our named
profiles/maps. Do not import over unrelated subsequent QoS changes.

[RouterOS QoS / CRS8xx RoCE guidance](https://manual.mikrotik.com/docs/bridging-and-switching/quality-of-service/):
DSCP 26 -> TC3 / PFC3, DSCP 48 CNP -> existing strict-priority TC6. Explicit
DSCP-only maps (`automap=no`) avoid also promoting unrelated PCP-tagged traffic.
The seven ports trust keep/keep (L3 precedence); unmatched traffic, including
ordinary SparkNest/TCP, retains default lossy TC1. Classification is by marking,
not application: TCP explicitly marked DSCP26 would also enter TC3. Leave its
DSCP at the default. PFC is rx/tx on TC3 only. Queue3 egress rates match the
observed wire speeds (required to interpret received pause time); check them
again before import. RouterOS >=7.23 automatically sizes lossless/shared
buffers; do not copy legacy `use-shared-buffers` settings into this export.

TC3 also runs **ECN** (`ecn=yes wred=no`). The engine's GRH byte 106 sets ECT(0),
and mlx5 DCQCN (on by default) also sends RoCE data as ECT, so the switch marks
congested TC3 packets, receivers send CNPs (DSCP 48, strict TC6) and senders back
off before PFC has to pause. (The A/B below ran with byte 104, ECN bits 00: DCQCN
alone produced the marks.) SparkNest's class 2 (`pfc-2-3` lossless) runs ECN on
queue 2 the same way; its policy belongs to SparkNest. WRED stays off everywhere.

Muse max card A/B (2× RTX + 6 Sparks, sealed slot, one launch per arm, 2026-11-04),
q3 ECN off → on: readiness 57.23 → 55.49 s, 8K prefill 3,314 → 3,292 tok/s,
C1 54.35 → 51.93, C4 87.34 → 90.76, C8 114.47 → 106.93, C16 129.22 → 130.71 tok/s
(decode deltas inside the card's single-launch spread; C1 ranged 48.9–55.9 within the
off arm), KL/top-1 identical, 0 retransmits both arms. Off: every ECN/CNP counter 0.
On: raptor marked 101.9M packets and sent 2.38M CNPs (87% in the many-to-one
shared-prefix phase), Sparks handled ~400K CNPs each, 0 ignored CNPs, 0 slow
restarts, 0 sequence errors.
PFC prevents avoidable congestion loss only when every hop and endpoint agrees;
it adds no sink capacity and can introduce head-of-line blocking or pause storms.
No losslessness or speedup is claimed before counters and warmed runs prove it.

Read-only LLDP/MAC mapping (2026-10-25): `dd-1-1=moa`, `dd-1-5=rhea`,
`dd-2-1=raptor`, `dd-3-1=ostrich`, `dd-3-5=emu`, `dd-4-1=kiwi`,
`dd-4-5=dodo` (all names start `qsfp56-`). Raptor is 400G; Sparks are 100G.
Both active Spark NIC rails appear behind each host's one switch breakout.

### Apply and check (TJ only)

Use a write-capable switch login in place of `SWITCH_ADMIN`; `agent` is read-only.
Upload both reviewed files first. RouterOS 7.24.5 supports import dry-run; inspect
its output before the real import. These commands are instructions, not run by
agents:

```bash
cd /home/tj/Developer/cute-worktrees/cuteafd-fabric-lossless
scp scripts/fabric/mikrotik-crs8xx-roce-{lossless,rollback}.rsc SWITCH_ADMIN@switch.200gb:
ssh SWITCH_ADMIN@switch.200gb '/import file-name=mikrotik-crs8xx-roce-lossless.rsc verbose=yes dry-run=yes'
ssh SWITCH_ADMIN@switch.200gb '/import file-name=mikrotik-crs8xx-roce-lossless.rsc verbose=yes'
```

NIC prerequisites: `mlnx_qos`, `iproute2` (`dcb`), Python3 and ethtool. `apply`
installs `mlnx_qos` when missing; `fabric-lossless tools` does only that step. It
verifies NVIDIA's DOCA signing key (fingerprint `70454E6B…41B9CC50`), adds the
pinned DOCA 3.5.0 apt repo for this distro/arch, and pins it so only
`mlnx-tools` installs from it (DOCA's rdma-core never replaces the distro's).
Sparks already ship `nvidia-mlnx-tools`, so it is a no-op there. Run outside containers. On raptor use `--role coordinator`; on each
of ostrich/dodo/emu/kiwi/rhea/moa/kakapo/cassowary use `--role spark`. Stage both host files in the
same directory on each Spark before invoking tune.sh:

```bash
scripts/host/tune.sh fabric-lossless check --role coordinator
scripts/host/tune.sh fabric-lossless apply --role coordinator --dry-run
agent-sudo --agent-context "Apply reviewed lossless RoCE NIC policy" scripts/host/tune.sh fabric-lossless apply --role coordinator
for host in ostrich dodo emu kiwi rhea moa kakapo cassowary; do
  ssh "$host" 'mkdir -p /home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless'
  scp scripts/host/{tune.sh,fabric-lossless.py} "$host":/home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless/
  ssh "$host" '/home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless/tune.sh fabric-lossless apply --role spark --dry-run'
  ssh -t "$host" 'agent-sudo --agent-context "Apply reviewed lossless RoCE NIC policy" /home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless/tune.sh fabric-lossless apply --role spark'
  ssh "$host" '/home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless/tune.sh fabric-lossless check --role spark'
done
scripts/host/tune.sh fabric-lossless check --role coordinator
```

Mode preflights all active Ethernet RDMA ports with 10.55.0.x/10.55.1.x GIDs/netdev
addresses. It requires OS-controlled DCBX, no pre-existing PFC, and independent
TC3/TC6. It snapshots trust, PFC, DSCP APP mappings, buffer sizes/mapping and global
pause to `/var/lib/cuteafd/fabric-lossless/NETDEV.json` **before** the first write.
Existing backups refuse another apply. No sudo or implicit DCBX changes inside
scripts. `check` and `--dry-run` never write. A partial failure stops visibly;
roll back from the retained backups before trying again.

NIC changes: global pause off (observed on raptor and ostrich), DSCP trust,
DSCP26 -> priority3, DSCP48 -> priority6, all other DSCPs -> priority0; PFC only
priority3. Existing receive headroom is split equally into lossy buffer0 and
lossless buffer1, with priority3 alone in buffer1. The mlx5 driver computes
speed/MTU/cable XOFF and rejects insufficient headroom; no guessed thresholds or
shared-memory expansion. Verify headroom/pause counts before loading models.

### Persist across reboot (TJ only)

On fabrics running SparkNest's QoS, SparkNest owns the NIC policy; cuteafd's
`apply` and `reapply` refuse its backed-up NICs, while `check` accepts the extra
lossless class 2 and reports the owner. The boot unit below is for deployments
without SparkNest-managed QoS.

Raptor's 2026-10-31 reboot silently reset its NIC policy. After the first reviewed
`apply`, install the script and enable the boot unit below; `persist` only prints
instructions and a unit, installing nothing. Run the privileged commands as root
on each host (schedule daemon-reload outside GPU runs):

```bash
# Coordinator: stage the unit from the reviewed checkout, then install as root.
scripts/host/tune.sh fabric-lossless persist --role coordinator > fabric-lossless.service
install -d -o root -g root -m 0755 /usr/local/lib/cuteafd
install -o root -g root -m 0755 scripts/host/fabric-lossless.py /usr/local/lib/cuteafd/fabric-lossless.py
install -o root -g root -m 0644 fabric-lossless.service /etc/systemd/system/cuteafd-fabric-lossless.service
systemctl daemon-reload && systemctl enable --now cuteafd-fabric-lossless.service
```

For each Spark, stage the script and a `--role spark` unit, then run the same
install commands as root there (use the staged paths):

```bash
scripts/host/tune.sh fabric-lossless persist --role spark > fabric-lossless.service
for host in ostrich dodo emu kiwi rhea moa kakapo cassowary; do
  scp scripts/host/fabric-lossless.py fabric-lossless.service "$host":/home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless/
done
# On each Spark, as root:
cd /home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless
install -d -o root -g root -m 0755 /usr/local/lib/cuteafd
install -o root -g root -m 0755 fabric-lossless.py /usr/local/lib/cuteafd/fabric-lossless.py
install -o root -g root -m 0644 fabric-lossless.service /etc/systemd/system/cuteafd-fabric-lossless.service
systemctl daemon-reload && systemctl enable --now cuteafd-fabric-lossless.service
```

The root unit runs only the root-owned installed copy, never code under `/home`.
`reapply` waits up to 60 s for the saved fabric ports and addresses. It requires
pending original-state backups, does nothing if already applied, and reapplies
only from the exact saved original state, without changing backups. Unknown
states refuse with a per-field diff for operator review. Manual NIC-reset recovery
uses `fabric-lossless reapply --role ROLE` too; unprivileged `--dry-run` reports
permission denied if the root-only backups cannot be read, never guesses.
Verify after boot with `scripts/host/tune.sh fabric-lossless check --role coordinator`
(or `--role spark` on a Spark); the installed script also accepts `check --role ROLE`.
Before deliberate rollback, disable this unit so a later boot cannot reapply.

### Traffic marking and verification

The engine always marks its RoCE QPs DSCP 26, ECN ECT(0) (GRH traffic class 106), with SL 3,
the byte's class selector, so priority-3 PFC also stops transmit QPs; startup
fabric logs show `rdma_tc=106 dscp=26`. There is no launch key: an untuned fabric
ignores the mark (switch trust `ignore`, NIC trust `pcp` on an untagged link),
so the same run commands work whether or not the fabric is tuned.

Do **not** set a global sysfs default: `/sys/class/infiniband/DEV/tc/1/traffic_class`
is absent on raptor's mlx5_0 and every actual ostrich RDMA device (`rocep1s0f0`,
`roceP2p1s0f0`, etc.), not merely empty. This is a vendor-driver facility, not
portable RDMA-CM behavior. Our QPs use ibv_modify_qp directly, not RDMA-CM;
upstream mlx5's `mlx5_set_path` copies GRH `traffic_class` to DSCP and SL to
`eth_prio`. Therefore a CM-only default cannot cover these QPs. A global vendor
override would also mark unrelated RDMA users such as SparkNest, violating isolation.

For each bounded benchmark window, save raw counters without resetting them:
`bash scripts/fabric/snapshot.sh > BEFORE.txt` and again to `AFTER.txt`. The script
uses the read-only switch login, captures per-queue drops and Ethernet pause
counters, plus per-host RDMA retransmit/OOS/sequence and NIC priority statistics.
Snapshots are sequential, not simultaneous; keep the fabric otherwise idle and
interpret deltas, not lifetime counts. Missing/permission-denied counters invalidate
that metric; they are not zero. The PR body holds the post-application matrix and
stop bars from [#733](https://github.com/tpurtell/cuteafd/pull/733).

### Roll back (TJ only)

Stop serving. Import the reviewed switch rollback, then restore each host's
captured NIC state. It restores the captured baseline, so every switch queue's
ECN/WRED ends up off (including SparkNest's queue 2; tell SparkNest first).

```bash
ssh SWITCH_ADMIN@switch.200gb '/import file-name=mikrotik-crs8xx-roce-rollback.rsc verbose=yes'
agent-sudo --agent-context "Restore captured RoCE NIC policy" scripts/host/tune.sh fabric-lossless rollback --role coordinator
for host in ostrich dodo emu kiwi rhea moa kakapo cassowary; do
  ssh -t "$host" 'agent-sudo --agent-context "Restore captured RoCE NIC policy" /home/tj/Developer/cuteafd/peerswarm.state/caches/fabric-lossless/tune.sh fabric-lossless rollback --role spark'
done
```

NIC rollback deletes a backup only after all its restore commands succeed; retain
backup copies with the run receipt. It restores the *captured* global pause state
(including today's on/on), not a guessed default. Check switch export and every
host after rollback; do not resume serving on a partial restore.

---

## Zero-Reboot Wedged-GPU Recovery (PCIe FLR + NVIDIA Driver Reload)

When an interrupted `compute-sanitizer` run or a deadlocked CUDA kernel leaves an
RTX GPU stuck at 100% utilization / ~130–145 W / P0 with zero compute processes
(`nvidia-smi --query-compute-apps` empty), `nvidia-smi --gpu-reset -i <idx>` works
only on secondary GPUs. On a `boot_vga=1` primary GPU (`Display Active: Enabled`
via `fbcon` even on a headless host), `nvidia-smi --gpu-reset` exits 3 with
`GPU Reset couldn't run because GPU <bus_id> is the primary GPU`.

You can recover one or both GPUs live without rebooting once no CUDA jobs hold
any GPU on the host (hold/fence all local GPU leases first so nothing launches
mid-reset).

### 1. Verify zero CUDA clients and record PCI bus IDs

```bash
nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,memory.used,power.draw,pstate --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
docker ps --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}'
```

Confirm zero GPU processes and zero GPU-attached containers remain, and check
that each wedged GPU supports PCIe FLR (`cat /sys/bus/pci/devices/<bus_id>/reset_method`
includes `flr`). Note the exact PCI bus IDs (e.g. `0000:11:00.0`, `0000:e1:00.0`).

### 2. Stop GPU management services

Stop every daemon holding `/dev/nvidia*` or NVML handles so module refcounts drop
to zero (adjust the list to the services active on the host):

```bash
agent-sudo --agent-context "Stop GPU services before unloading nvidia modules for wedged-GPU reset" \
  systemctl stop nvidia-persistenced.service gpu-fan-curve.service gpu-powerd.service gpu-powerd-ws.service gpu-powerd-webui.service
```

Verify zero external module holders remain before unloading:

```bash
lsmod | grep -i nvidia
# Expected: nvidia_uvm 0, nvidia_drm 0, nvidia_modeset 1 (nvidia_drm only), nvidia 2 (nvidia_uvm,nvidia_modeset only)
lsof /dev/nvidia* 2>/dev/null || true
```

If `nvidia_drm` still has a non-zero refcount due to `fbcon` on a headless host,
unbind the framebuffer console first:

```bash
printf '0\n' | agent-sudo --agent-context "Unbind vtcon1 framebuffer console before unloading nvidia_drm" \
  tee /sys/class/vtconsole/vtcon1/bind
```

### 3. Unload NVIDIA kernel modules

```bash
agent-sudo --agent-context "Unload nvidia kernel modules (0 open holders) before PCIe FLR reset" \
  modprobe -r nvidia_uvm nvidia_drm nvidia_modeset nvidia
```

Confirm `lsmod | grep -i nvidia` prints nothing.

### 4. Trigger hardware PCIe FLR on the wedged GPU(s)

With `nvidia` unloaded, write `1` to each wedged GPU's sysfs `reset` file (single
non-shell command via `tee`; avoids PCI bus renumbering):

```bash
printf '1\n' | agent-sudo --agent-context "Trigger hardware PCIe FLR reset on unbound wedged GPU(s)" \
  tee /sys/bus/pci/devices/<bus_id_0>/reset /sys/bus/pci/devices/<bus_id_1>/reset
```

*(Fallback only if FLR fails or a card fell off the bus: write `1` to
`/sys/bus/pci/devices/<bus_id>/remove` and its `.1` audio function, then write `1`
to `/sys/bus/pci/rescan` while the driver is still unloaded.)*

### 5. Reload NVIDIA kernel modules and restart GPU services

```bash
agent-sudo --agent-context "Reload nvidia kernel modules after PCIe FLR reset" \
  modprobe -a nvidia nvidia_uvm nvidia_modeset nvidia_drm
agent-sudo --agent-context "Restart GPU services after verified dual-GPU reset" \
  systemctl start nvidia-persistenced.service gpu-fan-curve.service gpu-powerd.service gpu-powerd-ws.service gpu-powerd-webui.service
```

### 6. Verify idle state and real CUDA execution before unfencing leases

```bash
systemctl is-active nvidia-persistenced.service gpu-fan-curve.service gpu-powerd.service gpu-powerd-ws.service gpu-powerd-webui.service
nvidia-smi --query-gpu=index,pci.bus_id,utilization.gpu,memory.used,power.draw,power.limit,temperature.gpu,pstate,clocks_event_reasons.active --format=csv
python3 - <<'EOF'
import ctypes
cuda = ctypes.CDLL("libcuda.so.1")
assert cuda.cuInit(0) == 0
cnt = ctypes.c_int(0)
assert cuda.cuDeviceGetCount(ctypes.byref(cnt)) == 0
for i in range(cnt.value):
    dev, ctx, ptr = ctypes.c_int(0), ctypes.c_void_p(), ctypes.c_ulonglong(0)
    assert cuda.cuDeviceGet(ctypes.byref(dev), i) == 0
    assert cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
    assert cuda.cuMemAlloc_v2(ctypes.byref(ptr), 4096) == 0
    assert cuda.cuMemsetD32_v2(ptr, 0x12345678, 1024) == 0
    assert cuda.cuCtxSynchronize() == 0
    assert cuda.cuMemFree_v2(ptr) == 0
    assert cuda.cuCtxDestroy_v2(ctx) == 0
    print(f"GPU {i}: CUDA context + alloc + memset + sync PASS")
EOF
```

Only after every GPU reports `0 %` utilization, idle power (`P8`), `0x0` throttle
reasons, active services, and passes the real CUDA context/alloc/sync check,
release the fenced hardware leases.
