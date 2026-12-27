#!/usr/bin/env bash
# Host policy by default; fabric-lossless is a separate, explicit operator mode.
set -euo pipefail
shopt -s nullglob

if [[ ${1:-} == fabric-lossless ]]; then
    shift
    exec python3 -I "$(dirname "${BASH_SOURCE[0]}")/fabric-lossless.py" "$@"
fi

COORDINATOR_IDLE_LATENCY_US=50
# Sparks have no idle policy (TJ 2026-12-27, Ask #430). Older versions of this script
# disabled their states from this latency up; apply clears those bits again.
SPARK_CLEAR_IDLE_LATENCY_US=200
SYSFS=$(realpath -m -- "${TUNE_SYSFS_ROOT:-/sys}")
# Every path below hangs off this root: / would be the real host, taken for a fixture.
if [[ -z $SYSFS || $SYSFS == / ]]; then echo 'TUNE_SYSFS_ROOT must not be the root directory.' >&2; exit 2; fi
# A fixture root must never accidentally read the host's /proc or run host probes.
PROCFS=/proc
ETC=/etc
INSTALLED=/usr/local/sbin/cuteafd-host-tune
LIVE=1
if [[ $SYSFS != /sys ]]; then
    PROCFS=$SYSFS/proc
    ETC=$SYSFS/etc
    INSTALLED=$SYSFS$INSTALLED
    LIVE=0
fi
UNIT=$ETC/systemd/system/cuteafd-host-tune.service
UNIT_LINK=$ETC/systemd/system/multi-user.target.wants/cuteafd-host-tune.service
ROLE=
ACTION=report
INSTALL=0
DRY_RUN=0
ACTION_SET=0

usage() {
    echo 'Usage: tune.sh [report|apply|install|uninstall|persist] [--role coordinator|spark] [--dry-run]'
    echo '       tune.sh fabric-lossless tools|apply|reapply|persist|check|rollback --role coordinator|spark [--dry-run]'
    echo 'TUNE_SYSFS_ROOT substitutes /sys; fixtures put proc files under ROOT/proc.'
}

while (($#)); do
    case $1 in
        report|apply|install|uninstall|persist)
            if ((ACTION_SET)); then usage >&2; exit 2; fi
            ACTION=$1; ACTION_SET=1; shift ;;
        --role)
            if (($# < 2)); then usage >&2; exit 2; fi
            ROLE=$2; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -z $ROLE ]]; then
    case $(uname -m) in
        x86_64) ROLE=coordinator ;;
        aarch64|arm64) ROLE=spark ;;
        *) echo 'Unknown architecture; specify --role coordinator|spark.' >&2; exit 2 ;;
    esac
fi
case $ROLE in
    coordinator) IDLE_LATENCY_US=$COORDINATOR_IDLE_LATENCY_US ;;
    spark) IDLE_LATENCY_US= ;;
    *) usage >&2; exit 2 ;;
esac
if ((DRY_RUN)) && [[ $ACTION != @(apply|install|uninstall) ]]; then usage >&2; exit 2; fi

read_value() {
    local value
    if [[ -r $1 ]] && value=$(cat -- "$1" 2>/dev/null); then
        printf '%s' "$value"
    else
        printf 'unknown'
    fi
}

row() {
    local label=$1 current=$2 recommended=$3 marker=unknown
    if [[ $current != unknown && $recommended != unknown && $recommended != 'site policy (read-only)' ]]; then
        marker=differs
        [[ $current != "$recommended" ]] || marker=pass
    fi
    # Keep each observation on one line, including multiline command results.
    current=${current//$'\n'/; }
    recommended=${recommended//$'\n'/; }
    label=${label#devices/system/}
    label=${label#cpu/}
    label=${label/\/cpuidle\//\/}
    recommended=${recommended/'site policy (read-only)'/inspect-only}
    printf '[%s] %s: %s | target=%s\n' "$marker" "$label" "$current" "$recommended"
}

write_value() {
    local file=$1 expected=$2 current
    current=$(read_value "$file")
    [[ $current != "$expected" ]] || return 0
    if ((DRY_RUN)); then
        printf 'DRY-RUN write %s <- %s (was %s)\n' "$file" "$expected" "$current"
    else
        printf 'write %s <- %s (was %s)\n' "$file" "$expected" "$current"
        printf '%s\n' "$expected" > "$file"
    fi
}

setting() {
    local file=$1 expected=$2 current=${3:-}
    if [[ $ACTION == apply ]]; then
        if [[ -z $current || $current != "$expected" ]]; then write_value "$file" "$expected"; fi
    else
        if [[ -z $current ]]; then current=$(read_value "$file"); fi
        row "${file#"$SYSFS"/}" "$current" "$expected"
    fi
}

swap_policy() {
    local active=unknown fstab=unknown units=unknown name status output source installed loaded
    local -a unmasked=() fstab_sources=()
    if ((LIVE)); then
        active=$(timeout 10s swapon --show --noheadings 2>/dev/null) || active=unknown
    else
        active=$(read_value "$SYSFS/swapon.txt")
    fi
    [[ -n $active ]] || active=none
    if [[ -r $ETC/fstab ]]; then
        fstab=$(awk '!/^[[:space:]]*#/ && NF >= 3 && $3 == "swap" {print}' "$ETC/fstab")
        [[ -n $fstab ]] || fstab=none
        mapfile -t fstab_sources < <(awk '!/^[[:space:]]*#/ && NF >= 3 && $3 == "swap" {print $1}' "$ETC/fstab")
    fi
    if ((LIVE)); then
        # Include installed, generated, active, and fstab-derived units.
        if installed=$(timeout 10s systemctl list-unit-files --type=swap --no-legend --no-pager 2>/dev/null) &&
            loaded=$(timeout 10s systemctl list-units --all --type=swap --no-legend --no-pager --plain 2>/dev/null); then
            units=$(printf '%s\n%s\n' "$installed" "$loaded" | awk '$1 ~ /[.]swap$/ {print $1}' | sort -u)
            for source in "${fstab_sources[@]}"; do
                if [[ $source == /* ]]; then
                    name=$(systemd-escape --path --suffix=swap "$source")
                    units+=$'\n'"$name"
                fi
            done
            units=$(printf '%s\n' "$units" | sed '/^$/d' | sort -u)
        fi
    else
        units=$(read_value "$SYSFS/swap-units.txt")
    fi
    if [[ $units != unknown ]]; then
        while read -r name; do
            [[ -n $name ]] || continue
            status=unknown
            if [[ -L $ETC/systemd/system/$name && $(readlink "$ETC/systemd/system/$name") == /dev/null ]]; then
                status=masked
            elif ((LIVE)); then
                output=$(timeout 10s systemctl is-enabled "$name" 2>/dev/null) || true
                if [[ -n $output ]]; then status=$output; fi
            fi
            if [[ $ACTION == report ]]; then row "swap unit $name" "$status" masked; fi
            [[ $status == masked ]] || unmasked+=("$name")
        done <<< "$units"
    fi
    if [[ $ACTION == report ]]; then
        row 'active swap (swapon --show)' "$active" none
        row 'fstab active swap entries' "$fstab" none
        if [[ $units == unknown ]]; then row 'swap units' unknown masked;
        elif [[ -z $units ]]; then row 'swap units' none none; fi
        return
    fi
    if [[ $active == unknown || $fstab == unknown || $units == unknown ]]; then
        echo 'Cannot safely apply swap policy: swap, fstab or systemd inventory unavailable.' >&2
        exit 1
    fi
    if [[ $active != none ]]; then
        if ((DRY_RUN)); then echo 'DRY-RUN command swapoff -a';
        elif ((LIVE)); then echo 'command swapoff -a'; swapoff -a;
        else echo 'Refusing fixture swapoff without --dry-run.' >&2; exit 1; fi
    fi
    if [[ $fstab != none && $fstab != unknown ]]; then
        if ((DRY_RUN)); then
            printf 'DRY-RUN backup %s -> %s.cuteafd.bak (if absent)\n' "$ETC/fstab" "$ETC/fstab"
            printf 'DRY-RUN comment active swap entries in %s: %s\n' "$ETC/fstab" "${fstab//$'\n'/; }"
        else
            if [[ ! -e $ETC/fstab.cuteafd.bak ]]; then
                printf 'backup %s -> %s.cuteafd.bak\n' "$ETC/fstab" "$ETC/fstab"
                cp -p -- "$ETC/fstab" "$ETC/fstab.cuteafd.bak"
            fi
            printf 'comment active swap entries in %s: %s\n' "$ETC/fstab" "${fstab//$'\n'/; }"
            sed -i '/^[[:space:]]*#/! { /^[[:space:]]*[^[:space:]]\+[[:space:]]\+[^[:space:]]\+[[:space:]]\+swap\([[:space:]]\|$\)/s/^/# cuteafd swap disabled: /; }' "$ETC/fstab"
        fi
    fi
    for name in "${unmasked[@]}"; do
        # --no-reload: on raptor a systemd reload cuts running containers off from the GPU.
        if ((DRY_RUN)); then printf 'DRY-RUN command systemctl --no-reload mask -- %s\n' "$name";
        elif ((LIVE)); then printf 'command systemctl --no-reload mask -- %s\n' "$name"; systemctl --no-reload mask -- "$name";
        else echo 'Refusing fixture systemctl without --dry-run.' >&2; exit 1; fi
    done
}

sysctl_policy() {
    local config
    config='# TJ 2026-10-23: background proactive compaction on GB10 unified memory stalls serving.
vm.compaction_proactiveness = 0
vm.zone_reclaim_mode = 0'
    if [[ $ACTION == apply ]]; then
        config_file "$ETC/sysctl.d/90-cuteafd.conf" "$config"
        remove_config_file "$ETC/modules-load.d/90-cuteafd.conf"
    else
        row 'persistent sysctl policy' "$(read_value "$ETC/sysctl.d/90-cuteafd.conf")" "$config"
        if [[ -e $ETC/modules-load.d/90-cuteafd.conf || -L $ETC/modules-load.d/90-cuteafd.conf ]]; then
            row 'obsolete module policy' "$ETC/modules-load.d/90-cuteafd.conf present" absent
        fi
    fi
}

backup_config_file() {
    local file=$1
    if [[ -e $file && ! -e $file.cuteafd.bak ]]; then
        printf 'backup %s -> %s.cuteafd.bak\n' "$file" "$file"
        cp -p -- "$file" "$file.cuteafd.bak"
    fi
}

remove_config_file() {
    local file=$1
    [[ -e $file || -L $file ]] || return 0
    if ((DRY_RUN)); then
        printf 'DRY-RUN backup %s -> %s.cuteafd.bak (if absent)\n' "$file" "$file"
        printf 'DRY-RUN remove config %s\n' "$file"
    else
        backup_config_file "$file"
        printf 'remove config %s\n' "$file"
        rm -- "$file"
    fi
}

config_file() {
    local file=$1 content=$2
    [[ $(read_value "$file") != "$content" ]] || return 0
    if ((DRY_RUN)); then
        printf 'DRY-RUN write config %s <- %s\n' "$file" "${content//$'\n'/; }"
    else
        mkdir -p -- "${file%/*}"
        backup_config_file "$file"
        printf 'write config %s <- %s\n' "$file" "${content//$'\n'/; }"
        printf '%s\n' "$content" > "$file"
    fi
}

probe() {
    local label=$1 output
    shift
    if ((LIVE)) && command -v "$1" >/dev/null 2>&1 &&
        output=$(timeout 10s "$@" 2>&1); then
        output=$(printf '%s\n' "$output" | sed -E 's/[[:blank:]]+/ /g')
        row "$label" "$output" 'site policy (read-only)'
    else
        row "$label" unknown 'site policy (read-only)'
    fi
}

unit_text() {
    # Stable install location; do not embed a transient checkout or fixture root.
    cat <<EOF
[Unit]
Description=cuteafd host tuning ($ROLE)
After=systemd-udev-settle.service ondemand.service
Wants=systemd-udev-settle.service
ConditionFileIsExecutable=/usr/local/sbin/cuteafd-host-tune

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/cuteafd-host-tune apply --role $ROLE
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
}

install_boot_unit() {
    if ((DRY_RUN)); then
        printf 'DRY-RUN install %s -> %s (root, mode 0755)\n' "${BASH_SOURCE[0]}" "$INSTALLED"
    else
        # Printed on any failure below; starting the report at the end drops the trap.
        trap 'echo "The policy is active now, but it is NOT installed for the next boot. Fix the error above and run install again." >&2' EXIT
        printf 'install %s -> %s (root, mode 0755)\n' "${BASH_SOURCE[0]}" "$INSTALLED"
        if [[ -L $INSTALLED ]] || ! cmp -s -- "${BASH_SOURCE[0]}" "$INSTALLED"; then
            install -D -- "${BASH_SOURCE[0]}" "$INSTALLED"
        fi
        # Also when the content was already right.
        if ((LIVE)); then chown root:root -- "$INSTALLED"; fi
        chmod 0755 -- "$INSTALLED"
    fi
    config_file "$UNIT" "$(unit_text)"
    # Same link as `systemctl enable`, which would also reload systemd: on raptor
    # a reload cuts running containers off from the GPU. Boot reads the new unit.
    if ((DRY_RUN)); then
        printf 'DRY-RUN enable at boot %s\n' "$UNIT_LINK"
    else
        printf 'enable at boot %s\n' "$UNIT_LINK"
        mkdir -p -- "${UNIT_LINK%/*}"
        ln -sfn -- ../cuteafd-host-tune.service "$UNIT_LINK"
    fi
}

uninstall_boot_unit() {
    local file
    for file in "$UNIT_LINK" "$UNIT" "$INSTALLED"; do
        [[ -e $file || -L $file ]] || continue
        if ((DRY_RUN)); then printf 'DRY-RUN remove %s\n' "$file";
        else printf 'remove %s\n' "$file"; rm -- "$file"; fi
    done
    echo 'Stays: runtime settings until the next reboot; the sysctl file, fstab changes and masked swap units permanently.'
}

if [[ $ACTION == persist ]]; then
    echo "# The boot unit that 'tune.sh install' writes to /etc/systemd/system/cuteafd-host-tune.service."
    unit_text
    exit 0
fi
# Also query the effective UID: an exported EUID can shadow bash's value.
# Installing into a fixture root needs no privileges.
if [[ $ACTION == apply || ( $ACTION == *install && $LIVE == 1 ) ]] && ((!DRY_RUN)) &&
    { ((EUID != 0)) || [[ $(id -u) != 0 ]]; }; then
    echo "$ACTION requires root (EUID 0); a human must run it. Use --dry-run to preview." >&2
    exit 1
fi
if [[ $ACTION == uninstall ]]; then
    uninstall_boot_unit
    exit 0
fi
if [[ $ACTION == install ]]; then
    if [[ ! -f ${BASH_SOURCE[0]:-} ]]; then echo 'install must run from a script file, not from stdin.' >&2; exit 2; fi
    umask 022
    # Apply first: a host that rejects the policy gets no boot unit.
    ACTION=apply
    INSTALL=1
fi
if [[ $ROLE == coordinator ]]; then
    printf 'role=%s idle_disable_latency_us>=%s mode=%s\n' "$ROLE" "$IDLE_LATENCY_US" "$ACTION"
else
    printf 'role=%s idle states: no policy mode=%s\n' "$ROLE" "$ACTION"
fi

policies=("$SYSFS"/devices/system/cpu/cpufreq/policy*)
if ((${#policies[@]} == 0)); then
    policies=("$SYSFS"/devices/system/cpu/cpu[0-9]*/cpufreq)
fi
if [[ $ACTION == report ]] && ((${#policies[@]} == 0)); then
    row 'CPU governor' unknown performance
    row 'CPU energy_performance_preference' unknown "$(
        if [[ $ROLE == coordinator ]]; then echo performance; else echo 'site policy (read-only)'; fi)"
fi
for policy in "${policies[@]}"; do
    # likely DGX OS default; enforced because we rely on it.
    setting "$policy/scaling_governor" performance
    epp=$policy/energy_performance_preference
    if [[ $ROLE == coordinator ]]; then
        if [[ -e $epp || $ACTION == report ]]; then setting "$epp" performance; fi
    elif [[ $ACTION == report ]]; then
        row "${epp#"$SYSFS"/}" "$(read_value "$epp")" 'site policy (read-only)'
    fi
done

states=("$SYSFS"/devices/system/cpu/cpu[0-9]*/cpuidle/state[0-9]*)
if [[ $ACTION == report ]] && ((${#states[@]} == 0)); then
    row cpuidle unknown "$(
        if [[ $ROLE == coordinator ]]; then echo "disable states with latency >= $IDLE_LATENCY_US us"; else echo 'site policy (read-only)'; fi)"
fi
for state in "${states[@]}"; do
    latency=$(read_value "$state/latency")
    target=unknown
    if [[ $ROLE == spark ]]; then
        target='site policy (read-only)'
        # Only the states the old policy disabled; a disabled shallow state stays disabled.
        if [[ $ACTION == apply && $latency =~ ^[0-9]+$ && $(read_value "$state/disable") == 1 ]] &&
            ((10#$latency >= SPARK_CLEAR_IDLE_LATENCY_US)); then
            write_value "$state/disable" 0
        fi
    elif [[ $latency =~ ^[0-9]+$ ]]; then
        target=0
        if ((10#$latency >= IDLE_LATENCY_US)); then target=1; fi
    fi
    if [[ $ACTION == apply ]]; then
        # Never re-enable a shallow state that an administrator disabled.
        if [[ $target == 1 ]]; then write_value "$state/disable" 1; fi
    else
        row "${state#"$SYSFS"/} name=$(read_value "$state/name") latency_us=$latency usage=$(read_value "$state/usage") disable" \
            "$(read_value "$state/disable")" "$target"
    fi
done

# TJ 2026-10-23, not an OS default (kernel default 20): background proactive
# compaction on GB10 unified memory stalls serving; apply to both roles.
setting "$PROCFS/sys/vm/compaction_proactiveness" 0
# likely DGX OS default; enforced because we rely on it.
setting "$PROCFS/sys/vm/zone_reclaim_mode" 0
for name in enabled defrag; do
    modes=$(read_value "$SYSFS/kernel/mm/transparent_hugepage/$name")
    active=unknown
    if [[ $modes =~ \[([^]]+)\] ]]; then active=${BASH_REMATCH[1]}; fi
    # likely DGX OS default; enforced because we rely on it.
    setting "$SYSFS/kernel/mm/transparent_hugepage/$name" madvise "$active"
done
sysctl_policy
swap_policy
if ((INSTALL)); then
    install_boot_unit
    ((DRY_RUN)) || exec "$INSTALLED" report --role "$ROLE"
fi
[[ $ACTION == report ]] || exit 0
boot=missing
if [[ -x $INSTALLED && -e $UNIT_LINK && $(read_value "$UNIT") == "$(unit_text)" ]]; then boot=installed; fi
row 'boot unit cuteafd-host-tune.service' "$boot" installed
row vm.swappiness "$(read_value "$PROCFS/sys/vm/swappiness")" 'site policy (read-only)'
if ((LIVE)); then
    # Established cluster setting; report only (configure through limits.d).
    row 'memlock (report process, KiB)' "$(ulimit -l)" unlimited
    irqbalance=unknown
    if command -v systemctl >/dev/null 2>&1; then
        irqbalance=$(timeout 10s systemctl is-active irqbalance.service 2>/dev/null) || true
        [[ -n $irqbalance ]] || irqbalance=unknown
    fi
    # Established cluster setting; report only until disabling is qualified per role.
    row irqbalance "$irqbalance" inactive
else
    row memlock unknown unlimited
    row irqbalance unknown inactive
fi

if [[ $ROLE == spark ]]; then
    topology=unknown
    if ((LIVE)); then
        topology=$(LC_ALL=C timeout 10s lscpu -p=CPU,MAXMHZ 2>/dev/null) || topology=unknown
    else
        topology=$(read_value "$SYSFS/lscpu.csv")
    fi
    declare -A cpu_mhz=()
    max_mhz=0
    min_mhz=0
    while IFS=, read -r cpu mhz; do
        if [[ $cpu =~ ^[0-9]+$ && $mhz =~ ^[0-9]+([.][0-9]+)?$ ]]; then
            mhz=${mhz%%.*}
            cpu_mhz[$cpu]=$mhz
            if ((mhz > max_mhz)); then max_mhz=$mhz; fi
            if ((min_mhz == 0 || mhz < min_mhz)); then min_mhz=$mhz; fi
        fi
    done <<< "$topology"
    pcores=()
    ecores=()
    if ((max_mhz > min_mhz && min_mhz > 0)); then
        while read -r cpu; do
            if ((${cpu_mhz[$cpu]} == max_mhz)); then pcores+=("$cpu"); else ecores+=("$cpu"); fi
        done < <(printf '%s\n' "${!cpu_mhz[@]}" | sort -n)
        row 'GB10 cores (derived from MAXMHZ)' "P=${pcores[*]} (${max_mhz}MHz) E=${ecores[*]} (${min_mhz}MHz)" 'site policy (read-only)'
    else
        row 'GB10 P/E cores (MAXMHZ unavailable or uniform)' unknown 'site policy (read-only)'
    fi
    # Report placement only; never change an expert worker's affinity.
    found=0
    if ((LIVE)); then
        for cmdline in "$PROCFS"/[0-9]*/cmdline; do
            command_line=$(tr '\0' ' ' 2>/dev/null < "$cmdline") || continue
            [[ $command_line =~ (^|/|[[:space:]])cuteafd[[:space:]]+expertd(-native)?([[:space:]]|$) ]] || continue
            pid=${cmdline%/cmdline}; pid=${pid##*/}
            found=1
            probe "expertd pid=$pid threads tid/psr/comm" ps -L -p "$pid" -o tid,psr,comm
            hot_tid=unknown; hot_cpu=unknown; hot_pct=-1
            while read -r tid cpu pct; do
                [[ $tid =~ ^[0-9]+$ && $cpu =~ ^[0-9]+$ && $pct =~ ^[0-9]+([.][0-9]+)?$ ]] || continue
                # ps %CPU is lifetime CPU, not an instantaneous utilization sample.
                pct=${pct/./}
                if ((10#$pct > hot_pct)); then hot_pct=$((10#$pct)); hot_tid=$tid; hot_cpu=$cpu; fi
                probe "expertd pid=$pid tid=$tid affinity" taskset -p "$tid"
            done < <(LC_ALL=C ps -L -p "$pid" -o tid=,psr=,pcpu= 2>/dev/null || true)
            placement=unknown
            if [[ $hot_cpu != unknown && ${cpu_mhz[$hot_cpu]:-0} != 0 ]] && ((max_mhz > min_mhz)); then
                placement='P core'
                if ((${cpu_mhz[$hot_cpu]} < max_mhz)); then placement='E core'; fi
            fi
            row "expertd pid=$pid hottest thread (lifetime %CPU) tid=$hot_tid last_cpu=$hot_cpu" "$placement" 'P core'
            probe "expertd pid=$pid limits (check worker memlock too)" cat "$PROCFS/$pid/limits"
        done
    fi
    if ((!found)); then row 'expertd threads' 'not running (or not visible)' 'site policy (read-only)'; fi
fi
probe 'rdma link' rdma link show
ports=("$SYSFS"/class/infiniband/*/ports/*)
if ((${#ports[@]} == 0)); then row 'RoCE port rate' unknown 'site policy (read-only)'; fi
for port in "${ports[@]}"; do
    row "${port#"$SYSFS"/}/rate" "$(read_value "$port/rate")" 'site policy (read-only)'
done

# ndevs is port-specific; device/net also works when GID attributes are hidden.
declare -A netdevs=()
for entry in "$SYSFS"/class/infiniband/*/ports/*/gid_attrs/ndevs/*; do
    netdev=$(read_value "$entry")
    if [[ $netdev != unknown && -n $netdev && $netdev != */* ]]; then netdevs[$netdev]=1; fi
done
for entry in "$SYSFS"/class/infiniband/*/device/net/*; do netdevs[${entry##*/}]=1; done
if ((${#netdevs[@]} == 0)); then row 'RoCE NIC diagnostics' unknown 'site policy (read-only)'; fi
for netdev in "${!netdevs[@]}"; do
    probe "$netdev coalescing" ethtool -c "$netdev"
    probe "$netdev PFC" dcb pfc show dev "$netdev"
    probe "$netdev DCB ETS" dcb ets show dev "$netdev"
    probe "$netdev DCB application priorities" dcb app show dev "$netdev"
    probe "$netdev DCBX" dcb dcbx show dev "$netdev"
    irqs=("$SYSFS/class/net/$netdev/device/msi_irqs/"*)
    if ((${#irqs[@]} == 0)); then row "$netdev IRQ affinity" unknown 'site policy (read-only)'; fi
    # Group equal affinities without hiding any IRQ IDs.
    declare -A affinity_groups=()
    for irq in "${irqs[@]}"; do
        irq=${irq##*/}
        affinity=$(read_value "$PROCFS/irq/$irq/smp_affinity_list")
        affinity_groups[$affinity]+=" $irq"
    done
    for affinity in "${!affinity_groups[@]}"; do
        row "$netdev IRQs${affinity_groups[$affinity]} affinity_list" "$affinity" 'site policy (read-only)'
    done
    unset affinity_groups
done
probe 'GPU performance / clocks-event reasons' nvidia-smi -q -d PERFORMANCE
