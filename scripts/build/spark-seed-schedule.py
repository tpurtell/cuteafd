#!/usr/bin/env python3
"""Validate and resolve counted `sparks:1` --prefer / --pool-allow scheduling options.

Contract (#1719 RFC §§2.2, 2.4, 5, 6):
- `build.sh` defaults to `--prefer kakapo,cassowary` on `sparks:1` without
  restricting the candidate pool unless `--spark-hosts`, `--seed` /
  `CUTEAFD_RELEASE_SEED_HOST`, or `CUTEAFD_RELEASE_SPARK_POOL_ALLOW` is set.
- Hard allowlist constraints (`--spark-hosts`, `--seed`,
  `CUTEAFD_RELEASE_SPARK_POOL_ALLOW`) intersect fail-closed: any unknown Spark
  pool member or empty intersection exits 2 before touching Docker/SSH/locks.
- Default `--prefer` (`kakapo,cassowary`) is filtered to the effective allowlist
  (and omitted when only one candidate remains); an explicit
  `CUTEAFD_RELEASE_SPARK_PREFER` fails closed if malformed, unknown, or outside
  the active `--pool-allow` subset (explicit empty `""` disables `--prefer`).
- `wip.sh` keeps its default `sparks:1` order unchanged unless opted in via
  `CUTEAFD_WIP_SPARK_PREFER`, which is strictly validated against
  `[resources.pools.sparks].members`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tomllib

DEFAULT_SPARKS_POOL_MEMBERS: tuple[str, ...] = (
    "moa",
    "rhea",
    "kiwi",
    "emu",
    "dodo",
    "ostrich",
    "kakapo",
    "cassowary",
)
DEFAULT_RELEASE_PREFER: tuple[str, ...] = ("kakapo", "cassowary")
_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def load_sparks_pool_members(peerswarm_toml: Path | None) -> list[str]:
    """Load `[resources.pools.sparks].members` strictly from peerswarm.toml.

    Falls back to `DEFAULT_SPARKS_POOL_MEMBERS` only when `peerswarm_toml` is
    None or absent (synthetic isolated unit-test environments). Raises
    ValueError fail-closed on unreadable/malformed TOML or missing/non-allocatable
    `sparks` pool.
    """
    if peerswarm_toml is None or not peerswarm_toml.is_file():
        return list(DEFAULT_SPARKS_POOL_MEMBERS)
    try:
        cfg = tomllib.loads(peerswarm_toml.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"invalid peerswarm.toml at {peerswarm_toml}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"invalid peerswarm.toml at {peerswarm_toml}: root must be a table")
    resources = cfg.get("resources")
    pools = resources.get("pools") if isinstance(resources, dict) else None
    sparks_pool = pools.get("sparks") if isinstance(pools, dict) else None
    if not isinstance(sparks_pool, dict) or sparks_pool.get("allocatable") is not True:
        raise ValueError(
            f"peerswarm.toml at {peerswarm_toml} must define allocatable [resources.pools.sparks]"
        )
    raw_members = sparks_pool.get("members")
    if (
        not isinstance(raw_members, list)
        or not raw_members
        or not all(isinstance(m, str) and m.strip() for m in raw_members)
    ):
        raise ValueError(
            f"peerswarm.toml at {peerswarm_toml} has invalid [resources.pools.sparks].members"
        )
    out: list[str] = []
    seen: set[str] = set()
    for m in raw_members:
        tok = m.strip()
        if not _HOST_RE.fullmatch(tok):
            raise ValueError(
                f"peerswarm.toml at {peerswarm_toml} has invalid sparks pool member {tok!r}"
            )
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def parse_pool_member_csv(raw: str, *, label: str, pool_members: list[str]) -> list[str]:
    """Parse a comma-separated list of Spark pool members, preserving order and deduplicating."""
    pool_set = set(pool_members)
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"malformed {label} {raw!r}: empty member name")
        if not _HOST_RE.fullmatch(tok):
            raise ValueError(f"malformed {label} {raw!r}: invalid host name {tok!r}")
        if tok not in pool_set:
            raise ValueError(
                f"{label}: unknown Spark pool member {tok!r} "
                f"(valid sparks pool members: {', '.join(pool_members)})"
            )
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    if not out:
        raise ValueError(f"malformed {label} {raw!r}: must list at least one member")
    return out


def resolve_release_schedule(
    *,
    peerswarm_toml: Path | None,
    spark_hosts_constrained: bool = False,
    release_build_hosts_csv: str = "",
    seed_override: str = "",
    pool_allow_env: str = "",
    prefer_is_set: bool = False,
    prefer_raw: str = "",
    default_prefer_csv: str = ",".join(DEFAULT_RELEASE_PREFER),
) -> tuple[list[str], list[str] | None]:
    """Resolve `(prefer_members, pool_allow_members)` for `build.sh`'s `sparks:1` hold.

    Returns:
      - `prefer_members`: ordered list for `--prefer` (empty means omit `--prefer`)
      - `pool_allow_members`: ordered list for `--pool-allow sparks=...`, or `None`
        when unconstrained across the whole `sparks` pool.
    """
    pool_members = load_sparks_pool_members(peerswarm_toml)
    pool_set = set(pool_members)

    allow_list: list[str] | None = None
    constraint_notes: list[str] = []

    def _intersect(members: list[str], source: str) -> None:
        nonlocal allow_list
        constraint_notes.append(f"{source}={','.join(members)}")
        if allow_list is None:
            allow_list = list(members)
            return
        mset = set(members)
        inter = [h for h in allow_list if h in mset]
        if not inter:
            raise ValueError(
                "empty eligible Spark seed intersection across constraints "
                f"({'; '.join(constraint_notes)})"
            )
        allow_list = inter

    if spark_hosts_constrained:
        sh_members = parse_pool_member_csv(
            release_build_hosts_csv,
            label="--spark-hosts",
            pool_members=pool_members,
        )
        _intersect(sh_members, "--spark-hosts")

    if pool_allow_env != "":
        pa_members = parse_pool_member_csv(
            pool_allow_env,
            label="CUTEAFD_RELEASE_SPARK_POOL_ALLOW",
            pool_members=pool_members,
        )
        _intersect(pa_members, "CUTEAFD_RELEASE_SPARK_POOL_ALLOW")

    if seed_override != "":
        seed_tok = seed_override.strip()
        if "," in seed_override or not seed_tok or not _HOST_RE.fullmatch(seed_tok):
            raise ValueError(
                f"invalid --seed / CUTEAFD_RELEASE_SEED_HOST {seed_override!r}: "
                "must be a single Spark host name"
            )
        if seed_tok not in pool_set:
            raise ValueError(
                f"unknown --seed / CUTEAFD_RELEASE_SEED_HOST {seed_tok!r}: "
                f"not a member of sparks pool ({', '.join(pool_members)})"
            )
        _intersect([seed_tok], "--seed")

    effective_candidates = allow_list if allow_list is not None else pool_members
    effective_set = set(effective_candidates)

    if prefer_is_set:
        if prefer_raw == "":
            prefer_list: list[str] = []
        else:
            prefer_list = parse_pool_member_csv(
                prefer_raw,
                label="CUTEAFD_RELEASE_SPARK_PREFER",
                pool_members=pool_members,
            )
            if allow_list is not None:
                outside = [m for m in prefer_list if m not in effective_set]
                if outside:
                    raise ValueError(
                        f"CUTEAFD_RELEASE_SPARK_PREFER member(s) {', '.join(outside)} "
                        f"outside --pool-allow sparks={','.join(allow_list)}"
                    )
    else:
        if allow_list is not None and len(allow_list) <= 1:
            prefer_list = []
        else:
            raw_defaults = [m.strip() for m in default_prefer_csv.split(",") if m.strip()]
            prefer_list = [m for m in raw_defaults if m in effective_set]

    return prefer_list, allow_list


def resolve_wip_prefer(raw: str, *, peerswarm_toml: Path | None) -> list[str]:
    """Validate and deduplicate opt-in `CUTEAFD_WIP_SPARK_PREFER` for `wip.sh`."""
    if raw == "":
        return []
    pool_members = load_sparks_pool_members(peerswarm_toml)
    return parse_pool_member_csv(
        raw,
        label="CUTEAFD_WIP_SPARK_PREFER",
        pool_members=pool_members,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and resolve PeerSwarm sparks:1 --prefer / --pool-allow options."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rel = sub.add_parser("resolve-release", help="Resolve build.sh sparks:1 scheduling options.")
    p_rel.add_argument("--peerswarm-toml", default="")
    p_rel.add_argument("--spark-hosts-constrained", action="store_true")
    p_rel.add_argument("--release-build-hosts", default="")
    p_rel.add_argument("--seed", default="")
    p_rel.add_argument("--pool-allow-env", default="")
    p_rel.add_argument("--prefer-is-set", action="store_true")
    p_rel.add_argument("--prefer", default="")
    p_rel.add_argument("--default-prefer", default=",".join(DEFAULT_RELEASE_PREFER))
    p_rel.add_argument("--json", action="store_true")

    p_wip = sub.add_parser("resolve-wip-prefer", help="Validate opt-in CUTEAFD_WIP_SPARK_PREFER.")
    p_wip.add_argument("--peerswarm-toml", default="")
    p_wip.add_argument("--prefer", required=True)

    args = parser.parse_args(argv)
    toml_path = Path(args.peerswarm_toml) if args.peerswarm_toml else None

    try:
        if args.cmd == "resolve-release":
            prefer_list, allow_list = resolve_release_schedule(
                peerswarm_toml=toml_path,
                spark_hosts_constrained=args.spark_hosts_constrained,
                release_build_hosts_csv=args.release_build_hosts,
                seed_override=args.seed,
                pool_allow_env=args.pool_allow_env,
                prefer_is_set=args.prefer_is_set,
                prefer_raw=args.prefer,
                default_prefer_csv=args.default_prefer,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "prefer": prefer_list,
                            "pool_allow": allow_list,
                        }
                    )
                )
            else:
                prefer_csv = ",".join(prefer_list)
                allow_csv = ",".join(allow_list) if allow_list is not None else ""
                print(f"{prefer_csv}|{allow_csv}")
            return 0
        if args.cmd == "resolve-wip-prefer":
            prefer_list = resolve_wip_prefer(args.prefer, peerswarm_toml=toml_path)
            print(",".join(prefer_list))
            return 0
    except ValueError as exc:
        print(f"cuteafd spark-seed-schedule: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
