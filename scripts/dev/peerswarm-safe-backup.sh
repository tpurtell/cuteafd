#!/usr/bin/env bash
# Fail-closed, exclusive private backup helper for PeerSwarm binaries and SQLite DBs.
#
# Safety invariants:
# - ZERO chained `test ... && test ...` under `set -e`: every condition uses an
#   explicit `if ! ...; then ...; exit N; fi` guard.
# - Walks every ancestor directory of the target backup folder BEFORE creating
#   anything, rejecting symlinks, non-owned private parents, and group/world-writable
#   parents (except sticky 01777 dirs like /tmp when explicitly under a sticky root).
# - Uses exclusive `mkdir -m 0700` (NEVER `mkdir -p` on the leaf) and NEVER calls
#   `chmod` on any pre-existing path.
# - Refuses any pre-existing target file or symlink, verifies free disk space,
#   copies with `umask 077`, and verifies exact byte size, SHA-256, `cmp`, and
#   (for DB backups) `PRAGMA integrity_check = ok` + `schema_meta.version = 23`.
set -euo pipefail

usage() {
  echo "Usage: $0 --parent-dir <dir> --run-dir <unique-leaf> [--bin <src_bin>] [--db <src_db>] [--min-free-bytes <bytes>]" >&2
  exit 2
}

PARENT_DIR=""
RUN_DIR=""
SRC_BIN=""
SRC_DB=""
MIN_FREE_BYTES=67108864  # 64 MiB default safety margin

while [ "$#" -gt 0 ]; do
  case "$1" in
    --parent-dir) PARENT_DIR="${2:-}"; shift 2 ;;
    --run-dir) RUN_DIR="${2:-}"; shift 2 ;;
    --bin) SRC_BIN="${2:-}"; shift 2 ;;
    --db) SRC_DB="${2:-}"; shift 2 ;;
    --min-free-bytes) MIN_FREE_BYTES="${2:-}"; shift 2 ;;
    *) usage ;;
  esac
done

if [ -z "$PARENT_DIR" ]; then
  echo "ERROR: --parent-dir is required" >&2
  exit 2
fi
case "$PARENT_DIR" in
  *[!A-Za-z0-9._/-]*)
    echo "ERROR: --parent-dir contains disallowed characters: $PARENT_DIR" >&2
    exit 2
    ;;
esac
if [ -z "$RUN_DIR" ]; then
  echo "ERROR: --run-dir is required" >&2
  exit 2
fi
case "$RUN_DIR" in
  */*|.|..|""|*[!A-Za-z0-9._-]*)
    echo "ERROR: --run-dir must be a single safe leaf name, got: $RUN_DIR" >&2
    exit 2
    ;;
esac
if [ -z "$SRC_BIN" ] && [ -z "$SRC_DB" ]; then
  echo "ERROR: at least one of --bin or --db is required" >&2
  exit 2
fi

MY_UID="$(id -u)"

check_ancestor_chain() {
  local p="$1"
  if [ "${p#/}" = "$p" ]; then
    echo "ERROR: parent path must be absolute: $p" >&2
    exit 10
  fi
  if [ -L "$p" ]; then
    echo "ERROR: parent dir is a symlink: $p" >&2
    exit 11
  fi
  if [ ! -d "$p" ]; then
    echo "ERROR: parent dir does not exist or is not a directory: $p" >&2
    exit 12
  fi
  # Immediate parent MUST be owned by current UID and strictly non-group/world-writable (mode & 022 == 0)
  local p_uid p_mode_oct p_mode
  p_uid="$(stat -c '%u' "$p")"
  if [ "$p_uid" != "$MY_UID" ]; then
    echo "ERROR: parent dir $p owned by uid=$p_uid, expected uid=$MY_UID" >&2
    exit 13
  fi
  p_mode_oct="$(stat -c '%a' "$p")"
  p_mode=$((8#$p_mode_oct))
  if [ $((p_mode & 0022)) -ne 0 ]; then
    echo "ERROR: parent dir $p is group/world-writable (mode=$p_mode_oct)" >&2
    exit 14
  fi

  # Walk every ancestor up to / rejecting symlinks and non-sticky group/world-writable dirs
  local cur="$p"
  while [ "$cur" != "/" ]; do
    if [ -L "$cur" ]; then
      echo "ERROR: ancestor path is a symlink: $cur" >&2
      exit 15
    fi
    if [ ! -d "$cur" ]; then
      echo "ERROR: ancestor path is not a directory: $cur" >&2
      exit 16
    fi
    local c_uid c_mode_oct c_mode
    c_uid="$(stat -c '%u' "$cur")"
    c_mode_oct="$(stat -c '%a' "$cur")"
    c_mode=$((8#$c_mode_oct))
    if [ "$c_uid" != "$MY_UID" ] && [ "$c_uid" != "0" ]; then
      echo "ERROR: ancestor $cur owned by untrusted uid=$c_uid" >&2
      exit 17
    fi
    if [ $((c_mode & 0022)) -ne 0 ]; then
      # Allow root-owned sticky directories (e.g., /tmp 1777) only above the private parent
      if [ "$c_uid" != "0" ] || [ $((c_mode & 01000)) -eq 0 ]; then
        echo "ERROR: ancestor $cur is group/world-writable without sticky bit (mode=$c_mode_oct)" >&2
        exit 18
      fi
    fi
    cur="$(dirname "$cur")"
  done
}

check_ancestor_chain "$PARENT_DIR"

TARGET_DIR="${PARENT_DIR%/}/${RUN_DIR}"
if [ -L "$TARGET_DIR" ]; then
  echo "ERROR: target backup dir already exists as symlink: $TARGET_DIR" >&2
  exit 20
fi
if [ -e "$TARGET_DIR" ]; then
  echo "ERROR: target backup dir already exists: $TARGET_DIR" >&2
  exit 21
fi

# Verify free space BEFORE writing anything
AVAIL_BYTES="$(df -B1 --output=avail "$PARENT_DIR" | tail -n 1 | tr -d ' ')"
if [ -z "$AVAIL_BYTES" ]; then
  echo "ERROR: failed reading available disk bytes for $PARENT_DIR" >&2
  exit 22
fi
if [ "$AVAIL_BYTES" -lt "$MIN_FREE_BYTES" ]; then
  echo "ERROR: insufficient disk space in $PARENT_DIR: avail=${AVAIL_BYTES}B < required=${MIN_FREE_BYTES}B" >&2
  exit 23
fi

# Exclusive 0700 directory creation (NEVER chmod an existing path!)
umask 077
if ! mkdir -m 0700 "$TARGET_DIR"; then
  echo "ERROR: exclusive mkdir -m 0700 failed for $TARGET_DIR" >&2
  exit 24
fi

# Verify created directory is not a symlink, owned by MY_UID, and exact 700
if [ -L "$TARGET_DIR" ]; then
  echo "ERROR: newly created target dir is a symlink: $TARGET_DIR" >&2
  exit 25
fi
DIR_UID="$(stat -c '%u' "$TARGET_DIR")"
if [ "$DIR_UID" != "$MY_UID" ]; then
  echo "ERROR: target dir uid=$DIR_UID != expected $MY_UID" >&2
  exit 26
fi
DIR_MODE="$(stat -c '%a' "$TARGET_DIR")"
if [ "$DIR_MODE" != "700" ]; then
  echo "ERROR: target dir mode=$DIR_MODE != 700" >&2
  exit 27
fi

echo "BACKUP_DIR=$TARGET_DIR"

if [ -n "$SRC_BIN" ]; then
  if [ ! -f "$SRC_BIN" ]; then
    echo "ERROR: source binary missing or not a regular file: $SRC_BIN" >&2
    exit 30
  fi
  DST_BIN="${TARGET_DIR}/peerswarm.bin.bak"
  if [ -L "$DST_BIN" ]; then
    echo "ERROR: destination binary path is a symlink: $DST_BIN" >&2
    exit 31
  fi
  if [ -e "$DST_BIN" ]; then
    echo "ERROR: destination binary path already exists: $DST_BIN" >&2
    exit 32
  fi
  # Copy exclusively via noclobber shell redirection under umask 077 (fails if exists!)
  if ! ( set -C; cat "$SRC_BIN" > "$DST_BIN" ); then
    echo "ERROR: failed copying binary $SRC_BIN -> $DST_BIN" >&2
    exit 33
  fi
  SRC_BIN_SIZE="$(stat -L -c '%s' "$SRC_BIN")"
  DST_BIN_SIZE="$(stat -c '%s' "$DST_BIN")"
  if [ "$SRC_BIN_SIZE" != "$DST_BIN_SIZE" ]; then
    echo "ERROR: binary size mismatch: src=$SRC_BIN_SIZE dst=$DST_BIN_SIZE" >&2
    exit 34
  fi
  SRC_BIN_SHA="$(sha256sum "$SRC_BIN" | awk '{print $1}')"
  DST_BIN_SHA="$(sha256sum "$DST_BIN" | awk '{print $1}')"
  if [ "$SRC_BIN_SHA" != "$DST_BIN_SHA" ]; then
    echo "ERROR: binary sha256 mismatch: src=$SRC_BIN_SHA dst=$DST_BIN_SHA" >&2
    exit 35
  fi
  if ! cmp -s "$SRC_BIN" "$DST_BIN"; then
    echo "ERROR: cmp mismatch between $SRC_BIN and $DST_BIN" >&2
    exit 36
  fi
  BIN_MODE="$(stat -c '%a' "$DST_BIN")"
  if [ "$BIN_MODE" != "600" ]; then
    echo "ERROR: backup binary mode=$BIN_MODE != 600" >&2
    exit 37
  fi
  echo "BACKUP_BIN=$DST_BIN"
  echo "BACKUP_BIN_SIZE=$DST_BIN_SIZE"
  echo "BACKUP_BIN_SHA256=$DST_BIN_SHA"
fi

if [ -n "$SRC_DB" ]; then
  if [ ! -f "$SRC_DB" ]; then
    echo "ERROR: source DB missing or not a regular file: $SRC_DB" >&2
    exit 40
  fi
  DST_DB="${TARGET_DIR}/peerswarm.db.bak"
  if [ -L "$DST_DB" ]; then
    echo "ERROR: destination DB path is a symlink: $DST_DB" >&2
    exit 41
  fi
  if [ -e "$DST_DB" ]; then
    echo "ERROR: destination DB path already exists: $DST_DB" >&2
    exit 42
  fi
  # Online consistent snapshot via sqlite3 -readonly .backup under umask 077
  if ! sqlite3 -readonly "$SRC_DB" ".timeout 5000" ".backup '${DST_DB}'"; then
    echo "ERROR: sqlite3 -readonly .backup failed for $SRC_DB -> $DST_DB" >&2
    exit 43
  fi
  if [ ! -f "$DST_DB" ]; then
    echo "ERROR: backup DB file missing after .backup: $DST_DB" >&2
    exit 44
  fi
  if [ -L "$DST_DB" ]; then
    echo "ERROR: backup DB file is a symlink: $DST_DB" >&2
    exit 45
  fi
  DB_MODE="$(stat -c '%a' "$DST_DB")"
  if [ "$DB_MODE" != "600" ]; then
    echo "ERROR: backup DB mode=$DB_MODE != 600" >&2
    exit 46
  fi
  INTEG="$(sqlite3 -readonly "$DST_DB" "PRAGMA integrity_check;")"
  if [ "$INTEG" != "ok" ]; then
    echo "ERROR: backup DB integrity_check failed: $INTEG" >&2
    exit 47
  fi
  SCH_VER="$(sqlite3 -readonly -separator '|' "$DST_DB" "SELECT COUNT(*), COALESCE(MIN(value), '') FROM schema_meta WHERE key='version';")"
  if [ "$SCH_VER" != "1|23" ]; then
    echo "ERROR: backup DB schema_meta version expected 1|23, got: $SCH_VER" >&2
    exit 48
  fi
  DST_DB_SIZE="$(stat -c '%s' "$DST_DB")"
  DST_DB_SHA="$(sha256sum "$DST_DB" | awk '{print $1}')"
  echo "BACKUP_DB=$DST_DB"
  echo "BACKUP_DB_SIZE=$DST_DB_SIZE"
  echo "BACKUP_DB_SHA256=$DST_DB_SHA"
  echo "BACKUP_DB_INTEGRITY=ok"
  echo "BACKUP_DB_SCHEMA_VERSION=23"
fi

echo "SAFE_BACKUP_OK"
