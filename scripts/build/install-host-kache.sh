#!/usr/bin/env bash
# Install the pinned host kache binary at <cache root>/tools/<arch>/kache.
#
# Usage: scripts/build/install-host-kache.sh [--tarball PATH] [HOST ...]
#        scripts/build/install-host-kache.sh --spark-immutable PATH
#
# --spark-immutable stages an offline ARM64 binary for Spark WIP under
# tools/aarch64/<SHA256>/kache. Local only, never executes or replaces it.
#
# For the stock release:
# With no HOST it installs on this host, under this checkout's cache root
# (scripts/lib/peerswarm.sh cuteafd_cache_root). Each HOST runs the same script
# over ssh and installs under its own $HOME/Developer/cuteafd/peerswarm.state/caches.
# The release tarball and the binary in it are both checked against the pins
# below (the same release scripts/build/install-dev-cache-tools.sh puts in the dev
# images). Idempotent: a binary already matching its pin is left untouched; any
# other file there is replaced atomically, so a running kache keeps its inode.
# --tarball installs from a local copy of this host's release tarball (offline).
set -euo pipefail

KACHE_VERSION=1.0.0

kache_pins() { # ARCH -> "TARBALL_SHA256 BINARY_SHA256"
  case "$1" in
    x86_64) printf '%s %s\n' 756e9701a6afb8354fd8b1d76164e13272d320354d84f01197e57d8a3b4be397 \
                             b826e99983057974663d6863eafbee4e1b25ca9373071406b15dd02961b2c37d ;;
    aarch64) printf '%s %s\n' 88abd848be7d300d4e30b8510ebdc45990dae3f96b6591e3498209639cf34701 \
                              b9590c7c2e1d5b235ab5b9df0030c972c45ac87d8eab5355ebf4948ee00ada85 ;;
    *) return 1 ;;
  esac
}

die() { printf 'install-host-kache: %s\n' "$*" >&2; exit 1; }

install_here() {
  local caches="$1" tarball="${2:-}" arch pins tar_sha bin_sha target
  arch="$(uname -m)"
  pins="$(kache_pins "$arch")" || die "no pinned kache for $arch"
  read -r tar_sha bin_sha <<<"$pins"
  [[ "$caches" == /?* ]] || die "cache root is not absolute: $caches"
  target="$caches/tools/$arch/kache"
  if [[ -f "$target" && ! -L "$target" ]] && [[ "$(sha256sum "$target" | cut -d' ' -f1)" == "$bin_sha" ]]; then
    printf '%s: kache %s already installed at %s\n' "$(hostname -s)" "$KACHE_VERSION" "$target"
    return 0
  fi
  mkdir -p "$(dirname "$target")"
  # Stage beside the target so the final rename stays on one filesystem.
  work="$(mktemp -d "$(dirname "$target")/.kache-install.XXXXXX")"
  trap 'rm -rf -- "${work:?}"' EXIT
  if [[ -n "$tarball" ]]; then
    cp -- "$tarball" "$work/kache.tar.gz"
  else
    curl --retry 3 -fsSL -o "$work/kache.tar.gz" \
      "https://github.com/kunobi-ninja/kache/releases/download/v$KACHE_VERSION/kache-$arch-unknown-linux-musl.tar.gz"
  fi
  printf '%s  %s\n' "$tar_sha" "$work/kache.tar.gz" | sha256sum --check --strict --quiet ||
    die "kache release tarball does not match its pin ($tar_sha)"
  mkdir "$work/x"
  tar -xzf "$work/kache.tar.gz" -C "$work/x" kache
  printf '%s  %s\n' "$bin_sha" "$work/x/kache" | sha256sum --check --strict --quiet ||
    die "kache binary does not match its pin ($bin_sha)"
  chmod 0755 "$work/x/kache"
  "$work/x/kache" --version >/dev/null || die "pinned kache does not run on $arch"
  [[ ! -e "$target" ]] || printf '%s: replacing %s (not the pinned kache)\n' "$(hostname -s)" "$target" >&2
  mv -f -- "$work/x/kache" "$target"
  printf '%s: installed kache %s at %s\n' "$(hostname -s)" "$KACHE_VERSION" "$target"
}

if [[ "${1:-}" == --spark-immutable ]]; then
  [[ $# == 2 && -f "$2" && ! -L "$2" ]] || die "--spark-immutable needs one local regular file"
  build="$(dirname "${BASH_SOURCE[0]}")"
  # shellcheck source=scripts/lib/peerswarm.sh
  source "$build/../lib/peerswarm.sh"
  caches="$(cuteafd_cache_root)"
  [[ "$caches" == /?* && "$caches" != *,* ]] || die "invalid Docker bind root: $caches"
  # Use WIP's pin directly. The stock and patched binaries report the same version.
  pin="$(python3 -B -c 'import runpy, sys; print(runpy.run_path(sys.argv[1])["IMMUTABLE_SHA"])' \
    "$build/build-cache-plan.py")"
  [[ "$pin" =~ ^[0-9a-f]{64}$ ]] || die "invalid Spark kache pin"
  dir="$caches/tools/aarch64/$pin"
  target="$dir/kache"
  [[ "$(realpath -m -- "$dir")" == "$dir" ]] || die "expected a canonical directory without symlinks: $dir"
  python3 "$build/assert-build-filesystem.py" "$dir"
  mkdir -p -- "$dir"
  work="$(mktemp -d "$dir/.kache-install.XXXXXX")"
  trap 'rm -rf -- "${work:?}"' EXIT
  cp -- "$2" "$work/kache"
  [[ "$(sha256sum < "$work/kache" | cut -d' ' -f1)" == "$pin" ]] ||
    die "Spark kache does not match its pin ($pin)"
  chmod 0555 "$work/kache"
  # Atomic create only. A concurrent installer may have published the same pin.
  if ln -T -- "$work/kache" "$target" 2>/dev/null; then
    printf 'installed immutable Spark kache at %s\n' "$target"
  elif [[ ! -L "$target" && -f "$target" && -x "$target" ]] && cmp -s -- "$work/kache" "$target"; then
    printf 'immutable Spark kache already installed at %s\n' "$target"
  else
    die "cannot publish immutable Spark kache without replacement at $target"
  fi
  exit 0
fi

if [[ "${1:-}" == --remote ]]; then
  # Running on a HOST over ssh: its canonical root, from its own $HOME.
  install_here "$HOME/Developer/cuteafd/peerswarm.state/caches"
  exit 0
fi
tarball=
if [[ "${1:-}" == --tarball ]]; then
  [[ -n "${2:-}" && -f "$2" ]] || die "--tarball needs an existing file"
  tarball="$(realpath "$2")"
  shift 2
fi
if (($# == 0)); then
  # shellcheck source=scripts/lib/peerswarm.sh
  source "$(dirname "${BASH_SOURCE[0]}")/../lib/peerswarm.sh"
  install_here "$(cuteafd_cache_root)" "$tarball"
  exit 0
fi
[[ -z "$tarball" ]] || die "--tarball installs on this host only"
for host in "$@"; do
  ssh -o BatchMode=yes "$host" bash -s -- --remote <"${BASH_SOURCE[0]}" || die "$host: install failed"
done
