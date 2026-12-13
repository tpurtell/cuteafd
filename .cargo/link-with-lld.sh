#!/bin/sh
# Cargo's linker (.cargo/config.toml): cc with LLD. rustc puts its own tools
# first on PATH, so rust-lld here is the one its toolchain ships; Homebrew's
# rustc ships none and needs `brew install lld`. A toolchain or caller that
# already picks a linker (rustup's and the dev image's on x86-64, or an
# explicit -fuse-ld= / --ld-path=) is left alone.
for arg; do
  case "$arg" in
    -fuse-ld=*|--ld-path=*) exec cc "$@" ;;
  esac
done
if lld="$(command -v rust-lld 2>/dev/null)" &&
   [ -f "${lld%/*}/gcc-ld/ld.lld" ] && [ -x "${lld%/*}/gcc-ld/ld.lld" ]; then
  exec cc -fuse-ld=lld -B"${lld%/*}/gcc-ld" "$@"
elif command -v ld.lld >/dev/null 2>&1; then
  exec cc -fuse-ld=lld "$@"
fi
echo 'link-with-lld: no LLD in this Rust toolchain or on PATH; using the slower default linker' >&2
exec cc "$@"
