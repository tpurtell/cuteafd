#!/bin/sh
# Cargo's linker (.cargo/config.toml): cc with LLD. rustc puts its own tools
# first on PATH, so rust-lld here is the one its toolchain ships; Homebrew's
# rustc ships none and needs `brew install lld`. A toolchain that already asks
# for a linker (rustup's and the dev image's on x86-64) is left alone.
for arg; do case "$arg" in -fuse-ld=*) exec cc "$@" ;; esac; done
if lld="$(command -v rust-lld)" && [ -x "${lld%/*}/gcc-ld/ld.lld" ]; then
  exec cc -fuse-ld=lld -B"${lld%/*}/gcc-ld" "$@"
elif command -v ld.lld >/dev/null; then
  exec cc -fuse-ld=lld "$@"
fi
echo 'link-with-lld: no LLD in this Rust toolchain or on PATH; using the slower default linker' >&2
exec cc "$@"
