#!/usr/bin/env bash
# wip-source-checkout.sh REPO REV DEST: a detached worktree of REV with only the
# submodules a WIP build reads (sparkinfer, xgrammar with its nested 3rdparty,
# transformers), each at the commit REV pins. Submodules clone from REPO's own
# module object stores when they hold the pinned commit (no network, ~1 s each),
# keep their real origin URL, and are verified against their tree locks; a
# missing commit falls back to the network. Publishing-only submodules
# (gptqmodel, tool-eval-bench) are left uninitialized.
set -euo pipefail

[[ $# -eq 3 ]] || { echo "usage: wip-source-checkout.sh REPO REV DEST" >&2; exit 2; }
repo="$(git -C "$1" rev-parse --show-toplevel)"
rev="$2"
dest="$3"
common="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)"

git -C "$repo" worktree add --detach "$dest" "$rev" >/dev/null

# submodule_from_local SUPER PATH MODULES_DIR: initialize PATH inside SUPER from
# MODULES_DIR/PATH when that store holds the pinned commit, else from its URL.
# The upstream URL comes from SUPER's own .gitmodules and goes on the command
# line; the recorded submodule.<name>.url is neither read nor written: worktrees
# share one .git/config, so another worktree may pin a different URL there (#659
# job 12795 read a concurrent mirror path and failed the lock's repository
# check). No `submodule init` either, since it would record the URL; the
# submodule.<name>.active flag it would set (needed by `git submodule status`,
# which wip-cards checks) is recorded only when missing and names no URL.
submodule_from_local() {
  local super="$1" path="$2" modules="$3" pinned name url reference
  pinned="$(git -C "$super" ls-tree HEAD -- "$path" | awk '$2 == "commit" {print $3}')"
  [[ -n "$pinned" ]] || { echo "$path is not a submodule of $super" >&2; return 2; }
  name="$(git -C "$super" config -f .gitmodules --get-regexp '^submodule\..*\.path$' |
    awk -v p="$path" '$2 == p {sub(/^submodule\./, "", $1); sub(/\.path$/, "", $1); print $1; exit}')"
  [[ -n "$name" ]] || { echo "$path has no .gitmodules entry in $super" >&2; return 2; }
  url="$(git -C "$super" config -f .gitmodules --get "submodule.$name.url")"
  reference="$modules/$path"
  if [[ -d "$reference" ]] && git -C "$reference" cat-file -e "$pinned^{commit}" 2>/dev/null; then
    git -C "$super" -c protocol.file.allow=always -c "submodule.$name.url=$reference" \
      submodule update -q --reference "$reference" -- "$path"
  elif [[ -d "$reference" ]]; then
    git -C "$super" -c "submodule.$name.url=$url" submodule update -q --reference "$reference" -- "$path"
  else
    git -C "$super" -c "submodule.$name.url=$url" submodule update -q -- "$path"
  fi
  git -C "$super/$path" remote set-url origin "$url"
  if [[ "$(git -C "$super" config --type=bool "submodule.$name.active" 2>/dev/null)" != true ]]; then
    git -C "$super" config "submodule.$name.active" true
  fi
}

submodule_from_local "$dest" third_party/sparkinfer "$common/modules"
submodule_from_local "$dest" third_party/transformers "$common/modules"
submodule_from_local "$dest" third_party/xgrammar "$common/modules"
xgrammar_modules="$common/modules/third_party/xgrammar/modules"
while read -r nested; do
  submodule_from_local "$dest/third_party/xgrammar" "$nested" "$xgrammar_modules"
done < <(git -C "$dest/third_party/xgrammar" config -f .gitmodules --get-regexp '^submodule\..*\.path$' | awk '{print $2}')

for name in sparkinfer xgrammar transformers; do
  python3 "$dest/scripts/build/verify-$name-source.py" \
    --source "$dest/third_party/$name" --lock "$dest/third_party/$name.lock.json" >/dev/null
done
echo "WIP source checkout: $(git -C "$dest" rev-parse HEAD) at $dest"
