#!/usr/bin/env bash
# Opt v5 incremental update. Neither real index nor HEAD is changed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
check=0
forward=()
undo=(-R)
x4=b1a9c172c600ffcbd5d486951f372984d5ab7158
l4=d4f6424453e75c49e092fabe50e7c0c2bf9a9b39
x5=398a0f5145519d0b84f201195b19dfce01273887
l5=17ab8b578983355c3ad2364648a77fafc7dd2004
from=("$x4" "$l4")
to=("$x5" "$l5")
usage() { echo "Usage: $0 [--check] [--reverse] Xolotl"; }
while (($#)); do
  case "$1" in
    --reverse) forward=(-R); undo=(); from=("$x5" "$l5"); to=("$x4" "$l4") ;;
    --check) check=1 ;;
    --help|-h) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
  shift
done
[[ $# == 1 ]] || { usage >&2; exit 2; }
x=$(cd "$1" && pwd -P)
dirs=("$x" "$x/third_party/llama.cpp")
files=("$here/xolotl.patch" "$here/llama.cpp.patch")
(cd "$here" && sha256sum -c SHA256SUMS)
tmp=$(mktemp -d)
done_count=0
rollback() {
  local rc=$?
  trap - EXIT
  while ((done_count)); do
    done_count=$((done_count-1))
    echo "Rolling back ${files[done_count]} ..." >&2
    git -C "${dirs[done_count]}" apply "${undo[@]}" "${files[done_count]}" ||
      echo "Rollback failed. Inspect ${dirs[done_count]} and see README.md." >&2
  done
  rm -f "$tmp/index" "$tmp/index.lock"
  rmdir "$tmp"
  exit "$rc"
}
trap rollback EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Reconstruct source trees from disk, including the new, often untracked files.
verify() (
  cd "${dirs[$1]}"
  [[ "$(git rev-parse --show-toplevel)" == "$PWD" ]] || exit 1
  export GIT_INDEX_FILE="$tmp/index"
  git read-tree HEAD
  git add -u -- .
  if [[ $1 == 1 ]]; then
    git add -f -- ggml/src/ggml-common-tq.h ggml/src/ggml-cuda/{mmid-back.cu,mmid-back.cuh,tq-lut-i8.cuh,template-instances/mmq-instance-tqp{5,6,7}.cu}
  elif [[ $2 == "$x5" ]]; then
    git add -f -- include/strata/{kernels/detail/decode_rows_sum_multi.hpp,prefill/mmq_short_rows.hpp}
  fi
  actual=$(git write-tree)
  if [[ $actual != "$2" ]]; then
    echo "Unexpected source in $PWD (expected $2, got $actual). See README.md." >&2
    exit 1
  fi
  echo "Verified $PWD $actual"
)
for i in 0 1; do
  verify "$i" "${from[i]}"
  git -C "${dirs[i]}" apply --check "${forward[@]}" "${files[i]}"
done
if ((check)); then exit 0; fi
for i in 0 1; do
  git -C "${dirs[i]}" apply "${forward[@]}" "${files[i]}"
  done_count=$((i+1))
done
for i in 0 1; do verify "$i" "${to[i]}"; done
done_count=0
echo "Both patches applied. Rebuild before use."
