#!/usr/bin/env bash
set -euo pipefail

# Apply the 7-commit RTX 5090 optimization series (and optional vendored llama.cpp patch)
# onto an upstream Indras-Mirror/Xolotl checkout.
#
# Usage:
#   ./patches/apply-patches.sh <path-to-xolotl-repo> [--check] [--with-llama-cpp]
#
# Pinned base commits:
#   Indras-Mirror/Xolotl : cdb98208d750c1b6edbf99dad71f3ddaad018186
#   third_party/llama.cpp: 6050b467c07a95c7b87debd4ddac2f8ba8d9b807

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XOLOTL_BASE="cdb98208d750c1b6edbf99dad71f3ddaad018186"
LLAMA_BASE="6050b467c07a95c7b87debd4ddac2f8ba8d9b807"

TARGET="${1:-}"
if [[ -z "$TARGET" || "$TARGET" == "-h" || "$TARGET" == "--help" ]]; then
  echo "Usage: $0 <path-to-xolotl-repo> [--check] [--with-llama-cpp]"
  exit 1
fi
shift

CHECK_ONLY=0
WITH_LLAMA=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --with-llama-cpp) WITH_LLAMA=1 ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ ! -d "$TARGET/.git" ]]; then
  echo "Error: '$TARGET' is not a git repository." >&2
  exit 1
fi

CUR_HEAD="$(git -C "$TARGET" rev-parse HEAD)"
if [[ "$CUR_HEAD" != "$XOLOTL_BASE" ]]; then
  echo "Warning: target HEAD is $CUR_HEAD (expected base $XOLOTL_BASE)." >&2
fi

mapfile -t PATCHES < <(find "$SCRIPT_DIR" -maxdepth 1 -name '000*.patch' | sort)
if [[ "${#PATCHES[@]}" -eq 0 ]]; then
  echo "Error: no 000*.patch files found in $SCRIPT_DIR" >&2
  exit 1
fi

if [[ "$WITH_LLAMA" -eq 1 ]]; then
  if [[ ! -d "$TARGET/third_party/llama.cpp/.git" ]]; then
    echo "Error: '$TARGET/third_party/llama.cpp' is not a git repository." >&2
    exit 1
  fi
  LLAMA_HEAD="$(git -C "$TARGET/third_party/llama.cpp" rev-parse HEAD)"
  if [[ "$LLAMA_HEAD" != "$LLAMA_BASE" ]]; then
    echo "Warning: third_party/llama.cpp HEAD is $LLAMA_HEAD (expected base $LLAMA_BASE)." >&2
  fi
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "Checking ${#PATCHES[@]} Xolotl patches against $TARGET ..."
  git -C "$TARGET" apply --check "${PATCHES[@]}"
  echo "OK: all Xolotl patches apply cleanly."
  if [[ "$WITH_LLAMA" -eq 1 ]]; then
    echo "Checking llama.cpp patch against $TARGET/third_party/llama.cpp ..."
    git -C "$TARGET/third_party/llama.cpp" apply --check "$SCRIPT_DIR/llama.cpp-6050b467-full.patch"
    echo "OK: llama.cpp patch applies cleanly."
  fi
  exit 0
fi

echo "Applying ${#PATCHES[@]} Xolotl patches with git am ..."
git -C "$TARGET" am --3way "${PATCHES[@]}"

if [[ "$WITH_LLAMA" -eq 1 ]]; then
  echo "Applying vendored llama.cpp patch ..."
  git -C "$TARGET/third_party/llama.cpp" apply "$SCRIPT_DIR/llama.cpp-6050b467-full.patch"
fi

echo "Done."
