#!/usr/bin/env bash
set -euo pipefail

# Apply the 7-commit RTX 5090 optimization series (and optional vendored llama.cpp patch)
# onto an upstream Indras-Mirror/Xolotl checkout with strict integrity checks,
# atomic pre-flight dry-run validation, and automatic rollback on failure.
#
# Usage:
#   ./patches/apply-patches.sh <path-to-xolotl-repo> [--check] [--with-llama-cpp] [--allow-base-mismatch]
#
# Pinned base commits:
#   Indras-Mirror/Xolotl : cdb98208d750c1b6edbf99dad71f3ddaad018186
#   third_party/llama.cpp: 6050b467c07a95c7b87debd4ddac2f8ba8d9b807

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XOLOTL_BASE="cdb98208d750c1b6edbf99dad71f3ddaad018186"
LLAMA_BASE="6050b467c07a95c7b87debd4ddac2f8ba8d9b807"
EXPECTED_PATCH_COUNT=7
LLAMA_PATCH_NAME="llama.cpp-6050b467-full.patch"

declare -A EXPECTED_SHA256=(
  ["0001-opt-compat-GSQ-RCO-IQ1_M-vision-bias-support-and-nat.patch"]="894d612c5a16545ae8e3f2d83c5e5b646a74e686b10c93a73d79c72022cec58b"
  ["0002-opt-engram-Zen-5-AVX-512-IQ4_NL-dequantization-and-S.patch"]="73fbf3cd076756afc75ac43fe80592c918e57c5cf9a8bf64af47f7acaeaff2eb"
  ["0003-opt-moe-partial-VRAM-resident-skip-and-tail-protecti.patch"]="e7505b2dd544b66d696bd62e16adb4fd258f538846ba12e73ac20ce9619ca451"
  ["0004-opt-prefill-async-multi-span-dense-batching-upload_s.patch"]="e0a137721fc3df6fe68f63e6270cdf9b8cb7c9d89708436fda4f32faa1119085"
  ["0005-opt-decode-fast-async-DSpark-zero-sync-pass_v-taps-c.patch"]="9158dcf9908488a730e7421db9d072bf82b1dcbdbf6a8b5b319f6f130d422d5c"
  ["0006-opt-exact-zero-copy-D3-O_DIRECT-device-direct-pass_v.patch"]="e259eac55805e6b2ead7b5da8ec21d41c41403f26d22141f575fe6395ed162d2"
  ["0007-opt-lora-full-82-projection-FP32-lora-with-engram_kv.patch"]="8501f3981353c2bcb1d5f6b04e10613db07e839fd0c0c754a79a4fdafd3d10ac"
  ["llama.cpp-6050b467-full.patch"]="0858d545228b25fe5177987e7a06168d860614e2768fbd5f6708f41b8db9930b"
)

PATCH_NAMES=(
  "0001-opt-compat-GSQ-RCO-IQ1_M-vision-bias-support-and-nat.patch"
  "0002-opt-engram-Zen-5-AVX-512-IQ4_NL-dequantization-and-S.patch"
  "0003-opt-moe-partial-VRAM-resident-skip-and-tail-protecti.patch"
  "0004-opt-prefill-async-multi-span-dense-batching-upload_s.patch"
  "0005-opt-decode-fast-async-DSpark-zero-sync-pass_v-taps-c.patch"
  "0006-opt-exact-zero-copy-D3-O_DIRECT-device-direct-pass_v.patch"
  "0007-opt-lora-full-82-projection-FP32-lora-with-engram_kv.patch"
)

usage() {
  echo "Usage: $0 <path-to-xolotl-repo> [--check] [--with-llama-cpp] [--allow-base-mismatch]"
}

TARGET="${1:-}"
if [[ -z "$TARGET" || "$TARGET" == "-h" || "$TARGET" == "--help" ]]; then
  usage
  exit 1
fi
shift

CHECK_ONLY=0
WITH_LLAMA=0
ALLOW_BASE_MISMATCH=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --with-llama-cpp) WITH_LLAMA=1 ;;
    --allow-base-mismatch) ALLOW_BASE_MISMATCH=1 ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option: $arg" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# ---------------------------------------------------------------------------
# 1. Verify patch set completeness (exact count == 7) & SHA-256 checksums
# ---------------------------------------------------------------------------
if ! command -v sha256sum >/dev/null 2>&1; then
  echo "Error: sha256sum is required for patch integrity verification." >&2
  exit 1
fi

mapfile -t FOUND_PATCHES < <(find "$SCRIPT_DIR" -maxdepth 1 -name '000*.patch' | sort)
if [[ "${#FOUND_PATCHES[@]}" -ne "$EXPECTED_PATCH_COUNT" ]]; then
  echo "Error: expected exactly $EXPECTED_PATCH_COUNT series patches (0001..0007), found ${#FOUND_PATCHES[@]} in $SCRIPT_DIR" >&2
  exit 1
fi

PATCHES=()
for name in "${PATCH_NAMES[@]}"; do
  p="$SCRIPT_DIR/$name"
  if [[ ! -f "$p" ]]; then
    echo "Error: missing required patch file: $p" >&2
    exit 1
  fi
  actual="$(sha256sum "$p" | awk '{print $1}')"
  expected="${EXPECTED_SHA256[$name]}"
  if [[ "$actual" != "$expected" ]]; then
    echo "Error: SHA-256 mismatch for $name" >&2
    echo "  expected: $expected" >&2
    echo "  actual  : $actual" >&2
    exit 1
  fi
  PATCHES+=("$p")
done

LLAMA_PATCH="$SCRIPT_DIR/$LLAMA_PATCH_NAME"
if [[ ! -f "$LLAMA_PATCH" ]]; then
  echo "Error: missing required patch file: $LLAMA_PATCH" >&2
  exit 1
fi
actual_llama="$(sha256sum "$LLAMA_PATCH" | awk '{print $1}')"
expected_llama="${EXPECTED_SHA256[$LLAMA_PATCH_NAME]}"
if [[ "$actual_llama" != "$expected_llama" ]]; then
  echo "Error: SHA-256 mismatch for $LLAMA_PATCH_NAME" >&2
  echo "  expected: $expected_llama" >&2
  echo "  actual  : $actual_llama" >&2
  exit 1
fi
echo "OK: verified $EXPECTED_PATCH_COUNT series patches + $LLAMA_PATCH_NAME (SHA-256)."

# ---------------------------------------------------------------------------
# 2. Verify target repositories (supports standard clones, worktrees, submodules)
# ---------------------------------------------------------------------------
if [[ ! -d "$TARGET" ]] || ! git -C "$TARGET" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Error: '$TARGET' is not a valid git working tree." >&2
  exit 1
fi
TARGET="$(cd "$TARGET" && pwd)"

ORIG_XOLOTL_HEAD="$(git -C "$TARGET" rev-parse HEAD)"
if [[ "$ORIG_XOLOTL_HEAD" != "$XOLOTL_BASE" ]]; then
  if [[ "$ALLOW_BASE_MISMATCH" -eq 1 ]]; then
    echo "Warning: target Xolotl HEAD is $ORIG_XOLOTL_HEAD (expected base $XOLOTL_BASE); continuing due to --allow-base-mismatch." >&2
  else
    echo "Error: target Xolotl HEAD is $ORIG_XOLOTL_HEAD (expected pinned base $XOLOTL_BASE)." >&2
    echo "       Checkout $XOLOTL_BASE or pass --allow-base-mismatch to override." >&2
    exit 1
  fi
fi

LLAMA_DIR="$TARGET/third_party/llama.cpp"
ORIG_LLAMA_HEAD=""
if [[ "$WITH_LLAMA" -eq 1 ]]; then
  if [[ ! -d "$LLAMA_DIR" ]] || ! git -C "$LLAMA_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Error: '$LLAMA_DIR' is not a valid git working tree." >&2
    exit 1
  fi
  ORIG_LLAMA_HEAD="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
  if [[ "$ORIG_LLAMA_HEAD" != "$LLAMA_BASE" ]]; then
    if [[ "$ALLOW_BASE_MISMATCH" -eq 1 ]]; then
      echo "Warning: third_party/llama.cpp HEAD is $ORIG_LLAMA_HEAD (expected base $LLAMA_BASE); continuing due to --allow-base-mismatch." >&2
    else
      echo "Error: third_party/llama.cpp HEAD is $ORIG_LLAMA_HEAD (expected pinned base $LLAMA_BASE)." >&2
      echo "       Checkout $LLAMA_BASE or pass --allow-base-mismatch to override." >&2
      exit 1
    fi
  fi
fi

# ---------------------------------------------------------------------------
# 3. Require clean working trees before dry-run or apply
# ---------------------------------------------------------------------------
XOLOTL_DIRTY="$(git -C "$TARGET" status --porcelain)"
if [[ -n "$XOLOTL_DIRTY" ]]; then
  echo "Error: Xolotl working tree '$TARGET' is not clean. Commit or stash changes first." >&2
  echo "$XOLOTL_DIRTY" >&2
  exit 1
fi

if [[ "$WITH_LLAMA" -eq 1 ]]; then
  LLAMA_DIRTY="$(git -C "$LLAMA_DIR" status --porcelain)"
  if [[ -n "$LLAMA_DIRTY" ]]; then
    echo "Error: third_party/llama.cpp working tree '$LLAMA_DIR' is not clean. Commit or stash changes first." >&2
    echo "$LLAMA_DIRTY" >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 4. Pre-flight atomic dry-run in an isolated detached worktree (+ llama check)
# ---------------------------------------------------------------------------
TMP_WT=""
APPLYING=0
XOLOTL_MODIFIED=0
LLAMA_MODIFIED=0

cleanup_and_rollback() {
  local rc=$?
  set +e
  if [[ "$APPLYING" -eq 1 && "$rc" -ne 0 ]]; then
    echo "Error: patch application failed (exit $rc); rolling back ..." >&2
    if [[ "$XOLOTL_MODIFIED" -eq 1 ]]; then
      git -C "$TARGET" am --abort >/dev/null 2>&1 || true
      git -C "$TARGET" reset --hard "$ORIG_XOLOTL_HEAD" >/dev/null 2>&1 || true
      echo "  rolled back Xolotl to $ORIG_XOLOTL_HEAD" >&2
    fi
    if [[ "$LLAMA_MODIFIED" -eq 1 && -n "$ORIG_LLAMA_HEAD" ]]; then
      git -C "$LLAMA_DIR" checkout -- . >/dev/null 2>&1 || true
      git -C "$LLAMA_DIR" clean -fd >/dev/null 2>&1 || true
      echo "  rolled back third_party/llama.cpp to $ORIG_LLAMA_HEAD" >&2
    fi
  fi
  if [[ -n "$TMP_WT" ]]; then
    git -C "$TMP_WT" am --abort >/dev/null 2>&1 || true
    git -C "$TARGET" worktree remove --force "$TMP_WT" >/dev/null 2>&1 || true
    rm -rf "$TMP_WT" >/dev/null 2>&1 || true
    git -C "$TARGET" worktree prune >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap cleanup_and_rollback EXIT

if [[ "$WITH_LLAMA" -eq 1 ]]; then
  echo "Pre-flight: checking llama.cpp patch against $LLAMA_DIR ..."
  git -C "$LLAMA_DIR" apply --check "$LLAMA_PATCH"
  echo "OK: llama.cpp patch applies cleanly."
fi

TMP_WT="$(mktemp -d "${TMPDIR:-/tmp}/xolotl-patch-check.XXXXXX")"
echo "Pre-flight: testing sequential git am of all $EXPECTED_PATCH_COUNT patches in temporary detached worktree ..."
git -C "$TARGET" worktree add --detach "$TMP_WT" "$ORIG_XOLOTL_HEAD" >/dev/null 2>&1
git -C "$TMP_WT" -c user.name="patch-check" -c user.email="patch-check@example.invalid" \
  -c commit.gpgsign=false am --3way "${PATCHES[@]}" >/dev/null
git -C "$TARGET" worktree remove --force "$TMP_WT" >/dev/null 2>&1
rm -rf "$TMP_WT"
git -C "$TARGET" worktree prune >/dev/null 2>&1 || true
TMP_WT=""
echo "OK: all $EXPECTED_PATCH_COUNT Xolotl patches apply cleanly in sequence."

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exit 0
fi

# ---------------------------------------------------------------------------
# 5. Apply patches (with automatic rollback via trap on any failure)
# ---------------------------------------------------------------------------
APPLYING=1

if [[ "$WITH_LLAMA" -eq 1 ]]; then
  echo "Applying vendored llama.cpp patch to $LLAMA_DIR ..."
  LLAMA_MODIFIED=1
  git -C "$LLAMA_DIR" apply "$LLAMA_PATCH"
fi

echo "Applying $EXPECTED_PATCH_COUNT Xolotl patches with git am --3way to $TARGET ..."
XOLOTL_MODIFIED=1
git -C "$TARGET" am --3way "${PATCHES[@]}"

APPLYING=0
echo "Done."
