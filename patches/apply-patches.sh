#!/usr/bin/env bash
set -euo pipefail

# Apply the Opt v5 9-commit RTX 5090 optimization series (and optional vendored llama.cpp patch)
# onto an Indras-Mirror/Xolotl checkout with strict integrity checks,
# atomic pre-flight 3-way dry-run validation, and automatic rollback on failure.
#
# Usage:
#   ./patches/apply-patches.sh [options] <path-to-xolotl-repo>
#   ./patches/apply-patches.sh --print-tested-base
#
# Options:
#   --check                     Verify patch checksums and dry-run in a temporary detached worktree only
#   --with-llama-cpp            Also verify/apply the vendored third_party/llama.cpp cumulative patch
#   --strict-base               Require Xolotl HEAD == XOLOTL_BASE
#   --allow-base-mismatch       Backward-compatibility flag for Xolotl base only (3-way dry-run is now the default)
#   --allow-llama-base-mismatch Allow third_party/llama.cpp HEAD != LLAMA_BASE (strict pin is enforced by default)
#   --checkout-tested-base      Check out XOLOTL_BASE before applying (with --check, dry-run against it without moving HEAD)
#   --print-tested-base         Print XOLOTL_BASE and exit 0
#   -h, --help                  Show this help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XOLOTL_BASE="ae7d6c8555740510bd9658f436b96a2f02291b80"
LLAMA_BASE="6050b467c07a95c7b87debd4ddac2f8ba8d9b807"
EXPECTED_PATCH_COUNT=9
LLAMA_PATCH_NAME="llama.cpp-6050b467-full.patch"

declare -A EXPECTED_SHA256=(
  ["0001-opt-compat-GSQ-RCO-IQ1_M-vision-bias-support-and-nat.patch"]="b9b5703ab2a96583eb73319c62eba93f0a323752453468889636491601492638"
  ["0002-opt-engram-Zen-5-AVX-512-IQ4_NL-dequantization-and-S.patch"]="8e6fcfb43d3fc2e292ada216f47e48f7c62ef56865f030d62156c0d80cdd7c35"
  ["0003-opt-moe-partial-VRAM-resident-skip-and-tail-protecti.patch"]="b0520a39660de0d93c954cb651a2fbdd57b728f5b1484ac146461a3df1a32605"
  ["0004-opt-prefill-async-multi-span-dense-batching-upload_s.patch"]="46201a2a5d2e3bfb6a986d4b0ce5ac16a98105108d81e91f267c4e276d4a7b39"
  ["0005-opt-decode-fast-async-DSpark-zero-sync-pass_v-taps-c.patch"]="41b002836529585bfc75302328798552d35ecdce7921cebee9e27f271316bc0d"
  ["0006-opt-exact-zero-copy-D3-O_DIRECT-device-direct-pass_v.patch"]="c6d128f1eebdd59c95b6fad64a67fc1df0f3b6dcf795b6cb127050e0b3427d3c"
  ["0007-opt-lora-full-82-projection-FP32-lora-with-engram_kv.patch"]="3313510716ead20be8f012482c825a2a683706df3099c8c1868fd1a1347901ad"
  ["0008-Opt-v5-speedups-for-DS4.1-prefill-and-multi-token-de.patch"]="038befc7be4abc1eb5f0c6734e50b8bb93ca2dcc4d97cbe2d2aee575d610e0d8"
  ["0009-Opt-v5-discard-pending-multi-token-prefetch-on-Atten.patch"]="eb95a2979d1fc85b14b7b07cda34cb33833c80c2fe3e4b6455f91d4f652b1baf"
  ["llama.cpp-6050b467-full.patch"]="a90f592d543271e6aa002669441e9ab905594e99f95b78311fd11670140a9f6b"
)

PATCH_NAMES=(
  "0001-opt-compat-GSQ-RCO-IQ1_M-vision-bias-support-and-nat.patch"
  "0002-opt-engram-Zen-5-AVX-512-IQ4_NL-dequantization-and-S.patch"
  "0003-opt-moe-partial-VRAM-resident-skip-and-tail-protecti.patch"
  "0004-opt-prefill-async-multi-span-dense-batching-upload_s.patch"
  "0005-opt-decode-fast-async-DSpark-zero-sync-pass_v-taps-c.patch"
  "0006-opt-exact-zero-copy-D3-O_DIRECT-device-direct-pass_v.patch"
  "0007-opt-lora-full-82-projection-FP32-lora-with-engram_kv.patch"
  "0008-Opt-v5-speedups-for-DS4.1-prefill-and-multi-token-de.patch"
  "0009-Opt-v5-discard-pending-multi-token-prefetch-on-Atten.patch"
)

usage() {
  sed -n '4,20p' "$0" | sed 's/^# \{0,1\}//'
}

TARGET=""
CHECK_ONLY=0
WITH_LLAMA=0
STRICT_BASE=0
ALLOW_LLAMA_BASE_MISMATCH=0
CHECKOUT_TESTED_BASE=0
PRINT_TESTED_BASE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK_ONLY=1; shift ;;
    --with-llama-cpp) WITH_LLAMA=1; shift ;;
    --strict-base) STRICT_BASE=1; shift ;;
    --allow-base-mismatch) STRICT_BASE=0; shift ;;
    --allow-llama-base-mismatch) ALLOW_LLAMA_BASE_MISMATCH=1; shift ;;
    --checkout-tested-base) CHECKOUT_TESTED_BASE=1; shift ;;
    --print-tested-base) PRINT_TESTED_BASE=1; shift ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "$TARGET" ]]; then
        echo "Error: unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      TARGET="$1"
      shift
      ;;
  esac
done

if [[ "$PRINT_TESTED_BASE" -eq 1 ]]; then
  echo "$XOLOTL_BASE"
  exit 0
fi

if [[ -z "$TARGET" ]]; then
  usage >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 1. Verify patch set completeness (exact count == 9) & SHA-256 checksums
# ---------------------------------------------------------------------------
if ! command -v sha256sum >/dev/null 2>&1; then
  echo "Error: sha256sum is required for patch integrity verification." >&2
  exit 1
fi

mapfile -t FOUND_PATCHES < <(find "$SCRIPT_DIR" -maxdepth 1 -name '000*.patch' | sort)
if [[ "${#FOUND_PATCHES[@]}" -ne "$EXPECTED_PATCH_COUNT" ]]; then
  echo "Error: expected exactly $EXPECTED_PATCH_COUNT series patches (0001..0009), found ${#FOUND_PATCHES[@]} in $SCRIPT_DIR" >&2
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

if [[ -n "$(git -C "$TARGET" rev-parse --show-prefix)" || -d "$(git -C "$TARGET" rev-parse --path-format=absolute --git-path rebase-apply)" ]]; then
  echo "Error: use the Xolotl repository root with no git am/rebase in progress." >&2
  exit 1
fi
ORIG_XOLOTL_HEAD="$(git -C "$TARGET" rev-parse HEAD)"
ORIG_XOLOTL_REF="$(git -C "$TARGET" symbolic-ref -q --short HEAD || true)"
HEAD_SHORT="${ORIG_XOLOTL_HEAD:0:8}"
BASE_SHORT="${XOLOTL_BASE:0:8}"

# Require clean working trees before checking out tested base, dry-run, or apply
XOLOTL_DIRTY="$(git -C "$TARGET" status --porcelain)"
if [[ -n "$XOLOTL_DIRTY" ]]; then
  echo "Error: Xolotl working tree '$TARGET' is not clean. Commit or stash changes first." >&2
  echo "$XOLOTL_DIRTY" >&2
  exit 1
fi

DRY_RUN_BASE="$ORIG_XOLOTL_HEAD"
if [[ "$CHECKOUT_TESTED_BASE" -eq 1 ]]; then
  if ! git -C "$TARGET" cat-file -e "${XOLOTL_BASE}^{commit}" 2>/dev/null; then
    echo "Error: verified base commit $XOLOTL_BASE is not present in '$TARGET'." >&2
    echo "       Run 'git -C \"$TARGET\" fetch origin' and retry." >&2
    exit 1
  fi
  DRY_RUN_BASE="$XOLOTL_BASE"
elif [[ "$ORIG_XOLOTL_HEAD" != "$XOLOTL_BASE" ]]; then
  if [[ "$STRICT_BASE" -eq 1 ]]; then
    echo "Error: target Xolotl HEAD is $ORIG_XOLOTL_HEAD (expected verified base $XOLOTL_BASE)." >&2
    echo "       Re-run with --checkout-tested-base or drop --strict-base to attempt a 3-way apply." >&2
    exit 1
  fi
  echo "[INFO] Target HEAD ($HEAD_SHORT) differs from verified base ($BASE_SHORT); testing 3-way application..."
fi

LLAMA_DIR="$TARGET/third_party/llama.cpp"
ORIG_LLAMA_HEAD=""
if [[ "$WITH_LLAMA" -eq 1 ]]; then
  if [[ ! -d "$LLAMA_DIR" ]] || ! git -C "$LLAMA_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Error: '$LLAMA_DIR' is not a valid git working tree." >&2
    exit 1
  fi
  if [[ -n "$(git -C "$LLAMA_DIR" rev-parse --show-prefix)" ]]; then
    echo "Error: expected an independent llama.cpp checkout in $LLAMA_DIR." >&2
    exit 1
  fi
  ORIG_LLAMA_HEAD="$(git -C "$LLAMA_DIR" rev-parse HEAD)"
  if [[ "$ORIG_LLAMA_HEAD" != "$LLAMA_BASE" ]]; then
    if [[ "$ALLOW_LLAMA_BASE_MISMATCH" -eq 1 ]]; then
      echo "Warning: third_party/llama.cpp HEAD is $ORIG_LLAMA_HEAD (pinned base: $LLAMA_BASE); continuing due to --allow-llama-base-mismatch." >&2
    else
      echo "Error: third_party/llama.cpp HEAD is $ORIG_LLAMA_HEAD (expected pinned base $LLAMA_BASE)." >&2
      echo "       Run: git -C \"$LLAMA_DIR\" checkout $LLAMA_BASE" >&2
      echo "       Or pass --allow-llama-base-mismatch to override intentionally." >&2
      exit 1
    fi
  fi
  LLAMA_DIRTY="$(git -C "$LLAMA_DIR" status --porcelain)"
  if [[ -n "$LLAMA_DIRTY" ]]; then
    echo "Error: third_party/llama.cpp working tree '$LLAMA_DIR' is not clean. Commit or stash changes first." >&2
    echo "$LLAMA_DIRTY" >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 3. Pre-flight atomic dry-run in an isolated detached worktree (+ llama check)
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
      if [[ -d "$(git -C "$TARGET" rev-parse --path-format=absolute --git-path rebase-apply)" ]]; then
        git -C "$TARGET" am --abort || echo "Error: inspect git am state in $TARGET" >&2
      fi
      if [[ "$CHECKOUT_TESTED_BASE" -eq 1 && "$ORIG_XOLOTL_HEAD" != "$XOLOTL_BASE" ]]; then
        git -C "$TARGET" checkout "${ORIG_XOLOTL_REF:-$ORIG_XOLOTL_HEAD}"
      fi
      if [[ "$(git -C "$TARGET" rev-parse HEAD)" != "$ORIG_XOLOTL_HEAD" ]]; then
        echo "Error: inspect Xolotl HEAD (original $ORIG_XOLOTL_HEAD)" >&2
      fi
    fi
    if [[ "$LLAMA_MODIFIED" -eq 1 ]]; then
      git -C "$LLAMA_DIR" apply -R "$LLAMA_PATCH" || echo "Error: inspect llama.cpp before retrying" >&2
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
echo "Pre-flight: testing sequential git am --3way of all $EXPECTED_PATCH_COUNT patches at ${DRY_RUN_BASE:0:8} in temporary detached worktree ..."
git -C "$TARGET" worktree add --detach "$TMP_WT" "$DRY_RUN_BASE" >/dev/null 2>&1
if ! git -C "$TMP_WT" -c user.name="patch-check" -c user.email="patch-check@example.invalid" \
  -c commit.gpgsign=false am --3way "${PATCHES[@]}" >/dev/null; then
  echo "Error: 3-way patch dry-run failed against ${DRY_RUN_BASE:0:8}; target repository was left untouched." >&2
  echo "       Retry with --checkout-tested-base (verified base: $XOLOTL_BASE) or rebase the patches." >&2
  exit 1
fi
git -C "$TARGET" worktree remove --force "$TMP_WT" >/dev/null 2>&1
rm -rf "$TMP_WT"
git -C "$TARGET" worktree prune >/dev/null 2>&1 || true
TMP_WT=""
echo "OK: all $EXPECTED_PATCH_COUNT Xolotl patches apply cleanly in sequence."

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exit 0
fi

# ---------------------------------------------------------------------------
# 4. Apply patches (with automatic rollback via trap on any failure)
# ---------------------------------------------------------------------------
APPLYING=1

if [[ "$CHECKOUT_TESTED_BASE" -eq 1 && "$ORIG_XOLOTL_HEAD" != "$XOLOTL_BASE" ]]; then
  echo "Checking out verified base $XOLOTL_BASE in $TARGET ..."
  XOLOTL_MODIFIED=1
  git -C "$TARGET" checkout --detach "$XOLOTL_BASE"
fi

if [[ "$WITH_LLAMA" -eq 1 ]]; then
  echo "Applying vendored llama.cpp patch to $LLAMA_DIR ..."
  git -C "$LLAMA_DIR" apply "$LLAMA_PATCH"
  LLAMA_MODIFIED=1
fi

echo "Applying $EXPECTED_PATCH_COUNT Xolotl patches with git am --3way to $TARGET ..."
XOLOTL_MODIFIED=1
git -C "$TARGET" am --3way "${PATCHES[@]}"

APPLYING=0
echo "Done."
