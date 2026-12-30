#!/usr/bin/env bash
set -euo pipefail

# Apply the RTX 5090 optimization series (and optional vendored llama.cpp patches)
# onto an Indras-Mirror/Xolotl checkout with strict integrity checks,
# atomic pre-flight 3-way dry-run validation, and automatic rollback on failure.
#
# Usage:
#   ./patches/apply-patches.sh [options] <path-to-xolotl-repo>
#   ./patches/apply-patches.sh --print-tested-base
#
# Options:
#   --check                     Verify patch checksums and dry-run in a temporary detached worktree only
#   --with-llama-cpp            Also verify/apply the vendored third_party/llama.cpp patch series
#   --strict-base               Require Xolotl HEAD == XOLOTL_BASE
#   --allow-base-mismatch       Backward-compatibility flag for Xolotl base only (3-way dry-run is now the default)
#   --allow-llama-base-mismatch Allow third_party/llama.cpp HEAD != LLAMA_BASE (strict pin is enforced by default)
#   --checkout-tested-base      Check out XOLOTL_BASE before applying (with --check, dry-run against it without moving HEAD)
#   --print-tested-base         Print XOLOTL_BASE and exit 0
#   -h, --help                  Show this help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XOLOTL_BASE="9325d07c0442c4478e37bdb08be7552303f2bdc3"
LLAMA_BASE="6050b467c07a95c7b87debd4ddac2f8ba8d9b807"
EXPECTED_PATCH_COUNT=22
LLAMA_PATCH_NAMES=(
  "llama.cpp-6050b467-full.patch"
  "llama.cpp-6050b467-01-attention-reuse-keys-and-expand-selected-rows.patch"
  "llama.cpp-6050b467-02-decode-share-router-and-quantized-vector-loads.patch"
  "llama.cpp-6050b467-03-prefill-tune-quantized-tiles-and-state-updates.patch"
)

declare -A EXPECTED_SHA256=(
  ["0001-opt-compat-GSQ-RCO-IQ1_M-vision-bias-support-and-nat.patch"]="0e68eaece4282b50255f9a6a38700cc02335521b5a5cb914e98de4be5791fa27"
  ["0002-opt-engram-Zen-5-AVX-512-IQ4_NL-dequantization-and-S.patch"]="28156ffd9d30fc9eab26e3b68d6285f4cdf322853fd1737c33578e381dc9c220"
  ["0003-opt-moe-partial-VRAM-resident-skip-and-tail-protecti.patch"]="89b49c9f486183c95594b227d690af959fab3271587966d6f6955ed9d6dfb293"
  ["0004-opt-prefill-async-multi-span-dense-batching-upload_s.patch"]="c1fa154a741ca5067bba93d89b8c75e91482f11fde777e70973781f265088d54"
  ["0005-opt-decode-fast-async-DSpark-zero-sync-pass_v-taps-c.patch"]="6420f51c11faae8003c6b2a7b2da725715604667d652f8484f3a6a5ba3490cdb"
  ["0006-opt-exact-zero-copy-D3-O_DIRECT-device-direct-pass_v.patch"]="33991344bc18ca9d01d5992614a5f7e8f4c92270d64fa8aab6fdcd28624808f6"
  ["0007-opt-lora-full-82-projection-FP32-lora-with-engram_kv.patch"]="273916225670a209d77bee37f24af62102523384a87a0f06c045e4d3109d4489"
  ["0008-Opt-v5-speedups-for-DS4.1-prefill-and-multi-token-de.patch"]="090f81dd66a8c86989044707831f0d1d578c87e09305a42de17229a3b4bc2425"
  ["0009-Opt-v5-discard-pending-multi-token-prefetch-on-Atten.patch"]="4469e78d71db3fc5755dc83fb72e20dbcda916b386e1ec170557e1a9dfb1db8b"
  ["0010-opt-prefill-improve-MMQ-dense-and-Engram-paths.patch"]="4128ba84818d866b2b314b19343f53c8a936eac2a10d0daf8106e134e4e2c840"
  ["0011-opt-dspark-cache-converted-draft-weights.patch"]="e23f3ef2d1b08a707eb9ba6a7bd30e02adead773c5e24eb8e64a8c8ca3ef2bf3"
  ["0012-opt-moe-reuse-transfers-and-bound-host-retention.patch"]="88c610bd444579f5a16fa9b71ff74972de2cefe956dfbc9ed8a61a4cf85bc14f"
  ["0013-opt-prefill-share-inputs-and-pack-Engram-transfers.patch"]="b0720cc41f66a77ee48d3ea0f97d6d5bf0cca0e6d1e5b318f0062dbcd97a5973"
  ["0014-opt-moe-overlap-reads-and-restore-expert-cache-slots.patch"]="4e14d4b7d768a3038974b6624ff0b5a76cdbde4fbded187b54bd9ead6167edcf"
  ["0015-opt-dspark-overlap-loading-and-speed-up-sampling.patch"]="8ad399161888503345971231069a430625f806d48f5bab0315646a6223668e3b"
  ["0016-opt-decode-reuse-history-and-tune-draft-length.patch"]="dcfd16769737b59622035c61140e7e6c8d4c6b9f3049b0cf519d8e949028ddb7"
  ["0017-opt-tokenizer-reuse-repeated-text-between-numbers.patch"]="3bb23f1c8da9dc76590100bce98336cedaa52bd5bc819410e0d5c497a67e4d47"
  ["0018-opt-prefill-pipeline-and-fuse-expert-projections.patch"]="b0584a0b98513fa238190eb07268e044f4da9d45042d288316f7c2e5b4b36e6a"
  ["0019-opt-decode-tune-IQ-tiles-and-rank-expert-predictions.patch"]="d008ae8aad940775002f66f16d2e3a0d00b492ad26280f22eb4c5f9e162779b8"
  ["0020-opt-moe-submit-short-transfers-in-read-order.patch"]="9b3447f6670a7150316836c28a2cce627b9cf6ec1d5e67e0a9d3e829f431a84d"
  ["0021-opt-moe-reuse-staging-space-and-evicted-weights.patch"]="8bcc345249fc5c2391a0f37e1a7737ba15119e68bf3d67274533862049846fc5"
  ["0022-opt-moe-retain-frequent-reads-within-host-limits.patch"]="7c085d21a25419bb5a5bf35a3efe357be4ffd9fb1e6456b9a8d63a54d034bb80"
  ["llama.cpp-6050b467-full.patch"]="b42b6e2377d9e4e0db81eba59168f5b0f4999ab688421c5c8709b7bbabc1aa27"
  ["llama.cpp-6050b467-01-attention-reuse-keys-and-expand-selected-rows.patch"]="16a020be0e432e57bf462d7ff2e0e74be9baaf097ad0d2ccf9a1e40372ecfb38"
  ["llama.cpp-6050b467-02-decode-share-router-and-quantized-vector-loads.patch"]="ff7f734e02ceb142653558844d0307e8c51a276511200d90f22d5eda0e5a5f38"
  ["llama.cpp-6050b467-03-prefill-tune-quantized-tiles-and-state-updates.patch"]="363a7fd96891f7b4fc899534f77896579cdad20db8215e3a2fe1116817e71078"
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
  "0010-opt-prefill-improve-MMQ-dense-and-Engram-paths.patch"
  "0011-opt-dspark-cache-converted-draft-weights.patch"
  "0012-opt-moe-reuse-transfers-and-bound-host-retention.patch"
  "0013-opt-prefill-share-inputs-and-pack-Engram-transfers.patch"
  "0014-opt-moe-overlap-reads-and-restore-expert-cache-slots.patch"
  "0015-opt-dspark-overlap-loading-and-speed-up-sampling.patch"
  "0016-opt-decode-reuse-history-and-tune-draft-length.patch"
  "0017-opt-tokenizer-reuse-repeated-text-between-numbers.patch"
  "0018-opt-prefill-pipeline-and-fuse-expert-projections.patch"
  "0019-opt-decode-tune-IQ-tiles-and-rank-expert-predictions.patch"
  "0020-opt-moe-submit-short-transfers-in-read-order.patch"
  "0021-opt-moe-reuse-staging-space-and-evicted-weights.patch"
  "0022-opt-moe-retain-frequent-reads-within-host-limits.patch"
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
# 1. Verify patch set completeness & SHA-256 checksums
# ---------------------------------------------------------------------------
if ! command -v sha256sum >/dev/null 2>&1; then
  echo "Error: sha256sum is required for patch integrity verification." >&2
  exit 1
fi

mapfile -t FOUND_PATCHES < <(find "$SCRIPT_DIR" -maxdepth 1 -name '[0-9][0-9][0-9][0-9]-*.patch' | sort)
if [[ "${#FOUND_PATCHES[@]}" -ne "$EXPECTED_PATCH_COUNT" ]]; then
  echo "Error: expected exactly $EXPECTED_PATCH_COUNT series patches, found ${#FOUND_PATCHES[@]} in $SCRIPT_DIR" >&2
  exit 1
fi

mapfile -t FOUND_LLAMA < <(find "$SCRIPT_DIR" -maxdepth 1 -name 'llama.cpp-*.patch' | sort)
if [[ "${#FOUND_LLAMA[@]}" -ne "${#LLAMA_PATCH_NAMES[@]}" ]]; then
  echo "Error: expected ${#LLAMA_PATCH_NAMES[@]} llama.cpp patches, found ${#FOUND_LLAMA[@]}." >&2
  exit 1
fi

PATCHES=()
LLAMA_PATCHES=()
for name in "${PATCH_NAMES[@]}" "${LLAMA_PATCH_NAMES[@]}"; do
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
  if [[ "$name" == llama.cpp-* ]]; then
    LLAMA_PATCHES+=("$p")
  else
    PATCHES+=("$p")
  fi
done
echo "OK: verified $EXPECTED_PATCH_COUNT Xolotl and ${#LLAMA_PATCHES[@]} llama.cpp patches (SHA-256)."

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
LLAMA_PATCH=""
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
  if [[ -n "$LLAMA_PATCH" ]]; then
    rm -f -- "$LLAMA_PATCH"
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
  # One input lets git apply check dependent changes in sequence, write
  # them atomically and reverse them in the correct order on rollback.
  LLAMA_PATCH="$(mktemp "${TMPDIR:-/tmp}/xolotl-llama.XXXXXX")"
  cat "${LLAMA_PATCHES[@]}" > "$LLAMA_PATCH"
  echo "Pre-flight: checking llama.cpp patches against $LLAMA_DIR ..."
  git -C "$LLAMA_DIR" apply --check "$LLAMA_PATCH"
  echo "OK: llama.cpp patches apply cleanly."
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
  echo "Applying vendored llama.cpp patches to $LLAMA_DIR ..."
  git -C "$LLAMA_DIR" apply "$LLAMA_PATCH"
  LLAMA_MODIFIED=1
fi

echo "Applying $EXPECTED_PATCH_COUNT Xolotl patches with git am --3way to $TARGET ..."
XOLOTL_MODIFIED=1
git -C "$TARGET" am --3way "${PATCHES[@]}"

APPLYING=0
echo "Done."
