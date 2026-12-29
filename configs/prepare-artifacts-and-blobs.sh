#!/usr/bin/env bash
set -euo pipefail

# Prepare reproducible routing artifacts and 4 KiB-aligned dual-NVMe expert blobs
# for DeepSeek-V4.1-Flash-1214 (ISTA-DASLab GSQ-RCO IQ2_XXS).
#
# Mode 1 (default):
#   Use the bundled artifacts/rank-ista-1214-opt.bin and artifacts/dspark-1214-opt-counts.txt,
#   copy them into <XOLOTL_DIR>/local/, build Primary (135 GiB, all 15,360 experts) and
#   Mirror (~78.15 GiB, 8,046 tail + 1,650 head) blobs with `ds41_generate --build-mirror`,
#   and byte-verify both blobs against the source GGUF with `--check-mirror`.
#
# Mode 2 (--regenerate-rank):
#   Collect a fresh STRATA_ROUTE_LOG by running a calibration corpus through `ds41_generate`
#   with `--no-enc-skip`, regenerate `rank.bin` via `tools/v41/engine/v41_rank_route_log.py`
#   (weighting each expert by its actual per-layer gate+up+down byte size), then build and
#   verify the Primary / Mirror blobs.
#
# Usage:
#   ./configs/prepare-artifacts-and-blobs.sh \
#     --xolotl-dir <XOLOTL_DIR> \
#     --model <MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf> \
#     --primary-out <PRIMARY_NVME_DIR/xolotl-opt-ista-1214.experts.primary> \
#     --mirror-out <MIRROR_NVME_DIR/xolotl-opt-ista-1214.experts.mirror> \
#     [--engram <MODEL_DIR/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf>] \
#     [--primary-gib 135] [--mirror-gib 79] \
#     [--regenerate-rank --calib-ids <TOKENS.i32>] \
#     [--route-log <PATH>] [--rank-out <PATH>] [--skip-blobs] [--skip-check]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BUNDLED_RANK="$REPO_ROOT/artifacts/rank-ista-1214-opt.bin"
BUNDLED_DSPARK="$REPO_ROOT/artifacts/dspark-1214-opt-counts.txt"
BUNDLED_RANK_SHA256="d4c581c093a3dec71ca323c6ed5efa05a9b36ca014c4b1c4d2f18079da176c9b"
BUNDLED_DSPARK_SHA256="ece45cac19c8c79c9a7ce32384fd94aa9d121fbcd7f0e940c20fa6c42869b0fe"

XOLOTL_DIR=""
MODEL=""
ENGRAM=""
PRIMARY_OUT=""
MIRROR_OUT=""
PRIMARY_GIB="135"
MIRROR_GIB="79"
REGEN_RANK=0
CALIB_IDS=""
ROUTE_LOG=""
RANK_OUT=""
SKIP_BLOBS=0
SKIP_CHECK=0

usage() {
  sed -n '3,29p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --xolotl-dir) XOLOTL_DIR="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --engram) ENGRAM="$2"; shift 2 ;;
    --primary-out) PRIMARY_OUT="$2"; shift 2 ;;
    --mirror-out) MIRROR_OUT="$2"; shift 2 ;;
    --primary-gib) PRIMARY_GIB="$2"; shift 2 ;;
    --mirror-gib) MIRROR_GIB="$2"; shift 2 ;;
    --regenerate-rank) REGEN_RANK=1; shift ;;
    --calib-ids) CALIB_IDS="$2"; shift 2 ;;
    --route-log) ROUTE_LOG="$2"; shift 2 ;;
    --rank-out) RANK_OUT="$2"; shift 2 ;;
    --skip-blobs) SKIP_BLOBS=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "$XOLOTL_DIR" || -z "$MODEL" ]]; then
  echo "Error: --xolotl-dir and --model are required." >&2
  usage >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "Error: model file not found: $MODEL" >&2
  exit 1
fi

ENGINE="${STRATA_BUILD_DIR:-$XOLOTL_DIR/build-xolotl}/ds41_generate"
if [[ ! -x "$ENGINE" ]]; then
  echo "Error: ds41_generate not found or not executable: $ENGINE" >&2
  echo "       Build first with ./configs/build-rtx5090.sh \"$XOLOTL_DIR\"" >&2
  exit 1
fi

mkdir -p "$XOLOTL_DIR/local"
RANK_PATH="${RANK_OUT:-$XOLOTL_DIR/local/rank-ista-1214-opt.bin}"
DSPARK_DST="$XOLOTL_DIR/local/dspark-1214-opt-counts.txt"

# Copy & verify bundled DSpark routing counts (regeneration instructions: artifacts/README.md)
if [[ -f "$BUNDLED_DSPARK" ]]; then
  actual_ds="$(sha256sum "$BUNDLED_DSPARK" | awk '{print $1}')"
  if [[ "$actual_ds" != "$BUNDLED_DSPARK_SHA256" ]]; then
    echo "Error: bundled dspark counts SHA-256 mismatch: $actual_ds" >&2
    exit 1
  fi
  cp "$BUNDLED_DSPARK" "$DSPARK_DST"
  echo "OK: copied $DSPARK_DST (SHA-256 verified)."
fi

# ---------------------------------------------------------------------------
# Step 1: Obtain rank.bin (bundled or regenerated via STRATA_ROUTE_LOG)
# ---------------------------------------------------------------------------
if [[ "$REGEN_RANK" -eq 1 ]]; then
  if [[ -z "$CALIB_IDS" ]]; then
    CALIB_IDS="$REPO_ROOT/benchmarks/scripts/ppl_corpus/eval_mixed.i32"
  fi
  if [[ ! -f "$CALIB_IDS" ]]; then
    echo "Error: calibration token file not found: $CALIB_IDS" >&2
    exit 1
  fi
  LOG_PATH="${ROUTE_LOG:-$XOLOTL_DIR/local/route-calib.log}"
  rm -f "$LOG_PATH"
  echo "Collecting STRATA_ROUTE_LOG into $LOG_PATH (corpus: $CALIB_IDS) ..."
  EXTRA_ARGS=()
  if [[ -n "$ENGRAM" ]]; then
    EXTRA_ARGS+=(--engram "$ENGRAM")
  fi
  STRATA_ROUTE_LOG="$LOG_PATH" "$ENGINE" \
    -m "$MODEL" \
    --backend cuda --experts gpu \
    "${EXTRA_ARGS[@]}" \
    --no-enc-skip --ctx 8192 -n 0 \
    --ids-file "$CALIB_IDS"

  PY="${XOLOTL_DIR}/.venv/bin/python"
  if [[ ! -x "$PY" ]]; then
    PY="python3"
  fi
  echo "Generating per-layer byte-weighted rank file with v41_rank_route_log.py ..."
  "$PY" "$XOLOTL_DIR/tools/v41/engine/v41_rank_route_log.py" \
    --log "$LOG_PATH" \
    --gguf "$MODEL" \
    --out "$RANK_PATH"
else
  if [[ ! -f "$BUNDLED_RANK" ]]; then
    echo "Error: bundled rank file not found: $BUNDLED_RANK" >&2
    exit 1
  fi
  actual_rk="$(sha256sum "$BUNDLED_RANK" | awk '{print $1}')"
  if [[ "$actual_rk" != "$BUNDLED_RANK_SHA256" ]]; then
    echo "Error: bundled rank file SHA-256 mismatch: $actual_rk" >&2
    exit 1
  fi
  cp "$BUNDLED_RANK" "$RANK_PATH"
  echo "OK: copied $RANK_PATH (SHA-256 verified)."
fi

if [[ "$SKIP_BLOBS" -eq 1 ]]; then
  echo "Skipping blob build (--skip-blobs)."
  exit 0
fi

if [[ -z "$PRIMARY_OUT" || -z "$MIRROR_OUT" ]]; then
  echo "Error: --primary-out and --mirror-out are required unless --skip-blobs is set." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Step 2: Keep the full rank for Primary and runtime placement. The engine
# reverses --rank, so store the head in reverse before the original tail.
# A larger byte cap alone would select the wrong experts.
# ---------------------------------------------------------------------------
if [[ -e "$MIRROR_OUT" || -L "$MIRROR_OUT" || "$(realpath -m -- "$MIRROR_OUT")" == "$(realpath -m -- "$PRIMARY_OUT")" ]]; then
  echo "Error: choose a new mirror path separate from Primary: $MIRROR_OUT" >&2
  exit 1
fi
MIRROR_RANK=$(mktemp)
trap 'rm -f -- "$MIRROR_RANK"' EXIT
python3 - "$RANK_PATH" "$MIRROR_RANK" <<'PY'
from pathlib import Path
import struct
import sys

pair = struct.Struct("<ii")
rank = list(pair.iter_unpack(Path(sys.argv[1]).read_bytes()))
if len(rank) != 15360 or len(set(rank)) != 15360:
    sys.exit("Expected a complete rank of 15,360 distinct experts")
selected = rank[:1650][::-1] + rank[-8046:]
Path(sys.argv[2]).write_bytes(b"".join(pair.pack(*key) for key in selected))
PY

# Check membership even when the caller skips the full GGUF byte comparison.
check_index() {
  python3 - "$1" "$2" <<'PY'
from pathlib import Path
import struct
import sys

expected = list(struct.iter_unpack("<ii", Path(sys.argv[2]).read_bytes()))
with open(sys.argv[1], "rb") as blob:
    magic, _, count, _ = struct.unpack("<8sQQQ", blob.read(32))
    if magic != b"S41MIRR1" or count != len(expected):
        sys.exit(f"{blob.name}: expected {len(expected)} experts, check the file and capacity cap")
    actual = list(struct.iter_unpack("<ii8x", blob.read(16 * count)))
    if actual != expected[::-1]:
        sys.exit(f"{blob.name}: unexpected expert index")
    print(f"OK: {count:,} expert IDs and order verified in {blob.name}")
PY
}

if [[ -f "$PRIMARY_OUT" ]]; then
  echo "Using existing Primary blob: $PRIMARY_OUT"
elif [[ -e "$PRIMARY_OUT" || -L "$PRIMARY_OUT" ]]; then
  echo "Error: invalid Primary path: $PRIMARY_OUT" >&2
  exit 1
else
  echo "Building Primary aligned blob ($PRIMARY_GIB GiB cap, all 15,360 experts): $PRIMARY_OUT"
  "$ENGINE" -m "$MODEL" --rank "$RANK_PATH" --build-mirror "$PRIMARY_OUT" --mirror-gib "$PRIMARY_GIB"
fi
check_index "$PRIMARY_OUT" "$RANK_PATH"

echo "Building Mirror aligned blob ($MIRROR_GIB GiB cap, 9,696 experts): $MIRROR_OUT"
"$ENGINE" -m "$MODEL" --rank "$MIRROR_RANK" --build-mirror "$MIRROR_OUT" --mirror-gib "$MIRROR_GIB"
check_index "$MIRROR_OUT" "$MIRROR_RANK"

# ---------------------------------------------------------------------------
# Step 3: Verify both blobs byte-for-byte against the source GGUF
# ---------------------------------------------------------------------------
if [[ "$SKIP_CHECK" -eq 0 ]]; then
  echo "Checking Primary blob byte-for-byte against source GGUF ..."
  "$ENGINE" -m "$MODEL" --check-mirror "$PRIMARY_OUT"
  echo "Checking Mirror blob byte-for-byte against source GGUF ..."
  "$ENGINE" -m "$MODEL" --check-mirror "$MIRROR_OUT"
  echo "OK: Primary and Mirror blobs passed --check-mirror verification."
fi

echo "Done."
