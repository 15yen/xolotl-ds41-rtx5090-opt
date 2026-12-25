#!/usr/bin/env bash
set -euo pipefail

# Export the sanitized topic patch series (000*.patch) from a patched Xolotl worktree
# into patches/ and automatically update XOLOTL_BASE + EXPECTED_SHA256 in apply-patches.sh.
#
# Usage:
#   ./patches/sync-from-worktree.sh [--base <ref>] [--branch <ref>] [--dry-run] <XOLOTL_WORKTREE_DIR>
#
# Defaults:
#   --base   main
#   --branch HEAD
#
# Notes:
#   - Rewrites each patch's `From:` header line to `From: xolotl-opt <xolotl-opt@localhost>`
#     so personal names/emails are never written to patches/.
#   - Never modifies <XOLOTL_WORKTREE_DIR>.
#   - Never runs git commit or git push in this repository.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPLY_SCRIPT="$SCRIPT_DIR/apply-patches.sh"
SANITIZED_FROM="From: xolotl-opt <xolotl-opt@localhost>"

BASE_REF="main"
BRANCH_REF="HEAD"
DRY_RUN=0
WORKTREE_DIR=""

usage() {
  sed -n '3,19p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE_REF="$2"; shift 2 ;;
    --branch) BRANCH_REF="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "$WORKTREE_DIR" ]]; then
        echo "Error: unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      WORKTREE_DIR="$1"
      shift
      ;;
  esac
done

if [[ -z "$WORKTREE_DIR" ]]; then
  echo "Error: <XOLOTL_WORKTREE_DIR> is required." >&2
  usage >&2
  exit 1
fi

if [[ ! -d "$WORKTREE_DIR" ]] || ! git -C "$WORKTREE_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Error: '$WORKTREE_DIR' is not a valid git working tree." >&2
  exit 1
fi

if [[ ! -f "$APPLY_SCRIPT" ]]; then
  echo "Error: missing $APPLY_SCRIPT" >&2
  exit 1
fi

BASE_SHA="$(git -C "$WORKTREE_DIR" rev-parse "${BASE_REF}^{commit}")"
BRANCH_SHA="$(git -C "$WORKTREE_DIR" rev-parse "${BRANCH_REF}^{commit}")"
COMMIT_COUNT="$(git -C "$WORKTREE_DIR" rev-list --count "${BASE_SHA}..${BRANCH_SHA}")"

if [[ "$COMMIT_COUNT" -eq 0 ]]; then
  echo "Error: no commits found in range ${BASE_REF}..${BRANCH_REF} (${BASE_SHA}..${BRANCH_SHA})." >&2
  exit 1
fi

TMP_EXPORT="$(mktemp -d "${TMPDIR:-/tmp}/xolotl-patch-export.XXXXXX")"
trap 'rm -rf "$TMP_EXPORT"' EXIT

git -C "$WORKTREE_DIR" format-patch -q "${BASE_SHA}..${BRANCH_SHA}" -o "$TMP_EXPORT"

mapfile -t EXPORTED < <(find "$TMP_EXPORT" -maxdepth 1 -name '000*.patch' | sort)
if [[ "${#EXPORTED[@]}" -ne "$COMMIT_COUNT" ]]; then
  echo "Error: expected $COMMIT_COUNT exported patches, found ${#EXPORTED[@]}." >&2
  exit 1
fi

# Sanitize the commit header `From:` line (before the first `---` divider) in each patch
python3 - "$TMP_EXPORT" "$SANITIZED_FROM" <<'PY'
import sys
from pathlib import Path

export_dir = Path(sys.argv[1])
sanitized_from = sys.argv[2]

for p in sorted(export_dir.glob("000*.patch")):
    lines = p.read_text(encoding="utf-8", errors="surrogateescape").splitlines(keepends=True)
    in_header = True
    replaced = False
    out = []
    for line in lines:
        if in_header and line.rstrip("\r\n") == "---":
            in_header = False
        if in_header and not replaced and line.startswith("From: "):
            ending = "\r\n" if line.endswith("\r\n") else "\n"
            out.append(sanitized_from + ending)
            replaced = True
        else:
            out.append(line)
    p.write_text("".join(out), encoding="utf-8", errors="surrogateescape")
PY

echo "Source worktree : $WORKTREE_DIR"
echo "Base commit     : $BASE_SHA ($BASE_REF)"
echo "Branch commit   : $BRANCH_SHA ($BRANCH_REF)"
echo "Patch count     : ${#EXPORTED[@]}"
echo "Commits:"
git -C "$WORKTREE_DIR" log --reverse --oneline "${BASE_SHA}..${BRANCH_SHA}" | sed 's/^/  /'
echo ""
echo "Exported SHA-256:"
for p in "${EXPORTED[@]}"; do
  name="$(basename "$p")"
  sha="$(sha256sum "$p" | awk '{print $1}')"
  echo "  $sha  $name"
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] No files were modified."
  exit 0
fi

# Replace 000*.patch in patches/
rm -f "$SCRIPT_DIR"/000*.patch
for p in "${EXPORTED[@]}"; do
  cp "$p" "$SCRIPT_DIR/$(basename "$p")"
done

# Update XOLOTL_BASE, EXPECTED_PATCH_COUNT, EXPECTED_SHA256, and PATCH_NAMES in apply-patches.sh
python3 - "$APPLY_SCRIPT" "$SCRIPT_DIR" "$BASE_SHA" <<'PY'
import hashlib
import re
import sys
from pathlib import Path

apply_path = Path(sys.argv[1])
patch_dir = Path(sys.argv[2])
base_sha = sys.argv[3]

series = sorted(patch_dir.glob("000*.patch"))
llama_patch = patch_dir / "llama.cpp-6050b467-full.patch"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

text = apply_path.read_text(encoding="utf-8")

# Update comment header base SHA
text, n_cmt = re.subn(
    r"^(#\s+Indras-Mirror/Xolotl\s*:\s*)[0-9a-f]{40}\s*$",
    rf"\g<1>{base_sha}",
    text,
    count=1,
    flags=re.MULTILINE,
)

# Update XOLOTL_BASE variable
text, n_base = re.subn(
    r'^(XOLOTL_BASE=")[0-9a-f]{40}(")\s*$',
    rf"\g<1>{base_sha}\g<2>",
    text,
    count=1,
    flags=re.MULTILINE,
)
if n_base != 1:
    raise RuntimeError(f"Failed to update XOLOTL_BASE in {apply_path}")

# Update EXPECTED_PATCH_COUNT variable
text, n_cnt = re.subn(
    r"^(EXPECTED_PATCH_COUNT=)\d+\s*$",
    rf"\g<1>{len(series)}",
    text,
    count=1,
    flags=re.MULTILINE,
)
if n_cnt != 1:
    raise RuntimeError(f"Failed to update EXPECTED_PATCH_COUNT in {apply_path}")

# Rebuild EXPECTED_SHA256 block
sha_lines = ["declare -A EXPECTED_SHA256=("]
for p in series:
    sha_lines.append(f'  ["{p.name}"]="{sha256_file(p)}"')
if llama_patch.is_file():
    sha_lines.append(f'  ["{llama_patch.name}"]="{sha256_file(llama_patch)}"')
sha_lines.append(")")
text, n_sha = re.subn(
    r"^declare -A EXPECTED_SHA256=\(\n.*?\n\)",
    "\n".join(sha_lines),
    text,
    count=1,
    flags=re.MULTILINE | re.DOTALL,
)
if n_sha != 1:
    raise RuntimeError(f"Failed to update EXPECTED_SHA256 in {apply_path}")

# Rebuild PATCH_NAMES block
name_lines = ["PATCH_NAMES=("]
for p in series:
    name_lines.append(f'  "{p.name}"')
name_lines.append(")")
text, n_names = re.subn(
    r"^PATCH_NAMES=\(\n.*?\n\)",
    "\n".join(name_lines),
    text,
    count=1,
    flags=re.MULTILINE | re.DOTALL,
)
if n_names != 1:
    raise RuntimeError(f"Failed to update PATCH_NAMES in {apply_path}")

apply_path.write_text(text, encoding="utf-8")
PY

echo ""
echo "Updated $SCRIPT_DIR/000*.patch and $APPLY_SCRIPT (XOLOTL_BASE=$BASE_SHA)."
