#!/usr/bin/env bash
set -euo pipefail

# Export the sanitized topic patch series ([0-9][0-9][0-9][0-9]-*.patch) from a patched Xolotl worktree
# into patches/ and automatically update XOLOTL_BASE + EXPECTED_SHA256 in apply-patches.sh.
#
# Safety checks enforced before touching patches/:
#   1. Companion llama.cpp cumulative patch must exist and be non-empty.
#   2. BASE_SHA must be an ancestor of BRANCH_SHA (prevents exporting from an un-rebased branch).
#   3. BASE_SHA..BRANCH_SHA must be linear (no merge commits).
#   4. Staged patches + updated apply-patches.sh are ALWAYS verified on a clean temporary detached
#      worktree at BASE_SHA (regardless of whether <XOLOTL_WORKTREE_DIR> is dirty), running the
#      staged apply-patches.sh (--strict-base --check and real apply, including --with-llama-cpp
#      when third_party/llama.cpp is available at LLAMA_BASE), and checking that HEAD^{tree}
#      matches BRANCH_SHA^{tree} bit-for-bit.
#   5. Production files are replaced transactionally via same-filesystem staging + mv with
#      automatic rollback on any failure.
#
# Usage:
#   ./patches/sync-from-worktree.sh [--base <ref>] [--branch <ref>] [--dry-run] [--update-llama-sha] <XOLOTL_WORKTREE_DIR>
#
# Defaults:
#   --base   main
#   --branch HEAD
#
# Options:
#   --update-llama-sha  Allow updating EXPECTED_SHA256["llama.cpp-6050b467-full.patch"] in
#                       apply-patches.sh (requires <XOLOTL_WORKTREE_DIR>/third_party/llama.cpp
#                       at LLAMA_BASE for --with-llama-cpp verification).
#
# Notes:
#   - Rewrites each patch's `From:` header line to `From: xolotl-opt <xolotl-opt@localhost>`
#     so personal names/emails are never written to patches/.
#   - Never modifies <XOLOTL_WORKTREE_DIR> files or .git/config.
#   - Never runs git commit or git push in this repository.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPLY_SCRIPT="$SCRIPT_DIR/apply-patches.sh"
LLAMA_PATCH_NAME="llama.cpp-6050b467-full.patch"
LLAMA_PATCH_PATH="$SCRIPT_DIR/$LLAMA_PATCH_NAME"
SANITIZED_FROM="From: xolotl-opt <xolotl-opt@localhost>"

BASE_REF="main"
BRANCH_REF="HEAD"
DRY_RUN=0
UPDATE_LLAMA_SHA=0
WORKTREE_DIR=""

usage() {
  sed -n '3,34p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base) BASE_REF="$2"; shift 2 ;;
    --branch) BRANCH_REF="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --update-llama-sha) UPDATE_LLAMA_SHA=1; shift ;;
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
WORKTREE_DIR="$(cd "$WORKTREE_DIR" && pwd)"

if [[ ! -f "$APPLY_SCRIPT" ]]; then
  echo "Error: missing $APPLY_SCRIPT" >&2
  exit 1
fi

# 1. Require companion llama.cpp cumulative patch to exist and be non-empty
if [[ ! -f "$LLAMA_PATCH_PATH" || ! -s "$LLAMA_PATCH_PATH" ]]; then
  echo "[ERROR] Missing or empty required companion patch: $LLAMA_PATCH_PATH" >&2
  exit 1
fi

BASE_SHA="$(git -C "$WORKTREE_DIR" rev-parse "${BASE_REF}^{commit}")"
BRANCH_SHA="$(git -C "$WORKTREE_DIR" rev-parse "${BRANCH_REF}^{commit}")"

# 2. Ancestor check: prevent exporting from an un-rebased branch
if ! git -C "$WORKTREE_DIR" merge-base --is-ancestor "$BASE_SHA" "$BRANCH_SHA"; then
  echo "[ERROR] Branch '$BRANCH_REF' ($BRANCH_SHA) is not based on '$BASE_REF' ($BASE_SHA). Rebase '$BRANCH_REF' onto '$BASE_REF' first." >&2
  exit 1
fi

# 3. Linear history check: reject merge commits in range
MERGES="$(git -C "$WORKTREE_DIR" rev-list --merges "${BASE_SHA}..${BRANCH_SHA}")"
if [[ -n "$MERGES" ]]; then
  echo "[ERROR] Merge commit(s) detected in ${BASE_REF}..${BRANCH_REF}; linear patch series required:" >&2
  git -C "$WORKTREE_DIR" log --oneline --merges "${BASE_SHA}..${BRANCH_SHA}" >&2
  exit 1
fi

COMMIT_COUNT="$(git -C "$WORKTREE_DIR" rev-list --count "${BASE_SHA}..${BRANCH_SHA}")"
if [[ "$COMMIT_COUNT" -eq 0 ]]; then
  echo "Error: no commits found in range ${BASE_REF}..${BRANCH_REF} (${BASE_SHA}..${BRANCH_SHA})." >&2
  exit 1
fi

TMP_STAGE=""
TMP_WT=""
TMP_LLAMA_WT=""
SRC_LLAMA_DIR=""
SWAP_NEW_DIR=""
SWAP_BACKUP_DIR=""
ROLLBACK_NEEDED=0

cleanup() {
  local rc=$?
  set +e
  if [[ "$ROLLBACK_NEEDED" -eq 1 && -n "$SWAP_BACKUP_DIR" && -d "$SWAP_BACKUP_DIR" ]]; then
    echo "[ERROR] Swap failed (exit $rc); rolling back $SCRIPT_DIR ..." >&2
    rm -f "$SCRIPT_DIR"/[0-9][0-9][0-9][0-9]-*.patch >/dev/null 2>&1 || true
    for bf in "$SWAP_BACKUP_DIR"/[0-9][0-9][0-9][0-9]-*.patch; do
      [[ -e "$bf" ]] && mv -f "$bf" "$SCRIPT_DIR/$(basename "$bf")" >/dev/null 2>&1 || true
    done
    if [[ -f "$SWAP_BACKUP_DIR/apply-patches.sh" ]]; then
      cp -pf "$SWAP_BACKUP_DIR/apply-patches.sh" "$SCRIPT_DIR/apply-patches.sh" >/dev/null 2>&1 || true
      chmod +x "$SCRIPT_DIR/apply-patches.sh" >/dev/null 2>&1 || true
    fi
    echo "  rollback complete." >&2
  fi
  if [[ -n "$TMP_LLAMA_WT" && -n "$SRC_LLAMA_DIR" ]]; then
    git -C "$SRC_LLAMA_DIR" worktree remove --force "$TMP_LLAMA_WT" >/dev/null 2>&1 || true
    rm -rf "$TMP_LLAMA_WT" >/dev/null 2>&1 || true
    git -C "$SRC_LLAMA_DIR" worktree prune >/dev/null 2>&1 || true
  fi
  if [[ -n "$TMP_WT" ]]; then
    git -C "$TMP_WT" am --abort >/dev/null 2>&1 || true
    git -C "$WORKTREE_DIR" worktree remove --force "$TMP_WT" >/dev/null 2>&1 || true
    rm -rf "$TMP_WT" >/dev/null 2>&1 || true
    git -C "$WORKTREE_DIR" worktree prune >/dev/null 2>&1 || true
  fi
  if [[ -n "$TMP_STAGE" ]]; then
    rm -rf "$TMP_STAGE" >/dev/null 2>&1 || true
  fi
  if [[ -n "$SWAP_NEW_DIR" ]]; then
    rm -rf "$SWAP_NEW_DIR" >/dev/null 2>&1 || true
  fi
  if [[ -n "$SWAP_BACKUP_DIR" ]]; then
    rm -rf "$SWAP_BACKUP_DIR" >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap cleanup EXIT

TMP_STAGE="$(mktemp -d "${TMPDIR:-/tmp}/xolotl-patch-stage.XXXXXX")"
git -C "$WORKTREE_DIR" format-patch -q "${BASE_SHA}..${BRANCH_SHA}" -o "$TMP_STAGE"

mapfile -t EXPORTED < <(find "$TMP_STAGE" -maxdepth 1 -name '[0-9][0-9][0-9][0-9]-*.patch' | sort)
if [[ "${#EXPORTED[@]}" -ne "$COMMIT_COUNT" ]]; then
  echo "Error: expected $COMMIT_COUNT exported patches, found ${#EXPORTED[@]}." >&2
  exit 1
fi

# Sanitize the commit header `From:` line (before the first `---` divider) in each staged patch
python3 - "$TMP_STAGE" "$SANITIZED_FROM" <<'PY'
import sys
from pathlib import Path

export_dir = Path(sys.argv[1])
sanitized_from = sys.argv[2]

for p in sorted(export_dir.glob("[0-9][0-9][0-9][0-9]-*.patch")):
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

# Keep the cumulative patch and its ordered follow-ups in the staged check.
for p in "$SCRIPT_DIR"/llama.cpp-*.patch; do
  ln -s "$p" "$TMP_STAGE/$(basename "$p")"
done
STAGED_APPLY="$TMP_STAGE/apply-patches.sh"
cp -p "$APPLY_SCRIPT" "$STAGED_APPLY"

LLAMA_BASE="$(python3 - "$STAGED_APPLY" "$TMP_STAGE" "$BASE_SHA" "$LLAMA_PATCH_NAME" "$UPDATE_LLAMA_SHA" <<'PY'
import hashlib
import re
import sys
from pathlib import Path

apply_path = Path(sys.argv[1])
patch_dir = Path(sys.argv[2])
base_sha = sys.argv[3]
llama_name = sys.argv[4]
update_llama_sha = sys.argv[5] == "1"

series = sorted(patch_dir.glob("[0-9][0-9][0-9][0-9]-*.patch"))
llama_patch = patch_dir / llama_name
if not llama_patch.is_file() or llama_patch.stat().st_size == 0:
    raise RuntimeError(f"Missing or empty companion patch: {llama_patch}")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

text = apply_path.read_text(encoding="utf-8")

m_llama = re.search(r'^LLAMA_BASE="([0-9a-f]{40})"\s*$', text, flags=re.MULTILINE)
if not m_llama:
    raise RuntimeError(f"Failed to locate LLAMA_BASE in {apply_path}")
llama_base = m_llama.group(1)

m_llama_sha = re.search(
    rf'\["{re.escape(llama_name)}"\]="([0-9a-f]{{64}})"',
    text,
)
if not m_llama_sha:
    raise RuntimeError(f"Failed to locate existing EXPECTED_SHA256 entry for {llama_name} in {apply_path}")
expected_llama_sha = m_llama_sha.group(1)
actual_llama_sha = sha256_file(llama_patch)

if actual_llama_sha != expected_llama_sha:
    if not update_llama_sha:
        print(
            f"[ERROR] Companion patch SHA-256 mismatch for {llama_name}!\n"
            f"  expected (in apply-patches.sh): {expected_llama_sha}\n"
            f"  actual   (on disk)            : {actual_llama_sha}\n"
            f"Refusing to overwrite EXPECTED_SHA256 silently. Restore the original patch or pass --update-llama-sha intentionally.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(
        f"[INFO] Updating EXPECTED_SHA256[\"{llama_name}\"] due to --update-llama-sha:\n"
        f"  old: {expected_llama_sha}\n"
        f"  new: {actual_llama_sha}",
        file=sys.stderr,
    )

text, _ = re.subn(
    r"^(#\s+Indras-Mirror/Xolotl\s*:\s*)[0-9a-f]{40}\s*$",
    rf"\g<1>{base_sha}",
    text,
    count=1,
    flags=re.MULTILINE,
)

text, n_base = re.subn(
    r'^(XOLOTL_BASE=")[0-9a-f]{40}(")\s*$',
    rf"\g<1>{base_sha}\g<2>",
    text,
    count=1,
    flags=re.MULTILINE,
)
if n_base != 1:
    raise RuntimeError(f"Failed to update XOLOTL_BASE in {apply_path}")

text, n_cnt = re.subn(
    r"^(EXPECTED_PATCH_COUNT=)\d+\s*$",
    rf"\g<1>{len(series)}",
    text,
    count=1,
    flags=re.MULTILINE,
)
if n_cnt != 1:
    raise RuntimeError(f"Failed to update EXPECTED_PATCH_COUNT in {apply_path}")

sha_lines = ["declare -A EXPECTED_SHA256=("]
for p in series:
    sha_lines.append(f'  ["{p.name}"]="{sha256_file(p)}"')
sha_lines.append(f'  ["{llama_name}"]="{actual_llama_sha}"')
# --update-llama-sha only authorizes replacing the cumulative patch.
# Keep the pinned follow-up hashes. The staged check verifies each file.
for name, digest in re.findall(r'^  \["(llama\.cpp-[^"]+\.patch)"\]="([a-f0-9]{64})"$', text, re.M):
    if name != llama_name:
        sha_lines.append(f'  ["{name}"]="{digest}"')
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
print(llama_base)
PY
)"

chmod +x "$STAGED_APPLY"
bash -n "$STAGED_APPLY"

echo "Source worktree : $WORKTREE_DIR"
echo "Base commit     : $BASE_SHA ($BASE_REF)"
echo "Branch commit   : $BRANCH_SHA ($BRANCH_REF)"
echo "Patch count     : ${#EXPORTED[@]}"
echo "Commits:"
git -C "$WORKTREE_DIR" log --reverse --oneline "${BASE_SHA}..${BRANCH_SHA}" | sed 's/^/  /'
echo ""
echo "Staged SHA-256:"
for p in "${EXPORTED[@]}"; do
  name="$(basename "$p")"
  sha="$(sha256sum "$p" | awk '{print $1}')"
  echo "  $sha  $name"
done
echo "  $(sha256sum "$LLAMA_PATCH_PATH" | awk '{print $1}')  $LLAMA_PATCH_NAME"

# 4. Unconditional clean temporary detached worktree verification via staged apply-patches.sh
#    (independent of whether <XOLOTL_WORKTREE_DIR> has dirty/untracked files)
echo ""
echo "Verifying staged patch series on clean detached worktree at $BASE_SHA ..."
TMP_WT="$(mktemp -d "${TMPDIR:-/tmp}/xolotl-sync-verify.XXXXXX")"
git -C "$WORKTREE_DIR" worktree add --detach "$TMP_WT" "$BASE_SHA" >/dev/null 2>&1

VERIFY_FLAGS=(--strict-base)
CAND_LLAMA_DIR="$WORKTREE_DIR/third_party/llama.cpp"
if [[ -d "$CAND_LLAMA_DIR" ]] && git -C "$CAND_LLAMA_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
   && git -C "$CAND_LLAMA_DIR" cat-file -e "${LLAMA_BASE}^{commit}" 2>/dev/null; then
  SRC_LLAMA_DIR="$CAND_LLAMA_DIR"
  TMP_LLAMA_WT="$TMP_WT/third_party/llama.cpp"
  rm -rf "$TMP_LLAMA_WT"
  git -C "$SRC_LLAMA_DIR" worktree add --detach "$TMP_LLAMA_WT" "$LLAMA_BASE" >/dev/null 2>&1
  VERIFY_FLAGS+=(--with-llama-cpp)
elif [[ "$UPDATE_LLAMA_SHA" -eq 1 ]]; then
  echo "[ERROR] --update-llama-sha requires '$CAND_LLAMA_DIR' to be a git repository containing $LLAMA_BASE for --with-llama-cpp verification." >&2
  exit 1
fi

"$STAGED_APPLY" "${VERIFY_FLAGS[@]}" --check "$TMP_WT"

GIT_AUTHOR_NAME="xolotl-opt" \
GIT_AUTHOR_EMAIL="xolotl-opt@localhost" \
GIT_COMMITTER_NAME="xolotl-opt" \
GIT_COMMITTER_EMAIL="xolotl-opt@localhost" \
GIT_CONFIG_COUNT=1 \
GIT_CONFIG_KEY_0="commit.gpgsign" \
GIT_CONFIG_VALUE_0="false" \
  "$STAGED_APPLY" "${VERIFY_FLAGS[@]}" "$TMP_WT"

EXPECTED_TREE="$(git -C "$WORKTREE_DIR" rev-parse "${BRANCH_SHA}^{tree}")"
ACTUAL_TREE="$(git -C "$TMP_WT" rev-parse "HEAD^{tree}")"
if [[ "$EXPECTED_TREE" != "$ACTUAL_TREE" ]]; then
  echo "[ERROR] Tree hash mismatch after applying staged patches!" >&2
  echo "  expected ($BRANCH_REF^{tree}): $EXPECTED_TREE" >&2
  echo "  actual   (applied HEAD^{tree}): $ACTUAL_TREE" >&2
  exit 1
fi
echo "OK: staged apply-patches.sh (${VERIFY_FLAGS[*]}) matched tree hash $ACTUAL_TREE."

# Tear down temporary worktrees before swap/exit (llama.cpp nested worktree first)
if [[ -n "$TMP_LLAMA_WT" && -n "$SRC_LLAMA_DIR" ]]; then
  git -C "$SRC_LLAMA_DIR" worktree remove --force "$TMP_LLAMA_WT" >/dev/null 2>&1 || true
  rm -rf "$TMP_LLAMA_WT" >/dev/null 2>&1 || true
  git -C "$SRC_LLAMA_DIR" worktree prune >/dev/null 2>&1 || true
  TMP_LLAMA_WT=""
  SRC_LLAMA_DIR=""
fi
git -C "$WORKTREE_DIR" worktree remove --force "$TMP_WT" >/dev/null 2>&1 || true
rm -rf "$TMP_WT" >/dev/null 2>&1 || true
git -C "$WORKTREE_DIR" worktree prune >/dev/null 2>&1 || true
TMP_WT=""

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] Verification succeeded; no files were modified."
  exit 0
fi

# 5. Transactional same-filesystem staging + mv swap with automatic rollback
SWAP_NEW_DIR="$(mktemp -d "$SCRIPT_DIR/.sync-new.XXXXXX")"
SWAP_BACKUP_DIR="$(mktemp -d "$SCRIPT_DIR/.sync-backup.XXXXXX")"

for p in "${EXPORTED[@]}"; do
  cp -p "$p" "$SWAP_NEW_DIR/$(basename "$p")"
done
cp -p "$STAGED_APPLY" "$SWAP_NEW_DIR/apply-patches.sh"
chmod +x "$SWAP_NEW_DIR/apply-patches.sh"

# Complete full backup via cp -p BEFORE setting ROLLBACK_NEEDED=1 or modifying SCRIPT_DIR
mapfile -t EXISTING_PATCHES < <(find "$SCRIPT_DIR" -maxdepth 1 -name '[0-9][0-9][0-9][0-9]-*.patch' | sort)
cp -p "$APPLY_SCRIPT" "$SWAP_BACKUP_DIR/apply-patches.sh"
for old in "${EXISTING_PATCHES[@]}"; do
  cp -p "$old" "$SWAP_BACKUP_DIR/$(basename "$old")"
done

mapfile -t BACKED_UP_PATCHES < <(find "$SWAP_BACKUP_DIR" -maxdepth 1 -name '[0-9][0-9][0-9][0-9]-*.patch' | sort)
if [[ "${#BACKED_UP_PATCHES[@]}" -ne "${#EXISTING_PATCHES[@]}" || ! -f "$SWAP_BACKUP_DIR/apply-patches.sh" ]]; then
  echo "[ERROR] Backup verification failed before swap; production patches/ was not modified." >&2
  exit 1
fi

# Begin critical section: both SWAP_NEW_DIR and SWAP_BACKUP_DIR are now 100% populated
ROLLBACK_NEEDED=1

rm -f "$SCRIPT_DIR"/[0-9][0-9][0-9][0-9]-*.patch
for new in "$SWAP_NEW_DIR"/[0-9][0-9][0-9][0-9]-*.patch; do
  mv "$new" "$SCRIPT_DIR/$(basename "$new")"
done
mv -f "$SWAP_NEW_DIR/apply-patches.sh" "$SCRIPT_DIR/apply-patches.sh"
chmod +x "$SCRIPT_DIR/apply-patches.sh"

# Post-swap sanity check
mapfile -t INSTALLED < <(find "$SCRIPT_DIR" -maxdepth 1 -name '[0-9][0-9][0-9][0-9]-*.patch' | sort)
if [[ "${#INSTALLED[@]}" -ne "${#EXPORTED[@]}" || ! -x "$SCRIPT_DIR/apply-patches.sh" ]]; then
  echo "[ERROR] Post-swap sanity check failed; triggering rollback." >&2
  exit 1
fi

ROLLBACK_NEEDED=0

echo ""
echo "Updated $SCRIPT_DIR/[0-9][0-9][0-9][0-9]-*.patch and $APPLY_SCRIPT (XOLOTL_BASE=$BASE_SHA)."
