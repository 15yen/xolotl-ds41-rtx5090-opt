#!/usr/bin/env bash
set -euo pipefail

# Build Xolotl ds41_generate for NVIDIA RTX 5090 (Blackwell sm_120a) + Zen 5 AVX-512 host.
# Run from the root of your patched Indras-Mirror/Xolotl checkout, or pass it as $1.

source "$(dirname "${BASH_SOURCE[0]}")/cuda-sources.bash"
XOLOTL_DIR="${1:-$PWD}"
cd "$XOLOTL_DIR"

if [[ -d "$PWD/.venv/bin" ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi

LLAMA_PIN="6050b467c07a95c7b87debd4ddac2f8ba8d9b807"
CUR_PIN="$(git -C third_party/llama.cpp rev-parse HEAD)"
if [[ "$CUR_PIN" != "$LLAMA_PIN" ]]; then
  echo "Warning: third_party/llama.cpp HEAD is $CUR_PIN (tested pin: $LLAMA_PIN)" >&2
fi

# The cumulative patch changes upstream context, so the upstream reverse-apply
# test fails even for a complete checkout. Check CUDA globs in both trees
# and verify the llama.cpp tree before allowing that CMake override.
llama_tree() (
  set -e  # Also fail on intermediate errors inside command substitution.
  tmp=$(mktemp -d)
  trap 'rm -f "$tmp/index" "$tmp/index.lock" && rmdir "$tmp"' EXIT
  export GIT_INDEX_FILE="$tmp/index"
  git read-tree HEAD
  check_cuda_sources xolotl
  cd third_party/llama.cpp
  [[ "$(git rev-parse --show-toplevel)" == "$(pwd -P)" ]] || exit 1
  git read-tree HEAD
  git add -u -- .
  check_cuda_sources llama
  git write-tree
)
tree=$(llama_tree)
case "$tree" in
  c634f6a8346bdde01abfe701f9c0353af1f69f3e) override=ON ;;
  d4f6424453e75c49e092fabe50e7c0c2bf9a9b39) override=OFF ;; # Original upstream patch set
  *) echo "Error: unexpected llama.cpp source tree $tree. Check the base revision and all llama.cpp patches." >&2; exit 1 ;;
esac
echo "Verified llama.cpp tree $tree (STRATA_GGML_ALLOW_UNPATCHED=$override)"

cmake -S . -B build-xolotl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GGML_CUDA=ON \
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_MMQ_IQ1M=ON -DSTRATA_MMQ_TAB=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-120a}" \
  -DCMAKE_CUDA_COMPILER="${CMAKE_CUDA_COMPILER:-/usr/local/cuda/bin/nvcc}" \
  -DSTRATA_GGML_ALLOW_UNPATCHED:BOOL="$override" -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp" \
  -DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON \
  -DSTRATA_DSV41_ROUTE_OP=ON -DSTRATA_DSV41_COPIES_OP=ON \
  -DXOLOTL_BUILD_MISTRAL=OFF \
  -DSTRATA_BUILD_TESTS=OFF

cmake --build build-xolotl --target ds41_generate ds41_engram_hot -j "${BUILD_JOBS:-16}"
