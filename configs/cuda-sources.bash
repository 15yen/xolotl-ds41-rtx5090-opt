# Shared by the builder and the incremental updater. Call from each repository
# root with a private GIT_INDEX_FILE populated from HEAD, never the user's index.
check_cuda_sources() {
  local -a patterns
  local extra
  case "$1" in
    xolotl)
      # Xolotl CMakeLists.txt, CUDA-only strata_exl3_coop target.
      patterns=(':(glob)third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu')
      ;;
    llama)
      # The cumulative patch adds seven files, often still untracked.
      git add -f -- ggml/src/ggml-common-tq.h ggml/src/ggml-cuda/{mmid-back.cu,mmid-back.cuh,tq-lut-i8.cuh,template-instances/mmq-instance-tqp{5,6,7}.cu}
      # ggml/src/ggml-cuda/CMakeLists.txt uses non-recursive globs.
      # fattn-vec instances are selected by exact name, not by glob.
      patterns=(
        ':(glob)ggml/src/ggml-cuda/*.cu'
        ':(glob)ggml/src/ggml-cuda/*.cuh'
        ':(glob)ggml/src/ggml-cuda/template-instances/fattn-tile*.cu'
        ':(glob)ggml/src/ggml-cuda/template-instances/fattn-mma*.cu'
        ':(glob)ggml/src/ggml-cuda/template-instances/mmq*.cu'
        ':(glob)ggml/src/ggml-cuda/template-instances/mmf*.cu'
      )
      ;;
    *) return 2 ;;
  esac
  # No --exclude-standard: CMake sees ignored files too.
  extra=$(git -c core.quotePath=false ls-files --others -- "${patterns[@]}") || return 1
  if [[ -n "$extra" ]]; then
    printf 'Error: CMake would include unexpected CUDA files in %s:\n%s\nMove them outside the matched paths and retry.\n' "$PWD" "$extra" >&2
    return 1
  fi
}
