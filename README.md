# Xolotl · Opt v5

[日本語](docs/README.ja.md) · [Install from main](#install) · [Measurements](#measurements) · [PPL/KL guide](docs/ppl-kl.md)

Opt v5 runs **DeepSeek-V4.1-Flash-1214** text inference on one RTX 5090. It overlaps expert transfers with computation, accelerates long-context prefill and multi-token decode, and clears stale prefetch state after Attention or Tier failures.

**Tested system** — RTX 5090 32 GB, Ryzen 7 9700X, 96 GB DDR5, two NVMe drives, Ubuntu 26.04.1, CUDA 13.5 and GCC 15.2.

- **`-fast`** favors resident experts with a VRAM bonus of 0.5 and a file penalty of 0.3. It adapts the draft window to measured costs.
- **`-exact`** sets both routing biases to zero. Both profiles still use FP4 KV, FP8 attention output and q6_K dense weights.

## Install

Use Linux, Bash, Git with a committer name and email for `git am`, Python 3.10+ with venv and pip, a C++ compiler, CMake, Ninja and a CUDA toolkit supporting `sm_120a`. The launcher uses a systemd user session. The API examples use curl.

Start in a directory with room for a new checkout. Clone both upstream projects at the commits below, even if you have an older patched installation. Keep that installation separate. Run all subsequent commands from the Opt repository root.

Confirm that `git var GIT_COMMITTER_IDENT` succeeds in your shell. If you configure identity per repository, set `user.name` and `user.email` in the new Xolotl checkout before running the patch script.

```bash
git clone --branch main https://github.com/15yen/xolotl-ds41-rtx5090-opt.git
cd xolotl-ds41-rtx5090-opt
git clone https://github.com/Indras-Mirror/Xolotl.git Xolotl
git -C Xolotl switch -c opt/rtx5090 ae7d6c8555740510bd9658f436b96a2f02291b80
git clone https://github.com/ggml-org/llama.cpp.git Xolotl/third_party/llama.cpp
git -C Xolotl/third_party/llama.cpp checkout 6050b467c07a95c7b87debd4ddac2f8ba8d9b807
./patches/apply-patches.sh --strict-base --check --with-llama-cpp Xolotl &&
  ./patches/apply-patches.sh --strict-base --with-llama-cpp Xolotl &&
  ./configs/build-rtx5090.sh Xolotl
```

[apply-patches.sh](patches/apply-patches.sh) checks both base commits and SHA-256 hashes, tests the series in a temporary worktree and applies all nine Xolotl patches in order. The full llama.cpp patch includes the upstream ggml changes and stays in the nested working tree. Skip the upstream patch helper. The build produces `Xolotl/build-xolotl/ds41_generate`.

<details>
<summary>What the patches and build checks cover</summary>

| [Patch series](patches/) | Function |
|---|---|
| 0001–0003 | GSQ-RCO compatibility, AVX-512 Engram decoding and the pinned expert cache |
| 0004–0006 | Batched prefill, asynchronous DSpark decode, direct NVMe reads and GPU transfers |
| 0007 | FP32 LoRA across 82 projections and standalone Engram loading |
| 0008–0009 | Overlap during prefill and verification, draft cost estimates and prefetch recovery |
| llama.cpp | Cumulative ggml and CUDA changes for the pinned checkout |

Use the [builder](configs/build-rtx5090.sh) for rebuilds. It verifies tracked llama.cpp files plus seven additions before enabling `STRATA_GGML_ALLOW_UNPATCHED`. The upstream CMake warning is expected because later changes prevent the ggml patch from applying in reverse.

The [CUDA check](configs/cuda-sources.bash) reports extra files matched by CMake, even when Git ignores them. It checks `*.cu` and `*.cuh` directly under `ggml/src/ggml-cuda/`, `fattn-tile*.cu`, `fattn-mma*.cu`, `mmq*.cu` and `mmf*.cu` in its `template-instances/` directory and Xolotl’s `third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu`. Move reported files outside those patterns and retry. Unrelated notes, logs and weights can stay.

</details>

## Prepare the model and expert blobs

Supply the five ISTA-DASLab GSQ-RCO IQ2_XXS shards, IQ4_NL Engram, DSpark, Uncensored LoRA and standby BF16 vision projector separately. Use the filenames in the [example profile](configs/config-ista-1214-vision-lora.example.json). The measurements used LoRA scale 1.0 and text requests with vision on standby.

Replace the model directory and both output paths with absolute paths. Use existing writable directories on separate drives with space for up to 135 GiB and 65 GiB in addition to the weights. The helper copies the [routing data](artifacts/README.md), builds both blobs and checks them against the GGUF.

```bash
python3 -m venv Xolotl/.venv
Xolotl/.venv/bin/python -m pip install -r Xolotl/requirements.txt
export MODEL_DIR=/path/to/model
MODEL="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
Xolotl/.venv/bin/python Xolotl/tools/strata_tokenizer.py --gguf "$MODEL" --out Xolotl/local
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir "$PWD/Xolotl" --model "$MODEL" \
  --primary-out /primary/nvme/xolotl-opt-ista-1214.experts.primary \
  --mirror-out /mirror/nvme/xolotl-opt-ista-1214.experts.mirror
```

## Configure the local server

```bash
mkdir -p Xolotl/local/logs
install -m 755 configs/engine.sh.example Xolotl/local/engine.sh
cp configs/config-ista-1214-vision-lora.example.json Xolotl/local/opt.json
```

1. Set `MODEL_DIR` in `Xolotl/local/engine.sh` or keep it exported. In `Xolotl/local/opt.json`, replace `<OPT_REPO_DIR>`, `<XOLOTL_DIR>` and `<MODEL_DIR>` with absolute paths to this clone, its Xolotl checkout and the weights.
2. Set `env.STRATA_BLOB_PRIMARY` and `env.STRATA_BLOB_MIRROR` to the actual output files. Check the tokenizer directory (`Xolotl/local/tokenizer`) and vision reference path. Set `host` to `127.0.0.1` for local use.
3. If the GGUF lacks `exp_probs_b_vl.bias`, add `STRATA_V41_VISION_BIAS` to the JSON `env` with the absolute path to the matching checkpoint’s image router biases. The file must contain one finite FP32 value per layer and expert in layer order. The standby profile requires these biases even for text requests.

```bash
Xolotl/.venv/bin/python Xolotl/tools/v41/serve/serve_ds41.py \
  --engine strata --config "$PWD/Xolotl/local/opt.json" --host 127.0.0.1 --port 8150
```

## Check the API

Once the server is ready, run these commands in a second terminal. Look for both aliases in `data` and a response in `choices`. Change the model suffix to `-exact` to try zero routing bias.

```bash
curl -fsS http://127.0.0.1:8150/v1/models
curl -fsS http://127.0.0.1:8150/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS-fast","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":128,"stream":false}'
```

## Measurements

| Opt v5 | fast | exact |
|---|---:|---:|
| Combined API time for three requests after the initial 96K prompt | 19.410 s | 30.907 s |
| Fixed-corpus PPL | 2.632181 | 2.612507 |

[Opt v5 measurements](benchmarks/results/opt-v5.md) cover **one 96K sequence per mode**. Minimum sampled free VRAM was 824 MiB. Engine memory peaked at 87.975 GiB under an 89 GiB limit with swap disabled. Leave headroom for other processes.

On the fixed corpus, all 3,476 FP32 logit rows matched the saved reference for each mode. Mean KL was 0 and Top-1 agreement was 100% over 3,475 scored positions. The [PPL/KL guide](docs/ppl-kl.md) separates the generic `print-cmds` preview from the measured settings.

The [development comparison](benchmarks/results/opt-v5-history.md) used separate runs. With long history, fast PPL rose 0.69% and both modes matched the earlier reference on 312 of 320 top choices. Generated code sometimes needed editing and reasoning could repeat. Review the output. These results cover the tested text profiles only.

## License and credits

[MIT License](LICENSE). Based on [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl), Strata, [llama.cpp](https://github.com/ggml-org/llama.cpp) and ISTA-DASLab’s `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
