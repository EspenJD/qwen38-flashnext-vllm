#!/usr/bin/env bash
# Serve Qwen3.8-Flash-Next FP8 on the two RTX PRO 6000 Blackwell cards with vLLM.
#
#   ./serve-vllm-flashnext.sh              FP8, TP=2, MTP on
#   SPEC=off ./serve-vllm-flashnext.sh     no speculative decoding
#   MAXLEN=65536 ./serve-vllm-flashnext.sh raise the context window
#
# Image vllm/vllm-openai:qwen38-flash-next is vLLM's day-0 launch tag, built off
# PR #53896. The code is NOT merged -- qwen4_exp is absent from registry.py on
# main and that PR is still conflicted -- so this image is the only way to run
# it on vLLM today. It registers Qwen4ExpForCausalLM and
# Qwen4ExpForConditionalGeneration, and carries a dedicated speculative method
# `qwen3_8_flash_next_mtp` plus index_share_for_mtp_iteration, which is the
# IndexShare optimisation that freezes the QSA top-k across draft steps.
#
# THE MEMORY PROBLEM. This is the tight one and it drives every default below:
#
#   FP8 weights      185.5 GB = 172.8 GiB
#   two PRO 6000s              191.2 GiB
#   left over                   18.4 GiB  for KV, GDN state, activations, graphs
#
# The NVFP4 checkpoint leaves 65 GiB in the same slot. So this config starts
# deliberately small -- short context, few sequences, fp8 KV -- and the point is
# to find where it breaks, not to match the NVFP4 profile. Raise MAXLEN and
# MAXSEQS from here until it OOMs; that boundary is the useful result.
#
# PLE n-gram offload would free ~51 GB of card, but it needs that much PINNED
# host memory and this box has 62 GiB total with ~46 GiB free. Pinned pages
# cannot swap, so it OOM-cascades the host instead of failing cleanly. Not used.
set -euo pipefail

cd "$(dirname "$0")"
# shellcheck disable=SC1091
[[ -f .env ]] && source .env

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen38-flash-next}"
QUANT="${QUANT:-fp8}"
if [[ "$QUANT" == "nvfp4" ]]; then
  MODEL_DIR="${VLLM_MODEL_DIR:-/LINUX/Models/RadixArk/Qwen3.8-Flash-Next-NVFP4}"
else
  MODEL_DIR="${VLLM_MODEL_DIR:-/LINUX/Datasets/Models/unsloth/Qwen3.8-Flash-Next-FP8}"
fi
HF_CACHE="${VLLM_HF_CACHE:-/LINUX/Models/hf-cache}"
SERVED_NAME="${VLLM_SERVED_NAME:-qwen3.8-flash-next-fp8}"
PORT="${VLLM_PORT:-8000}"
NAME=vllm-flashnext-fp8

GPU_UTIL="${GPU_UTIL:-0.97}"
MAXLEN="${MAXLEN:-32768}"
MAXSEQS="${MAXSEQS:-4}"
SPEC="${SPEC:-mtp}"

PCI_TP2="${SGL_PCI_TP2:-00000000:41:00.0,00000000:81:00.0}"

uuid_for() {
  local bus_id="$1" uuid
  uuid=$(nvidia-smi --query-gpu=pci.bus_id,uuid --format=csv,noheader \
         | awk -F", " -v b="$bus_id" '$1 == b { print $2 }')
  [[ -n "$uuid" ]] || { echo "No GPU at PCI $bus_id" >&2; exit 1; }
  echo "$uuid"
}
pci_list_to_uuids() {
  local out=()
  for bus in ${1//,/ }; do out+=("$(uuid_for "$bus")"); done
  (IFS=,; echo "${out[*]}")
}

[[ -d "$MODEL_DIR" ]] || { echo "missing weights: $MODEL_DIR" >&2; exit 1; }

# Speculation. Same ceiling as on SGLang, and it is architectural rather than a
# tuning choice: QSA's pending index-key ring keys state by position % ratio, so
# a verify window wider than the compress ratio (4) collides inside one forward.
# 3 speculative tokens + 1 bonus is that ceiling.
SPEC_ARGS=()
case "$SPEC" in
  off) NAME="${NAME}-nospec" ;;
  mtp)
    SPEC_ARGS=(--speculative-config "{\"model\":\"/model\",\"method\":\"qwen3_8_flash_next_mtp\",\"num_speculative_tokens\":${SPEC_TOKENS:-3}}")
    NAME="${NAME}-mtp"
    ;;
  *) echo "SPEC must be mtp or off" >&2; exit 2 ;;
esac

# Everything here wants the same two cards, SGLang included.
docker ps -aq --filter name=vllm-flashnext | xargs -r docker rm -f >/dev/null 2>&1 || true
docker ps -aq --filter name=sgl-flashnext | xargs -r docker rm -f >/dev/null 2>&1 || true

used=0
for _ in $(seq 1 45); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -rn | head -1)
  [[ "$used" -lt 2000 ]] && break
  sleep 2
done
if [[ "$used" -ge 2000 ]]; then
  echo "refusing to start: ${used} MiB still allocated on a target GPU" >&2
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv >&2
  docker ps --format '  {{.Names}}\t{{.Status}}' >&2
  exit 1
fi

# NO --kv-cache-dtype fp8 below. QSA refuses it outright:
#   NotImplementedError: Qwen3.8-Flash-Next QSA requires a BF16 main KV cache
# The indexer's compressed keys are only an index -- the final softmax and value
# aggregation read the original, uncompressed K/V -- so the main cache has to
# stay BF16. That removes the obvious lever for squeezing FP8 onto these cards.
# The cache is not the problem though: only 12 of 48 layers hold KV, at 2 KV
# heads x 256 head dim, so BF16 costs ~24 KiB/token and 32k x 4 sequences is
# about 3 GiB. The weights are what is tight here.
# DeepGEMM is off by default here, and that is purely a memory decision.
# vLLM picks the DEEPGEMM FP8 MoE backend on this checkpoint, and its autotune
# asks for one 47.69 GiB allocation. The weights already occupy 88.74 GiB of
# each 94.97 GiB card, leaving about 5 GiB, so that request cannot be satisfied
# at any gpu-memory-utilization -- the engine dies in warmup with
#   RuntimeError: Failed to run autotuning code block: CUDA out of memory.
# Triton is the fallback, and vLLM already refines the block scales for it
# ("FP8 MoE block scales refined from [128,128] to [64,64] to fit the TP-sharded
# intermediate size 320"). Set DEEPGEMM=1 to try it again on a roomier config.
DEEPGEMM="${DEEPGEMM:-0}"
VLLM_ENV=(-e "VLLM_USE_DEEP_GEMM=${DEEPGEMM}" -e "VLLM_MOE_USE_DEEP_GEMM=${DEEPGEMM}")
# Fragmentation matters when only a few GiB are free after weights.
VLLM_ENV+=(-e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
for v in ${!VLLM_@} ${!NCCL_@}; do VLLM_ENV+=(-e "$v=${!v}"); done

# Expert parallelism, on by default, and it is a correctness-of-kernel-choice
# decision rather than a throughput preference.
#
# moe_intermediate_size is 640. Under plain TP=2 each shard gets 320, which is
# not a multiple of the checkpoint's 128x128 block scales, so fp8.py refines the
# scales to gcd(128,128,320,2560)=64 and HARD-FORCES the Triton MoE backend:
#
#   FP8 MoE block scales refined from [128, 128] to [64, 64] to fit the
#   TP-sharded intermediate size 320; using Triton backend.
#
# That throws away DeepGEMM and the FlashInfer CUTLASS/TRTLLM FP8 kernels, and
# there is no env var to override it -- the assignment is unconditional in code.
# Expert parallelism shards by expert instead, so each expert keeps its full 640
# intermediate and the 128 blocks divide cleanly. This is also why every FP8 cell
# in the SGLang cookbook carries --ep while no NVFP4 cell does: NVFP4 uses
# group_size 16, and 320 is divisible by 16, so it never hits this path.
#
# Verify it took: the workers should be named Worker_TP0_EP0 and the "block
# scales refined" line must be ABSENT from the log.
EP_ARGS=()
[[ "${EP:-1}" == "1" ]] && EP_ARGS=(--enable-expert-parallel)

# Compilation. torch._inductor's compile-time Triton benchmark tries to
# materialise the 51.2 GB PLE n-gram table as one 47.69 GiB allocation, which
# cannot fit beside 173 GiB of weights. Turning that benchmark off is what makes
# a compiled/graph-captured config bootable at all. Note this is NOT the same
# switch as VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE, which had no effect.
COMPILE_ARGS=()
if [[ "${COMPILE:-1}" == "1" ]]; then
  COMPILE_ARGS=(--compilation-config
    "{\"mode\":\"${COMPILE_MODE:-NONE}\",\"cudagraph_mode\":\"${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}\",\"cudagraph_capture_sizes\":${CAPTURE_SIZES:-[1]},\"inductor_compile_config\":{\"triton.autotune_at_compile_time\":false}}")
else
  COMPILE_ARGS=(--enforce-eager)
fi

# PLE mmap patch: with VLLM_PLE_CPU_OFFLOAD=1, serve the n-gram table from a
# read-only file map in the offload process instead of ~51 GB anonymous RAM,
# which this 62 GiB host cannot hold (NVRM sysmem starvation at load time).
PATCH_MOUNTS=()
if [[ -n "${PLE_MMAP_FILE:-}" ]]; then
  [[ -f "$PLE_MMAP_FILE" ]] || { echo "missing PLE table: $PLE_MMAP_FILE" >&2; exit 1; }
  PATCH_MOUNTS+=(
    -v "${PLE_MMAP_FILE}:/ple/ple_table.fp8.bin:ro"
    -e VLLM_PLE_MMAP_FILE=/ple/ple_table.fp8.bin
    -v "$(cd "$(dirname "$0")" && pwd)/vllm-patch/qwen3_8_flash_next/nvidia/ple_layer.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen3_8_flash_next/nvidia/ple_layer.py:ro"
  )
fi

read -r -a EXTRA_ARGS <<< "${EXTRA:-}"

# No restart policy: a restart loop hides the boot error behind a health check
# that never passes.
set -x
exec docker run -d --name "$NAME" \
  "${VLLM_ENV[@]}" \
  "${PATCH_MOUNTS[@]}" \
  --gpus "\"device=$(pci_list_to_uuids "$PCI_TP2")\"" \
  --ipc=host --cap-add=SYS_PTRACE \
  -p "${PORT}:8000" \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${HF_CACHE}:/hf-cache" \
  -e HF_HOME=/hf-cache \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  "$IMAGE" \
  --model /model \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAXLEN" \
  --max-num-seqs "$MAXSEQS" \
  --max-num-batched-tokens "${MAXBATCHED:-2048}" \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --trust-remote-code \
  "${EP_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  "${SPEC_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  --host 0.0.0.0 --port 8000
