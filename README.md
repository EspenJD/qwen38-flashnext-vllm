# qwen38-flashnext-vllm

Serving **Qwen3.8-Flash-Next FP8** on vLLM at ~200 tok/s single-stream with the
full native 262,144-token context window, on two RTX PRO 6000 Blackwell
(SM120) cards — 5× faster than the launch-day eager config.

## Credits

This work stands on other people's code and checkpoints:

- **The vLLM project and the authors of vLLM PR #53896** — the day-0
  `Qwen4ExpForCausalLM` model implementation, the `qwen3_8_flash_next_mtp`
  speculative method, and the (undocumented) `VLLM_PLE_CPU_OFFLOAD`
  cross-process offload machinery, all shipped in the
  `vllm/vllm-openai:qwen38-flash-next` image. `vllm-patch/` contains a lightly
  modified copy of their `ple_layer.py` (Apache-2.0, SPDX header retained).
- **The Qwen team (Alibaba)** — the Qwen3.8-Flash-Next model.
- **Unsloth** — the `unsloth/Qwen3.8-Flash-Next-FP8` checkpoint served here,
  including its already-FP8-quantized PLE n-gram table.
- **RadixArk** — the NVFP4 checkpoint and the serving cookbook whose cells
  established the MTP 3-draft/top-1/4-token ceiling and the expert-parallel
  requirement for FP8 that this config reuses.
- **The SGLang / LMSYS team** — the SGLang NVFP4 reference numbers this config
  is benchmarked against, and cookbook guidance on this model family.

No license is offered for the scripts in this repository; the modified vLLM
file in `vllm-patch/` remains under its upstream Apache-2.0 terms.

## Results

Single stream, `reasoning_effort` low/medium/xhigh, MTP on, measured 2026-08-27:

| config | low | medium | xhigh |
|---|---|---|---|
| launch-day eager | 40.6 | 40.2 | 33.8 |
| PLE CPU offload + CUDA graphs | 140.7 | 156.0 | 128.4 |
| **table on GPU + graphs, native 262k (final)** | **202.0** | **191.5** | **174.7** |
| SGLang NVFP4 reference (half the weight bytes) | 232.9 | 240.1 | 190.4 |

Decode is length-invariant — 194–228 tok/s from a 2k prompt to a 250k prompt
(only 12 of 48 layers hold KV; the rest are GDN linear attention). Prefill runs
9.8–12.9k tok/s; a full 250k prompt ingests in 25.3 s. Needle retrieval passes
at 42k / 115k / 254k. Full sweep data: `bench/ctx-sweep-20260827.json`, charts:
`docs/sweep-report.html`.

## The four findings

1. **Eager mode was pure launch overhead.** The only blocker for CUDA graphs
   was memory: FP8 weights plus the 51.2 GB FP8 PLE n-gram table
   (320,001,536 rows × 160 B) leave ~2 GiB free per 96 GB card.
2. **The image ships a hidden fix:** `VLLM_PLE_CPU_OFFLOAD=1` moves the table
   to a CPU subprocess with graph-safe `cuStreamWaitValue32` handshakes. Under
   Docker it needs `--cap-add=SYS_PTRACE` (CUDA IPC uses `pidfd_getfd`, which
   the default seccomp profile blocks). On a 62 GiB host the table must not be
   anonymous RAM — `vllm-patch/` makes the offload process serve it from a
   read-only `np.memmap` (see `ple_layer.mmap.diff`), after
   `prep_ple_table.py` lays the checkpoint shards out as one flat binary.
3. **The real graph-capture killer was vLLM's custom allreduce**: it dies
   during capture on a heterogeneous Max-Q + Workstation pair with
   `Cuda error custom_all_reduce.cuh:164 'invalid argument'` — and no Python
   traceback, so every failure looks like an opaque `RuntimeError: cancelled`.
   `--disable-custom-all-reduce` fixes it; NCCL captures fine.
4. **With graphs unlocked, the offload is optional.** Keeping the table on GPU
   costs KV headroom but removes the CPU lookup from the critical path
   (~30% per token). The KV pool still reaches 296k tokens at the native
   window because vLLM's page sizing grows the pool with `max_model_len`.

Also settled: `--kv-cache-dtype fp8` is impossible (the QSA attention
hard-requires a BF16 main KV cache and rejects KV quant schemes), DeepGEMM MoE
boots but is slower than Triton here, and torch.compile is a wash.

## Usage

```
COMPILE=1 COMPILE_MODE=NONE CUDAGRAPH_MODE=FULL_DECODE_ONLY \
CAPTURE_SIZES="[4,8,12,16]" GPU_UTIL=0.985 MAXLEN=262144 MAXSEQS=4 \
SPEC=mtp EXTRA="--disable-custom-all-reduce" ./serve-vllm-flashnext.sh
```

Capture sizes must be multiples of 4: MTP pads decode batches to
(1 + 3 draft) tokens per sequence. For the high-concurrency variant
(720k-token KV pool, ~30% slower single-stream), extract the table once with
`vllm-patch/prep_ple_table.py`, then add
`PLE_MMAP_FILE=/path/ple_table.fp8.bin VLLM_PLE_CPU_OFFLOAD=1 GPU_UTIL=0.90`.

`wait-healthy.sh` blocks on `/health`; `bench/e2e-flashnext.py` measures e2e
tok/s per effort; `bench/qual-flashnext.py` checks tool calling;
`bench/ctx-sweep.py` reproduces the context sweep with per-phase power
sampling.

## Hardware context

espenpro6000: RTX PRO 6000 Blackwell Max-Q (capped 325 W) + Workstation
(600 W), TP=2, driver 595.84, +5000 memory overclock (16,501 MHz max, 15,865
MHz under load), 62 GiB system RAM. The Max-Q runs pinned at its 325 W cap
during prefill and decode — the cap, not the workload, is its ceiling.
