# ggml-tpu

An unofficial, out-of-tree ggml backend that runs llama.cpp models on Cloud TPUs through XLA. It is not part of llama.cpp and not made or endorsed by Google. It loads into an unmodified llama.cpp build (`GGML_BACKEND_PATH`) and shows up as device `TPU0`.

This fork has one goal: run Qwen4-35B-A3B, a mixture-of-experts model, on a Colab v6e-1. The lowering is verified on the CPU through XLA. **Nothing on this branch has been run on a TPU** — see [Status](#status).

## How it works

llama.cpp hands a backend a graph of tensor operations. This backend turns the whole graph into one StableHLO program, compiles it with XLA, caches the compiled program by its text, and runs it on device-resident tensors.

- **Weights and the KV cache stay on the device.** A tensor is downloaded only when llama.cpp reads it back.
- **Views are lowered, not copied.** Reshapes, permutes and KV-cache slices become reshape, slice and transpose when the strides allow it, and gather/scatter otherwise. In-place writes update the parent tensor inside the program.
- **Only some tensors are program outputs:** the graph's final nodes, tensors llama.cpp flags as outputs, tensors written in place, tensors a later scheduler split reads back, and the inputs of any operation this backend turns down (the scheduler runs those on the CPU and reads their inputs from here). Other intermediates are dropped; reading one aborts and names `GGML_TPU_MATERIALIZE_ALL=1`.
- **Quantized weights** have three device formats, chosen with `GGML_TPU_QUANT`: `bf16` (default, dequantized on upload, fastest, rounds the weights), `int8` (exact, int8 codes plus one f32 scale per 32-weight block) and `packed` (the ggml blocks as they are, dequantized exactly inside each program — the only mode that supports the K-quants and IQ-quants). `Q4_1`, `Q5_1`, `Q8_1`, `TQ1_0`, `TQ2_0`, `IQ1_S` and `IQ1_M` fall back to the CPU.
- **Mixture-of-experts** runs on the device. `MUL_MAT_ID` gathers the used experts' weights per token and multiplies them in token chunks sized by `GGML_TPU_MMID_BUDGET_MB`, so the gathered weights fit in HBM. `ARGSORT`, `TOP_K`, `ADD_ID`, `FILL`, `REPEAT` and `CUMSUM` are lowered too.
- **Two executors.** `GGML_TPU_EXECUTOR=pjrt` loads `libtpu.so` and drives the TPU through the PJRT C API: no Python at run time, and the right choice on a TPU. `jax` embeds the Python interpreter that has JAX installed, so the lowering can be tested on a workstation without a TPU.
- **Programs are never freed at exit.** Past `GGML_TPU_MAX_PROGRAMS` the least recently used program is retired and freed at the start of the next graph compute. Freeing one can drop the last reference to the XLA executable on one of XLA's own worker threads, which destroys the JIT engine there; when that lands while the process is tearing down, the mutex it needs is already gone and the run aborts after it has finished. Nothing is released on the way out: the executor is never destroyed, so the process reclaims what is left.

## Build

Needs a llama.cpp tree built with `BUILD_SHARED_LIBS=ON`. For Qwen4-35B-A3B that tree must have `src/models/qwen4exp.cpp` and the `qwen4` pre-tokenizer, which `SC117`'s GGUF names; this branch was developed against llama.cpp `74e7f44650`.

```bash
cd ~/llama.cpp
cmake -S . -B build-tpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-tpu -j --target llama-completion test-backend-ops

cd ~/ggml-tpu
cmake -S . -B build -DLLAMA_CPP_DIR=$HOME/llama.cpp -DLLAMA_CPP_BUILD=$HOME/llama.cpp/build-tpu
cmake --build build -j
```

`-DGGML_TPU_JAX=OFF` builds the `pjrt` executor alone, linking only ggml and libc. The JAX build needs a build-time `python3` with `jax`, `numpy`, `ml_dtypes` and a shared libpython.

## Run

```bash
export GGML_BACKEND_PATH=$HOME/ggml-tpu/build/libggml-tpu.so
# on a workstation, run on the CPU through XLA:
export GGML_TPU_PLATFORM=cpu JAX_PLATFORMS=cpu

~/llama.cpp/build-tpu/bin/llama-completion -m model.gguf -dev TPU0 -ngl 99 -fa off \
    -p "The capital of France is" -n 16 --temp 0 -no-cnv
```

`-dev TPU0` is required: llama.cpp's tools load out-of-tree backends only when a device option is parsed. `-fa off` is required until flash attention is lowered.

## Qwen4-35B-A3B on a Colab v6e-1

`notebooks/qwen4-35b-v6e-colab.ipynb` builds both trees on a Colab TPU runtime and runs `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` through the `pjrt` executor. The notebook itself has not been run.

v6e-1 is a paid-tier accelerator (a free account gets v5e-1). The runtime advertises 172 GiB of host RAM, which
this backend needs: it keeps a host copy of every device buffer, so every weight that reaches the device is
held twice. Colab
ships `jax==0.11.2` with `libtpu==0.0.50`; `pip install "jax[tpu]"` would downgrade `libtpu` to 0.0.48 and
break the `pjrt` executor, so build with what is installed.

56.4 B parameters in 912 tensors, measured from the GGUF tensor headers; `UD-IQ2_XS` is 22.8 GiB of weights
(the two shards are 24,474,366,240 bytes). In `bf16` the same weights would be about 113 GB, so on a v6e-1
the default `GGML_TPU_QUANT` does not fit and `packed` is the only usable mode.

### Memory budget

Against 31.25 GiB of usable HBM, in `packed` mode. How much of the 22.794 GiB of weights reaches the device is
decided by two llama.cpp settings, not by this backend:

| Configuration | Device weights | Weights left on the host |
| --- | --- | --- |
| `--lazy-mode off` | 22.794 GiB, not measured | — |
| default (`--lazy-mode auto`) | 11.334 GiB, measured | 10.995 GiB, the n-gram table and the token embedding |
| default + `--cpu-moe` | 1.850 GiB, measured | 20.479 GiB, the n-gram table, the token embedding and the experts |

`qwen4exp` creates `per_layer_token_embd` with `TENSOR_READ_LAZY`, and `--lazy-mode auto` — the default —
lazy-reads marked tensors over 4 GiB into a CPU buffer, so the 10.729 GiB n-gram table is never uploaded and
the `ggml_get_rows` that reads 16 of its rows per token runs on the CPU; `token_embd` stays on the host with
it. `--cpu-moe` does the same for `ffn_gate_exps`, `ffn_up_exps` and `ffn_down_exps`, which are 9.906 GiB.
The two measured rows come from the real model with zeroed weights on a 24-core CPU host: 11,606 MiB and
1,894 MiB on the device and 11,259 MiB and 20,971 MiB on the host, a little under the 12.064 / 2.158 GiB the
loader suggested. The `tpu-compare` run on the real weights loaded the same 11,606 MiB on the device and
11,259 MiB on the host, so zeroing the weights did not change the budget. The `--lazy-mode off` row is still
unmeasured — it needs about 68 GiB of host RAM, which that machine does not have.

Headroom, by context length:

| Context | KV cache and state | `--lazy-mode off` | default | default + `--cpu-moe` |
| --- | --- | --- | --- | --- |
| 2048 | 0.115 GiB | 8.341 GiB | 19.801 GiB | 29.285 GiB |
| 4096 | 0.169 GiB | 8.287 GiB | 19.747 GiB | 29.231 GiB |
| 8192 | 0.276 GiB | 8.180 GiB | 19.640 GiB | 29.124 GiB |
| 32768 | 0.921 GiB | 7.535 GiB | 18.995 GiB | 28.479 GiB |
| 131072 | 3.499 GiB | 4.957 GiB | 16.417 GiB | 25.901 GiB |

The cache is 28,160 B per context cell: 11 attention layers × (K and V, 2 heads × 256) × 2 B plus the
indexer's K-only 11 × 256 × 2 B. The per-sequence state is 62.8 MiB of f32 recurrent state (30 layers) and
0.28 MiB of per-layer-embedding conv state. The notebook derives all of it in a cell.

One `MUL_MAT_ID` step gathers 36.5 MiB of expert weights per token per expert matrix, so
`GGML_TPU_MMID_BUDGET_MB` of 256 / 512 / 1024 / 2048 gives 7 / 14 / 28 / 56 tokens per step; with
`--cpu-moe` the experts never reach the device and it does not apply. The headroom above does not include
what libtpu and XLA reserve for themselves, which has not been measured, nor the device compute buffer, which
measured 511.6 MiB at `-c 512` and 535 MiB with `--cpu-moe`.

## Environment variables

| Variable | Effect |
| --- | --- |
| `GGML_BACKEND_PATH` | path to `libggml-tpu.so` (read by ggml) |
| `GGML_TPU_EXECUTOR` | `pjrt` or `jax` |
| `GGML_TPU_LIBTPU` | path to `libtpu.so` for `pjrt`; then `TPU_LIBRARY_PATH`, then `libtpu.so` on the loader path |
| `GGML_TPU_PLATFORM` | JAX platform to use (`cpu`, `tpu`); default is JAX's default |
| `GGML_TPU_PRECISION` | XLA dot precision: `DEFAULT`, `HIGH`, `HIGHEST` (default `HIGHEST`); below `HIGHEST`, matrix multiplies take bf16 operands with f32 accumulation |
| `GGML_TPU_QUANT` | `bf16` (default), `int8` or `packed` |
| `GGML_TPU_MMID_BUDGET_MB` | device memory one `MUL_MAT_ID` step may use for the gathered expert weights (default 2048); a single token that does not fit makes the op fall back to the CPU |
| `GGML_TPU_MATERIALIZE_ALL` | keep every intermediate tensor on the device |
| `GGML_TPU_CACHE_DIR` | where the `pjrt` executor saves compiled programs, keyed by program text, compile options, device kind and plugin version |
| `GGML_TPU_MAX_PROGRAMS` | compiled programs kept per backend; the least recently used is retired beyond it and freed at the start of the next graph compute (default 64, `0` = no limit) |
| `GGML_TPU_MEMORY_MB` | device memory to report when the platform reports none (default 8192); llama.cpp fits the graph against this number, so set it to the real HBM figure when measuring a budget off-device |
| `GGML_TPU_SYNC` | wait for the device after every program, so `GGML_TPU_VERBOSE=1` timings show device time |
| `GGML_TPU_VERBOSE` | `1` logs compiles and unsupported ops, `2` also dumps programs. The logs go through ggml's INFO level, which llama.cpp's `common_log` ranks below its default threshold, so pass `-v` to the tool as well or nothing is printed |
| `GGML_TPU_DUMP_DIR` | where `.mlir` dumps go |
| `GGML_TPU_COMPILE_OPTIONS_FILE` | replaces the embedded XLA compile options with a file's bytes |
| `GGML_TPU_INT8_MATMUL` | `blockwise` scales per-block partial sums instead of the weights |
| `GGML_TPU_PYTHON_HOME`, `GGML_TPU_PYTHON_LIB` | Python interpreter the `jax` executor embeds, overriding the build-time defaults |

## Tests

- `test-backend-ops -b TPU0 -o <OP>` compares one operation against llama.cpp's CPU backend. An all-caps `-o` entry is matched against `ggml_op_desc`, which for a unary tensor is the unary op name: `-o SOFTPLUS`.
- `build/tpu-regress` runs whole graphs through `ggml_backend_sched` with the CPU as fallback, as llama.cpp does, and compares them with the CPU alone: an intermediate read by a CPU split, an intermediate read by a later TPU split, a read after an in-place write, a copy into a tensor nothing has written, a strided root copied from the CPU, llama.cpp's `build_moe_ffn` as `qwen4exp` calls it, and `qwen4exp`'s recurrent layer, hyper-connection layer, lightning indexer, one full layer and 41 of them stacked. The tolerance is 1e-3, widened to four times how far one f32 ulp of input moves the CPU reference, which a deep stack of untrained weights needs. Seven more run the real model's quantized hyper-connection matmuls — a `q6_K` dequant through `get_rows`, `q6_K` and `q8_0` matmuls at the model's shapes, an f32 matmul of the same shape, and `build_hc_mix` itself. Those carry a 5e-2 tolerance, because the CPU reference dots a quantized weight with an 8-bit copy of the activation while this backend dequantizes the weight and dots in f32; the dequant and f32 cases stay at 1e-3 so a wrong lowering still fails.
- `build/tpu-compare -m model.gguf` loads one model twice, on the CPU and on this backend, feeds both the same tokens and compares the logits at every step.

Two `test-backend-ops` cases compute a whole graph and then read nodes this backend drops — `MUL_MAT_ID_SHARED` and `TOPK_MOE` — so they need `GGML_TPU_MATERIALIZE_ALL=1`. Without it the read aborts and ends the run: `ggml_backend_compare_graph_backend` reads those nodes straight from the buffer without telling the backend, and nothing in the graph says they are wanted.

A split graph is different, and is covered without the variable. A split is a `ggml_graph_view`, so `use_counts` still holds the whole graph's reference counts; a tensor whose count exceeds the references in the split at hand is read by a later split and is kept. That matters because llama.cpp only copies a cross-split input when the two splits sit on different backends, so two splits on `TPU0` share the tensor and nothing else would flag it.

## Status

**Nothing on this branch has been run on a TPU.** Every check below ran on the CPU through XLA with the `jax`
executor — on a workstation, except the real-model rows, which ran on a 24-core CPU host (2026-12-08 and
2026-12-09, jax 0.12.1, llama.cpp `74e7f44650`, `GGML_TPU_QUANT=packed`):

| Check | Result |
| --- | --- |
| `test-backend-ops -b TPU0`, whole suite with `GGML_TPU_MATERIALIZE_ALL=1` | 10210/10210 |
| `tpu-regress`, 18 graph patterns | 18/18; worst relative error 2.7e-02 on a quantized matmul (tolerance 5e-02), 8.4e-04 on the 41-layer stack (tolerance 3.1e-03) |
| `test-backend-ops -b TPU0` for the ops `qwen4exp` adds: `MUL_MAT_ID`, `ARGSORT`, `TOP_K`, `TOP_K_MASK`, `ADD_ID`, `FILL`, `REPEAT`, `CUMSUM`, `SOFTPLUS`, `ggml_cast`, IM-RoPE | all pass; `TOP_K_MASK` 34/34, two `nh>1` shapes unsupported |
| a dense model end to end, `Qwen2.5-0.5B-Instruct` Q4_K_M through `llama-completion` and `tpu-compare` | 15 tokens generated at 2.42 tok/s; argmax agreement 9/9, worst nmse 1.278e-03; no unsupported op |
| 41 stacked `qwen4exp` layers, the model's `block_count` | one program, no scheduler split: 2378 nodes, 657 inputs, 83 outputs, 1,449,399 bytes, compiled in 0.97 s |
| the whole reduced `qwen4exp` model end to end, `llama-completion -dev TPU0`, 8 tokens | 4 scheduler splits and 2 device programs per token; the larger program is 4786 nodes, 900 inputs, 91 outputs, 7,128,253 bytes, compiled in 3.96 s; 6 programs compiled in 12.6 s over the run, 0.39 tok/s |
| the real `SC117` `UD-IQ2_XS` model end to end with zeroed weights, `llama-completion -dev TPU0`, 4 tokens | 4 scheduler splits and 2 device programs per token; the larger program is 5254 nodes, 900–958 inputs, 91 outputs, 7,381,136 bytes, compiled in 4.20 s; 6 programs compiled in 12.9 s over the run, 0.26 tok/s; 11,606 MiB of weights on the device and 11,259 MiB on the host; only `IM2COL` unsupported |
| the same model with `--cpu-moe` | 84 scheduler splits, one CPU split around each MoE FFN; 17 programs with at most 143 nodes compiled in 2.2 s; 0.51 tok/s; 1,894 MiB of weights on the device and 20,971 MiB on the host |
| the real `SC117` `UD-IQ2_XS` weights, `tpu-compare` against the CPU backend, 9 steps at `-c 256` | argmax agreement 9/9, every greedy token the same; worst nmse 2.127e-02, max\|diff\| 1.72 against logits of magnitude 16–23; the same 4 splits, 5440 nodes and 5254-node program, compiled in 4.06 s |
| the same weights through `llama-completion -dev TPU0`, 12 tokens at `-c 256` | decode 2.38 s/token (0.42 tok/s) and prompt eval 605 ms/token, peak RSS 53.8 GB; with `--cpu-moe`, 1.45 s/token (0.69 tok/s), 58 ms/token and 29.2 GB |
| the programs a whole dense run compiles, `Qwen2.5-0.5B-Instruct` Q4_K_M through `llama-completion -dev TPU0` with `GGML_TPU_DUMP_DIR` | 3: a 2-token warmup, the 5-token prefill and one 1-token decode program that every later step reuses, so the KV cache growing does not force a compile per token |

The first two real-model rows used sparse GGUFs: the first 32 MiB of each shard — the real metadata, all 912
tensors, the real shapes and quant types — with the weight data left as zeros, because the host that ran them
could not carry 22.8 GiB over its network. Node counts, splits, compile times and memory do not depend on the
values; the generated text does, so those rows say nothing about numerical accuracy. The last row is the same
model with the real weights, transferred afterwards and md5-verified on both ends.

The throughput row is a CPU-through-XLA figure and forecasts nothing about a TPU: the decode time is XLA
executing the graph on the CPU, which `GGML_TPU_SYNC=1` makes visible in this backend's own timers, and the
host side moves about 1.5 MiB per token, so it is not the limit.

`test-backend-ops` at this pin also builds the scaled `MUL_MAT` / `MUL_MAT_ID` variants and the `GATED_DELTA_NET`
replay; both are rejected in `supports_op` and run on the CPU. The one failure this branch used to carry — `SUM`
on a permuted tensor whose total lands near zero — no longer appears at this pin.

`qwen4exp`'s own operations — `SSM_CONV`, `GATED_DELTA_NET`, `LIGHTNING_INDEXER`, `DSV4_HC_PRE`,
`DSV4_HC_POST`, `TOP_K_MASK` — are lowered and tested, so they no longer force the scheduler to split the graph
around the 30 recurrent layers or the 11 attention layers. The 41-layer stack above omits the MoE FFN, the
per-layer embedding module and the 11 attention layers.

Not done:

- **The logit difference on the real model is the CPU reference's, not this backend's.** `tpu-compare` on the
  real weights agrees with the CPU backend on 9 of 9 greedy tokens, but its worst nmse is 2.127e-02, against
  8.4e-04 on the 41-layer stack. `ggml-cpu` packs the f32 activation into the weight's `vec_dot_type` — `q8_K`
  for `q6_K`, `q8_0` for `q8_0` — before the dot product, while this backend dequantizes the weight and dots in
  f32, so the reference is the approximate side: the `q6_K` dequant through `get_rows` is bit-exact and an f32
  matmul of the same shape agrees to 1.6e-06, while a `q6_K` matmul differs by 2.7e-02. That is consistent
  with the end-to-end figure, though it was not reproduced op by op. The comparison ran 9 steps at `-c 256`;
  nothing longer has been tried, and no TPU has seen any of it. A second prompt — 75 tokens, `-n 8` — agreed
  on 8 of 9: step 7 picks a different greedy token (cpu 5440, tpu 279), so the 9-of-9 above is prompt-specific
  and not a floor.
- **`--lazy-mode off`, `--n-cpu-moe N`, `-ot <regex>=CPU` and `--moe-cache-mib` have never been tried.**
  `--cpu-moe` has: the split graph behaves, and on a CPU host it is the faster configuration, 0.69 against
  0.42 tok/s decoding the real weights. What it costs in tokens per second on a TPU, where the device matmul is fast and the host round
  trip is not, is unmeasured.
- Flash attention (run with `-fa off`), ALiBi, attention sinks, convolutions, pooling, `im2col`, the other state-space ops (`SSM_SCAN`, `GATED_LINEAR_ATTN`, `RWKV_WKV6`, `RWKV_WKV7`) and vision RoPE are not lowered. Normal, NeoX, M-RoPE and IM-RoPE are. `qwen4exp`'s per-layer-embedding module uses `im2col`, so the scheduler runs that one node on the CPU and splits the graph around it; the split is handled, but the round trip to the host costs time.

## Scripts

| Script | What it does |
| --- | --- |
| `scripts/setup-tpu-vm.sh [llama.cpp commit]` | installs `jax[tpu]`, checks out llama.cpp at the commit (default `74e7f44650`) and builds both trees on a TPU VM |
| `scripts/build-release.sh [llama.cpp commit]` | builds the prebuilt tarball: `llama-server` plus `libggml-tpu.so`, `pjrt` only |
