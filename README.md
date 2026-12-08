# ggml-tpu

An unofficial, out-of-tree ggml backend that runs llama.cpp models on Cloud TPUs through XLA. It is not part of llama.cpp and not made or endorsed by Google. It loads into an unmodified llama.cpp build (`GGML_BACKEND_PATH`) and shows up as device `TPU0`.

This fork has one goal: run Qwen4-35B-A3B, a mixture-of-experts model, on a Colab v6e-1. The lowering is verified on the CPU through XLA. Nothing on this branch has been run on a v6e-1 yet, and a full offload is not possible yet — see [Status](#status).

## How it works

llama.cpp hands a backend a graph of tensor operations. This backend turns the whole graph into one StableHLO program, compiles it with XLA, caches the compiled program by its text, and runs it on device-resident tensors.

- **Weights and the KV cache stay on the device.** A tensor is downloaded only when llama.cpp reads it back.
- **Views are lowered, not copied.** Reshapes, permutes and KV-cache slices become reshape, slice and transpose when the strides allow it, and gather/scatter otherwise. In-place writes update the parent tensor inside the program.
- **Only some tensors are program outputs:** the graph's final nodes, tensors llama.cpp flags as outputs, tensors written in place, and the inputs of any operation this backend turns down (the scheduler runs those on the CPU and reads their inputs from here). Other intermediates are dropped; reading one aborts and names `GGML_TPU_MATERIALIZE_ALL=1`.
- **Quantized weights** have three device formats, chosen with `GGML_TPU_QUANT`: `bf16` (default, dequantized on upload, fastest, rounds the weights), `int8` (exact, int8 codes plus one f32 scale per 32-weight block) and `packed` (the ggml blocks as they are, dequantized exactly inside each program — the only mode that supports the K-quants and IQ-quants). `Q4_1`, `Q5_1`, `Q8_1`, `TQ1_0`, `TQ2_0`, `IQ1_S` and `IQ1_M` fall back to the CPU.
- **Mixture-of-experts** runs on the device. `MUL_MAT_ID` gathers the used experts' weights per token and multiplies them in token chunks sized by `GGML_TPU_MMID_BUDGET_MB`, so the gathered weights fit in HBM. `ARGSORT`, `TOP_K`, `ADD_ID`, `FILL`, `REPEAT` and `CUMSUM` are lowered too.
- **Two executors.** `GGML_TPU_EXECUTOR=pjrt` loads `libtpu.so` and drives the TPU through the PJRT C API: no Python at run time, and the right choice on a TPU. `jax` embeds the Python interpreter that has JAX installed, so the lowering can be tested on a workstation without a TPU.

## Build

Needs a llama.cpp tree built with `BUILD_SHARED_LIBS=ON`. For Qwen4-35B-A3B that tree must have `src/models/qwen4exp.cpp`; this branch was developed against llama.cpp `8bb3cf0d2`.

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
this backend needs: it keeps a host copy of every device buffer, so 24.3 GB of weights is held twice. Colab
ships `jax==0.11.2` with `libtpu==0.0.50`; `pip install "jax[tpu]"` would downgrade `libtpu` to 0.0.48 and
break the `pjrt` executor, so build with what is installed.

56.4 B parameters in 912 tensors, measured from the GGUF tensor headers; `UD-IQ2_XS` is 24.3 GB of weights. In `bf16` the same weights would be about 113 GB, so on a v6e-1 the default `GGML_TPU_QUANT` does not fit and `packed` is the only usable mode. `UD-Q2_K_XL` (27.5 GB) fits with little room to spare; `UD-Q3_K_XL` and everything larger do not fit 31.25 GiB of usable HBM.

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
| `GGML_TPU_MAX_PROGRAMS` | compiled programs kept per backend; the least recently used is freed beyond it (default 64, `0` = no limit) |
| `GGML_TPU_MEMORY_MB` | device memory to report when the platform reports none (default 8192) |
| `GGML_TPU_SYNC` | wait for the device after every program, so `GGML_TPU_VERBOSE=1` timings show device time |
| `GGML_TPU_VERBOSE` | `1` logs compiles and unsupported ops, `2` also dumps programs |
| `GGML_TPU_DUMP_DIR` | where `.mlir` dumps go |
| `GGML_TPU_COMPILE_OPTIONS_FILE` | replaces the embedded XLA compile options with a file's bytes |
| `GGML_TPU_INT8_MATMUL` | `blockwise` scales per-block partial sums instead of the weights |
| `GGML_TPU_PYTHON_HOME`, `GGML_TPU_PYTHON_LIB` | Python interpreter the `jax` executor embeds, overriding the build-time defaults |

## Tests

- `test-backend-ops -b TPU0 -o <OP>` compares one operation against llama.cpp's CPU backend. An all-caps `-o` entry is matched against `ggml_op_desc`, which for a unary tensor is the unary op name: `-o SOFTPLUS`.
- `build/tpu-regress` runs whole graphs through `ggml_backend_sched` with the CPU as fallback, as llama.cpp does, and compares them with the CPU alone: an intermediate read by a CPU split, a read after an in-place write, a copy into a tensor nothing has written, a strided root copied from the CPU, and llama.cpp's `build_moe_ffn` as `qwen4exp` calls it.
- `build/tpu-compare -m model.gguf` loads one model twice, on the CPU and on this backend, feeds both the same tokens and compares the logits at every step.

Two `test-backend-ops` cases compute a whole graph and then read nodes this backend drops — `MUL_MAT_ID_SHARED` and `TOPK_MOE` — so they need `GGML_TPU_MATERIALIZE_ALL=1`. Without it the read aborts and ends the run. `ggml_backend_compare_graph_backend` reads those nodes without telling the backend, and llama.cpp's scheduler passes split graphs that have no flagged output either, so there is no rule that keeps them by default.

## Status

Verified on 2026-12-08 on the CPU through XLA (jax 0.12.1, llama.cpp `8bb3cf0d2`, `GGML_TPU_QUANT=packed`):

| Check | Result |
| --- | --- |
| `test-backend-ops -b TPU0`, whole suite with `GGML_TPU_MATERIALIZE_ALL=1` | 7150/7151 |
| `tpu-regress`, 5 graph patterns | 5/5, worst relative error 1.5e-05 |
| `test-backend-ops -b TPU0` for the ops `qwen4exp` adds: `MUL_MAT_ID`, `ARGSORT`, `TOP_K`, `ADD_ID`, `FILL`, `REPEAT`, `CUMSUM`, `SOFTPLUS`, `ggml_cast`, IM-RoPE | all pass |
| a dense model end to end, `Qwen2.5-0.5B-Instruct` Q4_K_M through `llama-completion` and `tpu-compare` | 15 tokens generated at 2.42 tok/s; argmax agreement 9/9, worst nmse 1.278e-03; no unsupported op |

The one failure is `SUM` on a permuted tensor whose total lands near zero: relative error 0.24 against a 1e-7 tolerance, and it changes between runs. The CPU sums in double precision, so there is nothing to compare against.

Not done:

- Nothing on this branch has run on a v6e-1, or on any TPU.
- A full offload is not possible. `GATED_DELTA_NET`, `SSM_CONV`, `LIGHTNING_INDEXER` and `DSV4_HC_PRE`/`DSV4_HC_POST` still run on the CPU, and llama.cpp's scheduler splits the graph around them, so each layer alternates between a TPU program and a CPU segment.
- Flash attention (run with `-fa off`), ALiBi, attention sinks, convolutions, pooling, `im2col`, the other state-space ops (`SSM_SCAN`, `GATED_LINEAR_ATTN`, `RWKV_WKV6`, `RWKV_WKV7`) and vision RoPE are not lowered. Normal, NeoX, M-RoPE and IM-RoPE are.

## Scripts

| Script | What it does |
| --- | --- |
| `scripts/setup-tpu-vm.sh [llama.cpp commit]` | installs `jax[tpu]`, checks out llama.cpp at the commit (default `7182ef71e`) and builds both trees on a TPU VM |
| `scripts/build-release.sh [llama.cpp commit]` | builds the prebuilt tarball: `llama-server` plus `libggml-tpu.so`, `pjrt` only |
