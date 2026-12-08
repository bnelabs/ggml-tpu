# CLAUDE.md

Out-of-tree ggml backend: lowers a whole ggml graph to one StableHLO program, compiles it with XLA, runs it as device `TPU0`. What the project is, how to build it and what is verified: @README.md

## Build

Builds against a separate, unmodified llama.cpp checkout at `~/llama.cpp`, as shared libs. This branch needs a llama.cpp that has `src/models/qwen4exp.cpp` and the `qwen4` pre-tokenizer, developed and tested against `74e7f44650`. `scripts/setup-tpu-vm.sh` defaults to that commit.

```bash
cd ~/llama.cpp && cmake -S . -B build-tpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON \
  && cmake --build build-tpu -j --target llama-completion test-backend-ops
cd ~/ggml-tpu && cmake -S . -B build -DLLAMA_CPP_DIR=$HOME/llama.cpp -DLLAMA_CPP_BUILD=$HOME/llama.cpp/build-tpu \
  && cmake --build build -j
```

- `build/` = JAX build (default, `GGML_TPU_JAX=ON`); `-DGGML_TPU_JAX=OFF` = pjrt executor only.
- The JAX build needs the build-time `python3` to have `jax`, `numpy`, `ml_dtypes` and a shared libpython. `tools/gen_compile_options.py` writes empty compile options without JAX instead of failing.
- Don't modify `~/llama.cpp`; `third_party/pjrt_c_api.h` is vendored (see `third_party/README.md`).

## Run and test

- Every llama.cpp tool needs `GGML_BACKEND_PATH=$HOME/ggml-tpu/build/libggml-tpu.so`, `-dev TPU0` (without it the backend is never loaded) and `-fa off`.
- This backend logs through ggml's INFO level, which `common_log` ranks below its default threshold: `GGML_TPU_VERBOSE=1` and `GGML_SCHED_DEBUG=2` both print nothing unless the tool also gets `-v`.
- On this workstation, test with the jax executor on the CPU: `export GGML_TPU_PLATFORM=cpu JAX_PLATFORMS=cpu`.
- Per op: `~/llama.cpp/build-tpu/bin/test-backend-ops -b TPU0 -o <OP>`. Graph patterns through the scheduler: `build/tpu-regress` (add a case there for every graph-level bug). Whole model: `build/tpu-compare -m model.gguf` (logits vs the CPU backend). No test suite or CI exists in this repo.
- Expected failures, not regressions: GET_ROWS 37/56 in the default `GGML_TPU_QUANT=bf16` mode (bf16 rounding of weights) — use `packed` or `int8` for exact op tests; SUM 7/8 (near-zero total, flaky).
- Reading a dropped intermediate tensor aborts; set `GGML_TPU_MATERIALIZE_ALL=1` when debugging. `MUL_MAT_ID_SHARED` and `TOPK_MOE` read fused intermediates without telling the backend, so a whole `test-backend-ops` run needs the flag or it aborts partway.
- `test-backend-ops -o` treats an all-caps entry as an exact match against `ggml_op_desc(t)`, which for a unary tensor is the unary op name: `-o SOFTPLUS`, not `-o UNARY` or `-o softplus`.

## Qwen4-35B-A3B (this branch)

- Lowered for `qwen4exp` and passing `test-backend-ops -b TPU0` on the CPU through XLA: `MUL_MAT_ID` (token-chunked, sized by `GGML_TPU_MMID_BUDGET_MB`), `ARGSORT`, `TOP_K`, `TOP_K_MASK`, `FILL`, `REPEAT`, `CUMSUM`, `ADD_ID`, `SOFTPLUS`, M-RoPE and IM-RoPE in `op_rope`, and `ggml_cast` — which in this llama.cpp is a `CPY` whose destination is the node itself, so the `CPY`/`DUP`/`CONT` case of `supports_op` has to allow float↔i32.
- `TOP_K_MASK` is what `qwen4exp` builds at `qwen4exp.cpp:898`, one per attention layer. Not lowering it put a CPU split and a one-node TPU split around each of the 11 layers — 24 scheduler splits in all. With it lowered the whole model is 4 splits. `supports_op` takes only a single mask row or an exact row-per-row match; the modular case (`nh > 1`) stays on the CPU.
- `stablehlo.gather` starts every operand dim that `start_index_map` does not name at 0, so an index vector has to carry the row as well as the pick. A gather with a one-component index over a 2-D operand reads column 0 for every row and still compiles.
- At pin `74e7f44650` `ggml_mul_mat_ext` / `ggml_mul_mat_id_ext` take optional scales in `src[2..4]` and `ggml_gated_delta_net_ext` takes `n_pend` in op param 1. Neither is lowered; `supports_op` rejects both rather than computing the wrong thing.
- `MUL_MAT_ID` takes `b` with `ne[1]` of 1 as often as `n_expert_used` (`ggml.c` asserts `ids->ne[0] % b->ne[1] == 0`; the CPU kernel indexes `b` with `id % ne11`). `test-backend-ops` only builds the second shape, so a `supports_op` that demands `b->ne[1] == ids->ne[0]` passes every op test and still sends the real MoE FFN to the CPU. `tpu-regress`'s `moe ffn` case covers it.
- An expert id of -1 skips the slot in `MUL_MAT_ID` and `ADD_ID`; both are lowered by clamping the gather index and masking.
- `stablehlo.sort` takes its comparator block arguments pairwise per operand (`%lhs0, %rhs0, %lhs1, %rhs1`); `stablehlo.cumsum` is not registered in every StableHLO version, so `Builder::cumsum` is a log-step shift-and-add.
- Still on the CPU, so a full offload is not possible yet: `FLASH_ATTN_EXT`, and `IM2COL`, which `qwen4exp`'s per-layer-embedding module uses.
- Nothing on this branch has been run on a v6e-1.

## TPU

- The `pjrt` executor has no CPU plugin: anything touching `src/exec_pjrt.cpp` must be tested on a real TPU. TPUs cost money — don't provision one without asking.
- Code reaches the VM by commit + push, then a git bundle (the VM has no GitHub credentials): `git bundle create b.bundle main`, `gcloud compute tpus tpu-vm scp b.bundle <node>:~/ggml-tpu.bundle ...`, then on the VM `git -C ~/ggml-tpu pull ~/ggml-tpu.bundle main`.
- Start-up time is the project's main metric (target: a fast-booting Colab notebook). Compiles dominate it; `GGML_TPU_CACHE_DIR` persists compiled programs.
- On the VM, `libtpu.so` is at `~/.local/lib/python3.10/site-packages/libtpu/libtpu.so` (pass via `GGML_TPU_LIBTPU`).
- If a local `llama-server` build fails in the UI asset step, delete `~/llama.cpp/build-tpu/tools/ui/dist` (stale assets) and rebuild.

## Conventions

- Push only to `fork` (`bnelabs/ggml-tpu`); `origin`'s push URL is disabled on purpose.
- Lint: `run-clang-tidy -p build -quiet 'ggml-tpu/(src|tools)/'` (bug-finding checks in `.clang-tidy`; needs `build/compile_commands.json`, exported by CMake). 48 warnings remain (2026-12-08); don't add new ones in code you touch.
- Match the existing llama.cpp-like style by hand (no formatter): 4-space indent, `namespace tpu`, `static` free functions, `const char * p` pointer spacing, `// ----` section dividers.
- Commit messages: `ggml-tpu: <summary>`.
- README numbers are measurements: state the date, jax (or libtpu) version, llama.cpp commit and TPU type with them, and only add numbers produced by a command run in the session.
