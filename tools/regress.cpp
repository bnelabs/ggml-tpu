// Graph patterns that broke the backend: each case runs on the CPU backend alone, then on TPU0 with the
// CPU as fallback (ggml_backend_sched, as llama.cpp uses it), twice so the second run uses the cached
// program. Prints one line per case and exits non-zero if any case differs.
// usage: GGML_BACKEND_PATH=build/libggml-tpu.so tpu-regress [case number ...]
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

struct Built {
    std::vector<ggml_tensor *> inputs;
    ggml_tensor *              out = nullptr;
    ggml_context *             cpu_ctx = nullptr;  // inputs created here live in a CPU buffer
};

struct Case {
    const char *                                            name;
    std::function<void(Built &, ggml_context *, ggml_context *, ggml_cgraph *)> build;  // (result, inputs ctx, ops ctx, graph)
    int64_t                                                 n_tensors = 256;  // pool and graph size, for the deep cases
    double                                                  tol       = 0.0;  // 0: derive it from the reference's sensitivity
};

static std::vector<float> run(const Case & c, std::vector<ggml_backend_t> backends, int reps, bool & ok, double perturb = 0.0) {
    // inputs live in a buffer of the first backend, as weights do in llama.cpp, so the scheduler runs their users there
    ggml_init_params ip = {ggml_tensor_overhead() * c.n_tensors + ggml_graph_overhead_custom(c.n_tensors, false),
                           nullptr, true};
    ggml_context * ctx_in = ggml_init(ip);
    ggml_context * ctx_cpu = ggml_init(ip);
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, c.n_tensors, false);
    Built b;
    b.cpu_ctx = ctx_cpu;
    c.build(b, ctx_in, ctx, gf);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_in, backends[0]);
    ggml_backend_buffer_t buf_cpu = ggml_get_first_tensor(ctx_cpu) ? ggml_backend_alloc_ctx_tensors(ctx_cpu, backends.back()) : nullptr;
    ggml_set_output(b.out);
    ggml_build_forward_expand(gf, b.out);
    ggml_backend_sched_t sched =
        ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), (size_t) c.n_tensors, false, true);
    std::vector<float> out(ggml_nelements(b.out));
    ok = true;
    // split and allocate once, then rerun the same graph with new inputs, as llama.cpp does when it reuses a graph
    // (the scheduler rewrites the graph's sources to its copies, so a split graph cannot be split again)
    if (!ggml_backend_sched_alloc_graph(sched, gf)) ok = false;
    for (int r = 0; r < reps && ok; r++) {
        for (size_t k = 0; k < b.inputs.size(); k++) {
            ggml_tensor * t = b.inputs[k];
            if (t->type == GGML_TYPE_I32) {  // row indices: every row of the tensor being gathered, in order
                std::vector<int32_t> v(ggml_nelements(t));
                for (size_t i = 0; i < v.size(); i++) v[i] = (int32_t) i;
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
                continue;
            }
            std::vector<float> v(ggml_nelements(t));
            for (size_t i = 0; i < v.size(); i++) v[i] = (float) sin(0.37 * (double) i + 1.3 * (double) k + 0.1 * r);
            if (perturb != 0.0) for (size_t i = 0; i < v.size(); i++) v[i] *= (float) (1.0 + perturb);
            if (t->type == GGML_TYPE_F16) {  // attention masks are f16
                std::vector<ggml_fp16_t> h(v.size());
                for (size_t i = 0; i < v.size(); i++) h[i] = ggml_fp32_to_fp16(v[i]);
                ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
                continue;
            }
            if (ggml_is_quantized(t->type)) {  // weights: quantize f32 with the same routine the converter uses
                std::vector<uint8_t> q(ggml_nbytes(t));
                ggml_quantize_chunk(t->type, v.data(), q.data(), 0, t->ne[1] * t->ne[2] * t->ne[3], t->ne[0], nullptr);
                ggml_backend_tensor_set(t, q.data(), 0, q.size());
                continue;
            }
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        }
        ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) ggml_backend_tensor_get(b.out, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    if (buf_cpu) ggml_backend_buffer_free(buf_cpu);
    ggml_free(ctx);
    ggml_free(ctx_in);
    ggml_free(ctx_cpu);
    return out;
}

static ggml_tensor * input(ggml_context * ctx, Built & b, int64_t n0, int64_t n1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
    b.inputs.push_back(t);
    return t;
}

static ggml_tensor * input1(ggml_context * ctx, Built & b, int64_t n0) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
    b.inputs.push_back(t);
    return t;
}

static ggml_tensor * input3(ggml_context * ctx, Built & b, int64_t n0, int64_t n1, int64_t n2) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
    b.inputs.push_back(t);
    return t;
}

static ggml_tensor * mask(ggml_context * ctx, Built & b, int64_t n0, int64_t n1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n0, n1);
    b.inputs.push_back(t);
    return t;
}

static ggml_tensor * row_idx(ggml_context * ctx, Built & b, int64_t n) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    b.inputs.push_back(t);
    return t;
}

// a quantized weight, as the model holds it
static ggml_tensor * qinput(ggml_context * ctx, Built & b, ggml_type type, int64_t n0, int64_t n1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, type, n0, n1);
    b.inputs.push_back(t);
    return t;
}

// qwen4exp's build_layer_attn_linear as llama.cpp builds it (models/qwen4exp.cpp, models/delta-net-base.cpp):
// the wqkv/z/beta/alpha projections, the conv state gather + concat and its write-back, ssm_conv + silu, the
// strided q/k/v views, build_gdn_l2_norm (rms_norm + scale), the sigmoid beta and softplus gate, the fused gated
// delta net with K = 1, the new state copied into the recurrent cache, the sigmoid-gated rms norm and the output
// matmul. num_k_heads != num_v_heads, so the fused path also exercises the head tiling.
// cur: [64, 8] f32 -> [64, 8]
static ggml_tensor * recurrent_layer(Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf,
                                     ggml_tensor * cur) {
    const int64_t n_embd = 64, head_dim = 32, num_k_heads = 2, num_v_heads = 4, d_conv = 4;
    const int64_t n_seq_tokens = 4, n_seqs = 2, n_tokens = n_seq_tokens * n_seqs;
    const int64_t d_inner       = head_dim * num_v_heads;
    const int64_t conv_channels = head_dim * num_k_heads * 2 + head_dim * num_v_heads;
    const int64_t state_cols    = d_conv - 1;
    const int64_t n_embd_r      = state_cols * conv_channels;
    const int64_t n_embd_s      = head_dim * head_dim * num_v_heads;
    const float   eps           = 1e-6f;

    // build_qkvz
    ggml_tensor * qkv_mixed = ggml_mul_mat(ctx, input(ci, b, n_embd, conv_channels), cur);
    qkv_mixed = ggml_reshape_3d(ctx, qkv_mixed, conv_channels, n_seq_tokens, n_seqs);
    ggml_tensor * z = ggml_mul_mat(ctx, input(ci, b, n_embd, d_inner), cur);

    ggml_tensor * beta = ggml_mul_mat(ctx, input(ci, b, n_embd, num_v_heads), cur);
    beta = ggml_reshape_4d(ctx, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    beta = ggml_sigmoid(ctx, beta);

    ggml_tensor * alpha = ggml_mul_mat(ctx, input(ci, b, n_embd, num_v_heads), cur);
    alpha = ggml_reshape_3d(ctx, alpha, num_v_heads, n_seq_tokens, n_seqs);
    alpha = ggml_softplus(ctx, ggml_add(ctx, alpha, input1(ci, b, num_v_heads)));
    ggml_tensor * gate = ggml_reshape_4d(ctx, ggml_mul(ctx, alpha, input1(ci, b, num_v_heads)),
                                         1, num_v_heads, n_seq_tokens, n_seqs);

    // build_conv_state_at: gather this layer's rows, concat with the new tokens, keep the tail in the cache
    ggml_tensor * conv_states_all = input(ci, b, n_embd_r, n_seqs);
    ggml_tensor * rows            = row_idx(ci, b, n_seqs);
    ggml_tensor * conv_state      = ggml_reshape_3d(ctx, ggml_get_rows(ctx, conv_states_all, rows),
                                                    state_cols, conv_channels, n_seqs);
    ggml_tensor * conv_input      = ggml_concat(ctx, conv_state, ggml_transpose(ctx, qkv_mixed), 0);
    {
        const int64_t s_idx = conv_input->ne[0] - state_cols;  // slot 0 of n_rs_seq + 1, kv_head 0
        ggml_tensor * tail = ggml_view_3d(ctx, conv_input, state_cols, conv_channels, n_seqs,
                                          conv_input->nb[1], conv_input->nb[2],
                                          ggml_row_size(conv_input->type, s_idx));
        ggml_tensor * dst  = ggml_view_2d(ctx, conv_states_all, n_embd_r, n_seqs, conv_states_all->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cont(ctx, tail), dst));
    }

    // build_rs for the ssm state
    ggml_tensor * ssm_states_all = input(ci, b, n_embd_s, n_seqs);
    ggml_tensor * state          = ggml_reshape_4d(ctx, ggml_get_rows(ctx, ssm_states_all, rows),
                                                   head_dim, head_dim, num_v_heads, n_seqs);

    ggml_tensor * conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_input, input(ci, b, d_conv, conv_channels)));
    const int64_t nb1_qkv  = ggml_row_size(conv_out->type, conv_channels);
    ggml_tensor * q_conv = ggml_view_4d(ctx, conv_out, head_dim, num_k_heads, n_seq_tokens, n_seqs,
                                       ggml_row_size(conv_out->type, head_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
    ggml_tensor * k_conv = ggml_view_4d(ctx, conv_out, head_dim, num_k_heads, n_seq_tokens, n_seqs,
                                       ggml_row_size(conv_out->type, head_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                       head_dim * num_k_heads * ggml_element_size(conv_out));
    ggml_tensor * v_conv = ggml_view_4d(ctx, conv_out, head_dim, num_v_heads, n_seq_tokens, n_seqs,
                                       ggml_row_size(conv_out->type, head_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
                                       ggml_row_size(conv_out->type, 2 * head_dim * num_k_heads));

    // build_gdn_l2_norm: rms_norm with eps / n, then 1 / sqrt(n)
    const float l2 = 1.0f / sqrtf((float) head_dim);
    q_conv = ggml_scale(ctx, ggml_rms_norm(ctx, q_conv, eps / (float) head_dim), l2);
    k_conv = ggml_scale(ctx, ggml_rms_norm(ctx, k_conv, eps / (float) head_dim), l2);

    // build_recurrent_attn with n_rs_seq == 0: fused delta net, K = 1, new state copied into the cache
    ggml_tensor * result = ggml_gated_delta_net(ctx, q_conv, k_conv, v_conv, gate, beta, state, /*K=*/1);
    ggml_tensor * output = ggml_view_4d(ctx, result, head_dim, num_v_heads, n_seq_tokens, n_seqs,
                                       ggml_row_size(result->type, head_dim),
                                       ggml_row_size(result->type, head_dim * num_v_heads),
                                       ggml_row_size(result->type, head_dim * num_v_heads * n_seq_tokens), 0);
    ggml_tensor * new_state = ggml_view_4d(ctx, result, head_dim, head_dim, num_v_heads, n_seqs,
                                          ggml_row_size(result->type, head_dim),
                                          ggml_row_size(result->type, head_dim * head_dim),
                                          ggml_row_size(result->type, head_dim * head_dim * num_v_heads),
                                          ggml_row_size(result->type, head_dim * num_v_heads * n_seq_tokens * n_seqs));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, new_state,
                                           ggml_view_2d(ctx, ssm_states_all, n_embd_s, n_seqs, ssm_states_all->nb[1], 0)));

    // build_norm_gated: rms_norm * weight * sigmoid(z)
    ggml_tensor * z_2d   = ggml_reshape_4d(ctx, z, head_dim, num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor * normed = ggml_mul(ctx, ggml_rms_norm(ctx, output, eps), input1(ci, b, head_dim));
    ggml_tensor * gated  = ggml_mul(ctx, normed, ggml_sigmoid(ctx, z_2d));
    ggml_tensor * final  = ggml_reshape_3d(ctx, gated, d_inner, n_seq_tokens, n_seqs);
    return ggml_reshape_2d(ctx, ggml_mul_mat(ctx, input(ci, b, d_inner, n_embd), final), n_embd, n_tokens);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("TPU0");
    if (!dev) { fprintf(stderr, "no TPU0 device (set GGML_BACKEND_PATH)\n"); return 2; }
    ggml_backend_t tpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    const std::vector<Case> cases = {
        // an intermediate used on the TPU and by an op the TPU rejects: the CPU split reads it
        {"intermediate read by a CPU split", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph *) {
             ggml_tensor * h = ggml_mul(ctx, input(ci, b, 16, 8), input(ci, b, 16, 8));
             ggml_tensor * r = ggml_rms_norm(ctx, h, 1e-6f);
             ggml_tensor * s = ggml_leaky_relu(ctx, h, 0.1f, false);
             b.out = ggml_add(ctx, r, s);
         }},
        // an intermediate used by the TPU split that computes it and by a later TPU split, with a CPU split in
        // between that does not read it: the scheduler copies nothing across two splits on the same backend
        {"intermediate read by a later TPU split", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph *) {
             ggml_tensor * h = ggml_mul(ctx, input(ci, b, 16, 8), input(ci, b, 16, 8));
             ggml_tensor * r = ggml_rms_norm(ctx, h, 1e-6f);
             ggml_tensor * c = ggml_leaky_relu(ctx, input(ci, b, 16, 8), 0.1f, false);
             b.out = ggml_add(ctx, ggml_add(ctx, r, c), h);
         }},
        // a computed tensor updated in place, then read through the original tensor
        {"read after in-place write", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             ggml_tensor * x = input(ci, b, 16, 8), * y = input(ci, b, 16, 8);
             ggml_tensor * z = input(ci, b, 16, 8), * w = input(ci, b, 16, 8);
             ggml_tensor * a = ggml_mul(ctx, x, y);
             ggml_build_forward_expand(gf, ggml_add_inplace(ctx, a, z));
             b.out = ggml_mul(ctx, a, w);
         }},
        // a whole-tensor copy into a destination nothing has written yet
        {"copy into an unwritten tensor", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             ggml_tensor * a = ggml_mul(ctx, input(ci, b, 16, 8), input(ci, b, 16, 8));
             ggml_tensor * d = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 8);
             ggml_tensor * c = ggml_cpy(ctx, a, d);
             ggml_build_forward_expand(gf, c);
             b.out = ggml_scale(ctx, ggml_cast(ctx, c, GGML_TYPE_F32), 2.0f);
         }},
        // with partial offload llama.cpp hands the TPU a copy of a permuted view of a CPU-resident KV cache;
        // the scheduler's copy keeps the view's strides, so the TPU sees a root that is not dense
        {"strided root copied from the CPU", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph *) {
             ggml_tensor * x = input(ci, b, 16, 32);
             ggml_tensor * v = input(b.cpu_ctx, b, 32, 16);
             b.out = ggml_mul(ctx, x, ggml_transpose(ctx, v));
         }},
        // llama.cpp's build_moe_ffn as qwen4exp calls it (softmax gating, norm_w, no biases): argsort picks the
        // experts, mul_mat_id gathers their weights and multiplies them, the slots are weighted and summed
        {"moe ffn", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             const int64_t n_embd = 32, n_ff = 24, n_expert = 8, n_used = 2, n_tokens = 4;
             auto exps = [&](int64_t n0, int64_t n1) {
                 ggml_tensor * t = ggml_new_tensor_3d(ci, GGML_TYPE_F32, n0, n1, n_expert);
                 b.inputs.push_back(t);
                 return t;
             };
             ggml_tensor * cur      = input(ci, b, n_embd, n_tokens);
             ggml_tensor * gate_inp = input(ci, b, n_embd, n_expert);

             ggml_tensor * probs = ggml_soft_max(ctx, ggml_mul_mat(ctx, gate_inp, cur));        // [n_expert, n_tokens]
             ggml_tensor * sel   = ggml_argsort_top_k(ctx, probs, n_used);                       // [n_used, n_tokens]
             ggml_tensor * w     = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), sel);
             w = ggml_reshape_2d(ctx, w, n_used, n_tokens);                                      // [n_used, n_tokens]
             w = ggml_div(ctx, w, ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY));
             w = ggml_reshape_3d(ctx, w, 1, n_used, n_tokens);
             ggml_build_forward_expand(gf, w);

             ggml_tensor * c3   = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);                // one b row per token
             ggml_tensor * up   = ggml_mul_mat_id(ctx, exps(n_embd, n_ff), c3, sel);              // [n_ff, n_used, n_tokens]
             ggml_tensor * gate = ggml_mul_mat_id(ctx, exps(n_embd, n_ff), c3, sel);
             ggml_tensor * down = ggml_mul_mat_id(ctx, exps(n_ff, n_embd), ggml_swiglu_split(ctx, gate, up), sel);
             down = ggml_mul(ctx, down, w);                                                      // [n_embd, n_used, n_tokens]

             b.out = ggml_view_2d(ctx, down, n_embd, n_tokens, down->nb[2], 0);
             for (int64_t i = 1; i < n_used; i++) {
                 b.out = ggml_add(ctx, b.out, ggml_view_2d(ctx, down, n_embd, n_tokens, down->nb[2], i * down->nb[1]));
             }
         }},
        // the recurrent layer on its own, see recurrent_layer() for what it builds
        {"qwen4exp recurrent layer", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = recurrent_layer(b, ci, ctx, gf, input(ci, b, 64, 8));
         }},
        // qwen4exp's hyper-connection layer as llama.cpp builds it (models/qwen4exp.cpp, build_hc_mix and
        // build_hc_combine): the gated pre-mix of the hc streams into the block input, and the post-combine that
        // writes the block output back into every stream with a sigmoid-gated weight (comb == NULL)
        {"qwen4exp hyper-connection layer", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph *) {
             const int64_t n_embd = 64, hc = 2, n_tokens = 8, hc_dim = n_embd * hc, rank = 16;

             ggml_tensor * x  = input3(ci, b, n_embd, hc, n_tokens);  // the residual streams
             ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), input(ci, b, n_embd, hc));
             xn = ggml_reshape_2d(ctx, xn, hc_dim, n_tokens);

             ggml_tensor * lo = ggml_mul_mat(ctx, input(ci, b, hc_dim, rank), xn);  // build_lora_mm(w_down)
             lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
             ggml_tensor * gate = ggml_mul_mat(ctx, input(ci, b, rank, hc_dim), lo);  // build_lora_mm(w_up)

             ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx,
                                                          ggml_reshape_3d(ctx, xn, n_embd, hc, n_tokens),
                                                          ggml_reshape_3d(ctx, gate, n_embd, hc, n_tokens),
                                                          1.0f / (float) hc);

             // the block the streams feed, then build_hc_combine
             ggml_tensor * block_out = ggml_mul_mat(ctx, input(ci, b, n_embd, n_embd), mixed);
             ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, input(ci, b, hc, n_tokens),
                                                                                    1.0f / (float) hc)), 2.0f);
             b.out = ggml_dsv4_hc_post(ctx, block_out, x, w, nullptr);
         }},
        // qwen4exp's lightning indexer block as llama.cpp builds it (models/qwen4exp.cpp): the q projection, its
        // rms norm and rope, the prescaled head weights, the rectified per-head scores over the pooled keys and the
        // f16 pool mask, then top_k over the scores
        {"qwen4exp lightning indexer", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             const int64_t n_embd = 64, idx_dim = 32, n_idx_h = 4, n_tokens = 8, n_pool = 12, n_top_pool = 4;

             ggml_tensor * cur = input(ci, b, n_embd, n_tokens);
             ggml_tensor * q   = ggml_mul_mat(ctx, input(ci, b, n_embd, idx_dim * n_idx_h), cur);
             q = ggml_reshape_3d(ctx, q, idx_dim, n_idx_h, n_tokens);
             q = ggml_mul(ctx, ggml_rms_norm(ctx, q, 1e-6f), input1(ci, b, idx_dim));
             q = ggml_rope_multi(ctx, q, row_idx(ci, b, n_tokens), nullptr, (int) idx_dim, nullptr,
                                 GGML_ROPE_TYPE_NORMAL, 128, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

             ggml_tensor * weights = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_idx_h, n_tokens),
                                              1.0f / sqrtf((float) idx_dim));
             ggml_tensor * pooled  = input3(ci, b, idx_dim, 1, n_pool);
             ggml_tensor * score   = ggml_lightning_indexer(ctx, q, pooled, weights, mask(ci, b, n_pool, n_tokens));
             ggml_build_forward_expand(gf, ggml_top_k(ctx, score, n_top_pool));
             b.out = score;
         }},
        // a whole qwen4exp layer as llama.cpp builds it: build_hc_mix feeds the recurrent block, build_hc_combine
        // writes its output back into the hc streams. One program, so no op in the layer falls back to the CPU
        {"qwen4exp layer (hc + recurrent + hc)", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             const int64_t n_embd = 64, hc = 2, n_tokens = 8, hc_dim = n_embd * hc, rank = 16;

             ggml_tensor * x  = input3(ci, b, n_embd, hc, n_tokens);
             ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), input(ci, b, n_embd, hc));
             xn = ggml_reshape_2d(ctx, xn, hc_dim, n_tokens);

             ggml_tensor * lo = ggml_mul_mat(ctx, input(ci, b, hc_dim, rank), xn);
             lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
             ggml_tensor * gate = ggml_mul_mat(ctx, input(ci, b, rank, hc_dim), lo);

             ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx,
                                                          ggml_reshape_3d(ctx, xn, n_embd, hc, n_tokens),
                                                          ggml_reshape_3d(ctx, gate, n_embd, hc, n_tokens),
                                                          1.0f / (float) hc);

             ggml_tensor * block_out = recurrent_layer(b, ci, ctx, gf, mixed);
             ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, input(ci, b, hc, n_tokens),
                                                                                    1.0f / (float) hc)), 2.0f);
             b.out = ggml_dsv4_hc_post(ctx, block_out, x, w, nullptr);
         }},
        // 41 stacked copies of the layer above, the model's block_count. Node count and compile time
        // scale with the layer count and not with the tensor sizes, so this sizes up the real run
        {"qwen4exp 41-layer stack", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             const int64_t n_embd = 64, hc = 2, n_tokens = 8, hc_dim = n_embd * hc, rank = 16;
             const int64_t n_layer = 41;

             ggml_tensor * x = input3(ci, b, n_embd, hc, n_tokens);
             for (int64_t il = 0; il < n_layer; il++) {
                 ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), input(ci, b, n_embd, hc));
                 xn = ggml_reshape_2d(ctx, xn, hc_dim, n_tokens);

                 ggml_tensor * lo = ggml_mul_mat(ctx, input(ci, b, hc_dim, rank), xn);
                 lo = ggml_silu(ctx, ggml_scale(ctx, lo, 1.0f / (float) hc));
                 ggml_tensor * gate = ggml_mul_mat(ctx, input(ci, b, rank, hc_dim), lo);

                 ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx,
                                                              ggml_reshape_3d(ctx, xn, n_embd, hc, n_tokens),
                                                              ggml_reshape_3d(ctx, gate, n_embd, hc, n_tokens),
                                                              1.0f / (float) hc);

                 ggml_tensor * block_out = recurrent_layer(b, ci, ctx, gf, mixed);
                 ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, input(ci, b, hc, n_tokens),
                                                                                        1.0f / (float) hc)), 2.0f);
                 x = ggml_dsv4_hc_post(ctx, block_out, x, w, nullptr);
             }
             b.out = x;
         }, 8192},
        // the hyper-connection weights at the model's shapes and quant types: hc_*_up is the only q6_K in the model
        // with exactly one super-block per row (K = 256 = QK_K), and its src1 is the silu of a strided view of a
        // matmul result. The dequant and the f32 matmul stay on the strict tolerance, so they still catch a wrong
        // lowering; the quantized matmuls carry the tolerance the CPU reference's own 8-bit activation allows
        {"q6_K [256,8192] dequant (get_rows)", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = ggml_get_rows(ctx, qinput(ci, b, GGML_TYPE_Q6_K, 256, 8192), row_idx(ci, b, 8192));
         }},
        {"mul_mat q6_K [256,8192] (hc_up)", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = ggml_mul_mat(ctx, qinput(ci, b, GGML_TYPE_Q6_K, 256, 8192), input(ci, b, 256, 5));
         }, 256, 5e-2},
        {"mul_mat q8_0 [8192,260] (hc_down_inject)", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = ggml_mul_mat(ctx, qinput(ci, b, GGML_TYPE_Q8_0, 8192, 260), input(ci, b, 8192, 5));
         }, 256, 5e-2},
        // controls for the cases above: the same shapes with an f32 weight, with q8_0 instead of q6_K, and with a
        // q6_K row of several super-blocks, so the difference can be attributed to the weight type and not the shape
        {"mul_mat f32 [256,8192]", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = ggml_mul_mat(ctx, input(ci, b, 256, 8192), input(ci, b, 256, 5));
         }},
        {"mul_mat q8_0 [256,8192]", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = ggml_mul_mat(ctx, qinput(ci, b, GGML_TYPE_Q8_0, 256, 8192), input(ci, b, 256, 5));
         }, 256, 5e-2},
        {"mul_mat q6_K [8192,260]", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             b.out = ggml_mul_mat(ctx, qinput(ci, b, GGML_TYPE_Q6_K, 8192, 260), input(ci, b, 8192, 5));
         }, 256, 5e-2},
        // build_hc_mix as the model runs it: q8_0 down_inject, the two strided views of its result, silu on the
        // strided one, q6_K up, and the fused gated mean over the streams
        {"qwen4exp hc_mix at model dims", [](Built & b, ggml_context * ci, ggml_context * ctx, ggml_cgraph * gf) {
             const int64_t n_embd = 2048, hc = 4, n_tokens = 5, hc_dim = n_embd * hc, rank = 256;

             ggml_tensor * x  = input3(ci, b, n_embd, hc, n_tokens);
             ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), input(ci, b, n_embd, hc));
             xn = ggml_reshape_2d(ctx, xn, hc_dim, n_tokens);

             ggml_tensor * lo_inject = ggml_mul_mat(ctx, qinput(ci, b, GGML_TYPE_Q8_0, hc_dim, rank + hc), xn);
             lo_inject = ggml_scale(ctx, lo_inject, 1.0f / (float) hc);
             ggml_tensor * lo     = ggml_view_2d(ctx, lo_inject, rank, n_tokens, lo_inject->nb[1], 0);
             ggml_tensor * inject = ggml_view_2d(ctx, lo_inject, hc, n_tokens, lo_inject->nb[1],
                                                 ggml_row_size(lo_inject->type, rank));
             lo = ggml_silu(ctx, lo);
             ggml_tensor * gate = ggml_mul_mat(ctx, qinput(ci, b, GGML_TYPE_Q6_K, rank, hc_dim), lo);

             b.out = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, n_tokens),
                                            ggml_reshape_3d(ctx, gate, n_embd, hc, n_tokens), 1.0f / (float) hc);
         }, 256, 5e-2},
    };

    const char * reps_env = getenv("REGRESS_REPS");  // runs per case (default 2)
    const int    reps = reps_env ? atoi(reps_env) : 2;
    int failed = 0;
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const Case & c = cases[ci];
        bool wanted = argc < 2;
        for (int a = 1; a < argc; a++) wanted |= (size_t) atoi(argv[a]) == ci;
        if (!wanted) continue;
        bool ok_ref = false, ok_tpu = false, ok_pert = false;
        std::vector<float> ref  = run(c, {cpu}, reps, ok_ref);
        std::vector<float> pert = run(c, {cpu}, reps, ok_pert, 1.19e-7);  // one f32 ulp
        std::vector<float> got  = run(c, {tpu, cpu}, reps, ok_tpu);
        double err = 0, sens = 0;
        if (ok_ref && ok_pert) {
            for (size_t i = 0; i < ref.size(); i++) sens = fmax(sens, fabs((double) ref[i] - pert[i]) / (1.0 + fabs((double) ref[i])));
        }
        if (ok_ref && ok_tpu) {
            for (size_t i = 0; i < ref.size(); i++) err = fmax(err, fabs((double) ref[i] - got[i]) / (1.0 + fabs((double) ref[i])));
        }
        // a deep stack of untrained weights amplifies rounding by orders of magnitude, so the backend may differ
        // from the reference by as much as the reference differs from itself under a one-ulp input change; a case
        // with a quantized weight sets tol instead, because the reference itself is only good to a few percent
        const double tol = c.tol > 0 ? c.tol : fmax(1e-3, 4.0 * sens);
        const bool pass = ok_ref && ok_tpu && err < tol;
        char note[160] = "";
        if (c.tol > 0) {
            snprintf(note, sizeof(note), " (tolerance %.3g: the CPU reference dots a quantized weight with an 8-bit copy of the activation)", tol);
        } else if (tol > 1e-3) {
            snprintf(note, sizeof(note), " (tolerance %.3g: one ulp of input moves the reference by %.3g)", tol, sens);
        }
        printf("%zu %-34s %s  max rel err %.3g%s%s\n", ci, c.name, pass ? "OK  " : "FAIL", err, ok_tpu ? "" : " (compute failed)", note);
        failed += !pass;
    }
    ggml_backend_free(tpu);
    ggml_backend_free(cpu);
    return failed ? 1 : 0;
}
