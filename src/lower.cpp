#include "lower.h"

#include "dequant.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

using hlo::Shape;
using hlo::V;

namespace tpu {

// ---------------------------------------------------------------------------------------------
// types and shapes

static bool is_plain(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_I32 ||
           t == GGML_TYPE_I64 || t == GGML_TYPE_I16 || t == GGML_TYPE_I8;
}
static bool is_float(ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }
// the two types the host can convert on upload (to_device_parts); every other block type stays packed
static bool is_deq_quant(ggml_type t) { return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0; }

// How block-quantized weights (Q4_0, Q8_0) live on the device, GGML_TPU_QUANT:
//   bf16 (default): dequantized to bf16 once, on upload (rounds most weights)
//   int8:           two arrays, int8 codes and an f32 scale per 32-weight block; exact
//   packed:         ggml's block bytes; dequantized exactly inside every program
enum class QuantMode { BF16, INT8, PACKED };
static QuantMode quant_mode() {
    static const QuantMode m = [] {
        const char * e = getenv("GGML_TPU_QUANT");
        if (e && strcmp(e, "packed") == 0) return QuantMode::PACKED;
        if (e && strcmp(e, "int8") == 0) return QuantMode::INT8;
        return QuantMode::BF16;
    }();
    return m;
}

bool converted_on_upload(const ggml_tensor * t) { return is_deq_quant(t->type) && quant_mode() != QuantMode::PACKED; }
static bool as_int8(const ggml_tensor * t) { return is_deq_quant(t->type) && quant_mode() == QuantMode::INT8; }

int root_array_parts(const ggml_tensor * t) { return as_int8(t) ? 2 : 1; }

void to_device_parts(const ggml_tensor * t, const void * src, std::vector<std::vector<uint8_t>> & out) {
    const int64_t n = ggml_nelements(t);
    if (!as_int8(t)) {
        std::vector<float> f(n);
        ggml_get_type_traits(t->type)->to_float(src, f.data(), n);
        out.assign(1, std::vector<uint8_t>(n * sizeof(ggml_bf16_t)));
        ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) out[0].data(), n);
        return;
    }
    // block layouts (ggml-common.h): Q4_0 = {f16 d; u8 qs[16]}, low nibbles are weights 0..15;
    // Q8_0 = {f16 d; i8 qs[32]}
    // written column-major per matrix: codes[i3][i2][k][m], scales[i3][i2][k/32][m]
    const int64_t K = t->ne[0], M = t->ne[1], nmat = t->ne[2] * t->ne[3], nbk = K / 32;
    const size_t bs = ggml_type_size(t->type);
    out.assign(2, {});
    out[0].resize(n);
    out[1].resize(n / 32 * sizeof(float));
    int8_t * codes = (int8_t *) out[0].data();
    float * scales = (float *) out[1].data();
    const uint8_t * p = (const uint8_t *) src;
    int8_t c[32];
    for (int64_t mat = 0; mat < nmat; mat++) {
        int8_t * cm = codes + mat * K * M;
        float * sm = scales + mat * nbk * M;
        for (int64_t m = 0; m < M; m++) {
            for (int64_t kb = 0; kb < nbk; kb++, p += bs) {
                ggml_fp16_t d;
                memcpy(&d, p, sizeof(d));
                sm[kb * M + m] = ggml_fp16_to_fp32(d);
                const uint8_t * qs = p + 2;
                if (t->type == GGML_TYPE_Q4_0) {
                    for (int j = 0; j < 16; j++) {
                        c[j] = (int8_t) ((qs[j] & 0x0F) - 8);
                        c[j + 16] = (int8_t) ((qs[j] >> 4) - 8);
                    }
                } else {
                    memcpy(c, qs, 32);
                }
                for (int j = 0; j < 32; j++) cm[(kb * 32 + j) * M + m] = c[j];
            }
        }
    }
}

static std::string et_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return "f32";
        case GGML_TYPE_F16:  return "f16";
        case GGML_TYPE_BF16: return "bf16";
        case GGML_TYPE_I32:  return "i32";
        case GGML_TYPE_I64:  return "i64";
        case GGML_TYPE_I16:  return "i16";
        case GGML_TYPE_I8:   return "i8";
        default:             return "ui8";
    }
}

static Shape shape4(const ggml_tensor * t) { return {t->ne[3], t->ne[2], t->ne[1], t->ne[0]}; }

void root_array_desc(const ggml_tensor * t, int part, Shape & sh, std::string & et) {
    if (as_int8(t)) {
        // column-major (K before M): the layout the TPU's int8 matrix multiply wants, so XLA does not
        // transpose every weight in every program
        if (part == 0) {
            sh = {t->ne[3], t->ne[2], t->ne[0], t->ne[1]};
            et = "i8";
        } else {
            sh = {t->ne[3], t->ne[2], t->ne[0] / 32, t->ne[1]};
            et = "f32";
        }
        return;
    }
    if (converted_on_upload(t)) {
        sh = shape4(t);
        et = "bf16";
        return;
    }
    if (is_plain(t->type)) {
        // a root that is not dense (ggml_backend_sched copies a permuted view with the view's strides) lives on
        // the device as its raw memory span; reads and writes index it by byte strides, as views do
        sh = ggml_is_contiguous(t) ? shape4(t) : Shape{1, 1, 1, (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type))};
        et = et_of(t->type);
    } else {
        sh = {t->ne[3], t->ne[2], t->ne[1], (int64_t) ggml_row_size(t->type, t->ne[0])};
        et = "ui8";
    }
}

static const ggml_tensor * root_of(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }

// tokens per MUL_MAT_ID step: the gathered expert weights are [tokens, used, rows, cols], so one token
// costs used*rows*(4*cols + row bytes); 0 means even a single token does not fit the budget
static int64_t mul_mat_id_chunk(const ggml_tensor * as, const ggml_tensor * ids) {
    static const int64_t budget = [] {
        const char * e = getenv("GGML_TPU_MMID_BUDGET_MB");
        return (e ? strtoll(e, nullptr, 10) : 2048) * 1024 * 1024;
    }();
    const int64_t per_token = ids->ne[0] * as->ne[1] * (4 * as->ne[0] + (int64_t) ggml_row_size(as->type, as->ne[0]));
    if (per_token > budget) return 0;
    return std::max<int64_t>(1, budget / per_token);
}

static bool is_view_op(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

// a tensor can be read if its root has a device representation and the view is expressible on it
static bool readable(const ggml_tensor * t) {
    if (!t) return true;
    const ggml_tensor * r = root_of(t);
    if (is_plain(r->type)) {
        if (t->type != r->type) return false;
        const size_t esz = ggml_type_size(t->type);
        if (t->view_offs % esz) return false;
        for (int k = 0; k < 4; k++) if (t->nb[k] % esz) return false;
        return true;
    }
    if (!is_block_quant(r->type)) return false;
    if (t->type != r->type) return false;
    if (t == r) return true;
    const size_t rb = r->nb[1];
    if (t->ne[0] != r->ne[0] || t->nb[0] != ggml_type_size(t->type)) return false;
    if (t->view_offs % rb) return false;
    for (int k = 1; k < 4; k++) if (t->nb[k] % rb) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------
// supports_op

bool supports_op(const ggml_tensor * op) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && !readable(op->src[i])) return false;
    }
    auto f = [](const ggml_tensor * t) { return t && is_float(t->type); };
    const ggml_tensor * s0 = op->src[0];
    const ggml_tensor * s1 = op->src[1];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return readable(op);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return f(s0) && f(s1) && is_float(op->type) && ggml_can_repeat(s1, s0);
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_SUM:
            return f(s0) && is_float(op->type);
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
            return f(s0) && op->type == GGML_TYPE_F32;
        case GGML_OP_L2_NORM:
            return s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_are_same_shape(s0, op);
        case GGML_OP_UNARY:
            if (!f(s0) || !is_float(op->type)) return false;
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_SOFTPLUS:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            if (!f(s0) || (s1 && !f(s1)) || !is_float(op->type)) return false;
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_SOFT_MAX: {
            float max_bias;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return f(s0) && (!s1 || f(s1)) && !op->src[2] && max_bias == 0.0f && op->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROPE: {
            const int mode = ((const int32_t *) op->op_params)[2];
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_IMROPE &&
                mode != GGML_ROPE_TYPE_MROPE) {
                return false;
            }
            if ((mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) && s1->ne[0] != 4 * s0->ne[2]) {
                return false;
            }
            return (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16) && s1->type == GGML_TYPE_I32 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_F32);
        }
        case GGML_OP_MUL_MAT:
            // src[2] and src[3] are the optional quantization scales of ggml_mul_mat_ext, which are not lowered
            if (op->src[2] || op->src[3]) return false;
            return (is_float(s0->type) || is_block_quant(s0->type)) && f(s1) && op->type == GGML_TYPE_F32;
        case GGML_OP_MUL_MAT_ID: {
            const ggml_tensor * ids = op->src[2];
            if (!ids || !f(s1) || op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
            // src[3] and src[4] are the optional quantization scales of ggml_mul_mat_id_ext, which are not lowered
            if (op->src[3] || op->src[4]) return false;
            if (as_int8(s0) || !(is_float(s0->type) || is_block_quant(s0->type))) return false;
            if (s0 != root_of(s0) || !ggml_is_contiguous(s0)) return false;
            if (s0->ne[3] != 1 || s1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
            // b is indexed by the slot modulo its own row count, so it broadcasts over the slots
            if (ids->ne[0] % s1->ne[1] != 0 || s1->ne[2] != ids->ne[1] || s0->ne[0] != s1->ne[0]) return false;
            return mul_mat_id_chunk(s0, ids) > 0;
        }
        case GGML_OP_GET_ROWS:
            return (is_float(s0->type) || s0->type == GGML_TYPE_I32 || is_block_quant(s0->type)) &&
                   s1->type == GGML_TYPE_I32;
        case GGML_OP_SET_ROWS:
            return f(s0) && (s1->type == GGML_TYPE_I32 || s1->type == GGML_TYPE_I64) && is_float(op->type);
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            // ggml_cast is a CPY whose dst is the node itself, so a type change has to be allowed here
            if ((is_float(s0->type) || s0->type == GGML_TYPE_I32) && (is_float(op->type) || op->type == GGML_TYPE_I32)) {
                return true;
            }
            return s0->type == op->type && is_plain(op->type);
        case GGML_OP_CONCAT:
            return s0->type == op->type && s1->type == op->type && is_plain(op->type);
        case GGML_OP_PAD:
            return f(s0) && is_float(op->type) && ggml_get_op_params_i32(op, 8) == 0;
        case GGML_OP_REPEAT:
            return f(s0) && op->type == s0->type && ggml_can_repeat(s0, op);
        case GGML_OP_FILL:
            return (s0->type == GGML_TYPE_F32 || s0->type == GGML_TYPE_F16) && op->type == s0->type;
        case GGML_OP_ADD_ID: {
            const ggml_tensor * ids = op->src[2];
            if (!ids || !f(s0) || !f(s1) || op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
            // b is a plain [n_expert, ne0] table indexed by ids[i1, i2]
            if (s1->ne[2] != 1 || s1->ne[3] != 1 || s0->ne[3] != 1) return false;
            return s0->ne[0] == s1->ne[0] && s0->ne[1] == ids->ne[0] && s0->ne[2] == ids->ne[1];
        }
        case GGML_OP_ARGSORT: {
            const int32_t order = ggml_get_op_params_i32(op, 0);
            return s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC);
        }
        case GGML_OP_TOP_K:
            return s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 && op->ne[0] <= s0->ne[0];
        case GGML_OP_TOP_K_MASK: {
            // mask {n_kv, m1, m2, m3} -> {n_kv, t1, t2, t3}, the mask row taken with modular indexing
            const ggml_tensor * top_k = op->src[1], * score = op->src[2], * blocks = op->src[3], * extra = op->src[4];
            if (!top_k || top_k->type != GGML_TYPE_I32 || op->type != s0->type) return false;
            if (s0->type != GGML_TYPE_F32 && s0->type != GGML_TYPE_F16) return false;
            if (op->ne[0] != s0->ne[0]) return false;
            for (int k = 1; k < 4; k++) if (op->ne[k] != top_k->ne[k]) return false;
            if (score) {
                if (score->type != GGML_TYPE_F32) return false;
                for (int k = 1; k < 4; k++) if (score->ne[k] != top_k->ne[k]) return false;
            }
            if (blocks) {
                if (blocks->type != GGML_TYPE_I32 || blocks->ne[2] != 1 || blocks->ne[3] != 1) return false;
                if (score && blocks->ne[1] != score->ne[0]) return false;
            }
            if (extra) {
                if (extra->type != GGML_TYPE_I32) return false;
                for (int k = 1; k < 4; k++) if (extra->ne[k] != top_k->ne[k]) return false;
            }
            // one mask row for every row, or one row per row: the general modular case is not lowered
            const bool one  = s0->ne[1] == 1 && s0->ne[2] == 1 && s0->ne[3] == 1;
            const bool same = s0->ne[1] == top_k->ne[1] && s0->ne[2] == top_k->ne[2] && s0->ne[3] == top_k->ne[3];
            return one || same;
        }
        case GGML_OP_CUMSUM:
            return s0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(s0);
        case GGML_OP_DSV4_HC_PRE: {
            // x {n_embd, hc, n_tokens}; gated weights {n_embd, hc, n_tokens}, plain weights {hc, n_tokens}
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (s0->ne[3] != 1 || s1->ne[3] != 1) return false;
            if (op->ne[0] != s0->ne[0] || op->ne[1] != s0->ne[2] || op->ne[2] != 1 || op->ne[3] != 1) return false;
            if (ggml_get_op_params_i32(op, 1) != 0) {
                return s1->ne[0] == s0->ne[0] && s1->ne[1] == s0->ne[1] && s1->ne[2] == s0->ne[2];
            }
            return s1->ne[0] == s0->ne[1] && s1->ne[1] == s0->ne[2] && s1->ne[2] == 1;
        }
        case GGML_OP_DSV4_HC_POST: {
            // x {n_embd, n_tokens}, residual {n_embd, hc, n_tokens}, post {hc, n_tokens},
            // comb {hc_src, hc_dst, n_tokens} or NULL -> {n_embd, hc, n_tokens}
            const ggml_tensor * res = op->src[1], * post = op->src[2], * comb = op->src[3];
            for (const ggml_tensor * s : {s0, res, post}) {
                if (!s || s->type != GGML_TYPE_F32) return false;
            }
            if (op->type != GGML_TYPE_F32) return false;
            if (s0->ne[2] != 1 || s0->ne[3] != 1 || res->ne[3] != 1 || post->ne[2] != 1 || post->ne[3] != 1) return false;
            const int64_t hc = res->ne[1];
            if (op->ne[0] != s0->ne[0] || op->ne[1] != hc || op->ne[2] != s0->ne[1] || op->ne[3] != 1) return false;
            if (res->ne[0] != s0->ne[0] || res->ne[2] != s0->ne[1]) return false;
            if (post->ne[0] != hc || post->ne[1] != s0->ne[1]) return false;
            if (comb) {
                if (comb->type != GGML_TYPE_F32 || comb->ne[3] != 1) return false;
                if (comb->ne[0] != hc || comb->ne[1] != hc || comb->ne[2] != s0->ne[1]) return false;
            }
            return true;
        }
        case GGML_OP_LIGHTNING_INDEXER: {
            // q {hsk, n_head, n_tokens, n_stream}, k {hsk, 1, n_kv, n_stream}, w {n_head, n_tokens, 1, n_stream},
            // mask f16 {n_kv, n_tokens, 1, nm} with nm | n_stream -> {n_kv, n_tokens, 1, n_stream}
            const ggml_tensor * q = op->src[0], * k = op->src[1], * w = op->src[2], * m = op->src[3];
            if (!q || !k || !w || !m) return false;
            if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F16 ||
                op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!is_float(k->type) && !is_block_quant(k->type)) return false;
            if (k->ne[1] != 1 || w->ne[2] != 1 || m->ne[2] != 1 || op->ne[2] != 1) return false;
            if (q->ne[0] != k->ne[0] || q->ne[1] != w->ne[0] || q->ne[2] != w->ne[1]) return false;
            if (q->ne[3] != k->ne[3] || k->ne[3] != w->ne[3] || w->ne[3] % m->ne[3] != 0) return false;
            if (m->ne[0] != k->ne[2] || m->ne[1] != q->ne[2]) return false;
            return op->ne[0] == k->ne[2] && op->ne[1] == q->ne[2] && op->ne[3] == q->ne[3];
        }
        case GGML_OP_SSM_CONV: {
            // sx {d_conv-1+n_t, d_inner, n_s}, kernel {d_conv, d_inner} -> {d_inner, n_t, n_s}
            if (s0->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
            if (s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1 || op->ne[3] != 1) return false;
            const int64_t d_conv = s1->ne[0];
            return d_conv >= 1 && s0->ne[1] == s1->ne[1] && op->ne[0] == s1->ne[1] && op->ne[1] >= 1 &&
                   s0->ne[0] == d_conv - 1 + op->ne[1] && s0->ne[2] == op->ne[2];
        }
        case GGML_OP_GATED_DELTA_NET: {
            for (int i = 0; i < 6; i++) {
                if (!op->src[i] || op->src[i]->type != GGML_TYPE_F32) return false;
            }
            if (op->type != GGML_TYPE_F32) return false;
            const ggml_tensor * v = op->src[2];
            const int64_t S_v = v->ne[0], H = v->ne[1], T = v->ne[2], B = v->ne[3];
            if (S_v < 1 || H < 1 || T < 1 || B < 1) return false;
            // slots the op leaves unwritten (n_tokens < K) would have to keep the caller's bytes
            const int64_t K = ggml_get_op_params_i32(op, 0);
            if (K < 1 || K > T) return false;
            // op param 1 is n_pend: the replay of the previous ubatch's pending tokens is not lowered here
            if (ggml_get_op_params_i32(op, 1) != 0) return false;
            // q/k may carry fewer heads (tiled) or fewer sequences (shared) than v
            for (const ggml_tensor * x : {op->src[0], op->src[1]}) {
                if (x->ne[0] != S_v || x->ne[2] != T) return false;
                if (x->ne[1] < 1 || x->ne[1] > H || H % x->ne[1] != 0) return false;
                if (x->ne[3] < 1 || x->ne[3] > B || B % x->ne[3] != 0) return false;
            }
            const ggml_tensor * g = op->src[3];
            if (g->ne[0] != 1 && g->ne[0] != S_v) return false;
            if (g->ne[1] != H || g->ne[2] != T || g->ne[3] != B) return false;
            const ggml_tensor * beta = op->src[4];
            if (beta->ne[0] != 1 || beta->ne[1] != H || beta->ne[2] != T || beta->ne[3] != B) return false;
            const ggml_tensor * state = op->src[5];
            if (state->ne[0] != S_v || state->ne[1] != S_v || state->ne[2] != H || state->ne[3] != B) return false;
            return op->ne[0] == S_v * H && op->ne[1] == T * B + K * S_v * B && op->ne[2] == 1 && op->ne[3] == 1;
        }
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------------------------
// lowering

namespace {

struct Dim {
    int     k;    // ggml dimension index
    int64_t ne;
    int64_t s;    // stride in units
};

class Lowerer {
public:
    Lowerer(bool mat_all, const std::unordered_set<const ggml_tensor *> & keep) : mat_all_(mat_all), keep_(keep) {
        const char * p = getenv("GGML_TPU_PRECISION");
        prec_ = p ? p : "HIGHEST";
    }

    Lowered run(const ggml_cgraph * g);

private:
    hlo::Builder b_;
    Dequant      dq_{b_};
    bool         mat_all_;
    const std::unordered_set<const ggml_tensor *> & keep_;
    std::string  prec_;

    std::unordered_map<const ggml_tensor *, V> nodeval_;
    std::unordered_map<const ggml_tensor *, V> rootval_;
    // a node's value is current while its root has not been written since (in-place ops write roots)
    std::unordered_map<const ggml_tensor *, int> nodever_;
    std::unordered_map<const ggml_tensor *, int> rootver_;
    std::vector<const ggml_tensor *>           params_;
    std::vector<const ggml_tensor *>           written_;
    std::vector<const ggml_tensor *>           computed_;
    std::unordered_set<const ggml_tensor *>    written_set_;
    std::unordered_set<const ggml_tensor *>    computed_set_;

    std::unordered_map<const ggml_tensor *, V> scaleval_;  // second array of int8-mode roots

    V rootvalue(const ggml_tensor * r) {
        auto it = rootval_.find(r);
        if (it != rootval_.end()) return it->second;
        Shape sh;
        std::string et;
        root_array_desc(r, 0, sh, et);
        V p = b_.param(sh, et);
        params_.push_back(r);
        if (root_array_parts(r) == 2) {
            // int8 mode: keep the column-major arrays for matmuls, expose row-major views otherwise
            root_array_desc(r, 1, sh, et);
            V sp = b_.param(sh, et);
            colmajor_[r] = {p, sp};
            scaleval_[r] = b_.transpose(sp, {0, 1, 3, 2});
            p = b_.transpose(p, {0, 1, 3, 2});
        }
        rootval_[r] = p;
        return p;
    }

    std::unordered_map<const ggml_tensor *, std::pair<V, V>> colmajor_;  // int8 roots: codes, scales [.., K|nb, M]

    // whole int8-mode weight dequantized exactly, column-major [a3, a2, K, M] f32
    V int8_weight_kxm(const ggml_tensor * R) {
        rootvalue(R);
        const V & q = colmajor_.at(R).first;
        const V & sc = colmajor_.at(R).second;
        const int64_t K = R->ne[0], M = R->ne[1], nb = K / 32;
        Shape b5 = {R->ne[3], R->ne[2], nb, 32, M};
        V c = b_.reshape(f32(q), b5);
        V s5 = b_.bcast_to(b_.reshape(sc, {R->ne[3], R->ne[2], nb, 1, M}), b5);
        return b_.reshape(b_.mul(c, s5), {R->ne[3], R->ne[2], K, M});
    }

    // per-block scales of an int8-mode tensor (or a row view of one), [ne3, ne2, ne1, ne0/32]
    V scales_of(const ggml_tensor * t) {
        const ggml_tensor * R = root_of(t);
        rootvalue(R);
        V S = scaleval_.at(R);
        if (t == R) return S;
        return row_view(S, R, t, R->ne[0] / 32);
    }

    // view of whole rows of a block-quantized root whose device array has row width w
    V row_view(const V & rv, const ggml_tensor * R, const ggml_tensor * X, int64_t w) {
        const int64_t rb = (int64_t) R->nb[1];
        V flat = b_.reshape(rv, {ggml_nrows(R), w});
        std::vector<Dim> dims;
        for (int k = 1; k < 4; k++) dims.push_back({k, X->ne[k], (int64_t) X->nb[k] / rb});
        V r = read_strided(flat, (int64_t) X->view_offs / rb, dims);
        return b_.reshape(r, {X->ne[3], X->ne[2], X->ne[1], w});
    }

    // codes [.., K] (any int/float type) times per-block scales [.., K/32] -> f32 [.., K]
    V apply_scales(const V & codes, const V & scales) {
        Shape lead(codes.sh.begin(), codes.sh.end() - 1);
        const int64_t K = codes.sh.back(), nb = K / 32;
        Shape b3 = lead; b3.push_back(nb); b3.push_back(32);
        Shape s3 = lead; s3.push_back(nb); s3.push_back(1);
        V c = b_.reshape(f32(codes), b3);
        V sc = b_.bcast_to(b_.reshape(scales, s3), b3);
        return b_.reshape(b_.mul(c, sc), codes.sh);
    }

    V value(const ggml_tensor * t) {
        auto it = nodeval_.find(t);
        if (it != nodeval_.end() && nodever_[t] == rootver_[root_of(t)]) return it->second;
        if (t->view_src) return read_layout(rootvalue(t->view_src), t->view_src, t);
        if (is_plain(t->type) && !ggml_is_contiguous(t)) return read_layout(rootvalue(t), t, t);
        return rootvalue(t);
    }

    V f32(const V & v) { return b_.convert(v, "f32"); }

    // ---- strided memory views ------------------------------------------------------------

    // flat: [N, tail...]; dims in ggml order (fastest first). Returns [ne_hi..ne_lo, tail...].
    V read_strided(const V & flat, int64_t off, const std::vector<Dim> & dims) {
        Shape tail(flat.sh.begin() + 1, flat.sh.end());
        const int64_t N = flat.sh[0];
        Shape out;
        for (int i = (int) dims.size() - 1; i >= 0; i--) out.push_back(dims[i].ne);
        Shape out_full = out;
        out_full.insert(out_full.end(), tail.begin(), tail.end());

        int64_t n = 1;
        bool contig = true;
        for (auto & d : dims) {
            if (d.ne > 1 && d.s != n) contig = false;
            n *= d.ne;
        }
        if (contig && off + n <= N) {
            if (off == 0 && n == N) return b_.reshape(flat, out_full);
            Shape st(flat.sh.size(), 0), lim = flat.sh;
            st[0] = off;
            lim[0] = off + n;
            return b_.reshape(b_.slice(flat, st, lim), out_full);
        }

        std::vector<Dim> act;
        for (auto & d : dims) if (d.ne > 1) act.push_back(d);
        if (act.empty()) {
            Shape st(flat.sh.size(), 0), lim = flat.sh;
            st[0] = off;
            lim[0] = off + 1;
            return b_.reshape(b_.slice(flat, st, lim), out_full);
        }
        std::stable_sort(act.begin(), act.end(), [](const Dim & a, const Dim & c) { return a.s > c.s; });
        if (box_ok(act)) {
            Shape box, sub;
            int64_t L = 0;
            box_shape(act, box, sub, L);
            V fp = pad0(flat, off + L);
            Shape st(fp.sh.size(), 0), lim = fp.sh;
            st[0] = off;
            lim[0] = off + L;
            V seg = b_.slice(fp, st, lim);
            Shape boxf = box;
            boxf.insert(boxf.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, boxf);
            Shape z(boxf.size(), 0), subf = sub;
            subf.insert(subf.end(), tail.begin(), tail.end());
            seg = b_.slice(seg, z, subf);
            Shape actsh;
            for (auto & d : act) actsh.push_back(d.ne);
            actsh.insert(actsh.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, actsh);
            // order act by k descending (target order)
            std::vector<int64_t> perm;
            for (int k = 3; k >= 0; k--) {
                for (size_t j = 0; j < act.size(); j++) if (act[j].k == k) perm.push_back((int64_t) j);
            }
            for (size_t j = 0; j < tail.size(); j++) perm.push_back((int64_t) (act.size() + j));
            seg = b_.transpose(seg, perm);
            return b_.reshape(seg, out_full);
        }
        // gather fallback
        V idx = flat_indices(off, dims, N);
        std::vector<int64_t> offd;
        for (size_t j = 0; j < tail.size(); j++) offd.push_back((int64_t) (dims.size() + j));
        Shape ss = {1};
        ss.insert(ss.end(), tail.begin(), tail.end());
        return b_.gather(flat, idx, out_full, offd, {0}, {0}, (int64_t) dims.size(), ss);
    }

    V write_strided(const V & flat, int64_t off, const std::vector<Dim> & dims, const V & v_in) {
        Shape tail(flat.sh.begin() + 1, flat.sh.end());
        const int64_t N = flat.sh[0];
        int64_t n = 1;
        bool contig = true;
        for (auto & d : dims) {
            if (d.ne > 1 && d.s != n) contig = false;
            n *= d.ne;
        }
        if (contig && off + n <= N) {
            Shape us = {n};
            us.insert(us.end(), tail.begin(), tail.end());
            V u = b_.reshape(v_in, us);
            if (off == 0 && n == N) return u;
            std::vector<int64_t> st(flat.sh.size(), 0);
            st[0] = off;
            return b_.dynamic_update_slice(flat, u, st);
        }
        std::vector<Dim> act;
        for (auto & d : dims) if (d.ne > 1) act.push_back(d);
        std::stable_sort(act.begin(), act.end(), [](const Dim & a, const Dim & c) { return a.s > c.s; });
        if (!act.empty() && box_ok(act)) {
            Shape box, sub;
            int64_t L = 0;
            box_shape(act, box, sub, L);
            V fp = pad0(flat, off + L);
            Shape st(fp.sh.size(), 0), lim = fp.sh;
            st[0] = off;
            lim[0] = off + L;
            V seg = b_.slice(fp, st, lim);
            Shape boxf = box;
            boxf.insert(boxf.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, boxf);
            // update in act order
            Shape ksh;  // dims in k-descending order
            std::vector<int> korder;
            for (int k = 3; k >= 0; k--) {
                for (size_t j = 0; j < act.size(); j++) if (act[j].k == k) { ksh.push_back(act[j].ne); korder.push_back((int) j); }
            }
            ksh.insert(ksh.end(), tail.begin(), tail.end());
            V u = b_.reshape(v_in, ksh);
            // u dims are in korder; want act order: perm[j_act] = position of j in korder
            std::vector<int64_t> perm(act.size());
            for (size_t j = 0; j < act.size(); j++) {
                for (size_t p = 0; p < korder.size(); p++) if (korder[p] == (int) j) perm[j] = (int64_t) p;
            }
            for (size_t j = 0; j < tail.size(); j++) perm.push_back((int64_t) (act.size() + j));
            u = b_.transpose(u, perm);
            Shape subf = sub;
            subf.insert(subf.end(), tail.begin(), tail.end());
            u = b_.reshape(u, subf);
            seg = b_.dynamic_update_slice(seg, u, std::vector<int64_t>(boxf.size(), 0));
            Shape segf = {L};
            segf.insert(segf.end(), tail.begin(), tail.end());
            seg = b_.reshape(seg, segf);
            std::vector<int64_t> st2(fp.sh.size(), 0);
            st2[0] = off;
            fp = b_.dynamic_update_slice(fp, seg, st2);
            Shape z(fp.sh.size(), 0), lim2 = fp.sh;
            lim2[0] = N;
            return b_.slice(fp, z, lim2);
        }
        // scatter fallback
        V idx = flat_indices(off, dims, N);
        Shape us;
        for (int i = (int) dims.size() - 1; i >= 0; i--) us.push_back(dims[i].ne);
        us.insert(us.end(), tail.begin(), tail.end());
        V u = b_.reshape(v_in, us);
        std::vector<int64_t> uwd;
        for (size_t j = 0; j < tail.size(); j++) uwd.push_back((int64_t) (dims.size() + j));
        return b_.scatter(flat, idx, u, uwd, {0}, {0}, (int64_t) dims.size());
    }

    static bool box_ok(const std::vector<Dim> & act) {
        for (size_t j = 0; j < act.size(); j++) {
            if (act[j].s <= 0) return false;
            if (j + 1 < act.size()) {
                if (act[j].s % act[j + 1].s) return false;
                if (act[j].s / act[j + 1].s < act[j + 1].ne) return false;
            }
        }
        return true;
    }

    static void box_shape(const std::vector<Dim> & act, Shape & box, Shape & sub, int64_t & L) {
        box.clear();
        sub.clear();
        box.push_back(act[0].ne);
        sub.push_back(act[0].ne);
        for (size_t j = 1; j < act.size(); j++) {
            box.push_back(act[j - 1].s / act[j].s);
            sub.push_back(act[j].ne);
        }
        if (act.back().s > 1) {
            box.push_back(act.back().s);
            sub.push_back(1);
        }
        L = act[0].ne * act[0].s;
    }

    V pad0(const V & flat, int64_t need) {
        if (need <= flat.sh[0]) return flat;
        Shape lo(flat.sh.size(), 0), hi(flat.sh.size(), 0);
        hi[0] = need - flat.sh[0];
        return b_.pad(flat, b_.scalar(0, flat.et), lo, hi);
    }

    // [ne_hi..ne_lo, 1] index tensor: off + sum_k i_k * s_k
    V flat_indices(int64_t off, const std::vector<Dim> & dims, int64_t N) {
        const std::string it = N < (1ll << 31) ? "i32" : "i64";
        Shape sh;
        for (int i = (int) dims.size() - 1; i >= 0; i--) sh.push_back(dims[i].ne);
        V acc = b_.splat((double) off, sh, it);
        for (size_t i = 0; i < dims.size(); i++) {
            if (dims[i].ne == 1) continue;
            int hd = (int) dims.size() - 1 - (int) i;
            V io = b_.iota(sh, hd, it);
            acc = b_.add(acc, b_.mul(io, b_.splat((double) dims[i].s, sh, it)));
        }
        Shape sh1 = sh;
        sh1.push_back(1);
        return b_.reshape(acc, sh1);
    }

    V read_layout(const V & rv, const ggml_tensor * R, const ggml_tensor * X) {
        if (is_plain(R->type)) {
            if (X->type != R->type) throw std::runtime_error("ggml-tpu: view type differs from root type");
            const int64_t esz = (int64_t) ggml_type_size(R->type);
            const int64_t N = rv.nelem();
            if (X->view_offs == 0 && ggml_are_same_shape(X, R) && ggml_is_contiguous(X) && ggml_is_contiguous(R)) return rv;
            V flat = b_.reshape(rv, {N});
            std::vector<Dim> dims;
            for (int k = 0; k < 4; k++) dims.push_back({k, X->ne[k], (int64_t) X->nb[k] / esz});
            return read_strided(flat, (int64_t) X->view_offs / esz, dims);
        }
        if (X == R) return rv;
        return row_view(rv, R, X, converted_on_upload(R) ? R->ne[0] : (int64_t) R->nb[1]);
    }

    V write_layout(const V & rv, const ggml_tensor * R, const ggml_tensor * X, const V & v) {
        if (!is_plain(R->type) || X->type != R->type) {
            throw std::runtime_error("ggml-tpu: unsupported in-place write into " + std::string(ggml_type_name(R->type)));
        }
        const int64_t esz = (int64_t) ggml_type_size(R->type);
        const int64_t N = rv.nelem();
        if (X->view_offs == 0 && ggml_nelements(X) == N && ggml_is_contiguous(X)) return b_.reshape(v, rv.sh);
        V flat = b_.reshape(rv, {N});
        std::vector<Dim> dims;
        for (int k = 0; k < 4; k++) dims.push_back({k, X->ne[k], (int64_t) X->nb[k] / esz});
        V nf = write_strided(flat, (int64_t) X->view_offs / esz, dims, v);
        return b_.reshape(nf, rv.sh);
    }

    // ---- helpers ------------------------------------------------------------------------

    // tile b (ggml repeat semantics) to shape sh
    V tile(const V & bv, const Shape & sh) {
        if (bv.sh == sh) return bv;
        Shape inter;
        std::vector<int64_t> dims;
        for (size_t i = 0; i < sh.size(); i++) {
            inter.push_back(sh[i] / bv.sh[i]);
            inter.push_back(bv.sh[i]);
            dims.push_back((int64_t) (2 * i + 1));
        }
        return b_.reshape(b_.broadcast_in_dim(bv, inter, dims), sh);
    }

    // reduce along last dim, keep it as size 1
    V reduce_last(const V & x, const char * kind) {
        V r = b_.reduce(x, {x.rank() - 1}, kind);
        Shape sh = x.sh;
        sh.back() = 1;
        return b_.reshape(r, sh);
    }

    V erf(const V & x) {
        // Abramowitz & Stegun 7.1.26, |error| <= 1.5e-7
        V ax = b_.unary("abs", x);
        V t = b_.div(b_.splat(1.0, x.sh, x.et), b_.add_s(b_.mul_s(ax, 0.3275911), 1.0));
        const double a[5] = {0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429};
        V p = b_.splat(a[4], x.sh, x.et);
        for (int i = 3; i >= 0; i--) p = b_.add_s(b_.mul(p, t), a[i]);
        p = b_.mul(p, t);
        V e = b_.unary("exponential", b_.unary("negate", b_.mul(ax, ax)));
        V y = b_.sub(b_.splat(1.0, x.sh, x.et), b_.mul(p, e));
        return b_.mul(b_.unary("sign", x), y);
    }

    V act_gelu(const V & x) {
        const double c = 0.79788456080286535587989211986876, a = 0.044715;
        V inner = b_.mul_s(b_.mul(x, b_.add_s(b_.mul_s(b_.mul(x, x), a), 1.0)), c);
        return b_.mul(b_.mul_s(x, 0.5), b_.add_s(b_.unary("tanh", inner), 1.0));
    }
    V act_gelu_erf(const V & x) {
        return b_.mul(b_.mul_s(x, 0.5), b_.add_s(erf(b_.mul_s(x, 0.70710678118654752440084436210484)), 1.0));
    }
    V act_gelu_quick(const V & x) { return b_.mul(x, b_.unary("logistic", b_.mul_s(x, 1.702))); }
    V act_silu(const V & x) { return b_.mul(x, b_.unary("logistic", x)); }
    V act_relu(const V & x) { return b_.max(x, b_.splat(0, x.sh, x.et)); }

    // value of a float-or-quant tensor as f32 in shape4
    V f32_value(const ggml_tensor * t) {
        V v = value(t);
        if (as_int8(t)) return apply_scales(v, scales_of(t));
        if (is_block_quant(t->type) && !converted_on_upload(root_of(t))) return dq_.blocks(v, t->type, t->ne[0]);
        return f32(v);
    }

    V compute(const ggml_tensor * X);
    V op_mul_mat(const ggml_tensor * X);
    V op_mul_mat_id(const ggml_tensor * X);
    V op_rope(const ggml_tensor * X);
    V op_get_rows(const ggml_tensor * X);
    V op_set_rows(const ggml_tensor * X);
    V op_top_k_mask(const ggml_tensor * X);
    V op_soft_max(const ggml_tensor * X);
    V op_ssm_conv(const ggml_tensor * X);
    V op_dsv4_hc_pre(const ggml_tensor * X);
    V op_dsv4_hc_post(const ggml_tensor * X);
    V op_lightning_indexer(const ggml_tensor * X);
    V op_gated_delta_net(const ggml_tensor * X);
    V op_l2_norm(const ggml_tensor * X);
    V op_glu(const ggml_tensor * X);
    V op_unary(const ggml_tensor * X);
};

V Lowerer::op_mul_mat(const ggml_tensor * X) {
    const ggml_tensor * a = X->src[0];
    const ggml_tensor * bt = X->src[1];
    static const bool blockwise = [] {
        const char * e = getenv("GGML_TPU_INT8_MATMUL");
        return e && strcmp(e, "blockwise") == 0;
    }();
    if (as_int8(a) && a == root_of(a) && blockwise) {
        // y[n,m] = sum_b s[b,m] * sum_{j<32} q[32b+j, m] x[n, 32b+j]: convert the codes only, scale the partial sums
        rootvalue(a);
        const V & q = colmajor_.at(a).first;    // [a3, a2, K, M] i8
        const V & sc = colmajor_.at(a).second;  // [a3, a2, nb, M] f32
        const int64_t K = a->ne[0], M = a->ne[1], nb = K / 32;
        const int64_t b3 = bt->ne[3], b2 = bt->ne[2], N = bt->ne[1];
        const int64_t r2 = b2 / a->ne[2], r3 = b3 / a->ne[3];
        const std::string cet = prec_ != "HIGHEST" ? "bf16" : "f32";
        auto bb = [&](const V & v, int64_t d2) {
            if (r2 == 1 && r3 == 1) return v;
            V t = b_.broadcast_in_dim(v, {a->ne[3], r3, a->ne[2], r2, d2, M}, {0, 2, 4, 5});
            return b_.reshape(t, {b3, b2, d2, M});
        };
        V Q = b_.convert(b_.reshape(bb(q, K), {b3, b2, nb, 32, M}), cet);
        V S = bb(sc, nb);
        V B = b_.convert(b_.reshape(f32(value(bt)), {b3, b2, N, nb, 32}), cet);
        // batch (b3, b2, nb), contract the block's 32 weights -> [b3, b2, nb, N, M]
        V part = b_.dot_general(B, Q, {0, 1, 3}, {0, 1, 2}, {4}, {3}, "f32", prec_.c_str());
        V Sb = b_.broadcast_in_dim(S, {b3, b2, nb, N, M}, {0, 1, 2, 4});
        return b_.reduce(b_.mul(part, Sb), {2}, "add");
    }
    if (as_int8(a) && a == root_of(a)) {
        // whole int8-mode weight: use the column-major device arrays directly
        V W = int8_weight_kxm(a);                                   // [a3, a2, K, M] f32
        V B = f32(value(bt));                                       // [b3, b2, N, K]
        const int64_t r2 = bt->ne[2] / a->ne[2], r3 = bt->ne[3] / a->ne[3];
        if (r2 > 1 || r3 > 1) {
            W = b_.broadcast_in_dim(W, {a->ne[3], r3, a->ne[2], r2, a->ne[0], a->ne[1]}, {0, 2, 4, 5});
            W = b_.reshape(W, {bt->ne[3], bt->ne[2], a->ne[0], a->ne[1]});
        }
        if (prec_ != "HIGHEST") {
            W = b_.convert(W, "bf16");
            B = b_.convert(B, "bf16");
        }
        return b_.dot_general(B, W, {0, 1}, {0, 1}, {3}, {2}, "f32", prec_.c_str());
    }
    // HIGHEST keeps everything in f32; otherwise feed the matrix unit bf16 operands with f32 accumulation
    const bool lowp = prec_ != "HIGHEST";
    V A = f32_value(a);   // [a3, a2, M, K]
    V B = f32(value(bt));  // [b3, b2, N, K]
    if (lowp) {
        A = b_.convert(A, "bf16");
        B = b_.convert(B, "bf16");
    }
    const int64_t r2 = bt->ne[2] / a->ne[2], r3 = bt->ne[3] / a->ne[3];
    if (r2 > 1 || r3 > 1) {
        Shape inter = {a->ne[3], r3, a->ne[2], r2, a->ne[1], a->ne[0]};
        A = b_.broadcast_in_dim(A, inter, {0, 2, 4, 5});
        A = b_.reshape(A, {bt->ne[3], bt->ne[2], a->ne[1], a->ne[0]});
    }
    return b_.dot_general(B, A, {0, 1}, {0, 1}, {3}, {3}, "f32", prec_.c_str());
}

V Lowerer::op_mul_mat_id(const ggml_tensor * X) {
    const ggml_tensor * as = X->src[0];  // [K, M, E, 1]
    const ggml_tensor * bt = X->src[1];  // [K, Ub, T, 1]
    const ggml_tensor * id = X->src[2];  // [U, T] i32
    const int64_t K = as->ne[0], M = as->ne[1], U = id->ne[0], T = id->ne[1], Ub = bt->ne[1];
    const bool lowp = prec_ != "HIGHEST";
    const bool packed = is_block_quant(as->type) && !converted_on_upload(root_of(as));

    V A = value(as);                             // [1, E, M, K or row bytes]
    V B = b_.reshape(f32(value(bt)), {T, Ub, K});  // slot u of token t reads row u % Ub
    V I = b_.reshape(value(id), {T, U, 1});        // expert id per token and slot
    const int64_t W = A.sh[3];

    // one step per token chunk: gathering every used expert for every token at once does not fit in HBM
    const int64_t chunk = mul_mat_id_chunk(as, id);
    std::vector<V> parts;
    for (int64_t t0 = 0; t0 < T; t0 += chunk) {
        const int64_t tc = std::min(chunk, T - t0);
        V Ic = b_.slice(I, {t0, 0, 0}, {t0 + tc, U, 1});
        // an id of -1 skips the slot: read a valid expert, then zero the row
        V G  = b_.gather(A, b_.max(Ic, b_.splat(0, Ic.sh, "i32")), {tc, U, M, W}, {2, 3}, {0, 1}, {1}, 2, {1, 1, M, W});
        V Wc = packed ? dq_.blocks(G, as->type, K) : f32(G);  // [tc, U, M, K]
        V Bc = b_.slice(B, {t0, 0, 0}, {t0 + tc, Ub, K});     // [tc, Ub, K]
        if (Ub == 1) {
            Bc = b_.broadcast_in_dim(Bc, {tc, U, K}, {0, 1, 2});
        } else if (Ub != U) {
            std::vector<V> rows;
            for (int64_t u = 0; u < U; u++) {
                const int64_t r = u % Ub;
                rows.push_back(b_.slice(Bc, {0, r, 0}, {tc, r + 1, K}));
            }
            Bc = b_.concat(rows, 1);
        }
        Bc = b_.reshape(Bc, {tc, U, 1, K});
        if (lowp) {
            Wc = b_.convert(Wc, "bf16");
            Bc = b_.convert(Bc, "bf16");
        }
        V part = b_.dot_general(Wc, Bc, {0, 1}, {0, 1}, {3}, {3}, "f32", prec_.c_str());  // [tc, U, M, 1]
        V live = b_.select(b_.compare("GE", Ic, b_.splat(0, Ic.sh, "i32"), "SIGNED"), b_.splat(1.0, Ic.sh, "f32"),
                           b_.splat(0.0, Ic.sh, "f32"));
        parts.push_back(b_.mul(part, b_.bcast_to(b_.reshape(live, {tc, U, 1, 1}), part.sh)));
    }
    return b_.reshape(b_.concat(parts, 0), shape4(X));
}

V Lowerer::op_rope(const ggml_tensor * X) {
    const ggml_tensor * s0 = X->src[0];
    const int32_t * ip = (const int32_t *) X->op_params;
    const int n_dims = ip[1], mode = ip[2], n_ctx_orig = ip[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base, ip + 5, 4);
    memcpy(&freq_scale, ip + 6, 4);
    memcpy(&ext_factor, ip + 7, 4);
    memcpy(&attn_factor, ip + 8, 4);
    memcpy(&beta_fast, ip + 9, 4);
    memcpy(&beta_slow, ip + 10, 4);
    const int n_offs = ip[15];
    const bool mrope = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE;
    const int32_t * sect = ip + 11;

    const int64_t ne0 = s0->ne[0], ne1 = s0->ne[1], ne2 = s0->ne[2], ne3 = s0->ne[3];
    const int64_t K = n_dims / 2;

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(X), corr_dims);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    float mscale = attn_factor;
    if (ext_factor != 0.0f) mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);

    std::vector<float> w(K);
    float th = 1.0f;
    for (int64_t k = 0; k < K; k++) {
        float c = freq_scale;
        if (ext_factor != 0.0f) {
            const int64_t i0 = 2 * k;
            const float y = (i0 / 2 - corr_dims[0]) / std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float ramp = 1 - std::min(1.0f, std::max(0.0f, y));
            const float rm = ramp * ext_factor;
            c = freq_scale * (1 - rm) + rm;
        }
        w[k] = th * c;
        th *= theta_scale;
    }
    V W = b_.dense_f32(w, {K});
    if (X->src[2]) {
        V ff = f32(value(X->src[2]));
        ff = b_.reshape(ff, {X->src[2]->ne[0]});
        ff = b_.slice(ff, {0}, {K});
        W = b_.div(W, ff);
    }
    V pos = b_.convert(b_.reshape(value(X->src[1]), {X->src[1]->ne[0]}), "f32");
    V theta;
    if (mrope) {
        // 4 position ids per token (t, h, w, e); each pair k takes one of them by its section
        V P = b_.reshape(pos, {4, ne2});
        const int64_t sect_dims = (int64_t) sect[0] + sect[1] + sect[2] + sect[3];
        std::vector<std::vector<float>> mask(4, std::vector<float>(K, 0.0f));
        for (int64_t k = 0; k < K; k++) {
            const int64_t sector = k % sect_dims;
            int x = 3;
            if (mode == GGML_ROPE_TYPE_IMROPE) {
                if (sector % 3 == 1 && sector < 3 * (int64_t) sect[1])      x = 1;
                else if (sector % 3 == 2 && sector < 3 * (int64_t) sect[2]) x = 2;
                else if (sector % 3 == 0 && sector < 3 * (int64_t) sect[0]) x = 0;
            } else {
                const int64_t sec_w = (int64_t) sect[0] + sect[1];
                if (sector >= sect[0] && sector < sec_w)                  x = 1;
                else if (sector >= sec_w && sector < sec_w + sect[2])     x = 2;
                else if (sector >= sec_w + sect[2])                       x = 3;
                else                                                      x = 0;
            }
            mask[x][k] = 1.0f;
        }
        V Wb = b_.broadcast_in_dim(W, {ne2, K}, {1});
        bool have_theta = false;
        for (int x = 0; x < 4; x++) {
            if (std::none_of(mask[x].begin(), mask[x].end(), [](float v) { return v != 0.0f; })) continue;
            V px = b_.reshape(b_.slice(P, {x, 0}, {x + 1, ne2}), {ne2});
            V t = b_.mul(b_.mul(b_.broadcast_in_dim(px, {ne2, K}, {0}), Wb),
                         b_.broadcast_in_dim(b_.dense_f32(mask[x], {K}), {ne2, K}, {1}));
            theta = have_theta ? b_.add(theta, t) : t;
            have_theta = true;
        }
    } else {
        pos = b_.slice(pos, {0}, {ne2});
        theta = b_.mul(b_.broadcast_in_dim(pos, {ne2, K}, {0}), b_.broadcast_in_dim(W, {ne2, K}, {1}));
    }
    V cs = b_.mul_s(b_.unary("cosine", theta), mscale);
    V sn = b_.mul_s(b_.unary("sine", theta), mscale);
    Shape csh = {ne3, ne2, ne1, K};
    cs = b_.broadcast_in_dim(cs, csh, {1, 3});
    sn = b_.broadcast_in_dim(sn, csh, {1, 3});

    V x = f32(value(s0));
    V xr = b_.slice(x, {0, 0, 0, n_offs}, {ne3, ne2, ne1, n_offs + n_dims});
    V x0, x1;
    if (mode == GGML_ROPE_TYPE_NORMAL) {
        V xp = b_.reshape(xr, {ne3, ne2, ne1, K, 2});
        x0 = b_.reshape(b_.slice(xp, {0, 0, 0, 0, 0}, {ne3, ne2, ne1, K, 1}), csh);
        x1 = b_.reshape(b_.slice(xp, {0, 0, 0, 0, 1}, {ne3, ne2, ne1, K, 2}), csh);
    } else {
        x0 = b_.slice(xr, {0, 0, 0, 0}, {ne3, ne2, ne1, K});
        x1 = b_.slice(xr, {0, 0, 0, K}, {ne3, ne2, ne1, 2 * K});
    }
    V y0 = b_.sub(b_.mul(x0, cs), b_.mul(x1, sn));
    V y1 = b_.add(b_.mul(x0, sn), b_.mul(x1, cs));
    V y;
    if (mode == GGML_ROPE_TYPE_NORMAL) {
        Shape s5 = {ne3, ne2, ne1, K, 1};
        y = b_.reshape(b_.concat({b_.reshape(y0, s5), b_.reshape(y1, s5)}, 4), {ne3, ne2, ne1, (int64_t) n_dims});
    } else {
        y = b_.concat({y0, y1}, 3);
    }
    std::vector<V> parts;
    if (n_offs > 0) parts.push_back(b_.slice(x, {0, 0, 0, 0}, {ne3, ne2, ne1, n_offs}));
    parts.push_back(y);
    if (n_offs + n_dims < ne0) parts.push_back(b_.slice(x, {0, 0, 0, n_offs + n_dims}, {ne3, ne2, ne1, ne0}));
    return b_.concat(parts, 3);
}

V Lowerer::op_get_rows(const ggml_tensor * X) {
    const ggml_tensor * a = X->src[0];
    const ggml_tensor * ix = X->src[1];
    V A = value(a);  // [a3, a2, a1, a0 or rowbytes]
    V I = b_.reshape(value(ix), {ix->ne[2], ix->ne[1], ix->ne[0]});  // [i3=a3, i2=a2, n]
    Shape ish = {ix->ne[2], ix->ne[1], ix->ne[0], 1};
    V c3 = b_.iota(ish, 0, "i32");
    V c2 = b_.iota(ish, 1, "i32");
    V c1 = b_.reshape(I, ish);
    V idx = b_.concat({c3, c2, c1}, 3);
    const int64_t w = A.sh[3];
    Shape out = {ix->ne[2], ix->ne[1], ix->ne[0], w};
    V g = b_.gather(A, idx, out, {3}, {0, 1, 2}, {0, 1, 2}, 3, {1, 1, 1, w});
    if (as_int8(a)) {
        V S = scales_of(a);
        const int64_t nb = S.sh[3];
        V gs = b_.gather(S, idx, {ix->ne[2], ix->ne[1], ix->ne[0], nb}, {3}, {0, 1, 2}, {0, 1, 2}, 3, {1, 1, 1, nb});
        return apply_scales(g, gs);
    }
    if (is_block_quant(a->type) && !converted_on_upload(root_of(a))) return dq_.blocks(g, a->type, a->ne[0]);
    return g;
}

V Lowerer::op_set_rows(const ggml_tensor * X) {
    const ggml_tensor * src = X->src[0];   // [nc, nr, ne02, ne03]
    const ggml_tensor * ix  = X->src[1];   // [nr, ne11, ne12]
    const ggml_tensor * dst = X->src[2];   // [nc, ne1, ne02, ne03]
    V D = value(dst);
    V S = b_.convert(value(src), et_of(X->type));
    const int64_t nr = src->ne[1], ne02 = src->ne[2], ne03 = src->ne[3];
    V I = b_.convert(value(ix), "i32");           // [1, ne12, ne11, nr]
    I = tile(I, {1, ne03, ne02, nr});
    Shape ish = {ne03, ne02, nr, 1};
    I = b_.reshape(I, ish);
    V c3 = b_.iota(ish, 0, "i32");
    V c2 = b_.iota(ish, 1, "i32");
    V idx = b_.concat({c3, c2, I}, 3);
    return b_.scatter(D, idx, S, {3}, {0, 1, 2}, {0, 1, 2}, 3);
}

// keep the mask's cells picked by top_k (through blocks, if given) and by extra, -inf elsewhere
V Lowerer::op_top_k_mask(const ggml_tensor * X) {
    const ggml_tensor * mask = X->src[0], * top_k = X->src[1], * score = X->src[2], * blocks = X->src[3],
                       * extra = X->src[4];
    const int64_t n_kv = X->ne[0];
    const int64_t R    = X->ne[1] * X->ne[2] * X->ne[3];
    const int64_t n_top = top_k->ne[0];

    // one mask row for every row, or one row per row (supports_op rejects the modular case in between)
    V Mv = f32(value(mask));
    V Mr = mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == 1 ? b_.bcast_to(b_.reshape(Mv, {1, n_kv}), {R, n_kv})
                                                                    : b_.reshape(Mv, {R, n_kv});

    const int64_t n_pick = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);
    V P    = b_.reshape(b_.convert(value(top_k), "i32"), {R, n_top});
    V zero = b_.splat(0, P.sh, "i32");
    V Pc   = b_.min(b_.max(P, zero), b_.splat((double) (n_pick - 1), P.sh, "i32"));
    // a pick out of range, or one whose score is not above -inf, is skipped
    V live = b_.compare("GE", P, zero, "SIGNED");
    live = b_.binary("and", live, b_.compare("LT", P, b_.splat((double) n_pick, P.sh, "i32"), "SIGNED"));
    if (score) {
        // every operand dim the slice starts at has to be in the index vector, so the row goes in with the pick
        V Sv   = b_.reshape(f32(value(score)), {R, n_pick, 1});
        Shape ish = {R, n_top, 1};
        V sidx = b_.concat({b_.iota(ish, 0, "i32"), b_.reshape(Pc, ish)}, 2);
        V s    = b_.reshape(b_.gather(Sv, sidx, {R, n_top, 1}, {2}, {0, 1}, {0, 1}, 2, {1, 1, 1}), {R, n_top});
        live = b_.binary("and", live, b_.compare("GT", s, b_.splat(-INFINITY, s.sh, "f32")));
    }

    V C, ok;
    if (blocks) {
        const int64_t n_blk = blocks->ne[0];
        V Bv   = b_.reshape(b_.convert(value(blocks), "i32"), {n_pick, n_blk});
        V cols = b_.gather(Bv, b_.reshape(Pc, {R, n_top, 1}), {R, n_top, n_blk}, {2}, {0}, {0}, 2, {1, n_blk});
        V lv   = b_.bcast_to(b_.reshape(live, {R, n_top, 1}), {R, n_top, n_blk});
        ok = b_.binary("and", lv, b_.compare("GE", cols, b_.splat(0, cols.sh, "i32"), "SIGNED"));
        ok = b_.binary("and", ok, b_.compare("LT", cols, b_.splat((double) n_kv, cols.sh, "i32"), "SIGNED"));
        C  = b_.reshape(cols, {R, n_top * n_blk});
        ok = b_.reshape(ok, {R, n_top * n_blk});
    } else {
        C  = P;
        ok = b_.binary("and", live, b_.compare("LT", P, b_.splat((double) n_kv, P.sh, "i32"), "SIGNED"));
    }
    if (extra) {
        V E   = b_.reshape(b_.convert(value(extra), "i32"), {R, extra->ne[0]});
        V eok = b_.compare("GE", E, b_.splat(0, E.sh, "i32"), "SIGNED");
        eok = b_.binary("and", eok, b_.compare("LT", E, b_.splat((double) n_kv, E.sh, "i32"), "SIGNED"));
        C  = b_.concat({C, E}, 1);
        ok = b_.concat({ok, eok}, 1);
    }

    // a dead or out-of-range cell is sent to a spare column, which is sliced off again
    const int64_t N = C.sh[1];
    Shape ish = {R, N, 1};
    V col = b_.select(ok, C, b_.splat((double) n_kv, C.sh, "i32"));
    V idx = b_.concat({b_.iota(ish, 0, "i32"), b_.reshape(col, ish)}, 2);
    V acc = b_.splat(0.0, {R, n_kv + 1, 1}, "f32");
    V sc  = b_.scatter(acc, idx, b_.splat(1.0, {R, N, 1}, "f32"), {2}, {0, 1}, {0, 1}, 2);
    V kept = b_.reshape(b_.slice(sc, {0, 0, 0}, {R, n_kv, 1}), {R, n_kv});
    V out  = b_.select(b_.compare("GT", kept, b_.splat(0.5, kept.sh, "f32")), Mr,
                       b_.splat(-INFINITY, Mr.sh, "f32"));
    return b_.reshape(b_.convert(out, et_of(X->type)), shape4(X));
}

V Lowerer::op_soft_max(const ggml_tensor * X) {
    float scale, max_bias;
    memcpy(&scale, (const float *) X->op_params + 0, 4);
    memcpy(&max_bias, (const float *) X->op_params + 1, 4);
    V x = f32(value(X->src[0]));
    if (scale != 1.0f) x = b_.mul_s(x, scale);
    if (X->src[1]) {
        const ggml_tensor * m = X->src[1];
        V mv = f32(value(m));
        mv = b_.slice(mv, {0, 0, 0, 0}, {m->ne[3], m->ne[2], X->ne[1], m->ne[0]});
        x = b_.add(x, tile(mv, x.sh));
    }
    V mx = b_.bcast_to(reduce_last(x, "maximum"), x.sh);
    V e = b_.unary("exponential", b_.sub(x, mx));
    V s = b_.bcast_to(reduce_last(e, "add"), x.sh);
    return b_.div(e, s);
}

V Lowerer::op_l2_norm(const ggml_tensor * X) {
    float eps;
    memcpy(&eps, X->op_params, sizeof(float));
    const V x = f32_value(X->src[0]);
    const V n = reduce_last(b_.mul(x, x), "add");
    const V scale = b_.div(b_.splat(1.0, n.sh, "f32"), b_.max(b_.unary("sqrt", n), b_.splat(eps, n.sh, "f32")));
    return b_.mul(x, b_.bcast_to(scale, x.sh));
}

V Lowerer::op_ssm_conv(const ggml_tensor * X) {
    // depthwise causal conv1d: out[s, t, c] = sum_k x[s, c, t + k] * w[c, k]
    const ggml_tensor * sx = X->src[0];
    const ggml_tensor * c  = X->src[1];
    const int64_t d_conv = c->ne[0], d_inner = c->ne[1], n_t = X->ne[1], n_s = X->ne[2];

    const V a = f32_value(sx);   // [1, n_s, d_inner, d_conv - 1 + n_t]
    const V w = f32_value(c);    // [1, 1, d_inner, d_conv]

    V acc;
    for (int64_t k = 0; k < d_conv; k++) {
        const V x  = b_.slice(a, {0, 0, 0, k}, {1, n_s, d_inner, k + n_t});
        const V kw = b_.bcast_to(b_.slice(w, {0, 0, 0, k}, {1, 1, d_inner, k + 1}), x.sh);
        acc = k ? b_.add(acc, b_.mul(x, kw)) : b_.mul(x, kw);
    }
    return b_.transpose(acc, {0, 1, 3, 2});   // [1, n_s, n_t, d_inner]
}

V Lowerer::op_dsv4_hc_pre(const ggml_tensor * X) {
    // out[i, t] = scale * sum_h x[i, h, t] * (gated ? sigmoid(w[i, h, t]) : w[h, t])
    const float scale = ggml_get_op_params_f32(X, 0);
    const bool  gated = ggml_get_op_params_i32(X, 1) != 0;

    const V x = f32(value(X->src[0]));   // [1, n_tokens, hc, n_embd]
    V       w = f32(value(X->src[1]));
    if (gated) {
        w = b_.unary("logistic", w);
    } else {
        // {hc, n_tokens} -> [1, n_tokens, hc, 1], then over n_embd
        w = b_.bcast_to(b_.transpose(w, {0, 2, 3, 1}), x.sh);
    }
    return b_.mul_s(b_.reduce(b_.mul(x, w), {2}, "add"), scale);
}

V Lowerer::op_dsv4_hc_post(const ggml_tensor * X) {
    // out[i, d, t] = x[i, t] * post[d, t] + sum_s residual[i, s, t] * comb[d, s, t]; comb NULL keeps each stream
    const V x   = f32(value(X->src[0]));   // [1, 1, n_tokens, n_embd]
    const V res = f32(value(X->src[1]));   // [1, n_tokens, hc, n_embd]
    const V p   = f32(value(X->src[2]));   // [1, 1, n_tokens, hc]

    // x is {1, 1, n_tokens, n_embd}: move the tokens next to the residual's before broadcasting over hc
    V out = b_.mul(b_.bcast_to(b_.transpose(x, {0, 2, 1, 3}), res.sh),
                   b_.bcast_to(b_.transpose(p, {0, 2, 3, 1}), res.sh));
    if (X->src[3]) {
        const V c = f32(value(X->src[3]));   // [1, n_tokens, hc_src, hc_dst]
        // batch over tokens, contract the source stream -> [1, n_tokens, n_embd, hc_dst]
        const V m = b_.dot_general(res, c, {0, 1}, {0, 1}, {2}, {2}, "f32", prec_.c_str());
        out = b_.add(out, b_.transpose(m, {0, 1, 3, 2}));
    } else {
        out = b_.add(out, res);
    }
    return out;
}

V Lowerer::op_lightning_indexer(const ggml_tensor * X) {
    // out[ik, t, s] = sum_h max(0, dot(q[:, h, t, s], k[:, 0, ik, s])) * w[h, t, s] + mask[ik, t, s % nm]
    const ggml_tensor * q = X->src[0], * k = X->src[1], * w = X->src[2], * m = X->src[3];
    const int64_t n_stream = q->ne[3], n_kv = k->ne[2], hsk = q->ne[0];

    const V Q = f32(value(q));                                     // [n_stream, n_tokens, n_head, hsk]
    const V K = b_.reshape(f32_value(k), {n_stream, n_kv, hsk});   // the single kv head carries no information
    const V W = b_.transpose(f32(value(w)), {0, 2, 3, 1});         // [n_stream, n_tokens, n_head, 1]

    V qk = b_.dot_general(Q, K, {0}, {0}, {3}, {2}, "f32", prec_.c_str());   // [n_stream, n_tokens, n_head, n_kv]
    qk = b_.max(qk, b_.splat(0, qk.sh, qk.et));
    const V score = b_.reshape(b_.reduce(b_.mul(qk, b_.bcast_to(W, qk.sh)), {2}, "add"), shape4(X));
    return b_.add(score, tile(f32(value(m)), shape4(X)));
}

V Lowerer::op_gated_delta_net(const ggml_tensor * X) {
    // token-sequential scan; the state is a matrix M[j][i] per (sequence, head), i.e. shape4 [B, H, S_v, S_v]
    const ggml_tensor * q = X->src[0], * k = X->src[1], * v = X->src[2], * g = X->src[3], * beta = X->src[4],
                      * state = X->src[5];
    const int64_t S_v = v->ne[0], H = v->ne[1], T = v->ne[2], B = v->ne[3];
    const int64_t K = ggml_get_op_params_i32(X, 0);

    // q/k may carry fewer heads (head iv1 reads head iv1 % n1) or fewer sequences (sequence iv3 reads iv3 / (B / n3))
    auto expand = [&](const V & x, int64_t n3, int64_t n1) {
        V r = x;
        if (n1 < H) r = b_.reshape(b_.broadcast_in_dim(r, {n3, T, H / n1, n1, S_v}, {0, 1, 3, 4}), {n3, T, H, S_v});
        if (n3 < B) r = b_.reshape(b_.broadcast_in_dim(r, {n3, B / n3, T, H, S_v}, {0, 2, 3, 4}), {B, T, H, S_v});
        return r;
    };

    const V Q  = expand(f32_value(q), q->ne[3], q->ne[1]);   // [B, T, H, S_v]
    const V Kk = expand(f32_value(k), k->ne[3], k->ne[1]);
    const V Vv = f32_value(v);
    const V G  = f32_value(g);                              // [B, T, H, 1 or S_v]
    const V Bt = f32_value(beta);                           // [B, T, H, 1]

    // the while regions are isolated, so everything the body reads has to be a carried value
    std::vector<V> init = {f32_value(state), b_.splat(0, {B, T, H, S_v}, "f32")};
    if (K > 1) init.push_back(b_.splat(0, {K, B, H, S_v, S_v}, "f32"));
    init.push_back(b_.scalar(0, "i32"));            // t
    init.push_back(Q);
    init.push_back(Kk);
    init.push_back(Vv);
    init.push_back(G);
    init.push_back(Bt);
    init.push_back(b_.scalar(0, "i32"));
    init.push_back(b_.scalar(1, "i32"));
    init.push_back(b_.scalar((double) T, "i32"));

    const size_t i_t    = K > 1 ? 3 : 2;
    const size_t i_zero = i_t + 6, i_one = i_t + 7, i_n = i_t + 8;

    const std::vector<V> out = b_.while_loop(
        init, [&](const std::vector<V> & a) { return b_.compare("LT", a[i_t], a[i_n]); },
        [&](const std::vector<V> & a) {
            const V & t = a[i_t], & zero = a[i_zero];
            auto token = [&](const V & x) { return b_.transpose(b_.dynamic_slice(x, {zero, t, zero, zero}, {B, 1, H, x.sh[3]}), {0, 2, 1, 3}); };
            const V qt = token(a[i_t + 1]);                          // [B, H, 1, S_v]
            const V kt = token(a[i_t + 2]);
            const V vt = b_.reshape(token(a[i_t + 3]), {B, H, S_v}); // [B, H, S_v]
            const V gt = token(a[i_t + 4]);                          // [B, H, 1, 1 or S_v]
            const V bt = b_.reshape(token(a[i_t + 5]), {B, H, 1});

            // M *= exp(g) (per-column for the vector gate, scalar otherwise)
            V M = b_.mul(a[0], b_.bcast_to(b_.unary("exponential", gt), a[0].sh));
            // delta = (v - M k) beta, M += delta k^T, attn = (M q) / sqrt(S_v)
            const V delta = b_.mul(b_.sub(vt, b_.reduce(b_.mul(M, b_.bcast_to(kt, M.sh)), {3}, "add")),
                                   b_.bcast_to(bt, vt.sh));
            M = b_.add(M, b_.mul(b_.bcast_to(b_.reshape(delta, {B, H, S_v, 1}), M.sh), b_.bcast_to(kt, M.sh)));
            const V attn = b_.mul_s(b_.reduce(b_.mul(M, b_.bcast_to(qt, M.sh)), {3}, "add"), 1.0 / std::sqrt((double) S_v));

            std::vector<V> next = a;
            next[0]   = M;
            next[1]   = b_.dynamic_update_slice(a[1], b_.reshape(attn, {B, 1, H, S_v}), {zero, t, zero, zero});
            next[i_t] = b_.add(t, a[i_one]);
            if (K > 1) {
                // slot 0 is the most recent state: token t writes slot T - 1 - t
                const V slot = b_.sub(b_.scalar((double) (T - 1), "i32"), t);
                next[2] = b_.dynamic_update_slice(a[2], b_.reshape(M, {1, B, H, S_v, S_v}), {slot, zero, zero, zero, zero});
            }
            return next;
        });

    // dst is one flat buffer: the attention scores, then K state snapshots
    const V states = K > 1 ? out[2] : out[0];
    const V flat   = b_.concat({b_.reshape(out[1], {out[1].nelem()}), b_.reshape(states, {states.nelem()})}, 0);
    return b_.reshape(flat, shape4(X));
}

V Lowerer::op_glu(const ggml_tensor * X) {
    const int32_t swapped = ggml_get_op_params_i32(X, 1);
    V a, g;
    if (X->src[1]) {
        a = f32(value(X->src[0]));
        g = f32(value(X->src[1]));
    } else {
        V x = f32(value(X->src[0]));
        const int64_t nc = X->ne[0];
        a = b_.slice(x, {0, 0, 0, 0}, {x.sh[0], x.sh[1], x.sh[2], nc});
        g = b_.slice(x, {0, 0, 0, nc}, {x.sh[0], x.sh[1], x.sh[2], 2 * nc});
    }
    if (swapped) std::swap(a, g);
    V act;
    switch (ggml_get_glu_op(X)) {
        case GGML_GLU_OP_REGLU:       act = act_relu(a); break;
        case GGML_GLU_OP_GEGLU:       act = act_gelu(a); break;
        case GGML_GLU_OP_SWIGLU:      act = act_silu(a); break;
        case GGML_GLU_OP_GEGLU_ERF:   act = act_gelu_erf(a); break;
        case GGML_GLU_OP_GEGLU_QUICK: act = act_gelu_quick(a); break;
        default: throw std::runtime_error("ggml-tpu: unsupported glu op");
    }
    return b_.mul(act, g);
}

V Lowerer::op_unary(const ggml_tensor * X) {
    V x = f32(value(X->src[0]));
    switch (ggml_get_unary_op(X)) {
        case GGML_UNARY_OP_ABS:         return b_.unary("abs", x);
        case GGML_UNARY_OP_SGN:         return b_.unary("sign", x);
        case GGML_UNARY_OP_NEG:         return b_.unary("negate", x);
        case GGML_UNARY_OP_STEP: {
            V z = b_.splat(0, x.sh, x.et);
            return b_.select(b_.compare("GT", x, z), b_.splat(1, x.sh, x.et), z);
        }
        case GGML_UNARY_OP_TANH:        return b_.unary("tanh", x);
        case GGML_UNARY_OP_ELU: {
            V z = b_.splat(0, x.sh, x.et);
            return b_.select(b_.compare("GT", x, z), x, b_.unary("exponential_minus_one", x));
        }
        case GGML_UNARY_OP_RELU:        return act_relu(x);
        case GGML_UNARY_OP_SIGMOID:     return b_.unary("logistic", x);
        case GGML_UNARY_OP_GELU:        return act_gelu(x);
        case GGML_UNARY_OP_GELU_QUICK:  return act_gelu_quick(x);
        case GGML_UNARY_OP_SILU:        return act_silu(x);
        case GGML_UNARY_OP_HARDSWISH:
        case GGML_UNARY_OP_HARDSIGMOID: {
            V hs = b_.clamp(b_.scalar(0, "f32"), b_.mul_s(b_.add_s(x, 3.0), 1.0 / 6.0), b_.scalar(1, "f32"));
            return ggml_get_unary_op(X) == GGML_UNARY_OP_HARDSWISH ? b_.mul(x, hs) : hs;
        }
        case GGML_UNARY_OP_EXP:         return b_.unary("exponential", x);
        case GGML_UNARY_OP_GELU_ERF:    return act_gelu_erf(x);
        case GGML_UNARY_OP_SOFTPLUS: {
            // max(x,0) + log1p(exp(-|x|)) keeps exp() from overflowing for large x
            V m = b_.max(x, b_.splat(0, x.sh, x.et));
            return b_.add(m, b_.unary("log_plus_one", b_.unary("exponential", b_.unary("negate", b_.unary("abs", x)))));
        }
        default: throw std::runtime_error("ggml-tpu: unsupported unary op");
    }
}

V Lowerer::compute(const ggml_tensor * X) {
    const std::string oet = et_of(X->type);
    switch (X->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            V a = f32(value(X->src[0]));
            V c = tile(f32(value(X->src[1])), a.sh);
            const char * op = X->op == GGML_OP_ADD ? "add" : X->op == GGML_OP_SUB ? "subtract"
                            : X->op == GGML_OP_MUL ? "multiply" : "divide";
            return b_.binary(op, a, c);
        }
        case GGML_OP_SCALE: {
            const float s = ggml_get_op_params_f32(X, 0), bias = ggml_get_op_params_f32(X, 1);
            V x = f32(value(X->src[0]));
            x = b_.mul_s(x, s);
            if (bias != 0.0f) x = b_.add_s(x, bias);
            return x;
        }
        case GGML_OP_SQR:  { V x = f32(value(X->src[0])); return b_.mul(x, x); }
        case GGML_OP_SQRT: return b_.unary("sqrt", f32(value(X->src[0])));
        case GGML_OP_LOG:  return b_.unary("log", f32(value(X->src[0])));
        case GGML_OP_SIN:  return b_.unary("sine", f32(value(X->src[0])));
        case GGML_OP_COS:  return b_.unary("cosine", f32(value(X->src[0])));
        case GGML_OP_CLAMP: {
            const float lo = ggml_get_op_params_f32(X, 0), hi = ggml_get_op_params_f32(X, 1);
            return b_.clamp(b_.scalar(lo, "f32"), f32(value(X->src[0])), b_.scalar(hi, "f32"));
        }
        case GGML_OP_SUM_ROWS: return reduce_last(f32(value(X->src[0])), "add");
        case GGML_OP_MEAN: {
            V r = reduce_last(f32(value(X->src[0])), "add");
            return b_.mul_s(r, 1.0 / (double) X->src[0]->ne[0]);
        }
        case GGML_OP_SUM: {
            V x = f32(value(X->src[0]));
            return b_.reshape(b_.reduce(x, {0, 1, 2, 3}, "add"), {1, 1, 1, 1});
        }
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM: {
            const float eps = ggml_get_op_params_f32(X, 0);
            V x = f32(value(X->src[0]));
            const double inv_n = 1.0 / (double) x.sh[3];
            if (X->op == GGML_OP_NORM) {
                V mean = b_.bcast_to(b_.mul_s(reduce_last(x, "add"), inv_n), x.sh);
                x = b_.sub(x, mean);
            }
            V ms = b_.mul_s(reduce_last(b_.mul(x, x), "add"), inv_n);
            V r = b_.unary("rsqrt", b_.add_s(ms, eps));
            return b_.mul(x, b_.bcast_to(r, x.sh));
        }
        case GGML_OP_L2_NORM:   return op_l2_norm(X);
        case GGML_OP_UNARY:    return op_unary(X);
        case GGML_OP_GLU:      return op_glu(X);
        case GGML_OP_SOFT_MAX: return op_soft_max(X);
        case GGML_OP_SSM_CONV: return op_ssm_conv(X);
        case GGML_OP_DSV4_HC_PRE: return op_dsv4_hc_pre(X);
        case GGML_OP_DSV4_HC_POST: return op_dsv4_hc_post(X);
        case GGML_OP_LIGHTNING_INDEXER: return op_lightning_indexer(X);
        case GGML_OP_GATED_DELTA_NET: return op_gated_delta_net(X);
        case GGML_OP_ROPE:     return op_rope(X);
        case GGML_OP_MUL_MAT:  return op_mul_mat(X);
        case GGML_OP_MUL_MAT_ID: return op_mul_mat_id(X);
        case GGML_OP_GET_ROWS: return op_get_rows(X);
        case GGML_OP_SET_ROWS: return op_set_rows(X);
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT: {
            V x = b_.convert(value(X->src[0]), oet);
            return b_.reshape(b_.reshape(x, {x.nelem()}), shape4(X));
        }
        case GGML_OP_PAD: {
            const int32_t * p = (const int32_t *) X->op_params;
            V x = f32(value(X->src[0]));
            return b_.pad(x, b_.scalar(0, "f32"), {p[6], p[4], p[2], p[0]}, {p[7], p[5], p[3], p[1]});
        }
        case GGML_OP_CONCAT: {
            const int dim = ggml_get_op_params_i32(X, 0);
            return b_.concat({value(X->src[0]), value(X->src[1])}, 3 - dim);
        }
        case GGML_OP_REPEAT:
            return tile(b_.convert(value(X->src[0]), oet), shape4(X));
        case GGML_OP_FILL:
            // src[0] only supplies the shape; its contents are overwritten
            return b_.splat(ggml_get_op_params_f32(X, 0), shape4(X), "f32");
        case GGML_OP_ADD_ID: {
            const ggml_tensor * a = X->src[0], * bt = X->src[1], * id = X->src[2];
            // ids[i1, i2] picks row ids[i1,i2] of the [n_expert, ne0] table for every i0
            V I = b_.reshape(b_.convert(value(id), "i32"), {a->ne[3], a->ne[2], a->ne[1], 1});
            V tbl = b_.reshape(f32(value(bt)), {bt->ne[1], bt->ne[0]});
            // an id of -1 adds nothing: send it to a zero row appended to the table
            V tbl0 = b_.concat({tbl, b_.splat(0.0, {1, bt->ne[0]}, "f32")}, 0);
            V I0 = b_.select(b_.compare("GE", I, b_.splat(0, I.sh, "i32"), "SIGNED"), I,
                             b_.splat((double) bt->ne[1], I.sh, "i32"));
            V G = b_.gather(tbl0, I0, shape4(X), {3}, {0}, {0}, 3, {1, a->ne[0]});
            return b_.add(f32(value(a)), G);
        }
        case GGML_OP_ARGSORT: {
            V x = f32(value(X->src[0]));
            return b_.sort_indices(x, x.rank() - 1, ggml_get_op_params_i32(X, 0) == GGML_SORT_ORDER_DESC);
        }
        case GGML_OP_TOP_K: {
            // the k largest indices, in descending order; ggml only guarantees the set, not the order
            V x = f32(value(X->src[0]));
            V idx = b_.sort_indices(x, x.rank() - 1, true);
            return b_.slice(idx, {0, 0, 0, 0}, {x.sh[0], x.sh[1], x.sh[2], X->ne[0]});
        }
        case GGML_OP_CUMSUM: {
            V x = f32(value(X->src[0]));
            return b_.cumsum(x, x.rank() - 1);
        }
        case GGML_OP_TOP_K_MASK: return op_top_k_mask(X);
        default:
            throw std::runtime_error(std::string("ggml-tpu: op not implemented: ") + ggml_op_desc(X));
    }
}

Lowered Lowerer::run(const ggml_cgraph * g) {
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(g));
    std::unordered_set<const ggml_tensor *> used;
    // in-graph src references per tensor, counted over every node of the split, like cgraph->use_counts
    std::unordered_map<const ggml_tensor *, int> refs;
    std::vector<const ggml_tensor *> nodes;
    for (int i = 0; i < n; i++) {
        const ggml_tensor * X = ggml_graph_node(const_cast<ggml_cgraph *>(g), i);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (X->src[s]) {
                used.insert(X->src[s]);
                refs[X->src[s]]++;
            }
        }
        if ((X->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
        nodes.push_back(X);
    }

    // A split is a ggml_graph_view, so use_counts is the whole graph's count. A root this split computes whose
    // count exceeds the references seen here is also read by a later split; llama.cpp only copies a cross-split
    // input when the two splits sit on different backends, so nothing else would keep it.
    auto read_later = [&](const ggml_tensor * X) {
        if (!g->use_counts) return false;
        const size_t pos = ggml_hash_find(&g->visited_hash_set, X);
        return pos != GGML_HASHSET_FULL && ggml_bitset_get(g->visited_hash_set.used, pos) && g->use_counts[pos] > refs[X];
    };

    for (const ggml_tensor * X : nodes) {
        if (is_view_op(X->op)) continue;
        V v = b_.convert(compute(X), et_of(X->type));
        v = b_.reshape(v, shape4(X));
        nodeval_[X] = v;
        const ggml_tensor * R = root_of(X);
        if (X->view_src) {
            const bool whole = X->view_offs == 0 && ggml_nelements(X) == ggml_nelements(R) && ggml_is_contiguous(X) &&
                               ggml_is_contiguous(R) &&
                               X->type == R->type && is_plain(R->type);
            if (whole && !rootval_.count(R)) {
                // overwrites all of R: its old contents are not needed, so R is not a program input
                Shape sh;
                std::string et;
                root_array_desc(R, 0, sh, et);
                rootval_[R] = b_.reshape(v, sh);
            } else {
                rootval_[R] = write_layout(rootvalue(R), R, X, v);
            }
            if (written_set_.insert(R).second) written_.push_back(R);
        } else {
            if (!ggml_is_contiguous(X)) throw std::runtime_error(std::string("ggml-tpu: computed tensor is not dense: ") + X->name);
            rootval_[X] = v;
            if (computed_set_.insert(X).second) computed_.push_back(X);
        }
        nodever_[X] = ++rootver_[R];
    }

    Lowered out;
    std::unordered_set<const ggml_tensor *> out_set;
    auto add_out = [&](const ggml_tensor * R) {
        if (!computed_set_.count(R) && !written_set_.count(R)) return;
        if (out_set.insert(R).second) out.outputs.push_back(R);
    };
    for (auto * R : written_) add_out(R);
    for (const ggml_tensor * X : nodes) {
        if (!used.count(X) || (X->flags & GGML_TENSOR_FLAG_OUTPUT) || mat_all_ || keep_.count(X) || keep_.count(root_of(X)) ||
            read_later(X)) {
            add_out(root_of(X));
        }
    }
    for (auto * R : computed_) if (!out_set.count(R)) out.dropped.push_back(R);

    std::vector<V> results;
    for (auto * R : out.outputs) results.push_back(rootval_.at(R));
    out.params = params_;
    out.mlir = b_.finish(results);
    return out;
}

} // namespace

Lowered lower_graph(const ggml_cgraph * g, bool materialize_all, const std::unordered_set<const ggml_tensor *> & keep) {
    Lowerer l(materialize_all, keep);
    return l.run(g);
}

} // namespace tpu
