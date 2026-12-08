#include "dequant.h"

#include <stdexcept>
#include <vector>

#include "quant_tables.inc"

namespace tpu {

using hlo::Shape;
using hlo::V;

bool is_block_quant(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

namespace {

V f32(hlo::Builder & b, const V & v) { return b.convert(v, "f32"); }

V andv(hlo::Builder & b, const V & v, int m) { return b.binary("and", v, b.splat(m, v.sh, v.et)); }
V shrv(hlo::Builder & b, const V & v, int s) { return b.binary("shift_right_logical", v, b.splat(s, v.sh, v.et)); }
V shlv(hlo::Builder & b, const V & v, int s) { return b.binary("shift_left", v, b.splat(s, v.sh, v.et)); }
V orv(hlo::Builder & b, const V & a, const V & c) { return b.binary("or", a, c); }

// a new axis of size xs.size() at position axis
V stack(hlo::Builder & b, const std::vector<V> & xs, int axis) {
    std::vector<V> r;
    for (const V & x : xs) {
        Shape s = x.sh;
        s.insert(s.begin() + axis, 1);
        r.push_back(b.reshape(x, s));
    }
    return b.concat(r, axis);
}

// repeat every element of the last dim n times: [.., d] -> [.., d*n]
V rep_last(hlo::Builder & b, const V & v, int64_t n) {
    Shape s = v.sh, t = v.sh, o = v.sh;
    s.push_back(1);
    t.push_back(n);
    o.back() *= n;
    std::vector<int64_t> dims(s.size());
    for (size_t i = 0; i < dims.size(); i++) dims[i] = (int64_t) i;
    return b.reshape(b.broadcast_in_dim(b.reshape(v, s), t, dims), o);
}

// one element of the last dim: [.., d] -> [.., 1]
V last(hlo::Builder & b, const V & v, int64_t i) {
    Shape st(v.sh.size(), 0), lim = v.sh;
    st.back() = i;
    lim.back() = i + 1;
    return b.slice(v, st, lim);
}

// little-endian 32-bit word from four ui8 bytes of shape [.., 1] -> i32 [.., 1]
V word32(hlo::Builder & b, const V & b0, const V & b1, const V & b2, const V & b3) {
    V w = b.convert(b0, "i32");
    w = b.add(w, b.mul(b.convert(b1, "i32"), b.splat(256, b1.sh, "i32")));
    w = b.add(w, b.mul(b.convert(b2, "i32"), b.splat(65536, b2.sh, "i32")));
    w = b.add(w, b.mul(b.convert(b3, "i32"), b.splat(16777216, b3.sh, "i32")));
    return w;
}

// a block row reshaped to [lead..., nb, bs]
struct Blk {
    hlo::Builder & b;
    V              v;
    Shape          lead;  // dims before the block axis
    int64_t        nb;
    int64_t        bs;

    Blk(hlo::Builder & b_, const V & q, int64_t bs_) : b(b_), bs(bs_) {
        lead = Shape(q.sh.begin(), q.sh.end() - 1);
        nb   = q.sh.back() / bs_;
        if (nb * bs_ != q.sh.back()) throw std::runtime_error("dequant: row size is not a multiple of the block size");
        v = b.reshape(q, shape({bs_}));
    }

    int   nd() const { return (int) lead.size(); }   // index of the block axis
    int   rank() const { return v.rank(); }
    Shape shape(const Shape & t) const {
        Shape s = lead;
        s.push_back(nb);
        for (int64_t d : t) s.push_back(d);
        return s;
    }
    V at(int64_t a, int64_t e) const {
        Shape st(v.sh.size(), 0), lim = v.sh;
        st.back() = a;
        lim.back() = e;
        return b.slice(v, st, lim);
    }
    // bytes [a, e) of the block, reshaped to [lead..., nb, t...]
    V part(int64_t a, int64_t e, const Shape & t) const { return b.reshape(at(a, e), shape(t)); }
    // one byte of the block as [lead..., nb]
    V byte(int64_t off) const { return b.reshape(at(off, off + 1), shape({})); }
    // an f16 field as f32 [lead..., nb, 1]
    V f16(int64_t off) const {
        V x = at(off, off + 2);
        return b.reshape(b.convert(b.bitcast_convert(x, shape({}), "f16"), "f32"), shape({1}));
    }
    V done(const V & y, int64_t ne0) const {
        Shape s = lead;
        s.push_back(ne0);
        return b.reshape(y, s);
    }
};

V table(Dequant & d, const char * name, const int32_t * flat, int64_t n, const Shape & sh) {
    auto it = d.tables.find(name);
    if (it != d.tables.end()) return it->second;
    V t = d.b.dense_i32(std::vector<int32_t>(flat, flat + n), sh);
    d.tables[name] = t;
    return t;
}

// one table value per index: idx [.., 1] -> i32 [..]
V lookup(Dequant & d, const char * name, const int32_t * flat, int64_t n, const V & idx) {
    V i = d.b.convert(idx, "i32");
    V t = table(d, name, flat, n, {n});
    Shape out(i.sh.begin(), i.sh.end() - 1);
    return d.b.gather(t, i, out, {}, {0}, {0}, i.rank() - 1, {1});
}

// one table row of w values per index: idx [.., 1] -> i32 [.., w]
V rows(Dequant & d, const char * name, const int32_t * flat, int64_t n, int64_t w, const V & idx) {
    V i = d.b.convert(idx, "i32");
    V t = table(d, name, flat, n * w, {n, w});
    Shape out(i.sh.begin(), i.sh.end() - 1);
    out.push_back(w);
    return d.b.gather(t, i, out, {i.rank() - 1}, {0}, {0}, i.rank() - 1, {1, w});
}

// vals [.., 8] f32 times the sign bits of s (i32, one rank less): bit j negates value j
V signs(Dequant & d, const V & s, const V & vals) {
    static const std::vector<int32_t> bits = {1, 2, 4, 8, 16, 32, 64, 128};
    const int r = vals.rank();
    std::vector<int64_t> sd(r - 1);
    for (int i = 0; i < r - 1; i++) sd[i] = i;
    V bit = d.b.binary("and", d.b.broadcast_in_dim(d.b.convert(s, "i32"), vals.sh, sd),
                       d.b.broadcast_in_dim(d.b.dense_i32(bits, {8}), vals.sh, {r - 1}));
    V neg = d.b.compare("NE", bit, d.b.splat(0, bit.sh, "i32"));
    return d.b.mul(vals, d.b.select(neg, d.b.splat(-1.0, vals.sh, "f32"), d.b.splat(1.0, vals.sh, "f32")));
}

// ---------------------------------------------------------------------------------------------
// 32 values per block

V dq_q4_0(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qs = k.part(2, 18, {16});
    V v  = b.concat({f32(b, andv(b, qs, 15)), f32(b, shrv(b, qs, 4))}, k.rank() - 1);
    return b.mul(b.add_s(v, -8.0), b.bcast_to(k.f16(0), v.sh));
}

V dq_q5_0(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qs = k.part(6, 22, {16});
    // bit j of qh for weight j: bytes 0..1 for the low nibbles, 2..3 for the high nibbles
    static const std::vector<int32_t> m = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    V mask = b.broadcast_in_dim(b.convert(b.dense_i32(m, {16}), "ui8"), qs.sh, {qs.rank() - 1});
    auto half = [&](int64_t off, const V & nib) {
        V hit = b.compare("NE", b.binary("and", rep_last(b, k.part(off, off + 2, {2}), 8), mask),
                          b.splat(0, qs.sh, "ui8"));
        return b.add(f32(b, nib), b.select(hit, b.splat(16.0, qs.sh, "f32"), b.splat(0.0, qs.sh, "f32")));
    };
    V v = b.concat({half(2, andv(b, qs, 15)), half(4, shrv(b, qs, 4))}, k.rank() - 1);
    return b.mul(b.add_s(v, -16.0), b.bcast_to(k.f16(0), v.sh));
}

V dq_q8_0(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qs = k.at(2, 34);
    V v  = f32(b, b.bitcast_convert(qs, qs.sh, "i8"));
    return b.mul(v, b.bcast_to(k.f16(0), v.sh));
}

V dq_iq4_nl(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qs = k.part(2, 18, {16});
    V lo = f32(b, lookup(d, "kvalues_iq4nl", k_kvalues_iq4nl, 16, b.reshape(andv(b, qs, 15), k.shape({16, 1}))));
    V hi = f32(b, lookup(d, "kvalues_iq4nl", k_kvalues_iq4nl, 16, b.reshape(shrv(b, qs, 4), k.shape({16, 1}))));
    V v  = b.concat({lo, hi}, k.rank() - 1);
    return b.mul(v, b.bcast_to(k.f16(0), v.sh));
}

// ---------------------------------------------------------------------------------------------
// K-quants: 256 values per block

// Q4_K and Q5_K: the 8 sub-block scales and mins packed in 12 bytes -> ui8 [.., nb, 8] each
void k4_scales(Dequant & d, const Blk & k, V & sc, V & mn) {
    hlo::Builder & b = d.b;
    V S = k.part(4, 16, {12});
    std::vector<V> s8, m8;
    for (int j = 0; j < 8; j++) {
        if (j < 4) {
            s8.push_back(andv(b, last(b, S, j), 63));
            m8.push_back(andv(b, last(b, S, j + 4), 63));
        } else {
            s8.push_back(orv(b, andv(b, last(b, S, j + 4), 15), shlv(b, shrv(b, last(b, S, j - 4), 6), 4)));
            m8.push_back(orv(b, shrv(b, last(b, S, j + 4), 4), shlv(b, shrv(b, last(b, S, j), 6), 4)));
        }
    }
    sc = b.concat(s8, k.rank() - 1);
    mn = b.concat(m8, k.rank() - 1);
}

// the 12 packed scale bytes of Q3_K -> ui8 [.., nb, 16]
V k3_scales(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V S = k.part(96, 108, {12});
    auto sl = [&](int i) { return last(b, S, i); };
    std::vector<V> out;
    for (int p = 0; p < 4; p++) {
        out.push_back(orv(b, andv(b, sl(p), 15), shlv(b, andv(b, sl(p + 8), 3), 4)));
    }
    for (int p = 0; p < 4; p++) {
        out.push_back(orv(b, andv(b, sl(p + 4), 15), shlv(b, andv(b, shrv(b, sl(p + 8), 2), 3), 4)));
    }
    for (int p = 0; p < 4; p++) {
        out.push_back(orv(b, shrv(b, sl(p), 4), shlv(b, andv(b, shrv(b, sl(p + 8), 4), 3), 4)));
    }
    for (int p = 0; p < 4; p++) {
        out.push_back(orv(b, shrv(b, sl(p + 4), 4), shlv(b, andv(b, shrv(b, sl(p + 8), 6), 3), 4)));
    }
    return b.concat(out, k.rank() - 1);
}

V dq_q2_K(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V scales = k.part(0, 16, {2, 4, 2});   // [.., nb, half, j, b]
    V qs     = k.part(16, 80, {2, 2, 16}); // [.., nb, half, b, l]
    std::vector<V> js;
    for (int j = 0; j < 4; j++) js.push_back(f32(b, andv(b, shrv(b, qs, 2 * j), 3)));
    V v  = stack(b, js, k.nd() + 2);       // [.., nb, half, j, b, l]
    V dl = b.mul(f32(b, andv(b, scales, 15)), b.bcast_to(k.f16(80), scales.sh));
    V ml = b.mul(f32(b, shrv(b, scales, 4)), b.bcast_to(k.f16(82), scales.sh));
    V y  = b.sub(b.mul(b.bcast_to(dl, v.sh), v), b.bcast_to(ml, v.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_q3_K(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qsj = b.reshape(k.part(32, 96, {2, 2, 16}), k.shape({2, 1, 2, 16}));  // [.., nb, half, 1, b, l]
    V hmj = b.reshape(k.part(0, 32, {2, 16}), k.shape({1, 1, 2, 16}));     // [.., nb, 1, 1, b, l]
    std::vector<V> parts;
    for (int j = 0; j < 4; j++) {
        // the high bit of every 4-value group: bit j for the first half, bit j+4 for the second
        V mask = b.broadcast_in_dim(b.convert(b.dense_i32({1 << j, 1 << (4 + j)}, {2}), "ui8"), qsj.sh, {k.nd() + 1});
        V hit  = b.compare("NE", b.binary("and", b.bcast_to(hmj, qsj.sh), mask), b.splat(0, qsj.sh, "ui8"));
        V q2   = f32(b, andv(b, shrv(b, qsj, 2 * j), 3));
        parts.push_back(b.sub(q2, b.select(hit, b.splat(0.0, qsj.sh, "f32"), b.splat(4.0, qsj.sh, "f32"))));
    }
    V v  = b.concat(parts, k.nd() + 2);  // [.., nb, half, j, b, l]
    V sc = k3_scales(d, k);
    V dl = b.mul(b.add_s(f32(b, sc), -32.0), b.bcast_to(k.f16(108), sc.sh));
    V y  = b.mul(v, b.bcast_to(b.reshape(dl, k.shape({2, 4, 2})), v.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_q4_K(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V S, M;
    k4_scales(d, k, S, M);
    V qs = k.part(16, 144, {4, 32});
    // weight 64g + 32b + l: the low nibbles of group g are b = 0, the high nibbles b = 1
    V v = b.reshape(stack(b, {f32(b, andv(b, qs, 15)), f32(b, shrv(b, qs, 4))}, k.nd() + 2), k.shape({256}));
    V dl = b.mul(f32(b, S), b.bcast_to(k.f16(0), S.sh));
    V ml = b.mul(f32(b, M), b.bcast_to(k.f16(2), M.sh));
    V v8 = b.reshape(v, k.shape({8, 32}));
    V y  = b.sub(b.mul(b.bcast_to(b.reshape(dl, k.shape({8, 1})), v8.sh), v8),
                 b.bcast_to(b.reshape(ml, k.shape({8, 1})), v8.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_q5_K(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V S, M;
    k4_scales(d, k, S, M);
    V ql = k.part(48, 176, {4, 32});
    V qh = k.part(16, 48, {32});  // indexed by l, shared by the four groups
    std::vector<int64_t> qd(qh.rank());
    for (size_t i = 0; i < qd.size(); i++) qd[i] = (int64_t) i;
    qd.back() = ql.rank() - 1;
    V qhb = b.broadcast_in_dim(qh, ql.sh, qd);
    // the 5th bit of every nibble: bit 2g for the low nibbles, bit 2g+1 for the high nibbles
    auto fifth = [&](const std::vector<int32_t> & bits, const V & nib) {
        V m   = b.broadcast_in_dim(b.convert(b.dense_i32(bits, {4}), "ui8"), ql.sh, {k.nd() + 1});
        V hit = b.compare("NE", b.binary("and", qhb, m), b.splat(0, ql.sh, "ui8"));
        return b.add(f32(b, nib), b.select(hit, b.splat(16.0, ql.sh, "f32"), b.splat(0.0, ql.sh, "f32")));
    };
    V lo = fifth({1, 4, 16, 64}, andv(b, ql, 15));
    V hi = fifth({2, 8, 32, 128}, shrv(b, ql, 4));
    V v  = b.reshape(stack(b, {lo, hi}, k.nd() + 2), k.shape({256}));
    V dl = b.mul(f32(b, S), b.bcast_to(k.f16(0), S.sh));
    V ml = b.mul(f32(b, M), b.bcast_to(k.f16(2), M.sh));
    V v8 = b.reshape(v, k.shape({8, 32}));
    V y  = b.sub(b.mul(b.bcast_to(b.reshape(dl, k.shape({8, 1})), v8.sh), v8),
                 b.bcast_to(b.reshape(ml, k.shape({8, 1})), v8.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_q6_K(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V ql = k.part(0, 128, {2, 2, 32});  // [.., nb, half, a/b, l]
    V qh = k.part(128, 192, {2, 32});   // [.., nb, half, l]
    V sc = f32(b, b.bitcast_convert(k.part(192, 208, {2, 8}), k.shape({2, 8}), "i8"));
    auto side = [&](int64_t i) {
        Shape st(ql.sh.size(), 0), lim = ql.sh;
        st[k.nd() + 2] = i;
        lim[k.nd() + 2] = i + 1;
        return b.reshape(b.slice(ql, st, lim), k.shape({2, 32}));  // [.., nb, half, l]
    };
    V a = side(0), c = side(1);
    auto q = [&](const V & src, const V & nib, int shift) {
        V hi = shlv(b, andv(b, shrv(b, qh, shift), 3), 4);
        return b.add_s(f32(b, orv(b, nib, hi)), -32.0);
    };
    // weight 32t + l of a half; the scale index is t*2 + l/16
    V v  = stack(b, {q(a, andv(b, a, 15), 0), q(c, andv(b, c, 15), 2), q(a, shrv(b, a, 4), 4), q(c, shrv(b, c, 4), 6)},
                k.nd() + 2);  // [.., nb, half, t, l]
    V s  = rep_last(b, b.reshape(sc, k.shape({2, 4, 2})), 16);
    V y  = b.mul(b.mul(v, s), b.bcast_to(k.f16(208), v.sh));
    return b.reshape(y, k.shape({256}));
}

// ---------------------------------------------------------------------------------------------
// IQ quants: 256 values per block

V dq_iq4_xs(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V sl  = k.part(4, 8, {4});
    V slo = k.byte(2), shi = k.byte(3);  // the 16-bit scales_h, low byte first
    // ls for the 8 groups: the nibbles of scales_l interleaved with two bits of scales_h
    V nib = b.reshape(stack(b, {andv(b, sl, 15), shrv(b, sl, 4)}, k.nd() + 2), k.shape({8}));
    std::vector<V> two;
    for (int i = 0; i < 4; i++) two.push_back(andv(b, shrv(b, slo, 2 * i), 3));
    for (int i = 0; i < 4; i++) two.push_back(andv(b, shrv(b, shi, 2 * i), 3));
    V ls = orv(b, nib, shlv(b, stack(b, two, k.nd() + 1), 4));
    V dl = b.mul(b.add_s(f32(b, ls), -32.0), b.bcast_to(k.f16(0), ls.sh));
    V qs = k.part(8, 136, {8, 16});
    V lo = f32(b, lookup(d, "kvalues_iq4nl", k_kvalues_iq4nl, 16, b.reshape(andv(b, qs, 15), k.shape({8, 16, 1}))));
    V hi = f32(b, lookup(d, "kvalues_iq4nl", k_kvalues_iq4nl, 16, b.reshape(shrv(b, qs, 4), k.shape({8, 16, 1}))));
    V v  = b.concat({lo, hi}, k.nd() + 2);
    return b.reshape(b.mul(v, b.bcast_to(b.reshape(dl, k.shape({8, 1})), v.sh)), k.shape({256}));
}

V dq_iq2_xxs(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V w  = k.part(2, 66, {8, 8});  // [.., nb, group, byte]: 4 grid indices, then the scale/sign word
    V a1 = word32(b, last(b, w, 4), last(b, w, 5), last(b, w, 6), last(b, w, 7));
    V db = b.mul_s(b.mul(b.add_s(f32(b, shrv(b, a1, 28)), 0.5), b.bcast_to(k.f16(0), a1.sh)), 0.25);
    V gi = b.reshape(b.concat({last(b, w, 0), last(b, w, 1), last(b, w, 2), last(b, w, 3)}, k.nd() + 2), k.shape({8, 4, 1}));
    V g  = f32(b, rows(d, "iq2xxs_grid", k_iq2xxs_grid, 256, 8, gi));  // [.., nb, group, l, j]
    std::vector<V> sv;
    for (int l = 0; l < 4; l++) {
        sv.push_back(b.reshape(andv(b, shrv(b, a1, 7 * l), 127), k.shape({8, 1, 1})));
    }
    V s = lookup(d, "ksigns_iq2xs", k_ksigns_iq2xs, 128, b.concat(sv, k.nd() + 2));  // [.., nb, group, l]
    V y = b.mul(signs(d, s, g), b.bcast_to(b.reshape(db, k.shape({8, 1, 1})), g.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_iq2_xs(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V w16 = k.part(2, 66, {8, 4, 2});  // [.., nb, group, l, byte]
    V wlo = last(b, w16, 0), whi = last(b, w16, 1);
    V w   = b.add(b.convert(wlo, "i32"), b.mul(b.convert(whi, "i32"), b.splat(256, whi.sh, "i32")));
    V g   = f32(b, rows(d, "iq2xs_grid", k_iq2xs_grid, 512, 8, b.reshape(andv(b, w, 511), k.shape({8, 4, 1}))));
    V s   = lookup(d, "ksigns_iq2xs", k_ksigns_iq2xs, 128, b.reshape(shrv(b, w, 9), k.shape({8, 4, 1})));
    V sc  = k.part(66, 74, {8});
    V db0 = b.mul_s(b.mul(b.add_s(f32(b, andv(b, sc, 15)), 0.5), b.bcast_to(k.f16(0), sc.sh)), 0.25);
    V db1 = b.mul_s(b.mul(b.add_s(f32(b, shrv(b, sc, 4)), 0.5), b.bcast_to(k.f16(0), sc.sh)), 0.25);
    V dl  = b.reshape(stack(b, {db0, db0, db1, db1}, k.nd() + 2), k.shape({8, 4, 1}));
    V y   = b.mul(signs(d, s, g), b.bcast_to(dl, g.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_iq2_s(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qs = k.part(2, 34, {8, 4});   // grid indices, one byte per l
    V qh = k.part(66, 74, {8});     // two high index bits per l
    V sg = k.part(34, 66, {8, 4});  // sign bytes
    V sc = k.part(74, 82, {8});
    std::vector<V> gi;
    V qh32 = b.convert(b.reshape(qh, k.shape({8, 1})), "i32");  // the << 8 below overflows ui8
    for (int l = 0; l < 4; l++) {
        V hi = shlv(b, andv(b, shrv(b, qh32, 2 * l), 3), 8);
        gi.push_back(b.reshape(b.add(b.convert(last(b, qs, l), "i32"), hi), k.shape({8, 1, 1})));
    }
    V g   = f32(b, rows(d, "iq2s_grid", k_iq2s_grid, 1024, 8, b.concat(gi, k.nd() + 2)));
    V db0 = b.mul_s(b.mul(b.add_s(f32(b, andv(b, sc, 15)), 0.5), b.bcast_to(k.f16(0), sc.sh)), 0.25);
    V db1 = b.mul_s(b.mul(b.add_s(f32(b, shrv(b, sc, 4)), 0.5), b.bcast_to(k.f16(0), sc.sh)), 0.25);
    V dl  = b.reshape(stack(b, {db0, db0, db1, db1}, k.nd() + 2), k.shape({8, 4, 1}));
    V y   = b.mul(signs(d, sg, g), b.bcast_to(dl, g.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_iq3_xxs(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V q2 = k.part(2, 66, {8, 4, 2});  // two grid indices per l, 8 bytes per group
    V ss = k.part(66, 98, {8, 4});    // one 32-bit scale-and-sign word per group
    V a  = word32(b, last(b, ss, 0), last(b, ss, 1), last(b, ss, 2), last(b, ss, 3));
    V db = b.mul_s(b.mul(b.add_s(f32(b, shrv(b, a, 28)), 0.5), b.bcast_to(k.f16(0), a.sh)), 0.5);
    V g1 = f32(b, rows(d, "iq3xxs_grid", k_iq3xxs_grid, 256, 4, b.reshape(last(b, q2, 0), k.shape({8, 4, 1}))));
    V g2 = f32(b, rows(d, "iq3xxs_grid", k_iq3xxs_grid, 256, 4, b.reshape(last(b, q2, 1), k.shape({8, 4, 1}))));
    V g  = b.concat({g1, g2}, k.nd() + 3);  // [.., nb, group, l, 8]
    std::vector<V> sv;
    for (int l = 0; l < 4; l++) sv.push_back(b.reshape(andv(b, shrv(b, a, 7 * l), 127), k.shape({8, 1, 1})));
    V s = lookup(d, "ksigns_iq2xs", k_ksigns_iq2xs, 128, b.concat(sv, k.nd() + 2));
    V y = b.mul(signs(d, s, g), b.bcast_to(b.reshape(db, k.shape({8, 1, 1})), g.sh));
    return b.reshape(y, k.shape({256}));
}

V dq_iq3_s(Dequant & d, const Blk & k) {
    hlo::Builder & b = d.b;
    V qs = k.part(2, 66, {8, 4, 2});   // [.., nb, half, l, grid1/grid2]
    V qh = k.part(66, 74, {8});        // one high index bit per grid, at bit 2l and 2l+1
    V sg = k.part(74, 106, {8, 4});    // [.., nb, half, l]
    V sc = k.part(106, 110, {4});      // one nibble per half
    V nib = b.reshape(stack(b, {andv(b, sc, 15), shrv(b, sc, 4)}, k.nd() + 2), k.shape({8}));
    V db  = b.mul(b.add_s(b.mul_s(f32(b, nib), 2.0), 1.0), b.bcast_to(k.f16(0), nib.sh));
    V qhr = b.reshape(qh, k.shape({8, 1}));
    auto grid = [&](int64_t i) {
        // grid i of l uses bit 2l+i of qh
        std::vector<int32_t> m;
        for (int l = 0; l < 4; l++) m.push_back(1 << (2 * l + i));
        std::vector<int64_t> qd(qhr.sh.size());
        for (size_t j = 0; j < qd.size(); j++) qd[j] = (int64_t) j;
        qd.back() = (int64_t) qhr.sh.size();  // the trailing 1 stays on the trailing axis, l is replicated
        V qhb = b.broadcast_in_dim(qhr, k.shape({8, 4, 1}), qd);
        V hit = b.compare("NE", b.binary("and", qhb, b.broadcast_in_dim(b.convert(b.dense_i32(m, {4}), "ui8"), qhb.sh, {k.nd() + 2})),
                          b.splat(0, qhb.sh, "ui8"));
        V hi  = b.select(hit, b.splat(256, qhb.sh, "i32"), b.splat(0, qhb.sh, "i32"));
        V idx = b.add(b.convert(b.reshape(last(b, qs, i), k.shape({8, 4, 1})), "i32"), hi);
        return f32(b, rows(d, "iq3s_grid", k_iq3s_grid, 512, 4, idx));
    };
    V g = b.concat({grid(0), grid(1)}, k.nd() + 3);  // [.., nb, half, l, 8]
    V y = b.mul(signs(d, sg, g), b.bcast_to(b.reshape(db, k.shape({8, 1, 1})), g.sh));
    return b.reshape(y, k.shape({256}));
}

} // namespace

V Dequant::blocks(const V & q, ggml_type type, int64_t ne0) {
    const int64_t bs = (int64_t) ggml_type_size(type);
    const int64_t bk = ggml_blck_size(type);
    Blk k(b, q, bs);
    if (k.nb * bk != ne0) throw std::runtime_error("dequant: row length does not match the block count");

    V y;
    switch (type) {
        case GGML_TYPE_Q4_0:    y = dq_q4_0(*this, k);    break;
        case GGML_TYPE_Q5_0:    y = dq_q5_0(*this, k);    break;
        case GGML_TYPE_Q8_0:    y = dq_q8_0(*this, k);    break;
        case GGML_TYPE_Q2_K:    y = dq_q2_K(*this, k);    break;
        case GGML_TYPE_Q3_K:    y = dq_q3_K(*this, k);    break;
        case GGML_TYPE_Q4_K:    y = dq_q4_K(*this, k);    break;
        case GGML_TYPE_Q5_K:    y = dq_q5_K(*this, k);    break;
        case GGML_TYPE_Q6_K:    y = dq_q6_K(*this, k);    break;
        case GGML_TYPE_IQ4_NL:  y = dq_iq4_nl(*this, k);  break;
        case GGML_TYPE_IQ4_XS:  y = dq_iq4_xs(*this, k);  break;
        case GGML_TYPE_IQ2_XXS: y = dq_iq2_xxs(*this, k); break;
        case GGML_TYPE_IQ2_XS:  y = dq_iq2_xs(*this, k);  break;
        case GGML_TYPE_IQ2_S:   y = dq_iq2_s(*this, k);   break;
        case GGML_TYPE_IQ3_XXS: y = dq_iq3_xxs(*this, k); break;
        case GGML_TYPE_IQ3_S:   y = dq_iq3_s(*this, k);   break;
        default:
            throw std::runtime_error(std::string("dequant: unsupported type ") + ggml_type_name(type));
    }
    return k.done(y, ne0);
}

} // namespace tpu
