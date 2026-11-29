// Higher-level building blocks: Linear, LayerNorm, multi-head attention,
// a pre-norm transformer block, and an AdamW optimizer wrapper.
//
// Layer::create() ends the current command batch (to initialize parameters from
// the host), so call it while constructing a model, not in the middle of a step.
#pragma once

#include <cmath>
#include <random>
#include <utility>
#include <vector>

#include "vktrain/vktrain.h"

namespace vt {

inline void host_fill(const NodePtr& p, float v) {
    if (p->value.dtype == DType::F16) {
        const uint16_t h = f32_to_f16(v);
        for (i64 i = 0; i < p->value.numel(); ++i) p->value.f16()[i] = h;
    } else {
        for (i64 i = 0; i < p->value.numel(); ++i) p->value.f32()[i] = v;
    }
}

inline void host_normal(const NodePtr& p, float std, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, std);
    for (i64 i = 0; i < p->value.numel(); ++i) {
        const float v = nd(rng);
        if (p->value.dtype == DType::F16) {
            p->value.f16()[i] = f32_to_f16(v);
        } else {
            p->value.f32()[i] = v;
        }
    }
}

struct Linear {
    NodePtr w, b;
    int in = 0, out = 0;
    DType dtype = DType::F32;
    bool has_bias = true;

    static Linear create(Context& c, int in, int out, DType dt = DType::F32, uint32_t seed = 1,
                         bool bias = true) {
        Linear l;
        l.in = in;
        l.out = out;
        l.dtype = dt;
        l.has_bias = bias;
        l.w = make_param(c, {in, out}, dt, "linear_w");
        if (bias) l.b = make_param(c, {out}, dt, "linear_b");
        c.end();
        std::mt19937 rng(seed);
        host_normal(l.w, std::sqrt(2.0f / static_cast<float>(in)), rng);
        if (bias) host_fill(l.b, 0.f);
        return l;
    }

    NodePtr forward(Context& c, NodePtr x) const {
        const Shape& s = x->value.shape;
        VT_CHECK(s.rank() >= 2 && s[s.rank() - 1] == in, "Linear: last dim mismatch");
        const i64 rows = s.numel() / in;
        NodePtr flat = (s.rank() == 2) ? x : reshape(c, x, {rows, in});
        NodePtr y = has_bias ? linear(c, flat, w, b) : mm(c, flat, w);
        if (s.rank() == 2) return y;
        std::vector<i64> dims(s.d.begin(), s.d.end());
        dims.back() = out;
        return reshape(c, y, Shape(dims));
    }

    std::vector<NodePtr> params() const {
        if (has_bias) return {w, b};
        return {w};
    }
};

struct LayerNorm {
    NodePtr gamma, beta;
    int n = 0;
    float eps = 1e-5f;
    DType dtype = DType::F32;

    static LayerNorm create(Context& c, int n, DType dt = DType::F32) {
        LayerNorm l;
        l.n = n;
        l.dtype = dt;
        l.gamma = make_param(c, {n}, dt, "ln_gamma");
        l.beta = make_param(c, {n}, dt, "ln_beta");
        c.end();
        host_fill(l.gamma, 1.f);
        host_fill(l.beta, 0.f);
        return l;
    }

    NodePtr forward(Context& c, NodePtr x) const { return layernorm(c, x, gamma, beta, eps); }
    std::vector<NodePtr> params() const { return {gamma, beta}; }
};

struct MultiHeadAttention {
    Linear wq, wk, wv, wo;
    int d_model = 0, heads = 1, head_dim = 0;
    bool causal = false;
    DType dtype = DType::F32;

    static MultiHeadAttention create(Context& c, int d_model, int heads, DType dt = DType::F32,
                                     uint32_t seed = 1, bool causal = false) {
        VT_CHECK(d_model % heads == 0, "MultiHeadAttention: heads must divide d_model");
        MultiHeadAttention m;
        m.d_model = d_model;
        m.heads = heads;
        m.head_dim = d_model / heads;
        m.causal = causal;
        m.dtype = dt;
        m.wq = Linear::create(c, d_model, d_model, dt, seed + 1);
        m.wk = Linear::create(c, d_model, d_model, dt, seed + 2);
        m.wv = Linear::create(c, d_model, d_model, dt, seed + 3);
        m.wo = Linear::create(c, d_model, d_model, dt, seed + 4);
        return m;
    }

    NodePtr forward(Context& c, NodePtr x) const {
        const Shape& s = x->value.shape;
        VT_CHECK(s.rank() == 3 && s[2] == d_model, "MultiHeadAttention: expected [B,T,D]");
        const i64 B = s[0], T = s[1], Dh = head_dim;

        auto q = wq.forward(c, x);  // [B,T,D]
        auto k = wk.forward(c, x);
        auto v = wv.forward(c, x);

        auto q4 = transpose_bthd(c, reshape(c, q, {B, T, heads, Dh}), true, {B, heads, T, Dh});
        auto k4 = transpose_bthd(c, reshape(c, k, {B, T, heads, Dh}), true, {B, heads, T, Dh});
        auto v4 = transpose_bthd(c, reshape(c, v, {B, T, heads, Dh}), true, {B, heads, T, Dh});

        auto o = attention(c, q4, k4, v4, 0.f, causal);  // [B,H,T,Dh]
        auto o3 = transpose_bthd(c, o, false, {B, T, heads, Dh});
        auto o2 = reshape(c, o3, {B * T, d_model});
        auto y2 = wo.forward(c, o2);
        return reshape(c, y2, {B, T, d_model});
    }

    std::vector<NodePtr> params() const {
        std::vector<NodePtr> p = wq.params();
        for (const auto& q : wk.params()) p.push_back(q);
        for (const auto& q : wv.params()) p.push_back(q);
        for (const auto& q : wo.params()) p.push_back(q);
        return p;
    }
};

struct TransformerBlock {
    LayerNorm ln1, ln2;
    MultiHeadAttention attn;
    Linear f1, f2;
    int d_model = 0, d_ff = 0, heads = 1;

    static TransformerBlock create(Context& c, int d_model, int heads, int d_ff,
                                   DType dt = DType::F32, uint32_t seed = 1,
                                   bool causal = false) {
        TransformerBlock b;
        b.d_model = d_model;
        b.d_ff = d_ff;
        b.heads = heads;
        b.ln1 = LayerNorm::create(c, d_model, dt);
        b.ln2 = LayerNorm::create(c, d_model, dt);
        b.attn = MultiHeadAttention::create(c, d_model, heads, dt, seed + 10, causal);
        b.f1 = Linear::create(c, d_model, d_ff, dt, seed + 30);
        b.f2 = Linear::create(c, d_ff, d_model, dt, seed + 40);
        return b;
    }

    NodePtr forward(Context& c, NodePtr x) const {
        auto a = attn.forward(c, ln1.forward(c, x));
        auto h = add(c, x, a);
        auto m = f2.forward(c, gelu(c, f1.forward(c, ln2.forward(c, h))));
        return add(c, h, m);
    }

    std::vector<NodePtr> params() const {
        std::vector<NodePtr> p = ln1.params();
        for (const auto& q : ln2.params()) p.push_back(q);
        for (const auto& q : attn.params()) p.push_back(q);
        for (const auto& q : f1.params()) p.push_back(q);
        for (const auto& q : f2.params()) p.push_back(q);
        return p;
    }
};

// Inference-only KV cache for one attention head group/layer.
struct KVCache {
    Tensor k, v, scores;
    int B = 0, H = 0, cap = 0, D = 0, len = 0;
    DType dtype = DType::F32;
    float scale = 0.f;

    static KVCache create(Context& c, int B, int H, int cap, int D, DType dt = DType::F32) {
        KVCache s;
        s.B = B;
        s.H = H;
        s.cap = cap;
        s.D = D;
        s.dtype = dt;
        s.k = c.alloc({B, H, cap, D}, dt);
        s.v = c.alloc({B, H, cap, D}, dt);
        s.scores = c.alloc({B, H, cap}, DType::F32);
        s.scale = 1.0f / std::sqrt(static_cast<float>(D));
        return s;
    }

    void reset() { len = 0; }

    // Append kNew/vNew [B,H,S,D] and advance len; returns S.
    int append(Context& c, const Tensor& kNew, const Tensor& vNew) {
        const i64 per = static_cast<i64>(B) * H * D;
        const int S = static_cast<int>(kNew.numel() / per);
        VT_CHECK(len + S <= cap, "KVCache: capacity exceeded");
        c.kv_write(kNew, vNew, k, v, len);
        len += S;
        return S;
    }

    // q [B,H,1,D]; out [B,H,1,D]; lse [B,H,1] fp32.
    void decode(Context& c, const Tensor& q, Tensor& out, Tensor& lse) {
        c.attention_decode(q, k, v, scores, out, lse, len, scale);
    }
};

// AdamW with fp32 moments; params/grads may be fp16 or fp32.
class AdamW {
public:
    AdamCfg cfg;
    std::vector<Tensor> m, v;
    int t = 0;

    void init(Context& c, const std::vector<NodePtr>& params) {
        m.clear();
        v.clear();
        for (const auto& p : params) {
            m.push_back(c.zeros(p->value.shape, DType::F32));
            v.push_back(c.zeros(p->value.shape, DType::F32));
        }
        t = 0;
    }

    void update(Context& c, const std::vector<NodePtr>& params) {
        VT_CHECK(m.size() == params.size() && v.size() == params.size(),
                 "AdamW: parameter set changed");
        ++t;
        for (size_t i = 0; i < params.size(); ++i) {
            if (!params[i]->grad.s) continue;
            c.adamw(params[i]->value, params[i]->grad, m[i], v[i], cfg, t);
        }
    }
};

}  // namespace vt
