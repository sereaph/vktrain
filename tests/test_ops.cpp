// Numerical and cross-backend checks for the ops behind the autograd graph.
#include <vktrain/layers.h>
#include <vktrain/vktrain.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <functional>
#include <string>
#include <vector>

using namespace vt;

namespace {

int g_failures = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++g_failures;
    }
}

bool close(float a, float b, float tol) {
    return std::fabs(a - b) <= tol * (1.0f + std::fabs(a) + std::fabs(b));
}

struct GraphData {
    std::vector<float> x;
    std::vector<int32_t> y;
    std::vector<float> w1, b1, w2, b2;
    int n = 3;
};

GraphData make_data() {
    GraphData d;
    d.n = 3;
    d.x = {0.5f, -1.0f, 0.25f, 1.5f, 0.1f, -0.7f, -0.4f, 0.9f, 0.6f, -0.2f, 0.3f, 1.1f};
    d.y = {0, 2, 1};
    for (int i = 0; i < 4 * 6; ++i) d.w1.push_back(0.05f * static_cast<float>(i + 1) - 0.3f);
    d.b1.assign(6, 0.f);
    for (int i = 0; i < 6 * 3; ++i) d.w2.push_back(0.07f * static_cast<float>(i + 1) - 0.4f);
    d.b2.assign(3, 0.f);
    return d;
}

struct LossAndGrads {
    float loss = 0.f;
    std::vector<float> gw1, gb1, gw2, gb2;
};

LossAndGrads run_graph(Context& ctx, const GraphData& d, bool wantGrads) {
    auto W1 = make_param(ctx, {4, 6});
    auto b1 = make_param(ctx, {6});
    auto W2 = make_param(ctx, {6, 3});
    auto b2 = make_param(ctx, {3});
    ctx.end();
    std::memcpy(W1->value.f32(), d.w1.data(), d.w1.size() * 4);
    std::memcpy(b1->value.f32(), d.b1.data(), d.b1.size() * 4);
    std::memcpy(W2->value.f32(), d.w2.data(), d.w2.size() * 4);
    std::memcpy(b2->value.f32(), d.b2.data(), d.b2.size() * 4);

    Tensor x = ctx.alloc({d.n, 4});
    Tensor tgt = ctx.alloc({d.n}, DType::I32);
    std::memcpy(x.f32(), d.x.data(), d.x.size() * 4);
    std::memcpy(tgt.i32(), d.y.data(), d.y.size() * 4);

    auto xin = make_input(ctx, x);
    auto h = relu(ctx, linear(ctx, xin, W1, b1));
    auto logits = linear(ctx, h, W2, b2);
    auto loss = cross_entropy(ctx, logits, tgt);
    if (wantGrads) backward(loss);
    ctx.end();

    LossAndGrads r;
    r.loss = loss->value.f32()[0];
    if (wantGrads) {
        const auto copy = [](const NodePtr& p, std::vector<float>& out) {
            out.resize(static_cast<size_t>(p->value.numel()));
            std::memcpy(out.data(), p->grad.f32(), out.size() * 4);
        };
        copy(W1, r.gw1);
        copy(b1, r.gb1);
        copy(W2, r.gw2);
        copy(b2, r.gb2);
    }
    return r;
}

// Finite differences over every parameter of the same graph.
void gradcheck_cpu() {
    std::printf("[1] CPU finite-difference gradient check\n");
    auto ctx = Context::createCPU();
    const GraphData d = make_data();
    LossAndGrads base = run_graph(*ctx, d, true);
    const float eps = 1e-3f;

    auto check_one = [&](const char* name, const std::vector<float>& grad,
                         const std::function<std::vector<float>&(GraphData&)>& select) {
        float worst = 0.f;
        for (size_t i = 0; i < grad.size(); ++i) {
            GraphData plus = d;
            std::vector<float>& pv = select(plus);
            pv[i] += eps;
            const float lp = run_graph(*ctx, plus, false).loss;
            pv[i] -= 2.0f * eps;
            const float lm = run_graph(*ctx, plus, false).loss;
            const float num = (lp - lm) / (2.0f * eps);
            const float ana = grad[i];
            const float err = std::fabs(num - ana) / (1e-3f + std::fabs(num) + std::fabs(ana));
            worst = std::max(worst, err);
            if (err > 2e-2f) {
                std::printf("  [FAIL] %s[%zu] numeric %.6f analytic %.6f\n", name, i, num, ana);
                ++g_failures;
            }
        }
        std::printf("  %-3s worst rel err %.2e\n", name, worst);
    };

    check_one("W1", base.gw1, [](GraphData& g) -> std::vector<float>& { return g.w1; });
    check_one("b1", base.gb1, [](GraphData& g) -> std::vector<float>& { return g.b1; });
    check_one("W2", base.gw2, [](GraphData& g) -> std::vector<float>& { return g.w2; });
    check_one("b2", base.gb2, [](GraphData& g) -> std::vector<float>& { return g.b2; });
}

// The Vulkan backend must agree with the CPU reference forward and backward.
void cross_backend() {
    std::printf("[2] Vulkan vs CPU forward/backward\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    std::printf("  device: %s\n", vk->info().c_str());
    auto cpu = Context::createCPU();
    const GraphData d = make_data();

    const LossAndGrads a = run_graph(*cpu, d, true);
    const LossAndGrads b = run_graph(*vk, d, true);

    check(close(a.loss, b.loss, 1e-4f), "loss mismatch");
    auto cmpg = [](const char* name, const std::vector<float>& x, const std::vector<float>& y) {
        float worst = 0.f;
        for (size_t i = 0; i < x.size(); ++i) {
            worst = std::max(worst, std::fabs(x[i] - y[i]) / (1e-3f + std::fabs(x[i])));
            if (!close(x[i], y[i], 2e-3f)) {
                std::printf("  [FAIL] %s[%zu] cpu %.6f vk %.6f\n", name, i, x[i], y[i]);
                ++g_failures;
            }
        }
        std::printf("  %-3s worst abs rel diff %.2e\n", name, worst);
    };
    std::printf("  loss cpu %.6f vk %.6f\n", a.loss, b.loss);
    cmpg("W1", a.gw1, b.gw1);
    cmpg("b1", a.gb1, b.gb1);
    cmpg("W2", a.gw2, b.gw2);
    cmpg("b2", a.gb2, b.gb2);

    // GELU path, forward only.
    Tensor gx = vk->alloc({257});
    for (int i = 0; i < 257; ++i) gx.f32()[i] = -3.0f + 6.0f * static_cast<float>(i) / 256.0f;
    Tensor gy = vk->alloc({257});
    vk->gelu_fwd(gx, gy);
    vk->end();
    float worst = 0.f;
    for (int i = 0; i < 257; ++i) {
        const float v = gx.f32()[i];
        const float k = 0.7978845608f;
        const float expect = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
        worst = std::max(worst, std::fabs(expect - gy.f32()[i]));
    }
    check(worst < 1e-4f, "gelu mismatch");
    std::printf("  gelu worst abs diff %.2e\n", worst);
}

// On UMA the CPU pointer is the GPU buffer: write, dispatch, read back.
void zero_copy_roundtrip() {
    std::printf("[3] shared-memory round trip\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    Tensor a = vk->alloc({1024});
    Tensor b = vk->alloc({1024});
    for (int i = 0; i < 1024; ++i) a.f32()[i] = -1.0f + 2.0f * static_cast<float>(i) / 1023.0f;
    vk->relu_fwd(a, b);
    vk->end();
    int bad = 0;
    for (int i = 0; i < 1024; ++i) {
        const float expect = std::max(0.f, a.f32()[i]);
        if (std::fabs(expect - b.f32()[i]) > 1e-6f) ++bad;
    }
    check(bad == 0, "relu round trip");
    std::printf("  host ptr %p, device-backed, mismatches %d\n", static_cast<void*>(a.f32()), bad);
}

// Non-multiple-of-tile matmul, vocab larger than one workgroup, wide bias.
struct EdgeOut {
    std::vector<float> c, loss, dlogits, db;
};

EdgeOut run_edge(Context& ctx) {
    EdgeOut o;
    uint32_t st = 12345u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };

    Tensor a = ctx.alloc({37, 53});
    Tensor b = ctx.alloc({53, 29});
    Tensor c = ctx.alloc({37, 29});
    for (i64 i = 0; i < a.numel(); ++i) a.f32()[i] = rnd();
    for (i64 i = 0; i < b.numel(); ++i) b.f32()[i] = rnd();
    ctx.matmul(a, b, c, false, false, false);
    ctx.end();
    o.c.assign(c.f32(), c.f32() + c.numel());

    const int B = 5, V = 1000;
    Tensor logits = ctx.alloc({B, V});
    Tensor tgt = ctx.alloc({B}, DType::I32);
    for (i64 i = 0; i < logits.numel(); ++i) logits.f32()[i] = rnd();
    for (int i = 0; i < B; ++i) tgt.i32()[i] = (i * 137) % V;
    Tensor rowloss = ctx.alloc({B});
    Tensor loss = ctx.alloc({1});
    Tensor dl = ctx.alloc({B, V});
    ctx.fill(loss, 0.f);
    ctx.softmax_ce(logits, tgt, rowloss, loss, dl, B, 1.0f / B);
    ctx.end();
    o.loss.assign(loss.f32(), loss.f32() + 1);
    o.dlogits.assign(dl.f32(), dl.f32() + dl.numel());

    const int rows = 7, N = 512;
    Tensor dy = ctx.alloc({rows, N});
    Tensor db = ctx.alloc({N});
    for (i64 i = 0; i < dy.numel(); ++i) dy.f32()[i] = rnd();
    ctx.fill(db, 0.f);
    ctx.bias_grad(dy, db);
    ctx.end();
    o.db.assign(db.f32(), db.f32() + N);
    return o;
}

void edge_shapes() {
    std::printf("[4] odd shapes and wide reductions\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    const EdgeOut x = run_edge(*cpu);
    const EdgeOut y = run_edge(*vk);

    auto cmp = [](const char* name, const std::vector<float>& p, const std::vector<float>& q,
                  float tol) {
        float worst = 0.f;
        for (size_t i = 0; i < p.size(); ++i) {
            worst = std::max(worst, std::fabs(p[i] - q[i]) / (1e-3f + std::fabs(p[i])));
        }
        check(worst < tol, std::string(name) + " mismatch");
        std::printf("  %-8s worst rel diff %.2e\n", name, worst);
    };
    cmp("matmul", x.c, y.c, 1e-4f);
    cmp("loss", x.loss, y.loss, 2e-4f);
    cmp("dlogits", x.dlogits, y.dlogits, 2e-4f);
    cmp("biasgrad", x.db, y.db, 2e-5f);
}


// ---------------------------------------------------------------------------
// fp16 + attention
// ---------------------------------------------------------------------------
void store_tensor(const Tensor& t, const std::vector<float>& v) {
    VT_CHECK(static_cast<size_t>(t.numel()) == v.size(), "store_tensor size");
    for (i64 i = 0; i < t.numel(); ++i) {
        if (t.dtype == DType::F16) t.f16()[i] = f32_to_f16(v[i]);
        else t.f32()[i] = v[i];
    }
}

std::vector<float> load_tensor(const Tensor& t) {
    std::vector<float> v(static_cast<size_t>(t.numel()));
    for (i64 i = 0; i < t.numel(); ++i) {
        v[static_cast<size_t>(i)] =
            t.dtype == DType::F16 ? f16_to_f32(t.f16()[i]) : t.f32()[i];
    }
    return v;
}

void cmp_vec(const char* name, const std::vector<float>& ref, const std::vector<float>& got,
             float atol, float rtol) {
    float maxabs = 0.f, maxrel = 0.f;
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float d = std::fabs(ref[i] - got[i]);
        maxabs = std::max(maxabs, d);
        if (std::fabs(ref[i]) > 0.1f) maxrel = std::max(maxrel, d / std::fabs(ref[i]));
        if (d > atol + rtol * std::fabs(ref[i])) ++bad;
    }
    check(bad == 0, std::string(name) + " mismatch");
    std::printf("  %-10s max abs %.2e  max rel %.2e  (%d/%zu over tol)\n", name, maxabs, maxrel,
                bad, ref.size());
}

void half_conversion() {
    std::printf("[5] fp16 conversion\n");
    const float vals[] = {0.f,   1.f,     -1.f,   0.5f,  0.1f,   65504.f,
                          -2.5f, 1e-8f,   6e-5f,  1234.5f, -0.333333f};
    for (float v : vals) {
        const float back = f16_to_f32(f32_to_f16(v));
        const float err = std::fabs(back - v) / (1e-3f + std::fabs(v));
        check(err < 2e-3f, "round trip");
    }
    check(f32_to_f16(1e9f) == 0x7c00u, "overflow to inf");
    check(f32_to_f16(-1e9f) == 0xfc00u, "-inf");
    check((f32_to_f16(std::nanf("")) & 0x7c00u) == 0x7c00u, "nan");
#if defined(__FLT16_MANT_DIG__)
    uint32_t st = 1;
    int bad = 0;
    for (int i = 0; i < 4096; ++i) {
        st = st * 1664525u + 1013904223u;
        const float v = (static_cast<float>(st) / 2147483648.0f - 1.0f) * 1000.0f;
        _Float16 h = static_cast<_Float16>(v);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, 2);
        if (bits != f32_to_f16(v)) ++bad;
    }
    check(bad == 0, "matches hardware half");
    std::printf("  hardware half comparison: %d mismatches\n", bad);
#endif
}

struct AttnOut {
    std::vector<float> o, dq, dk, dv;
};

struct AttnShape {
    int B, H, T, S, D;
};

AttnOut run_attn(Context& ctx, DType dt, bool causal, const AttnShape& sh,
                 const std::vector<float>& qv, const std::vector<float>& kv,
                 const std::vector<float>& vv, const std::vector<float>& dov, float scale) {
    const int B = sh.B, H = sh.H, T = sh.T, S = sh.S, D = sh.D;
    Tensor q = ctx.alloc({B, H, T, D}, dt);
    Tensor k = ctx.alloc({B, H, S, D}, dt);
    Tensor v = ctx.alloc({B, H, S, D}, dt);
    Tensor dout = ctx.alloc({B, H, T, D}, dt);
    Tensor out = ctx.alloc({B, H, T, D}, dt);
    Tensor lse = ctx.alloc({B, H, T}, DType::F32);
    store_tensor(q, qv);
    store_tensor(k, kv);
    store_tensor(v, vv);
    store_tensor(dout, dov);

    ctx.attention_fwd(q, k, v, out, lse, scale, causal);
    ctx.end();
    Tensor dq = ctx.alloc({B, H, T, D}, dt);
    Tensor dk = ctx.alloc({B, H, S, D}, dt);
    Tensor dv = ctx.alloc({B, H, S, D}, dt);
    ctx.attention_bwd(q, k, v, out, dout, lse, dq, dk, dv, scale, causal);
    ctx.end();

    AttnOut r;
    r.o = load_tensor(out);
    r.dq = load_tensor(dq);
    r.dk = load_tensor(dk);
    r.dv = load_tensor(dv);
    return r;
}

void attention_test() {
    std::printf("[6] attention fwd/bwd (2x2 heads, T=5, S=6, D=8)\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    uint32_t st = 99u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> q(2 * 2 * 5 * 8), k(2 * 2 * 6 * 8), v(2 * 2 * 6 * 8), dov(2 * 2 * 5 * 8);
    for (auto& x : q) x = rnd();
    for (auto& x : k) x = rnd();
    for (auto& x : v) x = rnd();
    for (auto& x : dov) x = rnd();
    const float scale = 1.0f / std::sqrt(8.0f);

    const AttnShape sh{2, 2, 5, 6, 8};
    for (int causal = 0; causal <= 1; ++causal) {
        std::printf("  causal=%d\n", causal);
        const AttnOut ref = run_attn(*cpu, DType::F32, causal != 0, sh, q, k, v, dov, scale);
        const AttnOut g32 = run_attn(*vk, DType::F32, causal != 0, sh, q, k, v, dov, scale);
        const AttnOut g16 = run_attn(*vk, DType::F16, causal != 0, sh, q, k, v, dov, scale);
        cmp_vec("f32 out", ref.o, g32.o, 2e-5f, 2e-4f);
        cmp_vec("f32 dq", ref.dq, g32.dq, 2e-5f, 2e-4f);
        cmp_vec("f32 dk", ref.dk, g32.dk, 2e-5f, 2e-4f);
        cmp_vec("f32 dv", ref.dv, g32.dv, 2e-5f, 2e-4f);
        cmp_vec("f16 out", ref.o, g16.o, 2e-3f, 8e-3f);
        cmp_vec("f16 dq", ref.dq, g16.dq, 3e-3f, 1.5e-2f);
        cmp_vec("f16 dk", ref.dk, g16.dk, 3e-3f, 1.5e-2f);
        cmp_vec("f16 dv", ref.dv, g16.dv, 3e-3f, 1.5e-2f);
    }
}

// Multiple K/V blocks and a query tail (T=37, S=53, D=16).
void attention_long() {
    std::printf("[6b] tiled attention T=37 S=53 D=16, 2 heads\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    const AttnShape sh{1, 2, 37, 53, 16};
    uint32_t st = 4242u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> q(sh.B * sh.H * sh.T * sh.D), k(sh.B * sh.H * sh.S * sh.D),
        v(sh.B * sh.H * sh.S * sh.D), dov(sh.B * sh.H * sh.T * sh.D);
    for (auto& x : q) x = rnd();
    for (auto& x : k) x = rnd();
    for (auto& x : v) x = rnd();
    for (auto& x : dov) x = rnd();
    const float scale = 1.0f / std::sqrt(static_cast<float>(sh.D));

    for (int causal = 0; causal <= 1; ++causal) {
        std::printf("  causal=%d\n", causal);
        const AttnOut ref = run_attn(*cpu, DType::F32, causal != 0, sh, q, k, v, dov, scale);
        const AttnOut g32 = run_attn(*vk, DType::F32, causal != 0, sh, q, k, v, dov, scale);
        const AttnOut g16 = run_attn(*vk, DType::F16, causal != 0, sh, q, k, v, dov, scale);
        cmp_vec("f32 out", ref.o, g32.o, 2e-5f, 2e-4f);
        cmp_vec("f32 dq", ref.dq, g32.dq, 2e-5f, 2e-4f);
        cmp_vec("f32 dk", ref.dk, g32.dk, 2e-5f, 2e-4f);
        cmp_vec("f32 dv", ref.dv, g32.dv, 2e-5f, 2e-4f);
        cmp_vec("f16 out", ref.o, g16.o, 2e-3f, 8e-3f);
        cmp_vec("f16 dq", ref.dq, g16.dq, 3e-3f, 1.5e-2f);
        cmp_vec("f16 dk", ref.dk, g16.dk, 3e-3f, 1.5e-2f);
        cmp_vec("f16 dv", ref.dv, g16.dv, 3e-3f, 1.5e-2f);
    }
}

// d/dq sum(O * R) via finite differences vs the analytic attention backward.
void attention_gradcheck() {
    std::printf("[7] attention finite-difference check (CPU f32)\n");
    auto ctx = Context::createCPU();
    const int B = 1, H = 1, T = 4, S = 4, D = 3;
    uint32_t st = 5u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> qv(B * H * T * D), kv(B * H * S * D), vv(B * H * S * D),
        dov(B * H * T * D);
    for (auto& x : qv) x = rnd();
    for (auto& x : kv) x = rnd();
    for (auto& x : vv) x = rnd();
    for (auto& x : dov) x = rnd();
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    Tensor q = ctx->alloc({B, H, T, D});
    Tensor k = ctx->alloc({B, H, S, D});
    Tensor v = ctx->alloc({B, H, S, D});
    Tensor dout = ctx->alloc({B, H, T, D});
    store_tensor(q, qv);
    store_tensor(k, kv);
    store_tensor(v, vv);
    store_tensor(dout, dov);

    auto forward_loss = [&]() {
        Tensor out = ctx->alloc({B, H, T, D});
        Tensor lse = ctx->alloc({B, H, T}, DType::F32);
        ctx->attention_fwd(q, k, v, out, lse, scale, false);
        ctx->end();
        double sum = 0.0;
        for (i64 i = 0; i < out.numel(); ++i) sum += out.f32()[i] * dov[static_cast<size_t>(i)];
        return sum;
    };

    Tensor out = ctx->alloc({B, H, T, D});
    Tensor lse = ctx->alloc({B, H, T}, DType::F32);
    ctx->attention_fwd(q, k, v, out, lse, scale, false);
    ctx->end();
    Tensor dq = ctx->alloc({B, H, T, D});
    Tensor dk = ctx->alloc({B, H, S, D});
    Tensor dv = ctx->alloc({B, H, S, D});
    ctx->attention_bwd(q, k, v, out, dout, lse, dq, dk, dv, scale, false);
    ctx->end();

    const float eps = 1e-3f;
    float worst = 0.f;
    for (int i = 0; i < 6; ++i) {
        const float orig = q.f32()[i];
        q.f32()[i] = orig + eps;
        const double lp = forward_loss();
        q.f32()[i] = orig - eps;
        const double lm = forward_loss();
        q.f32()[i] = orig;
        const double num = (lp - lm) / (2.0 * eps);
        const double ana = dq.f32()[i];
        worst = std::max(worst, static_cast<float>(std::fabs(num - ana) / (1e-3 + std::fabs(num))));
    }
    check(worst < 5e-2f, "dQ gradcheck");
    std::printf("  dQ worst rel err %.2e\n", worst);
}

void fp16_matmul() {
    std::printf("[8] fp16 storage + fp32 accumulation\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    const int M = 37, N = 29, K = 53;
    uint32_t st = 3u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> av(M * K), bv(K * N);
    for (auto& x : av) x = rnd();
    for (auto& x : bv) x = rnd();

    Tensor a32 = cpu->alloc({M, K}), b32 = cpu->alloc({K, N}), c32 = cpu->alloc({M, N});
    store_tensor(a32, av);
    store_tensor(b32, bv);
    cpu->matmul(a32, b32, c32, false, false, false);
    cpu->end();

    Tensor a16 = vk->alloc({M, K}, DType::F16), b16 = vk->alloc({K, N}, DType::F16),
           c16 = vk->alloc({M, N}, DType::F16);
    store_tensor(a16, av);
    store_tensor(b16, bv);
    vk->matmul(a16, b16, c16, false, false, false);
    vk->end();
    cmp_vec("matmul f16", load_tensor(c32), load_tensor(c16), 1e-2f, 5e-3f);

    Tensor f32src = vk->alloc({257});
    Tensor h = vk->alloc({257}, DType::F16);
    Tensor back = vk->alloc({257});
    for (int i = 0; i < 257; ++i) f32src.f32()[i] = -3.f + 6.f * static_cast<float>(i) / 256.f;
    vk->cast(h, f32src);
    vk->cast(back, h);
    vk->end();
    cmp_vec("cast roundtrip", load_tensor(f32src), load_tensor(back), 2e-3f, 2e-3f);
}


struct LnOut {
    std::vector<float> y, dx, dg, db;
};

LnOut run_ln(Context& ctx, DType dt, const std::vector<float>& xv,
             const std::vector<float>& gv, const std::vector<float>& bv,
             const std::vector<float>& dyv) {
    const int rows = 5, N = 7;
    Tensor x = ctx.alloc({rows, N}, dt), gamma = ctx.alloc({N}, dt), beta = ctx.alloc({N}, dt);
    Tensor y = ctx.alloc({rows, N}, dt), mean = ctx.alloc({rows}, DType::F32),
           rstd = ctx.alloc({rows}, DType::F32);
    Tensor dy = ctx.alloc({rows, N}, dt), dx = ctx.alloc({rows, N}, dt);
    Tensor dg = ctx.alloc({N}, dt), db = ctx.alloc({N}, dt);
    store_tensor(x, xv);
    store_tensor(gamma, gv);
    store_tensor(beta, bv);
    store_tensor(dy, dyv);
    ctx.layernorm_fwd(x, gamma, beta, y, mean, rstd, 1e-5f);
    ctx.layernorm_bwd(x, dy, gamma, mean, rstd, dx);
    ctx.fill(dg, 0.f);
    ctx.fill(db, 0.f);
    ctx.layernorm_bwd_params(x, dy, gamma, mean, rstd, dg, db);
    ctx.end();
    LnOut o;
    o.y = load_tensor(y);
    o.dx = load_tensor(dx);
    o.dg = load_tensor(dg);
    o.db = load_tensor(db);
    return o;
}

void layernorm_test() {
    std::printf("[9] layernorm fwd/bwd (5x7)\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    const int rows = 5, N = 7;
    uint32_t st = 31337u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> xv(rows * N), gv(N), bv(N), dyv(rows * N);
    for (auto& v : xv) v = rnd() * 2.f;
    for (auto& v : gv) v = rnd();
    for (auto& v : bv) v = rnd();
    for (auto& v : dyv) v = rnd();

    const LnOut ref = run_ln(*cpu, DType::F32, xv, gv, bv, dyv);
    const LnOut g32 = run_ln(*vk, DType::F32, xv, gv, bv, dyv);
    const LnOut g16 = run_ln(*vk, DType::F16, xv, gv, bv, dyv);
    cmp_vec("f32 y", ref.y, g32.y, 2e-5f, 2e-4f);
    cmp_vec("f32 dx", ref.dx, g32.dx, 2e-5f, 2e-4f);
    cmp_vec("f32 dg", ref.dg, g32.dg, 2e-5f, 2e-4f);
    cmp_vec("f32 db", ref.db, g32.db, 2e-5f, 2e-4f);
    cmp_vec("f16 y", ref.y, g16.y, 2e-3f, 1e-2f);
    cmp_vec("f16 dx", ref.dx, g16.dx, 3e-3f, 1.5e-2f);
    cmp_vec("f16 dg", ref.dg, g16.dg, 3e-3f, 1.5e-2f);
    cmp_vec("f16 db", ref.db, g16.db, 3e-3f, 1.5e-2f);
}

void transpose_test() {
    std::printf("[10] head transpose [B,T,H,D] <-> [B,H,T,D]\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    const int B = 2, T = 5, H = 3, D = 4;
    uint32_t st = 7u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> a(B * T * H * D), back(B * T * H * D);
    for (auto& v : a) v = rnd();

    auto run = [&](Context& ctx, DType dt, std::vector<float>& outBack) {
        Tensor src = ctx.alloc({B, T, H, D}, dt);
        Tensor fwd = ctx.alloc({B, H, T, D}, dt);
        Tensor rev = ctx.alloc({B, T, H, D}, dt);
        store_tensor(src, a);
        ctx.transpose_bthd(src, fwd, true);
        ctx.transpose_bthd(fwd, rev, false);
        ctx.end();
        outBack = load_tensor(rev);
    };
    std::vector<float> cpuBack, v32, v16;
    run(*cpu, DType::F32, cpuBack);
    run(*vk, DType::F32, v32);
    run(*vk, DType::F16, v16);
    cmp_vec("f32 roundtrip", a, v32, 1e-6f, 1e-6f);
    cmp_vec("f16 roundtrip", a, v16, 2e-3f, 1e-2f);
    (void)cpuBack;
}


// Incremental KV-cache decoding must equal a full causal attention pass.
std::pair<float, float> run_decode_check(Context& ctx, DType dt, const std::vector<float>& qh,
                                         const std::vector<float>& kh,
                                         const std::vector<float>& vh, int B, int H, int T,
                                         int D) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    Tensor q = ctx.alloc({B, H, T, D}, dt);
    Tensor k = ctx.alloc({B, H, T, D}, dt);
    Tensor v = ctx.alloc({B, H, T, D}, dt);
    Tensor outFull = ctx.alloc({B, H, T, D}, dt);
    Tensor lseFull = ctx.alloc({B, H, T}, DType::F32);
    store_tensor(q, qh);
    store_tensor(k, kh);
    store_tensor(v, vh);
    ctx.attention_fwd(q, k, v, outFull, lseFull, scale, true);
    ctx.end();

    Tensor q1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor k1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor v1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor out1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor lse1 = ctx.alloc({B, H, 1}, DType::F32);
    KVCache cache = KVCache::create(ctx, B, H, T, D, dt);

    float outDiff = 0.f, lseDiff = 0.f;
    for (int t = 0; t < T; ++t) {
        for (int bh = 0; bh < B * H; ++bh) {
            for (int d = 0; d < D; ++d) {
                const size_t si = (static_cast<size_t>(bh) * T + t) * D + d;
                const size_t di = static_cast<size_t>(bh) * D + d;
                if (dt == DType::F16) {
                    q1.f16()[di] = f32_to_f16(qh[si]);
                    k1.f16()[di] = f32_to_f16(kh[si]);
                    v1.f16()[di] = f32_to_f16(vh[si]);
                } else {
                    q1.f32()[di] = qh[si];
                    k1.f32()[di] = kh[si];
                    v1.f32()[di] = vh[si];
                }
            }
        }
        cache.append(ctx, k1, v1);
        cache.decode(ctx, q1, out1, lse1);
        ctx.end();
        for (int bh = 0; bh < B * H; ++bh) {
            for (int d = 0; d < D; ++d) {
                const float got =
                    dt == DType::F16 ? f16_to_f32(out1.f16()[static_cast<size_t>(bh) * D + d])
                                     : out1.f32()[static_cast<size_t>(bh) * D + d];
                const float ref = dt == DType::F16
                                      ? f16_to_f32(outFull.f16()[(static_cast<size_t>(bh) * T + t) * D + d])
                                      : outFull.f32()[(static_cast<size_t>(bh) * T + t) * D + d];
                outDiff = std::max(outDiff, std::fabs(got - ref));
            }
            lseDiff = std::max(lseDiff, std::fabs(lse1.f32()[bh] -
                                                  lseFull.f32()[static_cast<size_t>(bh) * T + t]));
        }
    }
    return {outDiff, lseDiff};
}

void kv_cache_test() {
    std::printf("[11] KV cache decode vs full causal attention\n");
    std::unique_ptr<Context> vk;
    try {
        vk = Context::createVulkan();
    } catch (const std::exception& e) {
        std::printf("  skipped: %s\n", e.what());
        return;
    }
    auto cpu = Context::createCPU();
    const int B = 2, H = 2, T = 6, D = 8;
    uint32_t st = 909u;
    auto rnd = [&]() {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>((st >> 8) & 0xffff) / 32768.0f - 1.0f;
    };
    std::vector<float> qh(B * H * T * D), kh(qh.size()), vh(qh.size());
    for (auto& x : qh) x = rnd();
    for (auto& x : kh) x = rnd();
    for (auto& x : vh) x = rnd();

    auto c32 = run_decode_check(*cpu, DType::F32, qh, kh, vh, B, H, T, D);
    auto v32 = run_decode_check(*vk, DType::F32, qh, kh, vh, B, H, T, D);
    auto v16 = run_decode_check(*vk, DType::F16, qh, kh, vh, B, H, T, D);

    check(c32.first < 2e-5f && c32.second < 2e-5f, "cpu decode mismatch");
    check(v32.first < 2e-4f && v32.second < 2e-4f, "vk f32 decode mismatch");
    check(v16.first < 3e-3f && v16.second < 3e-3f, "vk f16 decode mismatch");
    std::printf("  cpu f32 out %.2e lse %.2e\n", c32.first, c32.second);
    std::printf("  vk  f32 out %.2e lse %.2e\n", v32.first, v32.second);
    std::printf("  vk  f16 out %.2e lse %.2e\n", v16.first, v16.second);
}

}  // namespace

int main() {
    try {
        gradcheck_cpu();
        cross_backend();
        zero_copy_roundtrip();
        edge_shapes();
        half_conversion();
        attention_test();
        attention_long();
        attention_gradcheck();
        fp16_matmul();
        layernorm_test();
        transpose_test();
        kv_cache_test();
    } catch (const std::exception& e) {
        std::printf("fatal: %s\n", e.what());
        return 1;
    }
    if (g_failures) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
