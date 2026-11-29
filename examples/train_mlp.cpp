// Trains a tiny MLP on a 3-class spiral dataset with the Vulkan compute
// backend and/or the CPU reference backend, then compares the results.
//
//   ./train_mlp              # Vulkan (falls back to CPU if unavailable)
//   ./train_mlp --cpu        # CPU only
//   ./train_mlp --compare    # run both and diff
#include <vktrain/vktrain.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace vt;

namespace {

struct Dataset {
    std::vector<float> x;  // [n, 2]
    std::vector<int32_t> y;
    int n = 0;
    int dim = 2;
    int classes = 3;
};

Dataset make_spirals(int perClass, int classes, uint32_t seed) {
    Dataset d;
    d.n = perClass * classes;
    d.dim = 2;
    d.classes = classes;
    d.x.resize(static_cast<size_t>(d.n) * 2);
    d.y.resize(static_cast<size_t>(d.n));
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.f, 0.10f);
    const float tau = 6.28318530718f;
    for (int c = 0; c < classes; ++c) {
        for (int i = 0; i < perClass; ++i) {
            const float r = static_cast<float>(i) / static_cast<float>(perClass - 1);
            const float theta = c * (tau / classes) + r * 2.6f;
            const int k = c * perClass + i;
            d.x[static_cast<size_t>(k) * 2 + 0] = r * std::cos(theta) + noise(rng);
            d.x[static_cast<size_t>(k) * 2 + 1] = r * std::sin(theta) + noise(rng);
            d.y[static_cast<size_t>(k)] = c;
        }
    }
    return d;
}

struct Result {
    float loss = 0.f;
    float acc = 0.f;
    double msPerStep = 0.0;
    size_t peakBytes = 0;
};

Result train(Context& ctx, const Dataset& ds, int steps, int hidden, bool fp16) {
    const int D = ds.dim, H = hidden, C = ds.classes;
    const DType dt = fp16 ? DType::F16 : DType::F32;
    auto W1 = make_param(ctx, {D, H}, dt, "W1");
    auto b1 = make_param(ctx, {H}, dt, "b1");
    auto W2 = make_param(ctx, {H, H}, dt, "W2");
    auto b2 = make_param(ctx, {H}, dt, "b2");
    auto W3 = make_param(ctx, {H, C}, dt, "W3");
    auto b3 = make_param(ctx, {C}, dt, "b3");
    std::vector<NodePtr> params{W1, b1, W2, b2, W3, b3};

    // Flush the zero-fills before touching the shared buffers from the CPU.
    ctx.end();

    std::mt19937 rng(1234);
    auto init = [&](NodePtr p, int fanIn, bool zero) {
        if (zero) {
            std::memset(p->value.s->host, 0, p->value.nbytes());
            return;
        }
        std::normal_distribution<float> nd(0.f, std::sqrt(2.0f / static_cast<float>(fanIn)));
        if (dt == DType::F16) {
            uint16_t* d = p->value.f16();
            for (i64 i = 0; i < p->value.numel(); ++i) d[i] = f32_to_f16(nd(rng));
        } else {
            float* d = p->value.f32();
            for (i64 i = 0; i < p->value.numel(); ++i) d[i] = nd(rng);
        }
    };
    init(W1, D, false);
    init(b1, 1, true);
    init(W2, H, false);
    init(b2, 1, true);
    init(W3, H, false);
    init(b3, 1, true);

    Tensor x = ctx.alloc({ds.n, D}, dt);
    Tensor tgt = ctx.alloc({ds.n}, DType::I32);
    if (dt == DType::F16) {
        for (size_t i = 0; i < ds.x.size(); ++i) x.f16()[i] = f32_to_f16(ds.x[i]);
    } else {
        std::memcpy(x.f32(), ds.x.data(), ds.x.size() * sizeof(float));
    }
    std::memcpy(tgt.i32(), ds.y.data(), ds.y.size() * sizeof(int32_t));

    AdamCfg cfg;
    cfg.lr = 0.01f;
    cfg.wd = 1e-4f;
    std::vector<Tensor> m, v;
    for (const auto& p : params) {
        m.push_back(ctx.zeros(p->value.shape));
        v.push_back(ctx.zeros(p->value.shape));
    }

    Result r;
    const auto t0 = std::chrono::steady_clock::now();
    Tensor logits;
    float lastLoss = 0.f;

    for (int step = 1; step <= steps; ++step) {
        zero_grads(params);

        auto xin = make_input(ctx, x);
        auto h1 = relu(ctx, linear(ctx, xin, W1, b1));
        auto h2 = relu(ctx, linear(ctx, h1, W2, b2));
        auto out = linear(ctx, h2, W3, b3);
        auto logits32 = fp16 ? cast(ctx, out, DType::F32) : out;
        auto loss = cross_entropy(ctx, logits32, tgt);
        backward(loss);

        for (size_t i = 0; i < params.size(); ++i) {
            ctx.adamw(params[i]->value, params[i]->grad, m[i], v[i], cfg, step);
        }

        ctx.end();
        logits = logits32->value;
        lastLoss = loss->value.f32()[0];

        if (step % 50 == 0 || step == 1) {
            std::printf("  step %3d  loss %.4f  mem %.2f/%.2f MiB\n", step, lastLoss,
                        ctx.poolBytes() / 1048576.0, ctx.peakBytes() / 1048576.0);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    r.msPerStep = std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
    r.loss = lastLoss;

    int correct = 0;
    const float* lg = logits.f32();
    for (int i = 0; i < ds.n; ++i) {
        int best = 0;
        for (int c = 1; c < C; ++c) {
            if (lg[static_cast<size_t>(i) * C + c] > lg[static_cast<size_t>(i) * C + best]) best = c;
        }
        if (best == ds.y[static_cast<size_t>(i)]) ++correct;
    }
    r.acc = static_cast<float>(correct) / static_cast<float>(ds.n);
    r.peakBytes = ctx.peakBytes();
    return r;
}

void report(const char* tag, const Result& r, const Dataset& ds, int hidden) {
    const long long params = 2LL * hidden + 2LL * hidden * hidden + hidden * 3 + 3;
    std::printf(
        "%-6s loss %.4f  acc %.1f%%  %.2f ms/step  params %lld  peak %.2f MiB  (%d samples)\n",
        tag, r.loss, r.acc * 100.0f, r.msPerStep, params, r.peakBytes / 1048576.0, ds.n);
}

}  // namespace

int main(int argc, char** argv) {
    bool useCpu = false;
    bool compare = false;
    bool pushDesc = true;
    bool fp16 = false;
    int steps = 200;
    int hidden = 64;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu") useCpu = true;
        else if (a == "--compare") compare = true;
        else if (a == "--no-push") pushDesc = false;
        else if (a == "--fp16") fp16 = true;
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--hidden" && i + 1 < argc) hidden = std::atoi(argv[++i]);
        else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: %s [--cpu] [--compare] [--no-push] [--fp16] [--steps N] [--hidden N]\n",
                argv[0]);
            return 0;
        }
    }

    const Dataset ds = make_spirals(90, 3, 7);
    std::printf("dataset: 3-class spiral, %d samples, dim 2\n", ds.n);

    if (!useCpu) {
        try {
            VulkanOptions opt;
            opt.enablePushDescriptors = pushDesc;
            opt.verbose = false;
            auto ctx = Context::createVulkan(opt);
            std::printf("device : %s\n", ctx->info().c_str());
            const Result r = train(*ctx, ds, steps, hidden, fp16);
            report(fp16 ? "VK/f16" : "Vulkan", r, ds, hidden);
            if (!compare) return 0;
        } catch (const std::exception& e) {
            std::printf("Vulkan unavailable: %s\n", e.what());
            if (!compare) {
                std::printf("falling back to CPU\n");
            }
        }
    }

    {
        auto ctx = Context::createCPU();
        const Result r = train(*ctx, ds, steps, hidden, fp16);
        report(fp16 ? "CPU/f16" : "CPU", r, ds, hidden);
    }
    return 0;
}
