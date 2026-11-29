// Trains a small pre-norm transformer block (LayerNorm -> MHA -> residual ->
// LayerNorm -> GELU MLP -> residual) on a toy "find the signal token" task.
// The whole model runs in fp16 storage with fp32 accumulation.
#include <vktrain/layers.h>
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

constexpr int kB = 8;      // batch
constexpr int kT = 8;      // tokens
constexpr int kD = 12;     // model width
constexpr int kHeads = 3;  // heads (head dim 4)
constexpr int kFF = 24;    // feed-forward width
constexpr int kC = 3;      // classes

struct Data {
    std::vector<float> x;  // [B,T,D]
    std::vector<int32_t> y;
};

Data make_data() {
    Data d;
    d.x.resize(kB * kT * kD);
    d.y.resize(kB);
    std::mt19937 rng(77);
    std::normal_distribution<float> noise(0.f, 0.45f);
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kT; ++t) {
            for (int e = 0; e < kD; ++e) {
                d.x[static_cast<size_t>((b * kT + t) * kD + e)] = noise(rng);
            }
        }
        const int c = b % kC;
        d.y[b] = c;
        const size_t base = static_cast<size_t>((b * kT + c) * kD);
        d.x[base + c] = 3.0f;
        d.x[base + (c + 1) % kD] = 2.0f;
    }
    return d;
}

struct Result {
    float loss = 0.f;
    float acc = 0.f;
    double msPerStep = 0.0;
    size_t peak = 0;
    size_t params = 0;
};

Result train(Context& ctx, bool fp16, int steps) {
    const DType dt = fp16 ? DType::F16 : DType::F32;
    const Data d = make_data();

    TransformerBlock block = TransformerBlock::create(ctx, kD, kHeads, kFF, dt, 11);
    Linear head = Linear::create(ctx, kT * kD, kC, dt, 51);
    std::vector<NodePtr> params = block.params();
    for (const auto& p : head.params()) params.push_back(p);

    AdamW opt;
    opt.cfg.lr = 3e-3f;
    opt.cfg.wd = 1e-4f;
    opt.init(ctx, params);

    Tensor x = ctx.alloc({kB, kT, kD}, dt);
    for (size_t i = 0; i < d.x.size(); ++i) {
        if (dt == DType::F16) x.f16()[i] = f32_to_f16(d.x[i]);
        else x.f32()[i] = d.x[i];
    }
    Tensor tgt = ctx.alloc({kB}, DType::I32);
    std::memcpy(tgt.i32(), d.y.data(), d.y.size() * sizeof(int32_t));

    const auto t0 = std::chrono::steady_clock::now();
    Tensor logitsOut;
    float last = 0.f;

    for (int step = 1; step <= steps; ++step) {
        zero_grads(params);

        auto xin = make_input(ctx, x);
        auto h = block.forward(ctx, xin);              // [B,T,D]
        auto flat = reshape(ctx, h, {kB, kT * kD});
        auto logits = head.forward(ctx, flat);         // [B,C]
        auto logits32 = fp16 ? cast(ctx, logits, DType::F32) : logits;
        auto loss = cross_entropy(ctx, logits32, tgt);
        backward(loss);
        opt.update(ctx, params);
        ctx.end();

        logitsOut = logits32->value;
        last = loss->value.f32()[0];
        if (step == 1 || step % 50 == 0) std::printf("  step %3d  loss %.4f\n", step, last);
    }

    Result r;
    r.msPerStep = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                      .count() / steps;
    r.loss = last;
    const float* lg = logitsOut.f32();
    int correct = 0;
    for (int b = 0; b < kB; ++b) {
        int best = 0;
        for (int c = 1; c < kC; ++c) {
            if (lg[b * kC + c] > lg[b * kC + best]) best = c;
        }
        if (best == d.y[static_cast<size_t>(b)]) ++correct;
    }
    r.acc = static_cast<float>(correct) / kB;
    r.peak = ctx.peakBytes();
    for (const auto& p : params) r.params += static_cast<size_t>(p->value.numel());
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu = false;
    bool compare = false;
    bool fp16 = false;
    bool pushDesc = true;
    int steps = 150;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu") cpu = true;
        else if (a == "--compare") compare = true;
        else if (a == "--fp16") fp16 = true;
        else if (a == "--no-push") pushDesc = false;
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--cpu] [--compare] [--fp16] [--no-push] [--steps N]\n",
                        argv[0]);
            return 0;
        }
    }
    std::printf("model: transformer block, B=%d T=%d D=%d heads=%d ff=%d, %d classes\n", kB, kT,
                kD, kHeads, kFF, kC);

    if (!cpu) {
        try {
            VulkanOptions o;
            o.enablePushDescriptors = pushDesc;
            auto ctx = Context::createVulkan(o);
            std::printf("device: %s\n", ctx->info().c_str());
            const Result r = train(*ctx, fp16, steps);
            std::printf("%-8s loss %.4f  acc %.1f%%  %.2f ms/step  params %zu  peak %.2f MiB\n",
                        fp16 ? "VK/f16" : "Vulkan", r.loss, r.acc * 100.f, r.msPerStep, r.params,
                        r.peak / 1048576.0);
            if (!compare) return 0;
        } catch (const std::exception& e) {
            std::printf("Vulkan unavailable: %s\n", e.what());
        }
    }
    {
        auto ctx = Context::createCPU();
        const Result r = train(*ctx, fp16, steps);
        std::printf("%-8s loss %.4f  acc %.1f%%  %.2f ms/step  params %zu  peak %.2f MiB\n",
                    fp16 ? "CPU/f16" : "CPU", r.loss, r.acc * 100.f, r.msPerStep, r.params,
                    r.peak / 1048576.0);
    }
    return 0;
}
