// Minimal end-to-end example: build a small MLP, train it, evaluate it.
// This is the code used by docs/USAGE.md.
#include <vktrain/layers.h>
#include <vktrain/vktrain.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace vt;

int main() {
    // 1. Pick a backend (Vulkan, falling back to the CPU reference).
    std::unique_ptr<Context> ctx;
    try {
        VulkanOptions opt;
        opt.verbose = true;
        ctx = Context::createVulkan(opt);
    } catch (const std::exception& e) {
        std::printf("Vulkan unavailable: %s\nfalling back to CPU\n", e.what());
        ctx = Context::createCPU();
    }
    std::printf("backend: %s\n", ctx->info().c_str());

    // 2. Toy data: label = (x0 + x1 > 0) + (x2 > 0), three classes.
    const int N = 128, D = 8, C = 3;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> xh(static_cast<size_t>(N) * D);
    std::vector<int32_t> yh(N);
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) xh[static_cast<size_t>(i) * D + d] = nd(rng);
        const int a = xh[static_cast<size_t>(i) * D] + xh[static_cast<size_t>(i) * D + 1] > 0.f;
        const int b = xh[static_cast<size_t>(i) * D + 2] > 0.f;
        yh[i] = a + b;
    }

    // 3. Model: Linear(8->32) -> ReLU -> Linear(32->3).
    Linear l1 = Linear::create(*ctx, D, 32, DType::F32, 1);
    Linear l2 = Linear::create(*ctx, 32, C, DType::F32, 2);
    std::vector<NodePtr> params = l1.params();
    for (const auto& p : l2.params()) params.push_back(p);

    // 4. Inputs are host-visible: write them before recording GPU work.
    Tensor x = ctx->alloc({N, D});
    Tensor tgt = ctx->alloc({N}, DType::I32);
    std::memcpy(x.f32(), xh.data(), xh.size() * sizeof(float));
    std::memcpy(tgt.i32(), yh.data(), yh.size() * sizeof(int32_t));

    AdamW opt;
    opt.cfg.lr = 5e-3f;
    opt.init(*ctx, params);

    // 5. Training loop: zero -> forward -> backward -> update -> submit.
    Tensor logits;
    for (int step = 1; step <= 200; ++step) {
        zero_grads(params);
        auto h = relu(*ctx, l1.forward(*ctx, make_input(*ctx, x)));
        auto out = l2.forward(*ctx, h);
        auto loss = cross_entropy(*ctx, out, tgt);
        backward(loss);
        opt.update(*ctx, params);
        ctx->end();

        logits = out->value;
        if (step % 50 == 0) {
            std::printf("step %3d  loss %.4f\n", step, loss->value.f32()[0]);
        }
    }

    // 6. Evaluate (shared memory: just read the logits buffer).
    const float* lg = logits.f32();
    int correct = 0;
    for (int i = 0; i < N; ++i) {
        int best = 0;
        for (int c = 1; c < C; ++c) {
            if (lg[static_cast<size_t>(i) * C + c] > lg[static_cast<size_t>(i) * C + best]) best = c;
        }
        if (best == yh[static_cast<size_t>(i)]) ++correct;
    }
    std::printf("accuracy %.1f%%  peak %.2f MiB\n", 100.0 * correct / N,
                ctx->peakBytes() / 1048576.0);
    return 0;
}
