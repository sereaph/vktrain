// KV-cache decode demo: compares token-by-token cached decoding against a full
// causal attention pass, and reports per-token cost.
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

struct Result {
    float outDiff = 0.f;
    float lseDiff = 0.f;
    double prefillMs = 0.0;
    double decodeMs = 0.0;
    double totalMs = 0.0;
};

Result run(Context& ctx, DType dt, int B, int H, int T, int D) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.f, 0.7f);

    std::vector<float> qh(static_cast<size_t>(B) * H * T * D);
    std::vector<float> kh(qh.size()), vh(qh.size());
    for (auto& x : qh) x = nd(rng);
    for (auto& x : kh) x = nd(rng);
    for (auto& x : vh) x = nd(rng);

    Tensor q = ctx.alloc({B, H, T, D}, dt);
    Tensor k = ctx.alloc({B, H, T, D}, dt);
    Tensor v = ctx.alloc({B, H, T, D}, dt);
    Tensor outFull = ctx.alloc({B, H, T, D}, dt);
    Tensor lseFull = ctx.alloc({B, H, T}, DType::F32);
    auto store = [&](Tensor& t, const std::vector<float>& src) {
        for (size_t i = 0; i < src.size(); ++i) {
            if (dt == DType::F16) t.f16()[i] = f32_to_f16(src[i]);
            else t.f32()[i] = src[i];
        }
    };
    store(q, qh);
    store(k, kh);
    store(v, vh);

    const auto t0 = std::chrono::steady_clock::now();
    ctx.attention_fwd(q, k, v, outFull, lseFull, scale, true);
    ctx.end();
    const auto t1 = std::chrono::steady_clock::now();

    Tensor q1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor k1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor v1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor out1 = ctx.alloc({B, H, 1, D}, dt);
    Tensor lse1 = ctx.alloc({B, H, 1}, DType::F32);
    KVCache cache = KVCache::create(ctx, B, H, T, D, dt);

    std::vector<float> inc(static_cast<size_t>(B) * H * T * D);
    std::vector<float> lseInc(static_cast<size_t>(B) * H * T);

    const auto t2 = std::chrono::steady_clock::now();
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
                inc[(static_cast<size_t>(bh) * T + t) * D + d] =
                    dt == DType::F16 ? f16_to_f32(out1.f16()[static_cast<size_t>(bh) * D + d])
                                     : out1.f32()[static_cast<size_t>(bh) * D + d];
            }
            lseInc[static_cast<size_t>(bh) * T + t] = lse1.f32()[bh];
        }
    }
    const auto t3 = std::chrono::steady_clock::now();

    Result r;
    r.prefillMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.totalMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
    r.decodeMs = r.totalMs / T;

    const int n = B * H * T * D;
    for (size_t i = 0; i < inc.size(); ++i) {
        const float full = dt == DType::F16 ? f16_to_f32(outFull.f16()[i]) : outFull.f32()[i];
        r.outDiff = std::max(r.outDiff, std::fabs(full - inc[i]));
    }
    for (size_t i = 0; i < lseInc.size(); ++i) {
        r.lseDiff = std::max(r.lseDiff, std::fabs(lseFull.f32()[i] - lseInc[i]));
    }
    (void)n;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu = false;
    bool fp16 = false;
    int T = 64;
    int D = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu") cpu = true;
        else if (a == "--fp16") fp16 = true;
        else if (a == "--len" && i + 1 < argc) T = std::atoi(argv[++i]);
        else if (a == "--dim" && i + 1 < argc) D = std::atoi(argv[++i]);
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--cpu] [--fp16] [--len N] [--dim N]\n", argv[0]);
            return 0;
        }
    }
    const int B = 2, H = 4;
    std::printf("decode: B=%d H=%d T=%d D=%d %s\n", B, H, T, D, fp16 ? "f16" : "f32");

    if (!cpu) {
        try {
            auto ctx = Context::createVulkan();
            std::printf("device: %s\n", ctx->info().c_str());
            const Result r = run(*ctx, fp16 ? DType::F16 : DType::F32, B, H, T, D);
            std::printf(
                "Vulkan  out max|diff| %.2e  lse max|diff| %.2e  prefill %.2f ms  "
                "decode %.3f ms/token (%d tokens)\n",
                r.outDiff, r.lseDiff, r.prefillMs, r.decodeMs, T);
            return 0;
        } catch (const std::exception& e) {
            std::printf("Vulkan unavailable: %s\n", e.what());
        }
    }
    auto ctx = Context::createCPU();
    const Result r = run(*ctx, fp16 ? DType::F16 : DType::F32, B, H, T, D);
    std::printf("CPU     out max|diff| %.2e  lse max|diff| %.2e  prefill %.2f ms  decode %.3f ms/token\n",
                r.outDiff, r.lseDiff, r.prefillMs, r.decodeMs);
    return 0;
}
