#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "vktrain/vktrain.h"

namespace vt {
namespace {

template <class T>
inline float ldf(const T* p, i64 i);
template <>
inline float ldf<float>(const float* p, i64 i) {
    return p[i];
}
template <>
inline float ldf<uint16_t>(const uint16_t* p, i64 i) {
    return f16_to_f32(p[i]);
}

template <class T>
inline void stf(T* p, i64 i, float v);
template <>
inline void stf<float>(float* p, i64 i, float v) {
    p[i] = v;
}
template <>
inline void stf<uint16_t>(uint16_t* p, i64 i, float v) {
    p[i] = f32_to_f16(v);
}

// Storage-type generic scalar kernels. All math is fp32; T only controls how
// values are read from / written to memory.
template <class T>
struct Kernels {
    static void fill(Tensor& t, float v) {
        T* p = static_cast<T*>(t.s->host);
        for (i64 i = 0; i < t.numel(); ++i) stf(p, i, v);
    }

    static void copy(Tensor& d, const Tensor& s) {
        T* dp = static_cast<T*>(d.s->host);
        const T* sp = static_cast<const T*>(s.s->host);
        for (i64 i = 0; i < d.numel(); ++i) stf(dp, i, ldf(sp, i));
    }

    static void add(Tensor& d, const Tensor& s) {
        T* dp = static_cast<T*>(d.s->host);
        const T* sp = static_cast<const T*>(s.s->host);
        for (i64 i = 0; i < d.numel(); ++i) stf(dp, i, ldf(dp, i) + ldf(sp, i));
    }

    static void matmul(const Tensor& a, const Tensor& b, Tensor& c, bool ta, bool tb, bool acc) {
        const i64 M = c.shape[0], N = c.shape[1];
        const i64 K = ta ? a.shape[0] : a.shape[1];
        const i64 lda = a.shape[1], ldb = b.shape[1], ldc = c.shape[1];
        const T* ap = static_cast<const T*>(a.s->host);
        const T* bp = static_cast<const T*>(b.s->host);
        T* cp = static_cast<T*>(c.s->host);
        for (i64 m = 0; m < M; ++m) {
            for (i64 n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (i64 k = 0; k < K; ++k) {
                    const float av = ta ? ldf(ap, k * lda + m) : ldf(ap, m * lda + k);
                    const float bv = tb ? ldf(bp, n * ldb + k) : ldf(bp, k * ldb + n);
                    sum += av * bv;
                }
                const i64 idx = m * ldc + n;
                stf(cp, idx, acc ? (ldf(cp, idx) + sum) : sum);
            }
        }
    }

    static void bias_add(const Tensor& x, const Tensor& bias, Tensor& y) {
        const i64 n = x.numel(), N = bias.numel();
        const T* xp = static_cast<const T*>(x.s->host);
        const T* bp = static_cast<const T*>(bias.s->host);
        T* yp = static_cast<T*>(y.s->host);
        for (i64 i = 0; i < n; ++i) stf(yp, i, ldf(xp, i) + ldf(bp, i % N));
    }

    static void bias_grad(const Tensor& dy, Tensor& db) {
        const i64 N = db.numel();
        const i64 rows = dy.numel() / N;
        const T* dp = static_cast<const T*>(dy.s->host);
        T* bp = static_cast<T*>(db.s->host);
        for (i64 j = 0; j < N; ++j) {
            float sum = 0.f;
            for (i64 r = 0; r < rows; ++r) sum += ldf(dp, r * N + j);
            stf(bp, j, ldf(bp, j) + sum);
        }
    }

    static void relu_fwd(const Tensor& x, Tensor& y) {
        const T* xp = static_cast<const T*>(x.s->host);
        T* yp = static_cast<T*>(y.s->host);
        for (i64 i = 0; i < x.numel(); ++i) stf(yp, i, std::max(ldf(xp, i), 0.0f));
    }

    static void relu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) {
        const T* xp = static_cast<const T*>(x.s->host);
        const T* dp = static_cast<const T*>(dy.s->host);
        T* op = static_cast<T*>(dx.s->host);
        for (i64 i = 0; i < x.numel(); ++i) {
            const float v = ldf(xp, i) > 0.0f ? ldf(dp, i) : 0.0f;
            stf(op, i, acc ? (ldf(op, i) + v) : v);
        }
    }

    static float gelu(float v) {
        const float k = 0.7978845608028654f;
        const float u = k * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + std::tanh(u));
    }

    static void gelu_fwd(const Tensor& x, Tensor& y) {
        const T* xp = static_cast<const T*>(x.s->host);
        T* yp = static_cast<T*>(y.s->host);
        for (i64 i = 0; i < x.numel(); ++i) stf(yp, i, gelu(ldf(xp, i)));
    }

    static void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) {
        const T* xp = static_cast<const T*>(x.s->host);
        const T* dp = static_cast<const T*>(dy.s->host);
        T* op = static_cast<T*>(dx.s->host);
        const float k = 0.7978845608028654f;
        for (i64 i = 0; i < x.numel(); ++i) {
            const float v = ldf(xp, i);
            const float u = k * (v + 0.044715f * v * v * v);
            const float t = std::tanh(u);
            const float d = 0.5f * (1.0f + t) +
                            0.5f * v * (1.0f - t * t) * k * (1.0f + 3.0f * 0.044715f * v * v);
            const float g = ldf(dp, i) * d;
            stf(op, i, acc ? (ldf(op, i) + g) : g);
        }
    }

    static void adamw(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, const AdamCfg& cfg,
                      int step) {
        const float bc1 = 1.0f - std::pow(cfg.beta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(cfg.beta2, static_cast<float>(step));
        T* pp = static_cast<T*>(p.s->host);
        const T* gp = static_cast<const T*>(g.s->host);
        float* mp = m.f32();
        float* vp = v.f32();
        for (i64 i = 0; i < p.numel(); ++i) {
            const float grad = ldf(gp, i);
            const float mi = cfg.beta1 * mp[i] + (1.0f - cfg.beta1) * grad;
            const float vi = cfg.beta2 * vp[i] + (1.0f - cfg.beta2) * grad * grad;
            mp[i] = mi;
            vp[i] = vi;
            const float mh = mi / bc1;
            const float vh = vi / bc2;
            const float pv = ldf(pp, i);
            stf(pp, i, pv - cfg.lr * (mh / (std::sqrt(vh) + cfg.eps) + cfg.wd * pv));
        }
    }

    static void softmax_ce(const Tensor& logits, const Tensor& targets, Tensor& rowloss,
                           Tensor& loss, Tensor& dlogits, int batch, float invB) {
        const i64 V = logits.shape[1];
        const T* lp = static_cast<const T*>(logits.s->host);
        const int* tp = targets.i32();
        T* dp = static_cast<T*>(dlogits.s->host);
        float* rp = rowloss.f32();
        float total = 0.0f;
        for (int r = 0; r < batch; ++r) {
            const i64 base = static_cast<i64>(r) * V;
            float mx = -3.0e38f;
            for (i64 j = 0; j < V; ++j) mx = std::max(mx, ldf(lp, base + j));
            float sum = 0.0f;
            for (i64 j = 0; j < V; ++j) sum += std::exp(ldf(lp, base + j) - mx);
            const float logz = std::log(sum) + mx;
            const float ce = -(ldf(lp, base + tp[r]) - logz);
            rp[r] = ce;
            total += ce * invB;
            for (i64 j = 0; j < V; ++j) {
                float p = std::exp(ldf(lp, base + j) - logz) * invB;
                if (j == tp[r]) p -= invB;
                stf(dp, base + j, p);
            }
        }
        loss.f32()[0] += total;
    }

    static void attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                              Tensor& lse, float scale, bool causal) {
        const i64 B = q.shape[0], H = q.shape[1], Tn = q.shape[2], D = q.shape[3];
        const i64 S = k.shape[2];
        const T* qp = static_cast<const T*>(q.s->host);
        const T* kp = static_cast<const T*>(k.s->host);
        const T* vp = static_cast<const T*>(v.s->host);
        T* op = static_cast<T*>(out.s->host);
        float* lsep = lse.f32();
        std::vector<float> acc(static_cast<size_t>(D));

        for (i64 bh = 0; bh < B * H; ++bh) {
            for (i64 t = 0; t < Tn; ++t) {
                const i64 row = bh * Tn + t;
                const i64 qbase = row * D;
                const i64 kbase = bh * S * D;
                const i64 smax = causal ? std::min<i64>(S, t + 1) : S;

                float m = -3.0e38f;
                for (i64 s = 0; s < smax; ++s) {
                    float dot = 0.f;
                    for (i64 d = 0; d < D; ++d) dot += ldf(qp, qbase + d) * ldf(kp, kbase + s * D + d);
                    m = std::max(m, dot * scale);
                }
                std::fill(acc.begin(), acc.end(), 0.f);
                float l = 0.f;
                for (i64 s = 0; s < smax; ++s) {
                    float dot = 0.f;
                    for (i64 d = 0; d < D; ++d) dot += ldf(qp, qbase + d) * ldf(kp, kbase + s * D + d);
                    const float p = std::exp(dot * scale - m);
                    l += p;
                    for (i64 d = 0; d < D; ++d) acc[d] += p * ldf(vp, kbase + s * D + d);
                }
                for (i64 d = 0; d < D; ++d) stf(op, qbase + d, acc[d] / l);
                lsep[row] = m + std::log(l);
            }
        }
    }

    static void kv_write(const Tensor& k, const Tensor& v, Tensor& kc, Tensor& vc, int pos) {
        const i64 B = k.shape[0], H = k.shape[1], S = k.shape[2], D = k.shape[3];
        const i64 cap = kc.shape[2];
        const T* kp = static_cast<const T*>(k.s->host);
        const T* vp = static_cast<const T*>(v.s->host);
        T* kcp = static_cast<T*>(kc.s->host);
        T* vcp = static_cast<T*>(vc.s->host);
        for (i64 bh = 0; bh < B * H; ++bh) {
            for (i64 s = 0; s < S; ++s) {
                for (i64 d = 0; d < D; ++d) {
                    const i64 src = (bh * S + s) * D + d;
                    const i64 dst = (bh * cap + pos + s) * D + d;
                    stf(kcp, dst, ldf(kp, src));
                    stf(vcp, dst, ldf(vp, src));
                }
            }
        }
    }

    static void attention_decode(const Tensor& q, const Tensor& kc, const Tensor& vc,
                                 Tensor& scores, Tensor& out, Tensor& lse, int len,
                                 float scale) {
        const i64 B = q.shape[0], H = q.shape[1], D = q.shape[3];
        const i64 cap = kc.shape[2];
        const T* qp = static_cast<const T*>(q.s->host);
        const T* kp = static_cast<const T*>(kc.s->host);
        const T* vp = static_cast<const T*>(vc.s->host);
        float* sp = scores.f32();
        T* op = static_cast<T*>(out.s->host);
        float* lp = lse.f32();
        std::vector<float> acc(static_cast<size_t>(D));

        for (i64 bh = 0; bh < B * H; ++bh) {
            const i64 qb = bh * D;
            const i64 kb = bh * cap * D;
            for (int s = 0; s < len; ++s) {
                float dot = 0.f;
                for (i64 d = 0; d < D; ++d) dot += ldf(qp, qb + d) * ldf(kp, kb + s * D + d);
                sp[bh * cap + s] = dot * scale;
            }
            float m = -3.0e38f;
            for (int s = 0; s < len; ++s) m = std::max(m, sp[bh * cap + s]);
            float sum = 0.f;
            for (int s = 0; s < len; ++s) sum += std::exp(sp[bh * cap + s] - m);
            lp[bh] = m + std::log(sum);
            for (i64 d = 0; d < D; ++d) {
                float a = 0.f;
                for (int s = 0; s < len; ++s) {
                    a += std::exp(sp[bh * cap + s] - m) * ldf(vp, kb + s * D + d);
                }
                stf(op, qb + d, a / sum);
            }
        }
    }

    static void transpose_bthd(const Tensor& src, Tensor& dst, bool to_bhtd) {
        i64 B = 0, Tn = 0, H = 0, D = 0;
        if (to_bhtd) {
            B = src.shape[0]; Tn = src.shape[1]; H = src.shape[2]; D = src.shape[3];
        } else {
            B = src.shape[0]; H = src.shape[1]; Tn = src.shape[2]; D = src.shape[3];
        }
        const T* sp = static_cast<const T*>(src.s->host);
        T* dp = static_cast<T*>(dst.s->host);
        for (i64 b = 0; b < B; ++b) {
            for (i64 h = 0; h < H; ++h) {
                for (i64 t = 0; t < Tn; ++t) {
                    for (i64 d = 0; d < D; ++d) {
                        const i64 bthd = ((b * Tn + t) * H + h) * D + d;
                        const i64 bhtd = ((b * H + h) * Tn + t) * D + d;
                        if (to_bhtd) stf(dp, bhtd, ldf(sp, bthd));
                        else stf(dp, bthd, ldf(sp, bhtd));
                    }
                }
            }
        }
    }

    static void layernorm_fwd(const Tensor& x, const Tensor& gamma, const Tensor& beta, Tensor& y,
                              Tensor& mean, Tensor& rstd, float eps) {
        const i64 N = x.shape[x.shape.rank() - 1];
        const i64 rows = x.numel() / N;
        const T* xp = static_cast<const T*>(x.s->host);
        const T* gp = static_cast<const T*>(gamma.s->host);
        const T* bp = static_cast<const T*>(beta.s->host);
        T* yp = static_cast<T*>(y.s->host);
        float* mp = mean.f32();
        float* rp = rstd.f32();
        for (i64 r = 0; r < rows; ++r) {
            double s = 0.0, ss = 0.0;
            for (i64 j = 0; j < N; ++j) {
                const double v = ldf(xp, r * N + j);
                s += v;
                ss += v * v;
            }
            const float m = static_cast<float>(s / N);
            const float var = static_cast<float>(ss / N) - m * m;
            const float rr = 1.0f / std::sqrt(std::max(var, 0.f) + eps);
            for (i64 j = 0; j < N; ++j) {
                const float xh = (ldf(xp, r * N + j) - m) * rr;
                stf(yp, r * N + j, xh * ldf(gp, j) + ldf(bp, j));
            }
            mp[r] = m;
            rp[r] = rr;
        }
    }

    static void layernorm_bwd(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                              const Tensor& mean, const Tensor& rstd, Tensor& dx) {
        const i64 N = x.shape[x.shape.rank() - 1];
        const i64 rows = x.numel() / N;
        const T* xp = static_cast<const T*>(x.s->host);
        const T* dp = static_cast<const T*>(dy.s->host);
        const T* gp = static_cast<const T*>(gamma.s->host);
        const float* mp = mean.f32();
        const float* rp = rstd.f32();
        T* op = static_cast<T*>(dx.s->host);
        for (i64 r = 0; r < rows; ++r) {
            const float m = mp[r], rr = rp[r];
            float a = 0.f, b = 0.f;
            for (i64 j = 0; j < N; ++j) {
                const float xh = (ldf(xp, r * N + j) - m) * rr;
                const float g = ldf(gp, j);
                const float dyv = ldf(dp, r * N + j);
                a += dyv * g;
                b += dyv * g * xh;
            }
            for (i64 j = 0; j < N; ++j) {
                const float xh = (ldf(xp, r * N + j) - m) * rr;
                const float g = ldf(gp, j);
                const float dyv = ldf(dp, r * N + j);
                stf(op, r * N + j, rr * (dyv * g - (a + xh * b) / static_cast<float>(N)));
            }
        }
    }

    static void layernorm_bwd_params(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                                     const Tensor& mean, const Tensor& rstd, Tensor& dgamma,
                                     Tensor& dbeta) {
        (void)gamma;
        const i64 N = x.shape[x.shape.rank() - 1];
        const i64 rows = x.numel() / N;
        const T* xp = static_cast<const T*>(x.s->host);
        const T* dp = static_cast<const T*>(dy.s->host);
        const float* mp = mean.f32();
        const float* rp = rstd.f32();
        T* dgp = static_cast<T*>(dgamma.s->host);
        T* dbp = static_cast<T*>(dbeta.s->host);
        for (i64 j = 0; j < N; ++j) {
            float dg = 0.f, db = 0.f;
            for (i64 r = 0; r < rows; ++r) {
                const float xh = (ldf(xp, r * N + j) - mp[r]) * rp[r];
                const float dyv = ldf(dp, r * N + j);
                dg += dyv * xh;
                db += dyv;
            }
            stf(dgp, j, ldf(dgp, j) + dg);
            stf(dbp, j, ldf(dbp, j) + db);
        }
    }

    static void attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                              const Tensor& dout, const Tensor& lse, Tensor& dq, Tensor& dk,
                              Tensor& dv, float scale, bool causal) {
        const i64 B = q.shape[0], H = q.shape[1], Tn = q.shape[2], D = q.shape[3];
        const i64 S = k.shape[2];
        const T* qp = static_cast<const T*>(q.s->host);
        const T* kp = static_cast<const T*>(k.s->host);
        const T* vp = static_cast<const T*>(v.s->host);
        const T* op = static_cast<const T*>(out.s->host);
        const T* dp = static_cast<const T*>(dout.s->host);
        const float* lsep = lse.f32();
        T* dqp = static_cast<T*>(dq.s->host);
        T* dkp = static_cast<T*>(dk.s->host);
        T* dvp = static_cast<T*>(dv.s->host);

        std::vector<float> delta(static_cast<size_t>(B * H * Tn));
        for (i64 row = 0; row < B * H * Tn; ++row) {
            float d = 0.f;
            for (i64 j = 0; j < D; ++j) d += ldf(dp, row * D + j) * ldf(op, row * D + j);
            delta[static_cast<size_t>(row)] = d;
        }

        std::vector<float> acc(static_cast<size_t>(D));
        // dQ
        for (i64 bh = 0; bh < B * H; ++bh) {
            for (i64 t = 0; t < Tn; ++t) {
                const i64 row = bh * Tn + t;
                const i64 qbase = row * D;
                const i64 kbase = bh * S * D;
                const i64 smax = causal ? std::min<i64>(S, t + 1) : S;
                std::fill(acc.begin(), acc.end(), 0.f);
                for (i64 s = 0; s < smax; ++s) {
                    const i64 kb = kbase + s * D;
                    float dot = 0.f, dv = 0.f;
                    for (i64 d = 0; d < D; ++d) {
                        dot += ldf(qp, qbase + d) * ldf(kp, kb + d);
                        dv += ldf(dp, qbase + d) * ldf(vp, kb + d);
                    }
                    const float p = std::exp(dot * scale - lsep[row]);
                    const float ds = p * (dv - delta[static_cast<size_t>(row)]);
                    for (i64 d = 0; d < D; ++d) acc[d] += ds * ldf(kp, kb + d) * scale;
                }
                for (i64 d = 0; d < D; ++d) stf(dqp, qbase + d, acc[d]);
            }
        }
        // dK / dV
        for (i64 bh = 0; bh < B * H; ++bh) {
            for (i64 s = 0; s < S; ++s) {
                const i64 krow = bh * S + s;
                const i64 kb = krow * D;
                std::fill(acc.begin(), acc.end(), 0.f);
                std::vector<float> accv(static_cast<size_t>(D), 0.f);
                for (i64 t = 0; t < Tn; ++t) {
                    if (causal && s > t) continue;
                    const i64 qrow = bh * Tn + t;
                    const i64 qb = qrow * D;
                    float dot = 0.f, dv = 0.f;
                    for (i64 d = 0; d < D; ++d) {
                        dot += ldf(qp, qb + d) * ldf(kp, kb + d);
                        dv += ldf(dp, qb + d) * ldf(vp, kb + d);
                    }
                    const float p = std::exp(dot * scale - lsep[qrow]);
                    const float ds = p * (dv - delta[static_cast<size_t>(qrow)]);
                    for (i64 d = 0; d < D; ++d) {
                        acc[d] += ds * ldf(qp, qb + d) * scale;
                        accv[static_cast<size_t>(d)] += p * ldf(dp, qb + d);
                    }
                }
                for (i64 d = 0; d < D; ++d) {
                    stf(dkp, kb + d, acc[d]);
                    stf(dvp, kb + d, accv[static_cast<size_t>(d)]);
                }
            }
        }
    }
};

class CpuContext final : public Context {
public:
    bool isVulkan() const override { return false; }
    std::string info() const override {
        return "CPU reference backend (" + std::to_string(sizeof(void*) * 8) + "-bit, f32 math)";
    }

    Tensor alloc(Shape shape, DType dt) override {
        const size_t bytes = std::max<size_t>(shape.numel() * dtypeSize(dt), 16);
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) throw std::bad_alloc();
        std::memset(p, 0, bytes);
        auto st = std::make_shared<Storage>();
        st->host = p;
        st->bytes = bytes;
        st->allocSize = bytes;
        Tensor t;
        t.s = std::move(st);
        t.shape = std::move(shape);
        t.dtype = dt;
        return t;
    }

    void fill(Tensor& t, float v) override {
        if (t.dtype == DType::F16) {
            Kernels<uint16_t>::fill(t, v);
        } else {
            Kernels<float>::fill(t, v);
        }
    }

    void copy(Tensor& dst, const Tensor& src) override {
        VT_CHECK(dst.numel() == src.numel() && dst.dtype == src.dtype, "copy: mismatch");
        if (dst.dtype == DType::F16) {
            Kernels<uint16_t>::copy(dst, src);
        } else {
            Kernels<float>::copy(dst, src);
        }
    }

    void add_inplace(Tensor& dst, const Tensor& src) override {
        VT_CHECK(dst.numel() == src.numel() && dst.dtype == src.dtype, "add: mismatch");
        if (dst.dtype == DType::F16) {
            Kernels<uint16_t>::add(dst, src);
        } else {
            Kernels<float>::add(dst, src);
        }
    }

    void matmul(const Tensor& a, const Tensor& b, Tensor& c, bool ta, bool tb, bool acc) override {
        VT_CHECK(a.dtype == b.dtype && b.dtype == c.dtype, "matmul: dtype mismatch");
        if (a.dtype == DType::F16) {
            Kernels<uint16_t>::matmul(a, b, c, ta, tb, acc);
        } else {
            Kernels<float>::matmul(a, b, c, ta, tb, acc);
        }
    }

    void bias_add(const Tensor& x, const Tensor& bias, Tensor& y) override {
        VT_CHECK(x.dtype == bias.dtype && bias.dtype == y.dtype, "bias_add: dtype mismatch");
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::bias_add(x, bias, y);
        } else {
            Kernels<float>::bias_add(x, bias, y);
        }
    }

    void bias_grad(const Tensor& dy, Tensor& db) override {
        VT_CHECK(dy.dtype == db.dtype, "bias_grad: dtype mismatch");
        if (dy.dtype == DType::F16) {
            Kernels<uint16_t>::bias_grad(dy, db);
        } else {
            Kernels<float>::bias_grad(dy, db);
        }
    }

    void relu_fwd(const Tensor& x, Tensor& y) override {
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::relu_fwd(x, y);
        } else {
            Kernels<float>::relu_fwd(x, y);
        }
    }

    void relu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) override {
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::relu_bwd(x, dy, dx, acc);
        } else {
            Kernels<float>::relu_bwd(x, dy, dx, acc);
        }
    }

    void gelu_fwd(const Tensor& x, Tensor& y) override {
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::gelu_fwd(x, y);
        } else {
            Kernels<float>::gelu_fwd(x, y);
        }
    }

    void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) override {
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::gelu_bwd(x, dy, dx, acc);
        } else {
            Kernels<float>::gelu_bwd(x, dy, dx, acc);
        }
    }

    void softmax_ce(const Tensor& logits, const Tensor& targets, Tensor& rowloss, Tensor& loss,
                    Tensor& dlogits, int batch, float invB) override {
        VT_CHECK(logits.dtype == DType::F32 && dlogits.dtype == DType::F32,
                 "softmax_ce: logits must be f32");
        Kernels<float>::softmax_ce(logits, targets, rowloss, loss, dlogits, batch, invB);
    }

    void adamw(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, const AdamCfg& cfg,
               int step) override {
        VT_CHECK(p.dtype == g.dtype, "adamw: param/grad dtype mismatch");
        VT_CHECK(m.dtype == DType::F32 && v.dtype == DType::F32, "adamw: moments must be f32");
        if (p.dtype == DType::F16) {
            Kernels<uint16_t>::adamw(p, g, m, v, cfg, step);
        } else {
            Kernels<float>::adamw(p, g, m, v, cfg, step);
        }
    }

    void cast(Tensor& dst, const Tensor& src) override {
        VT_CHECK(dst.numel() == src.numel(), "cast: size mismatch");
        if (src.dtype == DType::F32 && dst.dtype == DType::F16) {
            const float* s = src.f32();
            uint16_t* d = dst.f16();
            for (i64 i = 0; i < dst.numel(); ++i) d[i] = f32_to_f16(s[i]);
        } else if (src.dtype == DType::F16 && dst.dtype == DType::F32) {
            const uint16_t* s = src.f16();
            float* d = dst.f32();
            for (i64 i = 0; i < dst.numel(); ++i) d[i] = f16_to_f32(s[i]);
        } else {
            VT_CHECK(src.dtype == dst.dtype, "cast: unsupported dtype pair");
            copy(dst, src);
        }
    }

    void attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                       Tensor& lse, float scale, bool causal) override {
        VT_CHECK(q.dtype == k.dtype && k.dtype == v.dtype && out.dtype == q.dtype,
                 "attention: dtype mismatch");
        VT_CHECK(lse.dtype == DType::F32, "attention: lse must be f32");
        if (q.dtype == DType::F16) {
            Kernels<uint16_t>::attention_fwd(q, k, v, out, lse, scale, causal);
        } else {
            Kernels<float>::attention_fwd(q, k, v, out, lse, scale, causal);
        }
    }

    void attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                       const Tensor& dout, const Tensor& lse, Tensor& dq, Tensor& dk, Tensor& dv,
                       float scale, bool causal) override {
        if (q.dtype == DType::F16) {
            Kernels<uint16_t>::attention_bwd(q, k, v, out, dout, lse, dq, dk, dv, scale, causal);
        } else {
            Kernels<float>::attention_bwd(q, k, v, out, dout, lse, dq, dk, dv, scale, causal);
        }
    }

    void transpose_bthd(const Tensor& src, Tensor& dst, bool to_bhtd) override {
        VT_CHECK(src.dtype == dst.dtype, "transpose_bthd: dtype mismatch");
        if (src.dtype == DType::F16) {
            Kernels<uint16_t>::transpose_bthd(src, dst, to_bhtd);
        } else {
            Kernels<float>::transpose_bthd(src, dst, to_bhtd);
        }
    }

    void kv_write(const Tensor& k, const Tensor& v, Tensor& kcache, Tensor& vcache,
                  int pos) override {
        VT_CHECK(k.dtype == v.dtype && k.dtype == kcache.dtype && kcache.dtype == vcache.dtype,
                 "kv_write: dtype mismatch");
        if (k.dtype == DType::F16) {
            Kernels<uint16_t>::kv_write(k, v, kcache, vcache, pos);
        } else {
            Kernels<float>::kv_write(k, v, kcache, vcache, pos);
        }
    }

    void attention_decode(const Tensor& q, const Tensor& kcache, const Tensor& vcache,
                          Tensor& scores, Tensor& out, Tensor& lse, int len,
                          float scale) override {
        if (q.dtype == DType::F16) {
            Kernels<uint16_t>::attention_decode(q, kcache, vcache, scores, out, lse, len, scale);
        } else {
            Kernels<float>::attention_decode(q, kcache, vcache, scores, out, lse, len, scale);
        }
    }

    void layernorm_fwd(const Tensor& x, const Tensor& gamma, const Tensor& beta, Tensor& y,
                       Tensor& mean, Tensor& rstd, float eps) override {
        VT_CHECK(x.dtype == gamma.dtype && gamma.dtype == beta.dtype && beta.dtype == y.dtype,
                 "layernorm: dtype mismatch");
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::layernorm_fwd(x, gamma, beta, y, mean, rstd, eps);
        } else {
            Kernels<float>::layernorm_fwd(x, gamma, beta, y, mean, rstd, eps);
        }
    }

    void layernorm_bwd(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                       const Tensor& mean, const Tensor& rstd, Tensor& dx) override {
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::layernorm_bwd(x, dy, gamma, mean, rstd, dx);
        } else {
            Kernels<float>::layernorm_bwd(x, dy, gamma, mean, rstd, dx);
        }
    }

    void layernorm_bwd_params(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                              const Tensor& mean, const Tensor& rstd, Tensor& dgamma,
                              Tensor& dbeta) override {
        if (x.dtype == DType::F16) {
            Kernels<uint16_t>::layernorm_bwd_params(x, dy, gamma, mean, rstd, dgamma, dbeta);
        } else {
            Kernels<float>::layernorm_bwd_params(x, dy, gamma, mean, rstd, dgamma, dbeta);
        }
    }

    void end() override { keepalive_.clear(); }

    size_t poolBytes() const override { return 0; }
    size_t peakBytes() const override { return 0; }
};

}  // namespace

std::unique_ptr<Context> Context::createCPU() {
    return std::unique_ptr<Context>(new CpuContext());
}

}  // namespace vt
