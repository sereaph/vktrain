// vktrain -- a small on-device training framework for Vulkan compute.
//
// Design notes that matter on mobile:
//   * All tensors live in host-visible, device-local, coherent memory (UMA).
//     The CPU pointer returned by Tensor::f32() is literally the GPU buffer:
//     no staging copies, no vkMapMemory per op.
//   * Recording is batched: ops append commands, Context::end() submits once
//     and waits. This keeps per-step CPU overhead low.
//   * Shaders are plain GLSL compute, compiled to SPIR-V offline by glslc.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vt {

using i64 = int64_t;

enum class DType : uint8_t { F32 = 0, F16 = 1, I32 = 2 };

inline size_t dtypeSize(DType d) { return d == DType::F16 ? 2 : 4; }
inline const char* dtypeName(DType d) {
    switch (d) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        default: return "i32";
    }
}

// IEEE-754 binary16 conversion helpers (storage only; math stays fp32).
uint16_t f32_to_f16(float v);
float f16_to_f32(uint16_t h);

struct Shape {
    std::vector<i64> d;

    Shape() = default;
    Shape(std::initializer_list<i64> l) : d(l) {}
    explicit Shape(std::vector<i64> v) : d(std::move(v)) {}

    i64 rank() const { return static_cast<i64>(d.size()); }
    i64 operator[](size_t i) const { return d[i]; }
    i64 numel() const {
        i64 n = 1;
        for (i64 v : d) n *= v;
        return n;
    }
    std::string str() const;
};

struct Device;

// Reference-counted device allocation. On UMA the allocation is persistently
// mapped; `host` stays valid for the whole lifetime of the tensor.
struct Storage {
    std::shared_ptr<Device> dev;  // null for the CPU backend
    void* host = nullptr;
    size_t bytes = 0;      // logical payload bytes
    size_t allocSize = 0;  // bytes reserved in the pool
    VkBuffer buffer = VK_NULL_HANDLE;
    void* block = nullptr;  // Pool::Block*
    size_t poolOffset = 0;

    Storage() = default;
    ~Storage();
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
};

struct Tensor {
    std::shared_ptr<Storage> s;
    Shape shape;
    DType dtype = DType::F32;

    i64 numel() const { return shape.numel(); }
    size_t nbytes() const { return static_cast<size_t>(numel()) * dtypeSize(dtype); }
    bool valid() const { return static_cast<bool>(s); }

    template <class T>
    T* ptr() const {
        if (!s || !s->host) throw std::runtime_error("vktrain: tensor has no host-visible memory");
        return static_cast<T*>(s->host);
    }
    float* f32() const { return ptr<float>(); }
    uint16_t* f16() const { return ptr<uint16_t>(); }
    int32_t* i32() const { return ptr<int32_t>(); }
    std::string str() const { return shape.str() + " " + dtypeName(dtype); }
};

struct AdamCfg {
    float lr = 3e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float wd = 0.01f;
};

struct VulkanOptions {
    int deviceIndex = -1;       // -1: auto-select the best device
    size_t memoryBlockMB = 16;  // suballocation block size
    size_t attentionSharedKB = 32;  // cap for auto-selected attention tiles
    bool enablePushDescriptors = true;  // fall back to descriptor pools when false
    bool verbose = false;
};

class Context {
public:
    virtual ~Context() = default;

    static std::unique_ptr<Context> createVulkan(const VulkanOptions& opt = {});
    static std::unique_ptr<Context> createCPU();

    virtual bool isVulkan() const = 0;
    virtual std::string info() const = 0;

    virtual Tensor alloc(Shape shape, DType dt = DType::F32) = 0;
    virtual Tensor zeros(Shape shape, DType dt = DType::F32) {
        Tensor t = alloc(shape, dt);
        fill(t, 0.f);
        return t;
    }

    // ---- elementwise / shape ops ----
    virtual void fill(Tensor& t, float v) = 0;
    virtual void copy(Tensor& dst, const Tensor& src) = 0;
    virtual void add_inplace(Tensor& dst, const Tensor& src) = 0;

    // c[m,n] = op(a) * op(b); ta/tb mean the operand is stored transposed.
    // acc=true accumulates into c instead of overwriting it.
    virtual void matmul(const Tensor& a, const Tensor& b, Tensor& c,
                        bool ta, bool tb, bool acc) = 0;

    // y = x + bias broadcast over the last dimension.
    virtual void bias_add(const Tensor& x, const Tensor& bias, Tensor& y) = 0;
    // db += sum of dy over all rows (atomic add).
    virtual void bias_grad(const Tensor& dy, Tensor& db) = 0;

    virtual void relu_fwd(const Tensor& x, Tensor& y) = 0;
    virtual void relu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) = 0;
    virtual void gelu_fwd(const Tensor& x, Tensor& y) = 0;
    virtual void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) = 0;

    // Fused softmax + mean cross entropy over rows.
    // rowloss is scratch of shape [batch]; loss[0] must be zeroed by the caller
    // and accumulates the mean loss. dlogits receives (softmax - onehot)/batch.
    virtual void softmax_ce(const Tensor& logits, const Tensor& targets, Tensor& rowloss,
                            Tensor& loss, Tensor& dlogits, int batch, float invB) = 0;

    virtual void adamw(Tensor& p, const Tensor& g, Tensor& m, Tensor& v,
                       const AdamCfg& cfg, int step) = 0;

    // f32 <-> f16 storage conversion (both directions by dtype).
    virtual void cast(Tensor& dst, const Tensor& src) = 0;

    // Scaled dot-product attention, shapes [B,H,T,D] and [B,H,S,D] (fp32/fp16).
    // out: [B,H,T,D], lse: [B,H,T] fp32 (log-sum-exp of the softmax row).
    virtual void attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v,
                               Tensor& out, Tensor& lse, float scale, bool causal) = 0;
    // Backward: given dO, writes dQ/dK/dV. out/lse are the forward results.
    virtual void attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v,
                               const Tensor& out, const Tensor& dout, const Tensor& lse,
                               Tensor& dq, Tensor& dk, Tensor& dv, float scale,
                               bool causal) = 0;

    // [B,T,H,D] <-> [B,H,T,D] (to_bhtd selects the direction).
    virtual void transpose_bthd(const Tensor& src, Tensor& dst, bool to_bhtd) = 0;

    // KV cache inference: append k/v [B,H,S,D] at pos, then decode q [B,H,1,D]
    // against the cache[0..len). scores is [B,H,cap] fp32 scratch.
    virtual void kv_write(const Tensor& k, const Tensor& v, Tensor& kcache, Tensor& vcache,
                          int pos) = 0;
    virtual void attention_decode(const Tensor& q, const Tensor& kcache, const Tensor& vcache,
                                  Tensor& scores, Tensor& out, Tensor& lse, int len,
                                  float scale) = 0;

    // LayerNorm over the last dimension. mean/rstd are [rows] fp32.
    virtual void layernorm_fwd(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                               Tensor& y, Tensor& mean, Tensor& rstd, float eps) = 0;
    virtual void layernorm_bwd(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                               const Tensor& mean, const Tensor& rstd, Tensor& dx) = 0;
    virtual void layernorm_bwd_params(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                                      const Tensor& mean, const Tensor& rstd, Tensor& dgamma,
                                      Tensor& dbeta) = 0;

    virtual void end() = 0;
    virtual void sync() { end(); }

    // Keeps a temporary alive until the current batch has been submitted.
    void keep(const Tensor& t) { keepalive_.push_back(t); }

    virtual size_t poolBytes() const = 0;
    virtual size_t peakBytes() const = 0;

protected:
    std::vector<Tensor> keepalive_;
};

// ---------------------------------------------------------------------------
// Minimal reverse-mode autograd on top of the op interface.
// ---------------------------------------------------------------------------
struct Node;
using NodePtr = std::shared_ptr<Node>;

struct Node {
    Context* ctx = nullptr;
    Tensor value;
    Tensor grad;
    bool grad_ready = false;
    std::vector<NodePtr> inputs;
    std::function<void()> bwd;
    std::string name;
};

// Contiguous reinterpretation (no copy).
Tensor reshape(const Tensor& t, Shape s);

NodePtr make_param(Context& c, Shape s, const char* name = "param");
NodePtr make_param(Context& c, Shape s, DType dt, const char* name = "param");
NodePtr make_input(Context& c, Tensor t, const char* name = "input");

NodePtr mm(Context& c, NodePtr a, NodePtr b);
NodePtr linear(Context& c, NodePtr x, NodePtr w, NodePtr b);
NodePtr relu(Context& c, NodePtr x);
NodePtr gelu(Context& c, NodePtr x);
NodePtr cross_entropy(Context& c, NodePtr logits, Tensor targets);
NodePtr cast(Context& c, NodePtr x, DType dt);
NodePtr attention(Context& c, NodePtr q, NodePtr k, NodePtr v, float scale = 0.f,
                  bool causal = false);
NodePtr reshape(Context& c, NodePtr x, Shape s);
NodePtr add(Context& c, NodePtr a, NodePtr b);
NodePtr transpose_bthd(Context& c, NodePtr x, bool to_bhtd, Shape outShape);
NodePtr layernorm(Context& c, NodePtr x, NodePtr gamma, NodePtr beta, float eps = 1e-5f);

void backward(NodePtr loss);
void zero_grads(const std::vector<NodePtr>& params);

}  // namespace vt

#define VT_CHECK(cond, msg)                                                      \
    do {                                                                         \
        if (!(cond))                                                             \
            throw std::runtime_error(std::string("vktrain: ") + (msg) + " (" __FILE__ ":" + \
                                     std::to_string(__LINE__) + ")");            \
    } while (0)

#define VT_VK(expr)                                                              \
    do {                                                                         \
        VkResult vt_r_ = (expr);                                                 \
        if (vt_r_ != VK_SUCCESS)                                                 \
            throw std::runtime_error(std::string("vktrain: Vulkan error ") +     \
                                     std::to_string(static_cast<int>(vt_r_)) +   \
                                     " at " __FILE__ ":" + std::to_string(__LINE__)); \
    } while (0)
