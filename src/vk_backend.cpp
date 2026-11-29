#include "vk_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>

#include "vktrain_shaders.h"

namespace vt {
namespace {

constexpr uint32_t kMaxBindings = 8;
constexpr uint32_t kPushConstantSize = 64;

size_t alignUp(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Prefer coherent + device-local + host-visible, i.e. the shared UMA heap.
int pickMemoryType(const VkPhysicalDeviceMemoryProperties& mp, bool& coherent, bool& uma) {
    int best = -1;
    int bestScore = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
        int score = 0;
        if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) score += 100;
        if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) score += 50;
        if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) score += 2;
        if (score > bestScore) {
            bestScore = score;
            best = static_cast<int>(i);
        }
    }
    if (best < 0) return -1;
    coherent = (mp.memoryTypes[best].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    uma = (mp.memoryTypes[best].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    return best;
}

const EmbeddedShader* findShader(const char* name) {
    for (size_t i = 0; i < kEmbeddedShaderCount; ++i) {
        if (std::strcmp(kEmbeddedShaders[i].name, name) == 0) return &kEmbeddedShaders[i];
    }
    return nullptr;
}

uint32_t groupsFor(i64 n, uint32_t local) {
    const i64 g = (n + local - 1) / local;
    return static_cast<uint32_t>(g < 1 ? 1 : g);
}

struct Pipeline {
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
};

class VulkanContext final : public Context {
public:
    explicit VulkanContext(const VulkanOptions& opt);
    ~VulkanContext() override;

    bool isVulkan() const override { return true; }
    std::string info() const override;

    Tensor alloc(Shape shape, DType dt) override;

    void fill(Tensor& t, float v) override;
    void copy(Tensor& dst, const Tensor& src) override;
    void add_inplace(Tensor& dst, const Tensor& src) override;
    void matmul(const Tensor& a, const Tensor& b, Tensor& c, bool ta, bool tb, bool acc) override;
    void bias_add(const Tensor& x, const Tensor& bias, Tensor& y) override;
    void bias_grad(const Tensor& dy, Tensor& db) override;
    void relu_fwd(const Tensor& x, Tensor& y) override;
    void relu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) override;
    void gelu_fwd(const Tensor& x, Tensor& y) override;
    void gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) override;
    void softmax_ce(const Tensor& logits, const Tensor& targets, Tensor& rowloss, Tensor& loss,
                    Tensor& dlogits, int batch, float invB) override;
    void adamw(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, const AdamCfg& cfg,
               int step) override;
    void cast(Tensor& dst, const Tensor& src) override;
    void attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out,
                       Tensor& lse, float scale, bool causal) override;
    void attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                       const Tensor& dout, const Tensor& lse, Tensor& dq, Tensor& dk,
                       Tensor& dv, float scale, bool causal) override;
    void transpose_bthd(const Tensor& src, Tensor& dst, bool to_bhtd) override;
    void kv_write(const Tensor& k, const Tensor& v, Tensor& kcache, Tensor& vcache,
                  int pos) override;
    void attention_decode(const Tensor& q, const Tensor& kcache, const Tensor& vcache,
                          Tensor& scores, Tensor& out, Tensor& lse, int len,
                          float scale) override;
    void layernorm_fwd(const Tensor& x, const Tensor& gamma, const Tensor& beta, Tensor& y,
                       Tensor& mean, Tensor& rstd, float eps) override;
    void layernorm_bwd(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                       const Tensor& mean, const Tensor& rstd, Tensor& dx) override;
    void layernorm_bwd_params(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                              const Tensor& mean, const Tensor& rstd, Tensor& dgamma,
                              Tensor& dbeta) override;
    void end() override { flush(); }

    size_t poolBytes() const override { return d_->pool->used; }
    size_t peakBytes() const override { return d_->pool->peak; }

private:
    std::shared_ptr<Device> d_;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool recording_ = false;
    std::unordered_map<std::string, VkDescriptorSetLayout> setLayouts_;
    std::unordered_map<std::string, Pipeline> pipelines_;

    void ensureCmd();
    void flush();
    uint32_t attnBr_ = 4, attnBc_ = 8;
    VkDescriptorSetLayout getSetLayout(uint32_t bindings);
    const Pipeline& getPipeline(const char* name, uint32_t bindings,
                                const uint32_t* specData = nullptr, uint32_t specCount = 0);
    void dispatch(const char* name, uint32_t bindings, const VkBuffer* bufs, const void* pc,
                  uint32_t pcSize, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                  const uint32_t* specData = nullptr, uint32_t specCount = 0);
    void dispatchTyped(const char* base, DType dt, uint32_t bindings, const VkBuffer* bufs,
                       const void* pc, uint32_t pcSize, uint32_t gx, uint32_t gy = 1,
                       uint32_t gz = 1, const uint32_t* specData = nullptr,
                       uint32_t specCount = 0);
    void dispatchReduction(const char* base, DType dt, uint32_t bindings, const VkBuffer* bufs,
                           const void* pc, uint32_t pcSize, uint32_t gx, uint32_t gy = 1,
                           uint32_t gz = 1);
};

}  // namespace

// ---------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------
Pool::~Pool() {
    for (auto& b : blocks) {
        if (b->mem != VK_NULL_HANDLE) vkFreeMemory(device, b->mem, nullptr);
    }
}

std::pair<Pool::Block*, size_t> Pool::allocate(size_t bytes, size_t align) {
    std::lock_guard<std::mutex> lk(mu);
    for (auto& b : blocks) {
        for (size_t i = 0; i < b->freeRanges.size(); ++i) {
            const Range r = b->freeRanges[i];
            const size_t off = alignUp(r.off, align);
            if (off + bytes > r.off + r.len) continue;
            b->freeRanges.erase(b->freeRanges.begin() + static_cast<long>(i));
            if (off > r.off) b->freeRanges.push_back({r.off, off - r.off});
            const size_t end = off + bytes;
            const size_t rend = r.off + r.len;
            if (end < rend) b->freeRanges.push_back({end, rend - end});
            std::sort(b->freeRanges.begin(), b->freeRanges.end(),
                      [](const Range& x, const Range& y) { return x.off < y.off; });
            used += bytes;
            peak = std::max(peak, used);
            return {b.get(), off};
        }
    }

    size_t blockBytes = std::max(blockSize, alignUp(bytes + align, 4096));
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = blockBytes;
    mai.memoryTypeIndex = typeIndex;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VT_VK(vkAllocateMemory(device, &mai, nullptr, &mem));

    auto b = std::make_unique<Block>();
    b->mem = mem;
    b->size = blockBytes;
    VT_VK(vkMapMemory(device, mem, 0, blockBytes, 0, reinterpret_cast<void**>(&b->map)));
    b->freeRanges.push_back({0, blockBytes});
    blocks.push_back(std::move(b));
    Block* bp = blocks.back().get();

    const size_t off = 0;
    bp->freeRanges.clear();
    bp->freeRanges.push_back({bytes, blockBytes - bytes});
    used += bytes;
    peak = std::max(peak, used);
    return {bp, off};
}

void Pool::release(Block* b, size_t off, size_t bytes) {
    if (!b) return;
    std::lock_guard<std::mutex> lk(mu);
    used -= bytes;
    b->freeRanges.push_back({off, bytes});
    std::sort(b->freeRanges.begin(), b->freeRanges.end(),
              [](const Range& x, const Range& y) { return x.off < y.off; });
    for (size_t i = 0; i + 1 < b->freeRanges.size();) {
        Range& a = b->freeRanges[i];
        const Range& c = b->freeRanges[i + 1];
        if (a.off + a.len == c.off) {
            a.len += c.len;
            b->freeRanges.erase(b->freeRanges.begin() + static_cast<long>(i + 1));
        } else {
            ++i;
        }
    }
}

void Pool::flushAll() {
    if (coherent) return;
    for (auto& b : blocks) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b->mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(device, 1, &r);
    }
}

void Pool::invalidateAll() {
    if (coherent) return;
    for (auto& b : blocks) {
        VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        r.memory = b->mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(device, 1, &r);
    }
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------
Device::~Device() {
    pool.reset();
    if (descPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descPool, nullptr);
    if (pipelineCache != VK_NULL_HANDLE) vkDestroyPipelineCache(device, pipelineCache, nullptr);
    if (cmdPool != VK_NULL_HANDLE) vkDestroyCommandPool(device, cmdPool, nullptr);
    if (device != VK_NULL_HANDLE) vkDestroyDevice(device, nullptr);
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
}

namespace {

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------
VulkanContext::VulkanContext(const VulkanOptions& opt) {
    d_ = std::make_shared<Device>();

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "vktrain";
    app.applicationVersion = 1;
    app.pEngineName = "vktrain";
    app.engineVersion = 1;
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VT_VK(vkCreateInstance(&ici, nullptr, &d_->instance));

    uint32_t count = 0;
    VT_VK(vkEnumeratePhysicalDevices(d_->instance, &count, nullptr));
    VT_CHECK(count > 0, "no Vulkan physical device found");
    std::vector<VkPhysicalDevice> phys(count);
    VT_VK(vkEnumeratePhysicalDevices(d_->instance, &count, phys.data()));

    int chosen = -1;
    int bestScore = -1;
    if (opt.deviceIndex >= 0) {
        VT_CHECK(static_cast<uint32_t>(opt.deviceIndex) < count, "deviceIndex out of range");
        chosen = opt.deviceIndex;
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(phys[i], &props);
            if (props.apiVersion < VK_API_VERSION_1_1) continue;
            if (props.limits.maxComputeWorkGroupInvocations < 256) continue;
            if (props.limits.maxComputeWorkGroupSize[0] < 16 ||
                props.limits.maxComputeWorkGroupSize[1] < 16)
                continue;
            if (props.limits.maxComputeSharedMemorySize < 16384) continue;

            uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qs(qn);
            vkGetPhysicalDeviceQueueFamilyProperties(phys[i], &qn, qs.data());
            bool compute = false;
            for (const auto& q : qs) compute |= (q.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            if (!compute) continue;

            VkPhysicalDeviceMemoryProperties mp;
            vkGetPhysicalDeviceMemoryProperties(phys[i], &mp);
            bool coh = false, uma = false;
            if (pickMemoryType(mp, coh, uma) < 0) continue;

            int score = uma ? 100 : 0;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 20;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score += 10;
            score += coh ? 30 : 0;
            if (score > bestScore) {
                bestScore = score;
                chosen = static_cast<int>(i);
            }
        }
    }
    VT_CHECK(chosen >= 0, "no suitable Vulkan compute device");
    d_->phys = phys[static_cast<size_t>(chosen)];
    vkGetPhysicalDeviceProperties(d_->phys, &d_->props);
    d_->apiVersion = d_->props.apiVersion;
    vkGetPhysicalDeviceMemoryProperties(d_->phys, &d_->memProps);

    VkPhysicalDeviceSubgroupProperties sgProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &sgProps;
    vkGetPhysicalDeviceProperties2(d_->phys, &props2);
    d_->subgroup = (sgProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                   (sgProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    d_->subgroupSize = sgProps.subgroupSize;

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d_->phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(d_->phys, &qn, qs.data());
    bool foundQueue = false;
    for (uint32_t i = 0; i < qn; ++i) {
        if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            d_->queueFamily = i;
            foundQueue = true;
            break;
        }
    }
    VT_CHECK(foundQueue, "no compute queue family");

    bool coherent = false, uma = false;
    const int memType = pickMemoryType(d_->memProps, coherent, uma);
    VT_CHECK(memType >= 0, "no host-visible memory type");

    d_->pool = std::make_unique<Pool>();
    // vkAllocateMemory needs the VkDevice; the pool device is filled in after creation.
    d_->pool->typeIndex = static_cast<uint32_t>(memType);
    d_->pool->coherent = coherent;
    d_->pool->uma = uma;
    d_->pool->blockSize = std::max<size_t>(4u << 10, opt.memoryBlockMB << 20);
    d_->pool->heapSize = d_->memProps.memoryHeaps[d_->memProps.memoryTypes[memType].heapIndex].size;

    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(d_->phys, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    vkEnumerateDeviceExtensionProperties(d_->phys, nullptr, &extCount, exts.data());
    bool hasPush = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) hasPush = true;
    }
    std::vector<const char*> extNames;
    if (hasPush) extNames.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

    VkPhysicalDevice16BitStorageFeatures storage16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features2.pNext = &storage16;
    vkGetPhysicalDeviceFeatures2(d_->phys, &features2);
    const bool hasFp16 = storage16.storageBuffer16BitAccess == VK_TRUE;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = d_->queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(extNames.size());
    dci.ppEnabledExtensionNames = extNames.data();
    VkPhysicalDevice16BitStorageFeatures enable16{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    enable16.storageBuffer16BitAccess = VK_TRUE;
    if (hasFp16) dci.pNext = &enable16;
    VT_VK(vkCreateDevice(d_->phys, &dci, nullptr, &d_->device));
    d_->fp16 = hasFp16;
    d_->pool->device = d_->device;

    if (hasPush && opt.enablePushDescriptors) {
        d_->cmdPush = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
            vkGetDeviceProcAddr(d_->device, "vkCmdPushDescriptorSetKHR"));
        d_->pushDescriptors = d_->cmdPush != nullptr;
    }

    vkGetDeviceQueue(d_->device, d_->queueFamily, 0, &d_->queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = d_->queueFamily;
    VT_VK(vkCreateCommandPool(d_->device, &cpci, nullptr, &d_->cmdPool));

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = d_->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VT_VK(vkAllocateCommandBuffers(d_->device, &cbai, &cmd_));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxBindings * 4096};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 4096;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    VT_VK(vkCreateDescriptorPool(d_->device, &dpci, nullptr, &d_->descPool));

    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    VT_VK(vkCreatePipelineCache(d_->device, &pcci, nullptr, &d_->pipelineCache));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VT_VK(vkCreateFence(d_->device, &fci, nullptr, &fence_));

    // Pick attention tiles from the device's shared-memory budget. The cap
    // (default 32 KiB) keeps occupancy reasonable on large-shared GPUs.
    {
        const size_t maxShared = d_->props.limits.maxComputeSharedMemorySize;
        // Keep shared usage at roughly half the device budget when possible so
        // at least two workgroups can be resident per CU.
        const size_t occupancyBudget = std::max<size_t>(16u << 10, maxShared / 2);
        const size_t budget =
            std::min<size_t>(maxShared > 1024 ? maxShared - 1024 : maxShared,
                             std::min<size_t>(opt.attentionSharedKB << 10, occupancyBudget));
        const auto sharedFor = [](uint32_t br, uint32_t bc) {
            const size_t stride = 132;
            const size_t fwd = 2 * bc * stride * 4 + br * stride * 4 + br * bc * 4 + 64;
            const size_t dq = 2 * bc * stride * 4 + 3 * br * stride * 4 + br * bc * 4 + 64;
            const size_t dkv = 2 * br * stride * 4 + 2 * bc * stride * 4 + 2 * br * bc * 4 + 64;
            return std::max(fwd, std::max(dq, dkv));
        };
        uint32_t bestBr = 1, bestBc = 4;
        size_t bestArea = 0;
        for (uint32_t bc : {32u, 16u, 8u, 4u}) {
            for (uint32_t br : {8u, 4u, 2u, 1u}) {
                if (br * bc <= bestArea) continue;
                if (sharedFor(br, bc) > budget) continue;
                bestArea = br * bc;
                bestBr = br;
                bestBc = bc;
            }
        }
        attnBr_ = bestBr;
        attnBc_ = bestBc;
    }

    if (opt.verbose) {
        std::printf("[vktrain] %s\n", info().c_str());
    }
}

VulkanContext::~VulkanContext() {
    if (!d_) return;
    try {
        flush();
    } catch (...) {
    }
    for (auto& kv : pipelines_) {
        vkDestroyPipeline(d_->device, kv.second.pipe, nullptr);
        vkDestroyPipelineLayout(d_->device, kv.second.layout, nullptr);
    }
    pipelines_.clear();
    for (auto& kv : setLayouts_) vkDestroyDescriptorSetLayout(d_->device, kv.second, nullptr);
    setLayouts_.clear();
    if (fence_ != VK_NULL_HANDLE) vkDestroyFence(d_->device, fence_, nullptr);
    if (cmd_ != VK_NULL_HANDLE && d_->cmdPool != VK_NULL_HANDLE)
        vkFreeCommandBuffers(d_->device, d_->cmdPool, 1, &cmd_);
    d_.reset();
}

std::string VulkanContext::info() const {
    char buf[512];
    const VkPhysicalDeviceProperties& p = d_->props;
    std::snprintf(buf, sizeof(buf),
                  "Vulkan %s | api %u.%u.%u | UMA %s | memType %u | heap %zu MiB | "
                  "pushdesc %s | pool %.1f/%.1f MiB",
                  p.deviceName, VK_VERSION_MAJOR(d_->apiVersion), VK_VERSION_MINOR(d_->apiVersion),
                  VK_VERSION_PATCH(d_->apiVersion), d_->pool->uma ? "yes" : "no",
                  d_->pool->typeIndex, static_cast<size_t>(d_->pool->heapSize >> 20),
                  d_->pushDescriptors ? "yes" : "no", d_->pool->used / 1048576.0,
                  d_->pool->peak / 1048576.0);
    std::snprintf(buf + std::strlen(buf), sizeof(buf) - std::strlen(buf),
                  " | attn %ux%u | sg %u", attnBr_, attnBc_, d_->subgroup ? d_->subgroupSize : 0u);
    return buf;
}

// ---------------------------------------------------------------------------
// Command recording
// ---------------------------------------------------------------------------
void VulkanContext::ensureCmd() {
    if (recording_) return;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VT_VK(vkBeginCommandBuffer(cmd_, &bi));
    recording_ = true;
}

void VulkanContext::flush() {
    if (!recording_) return;
    VT_VK(vkEndCommandBuffer(cmd_));
    recording_ = false;
    d_->pool->flushAll();

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    VT_VK(vkQueueSubmit(d_->queue, 1, &si, fence_));
    VT_VK(vkWaitForFences(d_->device, 1, &fence_, VK_TRUE, UINT64_MAX));
    VT_VK(vkResetFences(d_->device, 1, &fence_));
    VT_VK(vkResetCommandBuffer(cmd_, 0));
    VT_VK(vkResetDescriptorPool(d_->device, d_->descPool, 0));
    d_->pool->invalidateAll();
    keepalive_.clear();
}

VkDescriptorSetLayout VulkanContext::getSetLayout(uint32_t bindings) {
    const std::string key = std::to_string(bindings);
    auto it = setLayouts_.find(key);
    if (it != setLayouts_.end()) return it->second;

    VkDescriptorSetLayoutBinding b[kMaxBindings]{};
    for (uint32_t i = 0; i < bindings; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    if (d_->pushDescriptors) ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    ci.bindingCount = bindings;
    ci.pBindings = b;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VT_VK(vkCreateDescriptorSetLayout(d_->device, &ci, nullptr, &layout));
    setLayouts_[key] = layout;
    return layout;
}

const Pipeline& VulkanContext::getPipeline(const char* name, uint32_t bindings,
                                           const uint32_t* specData, uint32_t specCount) {
    std::string key = std::string(name) + "#" + std::to_string(bindings);
    for (uint32_t i = 0; i < specCount; ++i) key += "#" + std::to_string(specData[i]);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;

    const EmbeddedShader* sh = findShader(name);
    VT_CHECK(sh != nullptr, std::string("missing embedded shader: ") + name);

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sh->size;
    smi.pCode = reinterpret_cast<const uint32_t*>(sh->data);
    VkShaderModule module = VK_NULL_HANDLE;
    VT_VK(vkCreateShaderModule(d_->device, &smi, nullptr, &module));

    const VkDescriptorSetLayout setLayout = getSetLayout(bindings);
    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    range.offset = 0;
    range.size = kPushConstantSize;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VT_VK(vkCreatePipelineLayout(d_->device, &plci, nullptr, &layout));

    VkSpecializationMapEntry specEntries[2]{};
    VkSpecializationInfo specInfo{};
    if (specCount > 0) {
        VT_CHECK(specCount <= 2, "too many specialization constants");
        for (uint32_t i = 0; i < specCount; ++i) {
            specEntries[i].constantID = i;
            specEntries[i].offset = i * sizeof(uint32_t);
            specEntries[i].size = sizeof(uint32_t);
        }
        specInfo.mapEntryCount = specCount;
        specInfo.pMapEntries = specEntries;
        specInfo.dataSize = specCount * sizeof(uint32_t);
        specInfo.pData = specData;
    }

    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = (specCount > 0) ? &specInfo : nullptr;
    ci.layout = layout;

    Pipeline p;
    p.layout = layout;
    p.setLayout = setLayout;
    VT_VK(vkCreateComputePipelines(d_->device, d_->pipelineCache, 1, &ci, nullptr, &p.pipe));
    vkDestroyShaderModule(d_->device, module, nullptr);

    return pipelines_.emplace(key, p).first->second;
}

void VulkanContext::dispatchReduction(const char* base, DType dt, uint32_t bindings,
                                      const VkBuffer* bufs, const void* pc, uint32_t pcSize,
                                      uint32_t gx, uint32_t gy, uint32_t gz) {
    std::string name = base;
    if (d_->subgroup) name += "_sg";
    if (dt == DType::F16) name += "_f16";
    dispatch(name.c_str(), bindings, bufs, pc, pcSize, gx, gy, gz);
}

void VulkanContext::dispatchTyped(const char* base, DType dt, uint32_t bindings,
                                  const VkBuffer* bufs, const void* pc, uint32_t pcSize,
                                  uint32_t gx, uint32_t gy, uint32_t gz,
                                  const uint32_t* specData, uint32_t specCount) {
    std::string name = base;
    if (dt == DType::F16) name += "_f16";
    dispatch(name.c_str(), bindings, bufs, pc, pcSize, gx, gy, gz, specData, specCount);
}

void VulkanContext::dispatch(const char* name, uint32_t bindings, const VkBuffer* bufs,
                             const void* pc, uint32_t pcSize, uint32_t gx, uint32_t gy,
                             uint32_t gz, const uint32_t* specData, uint32_t specCount) {
    VT_CHECK(bindings <= kMaxBindings, "too many bindings");
    ensureCmd();
    const Pipeline& p = getPipeline(name, bindings, specData, specCount);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);

    VkDescriptorBufferInfo infos[kMaxBindings]{};
    VkWriteDescriptorSet writes[kMaxBindings]{};
    for (uint32_t i = 0; i < bindings; ++i) {
        infos[i].buffer = bufs[i];
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }

    if (d_->pushDescriptors) {
        d_->cmdPush(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, bindings, writes);
    } else {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = d_->descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &p.setLayout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VT_VK(vkAllocateDescriptorSets(d_->device, &ai, &set));
        for (uint32_t i = 0; i < bindings; ++i) writes[i].dstSet = set;
        vkUpdateDescriptorSets(d_->device, bindings, writes, 0, nullptr);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0,
                                nullptr);
    }

    vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pc);
    vkCmdDispatch(cmd_, gx, gy, gz);

    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0,
                         nullptr);
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------
Tensor VulkanContext::alloc(Shape shape, DType dt) {
    VT_CHECK(dt != DType::F16 || d_->fp16, "fp16 storage is not supported by this device");
    const size_t bytes = std::max<size_t>(shape.numel() * dtypeSize(dt), 16);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buf = VK_NULL_HANDLE;
    VT_VK(vkCreateBuffer(d_->device, &bci, nullptr, &buf));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d_->device, buf, &req);
    const size_t align = std::max<size_t>(req.alignment, 256);
    auto [block, off] = d_->pool->allocate(static_cast<size_t>(req.size), align);
    VT_VK(vkBindBufferMemory(d_->device, buf, block->mem, off));

    auto st = std::make_shared<Storage>();
    st->dev = d_;
    st->host = block->map + off;
    st->bytes = bytes;
    st->allocSize = static_cast<size_t>(req.size);
    st->buffer = buf;
    st->block = block;
    st->poolOffset = off;

    Tensor t;
    t.s = std::move(st);
    t.shape = std::move(shape);
    t.dtype = dt;
    return t;
}

// ---------------------------------------------------------------------------
// Ops
// ---------------------------------------------------------------------------
void VulkanContext::fill(Tensor& t, float v) {
    struct PC {
        uint32_t n;
        float v;
    } pc{static_cast<uint32_t>(t.numel()), v};
    VkBuffer b = t.s->buffer;
    dispatchTyped("fill", t.dtype, 1, &b, &pc, sizeof(pc), groupsFor(t.numel(), 256));
}

void VulkanContext::copy(Tensor& dst, const Tensor& src) {
    VT_CHECK(dst.numel() == src.numel(), "copy: size mismatch");
    VT_CHECK(dst.dtype == src.dtype, "copy: dtype mismatch");
    struct PC {
        uint32_t n;
    } pc{static_cast<uint32_t>(dst.numel())};
    VkBuffer b[2] = {dst.s->buffer, src.s->buffer};
    dispatchTyped("copy", dst.dtype, 2, b, &pc, sizeof(pc), groupsFor(dst.numel(), 256));
}

void VulkanContext::add_inplace(Tensor& dst, const Tensor& src) {
    VT_CHECK(dst.numel() == src.numel(), "add: size mismatch");
    VT_CHECK(dst.dtype == src.dtype, "add: dtype mismatch");
    struct PC {
        uint32_t n;
    } pc{static_cast<uint32_t>(dst.numel())};
    VkBuffer b[2] = {dst.s->buffer, src.s->buffer};
    dispatchTyped("add", dst.dtype, 2, b, &pc, sizeof(pc), groupsFor(dst.numel(), 256));
}

void VulkanContext::matmul(const Tensor& a, const Tensor& b, Tensor& c, bool ta, bool tb,
                           bool acc) {
    VT_CHECK(a.dtype == b.dtype && b.dtype == c.dtype, "matmul: dtype mismatch");
    const uint32_t M = static_cast<uint32_t>(c.shape[0]);
    const uint32_t N = static_cast<uint32_t>(c.shape[1]);
    const uint32_t K = static_cast<uint32_t>(ta ? a.shape[0] : a.shape[1]);
    struct PC {
        uint32_t M, N, K, lda, ldb, ldc, ta, tb, acc;
    } pc;
    pc.M = M;
    pc.N = N;
    pc.K = K;
    pc.lda = static_cast<uint32_t>(a.shape[1]);
    pc.ldb = static_cast<uint32_t>(b.shape[1]);
    pc.ldc = static_cast<uint32_t>(c.shape[1]);
    pc.ta = ta ? 1u : 0u;
    pc.tb = tb ? 1u : 0u;
    pc.acc = acc ? 1u : 0u;
    VkBuffer bufs[3] = {a.s->buffer, b.s->buffer, c.s->buffer};
    dispatchTyped("matmul", a.dtype, 3, bufs, &pc, sizeof(pc), (M + 63) / 64, (N + 63) / 64, 1);
}

void VulkanContext::bias_add(const Tensor& x, const Tensor& bias, Tensor& y) {
    VT_CHECK(x.dtype == bias.dtype && bias.dtype == y.dtype, "bias_add: dtype mismatch");
    struct PC {
        uint32_t n, N;
    } pc{static_cast<uint32_t>(x.numel()), static_cast<uint32_t>(bias.numel())};
    VkBuffer b[3] = {x.s->buffer, bias.s->buffer, y.s->buffer};
    dispatchTyped("bias_add", x.dtype, 3, b, &pc, sizeof(pc), groupsFor(x.numel(), 256));
}

void VulkanContext::bias_grad(const Tensor& dy, Tensor& db) {
    VT_CHECK(dy.dtype == db.dtype, "bias_grad: dtype mismatch");
    const uint32_t N = static_cast<uint32_t>(db.numel());
    struct PC {
        uint32_t N;
        uint32_t rows;
    } pc{N, static_cast<uint32_t>(dy.numel() / N)};
    VkBuffer b[2] = {dy.s->buffer, db.s->buffer};
    dispatchTyped("bias_grad", dy.dtype, 2, b, &pc, sizeof(pc), groupsFor(db.numel(), 256));
}

void VulkanContext::relu_fwd(const Tensor& x, Tensor& y) {
    struct PC {
        uint32_t n;
    } pc{static_cast<uint32_t>(x.numel())};
    VkBuffer b[2] = {x.s->buffer, y.s->buffer};
    dispatchTyped("relu", x.dtype, 2, b, &pc, sizeof(pc), groupsFor(x.numel(), 256));
}

void VulkanContext::relu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) {
    struct PC {
        uint32_t n, acc;
    } pc{static_cast<uint32_t>(x.numel()), acc ? 1u : 0u};
    VkBuffer b[3] = {x.s->buffer, dy.s->buffer, dx.s->buffer};
    dispatchTyped("relu_bwd", x.dtype, 3, b, &pc, sizeof(pc), groupsFor(x.numel(), 256));
}

void VulkanContext::gelu_fwd(const Tensor& x, Tensor& y) {
    struct PC {
        uint32_t n;
    } pc{static_cast<uint32_t>(x.numel())};
    VkBuffer b[2] = {x.s->buffer, y.s->buffer};
    dispatchTyped("gelu", x.dtype, 2, b, &pc, sizeof(pc), groupsFor(x.numel(), 256));
}

void VulkanContext::gelu_bwd(const Tensor& x, const Tensor& dy, Tensor& dx, bool acc) {
    struct PC {
        uint32_t n, acc;
    } pc{static_cast<uint32_t>(x.numel()), acc ? 1u : 0u};
    VkBuffer b[3] = {x.s->buffer, dy.s->buffer, dx.s->buffer};
    dispatchTyped("gelu_bwd", x.dtype, 3, b, &pc, sizeof(pc), groupsFor(x.numel(), 256));
}

void VulkanContext::softmax_ce(const Tensor& logits, const Tensor& targets, Tensor& rowloss,
                               Tensor& loss, Tensor& dlogits, int batch, float invB) {
    VT_CHECK(logits.dtype == DType::F32 && dlogits.dtype == DType::F32,
             "softmax_ce: logits must be f32 (cast first)");
    struct PC {
        uint32_t B;
        uint32_t V;
        float invB;
    } pc{static_cast<uint32_t>(batch), static_cast<uint32_t>(logits.shape[1]), invB};
    VkBuffer b[4] = {logits.s->buffer, targets.s->buffer, dlogits.s->buffer, rowloss.s->buffer};
    dispatchReduction("softmax_ce", DType::F32, 4, b, &pc, sizeof(pc), pc.B, 1, 1);

    struct RPC {
        uint32_t n;
        float scale;
    } rpc{static_cast<uint32_t>(batch), invB};
    VkBuffer rb[2] = {rowloss.s->buffer, loss.s->buffer};
    dispatchReduction("reduce_sum", DType::F32, 2, rb, &rpc, sizeof(rpc), 1);
}

void VulkanContext::adamw(Tensor& p, const Tensor& g, Tensor& m, Tensor& v, const AdamCfg& cfg,
                          int step) {
    VT_CHECK(p.dtype == g.dtype, "adamw: param/grad dtype mismatch");
    VT_CHECK(m.dtype == DType::F32 && v.dtype == DType::F32, "adamw: moments must be f32");
    struct PC {
        uint32_t n;
        float lr, b1, b2, eps, wd, bc1, bc2;
    } pc;
    pc.n = static_cast<uint32_t>(p.numel());
    pc.lr = cfg.lr;
    pc.b1 = cfg.beta1;
    pc.b2 = cfg.beta2;
    pc.eps = cfg.eps;
    pc.wd = cfg.wd;
    pc.bc1 = 1.0f - std::pow(cfg.beta1, static_cast<float>(step));
    pc.bc2 = 1.0f - std::pow(cfg.beta2, static_cast<float>(step));
    VkBuffer b[4] = {p.s->buffer, g.s->buffer, m.s->buffer, v.s->buffer};
    dispatchTyped("adamw", p.dtype, 4, b, &pc, sizeof(pc), groupsFor(p.numel(), 256));
}

void VulkanContext::cast(Tensor& dst, const Tensor& src) {
    VT_CHECK(dst.numel() == src.numel(), "cast: size mismatch");
    struct PC {
        uint32_t n;
    } pc{static_cast<uint32_t>(dst.numel())};
    VkBuffer b[2] = {src.s->buffer, dst.s->buffer};
    if (src.dtype == DType::F32 && dst.dtype == DType::F16) {
        dispatch("cast_f32_to_f16", 2, b, &pc, sizeof(pc), groupsFor(dst.numel(), 256));
    } else if (src.dtype == DType::F16 && dst.dtype == DType::F32) {
        dispatch("cast_f16_to_f32", 2, b, &pc, sizeof(pc), groupsFor(dst.numel(), 256));
    } else {
        VT_CHECK(src.dtype == dst.dtype, "cast: unsupported dtype pair");
        copy(dst, src);
    }
}

void VulkanContext::attention_fwd(const Tensor& q, const Tensor& k, const Tensor& v,
                                  Tensor& out, Tensor& lse, float scale, bool causal) {
    VT_CHECK(q.shape.rank() == 4 && k.shape.rank() == 4 && v.shape.rank() == 4,
             "attention: expected [B,H,T,D] tensors");
    const i64 B = q.shape[0], H = q.shape[1], T = q.shape[2], D = q.shape[3];
    const i64 S = k.shape[2];
    VT_CHECK(k.shape[0] == B && k.shape[1] == H && v.shape[0] == B && v.shape[1] == H,
             "attention: batch/head mismatch");
    VT_CHECK(v.shape[2] == S && k.shape[3] == D && v.shape[3] == D, "attention: shape mismatch");
    VT_CHECK(D >= 1 && D <= 128, "attention: head dim must be in 1..128");
    VT_CHECK(q.dtype == k.dtype && k.dtype == v.dtype && out.dtype == q.dtype,
             "attention: dtype mismatch");
    VT_CHECK(lse.dtype == DType::F32 && lse.numel() == B * H * T, "attention: bad lse buffer");

    struct PC {
        uint32_t T, S, D, causal;
        float scale;
    } pc{static_cast<uint32_t>(T), static_cast<uint32_t>(S), static_cast<uint32_t>(D),
         causal ? 1u : 0u, scale};
    VkBuffer b[5] = {q.s->buffer, k.s->buffer, v.s->buffer, out.s->buffer, lse.s->buffer};
    const uint32_t spec[2] = {attnBr_, attnBc_};
    const uint32_t qblocks = static_cast<uint32_t>((T + attnBr_ - 1) / attnBr_);
    dispatchTyped("attention_fwd", q.dtype, 5, b, &pc, sizeof(pc),
                  static_cast<uint32_t>(B * H) * qblocks, 1, 1, spec, 2);
}

void VulkanContext::attention_bwd(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& out, const Tensor& dout, const Tensor& lse,
                                  Tensor& dq, Tensor& dk, Tensor& dv, float scale, bool causal) {
    const i64 B = q.shape[0], H = q.shape[1], T = q.shape[2], D = q.shape[3];
    const i64 S = k.shape[2];
    VT_CHECK(D >= 1 && D <= 128, "attention: head dim must be in 1..128");
    VT_CHECK(dout.dtype == q.dtype && dq.dtype == q.dtype && dk.dtype == q.dtype &&
                 dv.dtype == q.dtype,
             "attention: dtype mismatch");

    const uint32_t rows = static_cast<uint32_t>(B * H * T);
    const uint32_t spec[2] = {attnBr_, attnBc_};
    const uint32_t qblocks = static_cast<uint32_t>((T + attnBr_ - 1) / attnBr_);
    const uint32_t sblocks = static_cast<uint32_t>((S + attnBc_ - 1) / attnBc_);
    Tensor delta = alloc({B * H * T}, DType::F32);
    keep(delta);

    {
        struct PC {
            uint32_t D;
        } pc{static_cast<uint32_t>(D)};
        VkBuffer b[3] = {dout.s->buffer, out.s->buffer, delta.s->buffer};
        dispatchReduction("attention_rowdot", q.dtype, 3, b, &pc, sizeof(pc), rows);
    }
    struct PC {
        uint32_t T, S, D, causal;
        float scale;
    } pc{static_cast<uint32_t>(T), static_cast<uint32_t>(S), static_cast<uint32_t>(D),
         causal ? 1u : 0u, scale};
    {
        VkBuffer b[7] = {q.s->buffer,   k.s->buffer,     v.s->buffer, dout.s->buffer,
                         lse.s->buffer, delta.s->buffer, dq.s->buffer};
        dispatchTyped("attention_bwd_dq", q.dtype, 7, b, &pc, sizeof(pc),
                      static_cast<uint32_t>(B * H) * qblocks, 1, 1, spec, 2);
    }
    {
        VkBuffer b[8] = {q.s->buffer,   k.s->buffer,     v.s->buffer,   dout.s->buffer,
                         lse.s->buffer, delta.s->buffer, dk.s->buffer, dv.s->buffer};
        dispatchTyped("attention_bwd_dkv", q.dtype, 8, b, &pc, sizeof(pc),
                      static_cast<uint32_t>(B * H) * sblocks, 1, 1, spec, 2);
    }
}

void VulkanContext::transpose_bthd(const Tensor& src, Tensor& dst, bool to_bhtd) {
    VT_CHECK(src.dtype == dst.dtype, "transpose_bthd: dtype mismatch");
    i64 B = 0, T = 0, H = 0, D = 0;
    if (to_bhtd) {
        VT_CHECK(src.shape.rank() == 4 && dst.shape.rank() == 4, "transpose_bthd: rank");
        B = src.shape[0];
        T = src.shape[1];
        H = src.shape[2];
        D = src.shape[3];
        VT_CHECK(dst.shape[0] == B && dst.shape[1] == H && dst.shape[2] == T &&
                     dst.shape[3] == D,
                 "transpose_bthd: dst shape");
    } else {
        VT_CHECK(src.shape.rank() == 4 && dst.shape.rank() == 4, "transpose_bthd: rank");
        B = src.shape[0];
        H = src.shape[1];
        T = src.shape[2];
        D = src.shape[3];
        VT_CHECK(dst.shape[0] == B && dst.shape[1] == T && dst.shape[2] == H &&
                     dst.shape[3] == D,
                 "transpose_bthd: dst shape");
    }
    struct PC {
        uint32_t T;
        uint32_t H;
        uint32_t D;
        uint32_t dir;
    } pc{static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(D),
         to_bhtd ? 0u : 1u};
    VkBuffer b[2] = {src.s->buffer, dst.s->buffer};
    dispatchTyped("transpose_bthd", src.dtype, 2, b, &pc, sizeof(pc),
                  static_cast<uint32_t>((D + 127) / 128), static_cast<uint32_t>(T),
                  static_cast<uint32_t>(B * H));
}

void VulkanContext::kv_write(const Tensor& k, const Tensor& v, Tensor& kcache, Tensor& vcache,
                             int pos) {
    VT_CHECK(k.shape.rank() == 4 && kcache.shape.rank() == 4, "kv_write: rank");
    const i64 B = k.shape[0], H = k.shape[1], S = k.shape[2], D = k.shape[3];
    const i64 cap = kcache.shape[2];
    VT_CHECK(k.dtype == v.dtype && k.dtype == kcache.dtype && kcache.dtype == vcache.dtype,
             "kv_write: dtype mismatch");
    VT_CHECK(pos >= 0 && pos + S <= cap, "kv_write: cache overflow");
    struct PC {
        uint32_t S, D, CAP, POS, total;
    } pc{static_cast<uint32_t>(S), static_cast<uint32_t>(D), static_cast<uint32_t>(cap),
         static_cast<uint32_t>(pos), static_cast<uint32_t>(B * H * S * D)};
    VkBuffer b[4] = {k.s->buffer, v.s->buffer, kcache.s->buffer, vcache.s->buffer};
    dispatchTyped("kv_write", k.dtype, 4, b, &pc, sizeof(pc),
                  (pc.total + 255u) / 256u);
}

void VulkanContext::attention_decode(const Tensor& q, const Tensor& kcache, const Tensor& vcache,
                                     Tensor& scores, Tensor& out, Tensor& lse, int len,
                                     float scale) {
    VT_CHECK(q.shape.rank() == 4 && q.shape[2] == 1, "attention_decode: q must be [B,H,1,D]");
    const i64 B = q.shape[0], H = q.shape[1], D = q.shape[3];
    const i64 cap = kcache.shape[2];
    VT_CHECK(len >= 1 && len <= cap, "attention_decode: bad len");
    VT_CHECK(q.dtype == kcache.dtype && kcache.dtype == vcache.dtype && vcache.dtype == out.dtype,
             "attention_decode: dtype mismatch");
    VT_CHECK(scores.dtype == DType::F32 && lse.dtype == DType::F32,
             "attention_decode: scores/lse must be f32");

    struct SPC {
        uint32_t LEN, CAP, D;
        float scale;
        uint32_t total;
    } spc{static_cast<uint32_t>(len), static_cast<uint32_t>(cap),
          static_cast<uint32_t>(D), scale, static_cast<uint32_t>(B * H * len)};
    VkBuffer sb[3] = {q.s->buffer, kcache.s->buffer, scores.s->buffer};
    dispatchTyped("attn_decode_scores", q.dtype, 3, sb, &spc, sizeof(spc),
                  (spc.total + 255u) / 256u);

    struct APC {
        uint32_t LEN, CAP, D;
    } apc{static_cast<uint32_t>(len), static_cast<uint32_t>(cap), static_cast<uint32_t>(D)};
    VkBuffer ab[4] = {vcache.s->buffer, scores.s->buffer, out.s->buffer, lse.s->buffer};
    dispatchReduction("attn_decode_av", q.dtype, 4, ab, &apc, sizeof(apc),
                      static_cast<uint32_t>(B * H));
}

void VulkanContext::layernorm_fwd(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                                  Tensor& y, Tensor& mean, Tensor& rstd, float eps) {
    VT_CHECK(x.dtype == gamma.dtype && gamma.dtype == beta.dtype && beta.dtype == y.dtype,
             "layernorm: dtype mismatch");
    const i64 N = x.shape[x.shape.rank() - 1];
    const i64 rows = x.numel() / N;
    struct PC {
        uint32_t N;
        float eps;
    } pc{static_cast<uint32_t>(N), eps};
    VkBuffer b[6] = {x.s->buffer,     gamma.s->buffer, beta.s->buffer,
                     y.s->buffer,     mean.s->buffer,  rstd.s->buffer};
    dispatchReduction("layernorm", x.dtype, 6, b, &pc, sizeof(pc), static_cast<uint32_t>(rows));
}

void VulkanContext::layernorm_bwd(const Tensor& x, const Tensor& dy, const Tensor& gamma,
                                  const Tensor& mean, const Tensor& rstd, Tensor& dx) {
    const i64 N = x.shape[x.shape.rank() - 1];
    const i64 rows = x.numel() / N;
    struct PC {
        uint32_t N;
    } pc{static_cast<uint32_t>(N)};
    VkBuffer b[6] = {x.s->buffer,   dy.s->buffer,    gamma.s->buffer,
                     mean.s->buffer, rstd.s->buffer, dx.s->buffer};
    dispatchReduction("layernorm_bwd", x.dtype, 6, b, &pc, sizeof(pc),
                      static_cast<uint32_t>(rows));
}

void VulkanContext::layernorm_bwd_params(const Tensor& x, const Tensor& dy,
                                         const Tensor& gamma, const Tensor& mean,
                                         const Tensor& rstd, Tensor& dgamma, Tensor& dbeta) {
    const i64 N = x.shape[x.shape.rank() - 1];
    const i64 rows = x.numel() / N;
    struct PC {
        uint32_t N;
        uint32_t rows;
    } pc{static_cast<uint32_t>(N), static_cast<uint32_t>(rows)};
    VkBuffer b[7] = {x.s->buffer,     dy.s->buffer, gamma.s->buffer, mean.s->buffer,
                     rstd.s->buffer,  dgamma.s->buffer, dbeta.s->buffer};
    dispatchTyped("layernorm_bwd_params", x.dtype, 7, b, &pc, sizeof(pc),
                  static_cast<uint32_t>((N + 255) / 256));
}

}  // namespace

std::unique_ptr<Context> Context::createVulkan(const VulkanOptions& opt) {
    return std::unique_ptr<Context>(new VulkanContext(opt));
}

}  // namespace vt
