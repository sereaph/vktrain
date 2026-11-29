#pragma once

#include <vulkan/vulkan.h>

#include <memory>
#include <mutex>
#include <vector>

#include "vktrain/vktrain.h"

namespace vt {

// Suballocating memory pool. On UMA every block is host-visible and
// persistently mapped, so a pool offset maps directly to a CPU pointer.
struct Pool {
    struct Range {
        size_t off = 0;
        size_t len = 0;
    };
    struct Block {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        size_t size = 0;
        uint8_t* map = nullptr;
        std::vector<Range> freeRanges;
    };

    VkDevice device = VK_NULL_HANDLE;
    uint32_t typeIndex = 0;
    bool coherent = true;
    bool uma = false;
    size_t blockSize = 16u << 20;
    size_t heapSize = 0;
    std::vector<std::unique_ptr<Block>> blocks;
    size_t used = 0;
    size_t peak = 0;
    std::mutex mu;

    Pool() = default;
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    std::pair<Block*, size_t> allocate(size_t bytes, size_t align);
    void release(Block* b, size_t off, size_t bytes);
    void flushAll();
    void invalidateAll();
};

struct Device {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};
    std::unique_ptr<Pool> pool;
    bool pushDescriptors = false;
    bool fp16 = false;  // storageBuffer16BitAccess enabled
    bool subgroup = false;  // subgroup arithmetic available in compute
    uint32_t subgroupSize = 0;
    PFN_vkCmdPushDescriptorSetKHR cmdPush = nullptr;
    VkPhysicalDeviceProperties props{};
    uint32_t apiVersion = 0;

    ~Device();
};

}  // namespace vt
