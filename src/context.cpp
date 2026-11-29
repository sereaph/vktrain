#include "vk_internal.h"

#include <cstdlib>
#include <cstring>
#include <string>

namespace vt {

uint16_t f32_to_f16(float v) {
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;

    if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (exp > 142u) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
    if (exp < 113u) {                                              // subnormal / zero
        if (exp < 103u) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = 126u - exp;
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t e = exp - 112u;
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) {
            m = 0;
            if (e + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
            return static_cast<uint16_t>(sign | ((e + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (e << 10) | m);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m != 0) {
            int k = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++k;
            }
            bits = sign | (static_cast<uint32_t>(113 - k) << 23) | ((m & 0x3ffu) << 13);
        } else {
            bits = sign;
        }
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e - 15u + 127u) << 23) | (m << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::string Shape::str() const {
    std::string s = "(";
    for (size_t i = 0; i < d.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(d[i]);
    }
    s += ")";
    return s;
}

Storage::~Storage() {
    if (dev) {
        if (buffer != VK_NULL_HANDLE) vkDestroyBuffer(dev->device, buffer, nullptr);
        if (block && dev->pool) {
            dev->pool->release(static_cast<Pool::Block*>(block), poolOffset, allocSize);
        }
    } else if (host) {
        std::free(host);
    }
}

}  // namespace vt
