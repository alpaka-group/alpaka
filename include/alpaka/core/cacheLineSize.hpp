/* Copyright 2026 Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/config.hpp"

#include <cstddef>

namespace alpaka::core
{
    /** The size of a cache line, used to keep objects that are written by different threads from sharing one.
     *
     * The intent is the same as std::hardware_destructive_interference_size: keep objects on different cache lines.
     * However -Winterference-size warns about its use in header files as potentially ABI breaking.
     * Here we use a fixed value for each CPU architecture, that does not depend on the compiler or on its options.
     */
#if ALPAKA_ARCH_X86
    // x86: 64 bytes on all current Intel and AMD CPUs.
    inline constexpr std::size_t kCacheLineSize = 64u;
#elif ALPAKA_ARCH_PPC
    // POWER: 128 bytes on POWER7 and later.
    inline constexpr std::size_t kCacheLineSize = 128u;
#elif ALPAKA_ARCH_ARM && defined(__APPLE__)
    // ARM, Apple silicon: 128 bytes.
    inline constexpr std::size_t kCacheLineSize = 128u;
#elif ALPAKA_ARCH_ARM
    // ARM: 64 bytes on most CPUs (Arm Cortex and Neoverse, Ampere); a few use larger ones (256 bytes on A64FX).
    inline constexpr std::size_t kCacheLineSize = 64u;
#elif ALPAKA_ARCH_RISCV
    // RISC-V: 64 bytes on the current CPUs; it is also the block size of the cache-block extensions on most of them.
    inline constexpr std::size_t kCacheLineSize = 64u;
#else
    // Other architectures: 64 bytes is the most common size.
    inline constexpr std::size_t kCacheLineSize = 64u;
#endif
} // namespace alpaka::core
