/* Copyright 2026 Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/config.hpp"

#include <cstddef>

namespace alpaka::core
{
    /** Returns the minimum offset between two objects to avoid false sharing.
     *
     * Objects that are written by different threads should be at least this far apart, so that they do not share a
     * cache line. The intent is the same as std::hardware_destructive_interference_size; however -Winterference-size
     * warns about its use in header files as potentially ABI breaking, because its value may depend on the compiler
     * and on its options.
     * The value is fixed for each CPU architecture: the largest cache line size of the CPUs of that
     * architecture, as the line size is a property of the CPU that runs the program, and cannot be known at
     * compile time.
     *
     * @return The minimum offset between two objects to avoid false sharing, in bytes.
     */
    consteval std::size_t getDestructiveInterferenceSize()
    {
#if ALPAKA_ARCH_X86
        // x86: 64 bytes on all current Intel and AMD CPUs, see the Intel 64 and IA-32 Architectures Optimization
        // Reference Manual, and the AMD Software Optimization Guide of each processor family.
        return 64u;
#elif ALPAKA_ARCH_ARM
        // ARM: 64 bytes on most CPUs (Arm Cortex and Neoverse, Ampere), 256 bytes on the Fujitsu A64FX, see the
        // A64FX Microarchitecture Manual (https://github.com/fujitsu/A64FX).
        return 256u;
#elif ALPAKA_ARCH_RISCV
        // RISC-V: 64 bytes. The RVA22 and RVA23 profiles require the Zic64b extension: 64-byte cache blocks,
        // naturally aligned (https://docs.riscv.org/reference/rva23/rva23-profiles.html).
        return 64u;
#else
        // Other architectures: 64 bytes is the most common size.
        return 64u;
#endif
    }

    /** Returns the maximum size of contiguous memory to promote true sharing.
     *
     * Objects that are used together by the same thread should fit in this size, so that they share a cache line.
     * The intent is the same as std::hardware_constructive_interference_size; however -Winterference-size warns about
     * its use in header files as potentially ABI breaking, because its value may depend on the compiler and on its
     * options.
     * The value is fixed for each CPU architecture: the smallest cache line size of the CPUs of that
     * architecture, as the line size is a property of the CPU that runs the program, and cannot be known at
     * compile time.
     *
     * @return The maximum size of contiguous memory to promote true sharing, in bytes.
     */
    consteval std::size_t getConstructiveInterferenceSize()
    {
#if ALPAKA_ARCH_X86
        // x86: 64 bytes on all current Intel and AMD CPUs, see the Intel 64 and IA-32 Architectures Optimization
        // Reference Manual, and the AMD Software Optimization Guide of each processor family.
        return 64u;
#elif ALPAKA_ARCH_ARM
        // ARM: 64 bytes, the smallest cache line size of the current CPUs (Arm Cortex and Neoverse, Ampere), see
        // the Technical Reference Manual of each core.
        return 64u;
#elif ALPAKA_ARCH_RISCV
        // RISC-V: 64 bytes. The RVA22 and RVA23 profiles require the Zic64b extension: 64-byte cache blocks,
        // naturally aligned (https://docs.riscv.org/reference/rva23/rva23-profiles.html).
        return 64u;
#else
        // Other architectures: 64 bytes is the most common size.
        return 64u;
#endif
    }
} // namespace alpaka::core
