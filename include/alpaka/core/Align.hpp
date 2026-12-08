/* Copyright 2026 Benjamin Worpitz, René Widera, Bernhard Manfred Gruber, Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Config.hpp"

#include <cstddef>
#include <type_traits>

namespace alpaka::core
{
    //! Returns the minimum offset between two objects to avoid false sharing.
    //!
    //! Objects that are written by different threads should be at least this far apart, so that they do not share a
    //! cache line. The intent is the same as std::hardware_destructive_interference_size; however -Winterference-size
    //! warns about its use in header files as potentially ABI breaking, because its value may depend on the compiler
    //! and on its options.
    //! The value is fixed for each CPU architecture: the largest cache line size of the CPUs of that
    //! architecture, as the line size is a property of the CPU that runs the program, and cannot be known at
    //! compile time.
    //!
    //! \return The minimum offset between two objects to avoid false sharing, in bytes.
    constexpr auto getDestructiveInterferenceSize() -> std::size_t
    {
#if ALPAKA_ARCH_X86
        // x86: 64 bytes on all current Intel and AMD CPUs, see the Intel 64 and IA-32 Architectures Optimization
        // Reference Manual, and the AMD Software Optimization Guide of each processor family.
        return 64u;
#elif ALPAKA_ARCH_PPC
        // POWER: 128 bytes on POWER7 and later, see the user manual of each processor (e.g. the POWER9 Processor
        // User's Manual).
        return 128u;
#elif ALPAKA_ARCH_ARM && defined(__APPLE__)
        // ARM, Apple silicon: 128 bytes, as reported by macOS (sysctl hw.cachelinesize) on the Apple M1.
        return 128u;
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

    //! Returns the maximum size of contiguous memory to promote true sharing.
    //!
    //! Objects that are used together by the same thread should fit in this size, so that they share a cache line.
    //! The intent is the same as std::hardware_constructive_interference_size; however -Winterference-size warns about
    //! its use in header files as potentially ABI breaking, because its value may depend on the compiler and on its
    //! options.
    //! The value is fixed for each CPU architecture: the smallest cache line size of the CPUs of that
    //! architecture, as the line size is a property of the CPU that runs the program, and cannot be known at
    //! compile time.
    //!
    //! \return The maximum size of contiguous memory to promote true sharing, in bytes.
    constexpr auto getConstructiveInterferenceSize() -> std::size_t
    {
#if ALPAKA_ARCH_X86
        // x86: 64 bytes on all current Intel and AMD CPUs, see the Intel 64 and IA-32 Architectures Optimization
        // Reference Manual, and the AMD Software Optimization Guide of each processor family.
        return 64u;
#elif ALPAKA_ARCH_PPC
        // POWER: 128 bytes on POWER7 and later, see the user manual of each processor (e.g. the POWER9 Processor
        // User's Manual).
        return 128u;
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

    //! Rounds to the next higher power of two (if not already power of two).
    // Adapted from llvm/ADT/SmallPtrSet.h
    template<std::size_t N>
    struct RoundUpToPowerOfTwo;

    //! Defines implementation details that should not be used directly by the user.
    namespace detail
    {
        //! Base case for N being a power of two.
        template<std::size_t N, bool TisPowerTwo>
        struct RoundUpToPowerOfTwoHelper : std::integral_constant<std::size_t, N>
        {
        };

        //! Case for N not being a power of two.
        // We could just use NextVal = N+1, but this converges faster.  N|(N-1) sets
        // the right-most zero bits to one all at once, e.g. 0b0011000 -> 0b0011111.
        template<std::size_t N>
        struct RoundUpToPowerOfTwoHelper<N, false>
            : std::integral_constant<std::size_t, RoundUpToPowerOfTwo<(N | (N - 1)) + 1>::value>
        {
        };
    } // namespace detail

    template<std::size_t N>
    struct RoundUpToPowerOfTwo
        : std::integral_constant<std::size_t, detail::RoundUpToPowerOfTwoHelper<N, (N & (N - 1)) == 0>::value>
    {
    };

    //! The alignment specifics.
    namespace align
    {
        //! Calculates the optimal alignment for data of the given size.
        template<std::size_t TsizeBytes>
        struct OptimalAlignment
            : std::integral_constant<
                  std::size_t,
#if ALPAKA_COMP_GNUC
                  // GCC does not support alignments larger then 128: "warning: requested alignment 256 is larger
                  // than 128[-Wattributes]".
                  (TsizeBytes > 64) ? 128 :
#endif
                                    (RoundUpToPowerOfTwo<TsizeBytes>::value)>
        {
        };
    } // namespace align
} // namespace alpaka::core

// The optimal alignment for a type is the next higher or equal power of two.
#define ALPAKA_OPTIMAL_ALIGNMENT(...)                                                                                 \
    ::alpaka::core::align::OptimalAlignment<sizeof(std::remove_cv_t<__VA_ARGS__>)>::value
