/* Copyright 2026 Benjamin Worpitz, René Widera, Bernhard Manfred Gruber, Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Config.hpp"

#include <cstddef>
#include <type_traits>

namespace alpaka::core
{
    //! The size of a cache line, used to keep objects that are written by different threads from sharing one.
    //!
    //! The intent is the same as std::hardware_destructive_interference_size: keep objects on different cache lines.
    //! However -Winterference-size warns about its use in header files as potentially ABI breaking.
    //! Here we use a fixed value for each CPU architecture, that does not depend on the compiler or on its options.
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
