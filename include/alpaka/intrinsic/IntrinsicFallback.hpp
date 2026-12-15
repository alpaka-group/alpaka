/* Copyright 2022 Sergei Bastrakov, Jeffrey Kelling, Bernhard Manfred Gruber
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/intrinsic/Traits.hpp"

namespace alpaka
{
    namespace detail
    {
        //! Fallback implementation of popcount.
        template<typename TValue>
        static auto popcountFallback(TValue value) -> std::int32_t
        {
            TValue count = 0;
            while(value != 0)
            {
                count += value & 1u;
                value >>= 1u;
            }
            return static_cast<std::int32_t>(count);
        }

        //! Fallback implementation of ffs.
        template<typename TValue>
        static auto ffsFallback(TValue value) -> std::int32_t
        {
            if(value == 0)
                return 0;
            std::int32_t result = 1;
            while((value & 1) == 0)
            {
                value >>= 1;
                result++;
            }
            return result;
        }

        template<typename TValue>
        static constexpr auto brevFallback(TValue value) -> TValue
        {
            static_assert(std::is_same_v<TValue, std::uint32_t> || std::is_same_v<TValue, std::uint64_t>);

            if constexpr(sizeof(TValue) == 4)
            {
                value = ((value & 0xAAAA'AAAAu) >> 1) | ((value & 0x5555'5555u) << 1);
                value = ((value & 0xCCCC'CCCCu) >> 2) | ((value & 0x3333'3333u) << 2);
                value = ((value & 0xF0F0'F0F0u) >> 4) | ((value & 0x0F0F'0F0Fu) << 4);
                value = ((value & 0xFF00'FF00u) >> 8) | ((value & 0x00FF'00FFu) << 8);

                return (value >> 16) | (value << 16);
            }
            else
            {
                value = ((value & 0xAAAA'AAAA'AAAA'AAAAULL) >> 1) | ((value & 0x5555'5555'5555'5555ULL) << 1);
                value = ((value & 0xCCCC'CCCC'CCCC'CCCCULL) >> 2) | ((value & 0x3333'3333'3333'3333ULL) << 2);
                value = ((value & 0xF0F0'F0F0'F0F0'F0F0ULL) >> 4) | ((value & 0x0F0F'0F0F'0F0F'0F0FULL) << 4);
                value = ((value & 0xFF00'FF00'FF00'FF00ULL) >> 8) | ((value & 0x00FF'00FF'00FF'00FFULL) << 8);
                value = ((value & 0xFFFF'0000'FFFF'0000ULL) >> 16) | ((value & 0x0000'FFFF'0000'FFFFULL) << 16);

                return (value >> 32) | (value << 32);
            }
        }

        template<typename TValue>
        static auto clzFallback(TValue value) -> std::int32_t
        {
            if(value == 0)
                return 32;
            else if(value == ~TValue{0})
                return 0;
            std::int32_t n = 0;

            TValue mask{1};

            std::uint32_t const bits = sizeof(value) * 8;
            for(std::uint32_t bit = 0; bit < bits; bit++)
            {
                if((value & mask) == 0)
                {
                    n += 1;
                }
                mask = mask << 1;
            }

            return n;
        }

    } // namespace detail

    //! The Fallback intrinsic.
    class IntrinsicFallback : public interface::Implements<ConceptIntrinsic, IntrinsicFallback>
    {
    };

    namespace trait
    {
        template<>
        struct Popcount<IntrinsicFallback>
        {
            static auto popcount(IntrinsicFallback const& /*intrinsic*/, std::uint32_t value) -> std::int32_t
            {
                return alpaka::detail::popcountFallback(value);
            }

            static auto popcount(IntrinsicFallback const& /*intrinsic*/, std::uint64_t value) -> std::int32_t
            {
                return alpaka::detail::popcountFallback(value);
            }
        };

        template<>
        struct Ffs<IntrinsicFallback>
        {
            static auto ffs(IntrinsicFallback const& /*intrinsic*/, std::int32_t value) -> std::int32_t
            {
                return alpaka::detail::ffsFallback(value);
            }

            static auto ffs(IntrinsicFallback const& /*intrinsic*/, std::int64_t value) -> std::int32_t
            {
                return alpaka::detail::ffsFallback(value);
            }
        };

        template<>
        struct Brev<IntrinsicFallback>
        {
            static auto brev(IntrinsicFallback const& /*intrinsic*/, std::uint32_t value) -> std::uint32_t
            {
                return alpaka::detail::brevFallback(value);
            }

            static auto brev(IntrinsicFallback const& /*intrinsic*/, std::uint64_t value) -> std::uint64_t
            {
                return alpaka::detail::brevFallback(value);
            }
        };

        template<>
        struct Clz<IntrinsicFallback>
        {
            static auto clz(IntrinsicFallback const& /*intrinsic*/, std::uint32_t value) -> std::int32_t
            {
                return alpaka::detail::clzFallback(value);
            }

            static auto clz(IntrinsicFallback const& /*intrinsic*/, std::uint64_t value) -> std::int32_t
            {
                return alpaka::detail::clzFallback(value);
            }
        };

    } // namespace trait
} // namespace alpaka
