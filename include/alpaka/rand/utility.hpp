/* Copyright 2025 Jiří Vyskočil, Bernhard Manfred Gruber, Jan Stephan, Mehmet Yusufoglu, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/Vec.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/rand/concepts.hpp"

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace alpaka::rand::internal
{
    /// Get high 32 bits of a 64-bit number
    constexpr auto high32Bits(std::uint64_t const x) -> std::uint32_t
    {
        return static_cast<std::uint32_t>(x >> 32u);
    }

    /// Get low 32 bits of a 64-bit number
    constexpr auto low32Bits(std::uint64_t const x) -> std::uint32_t
    {
        return static_cast<std::uint32_t>(x & 0xffff'ffff);
    }

    /** Multiply two 64-bit numbers and split the result into high and low 32 bits, also known as "mulhilo32"
     *
     * @param a first 64-bit multiplier
     * @param b second 64-bit multiplier
     * @param resultHigh high 32 bits of the product a*b
     * @param resultLow low 32 bits of the product a*b
     */
    // TODO: See single-instruction implementations in original Philox source code
    constexpr void multiplyAndSplit64to32(
        std::uint64_t const a,
        std::uint64_t const b,
        std::uint32_t& resultHigh,
        std::uint32_t& resultLow)
    {
        std::uint64_t const res64 = a * b;
        resultHigh = high32Bits(res64);
        resultLow = low32Bits(res64);
    }

    /** Multiply two 64-bit numbers and split the 128-bit result into high and low 64 bits, also known as
     * "mulhilo64"
     *
     * Portable multiplication on 32-bit halves: no 128-bit integer type is needed, which device compilers
     * do not provide. See https://stackoverflow.com/questions/28868367 for the method.
     *
     * @param a first 64-bit multiplier
     * @param b second 64-bit multiplier
     * @param resultHigh high 64 bits of the product a*b
     * @param resultLow low 64 bits of the product a*b
     */
    constexpr void multiplyAndSplit128to64(
        std::uint64_t const a,
        std::uint64_t const b,
        std::uint64_t& resultHigh,
        std::uint64_t& resultLow)
    {
        // 32-bit halves held in 64-bit words, so that all products and sums below are computed in 64 bit
        std::uint64_t const aLow = low32Bits(a);
        std::uint64_t const aHigh = high32Bits(a);
        std::uint64_t const bLow = low32Bits(b);
        std::uint64_t const bHigh = high32Bits(b);

        std::uint64_t const lowLow = aLow * bLow;
        std::uint64_t const highLow = aHigh * bLow;
        std::uint64_t const lowHigh = aLow * bHigh;
        std::uint64_t const highHigh = aHigh * bHigh;

        // middle column: at most 2 * (2^32 - 1) + (2^32 - 1)^2 < 2^64, cannot overflow
        std::uint64_t const middle = std::uint64_t{high32Bits(lowLow)} + std::uint64_t{low32Bits(highLow)} + lowHigh;
        resultHigh = highHigh + std::uint64_t{high32Bits(highLow)} + std::uint64_t{high32Bits(middle)};
        resultLow = (middle << 32u) | std::uint64_t{low32Bits(lowLow)};
    }

    /** Full product of two unsigned words of the same width (32 or 64 bit), split into its high and low word
     *
     * @tparam T_Word std::uint32_t or std::uint64_t
     * @param a first multiplier
     * @param b second multiplier
     * @param resultHigh high word of the product a*b
     * @param resultLow low word of the product a*b
     */
    template<typename T_Word>
    requires(std::same_as<T_Word, std::uint32_t> || std::same_as<T_Word, std::uint64_t>)
    constexpr void multiplyAndSplit(T_Word const a, T_Word const b, T_Word& resultHigh, T_Word& resultLow)
    {
        if constexpr(std::same_as<T_Word, std::uint32_t>)
            multiplyAndSplit64to32(a, b, resultHigh, resultLow);
        else
            multiplyAndSplit128to64(a, b, resultHigh, resultLow);
    }

    /** Number of random bytes per engine call (4 or 8), taken from the engine's value range, not from its result
     * type.
     *
     * The result type can be wider than the values: `std::mt19937::result_type` is 64 bit on LP64 platforms while
     * its values cover 32 bits only.
     *
     * @tparam T_Engine random engine with min() == 0 and max() == 2^32 - 1 or 2^64 - 1
     */
    template<typename T_Engine>
    consteval auto engineWordBytes() -> uint32_t
    {
        static_assert(T_Engine::min() == 0u, "The engine must return values starting at min() == 0.");
        static_assert(
            T_Engine::max() == std::numeric_limits<std::uint32_t>::max()
                || T_Engine::max() == std::numeric_limits<std::uint64_t>::max(),
            "The engine values must cover exactly 32 or 64 bits.");
        return T_Engine::max() == std::numeric_limits<std::uint32_t>::max() ? 4u : 8u;
    }

    /** Adapt the bit length of the engine output to the requested number of random bytes (4 or 8).
     * This is the default case where the engine result type already matches and thus the engine is simply invoked.
     */
    template<typename T_Engine, uint32_t T_byteLengthEngineResult, uint32_t T_byteLengthResult>
    struct BitLengthConformityAdapter
    {
        static_assert(
            (T_byteLengthEngineResult == 4u || T_byteLengthResult == 8u),
            "Result returned by the randomBitGenerator does not have a length that is accepted by the distribution!");
        static_assert(
            (T_byteLengthEngineResult == 8u || T_byteLengthResult == 4u),
            "The requested result length is not accepted by the distribution!");
        static_assert(
            T_byteLengthEngineResult == T_byteLengthResult,
            "By logic this should never fail in case the compiler accepts the specialization of the adapter!");

        constexpr auto operator()(T_Engine& engine)
        {
            return engine();
        }
    };

    /** Adapts a 32-bit engine output to a 64-bit value. This involves invoking the engine twice. */
    template<typename T_Engine>
    struct BitLengthConformityAdapter<T_Engine, 4u, 8u>
    {
        constexpr auto operator()(T_Engine& engine)
        {
            auto const first = static_cast<uint64_t>(engine());
            auto const second = static_cast<uint64_t>(engine());
            return first << 32u | second;
        }
    };

    /** Adapt a 64-bit engine output to a 32-bit value. Uses a simple narrowing conversion.*/
    template<typename T_Engine>
    struct BitLengthConformityAdapter<T_Engine, 8u, 4u>
    {
        constexpr auto operator()(T_Engine& engine)
        {
            return static_cast<uint32_t>(engine());
        }
    };

    /** Unsigned integer type with the size of @p T_Result (4 or 8 bytes). */
    template<typename T_Result>
    using BitsFor = std::conditional_t<sizeof(T_Result) == 8u, std::uint64_t, std::uint32_t>;

    /** Draw random bits with the size of @p T_Result from an engine.
     *
     * A scalar engine (UniformStdEngine) gives one unsigned integer with the size of @p T_Result. The number of
     * random bits per engine call is taken from the engine's value range (engineWordBytes()):
     * 8 bytes from a 4 byte engine take two engine calls (first call in the upper 32 bits), 4 bytes from an 8 byte
     * engine keep the low 32 bits of one call.
     *
     * A vector engine (UniformVectorEngine) gives a Vec with one unsigned integer per engine lane, every lane is
     * used. The random bits per lane are taken from the engine's value range (engineWordBytes()), not from the lane
     * type: 8 byte lanes with max() == 2^32 - 1 carry 4 random bytes.
     * - random lane bytes == result size: one engine call, every lane is converted to the result size.
     * - 4 random lane bytes, 8 byte result: two engine calls, lane i is `first[i] << 32 | second[i]`.
     * - 8 random lane bytes, 4 byte result: one engine call, every lane is narrowed to its low 32 bits; the upper
     *   32 bits of each lane are discarded.
     *
     * @tparam T_Result type the bits are drawn for, only its size (4 or 8 bytes) matters
     * @tparam T_Engine scalar engine (UniformStdEngine) or vector engine (UniformVectorEngine) with unsigned 4 or 8
     *         byte lanes
     * @param engine random engine with min() == 0 and max() == 2^32 - 1 or 2^64 - 1 (per lane for a vector
     *        engine), advanced by one or two calls
     * @return BitsFor<T_Result> for a scalar engine, Vec<BitsFor<T_Result>, dim> for a vector engine with dim lanes;
     *         all bits are random
     */
    template<typename T_Result, concepts::UniformRandomEngine T_Engine>
    constexpr auto drawBits(T_Engine& engine) -> alpaka::concepts::VectorOrScalar<BitsFor<T_Result>> auto
    {
        static_assert(sizeof(T_Result) == 4u || sizeof(T_Result) == 8u, "Only 4 and 8 byte results are supported.");
        if constexpr(concepts::UniformStdEngine<T_Engine>)
        {
            return static_cast<BitsFor<T_Result>>(BitLengthConformityAdapter<
                                                  T_Engine,
                                                  engineWordBytes<T_Engine>(),
                                                  static_cast<uint32_t>(sizeof(T_Result))>{}(engine));
        }
        else
        {
            using Bits = BitsFor<T_Result>;
            using EngineResult = std::remove_cvref_t<decltype(engine())>;
            using Lane = typename EngineResult::value_type;
            static_assert(std::unsigned_integral<Lane>, "Vector engine lanes must be unsigned integers.");
            static_assert(sizeof(Lane) == 4u || sizeof(Lane) == 8u, "Only 4 and 8 byte engine lanes are supported.");
            constexpr uint32_t dim = EngineResult::dim();

            if constexpr(engineWordBytes<T_Engine>() == 4u && sizeof(T_Result) == 8u)
            {
                alpaka::concepts::Vector<Lane> auto const hi = engine();
                alpaka::concepts::Vector<Lane> auto const lo = engine();
                return Vec<Bits, dim>{
                    [&](auto i) constexpr
                    { return static_cast<Bits>(hi[i.value]) << 32u | static_cast<Bits>(lo[i.value]); }};
            }
            else
            {
                alpaka::concepts::Vector<Lane> auto const lanes = engine();
                return Vec<Bits, dim>{[&](auto i) constexpr { return static_cast<Bits>(lanes[i.value]); }};
            }
        }
    }
} // namespace alpaka::rand::internal
