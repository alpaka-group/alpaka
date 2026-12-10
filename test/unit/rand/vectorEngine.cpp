/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

/* Distributions on vector engines return one value per engine lane. The reference for every lane is the scalar
 * path of the same distribution, fed with the engine numbers the vector path combines for that lane:
 * - 4 byte lanes, float: lane i of vector n uses number 4n + i of Philox4x32x10.
 * - 4 byte lanes, double: lane i of vector n uses numbers 8n + i (upper 32 bits) and 8n + 4 + i (lower 32 bits).
 */

using namespace alpaka;

namespace
{
    using Single = rand::engine::Philox4x32x10;
    using Vector = rand::engine::Philox4x32x10Vector;

    constexpr std::uint64_t seed = 0x0123'4567'89ab'cdefull;
    constexpr std::uint64_t subsequence = 7;
    constexpr std::uint32_t numVectors = 64;

    /** Scalar engine replaying a fixed list of numbers. */
    template<std::unsigned_integral T_Result>
    struct ReplayEngine
    {
        using Result = T_Result;

        static constexpr auto min() noexcept -> Result
        {
            return 0;
        }

        static constexpr auto max() noexcept -> Result
        {
            return std::numeric_limits<Result>::max();
        }

        auto operator()() -> Result
        {
            return numbers.at(next++);
        }

        std::vector<Result> numbers;
        std::size_t next = 0;
    };

    /** Vector engine returning a fixed vector on every call. */
    template<std::unsigned_integral T_Lane, uint32_t T_dim>
    struct ConstantVectorEngine
    {
        static constexpr auto min() noexcept -> T_Lane
        {
            return 0;
        }

        static constexpr auto max() noexcept -> T_Lane
        {
            return std::numeric_limits<T_Lane>::max();
        }

        constexpr auto operator()() const -> Vec<T_Lane, T_dim>
        {
            return lanes;
        }

        Vec<T_Lane, T_dim> lanes;
    };

    /** Vector engine with 8 byte lanes but 32-bit values (max() == 2^32 - 1), replaying a fixed list of vectors. */
    struct Narrow64VectorEngine
    {
        static constexpr auto min() noexcept -> std::uint64_t
        {
            return 0;
        }

        static constexpr auto max() noexcept -> std::uint64_t
        {
            return std::numeric_limits<std::uint32_t>::max();
        }

        auto operator()() -> Vec<std::uint64_t, 2u>
        {
            return vectors.at(calls++);
        }

        std::vector<Vec<std::uint64_t, 2u>> vectors;
        std::size_t calls = 0;
    };

    /** Numbers 0 .. count - 1 of Philox4x32x10 with the test seed. */
    auto singleNumbers(std::size_t count) -> std::vector<std::uint32_t>
    {
        Single single(seed, subsequence);
        std::vector<std::uint32_t> numbers(count);
        for(std::uint32_t& number : numbers)
            number = single();
        return numbers;
    }

    /** Scalar engine numbers in the order the vector path combines them for T_Fp. */
    template<std::floating_point T_Fp>
    auto laneOrderedNumbers() -> ReplayEngine<std::uint32_t>
    {
        std::vector<std::uint32_t> const numbers = singleNumbers(std::size_t{numVectors} * 4u * (sizeof(T_Fp) / 4u));
        if constexpr(sizeof(T_Fp) == 4u)
        {
            return ReplayEngine<std::uint32_t>{numbers};
        }
        else
        {
            // lane i of vector n: number 8n + i is the upper half, 8n + 4 + i the lower half
            std::vector<std::uint32_t> ordered;
            for(std::uint32_t n = 0; n < numVectors; ++n)
                for(std::uint32_t i = 0; i < 4u; ++i)
                {
                    ordered.push_back(numbers[8u * n + i]);
                    ordered.push_back(numbers[8u * n + 4u + i]);
                }
            return ReplayEngine<std::uint32_t>{ordered};
        }
    }

    using FpTypes = std::tuple<float, double>;
    using Intervals = std::tuple<rand::interval::CO, rand::interval::OC, rand::interval::CC, rand::interval::OO>;
} // namespace

TEMPLATE_LIST_TEST_CASE("UniformReal vector engine lanes match the scalar engine", "[rand]", FpTypes)
{
    using Fp = TestType;
    std::apply(
        [](rand::concepts::Interval auto... intervals)
        {
            (
                [](rand::concepts::Interval auto interval)
                {
                    rand::distribution::UniformReal const dist(Fp{-3}, Fp{5}, interval);
                    Vector vector(seed, subsequence);
                    ReplayEngine<std::uint32_t> reference = laneOrderedNumbers<Fp>();
                    for(std::uint32_t n = 0; n < numVectors; ++n)
                    {
                        alpaka::concepts::Vector auto const result = dist(vector);
                        STATIC_REQUIRE(std::is_same_v<decltype(result), Vec<Fp, 4u> const>);
                        for(std::uint32_t i = 0; i < 4u; ++i)
                            CHECK(result[i] == dist(reference));
                    }
                }(intervals),
                ...);
        },
        Intervals{});
}

TEMPLATE_LIST_TEST_CASE("NormalReal vector engine lanes match the scalar engine", "[rand]", FpTypes)
{
    using Fp = TestType;
    rand::distribution::NormalReal<Fp> const vectorDist(Fp{2}, Fp{3});
    rand::distribution::NormalReal<Fp> scalarDist(Fp{2}, Fp{3});
    Vector vector(seed, subsequence);
    ReplayEngine<std::uint32_t> reference = laneOrderedNumbers<Fp>();
    for(std::uint32_t n = 0; n < numVectors; ++n)
    {
        alpaka::concepts::Vector auto const result = vectorDist(vector);
        STATIC_REQUIRE(std::is_same_v<decltype(result), Vec<Fp, 4u> const>);
        // the scalar path transforms the uniform pairs (0, 1), (2, 3) in the same order and caches the second value;
        // the uniforms are bitwise equal (checked above), log/sin/cos may differ by a few ulp between the vectorized
        // lane loop and the scalar call (e.g. icpx default fast floating-point model), a wrong lane differs by O(1)
        for(std::uint32_t i = 0; i < 4u; ++i)
        {
            Fp const expected = scalarDist(reference);
            // margin: absolute error of r * cos(theta) near a zero of cos, scaled by stdDev = 3 and r < 7
            CHECK(
                result[i]
                == Catch::Approx(expected)
                       .epsilon(Fp{16} * std::numeric_limits<Fp>::epsilon())
                       .margin(Fp{256} * std::numeric_limits<Fp>::epsilon()));
        }
    }
}

TEMPLATE_LIST_TEST_CASE("UniformReal vector engine closed bounds", "[rand]", FpTypes)
{
    using Fp = TestType;
    constexpr std::uint32_t max32 = std::numeric_limits<std::uint32_t>::max();
    rand::distribution::UniformReal const dist(Fp{-3}, Fp{5}, rand::interval::cc);

    // 4 byte lanes, for double two calls with the same lanes: the smallest and largest bits hit the bounds exactly
    ConstantVectorEngine<std::uint32_t, 4u> engine32{{0u, max32, 0u, max32}};
    alpaka::concepts::Vector auto const result32 = dist(engine32);
    CHECK(result32 == Vec<Fp, 4u>{Fp{-3}, Fp{5}, Fp{-3}, Fp{5}});

    // 8 byte lanes: lane 0 (bits 0xffff'ffff'0000'0000) keeps only its lower 32 bits (0) for float; for double it
    // maps to (2^64 - 2^32) / (2^64 - 1) * 8 - 3 = 5 - 8 * 2^-32 up to rounding
    ConstantVectorEngine<std::uint64_t, 2u> engine64{
        {std::uint64_t{max32} << 32u, std::uint64_t{max32} << 32u | max32}};
    alpaka::concepts::Vector auto const result64 = dist(engine64);
    CHECK(result64[1] == Fp{5});
    if constexpr(sizeof(Fp) == 4u)
        CHECK(result64[0] == Fp{-3});
    else
        CHECK(
            result64[0]
            == Catch::Approx(Fp{5} - Fp{8} * std::ldexp(Fp{1}, -32))
                   .epsilon(Fp{4} * std::numeric_limits<Fp>::epsilon()));
}

TEST_CASE("drawBits combines the vector engine lanes", "[rand]")
{
    using rand::internal::drawBits;
    Vector vector(seed, subsequence);
    std::vector<std::uint32_t> const numbers = singleNumbers(12);

    alpaka::concepts::Vector auto const bits32 = drawBits<float>(vector);
    STATIC_REQUIRE(std::is_same_v<decltype(bits32), Vec<std::uint32_t, 4u> const>);
    for(std::uint32_t i = 0; i < 4u; ++i)
        CHECK(bits32[i] == numbers[i]);

    alpaka::concepts::Vector auto const bits64 = drawBits<double>(vector);
    STATIC_REQUIRE(std::is_same_v<decltype(bits64), Vec<std::uint64_t, 4u> const>);
    for(std::uint32_t i = 0; i < 4u; ++i)
        CHECK(bits64[i] == (std::uint64_t{numbers[4u + i]} << 32u | numbers[8u + i]));

    ConstantVectorEngine<std::uint64_t, 2u> engine64{{0x1111'2222'3333'4444ull, 0x5555'6666'7777'8888ull}};
    alpaka::concepts::Vector auto const narrowed = drawBits<float>(engine64);
    STATIC_REQUIRE(std::is_same_v<decltype(narrowed), Vec<std::uint32_t, 2u> const>);
    CHECK(narrowed[0] == 0x3333'4444u);
    CHECK(narrowed[1] == 0x7777'8888u);
}

TEST_CASE("drawBits takes the vector lane width from the engine value range", "[rand]")
{
    using rand::internal::drawBits;
    STATIC_REQUIRE(rand::internal::engineWordBytes<Narrow64VectorEngine>() == 4u);
    constexpr std::uint32_t max32 = std::numeric_limits<std::uint32_t>::max();

    // 8 byte lanes with 32-bit values: two calls per 64-bit lane, first call gives the upper half
    Narrow64VectorEngine narrow{{{0x0123'4567u, 0x89ab'cdefu}, {0x7654'3210u, 0xfedc'ba98u}}};
    alpaka::concepts::Vector auto const bits64 = drawBits<double>(narrow);
    STATIC_REQUIRE(std::is_same_v<decltype(bits64), Vec<std::uint64_t, 2u> const>);
    CHECK(bits64[0] == 0x0123'4567'7654'3210ull);
    CHECK(bits64[1] == 0x89ab'cdef'fedc'ba98ull);
    CHECK(narrow.calls == 2u);

    // 4 byte results take one call
    Narrow64VectorEngine narrow32{{{0x0123'4567u, 0x89ab'cdefu}}};
    alpaka::concepts::Vector auto const bits32 = drawBits<float>(narrow32);
    STATIC_REQUIRE(std::is_same_v<decltype(bits32), Vec<std::uint32_t, 2u> const>);
    CHECK(bits32[0] == 0x0123'4567u);
    CHECK(bits32[1] == 0x89ab'cdefu);
    CHECK(narrow32.calls == 1u);

    // UniformReal<double> uses the whole default interval: the largest values map to the upper end
    Narrow64VectorEngine top{{{max32, max32}, {max32, 0u}}};
    alpaka::concepts::Vector auto const uniform = rand::distribution::UniformReal<double>{}(top);
    CHECK(uniform[0] > 0.99);
    CHECK(uniform[1] > 0.99);
}
