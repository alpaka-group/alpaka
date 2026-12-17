/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace alpaka;

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

/** Engine returning a fixed sequence of words (repeating) and counting its calls.
 *
 * T_max can be smaller than the maximum of T_Word to model engines like std::mt19937 on LP64 platforms, whose
 * result_type is 64 bit while the values cover 32 bits only.
 */
template<std::unsigned_integral T_Word, std::size_t T_size, T_Word T_max = std::numeric_limits<T_Word>::max()>
struct SequenceEngine
{
    static constexpr auto min() noexcept -> T_Word
    {
        return T_Word{0};
    }

    static constexpr auto max() noexcept -> T_Word
    {
        return T_max;
    }

    constexpr auto operator()() noexcept -> T_Word
    {
        return words[(calls++) % T_size];
    }

    std::array<T_Word, T_size> words;
    std::size_t calls = 0u;
};

template<std::unsigned_integral T_Word, typename... T_Words>
constexpr auto makeSequenceEngine(T_Words... words)
{
    return SequenceEngine<T_Word, sizeof...(T_Words)>{{static_cast<T_Word>(words)...}};
}

// Expected values below follow from the definition of the method (result = high word of word * n, rejected if the
// low word is below 2^W mod n) and are worked out by hand in the comments.

TEST_CASE("UniformInt 64x64-bit product against a shift-and-add reference", "[rand]")
{
    // The 128-bit product is only a value here, held as a (high, low) pair of 64-bit words: no 128-bit integer type is
    // used. The reference adds a << i for each set bit i of b, so it does not share the 32-bit half split it checks.
    auto const reference = [](uint64_t a, uint64_t b)
    {
        uint64_t high = 0u;
        uint64_t low = 0u;
        uint64_t shiftedHigh = 0u;
        uint64_t shiftedLow = a;
        for(uint32_t bit = 0u; bit < 64u; ++bit)
        {
            if(((b >> bit) & 1u) != 0u)
            {
                uint64_t const sum = low + shiftedLow;
                high += shiftedHigh + (sum < low ? 1u : 0u);
                low = sum;
            }
            shiftedHigh = (shiftedHigh << 1u) | (shiftedLow >> 63u);
            shiftedLow <<= 1u;
        }
        return std::pair{high, low};
    };
    auto const check = [&](uint64_t a, uint64_t b)
    {
        uint64_t high = 0u;
        uint64_t low = 0u;
        rand::internal::multiplyAndSplit(a, b, high, low);
        auto const [referenceHigh, referenceLow] = reference(a, b);
        CHECK(high == referenceHigh);
        CHECK(low == referenceLow);
    };
    constexpr uint64_t maxWord = std::numeric_limits<uint64_t>::max();
    for(uint64_t a : {uint64_t{0}, uint64_t{1}, uint64_t{0xffff'ffff}, uint64_t{1} << 32, maxWord - 1u, maxWord})
        for(uint64_t b : {uint64_t{0}, uint64_t{3}, uint64_t{0xffff'ffff}, uint64_t{1} << 32, maxWord})
            check(a, b);
    std::mt19937_64 engine(5u);
    for(int i = 0; i < 100000; ++i)
        check(engine(), engine());
}

TEST_CASE("UniformInt 32-bit word edge cases", "[rand]")
{
    // n = 3: 2^32 mod 3 = 1, so only words with low word 0 are rejected
    rand::distribution::UniformInt<uint32_t> const dist(0u, 2u);
    {
        // word 0 -> low 0 < 1 rejected; 0xaaaaaaab * 3 = 2 * 2^32 + 1 -> low 1 accepted, result 2
        auto engine = makeSequenceEngine<uint32_t>(0u, 0xaaaa'aaabu);
        CHECK(dist(engine) == 2u);
        CHECK(engine.calls == 2u);
    }
    {
        // max word: (2^32 - 1) * 3 = 2 * 2^32 + (2^32 - 3) -> result 2
        auto engine = makeSequenceEngine<uint32_t>(0xffff'ffffu);
        CHECK(dist(engine) == 2u);
        CHECK(engine.calls == 1u);
    }
    {
        // power of two n = 4: threshold 0, word 0 accepted -> result 0
        auto engine = makeSequenceEngine<uint32_t>(0u);
        CHECK(rand::distribution::UniformInt<uint32_t>(0u, 3u)(engine) == 0u);
        CHECK(engine.calls == 1u);
    }
    {
        // n = 6 (mixed-sign [-3, 2]): threshold 2^32 mod 6 = 4
        // 0x2aaaaaab * 6 = 2^32 + 2 -> low 2 < 4 rejected
        // 0x55555556 * 6 = 2 * 2^32 + 4 -> low 4 == threshold accepted, offset 2 -> result -1
        rand::distribution::UniformInt<int32_t> const mixed(-3, 2);
        auto engine = makeSequenceEngine<uint32_t>(0x2aaa'aaabu, 0x5555'5556u);
        CHECK(mixed(engine) == -1);
        CHECK(engine.calls == 2u);
    }
    {
        // n = 6 with 8-bit results, same words: offset 2 -> result 102
        rand::distribution::UniformInt<int8_t> const small(100, 105);
        auto engine = makeSequenceEngine<uint32_t>(0x2aaa'aaabu, 0x5555'5556u);
        CHECK(small(engine) == int8_t{102});
    }
    {
        // a 64-bit engine is narrowed to its low 32 bits for 32-bit results
        auto engine = makeSequenceEngine<uint64_t>(0x1234'5678'aaaa'aaabull);
        CHECK(dist(engine) == 2u);
    }
}

TEST_CASE("UniformInt 64-bit word edge cases", "[rand]")
{
    // n = 3: 2^64 mod 3 = 1
    rand::distribution::UniformInt<uint64_t> const dist(0u, 2u);
    {
        // 0xaaaaaaaaaaaaaaab * 3 = 2 * 2^64 + 1 -> result 2 after rejecting word 0
        auto engine = makeSequenceEngine<uint64_t>(0ull, 0xaaaa'aaaa'aaaa'aaabull);
        CHECK(dist(engine) == 2u);
        CHECK(engine.calls == 2u);
    }
    {
        // a 32-bit engine is called twice per word: first call gives the high half
        auto engine = makeSequenceEngine<uint32_t>(0u, 0u, 0xaaaa'aaaau, 0xaaaa'aaabu);
        CHECK(dist(engine) == 2u);
        CHECK(engine.calls == 4u);
    }
    {
        // range wider than 2^32: n = 3 * 2^32, threshold 2^64 mod n = 2^32
        // (2^63 + 1) * 3 * 2^32 = 3 * 2^31 * 2^64 + 3 * 2^32 -> low 3 * 2^32 accepted, result 3 * 2^31
        rand::distribution::UniformInt<int64_t> const wide(0, 3ll * (1ll << 32) - 1);
        auto engine = makeSequenceEngine<uint64_t>(0x8000'0000'0000'0001ull);
        CHECK(wide(engine) == 3ll * (1ll << 31));
        CHECK(engine.calls == 1u);
        // 2^63 * n has low word 0 < 2^32 -> rejected
        auto rejecting = makeSequenceEngine<uint64_t>(0x8000'0000'0000'0000ull, 0x8000'0000'0000'0001ull);
        CHECK(wide(rejecting) == 3ll * (1ll << 31));
        CHECK(rejecting.calls == 2u);
    }
}

TEST_CASE("UniformInt engine width from the value range", "[rand]")
{
    // 64-bit result type, 32-bit values: must be used as a 32-bit engine, two calls per 64-bit word
    using Narrow64 = SequenceEngine<uint64_t, 2u, uint64_t{0xffff'ffff}>;
    STATIC_CHECK(rand::internal::engineWordBytes<Narrow64>() == 4u);
    STATIC_CHECK(rand::internal::engineWordBytes<std::mt19937>() == 4u);
    STATIC_CHECK(rand::internal::engineWordBytes<std::mt19937_64>() == 8u);

    Narrow64 engine{{0x0123'4567u, 0x89ab'cdefu}};
    // full 64-bit range returns the composed word: first call gives the high half
    CHECK(rand::distribution::UniformInt<uint64_t>{}(engine) == 0x0123'4567'89ab'cdefull);
    CHECK(engine.calls == 2u);
}

TEST_CASE("UniformInt bounds", "[rand]")
{
    {
        // min == max returns min and still draws once
        auto engine = makeSequenceEngine<uint32_t>(0xdead'beefu);
        CHECK(rand::distribution::UniformInt<int16_t>(-7, -7)(engine) == int16_t{-7});
        CHECK(engine.calls == 1u);
    }
    {
        // full 32-bit range returns the raw word as offset from min
        auto engine = makeSequenceEngine<uint32_t>(0u, 0xffff'ffffu, 5u);
        rand::distribution::UniformInt<int32_t> const full(
            std::numeric_limits<int32_t>::min(),
            std::numeric_limits<int32_t>::max());
        CHECK(full(engine) == std::numeric_limits<int32_t>::min());
        CHECK(full(engine) == std::numeric_limits<int32_t>::max());
        CHECK(full(engine) == std::numeric_limits<int32_t>::min() + 5);
    }
    {
        // default constructor is not explicit (as for std::uniform_int_distribution)
        rand::distribution::UniformInt<int32_t> const copyInitialized = {};
        CHECK(copyInitialized.min() == 0);
        CHECK(copyInitialized.max() == std::numeric_limits<int32_t>::max());
    }
    {
        // full 64-bit range, default constructed unsigned distribution
        auto engine = makeSequenceEngine<uint64_t>(0x0123'4567'89ab'cdefull);
        CHECK(rand::distribution::UniformInt<uint64_t>{}(engine) == 0x0123'4567'89ab'cdefull);
    }
    {
        // full 8-bit range is not the full word range: max word maps to max value
        auto engine = makeSequenceEngine<uint32_t>(0xffff'ffffu, 0u);
        rand::distribution::UniformInt<int8_t> const full8(
            std::numeric_limits<int8_t>::min(),
            std::numeric_limits<int8_t>::max());
        CHECK(full8(engine) == std::numeric_limits<int8_t>::max());
        CHECK(full8(engine) == std::numeric_limits<int8_t>::min());
    }
    {
        // usable in constant expressions
        constexpr auto value = []
        {
            auto engine = makeSequenceEngine<uint32_t>(0x8000'0000u);
            return rand::distribution::UniformInt<int32_t>(-10, 10)(engine);
        }();
        // 2^31 * 21 / 2^32 = 10.5 -> offset 10 -> 0
        STATIC_CHECK(value == 0);
    }
}

/** Pearson chi-square statistic of observed bin counts against equal expected counts. */
inline auto chiSquareUniform(std::vector<uint64_t> const& counts) -> double
{
    uint64_t total = 0u;
    for(auto c : counts)
        total += c;
    double const expected = static_cast<double>(total) / static_cast<double>(counts.size());
    double chi2 = 0.0;
    for(auto c : counts)
    {
        double const diff = static_cast<double>(c) - expected;
        chi2 += diff * diff / expected;
    }
    return chi2;
}

/** Draw numSamples values and count them in numBins equal-width bins of [min, max] (offsets from min). */
template<typename T_Result, typename T_Engine>
auto binSamples(T_Engine& engine, T_Result min, T_Result max, uint64_t numBins, uint64_t numSamples)
    -> std::vector<uint64_t>
{
    using Unsigned = std::make_unsigned_t<T_Result>;
    rand::distribution::UniformInt<T_Result> const dist(min, max);
    uint64_t const numValues
        = static_cast<uint64_t>(static_cast<Unsigned>(static_cast<Unsigned>(max) - static_cast<Unsigned>(min))) + 1u;
    REQUIRE(numValues % numBins == 0u);
    uint64_t const binWidth = numValues / numBins;
    std::vector<uint64_t> counts(numBins, 0u);
    for(uint64_t i = 0; i < numSamples; ++i)
    {
        T_Result const v = dist(engine);
        REQUIRE(v >= min);
        REQUIRE(v <= max);
        uint64_t const offset
            = static_cast<uint64_t>(static_cast<Unsigned>(static_cast<Unsigned>(v) - static_cast<Unsigned>(min)));
        ++counts[offset / binWidth];
    }
    return counts;
}

TEST_CASE("UniformInt chi-square on host", "[rand]")
{
    // fixed seeds -> deterministic; critical values for p = 0.001
    constexpr uint64_t numSamples = 200000u;
    constexpr double critical2Dof = 13.816;
    constexpr double critical9Dof = 27.877;
    constexpr double critical255Dof = 330.52;

    SECTION("small signed interval, every value its own bin")
    {
        std::mt19937 engine(42u);
        CHECK(chiSquareUniform(binSamples<int32_t>(engine, -3, 6, 10u, numSamples)) < critical9Dof);
        rand::engine::Philox4x32x10 philox(42u);
        CHECK(chiSquareUniform(binSamples<int32_t>(philox, -3, 6, 10u, numSamples)) < critical9Dof);
    }
    SECTION("full 8-bit range")
    {
        std::mt19937 engine(7u);
        CHECK(
            chiSquareUniform(binSamples<uint8_t>(engine, uint8_t{0}, uint8_t{255}, 256u, numSamples))
            < critical255Dof);
    }
    SECTION("n = 3 * 2^30, where 2^32 mod n = 2^30: a plain modulo would give bin probabilities 1/2, 1/4, 1/4")
    {
        std::mt19937 engine(1234u);
        CHECK(chiSquareUniform(binSamples<uint32_t>(engine, 0u, 3u * (1u << 30) - 1u, 3u, numSamples)) < critical2Dof);
    }
    SECTION("64-bit mixed-sign range wider than 2^32, n = 3 * 2^62 where 2^64 mod n = 2^62")
    {
        constexpr int64_t min = -(int64_t{1} << 62);
        constexpr int64_t max = std::numeric_limits<int64_t>::max();
        std::mt19937_64 engine(99u);
        CHECK(chiSquareUniform(binSamples<int64_t>(engine, min, max, 3u, numSamples)) < critical2Dof);
        // 32-bit engines, two draws per word (std::mt19937 has a 64-bit result_type on LP64 platforms)
        std::mt19937 engine32(99u);
        CHECK(chiSquareUniform(binSamples<int64_t>(engine32, min, max, 3u, numSamples)) < critical2Dof);
        rand::engine::Philox4x32x10 philox(99u);
        CHECK(chiSquareUniform(binSamples<int64_t>(philox, min, max, 3u, numSamples)) < critical2Dof);
    }
}

struct UniformIntKernel
{
    constexpr void operator()(
        auto const& acc,
        concepts::IMdSpan auto small,
        concepts::IMdSpan auto wide,
        concepts::IMdSpan auto full8,
        concepts::IMdSpan auto launchShape,
        uint32_t seed) const
    {
        // one Philox subsequence per thread of the whole grid, so no two threads share a random stream
        auto const linearGridThreadIndex = alpaka::linearize(
            acc.getExtentsOf(onAcc::origin::grid, onAcc::unit::threads),
            acc.getIdxWithin(onAcc::origin::grid, onAcc::unit::threads));
        rand::engine::Philox4x32x10 engine(seed, static_cast<uint64_t>(linearGridThreadIndex));
        // record the launch shape, so the test can check that several blocks share the work
        if(linearGridThreadIndex == 0u)
        {
            launchShape[0u] = static_cast<uint32_t>(acc[layer::block].count().product());
            launchShape[1u] = static_cast<uint32_t>(acc[layer::thread].count().product());
        }
        rand::distribution::UniformInt<int32_t> const smallDist(-5, 5);
        rand::distribution::UniformInt<int64_t> const wideDist(-(int64_t{3} << 32), int64_t{3} << 32);
        rand::distribution::UniformInt<uint8_t> const full8Dist;
        for(auto w : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{small.getExtents()}))
        {
            small[w] = smallDist(engine);
            wide[w] = wideDist(engine);
            full8[w] = full8Dist(engine);
        }
    }
};

TEMPLATE_LIST_TEST_CASE("UniformInt device on Philox4x32x10", "[rand]", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    auto queue = device.makeQueue(queueKind::blocking);

    constexpr uint32_t numValues = 4096u;
    auto smallDev = onHost::alloc<int32_t>(device, Vec{numValues});
    auto wideDev = onHost::alloc<int64_t>(device, Vec{numValues});
    auto full8Dev = onHost::alloc<uint8_t>(device, Vec{numValues});
    auto smallHost = onHost::allocHostLike(smallDev);
    auto wideHost = onHost::allocHostLike(wideDev);
    auto full8Host = onHost::allocHostLike(full8Dev);
    auto launchShapeDev = onHost::alloc<uint32_t>(device, Vec{2u});
    auto launchShapeHost = onHost::allocHostLike(launchShapeDev);

    // explicit multi-block launch: threads of different blocks must draw from different random streams
    constexpr uint32_t numBlocks = 16u;
    // sequential executors support a single thread per block only
    constexpr uint32_t threadsPerBlock = isSeqExecutor(exec) ? 1u : 64u;
    queue.enqueue(
        onHost::ThreadSpec{Vec{numBlocks}, Vec{threadsPerBlock}, exec},
        KernelBundle{
            UniformIntKernel{},
            smallDev.getMdSpan(),
            wideDev.getMdSpan(),
            full8Dev.getMdSpan(),
            launchShapeDev.getMdSpan(),
            2026u});
    onHost::memcpy(queue, smallHost, smallDev);
    onHost::memcpy(queue, wideHost, wideDev);
    onHost::memcpy(queue, full8Host, full8Dev);
    onHost::memcpy(queue, launchShapeHost, launchShapeDev);
    onHost::wait(queue);
    INFO("blocks: " << launchShapeHost[0u] << ", threads per block: " << launchShapeHost[1u]);
    REQUIRE(launchShapeHost[0u] == numBlocks);
    REQUIRE(launchShapeHost[1u] == threadsPerBlock);

    std::array<uint32_t, 11> smallCounts{};
    bool wideAbove32Bit = false;
    bool wideNegative = false;
    for(uint32_t i = 0; i < numValues; ++i)
    {
        REQUIRE(smallHost[i] >= -5);
        REQUIRE(smallHost[i] <= 5);
        ++smallCounts[static_cast<std::size_t>(smallHost[i] + 5)];
        REQUIRE(wideHost[i] >= -(int64_t{3} << 32));
        REQUIRE(wideHost[i] <= int64_t{3} << 32);
        wideAbove32Bit = wideAbove32Bit || wideHost[i] > (int64_t{1} << 32);
        wideNegative = wideNegative || wideHost[i] < 0;
    }
    // every value of the small interval occurs (expected 372 times each) and passes a chi-square test
    // (10 degrees of freedom, critical value 29.588 for p = 0.001; fixed seed)
    std::vector<uint64_t> smallBins(smallCounts.begin(), smallCounts.end());
    for(auto count : smallBins)
        CHECK(count > 0u);
    CHECK(chiSquareUniform(smallBins) < 29.588);
    CHECK(wideAbove32Bit);
    CHECK(wideNegative);
    // the 8-bit results are not all equal
    bool full8Varies = false;
    for(uint32_t i = 1; i < numValues; ++i)
        full8Varies = full8Varies || full8Host[i] != full8Host[0];
    CHECK(full8Varies);
}
