/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 */

#include "docsTest.hpp"

#include <alpaka/alpaka.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

using namespace alpaka;

// BEGIN-TUTORIAL-randomKernel
// The elements are split into chunks of a fixed size. The chunk size is part of the mapping from seed and element
// index to random number and does not depend on the number of threads or on the accelerator.
constexpr uint32_t chunkSize = 256u;

struct UniformRandomKernel
{
    ALPAKA_FN_ACC void operator()(onAcc::concepts::Acc auto const& acc, concepts::IMdSpan auto out, uint32_t seed)
        const
    {
        auto distribution = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::co};
        auto const numElements = static_cast<uint32_t>(out.getExtents().x());

        for(auto [chunkBegin] :
            onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{Vec{0u}, numElements, Vec{chunkSize}}))
        {
            // the base seed is the key and the chunk index selects the subsequence, the thread draws the
            // numbers of all elements of its chunk from this engine in element order
            rand::engine::Philox4x32x10 engine(seed, chunkBegin / chunkSize);
            for(uint32_t idx = chunkBegin; idx < std::min(chunkBegin + chunkSize, numElements); ++idx)
                out[idx] = distribution(engine);
        }
    }
};

// END-TUTORIAL-randomKernel

// BEGIN-TUTORIAL-randomIntervalsKernel
struct IntervalExamplesKernel
{
    ALPAKA_FN_ACC void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto coValues,
        concepts::IMdSpan auto ocValues,
        concepts::IMdSpan auto ccValues,
        concepts::IMdSpan auto ooValues,
        uint32_t seed) const
    {
        auto const numElements = static_cast<uint32_t>(coValues.getExtents().x());

        for(auto [chunkBegin] :
            onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{Vec{0u}, numElements, Vec{chunkSize}}))
        {
            rand::engine::Philox4x32x10 engine(seed, chunkBegin / chunkSize);
            for(uint32_t idx = chunkBegin; idx < std::min(chunkBegin + chunkSize, numElements); ++idx)
            {
                // 0 <= val <  1
                coValues[idx] = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::co}(engine);
                // 0 <  val <= 1
                ocValues[idx] = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::oc}(engine);
                // 0 <= val <= 1
                ccValues[idx] = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::cc}(engine);
                // 0 <  val <  1
                ooValues[idx] = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::oo}(engine);
            }
        }
    }
};

// END-TUTORIAL-randomIntervalsKernel

// BEGIN-TUTORIAL-randomNormalKernel
struct NormalNoiseKernel
{
    ALPAKA_FN_ACC void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto out,
        uint32_t seed,
        float mean,
        float stdDev) const
    {
        auto const numElements = static_cast<uint32_t>(out.getExtents().x());

        for(auto [chunkBegin] :
            onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{Vec{0u}, numElements, Vec{chunkSize}}))
        {
            rand::engine::Philox4x32x10 engine(seed, chunkBegin / chunkSize);
            // the distribution keeps state, so each chunk has its own
            rand::distribution::NormalReal<float> normal(mean, stdDev);
            for(uint32_t idx = chunkBegin; idx < std::min(chunkBegin + chunkSize, numElements); ++idx)
                out[idx] = normal(engine);
        }
    }
};

// END-TUTORIAL-randomNormalKernel

TEMPLATE_LIST_TEST_CASE("tutorial random numbers", "[docs]", docs::test::TestBackends)
{
    auto cfg = TestType::makeDict();
    auto exec = alpaka::getExecutor(cfg);

    auto selector = onHost::makeDeviceSelector(cfg);
    if(!selector.isAvailable())
        return;
    onHost::concepts::Device auto device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue(queueKind::blocking);

    std::array<float, 8u> hostValues{};
    auto randomBuffer = onHost::allocLike(device, hostValues);

    // BEGIN-TUTORIAL-randomLaunch
    onHost::concepts::FrameSpec auto frameSpec = onHost::getFrameSpec(device, exec, randomBuffer.getExtents());
    queue.enqueue(frameSpec, KernelBundle{UniformRandomKernel{}, randomBuffer, 1234u});
    // END-TUTORIAL-randomLaunch

    onHost::memcpy(queue, hostValues, randomBuffer);
    onHost::wait(queue);

    float sum = 0.0f;
    for(auto value : hostValues)
    {
        CHECK(value >= 0.0f);
        CHECK(value < 1.0f);
        sum += value;
    }

    CHECK(sum > 0.0f);
    CHECK(sum < 8.0f);
}

TEMPLATE_LIST_TEST_CASE("tutorial random intervals", "[docs]", docs::test::TestBackends)
{
    auto cfg = TestType::makeDict();
    auto exec = alpaka::getExecutor(cfg);

    auto selector = onHost::makeDeviceSelector(cfg);
    if(!selector.isAvailable())
        return;
    onHost::concepts::Device auto device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue(queueKind::blocking);

    std::array<float, 16u> hostCo{};
    std::array<float, 16u> hostOc{};
    std::array<float, 16u> hostCc{};
    std::array<float, 16u> hostOo{};

    auto coBuffer = onHost::allocLike(device, hostCo);
    auto ocBuffer = onHost::allocLike(device, hostOc);
    auto ccBuffer = onHost::allocLike(device, hostCc);
    auto ooBuffer = onHost::allocLike(device, hostOo);

    onHost::concepts::FrameSpec auto frameSpec = onHost::getFrameSpec(device, exec, coBuffer.getExtents());
    queue.enqueue(frameSpec, KernelBundle{IntervalExamplesKernel{}, coBuffer, ocBuffer, ccBuffer, ooBuffer, 999u});

    onHost::memcpy(queue, hostCo, coBuffer);
    onHost::memcpy(queue, hostOc, ocBuffer);
    onHost::memcpy(queue, hostCc, ccBuffer);
    onHost::memcpy(queue, hostOo, ooBuffer);
    onHost::wait(queue);

    for(size_t i = 0; i < hostCo.size(); ++i)
    {
        CHECK(hostCo[i] >= 0.0f);
        CHECK(hostCo[i] < 1.0f);
        CHECK(hostOc[i] > 0.0f);
        CHECK(hostOc[i] <= 1.0f);
        CHECK(hostCc[i] >= 0.0f);
        CHECK(hostCc[i] <= 1.0f);
        CHECK(hostOo[i] > 0.0f);
        CHECK(hostOo[i] < 1.0f);
    }
}

TEMPLATE_LIST_TEST_CASE("tutorial random normal distribution", "[docs]", docs::test::TestBackends)
{
    auto cfg = TestType::makeDict();
    auto exec = alpaka::getExecutor(cfg);

    auto selector = onHost::makeDeviceSelector(cfg);
    if(!selector.isAvailable())
        return;
    onHost::concepts::Device auto device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue(queueKind::blocking);

    std::array<float, 64u> hostValues{};
    auto randomBuffer = onHost::allocLike(device, hostValues);

    // BEGIN-TUTORIAL-randomNormalLaunch
    onHost::concepts::FrameSpec auto frameSpec = onHost::getFrameSpec(device, exec, randomBuffer.getExtents());
    queue.enqueue(frameSpec, KernelBundle{NormalNoiseKernel{}, randomBuffer, 2025u, 5.0f, 2.0f});
    // END-TUTORIAL-randomNormalLaunch

    onHost::memcpy(queue, hostValues, randomBuffer);
    onHost::wait(queue);

    float mean = std::accumulate(hostValues.begin(), hostValues.end(), 0.0f) / static_cast<float>(hostValues.size());
    CHECK(mean > 4.0f);
    CHECK(mean < 6.0f);

    bool foundBelowMean = false;
    bool foundAboveMean = false;
    for(auto value : hostValues)
    {
        foundBelowMean = foundBelowMean || value < 5.0f;
        foundAboveMean = foundAboveMean || value > 5.0f;
    }
    CHECK(foundBelowMean);
    CHECK(foundAboveMean);
}

// BEGIN-TUTORIAL-piKernel
struct MonteCarloPiKernel
{
    ALPAKA_FN_ACC void operator()(onAcc::concepts::Acc auto const& acc, concepts::IMdSpan auto hits, uint32_t seed)
        const
    {
        auto uniform = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::co};

        auto const numElements = static_cast<uint32_t>(hits.getExtents().x());

        for(auto [chunkBegin] :
            onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{Vec{0u}, numElements, Vec{chunkSize}}))
        {
            rand::engine::Philox4x32x10 engine(seed, chunkBegin / chunkSize);
            for(uint32_t idx = chunkBegin; idx < std::min(chunkBegin + chunkSize, numElements); ++idx)
            {
                auto x = uniform(engine);
                auto y = uniform(engine);
                hits[idx] = (x * x + y * y <= 1.0f) ? 1u : 0u;
            }
        }
    }
};

// END-TUTORIAL-piKernel

TEMPLATE_LIST_TEST_CASE("tutorial monte carlo pi", "[docs]", docs::test::TestBackends)
{
    auto cfg = TestType::makeDict();
    auto exec = alpaka::getExecutor(cfg);

    auto selector = onHost::makeDeviceSelector(cfg);
    if(!selector.isAvailable())
        return;
    onHost::concepts::Device auto device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue(queueKind::blocking);

    constexpr uint32_t numSamples = 16384u;
    auto hitBuffer = onHost::alloc<uint32_t>(device, Vec{numSamples});
    auto hitCountBuffer = onHost::alloc<uint32_t>(device, Vec{1u});
    auto hostHitCount = onHost::allocHostLike(hitCountBuffer);

    onHost::concepts::FrameSpec auto frameSpec = onHost::getFrameSpec(device, exec, hitBuffer.getExtents());

    // BEGIN-TUTORIAL-piLaunch
    queue.enqueue(frameSpec, KernelBundle{MonteCarloPiKernel{}, hitBuffer, 2026u});
    onHost::reduce(queue, exec, 0u, hitCountBuffer, std::plus{}, hitBuffer);
    // END-TUTORIAL-piLaunch

    onHost::memcpy(queue, hostHitCount, hitCountBuffer);
    onHost::wait(queue);

    // BEGIN-TUTORIAL-piEstimate
    auto estimatedPi = 4.0f * static_cast<float>(hostHitCount[0]) / static_cast<float>(numSamples);
    // END-TUTORIAL-piEstimate

    CHECK(estimatedPi == Catch::Approx(3.14159f).margin(0.15f));
}

TEMPLATE_LIST_TEST_CASE(
    "tutorial random numbers do not depend on the number of threads",
    "[docs]",
    docs::test::TestBackends)
{
    auto cfg = TestType::makeDict();
    auto exec = alpaka::getExecutor(cfg);

    auto selector = onHost::makeDeviceSelector(cfg);
    if(!selector.isAvailable())
        return;
    onHost::concepts::Device auto device = selector.makeDevice(0);
    onHost::Queue queue = device.makeQueue(queueKind::blocking);

    // the last chunk is not full
    constexpr uint32_t numElements = 3u * chunkSize + 11u;
    auto uniformBuffer = onHost::alloc<float>(device, Vec{numElements});
    auto normalBuffer = onHost::alloc<float>(device, Vec{numElements});
    auto hitBuffer = onHost::alloc<uint32_t>(device, Vec{numElements});
    auto hostUniform = onHost::allocHostLike(uniformBuffer);
    auto hostNormal = onHost::allocHostLike(normalBuffer);
    auto hostHits = onHost::allocHostLike(hitBuffer);
    auto expectedUniform = onHost::allocHostLike(uniformBuffer);
    auto expectedNormal = onHost::allocHostLike(normalBuffer);
    auto expectedHits = onHost::allocHostLike(hitBuffer);

    // the floats are compared by their bits, -ffast-math lets the compiler assume that no value is NaN
    constexpr float invalidFloat = std::numeric_limits<float>::quiet_NaN();
    constexpr uint32_t invalidHit = std::numeric_limits<uint32_t>::max();
    auto bits = [](float value) { return std::bit_cast<uint32_t>(value); };

    auto launch = [&](auto numThreads, auto& uniformOut, auto& normalOut, auto& hitsOut)
    {
        // invalidate the outputs, so an element a launch does not write can not keep a value of the previous launch
        onHost::fill(queue, uniformBuffer, invalidFloat);
        onHost::fill(queue, normalBuffer, invalidFloat);
        onHost::fill(queue, hitBuffer, invalidHit);
        onHost::ThreadSpec const threadSpec{numThreads, 1u, exec};
        queue.enqueue(threadSpec, KernelBundle{UniformRandomKernel{}, uniformBuffer, 77u});
        queue.enqueue(threadSpec, KernelBundle{NormalNoiseKernel{}, normalBuffer, 77u, 5.0f, 2.0f});
        queue.enqueue(threadSpec, KernelBundle{MonteCarloPiKernel{}, hitBuffer, 77u});
        onHost::memcpy(queue, uniformOut, uniformBuffer);
        onHost::memcpy(queue, normalOut, normalBuffer);
        onHost::memcpy(queue, hitsOut, hitBuffer);
        onHost::wait(queue);
    };

    launch(1u, expectedUniform, expectedNormal, expectedHits);
    for(uint32_t i = 0; i < numElements; ++i)
    {
        INFO("reference element " << i);
        CHECK(bits(expectedUniform[i]) != bits(invalidFloat));
        CHECK(bits(expectedNormal[i]) != bits(invalidFloat));
        CHECK(expectedHits[i] <= 1u);
    }

    for(uint32_t numThreads : {2u, 3u, 7u, 16u})
    {
        launch(numThreads, hostUniform, hostNormal, hostHits);
        for(uint32_t i = 0; i < numElements; ++i)
        {
            INFO("threads " << numThreads << " element " << i);
            CHECK(bits(hostUniform[i]) == bits(expectedUniform[i]));
            CHECK(bits(hostNormal[i]) == bits(expectedNormal[i]));
            CHECK(hostHits[i] == expectedHits[i]);
        }
    }
}
