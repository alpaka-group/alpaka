/* Copyright 2026 Stefan Costea
 * SPDX-License-Identifier: MPL-2.0
 */

/* Regression test for issue #2762: with GCC 11 and 12, onHost::reduce after onHost::transformReduce in one
 * translation unit crashed the compiler while it checked the requires clause of reduce. The opposite order compiled.
 * The test therefore has its own translation unit, in which transformReduce is called first.
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <functional>
#include <type_traits>

using namespace alpaka;

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

//! Widens each value to double, so that transformReduce writes the same output type as reduce.
struct AsDouble
{
    constexpr auto operator()(concepts::Simd auto const& value) const
    {
        return pCast<double>(value);
    }
};

TEMPLATE_LIST_TEST_CASE("reduce after transformReduce", "", TestBackends)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    onHost::Queue queue = device.makeQueue();

    constexpr std::size_t numElements = 1000u;
    onHost::SharedBuffer counts = onHost::alloc<int>(device, Vec{numElements});
    onHost::SharedBuffer values = onHost::alloc<double>(device, Vec{numElements});
    onHost::fill(queue, counts, 3);
    onHost::fill(queue, values, 0.5);

    auto checkSums = [&](auto const& countSum, auto const& valueSum)
    {
        onHost::SharedBuffer hostCountSum = onHost::allocHostLike(countSum);
        onHost::SharedBuffer hostValueSum = onHost::allocHostLike(valueSum);
        onHost::memcpy(queue, hostCountSum, countSum);
        onHost::memcpy(queue, hostValueSum, valueSum);
        onHost::wait(queue);
        CHECK(*hostCountSum.data() == 3.0 * numElements);
        CHECK(*hostValueSum.data() == 0.5 * numElements);
    };

    // transformReduce first, then reduce with the same output type: with an executor ...
    onHost::SharedBuffer countSum = onHost::alloc<double>(device, Vec{std::size_t{1}});
    onHost::SharedBuffer valueSum = onHost::allocLike(device, countSum);
    onHost::transformReduce(queue, exec, 0.0, countSum, std::plus{}, AsDouble{}, counts);
    onHost::reduce(queue, exec, 0.0, valueSum, std::plus{}, values);
    checkSums(countSum, valueSum);

    // ... and with the default executor
    onHost::SharedBuffer defaultCountSum = onHost::allocLike(device, countSum);
    onHost::SharedBuffer defaultValueSum = onHost::allocLike(device, countSum);
    onHost::transformReduce(queue, 0.0, defaultCountSum, std::plus{}, AsDouble{}, counts);
    onHost::reduce(queue, 0.0, defaultValueSum, std::plus{}, values);
    checkSums(defaultCountSum, defaultValueSum);
}
