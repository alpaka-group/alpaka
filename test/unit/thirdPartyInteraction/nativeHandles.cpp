/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

/** @file
 *
 * These tests are shared by the CUDA, HIP and oneAPI backends.
 * The test bodies contain only alpaka code, so every backend checks the same behavior.
 * Backend specific native handles, host callbacks and native synchronization
 * are provided by the helper headers cuda.hpp, hip.hpp and oneApi.hpp.
 */

#include "cuda.hpp"
#include "hip.hpp"
#include "oneApi.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <optional>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace alpaka;

struct NoBackend
{
};

// One test instance per enabled backend and executor combination.
using EnabledBackends = std::decay_t<
    decltype(onHost::allBackends(std::tuple{api::cuda, api::hip, api::oneApi}, exec::enabledExecutors))>;
// Catch2 requires a non-empty type list, keep a marker type to skip when no backend is enabled.
using TestApis
    = std::conditional_t<std::is_same_v<EnabledBackends, std::tuple<>>, std::tuple<NoBackend>, EnabledBackends>;

/* Link a native device and queue, then check both handles and a buffer round trip.
 * Unlink the queue twice so the first call succeeds and the second throws.
 * Link the same native queue as blocking and repeat the buffer round trip.
 * Finally unlink the queue again, then the device, and reject an invalid handle.
 */
TEMPLATE_LIST_TEST_CASE("native handle link API", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // Link and unlink the native device and queue handles and verify the round trip.
        auto device = selector.linkDevice(nativeDevice);
        // getNativeHandle() returns int for CUDA/HIP and a device/context pair for SYCL, cast natively.
        CHECK(static_cast<decltype(nativeDevice)>(device.getNativeHandle()) == nativeDevice);

        auto queue = device.linkQueue(nativeQueue);
        CHECK(queue.getNativeHandle() == nativeQueue);

        constexpr int extent = 100;
        auto deviceBuffer = onHost::alloc<int>(device, extent);
        onHost::iota(queue, 0, deviceBuffer);
        std::vector<int> hostBuffer(extent);
        onHost::memcpy(queue, hostBuffer, deviceBuffer);
        onHost::wait(queue);
        for(int i = 0; i < extent; ++i)
            CHECK(hostBuffer[i] == i);

        CHECK_NOTHROW(device.unlinkQueue(nativeQueue));
        CHECK_THROWS(device.unlinkQueue(nativeQueue));

        // test linking as blocking queue
        auto blockingQueue = device.linkQueue(nativeQueue, queueKind::blocking);
        CHECK(blockingQueue.getQueueKind() == queueKind::blocking);

        auto blockingBuffer = onHost::alloc<int>(device, extent);
        onHost::iota(blockingQueue, 0, blockingBuffer);
        std::vector<int> blockingHost(extent);
        onHost::memcpy(blockingQueue, blockingHost, blockingBuffer);
        for(int i = 0; i < extent; ++i)
            CHECK(blockingHost[i] == i);

        CHECK_NOTHROW(device.unlinkQueue(nativeQueue));
        CHECK_THROWS(device.unlinkQueue(nativeQueue));
        CHECK_NOTHROW(selector.unlinkDevice(nativeDevice));
        CHECK_THROWS(selector.unlinkDevice(nativeDevice));
        auto const invalidDeviceHandle = Native::invalidDeviceHandle();
        CHECK_THROWS(selector.unlinkDevice(invalidDeviceHandle));

        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Link a native queue and submit a blocking host task through it.
 * Wait until the task started, then destroy the alpaka queue on a worker thread.
 * The destructor must not return while the task is blocked.
 * Release the task, join the thread, then check that both finished.
 */
TEMPLATE_LIST_TEST_CASE("linked queue synchronizes before destruction", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // A linked queue must block in its destructor until the linked native work is done.
        auto device = selector.linkDevice(nativeDevice);
        auto queue = device.linkQueue(nativeQueue);

        auto callback = Native::makeCallback();
        callback.submit(nativeQueue);
        callback.waitStarted();

        std::optional<decltype(queue)> queueHolder{std::move(queue)};
        std::atomic<bool> destroyed{false};
        std::thread destroyer(
            [&]
            {
                queueHolder.reset();
                destroyed.store(true, std::memory_order_release);
            });

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK_FALSE(destroyed.load(std::memory_order_acquire));

        callback.release();
        destroyer.join();
        CHECK(destroyed.load(std::memory_order_acquire));
        CHECK(callback.finished());

        CHECK_THROWS(device.unlinkQueue(nativeQueue));
        selector.unlinkDevice(nativeDevice);

        Native::synchronize(nativeQueue);
        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Link a native queue and submit a blocking host task through it.
 * Unlink the native queue so alpaka no longer owns its synchronization.
 * Destroying the alpaka queue returns immediately with the task still blocked.
 * Release the task, wait on the native queue, then check that the task finished.
 */
TEMPLATE_LIST_TEST_CASE("unlinked queue does not synchronize before destruction", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // An unlinked queue must not block in its destructor, the caller owns the native synchronization.
        auto device = selector.linkDevice(nativeDevice);
        auto queue = device.linkQueue(nativeQueue);

        auto callback = Native::makeCallback();
        callback.submit(nativeQueue);
        callback.waitStarted();

        // The caller takes the native handle back and alpaka must not synchronize it on destruction.
        device.unlinkQueue(nativeQueue);

        std::optional<decltype(queue)> queueHolder{std::move(queue)};
        queueHolder.reset();
        CHECK_FALSE(callback.finished());

        callback.release();
        Native::synchronize(nativeQueue);
        CHECK(callback.finished());

        selector.unlinkDevice(nativeDevice);

        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Link a native device and queue, then submit a blocking host task.
 * Unlink the device while the queue stays linked.
 * Destroy the queue on a worker thread and check that its destructor still blocks.
 * Release the task, join, then check that the task finished and the device unlink throws.
 */
TEMPLATE_LIST_TEST_CASE("unlinkDevice keeps live queue synchronization", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // Unlinking the device must not disable the synchronization of a still live linked queue.
        auto device = selector.linkDevice(nativeDevice);
        auto queue = device.linkQueue(nativeQueue);

        auto callback = Native::makeCallback();
        callback.submit(nativeQueue);
        callback.waitStarted();

        // Unlinking the device must not disable the synchronization of a still live queue.
        CHECK_NOTHROW(selector.unlinkDevice(nativeDevice));

        std::optional<decltype(queue)> queueHolder{std::move(queue)};
        std::atomic<bool> destroyed{false};
        std::thread destroyer(
            [&]
            {
                queueHolder.reset();
                destroyed.store(true, std::memory_order_release);
            });

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK_FALSE(destroyed.load(std::memory_order_acquire));
        CHECK_FALSE(callback.finished());

        callback.release();
        destroyer.join();
        CHECK(destroyed.load(std::memory_order_acquire));
        CHECK(callback.finished());

        CHECK_THROWS(selector.unlinkDevice(nativeDevice));

        Native::synchronize(nativeQueue);
        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Link a native device without linking an alpaka queue from it.
 * Unlink the device once and check that the call succeeds.
 * Unlink the same device again and check that it throws.
 */
TEMPLATE_LIST_TEST_CASE("unlinkDevice of an already unlinked device throws", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // Unlinking an already unlinked device must throw.
        auto device = selector.linkDevice(nativeDevice);
        // No queue is created from this device, so the first unlink only disables device-level synchronization.
        CHECK_NOTHROW(selector.unlinkDevice(nativeDevice));
        CHECK_THROWS(selector.unlinkDevice(nativeDevice));

        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Create an alpaka managed queue and submit a blocking host task to its native handle.
 * Unlinking the managed native queue must throw.
 * Destroy the managed queue on a worker thread and check that its destructor still blocks.
 * Release the task, join, then check that the destructor and the task finished.
 */
TEMPLATE_LIST_TEST_CASE("unlinkQueue keeps managed queue synchronization", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // Unlinking a managed queue must throw and must keep the destructor synchronization.
        auto device = selector.linkDevice(nativeDevice);
        auto queue = device.makeQueue();
        auto managedNative = queue.getNativeHandle();

        auto callback = Native::makeCallback();
        callback.submit(managedNative);
        callback.waitStarted();

        CHECK_THROWS(device.unlinkQueue(managedNative));

        std::optional<decltype(queue)> queueHolder{std::move(queue)};
        std::atomic<bool> destroyed{false};
        std::thread destroyer(
            [&]
            {
                queueHolder.reset();
                destroyed.store(true, std::memory_order_release);
            });

        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK_FALSE(destroyed.load(std::memory_order_acquire));
        CHECK_FALSE(callback.finished());

        callback.release();
        destroyer.join();
        CHECK(destroyed.load(std::memory_order_acquire));
        CHECK(callback.finished());

        Native::waitManaged(managedNative);
        selector.unlinkDevice(nativeDevice);

        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Create an alpaka managed device.
 * Unlink its native device handle and check that the call throws.
 */
TEMPLATE_LIST_TEST_CASE("unlinkDevice rejects a managed device", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
        auto nativeQueue = Native::makeQueueHandle(nativeDevice);

        // A managed device must be rejected by unlinkDevice.
        auto device = selector.makeDevice(0);
        CHECK_THROWS(selector.unlinkDevice(Native::toDeviceHandle(device.getNativeHandle())));

        Native::destroyQueueHandle(nativeQueue);
    }
}

/* Build a raw native stream and submit a blocking callback.
 * Destroy the linked alpaka device wrapper on a worker thread.
 * The destructor must not return while the callback is blocked.
 * Release the callback, join, then check that the device and callback finished.
 *
 * This test is skipped for OneApi because there is no device wide synchronization method available.
 */
TEMPLATE_LIST_TEST_CASE("linked device synchronizes before destruction", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        if constexpr(Native::canObserveDeviceWideSync)
        {
            auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
            auto nativeQueue = Native::makeQueueHandle(nativeDevice);

            // A linked device must block in its destructor until the linked native work is done.
            auto callback = Native::makeCallback();
            {
                auto device = selector.linkDevice(nativeDevice);

                callback.submit(nativeQueue);
                callback.waitStarted();

                std::optional<decltype(device)> deviceHolder{std::move(device)};
                std::atomic<bool> destroyed{false};
                std::thread destroyer(
                    [&]
                    {
                        deviceHolder.reset();
                        destroyed.store(true, std::memory_order_release);
                    });

                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                CHECK_FALSE(destroyed.load(std::memory_order_acquire));

                callback.release();
                destroyer.join();
                CHECK(destroyed.load(std::memory_order_acquire));
                CHECK(callback.finished());
            }

            Native::synchronize(nativeQueue);

            Native::destroyQueueHandle(nativeQueue);
        }
        else
        {
            SKIP("device wide synchronization on wrapper destruction is not observable for this API");
        }
    }
}

/* Build a raw native stream and submit a blocking callback.
 * Unlink the device before the alpaka wrapper is destroyed.
 * Destruction on a worker thread must not block, so the destructor completes at once.
 * Release the callback and wait on the native queue to prove it was still pending.
 *
 * This test is skipped for OneApi because there is no device wide synchronization method available.
 */
TEMPLATE_LIST_TEST_CASE("unlinked device does not synchronize before destruction", "[thirdPartyInteraction]", TestApis)
{
    if constexpr(std::is_same_v<TestType, NoBackend>)
    {
        SKIP("no CUDA, HIP or oneAPI executor is enabled");
    }
    else
    {
        auto cfg = TestType::makeDict();
        auto deviceSpec = onHost::makeDeviceSpec(cfg);
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        INFO(deviceSpec.getName());
        if(!selector.isAvailable())
            SKIP("No device available for " << deviceSpec.getName());

        using Api = ALPAKA_TYPEOF(deviceSpec.getApi());
        using Native = test::NativeBackend<Api>;

        if constexpr(Native::canObserveDeviceWideSync)
        {
            auto nativeDevice = Native::makeDeviceHandle(deviceSpec);
            auto nativeQueue = Native::makeQueueHandle(nativeDevice);

            // An unlinked device must not block in its destructor, the caller owns the native synchronization.
            // The callback outlives the device wrapper, so it is kept alive until the queue is synchronized below.
            auto callback = Native::makeCallback();
            {
                auto device = selector.linkDevice(nativeDevice);

                callback.submit(nativeQueue);
                callback.waitStarted();

                selector.unlinkDevice(nativeDevice);

                std::optional<decltype(device)> deviceHolder{std::move(device)};
                std::atomic<bool> destroyed{false};
                std::thread destroyer(
                    [&]
                    {
                        deviceHolder.reset();
                        destroyed.store(true, std::memory_order_release);
                    });

                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                CHECK(destroyed.load(std::memory_order_acquire));

                callback.release();
                destroyer.join();
            }

            Native::synchronize(nativeQueue);
            CHECK(callback.finished());

            Native::destroyQueueHandle(nativeQueue);
        }
        else
        {
            SKIP("device wide synchronization on wrapper destruction is not observable for this API");
        }
    }
}
