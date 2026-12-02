/* Copyright 2023 Axel Hübl, Benjamin Worpitz, Bernhard Manfred Gruber, Jan Stephan, René Widera
 * SPDX-License-Identifier: MPL-2.0
 */
#include "alpaka/api/host/OmpCollectiveQueue.hpp"
#include "eventHelper.hpp"

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

/** @file
 *
 * This tests evaluated if events in a queue follows a defined behaviour. Events used to describe dependencies
 * between queues need to guarantee that tasks not start too early.
 * If an event is re-enqueued and used again the event is not allowed to be complete before the last enqueue of the
 * event is executed on the device.
 *
 * @attention: Compared to older alpaka version the tests not using a special implementation of an emulated kernel
 * which can be triggered from the host side. For CUDA in the past a driver method `cuStreamWaitValue32()` was used and
 * for CPU there wars a different implementation. Sycl was not tested at all. This implementation is providing now a
 * unified emulated kernel which is using mapped memory to signal that a kernel which is performing a busy-wait on
 * the device kernel should finish.
 * If the usage of mapped memory is making issues at some point we should switch back to the old implementation.
 *
 * For OneApi and Intel GPUs some tests will not be performed. The GPU Arc770 used for testing provides most likely
 * only a single hardware queue and therefore kernel which has no dependencies are not executed. Most test assumes that
 * queues can run tasks concurrently even if there is already a running kernel.
 */

using namespace alpaka;
using namespace alpaka::test::event;

using TestApis = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

static constexpr auto optionalQueueKind =
#if ALPAKA_OMP
    std::tuple{queueKind::ompCollective};
#else
    std::tuple{};
#endif

static constexpr auto testQueueKinds
    = std::tuple_cat(std::tuple{queueKind::blocking, queueKind::nonBlocking}, optionalQueueKind);

struct TestEventPolicy
{
};

template<>
struct alpaka::trait::IsEventPolicy<TestEventPolicy> : std::true_type
{
};

static_assert(alpaka::concepts::EventPolicy<timing::Enabled>);
static_assert(alpaka::concepts::QueuePolicy<timing::Enabled>);
static_assert(alpaka::concepts::Policy<timing::Enabled>);
static_assert(alpaka::concepts::Policy<TestEventPolicy>);

template<typename... T_Policies>
concept CanInstantiatePolicyList = requires { typename PolicyList<T_Policies...>; };

static_assert(CanInstantiatePolicyList<>);
static_assert(!CanInstantiatePolicyList<TestEventPolicy, TestEventPolicy>);

constexpr auto defaultEventPolicies = onHost::EventPolicyList{};
static_assert(alpaka::concepts::EventPolicyList<decltype(defaultEventPolicies)>);
static_assert(defaultEventPolicies.getTiming() == timing::disabled);

constexpr auto testEventPolicies = onHost::EventPolicyList{timing::enabled, TestEventPolicy{}};
static_assert(alpaka::concepts::EventPolicyList<decltype(testEventPolicies)>);
static_assert(!alpaka::concepts::EventPolicyList<TestEventPolicy>);
static_assert(testEventPolicies.getTiming() == timing::enabled);
static_assert(testEventPolicies.hasPolicy(TestEventPolicy{}));
static_assert(!testEventPolicies.hasPolicy(timing::disabled));

template<typename T_Queue, typename T_Event>
concept CanEnqueueEvent = requires(T_Queue const& queue, T_Event const& event) { queue.enqueue(event); };

template<typename T_Queue, typename... T_Policies>
concept CanMakeEvent = requires(T_Queue const& queue, T_Policies... policies) { queue.makeEvent(policies...); };

/** This test takes care that kernel in different queues can run concurrent and if we can communicate between host and
 * the device via mapped memory. Even if the concurrent queue test says true it could be that kernels can run under the
 * condition we test concurrent but if too many blocking kernel are enqueued they can not run concurrent.
 */
TEMPLATE_LIST_TEST_CASE("device analysis", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());

    bool hasCQueue = detectConcurrentQueue(device);
    INFO("Concurrent kernel queue detected: " << (hasCQueue ? "yes" : "no"));
    if(hasCQueue)
        CHECK(hasCQueue);
    else
        CHECK_FALSE(hasCQueue);

    bool supportMappedMemTrigger = mappedMemTriggerDetection(device);
    INFO("Can trigger via mapped memory: " << (supportMappedMemTrigger ? "yes" : "no"));
    if(supportMappedMemTrigger)
        CHECK(supportMappedMemTrigger);
    else
        CHECK_FALSE(supportMappedMemTrigger);
}

TEMPLATE_LIST_TEST_CASE("event creation and enqueue", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());

    onHost::Queue queue = device.makeQueue();
    onHost::Event ev = device.makeEvent(onHost::EventPolicyList{TestEventPolicy{}});
    CHECK(ev.getPolicyList().hasPolicy(TestEventPolicy{}));
    queue.enqueue(ev);
    onHost::wait(ev);
    CHECK(ev.isComplete() == true);
}

struct EmptyTimingKernel
{
    ALPAKA_FN_ACC void operator()(onAcc::concepts::Acc auto const&) const
    {
    }
};

TEMPLATE_LIST_TEST_CASE("timing-enabled events measure queued work", "", TestApis)
{
    auto [device, executor] = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto queue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
    auto untimedQueue = device.makeQueue();
    auto start = device.makeEvent(timing::enabled);
    auto end = device.makeEvent(timing::enabled);
    auto untimedEvent = device.makeEvent(timing::disabled);
    onHost::concepts::FrameSpec auto const frameSpec = onHost::getFrameSpec(device, executor, Vec{1u});

    static_assert(ALPAKA_TYPEOF(queue.getTiming()){} == timing::enabled);
    static_assert(ALPAKA_TYPEOF(start.getTiming()){} == timing::enabled);
    static_assert(ALPAKA_TYPEOF(untimedEvent.getTiming()){} == timing::disabled);
    static_assert(!CanEnqueueEvent<ALPAKA_TYPEOF(untimedQueue), ALPAKA_TYPEOF(start)>);
    static_assert(!CanMakeEvent<ALPAKA_TYPEOF(queue), timing::Enabled>);
    static_assert(!CanMakeEvent<ALPAKA_TYPEOF(queue), timing::Disabled>);

    queue.enqueue(start);
    queue.enqueue(frameSpec, KernelBundle{EmptyTimingKernel{}});
    queue.enqueue(end);

    auto const elapsed = onHost::getElapsedTime(start, end);
    CHECK(elapsed >= std::chrono::duration<double>::zero());
}

TEMPLATE_LIST_TEST_CASE("elapsed-time query waits for both events", "", TestApis)
{
    // This test makes the end timing event finish before the start event by using two separate queues.
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    auto startQueue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
    auto endQueue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
    auto start = device.makeEvent(timing::enabled);
    auto end = device.makeEvent(timing::enabled);

    std::promise<void> releaseStartPromise;
    auto releaseStart = releaseStartPromise.get_future().share();
    startQueue.enqueueHostFn([releaseStart]() { releaseStart.wait(); });
    startQueue.enqueue(start);
    endQueue.enqueue(end);
    // This ensures that the end event completes before getElapsedTime is called.
    onHost::wait(end);

    std::promise<void> elapsedStartedPromise;
    auto elapsedStarted = elapsedStartedPromise.get_future();
    auto elapsedFuture = std::async(
        std::launch::async,
        [&]()
        {
            elapsedStartedPromise.set_value();
            return onHost::getElapsedTime(start, end);
        });
    elapsedStarted.wait();

    // The start queue is blocked, so getElapsedTime should remain blocked in the asynchronous task.
    auto const elapsedStatus = elapsedFuture.wait_for(std::chrono::milliseconds{100});
    CHECK(elapsedStatus == std::future_status::timeout);

    // Release the start queue task.
    releaseStartPromise.set_value();
    // Since the start event is no longer blocked, getElapsedTime should continue and return the measurement.
    auto const elapsed = elapsedFuture.get();
    CHECK(alpaka::math::abs(elapsed) >= std::chrono::milliseconds{100});
}

TEST_CASE("host elapsed-time query rejects unrecorded events", "")
{
    auto device = onHost::makeHostDevice();
    auto queue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
    auto recorded = device.makeEvent(timing::enabled);
    auto unrecorded = device.makeEvent(timing::enabled);

    queue.enqueue(recorded);
    onHost::wait(recorded);

    CHECK_THROWS_AS(onHost::getElapsedTime(unrecorded, recorded), std::logic_error);
    CHECK_THROWS_AS(onHost::getElapsedTime(recorded, unrecorded), std::logic_error);
    CHECK_THROWS_AS(onHost::getElapsedTime(unrecorded, unrecorded), std::logic_error);
}

TEMPLATE_LIST_TEST_CASE("queue-created timing-enabled events measure queued work", "", TestApis)
{
    auto [device, executor] = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto queue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
    auto start = queue.makeEvent(TestEventPolicy{});
    auto end = queue.makeEvent();
    onHost::concepts::FrameSpec auto const frameSpec = onHost::getFrameSpec(device, executor, Vec{1u});

    static_assert(ALPAKA_TYPEOF(start.getTiming()){} == timing::enabled);
    static_assert(ALPAKA_TYPEOF(end.getTiming()){} == timing::enabled);
    CHECK(start.getPolicyList().hasPolicy(TestEventPolicy{}));

    queue.enqueue(start);
    queue.enqueue(frameSpec, KernelBundle{EmptyTimingKernel{}});
    queue.enqueue(end);

    auto const elapsed = onHost::getElapsedTime(start, end);
    CHECK(elapsed >= std::chrono::duration<double>::zero());
}

TEMPLATE_LIST_TEST_CASE("timing-enabled events include host tasks", "", TestApis)
{
    auto [device, executor] = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto queue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
    auto start = device.makeEvent(timing::enabled);
    auto end = device.makeEvent(timing::enabled);
    onHost::concepts::FrameSpec auto const frameSpec = onHost::getFrameSpec(device, executor, Vec{1u});
    constexpr auto hostTaskDuration = std::chrono::seconds{1};

    queue.enqueue(start);
    queue.enqueue(frameSpec, KernelBundle{EmptyTimingKernel{}});
    queue.enqueueHostFn([hostTaskDuration]() { std::this_thread::sleep_for(hostTaskDuration); });
    queue.enqueue(frameSpec, KernelBundle{EmptyTimingKernel{}});
    queue.enqueue(end);

    auto const elapsed = onHost::getElapsedTime(start, end);
    CHECK(elapsed > hostTaskDuration);
}

TEMPLATE_LIST_TEST_CASE("basic queue wait for event", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());

    onHost::Queue queue0 = device.makeQueue();
    onHost::Queue queue1 = device.makeQueue();
    onHost::Event ev = device.makeEvent();
    CHECK(ev.isComplete() == true);
    queue0.enqueue(ev);
    onHost::wait(ev);
    CHECK(ev.isComplete() == true);
    queue0.enqueueHostFn([]() { std::this_thread::sleep_for(std::chrono::milliseconds(100u)); });
    queue0.enqueue(ev);
    queue1.waitFor(ev);
    onHost::wait(queue1);
    CHECK(ev.isComplete() == true);
}

TEMPLATE_LIST_TEST_CASE("wait for event enqueued concurrently on a queue with a long-running host task", "", TestApis)
{
    auto testSingleQueueKind = [&](auto queueKind)
    {
        DYNAMIC_SECTION("Ran with the following queueKind: " << alpaka::onHost::getName(queueKind))
        {
            onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());

            onHost::Queue producerQueue = device.makeQueue(queueKind);
            onHost::Queue consumerQueue = device.makeQueue(queueKind);
            onHost::Event event = device.makeEvent();
            std::atomic_bool hostTaskDoneSignal = false;
            std::promise<void> hostTaskStartSignalPromise;
            auto hostTaskStartSignalFuture = hostTaskStartSignalPromise.get_future();
            std::jthread hostTaskEnqueueThread(
                [&]
                {
                    producerQueue.enqueueHostFn(
                        [&]
                        {
                            // signal to the outside host thread, that the enqueued host function has started
                            hostTaskStartSignalPromise.set_value();
                            // some duration of waiting say 100ms sleep
                            // set some boolean global flag
                            std::this_thread::sleep_for(std::chrono::milliseconds(100u));
                            hostTaskDoneSignal.store(true);
                        });
                });
            // make sure that the long-running task was actually started
            hostTaskStartSignalFuture.wait();
            // if the implementation is correct the producerQueue has to block until hostTaskDoneSignal is true
            producerQueue.enqueue(event);
            consumerQueue.waitFor(event);
            onHost::wait(consumerQueue);
            REQUIRE(hostTaskDoneSignal.load());
        }
        return 0;
    };
    onHost::executeForEach(testSingleQueueKind, testQueueKinds);
}

TEMPLATE_LIST_TEST_CASE("wait for event preserves consumer queue order", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    INFO(device.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SKIP(
            "Event tests can not be executed with " << device.getName()
                                                    << " because the device does not support concurrent queues.");
    }
    if(device.getApi() == api::oneApi && device.getDeviceKind() == deviceKind::intelGpu)
    {
        SKIP("Skip test for " << device.getName() << " because the test is typically deadlocking.");
    }

    auto testSingleQueueKind = [&](auto queueKind)
    {
        DYNAMIC_SECTION("Ran with the following queueKind: " << alpaka::onHost::getName(queueKind))
        {
            alpaka::onHost::Queue producerQueue = device.makeQueue(queueKind::nonBlocking);
            alpaka::onHost::Queue consumerQueue = device.makeQueue(queueKind);

            auto produceKernel = TriggerKernel{device};
            onHost::Event event = device.makeEvent();

            std::promise<void> releaseEventPromise;
            auto releaseEventFuture = releaseEventPromise.get_future().share();
            // producer queue must be non-blocking
            produceKernel.submit(producerQueue);

            producerQueue.enqueue(event);

            std::atomic_bool consumerTaskDoneSignal = false;
            std::promise<void> consumerTaskStartSignalPromise;
            auto consumerTaskStartSignalFuture = consumerTaskStartSignalPromise.get_future();
            std::jthread consumerTaskEnqueueThread(
                [&]
                {
                    consumerQueue.enqueueHostFn(
                        [&]
                        {
                            consumerTaskStartSignalPromise.set_value();
                            std::this_thread::sleep_for(std::chrono::milliseconds(100u));
                            consumerTaskDoneSignal.store(true);
                        });
                });

            consumerTaskStartSignalFuture.wait();
            std::jthread eventReleaseThread(
                [&]
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10u));
                    produceKernel.trigger();
                });

            // Waiting for the event must not overtake the consumer queue's preceding host task.
            consumerQueue.waitFor(event);
            if constexpr(queueKind.isBlocking())
                REQUIRE(consumerTaskDoneSignal.load());
            else
            {
                std::promise<bool> observerTaskResultPromise;
                auto observerTaskResultFuture = observerTaskResultPromise.get_future();
                consumerQueue.enqueueHostFn([&]
                                            { observerTaskResultPromise.set_value(consumerTaskDoneSignal.load()); });
                REQUIRE(observerTaskResultFuture.get());
            }
        }
        return 0;
    };
    onHost::executeForEach(testSingleQueueKind, testQueueKinds);
}

TEMPLATE_LIST_TEST_CASE("deferred host task preserves queue order", "", TestApis)
{
    auto testSingleQueueKind = [&](auto queueKind)
    {
        DYNAMIC_SECTION("Ran with the following queueKind: " << alpaka::onHost::getName(queueKind))
        {
            onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
            onHost::Queue queue = device.makeQueue(queueKind);

            std::atomic_bool hostTaskDoneSignal = false;
            std::promise<void> hostTaskStartSignalPromise;
            auto hostTaskStartSignalFuture = hostTaskStartSignalPromise.get_future();
            std::jthread hostTaskEnqueueThread(
                [&]
                {
                    queue.enqueueHostFn(
                        [&]
                        {
                            // Ensure that the deferred task is enqueued while this task is still running.
                            hostTaskStartSignalPromise.set_value();
                            std::this_thread::sleep_for(std::chrono::milliseconds(100u));
                            hostTaskDoneSignal.store(true);
                        });
                });

            hostTaskStartSignalFuture.wait();
            std::promise<bool> deferredTaskResultPromise;
            auto deferredTaskResultFuture = deferredTaskResultPromise.get_future();
            // A deferred host task may execute after later queue operations, but never before an earlier task.
            // In particular, a blocking queue must finish the running task before submitting this callback.
            queue.enqueueHostFnDeferred([&] { deferredTaskResultPromise.set_value(hostTaskDoneSignal.load()); });

            REQUIRE(deferredTaskResultFuture.get());
        }
        return 0;
    };
    onHost::executeForEach(testSingleQueueKind, testQueueKinds);
}

TEMPLATE_LIST_TEST_CASE("test trigger event", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }

    onHost::Queue queue = device.makeQueue();
    auto k = TriggerKernel{device};
    k.submit(queue);
    // we will deadlock here in case the GPU cannot see the state change
    k.trigger();
    k.wait();
    CHECK(k.assumeComplete());
}

TEMPLATE_LIST_TEST_CASE("eventTestShouldBeFalseWhileInQueueAndTrueAfterBeingProcessed", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }

    onHost::Queue q1 = device.makeQueue();
    auto k = TriggerKernel{device};

    k.submit(q1);
    REQUIRE(k.assumeNotComplete());

    k.trigger();
    k.wait();
    REQUIRE(k.assumeComplete());
}

TEMPLATE_LIST_TEST_CASE("eventReEnqueueShouldBePossibleIfNobodyWaitsFor", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }
    if(deviceSpec.getApi() == api::oneApi && deviceSpec.getDeviceKind() == deviceKind::intelGpu)
    {
        SUCCEED("Skip test for " << deviceSpec.getName() << " because the test is typically deadlocking.");
        return;
    }

    onHost::Queue q1 = device.makeQueue();
    auto k1 = TriggerKernel{device};
    auto k2 = TriggerKernel{device};
    auto e1 = device.makeEvent();
    REQUIRE(k1.assumeComplete());

    k1.submit(q1);
    // wait to detect if the kernel ends before we trigger the end
    std::this_thread::sleep_for(std::chrono::milliseconds(500u));
    // q1 = [k1]
    REQUIRE(k1.assumeNotComplete());

    q1.enqueue(e1);
    // q1 = [k1, e1]
    REQUIRE(k1.assumeNotComplete());
    REQUIRE(!e1.isComplete());

    k2.submit(q1);
    // q1 = [k1, e1, k2]
    REQUIRE(k1.assumeNotComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(k2.assumeNotComplete());

    // re-enqueue should be possible
    q1.enqueue(e1);
    // q1 = [k1, k2, e1]
    REQUIRE(k1.assumeNotComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(!e1.isComplete());

    k1.trigger();
    // q1 = [k2, e1]
    REQUIRE(k1.assumeComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(!e1.isComplete());

    k2.trigger();
    // q1 = [e1]
    REQUIRE(k2.assumeComplete());
    onHost::wait(e1);
    REQUIRE(e1.isComplete());
}

TEMPLATE_LIST_TEST_CASE("eventReEnqueueShouldBePossibleIfSomeoneWaitsFor", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }
    if(deviceSpec.getApi() == api::oneApi && deviceSpec.getDeviceKind() == deviceKind::intelGpu)
    {
        SUCCEED("Skip test for " << deviceSpec.getName() << " because the test is typically deadlocking.");
        return;
    }

    onHost::Queue q1 = device.makeQueue();
    onHost::Queue q2 = device.makeQueue();
    auto k1 = TriggerKernel{device};
    auto k2 = TriggerKernel{device};
    auto e1 = device.makeEvent();
    auto e2 = device.makeEvent();

    k1.submit(q1);
    // q1 = [k1]
    REQUIRE(k1.assumeNotComplete());

    q1.enqueue(e1);
    // q1 = [k1, e1]
    REQUIRE(k1.assumeNotComplete());
    REQUIRE(!e1.isComplete());

    k2.submit(q1);
    // q1 = [k1, e1, k2]
    REQUIRE(k1.assumeNotComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(k2.assumeNotComplete());

    // wait for e1
    q2.waitFor(e1);
    // q2 = [->e1]

    q2.enqueue(e2);
    // q2 = [->e1, e2]
    REQUIRE(!e2.isComplete());

    // re-enqueue should be possible
    q1.enqueue(e1);
    // q1 = [k1, e1, k2, e1_new]
    // q2 = [->e1, e2]
    REQUIRE(k1.assumeNotComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(!e2.isComplete());

    k1.trigger();
    // q1 = [k2, e1_new]
    // q2 = []
    REQUIRE(k1.assumeComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(e2.isComplete());

    k2.trigger();
    // q1 = []
    // q2 = []
    REQUIRE(k2.assumeComplete());
    onHost::wait(e1);
    REQUIRE(e1.isComplete());
    onHost::wait(e2);
    REQUIRE(e2.isComplete());
}

TEMPLATE_LIST_TEST_CASE("waitForEventThatAlreadyFinishedShouldBeSkipped", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }
    if(deviceSpec.getApi() == api::oneApi && deviceSpec.getDeviceKind() == deviceKind::intelGpu)
    {
        SUCCEED("Skip test for " << deviceSpec.getName() << " because the test is typically deadlocking.");
        return;
    }

    onHost::Queue q1 = device.makeQueue();
    onHost::Queue q2 = device.makeQueue();
    auto k1 = TriggerKernel{device};
    auto k2 = TriggerKernel{device};
    auto e1 = device.makeEvent();

    // 1. kernel k1 is enqueued into queue q1
    k1.submit(q1);
    // q1 = [k1]

    // 2. event e1 is enqueued into queue q1
    q1.enqueue(e1);
    // q1 = [k1, e1]

    // 3. kernel k2 is enqueued into queue q2
    k2.submit(q2);
    // q2 = [k2]

    // 4. q2 waits for e1
    q2.waitFor(e1);
    // q2 = [k2, ->e1]

    // 5. kernel k1 finishes
    k1.trigger();
    // q1 = [e1]
    // q2 = [k2, ->e1]

    // 6. e1 is finished
    onHost::wait(e1);
    // q1 = []
    // q2 = [k2, ->e1]
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(e1.isComplete());

    // 7. e1 is re-enqueued again but this time into q2
    q2.enqueue(e1);

    // q2 = [k2, ->e1, e1]
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(!e1.isComplete());

    // 8. k2 is triggered
    k2.trigger();
    // q2 = [e1]
    REQUIRE(k2.assumeComplete());

    // 9. e1 had already been signaled, so there should not be waited even though the event is now reused within
    // q2 and its current state is 'unfinished' again. q2 = [e1]

    // Both queues should successfully finish
    onHost::wait(q1);
    onHost::wait(q2);
}

TEMPLATE_LIST_TEST_CASE("evReEnqueueWithSomeoneWaitsForEventInOrderLifetimeRelease", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }
    if(deviceSpec.getApi() == api::oneApi && deviceSpec.getDeviceKind() == deviceKind::intelGpu)
    {
        SUCCEED("Skip test for " << deviceSpec.getName() << " because the test is typically deadlocking.");
        return;
    }

    onHost::Queue q1 = device.makeQueue();
    onHost::Queue q2 = device.makeQueue();
    onHost::Queue q3 = device.makeQueue();
    auto k1First = TriggerKernel{device};
    auto k1Second = TriggerKernel{device};
    auto k2 = TriggerKernel{device};
    auto k3 = TriggerKernel{device};
    auto e1 = device.makeEvent();
    auto e2 = device.makeEvent();
    auto e3 = device.makeEvent();

    k1First.submit(q1);
    // q1 = [k1First]
    q1.enqueue(e1);
    // q1 = [k1First, e1]
    k2.submit(q2);
    // q2 = [k2]
    REQUIRE(k1First.assumeNotComplete());

    q2.waitFor(e1);
    // q2 = [k2,->e1]
    q2.enqueue(e2);
    // q2 = [k2,->e1, e2]
    k1Second.submit(q1);
    q1.enqueue(e1);
    // q1 = [k1First, e1, k1Second, e1_new]
    k3.submit(q3);
    q3.waitFor(e1);
    // q3 = [k3, ->e1]
    q3.enqueue(e3);
    // q3 = [k3, ->e1, e3]

    // q1 = [k1First,e1,k1Second,e1_new]
    // q2 = [k2,->e1,e2]
    // q3 = [k3,->e1_new,e3]
    REQUIRE(k1First.assumeNotComplete());
    REQUIRE(k1Second.assumeNotComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(k3.assumeNotComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(!e2.isComplete());
    REQUIRE(!e3.isComplete());

    k3.trigger();
    // q1 = [k1First,e1,k1Second,e1_new]
    // q2 = [k2,->e1,e2]
    // q3 = [->e1_new,e3]
    REQUIRE(k1First.assumeNotComplete());
    REQUIRE(k1Second.assumeNotComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(k3.assumeComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(!e2.isComplete());
    REQUIRE(!e3.isComplete());

    k2.trigger();
    // q1 = [k1First,e1,k1Second,e1_new]
    // q2 = [->e1,e2]
    // q3 = [->e1_new,e3]
    REQUIRE(k1First.assumeNotComplete());
    REQUIRE(k1Second.assumeNotComplete());
    REQUIRE(k2.assumeComplete());
    REQUIRE(k3.assumeComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(!e2.isComplete());
    REQUIRE(!e3.isComplete());

    // After the kernel k1First is released e3 is not allowed to be ready because q3 depends on the oldest e1_new
    // state.
    k1First.trigger();
    // q1 = [k1Second,e1_new]
    // q2 = []
    // q3 = [->e1_new,e3]
    REQUIRE(k1First.assumeComplete());
    REQUIRE(k1Second.assumeNotComplete());
    REQUIRE(k2.assumeComplete());
    REQUIRE(k3.assumeComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(e2.isComplete());
    REQUIRE(!e3.isComplete());

    k1Second.trigger();
    // q1 = []
    // q2 = []
    // q3 = []
    REQUIRE(k1First.assumeComplete());
    REQUIRE(k1Second.assumeComplete());
    REQUIRE(k2.assumeComplete());
    REQUIRE(k3.assumeComplete());
    REQUIRE(e1.isComplete());
    REQUIRE(e2.isComplete());
    REQUIRE(e3.isComplete());
}

TEMPLATE_LIST_TEST_CASE("EventOutOfOrderLifetimeRelease", "", TestApis)
{
    auto cfg = TestType::makeDict();
    auto deviceSpec = onHost::DeviceSpec{cfg};

    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SUCCEED("No device available for " << deviceSpec.getName());
        return;
    }

    onHost::Device device = devSelector.makeDevice(0);
    INFO(deviceSpec.getApi().getName() << " on " << device.getName());

    bool hasConcurrentKernelQueues = checkIfDeviceCanExecuteEventTests(device);
    if(!hasConcurrentKernelQueues)
    {
        /* We cannot execute the event tests with OneApi on Intel GPU because the emulated kernel trigger via another
         * kernel in a separate queue. The second reason is that kernel, memory operation enqueued in different queues
         * will not run out of order which is assumed for some of the tests.
         */
        SUCCEED(
            "Event tests can not be executed with " << deviceSpec.getName()
                                                    << " because the device does not support concurrent queues.");
        return;
    }
    if(deviceSpec.getApi() == api::oneApi && deviceSpec.getDeviceKind() == deviceKind::intelGpu)
    {
        SUCCEED("Skip test for " << deviceSpec.getName() << " because the test is typically deadlocking.");
        return;
    }

    onHost::Queue q1 = device.makeQueue();
    onHost::Queue q2 = device.makeQueue();
    onHost::Queue q3 = device.makeQueue();
    auto k1First = TriggerKernel{device};
    auto k2 = TriggerKernel{device};
    auto e1 = device.makeEvent();
    auto e2 = device.makeEvent();
    auto e3 = device.makeEvent();

    k1First.submit(q1);
    // q1 = [k1First]
    q1.enqueue(e1);
    // q1 = [k1First, e1]
    k2.submit(q2);
    // q2 = [k2]
    REQUIRE(k1First.assumeNotComplete());

    q3.waitFor(e1);
    // q3 = [->e1]
    q3.enqueue(e3);
    // q3 = [->e1, e3]

    q2.enqueue(e1);
    // q2 = [k2, e1_new]

    q2.enqueue(e2);
    // q1 = [k1First,e1]
    // q2 = [k2,e1_new,e2]
    // q3 = [->e1,e3]

    REQUIRE(k1First.assumeNotComplete());
    REQUIRE(k2.assumeNotComplete());
    REQUIRE(!e1.isComplete());
    REQUIRE(!e2.isComplete());
    REQUIRE(!e3.isComplete());


    // We release first the kernel which is blocking the most recent enqueue of event e1.
    // q3 is not allowed to be freed because this queue depends on the oldest enqueue of e1.
    k2.trigger();
    // q1 = [k1First,e1]
    // q2 = []
    // q3 = [->e1,e3]

    REQUIRE(k1First.assumeNotComplete());
    REQUIRE(k2.assumeComplete());
    REQUIRE(e1.isComplete());
    REQUIRE(e2.isComplete());
    REQUIRE(!e3.isComplete());

    k1First.trigger();
    // q1 = []
    // q2 = []
    // q3 = []

    REQUIRE(k1First.assumeComplete());
    REQUIRE(k2.assumeComplete());
    REQUIRE(e1.isComplete());
    REQUIRE(e2.isComplete());
    REQUIRE(e3.isComplete());

    onHost::wait(q1);
    onHost::wait(q2);
    onHost::wait(q3);
}

#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP

/** @file
 *
 * The CUDA and HIP events track their state, so that alpaka can answer without asking the runtime about an event that
 * was never recorded or was already found complete. The tests below check the tracked state after each operation. Some
 * of them call the single steps of the functions that record, query and wait for an event one at a time, in the order
 * in which different threads could call them.
 */

/** Reads the state that alpaka tracks for a CUDA/HIP event, and calls the single steps of its record(),
 * isEventComplete() and wait(): the event declares it as a friend.
 */
struct alpaka::test::EventStateAccess
{
    static auto state(auto const& event)
    {
        return event.state();
    }

    //! What isEventComplete() and wait() read before they call the runtime.
    static auto read(auto const& event)
    {
        return event.m_state.load();
    }

    //! What isEventComplete() and wait() do after the runtime has answered that the event is complete.
    static void markAsComplete(auto const& event, auto seen)
    {
        event.markAsComplete(seen);
    }

    //! What record() does before and after it calls the runtime.
    static void recordBegin(auto& event)
    {
        event.recordBegin();
    }

    static void recordEnd(auto& event)
    {
        event.recordEnd();
    }

    //! Replaces the native event with the given one, and returns the one that was there.
    template<typename T_NativeEvent>
    static auto exchangeNativeEvent(auto& event, T_NativeEvent nativeEvent) -> T_NativeEvent
    {
        return std::exchange(event.m_nativeEvent, nativeEvent);
    }
};

//! Blocks the queue with a host task until release() is called.
class QueueBlocker
{
public:
    explicit QueueBlocker(auto& queue)
    {
        queue.enqueueHostFn([future = m_promise.get_future().share()]() { future.wait(); });
    }

    void release()
    {
        m_promise.set_value();
    }

private:
    std::promise<void> m_promise;
};

using Access = alpaka::test::EventStateAccess;

template<typename T_Event>
inline constexpr bool isCudaHipEvent = false;

template<typename T_Device>
inline constexpr bool isCudaHipEvent<onHost::unifiedCudaHip::Event<T_Device>> = true;

//! Whether the events of the given device are CUDA/HIP events, that track their state.
template<typename T_Device>
inline constexpr bool tracksEventState
    = isCudaHipEvent<std::remove_cvref_t<decltype(*std::declval<T_Device&>().makeEvent().get())>>;

TEMPLATE_LIST_TEST_CASE("event state: the event is aligned to a cache line", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        using NativeEvent = std::remove_cvref_t<decltype(*device.makeEvent().get())>;
        STATIC_REQUIRE(alignof(NativeEvent) == alpaka::core::kCacheLineSize);
        STATIC_REQUIRE(sizeof(NativeEvent) == alpaka::core::kCacheLineSize);
        // the events are allocated with std::make_shared, which must respect the alignment
        for(int i = 0; i < 16; ++i)
        {
            auto event = device.makeEvent();
            REQUIRE(reinterpret_cast<std::uintptr_t>(event.get()) % alpaka::core::kCacheLineSize == 0u);
        }
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: a new event is empty", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        REQUIRE(Access::state(impl) == Event::kEmpty);
        REQUIRE(impl.empty());
        REQUIRE(not impl.cachedPending());
        REQUIRE(not impl.cachedComplete());
        REQUIRE(event.isComplete());
        REQUIRE(Access::state(impl) == Event::kEmpty);
        // waiting for an event that was never recorded returns immediately
        onHost::wait(event);
        REQUIRE(Access::state(impl) == Event::kEmpty);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: an event is pending until it is seen complete", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto queue = device.makeQueue(queueKind::nonBlocking);
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        {
            QueueBlocker blocker(queue);
            queue.enqueue(event);
            REQUIRE(Access::state(impl) == Event::kPending);
            REQUIRE(not impl.empty());
            REQUIRE(impl.cachedPending());
            REQUIRE(not impl.cachedComplete());
            REQUIRE(event.isComplete() == false);
            REQUIRE(Access::state(impl) == Event::kPending);
            blocker.release();
        }
        onHost::wait(queue);
        // the work of the queue is done, but alpaka has not asked the runtime about the event yet: it is still pending
        REQUIRE(Access::state(impl) == Event::kPending);
        REQUIRE(event.isComplete());
        REQUIRE(Access::state(impl) == Event::kComplete);
        REQUIRE(not impl.empty());
        REQUIRE(not impl.cachedPending());
        REQUIRE(impl.cachedComplete());
        REQUIRE(event.isComplete());

        // recording the event again makes it pending again
        {
            QueueBlocker blocker(queue);
            queue.enqueue(event);
            REQUIRE(Access::state(impl) == Event::kPending);
            REQUIRE(event.isComplete() == false);
            blocker.release();
        }
        // waiting for the event marks it as complete
        onHost::wait(event);
        REQUIRE(Access::state(impl) == Event::kComplete);
        REQUIRE(event.isComplete());
        // a queue can be made to wait for an event that is already complete
        queue.waitFor(event);
        onHost::wait(queue);
        REQUIRE(Access::state(impl) == Event::kComplete);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: the state is unknown after the native handle is given out", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto queue = device.makeQueue(queueKind::nonBlocking);
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        queue.enqueue(event);
        onHost::wait(queue);
        REQUIRE(event.isComplete());
        REQUIRE(Access::state(impl) == Event::kComplete);

        // once the native handle is out, the event can be recorded without alpaka noticing
        [[maybe_unused]] auto const handle = event.getNativeHandle();
        REQUIRE(Access::state(impl) == Event::kUnknown);
        REQUIRE(not impl.empty());
        REQUIRE(not impl.cachedPending());
        REQUIRE(not impl.cachedComplete());

        // the state stays unknown, also when the event is recorded through alpaka, and the runtime is asked
        {
            QueueBlocker blocker(queue);
            queue.enqueue(event);
            REQUIRE(Access::state(impl) == Event::kUnknown);
            REQUIRE(event.isComplete() == false);
            blocker.release();
        }
        onHost::wait(queue);
        REQUIRE(event.isComplete());
        REQUIRE(Access::state(impl) == Event::kUnknown);
        onHost::wait(event);
        REQUIRE(Access::state(impl) == Event::kUnknown);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: an event enqueued in a blocking queue is complete", "", TestApis)
{
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto queue = device.makeQueue(queueKind::blocking);
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        // a blocking queue waits for the event after recording it
        queue.enqueue(event);
        REQUIRE(Access::state(impl) == Event::kComplete);
        REQUIRE(event.isComplete());
        queue.waitFor(event);
        onHost::wait(queue);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: overlapping records", "", TestApis)
{
    // Several threads (A to D) record the same event at the same time. The steps of their calls are made one at a
    // time, without the calls to the runtime in between.
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        Access::recordBegin(impl); // A
        REQUIRE(Access::state(impl) == Event::kWorking);
        Access::recordBegin(impl); // B
        REQUIRE(Access::state(impl) == Event::kWorking + 1u);
        Access::recordBegin(impl); // C
        REQUIRE(Access::state(impl) == Event::kWorking + 2u);
        REQUIRE(not impl.empty());
        REQUIRE(not impl.cachedPending());
        REQUIRE(not impl.cachedComplete());
        Access::recordEnd(impl); // C
        Access::recordEnd(impl); // B is done, A is still calling the runtime
        REQUIRE(Access::state(impl) == Event::kWorking);
        {
            // B asks whether the event is complete, and the runtime says it is: the answer must not be remembered,
            // because the record of A is not done
            auto const seen = Access::read(impl);
            Access::markAsComplete(impl, seen);
            REQUIRE(Access::state(impl) == Event::kWorking);
            // the same through the functions that ask the runtime (for the runtime the event was never recorded)
            REQUIRE(event.isComplete());
            onHost::wait(event);
            REQUIRE(Access::state(impl) == Event::kWorking);
        }
        // a record that starts before the last one in progress is done
        Access::recordBegin(impl); // D
        REQUIRE(Access::state(impl) == Event::kWorking + 1u);
        Access::recordEnd(impl); // D
        REQUIRE(Access::state(impl) == Event::kWorking);
        Access::recordEnd(impl); // A is done
        // the event becomes pending only when no record is in progress
        REQUIRE(Access::state(impl) == Event::kPending);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: the event is recorded again after the runtime has answered", "", TestApis)
{
    // A thread that queries or waits for the event reads the state, asks the runtime, and then marks the event as
    // complete. If the event is recorded again after the state was read, the answer of the runtime is about the
    // previous record, and the new one must not be marked as complete.
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto queue = device.makeQueue(queueKind::nonBlocking);
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        queue.enqueue(event);
        onHost::wait(queue);
        REQUIRE(Access::state(impl) == Event::kPending);

        SECTION("the event is recorded again, and the call that records it has returned")
        {
            auto const seen = Access::read(impl);
            {
                QueueBlocker blocker(queue);
                queue.enqueue(event);
                // the state is "pending" again, as it was when it was read: only the record counter tells the
                // difference
                REQUIRE(Access::state(impl) == Event::kPending);
                Access::markAsComplete(impl, seen);
                REQUIRE(Access::state(impl) == Event::kPending);
                REQUIRE(event.isComplete() == false);
                blocker.release();
            }
            onHost::wait(queue);
            REQUIRE(event.isComplete());
            REQUIRE(Access::state(impl) == Event::kComplete);
        }

        SECTION("the event is being recorded again")
        {
            auto const seen = Access::read(impl);
            Access::recordBegin(impl);
            Access::markAsComplete(impl, seen);
            REQUIRE(Access::state(impl) == Event::kWorking);
            Access::recordEnd(impl);
            REQUIRE(Access::state(impl) == Event::kPending);
            Access::markAsComplete(impl, seen);
            REQUIRE(Access::state(impl) == Event::kPending);
        }

        SECTION("the native handle is given out")
        {
            auto const seen = Access::read(impl);
            [[maybe_unused]] auto const handle = event.getNativeHandle();
            Access::markAsComplete(impl, seen);
            REQUIRE(Access::state(impl) == Event::kUnknown);
        }

        SECTION("nothing happens to the event")
        {
            auto const seen = Access::read(impl);
            Access::markAsComplete(impl, seen);
            REQUIRE(Access::state(impl) == Event::kComplete);
        }
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: the native handle is given out during a record", "", TestApis)
{
    // the native handle is given out while two threads are recording the event: the state stays unknown
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;

        Access::recordBegin(impl); // A
        Access::recordBegin(impl); // B
        [[maybe_unused]] auto const handle = event.getNativeHandle();
        REQUIRE(Access::state(impl) == Event::kUnknown);
        Access::recordEnd(impl); // B
        REQUIRE(Access::state(impl) == Event::kUnknown);
        Access::recordEnd(impl); // A
        REQUIRE(Access::state(impl) == Event::kUnknown);
        Access::recordBegin(impl);
        REQUIRE(Access::state(impl) == Event::kUnknown);
        Access::recordEnd(impl);
        REQUIRE(Access::state(impl) == Event::kUnknown);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: a record fails", "", TestApis)
{
    // If the call that records the event fails, alpaka cannot tell whether the event was recorded: the exception is
    // passed on, and the state becomes unknown. To make the runtime fail, the native event is replaced by a null one
    // for the duration of the call.
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto queue = device.makeQueue(queueKind::nonBlocking);
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;
        using NativeEvent = decltype(event.getNativeHandle());

        queue.enqueue(event);
        onHost::wait(queue);
        REQUIRE(Access::state(impl) == Event::kPending);

        {
            // replaces the native event with a null one, and puts it back at the end of the scope, however it is left
            struct NullNativeEvent
            {
                explicit NullNativeEvent(Event& ev)
                    : m_event(ev)
                    , m_nativeEvent(Access::exchangeNativeEvent(ev, NativeEvent{}))
                {
                }

                ~NullNativeEvent()
                {
                    Access::exchangeNativeEvent(m_event, m_nativeEvent);
                }

                NullNativeEvent(NullNativeEvent const&) = delete;
                NullNativeEvent& operator=(NullNativeEvent const&) = delete;

                Event& m_event;
                NativeEvent m_nativeEvent;
            };

            NullNativeEvent const guard(impl);
            REQUIRE_THROWS_AS(queue.enqueue(event), std::runtime_error);
        }
        REQUIRE(Access::state(impl) == Event::kUnknown);

        // the event can still be used, and the error does not affect the calls that follow
        REQUIRE(event.isComplete());
        queue.enqueue(event);
        onHost::wait(queue);
        REQUIRE(event.isComplete());
        onHost::wait(event);
        REQUIRE(Access::state(impl) == Event::kUnknown);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

TEMPLATE_LIST_TEST_CASE("event state: concurrent use", "", TestApis)
{
    // Several threads enqueue the same event, each in its own queue, and ask about it at the same time. Whatever the
    // order of their operations, when all the queues are done the event must be complete, and its state must be either
    // pending or complete: never a leftover count of calls in progress.
    onHost::Device device = test::getDeviceOrSkipTest(TestType::makeDict());
    if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
    {
        auto event = device.makeEvent();
        auto& impl = *event.get();
        using Event = std::remove_cvref_t<decltype(impl)>;
        constexpr int threads = 4;
        constexpr int iterations = 2000;

        std::vector<ALPAKA_TYPEOF(device.makeQueue(queueKind::nonBlocking))> queues;
        for(int t = 0; t < threads; ++t)
        {
            queues.push_back(device.makeQueue(queueKind::nonBlocking));
        }
        std::atomic<int> seenComplete{0};
        // an exception thrown in a thread is kept, and thrown again in the thread of the test once all the threads
        // are done
        std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
        std::vector<std::thread> pool;
        for(int t = 0; t < threads; ++t)
        {
            pool.emplace_back(
                [&, t]
                {
                    try
                    {
                        auto shared = event;
                        for(int i = 0; i < iterations; ++i)
                        {
                            queues[static_cast<std::size_t>(t)].enqueue(shared);
                            if(shared.isComplete())
                            {
                                ++seenComplete;
                            }
                        }
                    }
                    catch(...)
                    {
                        errors[static_cast<std::size_t>(t)] = std::current_exception();
                    }
                });
        }
        for(auto& thread : pool)
        {
            thread.join();
        }
        for(auto const& error : errors)
        {
            if(error)
            {
                std::rethrow_exception(error);
            }
        }
        for(auto& queue : queues)
        {
            onHost::wait(queue);
        }

        INFO("queries that found the event complete: " << seenComplete.load());
        auto const state = Access::state(impl);
        REQUIRE((state == Event::kPending || state == Event::kComplete));
        REQUIRE(event.isComplete());
        REQUIRE(Access::state(impl) == Event::kComplete);
    }
    else
    {
        SKIP("the events of this device do not track their state");
    }
}

#endif
