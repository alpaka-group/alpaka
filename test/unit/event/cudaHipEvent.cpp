/* Copyright 2026 Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */
#include "eventHelper.hpp"

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <exception>
#include <future>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP

using namespace alpaka;
using namespace alpaka::test::event;

using TestApis = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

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

    //! What the event tracks without asking the runtime.
    static bool isStateEmpty(auto const& event)
    {
        return event.isStateEmpty();
    }

    static bool isCachedStatePending(auto const& event)
    {
        return event.isCachedStatePending();
    }

    static bool isCachedStateComplete(auto const& event)
    {
        return event.isCachedStateComplete();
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
        STATIC_REQUIRE(alignof(NativeEvent) == alpaka::core::getDestructiveInterferenceSize());
        STATIC_REQUIRE(sizeof(NativeEvent) == alpaka::core::getDestructiveInterferenceSize());
        // the events are allocated with std::make_shared, which must respect the alignment
        for(int i = 0; i < 16; ++i)
        {
            auto event = device.makeEvent();
            REQUIRE(
                reinterpret_cast<std::uintptr_t>(event.get()) % alpaka::core::getDestructiveInterferenceSize() == 0u);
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
        REQUIRE(Access::isStateEmpty(impl));
        REQUIRE(not Access::isCachedStatePending(impl));
        REQUIRE(not Access::isCachedStateComplete(impl));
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
            REQUIRE(not Access::isStateEmpty(impl));
            REQUIRE(Access::isCachedStatePending(impl));
            REQUIRE(not Access::isCachedStateComplete(impl));
            REQUIRE(event.isComplete() == false);
            REQUIRE(Access::state(impl) == Event::kPending);
            blocker.release();
        }
        onHost::wait(queue);
        // the work of the queue is done, but alpaka has not asked the runtime about the event yet: it is still pending
        REQUIRE(Access::state(impl) == Event::kPending);
        REQUIRE(event.isComplete());
        REQUIRE(Access::state(impl) == Event::kComplete);
        REQUIRE(not Access::isStateEmpty(impl));
        REQUIRE(not Access::isCachedStatePending(impl));
        REQUIRE(Access::isCachedStateComplete(impl));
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
        REQUIRE(not Access::isStateEmpty(impl));
        REQUIRE(not Access::isCachedStatePending(impl));
        REQUIRE(not Access::isCachedStateComplete(impl));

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
        REQUIRE(not Access::isStateEmpty(impl));
        REQUIRE(not Access::isCachedStatePending(impl));
        REQUIRE(not Access::isCachedStateComplete(impl));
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

    // ROCm's hipEventRecord() stores the recording stream in a plain field before taking the event lock.
    // hipEventQuery()/hipEventSynchronize() read it before taking that lock.
    // Overlapping them on one event is a data race. See https://github.com/ROCm/rocm-systems/issues/14755 .
    if constexpr(std::same_as<std::remove_cvref_t<decltype(getApi(device))>, api::Hip>)
    {
        SKIP("native event record/query overlap is a data race in ROCm's HIP event implementation");
    }
    else if constexpr(tracksEventState<ALPAKA_TYPEOF(device)>)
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
