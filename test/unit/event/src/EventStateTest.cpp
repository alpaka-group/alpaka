/* Copyright 2026 Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstdint>
#include <exception>
#include <future>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED) || defined(ALPAKA_ACC_GPU_HIP_ENABLED)

// The CUDA and HIP events track their state, so that alpaka can answer without asking the runtime about an event that
// was never recorded or was already found complete. These tests use real events and queues, and check the tracked
// state after each operation.

using TestApis = std::tuple<
#    ifdef ALPAKA_ACC_GPU_CUDA_ENABLED
    alpaka::ApiCudaRt
#    endif
#    if defined(ALPAKA_ACC_GPU_CUDA_ENABLED) && defined(ALPAKA_ACC_GPU_HIP_ENABLED)
    ,
#    endif
#    ifdef ALPAKA_ACC_GPU_HIP_ENABLED
    alpaka::ApiHipRt
#    endif
    >;

//! Reads the state that alpaka tracks for a CUDA/HIP event, and calls the single steps of its record(),
//! isEventComplete() and wait(): the event implementation declares it as a friend.
struct alpaka::test::EventStateAccess
{
    template<typename TImpl>
    static auto state(TImpl const& impl)
    {
        return impl.state();
    }

    //! What isEventComplete() and wait() read before they call the runtime.
    template<typename TImpl>
    static auto read(TImpl const& impl)
    {
        return impl.m_state.load();
    }

    //! What isEventComplete() and wait() do after the runtime has answered that the event is complete.
    template<typename TImpl, typename TWord>
    static auto markAsComplete(TImpl const& impl, TWord seen) -> void
    {
        impl.markAsComplete(seen);
    }

    //! What record() does before and after it calls the runtime.
    template<typename TImpl>
    static auto recordBegin(TImpl& impl) -> void
    {
        impl.recordBegin();
    }

    template<typename TImpl>
    static auto recordEnd(TImpl& impl) -> void
    {
        impl.recordEnd();
    }

    //! Replaces the native event with the given one, and returns the one that was there.
    template<typename TImpl, typename TNativeEvent>
    static auto exchangeNativeEvent(TImpl& impl, TNativeEvent nativeEvent) -> TNativeEvent
    {
        return std::exchange(impl.m_nativeEvent, nativeEvent);
    }
};

//! Blocks the queue with a host task until release() is called.
template<typename TQueue>
class Blocker
{
public:
    explicit Blocker(TQueue& queue)
    {
        alpaka::enqueue(queue, [future = m_promise.get_future().share()]() { future.wait(); });
    }

    void release()
    {
        m_promise.set_value();
    }

private:
    std::promise<void> m_promise;
};

template<typename TApi>
using Impl = alpaka::uniform_cuda_hip::detail::EventUniformCudaHipImpl<TApi>;

template<typename TApi>
auto stateOf(alpaka::EventUniformCudaHipRt<TApi> const& event)
{
    return alpaka::test::EventStateAccess::state(*event.m_spEventImpl);
}

TEMPLATE_LIST_TEST_CASE("eventImplementationFillsOneCacheLine", "[event]", TestApis)
{
    using Api = TestType;
    STATIC_REQUIRE(alignof(Impl<Api>) == alpaka::core::getDestructiveInterferenceSize());
    STATIC_REQUIRE(sizeof(Impl<Api>) == alpaka::core::getDestructiveInterferenceSize());

    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    // the events are allocated with std::make_shared, which must respect the alignment
    for(int i = 0; i < 16; ++i)
    {
        alpaka::EventUniformCudaHipRt<Api> event(dev);
        REQUIRE(
            reinterpret_cast<std::uintptr_t>(event.m_spEventImpl.get())
                % alpaka::core::getDestructiveInterferenceSize()
            == 0u);
    }
}

TEMPLATE_LIST_TEST_CASE("eventStateOfNewEventIsEmpty", "[event]", TestApis)
{
    using Api = TestType;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    alpaka::EventUniformCudaHipRt<Api> event(dev);

    REQUIRE(stateOf(event) == Impl<Api>::kEmpty);
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kEmpty);
    // waiting for an event that was never recorded returns immediately
    alpaka::wait(event);
    REQUIRE(stateOf(event) == Impl<Api>::kEmpty);
}

TEMPLATE_LIST_TEST_CASE("eventStateIsPendingUntilSeenComplete", "[event]", TestApis)
{
    using Api = TestType;
    using Queue = alpaka::QueueUniformCudaHipRtNonBlocking<Api>;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    Queue queue(dev);
    alpaka::EventUniformCudaHipRt<Api> event(dev);

    {
        Blocker<Queue> blocker(queue);
        alpaka::enqueue(queue, event);
        REQUIRE(stateOf(event) == Impl<Api>::kPending);
        REQUIRE(alpaka::isComplete(event) == false);
        REQUIRE(stateOf(event) == Impl<Api>::kPending);
        blocker.release();
    }
    alpaka::wait(queue);
    // the work of the queue is done, but alpaka has not asked the runtime about the event yet: it is still pending
    REQUIRE(stateOf(event) == Impl<Api>::kPending);
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kComplete);
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kComplete);

    // recording the event again makes it pending again
    {
        Blocker<Queue> blocker(queue);
        alpaka::enqueue(queue, event);
        REQUIRE(stateOf(event) == Impl<Api>::kPending);
        REQUIRE(alpaka::isComplete(event) == false);
        blocker.release();
    }
    // waiting for the event marks it as complete
    alpaka::wait(event);
    REQUIRE(stateOf(event) == Impl<Api>::kComplete);
    REQUIRE(alpaka::isComplete(event));
}

TEMPLATE_LIST_TEST_CASE("eventStateIsUnknownAfterNativeHandle", "[event]", TestApis)
{
    using Api = TestType;
    using Queue = alpaka::QueueUniformCudaHipRtNonBlocking<Api>;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    Queue queue(dev);
    alpaka::EventUniformCudaHipRt<Api> event(dev);

    alpaka::enqueue(queue, event);
    alpaka::wait(queue);
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kComplete);

    // once the native handle is out, the event can be recorded without alpaka noticing
    auto const handle = alpaka::getNativeHandle(event);
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    {
        Blocker<Queue> blocker(queue);
        REQUIRE(Api::eventRecord(handle, alpaka::getNativeHandle(queue)) == Api::success);
        // the runtime is asked, and the answer is not remembered
        REQUIRE(alpaka::isComplete(event) == false);
        REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
        blocker.release();
    }
    alpaka::wait(queue);
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    alpaka::wait(event);
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);

    // the state stays unknown, also when the event is recorded through alpaka
    {
        Blocker<Queue> blocker(queue);
        alpaka::enqueue(queue, event);
        REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
        REQUIRE(alpaka::isComplete(event) == false);
        blocker.release();
    }
    alpaka::wait(queue);
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
}

TEMPLATE_LIST_TEST_CASE("eventStateWithBlockingQueue", "[event]", TestApis)
{
    using Api = TestType;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    alpaka::QueueUniformCudaHipRtBlocking<Api> queue(dev);
    alpaka::EventUniformCudaHipRt<Api> event(dev);

    alpaka::enqueue(queue, event);
    // Enqueueing an event in a blocking queue records it and returns: the runtime may still report it as not complete
    // for a short time (HIP does), so wait for it before checking.
    REQUIRE(stateOf(event) == Impl<Api>::kPending);
    alpaka::wait(event);
    REQUIRE(stateOf(event) == Impl<Api>::kComplete);
    REQUIRE(alpaka::isComplete(event));
    // a queue can wait for an event that is already complete
    alpaka::wait(queue, event);
    alpaka::wait(queue);
}

TEMPLATE_LIST_TEST_CASE("eventStateOverlappingRecords", "[event]", TestApis)
{
    // Several threads (A to D) record the same event at the same time. The steps of their calls are made one at a
    // time, without the calls to the runtime in between.
    using Api = TestType;
    using Access = alpaka::test::EventStateAccess;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    alpaka::EventUniformCudaHipRt<Api> event(dev);
    auto& impl = *event.m_spEventImpl;

    Access::recordBegin(impl); // A
    REQUIRE(stateOf(event) == Impl<Api>::kWorking);
    Access::recordBegin(impl); // B
    REQUIRE(stateOf(event) == Impl<Api>::kWorking + 1u);
    Access::recordBegin(impl); // C
    REQUIRE(stateOf(event) == Impl<Api>::kWorking + 2u);
    REQUIRE(not event.isStateEmpty());
    REQUIRE(not event.isCachedStatePending());
    REQUIRE(not event.isCachedStateComplete());
    Access::recordEnd(impl); // C
    Access::recordEnd(impl); // B is done, A is still calling the runtime
    REQUIRE(stateOf(event) == Impl<Api>::kWorking);
    {
        // B asks whether the event is complete, and the runtime says it is: the answer must not be remembered, because
        // the record of A is not done
        auto const seen = Access::read(impl);
        Access::markAsComplete(impl, seen);
        REQUIRE(stateOf(event) == Impl<Api>::kWorking);
        // the same through the functions that ask the runtime (for the runtime the event was never recorded)
        REQUIRE(event.isEventComplete());
        event.wait();
        REQUIRE(stateOf(event) == Impl<Api>::kWorking);
    }
    // a record that starts before the last one in progress is done
    Access::recordBegin(impl); // D
    REQUIRE(stateOf(event) == Impl<Api>::kWorking + 1u);
    Access::recordEnd(impl); // D
    REQUIRE(stateOf(event) == Impl<Api>::kWorking);
    Access::recordEnd(impl); // A is done
    // the event becomes pending only when no record is in progress
    REQUIRE(stateOf(event) == Impl<Api>::kPending);
}

TEMPLATE_LIST_TEST_CASE("eventStateRecordAfterRuntimeAnswer", "[event]", TestApis)
{
    // A thread in isEventComplete() or wait() reads the state, asks the runtime, and then marks the event as complete.
    // If the event is recorded again after the state was read, the answer of the runtime is about the previous record,
    // and the new one must not be marked as complete.
    using Api = TestType;
    using Access = alpaka::test::EventStateAccess;
    using Queue = alpaka::QueueUniformCudaHipRtNonBlocking<Api>;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    Queue queue(dev);
    alpaka::EventUniformCudaHipRt<Api> event(dev);
    auto& impl = *event.m_spEventImpl;

    alpaka::enqueue(queue, event);
    alpaka::wait(queue);
    REQUIRE(stateOf(event) == Impl<Api>::kPending);

    SECTION("the event is recorded again, and the call that records it has returned")
    {
        auto const seen = Access::read(impl);
        {
            Blocker<Queue> blocker(queue);
            alpaka::enqueue(queue, event);
            // the state is "pending" again, as it was when it was read: only the record counter tells the difference
            REQUIRE(stateOf(event) == Impl<Api>::kPending);
            Access::markAsComplete(impl, seen);
            REQUIRE(stateOf(event) == Impl<Api>::kPending);
            REQUIRE(alpaka::isComplete(event) == false);
            blocker.release();
        }
        alpaka::wait(queue);
        REQUIRE(alpaka::isComplete(event));
        REQUIRE(stateOf(event) == Impl<Api>::kComplete);
    }

    SECTION("the event is being recorded again")
    {
        auto const seen = Access::read(impl);
        Access::recordBegin(impl);
        Access::markAsComplete(impl, seen);
        REQUIRE(stateOf(event) == Impl<Api>::kWorking);
        Access::recordEnd(impl);
        REQUIRE(stateOf(event) == Impl<Api>::kPending);
        Access::markAsComplete(impl, seen);
        REQUIRE(stateOf(event) == Impl<Api>::kPending);
    }

    SECTION("the native handle is given out")
    {
        auto const seen = Access::read(impl);
        [[maybe_unused]] auto const handle = alpaka::getNativeHandle(event);
        Access::markAsComplete(impl, seen);
        REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    }

    SECTION("nothing happens to the event")
    {
        auto const seen = Access::read(impl);
        Access::markAsComplete(impl, seen);
        REQUIRE(stateOf(event) == Impl<Api>::kComplete);
    }
}

TEMPLATE_LIST_TEST_CASE("eventStateUnknownDuringRecord", "[event]", TestApis)
{
    // the native handle is given out while two threads are recording the event: the state stays unknown
    using Api = TestType;
    using Access = alpaka::test::EventStateAccess;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    alpaka::EventUniformCudaHipRt<Api> event(dev);
    auto& impl = *event.m_spEventImpl;

    Access::recordBegin(impl); // A
    Access::recordBegin(impl); // B
    [[maybe_unused]] auto const handle = alpaka::getNativeHandle(event);
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    Access::recordEnd(impl); // B
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    Access::recordEnd(impl); // A
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    Access::recordBegin(impl);
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
    Access::recordEnd(impl);
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
}

// With ALPAKA_DEBUG at ALPAKA_DEBUG_MINIMAL or higher an error of the runtime stops the program (ALPAKA_DEBUG_BREAK)
// before the exception is thrown, so this test cannot run.
#    if ALPAKA_DEBUG < ALPAKA_DEBUG_MINIMAL
TEMPLATE_LIST_TEST_CASE("eventStateRecordFails", "[event]", TestApis)
{
    // If the call that records the event fails, alpaka cannot tell whether the event was recorded: record() passes the
    // exception on, and the state becomes unknown. To make the runtime fail, the native event is replaced by a null
    // one for the duration of the call.
    using Api = TestType;
    using Access = alpaka::test::EventStateAccess;
    using Queue = alpaka::QueueUniformCudaHipRtNonBlocking<Api>;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    Queue queue(dev);
    alpaka::EventUniformCudaHipRt<Api> event(dev);
    auto& impl = *event.m_spEventImpl;

    alpaka::enqueue(queue, event);
    alpaka::wait(queue);
    REQUIRE(stateOf(event) == Impl<Api>::kPending);

    {
        // replaces the native event with a null one, and puts it back at the end of the scope, however it is left
        struct NullNativeEvent
        {
            explicit NullNativeEvent(Impl<Api>& impl)
                : m_impl(impl)
                , m_nativeEvent(Access::exchangeNativeEvent(impl, typename Api::Event_t{}))
            {
            }

            ~NullNativeEvent()
            {
                Access::exchangeNativeEvent(m_impl, m_nativeEvent);
            }

            NullNativeEvent(NullNativeEvent const&) = delete;
            auto operator=(NullNativeEvent const&) -> NullNativeEvent& = delete;

            Impl<Api>& m_impl;
            typename Api::Event_t m_nativeEvent;
        };

        NullNativeEvent const guard(impl);
        REQUIRE_THROWS_AS(event.record(alpaka::getNativeHandle(queue)), std::runtime_error);
    }
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);

    // the event can still be used, and the error does not affect the calls that follow
    REQUIRE(alpaka::isComplete(event));
    alpaka::enqueue(queue, event);
    alpaka::wait(queue);
    REQUIRE(alpaka::isComplete(event));
    alpaka::wait(event);
    REQUIRE(stateOf(event) == Impl<Api>::kUnknown);
}
#    endif

TEMPLATE_LIST_TEST_CASE("eventStateConcurrentUse", "[event]", TestApis)
{
    // Several threads enqueue the same event, each in its own queue, and ask about it at the same time. Whatever the
    // order of their operations, when all the queues are done the event must be complete, and its state must be either
    // pending or complete: never a leftover count of calls in progress.
    using Api = TestType;
    using Queue = alpaka::QueueUniformCudaHipRtNonBlocking<Api>;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    alpaka::EventUniformCudaHipRt<Api> event(dev);
    constexpr int threads = 4;
    constexpr int iterations = 2000;

    std::vector<Queue> queues;
    for(int t = 0; t < threads; ++t)
    {
        queues.emplace_back(dev);
    }
    std::atomic<int> seenComplete{0};
    // an exception thrown in a thread is kept, and thrown again in the thread of the test once all the threads are
    // done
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
                        alpaka::enqueue(queues[static_cast<std::size_t>(t)], shared);
                        if(alpaka::isComplete(shared))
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
        alpaka::wait(queue);
    }

    INFO("queries that found the event complete: " << seenComplete.load());
    auto const state = stateOf(event);
    REQUIRE((state == Impl<Api>::kPending || state == Impl<Api>::kComplete));
    REQUIRE(alpaka::isComplete(event));
    REQUIRE(stateOf(event) == Impl<Api>::kComplete);
}

TEMPLATE_LIST_TEST_CASE("eventStateAccessors", "[event]", TestApis)
{
    // the member functions of the event: isEventComplete() and wait() may ask the runtime, isStateEmpty(),
    // isCachedStatePending() and isCachedStateComplete() never do
    using Api = TestType;
    using Queue = alpaka::QueueUniformCudaHipRtNonBlocking<Api>;
    auto const platform = alpaka::PlatformUniformCudaHipRt<Api>{};
    auto const dev = alpaka::getDevByIdx(platform, 0);
    Queue queue(dev);
    alpaka::EventUniformCudaHipRt<Api> event(dev);
    REQUIRE(event.getDev() == dev);

    // an event that was never recorded
    REQUIRE(event.isStateEmpty());
    REQUIRE(not event.isCachedStatePending());
    REQUIRE(not event.isCachedStateComplete());
    REQUIRE(event.isEventComplete());
    event.wait();
    REQUIRE(event.isStateEmpty());

    {
        Blocker<Queue> blocker(queue);
        event.record(alpaka::getNativeHandle(queue));
        REQUIRE(not event.isStateEmpty());
        REQUIRE(event.isCachedStatePending());
        REQUIRE(not event.isCachedStateComplete());
        REQUIRE(not event.isEventComplete());
        REQUIRE(event.isCachedStatePending());
        blocker.release();
    }
    alpaka::wait(queue);
    // the event is complete, but alpaka has not asked the runtime yet
    REQUIRE(event.isCachedStatePending());
    REQUIRE(not event.isCachedStateComplete());
    REQUIRE(event.isEventComplete());
    REQUIRE(not event.isStateEmpty());
    REQUIRE(not event.isCachedStatePending());
    REQUIRE(event.isCachedStateComplete());

    {
        Blocker<Queue> blocker(queue);
        event.record(alpaka::getNativeHandle(queue));
        REQUIRE(event.isCachedStatePending());
        blocker.release();
    }
    event.wait();
    REQUIRE(event.isCachedStateComplete());
    // a queue can be made to wait for the event
    event.streamWait(alpaka::getNativeHandle(queue));
    alpaka::wait(queue);
    REQUIRE(event.isCachedStateComplete());

    // once the native handle is out alpaka knows nothing about the event, and asks the runtime
    [[maybe_unused]] auto const handle = event.getNativeHandle();
    REQUIRE(not event.isStateEmpty());
    REQUIRE(not event.isCachedStatePending());
    REQUIRE(not event.isCachedStateComplete());
    REQUIRE(event.isEventComplete());
    REQUIRE(not event.isCachedStateComplete());
}

#endif
