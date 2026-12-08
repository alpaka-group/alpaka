/* Copyright 2026 Benjamin Worpitz, Andrea Bocci, Bernhard Manfred Gruber, Antonio Di Pilato
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Align.hpp"
#include "alpaka/core/Assert.hpp"
#include "alpaka/core/Cuda.hpp"
#include "alpaka/core/Hip.hpp"
#include "alpaka/core/Interface.hpp"
#include "alpaka/dev/DevUniformCudaHipRt.hpp"
#include "alpaka/dev/Traits.hpp"
#include "alpaka/event/Traits.hpp"
#include "alpaka/queue/QueueUniformCudaHipRtBlocking.hpp"
#include "alpaka/queue/QueueUniformCudaHipRtNonBlocking.hpp"
#include "alpaka/wait/Traits.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>

#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED) || defined(ALPAKA_ACC_GPU_HIP_ENABLED)

namespace alpaka::test
{
    //! Defined by the unit tests of the events, to read the state that alpaka tracks for a CUDA/HIP event and to call
    //! the single steps of its record(), isEventComplete() and wait().
    struct EventStateAccess;
} // namespace alpaka::test

namespace alpaka
{
    namespace uniform_cuda_hip::detail
    {
        //! The CUDA/HIP RT device event implementation.
        //!
        //! The implementation tracks what alpaka knows about the event, so that it can answer without asking the
        //! runtime. Asking the runtime whether an event is complete (cudaEventQuery, hipEventQuery) is expensive when
        //! many threads do it at the same time. alpaka can answer by itself in two cases: the event was never
        //! recorded, or the runtime has already reported it as complete since the last time it was recorded.
        //!
        //! The state is a 32-bit value:
        //!   kEmpty      the event was never recorded;
        //!   kWorking    a call that records the event is in progress. When N threads record the same event at the
        //!               same time the value is kWorking + N - 1: all the values from kWorking to kUnknown - 1 count
        //!               the calls in progress. One call more than these values can count makes the state kUnknown;
        //!   kUnknown    alpaka has stopped tracking the event, and asks the runtime every time. This happens when
        //!               the native handle of the event is given out, because the event can then be recorded without
        //!               alpaka knowing, and when a call that records the event fails. The state never leaves
        //!               kUnknown;
        //!   kPending    the event was recorded, and the runtime has not yet reported it as complete;
        //!   kComplete   the event was recorded, and the runtime has reported it as complete.
        //!
        //! The state that alpaka tracks stays consistent when record(), isEventComplete(), wait(), streamWait(),
        //! getNativeHandle(), isStateEmpty(), isCachedStatePending() and isCachedStateComplete() are called from
        //! different threads at the same time. This relies on thread safety in the underlying runtime ability to
        //! record an event (cudaEventRecord, hipEventRecord) while another thread queries it or waits for it
        //! (cudaEventQuery, hipEventQuery, cudaEventSynchronize, hipEventSynchronize).
        //!
        //! The object is aligned to core::getDestructiveInterferenceSize(), the largest cache line size of the
        //! CPU architecture, and is not larger than that. Its state is read by every thread that
        //! queries or waits for the event, and written by every thread that records it, and by the first one that
        //! finds it complete after each record. The alignment keeps the state out of the cache lines of other events,
        //! and out of the cache line that holds the reference count of the std::shared_ptr owning this object, which
        //! is written whenever a copy of the event is made or destroyed.
        template<typename TApi>
        class alignas(core::getDestructiveInterferenceSize()) EventUniformCudaHipImpl final
        {
        public:
            ALPAKA_FN_HOST EventUniformCudaHipImpl(DevUniformCudaHipRt<TApi> const& dev, bool bBusyWait)
                : m_dev(dev)
                , m_nativeEvent()
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                // Set the current device.
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::setDevice(m_dev.getNativeHandle()));

                // Create the event on the current device with the specified flags. Valid flags include:
                // - cuda/hip-EventDefault: Default event creation flag.
                // - cuda/hip-EventBlockingSync : Specifies that event should use blocking synchronization.
                //   A host thread that uses cuda/hip-EventSynchronize() to wait on an event created with this flag
                //   will block until the event actually completes.
                // - cuda/hip-EventDisableTiming : Specifies that the created event does not need to record timing
                // data.
                //   Events created with this flag specified and the cuda/hip-EventBlockingSync flag not specified
                //   will provide the best performance when used with cudaStreamWaitEvent() and cudaEventQuery().
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::eventCreateWithFlags(
                    &m_nativeEvent,
                    (bBusyWait ? TApi::eventDefault : TApi::eventBlockingSync) | TApi::eventDisableTiming));
            }

            EventUniformCudaHipImpl(EventUniformCudaHipImpl const&) = delete;
            auto operator=(EventUniformCudaHipImpl const&) -> EventUniformCudaHipImpl& = delete;

            ALPAKA_FN_HOST ~EventUniformCudaHipImpl()
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                // In case event has been recorded but has not yet been completed when cuda/hip-EventDestroy() is
                // called, the function will return immediately and the resources associated with event will be
                // released automatically once the device has completed event.
                // -> No need to synchronize here.
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_NOEXCEPT(TApi::eventDestroy(m_nativeEvent));
            }

            using State = std::uint32_t;
            static constexpr State kEmpty = 0u;
            static constexpr State kWorking = 1u;
            static constexpr State kUnknown = 0xffff'fffdu;
            static constexpr State kPending = 0xffff'fffeu;
            static constexpr State kComplete = 0xffff'ffffu;

            //! \return The native CUDA/HIP event.
            //! With the native event the caller can record the event without alpaka knowing. From this call on alpaka
            //! does not track the state of this event any more, and asks the runtime every time.
            [[nodiscard]] auto getNativeHandle() const noexcept
            {
                markAsUnknown();
                return m_nativeEvent;
            }

            //! Checks whether the event was never recorded.
            //!
            //! Only alpaka keeps track of this: for the runtime an event that was never recorded is complete.
            //! Returns false once the native handle of the event has been given out, as the event may then have been
            //! recorded without alpaka knowing.
            //!
            //! \return Whether the state is kEmpty.
            [[nodiscard]] auto isStateEmpty() const noexcept -> bool
            {
                return state() == kEmpty;
            }

            //! Checks whether alpaka knows that the event was recorded and has not yet seen it complete.
            //!
            //! The runtime is not queried: the event may be complete already.
            //!
            //! \return Whether the state is kPending.
            [[nodiscard]] auto isCachedStatePending() const noexcept -> bool
            {
                return state() == kPending;
            }

            //! Checks whether alpaka knows that the event was recorded and is complete.
            //!
            //! The runtime is not queried. False does not mean that the event is not complete: use isEventComplete()
            //! for that.
            //!
            //! \return Whether the state is kComplete.
            [[nodiscard]] auto isCachedStateComplete() const noexcept -> bool
            {
                return state() == kComplete;
            }

            //! Records the event in the given CUDA/HIP stream.
            //!
            //! While the runtime is being called, isEventComplete() and wait() always ask the runtime and do not
            //! remember its answer: until the call returns, the runtime may still answer for the previous time the
            //! event was recorded.
            //! When the call returns the state becomes kPending. If other threads are recording the same event at the
            //! same time, it becomes kPending when the last of their calls returns.
            //! If the call fails, alpaka cannot tell whether the event was recorded: the state becomes kUnknown, and
            //! the exception is passed on.
            //! If the state is kUnknown, it stays kUnknown.
            ALPAKA_FN_HOST auto record(typename TApi::Stream_t stream) -> void
            {
                recordBegin();
                try
                {
                    ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::eventRecord(m_nativeEvent, stream));
                }
                catch(...)
                {
                    markAsUnknown();
                    throw;
                }
                recordEnd();
            }

            //! \return Whether the event is complete. An event that was never recorded is complete.
            //!
            //! If the state is kEmpty or kComplete, returns true without calling the runtime.
            //! Otherwise asks the runtime and returns its answer. If the state was kPending and the event is complete,
            //! the state becomes kComplete, unless the event was recorded again, or its native handle given out, while
            //! the runtime was being asked.
            ALPAKA_FN_HOST auto isEventComplete() const -> bool
            {
                auto const word = m_state.load(std::memory_order_acquire);
                if(word.state == kEmpty || word.state == kComplete)
                {
                    return true;
                }
                // Query is allowed even for events on non current device.
                typename TApi::Error_t ret = TApi::success;
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_IGNORE(ret = TApi::eventQuery(m_nativeEvent), TApi::errorNotReady);
                if(ret != TApi::success)
                {
                    return false;
                }
                markAsComplete(word);
                return true;
            }

            //! Blocks the calling thread until the event is complete.
            //!
            //! If the state is kEmpty or kComplete, returns without calling the runtime.
            //! Otherwise asks the runtime to block until the event is complete. If the state was kPending it then
            //! becomes kComplete, unless the event was recorded again, or its native handle given out, in the
            //! meantime.
            ALPAKA_FN_HOST auto wait() const -> void
            {
                auto const word = m_state.load(std::memory_order_acquire);
                if(word.state == kEmpty || word.state == kComplete)
                {
                    return;
                }
                // Sync is allowed even for events on non current device.
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::eventSynchronize(m_nativeEvent));
                markAsComplete(word);
            }

            //! Makes the work submitted to the given CUDA/HIP stream after this call wait for the event.
            //! The runtime is always called, also for an event that is known to be complete: it may use the dependency
            //! between the streams internally.
            ALPAKA_FN_HOST auto streamWait(typename TApi::Stream_t stream) const -> void
            {
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::streamWaitEvent(stream, m_nativeEvent, 0));
            }

        private:
            //! Lets the tests read the state, and call the single steps of record(), isEventComplete() and wait().
            friend struct ::alpaka::test::EventStateAccess;

            //! \return The current state: kEmpty, kUnknown, kPending or kComplete, or a value from kWorking to
            //! kUnknown - 1 while the event is being recorded.
            [[nodiscard]] auto state() const noexcept -> State
            {
                return m_state.load(std::memory_order_acquire).state;
            }

            //! Marks the start of a call that records the event: counts one more call in progress.
            auto recordBegin() noexcept -> void
            {
                auto word = m_state.load(std::memory_order_acquire);
                while(word.state != kUnknown)
                {
                    auto const current = word.state;
                    // If no call is in progress this is the first one: kWorking. Otherwise count one more; counting
                    // past kUnknown - 1 gives kUnknown.
                    auto const next
                        = (current == kEmpty || current == kPending || current == kComplete) ? kWorking : current + 1u;
                    if(m_state.compare_exchange_weak(
                           word,
                           Word{next, word.records},
                           std::memory_order_acq_rel,
                           std::memory_order_acquire))
                    {
                        break;
                    }
                }
            }

            //! Marks the end of a call that records the event: counts one call less, and makes the event pending if
            //! it was the last one in progress.
            auto recordEnd() noexcept -> void
            {
                auto word = m_state.load(std::memory_order_acquire);
                while(word.state != kUnknown)
                {
                    auto const current = word.state;
                    ALPAKA_ASSERT(current >= kWorking && current < kUnknown);
                    // Other calls are still in progress: count one less.
                    auto next = Word{current - 1u, word.records};
                    if(current == kWorking)
                    {
                        // This was the only call in progress: the event is now pending. The record counter changes,
                        // so that an isEventComplete() or a wait() that read the state before this call cannot store
                        // kComplete for it. Only the change matters: the counter may wrap around.
                        next = Word{kPending, word.records + 1u};
                    }
                    if(m_state.compare_exchange_weak(word, next, std::memory_order_acq_rel, std::memory_order_acquire))
                    {
                        break;
                    }
                }
            }

            //! Stops tracking the event: the state becomes kUnknown, and stays kUnknown.
            auto markAsUnknown() const noexcept -> void
            {
                // An unconditional store is enough. Every other update is a compare-and-exchange that expects a state
                // different from kUnknown, so it fails after this store, and none of them leaves kUnknown. The record
                // counter is not used any more: it only tells one kPending from another.
                m_state.store(Word{kUnknown, 0u}, std::memory_order_release);
            }

            //! The state and the record counter, stored together in one atomic object.
            //!
            //! The record counter changes every time the event becomes kPending. isEventComplete() and wait() read
            //! this object, call the runtime, and then store kComplete only if the whole object is still the same.
            //! With the state alone they could not tell the kPending they read from a later kPending, after the event
            //! was recorded again, and would mark the new record as complete with an answer about the old one.
            //!
            //! The alignment is that of a 64-bit integer: with the alignment of its members (4 bytes), clang does not
            //! inline the atomic operations on this 8-byte object, and calls libatomic instead.
            struct alignas(std::uint64_t) Word
            {
                State state;
                std::uint32_t records;
            };

            // compare_exchange compares all the bytes of the object: there must be no padding bytes among them.
            static_assert(std::has_unique_object_representations_v<Word>);
            static_assert(std::atomic<Word>::is_always_lock_free);

            //! Marks the event as complete, if nothing has happened to it since seen was read.
            //! \param seen The state and the record counter that isEventComplete() or wait() read before calling the
            //! runtime.
            //!
            //! The state becomes kComplete only if it was kPending and the whole object is still the same: if the
            //! event was recorded again in the meantime, or its native handle given out, the answer of the runtime
            //! was about the previous record, and nothing is changed.
            auto markAsComplete(Word seen) const noexcept -> void
            {
                if(seen.state == kPending)
                {
                    m_state.compare_exchange_strong(
                        seen,
                        Word{kComplete, seen.records},
                        std::memory_order_acq_rel,
                        std::memory_order_relaxed);
                }
            }

        public:
            DevUniformCudaHipRt<TApi> const m_dev; //!< The device this event is bound to.

        private:
            typename TApi::Event_t m_nativeEvent;
            mutable std::atomic<Word> m_state{Word{kEmpty, 0u}};
        };
    } // namespace uniform_cuda_hip::detail

    //! The CUDA/HIP RT device event.
    //!
    //! alpaka keeps track of the state of the event, so that alpaka::isComplete() and alpaka::wait() do not call the
    //! runtime for an event that was never enqueued, or that was already found complete.
    //!
    //! \attention alpaka::getNativeHandle() turns this off for the event, for good. With the native handle the caller
    //! can record the event (cudaEventRecord, hipEventRecord) without alpaka knowing, so from that call on alpaka
    //! does not track the state of the event any more, and calls the runtime every time. This holds for all the
    //! copies of the event, and also if the handle is only read. The event keeps working as before in every other
    //! respect.
    //!
    //! \note The calls to the runtime that are skipped may do more than report the state of the event. For example, on
    //! HIP hipEventSynchronize() also makes the runtime release the memory that was freed to its memory pools, while
    //! hipEventQuery() does not: an application that queries an event and then waits for it no longer triggers that
    //! release once the event has been found complete. If an application relies on such an effect, it can call
    //! alpaka::getNativeHandle() on the event once, to turn the tracking off for it.
    template<typename TApi>
    class EventUniformCudaHipRt final
        : public interface::Implements<ConceptCurrentThreadWaitFor, EventUniformCudaHipRt<TApi>>
        , public interface::Implements<ConceptGetDev, EventUniformCudaHipRt<TApi>>
    {
    public:
        ALPAKA_FN_HOST EventUniformCudaHipRt(DevUniformCudaHipRt<TApi> const& dev, bool bBusyWait = true)
            : m_spEventImpl(std::make_shared<uniform_cuda_hip::detail::EventUniformCudaHipImpl<TApi>>(dev, bBusyWait))
        {
            ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;
        }

        ALPAKA_FN_HOST auto operator==(EventUniformCudaHipRt<TApi> const& rhs) const -> bool
        {
            return (m_spEventImpl == rhs.m_spEventImpl);
        }

        ALPAKA_FN_HOST auto operator!=(EventUniformCudaHipRt<TApi> const& rhs) const -> bool
        {
            return !((*this) == rhs);
        }

        //! \return The native CUDA/HIP event.
        //! \attention From this call on alpaka does not track the state of this event any more, and asks the runtime
        //! every time: see the description of the class.
        [[nodiscard]] auto getNativeHandle() const noexcept
        {
            return m_spEventImpl->getNativeHandle();
        }

        //! \return The device this event is bound to.
        [[nodiscard]] auto getDev() const noexcept -> DevUniformCudaHipRt<TApi> const&
        {
            return m_spEventImpl->m_dev;
        }

        //! Records the event in the given CUDA/HIP stream.
        ALPAKA_FN_HOST auto record(typename TApi::Stream_t stream) const -> void
        {
            m_spEventImpl->record(stream);
        }

        //! \return Whether the event is complete, asking the runtime if alpaka does not know. An event that was never
        //! recorded is complete.
        ALPAKA_FN_HOST auto isEventComplete() const -> bool
        {
            return m_spEventImpl->isEventComplete();
        }

        //! Checks whether the event was never recorded.
        //!
        //! Only alpaka keeps track of this: for the runtime an event that was never recorded is complete.
        //! Returns false once the native handle of the event has been given out, as the event may then have been
        //! recorded without alpaka knowing.
        //!
        //! \return Whether the event was never recorded.
        [[nodiscard]] auto isStateEmpty() const noexcept -> bool
        {
            return m_spEventImpl->isStateEmpty();
        }

        //! Checks whether alpaka knows that the event was recorded and has not yet seen it complete.
        //!
        //! The runtime is not queried: the event may be complete already.
        //!
        //! \return Whether the event was recorded and alpaka has not yet seen it complete.
        [[nodiscard]] auto isCachedStatePending() const noexcept -> bool
        {
            return m_spEventImpl->isCachedStatePending();
        }

        //! Checks whether alpaka knows that the event was recorded and is complete.
        //!
        //! The runtime is not queried. False does not mean that the event is not complete: use alpaka::isComplete()
        //! for that.
        //!
        //! \return Whether alpaka knows that the event was recorded and is complete.
        [[nodiscard]] auto isCachedStateComplete() const noexcept -> bool
        {
            return m_spEventImpl->isCachedStateComplete();
        }

        //! Blocks the calling thread until the event is complete.
        ALPAKA_FN_HOST auto wait() const -> void
        {
            m_spEventImpl->wait();
        }

        //! Makes the work submitted to the given CUDA/HIP stream after this call wait for the event.
        ALPAKA_FN_HOST auto streamWait(typename TApi::Stream_t stream) const -> void
        {
            m_spEventImpl->streamWait(stream);
        }

    public:
        std::shared_ptr<uniform_cuda_hip::detail::EventUniformCudaHipImpl<TApi>> m_spEventImpl;
    };

    namespace trait
    {
        //! The CUDA/HIP RT device event device type trait specialization.
        template<typename TApi>
        struct DevType<EventUniformCudaHipRt<TApi>>
        {
            using type = DevUniformCudaHipRt<TApi>;
        };

        //! The CUDA/HIP RT device event device get trait specialization.
        template<typename TApi>
        struct GetDev<EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto getDev(EventUniformCudaHipRt<TApi> const& event) -> DevUniformCudaHipRt<TApi>
            {
                return event.getDev();
            }
        };

        //! The CUDA/HIP RT device event test trait specialization.
        template<typename TApi>
        struct IsComplete<EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto isComplete(EventUniformCudaHipRt<TApi> const& event) -> bool
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                return event.isEventComplete();
            }
        };

        //! The CUDA/HIP RT queue enqueue trait specialization.
        template<typename TApi>
        struct Enqueue<QueueUniformCudaHipRtNonBlocking<TApi>, EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto enqueue(
                QueueUniformCudaHipRtNonBlocking<TApi>& queue,
                EventUniformCudaHipRt<TApi>& event) -> void
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                event.record(queue.getNativeHandle());
            }
        };

        //! The CUDA/HIP RT queue enqueue trait specialization.
        template<typename TApi>
        struct Enqueue<QueueUniformCudaHipRtBlocking<TApi>, EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto enqueue(
                QueueUniformCudaHipRtBlocking<TApi>& queue,
                EventUniformCudaHipRt<TApi>& event) -> void
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                event.record(queue.getNativeHandle());
            }
        };

        //! The CUDA/HIP RT device event thread wait trait specialization.
        //!
        //! Waits until the event itself and therefore all tasks preceding it in the queue it is enqueued to have been
        //! completed. If the event is not enqueued to a queue the method returns immediately.
        template<typename TApi>
        struct CurrentThreadWaitFor<EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto currentThreadWaitFor(EventUniformCudaHipRt<TApi> const& event) -> void
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                event.wait();
            }
        };

        //! The CUDA/HIP RT queue event wait trait specialization.
        template<typename TApi>
        struct WaiterWaitFor<QueueUniformCudaHipRtNonBlocking<TApi>, EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto waiterWaitFor(
                QueueUniformCudaHipRtNonBlocking<TApi>& queue,
                EventUniformCudaHipRt<TApi> const& event) -> void
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                event.streamWait(queue.getNativeHandle());
            }
        };

        //! The CUDA/HIP RT queue event wait trait specialization.
        template<typename TApi>
        struct WaiterWaitFor<QueueUniformCudaHipRtBlocking<TApi>, EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto waiterWaitFor(
                QueueUniformCudaHipRtBlocking<TApi>& queue,
                EventUniformCudaHipRt<TApi> const& event) -> void
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                event.streamWait(queue.getNativeHandle());
            }
        };

        //! The CUDA/HIP RT device event wait trait specialization.
        //!
        //! Any future work submitted in any queue of this device will wait for event to complete before beginning
        //! execution.
        template<typename TApi>
        struct WaiterWaitFor<DevUniformCudaHipRt<TApi>, EventUniformCudaHipRt<TApi>>
        {
            ALPAKA_FN_HOST static auto waiterWaitFor(
                DevUniformCudaHipRt<TApi>& dev,
                EventUniformCudaHipRt<TApi> const& event) -> void
            {
                ALPAKA_DEBUG_MINIMAL_LOG_SCOPE;

                // Set the current device.
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::setDevice(dev.getNativeHandle()));

                // Get all the queues on the device at the time of invocation.
                // All queues added afterwards are ignored.
                auto vQueues = dev.getAllQueues();
                for(auto&& spQueue : vQueues)
                {
                    event.streamWait(spQueue->getNativeHandle());
                }
            }
        };

        //! The CUDA/HIP RT event native handle trait specialization.
        //!
        //! \attention Taking the native handle of an event makes alpaka stop tracking its state, for good: see
        //! EventUniformCudaHipRt.
        template<typename TApi>
        struct NativeHandle<EventUniformCudaHipRt<TApi>>
        {
            [[nodiscard]] static auto getNativeHandle(EventUniformCudaHipRt<TApi> const& event)
            {
                return event.getNativeHandle();
            }
        };
    } // namespace trait
} // namespace alpaka

#endif
