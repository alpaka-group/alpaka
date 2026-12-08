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
#include "alpaka/event/CachedEventState.hpp"
#include "alpaka/event/Traits.hpp"
#include "alpaka/queue/QueueUniformCudaHipRtBlocking.hpp"
#include "alpaka/queue/QueueUniformCudaHipRtNonBlocking.hpp"
#include "alpaka/wait/Traits.hpp"

#include <functional>
#include <memory>
#include <stdexcept>
#include <type_traits>

#if defined(ALPAKA_ACC_GPU_CUDA_ENABLED) || defined(ALPAKA_ACC_GPU_HIP_ENABLED)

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
        //! The state that alpaka tracks for the event, and the rules to update it, are implemented in
        //! CachedEventState, from which the implementation inherits.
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
        class alignas(core::getDestructiveInterferenceSize()) EventUniformCudaHipImpl final : public CachedEventState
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

            //! \return The native CUDA/HIP event.
            //! With the native event the caller can record the event without alpaka knowing. From this call on alpaka
            //! does not track the state of this event any more, and asks the runtime every time.
            [[nodiscard]] auto getNativeHandle() const noexcept
            {
                markAsUnknown();
                return m_nativeEvent;
            }

            //! Records the event in the given CUDA/HIP stream.
            //!
            //! The state of the event is updated as described in CachedEventState::trackRecord().
            ALPAKA_FN_HOST auto record(typename TApi::Stream_t stream) -> void
            {
                trackRecord([this, stream]()
                            { ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::eventRecord(m_nativeEvent, stream)); });
            }

            //! \return Whether the event is complete. An event that was never recorded is complete.
            //!
            //! If alpaka knows that the event was never recorded, or that it is complete, returns true without calling
            //! the runtime: see CachedEventState::trackIsComplete().
            ALPAKA_FN_HOST auto isEventComplete() const -> bool
            {
                return trackIsComplete(
                    [this]() -> bool
                    {
                        // Query is allowed even for events on non current device.
                        typename TApi::Error_t ret = TApi::success;
                        ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_IGNORE(
                            ret = TApi::eventQuery(m_nativeEvent),
                            TApi::errorNotReady);
                        return ret == TApi::success;
                    });
            }

            //! Blocks the calling thread until the event is complete.
            //!
            //! If alpaka knows that the event was never recorded, or that it is complete, returns without calling the
            //! runtime: see CachedEventState::trackWait().
            ALPAKA_FN_HOST auto wait() const -> void
            {
                trackWait(
                    [this]()
                    {
                        // Sync is allowed even for events on non current device.
                        ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::eventSynchronize(m_nativeEvent));
                    });
            }

            //! Makes the work submitted to the given CUDA/HIP stream after this call wait for the event.
            //! The runtime is always called, also for an event that is known to be complete: it may use the dependency
            //! between the streams internally.
            ALPAKA_FN_HOST auto streamWait(typename TApi::Stream_t stream) const -> void
            {
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(TApi::streamWaitEvent(stream, m_nativeEvent, 0));
            }

        private:
            //! Lets the tests replace the native event.
            friend struct ::alpaka::test::EventStateAccess;

        public:
            DevUniformCudaHipRt<TApi> const m_dev; //!< The device this event is bound to.

        private:
            typename TApi::Event_t m_nativeEvent;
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
