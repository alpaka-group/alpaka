/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */


#pragma once

#include "alpaka/api/cuda/IdxLayer.hpp"
#include "alpaka/api/generic.hpp"
#include "alpaka/api/hip/IdxLayer.hpp"
#include "alpaka/api/unifiedCudaHip/ComputeApi.hpp"
#include "alpaka/api/unifiedCudaHip/MemcpyKind.hpp"
#include "alpaka/api/unifiedCudaHip/concepts.hpp"
#include "alpaka/api/util.hpp"
#include "alpaka/core/Assert.hpp"
#include "alpaka/core/CallbackThread.hpp"
#include "alpaka/core/UniformCudaHip.hpp"
#include "alpaka/core/cacheLineSize.hpp"
#include "alpaka/core/config.hpp"
#include "alpaka/internal/interface.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/onHost/FrameSpec.hpp"
#include "alpaka/onHost/Handle.hpp"
#include "alpaka/onHost/interface.hpp"
#include "alpaka/onHost/internal/interface.hpp"
#include "alpaka/onHost/logger/logger.hpp"
#include "alpaka/onHost/mem/SharedBuffer.hpp"

#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP

#    include "alpaka/core/ApiCudaRt.hpp"

#    include <atomic>
#    include <chrono>
#    include <cstdint>
#    include <sstream>
#    include <type_traits>

namespace alpaka::test
{
    /** Defined by the unit tests of the events, to read the state that alpaka tracks for a CUDA/HIP event and to call
     * the single steps of its record(), isEventComplete() and wait().
     */
    struct EventStateAccess;
} // namespace alpaka::test

namespace alpaka::onHost
{
    namespace unifiedCudaHip
    {
        template<typename T_Device>
        struct Queue;

        /** The CUDA/HIP event.
         *
         * The event tracks what alpaka knows about it, so that it can answer without asking the runtime. Asking the
         * runtime whether an event is complete (cudaEventQuery, hipEventQuery) is expensive when many threads do it at
         * the same time. alpaka can answer by itself in two cases: the event was never recorded, or the runtime has
         * already reported it as complete since the last time it was recorded.
         *
         * The state is a 32-bit value:
         *   kEmpty      the event was never recorded;
         *   kWorking    a call that records the event is in progress. When N threads record the same event at the
         *               same time the value is kWorking + N - 1: all the values from kWorking to kUnknown - 1 count
         *               the calls in progress. One call more than these values can count makes the state kUnknown;
         *   kUnknown    alpaka has stopped tracking the event, and asks the runtime every time. This happens when
         *               the native handle of the event is given out, because the event can then be recorded without
         *               alpaka knowing, and when a call that records the event fails. The state never leaves
         *               kUnknown;
         *   kPending    the event was recorded, and the runtime has not yet reported it as complete;
         *   kComplete   the event was recorded, and the runtime has reported it as complete.
         *
         * The state that alpaka tracks stays consistent when record(), isEventComplete(), wait(), streamWait(),
         * getNativeHandle(), isStateEmpty(), isCachedStatePending() and isCachedStateComplete() are called from
         * different threads at the same time. This relies on thread safety in the underlying runtime ability to record
         * an event (cudaEventRecord, hipEventRecord) while another thread queries it or waits for it (cudaEventQuery,
         * hipEventQuery, cudaEventSynchronize, hipEventSynchronize).
         *
         * The object is aligned to core::getDestructiveInterferenceSize(), the largest cache line size of the
         * CPU architecture. Its state is read by every thread that queries or waits for the
         * event, and written by every thread that records it, and by the first one that finds it complete after each
         * record. The alignment keeps the state out of the cache lines of other events, and out of the cache line that
         * holds the reference count of the std::shared_ptr owning this object, which is written whenever a copy of the
         * event is made or destroyed.
         *
         * @attention onHost::getNativeHandle() turns the tracking off for the event, for good. With the native handle
         * the caller can record the event (cudaEventRecord, hipEventRecord) without alpaka knowing, so from that call
         * on alpaka does not track the state of the event any more, and calls the runtime every time. This holds for
         * all the copies of the event, and also if the handle is only read. The event keeps working as before in every
         * other respect.
         *
         * @note The calls to the runtime that are skipped may do more than report the state of the event. For example,
         * on HIP hipEventSynchronize() also makes the runtime release the memory that was freed to its memory pools,
         * while hipEventQuery() does not: an application that queries an event and then waits for it no longer
         * triggers that release once the event has been found complete. If an application relies on such an effect, it
         * can call onHost::getNativeHandle() on the event once, to turn the tracking off for it.
         */
        template<typename T_Device>
        struct alignas(core::getDestructiveInterferenceSize()) Event : std::enable_shared_from_this<Event<T_Device>>
        {
            using ApiInterface = typename T_Device::ApiInterface;

            using State = std::uint32_t;
            static constexpr State kEmpty = 0u;
            static constexpr State kWorking = 1u;
            static constexpr State kUnknown = 0xffff'fffdu;
            static constexpr State kPending = 0xffff'fffeu;
            static constexpr State kComplete = 0xffff'ffffu;

        public:
            Event(
                internal::concepts::DeviceHandle auto device,
                uint32_t const idx,
                alpaka::concepts::EventPolicyList auto const& policies)
                : m_device(std::move(device))
                , m_idx(idx)
            {
                ALPAKA_LOG_FUNCTION(onHost::logger::event);
                // Set the current device.
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(
                    ApiInterface,
                    ApiInterface::setDevice(internal::getNativeHandle(*m_device.get())));

                // Create the event on the current device with the specified flags. Valid flags include:
                // - cuda/hip-EventDefault: Default event creation flag.
                // - cuda/hip-EventBlockingSync : Specifies that event should use blocking synchronization.
                //   A host thread that uses cuda/hip-EventSynchronize() to wait on an event created with this flag
                //   will block until the event actually completes. (currently not used, @todo: check if this is
                //   required, in mainline alpaka this is configurable in the constructor.
                // - cuda/hip-EventDisableTiming : Specifies that the created event does not need to record timing
                // data.
                //   Events created with this flag specified and the cuda/hip-EventBlockingSync flag not specified
                //   will provide the best performance when used with cudaStreamWaitEvent() and cudaEventQuery().
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(
                    ApiInterface,
                    ApiInterface::eventCreateWithFlags(
                        &m_nativeEvent,
                        policies.getTiming() == timing::enabled
                            ? ApiInterface::eventDefault
                            : ApiInterface::eventDefault | ApiInterface::eventDisableTiming));
            }

            ~Event()
            {
                ALPAKA_LOG_FUNCTION(onHost::logger::event);
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_NOEXCEPT(
                    ApiInterface,
                    ApiInterface::setDevice(internal::getNativeHandle(*m_device.get())));
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_NOEXCEPT(ApiInterface, ApiInterface::eventSynchronize(m_nativeEvent));
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_NOEXCEPT(ApiInterface, ApiInterface::eventDestroy(m_nativeEvent));
            }

            Event(Event const&) = delete;
            Event& operator=(Event const&) = delete;

            Event(Event&&) = delete;
            Event& operator=(Event&&) = delete;

            bool operator==(Event const& other) const
            {
                return m_idx == other.m_idx && m_device == other.m_device;
            }

            bool operator!=(Event const& other) const
            {
                return !(*this == other);
            }

        private:
            /** Lets the tests read the state, and call the single steps of record(), isEventComplete() and wait(). */
            friend struct ::alpaka::test::EventStateAccess;

            friend struct unifiedCudaHip::Queue<T_Device>;

            friend struct alpaka::internal::GetName;

            std::string getName() const
            {
                return std::string("unifiedCudaHip::Event id=") + std::to_string(m_idx);
            }

            friend struct onHost::internal::GetNativeHandle;

            /** Gives out the native CUDA/HIP event.
             *
             * This is what onHost::getNativeHandle() calls. With the native event the caller can record the event
             * without alpaka knowing. From this call on alpaka does not track the state of this event any more, and
             * asks the runtime every time.
             *
             * @return The native CUDA/HIP event.
             */
            [[nodiscard]] auto getNativeHandle() const noexcept
            {
                markAsUnknown();
                return m_nativeEvent;
            }

            friend struct onHost::internal::Enqueue;

            /** Records the event in the given CUDA/HIP stream.
             *
             * While the runtime is being called, isEventComplete() and wait() always ask the runtime and do not
             * remember its answer: until the call returns, the runtime may still answer for the previous time the
             * event was recorded.
             * When the call returns the state becomes kPending. If other threads are recording the same event at the
             * same time, it becomes kPending when the last of their calls returns.
             * If the call fails, alpaka cannot tell whether the event was recorded: the state becomes kUnknown, and
             * the exception is passed on.
             * If the state is kUnknown, it stays kUnknown.
             */
            void record(typename ApiInterface::Stream_t stream)
            {
                recordBegin();
                try
                {
                    ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(ApiInterface, ApiInterface::eventRecord(m_nativeEvent, stream));
                }
                catch(...)
                {
                    markAsUnknown();
                    throw;
                }
                recordEnd();
            }

            /** Makes the work submitted to the given CUDA/HIP stream after this call wait for the event.
             *
             * The runtime is always called, also for an event that is known to be complete: it may use the dependency
             * between the streams internally.
             */
            void streamWait(typename ApiInterface::Stream_t stream) const
            {
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(
                    ApiInterface,
                    ApiInterface::streamWaitEvent(stream, m_nativeEvent, 0));
            }

            friend struct onHost::internal::Wait;

            /** Blocks the calling thread until the event is complete.
             *
             * If the state is kEmpty or kComplete, returns without calling the runtime.
             * Otherwise asks the runtime to block until the event is complete. If the state was kPending it then
             * becomes kComplete, unless the event was recorded again, or its native handle given out, in the
             * meantime.
             */
            void wait() const
            {
                ALPAKA_LOG_FUNCTION(onHost::logger::event);
                auto const word = m_state.load(std::memory_order_acquire);
                if(word.state == kEmpty || word.state == kComplete)
                {
                    return;
                }
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(ApiInterface, ApiInterface::eventSynchronize(m_nativeEvent));
                markAsComplete(word);
            }

            friend struct alpaka::internal::GetDeviceType;

            auto getDeviceKind() const
            {
                return alpaka::internal::getDeviceKind(*m_device.get());
            }

            auto getDevice() const
            {
                return m_device;
            }

            std::shared_ptr<Event> getSharedPtr()
            {
                return this->shared_from_this();
            }

            friend struct onHost::internal::IsEventComplete;

            /** Checks whether the event is complete. An event that was never recorded is complete.
             *
             * If the state is kEmpty or kComplete, returns true without calling the runtime.
             * Otherwise asks the runtime and returns its answer. If the state was kPending and the event is complete,
             * the state becomes kComplete, unless the event was recorded again, or its native handle given out, while
             * the runtime was being asked.
             *
             * @return Whether the event is complete.
             */
            bool isEventComplete() const
            {
                auto const word = m_state.load(std::memory_order_acquire);
                if(word.state == kEmpty || word.state == kComplete)
                {
                    return true;
                }
                typename ApiInterface::Error_t ret = ApiInterface::success;
                ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_IGNORE(
                    ApiInterface,
                    ret = ApiInterface::eventQuery(m_nativeEvent),
                    ApiInterface::errorNotReady);
                if(ret != ApiInterface::success)
                {
                    return false;
                }
                markAsComplete(word);
                return true;
            }

            friend struct onHost::internal::GetDevice;

            template<typename, typename>
            friend struct onHost::internal::GetElapsedTime::Op;

            friend struct alpaka::internal::GetApi;

            /** Checks whether the event was never recorded.
             *
             * Only alpaka keeps track of this: for the runtime an event that was never recorded is complete.
             * Returns false once the native handle of the event has been given out, as the event may then have been
             * recorded without alpaka knowing.
             *
             * @return Whether the state is kEmpty.
             */
            [[nodiscard]] bool isStateEmpty() const noexcept
            {
                return state() == kEmpty;
            }

            /** Checks whether alpaka knows that the event was recorded and has not yet seen it complete.
             *
             * The runtime is not queried: the event may be complete already.
             *
             * @return Whether the state is kPending.
             */
            [[nodiscard]] bool isCachedStatePending() const noexcept
            {
                return state() == kPending;
            }

            /** Checks whether alpaka knows that the event was recorded and is complete.
             *
             * The runtime is not queried. False does not mean that the event is not complete: use isComplete() of the
             * event handle for that.
             *
             * @return Whether the state is kComplete.
             */
            [[nodiscard]] bool isCachedStateComplete() const noexcept
            {
                return state() == kComplete;
            }

            /** Reads the current state.
             *
             * @return kEmpty, kUnknown, kPending or kComplete, or a value from kWorking to kUnknown - 1 while the
             * event is being recorded.
             */
            [[nodiscard]] State state() const noexcept
            {
                return m_state.load(std::memory_order_acquire).state;
            }

            /** Marks the start of a call that records the event: counts one more call in progress. */
            void recordBegin() noexcept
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

            /** Marks the end of a call that records the event: counts one call less, and makes the event pending if
             * it was the last one in progress.
             */
            void recordEnd() noexcept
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

            /** Stops tracking the event: the state becomes kUnknown, and stays kUnknown. */
            void markAsUnknown() const noexcept
            {
                // An unconditional store is enough. Every other update is a compare-and-exchange that expects a state
                // different from kUnknown, so it fails after this store, and none of them leaves kUnknown. The record
                // counter is not used any more: it only tells one kPending from another.
                m_state.store(Word{kUnknown, 0u}, std::memory_order_release);
            }

            /** The state and the record counter, stored together in one atomic object.
             *
             * The record counter changes every time the event becomes kPending. isEventComplete() and wait() read
             * this object, call the runtime, and then store kComplete only if the whole object is still the same.
             * With the state alone they could not tell the kPending they read from a later kPending, after the event
             * was recorded again, and would mark the new record as complete with an answer about the old one.
             *
             * The alignment is that of a 64-bit integer: with the alignment of its members (4 bytes), clang does not
             * inline the atomic operations on this 8-byte object, and calls libatomic instead.
             */
            struct alignas(std::uint64_t) Word
            {
                State state;
                std::uint32_t records;
            };

            // compare_exchange compares all the bytes of the object: there must be no padding bytes among them.
            static_assert(std::has_unique_object_representations_v<Word>);
            static_assert(std::atomic<Word>::is_always_lock_free);

            /** Marks the event as complete, if nothing has happened to it since seen was read.
             *
             * The state becomes kComplete only if it was kPending and the whole object is still the same: if the
             * event was recorded again in the meantime, or its native handle given out, the answer of the runtime
             * was about the previous record, and nothing is changed.
             *
             * @param seen The state and the record counter that isEventComplete() or wait() read before calling the
             * runtime.
             */
            void markAsComplete(Word seen) const noexcept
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

            Handle<T_Device> m_device;
            uint32_t m_idx = 0u;
            typename ApiInterface::Event_t m_nativeEvent;
            mutable std::atomic<Word> m_state{Word{kEmpty, 0u}};
        };

    } // namespace unifiedCudaHip

    template<typename T_Device>
    struct internal::GetElapsedTime::Op<unifiedCudaHip::Event<T_Device>, unifiedCudaHip::Event<T_Device>>
    {
        auto operator()(unifiedCudaHip::Event<T_Device>& start, unifiedCudaHip::Event<T_Device>& end) const
            -> std::chrono::duration<double>
        {
            start.wait();
            end.wait();
            auto milliseconds = 0.0F;
            using ApiInterface = typename T_Device::ApiInterface;
            ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(
                ApiInterface,
                ApiInterface::eventElapsedTime(&milliseconds, start.m_nativeEvent, end.m_nativeEvent));
            return std::chrono::duration<double, std::milli>{static_cast<double>(milliseconds)};
        }
    };
} // namespace alpaka::onHost

namespace alpaka::internal
{
    template<typename T_Device>
    struct GetApi::Op<onHost::unifiedCudaHip::Event<T_Device>>
    {
        inline constexpr auto operator()(auto&& queue) const
        {
            return getApi(queue.m_device);
        }
    };
} // namespace alpaka::internal
#endif
