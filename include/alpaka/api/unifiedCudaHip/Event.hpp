/* Copyright 2025 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */


#pragma once

#include "alpaka/api/cuda/IdxLayer.hpp"
#include "alpaka/api/generic.hpp"
#include "alpaka/api/hip/IdxLayer.hpp"
#include "alpaka/api/unifiedCudaHip/CachedEventState.hpp"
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

#    include <chrono>
#    include <cstdint>
#    include <sstream>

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
         * The state that alpaka tracks for the event, and the rules to update it, are implemented in
         * CachedEventState, from which the event inherits.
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
        struct alignas(core::getDestructiveInterferenceSize()) Event
            : CachedEventState
            , std::enable_shared_from_this<Event<T_Device>>
        {
            using ApiInterface = typename T_Device::ApiInterface;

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
            /** Lets the tests replace the native event. */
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
             * The state of the event is updated as described in CachedEventState::trackRecord().
             */
            void record(typename ApiInterface::Stream_t stream)
            {
                trackRecord(
                    [this, stream]()
                    {
                        ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(
                            ApiInterface,
                            ApiInterface::eventRecord(m_nativeEvent, stream));
                    });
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
             * If alpaka knows that the event was never recorded, or that it is complete, returns without calling the
             * runtime: see CachedEventState::trackWait().
             */
            void wait() const
            {
                ALPAKA_LOG_FUNCTION(onHost::logger::event);
                trackWait(
                    [this]()
                    {
                        ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK(ApiInterface, ApiInterface::eventSynchronize(m_nativeEvent));
                    });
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
             * If alpaka knows that the event was never recorded, or that it is complete, returns true without calling
             * the runtime: see CachedEventState::trackIsComplete().
             *
             * @return Whether the event is complete.
             */
            bool isEventComplete() const
            {
                return trackIsComplete(
                    [this]() -> bool
                    {
                        typename ApiInterface::Error_t ret = ApiInterface::success;
                        ALPAKA_UNIFORM_CUDA_HIP_RT_CHECK_IGNORE(
                            ApiInterface,
                            ret = ApiInterface::eventQuery(m_nativeEvent),
                            ApiInterface::errorNotReady);
                        return ret == ApiInterface::success;
                    });
            }

            friend struct onHost::internal::GetDevice;

            template<typename, typename>
            friend struct onHost::internal::GetElapsedTime::Op;

            friend struct alpaka::internal::GetApi;

            Handle<T_Device> m_device;
            uint32_t m_idx = 0u;
            typename ApiInterface::Event_t m_nativeEvent;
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
