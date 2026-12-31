/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "shared.hpp"

#if ALPAKA_LANG_ONEAPI

#    include <catch2/catch_test_macros.hpp>
#    include <sycl/sycl.hpp>

#    include <atomic>
#    include <chrono>
#    include <thread>
#    include <utility>

namespace alpaka::test
{
    template<>
    struct NativeBackend<api::OneApi>
    {
        using DeviceHandle = std::pair<sycl::device, sycl::context>;
        using QueueHandle = sycl::queue;

        static constexpr bool canObserveDeviceWideSync = false;

        static DeviceHandle makeDeviceHandle(auto const& deviceSpec)
        {
            auto const deviceKind = deviceSpec.getDeviceKind();
            sycl::device nativeDevice{detail::SYCLDeviceSelector<ALPAKA_TYPEOF(deviceKind)>{}};
            sycl::context nativeContext{nativeDevice};
            return {nativeDevice, nativeContext};
        }

        static QueueHandle makeQueueHandle(DeviceHandle deviceHandle)
        {
            return sycl::queue{deviceHandle.second, deviceHandle.first, {sycl::property::queue::in_order{}}};
        }

        static DeviceHandle toDeviceHandle(auto const& alpakaNativeHandle)
        {
            return alpakaNativeHandle;
        }

        static DeviceHandle invalidDeviceHandle()
        {
            sycl::device nativeDevice{};
            sycl::context nativeContext{nativeDevice};
            return {nativeDevice, nativeContext};
        }

        static void synchronize(QueueHandle queue)
        {
            queue.wait_and_throw();
        }

        static void destroyQueueHandle(QueueHandle) noexcept
        {
        }

        // The native queue handle is a copy and stays valid after the alpaka managed queue is gone.
        static void waitManaged(QueueHandle queue)
        {
            queue.wait_and_throw();
        }

        struct Callback
        {
            BlockingHostCallbackState state;

            void submit(QueueHandle queue)
            {
                auto* statePtr = &state;
                [[maybe_unused]] auto event = queue.submit(
                    [statePtr](sycl::handler& cgh)
                    {
                        cgh.host_task(
                            [statePtr]()
                            {
                                statePtr->started.store(true, std::memory_order_release);
                                while(!statePtr->release.load(std::memory_order_acquire))
                                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                                statePtr->finished.store(true, std::memory_order_release);
                            });
                    });
            }

            void waitStarted() const
            {
                waitFor(state.started, "host task start");
            }

            bool finished() const
            {
                return state.finished.load(std::memory_order_acquire);
            }

            void release()
            {
                state.release.store(true, std::memory_order_release);
            }
        };

        static Callback makeCallback()
        {
            return Callback{};
        }
    };
} // namespace alpaka::test

#endif
