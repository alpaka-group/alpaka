/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "shared.hpp"

#if ALPAKA_LANG_HIP

#    include <catch2/catch_test_macros.hpp>
#    include <hip/hip_runtime.h>

#    include <atomic>
#    include <cstdint>
#    include <optional>
#    include <thread>

namespace alpaka::test
{
    inline void checkHip(hipError_t status, char const* expression)
    {
        INFO(expression << " failed: " << hipGetErrorString(status));
        REQUIRE(status == hipSuccess);
    }

    /** Select HIP device zero or skip the test if no device is available. */
    inline void selectHipDevice()
    {
        int deviceCount = 0;
        auto status = hipGetDeviceCount(&deviceCount);
        if(status != hipSuccess || deviceCount == 0)
            SKIP("No HIP device available");
        checkHip(hipSetDevice(0), "hipSetDevice");
    }

    template<>
    struct NativeBackend<api::Hip>
    {
        using DeviceHandle = int;
        using QueueHandle = hipStream_t;

        static constexpr bool canObserveDeviceWideSync = true;

        static DeviceHandle makeDeviceHandle(auto const&)
        {
            selectHipDevice();
            return 0;
        }

        static QueueHandle makeQueueHandle(DeviceHandle)
        {
            hipStream_t stream = nullptr;
            checkHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags");
            return stream;
        }

        static DeviceHandle toDeviceHandle(auto const& alpakaNativeHandle)
        {
            return alpakaNativeHandle;
        }

        static DeviceHandle invalidDeviceHandle()
        {
            return 999;
        }

        static void synchronize(QueueHandle stream)
        {
            checkHip(hipStreamSynchronize(stream), "hipStreamSynchronize");
        }

        static void destroyQueueHandle(QueueHandle stream) noexcept
        {
            (void) hipStreamDestroy(stream);
        }

        // A managed stream is destroyed together with its queue, so there is nothing left to synchronize.
        static void waitManaged(QueueHandle)
        {
        }

        struct Callback
        {
            BlockingHostCallbackState state;

            void submit(QueueHandle stream)
            {
                checkHip(ApiHipRt::launchHostFunc(stream, blockingHostCallback, &state), "launchHostFunc");
            }

            void waitStarted() const
            {
                waitFor(state.started, "host callback start");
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
