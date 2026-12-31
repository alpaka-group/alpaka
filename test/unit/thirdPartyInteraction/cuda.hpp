/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "shared.hpp"

#if ALPAKA_LANG_CUDA

#    include <catch2/catch_test_macros.hpp>
#    include <cuda_runtime.h>

#    include <atomic>
#    include <cstdint>
#    include <optional>
#    include <thread>

namespace alpaka::test
{
    inline void checkCuda(cudaError_t status, char const* expression)
    {
        INFO(expression << " failed: " << cudaGetErrorString(status));
        REQUIRE(status == cudaSuccess);
    }

    /** Select CUDA device zero or skip the test if no device is available. */
    inline void selectCudaDevice()
    {
        int deviceCount = 0;
        auto status = cudaGetDeviceCount(&deviceCount);
        if(status != cudaSuccess || deviceCount == 0)
            SKIP("No CUDA device available");
        checkCuda(cudaSetDevice(0), "cudaSetDevice");
    }

    template<>
    struct NativeBackend<api::Cuda>
    {
        using DeviceHandle = int;
        using QueueHandle = cudaStream_t;

        static constexpr bool canObserveDeviceWideSync = true;

        static DeviceHandle makeDeviceHandle(auto const&)
        {
            selectCudaDevice();
            return 0;
        }

        static QueueHandle makeQueueHandle(DeviceHandle)
        {
            cudaStream_t stream = nullptr;
            checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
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
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        }

        static void destroyQueueHandle(QueueHandle stream) noexcept
        {
            (void) cudaStreamDestroy(stream);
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
                checkCuda(ApiCudaRt::launchHostFunc(stream, blockingHostCallback, &state), "launchHostFunc");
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
