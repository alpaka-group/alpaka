/* Copyright 2026 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <chrono>
#include <thread>

namespace alpaka::test
{
    /** Backend specific native handle operations used by the backend independent tests.
     *
     * Every native backend specializes this trait. The base template is intentionally incomplete so that a backend
     * without a trait specialization fails to compile.
     */
    template<typename T_Api>
    struct NativeBackend;

    /** Wait until the atomic flag is set or fail the test after a timeout. */
    inline void waitFor(std::atomic<bool> const& flag, char const* label)
    {
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while(!flag.load(std::memory_order_acquire))
        {
            if(std::chrono::steady_clock::now() >= deadline)
                FAIL("Timeout while waiting for " << label);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    /** State used by a native host callback which blocks until the test releases it. */
    struct BlockingHostCallbackState
    {
        std::atomic<bool> started{false};
        std::atomic<bool> finished{false};
        std::atomic<bool> release{false};
    };

    /** Body of the blocking native host callback shared by the CUDA and HIP backends. */
    inline void blockingHostCallback(void* data)
    {
        auto* state = static_cast<BlockingHostCallbackState*>(data);
        state->started.store(true, std::memory_order_release);
        while(!state->release.load(std::memory_order_acquire))
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        state->finished.store(true, std::memory_order_release);
    }
} // namespace alpaka::test
