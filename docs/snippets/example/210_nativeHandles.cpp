/* Copyright 2026 René Widera
 * SPDX-License-Identifier: ISC
 */

#include "docsTest.hpp"

#include <alpaka/alpaka.hpp>

#include <catch2/catch_test_macros.hpp>

#if ALPAKA_LANG_CUDA
#    include <cuda_runtime.h>
#endif

#if ALPAKA_LANG_HIP
#    include <hip/hip_runtime.h>
#endif

#if ALPAKA_LANG_ONEAPI
#    include <sycl/sycl.hpp>
#endif

using namespace alpaka;

#if ALPAKA_LANG_CUDA

TEST_CASE("generic native device and queue, use cuda", "[docs]")
{
    auto sel = onHost::makeDeviceSelector(api::cuda, deviceKind::nvidiaGpu);
    if(!sel.isAvailable())
        return;

    uint32_t const nativeDevice = 0;
    REQUIRE(cudaSetDevice(static_cast<int>(nativeDevice)) == cudaSuccess);

    cudaStream_t nativeQueue{};
    REQUIRE(cudaStreamCreateWithFlags(&nativeQueue, cudaStreamNonBlocking) == cudaSuccess);

    {
        // BEGIN-TUTORIAL-generic-device-handle
        /* The type of the native device handle is depending on the API
        For example, CUDA and HIP uses uint32_t */
        uint32_t const nativeDevice = 0;

        auto selector = onHost::makeDeviceSelector(api::cuda, deviceKind::nvidiaGpu);
        onHost::Device device = selector.linkDevice(nativeDevice);
        // END-TUTORIAL-generic-device-handle

        // BEGIN-TUTORIAL-generic-queue-handle
        // queueKind::nonBlocking and queueKind::blocking are supported
        onHost::Queue queue = device.linkQueue(nativeQueue, queueKind::nonBlocking);
        // END-TUTORIAL-generic-queue-handle
    }

    // BEGIN-TUTORIAL-queue-raii-linked
    {
        auto selector = onHost::makeDeviceSelector(api::cuda, deviceKind::nvidiaGpu);
        onHost::Device device = selector.linkDevice(nativeDevice);

        onHost::Queue queue = device.linkQueue(nativeQueue, queueKind::nonBlocking);
        /* The alpaka::Device and alpaka::Queue are going out of scope.
         * Therefore, the destructors call device and queue synchronize before the alpaka handle destruction.
         * The native device and stream remain valid. */
    }
    // END-TUTORIAL-queue-raii-linked

    // BEGIN-TUTORIAL-queue-raii-unlink
    {
        auto selector = onHost::makeDeviceSelector(api::cuda, deviceKind::nvidiaGpu);
        onHost::Device device = selector.linkDevice(nativeDevice);
        {
            onHost::Queue queue = device.linkQueue(nativeQueue, queueKind::nonBlocking);
            device.unlinkQueue(nativeQueue);
            /* The alpaka::Queue goes out of scope.
             * Because it was unlinked, its destructor does not synchronize the native stream. */
        }
        /* You can unlink a device even if you still hold buffers created from the linked device.
         * They are valid as long as the native handle is not destroy, destroying the native handle before is undefined
         * behavior. The caller keeps owning the native handle and must not destroy it until this alpaka::Device is
         * gone. */
        selector.unlinkDevice(nativeDevice);
        /* The alpaka::Device goes out of scope.
         * Because it was unlinked, its destructor does not synchronize the native device. */
    }
    // END-TUTORIAL-queue-raii-unlink

    REQUIRE(cudaStreamDestroy(nativeQueue) == cudaSuccess);
}

TEST_CASE("native handle link - cuda", "[docs]")
{
    // BEGIN-TUTORIAL-nativeCuda
    auto selector = onHost::makeDeviceSelector(api::cuda, deviceKind::nvidiaGpu);
    if(!selector.isAvailable())
        return;

    uint32_t const nativeDevice = 0;
    REQUIRE(cudaSetDevice(static_cast<int>(nativeDevice)) == cudaSuccess);

    cudaStream_t nativeQueue{};
    REQUIRE(cudaStreamCreateWithFlags(&nativeQueue, cudaStreamNonBlocking) == cudaSuccess);

    {
        onHost::Device dev = selector.linkDevice(nativeDevice);
        {
            onHost::Queue q = dev.linkQueue(nativeQueue, queueKind::nonBlocking);

            Vec const extents = Vec{8u};
            auto buffer = onHost::alloc<int>(dev, extents);
            onHost::iota(q, 0, buffer);
            auto host = onHost::allocHost<int>(extents);
            onHost::memcpy(q, host, buffer);
            onHost::wait(q);
            CHECK(host[0] == 0);

            dev.unlinkQueue(nativeQueue);
        }
        // All alpaka queues and buffers are destroyed; now the native device can be unlinked.
        selector.unlinkDevice(nativeDevice);
    }

    // The alpaka handles are destroyed above; only now the native objects may be destroyed.
    REQUIRE(cudaStreamDestroy(nativeQueue) == cudaSuccess);
    // END-TUTORIAL-nativeCuda
}
#endif

#if ALPAKA_LANG_HIP
TEST_CASE("native handle link - hip", "[docs]")
{
    // BEGIN-TUTORIAL-nativeHip
    auto selector = onHost::makeDeviceSelector(api::hip, deviceKind::amdGpu);
    if(!selector.isAvailable())
        return;

    uint32_t const nativeDevice = 0;
    REQUIRE(hipSetDevice(static_cast<int>(nativeDevice)) == hipSuccess);

    hipStream_t nativeQueue{};
    REQUIRE(hipStreamCreateWithFlags(&nativeQueue, hipStreamNonBlocking) == hipSuccess);

    {
        onHost::Device dev = selector.linkDevice(nativeDevice);
        {
            onHost::Queue q = dev.linkQueue(nativeQueue, queueKind::nonBlocking);

            Vec const extents = Vec{8u};
            auto buffer = onHost::alloc<int>(dev, extents);
            onHost::iota(q, 0, buffer);
            auto host = onHost::allocHost<int>(extents);
            onHost::memcpy(q, host, buffer);
            onHost::wait(q);
            CHECK(host[0] == 0);

            dev.unlinkQueue(nativeQueue);
        }
        // All alpaka queues and buffers are destroyed; now the native device can be unlinked.
        selector.unlinkDevice(nativeDevice);
    }

    // The alpaka handles are destroyed above; only now the native objects may be destroyed.
    REQUIRE(hipStreamDestroy(nativeQueue) == hipSuccess);
    // END-TUTORIAL-nativeHip
}
#endif

#if ALPAKA_LANG_ONEAPI
TEST_CASE("native handle link - oneapi", "[docs]")
{
    // BEGIN-TUTORIAL-nativeOneApi
    auto selector = onHost::makeDeviceSelector(api::oneApi, deviceKind::intelGpu);
    if(!selector.isAvailable())
        return;

    sycl::device const syclDevice{detail::SYCLDeviceSelector<deviceKind::IntelGpu>{}};
    sycl::context const syclContext{syclDevice};
    std::pair<sycl::device, sycl::context> const nativeDevice{syclDevice, syclContext};
    sycl::queue nativeQueue{syclContext, syclDevice, sycl::property::queue::in_order{}};

    {
        onHost::Device dev = selector.linkDevice(nativeDevice);
        {
            onHost::Queue q = dev.linkQueue(nativeQueue, queueKind::nonBlocking);

            Vec const extents = Vec{8u};
            auto buffer = onHost::alloc<int>(dev, extents);
            onHost::iota(q, 0, buffer);
            auto host = onHost::allocHost<int>(extents);
            onHost::memcpy(q, host, buffer);
            onHost::wait(q);
            CHECK(host[0] == 0);

            dev.unlinkQueue(nativeQueue);
        }
        // All alpaka queues and buffers are destroyed; now the native device can be unlinked.
        selector.unlinkDevice(nativeDevice);
    }
    // END-TUTORIAL-nativeOneApi
}
#endif
