/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/concepts/api.hpp"
#include "alpaka/api/cuda/IdxLayer.hpp"
#include "alpaka/api/cuda/computeApi.hpp"
#include "alpaka/api/hip/IdxLayer.hpp"
#include "alpaka/api/hip/computeApi.hpp"
#include "alpaka/api/unifiedCudaHip/ComputeApi.hpp"
#include "alpaka/core/Dict.hpp"
#include "alpaka/core/config.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/onHost/FrameSpec.hpp"
#include "alpaka/onHost/LaunchPolicyList.hpp"
#include "alpaka/tag.hpp"

#include <cstdint>
#include <type_traits>

#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP

namespace alpaka::onHost::unifiedCudaHip
{
    template<
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename TKernelBundle,
        typename T_OptimizedThreadSpec,
        typename T_LaunchPolicyList>
    __device__ ALPAKA_FN_INLINE void gpuKernelBody(
        TKernelBundle const& kernelBundle,
        T_OptimizedThreadSpec const& optimizedThreadSpec)
    {
        // the executor and the kind of specification are part of the launch policy list type
        using SpecType = typename T_LaunchPolicyList::SpecType;
        constexpr auto warpSizeValue = alpaka::onAcc::unifiedCudaHip::internal::WarpSize::Get<T_DeviceKind>{}();
        auto acc = onAcc::Acc{
            joinDict(
                Dict{
                    DictEntry(layer::block, onAcc::unifiedCudaHip::BlockLayer{optimizedThreadSpec}),
                    DictEntry(layer::thread, onAcc::unifiedCudaHip::ThreadLayer{optimizedThreadSpec}),
                    DictEntry(object::launchedWidthFrameSpec, std::bool_constant<isFrameSpec_v<SpecType>>{}),
                    DictEntry(action::threadBlockSync, onAcc::unifiedCudaHip::Sync{}),
                    DictEntry(object::api, T_Api{}),
                    DictEntry(object::deviceKind, T_DeviceKind{}),
                    DictEntry(object::exec, SpecType::getExecutor()),
                    DictEntry(object::warpSize, warpSizeValue)},
                T_LaunchPolicyList::getAccDict()),
        };
        kernelBundle(acc);
    }

    /** GPU kernel entry points
     *
     * gpuKernelLaunchBounds is used if the maximum number of threads per block is known at compile time, from
     * onHost::hint::MaxThreadsPerBlock or a compile time number of threads per block. Without
     * onHost::hint::MinWarpsPerMultiprocessor T_minWarpsPerMultiprocessor is zero, the native second argument of
     * __launch_bounds__ is zero too, which is equal to omitting it.
     * The native second argument is computed inside the attribute, the warp size of the host and device compile path
     * can differ.
     *
     * __launch_bounds__ belongs to the kernel symbol, a kernel symbol can only have one set of launch bounds. The
     * bounds and T_LaunchPolicyList are template parameters and template arguments are part of the mangled kernel
     * name, therefore each combination of hints is a separate instantiation with its own symbol and its own launch
     * bounds, although the function parameters of all instantiations are the same. T_LaunchPolicyList is required in
     * all entry points, also without bounds, because the hints are part of the accelerator, see
     * onHost::LaunchPolicyList::getAccDict().
     * @{
     */
    template<
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename TKernelBundle,
        typename T_OptimizedThreadSpec,
        typename T_LaunchPolicyList>
    __global__ void gpuKernel(TKernelBundle const kernelBundle, T_OptimizedThreadSpec const optimizedThreadSpec)
    {
        gpuKernelBody<T_Api, T_DeviceKind, TKernelBundle, T_OptimizedThreadSpec, T_LaunchPolicyList>(
            kernelBundle,
            optimizedThreadSpec);
    }

    template<
        uint32_t T_maxThreadsPerBlock,
        uint32_t T_minWarpsPerMultiprocessor,
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename TKernelBundle,
        typename T_OptimizedThreadSpec,
        typename T_LaunchPolicyList>
    __global__ void __launch_bounds__(
        T_maxThreadsPerBlock,
        (alpaka::onAcc::unifiedCudaHip::internal::convertMinWarpsPerMultiprocessor(
            T_Api{},
            T_DeviceKind{},
            T_maxThreadsPerBlock,
            T_minWarpsPerMultiprocessor)))
        gpuKernelLaunchBounds(TKernelBundle const kernelBundle, T_OptimizedThreadSpec const optimizedThreadSpec)
    {
        gpuKernelBody<T_Api, T_DeviceKind, TKernelBundle, T_OptimizedThreadSpec, T_LaunchPolicyList>(
            kernelBundle,
            optimizedThreadSpec);
    }

    /** @} */

    /** Select the kernel entry point for the launch policies
     *
     * @tparam T_NumThreads type of the number of threads per block, a compile time vector is a launch bound if
     * onHost::hint::MaxThreadsPerBlock is not supplied
     * @return pointer to the kernel entry point
     */
    template<
        alpaka::concepts::Api T_Api,
        alpaka::concepts::DeviceKind T_DeviceKind,
        typename TKernelBundle,
        typename T_OptimizedThreadSpec,
        alpaka::concepts::LaunchPolicyList T_LaunchPolicyList,
        alpaka::concepts::Vector T_NumThreads>
    ALPAKA_FN_HOST constexpr auto getGpuKernel()
    {
        constexpr uint32_t maxThreadsPerBlock
            = onHost::internal::getNativeMaxThreadsPerBlock<T_LaunchPolicyList, T_NumThreads>();
        if constexpr(maxThreadsPerBlock == 0u)
            return gpuKernel<T_Api, T_DeviceKind, TKernelBundle, T_OptimizedThreadSpec, T_LaunchPolicyList>;
        else
            return gpuKernelLaunchBounds<
                maxThreadsPerBlock,
                onHost::internal::getNativeMinWarpsPerMultiprocessor<T_LaunchPolicyList>(),
                T_Api,
                T_DeviceKind,
                TKernelBundle,
                T_OptimizedThreadSpec,
                T_LaunchPolicyList>;
    }
} // namespace alpaka::onHost::unifiedCudaHip

#endif
