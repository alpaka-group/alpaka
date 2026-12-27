/* Copyright 2025 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/cuda/Api.hpp"
#include "alpaka/api/unifiedCudaHip/ComputeApi.hpp"
#include "alpaka/core/config.hpp"

#include <type_traits>

#if ALPAKA_LANG_CUDA

namespace alpaka::onAcc::unifiedCudaHip::internal
{
    template<>
    struct WarpSize::Get<alpaka::deviceKind::NvidiaGpu>
    {
        constexpr auto operator()() const
        {
            return std::integral_constant<uint32_t, 32u>{};
        }
    };

    /** CUDA expects the minimum number of resident blocks per multiprocessor.
     *
     * The number of blocks is derived from the number of warps of a block with the maximum number of threads.
     */
    template<alpaka::concepts::DeviceKind T_DeviceKind>
    struct ConvertMinWarpsPerMultiprocessor::Op<api::Cuda, T_DeviceKind>
    {
        constexpr uint32_t operator()(uint32_t const maxThreadsPerBlock, uint32_t const minWarpsPerMultiprocessor)
            const
        {
            constexpr uint32_t warpSize = WarpSize::Get<T_DeviceKind>{}();
            return alpaka::divCeil(minWarpsPerMultiprocessor, alpaka::divCeil(maxThreadsPerBlock, warpSize));
        }
    };
} // namespace alpaka::onAcc::unifiedCudaHip::internal

#endif
