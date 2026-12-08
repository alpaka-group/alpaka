/* Copyright 2024 René Widera, Simeon Ehrig
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/host/cpuArchSize.hpp"
#include "alpaka/api/syclGeneric/Api.hpp"
#include "alpaka/api/trait.hpp"
#include "alpaka/concepts.hpp"
#include "alpaka/mem/trait.hpp"
#include "alpaka/onHost/trait.hpp"
#include "alpaka/utility.hpp"

#include <string>

namespace alpaka
{
    namespace api
    {
        struct OneApi : public GenericSycl<OneApi>
        {
            static std::string getName()
            {
                return "OneApi";
            }
        };

        constexpr auto oneApi = OneApi{};
    } // namespace api

#if ALPAKA_LANG_ONEAPI

    namespace onHost::trait
    {
        template<>
        struct IsPlatformAvailable::Op<api::OneApi> : std::true_type
        {
        };

        template<>
        struct IsDeviceSupportedBy::Op<deviceKind::IntelGpu, api::OneApi> : std::true_type
        {
        };

        template<>
        struct IsDeviceSupportedBy::Op<deviceKind::NvidiaGpu, api::OneApi> : std::true_type
        {
        };

        template<>
        struct IsDeviceSupportedBy::Op<deviceKind::AmdGpu, api::OneApi> : std::true_type
        {
        };

        template<>
        struct IsDeviceSupportedBy::Op<deviceKind::Cpu, api::OneApi> : std::true_type
        {
        };

        /** This limit is not exact but for typical CPUs, and GPUs from Intel, NVIDIA and AMD we can at least use 1024
         * threads per block.
         *  @todo Check if this produces issues on FPGAs, in this case the deviceKind should be used and the
         * limit should be different for each deviceKind.
         */
        template<alpaka::concepts::DeviceKind T_DeviceKind>
        struct GetMaxThreadsPerBlock::Op<api::OneApi, T_DeviceKind, exec::OneApi>
        {
            consteval uint32_t operator()(api::OneApi const, T_DeviceKind const, exec::OneApi const) const
            {
                return 1024u;
            }
        };
    } // namespace onHost::trait

#endif
    namespace trait
    {

        template<typename T_Type>
        struct GetArchSimdWidth::Op<T_Type, api::OneApi, deviceKind::Cpu>
        {
            constexpr uint32_t operator()(api::OneApi const, deviceKind::Cpu const) const
            {
                return onHost::internal::getCPUSimdWidth<T_Type>();
            }
        };

        template<>
        struct GetNumPipelines::Op<api::OneApi, deviceKind::Cpu>
        {
            constexpr uint32_t operator()(api::OneApi const, deviceKind::Cpu const) const
            {
                return onHost::internal::getCPUNumPipelines();
            }
        };

        template<>
        struct GetCachelineSize::Op<api::OneApi, deviceKind::Cpu>
        {
            constexpr uint32_t operator()(api::OneApi const, deviceKind::Cpu const) const
            {
                return onHost::internal::getCPUCachelineSize();
            }
        };

        // for GPU
        template<typename T_Type, concepts::GpuType T_DeviceKind>
        struct GetArchSimdWidth::Op<T_Type, api::OneApi, T_DeviceKind>
        {
            constexpr uint32_t operator()(api::OneApi const, T_DeviceKind const) const
            {
                /** vector load and store width in bytes */
                // copied from CUDA/HIP -> not verified if this is the optional value
                constexpr std::size_t simdWidthInByte = 16u;
                return alpaka::divExZero(simdWidthInByte, sizeof(T_Type));
            }
        };

        template<>
        struct GetNumPipelines::Op<api::OneApi, deviceKind::AmdGpu>
        {
            constexpr uint32_t operator()(api::OneApi const, deviceKind::AmdGpu const) const
            {
                // following the specification we use in the native HIP implementation
                return 4u;
            }
        };

        template<>
        struct GetNumPipelines::Op<api::OneApi, deviceKind::NvidiaGpu>
        {
            constexpr uint32_t operator()(api::OneApi const, deviceKind::NvidiaGpu const) const
            {
                // following the specification we use in the native CUDA implementation
                return 2u;
            }
        };

        template<>
        struct GetNumPipelines::Op<api::OneApi, deviceKind::IntelGpu>
        {
            constexpr uint32_t operator()(api::OneApi const, deviceKind::IntelGpu const) const
            {
                // Using 4 as pipeline value is freely chosen and follows the value from alpaka 3.0. where we set it to
                // the largest value (it is 4 for AMD GPUs)
                // @todo validate this value for INTEL GPUs
                return 4u;
            }
        };

        template<concepts::GpuType T_DeviceKind>
        struct GetCachelineSize::Op<api::OneApi, T_DeviceKind>
        {
            constexpr uint32_t operator()(api::OneApi const, T_DeviceKind const) const
            {
                // loading 16 byte per thread will result in optimal memory bandwidth
                // copied from CUDA/HIP -> not verified if this is the optional value
                return 16u;
            }
        };

        template<typename T_Type>
        struct GetAdjustedAlignment::Op<T_Type, api::OneApi, deviceKind::IntelGpu>
        {
            consteval uint32_t operator()(api::OneApi const, deviceKind::IntelGpu const, uint32_t const alignmentBytes)
                const
            {
                /* Level Zero imposes a 64 KiB alignment limit.
                 @see https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2024.html
                 Quote: "Limit alignment of allocation requests at 64KB which is the only alignment supported by Level
                 Zero."
                */
                constexpr uint32_t onePageSize = 64u * 1024u;
                uint32_t tmp = alignmentBytes;
                while(tmp > onePageSize && tmp >= alignof(T_Type) * 2)
                {
                    tmp /= 2;
                }
                return tmp;
            }
        };
    } // namespace trait

    namespace onAcc::internal::trait
    {
        template<typename T_Acc>
        struct AutoIndexMapping::Op<T_Acc, api::OneApi, deviceKind::Cpu>
        {
            constexpr auto operator()(T_Acc const&, api::OneApi, deviceKind::Cpu) const
            {
                return layout::Contiguous{};
            }
        };
    } // namespace onAcc::internal::trait
} // namespace alpaka
