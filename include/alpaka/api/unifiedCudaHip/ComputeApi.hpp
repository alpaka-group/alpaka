/* Copyright 2024 Jeffrey Kelling, Rene Widera, Bernhard Manfred Gruber, René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/concepts/api.hpp"
#include "alpaka/api/unifiedCudaHip/concepts.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/core/config.hpp"
#include "alpaka/onAcc/internal/interface.hpp"
#include "alpaka/tag.hpp"

#include <cstddef>
#include <cstdint>

#if ALPAKA_LANG_CUDA || ALPAKA_LANG_HIP

namespace alpaka::onAcc
{
    namespace unifiedCudaHip
    {

        struct Sync
        {
            __device__ void operator()() const
            {
                __syncthreads();
            }
        };

        namespace internal
        {
            /** This trait is only for uniform CUDA and HIP warp size abstraction
             *
             * Use onAcc::internal::GetWarpSize to query the warp size independent of the API.
             * The warp size must be a std::integral_constant<uint32_t,X>.
             */
            struct WarpSize
            {
                template<alpaka::concepts::DeviceKind T_DeviceKind>
                struct Get;
            };

            /** Convert onHost::hint::MinWarpsPerMultiprocessor to the native second argument of __launch_bounds__.
             */
            struct ConvertMinWarpsPerMultiprocessor
            {
                template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind>
                struct Op;
            };

            /** @param maxThreadsPerBlock first argument of __launch_bounds__
             * @param minWarpsPerMultiprocessor desired minimum number of resident warps per multiprocessor, zero if
             * not supplied
             * @return native value of the second __launch_bounds__ argument, zero if minWarpsPerMultiprocessor is
             * zero: __launch_bounds__(X, 0) is equal to __launch_bounds__(X), one is not because it changes the
             * register allocation
             */
            ALPAKA_FN_HOST_ACC constexpr uint32_t convertMinWarpsPerMultiprocessor(
                alpaka::concepts::Api auto const api,
                alpaka::concepts::DeviceKind auto const deviceKind,
                uint32_t const maxThreadsPerBlock,
                uint32_t const minWarpsPerMultiprocessor)
            {
                if(minWarpsPerMultiprocessor == 0u)
                    return 0u;
                return ConvertMinWarpsPerMultiprocessor::Op<ALPAKA_TYPEOF(api), ALPAKA_TYPEOF(deviceKind)>{}(
                    maxThreadsPerBlock,
                    minWarpsPerMultiprocessor);
            }
        } // namespace internal
    } // namespace unifiedCudaHip
} // namespace alpaka::onAcc

namespace alpaka::onAcc::internalCompute
{
    template<typename T, typename T_Acc>
    requires alpaka::concepts::UnifiedCudaHipExecutor<ALPAKA_TYPEOF(std::declval<T_Acc>()[object::exec])>
    struct SharedMemory::Dynamic<T, T_Acc>
    {
        /** Get dynamic shared memory as pointer.
         *
         * @tparam T_Defer is deferring the evaluation to avoid CUDA compile errors e.g. for CUDA 12.9 with clang 19 as
         * host compiler: error #20093-D: address of a __shared__ variable "shMem" cannot be directly taken in a host
         * function
         */
        template<typename T_Defer = T>
        __device__ auto operator()(auto const& acc) const -> T*
        {
            alpaka::unused(acc);
            // Because unaligned access to variables is not allowed in device code,
            // we use the widest possible alignment supported by CUDA types to have
            // all types aligned correctly.
            // See:
            //   - http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared
            //   - http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#vector-types
            extern __shared__ std::byte shMem alignas(std::max_align_t)[];
            return reinterpret_cast<T*>(shMem);
        }
    };

    template<typename T, size_t T_uniqueId, typename T_Acc>
    requires alpaka::concepts::UnifiedCudaHipExecutor<ALPAKA_TYPEOF(std::declval<T_Acc>()[object::exec])>
    struct SharedMemory::Static<T, T_uniqueId, T_Acc>
    {
        /** Get a static shared memory object as reference.
         *
         * @tparam T_Defer is deferring the evaluation to avoid CUDA compile errors e.g. for CUDA 12.9 with clang 19 as
         * host compiler: error #20093-D: address of a __shared__ variable "shMem" cannot be directly taken in a host
         * function
         */
        template<typename T_Defer = T>
        __device__ decltype(auto) operator()(auto const& acc) const
        {
            alpaka::unused(acc);
            __shared__ uint8_t shMem alignas(alignof(T))[sizeof(T)];
            return *(reinterpret_cast<T*>(shMem));
        }
    };
} // namespace alpaka::onAcc::internalCompute

#endif
