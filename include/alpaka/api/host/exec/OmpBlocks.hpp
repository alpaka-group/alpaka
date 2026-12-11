/* Copyright 2024 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/Vec.hpp"
#include "alpaka/api/host/IdxLayer.hpp"
#include "alpaka/api/host/block/mem/SingleThreadStaticShared.hpp"
#include "alpaka/api/host/block/sync/NoOp.hpp"
#include "alpaka/api/host/hwloc/utility.hpp"
#include "alpaka/core/Dict.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/meta/NdLoop.hpp"
#include "alpaka/onAcc/Acc.hpp"
#include "alpaka/onHost/ThreadSpec.hpp"
#include "alpaka/tag.hpp"

#include <cassert>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#if ALPAKA_OMP

namespace alpaka::onHost
{
    namespace cpu
    {
        template<onHost::concepts::ThreadSpec T_ThreadSpec>
        struct OmpBlocks
        {
            constexpr OmpBlocks(T_ThreadSpec threadSpec, uint32_t numaIdx, bool setThreadAffinity)
                : m_threadSpec{std::move(threadSpec)}
                , m_numaIdx{numaIdx}
                , m_setThreadAffinity{setThreadAffinity}
            {
                if(m_threadSpec.getNumThreads().product() != 1u)
                {
                    throw std::runtime_error("Thread block extent must be 1.");
                }
            }

            /** Execute the kernel bundle with OpenMP.
             *
             * @attention If this method is called from within an existing OpenMP parallel scope the function must be
             * called collectivly. All existing threads will execute the kernel bundle together and there will be no
             * thread synchronization after the function call.
             *
             * If the function is called from without beeing in a parallel OpenMP scope a OpenMP parallel for loop will
             * be used for exection.
             */
            void operator()(auto const& kernelBundle, auto const& dict) const
            {
                using NumThreadsVecType = typename T_ThreadSpec::NumThreadsVecType;

                bool shouldSetThreadAffinity = m_setThreadAffinity;

                /* Do not change the affinity if we are executed within a OpenMP parallel section, the user should keep
                 * the control over it.
                 */
                if(::omp_in_parallel() != 0)
                    shouldSetThreadAffinity = false;

                auto fn = [&kernelBundle,
                           &dict,
                           threadSpec = m_threadSpec,
                           numaIdx = m_numaIdx,
                           setThreadAffinity = shouldSetThreadAffinity]()
                {
                    if(setThreadAffinity)
                        internal::hwloc::setThreadAffinity(numaIdx);

                    // copy from num blocks to derive correct index type
                    auto blockIdx = threadSpec.getNumBlocks();
                    constexpr uint32_t simdWidth
                        = alpaka::getArchSimdWidth<uint8_t>(api::host, ALPAKA_TYPEOF(dict[object::deviceKind]){});
                    onAcc::cpu::SingleThreadStaticShared<simdWidth> blockSharedMem;

                    // dynamic shared mem
                    uint32_t blockDynSharedMemBytes = onHost::getDynSharedMemBytes(threadSpec, kernelBundle);
                    auto const blockDynSharedMemEntry = DictEntry{layer::dynShared, std::ref(blockSharedMem)};
                    auto const blockDynSharedMemBytesEntry
                        = DictEntry{object::dynSharedMemBytes, std::ref(blockDynSharedMemBytes)};

                    /* Only add dynamic shared memory objects if defined by the user, if not we will get a clean static
                     * assert if the kernel tries to access dynamic shared memory */
                    auto additionalDict = conditionalAppendDict<
                        trait::HasUserDefinedDynSharedMemBytes<T_ThreadSpec, ALPAKA_TYPEOF(kernelBundle)>::value>(
                        dict,
                        Dict{blockDynSharedMemEntry, blockDynSharedMemBytesEntry});

                    auto blockCount = threadSpec.getNumBlocks();

                    auto const blockLayerEntry = DictEntry{
                        layer::block,
                        onAcc::cpu::GenericLayer{std::cref(blockIdx), std::cref(blockCount)}};
                    auto const threadLayerEntry = DictEntry{layer::thread, onAcc::cpu::OneLayer<NumThreadsVecType>{}};
                    auto const blockSharedMemEntry = DictEntry{layer::shared, std::ref(blockSharedMem)};
                    auto const blockSyncEntry = DictEntry{action::threadBlockSync, onAcc::cpu::NoOp{}};
                    auto const warpSizeEntry = DictEntry{object::warpSize, std::integral_constant<uint32_t, 1u>{}};

                    auto acc = onAcc::Acc(joinDict(
                        Dict{blockLayerEntry, threadLayerEntry, blockSharedMemEntry, blockSyncEntry, warpSizeEntry},
                        additionalDict));

                    using ThreadIdxType = typename NumThreadsVecType::value_type;
#    pragma omp for nowait
                    for(ThreadIdxType i = 0; i < blockCount.product(); ++i)
                    {
                        blockIdx = mapToND(blockCount, i);
                        kernelBundle(acc);
                        blockSharedMem.reset();
                    }
                };

                if(::omp_in_parallel() != 0)
                {
                    /* We are already in a OpenMP parllel section, do not start a new section to avoid nested
                     * parallelism which is typical slow.
                     * There is no synchronization after the function execution happen, the caller is responsible for
                     * it.
                     */
                    fn();
                }
                else
                {
#    pragma omp parallel
                    fn();
                }
            }

        private:
            T_ThreadSpec m_threadSpec;
            uint32_t m_numaIdx;
            bool m_setThreadAffinity;
        };
    } // namespace cpu

    inline auto makeAcc(
        alpaka::onHost::concepts::ThreadSpec auto const& threadSpec,
        uint32_t numaIdx,
        bool setThreadAffinity) requires std::same_as<ALPAKA_TYPEOF(threadSpec.getExecutor()), exec::CpuOmpBlocks>
    {
        return cpu::OmpBlocks(threadSpec, numaIdx, setThreadAffinity);
    }
} // namespace alpaka::onHost

#endif
