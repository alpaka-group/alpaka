/* Copyright 2024 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once
#include "alpaka/api/host/block/mem/SharedStorage.hpp"
#include "alpaka/core/common.hpp"

#if ALPAKA_OMP

namespace alpaka::onAcc
{
    namespace cpu
    {
        template<std::size_t T_dataAlignBytes>
        struct OmpStaticShared : private detail::SharedStorage<T_dataAlignBytes>
        {
            template<typename T, size_t T_unique>
            T& allocVar()
            {
                using Base = detail::SharedStorage<T_dataAlignBytes>;

                auto* data = Base::template getVarPtr<T>(T_unique);

                if(!data)
                {
                    // Assure that all threads have executed the return of the last allocBlockSharedArr function (if
                    // there was one before).
#    pragma omp barrier
#    pragma omp single nowait
                    {
                        Base::template alloc<T>(T_unique);
                    }

#    pragma omp barrier
                    // lookup for the data chunk allocated by the master thread
                    data = Base::template getLatestVarPtr<T>();
                }
                ALPAKA_ASSERT(data != nullptr);
                return *data;
            }

            template<typename T, size_t T_unique>
            T* allocDynamic(uint32_t numBytes)
            {
                using Base = detail::SharedStorage<T_dataAlignBytes>;

                auto* data = Base::template getVarPtr<T>(T_unique, numBytes);

                if(!data)
                {
                    // Assure that all threads have executed the return of the last allocBlockSharedArr function (if
                    // there was one before).
#    pragma omp barrier
#    pragma omp single nowait
                    {
                        Base::template allocDynamic<T>(T_unique, numBytes);
                    }

#    pragma omp barrier
                    // lookup for the data chunk allocated by the master thread
                    data = Base::template getVarPtr<T>(T_unique, numBytes);
                }
                ALPAKA_ASSERT(data != nullptr);
                return data;
            }

            void reset()
            {
            }
        };
    } // namespace cpu
} // namespace alpaka::onAcc

#endif
