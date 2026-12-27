/* Copyright 2025 Simeon Ehrig, René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/api/generic.hpp"
#include "alpaka/api/oneApi/StaticSharedMemory.hpp"
#include "alpaka/api/syclGeneric/Queue.hpp"
#include "alpaka/api/syclGeneric/onAcc.hpp"
#include "alpaka/core/config.hpp"
#include "alpaka/core/syclConfig.hpp"
#include "alpaka/onAcc/internal/globalMem.hpp"
#include "alpaka/onHost/internal/interface.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

#if ALPAKA_LANG_ONEAPI

#    ifndef ALPAKA_SYCL_NUM_MAX_SHARED_MEMORY_ALLOCATIONS
#        define ALPAKA_SYCL_NUM_MAX_SHARED_MEMORY_ALLOCATIONS 32u
#    endif

#    ifndef SYCL_EXT_ONEAPI_MEMCPY2D
#        error                                                                                                        \
            "SYCL_EXT_ONEAPI_MEMCPY2D is not defined. Extension https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_oneapi_memcpy2d.asciidoc is required!"
#    endif

namespace alpaka::onHost::internal
{
    template<typename T_Device, typename T_Dest, typename T_Extents>
    requires(alpaka::trait::getDim_v<T_Extents> > 1u)
    struct Memset::Op<syclGeneric::Queue<T_Device>, T_Dest, T_Extents>
    {
        void operator()(syclGeneric::Queue<T_Device>& queue, auto&& dest, uint8_t byteValue, T_Extents const& extents)
            const requires std::same_as<ALPAKA_TYPEOF(dest), T_Dest>
        {
            sycl::queue sycl_queue = queue.getNativeHandle();

            // use always 64bit precision to avoid overflows in the pitch calculations
            auto extentMd = pCast<size_t>(extents);
            if(extentMd.product() == size_t{0u})
                return;

            auto destPitch = pCast<size_t>(onHost::getPitches(dest));
            auto* destPtr = data(dest);

            constexpr auto dim = alpaka::trait::getDim_v<T_Extents>;

            sycl::event ev;

            if constexpr(dim == 2u)
            {
                ev = sycl_queue.ext_oneapi_memset2d(
                    destPtr,
                    destPitch.y(),
                    byteValue,
                    extentMd.x() * sizeof(alpaka::GetValueType_t<T_Dest>),
                    extentMd.y());
            }
            else if constexpr(dim >= 3u)
            {
                // dest must be contiguous memory after the 2 dimension
                bool isContiguous = true;

                /* Skip the fastest dimension.
                 * We need to check that we do not have padding between dimension 2->3 or higher.
                 * Padding in column or between rows is no problem because this is supported by 2d memcpy
                 */
                for(uint32_t d = dim - 2u; d >= 1u; --d)
                    isContiguous = isContiguous && (extentMd[d] * destPitch[d] == destPitch[d - 1u]);

                if(isContiguous)
                {
                    /* If the memory is contiguous in the dimensions higher than 2 we can emulate the N-dimensional
                     * memset with a 2D memset by mapping the higher dimensions into y.
                     * This is more efficient than calling the sycl memset function multiple times.
                     */
                    alpaka::concepts::Vector<size_t, 2u> auto mappedExtentMd = extentMd.template rshrink<2u>();
                    // remove x dimension, fuse all other dimensions into the y component
                    mappedExtentMd.y() = extentMd.eraseBack().product();

                    ev = memset2D<alpaka::GetValueType_t<T_Dest>>(
                        sycl_queue,
                        byteValue,
                        // 2D is nativ supported therefore we can handle the memset with a single call
                        ALPAKA_TYPEOF(mappedExtentMd)::fill(1u),
                        ALPAKA_TYPEOF(mappedExtentMd)::fill(0u),
                        mappedExtentMd,
                        destPtr,
                        destPitch.template rshrink<2u>());
                }
                else
                {
                    // remove the 2 fast moving dimensions
                    auto repetitions = extentMd.template rshrink<dim - 2u>(dim - 3u);
                    auto destPitchJump = destPitch.template rshrink<dim - 2u>(dim - 3u);

                    ev = memset2D<alpaka::GetValueType_t<T_Dest>>(
                        sycl_queue,
                        byteValue,
                        repetitions,
                        destPitchJump,
                        extentMd,
                        destPtr,
                        destPitch);
                }
            }

            queue.setLastEvent(ev);
        }

        /** Memset which calls multiple times the memset2D.
         *
         * The memset method is repetitions times repeated and the destPtr is advanced each time by the corresponding
         * pitches in bytes.
         *
         *  @param repetitions how often memset2D should be called
         *  @param destPitchJump bytes vector with pitches required to jump to the next 2D block to memset for the
         * destPtr. Dimension must be equal to repetitions.
         *  @param extentMd Extents to describe how many elements should be copied. Dimension should be equal to the
         * original buffer/view dimension.
         *  @param destPitchesOriginal Original pitches of destPtr. Dimension should be equal to the original
         * buffer/view dimension.
         */
        template<typename T_ValueType>
        sycl::event memset2D(
            sycl::queue& sycl_queue,
            uint8_t byteValue,
            alpaka::concepts::Vector<size_t> auto const& repetitions,
            alpaka::concepts::Vector<size_t> auto const& destPitchJump,
            alpaka::concepts::Vector<size_t> auto const& extentMd,
            void* destPtr,
            alpaka::concepts::Vector<size_t> auto const& destPitchesOriginal) const
        {
            static_assert(ALPAKA_TYPEOF(repetitions)::dim() == ALPAKA_TYPEOF(destPitchJump)::dim());
            static_assert(ALPAKA_TYPEOF(extentMd)::dim() == ALPAKA_TYPEOF(destPitchesOriginal)::dim());

            sycl::event ev;
            meta::ndLoopIncIdx(
                repetitions,
                [&](auto const& idx)
                {
                    if(idx != repetitions - ALPAKA_TYPEOF(repetitions)::fill(1u))
                    {
                        // Sycl is allowed to optimize and not create events for each call.
                        sycl_queue.ext_oneapi_memset2d(
                            reinterpret_cast<uint8_t*>(destPtr) + (idx * destPitchJump).sum(),
                            destPitchesOriginal.y(),
                            byteValue,
                            extentMd.x() * sizeof(T_ValueType),
                            extentMd.y());
                    }
                    else
                    {
                        // the last call must create an event
                        ev = sycl_queue.ext_oneapi_memset2d(
                            reinterpret_cast<uint8_t*>(destPtr) + (idx * destPitchJump).sum(),
                            destPitchesOriginal.y(),
                            byteValue,
                            extentMd.x() * sizeof(T_ValueType),
                            extentMd.y());
                    }
                });
            return ev;
        }
    };

    template<typename T_Device, typename T_Dest, typename T_Source, typename T_Extents>
    requires(alpaka::trait::getDim_v<T_Extents> > 1u)
    struct internal::Memcpy::Op<syclGeneric::Queue<T_Device>, T_Dest, T_Source, T_Extents>
    {
        /** Perform data copy.
         *
         * To understand the usage of pitches to shift pointers within the implementation see
         * https://alpaka.readthedocs.io/en/latest/advanced/datastorage.html#pitches
         */
        void operator()(
            syclGeneric::Queue<T_Device>& queue,
            auto&& dest,
            T_Source const& src,
            T_Extents const& extents) const requires std::same_as<ALPAKA_TYPEOF(dest), T_Dest>
        {
            sycl::queue sycl_queue = queue.getNativeHandle();

            // use always 64bit precision to avoid overflows in the pitch calculations
            auto extentMd = pCast<size_t>(extents);
            if(extentMd.product() == size_t{0u})
                return;

            auto* destPtr = data(dest);
            auto destPitch = pCast<size_t>(onHost::getPitches(dest));
            auto const* srcPtr = data(src);
            auto srcPitch = pCast<size_t>(onHost::getPitches(src));

            constexpr auto dim = alpaka::trait::getDim_v<T_Extents>;

            sycl::event ev;

            if constexpr(dim == 2u)
            {
                ev = sycl_queue.ext_oneapi_memcpy2d(
                    destPtr,
                    destPitch.y(),
                    srcPtr,
                    srcPitch.y(),
                    extentMd.x() * sizeof(alpaka::GetValueType_t<T_Dest>),
                    extentMd.y());
            }
            else if constexpr(dim >= 3u)
            {
                // Both src and dest must be contiguous memory after the 2 dimension
                bool isContiguous = true;

                /* Skip the fastest dimension.
                 * We need to check that we do not have padding between dimension 2->3 or higher.
                 * Padding in column or between rows is no problem because this is supported by 2d memcpy
                 */
                for(uint32_t d = dim - 2u; d >= 1u; --d)
                {
                    isContiguous = isContiguous && (extentMd[d] * destPitch[d] == destPitch[d - 1u])
                                   && (extentMd[d] * srcPitch[d] == srcPitch[d - 1u]);
                }

                if(isContiguous)
                {
                    /* If the memory is contiguous in the dimensions higher than 2 we can emulate the N-dimensional
                     * copy with a 2D memcpy by mapping the higher dimensions into y.
                     * This is more efficient than calling the sycl memcopy function multiple times.
                     */
                    alpaka::concepts::Vector<size_t, 2u> auto mappedExtentMd = extentMd.template rshrink<2u>();
                    // remove x dimension, fuse all other dimensions into the y component
                    mappedExtentMd.y() = extentMd.eraseBack().product();
                    using VecIdxType = ALPAKA_TYPEOF(mappedExtentMd);

                    ev = memcopy2D<alpaka::GetValueType_t<T_Dest>>(
                        sycl_queue,
                        // 2D is nativ supported therefore we can handle the memcpy with a single call
                        VecIdxType::fill(1u),
                        VecIdxType::fill(0u),
                        VecIdxType::fill(0u),
                        mappedExtentMd,
                        destPtr,
                        destPitch.template rshrink<2u>(),
                        srcPtr,
                        srcPitch.template rshrink<2u>());
                }
                else
                {
                    // remove the 2 fast moving dimensions
                    auto repetitions = extentMd.template rshrink<dim - 2u>(dim - 3u);
                    auto srcPitchJump = srcPitch.template rshrink<dim - 2u>(dim - 3u);
                    auto destPitchJump = destPitch.template rshrink<dim - 2u>(dim - 3u);

                    ev = memcopy2D<alpaka::GetValueType_t<T_Dest>>(
                        sycl_queue,
                        repetitions,
                        destPitchJump,
                        srcPitchJump,
                        extentMd,
                        destPtr,
                        destPitch,
                        srcPtr,
                        srcPitch);
                }
            }

            queue.setLastEvent(ev);
        }

        /** Memcopy which calls multiple times the 2D memcpy.
         *
         * The copy method is repetitions times repeated and the srcPtr and destPtr is advanced each time by the
         * corresponding pitches in bytes.
         *
         *  @param repetitions how often the 2D memcpy should be called
         *  @param destPitchJump bytes vector with pitches required to jump to the next 2D block to copy for the
         * destPtr. Dimension must be equal to repetitions.
         *  @param srcPitchJump bytes vector with pitches required to jump to the next 2D block to copy for the srcPtr.
         * Dimension must be equal to repetitions.
         *  @param extentMd Extents to describe how many elements should be copied. Dimension should be equal to the
         * original buffer/view dimension.
         *  @param destPitchesOriginal Original pitches of destPtr. Dimension should be equal to the original
         * buffer/view dimension.
         *  @param srcPitchesOriginal Original pitches of srcPtr. Dimension should be equal to the original buffer/view
         * dimension.
         */
        template<typename T_ValueType>
        sycl::event memcopy2D(
            sycl::queue& sycl_queue,
            alpaka::concepts::Vector<size_t> auto const& repetitions,
            alpaka::concepts::Vector<size_t> auto const& destPitchJump,
            alpaka::concepts::Vector<size_t> auto const& srcPitchJump,
            alpaka::concepts::Vector<size_t> auto const& extentMd,
            void* destPtr,
            alpaka::concepts::Vector<size_t> auto const& destPitchesOriginal,
            void const* srcPtr,
            alpaka::concepts::Vector<size_t> auto const& srcPitchesOriginal) const
        {
            static_assert(
                ALPAKA_TYPEOF(repetitions)::dim() == ALPAKA_TYPEOF(destPitchJump)::dim()
                && ALPAKA_TYPEOF(repetitions)::dim() == ALPAKA_TYPEOF(srcPitchJump)::dim());
            static_assert(
                ALPAKA_TYPEOF(extentMd)::dim() == ALPAKA_TYPEOF(destPitchesOriginal)::dim()
                && ALPAKA_TYPEOF(extentMd)::dim() == ALPAKA_TYPEOF(srcPitchesOriginal)::dim());

            sycl::event ev;
            meta::ndLoopIncIdx(
                repetitions,
                [&](auto const& idx)
                {
                    if(idx != repetitions - ALPAKA_TYPEOF(repetitions)::fill(1u))
                    {
                        // Sycl is allowed to optimize and not create events for each call.
                        sycl_queue.ext_oneapi_memcpy2d(
                            reinterpret_cast<uint8_t*>(destPtr) + (idx * destPitchJump).sum(),
                            destPitchesOriginal.y(),
                            reinterpret_cast<uint8_t const*>(srcPtr) + (idx * srcPitchJump).sum(),
                            srcPitchesOriginal.y(),
                            extentMd.x() * sizeof(T_ValueType),
                            extentMd.y());
                    }
                    else
                    {
                        // the last call must create an event
                        ev = sycl_queue.ext_oneapi_memcpy2d(
                            reinterpret_cast<uint8_t*>(destPtr) + (idx * destPitchJump).sum(),
                            destPitchesOriginal.y(),
                            reinterpret_cast<uint8_t const*>(srcPtr) + (idx * srcPitchJump).sum(),
                            srcPitchesOriginal.y(),
                            extentMd.x() * sizeof(T_ValueType),
                            extentMd.y());
                    }
                });

            return ev;
        }
    };

    // copy to device global memory
    template<typename T_Device, typename T_Source, typename T_Storage, typename T>
    struct internal::MemcpyDeviceGlobal::
        Op<syclGeneric::Queue<T_Device>, onAcc::internal::GlobalDeviceMemoryWrapper<T_Storage, T>, T_Source>
    {
        void operator()(
            syclGeneric::Queue<T_Device>& queue,
            onAcc::internal::GlobalDeviceMemoryWrapper<T_Storage, T> dest,
            auto&& source) const
        {
            ALPAKA_LOG_FUNCTION(onHost::logger::memory + onHost::logger::queue);
            sycl::queue sycl_queue = queue.getNativeHandle();
            void const* srcPtr{nullptr};
            if constexpr(std::is_pointer_v<ALPAKA_TYPEOF(source)>)
                srcPtr = source;
            else
                srcPtr = toVoidPtr(alpaka::onHost::data(source));
            sycl::event ev = sycl_queue.memcpy(dest.getHandle(alpaka::api::oneApi), srcPtr);
            queue.setLastEvent(ev);
        }
    };

    // copy from device global memory
    template<typename T_Device, typename T_Dest, typename T_Storage, typename T>
    struct internal::MemcpyDeviceGlobal::
        Op<syclGeneric::Queue<T_Device>, T_Dest, onAcc::internal::GlobalDeviceMemoryWrapper<T_Storage, T>>
    {
        void operator()(
            syclGeneric::Queue<T_Device>& queue,
            auto&& dest,
            onAcc::internal::GlobalDeviceMemoryWrapper<T_Storage, T> source) const
        {
            ALPAKA_LOG_FUNCTION(onHost::logger::memory + onHost::logger::queue);
            sycl::queue sycl_queue = queue.getNativeHandle();
            void* destPtr{nullptr};
            if constexpr(std::is_pointer_v<ALPAKA_TYPEOF(dest)>)
                destPtr = dest;
            else
                destPtr = toVoidPtr(alpaka::onHost::data(dest));
            sycl::event ev = sycl_queue.memcpy(destPtr, source.getHandle(alpaka::api::oneApi));
            queue.setLastEvent(ev);
        }
    };

    template<typename T_Device, typename T_Dest, typename T_Value, typename T_Extents>
    requires(alpaka::trait::getDim_v<T_Extents> > 1u)
    struct internal::Fill::Op<syclGeneric::Queue<T_Device>, T_Dest, T_Value, T_Extents>
    {
        void operator()(
            syclGeneric::Queue<T_Device>& queue,
            auto&& dest,
            T_Value elementValue,
            T_Extents const& extents) const
            requires std::same_as<ALPAKA_TYPEOF(dest), T_Dest>
                     && std::same_as<alpaka::GetValueType_t<ALPAKA_TYPEOF(dest)>, T_Value>
        {
            // avoid that we pass a SharedBuffer and convert non alpaka data views
            auto dataView = makeView(dest);

            alpaka::internal::generic::fill(
                queue,
                defaultExecutor(getDevice(queue)),
                dataView.getSubView(extents),
                elementValue);
        }
    };

    namespace detail
    {
        template<alpaka::concepts::Vector TVec>
        inline constexpr auto vecToSyclRange(TVec vec)
        {
            constexpr auto dim = std::decay_t<TVec>::dim();
            return [&vec]<auto... I>(std::index_sequence<I...>)
            // TODO: check if this is the correct order
            { return sycl::range<dim>(vec[I]...); }(std::make_index_sequence<dim>{});
        };

        template<alpaka::concepts::Vector T_NumBlocks, alpaka::concepts::Vector T_NumThreads>
        struct OptimizedThreadSpec
        {
            using NumBlocksVecType = typename T_NumBlocks::UniVec;
            using NumThreadsVecType = T_NumThreads;

            static consteval uint32_t dim()
            {
                return T_NumThreads::dim();
            }

            constexpr OptimizedThreadSpec(T_NumBlocks const&, T_NumThreads const&)
            {
            }
        };

        /** provides the sycl worker description
         *
         * @return A pair of the sycl nd range and an optimized thread spec. The thread spec is not holding any data
         * for dimension smaller equal to 3u
         */
        template<onHost::concepts::ThreadSpec T_ThreadSpec>
        inline constexpr auto getWorkerDescription(T_ThreadSpec const& threadSpec)
        {
            constexpr uint32_t dim = T_ThreadSpec::dim();
            // dimension of the sycl nd range
            constexpr uint32_t syclDim = dim >= 4u ? 1u : dim;

            sycl::nd_range<syclDim> gridRange;

            if constexpr(T_ThreadSpec::dim() >= 4u)
            {
                gridRange = sycl::nd_range<syclDim>{
                    (threadSpec.getNumBlocks() * threadSpec.getNumThreads()).product(),
                    threadSpec.getNumThreads().product()};
            }
            else
            {
                gridRange = sycl::nd_range<T_ThreadSpec::dim()>{
                    detail::vecToSyclRange(threadSpec.getNumBlocks() * threadSpec.getNumThreads()),
                    detail::vecToSyclRange(threadSpec.getNumThreads())};
            }

            using ThreadSpecType = std::conditional_t<
                dim >= 4u,
                ALPAKA_TYPEOF(threadSpec),
                detail::OptimizedThreadSpec<
                    typename ALPAKA_TYPEOF(threadSpec)::NumBlocksVecType,
                    typename ALPAKA_TYPEOF(threadSpec)::NumThreadsVecType>>;
            // thread spec which is only holding data if the dimension is larger than 3u
            auto optimizedThreadSpec = ThreadSpecType(threadSpec.getNumBlocks(), threadSpec.getNumThreads());
            return std::make_pair(gridRange, optimizedThreadSpec);
        }

#    if defined(SYCL_EXT_ONEAPI_KERNEL_PROPERTIES)
        /** SYCL kernel functor attaching compile time kernel properties.
         *
         * The sub-group size is always attached because the sub-group size attribute of the kernel body is not
         * applied to kernels with properties.
         *
         * @tparam T_Properties types of the additional sycl::ext::oneapi::experimental property values
         */
        template<uint32_t T_dim, uint32_t T_warpSize, typename T_KernelBody, typename... T_Properties>
        struct SyclKernel
        {
            T_KernelBody kernelBody;

            void operator()(sycl::nd_item<T_dim> workItem) const
            {
                kernelBody(workItem);
            }

            auto get(sycl::ext::oneapi::experimental::properties_tag) const
            {
                return sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::sub_group_size<T_warpSize>,
                    T_Properties{}...};
            }
        };

        /** SYCL kernel functor with an upper bound of the work-group size for NVIDIA GPUs.
         *
         * The bound is attached as [[intel::max_work_group_size]] attribute only in the NVPTX device compilation:
         * max_work_group_size (the attribute and the kernel property) crashes the CPU ahead-of-time compiler for
         * spir64_x86_64 (oneAPI 2026.0). Each kernel is compiled for all SYCL targets of the build, also a kernel
         * which is only enqueued to an NVIDIA GPU, therefore the bound must be hidden from the other targets. A kernel
         * property can not be hidden because the host compilation must see the same properties as the device
         * compilation. The CUDA backend generates the PTX directive .maxntid.
         * The sub-group size of the kernel body is not applied to a kernel functor, therefore it is repeated.
         *
         * @tparam T_maxZ,T_maxY,T_maxX bound of the slowest to the fastest moving dimension, unused dimensions are
         * one
         */
        template<
            uint32_t T_dim,
            uint32_t T_warpSize,
            typename T_KernelBody,
            size_t T_maxZ,
            size_t T_maxY,
            size_t T_maxX>
        struct SyclKernelMaxWorkGroupSize
        {
            T_KernelBody kernelBody;

#        if defined(__NVPTX__)
            [[intel::max_work_group_size(T_maxZ, T_maxY, T_maxX)]]
#        endif
            [[sycl::reqd_sub_group_size(T_warpSize)]] void
            operator()(sycl::nd_item<T_dim> workItem) const
            {
                kernelBody(workItem);
            }
        };

        /** Number of threads per block with the dimension of the SYCL range.
         *
         * The bound is used per dimension if its dimension is equal to the dimension of the SYCL range. A one
         * dimensional SYCL range, also of a linearized launch with more than three dimensions, uses the product.
         *
         * @return compile time vector with T_dim components, void if the bound can not be expressed per dimension
         */
        template<uint32_t T_dim, alpaka::concepts::CVector T_MaxThreads>
        consteval auto getSyclMaxThreadsPerBlock()
        {
            if constexpr(T_MaxThreads::dim() == T_dim)
                return T_MaxThreads{};
            else if constexpr(T_dim == 1u)
                return alpaka::CVec<typename T_MaxThreads::value_type, T_MaxThreads{}.product()>{};
        }

        template<uint32_t T_dim, uint32_t T_warpSize, alpaka::concepts::CVector T_MaxThreads>
        auto makeSyclKernelMaxWorkGroupSize(auto kernelBody)
        {
            constexpr auto bound = [](uint32_t const fromFastest) constexpr -> size_t
            { return fromFastest < T_dim ? static_cast<size_t>(T_MaxThreads{}[T_dim - 1u - fromFastest]) : 1u; };
            return SyclKernelMaxWorkGroupSize<
                T_dim,
                T_warpSize,
                ALPAKA_TYPEOF(kernelBody),
                bound(2u),
                bound(1u),
                bound(0u)>{std::move(kernelBody)};
        }

        template<uint32_t T_dim, uint32_t T_warpSize, alpaka::concepts::CVector T_MaxThreads, size_t... T_is>
        auto makeSyclKernelWorkGroupSizeHint(std::index_sequence<T_is...>, auto kernelBody)
        {
            namespace syclex = sycl::ext::oneapi::experimental;
            using WorkGroupSizeHint
                = ALPAKA_TYPEOF(syclex::work_group_size_hint<static_cast<size_t>(T_MaxThreads{}[T_is])...>);
            return SyclKernel<T_dim, T_warpSize, ALPAKA_TYPEOF(kernelBody), WorkGroupSizeHint>{std::move(kernelBody)};
        }

        /** Attach the required work-group size with one value per dimension of the SYCL range.
         *
         * @tparam T_NumThreads compile time number of threads per block with the dimension of the SYCL range
         */
        template<uint32_t T_dim, uint32_t T_warpSize, typename T_NumThreads, size_t... T_is>
        auto makeSyclKernelHelper(std::index_sequence<T_is...>, auto kernelBody)
        {
            static_assert(T_NumThreads::dim() == T_dim);
            namespace syclex = sycl::ext::oneapi::experimental;
            using WorkGroupSize = ALPAKA_TYPEOF(syclex::work_group_size<static_cast<size_t>(T_NumThreads{}[T_is])...>);
            return SyclKernel<T_dim, T_warpSize, ALPAKA_TYPEOF(kernelBody), WorkGroupSize>{std::move(kernelBody)};
        }
#    endif

        /** Attach a compile time number of threads per block or onHost::hint::MaxThreadsPerBlock to the kernel, else
         * the kernel body is returned. The kind of bound is selected by onHost::internal::getNativeLaunchBound().
         *
         * An exact number of threads (a compile time number of threads without the hint or equal to it): all device
         * kinds get the required work-group size work_group_size, e.g. the CUDA backend generates the PTX directive
         * .reqntid.
         *
         * An upper bound (the hint with a runtime or smaller compile time number of threads), the kernel may be
         * launched with fewer threads:
         *  - NVIDIA GPUs get the bound per dimension as max_work_group_size, see SyclKernelMaxWorkGroupSize. If the
         *    bound can not be expressed per dimension of the SYCL range (e.g. a one dimensional bound of a two
         *    dimensional launch), the product is attached as max_linear_work_group_size, which may only be submitted
         *    to the CUDA backend, see sycl_ext_oneapi_kernel_properties.
         *  - Other device kinds get the bound per dimension as work_group_size_hint, thread blocks derived from a
         *    frame specification are usually launched with the bound. There is no portable upper bound, the hint has
         *    no effect for NVIDIA GPUs (identical PTX and SASS code).
         *
         * onHost::hint::MinWarpsPerMultiprocessor is not mapped.
         */
        template<uint32_t T_dim, uint32_t T_warpSize, typename T_LaunchPolicyList>
        auto makeSyclKernel(
            alpaka::concepts::DeviceKind auto deviceKind,
            auto const& optimizedThreadSpec,
            auto kernelBody)
        {
            using NumThreadsVecType = typename ALPAKA_TYPEOF(optimizedThreadSpec)::NumThreadsVecType;
            alpaka::unused(deviceKind, optimizedThreadSpec);
#    if defined(SYCL_EXT_ONEAPI_KERNEL_PROPERTIES)
            constexpr auto nativeLaunchBound
                = onHost::internal::getNativeLaunchBound<T_LaunchPolicyList, NumThreadsVecType>();
            if constexpr(nativeLaunchBound == onHost::internal::NativeLaunchBound::exactNumThreads)
            {
                // dim > 3: the thread specification is launched as one dimensional SYCL range (T_dim == 1),
                // therefore the linearized number of threads is used
                using SyclNumThreadsVecType = std::conditional_t<
                    NumThreadsVecType::dim() == T_dim,
                    NumThreadsVecType,
                    alpaka::CVec<typename NumThreadsVecType::value_type, NumThreadsVecType{}.product()>>;
                return makeSyclKernelHelper<T_dim, T_warpSize, SyclNumThreadsVecType>(
                    std::make_index_sequence<T_dim>{},
                    std::move(kernelBody));
            }
            else if constexpr(nativeLaunchBound == onHost::internal::NativeLaunchBound::maxNumThreads)
            {
                using MaxThreadsVecType = ALPAKA_TYPEOF(T_LaunchPolicyList::getMaxThreadsPerBlock());
                using SyclMaxThreadsVecType = ALPAKA_TYPEOF(getSyclMaxThreadsPerBlock<T_dim, MaxThreadsVecType>());
                constexpr bool isPerDimension = !std::is_void_v<SyclMaxThreadsVecType>;
                if constexpr(deviceKind == alpaka::deviceKind::nvidiaGpu && isPerDimension)
                    return makeSyclKernelMaxWorkGroupSize<T_dim, T_warpSize, SyclMaxThreadsVecType>(
                        std::move(kernelBody));
                else if constexpr(deviceKind == alpaka::deviceKind::nvidiaGpu)
                {
                    using MaxLinearWorkGroupSize = ALPAKA_TYPEOF(
                        sycl::ext::oneapi::experimental::max_linear_work_group_size<static_cast<uint32_t>(
                            MaxThreadsVecType{}.product())>);
                    return SyclKernel<T_dim, T_warpSize, ALPAKA_TYPEOF(kernelBody), MaxLinearWorkGroupSize>{
                        std::move(kernelBody)};
                }
                else if constexpr(isPerDimension)
                    return makeSyclKernelWorkGroupSizeHint<T_dim, T_warpSize, SyclMaxThreadsVecType>(
                        std::make_index_sequence<T_dim>{},
                        std::move(kernelBody));
                else
                    return kernelBody;
            }
            else
#    endif
                return kernelBody;
        }

        /** Generate the kernel with the given warp size.
         *
         * @tparam T_dim number of dimension of the kernel
         * @tparam T_warpSize requested warp size
         * @tparam T_isValid 0u means it is not valid, else it is valid and a kernel is generated
         */
        template<uint32_t T_dim, uint32_t T_warpSize, uint32_t T_isValid>
        struct EnqueueKernelWithWarpSize
        {
            /** @tparam T_LaunchPolicyList type of the onHost::LaunchPolicyList of the launch */
            template<typename T_LaunchPolicyList>
            static void call(
                sycl::handler& cgh,
                auto gridRange,
                auto const& kernelBundle,
                alpaka::concepts::DeviceKind auto deviceKind,
                std::type_identity<T_LaunchPolicyList>,
                auto const& st_shared_accessor,
                auto const& dyn_shared_accessor,
                auto const& optimizedThreadSpec,
                auto... args)
            {
                cgh.parallel_for(
                    gridRange,
                    makeSyclKernel<T_dim, T_warpSize, T_LaunchPolicyList>(
                        deviceKind,
                        optimizedThreadSpec,
                        [kernelBundle, st_shared_accessor, dyn_shared_accessor, optimizedThreadSpec, args...](
                            sycl::nd_item<T_dim> work_item) [[sycl::reqd_sub_group_size(T_warpSize)]]
                        {
                            onAcc::oneApi::StaticSharedMemory ssm(st_shared_accessor);
                            onAcc::syclGeneric::DynamicSharedMemory dsm(dyn_shared_accessor);

                            static_assert(T_dim > 0);
                            static_assert(T_dim <= 3, "more the 3 dimensions are not supported");
                            auto acc = onAcc::Acc{joinDict(
                                Dict{
                                    DictEntry(
                                        layer::block,
                                        onAcc::syclGeneric::BlockLayer{work_item, optimizedThreadSpec}),
                                    DictEntry(
                                        layer::thread,
                                        onAcc::syclGeneric::ThreadLayer{work_item, optimizedThreadSpec}),
                                    DictEntry(action::threadBlockSync, onAcc::syclGeneric::Sync{work_item}),
                                    DictEntry(layer::shared, std::ref(ssm)),
                                    DictEntry(layer::dynShared, std::ref(dsm)),
                                    DictEntry(object::dynSharedMemBytes, dsm.byte_size()),
                                    args...},
                                T_LaunchPolicyList::getAccDict())};

                            kernelBundle(acc);
                        }));
            }
        };

        template<uint32_t T_dim, uint32_t T_warpSize>
        struct EnqueueKernelWithWarpSize<T_dim, T_warpSize, 0u>
        {
            static void call(
                [[maybe_unused]] sycl::handler& cgh,
                [[maybe_unused]] auto gridRange,
                [[maybe_unused]] auto const& kernelBundle,
                [[maybe_unused]] alpaka::concepts::DeviceKind auto deviceKind,
                [[maybe_unused]] auto launchPolicyList,
                [[maybe_unused]] auto const& st_shared_accessor,
                [[maybe_unused]] auto const& dyn_shared_accessor,
                [[maybe_unused]] auto const& optimizedThreadSpec,
                [[maybe_unused]] auto... args)
            {
                printf(
                    "Dynamic evaluated warp size on host does not match the compile time warp size ( macro "
                    "ALPAKA_SYCL_SUBGROUP_SIZE) evaluated in the "
                    "kernel. Update the definition of ALPAKA_SYCL_SUBGROUP_SIZE section and check the trait "
                    "Warpsize::Dispatch<>.");
                abort();
            }
        };
    } // namespace detail

    template<
        typename T_Device,
        alpaka::concepts::Executor T_Executor,
        alpaka::concepts::Vector T_NumBlocks,
        alpaka::concepts::Vector T_NumThreads,
        alpaka::concepts::KernelBundle T_KernelBundle>
    struct Enqueue::
        Kernel<syclGeneric::Queue<T_Device>, ThreadSpec<T_NumBlocks, T_NumThreads, T_Executor>, T_KernelBundle>
    {
        void operator()(
            syclGeneric::Queue<T_Device>& queue,
            alpaka::concepts::LaunchPolicyList auto const& launchPolicyList,
            T_KernelBundle const& kernelBundle) const
        {
            using LaunchPolicyListType = ALPAKA_TYPEOF(launchPolicyList);
            auto const& threadSpec = launchPolicyList.getSpec();
            static_assert(
                ALPAKA_TYPEOF(threadSpec)::getExecutor() != exec::anyExecutor,
                "'exec::anyExecutor' can not be used to enqueue an kernel.");
            ALPAKA_LOG_FUNCTION(onHost::logger::kernel + onHost::logger::queue);

            constexpr auto st_shared_mem_bytes = onAcc::oneApi::StaticSharedMemory::sizeLookupBufferInBytes(
                ALPAKA_SYCL_NUM_MAX_SHARED_MEMORY_ALLOCATIONS);
            // allocate dynamic shared memory -- needs at least 1 byte to make the Xilinx Runtime happy
            u_int32_t blockDynSharedMemBytes
                = std::max(u_int32_t(1), onHost::getDynSharedMemBytes(threadSpec, kernelBundle));
            assert(
                st_shared_mem_bytes + blockDynSharedMemBytes
                <= queue.m_device->getNativeHandle().first.template get_info<sycl::info::device::local_mem_size>());

            sycl::event ev = queue.dispatchWarpSize(
                [&](auto warpSize) requires std::same_as<
                    std::integral_constant<
                        typename ALPAKA_TYPEOF(warpSize)::value_type,
                        ALPAKA_TYPEOF(warpSize)::value>,
                    ALPAKA_TYPEOF(warpSize)>
                {
                    return queue.getNativeHandle().submit(
                        [warpSize, threadSpec, kernelBundle, blockDynSharedMemBytes](sycl::handler& cgh)
                        {
                            using ApiType = decltype(getApi(queue));
                            using DeviceKindType = ALPAKA_TYPEOF(getDeviceKind(queue));

                            auto st_shared_accessor
                                = sycl::local_accessor<std::byte>{sycl::range<1>{st_shared_mem_bytes}, cgh};

                            auto dyn_shared_accessor
                                = sycl::local_accessor<std::byte>{sycl::range<1>{blockDynSharedMemBytes}, cgh};

                            auto workerDesc = detail::getWorkerDescription(threadSpec);
                            auto optimizedThreadSpec = workerDesc.second;
                            constexpr uint32_t syclDim = workerDesc.first.dimensions;

                            constexpr uint32_t w = ALPAKA_TYPEOF(warpSize)::value;
                            detail::EnqueueKernelWithWarpSize<syclDim, w, ALPAKA_SYCL_SUBGROUP_SIZE & w>::call(
                                cgh,
                                workerDesc.first,
                                kernelBundle,
                                DeviceKindType{},
                                std::type_identity<LaunchPolicyListType>{},
                                st_shared_accessor,
                                dyn_shared_accessor,
                                optimizedThreadSpec,
                                DictEntry(object::api, ApiType{}),
                                DictEntry(object::deviceKind, DeviceKindType{}),
                                DictEntry(object::exec, LaunchPolicyListType::SpecType::getExecutor()),
                                DictEntry(
                                    object::launchedWidthFrameSpec,
                                    std::bool_constant<isFrameSpec_v<typename LaunchPolicyListType::SpecType>>{}),
                                DictEntry(object::warpSize, warpSize));
                        });
                });

            queue.setLastEvent(ev);
        }
    };

    template<
        typename T_Device,
        alpaka::concepts::Executor T_Executor,
        alpaka::concepts::Vector T_NumFrames,
        alpaka::concepts::Vector T_FrameExtents,
        alpaka::concepts::KernelBundle T_KernelBundle>
    struct Enqueue::
        Kernel<syclGeneric::Queue<T_Device>, FrameSpec<T_NumFrames, T_FrameExtents, T_Executor>, T_KernelBundle>
    {
        void operator()(
            syclGeneric::Queue<T_Device>& queue,
            alpaka::concepts::LaunchPolicyList auto const& launchPolicyList,
            T_KernelBundle const& kernelBundle) const
        {
            using LaunchPolicyListType = ALPAKA_TYPEOF(launchPolicyList);
            static_assert(
                ALPAKA_TYPEOF(launchPolicyList)::SpecType::getExecutor() != exec::anyExecutor,
                "'exec::anyExecutor' can not be used to enqueue an kernel.");
            ALPAKA_LOG_FUNCTION(onHost::logger::kernel + onHost::logger::queue);

            auto const threadBlocking
                = internal::adjustThreadSpec(*queue.m_device.get(), launchPolicyList, kernelBundle);

            constexpr auto st_shared_mem_bytes = onAcc::oneApi::StaticSharedMemory::sizeLookupBufferInBytes(
                ALPAKA_SYCL_NUM_MAX_SHARED_MEMORY_ALLOCATIONS);

            // allocate dynamic shared memory -- needs at least 1 byte to make the Xilinx Runtime happy
            u_int32_t blockDynSharedMemBytes
                = std::max(u_int32_t(1), onHost::getDynSharedMemBytes(threadBlocking, kernelBundle));

            assert(
                st_shared_mem_bytes + blockDynSharedMemBytes
                <= queue.m_device->getNativeHandle().first.template get_info<sycl::info::device::local_mem_size>());

            sycl::event ev = queue.dispatchWarpSize(
                [&](auto warpSize) requires std::same_as<
                    std::integral_constant<
                        typename ALPAKA_TYPEOF(warpSize)::value_type,
                        ALPAKA_TYPEOF(warpSize)::value>,
                    ALPAKA_TYPEOF(warpSize)>
                {
                    return queue.getNativeHandle().submit(
                        [warpSize, threadBlocking, kernelBundle, blockDynSharedMemBytes](sycl::handler& cgh)
                        {
                            using ApiType = decltype(getApi(queue));
                            using DeviceKindType = ALPAKA_TYPEOF(getDeviceKind(queue));
                            auto st_shared_accessor
                                = sycl::local_accessor<std::byte>{sycl::range<1>{st_shared_mem_bytes}, cgh};
                            auto dyn_shared_accessor
                                = sycl::local_accessor<std::byte>{sycl::range<1>{blockDynSharedMemBytes}, cgh};

                            auto workerDesc = detail::getWorkerDescription(threadBlocking);
                            auto optimizedThreadSpec = workerDesc.second;
                            constexpr uint32_t syclDim = workerDesc.first.dimensions;

                            constexpr uint32_t w = ALPAKA_TYPEOF(warpSize)::value;

                            detail::EnqueueKernelWithWarpSize<syclDim, w, ALPAKA_SYCL_SUBGROUP_SIZE & w>::call(
                                cgh,
                                workerDesc.first,
                                kernelBundle,
                                DeviceKindType{},
                                std::type_identity<LaunchPolicyListType>{},
                                st_shared_accessor,
                                dyn_shared_accessor,
                                optimizedThreadSpec,
                                DictEntry(object::api, ApiType{}),
                                DictEntry(object::deviceKind, DeviceKindType{}),
                                DictEntry(object::exec, LaunchPolicyListType::SpecType::getExecutor()),
                                DictEntry(
                                    object::launchedWidthFrameSpec,
                                    std::bool_constant<isFrameSpec_v<typename LaunchPolicyListType::SpecType>>{}),
                                DictEntry(object::warpSize, warpSize));
                        });
                });
            queue.setLastEvent(ev);
        }
    };

} // namespace alpaka::onHost::internal

#endif
