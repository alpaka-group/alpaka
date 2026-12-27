/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/PolicyList.hpp"
#include "alpaka/Vec.hpp"
#include "alpaka/core/Dict.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/onHost/FrameSpec.hpp"
#include "alpaka/onHost/ThreadSpec.hpp"
#include "alpaka/tag.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace alpaka::category
{
    /** Category tag for the launch policy onHost::hint::MaxThreadsPerBlock. */
    struct MaxThreadsPerBlock
    {
        template<typename T_Policy>
        constexpr bool operator()(T_Policy) const
        {
            return std::is_base_of_v<MaxThreadsPerBlock, T_Policy>;
        }
    };

    /** Category tag for the launch policy onHost::hint::MinWarpsPerMultiprocessor. */
    struct MinWarpsPerMultiprocessor
    {
        template<typename T_Policy>
        constexpr bool operator()(T_Policy) const
        {
            return std::is_base_of_v<MinWarpsPerMultiprocessor, T_Policy>;
        }
    };
} // namespace alpaka::category

namespace alpaka::onHost::internal
{
    /** Check that every component of a compile time vector is larger than zero.
     *
     * @tparam T_Vec compile time vector to check
     * @return false if a component is smaller than or equal to zero, else true
     */
    template<alpaka::concepts::CVector T_Vec>
    consteval bool hasPositiveCompileTimeComponents()
    {
        for(uint32_t d = 0u; d < T_Vec::dim(); ++d)
            if(!(T_Vec{}[d] > 0))
                return false;
        return true;
    }
} // namespace alpaka::onHost::internal

namespace alpaka::onHost::hint
{
    /** Upper bound of the number of threads per block a kernel is launched with.
     *
     * The bound is n-dimensional. If its dimension is equal to the dimension of the thread or frame specification,
     * each component bounds the number of threads per block in the corresponding dimension, else only the
     * linearized number of threads per block is bounded by the product of all components.
     *
     * Native mapping:
     *   - CUDA, HIP: `__launch_bounds__` with the product of all components
     *   - SYCL (1 to 3 dimensions, a one dimensional SYCL range uses the product): for NVIDIA GPUs
     *           `max_work_group_size` per dimension, for other devices `work_group_size_hint` per dimension. If the
     *           dimension of the bound differs from the SYCL range, NVIDIA GPUs get `max_linear_work_group_size` with
     *           the product and other devices nothing. A compile time number of threads per block equal to the bound
     *           is attached as exact `work_group_size` instead, see internal::getNativeLaunchBound().
     *   - CUDA, HIP, SYCL: a compile time number of threads per block larger than the bound is a compile time
     *           error, a smaller one is allowed
     *   - CPU: no code generation effect
     *
     * A thread specification exceeding the bound is rejected, thread blocks derived from a frame specification are
     * limited to the bound. The bound has precedence over a compile time number of threads per block.
     *
     * @tparam T_MaxThreads compile time vector with the bound, all components must be larger than zero
     */
    template<alpaka::concepts::CVector T_MaxThreads>
    struct MaxThreadsPerBlock : category::MaxThreadsPerBlock
    {
        static_assert(
            internal::hasPositiveCompileTimeComponents<T_MaxThreads>(),
            "all components of the maximum number of threads per block must be larger than zero");

        using type = T_MaxThreads;

        /** key of the compile time vector in the accelerator dictionary, acc[object::maxThreadsPerBlock] */
        static constexpr auto accKey = object::maxThreadsPerBlock;

        constexpr MaxThreadsPerBlock() = default;

        constexpr MaxThreadsPerBlock(T_MaxThreads)
        {
        }
    };

    template<alpaka::concepts::CVector T_MaxThreads>
    MaxThreadsPerBlock(T_MaxThreads) -> MaxThreadsPerBlock<T_MaxThreads>;

    /** Desired minimum number of resident warps per multiprocessor (CUDA SM, HIP CU).
     *
     * The number of warps is a scalar, so T_MinWarps must be one-dimensional; any other dimension fails with a static
     * assertion.
     *
     * Requires MaxThreadsPerBlock or a compile time number of threads per block (thread specification) or frame
     * extents (frame specification), the number of blocks or frames can be a runtime vector. Otherwise
     * onHost::LaunchPolicyList fails with a static assertion: the native value depends on the maximum number of
     * threads per block.
     *
     * Native mapping:
     *   - CUDA: second argument of `__launch_bounds__`, the minimum number of resident blocks per multiprocessor
     *           derived from the number of warps of a block with the maximum number of threads per block
     *   - HIP: second argument of `__launch_bounds__`, the warps are divided by four execution units per
     *          multiprocessor
     *   - SYCL, CPU: no code generation effect
     *
     * @tparam T_MinWarps one-dimensional compile time vector with the number of warps, must be larger than zero
     */
    template<alpaka::concepts::CVector T_MinWarps>
    struct MinWarpsPerMultiprocessor : category::MinWarpsPerMultiprocessor
    {
        static_assert(
            T_MinWarps::dim() == 1u,
            "onHost::hint::MinWarpsPerMultiprocessor takes a one-dimensional compile time vector");
        static_assert(
            internal::hasPositiveCompileTimeComponents<T_MinWarps>(),
            "the minimum number of warps per multiprocessor must be larger than zero");

        using type = T_MinWarps;

        /** key of the compile time vector in the accelerator dictionary, acc[object::minWarpsPerMultiprocessor] */
        static constexpr auto accKey = object::minWarpsPerMultiprocessor;

        constexpr MinWarpsPerMultiprocessor() = default;

        constexpr MinWarpsPerMultiprocessor(T_MinWarps)
        {
        }
    };

    template<alpaka::concepts::CVector T_MinWarps>
    MinWarpsPerMultiprocessor(T_MinWarps) -> MinWarpsPerMultiprocessor<T_MinWarps>;
} // namespace alpaka::onHost::hint

namespace alpaka::onHost::internal
{
    /** Default of a launch policy category which is not supplied. */
    struct NoLaunchPolicy
    {
    };
} // namespace alpaka::onHost::internal

namespace alpaka::trait
{
    /** Identifies compile-time launch policies.
     *
     * Specialize this trait with std::true_type to register a launch policy. Every launch policy is also registered as
     * a general policy through IsPolicy.
     *
     * @tparam T_Policy Type to inspect.
     */
    template<typename T_Policy>
    struct IsLaunchPolicy : std::false_type
    {
    };

    template<alpaka::concepts::CVector T_MaxThreads>
    struct IsLaunchPolicy<onHost::hint::MaxThreadsPerBlock<T_MaxThreads>> : std::true_type
    {
    };

    template<alpaka::concepts::CVector T_MinWarps>
    struct IsLaunchPolicy<onHost::hint::MinWarpsPerMultiprocessor<T_MinWarps>> : std::true_type
    {
    };

    template<>
    struct IsPolicy<onHost::internal::NoLaunchPolicy> : std::true_type
    {
    };
} // namespace alpaka::trait

namespace alpaka
{
    /** Whether a type is registered as a compile-time launch policy. */
    template<typename T_Policy>
    constexpr bool isLaunchPolicy_v = trait::IsLaunchPolicy<std::remove_cvref_t<T_Policy>>::value;

    namespace concepts
    {
        /** A registered, default-initializable compile-time launch policy, see onHost::hint. */
        template<typename T_Policy>
        concept LaunchPolicy = isLaunchPolicy_v<T_Policy> && std::default_initializable<std::remove_cvref_t<T_Policy>>;
    } // namespace concepts

    namespace trait
    {
        template<alpaka::concepts::LaunchPolicy T_Policy>
        struct IsPolicy<T_Policy> : std::true_type
        {
        };
    } // namespace trait
} // namespace alpaka

namespace alpaka::onHost
{
    /** Thread or frame specification of a kernel launch together with launch policies.
     *
     * The policies can be supplied in any order, at most one policy of each category is allowed.
     * The kernel can query the policies via the accelerator, e.g. `acc[object::maxThreadsPerBlock]` returns the
     * compile time vector passed to hint::MaxThreadsPerBlock. A key is only available if the policy is supplied.
     *
     * @code
     * queue.enqueue(
     *     onHost::LaunchPolicyList{
     *         frameSpec,
     *         onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 256u>{}},
     *         onHost::hint::MinWarpsPerMultiprocessor{CVec<uint32_t, 16u>{}}},
     *     KernelBundle{MyKernel{}});
     * @endcode
     *
     * @tparam T_Spec thread or frame specification
     * @tparam T_Policies launch policies, see onHost::hint
     */
    template<concepts::ThreadOrFrameSpec T_Spec, alpaka::concepts::LaunchPolicy... T_Policies>
    struct LaunchPolicyList : PolicyList<T_Policies...>
    {
        using Base = PolicyList<T_Policies...>;
        using SpecType = T_Spec;

        /** @param spec thread or frame specification
         * @param policies launch policies in any order
         */
        constexpr LaunchPolicyList(T_Spec const& spec, T_Policies... policies) : Base{policies...}, m_spec(spec)
        {
            static_assert(
                hasValidPolicies(),
                "onHost::hint::MinWarpsPerMultiprocessor needs the maximum number of threads per block at compile "
                "time, the native launch bounds are derived from it. Either supply "
                "onHost::hint::MaxThreadsPerBlock too, or use a compile time vector (CVec) for the number of threads "
                "per block of the ThreadSpec or for the frame extents of the FrameSpec. The number of blocks or "
                "frames can be a runtime vector.");
        }

        [[nodiscard]] constexpr T_Spec const& getSpec() const noexcept
        {
            return m_spec;
        }

        /** @return launch policies with the same policies but a different thread or frame specification */
        template<concepts::ThreadOrFrameSpec T_NewSpec>
        [[nodiscard]] constexpr auto withSpec(T_NewSpec const& spec) const
        {
            return LaunchPolicyList<T_NewSpec, T_Policies...>{spec, T_Policies{}...};
        }

        static constexpr bool hasMaxThreadsPerBlock()
        {
            return !std::is_same_v<MaxThreadsPolicy, internal::NoLaunchPolicy>;
        }

        static constexpr bool hasMinWarpsPerMultiprocessor()
        {
            return !std::is_same_v<MinWarpsPolicy, internal::NoLaunchPolicy>;
        }

        /** @return compile time vector of hint::MaxThreadsPerBlock, only callable if the policy is supplied */
        ALPAKA_FN_HOST_ACC static constexpr alpaka::concepts::CVector auto getMaxThreadsPerBlock()
        {
            static_assert(hasMaxThreadsPerBlock(), "hint::MaxThreadsPerBlock is not supplied");
            return typename MaxThreadsPolicy::type{};
        }

        /** @return compile time vector of hint::MinWarpsPerMultiprocessor, only callable if the policy is supplied
         */
        ALPAKA_FN_HOST_ACC static constexpr alpaka::concepts::CVector auto getMinWarpsPerMultiprocessor()
        {
            static_assert(hasMinWarpsPerMultiprocessor(), "hint::MinWarpsPerMultiprocessor is not supplied");
            return typename MinWarpsPolicy::type{};
        }

        /** Check if the combination of policies and specification is supported.
         *
         * Valid combinations:
         *   - hint::MaxThreadsPerBlock and hint::MinWarpsPerMultiprocessor
         *   - only hint::MaxThreadsPerBlock
         *   - only hint::MinWarpsPerMultiprocessor together with a compile time number of threads per block (thread
         *     specification) or compile time frame extents (frame specification), the compile time vector is the
         *     maximum number of threads per block; the number of blocks or frames can be a runtime vector
         *   - no policy
         *
         * The constructor rejects other combinations with a static assertion.
         */
        static consteval bool hasValidPolicies()
        {
            return !hasMinWarpsPerMultiprocessor() || hasMaxThreadsPerBlock() || hasCompileTimeNumThreads();
        }

        using Base::hasPolicy;

        /** Dictionary of the hints for the accelerator.
         *
         * Each supplied hint is one entry with the key T_Policy::accKey and the compile time vector of the hint as
         * value, e.g. acc[object::maxThreadsPerBlock]. A hint which is not supplied has no entry.
         */
        ALPAKA_FN_HOST_ACC static constexpr auto getAccDict()
        {
            return Dict<DictEntry<ALPAKA_TYPEOF(T_Policies::accKey), typename T_Policies::type>...>{
                DictEntry{T_Policies::accKey, typename T_Policies::type{}}...};
        }

    private:
        /** @return true if the number of threads per block or the frame extents are a compile time vector */
        static consteval bool hasCompileTimeNumThreads()
        {
            if constexpr(isThreadSpec_v<T_Spec>)
                return alpaka::concepts::CVector<typename T_Spec::NumThreadsVecType>;
            else
                return alpaka::concepts::CVector<typename T_Spec::FrameExtentsVecType>;
        }

        using MaxThreadsPolicy
            = ALPAKA_TYPEOF(Base::search(category::MaxThreadsPerBlock{}, internal::NoLaunchPolicy{}));
        using MinWarpsPolicy
            = ALPAKA_TYPEOF(Base::search(category::MinWarpsPerMultiprocessor{}, internal::NoLaunchPolicy{}));

        T_Spec m_spec;
    };

    template<concepts::ThreadOrFrameSpec T_Spec, alpaka::concepts::LaunchPolicy... T_Policies>
    LaunchPolicyList(T_Spec const&, T_Policies...) -> LaunchPolicyList<T_Spec, T_Policies...>;
} // namespace alpaka::onHost

namespace alpaka::concepts
{
    /** A specialization of onHost::LaunchPolicyList. */
    template<typename T_Policies>
    concept LaunchPolicyList = SpecializationOf<std::remove_cvref_t<T_Policies>, onHost::LaunchPolicyList>;
} // namespace alpaka::concepts

namespace alpaka::onHost
{

    namespace internal
    {
        /** Kind of native launch bound of a kernel launch. */
        enum class NativeLaunchBound : std::uint8_t
        {
            /** no compile time information about the number of threads per block */
            none,
            /** the compile time number of threads per block is the exact number of threads */
            exactNumThreads,
            /** hint::MaxThreadsPerBlock is an upper bound, the launch can use fewer threads */
            maxNumThreads
        };

        /** Select the native launch bound of a kernel launch.
         *
         *   - a compile time number of threads without hint::MaxThreadsPerBlock, or equal to it: exactNumThreads
         *   - hint::MaxThreadsPerBlock with a runtime number of threads or a smaller compile time number of threads:
         *     maxNumThreads
         *   - otherwise: none
         *
         * A compile time number of threads larger than the bound is rejected by checkLaunchPolicyList(), only a
         * runtime number of threads is limited to the bound.
         *
         * @tparam T_NumThreads type of the number of threads per block of the launch
         */
        template<alpaka::concepts::LaunchPolicyList T_LaunchPolicyList, typename T_NumThreads>
        consteval NativeLaunchBound getNativeLaunchBound()
        {
            using LaunchPolicyListType = std::remove_cvref_t<T_LaunchPolicyList>;
            constexpr bool isCompileTimeNumThreads = alpaka::concepts::CVector<T_NumThreads>;
            if constexpr(LaunchPolicyListType::hasMaxThreadsPerBlock())
            {
                // the compile time number of threads is within the bound, an equal product means the launch uses
                // exactly the bound
                if constexpr(isCompileTimeNumThreads)
                    if constexpr(T_NumThreads{}.product() == LaunchPolicyListType::getMaxThreadsPerBlock().product())
                        return NativeLaunchBound::exactNumThreads;
                return NativeLaunchBound::maxNumThreads;
            }
            else if constexpr(isCompileTimeNumThreads)
                return NativeLaunchBound::exactNumThreads;
            else
                return NativeLaunchBound::none;
        }

        /** Maximum number of threads per block used for native launch bounds.
         *
         * hint::MaxThreadsPerBlock has precedence over a compile time number of threads per block.
         *
         * @tparam T_NumThreads type of the number of threads per block of the launch
         * @return zero if the number of threads per block is not bounded at compile time
         */
        template<alpaka::concepts::LaunchPolicyList T_LaunchPolicyList, typename T_NumThreads>
        ALPAKA_FN_HOST_ACC consteval uint32_t getNativeMaxThreadsPerBlock()
        {
            using LaunchPolicyListType = std::remove_cvref_t<T_LaunchPolicyList>;
            if constexpr(LaunchPolicyListType::hasMaxThreadsPerBlock())
                return static_cast<uint32_t>(LaunchPolicyListType::getMaxThreadsPerBlock().product());
            else if constexpr(alpaka::concepts::CVector<T_NumThreads>)
                return static_cast<uint32_t>(T_NumThreads{}.product());
            else
                return 0u;
        }

        /** Desired minimum number of resident warps per multiprocessor, zero if not supplied. */
        template<alpaka::concepts::LaunchPolicyList T_LaunchPolicyList>
        ALPAKA_FN_HOST_ACC consteval uint32_t getNativeMinWarpsPerMultiprocessor()
        {
            using LaunchPolicyListType = std::remove_cvref_t<T_LaunchPolicyList>;
            if constexpr(LaunchPolicyListType::hasMinWarpsPerMultiprocessor())
                return static_cast<uint32_t>(LaunchPolicyListType::getMinWarpsPerMultiprocessor().x());
            else
                return 0u;
        }

        namespace detail
        {
            /** Limit a runtime number of threads per block, see limitNumThreadsPerBlock().
             *
             * @return number of threads per block as runtime vector
             */
            template<typename T_LaunchPolicyList>
            constexpr auto limitNumThreadsPerBlock(alpaka::concepts::Vector auto const& numThreads)
            {
                using NumThreadsType = ALPAKA_TYPEOF(numThreads);
                using IdxType = typename NumThreadsType::value_type;
                constexpr auto maxThreads = T_LaunchPolicyList::getMaxThreadsPerBlock();
                constexpr uint32_t dim = NumThreadsType::dim();

                typename NumThreadsType::UniVec limited = numThreads;
                if constexpr(ALPAKA_TYPEOF(maxThreads)::dim() == dim)
                    limited = limited.min(pCast<IdxType>(maxThreads));

                // Starting with the fastest moving dimension each component keeps as many threads as the remaining
                // budget allows. The remaining budget is at least one because a component never exceeds it.
                auto remainingThreads = static_cast<IdxType>(maxThreads.product());
                for(uint32_t d = dim; d-- > 0u;)
                {
                    limited[d] = std::min(limited[d], remainingThreads);
                    remainingThreads /= std::max(limited[d], IdxType{1u});
                }
                return limited;
            }

            template<typename T_LaunchPolicyList, typename T_NumThreads, size_t... T_idx>
            consteval auto limitNumThreadsPerBlock(std::index_sequence<T_idx...>)
            {
                constexpr auto limited = limitNumThreadsPerBlock<T_LaunchPolicyList>(T_NumThreads{});
                return CVec<typename T_NumThreads::value_type, limited[T_idx]...>{};
            }
        } // namespace detail

        /** Limit a number of threads per block to onHost::hint::MaxThreadsPerBlock.
         *
         * If the dimension of the bound is equal to the dimension of the number of threads, each component is clamped
         * to the bound first. Then the product is limited to the product of the bound: the fastest moving dimension
         * (the last component) keeps as many threads as possible and the slower dimensions are shrunk first. This
         * keeps the threads of a warp along the fastest moving dimension, which is required for coalesced memory
         * access, e.g. 4x8x64 threads with a bound of 256 threads results in 1x4x64 threads.
         * The result does not need to be a divisor of the frame extents because a kernel iterates over the frame
         * with a stride of the number of threads.
         *
         * @tparam T_LaunchPolicyList launch policies, the number of threads is unchanged without
         * onHost::hint::MaxThreadsPerBlock
         * @param numThreads number of threads per block
         * @return limited number of threads per block, a compile time vector stays a compile time vector
         */
        template<alpaka::concepts::LaunchPolicyList T_LaunchPolicyList>
        constexpr auto limitNumThreadsPerBlock(alpaka::concepts::Vector auto const& numThreads)
        {
            using LaunchPolicyListType = std::remove_cvref_t<T_LaunchPolicyList>;
            using NumThreadsType = ALPAKA_TYPEOF(numThreads);
            if constexpr(!LaunchPolicyListType::hasMaxThreadsPerBlock())
                return numThreads;
            else if constexpr(alpaka::concepts::CVector<NumThreadsType>)
                return detail::limitNumThreadsPerBlock<LaunchPolicyListType, NumThreadsType>(
                    std::make_index_sequence<NumThreadsType::dim()>{});
            else
                return detail::limitNumThreadsPerBlock<LaunchPolicyListType>(numThreads);
        }

        /** Check if a number of threads per block is within onHost::hint::MaxThreadsPerBlock.
         *
         * If the number of threads has the dimension of the hint each component is checked, otherwise only the
         * product.
         *
         * @tparam T_LaunchPolicyList launch policies with onHost::hint::MaxThreadsPerBlock
         * @param numThreads number of threads per block
         * @return true if the number of threads per block is within the bound
         */
        template<alpaka::concepts::LaunchPolicyList T_LaunchPolicyList>
        constexpr bool isWithinMaxThreadsPerBlock(alpaka::concepts::Vector auto const& numThreads)
        {
            using NumThreadsType = ALPAKA_TYPEOF(numThreads);
            using IdxType = typename NumThreadsType::value_type;
            constexpr auto maxThreads = std::remove_cvref_t<T_LaunchPolicyList>::getMaxThreadsPerBlock();
            bool isWithin = numThreads.product() <= static_cast<IdxType>(maxThreads.product());
            if constexpr(ALPAKA_TYPEOF(maxThreads)::dim() == NumThreadsType::dim())
                isWithin = isWithin && (numThreads <= pCast<IdxType>(maxThreads)).reduce(std::logical_and{});
            return isWithin;
        }

        /** Validate that the number of threads per block is within onHost::hint::MaxThreadsPerBlock.
         *
         * Launching a kernel with more threads per block than the native launch bounds is undefined behavior for GPU
         * backends, therefore all backends reject such launches: a compile time number of threads at compile time, a
         * runtime number of threads with an exception.
         *
         * @throw std::runtime_error if the number of threads per block exceeds the bound
         */
        template<alpaka::concepts::LaunchPolicyList T_LaunchPolicyList>
        inline void checkLaunchPolicyList(concepts::ThreadSpec auto const& threadSpec)
        {
            using LaunchPolicyListType = std::remove_cvref_t<T_LaunchPolicyList>;
            if constexpr(LaunchPolicyListType::hasMaxThreadsPerBlock())
            {
                using NumThreadsType = ALPAKA_TYPEOF(threadSpec.getNumThreads());
                if constexpr(alpaka::concepts::CVector<NumThreadsType>)
                    static_assert(
                        isWithinMaxThreadsPerBlock<LaunchPolicyListType>(NumThreadsType{}),
                        "The number of threads per block exceeds onHost::hint::MaxThreadsPerBlock.");
                else if(!isWithinMaxThreadsPerBlock<LaunchPolicyListType>(threadSpec.getNumThreads()))
                    throw std::runtime_error(
                        "The number of threads per block " + threadSpec.getNumThreads().toString()
                        + " exceeds onHost::hint::MaxThreadsPerBlock "
                        + LaunchPolicyListType::getMaxThreadsPerBlock().toString() + ".");
            }
        }
    } // namespace internal
} // namespace alpaka::onHost
