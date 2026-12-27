/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <alpakaTest/testMacros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <functional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

using namespace alpaka;

using TestApis = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

/** Writes what a kernel sees of its launch.
 *
 * result[0..dim) number of threads per block of each dimension
 * result[4] linearized hint::MaxThreadsPerBlock, zero if not supplied
 * result[5] hint::MinWarpsPerMultiprocessor, zero if not supplied
 */
struct WriteLaunchInfo
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(T_Acc const& acc, auto result) const
    {
        auto const numThreads = acc.getExtentsOf(onAcc::origin::block, onAcc::unit::threads);
        auto const idx = acc.getIdxWithin(onAcc::origin::grid, onAcc::unit::threads);
        if(idx != ALPAKA_TYPEOF(idx)::fill(0u))
            return;
        for(uint32_t d = 0u; d < numThreads.dim(); ++d)
            result[d] = static_cast<uint32_t>(numThreads[d]);
        if constexpr(T_Acc::hasKey(object::maxThreadsPerBlock))
        {
            alpaka::concepts::CVector auto bound = acc[object::maxThreadsPerBlock];
            result[4u] = static_cast<uint32_t>(bound.product());
        }
        if constexpr(T_Acc::hasKey(object::minWarpsPerMultiprocessor))
        {
            alpaka::concepts::CVector auto minWarps = acc[object::minWarpsPerMultiprocessor];
            result[5u] = static_cast<uint32_t>(minWarps.x());
        }
    }
};

/** The accelerator returns the original compile time vectors of the policies. */
struct CheckPolicyTypes
{
    template<typename T_Acc>
    ALPAKA_FN_ACC void operator()(T_Acc const& acc, auto result) const
    {
        alpaka::concepts::CVector auto maxThreads = acc[object::maxThreadsPerBlock];
        alpaka::concepts::CVector auto minWarps = acc[object::minWarpsPerMultiprocessor];
        static_assert(maxThreads.dim() == 2u && maxThreads[0] == 2u && maxThreads[1] == 32u);
        static_assert(minWarps.dim() == 1u && minWarps[0] == 8u);
        if(acc.getIdxWithin(onAcc::origin::grid, onAcc::unit::threads).x() == 0u)
            result[0] = 1u;
    }
};

/** Thread or frame specification with compile time or runtime extents.
 *
 * @tparam T_Extents number of threads per block (thread specification) or frame extents (frame specification)
 */
template<bool T_isThreadSpec, bool T_isCompileTime, alpaka::concepts::CVector T_Extents>
struct SpecCase
{
    static constexpr bool isThreadSpec = T_isThreadSpec;
    static constexpr bool isCompileTime = T_isCompileTime;
    static constexpr uint32_t dim = T_Extents::dim();

    static constexpr auto extents()
    {
        if constexpr(T_isCompileTime)
            return T_Extents{};
        else
            return Vec<uint32_t, dim>{T_Extents{}};
    }

    static auto make(alpaka::concepts::Executor auto exec)
    {
        auto const numBlocks = Vec<uint32_t, dim>::fill(2u);
        if constexpr(T_isThreadSpec)
            return onHost::ThreadSpec{numBlocks, extents(), exec};
        else
            return onHost::FrameSpec{numBlocks, extents(), exec};
    }

    static std::string name()
    {
        return std::string(isThreadSpec ? "ThreadSpec " : "FrameSpec ") + (isCompileTime ? "CVec" : "Vec")
               + T_Extents{}.toString();
    }
};

/** Launch policies, void if the hint is not supplied. */
template<typename T_MaxThreads, typename T_MinWarps = void>
struct BoundCase
{
    using MaxThreads = T_MaxThreads;
    static constexpr bool hasMaxThreads = !std::is_void_v<T_MaxThreads>;
    static constexpr bool hasMinWarps = !std::is_void_v<T_MinWarps>;

    static constexpr auto policies()
    {
        auto const maxThreads = []
        {
            if constexpr(hasMaxThreads)
                return std::tuple{onHost::hint::MaxThreadsPerBlock{T_MaxThreads{}}};
            else
                return std::tuple{};
        }();
        auto const minWarps = []
        {
            if constexpr(hasMinWarps)
                return std::tuple{onHost::hint::MinWarpsPerMultiprocessor{T_MinWarps{}}};
            else
                return std::tuple{};
        }();
        return std::tuple_cat(maxThreads, minWarps);
    }

    static std::string name()
    {
        std::string result;
        if constexpr(hasMaxThreads)
            result += "MaxThreadsPerBlock" + T_MaxThreads{}.toString();
        if constexpr(hasMaxThreads && hasMinWarps)
            result += " and ";
        if constexpr(hasMinWarps)
            result += "MinWarpsPerMultiprocessor" + T_MinWarps{}.toString();
        return result.empty() ? "no policy" : result;
    }
};

/** Reference: a number of threads fits into hint::MaxThreadsPerBlock, per component only for an equal dimension. */
template<alpaka::concepts::CVector T_Bound>
constexpr bool fitsBound(alpaka::concepts::Vector auto const& numThreads)
{
    bool fits = numThreads.product() <= T_Bound{}.product();
    if constexpr(T_Bound::dim() == ALPAKA_TYPEOF(numThreads)::dim())
        for(uint32_t d = 0u; d < T_Bound::dim(); ++d)
            fits = fits && numThreads[d] <= T_Bound{}[d];
    return fits;
}

/** Reference: number of threads per block of a frame specification on executors with more than one thread per block.
 *
 * The frame extents are clamped per component for a bound with an equal dimension, then the product is limited:
 * starting with the fastest moving dimension each component keeps as many threads as the remaining budget allows.
 */
template<typename T_Bound>
constexpr auto expectedFrameThreads(alpaka::concepts::Vector auto const& frameExtents)
{
    constexpr uint32_t dim = ALPAKA_TYPEOF(frameExtents)::dim();
    auto numThreads = Vec<uint32_t, dim>{frameExtents};
    if constexpr(T_Bound::hasMaxThreads)
    {
        using MaxThreads = typename T_Bound::MaxThreads;
        if constexpr(MaxThreads::dim() == dim)
            for(uint32_t d = 0u; d < dim; ++d)
                numThreads[d] = std::min(numThreads[d], MaxThreads{}[d]);
        uint32_t budget = MaxThreads{}.product();
        for(uint32_t d = dim; d-- > 0u;)
        {
            numThreads[d] = std::min(numThreads[d], budget);
            budget /= numThreads[d];
        }
    }
    return numThreads;
}

/** Cartesian product of std::tuple type lists, each element is a std::tuple with one type of each list. */
template<typename... T_Lists>
struct CartesianProduct
{
    using type = std::tuple<std::tuple<>>;
};

template<typename... T_Heads, typename... T_Rest>
struct CartesianProduct<std::tuple<T_Heads...>, T_Rest...>
{
    template<typename T_Head, typename T_Tuple>
    struct Prepend;

    template<typename T_Head, typename... T_Tuples>
    struct Prepend<T_Head, std::tuple<T_Tuples...>>
    {
        using type
            = std::tuple<decltype(std::tuple_cat(std::declval<std::tuple<T_Head>>(), std::declval<T_Tuples>()))...>;
    };

    using type = decltype(std::tuple_cat(
        std::declval<typename Prepend<T_Heads, typename CartesianProduct<T_Rest...>::type>::type>()...));
};

// all thread counts and frame extents have 32 elements
using Extents = std::
    tuple<CVec<uint32_t, 32u>, CVec<uint32_t, 4u, 8u>, CVec<uint32_t, 2u, 2u, 8u>, CVec<uint32_t, 1u, 2u, 2u, 8u>>;

using Bounds = std::tuple<
    // legacy launch without a policy
    BoundCase<void>,
    // linearized bound above, equal to and below the 32 threads
    BoundCase<CVec<uint32_t, 64u>>,
    BoundCase<CVec<uint32_t, 32u>>,
    BoundCase<CVec<uint32_t, 16u>>,
    // 2D, 3D and 4D bounds: per component for an equal dimension, else linearized; 8x4 and 1x2x4x4 exceed one
    // component of the 2D and 4D extents but not the product
    BoundCase<CVec<uint32_t, 4u, 8u>>,
    BoundCase<CVec<uint32_t, 8u, 4u>>,
    BoundCase<CVec<uint32_t, 2u, 2u, 8u>>,
    BoundCase<CVec<uint32_t, 1u, 2u, 4u, 4u>>,
    // only the minimum number of warps requires compile time extents
    BoundCase<void, CVec<uint32_t, 4u>>,
    BoundCase<CVec<uint32_t, 64u>, CVec<uint32_t, 4u>>>;

// backend, thread or frame specification, compile time or runtime extents, extents
using LaunchCases = typename CartesianProduct<
    TestApis,
    std::tuple<std::true_type, std::false_type>,
    std::tuple<std::true_type, std::false_type>,
    Extents>::type;

TEST_CASE("launch policy list type", "[launchPolicyList]")
{
    constexpr auto frameSpec = onHost::FrameSpec{Vec{4u}, Vec{128u}};

    constexpr auto noPolicies = onHost::LaunchPolicyList{frameSpec};
    STATIC_CHECK(!noPolicies.hasMaxThreadsPerBlock());
    STATIC_CHECK(!noPolicies.hasMinWarpsPerMultiprocessor());

    // policies can be supplied in any order
    constexpr auto policies = onHost::LaunchPolicyList{
        frameSpec,
        onHost::hint::MinWarpsPerMultiprocessor{CVec<uint32_t, 8u>{}},
        onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 4u, 64u>{}}};
    STATIC_CHECK(policies.hasMaxThreadsPerBlock());
    STATIC_CHECK(policies.hasMinWarpsPerMultiprocessor());
    STATIC_CHECK(std::is_same_v<ALPAKA_TYPEOF(policies.getMaxThreadsPerBlock()), CVec<uint32_t, 4u, 64u>>);
    STATIC_CHECK(std::is_same_v<ALPAKA_TYPEOF(policies.getMinWarpsPerMultiprocessor()), CVec<uint32_t, 8u>>);
    STATIC_CHECK(policies.getSpec().getFrameExtents() == Vec{128u});
    STATIC_CHECK(alpaka::concepts::LaunchPolicyList<ALPAKA_TYPEOF(policies)>);
    STATIC_CHECK(!alpaka::concepts::LaunchPolicyList<ALPAKA_TYPEOF(frameSpec)>);
    STATIC_CHECK(isPolicy_v<onHost::hint::MaxThreadsPerBlock<CVec<uint32_t, 64u>>>);
    STATIC_CHECK(isLaunchPolicy_v<onHost::hint::MinWarpsPerMultiprocessor<CVec<uint32_t, 8u>>>);
    STATIC_CHECK(!isLaunchPolicy_v<ALPAKA_TYPEOF(frameSpec)>);

    STATIC_CHECK(onHost::internal::getNativeMaxThreadsPerBlock<ALPAKA_TYPEOF(policies), Vec<uint32_t, 1u>>() == 256u);
    STATIC_CHECK(onHost::internal::getNativeMinWarpsPerMultiprocessor<ALPAKA_TYPEOF(policies)>() == 8u);
    // without the policy a compile time number of threads per block is used
    STATIC_CHECK(
        onHost::internal::getNativeMaxThreadsPerBlock<ALPAKA_TYPEOF(noPolicies), CVec<uint32_t, 2u, 16u>>() == 32u);
    STATIC_CHECK(onHost::internal::getNativeMaxThreadsPerBlock<ALPAKA_TYPEOF(noPolicies), Vec<uint32_t, 1u>>() == 0u);
}

TEST_CASE("compile time launch bounds must be positive", "[launchPolicyList]")
{
    // checked by the static assertions of hint::MaxThreadsPerBlock and hint::MinWarpsPerMultiprocessor
    using onHost::internal::hasPositiveCompileTimeComponents;
    STATIC_CHECK(hasPositiveCompileTimeComponents<CVec<uint32_t, 1u, 64u>>());
    STATIC_CHECK(hasPositiveCompileTimeComponents<CVec<int, 2, 32>>());
    STATIC_CHECK_FALSE(hasPositiveCompileTimeComponents<CVec<uint32_t, 64u, 0u>>());
    STATIC_CHECK_FALSE(hasPositiveCompileTimeComponents<CVec<int, 4, -1>>());
}

TEST_CASE("launch policy list selects the native launch bound", "[launchPolicyList]")
{
    using onHost::internal::getNativeLaunchBound;
    using onHost::internal::NativeLaunchBound;
    // the policy lists are only needed as types, so the frame specification is not stored in a variable
    using FrameSpecType = ALPAKA_TYPEOF(onHost::FrameSpec{Vec{1u}, Vec{64u}});
    using NoPolicy = ALPAKA_TYPEOF(onHost::LaunchPolicyList{std::declval<FrameSpecType>()});
    using Bound64 = ALPAKA_TYPEOF(
        onHost::LaunchPolicyList{
            std::declval<FrameSpecType>(),
            onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 64u>{}}});
    using Bound2d = ALPAKA_TYPEOF(
        onHost::LaunchPolicyList{
            std::declval<FrameSpecType>(),
            onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 2u, 32u>{}}});

    // nothing known at compile time: no native bound
    STATIC_CHECK(getNativeLaunchBound<NoPolicy, Vec<uint32_t, 1u>>() == NativeLaunchBound::none);
    // only a compile time number of threads: exact number of threads (SYCL work_group_size)
    STATIC_CHECK(getNativeLaunchBound<NoPolicy, CVec<uint32_t, 32u>>() == NativeLaunchBound::exactNumThreads);
    // compile time number of threads equal to the hint: exact number of threads
    STATIC_CHECK(getNativeLaunchBound<Bound64, CVec<uint32_t, 64u>>() == NativeLaunchBound::exactNumThreads);
    STATIC_CHECK(getNativeLaunchBound<Bound2d, CVec<uint32_t, 2u, 32u>>() == NativeLaunchBound::exactNumThreads);
    // compile time number of threads below the hint: upper bound (SYCL max_work_group_size / work_group_size_hint)
    STATIC_CHECK(getNativeLaunchBound<Bound64, CVec<uint32_t, 32u>>() == NativeLaunchBound::maxNumThreads);
    STATIC_CHECK(getNativeLaunchBound<Bound2d, CVec<uint32_t, 2u, 16u>>() == NativeLaunchBound::maxNumThreads);
    // runtime number of threads with the hint: upper bound
    STATIC_CHECK(getNativeLaunchBound<Bound64, Vec<uint32_t, 1u>>() == NativeLaunchBound::maxNumThreads);

    // a compile time number of threads above the hint is a compile time error of the launch, see
    // checkLaunchPolicyList(), only a runtime number of threads is limited
    STATIC_CHECK(onHost::internal::isWithinMaxThreadsPerBlock<Bound64>(CVec<uint32_t, 64u>{}));
    STATIC_CHECK(!onHost::internal::isWithinMaxThreadsPerBlock<Bound64>(CVec<uint32_t, 128u>{}));
    STATIC_CHECK(!onHost::internal::isWithinMaxThreadsPerBlock<Bound2d>(CVec<uint32_t, 4u, 16u>{}));
    STATIC_CHECK(
        std::is_same_v<
            ALPAKA_TYPEOF(onHost::internal::limitNumThreadsPerBlock<Bound64>(CVec<uint32_t, 32u>{})),
            CVec<uint32_t, 32u>>);
}

TEST_CASE("launch policy list limits the number of threads per block", "[launchPolicyList]")
{
    using Bound2d = ALPAKA_TYPEOF(
        onHost::LaunchPolicyList{
            onHost::FrameSpec{Vec{1u, 1u}, Vec{1u, 1u}},
            onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 2u, 32u>{}}});
    using Bound1d = ALPAKA_TYPEOF(
        onHost::LaunchPolicyList{
            onHost::FrameSpec{Vec{1u, 1u}, Vec{1u, 1u}},
            onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 64u>{}}});

    // equal dimension: each component is clamped
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound2d>(Vec{8u, 16u}) == Vec{2u, 16u});
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound2d>(Vec{1u, 256u}) == Vec{1u, 32u});
    // different dimension: only the product is limited, the fastest moving dimension is kept
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound1d>(Vec{8u, 16u}) == Vec{4u, 16u});
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound1d>(Vec{1u, 256u}) == Vec{1u, 64u});
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound1d>(Vec{4u, 8u, 64u}) == Vec{1u, 1u, 64u});
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound1d>(Vec{4u, 8u, 16u}) == Vec{1u, 4u, 16u});
    CHECK(onHost::internal::limitNumThreadsPerBlock<Bound1d>(Vec{2u, 4u, 8u, 16u}) == Vec{1u, 1u, 4u, 16u});

    // compile time vectors stay compile time vectors
    STATIC_CHECK(
        std::is_same_v<
            ALPAKA_TYPEOF(onHost::internal::limitNumThreadsPerBlock<Bound2d>(CVec<uint32_t, 8u, 16u>{})),
            CVec<uint32_t, 2u, 16u>>);
    STATIC_CHECK(
        std::is_same_v<
            ALPAKA_TYPEOF(onHost::internal::limitNumThreadsPerBlock<Bound1d>(CVec<uint32_t, 4u, 8u, 16u>{})),
            CVec<uint32_t, 1u, 4u, 16u>>);
}

/** Launch a specification with the launch policies of T_Bound, each section describes the tested edge case. */
template<typename T_Spec, typename T_Bound>
void checkLaunch(auto& device, alpaka::concepts::Executor auto exec, auto& queue)
{
    DYNAMIC_SECTION(T_Spec::name() << " with " << T_Bound::name())
    {
        auto const spec = T_Spec::make(exec);
        constexpr auto extents = T_Spec::extents();
        using List = typename ALPAKA_TYPEOF(
            std::apply(
                [](auto... policies)
                {
                    return std::type_identity<
                        onHost::LaunchPolicyList<ALPAKA_TYPEOF(spec), ALPAKA_TYPEOF(policies)...>>{};
                },
                T_Bound::policies()))::type;
        // reference values: without hint::MaxThreadsPerBlock everything fits
        constexpr uint32_t maxThreads = []
        {
            if constexpr(T_Bound::hasMaxThreads)
                return static_cast<uint32_t>(typename T_Bound::MaxThreads{}.product());
            else
                return 0u;
        }();
        constexpr bool fits = []
        {
            if constexpr(T_Bound::hasMaxThreads)
                return fitsBound<typename T_Bound::MaxThreads>(T_Spec::extents());
            else
                return true;
        }();

        if constexpr(T_Bound::hasMinWarps && !T_Bound::hasMaxThreads && !T_Spec::isCompileTime)
        {
            SECTION("only MinWarpsPerMultiprocessor with runtime extents is rejected at compile time")
            {
                STATIC_CHECK(!List::hasValidPolicies());
            }
        }
        else
        {
            STATIC_CHECK(List::hasValidPolicies());
            auto const launchPolicyList = std::apply(
                [&](auto... policies) { return onHost::LaunchPolicyList{spec, policies...}; },
                T_Bound::policies());
            auto dBuff = onHost::alloc<uint32_t>(device, Vec{6u});
            auto hBuff = onHost::allocHostLike(dBuff);
            auto const kernelBundle = KernelBundle{WriteLaunchInfo{}, dBuff};
            // launch, check the policies seen by the kernel and return the number of threads per block
            // generic to instantiate the launch only if it is called
            auto launch = [&](auto const& list)
            {
                onHost::fill(queue, dBuff, 0u);
                queue.enqueue(list, kernelBundle);
                onHost::memcpy(queue, hBuff, dBuff);
                onHost::wait(queue);
                CHECK(hBuff[4] == maxThreads);
                CHECK(hBuff[5] == onHost::internal::getNativeMinWarpsPerMultiprocessor<List>());
                Vec<uint32_t, T_Spec::dim> numThreads;
                for(uint32_t d = 0u; d < T_Spec::dim; ++d)
                    numThreads[d] = hBuff[d];
                return numThreads;
            };

            using onHost::internal::NativeLaunchBound;
            constexpr auto nativeLaunchBound = onHost::internal::getNativeLaunchBound<List, ALPAKA_TYPEOF(extents)>();
            if constexpr(!T_Spec::isThreadSpec)
            {
                // sequential executors launch one thread per block, other executors the frame extents (32 threads
                // are below the maximum of all devices) limited to the bound
                constexpr auto expected = []
                {
                    if constexpr(isSeqExecutor(ALPAKA_TYPEOF(exec){}))
                        return Vec<uint32_t, T_Spec::dim>::fill(1u);
                    else
                        return expectedFrameThreads<T_Bound>(T_Spec::extents());
                }();
                if constexpr(fits)
                {
                    SECTION("frame extents within the bound are launched unchanged")
                    {
                        CHECK(launch(launchPolicyList) == expected);
                    }
                }
                else
                {
                    SECTION("frame extents above the bound are limited, the fastest moving dimension is kept")
                    {
                        CHECK(launch(launchPolicyList) == expected);
                    }
                }
            }
            else if constexpr(T_Spec::isCompileTime && !fits)
            {
                SECTION("compile time number of threads above the bound is rejected at compile time")
                {
                    // checkLaunchPolicyList() fails with a static assertion, therefore the launch is not instantiated
                    STATIC_CHECK(!onHost::internal::isWithinMaxThreadsPerBlock<List>(extents));
                }
            }
            else if constexpr(!fits)
            {
                SECTION("runtime number of threads above the bound throws")
                {
                    CHECK_THROWS_WITH(
                        queue.enqueue(launchPolicyList, kernelBundle),
                        Catch::Matchers::ContainsSubstring("MaxThreadsPerBlock"));
                }
            }
            else
            {
                if constexpr(T_Spec::isCompileTime && (!T_Bound::hasMaxThreads || extents.product() == maxThreads))
                {
                    SECTION("compile time number of threads without or equal to the bound is exact")
                    {
                        STATIC_CHECK(nativeLaunchBound == NativeLaunchBound::exactNumThreads);
                    }
                }
                else if constexpr(T_Bound::hasMaxThreads)
                {
                    SECTION("runtime or smaller compile time number of threads: the bound is an upper bound")
                    {
                        STATIC_CHECK(nativeLaunchBound == NativeLaunchBound::maxNumThreads);
                    }
                }
                else
                {
                    SECTION("runtime number of threads without a bound has no native bound")
                    {
                        STATIC_CHECK(nativeLaunchBound == NativeLaunchBound::none);
                    }
                }
                SECTION("number of threads within the bound is launched exactly")
                {
                    if constexpr(isSeqExecutor(ALPAKA_TYPEOF(exec){}))
                        SUCCEED("sequential executors support a single thread per block only");
                    else
                        CHECK(launch(launchPolicyList) == extents);
                }
            }
        }
    }
}

TEMPLATE_LIST_TEST_CASE("launch policy list launch", "[launchPolicyList]", LaunchCases)
{
    using Backend = std::tuple_element_t<0, TestType>;
    using Spec = SpecCase<
        std::tuple_element_t<1, TestType>::value,
        std::tuple_element_t<2, TestType>::value,
        std::tuple_element_t<3, TestType>>;
    auto deviceExec = test::getDeviceExecutorOrSkipTest(Backend::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    alpaka::concepts::Executor auto exec = test::getExecutor(deviceExec);
    onHost::Queue queue = device.makeQueue();

    // each bound is a section, a type list with all bounds would exceed the template recursion limit of nvcc
    std::apply(
        [&](auto... bounds) { (checkLaunch<Spec, ALPAKA_TYPEOF(bounds)>(device, exec, queue), ...); },
        Bounds{});
}

/* Cases which are not part of the launch matrix. */
TEMPLATE_LIST_TEST_CASE("launch policy list edge cases", "[launchPolicyList]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    alpaka::concepts::Executor auto exec = test::getExecutor(deviceExec);
    onHost::Queue queue = device.makeQueue();

    auto dBuff = onHost::alloc<uint32_t>(device, Vec{6u});
    auto hBuff = onHost::allocHostLike(dBuff);
    auto run = [&](auto const& launchCfg, auto const& kernel)
    {
        onHost::fill(queue, dBuff, 0u);
        queue.enqueue(launchCfg, KernelBundle{kernel, dBuff});
        onHost::memcpy(queue, hBuff, dBuff);
        onHost::wait(queue);
    };

    SECTION("legacy enqueue of a specification without a list")
    {
        run(onHost::FrameSpec{Vec{2u}, Vec{32u}, exec}, WriteLaunchInfo{});
        CHECK(hBuff[0] >= 1u);
        CHECK(hBuff[4] == 0u);
        CHECK(hBuff[5] == 0u);
    }

    SECTION("frame specification with any executor")
    {
        run(
            onHost::LaunchPolicyList{
                onHost::FrameSpec{Vec{2u}, CVec<uint32_t, 256u>{}},
                onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 64u>{}}},
            WriteLaunchInfo{});
        CHECK(hBuff[0] <= 64u);
        CHECK(hBuff[4] == 64u);
    }

    SECTION("the accelerator returns the original compile time vectors")
    {
        run(
            onHost::LaunchPolicyList{
                onHost::FrameSpec{Vec{1u, 1u}, Vec{2u, 32u}, exec},
                onHost::hint::MaxThreadsPerBlock{CVec<uint32_t, 2u, 32u>{}},
                onHost::hint::MinWarpsPerMultiprocessor{CVec<uint32_t, 8u>{}}},
            CheckPolicyTypes{});
        CHECK(hBuff[0] == 1u);
    }
}
