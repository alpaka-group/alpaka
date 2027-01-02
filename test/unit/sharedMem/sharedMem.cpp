/* Copyright 2024 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <alpakaTest/testMacros.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>

using namespace alpaka;

using TestApis = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

template<uint32_t T_blockSize>
struct SharedBlockIotaKernel
{
    template<typename T>
    ALPAKA_FN_ACC void operator()(T const& acc, auto out, auto numBlocks, auto blockExtents) const
    {
        auto& shared = declareSharedVar<uint32_t[T_blockSize], uniqueId()>(acc);

        for(auto blockIdx : onAcc::makeIdxMap(acc, onAcc::worker::blocksInGrid, IdxRange{numBlocks}))
        {
            auto blockOffset = blockIdx * blockExtents;
            for(auto inBlockOffset : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{blockExtents}))
            {
                uint32_t id = (T_blockSize - 1u - inBlockOffset).x();
                shared[id] = id;
            }

            alpaka::onAcc::syncBlockThreads(acc);
            for(auto inBlockOffset : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{blockExtents}))
            {
                out[blockOffset + inBlockOffset] = (blockOffset + shared[inBlockOffset.x()]).x();
            }
        }
    }
};

TEMPLATE_LIST_TEST_CASE("block shared iota", "[sharedMem]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    onHost::Queue queue = device.makeQueue();

    constexpr Vec numBlocks = Vec{2u};
    constexpr Vec blockExtent = Vec{128u};
    constexpr Vec dataExtent = numBlocks * blockExtent;
    auto dBuff = onHost::alloc<uint32_t>(device, dataExtent);

    auto hBuff = onHost::allocHostLike(dBuff);
    alpaka::onHost::wait(queue);

    queue.enqueue(
        onHost::FrameSpec{numBlocks / 2u, blockExtent, exec},
        KernelBundle{SharedBlockIotaKernel<blockExtent.x()>{}, dBuff, numBlocks, blockExtent});
    alpaka::onHost::memcpy(queue, hBuff, dBuff);
    alpaka::onHost::wait(queue);

    auto* ptr = onHost::data(hBuff);
    for(uint32_t i = 0u; i < dataExtent; ++i)
    {
        CHECK(i == ptr[i]);
    }
}

/** Validate shared memory aliasing and uniqueness.
 *
 * If a id during the shared memory declaration is used twice the same memory should be returned.
 * Different id's should produce independent shared memory.
 */
struct SharedMemAlias
{
    template<typename T>
    ALPAKA_FN_ACC void operator()(T const& acc, auto result) const
    {
        bool test = true;
        auto& s0 = declareSharedVar<uint32_t, uniqueId()>(acc);
        auto& s1 = declareSharedVar<uint32_t, uniqueId()>(acc);
        test = test && &s0 != &s1;

        auto& s2 = declareSharedVar<uint32_t, 42>(acc);
        auto& s3 = declareSharedVar<uint32_t, 42>(acc);
        test = test && &s2 == &s3;

        // check that we not create an alias to the first two variables
        test = test && &s2 != &s0;
        test = test && &s2 != &s1;

        auto a0 = declareSharedMdArray<uint32_t, uniqueId()>(acc, CVec<uint32_t, 2u>{});
        auto a1 = declareSharedMdArray<uint32_t, uniqueId()>(acc, CVec<uint32_t, 2u>{});
        test = test && a0 != a1;

        auto a2 = declareSharedMdArray<uint32_t, 42>(acc, CVec<uint32_t, 2u>{});
        auto a3 = declareSharedMdArray<uint32_t, 42>(acc, CVec<uint32_t, 2u>{});
        test = test && a2 == a3;

        // check that we not create an alias to the first two arrays
        test = test && a2 != a0;
        test = test && a2 != a1;

        // the address of a shared memory array and normal shared variable is not allowed to be equal even if the same
        // id is used.
        test = test && &s2 != &a2[0u];

        result[0] = test;
    }
};

struct DynSharedMemMember
{
    uint32_t dynSharedMemBytes = 32u;

    template<typename T>
    ALPAKA_FN_ACC void operator()(T const& acc, auto result) const
    {
        bool test = true;

        // set dynamic shared memory
        auto* dynS0 = getDynSharedMem<uint32_t>(acc);
        auto* dynS1 = getDynSharedMem<uint32_t>(acc);

        test = test && dynS0 == dynS1;

        result[0] = test;
    }
};

struct DynSharedMemTrait
{
    template<typename T>
    ALPAKA_FN_ACC void operator()(T const& acc, auto result) const
    {
        bool test = true;

        // set dynamic shared memory
        auto* dynS0 = getDynSharedMem<uint32_t>(acc);
        auto* dynS1 = getDynSharedMem<uint32_t>(acc);

        test = test && dynS0 == dynS1;

        result[0] = test;
    }
};

namespace alpaka::onHost::trait
{
    template<concepts::ThreadSpec T_Spec>
    struct BlockDynSharedMemBytes<DynSharedMemTrait, T_Spec>
    {
        BlockDynSharedMemBytes(DynSharedMemTrait const& kernel, T_Spec const& spec)
        {
            alpaka::unused(kernel, spec);
        }

        uint32_t operator()(auto const&... args) const
        {
            alpaka::unused(args...);
            return 32;
        }
    };
} // namespace alpaka::onHost::trait

struct DynSharedMemNoOverlap
{
    static constexpr uint32_t numElements = 64u;
    uint32_t dynSharedMemBytes = numElements * sizeof(uint32_t);

    template<typename T>
    ALPAKA_FN_ACC void operator()(T const& acc, auto result, auto ran) const
    {
        // the dynamic chunk is allocated first, the guard variable right behind it
        auto* dyn = getDynSharedMem<uint32_t>(acc);
        auto* dyn2 = getDynSharedMem<uint32_t>(acc);
        auto& guard = declareSharedVar<uint32_t, uniqueId()>(acc);

        for([[maybe_unused]] auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{1u}))
            guard = 0xdead'beefu;

        onAcc::syncBlockThreads(acc);

        // fill through the pointer of the second lookup, which goes through getVarPtr
        for([[maybe_unused]] auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{1u}))
        {
            for(uint32_t i = 0; i < numElements; ++i)
                dyn2[i] = 0xffff'ffffu;
        }

        onAcc::syncBlockThreads(acc);

        // a failing block clears the result flag, every block counts itself in ran
        for([[maybe_unused]] auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{1u}))
        {
            if(guard != 0xdead'beefu || dyn != dyn2)
                result[0] = false;
            onAcc::atomicAdd(acc, &ran[0], 1u);
        }
    }
};

TEMPLATE_LIST_TEST_CASE("block shared alias", "[SharedMem]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);

    onHost::Queue queue = device.makeQueue();
    constexpr Vec numBlocks = Vec{1u};
    constexpr Vec blockExtent = Vec{1u};

    auto dBuff = onHost::alloc<bool>(device, Vec{1u});

    auto hBuff = onHost::allocHostLike(dBuff);
    alpaka::onHost::wait(queue);
    {
        queue.enqueue(onHost::FrameSpec{numBlocks, blockExtent, exec}, KernelBundle{SharedMemAlias{}, dBuff});
        alpaka::onHost::memcpy(queue, hBuff, dBuff);
        alpaka::onHost::wait(queue);
        CHECK(hBuff[0] == true);
    }
    {
        queue.enqueue(onHost::FrameSpec{numBlocks, blockExtent, exec}, KernelBundle{DynSharedMemMember{}, dBuff});
        alpaka::onHost::memcpy(queue, hBuff, dBuff);
        alpaka::onHost::wait(queue);
        CHECK(hBuff[0] == true);
    }
    {
        queue.enqueue(onHost::FrameSpec{numBlocks, blockExtent, exec}, KernelBundle{DynSharedMemTrait{}, dBuff});
        alpaka::onHost::memcpy(queue, hBuff, dBuff);
        alpaka::onHost::wait(queue);
        CHECK(hBuff[0] == true);
    }
}

TEMPLATE_LIST_TEST_CASE("block shared dynamic memory does not overlap", "[SharedMem]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);

    onHost::Queue queue = device.makeQueue();
    // 64 frames: one block on CpuSerial, 64 block executions with per-worker reuse on OMP/TBB
    constexpr Vec numBlocks = Vec{64u};
    constexpr Vec blockExtent = Vec{1u};

    auto dResult = onHost::alloc<bool>(device, Vec{1u});
    auto dRan = onHost::alloc<uint32_t>(device, Vec{1u});
    auto hResult = onHost::allocHostLike(dResult);
    auto hRan = onHost::allocHostLike(dRan);
    onHost::memset(queue, dResult, static_cast<uint8_t>(true));
    onHost::memset(queue, dRan, 0u);
    alpaka::onHost::wait(queue);

    queue.enqueue(
        onHost::FrameSpec{numBlocks, blockExtent, exec},
        KernelBundle{DynSharedMemNoOverlap{}, dResult, dRan});
    alpaka::onHost::memcpy(queue, hResult, dResult);
    alpaka::onHost::memcpy(queue, hRan, dRan);
    alpaka::onHost::wait(queue);

    CHECK(hRan[0] >= 1u);
    CHECK(hResult[0] == true);
}

template<typename T_Idx>
struct IndexTypeKernel
{
    constexpr void operator()(alpaka::onAcc::concepts::Acc auto const& acc, alpaka::concepts::IMdSpan auto result)
        const
    {
        auto a = declareSharedMdArray<float, uniqueId()>(acc, CVec<T_Idx, 2u>{});
        using SharedMdArrayType = decltype(a);
        result[0u] = std::is_same_v<typename SharedMdArrayType::index_type, T_Idx>;
        result[1u] = std::is_same_v<typename ALPAKA_TYPEOF(a.getExtents())::value_type, T_Idx>;
    }
};

template<typename T_Idx>
void testIndexType(auto& queue, auto const& exec, auto name)
{
    auto dBuff = onHost::alloc<bool>(queue.getDevice(), Vec{2u});
    auto hBuff = onHost::allocHostLike(dBuff);
    onHost::wait(queue);

    queue.enqueue(
        onHost::FrameSpec{alpaka::Vec{1u}, alpaka::Vec{1u}, exec},
        KernelBundle{IndexTypeKernel<T_Idx>{}, dBuff});
    alpaka::onHost::memcpy(queue, hBuff, dBuff);
    onHost::wait(queue);

    REQUIRE_MESSAGE(hBuff[0] == true, "SharedMdArrayType::index_type failed with index type: " << name);
    REQUIRE_MESSAGE(hBuff[1] == true, "getExtents()::value_type failed with index type: " << name);
}

TEMPLATE_LIST_TEST_CASE("test shared memory index type", "[sharedMem]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);
    alpaka::onHost::Queue queue = device.makeQueue();

    testIndexType<uint32_t>(queue, exec, "uint32_t");
    testIndexType<int64_t>(queue, exec, "int64_t");
    testIndexType<int>(queue, exec, "int");
    testIndexType<size_t>(queue, exec, "size_t");
}

struct DynSharedMemFullSize
{
    uint32_t dynSharedMemBytes;

    template<typename T>
    ALPAKA_FN_ACC void operator()(T const& acc, auto result) const
    {
        auto* dyn = getDynSharedMem<uint32_t>(acc);
        uint32_t const numElements = dynSharedMemBytes / static_cast<uint32_t>(sizeof(uint32_t));

        for([[maybe_unused]] auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{1u}))
        {
            for(uint32_t i = 0; i < numElements; ++i)
                dyn[i] = i;
            bool ok = true;
            for(uint32_t i = 0; i < numElements; ++i)
                ok = ok && dyn[i] == i;
            result[0] = ok;
        }
    }
};

TEMPLATE_LIST_TEST_CASE("block shared dynamic memory can use sharedMemPerBlockBytes", "[SharedMem]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);

    onHost::Queue queue = device.makeQueue();
    uint32_t const maxBytes = device.getDeviceProperties().sharedMemPerBlockBytes;

    auto dResult = onHost::alloc<bool>(device, Vec{1u});
    auto hResult = onHost::allocHostLike(dResult);
    onHost::memset(queue, dResult, static_cast<uint8_t>(false));

    queue.enqueue(onHost::FrameSpec{Vec{1u}, Vec{1u}, exec}, KernelBundle{DynSharedMemFullSize{maxBytes}, dResult});
    alpaka::onHost::memcpy(queue, hResult, dResult);
    alpaka::onHost::wait(queue);

    CHECK(hResult[0] == true);
}

TEMPLATE_LIST_TEST_CASE("block shared memory overflow is reported on host", "[SharedMem]", TestApis)
{
    auto deviceExec = test::getDeviceExecutorOrSkipTest(TestType::makeDict());
    onHost::Device device = test::getDevice(deviceExec);
    concepts::Executor auto exec = test::getExecutor(deviceExec);

    /* Only the serial executor runs the kernel outside of a parallel region and passes the exception to the caller
     * of a blocking queue. An exception thrown inside an OpenMP region terminates the program.
     */
    if constexpr(std::is_same_v<ALPAKA_TYPEOF(exec), ALPAKA_TYPEOF(exec::cpuSerial)>)
    {
        auto queue = device.makeQueue(queueKind::blocking);
        uint32_t const maxBytes = device.getDeviceProperties().sharedMemPerBlockBytes;
        auto dResult = onHost::alloc<bool>(device, Vec{1u});

        // more than the device provides must fail instead of writing past the block shared storage
        for(uint32_t extraBytes : {4u, 1024u})
        {
            CHECK_THROWS_AS(
                queue.enqueue(
                    onHost::FrameSpec{Vec{1u}, Vec{1u}, exec},
                    KernelBundle{DynSharedMemFullSize{maxBytes + extraBytes}, dResult}),
                std::runtime_error);
        }
    }
    else
        alpaka::unused(device, exec);
}

namespace
{
    /** Host block shared storage placed in memory filled with a byte pattern
     *
     * The storage is not initialized by its constructor, the pattern makes the content of not committed meta data
     * headers deterministic.
     */
    struct PatternFilledHostSharedStorage
    {
        using Storage = onAcc::cpu::SingleThreadStaticShared<16u>;

        PatternFilledHostSharedStorage()
        {
            std::memset(m_buffer, 0xff, sizeof(m_buffer));
            m_storage = new(m_buffer) Storage; // default initialization keeps the pattern
        }

        ~PatternFilledHostSharedStorage()
        {
            m_storage->~Storage();
        }

        PatternFilledHostSharedStorage(PatternFilledHostSharedStorage const&) = delete;
        PatternFilledHostSharedStorage& operator=(PatternFilledHostSharedStorage const&) = delete;

        Storage& get()
        {
            return *m_storage;
        }

    private:
        alignas(Storage) unsigned char m_buffer[sizeof(Storage)];
        Storage* m_storage = nullptr;
    };
} // namespace

TEST_CASE("host block shared storage is unchanged by a failed allocation", "[SharedMem]")
{
    constexpr uint32_t maxBytes = ALPAKA_BLOCK_SHARED_DYN_MEMBER_ALLOC_KIB * 1024u;
    // passes the sharedMemPerBlockBytes check but does not fit behind the chunks allocated before
    using Big = std::array<uint8_t, maxBytes>;

    // reference: the same allocations without failed allocations in between
    auto reference = std::make_unique<PatternFilledHostSharedStorage>();
    auto& refFirst = reference->get().allocVar<uint32_t, 1>();
    reference->get().allocDynamic<uint8_t, 5>(maxBytes / 2u);
    auto& refSecond = reference->get().allocVar<uint32_t, 3>();
    auto const refDistance = reinterpret_cast<uint8_t*>(&refSecond) - reinterpret_cast<uint8_t*>(&refFirst);

    auto storage = std::make_unique<PatternFilledHostSharedStorage>();
    auto& first = storage->get().allocVar<uint32_t, 1>();
    storage->get().allocDynamic<uint8_t, 5>(maxBytes / 2u);
    CHECK_THROWS_WITH(
        (storage->get().allocVar<Big, 2>()),
        Catch::Matchers::ContainsSubstring("does not fit into the remaining"));
    CHECK_THROWS_AS((storage->get().allocDynamic<uint8_t, 4>(0xffff'fff0u)), std::runtime_error);
    auto& second = storage->get().allocVar<uint32_t, 3>();
    auto const distance = reinterpret_cast<uint8_t*>(&second) - reinterpret_cast<uint8_t*>(&first);

    CHECK(distance == refDistance);
    // the lookup walks the meta data chain and must find both variables
    CHECK(&storage->get().allocVar<uint32_t, 1>() == &first);
    CHECK(&storage->get().allocVar<uint32_t, 3>() == &second);
}

namespace
{
    struct alignas(64) CacheLineAligned
    {
        uint8_t data[64];
    };
} // namespace

TEST_CASE("host block shared storage provides sharedMemPerBlockBytes for over-aligned types", "[SharedMem]")
{
    auto storage = std::make_unique<PatternFilledHostSharedStorage>();
    uint32_t const maxBytes = ALPAKA_BLOCK_SHARED_DYN_MEMBER_ALLOC_KIB * 1024u;

    CacheLineAligned* ptr = nullptr;
    CHECK_NOTHROW(ptr = storage->get().allocDynamic<CacheLineAligned, 1>(maxBytes));
    CHECK(reinterpret_cast<std::uintptr_t>(ptr) % alignof(CacheLineAligned) == 0u);
}

TEST_CASE("host block shared storage rejects requests above sharedMemPerBlockBytes", "[SharedMem]")
{
    auto storage = std::make_unique<PatternFilledHostSharedStorage>();
    uint32_t const maxBytes = ALPAKA_BLOCK_SHARED_DYN_MEMBER_ALLOC_KIB * 1024u;

    CHECK_THROWS_AS((storage->get().allocDynamic<uint8_t, 1>(maxBytes + 4u)), std::runtime_error);
    CHECK(storage->get().allocDynamic<uint8_t, 2>(maxBytes) != nullptr);
}
