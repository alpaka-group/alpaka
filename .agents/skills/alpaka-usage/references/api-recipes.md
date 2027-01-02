# alpaka API recipes (dev_v3.x)

These snippets target the public `alpaka/alpaka.hpp` API. They are written to
compile as C++20 host code. Use them as building blocks and keep the rules in
the parent `SKILL.md` in mind. Except where fully qualified, blocks assume
`using namespace alpaka;` is active in the enclosing namespace. A using
directive inside `main()` does not apply to kernel functors defined at global
scope; wrap kernels and the using directive in a named namespace or qualify
names with `alpaka::`.

## Device selection and dispatch

```cpp
using namespace alpaka;

auto selector = onHost::makeDeviceSelector(onHost::DeviceSpec{api::host, deviceKind::cpu});
// Equivalent shorthand:
// auto selector = api::host + deviceKind::cpu;

if(selector.getDeviceCount() == 0)
    return EXIT_FAILURE;

auto device = selector.makeDevice(0);
auto queue = device.makeQueue(); // non-blocking by default
auto blockingQueue = device.makeQueue(queueKind::blocking);
```

Run an example once for every enabled backend. The callback must return `int`
(`EXIT_SUCCESS` or `EXIT_FAILURE`), and `executeForEachIfHasDevice` skips
backends with no available device:

```cpp
using namespace alpaka;

auto run = [](auto const deviceSpec) -> int
{
    auto selector = onHost::makeDeviceSelector(deviceSpec);
    if(!selector.isAvailable())
        return EXIT_SUCCESS;
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    // ... allocate, launch, copy back, wait
    return EXIT_SUCCESS;
};

return onHost::executeForEachIfHasDevice(
    [=](auto const& deviceSpec) -> int { return run(deviceSpec); },
    onHost::getDeviceSpecsFor(onHost::enabledApis));
```

For explicit device-spec and executor pairs use the form from the tutorial
examples:

```cpp
return onHost::executeForEach(
    [=](alpaka::concepts::BackendSpec auto const& backend) -> int
    {
        auto deviceSpec = onHost::DeviceSpec{backend};
        auto selector = onHost::makeDeviceSelector(deviceSpec);
        if(!selector.isAvailable())
            return EXIT_SUCCESS;
        auto executor = alpaka::getExecutor(backend);
        // ... run with deviceSpec and executor
        return EXIT_SUCCESS;
    },
    onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors));
```

## Buffers, views, copies

```cpp
using namespace alpaka;

auto extents2D = Vec{64u, 32u};
auto hostBuffer = onHost::allocHost<float>(extents2D);
auto hostView = hostBuffer.getView();
auto middle = hostBuffer.getSubView(Vec{8u, 4u}, Vec{16u, 8u});

auto device = onHost::makeHostDevice();
auto queue = device.makeQueue(queueKind::blocking);
auto deviceBuffer = onHost::allocLike(device, hostBuffer);
auto deviceView = deviceBuffer.getView();

onHost::fill(queue, hostBuffer, 0.f);
onHost::memcpy(queue, deviceBuffer, hostBuffer);
auto hostSub = hostBuffer.getSubView(Vec{0u, 0u}, Vec{4u, 4u});
onHost::memcpy(queue, hostSub, deviceView.getSubView(Vec{0u, 0u}, Vec{4u, 4u}));
onHost::memset(queue, deviceBuffer, 0x00, Vec{2u, 2u}); // partial byte fill
onHost::wait(queue);

auto element = hostBuffer[Vec{1u, 2u}];
auto oneDHostBuffer = onHost::allocHost<float>(size_t{4});
auto scalar = oneDHostBuffer[0u]; // scalar indexing is only valid for 1D storage
auto ptr = onHost::data(hostBuffer);
auto pitches = onHost::getPitches(hostBuffer);
```

Use a view from an STL container. STL containers use `size_t` extents:

```cpp
std::vector<float> hostData(1024, 1.f);
auto hostDataView = makeView(hostData);
auto middleView = hostDataView.getSubView(size_t{16}, size_t{32}); // use size_t, not Vec{16u}
auto deviceBuffer = onHost::allocLike(device, hostDataView);
onHost::memcpy(queue, deviceBuffer, hostDataView);
onHost::memcpy(queue, hostData, deviceBuffer); // STL container accepted as destination
```

Keep host containers alive until an asynchronous copy completes. For buffers
that go out of scope while work is still queued, call
`buffer.destructorWaitFor(queue);` before destruction.

## Vector add kernel with `makeIdxMap`

```cpp
struct VectorAddKernel
{
    constexpr void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto out,
        concepts::IDataSource auto const& lhs,
        concepts::IDataSource auto const& rhs) const
    {
        ALPAKA_ASSERT_ACC(out.getExtents() == lhs.getExtents());
        for(auto [i] : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{out.getExtents()}))
            out[i] = lhs[i] + rhs[i];
    }
};

size_t n = 293u;
auto lhs = onHost::alloc<int>(device, n);
auto rhs = onHost::allocLike(device, lhs);
auto out = onHost::allocLike(device, lhs);
std::vector<int> hostLhs(n), hostRhs(n), hostOut(n, -1);
// ... fill hostLhs/hostRhs ...
onHost::memcpy(queue, lhs, hostLhs);
onHost::memcpy(queue, rhs, hostRhs);
onHost::memset(queue, out, 0x00);

auto frameSpec = onHost::getFrameSpec(device, exec::anyExecutor, Vec{n});
queue.enqueue(frameSpec, KernelBundle{VectorAddKernel{}, out, lhs, rhs});
onHost::memcpy(queue, hostOut, out);
onHost::wait(queue);
```

For a 2D stencil kernel, iterate with `IdxRange{out.getExtents()}` and index
with the resulting vector:

```cpp
struct FivePointAverageKernel
{
    constexpr void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto out,
        concepts::IDataSource auto const& in) const
    {
        constexpr auto xDir = CVec<uint32_t, 0u, 1u>{};
        constexpr auto yDir = CVec<uint32_t, 1u, 0u>{};
        auto extents = out.getExtents();
        for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{extents}))
        {
            if(idx.y() == 0u || idx.x() == 0u || idx.y() + 1u == extents.y() || idx.x() + 1u == extents.x())
            {
                out[idx] = in[idx];
                continue;
            }
            out[idx] = (in[idx] + in[idx - yDir] + in[idx + yDir] + in[idx - xDir] + in[idx + xDir]) / 5;
        }
    }
};
```

## Shared memory and block synchronization

Static shared memory requires compile-time `CVec` extents and a unique id:

```cpp
struct ReverseChunkKernel
{
    constexpr void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto out,
        concepts::IDataSource auto const& in,
        concepts::CVector auto chunkExtents) const
    {
        auto chunk = onAcc::declareSharedMdArray<int, uniqueId()>(acc, chunkExtents);
        for(auto chunkOffset : onAcc::makeIdxMap(
                acc,
                onAcc::worker::blocksInGrid,
                IdxRange{Vec{0u}, static_cast<uint32_t>(out.getExtents().x()), chunkExtents}))
        {
            for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{chunkExtents}))
                chunk[idx] = in[chunkOffset + idx];
            onAcc::syncBlockThreads(acc);
            for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInBlock, IdxRange{chunkExtents}))
            {
                auto reverseIdx = Vec{chunkExtents - 1u - idx.x()};
                out[chunkOffset + idx] = chunk[reverseIdx];
            }
            onAcc::syncBlockThreads(acc); // protect next chunk overwrite
        }
    }
};

constexpr uint32_t dataExtent = 16u;
constexpr uint32_t frameExtents = 4u;
constexpr uint32_t chunkSize = frameExtents * 2u;
auto chunkExtents = CVec<uint32_t, chunkSize>{};
auto frameSpec = onHost::FrameSpec{alpaka::divCeil(dataExtent, chunkSize), frameExtents};
queue.enqueue(frameSpec, KernelBundle{ReverseChunkKernel{}, outBuffer, inBuffer, chunkExtents});
```

A scalar shared variable must be bound by reference:

```cpp
auto& blockSum = onAcc::declareSharedVar<int, uniqueId()>(acc);
```

Dynamic shared memory:

```cpp
struct DynamicReverseKernel
{
    uint32_t dynSharedMemBytes;

    constexpr void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto out,
        concepts::IDataSource auto const& in,
        uint32_t chunkSize) const
    {
        auto* chunk = onAcc::getDynSharedMem<int>(acc);
        // ... use chunk[0..chunkSize-1]
    }
};

queue.enqueue(frameSpec, KernelBundle{DynamicReverseKernel{chunkSize * sizeof(int)}, outBuffer, inBuffer, chunkSize});
```

When the byte count depends on the arguments or executor, specialize the trait
instead of using the member:

```cpp
namespace alpaka::onHost::trait
{
    template<concepts::ThreadSpec T_Spec>
    struct BlockDynSharedMemBytes<DynamicScaleKernel, T_Spec>
    {
        BlockDynSharedMemBytes(DynamicScaleKernel const&, T_Spec const& spec) : m_spec(spec) {}
        uint32_t operator()(auto const& out, auto const& in, int factor, uint32_t chunkSize) const
        {
            alpaka::unused(out, in, factor);
            return static_cast<uint32_t>(chunkSize * sizeof(int));
        }
    private:
        T_Spec m_spec;
    };
}
```

## Atomics, fences, warp operations, math, intrinsics

```cpp
struct HistogramKernel
{
    constexpr void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IDataSource auto const& input,
        concepts::IMdSpan auto bins) const
    {
        for(auto i : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{input.getExtents()}))
        {
            auto const bin = input[i];
            onAcc::atomicAdd(acc, &bins[bin], 1u, onAcc::scope::device);
        }
    }
};

// explicit operation tag form
auto old = atomicOp<operation::Add>(acc, ptr, 1);
auto previous = onAcc::atomicAdd(acc, ptr, 1);
// other atomic functions: atomicSub, atomicMin, atomicMax, atomicExch,
// atomicCas, atomicAnd, atomicOr, atomicXor

// fences: scope::block, scope::device, scope::system; order::acquire, release, acqRel
onAcc::memFence(acc, onAcc::scope::device, onAcc::order::release);

// warp operations (use the runtime warp size, not 32)
auto const warpSize = onAcc::warp::getSize(acc);
auto const lane = onAcc::warp::getLaneIdx(acc);
// acc[layer::block].idx()/count() and acc[layer::thread].idx()/count() return
// Vec values; use structured binding or component access even in one dimension.
auto const [blockIdx] = acc[layer::block].idx();
auto sum = onAcc::warp::shflDown(acc, value, offset);
auto b = onAcc::warp::ballot(acc, predicate);
auto anyTrue = onAcc::warp::any(acc, predicate);
auto allTrue = onAcc::warp::all(acc, predicate);
auto mask = onAcc::warp::activemask(acc);
(void)blockIdx;

// outside the kernel
auto const hostWarpSize = device.getDeviceProperties().warpSize;

// math and bit intrinsics
auto s = math::sin(argument);
math::sincos(angle, sine, cosine);
auto r = math::rsqrt(squaredLength);
auto p = popcount(value);
auto f = ffs(value);
auto z = clz(value);
```

## Random numbers

```cpp
struct UniformRandomKernel
{
    constexpr void operator()(onAcc::concepts::Acc auto const& acc, concepts::IMdSpan auto out, uint32_t seed)
        const
    {
        auto const [threadIdxInGrid] = acc.getIdxWithin(onAcc::origin::grid, onAcc::unit::threads);
        rand::engine::Philox4x32x10 engine(seed + threadIdxInGrid);
        auto distribution = rand::distribution::UniformReal{0.0f, 1.0f, rand::interval::co};
        for(auto [idx] : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{out.getExtents()}))
            out[idx] = distribution(engine);
    }
};
```

`rand::interval::{co, oc, cc, oo}` select inclusive/exclusive bounds.
`rand::distribution::NormalReal<float>{mean, stdDev}` provides a normal
distribution. Seed each thread from the base seed plus its global thread index.

## Portable kernels with host-side launch heuristics

Keep the kernel body backend-neutral. If performance needs tuning, select the
launch shape on the host from device properties instead of writing a separate
CUDA or CPU kernel. A portable tuning pattern uses one generic `SimdAlgo`
kernel on every backend, with a host helper that inspects
`device.getDeviceKind()` and `device.getDeviceProperties()` (`warpSize`,
`multiProcessorCount`, `maxThreadsPerBlock`) to choose a `FrameSpec`.

A simplified illustration (tune the constants to the measured workload):

```cpp
auto chooseFrameSpec(
    onHost::concepts::Device auto const& device,
    std::uint64_t jobs,
    std::uint32_t elementsPerCall,
    alpaka::concepts::Executor auto const exec)
{
    using namespace alpaka;
    auto const props = device.getDeviceProperties();
    std::uint64_t const workers = std::max<std::uint64_t>(
        1ull,
        (jobs + elementsPerCall - 1ull) / std::max<std::uint32_t>(1u, elementsPerCall));
    std::uint32_t blocks = 1u;
    std::uint32_t threads = 1u;

    if constexpr(
        std::same_as<ALPAKA_TYPEOF(device.getDeviceKind()), deviceKind::Cpu>
        || std::same_as<ALPAKA_TYPEOF(device.getDeviceKind()), deviceKind::NumaCpu>)
    {
        std::uint32_t const cores = props.multiProcessorCount ? props.multiProcessorCount : 1u;
        blocks = static_cast<std::uint32_t>(std::min<std::uint64_t>(workers, cores));
    }
    else
    {
        std::uint32_t const maxThreads = props.maxThreadsPerBlock ? props.maxThreadsPerBlock : 256u;
        std::uint32_t const warp = props.warpSize ? props.warpSize : 1u;
        threads = std::max(1u, std::min(maxThreads, warp));
        std::uint64_t const wantedBlocks = std::max<std::uint64_t>(1ull, workers / threads);
        blocks = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(wantedBlocks, std::numeric_limits<std::uint32_t>::max()));
    }
    return onHost::FrameSpec{blocks, threads, exec};
}
```

Include `<algorithm>`, `<concepts>`, and `<limits>` when using the snippet.
The important rule is that only this host heuristic branches on device kind;
the kernel still uses one `onAcc::makeIdxMap`/`SimdAlgo` implementation for all
backends. Always launch with a `FrameSpec`: it allows multiple elements per
frame and CPU executors realize that as a loop over elements, so the same
`makeIdxMap` kernel works across CPU and GPU executables. Do not use
`ThreadSpec` for tuning; it is reserved for kernels that truly need exact
physical thread/block control. Prefer `onHost::getFrameSpec` for untuned code
before adding a custom heuristic.

## Events and timing

```cpp
auto queue0 = device.makeQueue();
auto queue1 = device.makeQueue();
int valueA = 0;
auto event = device.makeEvent();

queue0.enqueueHostFn([&] { valueA = 41; });
queue0.enqueue(event);
queue1.waitFor(event);
queue1.enqueueHostFn([&] { valueA += 1; });
onHost::wait(queue0);
onHost::wait(queue1);
bool done = event.isComplete();

// timing must be enabled on both queue and event
auto timedQueue = device.makeQueue(queueKind::nonBlocking, timing::enabled);
auto start = device.makeEvent(timing::enabled);
auto end = device.makeEvent(timing::enabled);
timedQueue.enqueue(start);
timedQueue.enqueue(frameSpec, KernelBundle{SomeKernel{}});
timedQueue.enqueue(end);
auto elapsed = onHost::getElapsedTime(start, end); // std::chrono::duration<double>
```

## Host algorithms

```cpp
// transform: default functor gets SIMD packs; scalar functor uses ScalarFunc
struct SquareSimd
{
    constexpr auto operator()(concepts::Simd auto const& v) const { return v * v; }
};
struct SquareScalar
{
    constexpr auto operator()(int const& v) const -> float { return static_cast<float>(v * v); }
};

onHost::transform(queue, out, SquareSimd{}, in);                 // default executor
onHost::transform(queue, exec::cpuSerial, out, SquareSimd{}, in); // explicit executor
onHost::transform(queue, out, ScalarFunc{SquareScalar{}}, in);

// stencil functor receives SimdPtr; pass interior subviews for halo safety
struct SumNeighbors
{
    constexpr auto operator()(concepts::SimdPtr auto const& in) const
    {
        using ResultType = ALPAKA_TYPEOF(in.load());
        using Idx = typename ALPAKA_TYPEOF(in)::IdxType;
        ResultType result = ResultType::fill(0);
        result += in[Idx{-1, 0}].load();
        result += in[Idx{0, 1}].load();
        result += in[Idx{1, 0}].load();
        result += in[Idx{0, -1}].load();
        return result;
    }
};
onHost::transform(
    queue,
    exec::cpuSerial,
    outputBuffer.getView().getSubView(Vec{1, 1}, Vec{size - 2, size - 2}),
    StencilFunc{SumNeighbors{}},
    inputBuffer.getView().getSubView(Vec{1, 1}, Vec{size - 2, size - 2}));

// iota, reduce, transformReduce, concurrent, inclusiveScan
onHost::iota<int>(queue, 10, buffer);
onHost::reduce(queue, 0, resultBuffer, std::plus{}, inputBuffer);
onHost::transformReduce(queue, 0, resultBuffer, std::plus{}, MultiplyValues{}, input1, input2);
// reduceOp must be std::plus, a custom functor accepting scalar and Simd
// operands with an ADL alpakaAtomicInvoke overload, or ScalarFunc{a scalar-only
// functor} (the ADL overload is written for the inner functor type). The
// transform functor may be a Simd functor or ScalarFunc{a scalar-only functor}.

// Custom associative reduction functor with ADL atomic invoke:
namespace user
{
    struct Sum
    {
        constexpr auto operator()(auto const& a, auto const& b) const
        {
            return a + b;
        }
    };

    constexpr void alpakaAtomicInvoke(
        user::Sum,
        alpaka::onAcc::concepts::Acc auto const& acc,
        auto* inOut,
        auto&&... args)
    {
        alpaka::onAcc::atomicAdd(acc, inOut, ALPAKA_FORWARD(args)...);
    }
}
// onHost::reduce(queue, 0, resultBuffer, user::Sum{}, inputBuffer);
onHost::concurrent<int>(queue, exec::cpuSerial, extents, MultiOutput{}, bufferA, bufferB, bufferC);
auto tmp = onHost::alloc<std::byte>(device, onHost::getScanBufferSize<int>(inputBuffer.getExtents()));
onHost::inclusiveScan(queue, exec::cpuSerial, tmp, outputBuffer, inputBuffer);
```

The `concurrent` functor receives `concepts::SimdPtr` arguments and writes
through them (`a = a.load() + b.load();`). `inclusiveScan` has an overload
without scratch storage: `onHost::inclusiveScan(queue, exec, out, in)`, and
the scratch-buffer form above; in-place scan is
`onHost::inclusiveScanInPlace(queue, exec, buffer)`, with scratch form
`onHost::inclusiveScanInPlace(queue, exec, tmpBuffer, buffer)`. Every scan
overload requires an explicit executor argument (there is no executor-less
scan overload). `fill`, `memcpy`, and `memset` do not take an executor
argument.

## Kernel function symbol and vendor interop

```cpp
namespace tutorial
{
    ALPAKA_FN_SYMBOL(VectorAdd);

    constexpr void alpakaFnDispatch(
        VectorAdd,
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto out,
        concepts::IDataSource auto const& lhs,
        concepts::IDataSource auto const& rhs)
    {
        for(auto [i] : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{out.getExtents()}))
            out[i] = lhs[i] + rhs[i];
    }
}

queue.enqueue(frameSpec, KernelBundle{tutorial::VectorAdd{}, out, lhs, rhs});
// or: tutorial::VectorAdd::call(queue, ...); for host functions
```

A host-side specialization uses the exact pattern from
`docs/snippets/example/200_vendorInterop.cpp` (the generic overload is the
portable fallback; the `Spec<api::Host, deviceKind::Cpu>` overload is optional
interop):

```cpp
#include <algorithm>

namespace affine
{
    ALPAKA_FN_SYMBOL(AffineTransform);

    struct AffineScalar
    {
        float scale;
        float shift;

        constexpr auto operator()(float const& value) const -> float
        {
            return scale * value + shift;
        }
    };

    // Generic fallback: callable on host and device.
    template<typename T_Queue, concepts::IMdSpan T_Output, concepts::IDataSource T_Input>
    constexpr void alpakaFnDispatch(
        AffineTransform,
        T_Queue&& queue,
        T_Output&& output,
        float scale,
        float shift,
        T_Input&& input)
    {
        onHost::transform(
            ALPAKA_FORWARD(queue),
            ALPAKA_FORWARD(output),
            ScalarFunc{AffineScalar{scale, shift}},
            ALPAKA_FORWARD(input));
    }

    // Host-CPU specialization using a native queue task. It is restricted to
    // 1D memory-backed spans because it accesses .data() and calls contiguous
    // std::transform. Multidimensional inputs and generators use the generic
    // fallback overload through normal overload resolution.
    template<typename T_Queue, concepts::IMdSpan T_Output, concepts::IMdSpan T_Input>
    constexpr void alpakaFnDispatch(
        AffineTransform::Spec<api::Host, deviceKind::Cpu>,
        T_Queue&& queue,
        T_Output&& output,
        float scale,
        float shift,
        T_Input&& input)
        requires(concepts::Dim<ALPAKA_TYPEOF(input), 1u> && concepts::Dim<ALPAKA_TYPEOF(output), 1u>)
    {
        auto outPtr = output.data();
        auto inPtr = input.data();
        auto count = output.getExtents().x();
        ALPAKA_ASSERT_ACC(input.getExtents().x() >= count);
        queue.enqueueNativeFn(
            [=](auto /*nativeQueue*/)
            {
                std::transform(inPtr, inPtr + count, outPtr, AffineScalar{scale, shift});
            });
    }
}
```

Use a named constrained template parameter such as
`template<typename T_Queue, concepts::IMdSpan T_Output, concepts::IDataSource T_Input>`
when arguments are forwarded or their types must be named. There is no public
`onHost::concepts::Queue`; do not invent one. To enqueue native code inside a
queue order, use `queue.enqueueNativeFn([=](auto nativeQueue) { ... });`.
The native specialization uses `.data()` and contiguous `std::transform`, so
constrain it to one-dimensional `IMdSpan` outputs/inputs; generators and
multidimensional views must fall back to the generic transform overload.
`queue.enqueueNativeFn` callbacks return `void` on host, CUDA, and HIP; on
oneAPI/SYCL the callback must return the last `sycl::event` from the native
calls (a void callback fails to compile). Keep oneAPI native work in a
backend-specific specialization that returns that event.


## Feature recipes added from repository scan

```cpp
// Device-global memory (host example; CUDA/HIP need -rdc=true for device link).
ALPAKA_DEVICE_GLOBAL_EXTERN(, uint32_t, globalScalar);
ALPAKA_DEVICE_GLOBAL(, uint32_t, globalScalar, 43u);
ALPAKA_DEVICE_GLOBAL(, uint32_t[2][3], global2D, {{9u, 5u}, {6u, 11u, 45u}});
// In a kernel: globalScalar.get(); global2D.get()[Vec{1u, 2u}];
// Host copy (accepts raw host pointer/container, unlike regular buffer memcpy):
// onHost::memcpy(queue, globalScalar, &hostValue);
// onHost::memcpy(queue, &hostValue, globalScalar);

// Boundary/halo iteration.
struct BoundaryKernel
{
    constexpr void operator()(
        onAcc::concepts::Acc auto const& acc,
        concepts::IMdSpan auto const& view,
        concepts::IMdSpan auto target,
        concepts::BoundaryDirection auto const& bd) const
    {
        for(auto idx : onAcc::makeIdxMap(acc, onAcc::worker::threadsInGrid, IdxRange{view.getExtents()}, bd))
            target[idx] = view[idx];
    }
};
// constexpr auto directions = makeBoundaryDirIterator<2u>(); // or (halo), (view), (lower, upper)
// auto core = makeCoreBoundaryDirection<2u>(); // or (halo), (lower, upper)
// auto boundarySlice = view.getSubView(bd);

// SIMD masks, conditional select, reductions.
Simd<double, 8> a{1, 2, 3, 4, 5, 6, 7, 8};
Simd<double, 8> b{8, 7, 6, 5, 4, 3, 2, 1};
auto mask = a > b;
auto ref = makeSimdMask<double>(false, false, false, false, true, true, true, true);
bool same = (mask == ref).reduce(std::logical_and{});
where(mask, a) = b;          // also +=, -=, *=, /=
double sum = a.sum();
double product = a.product();

// Direct launch without KernelBundle and compile-time CVec extents.
queue.enqueue(frameSpec, MyKernel{}, outBuffer, inputBuffer);
constexpr auto cExtents = fillCVec<uint32_t, 2u, 4u>();
auto frameSpecCVec = onHost::FrameSpec{Vec{1u, 1u}, cExtents, exec};
// in kernel: acc.getExtentsOf(onAcc::origin::block, onAcc::unit::threads) is CVec.

// Explicit pitched/aligned view and non-owning span.
auto pitches = alpaka::calculatePitchesFromExtents<float>(Vec{4u, 8u});
auto padded = makeView<float, Alignment<16>>(api::host, ptr, Vec{4u, 8u}, pitches);
auto md = buffer.getMdSpan();
auto constView = buffer.getConstView();
auto deferred = onHost::allocDeferred<float>(queue, Vec{4u, 8u});
deferred.keepAlive(queue);

// Host-side N-D iteration for validation/reference loops.
meta::ndLoopIncIdx(extents, [&](auto idx) { result[idx] = reference(idx); });
```
