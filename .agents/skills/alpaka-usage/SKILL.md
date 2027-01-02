---
name: alpaka-usage
description: Use when writing, modifying, building, or debugging C++ application code that uses the alpaka accelerator library (dev_v3.x / alpaka 3 API), including device and queue selection, buffers and views, kernels, shared memory, atomics, synchronization, host algorithms, SIMD, random numbers, and CMake integration. Do not use when editing the alpaka library source itself; use the alpaka-development skill for that.
---

# Using alpaka

This skill covers the public API of alpaka `dev_v3.x` (alpaka 3). The library is
header-only C++20. Include `<alpaka/alpaka.hpp>` and link the CMake target
`alpaka::alpaka`.

## 1. Hard rules

- Alpaka exists to write heterogeneous code once. Write one portable kernel
  and host flow that works for every enabled backend. All functionality must
  work on every supported API (`api::host`, CUDA, HIP, oneAPI) and device kind;
  do not design or rely on features that work only with CUDA, HIP, or oneAPI.
  In principle every computation can be expressed with the alpaka API, so
  avoid backend-specific kernel implementations: do not write
  CUDA/HIP/SYCL/CPU-specific kernel bodies, do not guard kernel bodies with
  `ALPAKA_LANG_*`, and do not create per-API `alpakaFnDispatch` kernel
  specializations. Tuning belongs in the host-side launch configuration (the
  `FrameSpec`/executor heuristic), not in a second kernel implementation.
  Section 9 documents the small set of native-interaction interfaces for
  mixing native CUDA/HIP/oneAPI code with alpaka when truly needed; some of
  those interfaces do not work with the host API and are not the default way
  to write a kernel or a general feature.
- Host code is in `alpaka::onHost::*`. Kernel code is in `alpaka::onAcc::*` or
  in `alpaka::*` helpers usable in both domains. Never call `onHost` functions
  from a kernel. The namespace tells you where an object or function is
  usable; the tutorial terms chapter describes this contract.
- Never flatten multidimensional data into linear pointer arithmetic or pass
  raw pointers into kernels. Keep multidimensional extents and row pitches and
  index with `Vec`/`CVec`, `View`/`MdSpan`, or multidimensional `makeIdxMap`.
  Flattening ignores row pitches and is often slower; raw pointers also lose
  the compile-time alignment carried by views. Passing a lifetime-managed
  `SharedBuffer` directly as a kernel argument is enough: `KernelBundle`
  converts it to a `View` automatically via `makeAccessibleOnAcc`, so do not
  call `.getView()` just to pass a buffer to a kernel. Use `getView()`/
  `getSubView()` when you need an explicit slice or reusable view.
- Alpaka interfaces use concept-constrained abbreviated templates such as
  `concepts::IMdSpan auto out`, `concepts::IDataSource auto const& in`, and
  `onAcc::concepts::Acc auto const& acc`. The template type is deduced from
  the argument, so you normally do not spell out template arguments for
  buffers or views. Explicit template arguments are used where the caller
  chooses a value or type, for example `onHost::alloc<float>(...)`,
  `onHost::iota<int>(...)`, `CVec<uint32_t, 4>`, or a function templated on a
  user-selected constant such as `foo<32>()`. The public concepts used in
  signatures include `concepts::IMdSpan`, `concepts::IDataSource`,
  `concepts::Vector`, `concepts::CVector`, `concepts::Simd`, `concepts::SimdPtr`,
  `onAcc::concepts::Acc`, and `onHost::concepts::Device`; there is no public
  `onHost::concepts::Queue`, so generic queue parameters in forwarded helpers
  use a named template parameter as shown in `references/api-recipes.md`.
- Prefer `constexpr` for functions callable on the accelerator, including
  kernel `operator()` bodies, helpers they call, and algorithm functors.
  Supported compilers treat `constexpr` functions as host-device callable
  automatically, so use `constexpr` instead of `ALPAKA_FN_ACC` or
  `ALPAKA_FN_HOST_ACC`. Explicit `ALPAKA_FN_HOST_ACC` is rarely required for
  non-constexpr declarations or backend primitive wrappers, but some
  `constexpr` signatures still need it under CUDA (for example
  `MakeIter::Op::operator()` in `include/alpaka/onAcc/internal/MakeIter.hpp`,
  and see the note in `include/alpaka/onAcc/interface.hpp`). Keep `constexpr`
  as the default, and add `ALPAKA_FN_HOST_ACC` when CUDA reports a host/device
  mismatch for a `constexpr` signature; do not remove an existing attribute in
  that case. `ALPAKA_FN_ACC` remains supported in existing code, but do not add
  these attributes where `constexpr` works.
  Do not mark host-only runtime functions `constexpr`: device selectors,
  devices, queues, events, buffers, and host algorithms are not literal types.
  Host-only helpers use a normal function or `ALPAKA_FN_HOST`.
- A kernel is a function object whose `operator()` is `const`, returns `void`,
  takes `onAcc::concepts::Acc auto const& acc` as its first parameter, and is
  trivially copyable. Kernel arguments are passed by value and must be
  trivially copyable; pass buffers/views as handles, never raw host pointers or
  references.
- A buffer is not initialized. Copy inputs to the device before launch and copy
  results back before reading them. Wait for a non-blocking queue before
  touching host data that queued operations write.
- Use `onAcc::makeIdxMap` inside kernels. Do not hard-code thread/block counts
  or assume a fixed number of threads per block; sequential executors run one
  thread per block.
- Keep `using namespace alpaka;` out of global namespace in headers. In a
  single `.cpp` example either wrap the kernel and using directive in a named
  namespace or qualify names with `alpaka::`. A `using namespace alpaka;`
  inside `main()` does not apply to kernel functors defined at global scope.
  The snippets below assume a using directive is active in the enclosing
  namespace; if you define a kernel at global scope in a file whose only using
  directive is inside `main()`, write `alpaka::onAcc::...`,
  `alpaka::concepts::...`, `alpaka::onHost::...`, and `alpaka::Vec`/`CVec`
  explicitly.
- Compile as C++20. Prefer CMake integration over hand-written compile flags.

## 2. Minimal complete program

```cpp
#include <alpaka/alpaka.hpp>

#include <cstdint>
#include <functional>
#include <iostream>

int main()
{
    using namespace alpaka;

    auto device = onHost::makeDeviceSelector(api::host, deviceKind::cpu).makeDevice(0);
    auto queue = device.makeQueue();

    uint32_t const n = 128u;
    auto lhs = onHost::alloc<double>(device, n);
    auto rhs = onHost::allocLike(device, lhs);
    auto result = onHost::allocUnified<double>(device, 1u);

    onHost::iota(queue, 1.0, lhs);
    onHost::fill(queue, rhs, 42.0);
    onHost::transformReduce(queue, 0.0, result, std::plus{}, std::multiplies{}, lhs, rhs);
    onHost::wait(queue);

    std::cout << "Result=" << result[0] << '\n';
}
```

## 3. Devices, executors, queues, events

- Device specification: `onHost::DeviceSpec{api::host, deviceKind::cpu}`; APIs
  are `api::host`, `api::cuda`, `api::hip`, `api::oneApi`; device kinds are
  `deviceKind::cpu`, `deviceKind::numaCpu`, `deviceKind::nvidiaGpu`,
  `deviceKind::amdGpu`, `deviceKind::intelGpu`.
- Select with `auto selector = onHost::makeDeviceSelector(spec);`, or the
  shorthand `auto selector = api::host + deviceKind::cpu;`, or
  `onHost::DeviceSelector{spec}`. `api::host + deviceKind::cpu` already
  returns a `DeviceSelector`; do not pass it to `makeDeviceSelector`. The
  function form takes `(api, deviceKind)` or a `DeviceSpec`.
  `selector.makeDevice(index)` is non-const, so declare the selector as
  `auto selector`, not `auto const selector`. `device.makeQueue()` and
  `device.makeEvent()` are also non-const; helpers that create queues/events
  should take the device by value (`onHost::concepts::Device auto device`;
  handles are shallow copies) or by non-const reference, not as
  `Device auto const&`. Check `selector.getDeviceCount()` or
  `selector.isAvailable()` before `selector.makeDevice(index)`; do not call
  `makeDevice` when the count is zero. `selector.getDeviceProperties(i)` works
  without creating a device; its fields include `warpSize`,
  `multiProcessorCount`, and the `getName()` method.
  `device.getDeviceProperties()` returns the properties of that device.
  `onHost::makeHostDevice()` is a shortcut for host CPU device 0.
- Executors are tags: `exec::cpuSerial`, `exec::cpuOmpBlocks`,
  `exec::cpuTbbBlocks`, `exec::gpuCuda`, `exec::gpuHip`, `exec::oneApi`,
  `exec::anyExecutor` (pick a suitable enabled executor). `exec::anyExecutor`
  and `exec::enabledExecutors` are values/lists, not a device.
- Iterate over available backends with `onHost::enabledApis`,
  `onHost::enabledDeviceSpecs`, `onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors)`,
  `onHost::getDeviceSpecsFor(onHost::enabledApis)`, or
  `onHost::executeForEach(lambda, list)` (the lambda must return `int`:
  `EXIT_SUCCESS` or `EXIT_FAILURE`). Use `onHost::executeForEachIfHasDevice`
  when the callback takes a device specification and should be skipped when no
  device exists.
- `auto queue = device.makeQueue();` defaults to `queueKind::nonBlocking`.
  Use `device.makeQueue(queueKind::blocking)` for a blocking queue. Enable
  timing with `device.makeQueue(queueKind::nonBlocking, timing::enabled)` and
  time with `device.makeEvent(timing::enabled)` plus
  `onHost::getElapsedTime(start, end)`.
- Host tasks: `queue.enqueueHostFn(fn)` runs as an in-order host task and is
  synchronized by `onHost::wait(queue)`. `queue.enqueueHostFnDeferred(fn)`
  submits an asynchronous host callback: it starts after preceding queue work
  but may run concurrently with later queue tasks, and it is NOT synchronized
  by `onHost::wait(queue)`. Capture deferred-task inputs by value and manage
  completion and object lifetime separately (for example with your own
  atomic/condition variable or event); do not capture the queue itself or a
  view whose destructor may block, which can deadlock. Synchronize ordinary
  queue work with `onHost::wait(queue)`; a queue is a handle and its
  destruction waits for its queued work.
- Events: `auto event = device.makeEvent();`, `queue.enqueue(event);`,
  `queue1.waitFor(event);`, `event.isComplete()`, `onHost::wait(event)`.
  A timing-enabled event can only be enqueued on a timing-enabled queue.
- Handles and diagnostics: `queue.getDevice()`, `queue.isEmpty()`,
  `queue.getQueueKind()`, and `device.getNativeHandle()`/`event.getNativeHandle()`
  are public accessors; `onHost::wait(device)`/`device.wait()` waits for the
  device's queues. `alpaka::getApi(obj)` returns the API tag of a device/queue/
  view/buffer; `onHost::getName(objOrTag)` and `onHost::getStaticName(tag)`
  print runtime/compile-time names for API, device-kind, and executor tags;
  `onHost::demangledName<T>()`/`onHost::demangledName(obj)` prints C++ type
  names. API/device-kind/queue-kind tags are not directly streamable; convert
  them with `onHost::getName(tag)`/`getStaticName(tag)` before printing.

## 4. Memory, buffers, views

- Data-storage hierarchy: `IDataSource` (readable, can be a generator) ->
  `IMdSpan` (read/write pointer, no lifetime ownership) -> `IView` (adds API
  information) -> `IBuffer` (owns/tracks lifetime). Buffers are handles;
  copying a buffer handle is shallow, use `onHost::memcpy` for data copies.
- Allocate:
  - `onHost::alloc<T>(device, extents)` device buffer.
  - `onHost::allocHost<T>(extents)` host buffer.
  - `onHost::allocLike(device, source)` same value type and extents, not a
    data copy; `onHost::allocHostLike(source)` host variant.
  - `onHost::allocMapped<T>(device, extents)` host memory device-accessible;
    `onHost::allocUnified<T>(device, extents)` unified memory;
    `onHost::allocDeferred<T>(queue, extents)` cached temporary allocation
    valid after the queue processes the allocation.
- Extents can be a scalar for 1D (`size_t`, `uint32_t`) or a vector
  (`Vec{2u, 3u}` / `CVec<...>`). Allocation, copy, and fill functions accept
  scalar or vector extents, but raw-pointer `makeView(api, ptr, extents)`
  requires a vector extent even for 1D (`makeView(api::host, ptr, Vec{4u})`);
  `makeView(api::host, ptr, 4u)` does not compile. For 2D and higher the index
  type is the vector value type. Every extent must be `>= 1`.
- Views: `makeView(hostVector)`, `makeView(hostArray)`,
  `makeView(api::host, ptr, vecExtents)` (or another API), `buffer.getView()`,
  `buffer.getSubView(offset, extents)`, `view.getSubView(offset, extents)`.
  Views do not own memory; keep the source alive. Offset/extent index types
  must be losslessly compatible with the storage's extents type: a view over
  `std::vector`/`std::array` uses `size_t` extents, so call `getSubView` and
  partial `memcpy`/`memset` with `size_t` values or `Vec<size_t>`, while a
  buffer allocated from `Vec{2u, 3u}` uses `uint32_t`. Check `getExtents()`'s
  value type when unsure; mixing `Vec{2u}` with a `std::vector` view fails to
  compile.
- Query and access: `buffer.getExtents()`, `onHost::getExtents(x)`,
  `onHost::data(buffer)` or `buffer.data()`, `onHost::getPitches(buffer)`,
  `alpaka::getAlignment(x)`, and `buffer[idx]`. A 1D element access takes a
  scalar or `Vec{idx}`; a multidimensional access takes a matching vector
  index (for example `out[Vec{y, x}]`). Iterate over buffer elements with
  range-for where the element type is a scalar view.
- Never flatten multidimensional storage to a linear pointer in kernel code
  or pass raw pointers as kernel arguments: flattening ignores row pitches and
  loses compile-time alignment information, and is often slower. Pass
  `View`/`MdSpan` handles (or owning `SharedBuffer` handles directly) and keep
  multidimensional indexing with `Vec` or `makeIdxMap`. `SharedBuffer`
  arguments are converted to views automatically by `KernelBundle`; calling
  `getView()` before passing a buffer to a kernel is unnecessary. Raw
  `.data()`/`onHost::data` pointers belong only at host/native/SIMD boundaries
  where a pointer is required.
- Non-owning spans and iterators: `buffer.getMdSpan()`/`view.getMdSpan()` return
  an `MdSpan` for host helpers and kernel arguments; `view.getConstView()` makes
  an explicit read-only view. Views/MdSpan are trivially copyable handles;
  `begin()`/`end()`/`cbegin()`/`cend()` and range-for iterate elements in
  linearize order (last dimension fastest), and a const view yields const
  element references. `SharedBuffer` is the concrete owning buffer type
  (usable with CTAD, e.g. `onHost::SharedBuffer buf = onHost::alloc<T>(...)`);
  `keepAlive(queue)` extends a buffer's lifetime until queued work finishes,
  `getUseCount()` reports shared ownership, and `operator bool` reports a valid
  buffer. `std::span` is supported as a host data source (no API tag; wrap or
  use a view if an API tag is required).
- Alignment and pitches: views preserve compile-time alignment
  (`alpaka::Alignment<N>`, `AutoAligned`) and byte pitches. `makeView` accepts
  explicit pitches and alignment, e.g.
  `makeView(api, ptr, extents, pitches, Alignment<N>{})` or
  `makeView<T, Alignment<N>>(api, ptr, extents, ...)`; the pointer parameter
  must be a mutable `T*` for a writable view. `calculatePitchesFromExtents<T>(extents)`
  computes packed pitches.
  `Alignment<N>::get<T>()` returns the numeric byte alignment and
  `alpaka::getAlignment(x)` returns an `Alignment<N>` tag (compare with
  `ALPAKA_TYPEOF(alpaka::getAlignment(view))::get<T>() >= N`). Offset subviews
  preserve pitches, but `getSubView` resets alignment to element alignment;
  do not rely on the parent view's stronger alignment. Query the subview's
  alignment or construct a new view with explicit `Alignment<N>` when stronger
  alignment is required. Use explicit pitches for non-divisible slices instead
  of flattening.
- Device-global memory: declare globals with
  `ALPAKA_DEVICE_GLOBAL_EXTERN(attributes, dataType, name)` and define with
  `ALPAKA_DEVICE_GLOBAL(attributes, dataType, name, ...)`; access through
  `name.get()`. A `name_t` wrapper alias is generated. Attributes may be empty
  or `inline`/`static`/`const`/`constexpr` except oneAPI AMD only permits empty
  or `inline`; wrap comma-containing types in parentheses; C-array initializers
  use nested braces. A multidimensional C-array `.get()` yields an
  `MdSpanArray` indexed with `Vec`. Host and device instances are separate
  per-API storages: `name.get()` on host accesses the host instance while
  kernels access the device instance. Copy with
  `onHost::memcpy(queue, global, hostContainerOrPtr)` and the reverse; these
  device-global overloads accept raw host pointers, unlike ordinary buffer/
  view copies. `fill`/`memset` do not support device globals. CUDA/HIP require
  relocatable device code (`-rdc=true`) for device-global symbols.
- Memory operations on a queue support buffers and views:
  `onHost::memcpy(queue, dst, src)` and
  `onHost::memcpy(queue, dst, src, extents)` (partial copy),
  `onHost::memset(queue, dst, byteValue)` and
  `onHost::memset(queue, dst, byteValue, extents)` (byte fill),
  `onHost::fill(queue, dst, value)` (element fill). `memcpy`/`memset`/`fill`
  expect data-storage objects (buffers, views, STL containers); to copy
  to/from a raw pointer, first create a non-owning view with
  `makeView(api::host, ptr, extents)` instead of passing the pointer directly.
  When no explicit extent is passed, `memcpy`/`memset` operate on the
  destination's extents; to copy a smaller source slice into a larger
  destination, either pass explicit extents matching the source or use a
  destination subview with matching extents. Source and destination data
  storages must have compatible dimensionality for a copy: a 2D subview is a
  2D data source even when both extents are 1, and `std::vector`/`std::array`
  are always 1D, so a 2D buffer or subview cannot be copied directly
  from/to them. For a single element in a host-accessible buffer write it
  directly, or create a matching-shape host buffer/view and copy with an
  extent; for multidimensional host data allocate `onHost::allocHost<T>(extents)`
  with the same vector extents or use `mapToND` on a 1D host container when
  copying element by element. STL vectors and arrays are
  modeled as host data sources and may be passed directly to `memcpy` for 1D
  buffers; wrap
  them with `makeView` when an explicit view is needed or when passing them to
  a kernel or algorithm. `memcpy`, `memset`, and `fill` do not take an executor
  argument; only host algorithms (`transform`, `iota`, `reduce`,
  `transformReduce`, `concurrent`, `scan`) and kernel launches do.
- Lifetime rules: a buffer may be destroyed while queued work uses it only
  after `buffer.destructorWaitFor(queue)` or after `onHost::wait(queue)`. For
  asynchronous copies keep the source host container alive until
  synchronization. Do not use a deferred buffer before its allocation task has
  executed.

## 5. Vectors and indexing

- `Vec{...}` is a runtime vector; `CVec<T, ...>{}` is compile-time valued and
  required where extents must be compile-time constants (static shared memory).
  Dimension order is C/C++ row-major: `Vec{z, y, x}` with `x` fastest. Access
  via `[0]` (slowest) or `.z()`, `.y()`, `.x()`, and destructure with
  `auto [z, y, x] = v;`. `dim()`, `product()`, `sum()`, `fill(value)`,
  `rAssign()` are available.
- Convert linear and multidimensional indices with
  `linearize(extents, idx)` and `mapToND(extents, linearIdx)`. Use
  `IdxRange{extents}`, `IdxRange{begin, end}`, or
  `IdxRange{begin, end, step}` to describe iteration ranges. `IdxRange` lives
  in `alpaka::` (the same namespace as `Vec`, `CVec`, `KernelBundle`,
  `FrameSpec`, and `ThreadSpec`), not in `alpaka::onAcc::`; write
  `alpaka::IdxRange` or rely on a `using namespace alpaka;` directive in the
  kernel's enclosing namespace.
- `divCeil(a, b)` and `divExZero(a, b)` divide vectors/scalars; `pCast<T>(v)`
  casts all components. Generic code should use
  `concepts::Vector auto`, `concepts::CVector auto`, and
  `std::integral auto` rather than hard-coded vector types.
- `Simd<T, N>` is for aligned vector data in user code; `Vec` is for indices
  and extents. Actions on `Simd` values use the same arithmetic operators.

- Additional vector helpers: `Vec` provides `eraseBack()`, `rshrink<N>()`,
  `rshrink<N>(offset)`, `remove<I>()`, `assign<N>(value)`, `rAssign<N>(value)`,
  and `assign(CVec<indices>, Vec)` for compile-time shape manipulation.
  Ordering comparisons (`<`, `<=`, `>`, `>=`) are element-wise and return a
  bool `Vec` reducible with `.reduce(std::logical_and{})`/`.logical_or{}`;
  equality (`==`) returns a single `bool`. Scalar-versus-Vec comparisons are
  allowed. `pCast<T>(v)` performs a shape-preserving cast;
  `lpCast<T>(v)` is the losslessly-convertible cast. `iotaCVec<T, dim>()` and
  `fillCVec<T, dim, value>()` build compile-time `CVec`s. `ALPAKA_TYPEOF(x)`
  deduces a value's type; `GetValueType_t<ALPAKA_TYPEOF(x)>` recovers its
  scalar element type, and `ALPAKA_TYPEOF(x)::value_type`/`::dim()` are
  available on vector types.
- `Simd<T, N>` supports CTAD/list construction (`Simd{1,2,3,4}`), `.width()`,
  named lane accessors (`x/y/z/w`, `r/g/b/a`, `s0...`), lane indexing (`v[i]`;
  lane proxy references may need unary `+` for value conversion), reductions
  (`.sum()`, `.product()`, `.reduce(fn)`), and pack concatenation/repetition
  construction (`Simd{pack, pack, ...}`). Simd lane order starts at `x == 0`,
  opposite to `Vec` where `x` is the last dimension. `Simd` alignment is
  width/type-dependent (can exceed `alignof(T)`), and Simd values are not
  guaranteed to be portable `constexpr`; use views/alignment for aligned
  memory. Comparisons yield a `SimdMask`; construct masks with
  `makeSimdMask<T>(bool...)`, reduce them with `.reduce(std::logical_and{})`,
  and conditionally assign with `where(mask, simd) = rhs` (also `+=`, `-=`,
  `*=`, `/=`). `SimdMask` is a public concept (`concepts::SimdMask`).

## 6. Kernels and launch

```cpp
struct AddKernel
{
    constexpr void operator()(
        alpaka::onAcc::concepts::Acc auto const& acc,
        alpaka::concepts::IMdSpan auto out,
        alpaka::concepts::IDataSource auto const& lhs,
        alpaka::concepts::IDataSource auto const& rhs) const
    {
        ALPAKA_ASSERT_ACC(out.getExtents() == lhs.getExtents());
        for(auto [i] : alpaka::onAcc::makeIdxMap(
                acc,
                alpaka::onAcc::worker::threadsInGrid,
                alpaka::IdxRange{out.getExtents()}))
            out[i] = lhs[i] + rhs[i];
    }
};

// in host code (using namespace alpaka; active)
auto frameSpec = onHost::getFrameSpec(device, exec::anyExecutor, extents);
queue.enqueue(frameSpec, KernelBundle{AddKernel{}, outBuffer, lhsBuffer, rhsBuffer});
onHost::wait(queue);
```

- Inputs should take `concepts::IDataSource auto const&` (or
  `IMdSpan auto const&` when writable access is not needed). Writable outputs
  take `concepts::IMdSpan auto` by value. The storage concepts accept an
  optional element type, e.g. `concepts::IMdSpan<float>` or
  `concepts::IDataSource<int>`; `concepts::IView` is the readable/writable
  view concept. Use `concepts::Dim<Type, N>` or `requires` clauses to enforce
  dimensionality and `ALPAKA_ASSERT_ACC` for runtime kernel assertions.
- The value yielded by `onAcc::makeIdxMap` is an index value with the range
  dimensionality. Use `for(auto idx : ...)` in generic/multidimensional code,
  or bind all components (`auto [z, y, x]` for 3D). A single-name structured
  binding such as `for(auto [idx] : ...)` only works for a 1D range; it fails
  for 2D/multidimensional ranges.
- `KernelBundle{kernel, args...}` binds the functor and its arguments and
  applies `onHost::makeAccessibleOnAcc` to each argument; a `SharedBuffer`
  argument is converted to a `View` automatically, so passing it directly is
  correct and `.getView()` is not required. The accelerator is supplied by the
  runtime and is not listed in the bundle. `queue.enqueue(frameSpec, Kernel{},
  args...)` is also valid: the enqueue overload wraps trailing arguments into
  a `KernelBundle` automatically. Trivially copyable argument and kernel types
  need no opt-in. For an eligible exception where copying is equivalent to
  `memcpy` and any destructor has no side effects, specialize the class
  template in `namespace alpaka::trait`, for example
  `template<> struct IsKernelArgumentTriviallyCopyable<MyType> : std::true_type {};`
  (analogously `IsKernelTriviallyCopyable<MyFunctor>` for kernel functors).
- Always prefer `FrameSpec` for kernel launches, including reductions,
  shared-memory kernels, and benchmarks. `onHost::getFrameSpec(device,
  executor, extents)` returns a `FrameSpec` suited to `makeIdxMap`; manual
  shapes are `onHost::FrameSpec{numFrames, frameExtents, executor}` where
  `numFrames` and `frameExtents` are vectors/scalars (use `CVec` when
  compile-time shape is needed). A frame can hold multiple elements: GPU
  executors map frames to hardware threads, while CPU executors loop over
  multiple frame elements on a worker instead of requiring one physical thread
  per element. Keep kernels expressed with `makeIdxMap` so this loop works and
  never assume one frame element equals one physical thread.
- `onHost::concepts::FrameSpec` constrains FrameSpec arguments;
  `frameSpec.getNumFrames()` and `frameSpec.getFrameExtents()` return the
  logical frame shape, and `getFrameSpec` accepts `concepts::VectorOrScalar`
  extents. Use these queries in host heuristics/scratch sizing rather than
  assuming physical block/thread counts.
- `onHost::ThreadSpec{numBlocks, numThreadsPerBlock, executor}` is a very
  specific escape hatch only for kernels that truly require exact control of
  physical threads and blocks (for example a kernel intentionally using raw
  `acc[layer::block].idx()`/`acc[layer::thread].idx()` and exact thread
  counts). Do not use `ThreadSpec` for ordinary kernels, reductions, shared
  memory, benchmarks, or portable tuning; use `FrameSpec`. If `ThreadSpec` is
  truly required, check `isSeqExecutor(exec)` before assuming more than one
  thread per block: sequential executors such as `exec::cpuSerial` require
  `numThreadsPerBlock == 1` and throw (`Thread block extent must be 1`)
  otherwise. Kernels must remain correct for any thread count.
- `FrameSpec` describes logical frames and does not guarantee that the derived
  physical thread/block count or block indices match `numFrames` or
  `frameExtents`. Do not derive work indices from raw
  `acc[layer::block].idx()`/`acc[layer::thread].idx()` or from the number of
  launched blocks when using `FrameSpec`; iterate with `makeIdxMap` instead.
  Only use raw physical block/thread indices in the rare `ThreadSpec` kernel
  that explicitly needs exact physical thread control.
- The kernel body must be identical for all backends. When performance tuning
  is needed, keep the kernel generic and choose a `FrameSpec` in a host-side
  helper from device properties and the device kind, for
  example `device.getDeviceProperties()` (`warpSize`, `multiProcessorCount`,
  `maxThreadsPerBlock`, `sharedMemPerBlockBytes`),
  `getNumElemPerThread<T>(device_or_queue)`, `getArchSimdWidth<T>(...)`, and
  `getCachelineSize(api, deviceKind)`. A portable tuning pattern keeps one
  generic `SimdAlgo` kernel for every backend and selects blocks/threads in a
  host helper from `DeviceProperties`. A device-kind branch in a host
  heuristic is allowed; a separate kernel for CUDA or CPU is not the default
  and needs a portable fallback plus a concrete reason.
- Worker groups for `onAcc::makeIdxMap`: `onAcc::worker::threadsInGrid`,
  `onAcc::worker::linearThreadsInGrid`, `onAcc::worker::blocksInGrid`,
  `onAcc::worker::linearBlocksInGrid`, `onAcc::worker::threadsInBlock`,
  `onAcc::worker::linearThreadsInBlock`, `onAcc::worker::linearWarpsInGrid`,
  `onAcc::worker::linearWarpsInBlock`, `onAcc::worker::linearThreadsInWarp`.
  Traversal defaults to `traverse::flat` (or tiled for 1D ranges); pass
  `onAcc::traverse::tiled` explicitly when reusing a fixed thread/data mapping.
  `makeIdxMap` also accepts a layout policy (`onAcc::layout::Optimized` default,
  or `onAcc::layout::Contiguous`/`Strided`), supports CVec dimension selection
  on the resulting index container (e.g. `idxMap[CVec<uint32_t, 0u>{}]`), and
  accepts a runtime `onAcc::WorkerGroup{offsetVec, countVec}` as the worker to
  partition a range over a chosen group. `onAcc::worker::thread` maps the whole
  range per thread. `onAcc::range::threadsInBlock` and similar lazy ranges
  describe the current worker extent; `range.getIdxRange(acc).distance()` gives
  its length.
- `IdxRange` accepts `{extents}`, `{begin, end}`, and `{begin, end, stride}`
  (stride may be per-dimension); `>> n`/`<< n` shift begin/end by an offset
  while preserving size, and `% n` scales stride. Host-side iteration of
  `IdxRange` and `meta::ndLoopIncIdx(extents, fn)` are available for N-D loops.
- Launching with a compile-time `CVec` extent preserves `CVec` inside the
  kernel: `acc.getExtentsOf(origin, unit)` and `acc[layer::thread].count()`
  return `CVec` for compile-time frames; `T_Acc::launchedWithFrameSpec()` and
  `onAcc::warp::getSize<T_Acc>()`/`ALPAKA_TYPEOF(acc)::getWarpSize()` are
  compile-time queries usable in `static_assert`.
- Raw index queries: `acc.getIdxWithin(onAcc::origin::grid, onAcc::unit::threads)`
  and `acc.getExtentsOf(...)` return `Vec` value(s) matching the accelerator
  dimensionality (use structured binding `auto [idx] = ...` or `.x()` in 1D).
  `acc[layer::thread].idx()/count()` and `acc[layer::block].idx()/count()` are
  available for explicit CUDA-like code and also return vectors, not scalars.
  `onAcc::origin::{grid, block, thread, warp}` and
  `onAcc::unit::{blocks, threads, warps}` are the tag types. Prefer
  `makeIdxMap` over manual index formulas.

## 7. In-kernel facilities

- Shared block synchronization: `onAcc::syncBlockThreads(acc);`. Synchronize
  after producers write shared data and before the next chunk overwrites it.
- Static shared memory: `auto& s = onAcc::declareSharedVar<T, uniqueId()>(acc);`
  for a scalar (store as reference) and
  `auto s = onAcc::declareSharedMdArray<T, uniqueId()>(acc, cvecExtents);` for
  an array; `uniqueId()` or `__COUNTER__` must be unique per declaration in the
  kernel. Extents must be `CVec` (compile-time). Shared memory starts
  uninitialized.
- Dynamic shared memory: `auto* p = onAcc::getDynSharedMem<T>(acc);`. Tell
  alpaka the byte count by adding a public `uint32_t dynSharedMemBytes` member
  to the kernel object, or by specializing
  `alpaka::onHost::trait::BlockDynSharedMemBytes<Kernel, ThreadSpec>` for
  argument-dependent sizes (the trait template parameter is the backend's
  converted thread specification; users still launch the kernel with a
  `FrameSpec`). The trait takes precedence over the member. The
  kernel is responsible for bounds.
- Atomics: `onAcc::atomicAdd(acc, &dst, value)` (optional scope argument, for
  example `onAcc::scope::device`), plus `atomicSub`, `atomicMin`, `atomicMax`,
  `atomicExch`, `atomicCas`, `atomicAnd`, `atomicOr`, `atomicXor`, `atomicInc`,
  `atomicDec`, and `atomicOp<operation::Add>(acc, ptr, value)`; operation tags
  live in `alpaka::operation::*`, and `atomicCas` expects
  `(compare, value)` and returns the old value. Atomic scopes are
  `scope::block` and `scope::device`; `scope::system` is rejected by a static
  assertion for atomic operations (it is available for memory fences).
- Memory fences: `onAcc::memFence(acc, onAcc::scope::device, onAcc::order::release)`
  with orders `acquire`, `release`, `acqRel`, `seqCst`, and `relaxed`; order and
  scope tags can also be passed as values/objects.
- Warp operations: `onAcc::warp::getSize(acc)` (scalar) and
  `getLaneIdx(acc)`, `shfl`, `shflDown`, `shflUp`, `shflXor`, `ballot`, `any`,
  `all`, `activemask`. Use the reported warp size, not a hard-coded 32. All
  participating lanes must call the operation together. Outside a kernel,
  query the warp size from `device.getDeviceProperties().warpSize` or
  `selector.getDeviceProperties(i).warpSize`. Map warp work with
  `onAcc::makeIdxMap(acc, onAcc::worker::linearWarpsInGrid, ...)` or
  `linearWarpsInBlock`/`linearThreadsInWarp`; do not derive per-warp output
  indices from raw `acc[layer::block].idx()` when launching with `FrameSpec`.
- Math: use `alpaka::math::*` inside and outside kernels, for example
  `math::sin`, `math::cos`, `math::tan`, `math::sincos`, `math::exp`,
  `math::log`, `math::log2`, `math::log10`, `math::sqrt`, `math::pow`,
  `math::fma`, `math::rsqrt`, `math::abs`, `math::arg`, `math::conj`,
  `math::erf`, `math::cbrt`, `math::copysign`, `math::fmod`, `math::remainder`,
  `math::round`, `math::lround`, `math::llround`, `math::trunc`, `math::atan2`,
  `math::sinh`/`cosh`/`tanh`/`asinh`/`acosh`/`atanh`, `math::min`, `math::max`,
  and constants from `alpaka::math::constants` (e.g. `constants::pi`). Math
  functions accept `concepts::Simd` operands; `alpaka::math::Complex<T>` is
  the portable complex type. `alpaka::math::*` is ADL-extensible: a free
  function in the argument's namespace (for example `abs`/`sin`/`sincos`, or
  `using std::sqrt` in that namespace) is picked up through qualified
  `alpaka::math::X(x)`. Bit intrinsics: `popcount(v)`, `ffs(v)`, `clz(v)`.
- Random numbers: construct `rand::engine::Philox4x32x10 engine(seed + threadIdxInGrid);`
  or the three-argument constructor `(seed, subsequence, offset)` per thread,
  and use distributions such as
  `rand::distribution::UniformReal{lo, hi, rand::interval::co}` (interval tags
  `co`, `oc`, `cc`, `oo`; default-constructed `UniformReal<float>` uses [0,1))
  and `rand::distribution::NormalReal<T>{mean, stdDev}`; call
  `distribution(engine)`. `rand::engine::Philox4x32x10Vector` returns a
  4-word vector per call; `rand::concepts::UniformRandomEngine` /
  `UniformVectorEngine` describe accepted engines. Never share an engine
  across threads.
- SIMD algorithm helper: `onAcc::SimdAlgo{onAcc::worker::threadsInGrid}.concurrent(acc, extents, functor, buffers...)`
  where the functor receives `(acc, SimdPtr...)` (the leading accelerator is
  optional) and uses `.load()`/assignment. The extent-less overload derives
  extents from the first buffer; `SimdPtr` supports `.width()`, `.getIdx()`
  (pack element index), `.load()`, and assignment. `SimdAlgo::transformReduce`
  (optionally with explicit SIMD width) performs an in-kernel reduction.
  For SIMD-izable structured user types, specialize `makeSimdized<T_width>(...)`
  and `alpakaSimdizedInvoke(functor, args...)` through ADL with
  `concepts::SpecializationOf<MyStruct>` constraints.
- Boundary/halo iteration: create directions with
  `makeBoundaryDirIterator<dim>()`/`(halo)`/`(lowerHalo, upperHalo)` or
  `makeBoundaryDirIterator(view)`, iterate the container
  (`BoundaryDirectionsContainer`, `.length()`), pass a direction as
  `concepts::BoundaryDirection auto const& bd` to a kernel, use
  `onAcc::makeIdxMap(acc, worker, IdxRange{extents}, bd)` to iterate only that
  boundary region, and `view.getSubView(bd)` to slice it. Interior/core
  iteration uses `makeCoreBoundaryDirection<dim>()`/`(halo)`/`(lower, upper)`.

## 8. Host-side algorithms

All algorithms run through a queue, optionally take an executor as the second
argument (the scan family always requires it), support multidimensional
buffers, and accept any `concepts::IDataSource` input, including generators
(`LinearizedIdxGenerator{extents}` is nD-indexable, exposes `getExtents()`, and
works with every algorithm, not just `transform`). Results are written through
`IMdSpan` outputs and synchronized with `onHost::wait(queue)`.

- `onHost::transform(queue, [exec,] out, functor, inputs...)` and
  `onHost::transform(queue, [exec,] out, ScalarFunc{functor}, inputs...)`.
  The default functor operates on `concepts::Simd` packs; `ScalarFunc` calls a
  scalar-only functor per lane while memory loads/stores remain vectorized
  (`math::min`-style non-SIMD functions are the typical reason). For stencil
  access use `StencilFunc{functor}`; it converts every input to a
  `concepts::SimdPtr` (supporting relative offsets such as
  `in[Vec{-1, 0}].load()` and multiple inputs). Pass interior subviews so halo
  accesses stay in bounds. Output element type may differ from input types
  (perform the conversion in the functor, e.g. `pCast<OutT>`).
- Algorithm functors may optionally take `onAcc::concepts::Acc auto const&` as
  the first parameter (in plain, `ScalarFunc`, and `StencilFunc` forms); a
  functor must not define both acc and non-acc signatures. Even with an Acc
  first parameter, a plain transform functor receives `concepts::Simd` packs;
  wrap a scalar-only functor in `ScalarFunc{...}` or accept the SIMD pack. On CUDA/HIP avoid
  generic lambdas as algorithm functors; use typed lambda parameters or named
  functor structs. Forwarded scalar-wrapper arguments may appear as reference
  wrappers; convert with unary `+` or `GetValueType_t<ALPAKA_TYPEOF(x)>` when a
  value is required.
- `onHost::iota<T>(queue, [exec,] startValue, out0, outOther...)` fills all
  outputs with the same linear sequence (fastest dimension last); `T` must be a
  fundamental type convertible to the output value type.
- `onHost::fill(queue, out, value)` and `onHost::memcpy`/`memset` as above.
- `onHost::reduce(queue, [exec,] neutralElement, out, binaryOp, in)`
  takes exactly one input and writes the result into `out[0]`; allocate `out`
  with one element. Use `transformReduce` when combining multiple inputs or
  transforming first. The
  neutral element must be the identity of `binaryOp` and match the output
  value type (for example `0` for sum; for min use
  `std::numeric_limits<T>::max()` for finite inputs or
  `+std::numeric_limits<T>::infinity()` for floating types when +inf is in the
  input domain; for max use `std::numeric_limits<T>::lowest()` for finite
  inputs or `-std::numeric_limits<T>::infinity()` when -inf is in the input
  domain). Never use `std::numeric_limits<T>::min()` as a maximum-reduction
  identity for floating point: it is the smallest positive normal value, not
  the most negative finite value.
- `onHost::transformReduce(queue, [exec,] neutralElement, out, reduceOp, transformOp, inputs...)`.
  Output value type may differ from input types when `transformOp` widens it
  (for example `pCast<double>` over `concepts::Simd` inputs).
- `onHost::concurrent<T>(queue, [exec,] extents, functor, buffers...)` where
  the functor receives `(acc, concepts::SimdPtr...)` (the leading accelerator
  is optional) and writes through them (`a = a.load() + b.load();`). Writable
  `SimdPtr` parameters must be taken by value (`concepts::SimdPtr auto out`,
  not `concepts::SimdPtr auto const&`); const propagation through spans blocks
  assignment to a `const&` output. Read-only `SimdPtr` inputs can be taken as
  `concepts::SimdPtr auto const&`. The same by-value rule applies to writable
  `IMdSpan` kernel arguments.
- Scan family (every overload requires an explicit executor argument):
  `onHost::inclusiveScan(queue, exec, out, in)` and
  `onHost::inclusiveScan(queue, exec, tmpBuffer, out, in)`;
  `onHost::inclusiveScanInPlace(queue, exec, buffer)` and
  `onHost::inclusiveScanInPlace(queue, exec, tmpBuffer, buffer)`. The exclusive
  counterparts are `onHost::exclusiveScan(queue, exec, out, in)` /
  `(queue, exec, tmpBuffer, out, in)` and
  `onHost::exclusiveScanInPlace(queue, exec, buffer)` /
  `(queue, exec, tmpBuffer, buffer)`. Scratch buffers are sized with
  `onHost::alloc<std::byte>(device, onHost::getScanBufferSize<T>(extents))`.
  There is no executor-less scan overload.
- Reduction rules for `reduce`/`transformReduce`: the reduction operation
  must be associative and commutative, and the execution order is unspecified;
  do not rely on input order. `std::plus{}` has built-in atomic support. A
  custom `reduceOp` must either handle scalar and
  `concepts::Simd` operands or be wrapped in `ScalarFunc{...}` (supported for
  reduce functors too; `ScalarFunc` unwraps to its inner functor before atomic
  dispatch, so provide the ADL overload for the inner functor type). In the
  functor's namespace define an unqualified ADL-visible
  `alpakaAtomicInvoke(MyReduceFn, onAcc::concepts::Acc auto const& acc, auto* inOut, auto&&... args)`
  (use `auto* inOut, auto&&... args`, not fixed scalar types, because the
  shared value can be a SIMD pack). An unwrapped functor that cannot accept
  SIMD packs fails. `std::multiplies{}` is fine as an element-wise transform
  functor but needs an atomic-invoke overload as a reduceOp. Complete examples
  are in `references/api-recipes.md`.

## 9. Extensible function symbols and vendor interop

The native-interaction interfaces are few and exist to mix native CUDA/HIP/oneAPI
code with alpaka. Use them only for vendor interoperability at host/library
boundaries or for a backend optimization behind a portable implementation, not
to make a general feature API-specific. A generic fallback that works on all
APIs (including `api::host`) is mandatory. Some native-interaction interfaces
do not map to the host API; document that limitation explicitly and never claim
host support for an operation that is native-only by design.

- Define a dispatched function with `ALPAKA_FN_SYMBOL(Name);` and overloads
  named `alpakaFnDispatch(Name, args...)` in the same namespace. A generic
  overload provides the portable fallback; overloads whose first argument is
  `Name::Spec<api::X, deviceKind::Y>` specialize for a backend. Call it with
  `Name::call(queue, args...)` or `Name{}(args...)`. Keep the generic overload
  complete and portable; do not leave any backend without a working fallback.
- To submit a native backend operation while preserving queue order, use
  `queue.enqueueNativeFn([=](auto nativeQueue) { ... });` (the native queue
  handle/ID is passed by alpaka). The callback returns `void` on host, CUDA,
  and HIP, but on oneAPI/SYCL it must return the last `sycl::event`; a void
  callback fails to compile there. Implement oneAPI native tasks in a backend
  specialization that returns that event. Inside a kernel, native API code must be
  guarded by `ALPAKA_LANG_CUDA`, `ALPAKA_LANG_HIP`, or `ALPAKA_LANG_SYCL` /
  `ALPAKA_LANG_ONEAPI`. Do not let unguarded native calls reach other backends.
  Native queue tasks/handles may have no meaningful host API behavior; state
  that clearly when documenting such an interface. Any backend-specific code
  must remain isolated behind a portable all-API implementation and documented
  as an intentional exception.

- Advanced symbol policies: `ALPAKA_FN_SYMBOL(Name, Fallback, Registration)`
  accepts `fn::Fallback::{toGeneric, toAlpaka, none}` and
  `fn::Registration::{none, enforced, ...}`; `fn::api::Alpaka` is the
  portable pseudo-API fallback spec. Register backend specs with
  `alpakaFnRegister(Name::Spec<api::X, deviceKind::Y>)`; use
  `Name::isRegistered(queue)`/`hasRegisteredFallback(...)` guards only exist
  for registration policies other than `Registration::none`
  (`Registration::enforced` and `Registration::alwaysTrue`); do not call them
  on the default `ALPAKA_FN_SYMBOL(Name)` with `Registration::none`. The
  simple `ALPAKA_FN_SYMBOL(Name);` + generic + `Spec<api,deviceKind>` form is
  the default and suffices for most code.
- Native handles and vendor guards: `queue.getNativeHandle()` returns the
  backend stream/handle (host returns the internal queue id) for vendor
  library calls; guard optional vendor libraries with macros such as
  `ALPAKA_HAS_CUB`/`ALPAKA_HAS_HIPCUB`. `queue.enqueueNativeFn` works for the
  host API too (its native handle is an internal id). Keep these paths behind
  portable fallbacks and documented backend availability.

## 10. Building an application

CMake (minimum 3.25) with alpaka installed or as a subdirectory:

```cmake
find_package(alpaka REQUIRED)
add_executable(myApp main.cpp)
target_link_libraries(myApp PRIVATE alpaka::alpaka)
alpaka_finalize(myApp)
```

Alternative without installation:

```cmake
add_subdirectory(<path-to-alpaka> "${CMAKE_BINARY_DIR}/alpaka")
target_link_libraries(myApp PRIVATE alpaka::alpaka)
alpaka_finalize(myApp)
```

- Enable dependencies with `-Dalpaka_DEP_OMP=ON` (default CPU host
  multithreading when OpenMP is found), `-Dalpaka_DEP_TBB=ON`,
  `-Dalpaka_DEP_CUDA=ON`, `-Dalpaka_DEP_HIP=ON`, `-Dalpaka_DEP_ONEAPI=ON`,
  and `-Dalpaka_DEP_HWLOC=ON` for `deviceKind::numaCpu`.
- Build examples/tests of the alpaka repository with
  `-Dalpaka_EXAMPLES=ON -Dalpaka_TESTS=ON`, or use a preset such as
  `cmake --preset rel-host-cpu-gcc`.
- For a direct compiler invocation use `-std=c++20 -I<alpaka>/include`. The
  library header detects OpenMP/TBB/hwloc from headers; if those headers are
  present without their link flags define `ALPAKA_DISABLE_TBB` (and provide
  hwloc linkage or use CMake) rather than assuming they are unused.
- The default host CPU backend (`api::host`, `deviceKind::cpu`,
  `exec::cpuSerial`) needs no accelerator SDK.

## 11. Common mistakes to check

- Forgetting `onHost::wait(queue)` before reading host results from a
  non-blocking queue, or copying results to host before `memcpy` completes.
- Calling `onHost::makeDeviceSelector(...).makeDevice(0)` without checking the
  device count.
- Using `ThreadSpec` for an ordinary kernel, reduction, shared-memory kernel,
  or performance tuning. Use `FrameSpec` and `makeIdxMap`; a CPU executor
  loops over multiple elements of a frame, and `ThreadSpec` is reserved for
  the rare kernel that needs exact physical thread/block control.
- Passing a writable output as `IMdSpan auto const&` (const propagation blocks
  writes) or passing a buffer by reference into a kernel argument list.
- Taking a shared scalar with `auto` instead of `auto&`, which creates a
  thread-local copy.
- Forgetting `onAcc::syncBlockThreads(acc)` around shared-memory reuse.
- Omitting the `uniqueId()`/`__COUNTER__` id on shared declarations.
- Reading uninitialized buffers (allocation does not zero memory).
- Writing a separate CUDA/HIP/SYCL/CPU kernel (or `#if ALPAKA_LANG_*` around
  kernel logic) when one generic alpaka kernel plus a host-side launch
  heuristic would do the job. Specialize launch shape/tuning first, not the
  algorithm.
- Marking every accelerator-callable function with `ALPAKA_FN_ACC` or
  `ALPAKA_FN_HOST_ACC` instead of `constexpr`. Supported compilers treat
  `constexpr` as host-device callable; explicit `ALPAKA_FN_HOST_ACC` is only
  needed in rare non-constexpr cases or when CUDA requires it on a `constexpr`
  signature, where an existing attribute must be kept.
- Treating `Vec` dimension order as `[x, y, z]`; it is `[z, y, x]` with `x`
  fastest.
- Passing `uint32_t` vectors to `getSubView`/partial operations on a view over
  `std::vector`/`std::array`; those storages use `size_t` extents. Use
  `size_t` offsets and `Vec<size_t>`.
- Putting `using namespace alpaka;` only inside `main()` while defining kernel
  functors at global scope; qualify names with `alpaka::` or wrap both in a
  named namespace.
- Casting `acc[layer::block].idx()` or `acc[layer::thread].idx()` directly to a
  scalar; these return one-component `Vec` values in 1D. Use structured
  binding or `.x()`.
- Passing `api::host + deviceKind::cpu` to `makeDeviceSelector`; that
  expression is already a selector. Either assign it directly or call
  `makeDeviceSelector(api::host, deviceKind::cpu)`.
- Taking a device helper parameter as `Device auto const&` and then calling
  `device.makeQueue()`/`device.makeEvent()`; those methods are non-const. Take
  the device handle by value (`Device auto device`) or non-const reference.
- Passing an unwrapped scalar-only functor (one that cannot accept a
  `concepts::Simd` pack) as `reduceOp`; wrap it in `ScalarFunc{...}` if it must
  be scalar-only, and provide the ADL `alpakaAtomicInvoke` overload for the
  inner functor type.
- Using `std::numeric_limits<T>::min()` as the identity for a floating-point
  maximum reduction; use `lowest()` for finite inputs or `-infinity()` when
  infinities are in the domain.
- Using `std::multiplies{}` as the reduction functor of `reduce`/
  `transformReduce` without a matching `alpakaAtomicInvoke` overload; it works
  as an element-wise transform functor, not as a reduction functor.
- Omitting the executor argument from any scan (`inclusiveScan`/
  `exclusiveScan`/in-place variants); every scan overload requires an explicit
  executor, unlike the other host algorithms.
- Flattening or passing raw pointers where Views/MdSpan or buffers are
  expected; calling `.getView()` before passing a `SharedBuffer` to a kernel
  is unnecessary, and multidimensional data must keep its pitches/views.
- Forgetting `getMdSpan()`/`getConstView()`/`keepAlive(queue)` for host helpers,
  explicit-pitch aligned views, or deferred buffers whose lifetime must outlive
  queued work.
- Using `math::min` or another scalar-only operation in a SIMD functor without
  `ScalarFunc{...}`; use `ScalarFunc` for scalar-only algorithm functors.
- Using raw `acc[layer::block]`/`acc[layer::thread]` indices with `FrameSpec`
  when the kernel must cover all frames; `FrameSpec` does not guarantee the
  physical block/thread mapping. Use `makeIdxMap` with `FrameSpec`; reserve
  `ThreadSpec` for kernels that truly require exact physical thread control.
- Passing more than one thread per block in a `ThreadSpec` for a sequential
  executor such as `exec::cpuSerial`; sequential executors require exactly one
  thread per block and throw otherwise.
- Passing raw pointers as kernel arguments or flattening multidimensional
  buffers into linear pointer arithmetic; pass `View`/`MdSpan` or a
  `SharedBuffer` handle and keep multidimensional `Vec`/`makeIdxMap` indexing
  so pitches and compile-time alignment are preserved.
- Calling `buffer.getView()` before passing a `SharedBuffer` to `KernelBundle`
  or a kernel; owning buffer arguments are converted to views automatically.
- Passing a raw host pointer directly to `memcpy`/`memset`/`fill`; wrap it
  with `makeView(api::host, ptr, extents)` first.
- Binding a multidimensional `makeIdxMap` value with a single-name structured
  binding (`for(auto [idx] : ...)`) instead of `for(auto idx : ...)` or binding
  every component; this only compiles for 1D ranges.
- Copying between a 2D subview and a 1D view (or otherwise mismatched
  dimensionality); make both data storages match in dimension and extents, or
  use a matching-shape host buffer and extent.

- Compile-safety reminders: qualify every alpaka name at global/namespace
  scope with `alpaka::` or put `using namespace alpaka;` in that same
  namespace; keep selectors/devices/queues mutable (`makeDevice`, `makeQueue`,
  `makeEvent` are non-const); `concepts::SimdPtr` belongs to
  `alpaka::concepts`, not `onAcc::concepts`; `pCast<T>` applies to vectors/SIMD
  (use `static_cast` for scalar values); parenthesize macro expressions that
  contain commas as `ALPAKA_ASSERT_ACC((expr1 && expr2))`; `FrameSpec`
  `numFrames` and `frameExtents` must have matching dimensions; use only exact
  identifiers documented in this skill/references rather than inventing aliases.

## 12. Reference files

- `references/api-recipes.md` beside this file contains complete snippets for
  buffers/views, kernels with shared memory and atomics, events and timing,
  algorithms, random numbers, and CMake options.
- `references/build-and-run.md` beside this file lists build presets, CMake
  options, and the example/benchmark/tutorial locations in the alpaka
  repository.
- For developing alpaka itself, load the `alpaka-development` skill; it points
  back to this usage skill for the public API contract.
