# alpaka development architecture notes

## Public umbrella and namespace split

Application code includes `<alpaka/alpaka.hpp>`. That umbrella includes the
public headers for APIs, host/device handles, algorithms, memory, SIMD, math,
random, logging, and concepts.

- `alpaka::` holds generic entities usable on host and accelerator (`Vec`,
  `CVec`, `Simd`, `MdSpan`, `View`, `KernelBundle`, `math`, `operation`,
  `rand`, `trait`, concepts).
- `alpaka::onHost::` holds host-controller-only functionality: device selection,
  queues, events, allocation, memory operations, host algorithms, and logging.
- `alpaka::onAcc::` holds kernel-side functionality: accelerator queries,
  index maps, shared memory, atomics, fences, warp operations, `SimdAlgo`, and
  the `Acc` handle.

Keep this boundary strict in library code. A function reachable from a kernel
must not call host-only APIs (filesystem, exceptions from backend SDKs, host
memory allocation, throwing host-only containers). Write host-and-device
helpers and kernel functors as `constexpr`; supported compilers treat
`constexpr` as host-device callable, so explicit `ALPAKA_FN_ACC` or
`ALPAKA_FN_HOST_ACC` is normally unnecessary. Some `constexpr` signatures still
require `ALPAKA_FN_HOST_ACC` under CUDA (for example `MakeIter::Op::operator()`
in `include/alpaka/onAcc/internal/MakeIter.hpp`); keep the attribute in those
cases instead of removing it. Use `ALPAKA_FN_HOST_ACC` also for the rare
non-constexpr declarations or backend primitive wrappers, and
`ALPAKA_FN_HOST` for host-only code.

## Public interface signature style

Alpaka public interfaces prefer C++20 abbreviated function templates with
concepts when the template type is inferred from an argument:

```cpp
// Preferred: concepts guard the parameters and the template is deduced.
template<typename T_Value>
void scale(
    alpaka::concepts::IMdSpan auto out,
    alpaka::concepts::IDataSource auto const& in,
    T_Value const& factor);

// Avoid when the buffer types are deduced anyway:
template<typename T_Value, typename T_Out, typename T_In>
void scale(T_Out out, T_In const& in, T_Value const& factor);
```

Use explicit template parameters when the caller sets them explicitly, for
example `foo<32>()`, `onHost::alloc<T>`, `onHost::iota<T>`, or
`CVec<T, extents...>`. Concepts guard interfaces, express requirements
concisely, and make it visible that a parameter's type derives from the
argument. The same style appears throughout `include/alpaka/onHost/`,
`include/alpaka/onAcc/`, and `include/alpaka/mem/`.

The namespace split is part of the user-facing contract: `alpaka::onHost::`
contains host-controller-only objects and methods, `alpaka::onAcc::` contains
kernel-side objects and methods, and `alpaka::` contains generic types and
helpers usable in both domains. Keep new declarations in the namespace that
matches their allowed execution domain; the tutorial terms chapter
(`docs/source/basic/terms.rst`) explains this mapping to users.

## API and backend layout

`include/alpaka/`:

- `fn.hpp` implements extensible function symbols: `ALPAKA_FN_SYMBOL` with
  optional `fn::Fallback`/`fn::Registration` policies, `fn::api::Alpaka`
  fallback spec, and `alpakaFnRegister` hooks in addition to basic
  generic/`Spec` dispatch.
- `Vec.hpp`/`CVec.hpp` provide runtime and compile-time index/extent vectors;
  `Simd.hpp`, `SimdMask.hpp`, `SimdPtr.hpp`, `SimdWhereExpr.hpp`, and
  `simd/simdized.hpp` provide aligned data packs, masks, and SIMD expressions.

`include/alpaka/api/`:

- `api.hpp` defines `api::host`, `api::cuda`, `api::hip`, `api::oneApi`, the
  list `onHost::apis`, and filtered `onHost::enabledApis`.
- `concepts/api.hpp` defines the API concept; `executor.hpp` defines executor
  tags (`exec::cpuSerial`, `cpuOmpBlocks`, `cpuTbbBlocks`, `gpuCuda`, `gpuHip`,
  `oneApi`, `anyExecutor`) and executor lists.
- `trait.hpp` defines backend-selected traits such as `GetMathImpl` and
  `GetIntrinsicImpl`, SIMD width (`GetArchSimdWidth`), pipeline count
  (`GetNumPipelines`), cacheline size (`GetCachelineSize`), alignment
  adjustment, and `IsExecutor`. Specialize these in
  `include/alpaka/api/trait.hpp` or the matching backend trait header.
- `generic.hpp` holds backend-independent fallbacks such as the SIMD fill
  kernel and fill operation.
- `host/` contains the CPU platform/device/queue/event implementation, tags,
  hardware info, hwloc helpers, host block synchronization and shared-memory
  storage, and executors under `exec/` (`Serial`, `OmpBlocks`, `TbbBlocks`).
- `cuda/`, `hip/`, `oneApi/`, `syclGeneric/`, `unifiedCudaHip/` contain the
  vendor-facing platform, device, queue, event, executor, memory-operation,
  math, intrinsic, warp, atomic, and memory-fence implementations.
- `host/`, `cuda/`, and `hip/` implement API tags; `oneApi` and
  `syclGeneric` share SYCL-facing infrastructure; `unifiedCudaHip` contains
  the shared CUDA/HIP runtime abstraction.

`include/alpaka/onHost/`:

- `DeviceSpec.hpp` and `DeviceSelector.hpp` select platforms and devices from
  `(api, deviceKind)` combinations. `Device.hpp` wraps a backend handle and
  exposes `makeQueue`, `makeEvent`, allocation, and `wait`.
- `FrameSpec.hpp` provides `concepts::FrameSpec`, `getNumFrames()`/
  `getFrameExtents()` queries, and `getFrameSpec(device, executor, extents)`
  (accepts `concepts::VectorOrScalar` extents); `ThreadSpec.hpp` is the
  explicit physical-thread/block escape hatch.
- `Queue.hpp` is a handle with `QueuePolicyList` policies (queue kind and
  timing). `enqueue` accepts `ThreadSpec` or `FrameSpec` plus a `KernelBundle`
  and routes to backend executors. `Event.hpp` and `EventPolicyList.hpp` model
  events and timing policy compatibility.
- `interface.hpp` defines public queries (`getExtents`, `getPitches`,
  `getName`, `getStaticName`, `getNativeHandle`, `wait`, `waitFor`, etc.).
  `internal/interface.hpp` defines the `Op` dispatch structs used by those
  wrappers and by backend implementations.
- `trait.hpp` contains host customization traits (`IsPlatformAvailable`,
  `IsExecutorSupportedBy`, `IsDeviceSupportedBy`, `GetMaxThreadsPerBlock`,
  `BlockDynSharedMemBytes`, `GetDynSharedMemBytes`, and companions).
- `algo/` contains the public host algorithms (`transform`, `iota`, `reduce`,
  `transformReduce`, `concurrent`, inclusive/exclusive `scan`) and their
  internal kernel implementations in `algo/internal/`. `SimdAlgo` provides
  accelerator-side `concurrent` and `transformReduce`; `where`/`SimdMask`
  provide conditional SIMD selection.
- `mem/SharedBuffer.hpp` contains `SharedBuffer` (reference-counted owning
  buffer with `keepAlive(queue)`, `getUseCount()`, custom deleter);
  `mem/stdContainer.hpp` provides standard-container traits (`std::vector`,
  `std::array`, `std::span` as host data sources), and managed deallocation
  helpers live under `mem/`. Alignment, pitch, and view infrastructure lives
  under `include/alpaka/mem/` in `Alignment.hpp`, `DataPitches.hpp`,
  `View.hpp`, `MdSpan.hpp`, and `MdSpanArray.hpp`;
  `calculatePitchesFromExtents<T>` and explicit-pitch/`Alignment<N>` view
  constructors support non-divisible slices. `SharedBuffer` owns
  lifetime-managed memory and `getView()`/`getSubView()` preserve extents,
  pitches, and compile-time alignment; offset subviews reset alignment to
  element alignment. Do not flatten multidimensional data into linear pointers
  or pass raw pointers to kernels. `KernelBundle::makeAccessibleOnAcc`
  specializes `SharedBuffer` to call `getView()` automatically during kernel
  argument binding, so users pass owning buffers directly without a manual
  `getView()` call.

`include/alpaka/onAcc/`:

- `Acc.hpp` wraps a storage dictionary of layers and exposes
  `getIdxWithin`, `getExtentsOf`, API/device-kind/executor queries, warp-size
  access, `syncBlockThreads`, and shared-memory declarations.
- `interface.hpp` defines `makeIdxMap` and related index-map entry points;
  `include/alpaka/onAcc/internal/MakeIter.hpp`,
  `include/alpaka/mem/FlatIdxContainer.hpp`, and
  `include/alpaka/mem/TiledIdxContainer.hpp` implement traversal and layout
  policies from `include/alpaka/onAcc/traverse.hpp` and
  `include/alpaka/onAcc/layout.hpp`. `range.hpp` exposes lazy worker ranges.
- `tag.hpp` defines origin/unit tags (`grid`, `block`, `thread`, `warp`;
  `blocks`, `threads`, `warps`) and concepts. `WorkerGroup.hpp` holds worker
  descriptors such as `threadsInGrid`, `blocksInGrid`, etc.
- `internal/interface.hpp` defines `internalCompute` dispatch structs (`Sync`,
  `SharedMemory`, `Atomic`, `GetIdxWithin`, `GetExtentsOf`, `MemoryFence`).
  Backend traits/overloads implement them, often in `api/<backend>/` headers.
- `SimdAlgo.hpp`, `internal/SimdConcurrent.hpp`, and
  `internal/SimdTransformReduce.hpp` implement SIMD helper algorithms.
- Accelerator-side facilities live in `include/alpaka/onAcc/atomic.hpp`,
  `memFence.hpp`, `memoryOrder.hpp`, `warp.hpp`, `range.hpp`, and
  `globalMem.hpp`. `include/alpaka/mem/BoundaryIter.hpp` provides boundary
  iteration, and shared SIMD headers are `include/alpaka/Simd.hpp`,
  `include/alpaka/SimdMask.hpp`, `include/alpaka/SimdPtr.hpp`,
  `include/alpaka/SimdWhereExpr.hpp`, and
  `include/alpaka/simd/simdized.hpp`. Device-global
  memory macros generate per-API host/device instances and wrapper types
  (`name_t`) with `.get()` access; multidimensional C arrays expose
  `MdSpanArray`; CUDA/HIP require relocatable device code (`-rdc=true`) and
  device-global copies use dedicated memcpy overloads accepting host pointers.
  Boundary iteration uses `makeBoundaryDirIterator`,
  `makeCoreBoundaryDirection`, `concepts::BoundaryDirection`, and
  `getSubView(bd)`/`makeIdxMap(..., bd)`.

`include/alpaka/mem/`:

- The data-storage hierarchy is `IDataSource` -> `IMdSpan` -> `IView` ->
  `IBuffer` under `mem/concepts/`. Implementations include `View.hpp`,
  `MdSpan.hpp`, `MdSpanArray.hpp`, `IdxRange.hpp`, `DataPitches.hpp`,
  `Alignment.hpp`, `BoundaryIter.hpp`, and index-container classes.
- `include/alpaka/mem/` also contains index-container implementations;
  vector types live in `include/alpaka/Vec.hpp` and `include/alpaka/CVec.hpp`,
  and SIMD types in the root headers listed above.
- Non-divisible pitches and subviews are correctness-sensitive; tests under
  `test/unit/mem/` cover view creation, keep-alive, lifetime, const
  correctness, pitches, and iterators.

## Dispatch and extensibility mechanics

- Host operation dispatch pattern:

  ```cpp
  struct SomeOp
  {
      template<typename... T_Params>
      struct Op
      {
          auto operator()(/* backend handle */, /* args... */) const { /* ... */ }
      };
  };
  ```

  A public wrapper in `onHost/interface.hpp` or a feature header calls
  `SomeOp::Op<...>{}(...)`. Backend handles either provide matching member
  functions found by the generic `Op` or specialize `SomeOp::Op` for their
  types. Add all backend paths and a generic path when the operation is
  portable; keep dispatch declarations visible without pulling heavy backend
  headers into unrelated code.

- Accelerator operation dispatch uses `onAcc::internalCompute::OpStruct::Op<...>`
  specializations from backend headers, reached through public wrappers in
  `onAcc/interface.hpp` or `onAcc/Acc.hpp`.

- Traits: specialize `alpaka::trait::*` or `alpaka::onHost::trait::*`
  operation/trait structs. Existing traits use nested `Op` templates keyed by
  API/device kind/executor/type. Search the repository for the trait name before
  adding a new customization point.

- Policies: compile-time tags derive from the category base or register with
  `trait::IsPolicy` and are collected in `PolicyList`. Queue-kind and timing
  policies are the canonical examples. A policy list can query members with
  `hasPolicy` and categories with `search`; defaults are selected per category.

- Function symbols: `ALPAKA_FN_SYMBOL(Name)` generates a symbol type with
  `call(...)` and `Spec<Api, DeviceKind>` specializations. Overloads of
  `alpakaFnDispatch(Name, ...)` provide the generic fallback and backend
  specializations. This is the public extension route for host functions and
  kernel entry points that need vendor-specific implementations.

- Native queue tasks: `queue.enqueueNativeFn(fn)` injects backend-specific work
  into the queue order; the function receives the native queue handle/ID.
  Kernel-side native API calls must be guarded by the backend macros.

## Portability rule and launch heuristics

Alpaka's purpose is one heterogeneous implementation across CPU and GPU
backends. All public functionality must be available on every supported API
(`api::host`, CUDA, HIP, oneAPI) and device kind; do not add features that work
only with CUDA, HIP, oneAPI, or only on GPUs. The normal implementation is a
single generic kernel (or library algorithm) written against
`onAcc::concepts::Acc`, `concepts::Simd`, `onAcc::makeIdxMap`, and the
`onHost` API. Backend-specific kernel bodies, `#if ALPAKA_LANG_*` around kernel
logic, and `alpakaFnDispatch` `Spec<api::X, deviceKind::Y>` kernel
specializations are exceptions for vendor interoperability or backend-specific
optimization; they still need a complete portable implementation that provides
the same functionality on all APIs.

The library exposes a small number of native-interaction interfaces so users
can mix native CUDA, HIP, or oneAPI/SYCL code with alpaka: native queue
tasks/handles (`queue.enqueueNativeFn`, `getNativeHandle`), vendor function
symbols (`ALPAKA_FN_SYMBOL` / `alpakaFnDispatch` with `Spec<api::...>`
overloads), and guarded native API calls. Some of these interfaces do not have
meaning for the host API and must document that availability limitation. Keep
those interfaces scoped to native interop; they must not be required by a
general alpaka feature or used to bypass the all-API implementation rule.

Performance portability is handled mainly on the host side by selecting a
launch configuration. A host heuristic may branch on `device.getDeviceKind()`
and `device.getDeviceProperties()` (`warpSize`, `multiProcessorCount`,
`maxThreadsPerBlock`, `sharedMemPerBlockBytes`, `maxBlocksPerGrid`, etc.) and
on compile-time SIMD/cache properties (`getArchSimdWidth<T>`,
`getNumElemPerThread<T>`, `getCachelineSize(api, deviceKind)`) to return a
`FrameSpec`. Prefer `FrameSpec` for all kernels: it allows multiple elements
per frame, and CPU executors loop over multiple elements of a frame instead of
requiring one physical thread per element. The kernel itself remains unchanged
across backends. A portable tuning pattern has a single `SimdAlgo`/`makeIdxMap`
kernel serve every backend, while a host helper derives the `FrameSpec` per
device kind from device properties. `ThreadSpec` is only for the rare kernel
that truly needs exact physical thread/block control, not a tuning tool.
Follow that separation: specialize the launch heuristic, not the kernel.

## Build system map

- Top-level `CMakeLists.txt` defines options and includes subdirectories for
  tests, docs snippets, benchmarks, examples, header checks, and clang-tidy.
- `cmake/alpakaCommon.cmake` performs compiler feature tests and dependency
  discovery; `cmake/buildDependencies.cmake` fetches Catch2 v3.15.0 unless
  `alpaka_SYSTEM_CATCH2=ON`; `cmake/finalize.cmake` defines
  `alpaka_finalize(target)`; backend files handle CUDA/HIP/oneAPI/hwloc.
- `CMakePresets.json` encodes supported compiler/backend/sanitizer matrices;
  presets build under `build/<preset>`.
- `test/CMakeLists.txt` turns each `.cpp` under `test/unit/**/` into a Catch2
  executable named `unit_test_<folder>_<stem>` and registers tests with
  `catch_discover_tests`, passing `-w NoAssertions`.
- `docs/snippets/CMakeLists.txt` builds example snippets (including Catch2
  tests with `docsTest.hpp`), cheatsheet tests, data-storage snippets, and a
  separate FetchContent subproject configured at build time.
- `headerCheck/` compiles each public header in isolation; `clangTidy/`
  provides a static-analysis target; `sanitizer/` holds suppression files used
  by sanitizer presets.

## Sources of truth for API behavior

- `docs/snippets/example/*.cpp` are compiled with `alpaka_DOCS=ON` and are the
  closest executable reference for documented API usage.
- `docs/source/tutorial/*.rst` and `docs/source/basic/*.rst` explain the design
  and link snippet markers. `docs/source/basic/terms.rst` defines data-storage,
  device, queue, and execution terms.
- `test/unit/**/*.cpp` encode expected behavior and backend-agnostic test
  patterns (`TEMPLATE_LIST_TEST_CASE` over `allBackends`).
- `example/` and `benchmark/` demonstrate end-to-end application and benchmark
  structure. Use them when a change affects real usage patterns.
- `include/alpaka/core/config.hpp` is the source of truth for feature macros
  and compiler/backend detection.
