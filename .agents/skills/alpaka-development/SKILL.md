---
name: alpaka-development
description: Use when developing, fixing, refactoring, documenting, or testing the alpaka accelerator library itself in its source repository (headers under include/alpaka, CMake, tests under test/unit, docs/snippets, examples, benchmarks). Do not use for application-only code that consumes an installed alpaka; use alpaka-usage for that.
---

# Developing alpaka

## 0. Mandatory prerequisite: read the usage skill first

This skill covers the library source, not the public API contract. Before you
inspect or edit any header, test, example, or doc snippet, load and read the
`alpaka-usage` skill. Both skills are installed together: the file is
`../alpaka-usage/SKILL.md` relative to this skill's directory (in the alpaka
repository it is `.agents/skills/alpaka-usage/SKILL.md`). It defines the
`onHost`/`onAcc` split, buffer and view concepts, kernel requirements, queue
synchronization, and the public API that library changes must preserve. A
change to alpaka internals is a change to the usage contract. If the
`alpaka-usage` skill is not available to your skill loader and the sibling
path does not exist, stop and report the missing prerequisite skill instead of
guessing the API.

## 1. Repository map

| Path | Role |
|---|---|
| `include/alpaka/alpaka.hpp` | Umbrella public header. New public headers must be included there when they are part of the public API. |
| `include/alpaka/api/` | API tags and backend implementations: `host`, `cuda`, `hip`, `oneApi`, `syclGeneric`, `unifiedCudaHip`, shared `trait.hpp`, `generic.hpp`, `executor.hpp`. |
| `include/alpaka/onHost/` | Host-side public interface (`interface.hpp`), `Device`, `DeviceSelector`, `DeviceSpec`, `Queue`, `Event`, `FrameSpec`, `ThreadSpec`, `trait.hpp`, memory handles, and algorithms under `algo/`. |
| `include/alpaka/onAcc/` | Accelerator-side interface (`Acc.hpp`, `interface.hpp`), `SimdAlgo`, `WorkerGroup`, atomics, fences, warp, range/traverse, internal `interfaceImpl.hpp`. |
| `include/alpaka/mem/` | Data-storage implementations and concepts: `View`, `MdSpan`, `IdxRange`, index containers, pitch/alignment, boundary iteration. |
| `include/alpaka/core/` | Portability and configuration: `config.hpp`, `common.hpp`, `Assert.hpp`, `Tag.hpp`, `Dict.hpp`, compiler feature macros. |
| `include/alpaka/concepts/`, `include/alpaka/meta/` | Concepts and template metaprogramming helpers. |
| `include/alpaka/simd/`, `include/alpaka/math/`, `include/alpaka/rand/` | SIMD packs, math dispatch, Philox random engines and distributions. |
| `include/alpaka/internal/` | Cross-domain dispatch structures for shared operations. |
| `test/unit/` | Catch2 unit tests, one executable per `.cpp`, discovered automatically by `test/CMakeLists.txt`. |
| `test/include/alpakaTest/` | Shared test helpers (`deviceHelper.hpp`, `mathHelper.hpp`, `testMacros.hpp`). |
| `docs/snippets/` | Compilable documentation snippets (including `cheatsheet/cheatsheet.cpp` and `example/*.cpp`) compiled with `alpaka_DOCS=ON`. |
| `docs/source/` | Sphinx manual and tutorials. `docs/source/tutorial/*.rst` include snippet ranges by marker. |
| `example/` | Runnable applications and `example/tutorial/` progression. |
| `benchmark/` | BabelStream and HACCmk benchmarks built with Catch2. |
| `cmake/` | `alpakaCommon.cmake`, dependency detection, `finalize.cmake`, installed package config. |
| `CMakePresets.json` | Supported configure/build/test presets for GCC, Clang, CUDA, HIP, oneAPI, sanitizers, header checks. |
| `script/ci/` | CI configure/build/test helpers and job generator support. |
| `headerCheck/`, `clangTidy/`, `sanitizer/` | Header self-containment check, clang-tidy target, sanitizer suppressions. |
| `.pre-commit-config.yaml` | Formatters and linters (clang-format v20.1.8, gersemi, shfmt, shellcheck, ruff, pylint, mypy, ASCII check, pragma-once check, no-commit-to-branch `dev_v3.x`). |

## 2. Architecture and extension points

- The public library is concept-driven. User code is generic over
  `concepts::Api`, `concepts::DeviceKind`, `concepts::Executor`,
  `concepts::Device`, `concepts::Vector`, `concepts::IMdSpan`,
  `concepts::IDataSource`, and `onAcc::concepts::Acc`. Keep new code generic
  over these concepts instead of specializing on concrete backend types.
- Host operations follow a tag/`Op` dispatch pattern. Public inline wrappers
  in `onHost/interface.hpp` and feature headers call internal operation
  functors such as `onHost::internal::GetDeviceCount`, `MakeDevice`,
  `MakeQueue`, `MakeEvent`, `Wait`, `Alloc`, `Memcpy`, `Memset`,
  `GetDeviceProperties`, and the `GetName`/`GetStaticName` operation structs
  in `onHost/internal/interface.hpp`. Backend handles implement the operation
  either as members discovered by the `Op` structs or as explicit
  specializations in the backend header. When adding a host operation, add the
  public wrapper, the `Op`/trait declaration, implementations for every
  relevant backend, and a generic fallback where one is valid.
- Accelerator-side operations use `onAcc::internalCompute` operation structs
  (for example `Sync`, `GetIdxWithin`, `GetExtentsOf`, `MemoryFence`,
  shared-memory helpers) declared in `onAcc/internal/interface.hpp` and
  specialized per backend or executor. Backend files provide `intrinsic.hpp`,
  `math.hpp`, `warp.hpp`, `memFence.hpp`, `memoryOrder.hpp`, `atomic.hpp`,
  and executor-specific block/shared-memory implementations. Generic algorithms
  live in `api/generic.hpp`.
- Customization points are trait specializations, not virtual functions. Key
  traits include `alpaka::onHost::trait::IsPlatformAvailable`,
  `IsExecutorSupportedBy`, `IsDeviceSupportedBy`, `GetMaxThreadsPerBlock`,
  `BlockDynSharedMemBytes`, and `GetDynSharedMemBytes`; and
  `alpaka::trait::GetMathImpl`, `GetIntrinsicImpl`, `GetArchSimdWidth`,
  `GetNumPipelines`, `GetCachelineSize`, `GetAdjustedAlignment`, `IsExecutor`,
  `IsPolicy`. Search for the existing `Op` and specializations before adding a
  new one.
- Policies are compile-time tags collected in `PolicyList` (for example
  queue-kind and timing policies). A new policy tag must satisfy
  `concepts::Policy` via `trait::IsPolicy` and be default-initializable.
- Extensible functions use `ALPAKA_FN_SYMBOL(Name)` plus overloads of
  `alpakaFnDispatch(Name, args...)`, with generic overloads as the portable
  implementation and `Name::Spec<api, deviceKind>` specializations for
  backends (see `docs/snippets/example/230_kernelFn.cpp` and
  `200_vendorInterop.cpp`).
- Execution flow: `DeviceSelector` queries a `Platform`, `Device` creates
  handles to `Queue`/`Event`/buffers, `Queue::enqueue(FrameSpec or ThreadSpec,
  KernelBundle)` normally receives a `FrameSpec` (preferred; it allows
  multiple elements per frame) and converts it into a backend `ThreadSpec`,
  then calls
  an executor (`api/host/exec/*` or backend executor files), and kernels
  receive an `onAcc::Acc` built from a `Dict` of layer objects. `KernelBundle`
  enforces trivially copyable kernel functions and arguments and applies
  `onHost::makeAccessibleOnAcc`.
- Public API building blocks include element-typed storage concepts
  (`IMdSpan<T>`, `IDataSource<T>`, `IView`), alignment/pitched views,
  `SharedBuffer::keepAlive`, thread/element-aware `worker::WorkerGroup`,
  `SimdAlgo`/`SimdMask`/`where`/`simdized`, boundary-direction iteration,
  device-global memory (`ALPAKA_DEVICE_GLOBAL*` with relocatable-code
  constraints), and extensible function symbols with `Fallback`/
  `Registration` policies and `alpakaFnRegister`. Kernel argument/functor
  types must be trivially copyable; custom types opt in through
  `trait::IsKernelArgumentTriviallyCopyable`/`IsKernelTriviallyCopyable`.
  Keep these traits/concepts updated when adding public API.
- Memory and data storage: `Vec`/`CVec` are index/extent types,
  `Simd` is the aligned data-pack type, `MdSpan`/`View`/`SharedBuffer`
  implement the data-storage hierarchy, and pitches are byte strides. Keep
  N-dimensional and non-divisible slice/pitch behavior correct; generic memory
  operations must support multidimensional extents and partial extents. Never
  flatten multidimensional storage into linear pointer arithmetic in kernels:
  flattening ignores row pitches, loses the compile-time alignment carried by
  views, and is often slower. Kernel arguments are views/MdSpan (or owning
  `SharedBuffer` handles, which `KernelBundle::makeAccessibleOnAcc` converts
  to views automatically without a manual `getView()` call), not raw pointers.

## 3. Coding rules

- Target C++20 and a header-only library. Keep new dependencies out unless the
  task explicitly requires a `alpaka_DEP_*` integrated dependency.
- Match the neighboring file's SPDX header and copyright line. Library headers
  and tests use `MPL-2.0`; many standalone examples and doc snippets use
  `ISC`; check the directory before adding a new file.
- Use `#pragma once`, no tabs, LF line endings, trailing newline, and ASCII
  only in C++ sources (pre-commit runs
  `script/git_pre_commit/check_for_non_ascii.py`). Format C++ with
  clang-format 20.1.8 using the repository `.clang-format`; format CMake with
  `gersemi`; format shell with `shfmt` and check with `shellcheck`; Python with
  ruff/pylint/mypy.
- Include alpaka headers with the project's quote style (`"alpaka/..."`), and
  standard/third-party headers with angle brackets. Keep include order close
  to neighboring files.
- Function attributes and `constexpr` matter for portability:
  - Use `constexpr` for functions callable from both host and accelerator,
    including kernel functors and helpers. Supported compilers treat
    `constexpr` as host-device callable automatically; prefer `constexpr`
    instead of `ALPAKA_FN_ACC` or `ALPAKA_FN_HOST_ACC` in new code. Do not
    apply `constexpr` to host-only runtime helpers that use device selectors,
    devices, queues, events, buffers, or host algorithms; those types are not
    literal and a `constexpr` function using them fails to compile.
  - `ALPAKA_FN_HOST_ACC` is rarely required for non-constexpr declarations or
    backend primitive wrappers, but some `constexpr` signatures still require
    it under CUDA (for example `MakeIter::Op::operator()` in
    `include/alpaka/onAcc/internal/MakeIter.hpp`). If CUDA reports a
    host/device mismatch for a `constexpr` signature, add or keep
    `ALPAKA_FN_HOST_ACC` rather than removing it. `ALPAKA_FN_ACC` remains valid
    in existing code but should not replace `constexpr` in new code.
  - `ALPAKA_FN_HOST`: host-only;
  - `ALPAKA_FN_DG`: deduction guides usable in kernels;
  - `ALPAKA_FN_EXTERN`: functions exported across translation units (required
    by SYCL).
- Guard backend-specific code with the existing language/architecture macros
  (`ALPAKA_LANG_CUDA`, `ALPAKA_LANG_HIP`, `ALPAKA_LANG_SYCL`,
  `ALPAKA_LANG_ONEAPI`, `ALPAKA_ARCH_PTX`, `ALPAKA_ARCH_AMD`, compiler
  macros). Never let CUDA/HIP/SYCL-only symbols leak into other backends.
  Use `#if` around includes and definitions consistently with neighboring
  headers.
- Keep public names and signatures stable unless the task explicitly changes
  the API. Prefer internal traits and overloads over changing user-facing
  types. Use concepts and `requires` clauses to make errors readable.
- Interface signature style: when a parameter type is deduced from an
  argument, prefer concept-constrained abbreviated templates
  (`concepts::IMdSpan auto out`, `concepts::IDataSource auto const& in`,
  `onAcc::concepts::Acc auto const& acc`, `concepts::Vector auto`) over an
  explicit `template<typename T>` parameter list. The constrained `auto`
  guards the interface and shows the user that the template type is derived
  from the argument. Use explicit template parameters for values or types the
  caller sets explicitly, for example `foo<32>()`,
  `onHost::alloc<T>(device, extents)`, `onHost::iota<T>(...)`, or
  `CVec<T, extents...>`. This style is used throughout
  `include/alpaka/onHost/` and `include/alpaka/onAcc/`; follow neighboring
  headers and `docs/source/basic/terms.rst`.
- Namespace placement is part of the interface: host-controller-only API goes
  in `alpaka::onHost::`, kernel-side API in `alpaka::onAcc::`, and generic
  types/helpers usable in both domains in `alpaka::`. The namespaces show users
  where an object or method can be used; do not leak host-only API into
  `onAcc` or accelerator concepts into `onHost` unless the operation is
  generic by design.
- Treat correctness as multi-backend correctness: object lifetime and handle
  ownership, const propagation through spans, data races and memory fences,
  block/warp synchronization, alignment and pitches, signed/unsigned index
  conversions, SIMD lane behavior, and sequential-executor behavior (`cpuSerial`
  runs one thread per block; `onAcc::warp` size can be 1 on host).
- API parity is a hard requirement: every public feature must work on all
  supported APIs (`api::host`, CUDA, HIP, oneAPI) and device kinds, with host
  CPU included. Do not add functionality that runs only on CUDA, HIP, or
  oneAPI, or only on GPUs. If an API/backend cannot implement a specialized
  path, the generic portable path must still provide the same functionality.
  There are only a few narrow native-interaction interfaces for mixing native
  CUDA/alpaka, HIP/alpaka, or oneAPI/alpaka code (native queue tasks/handles,
  vendor function symbols with `Spec<api::X, deviceKind::Y>` overloads, and
  guarded native API calls). Some of these interfaces legitimately do not work
  with the host API; document that limitation and keep the interface scoped to
  native interop. Never use a native-interaction interface as the only
  implementation of a general feature.
- Keep code single-source and heterogeneous. New user-facing kernels and
  algorithms must be generic over `onAcc::concepts::Acc` and the API tags; do
  not add backend-specific kernel bodies, `#if ALPAKA_LANG_*` kernel logic, or
  `alpakaFnDispatch` kernel specializations just to support another backend.
  In principle every computation can be written with the portable alpaka API.
  If a backend needs different performance tuning, keep the kernel body
  identical and specialize only the host-side launch heuristic (`FrameSpec`
  selection from `DeviceProperties` such as `warpSize`, `multiProcessorCount`,
  `maxThreadsPerBlock`, SIMD width, and cache-line size) or executor
  scheduling. Prefer `FrameSpec` for all kernels: a frame can contain multiple
  elements and CPU executors loop over multiple frame elements instead of
  requiring one physical thread per element. Keep one generic `SimdAlgo`
  kernel or generic `makeIdxMap` kernel for all backends, with a host helper
  deriving the `FrameSpec` from device properties and device kind. Use
  `ThreadSpec` only for the rare kernel that truly requires exact physical
  thread/block control, not for tuning or general computation.
- Document public declarations with Doxygen `/** ... */` where neighboring
  code does. In kernels, use `ALPAKA_ASSERT_ACC` for device assertions.
- Do not reformat or refactor unrelated code. When a formatter changes files,
  keep functional and format-only changes in separate commits and follow the
  repository's tool-commit convention if working in the upstream project.

## 4. Build, test, and validation workflow

All CMake builds are out-of-source and need CMake >= 3.25. The presets in
`CMakePresets.json` configure `build/<preset>`:

```bash
cmake --list-presets
cmake --preset rel-host-cpu-gcc
cmake --build --preset rel-host-cpu-gcc --parallel
ctest --preset rel-host-cpu-gcc --output-on-failure --no-tests=error
```

The `rel-host-cpu-gcc` and `rel-host-cpu-clang` presets inherit the default
configuration with `alpaka_TESTS=ON`, `alpaka_EXAMPLES=ON`,
`alpaka_BENCHMARKS=ON`, and `alpaka_DOCS=ON`, plus host CPU/OpenMP settings.
Other presets cover `dbg-host-cpu-*`, sanitizer variants
(`dbg-host-cpu-gcc-asan`, `-tsan`, `-lsan`, `-ubsan`, and clang variants),
`rel-host-cpu-headercheck`, `numacpu`, CUDA, HIP, and oneAPI. CI additionally
uses `-Dalpaka_COMPILE_PEDANTIC=ON -Dalpaka_HEADERCHECKS=ON
-Dalpaka_LOG=dynamic -Dalpaka_FAST_MATH=OFF`.

Targeted validation:

```bash
# Build one unit test executable; naming is unit_test_<test-folder>_<file-stem>
cmake --build build/rel-host-cpu-gcc --target unit_test_mem_alloc --parallel
./build/rel-host-cpu-gcc/test/unit_test_mem_alloc
# Catch2 tests are registered individually by catch_discover_tests, so -R
# matches Catch2 test-case names, not the executable/target name. List names
# first, then select with a pattern; --no-tests=error rejects empty selection.
ctest --test-dir build/rel-host-cpu-gcc -N
ctest --test-dir build/rel-host-cpu-gcc -R '<discovered-test-name-pattern>' --output-on-failure --no-tests=error

# Example or doc snippet target
cmake --build build/rel-host-cpu-gcc --target vectorAdd --parallel
./build/rel-host-cpu-gcc/example/vectorAdd/vectorAdd

# Header self-containment and docs snippets
cmake -S . -B build/headercheck -G Ninja -Dalpaka_HEADERCHECKS=ON
cmake --build build/headercheck --parallel
cmake -S . -B build/docs -G Ninja -Dalpaka_DOCS=ON -Dalpaka_EXAMPLES=OFF
cmake --build build/docs --parallel
cmake --build build/docs --target fetchContent_build

# clang-tidy preset requires Clang and clang-tidy
cmake --preset rel-clang-tidy
cmake --build --preset rel-clang-tidy --parallel
```

Testing rules:

- Every `.cpp` under `test/unit/**/` becomes its own Catch2 executable and is
  added via `catch_discover_tests`. Add or extend a test in the matching
  `test/unit/<component>/` directory. Use `TEMPLATE_LIST_TEST_CASE` with
  `TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>`
  or `alpaka::test::getDeviceOrSkipTest(TestType::makeDict())` /
  `test::getDeviceExecutorOrSkipTest(...)` from
  `alpakaTest/deviceHelper.hpp` for backend-agnostic tests. Test both the
  host fallback and generic path; do not assume a GPU exists.
- Documentation snippets are compiled and tested only when
  `alpaka_DOCS=ON`. If you change a snippet, keep its
  `// BEGIN-TUTORIAL-name` / `// END-TUTORIAL-name` markers and the matching
  `literalinclude` in `docs/source/**/*.rst` valid, and build the docs target.
- Add an example or benchmark practice only when it demonstrates a real usage
  pattern: `example/` targets link `alpaka::alpaka`, call `alpaka_finalize`,
  and use `Catch2::Catch2WithMain` when written as Catch2 benchmarks/tests.
- Install the repository hooks once in your clone with `pre-commit install`
  (the configuration also installs pre-push hooks). Before reporting
  completion run `pre-commit run --all-files --show-diff-on-failure` (or
  `pre-commit run --files <changed>` for a narrow edit). The hook
  `no-commit-to-branch` forbids committing directly to `dev_v3.x`; work on a
  topic branch. Never bypass hooks silently; if a tool is unavailable, report
  which check was not run.
- Test what is available, and state exactly which backends/compilers/tests were
  actually run. Do not claim CUDA/HIP/SYCL validation from a host-only run.
  If a backend toolchain is missing, verify compile-time guards and generic
  tests, and report the missing backend as unverified.

## 5. Change checklists

- **Public API change:** update the public wrapper/header, concepts and traits,
  all backend implementations, generic fallback, unit tests, doc snippet and
  tutorial text if user-facing, and `include/alpaka/alpaka.hpp` includes for
  new public headers. Verify host preset and docs target. Confirm the new API
  works on all APIs including `api::host` (no CUDA-only, HIP-only, oneAPI-only,
  or GPU-only feature), can be used from one generic kernel or algorithm, and
  does not force users to write backend-specific kernels. If the change is a
  native-interaction interface, document its API availability, including when
  it cannot work with the host API.
- **Backend bug fix:** first determine whether the generic path or the
  backend's host-side primitive/launch path is wrong; prefer fixing the shared
  generic implementation so all backends benefit. Only guard truly hardware-
  or SDK-specific primitives with `ALPAKA_LANG_*`/`ALPAKA_ARCH_*`, and keep a
  portable fallback. Do not add a separate CUDA/CPU kernel when one generic
  kernel plus a launch heuristic works. Add a regression test that runs through
  `allBackends` and skips unavailable devices, and verify the host executor
  path still works.
- **Memory/queue/synchronization fix:** add tests for lifetime, const
  correctness, multidimensional/non-divisible pitches, and host/device sync
  where relevant. Use `test/unit/mem`, `test/unit/queue`, `test/unit/event`,
  and `test/unit/frame` as neighbors.
- **Docs or snippet-only change:** update the snippet and `.rst` together,
  run `alpaka_DOCS=ON` build and tests, and keep code style/pre-commit checks.
- **CMake/dependency change:** update `CMakePresets.json` option docs if a
  user-facing option changes, keep `cmake/finalize.cmake` behavior aligned,
  and verify configure/build from a clean build directory.

## 6. Reference files

- `references/architecture.md` beside this file describes the dispatch layers,
  backend responsibilities, data-storage model, and key files in more detail.
- `references/testing-and-ci.md` beside this file lists the CMake options,
  presets, Catch2 patterns, sanitizer/header-check usage, and CI configuration.
- Re-read the `alpaka-usage` skill (`../alpaka-usage/SKILL.md`) whenever a change touches user-facing API or
  semantics. Development work that ignores the usage skill can compile locally
  and still break the public contract.
