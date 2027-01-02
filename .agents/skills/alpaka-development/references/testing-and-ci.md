# Building, testing, and CI for alpaka development

## Configure and build

Requirements: CMake >= 3.25, a C++20 compiler (GCC 12+, Clang 17+, nvcc,
icpx depending on backend), Ninja or another generator. Build out of source.
Presets are defined in `CMakePresets.json` and build into `build/<preset>`.

```bash
cmake --list-presets
cmake --preset rel-host-cpu-gcc
cmake --build --preset rel-host-cpu-gcc --parallel
ctest --preset rel-host-cpu-gcc --output-on-failure --no-tests=error
```

Useful presets:

- `rel-host-cpu-gcc`, `rel-host-cpu-clang`, `dbg-host-cpu-gcc`,
  `dbg-host-cpu-clang`
- `rel-host-numacpu-gcc`, `rel-host-numacpu-clang`
- Sanitizers: `dbg-host-cpu-gcc-asan`, `dbg-host-cpu-gcc-tsan`,
  `dbg-host-cpu-gcc-lsan`, `dbg-host-cpu-gcc-ubsan`, and clang equivalents
- Header check: `rel-host-cpu-headercheck`
- Accelerators: `rel-cuda-nvcc-gcc`, `rel-cuda-nvcc-clang`,
  `rel-cuda-clangCuda`, `rel-hip`, `rel-oneapi-cpu`, `rel-oneapi-gpu`, and
  matching `dbg-*` presets

The preset chain inherits the hidden `default` preset, which enables
`CMAKE_EXPORT_COMPILE_COMMANDS=ON`, `alpaka_TESTS=ON`, `alpaka_EXAMPLES=ON`,
`alpaka_BENCHMARKS=ON`, and `alpaka_DOCS=ON`.

Manual configure example:

```bash
cmake -S . -B build/host -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -Dalpaka_TESTS=ON \
  -Dalpaka_EXAMPLES=ON \
  -Dalpaka_DEP_OMP=ON
cmake --build build/host --parallel
```

## CMake options

From `CMakeLists.txt`, `docs/source/advanced/cmake.rst`, and
`cmake/buildDependencies.cmake`:

- Components: `alpaka_TESTS`, `alpaka_DOCS`, `alpaka_BENCHMARKS`,
  `alpaka_EXAMPLES`, `alpaka_HEADERCHECKS`, `alpaka_CLANG_TIDY`.
- Dependencies: `alpaka_DEP_OMP`, `alpaka_DEP_TBB`, `alpaka_DEP_HWLOC`,
  `alpaka_DEP_CUDA`, `alpaka_DEP_HIP`, `alpaka_DEP_ONEAPI`;
  `alpaka_SYSTEM_CATCH2` to use a system Catch2 3.15+ instead of fetching.
- Devices: `alpaka_HOST_Cpu`, `alpaka_HOST_NumaCpu`, `alpaka_CUDA_NvidiaGpu`,
  `alpaka_HIP_AmdGpu`, `alpaka_ONEAPI_Cpu`, `alpaka_ONEAPI_IntelGpu`,
  `alpaka_ONEAPI_NvidiaGpu`, `alpaka_ONEAPI_AmdGpu`.
- Executors: `alpaka_EXEC_*` options and corresponding
  `ALPAKA_DISABLE_EXEC_*` preprocessor macros.
- Build behavior: `alpaka_CXX_STANDARD`, `alpaka_COMPILE_PEDANTIC`,
  `alpaka_FAST_MATH`, `alpaka_FTZ`, `alpaka_SIMD`
  (`DEFAULT|STDSIMD|EMULATION`), `alpaka_CPU_SIMD_BITS`,
  `alpaka_RELOCATABLE_DEVICE_CODE`, `alpaka_LANGUAGE_SEPARATION`.
- Logging: `alpaka_LOG` (`OFF|static|dynamic`), `alpaka_LOG_FUNCTIONS`,
  `alpaka_LOG_INFO`, `alpaka_LOG_DETAIL`, `alpaka_LOG_INDENT`, and
  `alpaka_LOG_STATIC_*` for static channels. Dynamic runtime level is
  `ALPAKA_LOG_DYNAMIC_LVL`.

CI sets:
`-Dalpaka_COMPILE_PEDANTIC=ON -Dalpaka_DOCS=ON -Dalpaka_TESTS=ON
-Dalpaka_BENCHMARKS=ON -Dalpaka_EXAMPLES=ON -Dalpaka_HEADERCHECKS=ON
-Dalpaka_LOG=dynamic -Dalpaka_FAST_MATH=OFF`.

## Tests

- Tests use Catch2 v3 (`Catch2::Catch2WithMain`). Each `.cpp` file under
  `test/unit/**/` becomes its own executable named
  `unit_test_<test-folder>_<file-stem>`, with test cases discovered
  individually by `catch_discover_tests` and run with `-w NoAssertions`.
  CTest's `-R` filter matches the discovered Catch2 test-case names, not the
  executable/target name; use `ctest -N` to list names, run the built
  executable directly for all cases in a file, and pass `--no-tests=error`
  so an empty filter is never reported as success.
- Backend-agnostic tests use `TEMPLATE_LIST_TEST_CASE` with a backend list:

  ```cpp
  using TestBackends = std::decay_t<
      decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

  TEMPLATE_LIST_TEST_CASE("my feature", "[unit]", TestBackends)
  {
      auto device = alpaka::test::getDeviceOrSkipTest(TestType::makeDict());
      // or auto [device, exec] = alpaka::test::getDeviceExecutorOrSkipTest(TestType::makeDict());
  }
  ```

  `alpaka::test::getDeviceOrSkipTest(cfg)` skips when no device is available;
  `alpakaTest/deviceHelper.hpp` also provides `getDeviceExecutorOrSkipTest`
  (returns a tuple `(device, executor)`, also accessible with
  `test::getDevice(deviceExec)` and `test::getExecutor(deviceExec)`) and
  `getDeviceExecutorOrSkipTest`. `allBackends` accepts `enabledDeviceSpecs`
  or `enabledApis`. Include `<alpakaTest/deviceHelper.hpp>` and the Catch2
  headers (`<catch2/catch_test_macros.hpp>`,
  `<catch2/catch_template_test_macros.hpp>`).
- Test patterns: use `meta::ndLoopIncIdx(extents, [&](auto idx){ ... })`
  (`<alpaka/meta/NdLoop.hpp>`) for host-side multidimensional reference loops
  and validate buffers with matching `Vec` indices rather than flattened
  offsets. Build type matrices with `meta::CartesianProduct`/`Concatenate`
  and `TEMPLATE_LIST_TEST_CASE` + `std::apply`; use plain Catch2
  `TEST_CASE`/`STATIC_REQUIRE` for pure host/compile-time checks
  (`concepts::AssignableFrom`, `std::constructible_from`, `sizeof`,
  alignment). `STATIC_REQUIRE(true)` satisfies Catch2 NoAssertions when a
  test only checks device execution availability.
- Kernel failure patterns: warp/atomic/race tests commonly pass a writable
  `IMdSpan<bool>` success flag, have the kernel write `false` on failure
  (`warpCheck(success, cond)`, `ALPAKA_CHECK(success, expr)`, or atomic
  exchange), copy the flag back after `wait(queue)`, and assert it on host.
  `test/unit/warp/utils.hpp` provides `WarpTestBackends`, `warpCheck`,
  `fullMask`/`evenMask`/`singleBit`; `test/unit/event/eventHelper.hpp` provides
  `TriggerKernel`, `detectConcurrentQueue`, and
  `mappedMemTriggerDetection`; `test::executeOnComputeDevice` allocates and
  launches a bool success buffer for kernel-assertion tests.
- Compiler/workaround rules: write kernel/algorithm test functors as named
  structs rather than generic lambdas (CUDA/HIP/nvcc restrictions); keep
  `std::make_tuple` setup lists inside the test body/case rather than shared
  helper functions when nvcc is a target; split heavy template instantiations
  into separate translation units to limit compiler memory; put compiler-ICE
  regression tests in their own `test/unit/<component>/*.cpp` with a comment
  naming affected compiler versions, issue number, and required call order.
  API-dependent expectations may branch on `queue.getApi() != api::host` or
  gate tests on enabled device specs instead of hard-coding backend lists;
  SYCL double-precision tests must skip when unsupported.
- Use `CHECK`/`REQUIRE`/`STATIC_REQUIRE` and `alpaka::test` helpers
  (`mathHelper.hpp`, `testMacros.hpp`) where appropriate. `testMacros.hpp`
  provides `CHECK_MESSAGE` and `REQUIRE_MESSAGE`; `UNSCOPED_INFO` and
  `onHost::demangledName(...)` label parameterized cases. Avoid function
  pointers in device test helpers (captureless/typed functors are portable).
- Tests are compiled only for enabled backends/executors. Do not assume a GPU
  is present; use `SKIP` via the helper. Do not hard-code warp size or thread
  count; query device properties or use `onAcc::makeIdxMap`.
- API-parity review: every public feature must work on all supported APIs and
  device kinds, including `api::host`. Reject changes that only work on CUDA,
  HIP, oneAPI, or only on GPU devices unless the change is explicitly a narrow
  native-interaction interface and documents that limitation, for example that
  a native handle/task interface has no host API meaning. For a new kernel,
  algorithm, example, or benchmark, inspect changed sources for
  `ALPAKA_LANG_CUDA`, `ALPAKA_LANG_HIP`, `ALPAKA_LANG_SYCL`,
  `ALPAKA_LANG_ONEAPI`, `#if __CUDA_ARCH__`/`__HIP_DEVICE_COMPILE__`, and
  `Spec<api::...>` kernel specializations. They must be intentional, limited
  to a backend primitive or native interop, and accompanied by a complete
  portable implementation. Prefer one generic kernel plus a host-side launch
  heuristic based on device properties over separate CUDA/CPU kernels.
- Add a test in the directory matching the changed component: `algorithm`,
  `atomic`, `block`, `concepts`, `core`, `cvecKernelCall`, `device`,
  `deviceGlobalMem`, `dict`, `event`, `fn`, `frame`, `handle`, `interface`,
  `intrinsic`, `kernel`, `math`, `mem`, `platform`, `precision`, `queue`,
  `rand`, `sharedMem`, `simd`, `tuple`, `utility`, `vec`, `wait`, `warp`.

## Docs snippets

- `docs/snippets/example/*.cpp`, `docs/snippets/cheatsheet/cheatsheet.cpp`,
  and `docs/snippets/dataStorage/*.cpp` are built and tested with
  `-Dalpaka_DOCS=ON`. Snippet tests use `docsTest.hpp` which defines
  `docs::test::TestBackends` from
  `onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors)`.
- `.rst` files include ranges via `literalinclude` between
  `// BEGIN-TUTORIAL-<marker>` and `// END-TUTORIAL-<marker>` comments (or
  other marker prefixes such as `BEGIN-EXAMPLE-`, `BEGIN-CHEATSHEET-`,
  `BEGIN-DATASTORAGE-`). Keep marker comments intact when editing snippets.
- The FetchContent example in `docs/snippets/fetchContent/` is configured as a
  separate CMake project at build time and registered as test `fetchContent`.
- Documentation build (Sphinx/Doxygen) is described in
  `docs/source/contribution/sphinx.rst`; it is separate from compiling
  snippets with `alpaka_DOCS=ON`.

## Header checks, clang-tidy, sanitizers

- `-Dalpaka_HEADERCHECKS=ON` builds `headerCheck/src/main.cpp` variants that
  include public headers in isolation; use it after adding a public header or
  changing header dependencies.
- `-Dalpaka_CLANG_TIDY=ON` enables clang-tidy checks through
  `clangTidy/CMakeLists.txt` and `.clang-tidy`.
- Sanitizer presets configure ASAN/TSAN/LSAN/UBSAN with suppressions in
  `sanitizer/`. Run the relevant `ctest --output-on-failure --no-tests=error`
  after building.
- `alpaka_COMPILE_PEDANTIC=ON` adds strict warning flags used by CI.

## Pre-commit and formatting

`.pre-commit-config.yaml` runs:

- clang-format v20.1.8 for `.cpp`/`.hpp` using `.clang-format`
- gersemi for CMake, shfmt and shellcheck for shell, ruff and pylint/mypy for
  Python
- no-commit-to-branch for `dev_v3.x`
- check-merge-conflict, trailing-whitespace (excluding markdown/rst),
  end-of-file-fixer, check-yaml, mixed-line-ending, executable/symlink checks
- forbid-tabs/remove-tabs (excluding rst), forbid-crlf/remove-crlf
- local ASCII check for C/C++ files
  (`script/git_pre_commit/check_for_non_ascii.py`)
- local `#pragma once` check for `.hpp`
  (`script/git_pre_commit/check_pragma_once.sh`)

Install the hooks once in the clone with `pre-commit install`, then run
`pre-commit run --all-files --show-diff-on-failure` before reporting a change,
or `pre-commit run --files <paths>` for a narrow edit. Do not commit directly
to `dev_v3.x`; the hook blocks it.

## CI and helper scripts

- `.github/workflows/ci.yml` runs `pre-commit` and a matrix of compilers and
  backends (GCC 12-15, Clang 17-21, CUDA 12.5-13.3, ROCm 6.2-7.2, oneAPI
  2025.1-2026.0, TBB, SIMD emulation, hwloc off). It exports `APCI_*` variables
  and calls scripts under `script/ci/`.
- `script/ci/configure.sh`, `build.sh`, and `test.sh` are the CI entry points
  for each matrix entry; inspect them rather than duplicating their flags.
- `script/create-single-header.sh` generates the single-header artifact;
  `script/job_generator/` maintains CI job generation.
- When a toolchain is absent locally, state which preset/backend was not run.
  Host CPU tests and docs snippet builds are the minimum local verification for
  generic changes; accelerator-specific changes need the corresponding
  toolchain or explicit "not run" reporting.
