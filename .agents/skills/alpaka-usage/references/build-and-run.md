# Building and running alpaka applications

## Using alpaka from CMake

Installed alpaka or a package in `CMAKE_PREFIX_PATH`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(myApp LANGUAGES CXX)

find_package(alpaka REQUIRED)
add_executable(myApp main.cpp)
target_link_libraries(myApp PRIVATE alpaka::alpaka)
alpaka_finalize(myApp)
```

Source tree without installation:

```cmake
add_subdirectory(<path-to-alpaka> "${CMAKE_BINARY_DIR}/alpaka")
add_executable(myApp main.cpp)
target_link_libraries(myApp PRIVATE alpaka::alpaka)
alpaka_finalize(myApp)
```

`alpaka_finalize(target)` applies the compile features, include paths, language
settings, and backend link requirements known to the alpaka CMake package.
Do not skip it.

## Common CMake options

- `alpaka_DEP_CUDA=ON` enables the CUDA API when a CUDA toolkit is available.
- `alpaka_DEP_HIP=ON` enables the HIP API when ROCm/HIP is available.
- `alpaka_DEP_ONEAPI=ON` enables oneAPI/SYCL.
- `alpaka_DEP_OMP=ON` enables the OpenMP CPU executor (`exec::cpuOmpBlocks`).
- `alpaka_DEP_TBB=ON` enables the TBB CPU executor (`exec::cpuTbbBlocks`).
- `alpaka_DEP_HWLOC=ON` enables NUMA CPU support (`deviceKind::numaCpu`).
- `alpaka_TESTS=ON`, `alpaka_EXAMPLES=ON`, `alpaka_BENCHMARKS=ON`,
  `alpaka_DOCS=ON`, `alpaka_HEADERCHECKS=ON`, `alpaka_CLANG_TIDY=ON` build
  the corresponding repository parts.
- Device-specific switches include `alpaka_HOST_Cpu`, `alpaka_HOST_NumaCpu`,
  `alpaka_CUDA_NvidiaGpu`, `alpaka_HIP_AmdGpu`, `alpaka_ONEAPI_Cpu`,
  `alpaka_ONEAPI_IntelGpu`, `alpaka_ONEAPI_NvidiaGpu`, `alpaka_ONEAPI_AmdGpu`.
- Executor switches include the `alpaka_EXEC_*` options, for example
  `alpaka_EXEC_CpuSerial`, `alpaka_EXEC_CpuOmpBlocks`,
  `alpaka_EXEC_TbbBlocks`, `alpaka_EXEC_GpuCuda`, `alpaka_EXEC_GpuHip`,
  `alpaka_EXEC_OneApi`.
- `alpaka_COMPILE_PEDANTIC=ON` turns on strict warnings used by CI.
- `alpaka_SIMD=DEFAULT|STDSIMD|EMULATION`, `alpaka_CPU_SIMD_BITS`,
  `alpaka_FAST_MATH`, `alpaka_FTZ`, `alpaka_RELOCATABLE_DEVICE_CODE` and
  `alpaka_LANGUAGE_SEPARATION` control lower-level behavior.

Explicit device specification strings in examples/CMake application code use
`api:deviceKind`, for example `host:cpu`, `cuda:nvidiaGpu`, `hip:amdGpu`,
`oneApi:intelGpu`, `oneApi:cpu`, `oneApi:nvidiaGpu`, `oneApi:amdGpu`.

## Building the alpaka repository

Presets are defined in `CMakePresets.json` (list them with
`cmake --list-presets`):

```bash
cmake --preset rel-host-cpu-gcc
cmake --build --preset rel-host-cpu-gcc
ctest --preset rel-host-cpu-gcc --no-tests=error
```

The host CPU preset configures Release builds with OpenMP support and enables
`alpaka_TESTS`, `alpaka_EXAMPLES`, `alpaka_BENCHMARKS`, and `alpaka_DOCS`
through the default preset chain. For a quick targeted build use:

```bash
cmake -S . -B build/host -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -Dalpaka_TESTS=ON -Dalpaka_EXAMPLES=ON \
  -Dalpaka_DEP_OMP=ON
cmake --build build/host --parallel -t vectorAdd
./build/host/example/vectorAdd/vectorAdd
```

Build all test targets before running them, then run all tests with
`cmake --build build/host --parallel` followed by
`ctest --test-dir build/host --output-on-failure --no-tests=error`;
Debug presets include `dbg-host-cpu-gcc`, `dbg-host-cpu-clang`,
`dbg-cuda-nvcc-gcc`, `dbg-hip`, `dbg-oneapi-cpu`, and `dbg-oneapi-gpu`.
Sanitizer presets exist only for host CPU configurations:
`dbg-host-cpu-gcc-{asan,tsan,lsan,ubsan}` and
`dbg-host-cpu-clang-{asan,tsan,lsan,ubsan}`, plus matching
`dbg-host-numacpu-*` variants; there are no CUDA, HIP, or oneAPI sanitizer
presets.

Direct compiler invocation without CMake (host serial only) needs
`-std=c++20` and `-I<alpaka>/include`. TBB and hwloc are detected from headers;
if their link flags are not supplied, define `ALPAKA_DISABLE_TBB` and disable
NUMA/HWLOC detection or use CMake so the target receives the correct link
libraries.

## Where to learn from in the alpaka repository

- `example/tutorial/src/00_enumerate.cpp` .. `07_chunkedData.cpp`: guided
  device selection, queues, memory, views, kernels, CUDA-like kernels, and
  chunked frames.
- `example/vectorAdd/src/vectorAdd.cpp`: end-to-end vector addition with host
  and device buffers and `SimdAlgo`.
- `example/heatEquation2D`, `example/grayScale`, `example/nBody`,
  `example/randomInit`: complete multi-step applications using stencil views,
  kernels, shared memory, random numbers, and events.
- `benchmark/babelstream` and `benchmark/HACCmk`: performance-oriented
  kernels and benchmark harness style.
- Portable benchmarks put tuning in a host-side launch heuristic: keep one
  generic SIMD kernel for all backends and choose a `FrameSpec` from
  `DeviceProperties` without backend-specific kernels. Prefer `FrameSpec`
  everywhere; it allows multiple elements per frame and CPU executors loop
  over them. `ThreadSpec` is only for the rare exact physical thread-control
  kernel.
- `example/scan` shows block/warp scan implementations, executor/vendor
  comparisons, `IdxRange` stepping, and optional vendor library paths
  (`queue.getNativeHandle()`, `ALPAKA_HAS_CUB`/`ALPAKA_HAS_HIPCUB`);
  `example/vendorApi` shows `ALPAKA_FN_SYMBOL` policies/registration;
  `example/boundaryIter` shows boundary/halo direction iteration.
- `docs/snippets/example/*.cpp`: small compilable documentation snippets for
  devices, queues, memory, kernels, shared memory, atomics, synchronization,
  math, events, random, warp, intrinsics, vendor interop, SIMD kernels, and
  kernel function symbols.
- `docs/source/tutorial/*.rst`: narrative tutorials aligned with the snippets.
- `docs/source/basic/cheatsheet.rst` and
  `docs/snippets/cheatsheet/cheatsheet.cpp`: compact syntax reference.
- `test/unit/**/*.cpp`: executable examples of expected behavior for every
  component.
