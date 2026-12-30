# TDLS: Tiny Device-callable Linear Solvers

[![ci](https://github.com/trsxvz/TDLS/actions/workflows/ci.yml/badge.svg)](https://github.com/trsxvz/TDLS/actions/workflows/ci.yml)
[![doxygen](https://github.com/trsxvz/TDLS/actions/workflows/doxygen.yml/badge.svg)](https://trsxvz.github.io/TDLS/main/api/index.html)
[![docs](https://github.com/trsxvz/TDLS/actions/workflows/docs.yml/badge.svg)](https://trsxvz.github.io/TDLS/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)](https://en.cppreference.com/cpp/20)
[![spack](https://img.shields.io/spack/v/tdls)](https://packages.spack.io/package.html?name=tdls)

TDLS is a header-only C++20 library of direct solvers for small
general linear systems, and for the arrowhead systems built from them.
It is written to be callable from device code:
one thread, or a group of threads, solves one system, on CPU as well
as inside a CUDA, HIP, SYCL, Kokkos, RAJA, OpenMP, OpenACC or parallel
STL kernel. The solvers are designed for maximum GPU performance. The
library has no dependency.

Three solver families are available, all LU factorizations with
partial pivoting:

- TiledLUpp: one thread per system, logical pivoting on a tile grid.
- CooperativeLUpp: a group of threads per system, each thread holding
  some of its vectors (columns under the row-major layout, rows under
  the column-major one), so that a group reads consecutive addresses in
  both layouts, synchronized by a barrier deduced from the compilation
  target or provided by the caller; a single thread is a valid group.
  Derived from
  [MAGMA](https://github.com/icl-utk-edu/magma/blob/v2.10.0/magmablas/zgesv_batched_small.cu).
- ArrowheadLUpp: one thread per arrowhead system, a border coupled to
  diagonal blocks that never couple to each other, such as the Newton
  systems of the implicit integration of a polycrystal; static
  condensation, in a time linear in the number of blocks, built on
  TiledLUpp, which solves the blocks and the border system; blocks
  failing a pivot check are eliminated with the border rows in a second
  pass.

Here is a first solve with each family:

```cpp
#include <tdls/tdls.hpp>

// Each call solves M x = y in place, the solution overwrites y; false means a singular matrix.
// The booleans tell whether y, piv (or work) and M are local to the thread; the 1s are strides.
// The configurations are the default ones: the tuning parameters are left to the documentation.

// TiledLUpp: one thread solves a system of dimension 9
using Tiled = tdls::TiledLUppSolverStatic<double, 9>;
bool ok = Tiled::solve_inplace<true, true, true>(M, 1, piv, 1, y, 1);

// CooperativeLUpp: a group of 9 threads solves it, each one calls with its rank tx
using Cooperative = tdls::CooperativeLUppSolverStatic<double, 9>;
ok = Cooperative::solve_inplace<false, false, false>(tx, M, 1, piv, 1, y, 1, work);

// ArrowheadLUpp: one thread solves a border of 12 unknowns and 30 blocks of 6
constexpr tdls::ArrowheadShape shape{.border = 12, .block = 6, .blocks = 30};
using Arrowhead =
    tdls::ArrowheadLUppSolverStatic<double, shape, tdls::ArrowheadLUppConfig<double>{}>;
ok = Arrowhead::solve_inplace<false, false, false>(M, 1, work, 1, y, 1);
```

The tuning parameters of each family are detailed in the documentation:
[TiledLUpp](https://trsxvz.github.io/TDLS/main/tiled_lupp/index.html#configuration),
[CooperativeLUpp](https://trsxvz.github.io/TDLS/main/cooperative_lupp/index.html#configuration),
[ArrowheadLUpp](https://trsxvz.github.io/TDLS/main/arrowhead_lupp/index.html#configuration).

The `tfel::math` objects (matrices, vectors, strided views) can also
be passed directly to the TiledLUpp solvers: the adaptors of
`tdls/tfel/adaptors.hpp` are designed for them and recognize them
structurally, without including `TFEL`.

## Using the library

Copy the `include/` directory into a project, add the source tree as
a subdirectory, or install it and use `find_package`:

```cmake
# source tree, through add_subdirectory or FetchContent
add_subdirectory(tdls)
target_link_libraries(my_target PRIVATE tdls::tdls)

# installed tree (cmake --install, or spack install tdls with the
# develop branch of spack-packages)
find_package(tdls REQUIRED)
target_link_libraries(my_target PRIVATE tdls::tdls)
```

## Tests and examples

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target check   # build and run everything
ctest --test-dir build -L solvers    # rerun the library test suites
ctest --test-dir build -L examples   # rerun the self-checking examples
ctest --test-dir build -L snippets   # rerun the documentation snippets
```

Tests and examples stay out of the default `all` target, as in Eigen
or TFEL: `check` builds and runs them, `buildtests` only builds them.

The examples cover three scientific problems for each solver family,
at four execution scales: sequential, OpenMP, and two GPU placements,
plus SYCL and the parallel STL. The GPU and SYCL examples are opt-in
through `TDLS_BUILD_CUDA_EXAMPLES`, `TDLS_BUILD_HIP_EXAMPLES`,
`TDLS_BUILD_SYCL_EXAMPLES` or `TDLS_BUILD_STDPAR_DEVICE_EXAMPLES`;
nothing probes for a GPU toolchain otherwise.

All the build options (the first three default to ON when TDLS is the
top-level project, OFF when it is consumed through `add_subdirectory`;
the GPU switches and `TDLS_BUILD_TFEL_SNIPPETS` always default to OFF):

| Option | Effect |
|--------|--------|
| `TDLS_BUILD_TESTS` | build the test suites |
| `TDLS_BUILD_EXAMPLES` | build the examples and the documentation snippets |
| `TDLS_INSTALL` | generate the install and `find_package(tdls)` rules |
| `TDLS_TESTS_OPTIMIZATION` | optimization flag of the test suites in the Release configuration (`-O3` by default; `-O1` builds them faster; the suite `contraction` keeps `-O2`; ignored with MSVC) |
| `TDLS_BUILD_CUDA_EXAMPLES` | build the GPU examples with CUDA (the toolchain becomes required) |
| `CMAKE_CUDA_COMPILER` | CUDA compiler to use when `nvcc` is not in the `PATH` |
| `CMAKE_CUDA_ARCHITECTURES` | target GPU architectures (`native` if unset, with CMake 3.24 or newer) |
| `TDLS_BUILD_HIP_EXAMPLES` | build the GPU examples with HIP (the toolchain becomes required) |
| `CMAKE_HIP_COMPILER` | HIP compiler of the AMD toolchain |
| `CMAKE_HIP_ARCHITECTURES` | target GPU architectures (CMake's default if unset: the GPUs that `rocm_agent_enumerator` reports, else the compiler default) |
| `TDLS_BUILD_SYCL_EXAMPLES` | build the SYCL examples (a SYCL compiler such as `icpx` becomes required) |
| `TDLS_SYCL_FLAGS` | SYCL flags of that compiler (`-fsycl` by default; add `-fsycl-targets=...` for AOT) |
| `TDLS_BUILD_STDPAR_DEVICE_EXAMPLES` | build the parallel STL examples for a GPU (an offloading compiler becomes required) |
| `TDLS_STDPAR_DEVICE_FLAGS` | offload flags of that compiler (`--acpp-stdpar`, `-stdpar=gpu`, `--hipstdpar`, `-fsycl -fsycl-pstl-offload=gpu` ...) |
| `TDLS_BUILD_TFEL_SNIPPETS` | build the TFEL snippets of the documentation (TFEL 5.2 or newer becomes required, found by `find_package(TFELMath)`) |

## Documentation

The documentation, including the Doxygen API reference, lives at
<https://trsxvz.github.io/TDLS/>.

The notable changes of each version are recorded in
[CHANGELOG.md](CHANGELOG.md).

## Use of AI

TDLS is developed with the help of AI coding assistants, currently
Claude Opus 5.5 and Fable 5.2 (Anthropic). They are used as tools:
code drafting, refactoring, test scaffolding, documentation editing.
The scientific reasoning is human. The choice of algorithms, the
design of the linear solvers and the interpretation of the
measurements are the author's. All AI-assisted output is reviewed,
tested against the test suites and validated by the author, who takes
full responsibility for it.

Contributions prepared with an AI assistant are welcome under the same
rule: the scientific reasoning and the responsibility for the
correctness of what you submit remain yours.

## License

Copyright (C) 2026 CEA. All rights reserved.

TDLS is publicly released under the BSD 3-Clause License (see the
LICENSE file); CEA may also distribute it under specific licensing
conditions. The kernels of the CooperativeLUpp solvers are derived from
MAGMA and remain subject to the MAGMA license, BSD 3-Clause as well
(see the NOTICE file). TDLS is designed to be embedded in
[TFEL/MFront](https://github.com/thelfer/tfel); the BSD-3-Clause
license places no meaningful restriction on such use.
