# Getting started

## Requirements

Only a C++20 compiler is mandatory: the library itself has no
dependency. The oldest releases known to compile the headers are GCC
10, Clang 12, Visual Studio 2019 16.11, CUDA 12.3 and ROCm 5.3. The
CUDA releases before 12.3 are not supported. In a template, the host
code of nvcc 12.0 loses the designated initializers of a configuration
that follow a skipped member, and the host and the device then run two
configurations, without a message. nvcc 12.1 does not match the partial
specializations that hold the body of a solver, and the host code of
nvcc 12.2 loses template arguments of that base class: neither builds
the solvers. On NVIDIA GPUs, the barrier that CooperativeLUpp deduces
for a group of threads needs sm_70 or newer.
Adding the source tree to a CMake project, installing it, and building
the tests and examples need CMake 3.21 or newer.
Running every example additionally needs an OpenMP runtime, oneTBB or
nvc++ for the parallel STL on the CPU cores, a CUDA or HIP toolchain, a
SYCL compiler and a parallel STL offload compiler.

## Consuming the library

TDLS is header-only. It can be consumed in three ways.

Copy the `include/` directory into a project and add it to the
include path.

Add the source tree as a subdirectory, or through FetchContent:

```cmake
add_subdirectory(tdls)
target_link_libraries(my_target PRIVATE tdls::tdls)
```

Install it, then use `find_package`:

```sh
cmake -S . -B build -DTDLS_BUILD_TESTS=OFF -DTDLS_BUILD_EXAMPLES=OFF
cmake --install build --prefix /opt/tdls
```

```cmake
find_package(tdls REQUIRED)
target_link_libraries(my_target PRIVATE tdls::tdls)
```

The install tree is found through `CMAKE_PREFIX_PATH` or `tdls_DIR`
(`<prefix>/lib/cmake/tdls`). TDLS is also available from the develop
branch of the Spack package repository: `spack install tdls`.

In every case, include the umbrella header:

```cpp
#include <tdls/tdls.hpp>
```

Finer-grained headers exist for the individual pieces
(`tdls/solvers/tiled_lupp/solver_static.hpp`,
`tdls/solvers/tiled_lupp/solver_dynamic.hpp`,
`tdls/solvers/cooperative_lupp/solver_static.hpp`,
`tdls/solvers/cooperative_lupp/solver_dynamic.hpp`,
`tdls/solvers/arrowhead_lupp/solver_static.hpp`,
`tdls/solvers/arrowhead_lupp/solver_dynamic.hpp`,
`tdls/tfel/adaptors.hpp`).

The headers compile as plain C++ under every programming model. Under
CUDA and HIP the entry points decorate themselves: nothing has to be
defined. On AMD GPUs, declare the block size of the kernels that call
the solvers (`__launch_bounds__(128)`, or `--gpu-max-threads-per-block`
for a whole translation unit). Without it, HIP assumes blocks of 1024
threads and caps every thread at 128 vector registers, and the
one-thread solvers spill to scratch memory: 2.8 to 12 KB per thread on
ArrowheadLUpp kernels with a border of 12 and 30 blocks of 6 (ROCm
clang, gfx90a and gfx942). Blocks of 128 threads allow 256 vector
registers and 256 accumulation registers: the float kernels then spill
at most 1.1 KB, the double ones still 2.8 to 9.9 KB. The version is
exposed by `TDLS_VERSION_MAJOR`,
`TDLS_VERSION_MINOR`, `TDLS_VERSION_PATCH`, `TDLS_VERSION_STRING` and
the comparable `TDLS_VERSION`.

## Building the tests and examples

Both are ordinary CMake targets, enabled by default when TDLS is the
top-level project and disabled when it is consumed through
`add_subdirectory` (options `TDLS_BUILD_TESTS` and
`TDLS_BUILD_EXAMPLES`):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target check   # build and run everything
ctest --test-dir build -L solvers    # rerun the library test suites
ctest --test-dir build -L examples   # rerun the self-checking examples
ctest --test-dir build -L snippets   # rerun the documentation snippets
```

Tests and examples stay out of the default `all` target, as in Eigen
or TFEL: `check` builds and runs them, `buildtests` only builds them.
In the Release configuration the test suites compile at `-O3`, the
level of the Release builds that use the library.
`TDLS_TESTS_OPTIMIZATION` changes that flag with GCC and Clang (MSVC
keeps its Release flags): `-O1` builds the fully unrolled solver
templates faster.

The OpenMP examples build when an OpenMP runtime is found, the
parallel STL examples when the compiler offers a backend (nvc++, or
libstdc++ with oneTBB). The GPU examples are opt-in: set
`TDLS_BUILD_CUDA_EXAMPLES` or `TDLS_BUILD_HIP_EXAMPLES` to ON, and the
requested toolchain becomes mandatory (point `CMAKE_CUDA_COMPILER` /
`CMAKE_HIP_COMPILER` at a compiler outside the `PATH`).
`CMAKE_CUDA_ARCHITECTURES` defaults to `native` with CMake 3.24 or
newer, so set it explicitly when the build machine has no device. At
run time the GPU examples report themselves as skipped when no device
is present. The SYCL
examples are opt-in through `TDLS_BUILD_SYCL_EXAMPLES`: the C++
compiler must then accept the SYCL flags, `-fsycl` by default with
icpx, overridable through `TDLS_SYCL_FLAGS`. No device is needed to
build them; at run time they report themselves skipped when no SYCL
device is present. The parallel STL examples run on a GPU with
`TDLS_BUILD_STDPAR_DEVICE_EXAMPLES`: the offload is a matter of
compiler flags, stated in `TDLS_STDPAR_DEVICE_FLAGS` (`--acpp-stdpar`
with AdaptiveCpp, `-stdpar=gpu` with nvc++, `--hipstdpar` with the
ROCm clang, `-fsycl -fsycl-pstl-offload=gpu` with icpx).
The TFEL snippets of the documentation are opt-in through
`TDLS_BUILD_TFEL_SNIPPETS`. They require TFEL 5.2 or newer, found by
`find_package(TFELMath)`.

## A first solve

TiledLUpp makes the first call: one thread solves the system, with no
setup. The configuration is the default one.

```cpp
#include <tdls/tdls.hpp>

// dimension 9, default configuration
using Solver = tdls::TiledLUppSolverStatic<double, 9>;

double M[9 * 9] = /* the matrix, row-major */;
double y[9]     = /* the right-hand side */;
int piv[9];

// every operand is a caller-local array: the residency booleans are
// true and the strides, the 1s, are ignored at compile time
const bool ok = Solver::solve_inplace<true, true, true>(M, 1, piv, 1, y, 1);
// M holds the factors and y the solution; false means a singular matrix
```

The {doc}`TiledLUpp <tiled_lupp/index>` page explains the
configuration and the entry points. The
{doc}`CooperativeLUpp <cooperative_lupp/index>` page does the same for
the groups of threads, and the {doc}`ArrowheadLUpp <arrowhead_lupp/index>`
page for the arrowhead systems, whose shape and storage come with the
call.

## Calling convention

One call solves one system. Every operand is a raw pointer pre-offset
by the caller plus one runtime element stride: the solvers never see a
global thread index or a batch layout. The compile-time solvers also take
each stride as a template argument, `tdls::dynamic_stride` by default; a
stride known at compile time, 1 in AoS for instance, is given there and
the function argument is then ignored. A CooperativeLUpp call is made
by every thread of a group, and only sees the rank of the thread in
its group. The same (pointer, stride) pair covers the three batch
layouts. The table gives it for system b of a batch of B systems. g is
the base pointer of the batch buffer. M is the element count of one
object: N * N for a matrix, N for a right-hand side or a pivot.

| layout           | pointer of system b   | element stride |
|------------------|-----------------------|----------------|
| AoS              | `g + b*M`             | `1`            |
| SoA              | `g + b`               | `B`            |
| AoSoA of width W | `g + (b/W)*M*W + b%W` | `W`            |

An AoSoA batch is padded to a multiple of W systems, so that every
block is full and the stride stays uniform. The SoA and AoSoA layouts
both give memory coalescence on GPU.

The scalar type `T` is `float`, `double` or `long double`.

The factorizing entry points return `false` on a singular matrix, and
those of the runtime ArrowheadLUpp solver also on a shape they reject,
`valid(shape, nrhs)` being false. `solve_inplace_streamed_or_tangent`
returns a `StreamedOutcome` instead: `solved`, `tangent`, or `singular`
where the others return `false`. As in LAPACK, the verdict tests the
pivots, not the conditioning. A matrix that holds a NaN or an infinite is
refused, the right-hand side is not tested. The return value is
`[[nodiscard]]`.
The substitutions return nothing: they cannot fail on a factorization
that succeeded.

The flat element index of an object (N*N for a matrix) must stay below
2^31. Element offsets, index times stride, are computed in 64-bit
arithmetic: a batch may exceed 2^32 elements, as a SoA batch over 32 GiB
of doubles does on a large GPU. The stride between the columns of a
multi right-hand-side block, the dimension times the number of systems
in SoA, is a 64-bit integer (`std::size_t`) in TiledLUpp and in
ArrowheadLUpp.
