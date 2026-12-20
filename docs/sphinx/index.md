# TDLS: Tiny Device-callable Linear Solvers

TDLS is a header-only C++20 library of direct solvers for small
general linear systems, and for the arrowhead systems built from them.
It is written to be callable from device code:
one thread, or a group of threads, solves one system, on CPU as well as
inside a CUDA, HIP, SYCL, Kokkos, RAJA, OpenMP, OpenACC or parallel STL
kernel. The solvers are designed for maximum GPU performance. The
library has no dependency.

TDLS is designed to be embedded in
[TFEL/MFront](https://github.com/thelfer/tfel). The TiledLUpp solvers
accept the `tfel::math` objects directly, without including TFEL.

## Solvers

TDLS implements three solver families, all LU factorizations with
partial pivoting, each in a compile-time and a runtime variant of the
dimension (of the shape, for ArrowheadLUpp):

- {doc}`TiledLUpp <tiled_lupp/index>`: one thread per system, logical
  pivoting on a tile grid.
- {doc}`CooperativeLUpp <cooperative_lupp/index>`: a group of threads
  per system, each thread holding some of its vectors (columns under the
  row-major layout, rows under the column-major one), synchronized by a
  barrier deduced from the compilation target or provided by the
  caller. Derived from
  [MAGMA](https://github.com/icl-utk-edu/magma/blob/v2.10.0/magmablas/zgesv_batched_small.cu).
- {doc}`ArrowheadLUpp <arrowhead_lupp/index>`: one thread per arrowhead
  system, a border coupled to diagonal blocks that never couple to each
  other, solved by static condensation in a time linear in the number
  of blocks. Built on TiledLUpp, which solves its blocks and its border
  system.

## Documentation map

- {doc}`getting_started`: requirements, installation, building the
  tests and examples, a first solve, and the calling convention shared
  by every solver.
- {doc}`TiledLUpp <tiled_lupp/index>`: how the solvers work, their
  configuration, and their snippets: one entry point per snippet, on a
  small system.
- {doc}`CooperativeLUpp <cooperative_lupp/index>`: the same for the
  family of the groups of threads.
- {doc}`ArrowheadLUpp <arrowhead_lupp/index>`: the same for the
  arrowhead systems, with their storages.
- {doc}`TFEL interoperability <tfel/index>`: how the `tfel::math`
  objects are accepted, with snippets per solver family.
- {doc}`tests`: the method, the generic suites, then the suites and
  the example programs of each solver family. The examples are complete
  programs solving a physical problem on every execution scale.
- {doc}`api_reference`: the Doxygen reference of the headers.
- {doc}`changelog`: the notable changes of each version, the
  unreleased ones first.
- {doc}`ai_usage`: the use of AI assistants in the project.

```{toctree}
:maxdepth: 2
:hidden:

Overview <self>
getting_started
tiled_lupp/index
cooperative_lupp/index
arrowhead_lupp/index
tfel/index
tests
api_reference
changelog
ai_usage
```
