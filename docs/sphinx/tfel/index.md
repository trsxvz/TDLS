# TFEL interoperability

## How it works

The adaptors of `tdls/tfel/adaptors.hpp` are designed for the
`tfel::math` objects. Their free functions accept them directly and
infer everything the raw interface needs: the scalar type, the
dimension (at compile time or at run time), the strides and, on the
fixed-size path, the residency booleans.

The detection is purely structural: TDLS names and includes nothing
from `TFEL`, so the library stays dependency-free, and any type
following the `TFEL` protocol is accepted. Three shapes are recognized:

- contiguous fixed-size objects and views, exposing `data()` and an
  `indexing_policy` type with constexpr extents (this matches
  `tfel::math::tmatrix`, `tfel::math::tvector` and `tfel::math::View`,
  among others): they resolve the compile-time TiledLUpp solver;
- element-strided views, exposing their runtime stride either through
  a `data()` member returning a (pointer, stride) pair (this matches
  `tfel::math::StridedView`) or through a `stride()` /
  `getStride()` member next to a plain `data()`;
- runtime-sized objects, whose indexing policy carries its extents as
  data members and reports a zero extent when default-constructed
  (this matches `tfel::math::matrix` and `tfel::math::vector`). They
  resolve the runtime TiledLUpp solver, the dimension read from the
  object. The extents cannot be checked at compile time on this path:
  the matrix must be square and every vector extent must match its
  dimension, as everywhere in the raw API.

The elements of a `tfel::math::ViewsArray` (the result of `map_array`)
are themselves `View` objects and are accepted individually.

Residencies are inferred per argument (contiguous object: internal;
strided view: external) and can be mixed freely in one call. Two
shapes are rejected at compile time with an explicit message:

- row-strided sub-matrix views, whose row stride cannot be expressed
  by the single-stride addressing: the result of
  `tfel::math::tmatrix::submatrix_view()`, or of
  `tfel::math::map_derivative()`, which maps a derivative block inside
  a larger jacobian;
- gather views holding one pointer per component (this matches
  `tfel::math::ScatteredView`, built by `map_scattered()` from an array
  of pointers), which expose no `data()` at all.

`TFEL` stores matrices row-major and the adaptors follow that
convention: a configuration selecting the column-major layout is
rejected at compile time.

The operations of the raw interface keep their names: `factorize`,
`solve`, `solve_inplace`, `substitute`, `substitute_inplace`,
`substitute_canonical`, and the two halves of `solve_inplace` on one
right-hand side, `factorize_forward_inplace` and
`backward_inplace_multirhs`. The pivot is an `int` pointer or array, or a
dense `int` object. The factorizing entry points return `false` on a
singular matrix, as in the raw interface. The out-of-tile counter is
available here too: `factorize`, `factorize_forward_inplace`, `solve`
and `solve_inplace` take an optional trailing `int&`.

For other types the detection can be overridden by specializing
`tdls::storage_traits`.

## TiledLUpp snippets

The adaptors on real `tfel::math` objects, one snippet per object kind
and per entry point. Each one is a complete program, shown between the
two markers of its source under `docs/snippets/tfel/`, and checked at
the end. They are built with `TDLS_BUILD_TFEL_SNIPPETS`, against TFEL
5.2 or newer, found by
`find_package(TFELMath)`, and run under the `snippets` label.

The objects are declared in the shown code, since their types are the
point. The default configuration applies unless the snippet says
otherwise: tiles of 4, so the 4 x 4 systems are a single tile.

```{toctree}
:maxdepth: 1

tiled_lupp_snippets/fixed_size_objects
tiled_lupp_snippets/runtime_sized_objects
tiled_lupp_snippets/views
tiled_lupp_snippets/blocks_of_right_hand_sides
tiled_lupp_snippets/rejected_shapes
```

## CooperativeLUpp snippets

The CooperativeLUpp solvers have no adaptors. An adaptor serves the
object of one thread: the MFront behaviours build their jacobian in one
thread per integration point, and the TiledLUpp adaptors solve it in
place. A CooperativeLUpp system is shared by a group of threads, each
holding some of its vectors, columns under the row-major layout of
TFEL. Using it in a behaviour means building the vectors of each thread
in that thread, and launching a group of threads per integration
point. That is a change of the generated code and of
the launch, which an adaptor cannot hide.

The TFEL objects still pass through the raw interface. Their storage is
contiguous and row-major, so their `data()` pointer and a stride of 1
make valid operands. The snippets are built and run as the TiledLUpp
ones.

```{toctree}
:maxdepth: 1

cooperative_lupp_snippets/raw_interface
```

## ArrowheadLUpp snippets

The ArrowheadLUpp solvers have no adaptors either. The jacobian of an
MFront behaviour is a `tmatrix` stored row-major and contiguously: it
is the Full storage of the arrowhead matrix, and its `data()` pointer
with a stride of 1 is a valid operand, internal or external. The shape
comes from the behaviour (the phases of a polycrystal, the surfaces of
an Iwan model), never from the object, so it is passed as with the raw
interface.

The Packed storage holds the pattern entries only, the least memory
with Csr. It needs the derivatives written at the indices of
`ArrowheadStorageMap`, into a `tvector` for instance: a change of the
code that builds the jacobian, which an adaptor cannot hide.

```{toctree}
:maxdepth: 1

arrowhead_lupp_snippets/raw_interface
```
