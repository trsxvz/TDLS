# Changelog

All notable changes to TDLS are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
versions follow [Semantic Versioning](https://semver.org/). Until 1.0.0
the API may change between minor versions.

## [Unreleased]

### Added

- `inline_functions`, a `tdls::CodegenPolicy` in every family: the
  inlining policy of the functions of a solver, its entry points
  included. `CompilerChoice` (the default) leaves them to the heuristics
  of the compiler, `Forced` inlines every one into its caller on every
  target, `Forbidden` inlines none, for tests and measurements. Under
  `Forced`, each call of an entry point holds a full copy of the solve:
  a program that calls one from many places grows, and its build time
  with it. The three values give the same bits. The compile-time and the
  runtime solvers of the three families follow the knob; ArrowheadLUpp
  also passes it on to its TiledLUpp solvers. A few functions keep
  their attribute under every value: the second pass of ArrowheadLUpp,
  out of line on purpose, the functions of `streamed_out_of_line`, out
  of line on GPU and plain `inline` elsewhere, and the small helpers
  that are always inlined. An attribute cannot depend on a template parameter: the body
  of each solver now lives in a `_body.inc` file next to its header,
  compiled once per value, and the solver inherits the copy its
  configuration names (`solvers/foreach_inlining_policy.inc`).
  `TDLS_NO_INLINE` and `TDLS_FORCE_INLINE` are the attributes of
  `Forbidden` and `Forced`.
- `runtime_indices`, a `tdls::CodegenPolicy` in every family, with two
  new values of the enumeration: how a caller-local array is reached
  where the index is known at run time only, the row of a pivot for
  instance. `Tested` (the default) compares every index of an unrolled
  range with the value, which keeps the array in registers on a GPU,
  where an array indexed at run time goes to the local memory of the
  thread. `Indexed` uses the value as the index. The two values give
  the same bits. In TiledLUpp the knob governs the caller-local arrays
  of a single tile, and the caller-local right-hand sides and solutions
  of a tiled elimination. An operand in memory is indexed under both
  values, as the permutation in place of the substitutions of a tiled
  elimination under `Logical`. In CooperativeLUpp it governs the slot
  of the pivot row under the physical row interchanges. ArrowheadLUpp
  passes it on to its TiledLUpp solvers. The runtime solvers ignore it,
  as they ignore `unroll_loops`.
- Each code generation knob rejects at compile time the values of the
  others: `unroll_loops` and `inline_functions` take `Forced`,
  `CompilerChoice` or `Forbidden`, `runtime_indices` takes `Indexed` or
  `Tested`.
- ArrowheadLUpp: `condensation`, `MinFlops` (the default, unchanged
  behaviour) or `MinTraffic` (`ArrowheadCondensation`), the condensation of
  an accepted block under the row-major layout with the dense coupling.
  `MinFlops` solves the forward stage alone, updates the Schur
  complement by the border multipliers of the pivot check and stores U
  for the recovery; `MinTraffic` runs the whole solve, as the diagonal
  coupling does: more flops, but U neither written nor read again. The
  other paths run the whole solve either way. Measured with `MinTraffic`
  on an RTX 5080: 1.46 to 2.2 times faster streamed with blocks of 6,
  1.1 to 1.6 times stored with the systems one after the other (AoS),
  but 0.72 to 0.77 times in float with the systems interleaved (SoA)
  and blocks of 12; no trend on CPU. The same blocks are refused; the
  solutions differ by rounding errors. Both solvers, bitwise identical
  to each other.
- The compile-time solvers (TiledLUpp, CooperativeLUpp, ArrowheadLUpp)
  take the stride of each strided operand as a template argument too,
  `X_static_stride` beside the function argument `X_stride`,
  `tdls::dynamic_stride` by default, after the other template
  parameters but for the deduced types of the callables. A positive
  value, 1 in AoS or the width of a block in AoSoA, is the stride the
  solver uses, the function argument then ignored: the solver runs as
  if the caller had passed the constant, and the out-of-line parts of
  ArrowheadLUpp (the second pass, `streamed_out_of_line`) receive it as
  a template argument. The calls without these arguments are unchanged,
  but for those that spell out a deduced type (see Changed). A bool
  given by mistake where a stride is now expected converts to 0, which
  is rejected, or to 1, which is accepted as a stride.
- TiledLUpp: `row_interchange`, `Logical` (the default) or `Physical`,
  the knob of CooperativeLUpp. It is the third member of
  TiledLUppConfig, after `tile_size` and `schedule`.
  `Physical` runs the tiled elimination of `Logical`, with the same tile
  size, the same schedule and the same pivots, and exchanges the rows in
  the stored matrix as LAPACK does: the tiles are read and written at
  fixed rows, and the pivot array holds the interchanges. The factors
  (rows reordered) and the solutions are those of `Logical` bit for bit.
  A single tile, a `tile_size` of at least the dimension, is eliminated
  by one kernel of the compile-time solver under both values, in
  caller-local arrays. Under `runtime_indices = Tested` the rows are
  reached through a test of every row index, so that every index is
  known at compile time once the loops are unrolled: on GPU a
  caller-local matrix, its pivots and its
  right-hand sides stay in registers, and an operand in memory is
  loaded before and stored after. The two values then differ in what is
  stored only, and the factors and the solutions are those of the tiled
  elimination over that tile, bit for bit. For small systems: the
  matrix must fit in the registers of a thread. The runtime solver
  eliminates a single tile in place under both values, the rows
  exchanged under `Physical` and reached through the permutation under
  `Logical`. Both solvers, bitwise identical to each other.
- TiledLUpp: `pivot_search`, a `tdls::PivotSearchPolicy`: where the
  pivot of a column is searched. `InColumnDeferred` (the default, see
  Changed) and `InColumnImmediate` search the whole column at every
  column. The first computes the candidates under the diagonal tile for
  the current column only, and eliminates their rows once the tile is
  factored. The second eliminates these rows with each column of the
  tile, in the stored matrix. Both bound every multiplier by the inverse
  of `relative_pivot_threshold`, and run the same operations in the same
  order. The bound of `InColumnImmediate` holds under every compiler.
  `InColumnDeferred` computes a candidate apart from the elimination that
  follows: its bound needs the same bits from the two computations. Where
  the target has an instruction for the fused multiply-add, both use it
  explicitly: in the device code for NVIDIA GPUs, GCC apart, in SPIR-V,
  in the generic mode of AdaptiveCpp, and where the compiler announces
  the instruction (`__FMA__`, `FP_FAST_FMA`, `FP_FAST_FMAF`, or
  `/arch:AVX2` with MSVC). `InColumnDeferred` and `InColumnImmediate` can
  then differ by rounding errors. Elsewhere they give the same bits as
  long as the compiler evaluates both alike. An option that lets the
  compiler reorder the operations (`-ffast-math`, `/fp:fast`, the
  default model of icpx) voids the bound of `InColumnDeferred`, with the
  instruction or without it. So does a compiler that fuses only one of
  the two computations, without announcing the instruction. On a
  candidate that cancels, a multiplier can then exceed the bound, a
  matrix that can be solved can be declared singular, and a solution can
  be wrong without a warning. `InTile` is the search of 0.3.0: the tile
  first, the rows under it only when no entry of the tile reaches
  `oot_pivot_threshold`. The out-of-tile count keeps its meaning under
  `InTile`; under the two others it is the number of pivots taken from a
  row under the tile. Both solvers, with the same bits as long as the
  compiler evaluates both alike.
- ArrowheadLUpp: `block_pivot_search`, the `pivot_search` of TiledLUpp on
  the diagonal blocks, `InTile` by default: the pivots of the blocks do
  not change.
- `TDLS_NO_ICF`, keeping GCC from folding a function with an identical
  one of another instantiation. The functions of
  TiledLUppSolverDynamic that test the dimension against the tile size
  carry it: GCC 10 to 13.3, and 14.1, folded the single-tile code of two
  tile sizes and ran one with the loop bounds of the other (GCC bug
  115277). No cost at run time; empty for GCC 13.4, 14.2 and newer, and
  for the other compilers.
- ArrowheadLUpp: `block_row_interchange`, the `row_interchange` of
  TiledLUpp on the diagonal blocks, `Auto` by default. `Physical`
  factors each block in registers, the block and its right-hand sides
  out of the stack of the thread on GPU; the pivot check, the recovery
  data and the second pass unchanged; the runtime solver makes the same
  choice and runs the same operations, so that both solvers stay
  bitwise identical. `Auto` takes `Physical` up to blocks of 14 in
  float and 10 in double on GPU, 8 in float and 12 in double on CPU,
  long double as double; `Logical`, in tiles, beyond. Measured over
  tiles of 3, blocks that keep their rows: 2 to 6 times faster on the
  recomputed path, 1.1 to 2.9 times streamed, 1 to 1.6 times stored
  (RTX 5080), 1.5 times on CPU (median).
- `RowInterchange::Auto`, the default of the blocks of ArrowheadLUpp
  only: the physical interchanges when the block is small enough to stay
  in registers on the target of the code, the logical ones otherwise.
  TiledLUpp and CooperativeLUpp reject it at compile time, their factors
  being able to cross from the device to the host.
- TiledLUpp: `same_factor_format`, a `constexpr` function of two
  configurations: whether the factors and the pivots written under one
  are read correctly under the other. A factorization and its
  substitutions may thus take different configurations, a tile size each
  for instance, and the caller checks the pair with a `static_assert`.
  `row_interchange` alone fixes the format. The tile size, the schedule,
  the pivot search, the pivot thresholds, the pass width, the code
  generation knobs and the solver leave it unchanged. A substitution
  under the other layout solves the transposed system.
- TiledLUpp: `factorize_forward_inplace`, the first half of
  `solve_inplace`: the factorization with the forward substitution of one
  right-hand side folded in. `backward_inplace_multirhs` with one column
  is the second half. The two calls give the bits of `solve_inplace`
  under one configuration. Each may take its own configuration, provided
  that the two have the same format of the factors and the same layout.
  Both solvers, bitwise identical to each other. The TFEL adaptors have
  both halves, on a vector-like right-hand side.
- `tdls/core/target.hpp`: the one place where TDLS identifies the
  toolchain and the compilation pass (version tests stay where they
  serve): the compiler, the language (CUDA, HIP, SYCL), the side
  of the compilation pass (host, CUDA, NVPTX, AMDGCN, SPIR-V, GCC
  offloading, nvc++, AdaptiveCpp) and the hardware (CPU or GPU). The
  portability macros, the group barriers and the defaults that depend
  on the target read it. `TDLS_TARGET_GPU` (0 or 1) gives the hardware
  those defaults assume; it guesses the GPU where the pass cannot tell
  (the generic mode of AdaptiveCpp, SPIR-V), and `-DTDLS_TARGET_GPU=0`
  overrides the guess.
- ArrowheadLUpp: `solve_inplace_recomputed` of the compile-time solver,
  the blocks asked for twice, once to condense them and once to recover
  their unknowns, nothing of an accepted block stored: no matrix
  storage, the border block given alone, a workspace that holds only
  the refused blocks, at most a capacity of them (`deferred` beyond,
  y untouched). `RecomputedBlock::recovery` tells the provider which call
  it serves. `solve_inplace_recomputed_or_tangent`, the pass of a Newton
  iteration: the tangent when converged, the blocks then asked for once
  and y untouched. Both return a `RecomputedOutcome`: `solved`,
  `tangent`, `singular` or `deferred`. The runtime solver has both, bit
  for bit those of the compile-time one, with
  `recomputed_workspace_size(shape, capacity, nrhs)`, which does not
  grow with the number of blocks, and `valid_recomputed`.
- Documentation: the getting started page asks for the block size of
  the kernels on AMD GPUs, where HIP otherwise assumes blocks of 1024
  threads and the one-thread solvers spill to scratch memory;
  ArrowheadLUpp `block_tile_size` documents the pivoting over the whole
  block, for blocks that pivot.

### Changed

- Breaking: `unroll_loops` is a `tdls::CodegenPolicy` in every family,
  no longer a boolean: `Forced` (the default, `true` before),
  `CompilerChoice` (`false` before) and the new `Forbidden`, whose loops
  carry a pragma that forbids the unrolling, for tests and measurements.
  No behaviour changes: `unroll_loops = true` becomes
  `tdls::CodegenPolicy::Forced`, `unroll_loops = false` becomes
  `tdls::CodegenPolicy::CompilerChoice`.
- Breaking: on GPU, the functions of the solvers are no longer inlined
  by force unless asked: `inline_functions = tdls::CodegenPolicy::Forced`
  gives the previous code. nvcc inlines the whole solve by itself and
  generates the same code either way (checked on TiledLUpp with nvcc
  12.3, 12.4 and 13.0); hipcc, Clang as CUDA compiler and the SYCL
  compilers may keep calls (measured with Clang 18 as CUDA compiler on
  an RTX 5080: 14 to 52 % slower without `Forced`). On CPU nothing
  changes. One exception, on every target: the functions of
  ArrowheadLUpp that carried no attribute now follow the knob, plain
  `inline` by default. The code of nvcc stays the same and the run
  times measured on CPU do not move.
- Breaking: the attribute macro `TDLS_FORCE_INLINE_ALL` is renamed
  `TDLS_FORCE_INLINE`. A build that defines the former must follow.
- Breaking: `TileOperations` and `TiledLUppTileOperations` take the
  inlining policy as a fourth template argument.
- Breaking: the constants and the functions of a solver are those of
  its base class, `tdls::detail::<solver>Impl`, whose name appears in
  the symbols and in the diagnostics. An explicit instantiation of a
  solver no longer instantiates its functions.
- Breaking: the pragma macro `TDLS_UNROLL_FORCE` is renamed
  `TDLS_FORCE_UNROLL`. `TDLS_NO_UNROLL` is its pair, the pragma of the
  `Forbidden` value. A build that defines the former must follow.
- Breaking: the pass width of the TiledLUpp substitutions over several
  right-hand sides is a knob of the configuration,
  `TiledLUppConfig::pass_width`, no longer a template argument of the
  calls, in both solvers and in the TFEL adaptors. The meaning and the
  default (0, one pass) do not change: a call with a width of 3 loses
  that argument, and its configuration sets `.pass_width = 3`. With one
  width in a program, the generated code does not change. Two widths in
  one program are two solvers: the factorization is compiled for each. A
  call left as it was may still compile, with another meaning. In the
  compile-time solver, the former width is read as the compile-time
  stride of the matrix. In the solves that count, of both solvers, a
  former width of 0 or 1 is read as `oot_diagnostics`. In the
  compile-time solver, the argument that followed it is then read as the
  stride. These calls must be searched for. An entry point with one
  right-hand side ignores the knob, and the adaptors no longer reject a
  width on a vector. The factors do not depend on it: configurations that
  differ by it alone can share them. A negative value is rejected at
  compile time.
- Breaking: `factorize` of the TiledLUpp solvers loses `fuse_rhs`, an
  internal hook of `solve_inplace`, and the arguments that served it
  only: `y` and `rhs_stride`, and in the compile-time solver the template
  arguments `internal_rhs` and `rhs_static_stride`. The template arguments
  `A_static_stride` and `piv_static_stride` now follow `oot_diagnostics`.
  `factorize_forward_inplace` replaces the calls that used the hook.
- Breaking: new members sit inside the configurations. In
  TiledLUppConfig, `row_interchange` and `pivot_search` follow
  `schedule`, and `pass_width` follows `singular_floor`. In
  ArrowheadLUppConfig, `condensation` follows
  `condensation_pivot_threshold`, `block_row_interchange` and
  `block_pivot_search` follow `block_tile_size`. A configuration built
  without designated initializers must place them.
- Breaking: in the compile-time solvers of CooperativeLUpp and
  ArrowheadLUpp, the static strides come before the deduced types: the
  barrier of CooperativeLUpp, the callables of ArrowheadLUpp. A call
  that spells out one of these types must pass the strides first,
  `tdls::dynamic_stride` to keep the function arguments.
- Breaking: TiledLUpp takes the largest entry of the whole column as
  pivot by default, as LAPACK does: `pivot_search` defaults to
  `InColumnDeferred`, and `relative_pivot_threshold` to 1 (0.1 before).
  The search of 0.3.0 accepted any entry of the diagonal tile above
  `oot_pivot_threshold`, however large the entries under the tile: the
  multipliers were not bounded there, and the solution lost digits on
  matrices that need a row from under the tile. On other matrices that
  pivot, the solutions move by rounding errors from those of 0.3.0. The
  out-of-tile count changes meaning. `oot_pivot_threshold` and
  `oot_first_acceptable` are read under `InTile` only.
  `pivot_search = tdls::PivotSearchPolicy::InTile` with
  `relative_pivot_threshold = 0.1` gives the search of 0.3.0. The
  default configuration of the TFEL adaptors and the border system of
  ArrowheadLUpp follow the new defaults.
- Breaking: the `tile_size` of TiledLUpp defaults to 4 (3 before):
  tiles of 4 or 5 were the fastest inside implicit MFront behaviours
  (N = 12 to 19, double, RTX 5080), 3 up to 28 % slower at N = 19. The
  default configuration of the TFEL adaptors follows. The solutions move
  by rounding errors from those of 0.3.0.
- Breaking: the `block_tile_size` of ArrowheadLUpp defaults to 4 (3
  before): tiles of 4 are 1.1 to 1.3 times faster from blocks of 14
  (RTX 5080). The solutions of the blocks eliminated by tiles move by
  rounding errors from those of 0.3.0.
- ArrowheadLUpp: `rhs_pass_width` defaults to -1, a width chosen for the
  target: passes of 2 on GPU with the blocks in registers, one pass
  otherwise (0, the former default, still forces one pass).
- TiledLUpp, compile-time solver: under the logical row interchanges, a
  single tile (a `tile_size` of at least the dimension) is eliminated by
  the single-tile kernel (see `row_interchange` above), on every entry
  point and wherever the operands live; it went through the tiled
  elimination before. On a solvable matrix the values do not change:
  verdict, out-of-tile count, permutation, factors and solutions are the
  same bits. After a singular verdict the matrix, the pivot array (still
  a permutation) and the count may differ from before, and the
  right-hand sides are left untouched. Measured, float and double, N = 3
  to 12 on CPU and 3 to 8 on an RTX 5080: with every operand
  caller-local, 1.35 times faster on average with GCC 14, 1.6 to 1.7
  times with Clang 22 and 1.2 to 1.35 times with nvcc 13.0; with every
  operand in memory, the solve is 1.07 times faster with GCC 14 and 1.7
  times with Clang 22, and within 10 % on GPU. Slower cases: with
  GCC 14, the factorization of a matrix in memory, by 10 to 13 % on
  average and by 15 to 33 % from N = 6 (59 % at N = 12 in float under
  `inline_functions = Forced`); the substitution from stored factors
  with a caller-local matrix from N = 6, by 12 to 48 % with GCC 14 and
  up to 4 times with Clang 22 at N = 12; on GPU, the substitution in
  device memory in double, by 8 % at N = 6 and 19 % at N = 8, and the
  factorization of a caller-local matrix at N = 3 in float, by 17 %.
  This path is also that of the border systems of ArrowheadLUpp that
  fit in one tile, of its blocks under
  `block_row_interchange = Logical` that fit in one tile, and of the
  TFEL adaptors on matrices of at most `tile_size` unknowns.
- TiledLUpp, runtime solver: under the logical row interchanges, a
  single tile is eliminated in place by the routines of the physical
  ones, the rows reached through the permutation instead of exchanged;
  it went through the tiled elimination before. On a solvable matrix
  the values do not change. After a singular verdict on a matrix of
  finite entries, both solvers now leave the same matrix, pivot array,
  count and right-hand sides, under both row interchanges. Measured on
  CPU, float and double, N = 3 to 12, every operand in memory: with
  GCC 14, the solve is 1.8 to 1.9 times faster on average, the
  factorization 2.2 times and the substitution 1.15 to 1.2 times; with
  Clang 22, 1.8 to 2.2 times, 2.2 to 2.6 times and 1.35 to 2.3 times;
  no case is slower, and the physical row interchanges keep their
  time. Not timed on GPU. This
  path is also that of the runtime ArrowheadLUpp solver for a border
  system that fits in one tile and for its blocks under
  `block_row_interchange = Logical` that fit in one tile.
- Breaking: by default (`block_row_interchange = Auto`), the blocks of
  ArrowheadLUpp that fit in registers are eliminated there, with the
  pivots of one tile of the size of the block: the solutions of small
  blocks move by rounding errors from those of 0.3.0, and blocks that
  pivot are refused less often.
- Breaking: the oldest CUDA release supported is 12.3 (12.0 before). In
  a template, the host code of nvcc 12.0 loses the designated
  initializers of a configuration that follow a skipped member: the
  host and the device then run two configurations, without a message.
  nvcc 12.1 does not match the partial specializations that hold the
  body of a solver, and the host code of nvcc 12.2 loses template
  arguments of that base class: neither builds the solvers. nvcc 12.3
  has none of these defects.
- Breaking: every solver refuses an infinite pivot, as it refuses a NaN.
  A matrix that holds an infinite, or whose elimination overflows, is
  now declared singular, under every configuration. Before, the entry
  points could return `true`, with a finite solution or not: a system
  with an infinite entry that was solved is now refused. The largest
  finite value is still accepted as a pivot, and the solutions of the
  other systems keep their bits. The second pass of ArrowheadLUpp also
  refuses a pivot row that holds an infinite. TiledLUpp under
  `pivot_search = InTile` now tests a pivot taken from under the tile
  once its row is eliminated, as under `InColumnDeferred`. The
  right-hand side is not tested, nor are the data that ArrowheadLUpp
  keeps to recover its blocks.

### Fixed

- MSVC 19.52 (Visual Studio 18) at /O2: `TDLS_RESTRICT` is now empty
  under MSVC. Its optimizer lost the stores made through a pointer that
  a conditional expression chooses between a `__restrict` parameter and
  a local array: the compile-time factorize of TiledLUpp left a
  caller-local matrix of one unknown and its pivot array unwritten. The
  other compilers see the same code as before.
- A NaN pivot is refused by every solver. The tiled elimination of
  TiledLUpp and both row interchanges of CooperativeLUpp tested
  `pivot < singular_floor`, false for a NaN: they accepted the pivot and
  returned `true` with a solution full of NaN. The single tile of the
  physical row interchanges of TiledLUpp returned `false`. Every test
  now asks the pivot to reach the floor. Every solver then declares
  singular every matrix that holds a NaN. ArrowheadLUpp inherits the
  tests of TiledLUpp, which factors its blocks and its border system.
  Its second pass skips a row whose multiplier is zero, which kept a
  NaN of a pivot row away from that row: it now refuses a pivot row
  that holds a NaN, 1 to 4 % more instructions on a solve that runs the
  second pass, none otherwise. The verdict needs IEEE comparisons:
  `-ffast-math` and `-ffinite-math-only` void it.
- CooperativeLUpp, physical row interchanges with
  `relative_pivot_threshold` below 1, the default included: a NaN in
  place left the pivot search without a row. The compile-time solver
  then exchanged the row in place with a stale record of the workspace,
  and the runtime solver read and wrote one row past the matrix. The row
  in place now keeps the pivot, as under the logical row interchanges,
  and the floor refuses it.
- TiledLUpp documentation: a caller-local matrix does not stay in
  registers on GPU. The logical pivoting writes each tile back at the
  physical rows of the pivot array, known at run time only, so the
  matrix and its pivots live in the local memory of the thread; only
  the working tiles stay in registers. The file documentation, the
  `unroll_loops` knob, the Sphinx page, the test page and the GPU and
  parallel STL examples said otherwise. The `tile_size` and
  `unroll_loops` knobs now give the measurements inside implicit MFront
  behaviours, and `block_row_interchange` those on larger blocks.
- nvc++ 25.11 from -O2 on: wrong solutions, crashes and an internal
  compiler error, now worked around in the code that nvc++ generates
  only. The other compilers see the same code as before, the device
  pass of nvcc included. nvc++ fused loops that depend on each other, on
  the strength of the `__restrict__` of the pointers that the solvers
  pass to one another: TiledLUpp with physical row interchanges and
  ArrowheadLUpp returned wrong solutions. `TDLS_RESTRICT` is now empty
  under nvc++, which also ends the internal error. nvc++ also derived
  the addresses of some loops from a negative index that the loop never
  forms, extended with zeros as `TDLS_STRIDED` extends its index: the
  runtime solvers read 2^32 strides beyond their operands and crashed.
  The index is now extended with its sign under nvc++, which makes every
  address right. At -O3, the device code of nvc++ read the local memory
  out of bounds in the recomputed solve of ArrowheadLUpp with the dense
  coupling. The two loops of that solve now share one block under
  nvc++. Measured with nvc++: the same speed through -stdpar=gpu on an
  RTX 5080, 0 to 5 % slower on one CPU core than the former code, which
  was wrong.

## [0.3.0] - 2026-10-14

### Added

- ArrowheadLUpp, a third solver family: arrowhead (bordered
  block-diagonal) systems, a border coupled to diagonal blocks that
  never couple to each other, solved by static condensation in a time
  linear in the number of blocks. Built on TiledLUpp, which factors the
  blocks and solves the border system. A pivot check bounds the
  multipliers of every block, border rows included
  (`condensation_pivot_threshold`); a refused block is eliminated with
  the border rows in a second pass, so that the solver succeeds
  whenever the matrix is invertible, rounding aside: a pivot below the
  singular floor of TiledLUpp, zero or subnormal, counts as singular. A
  compile-time shape solver and a runtime shape one, bitwise identical
  when the compiler contracts multiply-adds alike in both
  (`-ffp-contract=off`, or `--fmad=false` for nvcc, guarantees it); four
  storages (Full, Packed, Csr, Bsr) addressed through
  `ArrowheadStorageMap`, without index arrays at run time; dense or diagonal couplings; both layouts, each
  with its condensation path. Several right-hand sides through one
  condensation (`solve_inplace_multirhs`, `solve_multirhs`), each
  column bitwise identical to `solve_inplace` on it alone under the
  default `rhs_pass_width` (within rounding errors under another), and
  the border block of the inverse by unit columns of the border
  (`solve_border_canonical_multirhs`), the tangent operator of a
  behaviour loaded through the border; it stores no recovery data, so
  that without `schur_in_place` the matrix comes out unchanged. The
  stride between the columns of a block of right-hand sides,
  `xcol_stride`, is a `std::size_t`, as in TiledLUpp. The runtime
  solver checks the shape first, `valid(shape, nrhs)`, and returns
  false on a shape it rejects. Headers
  `tdls/solvers/arrowhead_lupp/{config,storage_map,solver_static,solver_dynamic}.hpp`,
  included by `tdls/tdls.hpp`. Tests, documentation pages, snippets and
  examples.
- Streamed blocks in both ArrowheadLUpp solvers: the blocks come from a
  provider, called exactly once per block and in order when the solver
  condenses it, instead of a stored matrix (`solve_inplace_streamed`,
  `solve_border_canonical_multirhs_streamed`). A refused block is kept
  for the second pass without being asked for again. In a Newton
  iteration, `solve_inplace_streamed_or_tangent` asks `converged()`
  after the last block and then gives the tangent from the border
  system the pass has just condensed, instead of the correction; it
  returns a `StreamedOutcome`. The results are those of the stored
  entry points, and the runtime solver gives those of the compile-time
  one, bit for bit when the compiler contracts multiply-adds alike in
  the two paths. The streamed path is selected at compile time: the
  stored entry points do not carry it. `streamed_out_of_line`, off by
  default, keeps the streamed entry points of the compile-time solver
  out of line on GPU. Bridge suite, documentation page and snippets.
- `relative_pivot_threshold` in TiledLUppConfig, the knob of
  CooperativeLUpp applied to the diagonal tile: the row in place keeps
  the pivot when it reaches this fraction of the best in-tile candidate
  and `oot_pivot_threshold`. It governs the in-tile choice only: the
  out-of-tile recovery keeps its absolute trigger. The in-tile
  multipliers stay bounded by its inverse, and the solvers enforce the
  range (0, 1] at compile time.
- `forward_inplace_multirhs` and `backward_inplace_multirhs` in both
  TiledLUpp solvers: the two stages of `substitute_inplace_multirhs`
  (L^-1 P B, then U^-1; under the column-major layout U^-T B, then
  P^T L^-T), so that the caller can read or update the intermediate
  columns. In a row they match `substitute_inplace_multirhs` bit for bit.
  `substitute_inplace_multirhs` is now built from the same sweeps;
  existing calls keep their results and their speed.
- `TDLS_FORCE_INLINE_ALL`, inlining forced on every backend, CPU
  included, for helpers factored out of a solver routine.
- `TDLS_NO_INLINE`, keeping a rare path out of line on every backend,
  and `TDLS_NO_INLINE_GPU`, the same on GPU only, the pair of
  `TDLS_FORCE_INLINE_GPU`.
- A device suite of TiledLUppSolverDynamic with dimensions known at
  compile time, built with the GPU example toolchain (see Fixed).
- A device suite of the physical row interchanges of TiledLUpp against
  the logical ones, built with the GPU example toolchain.

### Changed

- Breaking: `TDLS_FORCEINLINE` is renamed `TDLS_FORCE_INLINE_GPU`, the
  pair of `TDLS_FORCE_INLINE_ALL`: the suffix says where the inlining
  is forced. There is no alias: a command-line override of the macro,
  or code that uses it, must use the new name. It now also forces the
  inlining in the device pass of SYCL (`__SYCL_DEVICE_ONLY__`), as
  under CUDA and HIP.
- Element offsets in remote memory, index times stride, are computed in
  64-bit arithmetic (`TDLS_STRIDED`) by every solver. They were 32-bit:
  a batch over 2^32 elements, a SoA batch over 32 GiB of doubles on a
  large GPU, wrapped around silently. Same results bit for bit, no
  perceptible cost.
- The stride between the columns of the multi-right-hand-side entry
  points of TiledLUpp, `xcol_stride`, is a `std::size_t`
  (`TDLS_STRIDED_WIDE`): in SoA, the dimension times the number of
  systems may exceed 2^31. Calls with an int compile unchanged. The
  runtime ArrowheadLUpp solver passes its column strides, block or
  border times the workspace stride, the same way.
- Breaking: TiledLUpp now keeps the row in place by default
  (`relative_pivot_threshold` = 0.1). Fewer rows move, and the pivot
  arrays stay alike across the threads of a warp, whose pivot-driven
  reads then hit the same offsets. The pivots, the factored matrix and
  the last bits of the results may differ from 0.2.0; a threshold of 1
  restores the previous choice, the largest in-tile candidate, bit for
  bit. The new member sits between `oot_first_acceptable` and
  `singular_floor`: a configuration built without designated
  initializers must place it.
- The test suites compile at `-O3` by default in the Release
  configuration, the level of the Release builds that use the library;
  it was `-O1`. `make check` and `spack install --test=root` thus check
  the code that the optimizer transforms the most, for a longer compile
  time. `TDLS_TESTS_OPTIMIZATION=-O1` restores the previous
  flag; a build tree configured before keeps its cached `-O1`, and MSVC
  builds keep their own Release flags.
- The solver suites and the documentation snippets compile with
  `-ffp-contract=off` where the compiler knows the flag. They compare
  code paths bit for bit, which a compiler contracting multiply-adds
  differently in each path (GCC with `-march=native`) would separate in
  the last bits.

### Fixed

- TiledLUppSolverDynamic gave wrong solutions on Blackwell GPUs
  (sm_100 and later) compiled by nvcc when the caller passed a
  dimension known at compile time, single and multiple right-hand
  sides alike (issue #16). The defect is in the optimizer of nvcc for
  these targets: every entry point now hides its dimensions from it
  (`detail::runtime_dimension`, an empty assembly statement in the
  device code of nvcc for `__CUDA_ARCH__` 1000 and later, nothing
  elsewhere), so that the solver is compiled for a runtime dimension,
  as it is meant to be. Other targets and compilers are unchanged.
- The test suites failed when built with GCC and `-march=native`: their
  bitwise comparisons now run without contraction of multiply-adds
  (see Changed).

## [0.2.0] - 2026-10-11

### Added

- CooperativeLUpp: LU factorization with partial pivoting shared by a
  group of threads, one system per group. The arithmetic is the one of
  the small-system kernel of MAGMA 2.10.0, whose license is reproduced
  in the headers, the pivot choice included when
  `relative_pivot_threshold` is 1. Each thread holds `rows_per_thread`
  vectors of the matrix, so that several systems share a warp, and
  every value gives bitwise-identical results. The layout picks the
  vectors: the solver factors the stored matrix read column-major, so
  that a group reads consecutive addresses in both layouts. Column-major
  is the kernel of MAGMA, the threads holding rows. Row-major, the
  default, factors A^T, the threads holding columns, and solves through
  the transposed factors, the mirror of MAGMA's solve: U^T z = b folded
  into the factorization, then L^T w = z, which divides by nothing, one
  barrier per step. Two solvers: one with a compile-time
  dimension, which keeps the rows in registers, and one with a runtime
  dimension, which updates them in place. At equal shape and
  configuration their results are bitwise identical. With one thread
  per system the solver runs sequentially, on CPU as on GPU. The back
  substitution no longer writes a shared entry in the barrier interval
  where every thread reads it, a data race of the original kernel
  outside lockstep execution.
- The barrier of a group of threads is deduced from the compilation
  target when the caller passes none, `tdls::AutoSync`: nothing for
  one thread per system; `__syncwarp` on the lanes of the group on
  NVIDIA GPUs, sm_70 or newer; a wavefront fence on AMD GPUs; a counter
  in the first two elements of the workspace for CPU threads. On GPU,
  the group is identified by its workspace and checked on entry: a
  group whose threads are not together in their warp, or whose
  workspace is private to each thread, stops the program with a
  message, instead of a wrong result or a deadlock. The kernels of
  CUDA, HIP, Kokkos, RAJA, OpenMP and OpenACC offloading get it alike.
  So do SYCL on NVIDIA and AMD devices, AdaptiveCpp in its cuda and
  hip modes included, and the parallel algorithms of nvc++. A caller
  may still pass its own barrier, used as is. `make_sync` returns the
  deduced one for the exchanges of the caller. Some targets have no
  deduced barrier for a group of several threads. There, the
  compilation stops with a message that says why. These targets are
  NVIDIA GPUs before Volta, SPIR-V devices such as Intel GPUs, nvc++
  OpenMP or OpenACC offloading without `-cuda`, the generic mode of
  AdaptiveCpp and GCC offloading. So is a CPU whose standard library
  lacks `std::atomic_ref`, as libc++ before 19. On these targets the
  caller passes its barrier. The runtime solver then needs
  `tdls::NoSync` even for one thread per system. `tdls::NoSync` is
  checked against the size of the group: at compile time by the
  compile-time solver, on entry by the runtime solver, whose group size
  depends on n. The new header `tdls/core/group.hpp` holds the
  barriers, `tdls::NoSync` included.
- Entry points of the new family: factorize, substitute, its in-place
  and canonical forms, solve and solve_inplace, with the stride
  convention of TiledLUpp and, for the compile-time solver, its
  residency booleans. Every entry point runs a fixed sequence of
  barriers, independent of the data.
- Test suites of the new family, which run the groups of threads on
  CPU threads: oracle anchors of both solvers, bitwise bridges between
  them, across rows per thread, entry points, residencies, layouts and
  barriers, singular verdicts, knobs, constexpr certificates and
  compile-time contract checks.
- Documentation of the new family: its page and snippet gallery, a
  TFEL interoperability page, and the three example problems at every
  execution scale, from one thread per system on CPU to groups of
  lanes on GPU and groups of work-items in SYCL.
- Two knobs of the new family. `row_interchange` selects the physical
  row interchanges of LAPACK instead of the logical ones of MAGMA: the
  rows move between the threads, the pivot search publishes one
  candidate per thread, and each column takes two barriers instead of
  three. Both schemes choose the same pivots and run the same
  operations; the factored rows end in the pivoted order.
  `relative_pivot_threshold` keeps the row in place when it reaches a
  fraction of the largest magnitude of its column. Its default 0.1
  saves most row interchanges on matrices that pivot often, up to 30%
  of the solve time on GPU, for a backward error below 1e-13 in double;
  1 gives the pivots of LAPACK and compiles the test out. The default
  `Logical` compiles to the same code as before. The enumeration
  `tdls::RowInterchange` joins the shared vocabulary of the families.
- `TDLS_EXEC_CHECK_DISABLE`: the `nv_exec_check_disable` pragma under
  nvcc, nothing elsewhere. The CooperativeLUpp solvers need it to call
  the barrier of the caller, a device function on GPU, from host-device
  function templates.
- A NOTICE file reproduces the license of the portions derived from
  MAGMA. The install rules now ship LICENSE and NOTICE under
  `share/doc/tdls`.

### Changed

- The unroll knob of TiledLUppConfig, `unroll_inner`, is renamed
  `unroll_loops`, the name every family gives it. Breaking:
  configurations, and the code generated by MFront, must use the new
  name. Its documentation now states that it governs only the loops
  where the choice can noticeably change the performance.
- The out-of-tile threshold of TiledLUppConfig, `oot_threshold`, is
  renamed `oot_pivot_threshold`, and so is the solver constant that
  copies it. Breaking: configurations, and the code generated by
  MFront, must use the new name.
- In TiledLUppConfig, `oot_first_acceptable` now follows
  `oot_pivot_threshold`: the knobs of the family come first, then the
  knobs every family shares, `singular_floor`, `unroll_loops` and
  `layout`, in the order of CooperativeLUppConfig. Breaking: designated
  initializers follow the declaration order, so a configuration that
  sets both `singular_floor` and `oot_first_acceptable`, and the code
  generated by MFront, must name `oot_first_acceptable` first.
- TiledLUpp adapts its design to the column-major layout, as
  CooperativeLUpp does to the row-major one. The solver factors the
  stored matrix read row-major, so that tiles are read in address
  order in both layouts. Under the column-major layout, it thus
  factors A^T. The pivoting interchanges columns of A: this is partial
  pivoting of A^T, as stable. The solve runs through the transposed
  factors. First U^T z = b, folded into the factorization by
  solve_inplace. Then L^T w = z, which divides by nothing, and
  x = P^T w. The row-major code is unchanged. Breaking for
  column-major callers: the factored matrix, the pivot array and the
  out-of-tile counter now come from the factorization of A^T. They
  match bit for bit what the row-major solver computes on the same
  array. So does the singular verdict of a matrix near
  `singular_floor`. The solutions solve the same system, within the
  backward error of partial pivoting. They are no longer bitwise the
  former ones.
- The snippet pages of both families open with a getting-started page.
  It shows a first call on CPU, a first call on GPU and the solver of a
  runtime dimension. CooperativeLUpp then adds a page on groups of
  threads, on GPU and on CPU threads.

### Removed

- `TDLS_LAYOUT_INDEX`, the flat-index macro of `solvers/options.hpp`:
  no solver uses it any more.

## [0.1.0] - 2026-09-06

First release. TDLS is a header-only library of direct solvers for
small linear systems. It is designed for GPU performance and callable
from device code.

### Added

- TiledLUpp: LU factorization with logical partial pivoting on a tile
  grid. The pivot is searched below the tile only when the tile holds
  no acceptable one. Two solvers, one with a compile-time dimension and
  one with a runtime dimension. At equal shape and configuration their
  results are bitwise identical.
- Configuration by a constexpr value: tile size, elimination schedule,
  pivoting thresholds, inner unrolling and matrix layout. One knob
  stops the search below the tile at the first candidate reaching the
  threshold, instead of scanning for the largest.
- Entry points: factorize, substitute and solve, their in-place forms,
  canonical columns, and blocks of right-hand sides cut into passes.
  Overloads count the columns whose pivot was searched below the tile.
- Every operand, matrix, pivots and right-hand side, is a pointer plus
  a stride. Residency booleans declare, per operand, a local array or
  remote memory walked with the stride. The convention covers the AoS,
  SoA and AoSoA batch layouts.
- TFEL adaptors: `tfel::math` objects are accepted by structural
  detection, without a dependency on TFEL.
- Device-callable headers. Example programs in CUDA, HIP, SYCL, OpenMP
  and parallel STL on three physical problems.
- Test suites: independent oracle, bitwise bridging, constexpr
  certificates and compile-time contract checks. The example programs
  and the documentation snippets are self-checking and run under ctest.
- Documentation site with the Doxygen reference and a snippet gallery.
- CMake package for `find_package(tdls)` and the Spack package `tdls`.

[Unreleased]: https://github.com/trsxvz/TDLS/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/trsxvz/TDLS/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/trsxvz/TDLS/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/trsxvz/TDLS/releases/tag/v0.1.0
