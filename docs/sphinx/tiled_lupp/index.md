# TiledLUpp

LU factorization with logical partial pivoting on a tile grid, one
system per thread. The family has one configuration type and two
solvers: one with a compile-time dimension, one with a runtime
dimension.

## Algorithm

The matrix is split into a grid of square tiles of `tile_size` rows,
and Gaussian elimination runs on tiles instead of scalars. The tiles
of the current step are copied into local arrays: the working set,
kept in registers. The full matrix can stay in remote memory (shared,
global or plain host memory), walked with a stride. It can also be a
caller-local array, through the residency booleans of the compile-time
solver. Pivoting is logical by default (`row_interchange`, see below
for the physical interchanges): a pivot array maps logical rows to
physical rows, and rows are physically swapped only inside the
diagonal tile. Each tile goes back to the physical rows that the pivot
array gives, an index known at run time only. A caller-local matrix and
its pivots are thus indexed at run time: on GPU they live in the local
memory of the thread, which the caches serve, and only the working
tiles stay in registers. The physical interchanges run the same
elimination and exchange the rows in the stored matrix: the tiles then
stay at fixed rows. A matrix that is a single tile (`tile_size` at
least the dimension) is the exception: the compile-time solver
eliminates it in local arrays, under both interchanges. Under
`runtime_indices = Tested`, the default, every index is known at
compile time and a caller-local matrix stays in registers.
The runtime solver eliminates it in place, under both interchanges:
the physical ones exchange the rows, the logical ones reach them
through the permutation.

Any dimension works with any tile size. When the dimension is not a
multiple of `tile_size`, the last tile of each row and column is
partial: its missing slots need no padding of the matrix, and no
operation runs on them. The compile-time solver bounds its loops by
the extent of each tile at compile time, the runtime solver at run
time.

The pivot of a column is searched in the whole column by default: the
rows of the diagonal tile, held in registers, and the rows under it. The
first of three candidates to reach `relative_pivot_threshold` times the
largest one becomes the pivot: the row in place, the best row of the
tile, the best row of the column. At the default threshold, 1, this is
the partial pivoting of LAPACK. The multipliers are bounded by the
inverse of the threshold.

The rows under the tile miss its eliminations while it is factored, and
`pivot_search` chooses when they receive them:

- `InColumnDeferred`, the default: once the tile is factored. Until
  then each candidate is computed at each column, for that column only.
- `InColumnImmediate`: one elimination at a time, before the next column
  is searched, in the stored matrix. This is the classic factorization of
  a panel, and a candidate is the stored entry.
- `InTile`: the search of TiledLUpp up to version 0.3.0, in the tile
  first. The rows under it are searched only when the best in-tile
  candidate falls below `oot_pivot_threshold`: the out-of-tile recovery.
  The multipliers under the tile are not bounded, and a pivot far
  smaller than an entry under the tile costs digits of the solution.

`InColumnImmediate` compares the values it eliminates: its bound holds
under every compiler. `InColumnDeferred` computes a candidate apart from
the elimination that follows, and its bound needs the same bits from
both. Where the target has an instruction for the fused multiply-add,
both use it explicitly:

- in the device code of nvcc, nvc++, Clang and DPC++ for NVIDIA GPUs, in
  SPIR-V, and in the generic mode of AdaptiveCpp. nvc++ and this mode
  compile the host code in the same pass: without the instruction, a host
  solve calls a library function for each multiply-add, and is slower;
- on x86, where the compiler defines `__FMA__`: GCC, Clang and icpx do
  under `-march=x86-64-v3`, `-mfma`, or `-march=native` on a processor
  that has the instruction. With MSVC, under `/arch:AVX2`. GCC also
  defines it on 32-bit x86, where it computes on the x87 by default: each
  multiply-add then calls the library function, and is slower;
- on the other targets, where the compiler defines `FP_FAST_FMA` (double)
  and `FP_FAST_FMAF` (float), or the same names after two underscores.
  Clang does for AMD GPUs, and for 64-bit Arm in versions 15 and later,
  not in version 12. GCC documents these names for every target that has
  the instruction.

Elsewhere the compiler evaluates both as it wants, and the two can part
where it fuses at one place only:

- in `long double`, on a target that fuses it;
- on a target whose compiler announces nothing and fuses: MSVC for Arm
  under `/fp:contract`, for instance;
- in the device code of GCC, which it derives from the code parsed for the
  host: the options of the host decide.

The bound also needs the operations in the order of the source: an option
that lets the compiler reorder them voids it, with the instruction or
without it. These are `-ffast-math`, `/fp:fast`, and the default model of
icpx, which `-fp-model=precise` replaces.

Where they part on a candidate that cancels, three things can happen:

- a multiplier exceeds the bound;
- a matrix that can be solved is declared singular;
- the solution is wrong, the entry point returns `true` and nothing warns
  the caller.

The two `InColumn` values run the same operations in the same order,
under both schedules. The explicit multiply-adds of `InColumnDeferred`
round once, those of `InColumnImmediate` as the compiler chooses: the
factors and the solutions can then differ by rounding errors. So can the
pivots where two candidates are within rounding errors of each other,
equal entries for instance. Without explicit multiply-adds, the two
values give the same bits as long as the compiler evaluates both alike.

A pivot that does not reach `singular_floor`, or that is not finite,
declares the matrix singular, and the entry point returns `false`. As in
LAPACK, this tests the pivots, not the conditioning: after rounding, a
singular matrix can pass. A NaN or an infinite, wherever it sits in the
matrix, spreads until it reaches a pivot: a matrix that holds one, or
whose elimination overflows, is declared singular, under every
configuration. The right-hand side is not tested: one that is not finite,
or that overflows in the substitution, gives a solution that is not
finite. The verdict needs IEEE comparisons: an option that lets the
compiler assume finite values (`-ffast-math`, `-ffinite-math-only`) voids
it.

Two elimination schedules exist. Right-looking factors the diagonal
tile and pushes its updates into the trailing matrix. Left-looking
pulls the updates of the prior tiles when a tile is visited, so each
tile of the trailing matrix is written once per factorization. Under
`InColumnImmediate` the tiles under the diagonal one are also written at
each of its columns. Both schedules leave the factors in the same layout,
so the substitutions do not depend on the schedule.

The factored matrix holds L and U in place. Its diagonal holds the
reciprocals of the pivots, not the pivots: the factors are consumed by
the substitutions of TDLS, not by LAPACK routines.

## The layout picks the factored matrix

The solver always reads the stored matrix row-major. It factors that
matrix, called S here. A tile is thus read in address order in both
layouts, and both layouts run the same factorization code.

- Row-major layout (`RowMajor`), the TFEL convention and the default:
  S = A and P A = L U. The forward pass L y = P b is folded into the
  factorization by `solve_inplace` and by its first half,
  `factorize_forward_inplace`. Then comes U x = y.
- Column-major layout (`ColMajor`): S = A^T. The pivoting interchanges
  columns of A. This is partial pivoting of A^T, as stable as partial
  pivoting of A. Since A = U^T L^T P, the solve runs through the
  transposed factors. First U^T z = b, folded into the factorization by
  the same two entry points. Then L^T w = z, and x = P^T w. L has a unit
  diagonal, so the backward pass divides by nothing. The right-hand
  side is not permuted before the sweeps. The solution is permuted
  once, at the end.

The layout is a compile-time knob. The choice costs nothing at run
time, and the column-major code leaves the row-major one untouched. A
matrix stored column-major and its transpose stored row-major are the
same array. Both configurations factor it the same way, bit for bit.
The first solves A x = b, the second A^T x = b.

## The format of the factors

A factorization and its substitutions may take different
configurations, a tile size each for instance. The pair is right when the
two configurations have the same format of the factors. The entry points
cannot check it. The caller does:

```cpp
static_assert(tdls::same_factor_format(factorization, substitution));
```

`row_interchange` alone fixes the format. No other knob changes it, nor
does the solver: `TiledLUppSolverStatic` and `TiledLUppSolverDynamic`
read the factors of each other. Factors read under the other format can
give a wrong solution, or a call that never returns.

The tile size of the substitution can change the rounding of the
solution. Its schedule, its pivot search, its pivot thresholds, its pass
width and its code generation knobs do not change a bit of it, under the
same contraction of multiply-adds. A substitution under the other layout
solves the transposed system.

`solve_inplace` splits in two halves. `factorize_forward_inplace`
factorizes the matrix and leaves in the right-hand side the column
L^-1 P b (U^-T b under the column-major layout). Then
`backward_inplace_multirhs` with one column gives the solution. Under one
configuration the two calls give the bits of `solve_inplace`. Two
configurations need the same format and the same layout, since the column
between the two halves depends on the layout.

## Compile-time and runtime dimension

`TiledLUppSolverStatic<T, N, Config>` takes the dimension N at compile
time. Three residency template booleans, `internal_rhs`,
`internal_piv` and `internal_matrix`, declare where each operand
lives. A caller-local array saves the strided addressing; on GPU its
working tiles stay in registers, but the matrix itself lives in the
local memory of the thread, since the pivots index its rows at run
time (see Algorithm). External memory is walked with a runtime
stride, or with a stride known at compile time, given as a template
argument (see the batches page). The booleans have no default: each
call site states what its buffers are.

`TiledLUppSolverDynamic<T, Config>` takes the dimension n at run time.
Every operand is a pointer plus a stride; there are no residency
booleans and no unroll pragma. It is the flexibility path: dimensions
unknown at compile time, faster builds.

At equal shape and configuration, the two solvers execute the same
arithmetic and produce bitwise identical results. A compiler that fuses
multiplications and additions differently in the two (GCC with
`-march=native` does) changes the last bits. Build with
`-ffp-contract=off` (`--fmad=false` for nvcc) to compare them bit for
bit. The same holds for
every bitwise identity of these pages between two code paths.

## Configuration

`TiledLUppConfig<T>` is an aggregate of knobs, passed to the
solvers as a constexpr value. Designated initializers override
individual knobs; `TiledLUppConfig<double>{}` keeps the defaults.

| Knob | Default | Role |
|---|---|---|
| `tile_size` | 4 | extent of the register tiles, the main performance axis; may exceed the dimension; on an RTX 5080, one thread per system inside implicit MFront behaviours (N = 12 to 19, double), tiles of 4 or 5 were the fastest, 3 up to 28 % slower at N = 19 (3 up to version 0.3.0) |
| `schedule` | `RightLooking` | elimination schedule, `RightLooking` or `LeftLooking` |
| `row_interchange` | `Logical` | where the rows are stored, the tiled elimination being the same (tile size, schedule, pivots). `Logical`: the rows never move, the tiles go back to the rows the pivot array gives. `Physical`: the two rows of an interchange are exchanged in the stored matrix, as in LAPACK; the tiles are read and written at fixed rows, the pivot array holds the interchanges, and the factors (rows reordered) and the solutions are those of `Logical` bit for bit. A single tile (a `tile_size` of at least the dimension) is eliminated under both values by one kernel of the compile-time solver, on caller-local arrays, every index known at compile time once the loops are unrolled and under `runtime_indices = Tested`, so that on GPU a caller-local matrix, its pivots and its right-hand sides stay in registers (Clang 18 as CUDA compiler needs `inline_functions = Forced` for that, Clang 22 does not); an operand in memory is loaded into a local array before and stored after, the right-hand sides one pass at a time; `Physical` then stores the rows in the pivoted order with the interchanges, `Logical` every row in its place with the permutation, and the factors and the solutions are those of the tiled elimination over that tile, bit for bit; the runtime solver eliminates a single tile in place under both values, the rows exchanged under `Physical` and reached through the permutation under `Logical`; for small systems, whose matrix fits in the registers of a thread (about N^2 sizeof(T) / 4 <= 200 on NVIDIA GPUs): the block solver of ArrowheadLUpp up to blocks of 10 in double on GPU. Both solvers, bitwise identical. `Auto` is rejected: it is the default of the blocks of ArrowheadLUpp only |
| `pivot_search` | `InColumnDeferred` | where the pivot of a column is searched. `InColumnDeferred`: in the whole column, at every column, the candidates under the tile computed for that column only. `InColumnImmediate`: in the whole column too, the rows under the tile receiving each elimination in the stored matrix before the next column is searched. `InTile`: in the tile first, under it only when no entry of the tile reaches `oot_pivot_threshold` (the search up to version 0.3.0). In a tile without rows under it, a single tile or the last one, the three values follow the same rule, but for a row in place below `oot_pivot_threshold` under a `relative_pivot_threshold` below 1. Both solvers, bitwise identical |
| `oot_pivot_threshold` | 1e-10 for `double` and `long double`<br>1e-4 for `float` | under `pivot_search = InTile` only: an in-tile pivot at least this large is accepted without searching below the tile |
| `oot_first_acceptable` | `true` | under `pivot_search = InTile` only: the search below the tile stops at the first candidate reaching `oot_pivot_threshold` |
| `relative_pivot_threshold` | 1 | the row in place keeps the pivot when it reaches this fraction of the largest candidate, that of the whole column, or that of the tile under `pivot_search = InTile`, and the floor of the search, `singular_floor`, or `oot_pivot_threshold` under `InTile`; 1 takes the largest candidate; a smaller value moves fewer rows and allows larger multipliers, up to its inverse; in (0, 1] (0.1 in version 0.3.0) |
| `singular_floor` | `numeric_limits<T>::min()` | a column whose largest candidate does not reach it, or is not finite, is singular; under `InColumnDeferred` and `InTile`, so is a column whose pivot, taken from under the tile, does not reach it once its row is eliminated; under `pivot_search = InTile`, tested after an out-of-tile search or in the last diagonal tile, where no row is left to search; positive, at most `oot_pivot_threshold` |
| `pass_width` | 0 | right-hand sides solved together in one pass of a substitution over several; 0, or a width of at least their number, solves them all in one pass; the last pass takes the remainder. With several tiles, each tile of the factors is loaded once per pass. Read by the `_multirhs` entry points of both solvers and by the TFEL adaptors on matrix-like right-hand sides, ignored with one right-hand side. The factors do not depend on it, and the solutions are the same bits under every width. Two widths in one program are two solvers: the factorization is compiled for each. Distinct from the `rhs_pass_width` of ArrowheadLUpp; not negative |
| `unroll_loops` | `Forced` | unroll policy (`CodegenPolicy`) of the loops where offering the choice can noticeably change the performance: the in-tile loops and the loops over the N entries of the pivot and vector operands. `Forced`: a forced-unroll pragma, which keeps the tiles in registers on GPU (a caller-local matrix stays in local memory anyway, its rows indexed at run time, a single tile excepted). `CompilerChoice`: no pragma. `Forbidden`: a pragma that forbids the unrolling, for tests and measurements. The tile sweeps never carry a pragma; ignored by the runtime solver |
| `inline_functions` | `CompilerChoice` | inlining policy (`CodegenPolicy`) of the functions of the solver, its entry points and its tile kernels included. `CompilerChoice`: plain `inline`, the compiler decides. `Forced`: every function inlined into its caller, on every target; each call of an entry point then holds a full copy of the solve, so a program that calls one from many places grows, and its build time with it. `Forbidden`: no function inlined, for tests and measurements. Whether `Forced` pays depends on the compiler: nvcc already inlines the whole solve, the compilers built on Clang keep calls that `Forced` removes, on CPU and on GPU; to measure. With Clang, `Forced` can move a `loop not unrolled` warning (`-Wpass-failed`, a forced unrolling that the optimizer gave up) into the calling function, out of reach of the suppression of the TDLS headers: a lost hint, not an error. Followed by the runtime solver too |
| `runtime_indices` | `Tested` | how a caller-local array is reached where the index is known at run time only, the row of a pivot for instance (`CodegenPolicy`). `Tested`: every index of an unrolled range is compared with the value, which keeps the array in registers on GPU, where an array indexed at run time goes to the local memory of the thread. `Indexed`: the value is the index. The same bits under both values. On a single tile the kernel works on caller-local arrays, which the knob governs: the rows that the elimination exchanges, the interchanges of the right-hand sides, the permutation of the logical row interchanges; an operand in memory is reached by index under both values, through that permutation under `Logical`. On several tiles it governs the caller-local right-hand sides and solutions, but the permutation in place of the substitutions under `Logical`, which follows the cycles of the permutation by index under both values; the stored matrix and the pivot array are indexed under both values, and the rows of a register tile are exchanged by tests under both. The tests keep an array in registers only where the loops are unrolled; ignored by the runtime solver |
| `layout` | `RowMajor` | matrix storage, `RowMajor` or `ColMajor`; column-major factors A^T and solves through the transposed factors (see above) |

The floating-point knobs are written as plain `T` values. They are stored
exactly, as `StructuralReal` values, so that a configuration remains a
template argument on every compiler.

Every factorizing entry point has an overload with a trailing
`int& oot_count`, the out-of-tile count. By default it is the number of
pivots taken from a row under the tile. Under `pivot_search = InTile` it
is the number of columns whose best in-tile candidate fell below
`oot_pivot_threshold`, the trigger of the out-of-tile recovery. A weak
pivot of the last diagonal tile counts there too, although no row is left
to search. Without the argument, the counter is compiled out.

## Snippets

One snippet per entry point or knob. Each one is a complete program:
the system it solves, then the code between the two markers of its
source under `docs/snippets/tiled_lupp/`. ctest runs them all under
the `snippets` label.

Above the shown code, the program usually declares what the formula
displays: the matrix, row-major, the right-hand sides and the expected
solution. The pages say when a snippet does otherwise. Below the shown
code, it checks its result.

The pages go from the simplest call to the knobs and the batches, CPU
first, then GPU where it applies.

```{toctree}
:maxdepth: 1

snippets/getting_started
snippets/compile_time_dimension
snippets/runtime_dimension
snippets/configuration
snippets/batches_and_layouts
```
