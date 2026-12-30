# ArrowheadLUpp

Static condensation of arrowhead systems, built on TiledLUpp, one
system per thread. An arrowhead matrix, or bordered block-diagonal
matrix, has a border of unknowns coupled to everything, then diagonal
blocks that never couple to each other. The family has one
configuration type and two solvers: one with a compile-time shape, one
with a runtime shape.

$$
A = \left(\begin{array}{c|cccc}
A_{bb} & A_{b0} & A_{b1} & \cdots & A_{b,N_B-1} \\ \hline
A_{0b} & D_0 & & & \\
A_{1b} & & D_1 & & \\
\vdots & & & \ddots & \\
A_{N_B-1,b} & & & & D_{N_B-1}
\end{array}\right)
$$

The border holds $B$ unknowns, ordered first, and each of the $N_B$
blocks $D_k$ holds $S$ unknowns: $n = B + N_B S$. Such systems come out
of the MFront behaviours whose unknowns split into a few global ones
and many local ones. In the implicit integration of a polycrystal, each
phase owns a block and the macroscopic quantities form the border. In a
multisurface plasticity, such as the Iwan model of TFEL, each surface
owns a plastic multiplier, a block of one unknown, coupled to the
elastic strain, the border.

## Algorithm

The block unknowns are eliminated first, one block at a time. What
remains is the border system, $B \times B$, whose matrix and right-hand
side are the Schur complements

$$
\hat A_{bb} = A_{bb} - \sum_k A_{bk} D_k^{-1} A_{kb}, \quad
\hat y_b = y_b - \sum_k A_{bk} D_k^{-1} y_k
$$

Once the border unknowns $x_b$ are known, each block gives its own:
$x_k = D_k^{-1} (y_k - A_{kb} x_b)$. This is static condensation. Its
cost grows linearly with the number of blocks, where a dense LU of the
whole matrix grows with $n^3$.

**TiledLUpp does the dense work.** Each block is copied into a local
array, in the order of its storage, and factored by a
`TiledLUppSolverStatic` of dimension $S$, in registers. The columns
$[A_{kb} \mid y_k]$ are then solved by the multi-right-hand-side
substitution of the same solver, in one pass or in passes of
`rhs_pass_width` columns, and folded into the Schur complement. The
border system is solved by a `TiledLUppSolverStatic` of dimension $B$.
The runtime solver uses `TiledLUppSolverDynamic` the same way. The
knobs `block_tile_size`, `block_pivot_search`,
`block_relative_pivot_threshold`, `block_oot_pivot_threshold` and
`border_tile_size` configure these TiledLUpp solvers. The border system
takes the other defaults of TiledLUpp: its pivots are the largest
candidates of the whole column.

**The pivot check.** A block eliminated alone chooses its pivots among
its own rows. The partial pivoting of the whole matrix would also
consider the border rows that share the column. So each block is
checked on its factors: every multiplier of its elimination, for its
own rows ($L$) and for the border rows ($M = A_{bk} U^{-1}$), must not
exceed `1 / condensation_pivot_threshold` in magnitude, 100 by default.
A block that fails, a singular block among others, is refused and left
untouched. This is a delayed pivot, in the words of the multifrontal
solvers.

**The second pass.** When blocks were refused, they are eliminated
after the others, together with the border rows, in a front held by
the workspace of the caller. The pivots are chosen over the $S$ rows of
the block and the $B$ border rows, a row of the block preferred when it
reaches `condensation_pivot_threshold` times the largest candidate. A
border row may take a pivot; a row of the block then takes its place in
the border, which keeps $B$ rows. A column without a candidate that
reaches the `singular_floor` of TiledLUpp (each one is zero, subnormal
or a NaN), or whose largest candidate is infinite, makes the matrix
singular, as in TiledLUpp; a row of the block below that floor is never
preferred. A refused block never makes the solve fail: the solver
succeeds whenever the whole matrix is invertible, rounding aside, and
returns `false` on a singular matrix.
The compile-time solver touches the workspace only when blocks are
refused, in this pass and in their recovery; the runtime solver keeps
all its temporaries there.

**The recovery.** The border system solved, the blocks are recovered,
the last one first. The condensation left their recovery data in place
of $A_{kb}$ and $y_k$. A refused block also leaves data in place of
$D_k$. Under the row-major layout with the dense coupling and the
condensation `MinFlops`, the default, every block does: its $U$ goes in
the upper triangle of $D_k$.

The solver reads the entries of the pattern only: the zeros outside the
blocks are never read and need not be stored (see the storages below).
Like TiledLUpp, it declares singular a matrix that holds a NaN or an
infinite, under every configuration: a multiplier that is not finite
fails the pivot check, its block goes to the second pass, and no pivot
that is not finite is accepted, there or in the border system. The
second pass skips a row whose multiplier is exactly zero, so such a
value of a pivot row would not spread to that row: it refuses a pivot
row that holds one. The right-hand side and the recovery data are not
tested: a right-hand side that is not finite, or an overflow of either,
gives a solution that is not finite. The verdict needs IEEE comparisons,
as for TiledLUpp. On exit, y holds the solution and A the recovery data
(see above), with the Schur complement in its coupled border rows under
`schur_in_place`; the other entries of A are only read.

## The layout picks the condensation path

Both layouts read the matrix in the order of its storage, and each one
condenses a block the way that suits it. The layout is a compile-time
knob: the choice costs nothing at run time.

- Row-major layout (`RowMajor`), the TFEL convention and the default.
  TiledLUpp factors each block as stored: $P D_k = L U$. The check
  computes the border multipliers $M = A_{bk} U^{-1}$ apart. Under the
  dense coupling, the Schur complement is then updated by $M V_k$, with
  $V_k = L^{-1} P [A_{kb} \mid y_k]$: the forward stage of the solve
  alone, `forward_inplace_multirhs` of TiledLUpp, since $M$ comes from
  the check. The backward stage, on one column, moves to the recovery.
  This is the condensation `MinFlops`, the default. `MinTraffic` runs
  the whole solve $W_k = D_k^{-1} [A_{kb} \mid y_k]$ instead and updates
  the Schur complement by $A_{bk} W_k$: the backward stage on $B$ more
  columns, but $U$ neither written by the condensation nor read by the
  recovery (see `condensation` below). Under the diagonal coupling, the
  whole solve costs less, folded through the few coupling entries: both
  condensations run it.
- Column-major layout (`ColMajor`). TiledLUpp factors $D_k^T$, its
  column-major mode. The forward stage $U^{-T} [A_{kb} \mid y_k]$ of the
  solve then holds the border multipliers of the check, which costs
  nothing more: $[A_{kb} \mid y_k]$ is loaded once, checked on the
  forward stage before anything is written, and completed by the
  backward stage, `backward_inplace_multirhs`. The check is the one of
  the elimination of $A^T$, as stable: a block may pass it in one layout
  and fail it in the other. This is the path of one pass, the default;
  in several passes (`rhs_pass_width`), the check computes the border
  multipliers apart and each pass runs the whole solve.

## Storages and couplings

Four storages hold the entries of the pattern, the zeros inside the
stored blocks included. Each one reads by rows under the row-major
layout and by columns under the column-major one.

| Storage | Entries | Contents |
|---|---|---|
| `Full` | $n^2$ | the whole matrix, zeros included; only the pattern is read |
| `Packed` | $B^2 + C + N_B S (B + S)$ | $A_{bb}$, then the couplings, then the $A_{kb}$, then the $D_k$, without index arrays |
| `Csr` | $B^2 + C + N_B S (B + S)$ | compressed sparse rows (columns under `ColMajor`), border rows first |
| `Bsr` | whole blocks of $S \times S$ | block sparse rows (columns); the border, and `coupling_row` under the diagonal coupling, multiples of $S$ |

$C$ counts the couplings: $N_B S$ under the diagonal coupling, $N_B B S$
under the dense one.

The couplings $A_{bk}$ take one of two patterns:

- `Dense`, the default: every border row may touch every unknown of
  every block.
- `Diagonal`: unknown $i$ of a block touches border row
  `coupling_row + i` only, one entry per unknown of the block. This is
  the pattern of a polycrystal, whose macroscopic strain averages the
  strains of the phases: the solver then reads and updates $S$ border
  rows only.

The positions follow from the shape: the solver never reads an index
array. `ArrowheadStorageMap` computes the index of every entry, so that
the caller fills its matrix through it. For Csr and Bsr it writes the
canonical index arrays, the minor indices (columns, or rows under
`ColMajor`) in increasing order and the zeros of the blocks included: a
matrix assembled in these formats must follow them. Packed and Csr
store the fewest entries, the same number; Bsr stores as many under the
dense coupling, and whole $S \times S$ coupling blocks under the
diagonal one.

## Compile-time and runtime shape

`ArrowheadShape` holds the four integers of the pattern: `border`,
`block`, `blocks`, and `coupling_row` under the diagonal coupling.

`ArrowheadLUppSolverStatic<T, Shape, Config>` takes the shape at compile
time. The copy of a block, its solved columns and the accumulated rows
of the Schur complement are local arrays of compile-time size, kept in
registers where they fit. Three residency template booleans,
`internal_rhs`, `internal_work` and `internal_matrix`, declare where
each operand lives, as in TiledLUpp. The workspace holds
`workspace_size` entries.

`ArrowheadLUppSolverDynamic<T, Config>` takes the shape at run time, as
the first argument of its entry points. A device has no local array of
runtime size: every temporary lives in the workspace, of
`workspace_size(shape)` entries, and the pivots of the TiledLUpp solves
in an int array of `pivot_size(shape)` entries. Every operand is a
pointer plus a stride; there are no residency booleans and no unroll
pragma. The entry points check the shape first, `valid(shape, nrhs)`,
and return `false` on a shape they reject, before any access; the
sizes are 0 for it. It is the flexibility path: shapes unknown at
compile time, faster builds.

At equal shape and configuration, the two solvers execute the same
arithmetic and produce bitwise identical results. A compiler that fuses
multiplications and additions differently in the two (GCC with
`-march=native` does) changes the last bits. Build with
`-ffp-contract=off` (`--fmad=false` for nvcc) to compare them bit for
bit.

## Several right-hand sides

`solve_inplace_multirhs` and `solve_multirhs` solve `nrhs` right-hand
sides through one condensation: each block solves its coupling columns
and its `nrhs` right-hand-side columns together, $[A_{kb} \mid Y_k]$,
and the border system `nrhs` columns. Column m comes out bit for bit as
`solve_inplace` gives it alone under the default `rhs_pass_width`. Under
another width and the column-major layout, the right-hand sides can
change the number of passes of a block, hence the order of the
operations of its pivot check: a block whose largest multiplier lies
within rounding of 1 / `condensation_pivot_threshold` can then be
refused by one solve and accepted by the other, and the two solutions
differ by rounding errors. Column m starts at m `xcol_stride` (m times
the dimension under the internal residency). The compile-time solver
takes `nrhs` as a template argument, the runtime solver as an argument.
The workspace grows with it: `multirhs_workspace_size<nrhs>` entries
for the compile-time solver (`workspace_size` is
`multirhs_workspace_size<1>`), `workspace_size(shape, nrhs)` for the
runtime one.

`solve_border_canonical_multirhs` returns columns `col0` to
`col0 + nrhs - 1` of the border block of $A^{-1}$, the inverse of the
Schur complement of the border: the border rows of the solutions for
the unit columns of the border, `border` entries per column. These
right-hand sides vanish on the blocks, which are condensed without
right-hand side, and nothing is recovered: no recovery data is stored.
Without `schur_in_place`, the stored matrix thus comes out unchanged
and serves the next columns. It is the tangent operator of a behaviour
loaded through the border equations only, the macroscopic strain of a
polycrystal for instance. `nrhs` is in [1, `border`].

Six right-hand sides cost 1.2 to 2.9 times one, against 6 for six
solves (polycrystals of 30 and 240 grains, dense couplings, Iwan
plasticity; both solvers, gcc and clang on CPU, an RTX 5080).

## Streamed blocks

The entry points above read a stored matrix. When the blocks come out of
a computation, the jacobian of a behaviour assembled block by block for
instance, storing them costs a write and a read of the whole matrix.
The streamed entry points take them instead from a provider, when the
solver condenses them:

| Streamed entry point | Stored counterpart |
|---|---|
| `solve_inplace_streamed` | `solve_inplace` |
| `solve_border_canonical_multirhs_streamed` | `solve_border_canonical_multirhs` |
| `solve_inplace_streamed_or_tangent` | `solve_inplace`, or `solve_border_canonical_multirhs` once converged |

The contract of the provider:

- The caller writes beforehand only the border: $A_{bb}$ in the storage
  and, but for the canonical columns, the border rows of y.
- `provider(k, blk)` is called exactly once per block, for k = 0, 1,
  ... in order. It writes block k through the accessors of `blk`:
  `d(i, j)` for $D_k$, `akb(i, c)` for $A_{kb}$, `coupling(i)` (diagonal
  coupling) or `abk(r, i)` (dense coupling) for $A_{bk}$, `y(i)` for the
  rows of the right-hand side on the block (not read by the canonical
  solve). It writes every one of these entries, zeros included, by
  assignment: `blk` comes with undefined values, the previous block in
  the runtime solver, arrays left uninitialized in the compile-time
  one. The entries go in logical order, whatever the layout and the
  storage. Called once per block and in order, the provider may
  accumulate the residual as it goes.
- `solve_inplace_streamed_or_tangent` calls `converged()` once, after
  the last block. When it returns true, the border system the pass has
  just condensed gives the tangent instead of the correction: the
  blocks are not asked for again. y then holds intermediate values (the
  condensation has already written the recovery data of the right-hand
  side), not a correction.
- One right-hand side at most rides through the blocks.
- The entry points are `noexcept`: the provider and `converged()` must
  not throw.

A refused block is stored as the provider gave it, for the second pass.
The arithmetic, the pivot check and the second pass are those of the
stored solve: the results are bit for bit the same. The tangent of
`solve_inplace_streamed_or_tangent` matches
`solve_border_canonical_multirhs` bit for bit under the default
`rhs_pass_width` (within rounding errors under another): the pass
carries one more column through the blocks. A compiler that fuses
multiplications and additions differently in the two code paths (GCC
with `-march=native` does) changes the last bits. Build with
`-ffp-contract=off` (`--fmad=false` for nvcc) to compare them bit for
bit.

`StreamedBlock` of the compile-time solver is made of the working arrays
of the solver themselves: the factorization and the solve run in place.
Only a save of the block is copied, $D_k$ and, in one column-major
pass, $[A_{kb} \mid y_k]$, to store the block as given if it is
refused. The one of the runtime solver is a view of the workspace, with
the same accessors, so that a generic lambda serves both solvers; its
streamed entry points need `streamed_workspace_size(shape)` entries, or
`streamed_workspace_size(shape, nrhs)` for the canonical columns and
the tangent.

The streamed path is selected at compile time (`if constexpr`): the
stored entry points keep their signatures, and their code is that of a
solver without the streamed entry points.

### Recomputed blocks

A streamed solve still writes the recovery data of every block, about
the size of the matrix, and reads them back. `solve_inplace_recomputed`
of the compile-time solver stores nothing of an accepted block: it asks
the provider for every block twice, once to condense it and once more,
`blk.recovery` set (a `RecomputedBlock`, the accessors of
`StreamedBlock` and that flag), to recover its unknowns, the last block
first; it
factors the block again and solves
$x_k = D_k^{-1} (y_k - A_{kb} x_b)$. The caller gives the border block
alone, $B \times B$ in the layout of the configuration, and the border
rows of y; no matrix storage. A refused block is kept as given in the
workspace, which holds `capacity` of them, a template argument:
`recomputed_workspace_size<capacity>` entries, none for a capacity of
0. When more blocks are refused, the solve stops and returns
`deferred`, y untouched, so that the caller solves that system with
`solve_inplace_streamed`; a singular matrix also leaves y untouched.

`solve_inplace_recomputed_or_tangent` is the pass of a Newton iteration,
as `solve_inplace_streamed_or_tangent`: converged, it gives the tangent
columns of that entry point bit for bit, refused blocks included, leaves
y untouched and asks for every block once; not converged, it ends as
`solve_inplace_recomputed`. Its workspace,
`recomputed_workspace_size<capacity, ntan>`, holds the front of the
tangent columns. The runtime solver has both entry points, the shape and
the capacity as arguments, bit for bit those of the compile-time one;
`recomputed_workspace_size(shape, capacity, nrhs)` entries, which do not
grow with the number of blocks, and `valid_recomputed` for the shapes
and capacities it accepts. A polycrystal (border of 12, blocks of 6)
needs, per point: with 240 grains and the runtime solver, 30204 values
on the stored path (the Packed matrix 27504, the workspace, y and the
pivots) and 3118 recomputed with a store of 2 refused blocks (a
workspace of 1510, y, the pivots and the border block), 9.7 times
fewer; with 30 grains and the compile-time solver, 4206 values stored
and 336 recomputed without store (y and the border block), 12.5 times
fewer. A batch that fits in the memory of a device holds that many more
points. The runtime solver keeps the block in its workspace, not in
registers, and gains less time: on the RTX 5080, 240 grains, 16384
points, 31.4 ms streamed and 17.7 ms recomputed with the blocks in registers in
float, 58.0 and 36.9 ms in double.

The contract of the provider is that of the streamed solve, but for
the second call: it must give the same entries every time it fills the
same block, y_k included, and may skip in the recovery what it
accumulates once per pass. The border solution and the unknowns of the
refused blocks are those of `solve_inplace_streamed` bit for bit; the
unknowns of an accepted block agree within rounding errors, solved from
one column instead of recovered from the solved columns
$[A_{kb} \mid y_k]$.

It pays where memory is the bound. On an RTX 5080, in float, a
polycrystal of 30 grains at 262144 systems, one thread per system: 8.6
ms streamed, 1.9 ms recomputed with the blocks in registers, 17.8 ms for the
assembly and the stored solve; 240 grains: 15.0, 3.5 and 32.3 ms. In
double on that GPU, whose FP64 runs at 1/64 of its FP32, the second
factorization costs more than the traffic it saves: the streamed solve
with the blocks in registers and passes of 2 columns stays faster (25 ms
against 33 ms). On CPU the caches hold the recovery data: on 6 cores in
double, the streamed solve with the blocks in registers in one pass is the
fastest.

On GPU, the provider is compiled inside the loop of the solver: a call
the compiler leaves out of line in it passes its arguments through the
local memory, which can cost more than the stored matrix saves. Check
the inlining of the provider before comparing the two paths, and try
`streamed_out_of_line`: kept apart from its caller, the streamed solve
gets its own register allocation.

## Configuration

`ArrowheadLUppConfig<T>` is an aggregate of fifteen knobs, passed to the
solvers as a constexpr value. Designated initializers override
individual knobs; `ArrowheadLUppConfig<double>{}` keeps the defaults.

| Knob | Default | Role |
|---|---|---|
| `coupling` | `Dense` | pattern of the couplings $A_{bk}$, `Dense` or `Diagonal` |
| `storage` | `Full` | storage of the matrix, `Full`, `Packed`, `Csr` or `Bsr` |
| `layout` | `RowMajor` | order of the storage, `RowMajor` or `ColMajor`; picks the condensation path (see above) |
| `condensation_pivot_threshold` | 0.01 | a block passes when no multiplier of its elimination exceeds the inverse; 0 refuses only the singular blocks and those whose multipliers are not finite; in [0, 1] |
| `condensation` | `MinFlops` | condensation of an accepted block under the row-major layout with the dense coupling (`ArrowheadCondensation`; the other paths run the whole solve either way): `MinFlops` solves the forward stage alone, updates the Schur complement by the border multipliers of the check and stores $U$ in $D_k$ for the recovery; `MinTraffic` runs the whole solve, about $S^2 B / 2$ more multiply-adds per block, but $U$ is neither written nor read again. Measured with `MinTraffic` on an RTX 5080 (float, and float capped at the register budget of double): streamed, 1.46 to 2.2 times faster with blocks of 6, 1.06 to 1.5 times with blocks of 12, the same speed with blocks of 24; stored, 1.1 to 1.6 times faster with the systems one after the other (AoS), but 0.72 to 0.77 times in float with the systems interleaved (SoA) and blocks of 12. In double, streamed: 1.37 to 1.73 times in AoS, 1.53 times in SoA with blocks of 12, but 0.83 times in SoA with blocks of 6. No trend on CPU (0.5 to 1.5 times, slower on small blocks in float). The same blocks are refused; the solutions differ by rounding errors |
| `block_tile_size` | 4 | tile size of TiledLUpp on the blocks eliminated by tiles; tiles of 4 beat tiles of 3 by 1.1 to 1.3 times from blocks of 14 (RTX 5080); under the default `block_pivot_search`, a tile of the size of the block pivots over the whole block, as `Physical` does, and smaller ones do not: on blocks that pivot, far fewer refused blocks (random blocks of 16, dense coupling: 0.16 per system with tiles of 3, 0.01 with one tile) and 1.3 to 3 times faster than tiles of 3 at blocks of 12 and 16 (RTX 5080, float, the matrix stored) |
| `block_row_interchange` | `Auto` | row interchanges of TiledLUpp on the blocks (`row_interchange` of TiledLUpp): `Physical` eliminates each block in registers, the whole block one tile, every index known at compile time under `runtime_indices = Tested`, the right-hand sides solved the same way (the pivots of one tile of the size of the block, `block_tile_size` and `gather_rhs` ignored); `Logical` eliminates it in tiles of `block_tile_size`, the block on the stack of the thread on GPU; `Auto` takes `Physical` when the block is small enough: up to blocks of 14 in float and 10 in double on GPU, 8 in float and 12 in double on CPU, long double as double. The pivot check, the recovery data and the second pass are the same either way, and the runtime solver makes the same choice, so that both stay bitwise identical. Measured gains of `Physical` over tiles of 3, blocks that keep their rows, border of 12: on an RTX 5080, 2 to 6 times on the recomputed path, 1.1 to 2.9 times streamed, 1 to 1.6 times stored (float, and float capped at 128 registers for the budget of double); on 6 CPU cores, 1.5 times (median). Beyond these sizes the block no longer fits and the compilers spill it whole: 5 to 14 times slower from blocks of 16 in float on GPU |
| `block_pivot_search` | `InTile` | `pivot_search` of TiledLUpp on the blocks. The default is not that of TiledLUpp: the pivot check measures the multipliers of the whole block, and the second pass takes the blocks that exceed its bound. A search of the whole column of the block (`InColumnDeferred`, `InColumnImmediate`) refuses fewer blocks cut in several tiles. It changes no pivot of a block eliminated in one tile, but for a row in place below `block_oot_pivot_threshold`, and where rounding decides between two candidates |
| `block_relative_pivot_threshold` | 0.01 | `relative_pivot_threshold` of TiledLUpp on the blocks: a row stays in place while its pivot reaches this fraction of the best candidate, so that the pivot arrays stay alike across a warp and its reads stay coalesced; under `block_pivot_search = InTile` the candidates are those of the tile, and the pivot must also reach `block_oot_pivot_threshold` |
| `block_oot_pivot_threshold` | 1e-12 for `double` and `long double`<br>1e-6 for `float` | `oot_pivot_threshold` of TiledLUpp on the blocks, two orders below its default; read under `block_pivot_search = InTile` only |
| `border_tile_size` | 3 | tile size of TiledLUpp on the border system |
| `rhs_pass_width` | -1 | columns $[A_{kb} \mid y_k]$ solved per pass, in [-1, border + 1] for the compile-time solver (the runtime solver takes any width from -1, one pass above border + nrhs); 0 solves them all at once; -1 chooses: passes of 2 on GPU when the blocks are eliminated in registers (1.2 to 1.9 times faster than one pass under the row-major layout, median, RTX 5080; under the column-major layout, one pass spills blocks of 14 on the streamed path, 15 times slower), one pass otherwise (the best on CPU); under the column-major layout, a width can move a block across the threshold of the pivot check, the results then differing by rounding errors. Distinct from the `pass_width` of TiledLUpp |
| `gather_rhs` | `false` | permutes the rows of the columns $[A_{kb} \mid y_k]$ of a block by its pivots, through a gather into a second buffer instead of cycles in place; used only where the condensation runs the whole solve (row-major with the diagonal coupling or with `MinTraffic`, column-major in several passes); changes the register allocation, to measure per shape on GPU |
| `schur_in_place` | `false` | accumulates the Schur complement in the border entries of A and y instead of a local array; fewer registers, more memory traffic |
| `unroll_loops` | `Forced` | unroll policy (`CodegenPolicy`) of the loops over the entries of a block and of the border, passed on to the TiledLUpp solvers: `Forced`, a forced-unroll pragma; `CompilerChoice`, no pragma; `Forbidden`, a pragma that forbids the unrolling, for tests and measurements; ignored by the runtime solver |
| `inline_functions` | `CompilerChoice` | inlining policy (`CodegenPolicy`) of the functions of the solver, its entry points included, passed on to the TiledLUpp solvers. `CompilerChoice`: plain `inline`, the compiler decides. `Forced`: every function inlined into its caller, on every target; each call of an entry point then holds a full copy of the solve, so a program that calls one from many places grows, and its build time with it. `Forbidden`: no function inlined, for tests and measurements. Whether `Forced` pays depends on the compiler: nvcc already inlines the whole solve, the compilers built on Clang keep calls that `Forced` removes, on CPU and on GPU; to measure. With Clang, `Forced` can move a `loop not unrolled` warning (`-Wpass-failed`, a forced unrolling that the optimizer gave up) into the calling function, out of reach of the suppression of the TDLS headers: a lost hint, not an error. The second pass stays out of line under every value, and so do the functions of `streamed_out_of_line` on GPU (plain `inline` elsewhere); the cores of the entry points and the index functions of `ArrowheadStorageMap` keep their attribute. Followed by the runtime solver too |
| `runtime_indices` | `Tested` | how a caller-local array is reached where the index is known at run time only (`CodegenPolicy`), passed on to the TiledLUpp solvers of the blocks and of the border, where it acts: `Tested`, by a test of every unrolled index, which keeps the array in registers on GPU; `Indexed`, by that index. The same bits under both values. ArrowheadLUpp itself reads the factors of a block eliminated under `Logical` through their permutation, by index under both values; ignored by the runtime solver |
| `streamed_out_of_line` | `false` | keeps the streamed entry points of the compile-time solver out of line on GPU (CUDA, HIP, SYCL), where the inliner may merge them into a large caller and allocate its registers worse; 19 % faster on a polycrystal of 240 grains (RTX 5080), to measure per provider; ignored elsewhere and by the runtime solver |

The floating-point knobs are written as plain `T` values. They are stored
exactly, as `StructuralReal` values, so that a configuration remains a
template argument on every compiler.

Every entry point has an overload with a trailing `int& refused_count`,
the number of blocks the pivot check refused, which the second pass
eliminated.

## Snippets

One snippet per entry point, storage or knob, but
`streamed_out_of_line`, which acts on GPU only. Each one is a complete
program: the system it solves, then the code between the two markers of
its source under `docs/snippets/arrowhead_lupp/`. ctest runs them all
under the `snippets` label.

They solve the same small system, a border of 2 unknowns and two blocks
of 2, whose lines in the formulas separate the border from the blocks:

$$
A = \left(\begin{array}{cc|cc|cc}
6 & 1 & 1 & 0 & 2 & 0 \\
1 & 7 & 0 & 1 & 0 & 1 \\ \hline
1 & 0 & 5 & 1 & 0 & 0 \\
0 & 2 & 1 & 4 & 0 & 0 \\ \hline
2 & 1 & 0 & 0 & 6 & 2 \\
0 & 1 & 0 & 0 & 1 & 5
\end{array}\right), \quad
b = \begin{pmatrix} 21 \\ 25 \\ 20 \\ 23 \\ 46 \\ 37 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \\ 5 \\ 6 \end{pmatrix}
$$

Its couplings are diagonal: unknown $i$ of each block touches border
row $i$ only. The matrix, its variants and the batch of the batch pages
are declared in `docs/snippets/common/arrow.hpp`, with `store`, which
writes a full matrix in any storage through the map.

The pages go from the simplest call to the storages, the knobs, the
batches and the streamed blocks, CPU first, then GPU where it applies.

```{toctree}
:maxdepth: 1

snippets/getting_started
snippets/compile_time_shape
snippets/runtime_shape
snippets/storages
snippets/configuration
snippets/batches_and_layouts
snippets/streamed_blocks
```
