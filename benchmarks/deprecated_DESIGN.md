**Deprecated.** This first design of the benchmark harness is replaced by
[`DESIGN.md`](DESIGN.md), in the same directory. It is no longer a source of
rules. It is kept for reference and will be removed.

# Benchmark harness: needs and structure

Status: draft, 2026-12-24. Nothing of the harness exists yet. This
document states what the harness must do and proposes how to split it,
before any code is written. Section 7 lists what is decided and what is
still open.

## 1. Purpose

The harness serves three issues:

- #8, the harness itself: measure the solvers of TDLS and other
  solvers, on pure solves and inside constitutive laws.
- #7, the autotuner: it needs complete and trustworthy measurements,
  so it waits for the harness.
- #18, the stability and robustness benchmark: it shares the system
  sets and the cells of the harness, with another metric.

The first target is TiledLUpp, the only family used in production.
The autotuner is a consumer of the harness, not a part of it. The
harness sweeps every axis. Which axes the autotuner takes as given, and
which it chooses, is decided with the autotuner.

## 2. Vocabulary

| Term | Meaning |
|---|---|
| family | a solver family: `tiled_lupp`, `cooperative_lupp`, `arrowhead_lupp`; every other solver is a family of its own |
| case | what one thread, or one group of threads, does for one system: the timed body, `solve_inplace` first |
| backend | how a batch of systems is launched: OpenMP threads on CPU, CUDA, HIP |
| axis | one dimension of the exploration space |
| compile-time axis | an axis whose every value is another instantiation: dimension, precision, knobs, placement |
| run-time axis | an axis that one binary sweeps: system set, batch size, launch geometry |
| placement | where the three operands of a system live during the solve: local to the thread, block shared memory, global or host memory |
| batch layout | how the operands that are not local are laid out across the batch: AoS, SoA, or AoSoA of a width fixed at compile time |
| cell | one point of the compile-time axes, for one backend: the unit that is compiled, registered, selected and measured |
| cell identifier | the string that names a cell, the primary key in the build, the binaries and the records |
| control cell | a cell built twice under two identifiers, to measure the spread of identical code |
| baseline cell | a cell without the solve: the same launch, the same loads and stores |
| system set | a named population of systems, synthetic or captured from a simulation |
| record | one measurement of one cell under given run-time values |
| campaign | a named selection of cells, system sets and measurement protocol |
| shard | one part of the cells of a campaign, measured by one process |
| probe | the part of the runner that reads the machine once at start |
| wave | the blocks that a device runs at once for one cell and one block size |
| sample | one timed run of a cell |
| table | the systems of one sample when a transfer is masked: few enough to stay in the cache |
| masked transfer | a load or a store that only brings an operand to its place, or takes a result out, and is kept out of the measure as far as possible |
| reach of a thread | the cache that a CPU thread can use: each data cache of its core, divided by the measured threads that share it |

## 3. Needs

The needs are numbered so that a discussion can cite them. A need added
later takes the next number, wherever it stands.

### 3.1 Separation

- N1. Each family is benchmarked alone. Building or running one never
  needs another.
- N2. Each backend is built alone. A missing toolchain disables its
  backend and nothing else.
- N3. Each case is selected alone.
- N4. No other solver is compared for now. One can be added later as a
  family of its own, behind its own option and its own dependency.
- N5. The harness is off by default (`TDLS_BUILD_BENCHMARKS`). The
  library stays header-only and without dependency.
- N6. Measuring and analysing are separate. The harness writes
  records. The tables, the plots and the autotuner read them.

### 3.2 Exploration space of TiledLUpp

| Axis | Values | Kind |
|---|---|---|
| dimension N | every value from 1 to 32; optional list: 36, 40, 44, 48, 52, 56, 60, 64, 96, 128 | compile time; a cell of the Dynamic solver hands it to the solver at run time (N88) |
| precision | `float`, `double` | compile time |
| solver | Static (compile-time dimension), Dynamic (run-time dimension) | compile time |
| `tile_size` | 3, 4, 5, 6; one single tile up to N = 16 in `float` and N = 12 in `double` (N97) | compile time |
| `schedule` | `RightLooking`, `LeftLooking` | compile time |
| `row_interchange` | `Logical`, `Physical` | compile time |
| `unroll_loops` | `Forced`, `CompilerChoice` | compile time |
| `inline_functions` | `Forced`, `CompilerChoice` | compile time |
| `runtime_indices` | `Tested`, `Indexed` | compile time |
| `layout` | `RowMajor`, `ColMajor` | compile time |
| placement of the matrix, the right-hand side and the pivots | on GPU: local to the thread, block shared memory, global memory; on CPU: in the batch, or local to the thread | compile time |
| batch layout of the operands that are not local | AoS; SoA; AoSoA of width 4, 8, 16 or 32 on CPU, 32 with CUDA, 64 with HIP | compile time |
| case | every entry point of the family, and the sequences that an application runs | compile time |
| number of right-hand sides | 2 to 6, for the entry points with several right-hand sides | compile time |
| pass width | 1 to 6, for the same entry points | compile time |
| system set | see 3.3 | run time |
| batch size | number of systems, large by default | run time |
| launch geometry | threads per block on GPU | run time |
| backend, compiler, flags, hardware | see 3.4 | one build tree each |

- N7. Every dimension from 1 to 32 is covered, none skipped. The
  larger dimensions are a separate list, off by default.
- N8. Every combination of the performance knobs is covered, on CPU
  and on GPU: `tile_size`, `schedule`, `row_interchange`,
  `unroll_loops`, `inline_functions`, `runtime_indices`, `layout`.
  The three code generation knobs are of type `tdls::CodegenPolicy`.
  `unroll_loops` and `inline_functions` are swept over `Forced` and
  `CompilerChoice`: their third value, `Forbidden`, is a convenience
  for tests, not swept. `runtime_indices` is swept over its two
  values, `Tested` and `Indexed`.
- N9. The stability knobs keep their defaults:
  `relative_pivot_threshold`, `oot_pivot_threshold`,
  `oot_first_acceptable`, `singular_floor`. They belong to #18. A
  record still states their values, since they decide how often rows
  move.
- N10. Every axis is swept, the placement and the launch geometry
  included. The space is the full product of the axes. A campaign
  selects a part of it and never redefines it. The selection is free:
  any combination can be measured and any combination excluded, down
  to one cell. Only the selected cells are generated and compiled
  (N75). No compile-time axis becomes a run-time parameter to save
  cells.
- N11. Placements:
  - On GPU, each operand is local to the thread or remote. The remote
    memory of a cell is the shared memory or the global memory, never
    both: 15 placements. The remote operands take one of three batch
    layouts: 43 forms per backend.
  - On CPU there is one memory. The operands are solved in place in
    the batch, in one of six batch layouts, or all three are copied
    into arrays local to the thread, as a behaviour holds its
    Jacobian: 7 forms.
  - A form in the batch keeps its memory traffic in the measure. The
    local form has its transfers masked (N92).
  - The widths of AoSoA are a list in the declaration of the space.
    A width is fixed at compile time in its cells: it adds generated
    cells, not code.
- N12. Shared memory is sized at launch. The size of one thread is
  known at compile time, the block size is a run-time value and the
  limit of the device is read at run time: one cell serves every block
  size and every device. There is no static form.
- N13. Cases:
  - Every entry point of the family is a case: `factorize`, `solve`,
    `solve_inplace`, `substitute`, `substitute_inplace`,
    `substitute_canonical`, and the forms with several right-hand
    sides, `solve_multirhs`, `solve_inplace_multirhs`,
    `substitute_multirhs`, `substitute_inplace_multirhs`,
    `substitute_canonical_multirhs`, `forward_inplace_multirhs` and
    `backward_inplace_multirhs`.
  - A sequence that an application runs is a case too. The first ones
    are those of a behaviour generated by MFront: `solve_inplace` at
    each Newton iteration; for the tangent operator, `factorize` then
    `substitute_inplace` once per column, as today, or `factorize`
    then the canonical substitution of every column at once, as TFEL
    #1493 proposes. A sequence with several columns takes their number
    from the axis of the right-hand sides.
  - One configuration serves every call of a sequence: it is a member
    of the behaviour, and the factors depend on it.
  - Each case is measured apart. A consumer weighs the cases by its
    own workload.
- N14. A case states what it needs before the timed region, such as
  factors made with the same configuration, and what it destroys. The
  preparation is never timed.
- N15. Equivalent cells are measured once. The rule is written once,
  next to the space, and a pruned cell names the cell that stands for
  it. An equivalence is exact, the same code or the same bits. Two
  cells that ran at the same speed on one machine are not equivalent.
  Known equivalences:
  - A pass width at or above the number of right-hand sides is one
    pass: the same machine code (checked 2026-12-20). 20 pairs of a
    number of right-hand sides and a pass width, instead of 30.
  - The Dynamic solver ignores `unroll_loops` and `runtime_indices`.
  - A tile size at or above N is a single tile. In the Static solver
    a single tile ignores `tile_size` and `schedule`, under both row
    interchanges: the same code (checked 2026-12-24 on three entry
    points, N from 3 to 16, GCC 15 and Clang 22). One cell stands for
    all of them.
  - On several tiles, `runtime_indices` governs the right-hand sides
    and the solutions local to the thread, and nothing else. A cell of
    the Static solver whose vectors are all remote, or that has none,
    is the same code under both values (checked 2026-12-24 on N = 7,
    8 and 12, with the operands in the batch, then with the matrix
    local and the vectors in the batch, GCC 15 and Clang 22). One cell
    stands for both. On a single tile both values are measured in
    every placement.
- N16. The space of a family is declared once, in one file. The build,
  the binaries and the analysis derive from it, so that a missing cell
  is detected and not silently absent.
- N17. The space grows without touching what exists: a new value adds
  cells and changes none.
- N18. Every cell of the space has a status, measured or not: not
  built, compile budget exceeded, skipped with a reason, failed check,
  measured.
- N88. The Dynamic solver is covered exactly as the Static one: the
  same axes, the same 13 entry points (N13), the same placements and
  batch layouts. It has two knobs less: it ignores `unroll_loops` and
  `runtime_indices` (N15). One of its cells is generated for one
  dimension, as a cell of the Static solver, and hands that dimension
  to the solver as a value that the compiler cannot see. Otherwise the
  compiler specialises the code, and the cell no longer measures the
  Dynamic solver. The equivalence of the single tile does not hold for
  it: the tile size and the schedule are compiled in, and each pair is
  another code.
- N97. The tile sizes 3 to 6 are swept on every dimension. Where none
  of them reaches N, a single tile is one more value of the axis,
  `tile_size = N`, up to N = 16 in `float` and N = 12 in `double`. The
  two bounds are values of the declaration of the space.

Size of the space for one case with right-hand sides, Static solver.
On several tiles, the tile sizes below N, the 2 schedules and the
2 row interchanges are up to 16 algorithm combinations. A single tile
adds 2, one per row interchange (N15, N97). The 2 values of
`unroll_loops`, of `inline_functions` and of `runtime_indices` and the
2 layouts make 16 cells of each combination, or 8 on several tiles
with remote vectors, where `runtime_indices` changes nothing (N15).
Over the dimensions 1 to 32 and both precisions, that is 14 976 cells
for a placement with local vectors and 7936 for one with remote
vectors. The ten larger dimensions add 5120 and 2560. With the forms
of N11, the dimensions 1 to 32 are 62 592 cells for each CPU compiler
and 475 008 cells for each GPU backend. The Dynamic solver has 64
combinations for each dimension and precision, 80 where a single tile
is swept: every tile size and schedule is another code, and it ignores
`unroll_loops` and `runtime_indices`.

The cases multiply these numbers. The 6 entry points with one
right-hand side, the 7 with several under their 20 pairs, and the
sequences are about 150 cases: about 9 million cells for a CPU build
tree and 71 million for a GPU backend. The space is declared whole and
never built whole: a campaign selects (N10).

Why a single tile is swept above N = 6. No listed size reaches N
there, and a single tile stays the fastest form on some targets well
beyond. Time per system in nanoseconds, a single tile against tiles of
4 (one workstation, 2026-12-24; on GPU the factorization under
`Logical`, systems generated in the kernel; on CPU `solve` under
`Physical`, local operands):

| | N | single tile | tiles of 4 |
|---|---|---|---|
| RTX 5080, nvcc 13.0, `float` | 8 | 0.156 | 0.294 |
| | 12 | 1.479 | 0.796 |
| same card, device code generated for `sm_90` | 8 | 0.083 | 0.328 |
| | 12 | 0.287 | 0.841 |
| | 16 | 3.668 | 2.111 |
| | 16, no row moves | 0.476 | 1.756 |
| Ryzen 7 9800X3D, GCC 15.3, `double` | 8 | 56.4 | 54.5 |
| | 12 | 160.0 | 98.9 |

The size where a single tile stops winning moves with the target, the
precision and the systems. The bounds of N97 sit one step beyond the
sizes where it stopped winning in these measures, so that a campaign
sees both sides. They are a choice of 2026-12-24, to move with the
data.

Why `runtime_indices` is an axis. The knob chooses how an array local
to the thread is reached where the index is known at run time only:
by the index (`Indexed`), or by a test of every index of an unrolled
range (`Tested`, the default), which keeps the array in registers on a
GPU. `Indexed` against `Tested`, geometric means (same workstation,
2026-12-24):

- Single tile on GPU, device code generated for `sm_90`, N = 4 to 12:
  1.1 to 1.8 times slower in `float`, 1.3 to 1.7 in `double`.
- Single tile on CPU: 13 % slower with GCC 15; with Clang 22, 4 %
  faster under `Logical` and up to 1.6 times slower under `Physical`.
- Several tiles on GPU, matrix in global memory and vectors local,
  substitution from stored factors: 28 to 40 % faster at N = 12 and 16
  in `float`.

Neither value wins everywhere.

Why the shared memory is sized at launch:

- It is the form that fits any block size and any device, and the only
  one above 48 KB per block.
- A behaviour generated by MFront holds its Jacobian as a member of
  fixed size, local to the thread. If it used shared memory, it would
  know the size of one thread at compile time, but not the block size,
  which belongs to the code that launches.

The forms on CPU are different codes. Time per system in
nanoseconds, N = 12 in `double`, 256 systems (Ryzen 7 9800X3D, GCC 13.3
`-O3`, 2026-12-20):

| Configuration | AoS | SoA | local arrays |
|---|---|---|---|
| tile of 4, right-looking, the default | 341 | 716 | 353 |
| tile of 3, right-looking | 246 | 1236 | 224 |
| tile of 4, left-looking, column-major | 356 | 551 | 394 |
| physical interchanges, a single tile | 443 | 2996 | 418 |

The last line was measured before `Physical` honoured the tiles. It is
the code of a tile size at or above N today. `Physical` in tiles of 3
to 6 is not measured here.

In another program, AoSoA of width 4 to 64 ran within 15 % of AoS for
these four configurations, and SoA 1.9 to 7.3 times slower than AoS.
These cells shared one unit, which moves a time by up to 19 % under GCC
(3.5). The gaps between AoS and the local arrays are within that. Those
of SoA are not.

TiledLUpp solves one system at a time, in scalar code: GCC emits 12
packed arithmetic instructions against 276 scalar ones for a cell of
N = 12. AoSoA therefore changes its memory accesses, not its
vectorisation. It is the layout that a solver vectorised across systems
needs, and the harness is ready for one.

The places on GPU do not rank alike either. Time per system in
nanoseconds, default configuration, 262 144 systems, load from global
memory and store of the solution included (RTX 5080, nvcc 13.0, `-O3`,
2026-12-20):

| | local | shared, SoA |
|---|---|---|
| `double`, N = 8 | 1.57 | 1.39 |
| `double`, N = 12 | 3.54 | 5.89 |
| `float`, N = 8 | 0.75 | 0.46 |
| `float`, N = 16 | 8.80 | 2.48 |

These two tables come from one machine each. They show that the forms
must all be swept. They decide nothing else.

### 3.3 System sets

- N19. A cell is measured on several system sets, selected at run
  time.
- N20. Synthetic sets are named kinds with parameters and a seed, as
  the test matrix generators of LAPACK and MAGMA name theirs. Kinds
  needed:
  - uniform random entries, in [-0.5, 0.5] as the LINPACK and HPL
    generators: the reference kind;
  - the same with a given share of the entries set to zero at random:
    the kind that makes the solver search a pivot under the tile;
  - identity-dominated systems, as the Jacobians of MFront: no row
    moves;
  - a given condition number;
  - a designed pivot behaviour: moves inside the tile only, or a search
    below the tile on a given share of the columns;
  - the same pivot sequence for every system of the batch, or another
    one for each system, which matters inside a warp;
  - the pathological systems of #18.

  What these kinds ask of TiledLUpp, counted with its out-of-tile
  counter on 100 000 systems per kind, default configuration, N = 4
  to 32 (2026-12-21):
  - The default configuration is not the partial pivoting of LAPACK. A
    row stays in place when it reaches a tenth of the best candidate
    of the tile, and the search goes under the tile only below an
    absolute threshold.
  - Uniform entries: no system searches under the tile in `double`,
    0.02 to 0.05 % in `float`, and one row in nine moves. Under the
    partial pivoting of LAPACK the same systems move every row but
    one.
  - With 10, 25, 50 and 75 % of zero entries: 0.07, 3.5, 44 and 98 %
    of the systems search under the tile. Many are singular at small
    dimensions: 6.7 % at N = 8 with half of the entries zero.
  - Identity-dominated systems: no row moves.
  - On CPU a factorization of uniform systems takes 5 times the one
    of dominant systems at N = 4, 2.1 times at N = 8, 1.4 times at
    N = 16 and 1.1 times at N = 32. Half of the entries zero add 33 %
    at N = 8, 9 % at N = 16 and 3 % at N = 32.
- N21. A synthetic set is deterministic and identical on the host and
  on the device. It is generated from the index of each entry, as
  `examples/common/hash01.hpp` does, so that a device regenerates its
  batch in place and the host checks it.
- N22. Captured sets hold systems extracted from real simulations. Each
  records its provenance (code, version, behaviour, loading, iteration)
  and the license of its source.
- N23. A stored set is a self-describing binary file, exact to the bit,
  read from C++ without dependency and from Python. Large sets stay out
  of git: they are fetched on demand and checked by a checksum. The
  synthetic sets need no download.
- N24. A captured set exists for the dimensions of its source only.
  The harness accepts a sparse coverage: each set states the
  dimensions and precisions it serves.
- N25. Each set is characterised once: share of the columns that move a
  row, share that search below the tile, condition numbers. The results
  are read against these figures.

Candidate sources of captured sets, none examined yet:

- the behaviours of the TFEL tests and of MFrontGallery, run by MTest;
- the cases of `mfem-mgis-examples` and of `mm-opera-hpc`;
- other open constitutive libraries: NEML and NEML2, ExaCMech with
  SNLS, DAMASK;
- for the larger dimensions, the Jacobians of chemical kinetics:
  PelePhysics, pyJac, Cantera.

### 3.4 Backends

- N26. Three backends: OpenMP on CPU, CUDA and HIP on GPU.
- N27. No other programming model is in scope.
- N28. A backend provides four things and no more: where the batch
  lives and how it is filled, how a cell is launched on it, how the end
  of the launch is awaited and timed, and what the environment is
  (device, driver, launch geometry). The families and the cases know
  no backend.
- N29. On CPU, the parallel region belongs to the runner. A cell is a
  plain loop over one batch, with no pragma. Every thread runs the same
  cell at the same time, on its own batch. One thread alone gives the
  measurement of an idle machine, with the same binary.
- N30. A build tree has one C++ toolchain. A campaign therefore spans
  several build trees, and their records must merge.
- N31. A cell keeps its identifier on every backend, so that it is
  compared across backends.

### 3.5 Measurement

- N32. The timed region is the case on a whole batch, the solver
  inlined in the loop or in the kernel, as in a real use. No call
  through a pointer per system.
- N33. In-place solves destroy their operands: the inputs are restored
  between two repetitions, outside the timed region.
- N34. On CPU the batch of N96 is given per thread, so that it is an
  exact multiple of the threads. By default it is the smallest whose
  operands reach 16 times the cache within reach of a thread: the sum,
  over the data caches of its core, of the size of each divided by the
  number of measured threads that share it. Every thread gets the
  batch of the thread with the largest reach. When a size cannot be
  read, the batch is 256 MiB per thread. A batch that does not fit the
  memory read by the probe is reduced, and the record says so. The
  batch can be changed.
- N35. On GPU the batch is a whole number of waves, and many of them:
  the size of a wave comes from the occupancy query of the runtime. No
  wave is partly filled. By default it is the smallest whole number of
  waves whose operands reach 16 times the last cache of the device,
  and 4 GiB at least. At most one sixteenth of the batch can then come
  from the cache, on any device. The floor is 16 times the largest
  cache known in 2026, the third level of 256 MiB of an MI300A. It
  covers a reading that is missing or wrong: HIP reports the second
  level of one die only, and the kernel driver listed wrong sizes in
  some versions (3.6). A fixed number of systems or of waves does not
  work: the smallest systems then fit the cache of the device. N34
  applies when the device cannot hold the batch. The default block
  size maximises O + W, with O the theoretical occupancy and W the
  average fill of the waves, and is the smallest one among equals. W
  is 1 when the batch is a whole number of waves. O and W are recorded
  with each measurement. The block size stays a run-time axis (N10).
  A block size that a cell cannot launch is not run, and the record
  says so.
- N36. A measurement has warm-up runs, then a few repetitions. With a
  large batch they only expose a disturbed run. The warm-up ends on a
  stable control time, not on a set duration: the clocks of a
  processor and of a device follow the load. On GPU the first launch
  of a kernel is never a sample: it loads the code and wakes the
  device. The samples start at the second launch. The samples are
  kept: no statistic is chosen at measurement time.
- N37. For an operand that lives in the batch, the memory is part of
  the measure (N92, N96). The baseline cell (N41) tells its part of a
  time.
- N38. Each cell has a time budget. The repetitions adapt to it, so
  that a slow cell does not hold a campaign.
- N39. Every measured cell is verified: the solutions against an
  independent oracle through the normwise backward error, and the count
  of solved systems against the expected one. A cell that fails is
  recorded as failed and never timed in silence. The backward error and
  the out-of-tile counter are recorded: they serve #18.
- N40. The noise is measured, not assumed:
  - a control cell is a cell compiled twice, from the same source,
    under two names. The gap between the twins is what a difference
    between two cells must exceed to mean anything. With one cell per
    unit, twins ran within 1 % of each other on 2026-12-20, under GCC
    and under Clang;
  - the order of the cells is shuffled between repetitions, and cells
    are compared inside one run. On 2026-12-20, another build on the
    workstation moved the times of a program by 30 to 60 % from one
    minute to the next;
  - the environment is recorded: load of the machine, frequency
    governor, binding of the threads, state of the GPU clocks;
  - comparing two cells is the work of the tools that read the
    records (N6). The harness gives them the samples and the twins.
- N41. Each placement has a baseline cell. The cost of the solve is
  read against it, since the loads and the stores can be the whole
  time. On GPU it also holds the cost of the launch and of the
  scheduling of the blocks.
- N42. Times are reported per system, with the systems per second.
- N43. Other quantities are recorded with the time, since they explain
  it: compile time, peak memory of the compilation and code size of
  the cell; on GPU the registers per thread, the stack frame, the
  spills and the occupancy. The clocks of the machine are recorded
  with each measurement, read before and after its samples: on CPU
  the frequency of the cores it used, with the governor and its
  driver; on GPU the clocks and the performance state of the device.
- N44. The cells are compiled at `-O3`, the only level measured. On
  CPU, both GCC and Clang are measured. The harness imposes no
  version. The suggested references are GCC 15 and Clang 22, each in
  its last corrective release (15.3 and 22.1.8 in December 2026): the
  series before the current one, recent, with its fixes released. On
  GPU the suggested reference is the latest CUDA or ROCm version that
  the driver of the machine accepts. On CPU the architecture flag is
  the one of the machine that runs, named in the preset (N51). A
  record states the compiler that built its cell (N70).
- N89. A cell is timed inside the program, with the idiom of its
  backend, never by an outer profiler. On CPU: the monotonic clock of
  each thread around its batch (N55). On GPU: the events of the
  runtime around the launch (`cudaEventRecord`, `hipEventRecord`), as
  NVBench does, and the host clock after a synchronisation of the
  device, as the RAJA Performance Suite does. Both times are recorded.
  The reference is the host clock: it is the time that an application
  pays, and it has the same definition on CPU, with CUDA and with HIP.
  The events are a control.
- N91. There are two harnesses. The pure LU harness isolates the
  solve: it stands for no use, and this document specifies it. The law
  harness runs the solver inside a kernel of constitutive law, as
  MFront generates it: the kernel reads its state in memory, builds
  its operands and solves, and nothing is isolated. It holds several
  laws: a simple one, a moderate one and a really complicated one. It
  is specified apart.
- N92. In the pure LU harness, the accesses of the solve to the place
  where an operand lives are measured. What only brings an operand to
  that place before the solve, or takes the result out after it, is
  masked. A processor computes in its registers only, so every operand
  passes through them:
  - an operand in global memory on GPU, or in the batch on CPU:
    nothing is masked, its round trips to memory are the placement;
  - an operand in shared memory: the load from global memory before
    the solve and the store to global memory after it are masked, the
    accesses between the shared memory and the registers are measured;
  - a local operand: the load from global memory, or from the batch
    on CPU, before the solve and the store after it are masked. Local
    operands that do not fit the registers live in the local memory
    of the thread: these accesses belong to the solve and are
    measured.

  The rule applies to each operand of a placement.
- N93. A masked transfer goes through a table that stays in the
  cache. A sample is one table: K different systems of the set, the
  most within 1 MiB, a power of two, 256 at least. Thread i reads
  system i modulo K and stores its result in slot i modulo K: the
  threads of a warp hold different systems, and the threads that hold
  the same system store the same values. The next sample takes the
  next K systems. A system depends on its set and on its rank only:
  every backend solves the same table for the same sample. On GPU the
  launch has the size of N35, whatever the placement. Masked is not
  free: a read and a write in the cache remain, and the baseline cell
  gives them (N41). A thread takes all its operands from one system.
  In a placement that mixes an operand in global memory with a masked
  one, the slot of thread i in the batch holds system i modulo K, as
  the table does. On GPU the table is stored in packs of the warp
  size read by the probe, so that the threads of a warp read
  neighbouring addresses.
- N94. On CPU every thread solves the table of a sample once: a core
  that solves a system again solves it faster. The thread copies a
  window of the table to its own buffer outside its clock, a quarter
  of its share of the second-level cache, 256 KiB when it cannot be
  read. It then takes each system from the buffer to its local arrays,
  solves it, and stores the solution in the buffer. The buffer holds
  one system after the other.
- N95. A measurement that goes through tables holds 32 samples at
  least, so 8192 different systems at least. The samples are kept
  (N36). Each sample solves other systems, so a reader takes their
  mean: a median would drop the costly systems.
- N96. An operand that lives in the batch is measured on a batch out
  of the caches, on CPU as on GPU. A batch has no size of its own: in
  the caches the time per system depends on the size chosen, on N and
  on the machine, and out of them it no longer does. The batch holds
  different systems, in the order of the set, unless the placement
  also uses the table (N93). Its size comes from the probe (N34,
  N35).

Why a cell must be alone in its unit. GCC decides what to inline with
budgets on the size of the whole unit, so the code of a cell depends on
its neighbours. Time of a cell against the same cell alone in its unit,
N = 12 in `double`, AoS, 256 systems per thread, every variant
interleaved in one program (Ryzen 7 9800X3D, GCC 13.3 `-O3`, three
runs, 2026-12-20):

| Cell | twin, alone | among 4 | among 36 | among 48 |
|---|---|---|---|---|
| tile of 3, right-looking | 1.00 | 1.00 | 1.02 | 1.18 |
| tile of 4, right-looking, the default | 1.01 | 1.00 | 1.08 | 1.14 |
| tile of 4, left-looking, column-major | 1.00 | 1.03 | 1.00 | 1.19 |
| physical interchanges, a single tile | 0.99 | 1.00 | 1.00 | 1.00 |

- The cell of the first line is 7051 bytes with the solver inlined when
  it is alone, and 1171 bytes with a call among 48. The cell of the
  last line has the same code in the four units.
- The gap is a difference of code, not noise: the three runs gave
  1.180, 1.182 and 1.179, and a large batch keeps it.
- Clang gives the same code in the four units.
- With the inlining forced in the library, GCC gives the same times
  alone and among 48, within 1 %.
- GCC names the limit in its report: `inline-unit-growth`, for 167
  calls of a test unit of ten dimensions (GCC 14.2, 2026-12-21). The
  library asks for plain `inline` on CPU.
- At N = 4, on systems never solved before, the same loop takes 36 ns
  and 61 ns in two units of ten dimensions, and 45 ns alone in its
  unit, where one step of the solver stays out of line.
- A cell alone with the inlining forced: 33 ns at N = 4 (45 as
  declared), 93 ns at N = 8 (107), 239 ns at N = 12 (242). Not
  measured with GCC 15.

One cell per unit is thus needed for the measure, not only for the
build (N74). A cell alone often gets the most inlining of GCC, not
always. The same configuration in a large unit of an application may
get less. The library declares its inlining and the compiler of the
caller decides: the harness does not force it.

Why the inlining becomes an axis. Clang inlines under a fixed cost
threshold, and the steps of the solver are above it. On one machine,
with Clang 16 to 20, 22 and 23:

- 5 to 9 functions of the Static solver stay out of line, the entry
  point included.
- Over 64 cases (three entry points, a Newton loop around the solver,
  both precisions, N = 3 to 24, Clang 17 and 22), forcing the inlining
  is 1.8 times faster in median, and 32 % slower in one case.
- With GCC 12 and 14, forcing changes the time by -25 to +27 %, with
  no rule. With eight calls of the solver in one function, it
  multiplies the code of GCC by six.
- Forcing does not grow the code with N, up to N = 128.

Neither choice wins everywhere: it has to be measured. The library
has a knob in its configuration, `inline_functions`, with three
values: `Forced`, `CompilerChoice`, the default, and `Forbidden`. No
value follows the target: choosing per machine is the role of the
autotuner. The harness sweeps the first two values as any other knob
and passes no macro.

What the rules N92 to N96 rest on. Out of the caches, with every core
or the whole device busy, the time of a small system is the time of
its loads and stores. Measured on one workstation, 2026-12-21 (Ryzen 7
9800X3D, RTX 5080):

- On CPU with 8 threads, a batch solved in place out of the caches
  is read at 3 GB/s per thread and written back at the same rate,
  for every N from 1 to 16, on a loaded machine and on an idle one.
  A fixed count of 12 500 systems per thread is in the caches or out
  of them, depending on N and on the machine.
- On GPU, in place in global memory, the cell and its baseline
  agree within 1 % at N = 2.
- The solve cannot be isolated by a subtraction: the loads and the
  solve overlap, and their times do not add. Nor by a clock read
  inside the kernel, which also counts the other threads of its
  multiprocessor.
- A placement that copies its operands to local arrays costs 1.0 to
  2.0 times more when they come from the batch than from a table
  that stays in the cache. The ratio follows the local memory of
  the resident threads against the cache of the device, not N: 1.0
  below 30 MB, 2.0 at 47 MB, 1.2 at 277 MB, for a cache of 67 MB.
  The stream of the batch evicts the local arrays.
- On GPU, with tables of one size, one system for every thread is
  15 to 26 % faster from N = 4 to 8, 5 % at N = 16, and the same
  from N = 24: the threads of a warp then follow one path. The same
  32 systems in every warp stay within 5 % of a full table. At
  N = 4 they move from -12 to +5 % with the 32 systems that are
  drawn. The diversity inside a warp is what counts, and a table
  keeps it.
- On CPU a system solved again and again is solved faster than a
  new one: 5 to 12 % from N = 8 to 32, 41 % at N = 6, up to
  3.2 times at N = 4, with a table of 4096 systems. The branch
  predictor is the likely cause, not checked with a counter. The gap
  depends on the processor and on the code that the compiler wrote.
- On CPU, when each system is copied to local arrays and the batch
  is only read, a batch streamed from memory costs as much as new
  systems held in the cache of the core at N = 4, 3 % more at N = 6
  and 8, 9 to 27 % more from N = 12 to 32.
- On CPU, when the batch is solved in place, it is read and written
  back. Out of the caches it then costs 1.2 to 2.8 times the time
  of a batch in the caches with 8 threads, up to 1.4 times with 4
  threads, and the same within 2 % with one thread up to N = 16:
  the cores share the memory.
- On CPU the time per system of a batch solved in place stops
  moving when the batch of a thread reaches 16 times the cache
  within its reach, its second-level cache plus its share of the
  third: within 1.2 % with 8 threads and with 4, one noisy case at
  2.2 %. At 8 times it is still 3 to 6 % below.
- On CPU a table solved again at each sample is solved faster from
  its third time: 34 to 54 % at N = 4, 18 % at N = 8, 4 to 10 %
  from N = 12 to 24. With a new table at each sample the time is the
  one of new systems, and the samples agree within 1 %.
- On CPU the frequency of the cores follows the load. On the
  workstation (driver `amd-pstate-epp`, governor `powersave`) the
  cores start near 3.3 GHz for a maximum of 5.2 GHz, and a program
  runs 25 % slower during its first second.
- On GPU a launch on a table that the device never read lasts as
  long as the next launch on the same table: the medians agree
  within 0.5 %. One warm-up launch per kernel is enough. A batch
  solved in place lasts the same whether it holds copies of the
  table or systems all different, within 1.5 %.
- On the workstation one launch out of eight lasts 20 to 25 % more,
  with the desktop on the same device and its clocks not locked. Its
  clock went from 360 MHz at rest to 2617 MHz under load, for a
  maximum of 3090 MHz.
- On GPU a table of 2 to 3 MiB lasts as long as a table within
  1 MiB up to N = 12, 1 to 2 % more at N = 16 and 24 in `double`,
  5 % more at N = 16 in `float`.
- On GPU the time follows the row moves of the systems: dominant
  systems, uniform systems and systems with half of their entries
  zero take different times (N20).
- On sets that mix these three kinds, the last one included alone,
  the mean of 32 tables of 256 systems stays within 0.5 % of the one
  of tables of 4096 (N = 8 to 24). From one table to the next the
  time moves by 1.2 to 3.1 % with tables of 256, by 2.2 to 5.8 % with
  tables of 64, by 0.3 to 1.7 % with tables of 4096.
- A larger table costs time, dense systems, against the table
  within 1 MiB. With 256 systems: under 2 % up to N = 64. With 512:
  1 to 2 % at N = 16 and 24, 3 to 5 % at N = 32. With 1024: 3 % at
  N = 16, 9 to 14 % at N = 32. With 4096: 11 to 18 % from N = 16.
  With 16 384: 17 to 59 %.
- On CPU, 20 measurements of 32 tables of 256 systems, each on other
  systems, differ by 0.6 to 1.8 % on a set that mixes systems of
  different costs and by 0.4 to 2.2 % on a set of one kind: the mix
  adds nothing that the noise of the timing does not hide. From the
  times of the kinds of N20, the sampling error of 8192 systems of a
  set that mixes them is 0.8 % at N = 4 and 0.5 % at N = 8.
- On GPU a table in packs of 32 systems costs 5 to 19 % less than a
  table that holds one system after the other, from N = 4 to 16, and
  the same elsewhere (local placement). On CPU the buffer that holds
  one system after the other costs 4 to 17 % less than one array per
  entry, from N = 4 to 32.
- On GPU, storing the solutions in a table kept in the cache instead
  of global memory gives the same solutions. It changes nothing up to
  N = 12 in `double`, -2 to +5 % from N = 16 to 32, and 6 to 15 % in
  `float` at N = 16 (local placement).

Why these rules hold on any machine:

- No rule depends on the name or the vendor of a machine. A size is
  either read by the probe, or the same on every machine.
- The table is the same on every machine on purpose: it is the data.
- 256 is a multiple of every warp width and of every AoSoA width: a
  table is a whole number of warps and of AoSoA blocks on every
  backend.
- On CPU the timed part of a masked operand works in the buffer of
  its thread, and each thread solves the table: the number of cores,
  of sockets and of memory nodes does not change a sample.
- The price of the table depends on the device: its cache against the
  local memory of its resident threads. It is measured on one device.
  A device whose second-level cache is split between dies holds less
  per die: the probe compares the table with the smallest level that
  a thread reads, and the record says when the table exceeds a quarter
  of it.
- The floors, 4 GiB on a device and 256 MiB for a CPU thread, are the
  same on every machine. The first is 16 times the largest device
  cache known in 2026. The second is 16 times 16 MiB: the largest
  cache per core found, on AMD X3D processors, is 13 MiB with every
  core busy.
- The factors, 16 times the cache and a quarter of it, were set on
  one machine. With 8 threads and with 4, which changes the reach of
  a thread, the same factor finds the plateau.
- A size that the probe cannot read, or reads wrong, can be given in
  the preset of the machine. A record states each size with its
  source: read, given or unknown.
- A batch holds less than 2^31 elements in each array: the strides of
  the library are `int`.
- The record holds the number of functions of the library left out of
  line in a cell, read in its object file.
- With HIP the local placement and its table were built from the
  same source as with CUDA and run on an integrated AMD device: same
  solutions, host clock and events within 0.3 %, and the occupancy
  query answers. Nothing else has run with HIP, nor on a second
  machine.

### 3.6 Machines the design must hold on

The harness is designed once, for the three kinds of machines of the
reference campaigns: a workstation with a consumer CPU and a consumer
NVIDIA GPU, a cluster with server CPUs and professional NVIDIA GPUs, a
cluster with server CPUs and professional AMD GPUs. A measurement taken
on one machine never fixes the design.

- N45. The harness skips a cell only when it is exactly the same
  computation as another one, on every machine (N15). It never skips a
  cell because it ran as fast as another one somewhere: that may be
  false on the next machine.

The probe:

- N46. A probe runs once at start and reads the machine. On CPU: the
  allowed cores, the physical cores and their kinds, the sockets, the
  caches, the frequency governor, the load. For each visible device:
  its name, its architecture, its number of multiprocessors, its warp
  width, its limits of shared memory, its memory, the cache sizes that
  the runtime or the kernel driver reports. For each cell on a
  device: its registers, its stack frame, its occupancy.
- N47. The probe has two uses. It sizes the run: threads, batch,
  blocks, waves. And it is the context written in the records.
- N48. The probe depends on nothing: the affinity mask and `sysfs` on
  CPU, the CUDA or HIP runtime on GPU. hwloc, the usual library for
  the CPU part, is not required. A value that cannot be read is
  recorded as unknown.

Where the cache sizes come from, read in the documentation and the
sources of the runtimes and of the Linux kernel (2026-12-21):

- CPU: `/sys/devices/system/cpu/cpu*/cache/index*/` gives the level,
  the type and the size of each cache, and the CPUs that share it.
  The sizes, the sharing and the number of levels can differ from one
  core to the next: the probe reads every measured core. An arm64
  machine whose firmware does not describe its caches shows no size
  there, and the C library has no other source. A virtual machine may
  show sizes that are not those of its host.
- NVIDIA: `cudaDeviceProp::l2CacheSize` is the whole second-level
  cache of the device, in bytes. No other level can be read.
- AMD: the kernel driver lists the caches of each device in
  `/sys/devices/virtual/kfd/kfd/topology/nodes/*/caches/*/properties`,
  in KiB, readable without privilege. It lists the second level of
  one die, the number of dies (`num_xcc`), and the third level when
  the device has one. `hipDeviceProp_t::l2CacheSize` is the same
  second level of one die, in bytes: HIP gives no third level. A node
  is matched to a HIP device by its PCI address.
- For the devices before the MI300 family, the kernel holds these
  sizes in its own tables.
- Known wrong readings for an MI300: Linux 6.5 and 6.6 list 8 MiB and
  no third level, Linux 6.7 lists the second level already multiplied
  by the number of dies. The driver packages of ROCm 5.7 to 6.1 do
  the same. Before Linux 5.14 no second level is listed for any
  device. A container can be denied these files.

Build:

- N49. The build scales with the cores, from 8 to several hundreds:
  one cell per unit, no serial step. The peak memory of a unit bounds
  the number of jobs: 0.2 GB with GCC and Clang, 0.5 GB with nvcc,
  0.9 GB for the heaviest cell seen.
- N50. The build tree can sit on a local disk. Tens of thousands of
  small files are slow on a network filesystem.
- N51. The build host is not the run host: a login node has another
  CPU and no GPU. Configuring and building need no device. The target
  architectures of the CPU and of the GPU are explicit flags of a
  preset, never those of the build host by default.
- N52. The harness asks no more than the library: the same floors for
  CMake, the compilers and C++20, Makefiles or Ninja. The precompiled
  header and the compiler cache are optional.

Measurement on CPU:

- N53. The cores to use come from the affinity mask that the scheduler
  gives, never from a count of the machine. One bound thread per
  physical core, whether the hardware threads are enabled or not.
- N54. Each thread allocates and first touches its own batch, so that
  the memory stays local on several sockets.
- N55. Each thread reads its own clock around its own batch. The fork,
  the join and the slowest thread never enter the time of a cell, with
  8 threads or with 256. A repetition records the spread over the
  threads, not one sample per thread, so that a record keeps its size
  on any machine.
- N56. The reference is the loaded machine, every core busy. A server
  CPU runs slower under load than with one busy core, and production
  runs loaded.
- N57. Cores of different kinds are not mixed in one statistic.
- N58. The record states whether the batch of a thread fits the
  caches read on the machine, and whether the batch of a device fits
  its cache.
- N59. Nothing assumes x86: a portable clock, and every flag of an
  architecture in a preset.
- N90. The harness runs on Linux only: the probe reads its affinity
  mask and its `sysfs`. The library keeps its other platforms.

Measurement on GPU:

- N60. The device comes from the visible set that the scheduler gives.
  One process per device, one launch at a time on a device.
- N61. The limits of a device are read at run time: shared memory per
  block, device memory, width of a warp, which is not 32 on every
  device. A cell that does not fit is skipped with its reason. The
  block sizes are multiples of the warp width.
- N62. Nothing needs root. The harness does not lock the GPU clocks: it
  records their state.

On a cluster:

- N63. A compute node may have no network. The stored sets are fetched
  in a step apart, before the run.
- N64. A campaign fits a batch scheduler: its shards are independent
  jobs, a time limit is absorbed by the restart (N69), and each process
  writes its own file.
- N65. Measuring needs no Python. Launching and merging use its
  standard library only. The analysis can run on another machine.

### 3.7 Speed of a campaign

- N66. On CPU, one process uses every allowed core (N53 to N55).
  Every core runs the same cell on its own part of the batch and times
  it: a run gives one time per core, 8 on the workstation, more than a
  hundred on a server node.
- N67. The runner uses no MPI.
- N68. A campaign is cut into shards: one process per GPU device, one
  job per node. Their records merge (N72).

On the workstation (8 cores), 8 bound threads give the times of one
thread within 1 % (median of 48 cells, rank correlation 0.999). Two
busy hardware threads per core cost 56 %.

### 3.8 Records

- N69. A record is a row, appended as soon as its measurement ends. An
  interrupted run loses nothing, and a restart skips what is recorded.
- N70. The records are CSV files: one row per sample, with the cell
  identifier, one column per axis and per run-time value, the status
  and the checks. The context read by the probe (N46) and the build
  (host, job, compiler, flags, TDLS commit and whether the tree was
  clean, date) are written once per run, beside the rows. Each row
  names its run.
- N71. The records are written in `benchmarks/results/`, which Git
  ignores. They exist on the machine that ran the campaign and are
  never pushed.
- N98. A record of a GPU cell holds a hash of the device code of the
  cell. nvcc 13.0 does not generate the same device code at each build
  of one source: 15 builds of one cell gave four variants of one
  kernel, one of them 15 % slower (2026-12-24). Two measurements of a
  cell are thus known to be of the same code or not. A gap between
  two GPU cells built once each means nothing below that spread.
- N72. Records merge across shards, build trees and machines by
  concatenation: no state outside a row and its run.
- N73. The whole measured space is kept. A tuning strategy is then
  evaluated offline against it, without running anything again.

### 3.9 Build

- N74. One cell per translation unit. Many small units use every core
  of a build machine.
- N75. The units of one family and one backend are the sources of one
  target. They are generated in the build tree: one small file per
  cell, which defines the axis values and includes the one hand-written
  cell source.
- N76. A cell unit includes the library, the header of its case, the
  header of its backend and one small header that defines the cell
  interface. Nothing else. A change of the harness core never
  recompiles a cell.
- N77. The harness core is compiled once per build tree: command line,
  registry, protocol, statistics, records, set reader, oracle. It
  instantiates no template of the library.
- N78. Cells register themselves. A binary made of any subset of cells
  is valid.
- N79. The selection has three levels: at configure time, which cells
  exist (lists and presets); at build time, one target per family and
  backend; at run time, filters on the axes.
- N80. Each unit has a compile budget. A cell that exceeds it is
  recorded as such and the build goes on.
- N81. The build is bounded by the cores and the memory only: real
  targets, no serial convenience target. The generated sources are
  stable, the same cell giving the same bytes, so that a compiler cache
  hits after a reconfiguration.
- N82. A precompiled header is used where the toolchain has one.
- N83. The Dynamic solver gives a cheap first coverage: its solver
  code is the same at every dimension (N88).
- N84. A smoke subset is small enough for the CI. It guards the harness
  against rot and measures no performance.

Compile times measured on 2026-12-20 (Ryzen 7 9800X3D, `-std=c++20
-O3`, one run each, `double`, AoS operands in host or global memory
unless stated):

| | GCC 13.3 | Clang 20.1 | nvcc 13.0 |
|---|---|---|---|
| unit that only includes the library | 0.52 s | 0.60 s | 1.84 s |
| one `Logical` cell, N = 12 | 0.62 s | 0.70 s | 1.92 s |
| one `Logical` cell, N = 64 | 0.61 s | 0.72 s | 1.86 s |
| one `Logical` cell, N = 12, precompiled header | 0.36 s | 0.29 s | not tried |
| 36 cells of N = 12 in one unit | 13.1 s | 4.5 s | 20.4 s |
| one `Physical` cell on a single tile, N = 32, local operands | 39.8 s | 1.27 s | not tried |

What the table says:

- The fixed cost of a unit dominates a single `Logical` cell: 80 % and
  more of the unit.
- One cell per unit costs more CPU time in total and less wall time,
  as long as the cores are there. With nvcc, 36 units of one cell cost
  about 69 s of CPU time against 20 s for one unit of 36 cells.
- A precompiled header removes half of the fixed cost on GCC and two
  thirds on Clang.
- A few cells are far above the others (`Physical` on a single tile at
  N = 32 under GCC). Alone in their unit, they do not hold the others
  and the budget of N80 applies to them alone.
- The table predates `Physical` in tiles. Its `Physical` cell is a
  single tile of 32, which the tile sizes of 3.2 do not reach. The
  cells of `Physical` in tiles are not timed yet.

A rough estimate from these times, on the 16 threads of the
workstation, for one case of the Static solver over the dimensions 1
to 32: about 40 minutes for a CPU build tree and 20 hours for a GPU
backend, if every cell compiles as fast as a `Logical` cell of the
table. The cells with the inlining forced are not timed: forcing it
doubled the build of the tests of the library with GCC 14 and
Clang 22.
A server has more cores, each slower: its times are not measured.

The two ways to give each cell its unit, compared on 2304 cells (CMake
3.28, Makefiles):

| | sources generated in one target | one object library per cell |
|---|---|---|
| configuration | 0.3 s | 0.8 s |
| files in the build tree | 2329 | 18 457 |
| build with nothing to do | 0.2 s | 1.7 s |

### 3.10 Consumers

- N85. Comparison tables of two versions of the library, "current" and
  "corrected", split by placement and batch layout, by matrix layout
  and by CPU and GPU: two sets of records joined on the cell
  identifier.
- N86. The autotuner: the measurements of the whole space with their
  noise, so that the cost of a choice against the best one is
  computed.
- N87. The stability benchmark of #18: the same cells and sets, read
  through the checks of N39.

## 4. Idioms retained

Each line was read in the sources or in the documentation of the
project it names.

| Project | What the harness takes from it |
|---|---|
| RAJA Performance Suite | The triple kernel, variant, tuning: here case, backend, knobs. One source file per kernel and per backend (`ADD-OMP.cpp`, `ADD-Cuda.cpp`, `ADD-Hip.cpp`), the infrastructure apart in `common/`. A checksum of every variant against a reference one. "Not run" written in the output. |
| NVBench | Parameter axes, with type axes for what is fixed at compile time and value axes for what is swept at run time. `skip("reason")` for the combinations that are invalid or of no interest. Its warning on the combinatorial explosion. Its comparison by timing intervals, with the verdicts same, fast, slow and ambiguous. Its description of each device, read from the runtime: name, multiprocessors, memory, limits. |
| Google Benchmark | Registration and run-time filters. Repetitions interleaved at random, which lowers the variance from run to run. Multithreaded benchmarks, where every thread runs the timed loop. A context read once and written in the output: host, CPUs, caches, frequency scaling, load. The warnings on CPU frequency scaling and on address space randomization. |
| GoogleTest, Catch2 | Sharding: a shard count and a shard index split one binary over several processes. |
| SPEC CPU 2017 | The rate metrics: several concurrent copies of a benchmark measure the loaded machine. |
| Ginkgo | Warm-up runs, then repetitions. Test matrices fetched from an outer collection and kept out of the repository. A script for the whole campaign beside the manual runs. |
| MAGMA | Test matrices generated by named kinds, with a distribution of the singular values and a condition number. Tuned parameters shipped as tables per GPU in headers (`control/gbtrf_tuning/dgbtrf_batch_a100.h`, `dgbtrf_batch_mi250x.h`). |
| Kernel Tuner | Results appended to a cache file during the run, and a restart from that file after an interruption. A cache that covers the whole space lets tuning strategies be evaluated without running the kernels again. |
| Kokkos Kernels | Performance tests split by component (`perf_test/batched/dense`). Batched solvers on packs of the SIMD width: 4 or 8 `double`, 8 or 16 `float` on CPU. |
| Cabana | AoSoA with a vector length fixed at compile time. Its defaults: 16 on CPU, 32 on CUDA, the warp, and 64 on HIP, the wavefront. |

## 5. Proposed structure

```
benchmarks/
  DESIGN.md            this document
  CMakeLists.txt       the option, the backends found, one subdirectory per family
  core/                the harness, compiled once per build tree
    cell.hpp           the cell interface, the only harness header a cell includes
    registry           cells register themselves
    options            command line: list, filters on the axes, sets, protocol, shard
    protocol           warm-up, repetitions, budget, order of the cells, threads on CPU
    records            one CSV row per sample, appended
    probe              the machine read once: cores, caches, devices and their limits
    oracle             independent solve and backward error
  backends/            one header per backend, included by the cells of that backend
    openmp.hpp
    cuda_or_hip.hpp    one header for the two, as in the examples
  systems/             the system sets
    generators/        synthetic kinds, the same code on the host and on the device
    stored/            reader and writer of the stored sets
    sets/              one small description per set: kind, parameters, seed or source, checksum
    capture/           tools that extract systems from simulations, not built with the harness
  solvers/             one directory per family, each optional and independent
    tiled_lupp/
      space            the exploration space of the family, declared once
      cases/           one header per case: an entry point or a sequence
      cell.cpp.in      the one hand-written cell source
      CMakeLists.txt   lists the selected cells, one executable per backend
    cooperative_lupp/
    arrowhead_lupp/
  campaigns/           named selections of cells, sets and protocol; presets of the machines
  tools/               fetch of the sets, launch of the shards, merge, compare, tables, plots
  results/             the records of the campaigns run on this machine, ignored by Git
```

The names `solvers/tiled_lupp` and the like mirror `include/tdls`,
`tests`, `examples` and `docs/snippets`.

The structure rests on one narrow interface, `core/cell.hpp`:

- A cell is one translation unit. It instantiates one case of one
  family, for one point of the compile-time axes, inside the launch of
  one backend.
- It exports a descriptor (its identifier, its axis values, the sizes
  of the operands of one system) and plain functions: no template
  crosses the interface.
- The core sees descriptors and function pointers. It is called once
  per batch, never once per system.
- The unit of a cell is produced from the single hand-written
  `cell.cpp.in` and the values of its axes. Nobody writes a cell by
  hand.

One executable per family and per backend, such as
`tdls_bench_tiled_lupp_cuda`, holds the cells that were selected.

A cell identifier spells its axis values in a fixed order, for
instance:

```
tiled_lupp/solve_inplace/static/n12/f64/ts4/right/logical/unroll/row/matrix-shared/rhs-local/pivots-local/soa
```

## 6. Lessons of the first attempt

A first harness was written in August 2026: CUDA only, TiledLUpp only,
`solve_inplace` only, SoA only. Its branch was deleted on 2026-12-20.

What it showed:

- 5832 generated units, one per cell, with a median compile time of
  2.5 s per unit under nvcc.
- 72 cells (Static, unrolled, operands in registers, N of 64 and more)
  exceeded a compile limit of 300 s.
- A change in one header shared by every cell forced a full rebuild of
  2 h 30 to 3 h. N76 comes from there.
- That rebuild was interrupted by a shutdown. N69 and N80 come from
  there.
- A few cells ran 12 to 29 s per repetition. N38 comes from there.

What was right and is kept: the registry, one unit per cell, the
identifier as the primary key, the space listed in one place, a status
for every cell, a compile budget, the generation on the device checked
by a regeneration on the host.

What was missing: the CPU, HIP, the other cases, AoS, system sets
beyond one synthetic kind, and a narrow interface between the cells and
the core.

## 7. Decisions and open questions

Decided on 2026-12-20 and 2026-12-21:

- The harness has its own runner. It depends on no benchmark library
  and keeps their idioms (section 4).
- One cell per translation unit (N74).
- Three backends: OpenMP, CUDA, HIP, and nothing else (N26, N27).
- Every axis is swept, the placement and the launch geometry included
  (N10).
- Shared memory is sized at launch. No static form (N12).
- On GPU, a placement never mixes shared memory and global memory
  (N11).
- On CPU there is one memory: six forms in the batch and one local
  form (N11).
- AoSoA is a batch layout, with widths fixed at compile time: 4, 8, 16
  and 32 on CPU, 32 with CUDA, 64 with HIP (N11).
- Every entry point of the family is a case, and so are the sequences
  of MFront, in their present and coming forms (N13).
- An operand that lives in the batch is measured on a batch out of
  the caches, on CPU as on GPU, sized from the caches that the probe
  reads (N34, N35, N96).
- A probe reads the machine at start, sizes the run and fills the
  context of the records (N46 to N48).
- The reference campaigns run on three kinds of machines (3.6).
- The infrastructure comes first. No campaign is selected yet.
- The records are CSV files in `benchmarks/results/`, ignored by Git
  and kept on the machine that ran the campaign (N70, N71).
- No other solver is compared for now (N4).
- The inlining is an axis through the knob `inline_functions` of the
  library, not through a build option (3.5).
- Only `-O3` is measured. The suggested reference compilers are GCC 15
  and Clang 22 on CPU, and on GPU the latest CUDA or ROCm version that
  the driver of the machine accepts (N44).
- The entry points with several right-hand sides are swept from 2 to
  6 right-hand sides and from 1 to 6 columns per pass (N15).
- The design holds on every target machine. It does not rest on the
  measurements of one machine (3.6).
- The cell units are generated sources of one target per family and
  backend (N75).
- The roles of the axes for the autotuner are decided with the
  autotuner.
- Any combination of the space can be measured and any combination
  excluded. The cells are generated: no compile-time axis becomes a
  run-time parameter (N10).
- The Dynamic solver is covered exactly as the Static one. One of its
  cells is generated for one dimension and hides it from the compiler
  (N88).
- On GPU the last wave is full. The default block size maximises the
  occupancy and the fill of the waves, the smallest among equals, and
  both are recorded (N35).
- On GPU the default batch is the smallest whole number of waves
  whose operands reach 16 times the last cache of the device, and
  4 GiB at least (N35).
- On GPU the first launch of a kernel is never measured (N36).
- The clocks of the machine, CPU and GPU, are recorded with each
  measurement (N43).
- The CPU reference is built for the architecture of the machine that
  runs (N44).
- A single tile of the Static solver is one cell under each row
  interchange, whatever the tile size and the schedule (N15).
- A cell is timed inside the program, with the idiom of its backend.
  On GPU the reference is the host clock after a synchronisation, and
  the events of the runtime are a control (N89).
- The harness runs on Linux only (N90).
- Every campaign records the machine read by the probe, the compilers
  and their flags, and the compile time of each cell (N43, N46, N70).
- There are two harnesses. The pure LU harness isolates the solve and
  stands for no use. The law harness runs the solver inside a kernel
  of constitutive law (N91).
- In the pure LU harness the accesses of the solve to the place of an
  operand are measured. What only brings the operand there, or takes
  the result out, is masked (N92).
- A masked transfer goes through a table that stays in the cache, of
  256 systems at least, renewed at each sample. A measurement holds
  8192 different systems at least (N93 to N95).
- A CPU measurement has no minimal duration: 0.5 to 2 % of noise
  with 32 short samples is accepted.
- The harness measures on any set that it is given. Which set decides
  for the autotuner is left to #7.

Decided on 2026-12-24:

- The tile sizes 3 to 6 are swept on every dimension. A single tile
  is swept too, up to N = 16 in `float` and N = 12 in `double` (N97).
- `unroll_loops` and `inline_functions` are swept over `Forced` and
  `CompilerChoice` (N8).
- `runtime_indices` is swept over its two values by the Static
  solver. On several tiles with remote vectors both values are one
  cell (N8, N15).
- A record of a GPU cell holds a hash of its device code (N98).

Still open, each with a recommendation where there is one. A closed
question keeps its number: Q1, the default batch on GPU, is closed by
N35, and Q6, what the default batch measures, by N91 to N96.

- Q2. Stored sets. Recommendation: the `.npy` format of NumPy, read in
  C++ by a short header parser and natively in Python. Hosting to
  decide: release assets, Zenodo or a data repository.
- Q3. The language of the tools. Recommendation: Python with its
  standard library for the launch and the merge (N65).
- Q4. The first sources of captured sets, and the license question.
- Q5. The form of a selection, to fix with the generator.
  Recommendation: the matrix form of Spack environments and of GitHub
  Actions. A block lists values for each axis and stands for their
  product, an `exclude` list removes combinations from it, and a
  campaign is the union of its blocks.

## 8. Proposed order of work

1. Agree on this document.
2. Write the cell interface and the form of the identifier on paper.
3. Build a skeleton: the core with its probe, the OpenMP backend, one
   entry point and one sequence of TiledLUpp, one synthetic set, a
   dozen cells, a baseline cell, a control cell, records and
   verification. Add the smoke subset to the CI.
4. Add the declaration of the space, the selection, the shards and the
   compile budget.
5. Add the CUDA and HIP backends.
6. Add every case, the designed synthetic kinds and the
   characterisation of a set.
7. Write the presets of the three machines.
8. Only then, select and run a first campaign.
9. Then the captured sets, the other families and the law harness
   (N91).
