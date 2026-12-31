# TDLS benchmark harness: what to build

Author of the rules: Tristan Chenaille. Second edition, 2026-12-28,
updated 2026-12-31.

This document is for a session that starts with an empty context and
builds the benchmark harness of TDLS (issue #8). It holds every rule in
force. Nothing of the harness exists yet.

Contents:

- 0. How to read this document
- 1. Purpose and scope
- 2. Vocabulary
- 3. The library in one page
- 4. The space of TiledLUpp
- 5. Architecture
- 6. The cell
- 7. Systems
- 8. The check
- 9. Measuring: the protocol
- 10. Measuring on CPU
- 11. Measuring on GPU
- 12. The probe, and what a run records
- 13. Records
- 14. Requests, queries and reading
- 15. Table of the settings
- 16. Order of work
- 17. Later, and out of scope
- 18. Evidence

## 0. How to read this document

### 0.1 Where the rules come from

Two sources, merged here:

- The first design of the author, `benchmarks/deprecated_DESIGN.md` in
  the repository. Its needs are numbered N1 to N98. It is deprecated:
  this document replaces it.
- His decisions, D1 to D56 of 2026-12-27 and D57 to D66 of 2026-12-30
  and 2026-12-31, in a register that he keeps outside the repository
  and that is handed with this document. Each one has his words where
  he wrote some, its evidence and the need that it changes.

Order of authority:

1. The register wins over this document. If they differ, this document
   is wrong: tell the author.
2. This document wins over the deprecated design. A trace, handed with
   the register, lists every need that changed and what changed it. A
   difference that the trace does not list is a defect of this
   document: tell the author.
3. Nothing else is a rule. The measurement notes that section 18 names
   are evidence, not rules. They are handed with this document and are
   not in the repository. So is `WORKSTATION.md`, the notes on the
   machine of the author: its toolchains and its devices.

You can work from this document and the register alone. One part of
the deprecated design is not copied here and stays good reading: its
section 4, the idioms taken from other projects.

### 0.2 The four marks

- **[N12]**: a need of the design, in force as written here.
- **[D9]**: a decision of the author.
- **[W]**: a choice of the writer of this document. The author did not
  decide it. Follow it by default. You may depart from it with a
  reason: say so in your report.
- **[free]**: you choose.

A rule without a mark is a choice of the writer, as [W].

A rule with two marks, such as [N75, D9], is a need that a decision
changed. The text is the rule in force. A mark [D, W] or [N, W] is a
decision or a need that the writer completed: the register, or the
deprecated design for a need, says what the author decided.

### 0.3 When something is unclear or wrong

- **[D6]** A change of a rule marked N or D is the author's. Ask him.
  Do not decide alone, and do not read his silence as a yes.
- Section 15 sorts the values in four tables. A locked value is a
  rule. A value of the declaration of the space is a part of the
  identity of the cells: ask before you change one. In the two other
  tables a default marked N or D is the author's. A default without
  such a mark is yours to change, and so is the part that a row gives
  to W. Record the value used.
- If two rules of this document contradict each other, stop on that
  point, report it, and go on elsewhere.
- If a measurement contradicts a fact of section 18, the measurement
  wins. Report it. Facts bind nobody.

### 0.4 Rules of work that the author set

- **[D54]** You work in the repository of TDLS, on the branch
  `8-add-a-benchmark-harness`, which is based on `main`. The harness
  lives in `benchmarks/`. Outside it you touch only what section 5.2
  lists.
- **[D54]** This document is `benchmarks/DESIGN.md`, the one file of
  rules of the repository. `benchmarks/deprecated_DESIGN.md` is kept
  for a while and is not a source of rules.
- **[D54]** You commit nothing and you push nothing by yourself. You
  prepare the changes in the working tree, and the author says when to
  commit. A commit has a title only. Its author and its committer are
  him. No co-author line. No mention of an AI in commits and in pull
  requests, and nothing in files that says that an AI wrote the work.
- Nothing is written to GitHub without his word: no push, no pull
  request, no comment, no edit of an issue. Reading is allowed.
- **[D53]** A build or a run starts with an estimate of its time
  (section 14). Above one hour of machine time, show the estimate to
  the author and wait for his go.
- Code, comments and committed text are in English. Short sentences. No
  em dash.
- An author field holds "Tristan Chenaille".
- The code is formatted with clang-format 22.
- Code is built for the device that runs it, and is never run on
  another architecture. `HSA_OVERRIDE_GFX_VERSION` is never set.
- A conclusion never rests on one architecture, one compiler or one
  version.
- Notes on one machine (paths, versions installed, habits of a
  workstation) stay in a file that is not committed.
- The harness never chooses for the autotuner. It measures and records
  [D7].
- Nothing is written per architecture: a value is read on the machine,
  or it is the same on every machine [D8].

## 1. Purpose and scope

- **[D1]** The harness makes the measurements that the autotuner (issue
  #7) needs. An AI asks for cells, alone or in groups, has them built
  and measured, reads the records and picks again. It explores a small
  part of a default sweep of billions of cells (4.1). The harness can
  also measure it whole, when that is wanted.
- **[D3]** A selection goes from one cell to the whole default sweep.
  The harness forbids no size and never needs a complete space.
- **[D7]** The harness measures and records. It does not choose, does
  not judge and gives no verdict. The tools that read the records
  conclude. What can be optional is optional: the harness is flexible
  and modular.
- **[D8]** Nothing depends on the name of an architecture. The backends
  are treated alike. There is no hidden `#if` on the target. A choice
  between two designs is one path or a knob.
- **[D4]** Four targets from the start: CPU with one thread, CPU with
  every core busy, CUDA, HIP. None is deferred. Only the timings on
  server cards wait for a cluster.
- **[N1]** Each solver family is benchmarked alone. Building or running
  one never needs another. **[D11]** One cell interface serves the
  three families.
- **[N2, D16]** Each backend is built alone. A backend that was asked
  for and whose toolchain is missing stops the configuration, with a
  clear message. The examples of the library do so for CUDA and HIP;
  for OpenMP they only skip, and the harness does not copy that.
- **[N3]** Each case is selected alone.
- **[N4]** No other solver is compared for now. One can be added later
  as a family of its own, behind its own option and its own dependency.
- **[N5]** The harness is off by default (`TDLS_BUILD_BENCHMARKS`). The
  library stays header-only and without dependency.
- **[N6]** Measuring and analysing are separate. The harness writes
  records. The tables, the plots and the autotuner read them.
- **[N91, D55]** There are two harnesses. The pure LU harness isolates
  the solve: it stands for no use, and this document specifies it. The
  law harness runs the solver inside a kernel of constitutive law, as
  MFront generates it. It comes later (section 17). Nothing in the pure
  LU harness imitates the second one.
- **[N90]** The harness runs on Linux only. The library keeps its other
  platforms.
- **[N26, N27]** Three backends: OpenMP on CPU, CUDA and HIP on GPU. No
  other programming model is in scope.
- The harness has its own runner. It depends on no benchmark library
  (decided by the author on 2026-12-20).
- The first target is TiledLUpp, the only family used in production.
- **[D59]** Numerical stability and robustness are in the scope of the
  harness, beside the performance, as issue #8 asks. The pivot search
  and its relative threshold are swept, the other stability knobs are
  on request (4.1), some sets are difficult on purpose (7.1), and the
  check gives the figures (section 8).

## 2. Vocabulary

One word, one meaning.

| Term | Meaning |
|---|---|
| family | a solver family: `tiled_lupp`, `cooperative_lupp`, `arrowhead_lupp` |
| case | what is timed for one system: an entry point of the family, or a sequence of entry points that an application runs |
| backend | how the systems are launched: `openmp`, `cuda`, `hip` |
| target | a backend with its number of threads on CPU: `cpu_one_thread`, `cpu_every_core`, `cuda`, `hip`. Never an architecture. A request that gives a number of threads keeps `cpu_every_core`: a reader splits by the threads too |
| axis | one dimension of the space |
| compile-time axis | an axis whose value is fixed when the cell is built: the rows of 4.1 marked "compile time". Nearly every value is another code; the dimension and the number of right-hand sides of the Dynamic solver are the exceptions (section 4.6) |
| default sweep | on each axis, what is swept by default in the performance tests: a selection of values (section 4.1) |
| on request | said of a cell or of a value that the harness can generate and that the default sweep leaves out: a request names it |
| run-time value | what one executable sweeps: system set, batch size, threads, block size |
| knob | a field of the configuration of a solver |
| operand | the matrix, the right-hand side or the pivots of one system. The solution takes the place and the stride of the right-hand side |
| placement | where each operand of a system lives during the solve: `local` to the thread, `shared` (shared memory of a block of threads, GPU only), or `batch` (host memory on CPU, global memory on GPU) |
| batch | the systems of one launch whose operands live in host or global memory. Never the shared memory |
| batch layout | how the operands that live in the batch or in shared memory are laid out across systems: AoS, SoA, or AoSoA of a width fixed at compile time |
| pack | the group of systems that AoSoA stores together; its size is the AoSoA width |
| cell | one point of the compile-time axes: the unit that is generated, built, selected and measured |
| cell name | the string that spells the compile-time axes of a cell (section 6.1) |
| equal cells | cells with the same code and the same run-time values, since the solver does not read what separates them (section 4.5) |
| baseline cell | a cell without the solve: the same loads and stores, launched the same way |
| twin | a cell built a second time under another name, to measure the spread of identical code |
| cell executable | the program of one cell: its timed unit, its support unit and the core |
| timed unit | the translation unit that holds the timed code of a cell, and nothing else of the library |
| support unit | the code that prepares what a case needs and counts for the check, outside the clock and on the host (section 6.5) |
| core | the part of the harness that is compiled once per build tree and per backend: runner, protocol, clocks, probe, generators, check, records |
| driver | the Python program that reads a request, generates, builds and runs the cells, and writes the records |
| request | what is asked of the driver: a target, cells, run-time values, protocol |
| part | one product of values inside a request (section 14) |
| job | one of the pieces that a run is cut into for a scheduler: a list of cells, with its own driver and its own pair of record files (section 5.7). A run that is not cut has one job |
| build tree | one directory of generated files and executables, for one host compiler and its GPU compilers |
| build of a cell | the code of one cell as it was compiled. Its name is a digest of every file that its compilations read, of their command lines, of the compilers and of the core (section 5.4). Another flag or another compiler is another build, and so is another commit of the library when it changes a file that these compilations read |
| system set | a named population of systems, synthetic or captured |
| table | the systems of one sample when a transfer is masked: few enough to stay in the cache |
| window | the part of a table that a CPU thread copies to its own buffer before its clock starts |
| masked transfer | a load or a store that only brings an operand to its place, or takes a result out, and is kept out of the measure as far as possible |
| sample | one timed pass of a cell over one table or one batch |
| visit | one cell under one set of run-time values, in one round: warm-up, samples, check. One row of the visits. One process makes all the visits of its cell |
| visit on tables, visit on a batch | a visit is on tables when one operand at least has a masked transfer, and on a batch when none has (section 7.3) |
| round | one pass of a run over the cells of its request: a fresh process and a fresh copy of the executable for each cell, in a shuffled order |
| run | the measurements made under one name, in one folder of records. The command `run` creates it; the command `resume` continues it after a stop (section 13.4) |
| record | one row of a result file |
| probe | the part of the core that reads the machine |
| preset | a file that describes one machine for one host compiler: the compiler, the backends, the architecture flags, and the sizes that cannot be read on the build host (section 5.3) |
| reach of a thread | the cache that a CPU thread can use: each data cache of its core, divided by the measured threads that share it |
| warp | the group of threads of a device that run one instruction together. Its size is read on the device: it is not the same on every device of one vendor |
| block | a group of threads of one GPU launch. Never a group of systems, never a part of a request |
| wave | the blocks that a device runs at once for one cell and one block size |
| launch bound | what a kernel announces to its compiler about the block size (section 11.6) |
| helper process | a small process that only holds device memory beside a round (section 9.3) |
| hash of a cell | a digest of its machine code, constants and relocations, without names and addresses (section 5.6) |
| weak pivot | under `pivot_search = InTile`, a column whose best pivot inside the tile fell below `oot_pivot_threshold`. It is what the counter of the library counts under that value (section 3) |
| status | what happened to a cell or to a visit, from a closed list (section 13.5) |
| mark | a remark attached to a row that stays measured, from a closed list (section 13.5) |

## 3. The library in one page

Read the headers: they are the authority. This page only orients.

- TDLS is a header-only C++20 library of dense direct solvers for
  batches of small systems. Its repository is the one that holds
  `benchmarks/`. Headers: `include/tdls/`. Everything comes with
  `include/tdls/tdls.hpp`.
- Three families: `solvers/tiled_lupp/`, `solvers/cooperative_lupp/`,
  `solvers/arrowhead_lupp/`. Each has `config.hpp`, a Static solver
  (dimension known at compile time) and a Dynamic solver (dimension
  given at run time).
- TiledLUpp:
  - `tdls::TiledLUppSolverStatic<T, N, config>` and
    `tdls::TiledLUppSolverDynamic<T, config>`. The configuration is a
    `constexpr` object of type `tdls::TiledLUppConfig<T>`, passed as a
    template argument. All entry points are static member functions.
  - Performance knobs: `tile_size`, `schedule`, `row_interchange`,
    `pass_width`, `unroll_loops`, `inline_functions`,
    `runtime_indices`, `layout`. Their types are in
    `solvers/options.hpp`: `Schedule`, `RowInterchange`,
    `CodegenPolicy`, `MatrixLayout`. Their defaults are in
    `config.hpp`, the one authority on them.
  - Stability knobs: `pivot_search`, of type `PivotSearchPolicy`,
    `relative_pivot_threshold`, `oot_pivot_threshold`,
    `oot_first_acceptable`, `singular_floor`.
  - `pivot_search` says where the pivot of a column is searched.
    `InColumnDeferred` and `InColumnImmediate` search the whole column,
    and no multiplier exceeds the inverse of
    `relative_pivot_threshold`, under the conditions below. They run
    the same operations in the same order, and can differ by rounding.
    `InTile` searches the tile first, and goes below it only when no
    entry of the tile reaches `oot_pivot_threshold`: the multipliers
    below the tile are not bounded. `oot_pivot_threshold` and
    `oot_first_acceptable` are read under `InTile` only.
  - 14 entry points: `factorize`, `factorize_forward_inplace`, `solve`,
    `solve_inplace`, `substitute`, `substitute_inplace`,
    `substitute_canonical`, `solve_multirhs`, `solve_inplace_multirhs`,
    `substitute_multirhs`, `substitute_inplace_multirhs`,
    `substitute_canonical_multirhs`, `forward_inplace_multirhs`,
    `backward_inplace_multirhs`.
  - Six of them factorize: `factorize`, `factorize_forward_inplace`,
    `solve`, `solve_inplace`, `solve_multirhs`,
    `solve_inplace_multirhs`. They return a value that says whether the
    system was accepted, and they have a second overload with an
    out-parameter, the counter. The eight others only substitute: they
    return `void` and have no counter.
  - `factorize_forward_inplace` is the first half of `solve_inplace`:
    it leaves a half-solved column in the place of the right-hand side.
    `backward_inplace_multirhs` with one column is the second half.
  - A system is refused when a pivot does not reach `singular_floor` or
    is not finite. A matrix that holds a NaN or an infinite, or whose
    elimination overflows, is always refused. The right-hand side is
    not tested: an accepted system can have a solution that is not
    finite.
  - The refusal, and the bound of the multipliers under
    `InColumnDeferred`, need IEEE arithmetic: `-ffast-math` voids both.
    Where the target is not known to have a fused multiply-add, that
    bound also falls when the compiler fuses at one place only
    (`config.hpp`).
  - What the counter counts depends on `pivot_search`. Under the two
    `InColumn` values it counts the pivots taken from a row below the
    tile. Under `InTile` it counts the weak pivots. It counts them also
    in the last tile and on a single tile, where no row is left below:
    it is then not a count of searches below the tile. The library has
    no count of the rows that moved.
  - `schedule` and the stability knobs are read by the factorization
    only. No substitution reads them.
  - A substitution can take another configuration than the
    factorization that it follows. `row_interchange` alone fixes the
    format of the factors, in both solvers, and
    `tdls::same_factor_format` says whether two configurations share
    it.
  - In the Static solver the template flags `internal_matrix`,
    `internal_rhs` and `internal_piv` say whether an operand is an
    array local to the caller or is reached through a pointer and a
    stride. A stride can be given as a template argument
    (`A_static_stride` and the like) or as a function argument
    (`tdls::dynamic_stride`, the default). The stride between two
    columns of a multiple right-hand side is always a function
    argument.
  - The Dynamic solver has no such flag and no static stride. It takes
    the dimension, pointers and strides as function arguments.
  - The default configuration is the partial pivoting of LAPACK: the
    pivot is the largest entry of the whole column. Two entries within
    rounding errors of each other can be chosen otherwise.
- The functions carry `TDLS_HOST_DEVICE`: the same code compiles for
  the host, for CUDA and for HIP. `examples/common/gpu_runtime.hpp`
  shows one header for the two GPU runtimes.
  `examples/common/hash01.hpp` is the generator of section 7.
- The library asks for CMake, a C++20 compiler and nothing else. Its
  top `CMakeLists.txt` does not stop when a backend is missing: the
  CMake files of the GPU examples do, and those of the OpenMP examples
  skip. The examples allow one GPU backend per configuration; the
  harness allows both in one build tree (section 5.3), which is new.
- The documentation advises a launch bound with one argument on AMD
  devices. The default of the harness has two (section 11.6).

## 4. The space of TiledLUpp

### 4.1 The axes

| Axis | Values | Kind |
|---|---|---|
| dimension N | every value from 1 to 32; optional list, off by default: 36, 40, 44, 48, 52, 56, 60, 64, 96, 128; any other on request | compile time; a cell of the Dynamic solver hands it to the solver at run time (4.6) |
| precision | `float`, `double`; `long double` on request, on CPU only | compile time |
| solver | Static, Dynamic | compile time |
| `tile_size` | 3, 4, 5, 6; and one single tile, `tile_size = N`, where none of them reaches N, up to N = 20 | compile time |
| `schedule` | `RightLooking`, `LeftLooking` | compile time |
| `row_interchange` | `Logical`, `Physical` | compile time |
| `pivot_search` | `InColumnDeferred`, `InColumnImmediate`, `InTile` | compile time |
| `relative_pivot_threshold` | 1, 0.1, 0.01; any other value of (0, 1] on request | compile time |
| `oot_pivot_threshold`, `oot_first_acceptable`, `singular_floor` | their defaults; any other value on request | compile time |
| `unroll_loops` | `Forced`, `CompilerChoice` | compile time |
| `inline_functions` | `Forced`, `CompilerChoice` | compile time |
| `runtime_indices` | `Tested`, `Indexed` | compile time |
| `layout` | `RowMajor`, `ColMajor` | compile time |
| placement of the matrix, of the right-hand side, of the pivots | `local`, `shared` (GPU only), `batch`, in the forms of 4.2; the other combinations on request | compile time |
| batch layout | AoS; SoA; AoSoA of width 4, 8, 16 or 32 on CPU, another width on request; on GPU AoSoA of the warp size read on the device, or of a width that a request gives, a power of two up to 256 | compile time |
| case | each entry point, and three sequences (4.4) | compile time |
| second configuration of a sequence | another `tile_size`, `unroll_loops`, `inline_functions` or `runtime_indices` for its substitutions (4.4); the other solver on request | compile time |
| number of right-hand sides | 2 to 6, for the entry points with several right-hand sides and for the two sequences of the tangent operator; also 1 for the two stages `forward_inplace_multirhs` and `backward_inplace_multirhs`; another number on request; N at most for the canonical cases and for these two sequences | compile time; run time in the Dynamic solver (4.6) |
| `pass_width` | 0 to 6, another width on request, for the `_multirhs` entry points and for the sequences that call one | compile time |
| launch bound | `(256, 1)`; another bound or none on request (11.6) | compile time, GPU |
| system set | section 7 | run time |
| batch size | number of systems | run time |
| threads | 1, or every allowed physical core; any other number on request | run time, CPU |
| block size | threads per block, a multiple of the warp size, up to the launch bound | run time, GPU |
| target | CPU with one thread, CPU with every core, CUDA, HIP | named by the request |
| compilers, flags, machine | section 5 | one build tree per host compiler |

- **[N7]** Every dimension from 1 to 32 is covered, none skipped. The
  larger dimensions are a separate list, off by default.
- **[N8]** Every combination of the performance knobs is covered, on
  CPU and on GPU. `unroll_loops` and `inline_functions` are swept over
  `Forced` and `CompilerChoice`. Their third value, `Forbidden`, is a
  convenience for tests and is not swept. `runtime_indices` is swept
  over `Tested` and `Indexed`.
- **[N9, D57, D59]** Two stability knobs are swept too: `pivot_search`,
  over its three values, and `relative_pivot_threshold`, on every
  factorization. A record states the values of all the stability
  knobs, since they decide how often rows move.
- **[D62]** The three others, `oot_pivot_threshold`,
  `oot_first_acceptable` and `singular_floor`, keep their defaults in
  the default sweep, and a request can give them any value. The library
  refuses a `singular_floor` that is not positive or that exceeds
  `oot_pivot_threshold`, under every value of `pivot_search`: a request
  that breaks this rule is not a cell. **[W]** The two `InColumn` values
  do not read `oot_pivot_threshold`: a request gives the floor alone
  there, and the generated file raises the other knob to it where the
  rule asks for it.
- **[D60]** `relative_pivot_threshold` takes 1, 0.1 and 0.01. 1 takes
  the largest candidate, and the solver compiles no test. 0.1 is the
  default of CooperativeLUpp. 0.01 lets a multiplier reach 100. The
  knob acts through the number of rows that stay in place: a value
  between these teaches nothing more. A request can give any other
  value of the range.
- **[N10]** Every axis is swept, the placement and the block size
  included. The space is the full product of the axes, with the values
  on request. A request selects a part of it and never redefines it.
  The selection is free: any combination can be measured and any
  combination left out, down to one cell. Only the selected cells are
  generated and compiled. No compile-time axis becomes a run-time
  parameter to save cells.
- **[N97, D20]** The tile sizes 3 to 6 are swept on every dimension.
  Where none of them reaches N, a single tile is one more value of the
  axis, `tile_size = N`, up to N = 20 in `float` and in `double`. The
  bound is a value of the declaration of the space. A request can go
  further.
- **[N16]** The space of a family is declared once, in one file. The
  driver, the cells and the readers derive from it, so that a missing
  cell is detected and not silently absent.
- The declaration holds two things for each axis: the values that
  `"*"` stands for in a request (section 14.1), and the rule that says
  whether another value is valid. **[D62]** They answer two different
  questions:
  - what is swept by default in the performance tests: the default
    sweep, a selection, which leaves out what has no interest;
  - what the harness can generate: any cell that the library allows,
    with any value of any knob. A value that the library refuses, such
    as `RowInterchange::Auto`, gives no cell.

  What the default sweep leaves out is written in the request: another
  dimension, another tile size, `Forbidden`, another relative
  threshold, another number of right-hand sides, another pass width,
  another AoSoA width, another launch bound, another placement (4.2),
  `long double`. On a device `long double` is `double`: it is a
  precision on CPU only.
- The declaration also holds the default of each knob, copied from
  `config.hpp`. A self-test compares the two. The defaults of
  `oot_pivot_threshold` and of `singular_floor` depend on the
  precision: the declaration holds one for each precision. **[W]** In
  `long double` the default of `singular_floor` is too small for a
  `float` of Python: the declaration holds the expression of
  `config.hpp` for it.
- **[N17]** The space grows without touching what exists: a new value
  adds cells and changes none. **[W]** An axis added later states the
  value that the older cells had, so that old records are still read.
- **[N18, W]** Every cell that a request names has a status (section
  13.5). The design asked it of every cell of the space; for a cell
  that no request names, the declaration answers instead: valid or
  not, and which cell stands for it.
- The default sweep holds about 0.44 billion cells on CPU and 3.1
  billion on a GPU (computed). What is on request only is not counted.
  The second configuration of the sequences makes most of them. The
  space is declared whole and never needs to be built whole. The driver
  prints the number of cells of a request before it builds anything
  (section 14).

### 4.2 Placements

- **[N11]** On GPU, each operand is `local` to the thread or remote. In
  the default sweep the remote memory of a cell is the shared memory or
  the batch in global memory, never both: 15 placements. The remote
  operands take one of three batch layouts, AoS, SoA and AoSoA: 43
  forms per backend. `factorize` has no right-hand side, and two stages
  can leave the pivots unread (4.4): these cases have fewer forms.
- **[N11]** On CPU there is one memory. The operands are solved in
  place in the batch, in one of six batch layouts (AoS, SoA, AoSoA of
  4, 8, 16 and 32), or all three are copied into arrays local to the
  thread: 7 forms.
- **[D62]** These 43 and 7 forms are the default sweep. The other
  combinations of places are cells on request:
  - on a GPU, shared memory and the batch in one cell. It follows the
    rules of a batch mixed with a masked operand (7.3, 11.3). **[W]**
    The two places take the one batch layout of the name;
  - on CPU, operands in the batch beside local ones. With the matrix
    and the right-hand side in the batch and local pivots, an entry
    point that factorizes and solves is on a batch (7.3). A snippet of
    the documentation of the library has this form
    (`docs/snippets/tiled_lupp/batch_openmp.cpp`);
  - **[W]** defined at the step that first builds one (section 16): a
    CPU cell that mixes the batch with a masked operand (7.3), since no
    rule says how a thread follows the table and the batch together;
    and a GPU cell with two batch layouts, since a name holds one.
- **[N11]** A form in the batch keeps its memory traffic in the
  measure. A local operand has its transfers masked (section 7.3).
- **[N11, D22, D52]** The widths of AoSoA are a list in the declaration
  of the space. A width is fixed at compile time in its cells: it adds
  generated cells, not code. On a GPU the default width is the warp
  size of the device that is measured: 32 on some devices and 64 on
  others, also inside one vendor. That size is read on the device, or
  given by the preset of the machine when the build host has no
  device. A request can give another width. **[W]** That width is a
  power of two, 256 at most, so that a table holds whole packs (7.3).
  **[D62]** On CPU a request can give another width too, under the same
  rule.
  **[D52]** The width is always written as a number in the name of
  the cell and in its rows. A request may write `aosoa_warp`: the
  driver resolves it to the number of the device.
- **[N12]** Shared memory is sized at launch. The size of one thread is
  known at compile time, the block size is a run-time value and the
  limit of the device is read at run time: one cell serves every block
  size and every device. There is no static form.
- **[D13]** In AoS and AoSoA the stride is a compile-time value, given
  to the Static solver as a template argument. In SoA the stride is a
  run-time value, given as a function argument: the number of systems
  of the batch, or a little more (10.2), or the number of threads of
  the block in shared memory. The number of systems, so the number of
  AoSoA packs, is a run-time value in every layout. A last pack that is
  not full holds room that is not used.
- **[D13, W]** The Dynamic solver has no template stride. One of its
  cells passes the same stride as a function argument, written as a
  literal; the compiler keeps it where it inlines. For this solver
  `local` means a local array with stride 1.
- The columns of several right-hand sides of one system follow each
  other, as its elements do. The stride between two columns is a
  function argument in both solvers: no rule of D13 makes it a
  template argument.
- **[D23]** Whatever the batch layout and the `layout` of the matrix,
  every cell solves the same system A x = b, never the transposed one.
  A set gives the entry A(i, j); each cell stores it in its own layout.
  One exception, from the writer and widened by D61: a prescribed set
  (section 7.1).

### 4.3 Why these axes are swept

One line each. The figures are in section 18.

- The forms on CPU are different codes with different times. On GPU
  the places are different codes too, and no clean timing of them
  exists yet: it is one of the first things that the harness is for.
- A single tile stays the fastest form on some targets well above
  N = 6, and where it stops winning moves with the target, the
  precision, the entry point and the systems.
- Neither value of `runtime_indices` wins everywhere, and neither value
  of `inline_functions` does. No value follows the target: choosing per
  machine is the role of the autotuner. The harness sweeps the values
  as any other knob and passes no macro.

### 4.4 Cases

- **[N13]** Every entry point of the family is a case: the 14 names of
  section 3.
- **[N13, D43]** A sequence that an application runs is a case too. The
  first ones are those of a behaviour generated by MFront, for its
  tangent operator:
  - `factorize_then_substitute_inplace`: `factorize`, then
    `substitute_inplace` once per column. The columns are the first
    canonical ones, from 0, as in the code that MFront generates.
    **[W]** The timed code writes each one, zeros and a 1, just before
    its call, as that code does;
  - `factorize_then_substitute_canonical_multirhs`: `factorize`, then
    the canonical substitution of all its columns in one call. TFEL
    has this form after its release 5.2.0. Both sequences stay.
- In a sequence the substitutions are skipped for a system that the
  factorization refused, as `solve_inplace` does inside the library.
- **[D43]** There is no separate case for "`solve_inplace` at each
  Newton iteration": it is the case `solve_inplace`.
- **[D64]** A third sequence,
  `factorize_forward_inplace_then_backward_inplace_multirhs`, is
  `solve_inplace` cut in its two halves, on one column. It is the solve
  of a Newton iteration, not a sequence of the tangent operator. It
  exists so that each half can have its own configuration. With one
  configuration it gives the solution of `solve_inplace`, with the same
  bits where the compiler fuses the two codes alike.
- **[N13]** A sequence with several columns takes their number from the
  axis of the right-hand sides.
- **[D58]** A sequence has one configuration for all its calls, as in
  the code that MFront generates, or two: one for the call that
  factorizes and one for its substitutions. A pair is a cell only when
  `tdls::same_factor_format` is true for it: both have the same
  `row_interchange`. **[W]** The timed unit holds this test in a
  `static_assert`, since no entry point can make it. Both also have the
  same `layout`: `factorize` does not read it, so that two layouts
  would give no other cell, and the two halves of `solve_inplace` need
  the same one. The second configuration then differs from the first by
  `tile_size`, `unroll_loops`, `inline_functions` and `runtime_indices`
  only: the substitutions read neither `schedule` nor the stability
  knobs, and the call that factorizes does not read `pass_width`.
- **[D65]** The substitutions of a sequence can also take the other
  solver, Static or Dynamic: each reads the factors of the other. Such
  a cell is on request only: the default sweep holds none, since it has
  no interest. The rules of 4.6 hold for the calls of the Dynamic
  solver.
- A canonical case has N columns at most, and so has each sequence of
  the tangent operator: a cell with more columns than N is not valid in
  the space. `substitute_canonical` takes the index of its column: a
  cell gives it the rank of the system modulo N, a run-time value, so
  that every column is measured. The form with several columns takes
  the index of the first one: a cell writes the literal 0 there, as the
  code that MFront generates does, alone or in a sequence.
- **[N13]** Each case is measured apart. A consumer weighs the cases by
  its own workload.
- **[N14, W]** A case states what it needs before the timed region,
  such as factors made with the values of its cell that change the
  arithmetic (section 6.5), and what it destroys.
  The preparation is never timed. The support unit makes it (section
  6.5).
- **[N33]** In-place solves destroy their operands: the inputs are
  restored between two samples, outside the timed region.

What each entry point reads, writes and returns, from its signature:

| Entry point | Reads | Writes | Returns |
|---|---|---|---|
| `factorize` | A | the factors in A, the pivots | accepted or not |
| `factorize_forward_inplace` | A, b | the factors in A, the pivots, the half-solved column in place of b | accepted or not |
| `solve` | A, b | the factors in A, the pivots, x | accepted or not |
| `solve_inplace` | A, b | the factors in A, the pivots, x in place of b | accepted or not |
| `solve_multirhs`, `solve_inplace_multirhs` | as the two above, with several columns | as the two above | accepted or not |
| `substitute` | the factors, the pivots, b | x | nothing |
| `substitute_inplace` | the factors, the pivots, b | x in place of b | nothing |
| `substitute_canonical` | the factors, the pivots, a column index | x | nothing |
| `substitute_multirhs`, `substitute_inplace_multirhs`, `substitute_canonical_multirhs` | as the three above, with several columns | as the three above | nothing |
| `forward_inplace_multirhs`, `backward_inplace_multirhs` | the factors, the pivots except below, the columns | the columns, in place | nothing |

Under `Physical`, `backward_inplace_multirhs` in `RowMajor` and
`forward_inplace_multirhs` in `ColMajor` do not read the pivots, in both
solvers.

What a cell keeps of it, so that the compiler removes no work:

- The result of a case is what its user keeps:
  - `factorize`: the N x N factors and the N pivots;
  - `factorize_forward_inplace`: the same, and the half-solved column;
  - every other entry point and the three sequences: the columns of the
    solution, or for `forward_inplace_multirhs` the columns that it
    leaves.
- The result is always stored where the check can read it (section
  7.3 for a masked form). An operand in the batch is written where it
  lives: nothing is added.
- The factors and the pivots that a solve or a sequence leaves in
  local or shared memory are not a result: they are not stored out. A
  user who keeps the solution alone gets the same code.
- The returned value of the six entry points that factorize is stored
  in an array of flags of its own, one per system or per slot, as the
  snippets of the library do. A sequence stores the flag of its call
  that factorizes. The eight others have no flag: every system that the
  preparation accepted counts as solved.
- The time is per system launched. A system that the solver refuses
  costs less: on several tiles the factorization stops at the bad
  pivot, on a single tile the elimination goes to its end, in both
  solvers. The row gives their number (section 8).
- A substitution runs on every system, also on those that the
  preparation refused, so that its work does not depend on the set.
  Both solvers leave a valid pivot array after a refusal. These systems
  are counted as refused and have no error.

### 4.5 Equal cells

- **[N15, D19]** Two cells are equal when they have the same code and
  the same run-time values, because the solver does not read what
  separates them. Equal cells have one name, the name of the cell that
  stands for them, and are generated once. The wording of this
  definition is the writer's.
- **[D19]** Every knob that the solver reads stays swept. `Logical` and
  `Physical`, `Tested` and `Indexed`, give the same results by
  contract and are different codes: they are different cells. (With a
  compiler that fuses operations differently in the two codes, the
  bits can differ: the header of the solver says so.)
- **[N45]** Two cells that ran at the same speed on one machine are not
  equal. Two cells that one compiler happens to build as one code are
  not equal either.
- **[N15]** The rule is written once, in the declaration of the space.
  Known equalities, all read in the library. Each one says what was
  compiled with GCC, Clang, nvcc and hipcc: "census", many pairs of
  cells on 2026-12-25, over the 13 entry points of that day
  (`10-dossier/equivalence-census.md`,
  `10-dossier/equivalence-census-gpu.md`); "sample", one or two cells
  on 2026-12-31; "read", none.
  - In the Static solver, a pass width at or above the number of
    right-hand sides, and the pass width 0, are one pass: one cell,
    named with the width 0. In the Dynamic solver every width is
    another code (4.6). (Census.)
  - The Dynamic solver ignores `unroll_loops` and `runtime_indices`.
    (Census.)
  - Only the six entry points that factorize read `schedule` and the
    stability knobs. The eight others are one cell under all their
    values, in both solvers. (Census; sample for `pivot_search`, and
    for every stability knob in the Dynamic solver.)
  - `oot_pivot_threshold` and `oot_first_acceptable` are read under
    `InTile` only. A single tile of the Static solver does not read
    `oot_first_acceptable`. (Sample.)
  - A sequence reads a knob when one of its calls reads it. Every
    sequence reads `schedule` and the stability knobs. A sequence that
    calls a `_multirhs` entry point has the pass width of that call,
    and `factorize_then_substitute_inplace` has none. With two
    configurations, each call reads its own: a knob that one call alone
    reads has one value, that of this call, and gives one cell **[W]**.
    (Read.)
  - A stage that does not read the pivots (4.4) is one cell whatever
    their place. (Census on GPU; on CPU read, and run with a null
    pointer.)
  - A tile size at or above N is a single tile. In the Static solver a
    single tile ignores `tile_size` and `schedule`, under both row
    interchanges and in every entry point: one cell stands for all of
    them. (Census.) It reads `pivot_search`: the three values stay three
    cells. With a relative threshold of 1, `InTile` and
    `InColumnImmediate` differ there by the counter alone, which the
    timed code drops. Their code is then the same under
    `inline_functions = Forced` and differs under `CompilerChoice`, with
    GCC 15.3 and with Clang 22 (sample, 16 cells each, one cell a unit).
    They are not declared equal: their counters differ in the rows, and
    the hash shows where they are one code [N45].
  - In the Static solver `runtime_indices` governs arrays local to the
    thread, and not all of them. Where the table below says "no", the
    two values are one cell. (Census; sample for
    `factorize_forward_inplace`.)
- `factorize` does not read `layout`. Its two cells are still not
  equal: by D23 they receive A and its transpose, so they do not have
  the same run-time values.

Where `runtime_indices` changes the code of the Static solver. On
several tiles, with vectors local to the thread:

| Entry point | `Logical`, `RowMajor` | `Logical`, `ColMajor` | `Physical`, `RowMajor` | `Physical`, `ColMajor` |
|---|---|---|---|---|
| `solve`, `solve_inplace`, `solve_multirhs`, `substitute`, `substitute_multirhs` | yes | yes | yes | yes |
| `factorize_forward_inplace` | yes | no | yes | no |
| `solve_inplace_multirhs`, `substitute_inplace`, `substitute_inplace_multirhs` | no | no | yes | yes |
| `substitute_canonical`, `substitute_canonical_multirhs` | no | yes | yes | yes |
| `forward_inplace_multirhs` | no | no | yes | no |
| `backward_inplace_multirhs` | no | no | no | yes |
| `factorize`, which has no vector | no | no | no | no |

On several tiles with remote vectors: no, everywhere. On a single tile:

- the six entry points that factorize: yes, in every placement;
- the eight others under `Logical`: no when the matrix and the vectors
  are remote, yes otherwise;
- the eight others under `Physical`: yes, in every placement;
- except `backward_inplace_multirhs` under `RowMajor` and
  `forward_inplace_multirhs` under `ColMajor`: no under `Physical`, and
  no under `Logical` when the matrix is remote.

The place of the pivots never decides.

- An equality is declared from the code of the library, never from a
  measurement. The hash of the cells (section 5.6) checks it: a
  declared equality whose two codes differ is a defect to report. The
  hash finds a false equality, never a missing one: a self-test builds
  both sides of each declared equality and compares the hashes, and
  the list above is to be kept complete by reading the library.
- **[D18, W]** Two cells that are not equal by declaration can still
  have the same hash. Each cell asked for is measured by default. A
  request can ask for one measurement per hash: one cell then stands
  for another only if the hash, the dimension, the number of columns,
  the `layout` of the matrix and every run-time value are equal. The
  record names the cell that was measured (section 14). Twins are
  always timed. No timing has shown that two cells of one hash give
  one time (section 18.1): the option stays off by default.

### 4.6 The Dynamic solver

- **[N88]** The Dynamic solver is covered exactly as the Static one:
  the same axes, the same 14 entry points, the same placements and
  batch layouts. It has two knobs less (4.5), no flag of residency and
  no template stride (4.2).
- **[N88]** One of its cells is generated for one dimension, as a cell
  of the Static solver, and hands that dimension to the solver as a
  value that the compiler cannot see. Otherwise the compiler
  specialises the code, and the cell no longer measures the Dynamic
  solver. The number of right-hand sides is hidden the same way: it is
  a run-time argument of that solver too.
- **[N88]** The equality of the single tile does not hold for it: the
  tile size and the schedule are compiled in. At N = 4 the tile sizes
  4, 5 and 6 are three cells, each named by its number.
- **[D40]** In the Dynamic solver each pass width from 0 to 6 is
  another code. All seven are in the default sweep. 0 is the default of
  the library.
- The local arrays of a Dynamic cell have sizes that are constants of
  the declaration of the space: 32 elements per side for the dimensions
  up to 32, 128 for those up to 128, then the next power of two
  **[W]**. In a case that has the axis of the right-hand sides, their
  local array has that side too, and 6 columns, then the next power of
  two beyond 6 **[W]**. They never depend on the request, so that a cell
  name always means the same code. Sized by the dimension or by the
  number of columns of the cell, the arrays would let the compiler see
  them. The sizes are recorded. On a GPU, local arrays of 128 per side
  rarely fit the stacks: the visits of such a cell are not launched,
  with that reason (section 13.5).
- **[N83]** The Dynamic solver gives a cheap first coverage: with
  remote operands its code is the same at every dimension, for one
  tile size. A cell is still built for each dimension.

## 5. Architecture

### 5.1 Three parts

- **The driver**, in Python. It reads a request, answers queries on the
  space, generates the files of the cells, builds them, runs them one
  process at a time and writes the records.
- **The core**, in C++. It is compiled once per build tree and backend.
  It holds the runner, the protocol, the clocks, the probe, the
  generators of systems and the check.
- **The cells**. Each one is generated from one hand-written source and
  the values of its axes. Nobody writes a cell by hand.

Rules:

- **[D15, W]** The driver is in Python: the author allowed it. The
  writer adds: Python 3.9 or later and its standard library only, no
  package installed, no shell script. CMake finds the compilers and
  the backends and builds the core. The timed program is C++ only. The
  library itself still needs no Python: only `benchmarks/` does.
- **[N52, D15]** Beside Python, the harness asks no more than the
  library: the same floors for CMake, the compilers and C++20,
  Makefiles or Ninja. The oldest GCC of the library has no
  `std::to_chars` for `double`: a trap for the code that writes
  numbers.
- **[N65]** The analysis can run on another machine.
- **[N67]** The runner uses no MPI.

### 5.2 The tree in the repository

The tree of the design, with the driver and one executable per cell:

```
benchmarks/
  DESIGN.md            the rules: this document
  deprecated_DESIGN.md the first design, kept for a while
  MFRONT_BEHAVIOURS.md the inventory of the behaviours of MFront, for the law harness (17)
  mfront_behaviours.tsv its table, one row per behaviour
  README.md            the guide of the AI or of the person who drives
  CMakeLists.txt       the options, the backends found, the core, the toolchain file
  core/                the harness core, compiled once per build tree and backend
    cell.hpp           the cell interface, the only header of the core that a timed unit includes
  backends/            one header per backend, included by the cells of that backend
    openmp.hpp
    cuda_or_hip.hpp    one header for the two, as in the examples of the library
  systems/
    generators/        synthetic kinds, the same code on the host and on the device
    stored/            later: reader and writer of the stored sets
    sets/              later: one small description per stored or captured set
    capture/           later: tools that extract systems from simulations, not built with the harness
  solvers/             one directory per family, each optional and independent
    tiled_lupp/
      space.py         the space of the family, declared once
      cases/           one header per case: an entry point or a sequence
      cell.cpp.in      the one hand-written source of a timed unit
      support.cpp.in   the one hand-written source of a support unit
    cooperative_lupp/
    arrowhead_lupp/
  requests/            named requests
  presets/             the presets that are shared; the others live in their build tree
  tools/               the driver, and the reader of the records
  tests/               the self-tests (section 16)
  results/             the records of the runs of this machine, ignored by Git
```

The names `solvers/tiled_lupp` and the like mirror `include/tdls`,
`tests`, `examples` and `docs/snippets`. What is below these
directories is **[free]**.

Outside `benchmarks/` the harness touches two things: the option in the
top `CMakeLists.txt`, and a job of the CI for the tests that need no
quiet machine. `.gitignore` already names the results.

### 5.3 The build tree

- **[N30, W]** A build tree has one host C++ compiler, and the GPU
  backends that were asked for. Measuring with two host compilers
  therefore takes two build trees, and their records must merge
  (section 13.6). The design said "one C++ toolchain"; one tree for
  the host compiler and its GPU compilers is the reading of the
  writer.
- CMake does three things: it checks the backends that were asked for
  (D16), it builds the core once per backend, with a small program
  that runs the probe alone, and it writes one file, the toolchain
  file, that the driver reads. That file gives, for each backend: the
  compilers with their full versions, the flags, the include paths,
  the commands that compile a timed unit, compile a support unit and
  link a cell executable, and the binary tools that read an object
  (section 5.6).
- Three options, named by the writer: `TDLS_BUILD_BENCHMARKS`,
  `TDLS_BENCHMARKS_BACKENDS` (a list among `openmp`, `cuda`, `hip`) and
  `TDLS_BENCHMARKS_FAMILIES` (a list of families). A fourth one names
  the directory of the library to measure, so that two versions of the
  library can be compared (N85); the declaration of the space says from
  which version each knob exists. **[W]** It serves the versions that
  have the entry points, the types of the knobs and the static strides
  that the timed units use: from commit `a6d0ffc` of `main` on, the
  library that this document describes. The release 0.3.0 is too old.
  The core takes `hash01.hpp` and what it includes from the repository
  that holds the harness, never from that directory: a set does not
  change with the version that is measured.
- CMake does not know the cells. A new request never reconfigures
  CMake.
- **[N44]** The cells are compiled at `-O3`, the only level measured.
  On CPU both GCC and Clang are measured. The harness imposes no
  version. The suggested references are GCC 15 and Clang 22, each in
  its last corrective release. On GPU the suggested reference is the
  latest CUDA or ROCm version that the driver of the machine accepts.
  A record states the compiler that built its cell. Section 18.3 lists
  the compiler defects that are known.
- **[N51]** The build host is not the run host: a login node has
  another CPU and no GPU. Configuring and building need no device. The
  architecture flags of the CPU and of the GPU are explicit flags of
  a preset, never those of the build host by default. They are those
  of the machine that runs.
- A preset is one JSON file for one machine and one host compiler. A
  machine measured with GCC and with Clang has two presets, with the
  same machine name. Two build trees can share one, for two versions
  of the library. The driver is its only reader: it starts CMake
  itself and hands it the compiler, the backends and the flags of the
  preset, with the families and the directory of the library that its
  build command is given (section 15.3). A build needs a preset.
- One command of the driver writes the preset of the machine that it
  is on, for a host compiler that it is given. It runs before any
  build, so without the probe: it reads the files of the system, the
  compilers and the tools of the vendors. What it cannot read is left
  empty for the one who drives, who checks the file before the first
  build. Such a preset is right only when that machine runs the cells.

A preset, as an illustration; the keys are **[free]**:

```json
{
  "machine": "a name chosen by the one who drives",
  "host_compiler": "g++-15",
  "backends": ["openmp", "cuda"],
  "cpu_flags": ["-march=znver5"],
  "cuda_flags": ["the architecture flag of the device that runs"],
  "sizes": {"warp_size": 32, "device_last_cache_bytes": 67108864}
}
```

The toolchain file that CMake writes, as an illustration:

```json
{
  "schema": 1,
  "backends": {
    "openmp": {
      "compiler": {"path": "/usr/bin/g++-15", "version": "15.3.0"},
      "compile_timed": ["g++-15", "-O3", "-std=c++20", "-fopenmp", "..."],
      "compile_support": ["g++-15", "-O3", "-ffp-contract=off", "..."],
      "link": ["g++-15", "-fopenmp", "..."],
      "core": "core/libcore_openmp.a",
      "binary_tools": {"nm": "/usr/bin/nm"}
    }
  }
}
```

- **[N59]** Nothing assumes x86: a portable clock, and every flag of an
  architecture in a preset.
- **[N50]** The build tree can sit on a local disk. Tens of thousands
  of small files are slow on a network filesystem.

### 5.4 The executable of a cell

- **[N74]** One cell per translation unit.
- **[N75, D9]** One executable per cell, on the four targets. It is
  made of three parts: the timed unit, the support unit and the core.
  The units are generated in the build tree: one small file each,
  which defines the values of the axes and includes the one
  hand-written source.
- **[D9, W]** The timed code of a cell shares no function with any
  other code. Two cells never share one, since they are two programs:
  that is what D9 decides. Inside one program the writer adds:
  - the timed unit holds the timed code and nothing else that uses the
    library. Its descriptor holds no name of the cell (section 6.3);
  - the support unit includes the library under another namespace
    name: its generated file starts with `#define tdls tdls_support`,
    before any include. Its functions then have other names than those
    of the timed unit. No namespace of the harness sits inside `tdls`;
  - the executable is linked without link-time optimisation and
    without the folding of identical functions, which could merge
    equal functions again;
  - after each link the driver checks that no global or weak function
    that the timed unit defines is defined in another object of the
    executable. A cell that fails this check is not measured. Local
    symbols and the functions of the C++ library are not concerned;
  - a helper of a header of the harness that both units include has
    internal linkage, so that each unit has its own copy.
- **[N76, D14]** A timed unit includes the header of its solver, or of
  its two solvers [D65], the header of its case, the header of its
  backend and `core/cell.hpp`. Nothing else, and not the whole library.
  A change of another file of the core never recompiles a cell.
- **[N77]** The core is compiled once per build tree and backend. It
  instantiates no template of the library.
- **[N81]** The generated sources are stable: the same cell gives the
  same bytes. A request that adds cells rebuilds none of the old ones.
- The build of a cell has a name: a digest of the content of every
  file that its compilations read, of their command lines, of the
  identity of the compilers and of the core that it links. The
  compiler writes the list of the files read. The driver rebuilds a
  cell when this digest changes, and only then: a change of a case
  header, of a backend header or of `core/cell.hpp` rebuilds the cells
  that read it, and a change of the core links every cell again. A
  self-test edits a case header and sees the rebuild.

### 5.5 How a cell is built

- The driver compiles the units of a cell and links them with the
  core, by the commands of the toolchain file. It starts every tool
  with a list of arguments, never through a shell.
- **[D41]** Every compiler is started under fixed addresses
  (`setarch -R`), the same way on every backend, so that one source
  gives one code. Where the system refuses it, the build goes on and
  the record says so.
- **[N80]** Each unit has a compile limit, in processor time and in
  memory (section 15). A cell that exceeds it is recorded as such and
  the build goes on. A request can ask for it again with other limits.
- **[N49, N81]** The build scales with the cores, from 8 to several
  hundreds: one cell per unit, no serial step. It is bounded by the
  cores and the memory only. The peak memory of a unit bounds the
  number of compilations at once.
- **[N82]** A precompiled header and a compiler cache may be used
  where the toolchain has them. **[free]** A precompiled header cannot
  serve a unit that renames the library.
- **[N43]** The build of each cell is recorded: the whole command
  lines, the compile time, the peak memory of the compilation, the size
  of the code, and on GPU the registers per thread, the stack frame and
  the spills that the compiler reports. **[W]** The size of the code is
  that of the sections that the hash covers (5.6), in bytes: the timed
  code and its constants, on a GPU those of the device code. The size
  of the executable would mostly count the harness.
- **[N43]** The record also holds the number of functions of the
  library that are left out of line in the timed unit, read in its
  object file.

### 5.6 The hash of a cell

- **[N98, D17]** Every cell has a hash of its code, on CPU as on GPU.
  It covers the instructions of the timed code, the constants that it
  reads and its relocations. It leaves out the names and the addresses,
  so that a twin and a second build of one cell have the same hash.
- The hash is taken from the code that runs: the object that is
  linked, and on a GPU the device code of that object, extracted by
  the tool of the toolchain.
- The digest is defined by its algorithm, written once in the driver:
  the sections of the timed code in their order, each relocation
  replaced by its type, its addend and the rank of the first use of
  its symbol. Fifty lines of
  standard Python did it for a CPU object in a trial. The binary tools
  that it needs are named in the toolchain file and recorded with the
  software.
- **[N98]** With the hash, two measurements of a cell are known to be
  of the same code or not. A compiler can give another code at the next
  build of one source.
- The hash also checks the declared equalities (4.5) and the twins,
  and tells which cells a new version of the library left alone.

### 5.7 Where things run

- **[N64, N68]** A request can be cut into jobs for the scheduler of a
  cluster. Each job is independent: a list of cells, its own driver
  and its own pair of record files. Every row names its job (13.1). A
  time limit of the scheduler is absorbed by the command `resume`
  (section 13.4).
- **[N63]** A compute node may have no network. The stored sets are
  fetched in a step apart, before the run.
- **[N65, W]** The process that measures is C++ only. It hands its
  rows to the driver, the only writer of the records. Starting the
  cells and writing the records need the driver, so Python and its
  standard library, on the node that runs.

## 6. The cell

### 6.1 The name of a cell

- **[D10]** A cell name spells the values of all its compile-time axes
  in whole words. It is made to be read by an AI: no abbreviation.
- Grammar:
  - tokens separated by `/`, in a fixed order;
  - each token is the name of its axis, then its value, in lower case
    with underscores, so that a token is readable without its place.
    The family, the solver, the case and the precision are their own
    token;
  - an axis that the cell ignores has the value `any`;
  - the tokens of the configuration follow each other, so that a
    configuration has a name of its own, a part of the name of its
    cells;
  - a name is also a valid relative path: the files of a cell live
    under it in the build tree, but for its support unit, which other
    cells share and which lives under the path of its own values (6.5).
- Order of the tokens: family, solver, case, dimension, precision,
  right-hand sides, then the configuration (`pass_width`, `tile_size`,
  `schedule`, `row_interchange`, `pivot_search`,
  `relative_pivot_threshold`, `unroll_loops`, `inline_functions`,
  `runtime_indices`, `layout`), then the placement of the matrix, of
  the right-hand side and of the pivots, then the batch layout.
- For instance, on one line:

  ```
  tiled_lupp/static/solve_inplace/dimension_12/double/
  right_hand_sides_1/pass_width_any/
  tile_size_4/schedule_right_looking/row_interchange_logical/
  pivot_search_in_column_deferred/relative_pivot_threshold_1/
  unroll_loops_forced/inline_functions_compiler_choice/
  runtime_indices_tested/layout_row_major/
  matrix_shared/right_hand_side_local/pivots_local/batch_layout_soa
  ```

- Values that need a rule:
  - A single tile of the Static solver is `tile_size_single`. In the
    Dynamic solver the tile size is always its number. A request may
    write `single` for both: for the Dynamic solver the driver writes
    the dimension in its place.
  - **[W]** A floating-point knob carries its value as `repr` of Python
    writes the `float`, without a final `.0`:
    `relative_pivot_threshold_1`, `relative_pivot_threshold_0.1`,
    `oot_pivot_threshold_1e-06`.
  - **[D62, W]** `oot_pivot_threshold_1e-06`,
    `oot_first_acceptable_false` and `singular_floor_1e-30` come after
    `relative_pivot_threshold`, in this order, each only when the cell
    reads the knob with another value than its default, that of the
    precision of the cell.
  - **[D52]** AoSoA carries its width as a number, on every backend:
    `batch_layout_aosoa_32`.
  - A cell with no operand in the batch and none in shared memory has
    `batch_layout_any`.
  - `factorize` has `right_hand_sides_0` and `right_hand_side_any`.
  - **[W]** A stage that does not read the pivots (4.4) has
    `pivots_any`. Its cell has no pivots among its operands, loads none,
    and passes a null pointer for them, as a local array.
  - A case that calls no `_multirhs` entry point has `pass_width_any`,
    and so has every baseline. A case that calls one writes it as a
    number, also with one column. In the Static solver the one cell
    that stands for the widths at or above the number of columns is
    `pass_width_0`.
  - A value that the solver ignores (4.5) is `any`: `schedule_any` in
    a substitution, `unroll_loops_any` in the Dynamic solver. The
    generated file gives such an axis the default of the library.
- Other tokens can follow, in this order, each only when it applies:
  - **[D65, W]** `substitution_solver_dynamic` or
    `substitution_solver_static`, for a second solver;
  - **[D58, W]** `substitution_tile_size_5`,
    `substitution_unroll_loops_compiler_choice` and the like, one for
    each knob that both calls of a sequence read, with two different
    values, in the order of the configuration. A knob that one call
    alone reads has its ordinary token only, with the value that this
    call reads. **[W]** With a second solver, the tile size of the first
    call is read by the rule of the second one: `single` is N for the
    Dynamic solver, and N or more is `single` for the Static one. The
    token is there when the second tile size differs from that value,
    and a tile size left out takes it;
  - **[D47]** `launch_bound_none`, `launch_bound_128_1` or
    `launch_bound_128` and the like, for a cell built with another
    launch bound than the default;
  - `baseline`, for a baseline cell. It has the name of its cell with
    `any` for every knob and for the pass width, no token of the three
    knobs on request and no `substitution_` token;
  - `twin_1`, `twin_2`, for a twin.
- The name is refused before any path is made from it when the
  declaration of the space does not know it.
- **[N31, W]** The name holds no backend. A point that exists on two
  backends has one name on both, so that it is compared across them.
  Some points exist on one side only: shared memory is on GPU only,
  `long double` on CPU only.
- The name alone is not the key of a measurement. The key is: the cell
  name, the target, the build of the cell, the run-time values, the
  run, its job and the round (section 13).
- The run-time values of the key are the values asked: a number, or
  the word `default`. What the process obtained (the systems of the
  batch, the block size, the stride) is in columns of its own. The
  driver then knows the visits of a run before it starts a process,
  and `resume` finds those that are missing.

### 6.2 The timed code

- **[N32]** The timed region is the case on a whole table or batch. The
  solver is called directly in the loop or in the kernel, as in a real
  use. No call through a pointer per system. Under `CompilerChoice`
  the compiler decides what it inlines.
- **[D12]** The timed call is the overload without the counter. The
  counters come from the check, outside the clock (section 8).
- **[D13]** The strides are those of 4.2.
- **[N29]** On CPU a cell is a plain loop over a range of systems, with
  no pragma. The parallel region belongs to the runner.
- On GPU a cell is one kernel. For TiledLUpp one thread solves one
  system. The kernel carries the launch bound of section 11.6.
- What a cell stores is in 4.4: its result, and the flag of each
  system where the entry point returns one.
- **[N28]** The families and the cases know no backend. A backend
  provides five things and no more: where the batch lives and how it is
  filled, how a cell is launched on it, how the end of the launch is
  awaited and timed, how the values of a baseline are kept (6.4), and
  what the environment is (device, driver, launch geometry).

### 6.3 The interface between a cell and the core

`core/cell.hpp` is the one narrow interface. From the design:

- **[N76]** A timed unit instantiates one case of one family, for one
  point of the compile-time axes, inside the launch of one backend.
- It exports a descriptor of plain data and plain functions. No
  template crosses the interface.
- The core sees a descriptor and functions. It is called once per range
  of systems, never once per system.

**[D11, W]** The interface serves the three families from the start.
The descriptor holds at least:

- the shape of a system, as four integers. TiledLUpp uses one, N;
- the list of the operands of one system: for each one its size in
  elements, its type, its place, and what the case does to it (reads,
  writes, destroys);
- the number of right-hand sides, the batch layout and its width;
- where the right-hand side comes from, so that the check knows b:
  the set; the canonical column whose index is the rank of the system
  modulo N; or the first canonical columns, from 0 (4.4);
- the `layout` of the matrix, so that the runner stores the entry
  A(i, j) at its place [D23];
- the number of threads per system, and the number of systems that one
  call of the solver takes. Both are 1 for TiledLUpp. CooperativeLUpp
  puts a group of threads on one system;
- the names of the verdicts that the case returns. For TiledLUpp:
  solved, refused;
- the bytes of the local arrays of one thread, and on GPU the bytes of
  shared memory of one thread;
- what the case needs before the timed region.

The functions take the first system and the number of systems of their
range, so that a CPU thread runs its own part. On GPU the cell also
gives the runner what the occupancy query of the runtime needs for its
kernel.

A sketch, as an illustration and not a rule:

```cpp
// core/cell.hpp
namespace tdls_benchmarks {

struct Operand {
  int elements;      // per system
  ElementType type;  // float, double, int
  Place place;       // local, shared, batch
  Use use;           // reads, writes, destroys
};

struct CellDescriptor {
  int shape[4];
  int operand_count;
  Operand operands[4];
  int right_hand_sides;
  RightHandSideSource right_hand_side_source;
  MatrixLayout matrix_layout;
  BatchLayout batch_layout;
  int aosoa_width;
  int threads_per_system;
  int systems_per_call;
  int verdict_count;
  const char* const* verdict_names;
  std::size_t local_bytes_per_thread;
  std::size_t shared_bytes_per_thread;
  Preparation needs;
};

// Pointers and strides of the operands, results and flags; on tables,
// the size K of the table.
struct CellArguments;

extern const CellDescriptor cell_descriptor;

// CPU: one thread runs its range.
void cell_run(const CellArguments&, std::int64_t first, std::int64_t count);

// GPU: one launch, awaited and timed by the runner.
void cell_launch(const CellArguments&, std::int64_t first, std::int64_t count,
                 int block_size);

}  // namespace tdls_benchmarks
```

- The headers of the core name no type of the library: the
  enumerations of the descriptor are those of the harness.
- The descriptor holds no name of the cell: a twin must have the same
  bytes as its cell. The driver knows the name and writes it in the
  records.
- The runner owns the memory, the clock and the protocol. A cell owns
  the timed region only.

The exact types and signatures are **[free]**, within these rules.
They are corrected from what was awkward, then frozen, at the step that
section 16 names: after the cases that stress them have been built,
and after one mock cell of each other family has compiled against
them. A trial of the preparation held 18 mock cells of the two other
families in one descriptor, whose members were close to these.

### 6.4 The baseline cell

- **[N41]** A baseline cell makes the loads and the stores of a cell,
  each element once, at the same places and with the same loops,
  without the solve. On GPU it also holds the cost of the launch and of
  the scheduling of the blocks.
- There is one baseline per case, solver, dimension, precision, number
  of right-hand sides, placement, batch layout and, on a GPU, launch
  bound. It ignores every knob.
- **[D21]** A baseline has one form per backend, which the backend
  provides (6.2). Compilers remove what is not used: with no care, one
  compiler kept 4 loads of 20.
- **[D56]** A baseline is checked by its result. Every value that it
  loads reaches a value that it stores: for instance each stored
  element is the sum of a few loaded ones, and each loaded element
  enters one sum. No element is stored with the value loaded from its
  own place alone: such a store can vanish with no trace. A compiler
  cannot remove a load whose value reaches a stored one, so the form
  is the protection. The check compares what was stored with the same
  sums made on the host, bit for bit, and proves that the form held: a
  row whose values differ carries a mark (section 13.5). Nothing is
  counted in the object. The exact sums are **[free]**; they use
  additions only, which no compiler fuses.
- **[D51, W]** A baseline is recorded beside its cell and is never
  subtracted from it. By default a request gets the baseline of each
  of its cells, each one once. One baseline serves every configuration
  of the knobs, so a sweep pays little for it. A request can turn the
  baselines off (section 15).
- **[W]** A baseline is timed on `uniform` only, whatever the sets of
  the request: its time does not depend on the values.
- **[W]** A baseline takes the run-time values and the launch bound
  that the request asks for its cells. Left to `default`, its block
  size and its batch are its own (11.3) and can differ from those of a
  cell: both are in the rows.
- On a GPU the loads and the solve overlap, their times do not add,
  and a baseline can last longer than its cell (section 18.6). The few
  additions of its form add a little time: a baseline is a mark, not a
  term of a difference.

### 6.5 The support unit

- **[N14, W]** The support unit does, outside the clock, what a case
  needs and what the check needs. It has the values of its cell that
  change the arithmetic: the tile size, the schedule, the row
  interchange, the layout and the stability knobs. In a cell with two
  configurations or two solvers, it follows the call that factorizes.
  It always has the defaults of the library for `pass_width`,
  `unroll_loops`, `inline_functions` and `runtime_indices`: these four
  change the code and not the arithmetic, and with their defaults no
  wrong code of a compiler is known. That was searched under `InTile`
  with a relative threshold of 0.1 (section 18.3). It does three
  things:
  - it makes the factors that a substitution needs, and the half-solved
    columns that `backward_inplace_multirhs` needs;
  - it ends the solve of a case that gives no solution, such as
    `factorize` or `forward_inplace_multirhs`, so that the check has a
    solution to read;
  - it solves the systems of the visit again by the overload with the
    counter, and gives the counters of section 8 [D12].
- It includes the library under another namespace name (5.4).
- It is plain C++ and runs on the host, on every backend: the host
  compiler of the build tree compiles it. It is compiled without
  contraction, as the generators are: the compiler fuses nothing by
  itself. Under `InColumnDeferred` the library writes fused
  multiply-adds of its own where the compiler announces the
  instruction, which the architecture flags decide. The factors that a
  substitution receives should then have the same bits on every
  backend, and with every host compiler that announces it alike: a
  self-test compares them (section 7.1). **[D66]** From a machine that
  has the instruction to one that has not, their last bits can differ:
  this is accepted. No kernel of the library other than the timed one
  runs on the device in the process of a cell: a second kernel could
  change the stacks of the device (section 11.5) and what the timed
  kernel finds.
- A support unit depends on the case, the solver, the dimension, the
  precision, the number of right-hand sides and the values named
  above. It does not depend on the four other knobs, on the placement
  nor on the batch layout: it works on plain local arrays. The driver
  names it by these values and builds it once for all the cells that
  share them. Its cost is measured at the first step of section 16.
- It exports plain functions that work on one system in plain local
  arrays: make the factors and the pivots; make the half-solved
  columns; end a solve from what a case left; solve again with the
  counter and give the verdict, the counter and the pivots. Their
  signatures are **[free]** and are frozen with `core/cell.hpp`
  (section 16).

### 6.6 Twins

- **[N40]** A twin is a cell compiled a second time, from the same
  source, under another name. The gap between the twins is what a
  difference between two cells must exceed to mean anything.
- **[D7]** Twins are an option of a request, never an obligation. A
  twin that was asked for is always built and timed, also when a
  request asks for one measurement per hash.

## 7. Systems

### 7.1 Sets

- **[N19]** A cell is measured on several system sets, selected at run
  time.
- **[N20]** Synthetic sets are named kinds with parameters and a seed,
  as the test matrix generators of LAPACK and MAGMA name theirs.
- **[D24]** The generators plug in freely: adding a kind touches no
  cell and no other kind. There are several kinds.
- The quality of the random numbers does not matter (said by the
  author on 2026-12-21, with the choice of the hash below).
- **[N21]** A synthetic set is deterministic and identical on the host
  and on the device. It is generated from the index of each entry, as
  `examples/common/hash01.hpp` does. That existing hash stays the first
  generator, as the author decided on 2026-12-21.
- **[N93]** A system depends on its set and on its rank only: every
  backend solves the same systems for the same sample. The parameters
  of a prescribed set also hold four knobs of its cell (below).
- The seed of a set is 1 by default. A request gives another one after
  the parameters of the kind. How the seed, the rank of the system and
  the place of the entry make the index that is hashed is **[free]**:
  it is written once and recorded.
- **[D24]** Systems are generated on the host when that cost is
  negligible. **[W]** It is for `uniform`: with the costs of section
  18.8, one core makes a batch of 4 GiB in about half a second at
  most from N = 4 up (computed). The host generates, and no visit
  generates on a device until a measurement asks for it. The other
  kinds are looked at when they come.
- **[D24]** The generation leaves no variable alive during the solve.
  The writer reads it so: the generation is never inside the timed
  code, and no value that it computed is in a register when the clock
  starts.
- **[D25]** The generators are compiled without fused multiply-add, as
  long as that stays easy and gives the same systems everywhere: it did
  on the four toolchains tried. A set then has the same bits with every
  compiler and on every backend. The solver stays free: nothing forbids
  a compiler to fuse inside the solve.
- A self-test compares the bits of a set between the compilers of two
  build trees. It compares the factors that the support units make in
  the same way, between the compilers of one machine only [D66] (6.5).
  A generator on a device, if one comes, passes the same test against
  the host before it serves a visit.
- In the first kinds the right-hand side of a system is drawn as the
  matrix is. It is not computed from a planted solution.
- How a `float` set is made from the generator is **[free]**, under two
  rules: the same bits on every backend, and the rule is recorded.
- **[N9]** A record states the values of the stability knobs.

The first kinds **[D55, D61]**:

- `uniform`: uniform random entries in [-0.5, 0.5], as the LINPACK and
  HPL generators. It is the reference kind and the default set of a
  request, alone.
- `prescribed`: one family where the moves of the rows are designed.
  Four parameters:
  - the share of the steps where a row is exchanged inside the tile;
  - the size of the group of neighbouring systems that exchange alike;
  - the share of the steps whose pivot row comes from below the tile,
    under every value of `pivot_search`;
  - the size of the group of neighbouring systems that take it there
    alike.

  A group of one gives each system its own sequence; a group of the
  whole set, written `all`, gives one sequence to all, which matters
  inside a warp.
  Both shares at zero give the still set, where no row moves. Both
  above zero give a set where rows come from both places.

Rules of the prescribed family, from the writer where no mark says
otherwise:

- Both shares are over the N steps of one system, as a mean over the
  set. The first counts the steps whose exchange takes a row of the
  same tile. The second counts the steps whose exchange takes a row
  from below the tile, under every value of `pivot_search` **[D61]**.
  One step does one or the other: the two shares sum to 1 at most.
- "Inside the tile" depends on the tile size. And the solver factors
  A under `RowMajor` and its transpose under `ColMajor`: moves that
  are designed for A are not those of its transpose. The pivot chosen
  also depends on `pivot_search` and on `relative_pivot_threshold`. So
  a prescribed set is built for the tile size, the `layout`, the
  `pivot_search` and the `relative_pivot_threshold` of its cell, those
  of the call that factorizes in a sequence: the matrix that the solver
  factors has the moves asked. For the last two values this is a
  decision of the author **[D61]**. The four values are parameters of
  the set, written in the rows. The driver adds them from the name of
  the cell, with the default of the library where the name says `any`:
  a request writes the four parameters above only. From one value of
  these knobs to another the behaviour is the same and the systems are
  not. This is the one exception to D23, and the reader does not join
  such cells table by table (section 14.4).
- **[W]** A prescribed set is not built for the three knobs on request
  (4.1). The shares counted can then leave those asked: with another
  `oot_pivot_threshold` or `oot_first_acceptable` under `InTile`, and
  with a higher `singular_floor` under the `InColumn` values when the
  relative threshold is below 1.
- A tile size bounds each share: the last row of a tile has no row of
  its tile to exchange with, and the last tile has no row below it. A
  single tile has no row below it at all. A set with a share that a
  cell cannot reach is not served there (section 13.5).
- The generator is not written. The trials of the preparation had two
  narrower ones. How it builds its systems is **[free]**. What it must
  give is checked by the counters of the visit (section 8): the row
  holds the shares asked and the shares counted.

Kinds that come with the step that needs them **[N20]**:

- uniform entries with a given share set to zero at random. On request
  only [D55];
- **[D63]** the difficult sets, for the stability and the robustness
  [D59]. Each is a kind of its own, and the default values of their
  parameters are open (section 17):
  - a given condition number, which is the parameter;
  - named pathological matrices: the parameter is the name;
  - rows of very different scales: the parameter is the ratio of the
    largest scale to the smallest;
  - matrices that hold a NaN or an infinite, to test the refusal: the
    parameter says which. The solver must refuse them all (section 3),
    and the count of refused systems shows it.

**[D55]** No set imitates the Jacobians of a behaviour of MFront. The
pure LU harness stands for no use; the solve inside a real behaviour is
the law harness (section 17).

What a kind asks of the solver depends on the configuration: the pivot
search, its relative threshold, the tile size, the layout, the
dimension and the precision change how many rows move. So a set other
than a prescribed one has no pivot behaviour of its own. A choice made
on one set can be wrong on another (section 18.8): before a choice,
measure on two sets.

- **[N25, W]** The figures that describe the work are counted for each
  visit, by the check (section 8). The condition numbers belong to the
  set alone and are computed once.

Captured and stored sets come later (section 17):

- **[N22]** Captured sets hold systems extracted from real simulations.
  Each records its provenance (code, version, behaviour, loading,
  iteration) and the license of its source.
- **[N23]** A stored set is a self-describing binary file, exact to the
  bit, read from C++ without dependency and from Python. Large sets
  stay out of Git: they are fetched on demand and checked by a
  checksum. The synthetic sets need no download.
- **[N24]** A captured set exists for the dimensions of its source
  only. Each set states the dimensions and precisions it serves.

### 7.2 A batch out of the caches

- **[N96]** An operand that lives in the batch is measured on a batch
  out of the caches, on CPU as on GPU. A batch has no size of its own:
  in the caches the time per system depends on the size chosen, on N
  and on the machine, and out of them it no longer does.
- **[N96]** The batch holds different systems, in the order of the set,
  unless the placement also uses the table (7.3).
- **[N37]** For an operand that lives in the batch, the memory is part
  of the measure. The baseline cell tells its part of a time.
- The size of the batch comes from the probe: section 10.2 on CPU,
  section 11.3 on GPU.

### 7.3 Masked transfers and the table

- **[N92]** The accesses of the solve to the place where an operand
  lives are measured. What only brings an operand to that place before
  the solve, or takes the result out after it, is masked. A processor
  computes in its registers only, so every operand passes through them:
  - an operand in the batch: nothing is masked, its round trips to
    memory are the placement;
  - an operand in shared memory: the load from global memory before the
    solve and the store to global memory after it are masked; the
    accesses between the shared memory and the registers are measured;
  - a local operand: the load from the batch before the solve and the
    store after it are masked. Local operands that do not fit the
    registers live in the local memory of the thread: these accesses
    belong to the solve and are measured.

  The rule applies to each operand of a placement.
- **[N93]** A masked transfer goes through a table that stays in the
  cache. A sample is one table: K different systems of the set, the
  most within 1 MiB, a power of two, 256 at least. Thread i reads
  system i modulo K and stores its result in slot i modulo K: the
  threads of a warp hold different systems, and the threads that hold
  the same system store the same values. The next sample takes the
  next K systems.
- The systems of a table are those whose matrix and one right-hand
  side fit 1 MiB, whatever the case, so that every case solves the
  same tables.
- The results and the flags go to arrays of K slots of their own. The
  table is never written: every launch of a sample reads the same
  values. On CPU each thread writes them first in its buffer (10.3).
- **[N93]** A thread takes all its operands from one system. In a
  placement that mixes an operand in the batch with a masked one, the
  slot of thread i in the batch holds system i modulo K, as the table
  does.
- **[N95, W]** A visit is on tables as soon as one operand that the
  case reads or gives back is masked. It then takes the samples, the
  check and the statistic of tables, also when another operand lives
  in the batch. Before each sample, outside the clock, the runner then
  writes the K systems of the sample along the copy of the batch that
  no launch touches, for the operands that live there: the K systems
  come once from the host and are then repeated by copies on the
  device, never by a kernel. The plain copy of 9.1 then brings them to
  the batch, as for every other cell: it stays the last step before
  the launch. The check reads the first K slots of the batch.
- A visit is on a batch when no operand is masked. The local pivots of
  an entry point that factorizes and solves are neither read nor given
  back (4.4): they do not put a cell on tables, nor do the pivots that
  a stage does not read. With the matrix and the right-hand side in the
  batch, such a cell is on a batch, with different systems.
- Placements that mix the batch with a masked operand are in the
  default sweep on GPU only (4.2). Their visits on tables are dear: the
  launch is sized by the operands that live in the batch alone (11.3),
  so that these stay out of the caches, and it can last seconds where
  the pivots alone live there. The estimate shows these cells apart,
  and a request can shorten their launch (11.4). A first request leaves
  them out.
- **[N93]** On GPU the table is stored in packs of the warp size read
  by the probe, so that the threads of a warp read neighbouring
  addresses.
- **[N93, D27, D51]** Masked is not free: a read and a write in the
  cache remain. The author accepts this rest as long as it is hardly
  seen. The time of a cell on tables is the whole cell, with this
  rest. The baseline cell is recorded beside it and is never
  subtracted. No clock is read in the threads, and no solve is
  repeated to subtract.
- The rest is not small everywhere. On one card, over 16 cases, the
  baseline took 4 to 15 % of the time of a solve in `double` from
  N = 8 to 16, and 22 % at N = 4. In `float` it took 13 to 22 % at
  N = 12 and 16, 15 to 65 % at N = 8, and more than the cell at
  N = 4. Two `factorize` cells gave 31 and 42 % (section 18.6). The
  two times overlap, so this is not a share to subtract. The relative
  gap of two cells on tables can then be smaller than the gap of their
  solves: the reader has the baseline beside them.
- **[N95, D48]** A visit on tables takes 32 samples in each round by
  default, so 8192 different systems at least. Each sample solves
  other systems.
- 256 is a multiple of every warp size and of every AoSoA width,
  which is a power of two of 256 at most (4.2): a table is a whole
  number of warps and of AoSoA packs on every backend.
- The table is the same on every machine on purpose: it is the data.
  Its price depends on the device: its cache against the local memory
  of its resident threads. The probe compares the table with the
  second-level cache of the device, of one die where the device has
  several, and the record says when the table exceeds a quarter of it.

How a CPU thread and a GPU launch use the table is in sections 10.3
and 11.4.

## 8. The check

- **[N39]** Every visit is checked, on the systems that it solved. The
  check never runs inside the clock. It runs on the host, after the
  last sample of the visit, on results that were copied out after each
  sample of a table and after the last pass of a batch.
- **[D26]** The check records and gives no verdict. For each timed
  pass it records the smallest, the median, the mean and the worst
  backward error of the systems, and the counters. There is no
  threshold in the harness: the harness takes the solver as sound, and
  the reader of the records concludes.
- The backward error of a solution x of A x = b is
  ‖b - A x‖ / (‖A‖ ‖x‖ + ‖b‖), in the infinity norm. It is the only
  error of the harness. It is computed in `double`, without the
  library and without fused operations. A null system has a null
  error. With several right-hand sides, each column is one solution.
  For a `long double` cell [D62] it shows nothing under the rounding of
  `double`, about 1e-16.
- Before each sample the outputs that have a place of their own are
  filled: with NaN, or with -1 for the pivots (section 9.1). A cell
  that stores nothing then shows: in a trial, cells made to store
  nothing passed 18 checks of 80 on results left by the cell before,
  and none once the outputs were filled.
- A solution that holds a value that is not finite has an infinite
  error. The worst error shows it, a column counts these solutions,
  and the median and the mean are taken over the others.
- A system that the solver refuses has no solution: it is counted, and
  it has no backward error. With half of the entries zero, 41.7 % of
  the systems are refused at N = 4.
- **[D12, W]** The counters are:
  - the systems that the timed code solved, from its flags;
  - from the support unit on the same systems: the systems solved, the
    systems refused, the counter of the library (section 3), the
    steps with an exchange of rows, and the steps whose exchange takes
    a row from below the tile.
- The exchanges are read in the pivots. Under `Physical` the pivot
  array holds the interchanges: step j exchanges when its entry is not
  j. Under `Logical` it holds the permutation: the support unit replays
  it as interchanges, then counts the same way.
- The two counts of solved systems can differ on singular systems when
  the timed code and the support unit do not fuse the same operations.
  The compiler fuses some by itself in the timed code, and the library
  writes some under `InColumnDeferred` (6.5). It is not a fault of the
  harness (section 18.3).
- When a case gives no solution, the support unit ends the solve before
  the check (6.5).
- **[D56]** A baseline cell is checked too, bit for bit (6.4). Its row
  holds the number of values that differ.
- **[D26, W]** A table is checked at each sample. A batch is checked
  once, on its last pass: every pass of a batch solves the same
  systems again, so one check tells them all. The rows of its other
  passes hold `not_checked` in the columns of the check. The record
  states how many systems were checked. A request can lower that
  number.
- The figures of a checked pass are in the row of its sample. The row
  of the visit holds their summary: the worst error, and the sums of
  the counters.
- **[N39]** Nothing is hidden: a pass with systems that were not solved
  or with a large error is recorded as it is, with its times.
- **[N87, D59]** Stability and robustness are read in these figures, on
  the same cells and the same sets as the times.
- A use of the check that needs no verdict: a cell that a compiler
  built wrongly. Under `InTile`, right cells with several tiles also
  reach large errors, near 1e-8 in `double` and 1e-3 in `float` on
  `uniform` at N = 12, so the worst error alone does not tell. Every
  compiler receives the same systems: the errors of one cell under two
  compilers tell. One recent Clang gives wrong solutions in some cells
  (18.3).

## 9. Measuring: the protocol

### 9.1 The process of a cell, and a visit

**[D45]** One process runs one cell, with all its visits of one round,
then exits. A visit is the cell under one set of run-time values. No
setting gives one process per visit. In order:

1. read the machine (section 12);
2. on GPU, set the size of the stacks of the device, before any launch
   (section 11.5);
3. allocate the memory once, for the largest visit of the cell;
4. for each visit: make its systems and prepare what the case needs
   (6.5), unless the visit before left the same ones; warm up, take
   the samples, check (section 8), and hand the rows to the driver
   (section 13).

Before each sample, outside the clock, the runner does the same thing
for every cell, in this order [N33, W]:

1. it fills every output that has a place of its own: with NaN for
   values of floating-point type, with -1 for the pivots, and for the
   flags with a value that is no verdict;
2. it copies the inputs again from a copy that no launch touches, also
   where the case destroyed nothing. On tables these inputs are those
   of the table of the coming sample; in a visit that mixes places,
   the runner first writes them in that copy (7.3).

An output that takes the place of an input is restored, not filled: a
cell that stores nothing there leaves the right-hand side in place of
the solution, and its error shows it. After each sample on a table,
and after the last pass on a batch, the runner copies the results out
for the check. What runs just before a timed launch is then the same
plain copy for every cell: no kernel of the library, and never a step
that only some cells have (section 18.7).

- **[N89]** A cell is timed inside the program, with the idiom of its
  backend, never by an outer profiler.
- **[N42]** Times are reported per system, with the systems per second.
  With several threads on CPU the row gives two times per system: the
  one of a thread, which is the median over the threads of a sample
  (10.1), and the one of the machine, which is the first divided by
  the number of threads. Only the second compares a CPU with a GPU.

### 9.2 Warm-up and samples

- **[N36]** A measurement has warm-up passes, then samples. The warm-up
  ends on a stable control time, not on a set duration: the clocks of a
  processor and of a device follow the load.
- On CPU the control is a loop on registers, run by every thread that
  will be timed. Two forms:
  - the long form, for the first visit of a process when the driver
    has no reference: readings of 0.3 s, until three in a row agree
    within 1 %;
  - the short form, everywhere else: readings of 10 ms, until three in
    a row agree within 1 % among them and with the reference. The
    reference is the median of the three readings of 10 ms that close
    each visit, after its samples. The driver hands the last one to
    the next process.

  There is one reference for each number of threads and each kind of
  cores: the settled clock depends on how many cores are busy. A visit
  that has none uses the long form. With several threads a reading is
  the median over the threads.

  A rule on short readings alone is wrong: on a core that starts at
  its low clock it ends at the low clock (section 18.6).
- On CPU, after the control loop, the cell runs once without a clock:
  on a table that no sample uses, or on the first systems of the
  batch, which the restore then puts back.
- On GPU the warm-up launches the cell until two launches in a row
  agree within 1 % and the device has been loaded for 300 ms at least
  without a pause. The restore of 9.1 runs before each warm-up launch:
  a copy on the device is load, not a pause. Every warm-up launch
  works on the same data, which no sample uses on tables. Two equal
  launches alone end too early: a device lowered its clock after 30 to
  38 ms of load, and on one cell the launches became 1.3 to 1.4 %
  longer after 150 to 230 ms (section 18.7).
- Both warm-ups have a cap (section 15). The rule of the end is tried
  first: a warm-up that it ends carries no mark, even past the cap, as
  with two launches of several seconds. When the cap ends the warm-up,
  the visit goes on and its row says so.
- **[N36]** On GPU the first launch of a kernel is never a sample: it
  loads the code and wakes the device.
- **[N95, D48]** A visit on tables takes 32 samples in each round. A
  visit on a batch takes 5 passes in each round. Both are settings.
- **[D42]** There is no time limit on the samples by default. A time
  limit per visit is an option of the request. A visit that it cuts
  keeps the samples it has, and the record says how many.
- **[D53, W]** Apart from it there is a safety stop: a cell process
  that hands no row for one hour is stopped by the driver and recorded
  with a status of its own, and the run goes on. The hour is counted
  from the start of the process, then from each row that it hands: one
  process holds every visit of its cell [D45], and a sound one with
  many long visits must not be stopped. The delay is a setting and can
  be turned off. It is not a limit of measurement.
- **[N36]** The samples are kept. No statistic is chosen at measurement
  time. The row of a visit also gives the mean, the median and the
  extremes of its samples, for a quick reading.
- **[N95]** A note for the readers: each sample of a table solves other
  systems, so their mean is the time of the set. A median would drop
  the costly systems. The spread of these samples is not a noise.
- A CPU measurement has no minimal duration: 0.5 to 2 % of noise with
  32 short samples is accepted (decided by the author on 2026-12-21).
- **[D49]** On GPU the row of a visit records the number of whole waves
  of its launch. The harness refuses no launch for its length.

### 9.3 Rounds, order and noise

- **[N40]** The noise is measured, not assumed.
- **[D46, W]** A run makes three rounds by default. A request can ask
  for another number: D46 names one and five, and ten show the spread
  of a new machine (section 16). Odd ones are the good ones for a
  median. A round visits every cell of the request once. Each round
  draws again what a repetition inside one process cannot draw:
  - a fresh process for each cell;
  - a fresh copy of the executable of each cell, made beside the
    original and kept until the end of the run. A hard link is not a
    copy. The same machine code runs at another speed from another
    place in memory, and a new process of the same file keeps its
    place (section 18.6);
  - on GPU, a helper process that holds another amount of device memory
    beside each round. The amounts are a list (section 15): nothing in
    the first round, then two amounts far apart. A run with more rounds
    takes the list again from its start. Where a device accepts one
    process only, nothing is held and the row says so. The size of the
    batch is computed as if the largest amount were held, so that it is
    the same in every round: the driver gives the cell process the
    amount held and the largest one, and the plan of the memory (10.2,
    11.3) takes the free memory read, plus the first, minus the second.
- **[D46]** The rounds solve the same systems: the same tables and the
  same batch.
- **[D46]** The records keep one row per visit and per round. The
  statistic over the rounds belongs to the reader (section 14.4).
  There is no threshold, no automatic extra round and no huge page.
  The writer reads the last one as: for the code, which is what the
  studies behind D46 looked at. The batch asks for huge pages (10.2).
- Rounds do not cure an error that every round repeats, such as a
  wrong warm-up rule.
- The effects of a fresh copy and of held memory were measured on one
  workstation. On a new machine, a first request of 20 cells with ten
  rounds shows its own spread.
- **[D29]** The harness does not watch the machine. A machine at rest
  is the role of the author, who starts the runs. The state of the
  machine is recorded with each visit (section 12).
- **[D50]** On GPU that state holds whether the device drives a
  display. A row taken with an active display carries a mark; the
  harness measures anyway (section 18.7).
- **[D29]** A cell can be measured again, in another run. Both results
  are kept. Asking again for known cells, to compare two runs, is left
  to the one who drives. It is never an obligation.
- **[N40]** The order of the cells is shuffled in each round. The seed
  of the shuffle is recorded.
- **[N40, D7]** Twins are an option of a request. Baselines come by
  default and can be turned off (6.4).
- **[N40]** Comparing two cells is the work of the tools that read the
  records. The harness gives them the samples, the state of the machine
  and, when asked, the twins.
- One timing at a time on a machine: the driver holds a lock file
  while a cell process runs, and it runs no build of its own
  meanwhile. Two drivers of two build trees share the lock: its path
  is a setting of the machine, on a disk of the node, so that the jobs
  of two nodes do not wait for each other. This is not a watch of the
  machine:
  the programs of other people are not seen [D29].

### 9.4 What is recorded with the time

- **[N43]** The clocks of the machine are recorded with each visit,
  read before and after its samples: on CPU the frequency of the cores
  it used, with the governor and its driver; on GPU the clocks and the
  performance state of the device. Each CPU thread reads the frequency
  of its own core just after its last sample: read on an idle core,
  the value is a request and not a speed. The clock that a device
  reports lags by up to half a second: it is context, never a proof.
- **[N58]** The record states whether the batch of a thread fits the
  caches read on the machine, and whether the batch of a device fits
  its cache.
- **[D44]** Section 12 gives the whole list.

## 10. Measuring on CPU

### 10.1 Threads

- **[D4, W]** Two targets on CPU, with the same executable: one thread
  alone, which is the measurement of an idle machine, and every allowed
  physical core busy. A request can ask for any other number: it keeps
  the target of every core, and the number is in the key (14.1).
- **[N56]** The reference is the loaded machine, every core busy. A
  server CPU runs slower under load than with one busy core, and
  production runs loaded.
- **[N53]** The cores to use come from the affinity mask that the
  scheduler gives, never from a count of the machine. One bound thread
  per physical core, whether the hardware threads are enabled or not.
- **[D38]** The harness binds its threads itself. It refuses to run
  when an OpenMP affinity variable is set (`OMP_PLACES`,
  `OMP_PROC_BIND`, `GOMP_CPU_AFFINITY`, `KMP_AFFINITY`), with a clear
  message: such a variable can reduce the mask to one core, before
  `main` with one OpenMP library and at the first OpenMP call with
  another.
- Other variables can lower the number of threads (`OMP_THREAD_LIMIT`,
  `OMP_DYNAMIC`, `KMP_HW_SUBSET`). The runner does not trust the
  environment: each thread reads back its own mask, and the number of
  threads obtained is compared with the number asked. A difference
  stops the visit with its reason.
- **[N29, N66]** The parallel region belongs to the runner. Every
  thread runs the same cell at the same time, on its own batch. One
  process uses every core that the visit asks for.
- **[N54]** Each thread allocates and first touches its own batch, so
  that the memory stays local on several sockets.
- **[N55]** Each thread reads its own monotonic clock around its own
  batch. The fork, the join and the slowest thread never enter the time
  of a cell, with 8 threads or with 256.
- The threads wait at a barrier before each sample and start their
  clocks together, so that each one is timed while the others work.
- **[N55]** A sample records the spread over the threads, not one row
  per thread, so that a record keeps its size on any machine. It holds
  the median, the mean and the extremes over the threads, and which
  thread was the slowest.
- **[W]** The time of a thread in a sample is the median over the
  threads. The other figures stay in the row of the sample.
- **[W]** Every thread holds the same systems in its own memory: the
  same tables, and in a batch the same ranks of the set, from the
  first one. The spread over the threads is then the one of the
  machine. The check reads the results of the first thread; those of
  the other threads are compared with them bit for bit. The row holds
  the number of values that differ, and a mark when there is one
  (13.5).
- **[N57]** Cores of different kinds are not mixed in one statistic.
  The kernel or the processor gives the kind. **[W]** A visit measures
  one kind, the one of highest capacity by default, and records it.

### 10.2 The batch of a thread

- **[N34]** The batch is given per thread, so that it is an exact
  multiple of the threads. By default it is the smallest whose operands
  reach 16 times the cache within reach of a thread: the sum, over the
  data caches of its core, of the size of each divided by the number of
  measured threads that share it. Every thread gets the batch of the
  thread with the largest reach.
- **[N34]** When a size cannot be read, the batch is 256 MiB per
  thread. That floor is 16 times 16 MiB. It is too small where a core
  has more cache: 33 to 48.5 MiB per core on some server processors,
  97 MiB for one thread alone on a workstation processor with a
  stacked cache. There the sizes must be read, or given by the preset.
  The batch can be changed.
- The memory that a visit may use is the smallest of two figures: the
  memory that the system says is available, and what the control
  groups of the process still allow, the ancestors included. The files
  of the system ignore the limit that a scheduler sets on a job. The
  plan counts every copy: the batch, the copy that restores its inputs
  (9.1), the outputs and the results kept for the check.
- A batch that does not fit that memory is reduced, and the record
  says so.
- With SoA on CPU, the stride in bytes is never a multiple of 1 KiB:
  where the number of systems gives one, the stride grows by one cache
  line at least, and the added room holds no system. Such a stride
  makes the entries of one system fall in the same sets of the cache
  (section 18.5). The stride used is recorded.
- The buffers of a batch start on a page boundary. The runner asks the
  kernel for huge pages on them (`madvise`); the row states the bytes
  that sit on huge pages. This is a setting.
- A local array of a cell is a plain local array of its function or of
  its kernel, never a member of a structure: in a structure it loses
  the alignment that the compiler gives it (section 18.5).
- The strides of the library between two elements are `int`: with SoA,
  where the stride is the number of systems or a little more, a batch
  holds fewer than 2^31 systems. An array may hold more elements: the
  library computes its offsets in 64 bits.

### 10.3 The table and the window

- **[N94]** Every thread solves the table of a sample once: a core that
  solves a system again solves it faster.
- **[N94]** The thread copies a window of the table to its own buffer
  outside its clock. The window is a quarter of the share of the thread
  in the second-level cache, 256 KiB when that cache cannot be read,
  and one system at least. It counts what the buffer reads and what it
  stores. The thread then takes each system from the buffer to its
  local arrays, solves it, and stores its result in the buffer. The
  buffer holds one system after the other. A table takes several
  windows: the clock of the thread runs inside each one only.
- The buffer has an area of its own for the results and the flags.
  Outside the clock, before each window, the thread fills that area as
  9.1 says. After the window it copies it to the slots of the results
  (7.3).
- The timed part of a masked operand works in the buffer of its
  thread, and each thread solves the table: the number of cores, of
  sockets and of memory nodes does not change a sample.

## 11. Measuring on GPU

### 11.1 The device and the process

- **[N60]** The device comes from the visible set that the scheduler
  gives. One launch at a time on a device. When several devices are
  visible, a request names one by its rank in that set, the first by
  default. One driver never times two devices at once. The row names
  the device that ran by an identity that survives a reboot.
- **[N60, N68, D35, D45]** Each cell runs in a fresh process, with all
  its visits of the round. A cell then starts from a clean state of the
  device, and its time does not depend on the cells measured before it.
- A device reset inside one process is not used: it is as clean as a
  new process with CUDA, and cleaned nothing with HIP on the one AMD
  device tried.
- **[N61]** The limits of a device are read at run time: shared memory
  per block, device memory, warp size, which is not 32 on every device.
  A cell that does not fit is not launched, with its reason. The block
  sizes are multiples of the warp size.
- **[N62]** Nothing needs root. The harness does not lock the clocks of
  the device: it records their state.
- **[D50]** The row states whether the device drives a display, and
  carries a mark when it does (section 18.7).

### 11.2 The clock

- **[N89, D33]** The reference is the time between two events of the
  runtime around the launch (`cudaEventRecord`, `hipEventRecord`). The
  host clock, read after a synchronisation of the device, is recorded
  beside it when that costs nothing.

### 11.3 The batch and the block size

- **[N35]** The batch is a whole number of waves, and many of them: the
  size of a wave comes from the occupancy query of the runtime. No wave
  is partly filled.
- **[N35]** By default the batch is the smallest whole number of waves
  whose operands reach 16 times the last cache of the device, and
  4 GiB at least. At most one sixteenth of the batch can then come from
  the cache, on any device. The floor is 16 times the largest cache of
  a device known in 2026, 256 MiB, and covers a reading that is missing
  or wrong (12.1). A fixed number of systems or of waves does not work:
  the smallest systems then fit the cache of the device.
- **[N35]** When the device cannot hold that batch, the batch is
  reduced to the largest whole number of waves that fits, and the
  record says so. Where not one wave fits, it is whole blocks. The
  plan counts every copy, as in 10.2, the stacks of 11.5 and the
  largest amount that a helper process holds (9.3). Where the host and
  the device share one memory, both plans draw on it.
- **[N35]** The default block size maximises O + W, with O the
  theoretical occupancy and W the average fill of the waves, and is the
  smallest one among equals. W is 1 when the batch is a whole number of
  waves, so it counts only where not one wave fits. O and W are recorded
  with each visit. The block size is computed at run time, on the
  kernel as it was compiled.
- **[N10, N35, D36, D47]** The block size stays a run-time value that a
  request can sweep, in multiples of the warp size, up to the launch
  bound of the cell: 256 threads by default. A block size that a cell
  cannot launch is not run, and the record says so.
- **[D37]** There is no setting for the number of resident blocks. The
  block size stays an axis and the occupancy is recorded. The highest
  occupancy is not always the fastest (section 18.7): the reader has
  the block sizes to find out.
- **[N96, W]** In a batch that mixes places, the operands that live in
  the batch count alone in its size, so that they stay out of the
  cache. A visit on tables with an operand in the batch then has a
  long launch (7.3).
- With SoA in the batch on a device, the stride in bytes is a multiple
  of 256 for every operand of floating-point type. A whole number of
  waves gives it in `double`; in `float` the batch takes an even
  number of waves where one wave does not give it (section 18.5). The
  stride of SoA in shared memory was not measured.

### 11.4 The table

- **[N93]** A cell whose operands are all masked reads the table: the
  thread of rank i reads system i modulo K and stores its result in
  slot i modulo K (7.3).
- **[N93, D34, D49]** By default its launch has as many systems as the
  batch of 11.3 would have for the same cell with all its operands in
  the batch. The launch then holds many waves, and the slow start of a
  launch does not show (section 18.7). The row records the number of
  whole waves.
- **[D34]** The length of such a launch is an option of the request: a
  shorter launch, in whole waves. It makes a run cheaper and can read
  too long: with fewer than 64 waves the excess passed 2.7 % on one
  card. The same option shortens the batch of a visit on tables that
  has an operand in the batch (7.3); the row says whether that batch
  still exceeds the cache [N58].
- A launch on a table that the device never read lasts as long as the
  next launch on the same table.

### 11.5 Shared memory and the stacks

- **[N12]** Shared memory is sized at launch, from the size of one
  thread, known at compile time, and the block size. Its limit is read
  on the device. With AoSoA it holds whole packs: for this size the
  block size is rounded up to a multiple of the width. Each operand
  starts there on a multiple of 8 bytes, and the cell and the runner
  compute the size with the same rounding.
- A kernel whose local arrays do not fit the registers has a stack
  frame. One runtime then reserves device memory for the largest frame
  launched in the process, 1024 bytes at least, times every thread
  that the multiprocessors can hold, whatever the kernel: for one
  Dynamic cell, 960 MiB more than a new context holds. The memory
  plan counts it. The memory of the device is recorded before the
  process touches it, after its first launch and at its end.
- **[D45]** The process sets the size of the stacks of the device
  before its first launch, to the frame of its cell, where the runtime
  has such a limit. The size is recorded. The time of a kernel depends
  on the place of these stacks when they nearly fill the last cache
  (section 18.7): the row holds the bytes of the stacks of the resident
  threads beside the size of that cache.

### 11.6 The launch bound

- **[D36, D47]** By default every kernel announces the launch bound
  with two arguments, `__launch_bounds__(256, 1)`, with CUDA and with
  HIP.
- **[D47]** A request can build a cell with another bound, or with
  none. The bound is then in the name of the cell (6.1). Nothing is
  swept by default.
- The default never has the one-argument form: with it, one assembler
  cut the registers of a kernel to a fraction, and the kernel ran many
  times slower (section 18.7). A request can still ask for that form,
  which the documentation of the library advises on AMD devices
  (section 3).
- The bound is a constant ceiling of the build; the block size is a
  run-time value up to it. The bound is recorded with each cell.

### 11.7 The two GPU backends

- **[D4, D8]** CUDA and HIP share their sources: one header for the
  two runtimes, and no branch on the vendor in a cell.
- **[D22, D52]** The default width of AoSoA and the packs of the table
  follow the warp size that the device reports.
- **[D39]** The state of a device (clocks, performance state, power,
  temperature, display, memory in use) is read through the library of
  its vendor, NVML or AMD SMI, when that library is present at run
  time. There is no dependency at the build. A value that cannot be
  read is recorded as unknown.

## 12. The probe, and what a run records

### 12.1 The probe

- **[N46, D45]** The probe reads the machine at the start of each cell
  process, and its state around each visit. A small program of the
  core runs it alone for the driver, before any cell exists (14.2).
- **[N47]** It has two uses. It sizes the visits: threads, batch,
  blocks, waves. And it is the context written in the records.
- **[N48, D39]** The probe depends on nothing at the build: the
  affinity mask and `sysfs` on CPU, the CUDA or HIP runtime and the
  files of the kernel driver on GPU, and the library of the vendor when
  it is present at run time. hwloc is not required. A value that cannot
  be read is recorded as unknown.
- A size that the probe cannot read, or reads wrong, can be given in
  the preset of the machine. A record states each size with its source:
  read, given or unknown.
- No rule depends on the name or the vendor of a machine. A size is
  either read by the probe, or the same on every machine.

Where the cache sizes come from (read in the documentation and the
sources of the runtimes and of the Linux kernel, 2026-12-21):

- CPU: `/sys/devices/system/cpu/cpu*/cache/index*/` gives the level,
  the type and the size of each cache, and the CPUs that share it. The
  sizes, the sharing and the number of levels can differ from one core
  to the next: the probe reads every measured core. An arm64 machine
  whose firmware does not describe its caches shows no size there. A
  virtual machine may show sizes that are not those of its host.
- NVIDIA: `cudaDeviceProp::l2CacheSize` is the whole second-level cache
  of the device, in bytes. No other level can be read.
- AMD: the kernel driver lists the caches of each device in
  `/sys/devices/virtual/kfd/kfd/topology/nodes/*/caches/*/properties`,
  in KiB, readable without privilege. It lists the second level of one
  die, the number of dies (`num_xcc`), and the third level when the
  device has one. `hipDeviceProp_t::l2CacheSize` is the same second
  level of one die, in bytes: HIP gives no third level. A node is
  matched to a HIP device by its PCI address.
- Known wrong readings for one family of AMD devices with several
  dies: Linux 6.5 and 6.6 list 8 MiB and no third level; Linux 6.7
  lists the second level already multiplied by the number of dies; the
  driver packages of ROCm 5.7 to 6.1 do the same. Before Linux 5.14 no
  second level is listed for any device. A container can be denied
  these files. This is why the batch of 11.3 has a floor of 4 GiB and
  why the preset can give a size.

### 12.2 Nothing is left in the dark

- **[D44]** Every run records all that can be read of the hardware, of
  its state, of the software and of the build. A value that cannot be
  read is recorded as unknown, never left out and never guessed.
- **[D44]** A value that can only be read with administrator rights is
  not asked for.

The list below is the floor, not the ceiling. It is the one list:
section 13 cites it.

- **Processor.** Model, stepping and microcode; sockets, cores, threads
  and their kinds; caches; memory nodes; allowed cores; frequency
  limits, governor and its driver, boost. Around each visit: the
  frequencies of the cores used, the load of the machine, the
  temperatures and the throttling counters.
- **Memory.** Total, available, the limit of the control groups, huge
  pages and their policy, swap.
- **Card.** Name, architecture, an identity that survives a reboot
  (UUID or PCI address), memory, multiprocessors, the threads that one
  can hold, warp size, limits, caches; driver and firmware; power
  limit, modes, whether it drives a display, other programs on it.
  Around each visit: its clocks, its performance state, its
  temperature, its power, its memory in use and its throttling reasons.
- **System.** Kernel, distribution, C library, boot options that touch
  the cores, mitigations, container or virtual machine, job of the
  scheduler.
- **Software.** Path and full version of each compiler and linker, of
  the binary tools, of the C++ library, of the OpenMP library, of the
  CUDA and ROCm toolkits and runtimes, of CMake and of Python. The
  packages of the environment with their versions, when a package
  manager gives them. The environment variables of a closed list,
  those that can change a build or a run: never the whole environment,
  which can hold a secret.
- **Build of each cell.** The whole command lines, the compile time,
  the peak memory, the size and the hash of the code, the functions
  left out of line; on a card the registers, the stack frame and the
  spills; whether fixed addresses were applied; the launch bound; the
  size of the local arrays of a Dynamic cell; the warnings.
- **Library and harness.** Commit of the repository, clean tree or not,
  version of the harness and of the schema of the records, the request
  as it was sent, and every setting with its value, the defaults too.
- **Run.** Dates of start and end, binding of the threads, sizes of the
  batch and of the blocks, the occupancy of the device by the cell,
  number of processes, seed of the order, the copy of the executable
  that ran, the memory that the helper process held.

## 13. Records

### 13.1 The files

- **[N71]** The records are written in `benchmarks/results/`, which Git
  ignores. They exist on the machine that ran and are never pushed.
- Each run has a folder of its own there, named after the run. The
  name of a run is given by the one who drives, or made by the driver
  from the date and a random suffix. No two runs share a name.
- **[N70, D31]** The records are CSV files of two kinds: one row per
  visit, and one row per sample. A sample names its visit.
- **[N70, W]** Beside them, in the folder of the run: the context,
  written once by each job (the machine, the software, the request
  and every setting, section 12), and one row per cell for what its
  build gave. That row is first written by the command `build`, in the
  build tree, beside the files of the cell, also when the build failed.
  `run` copies the rows of its cells into its folder.
- The driver is the only writer of these files. A cell process hands
  its rows to the driver, which appends them. Each job of a run (5.7)
  has its own driver and its own pair of files, so no file has two
  writers.
- Every file states the version of its schema.
- **[N70, W]** Each row names its run and its job. A run that is not
  cut has one job. The job tells rows apart; it is no part of what is
  measured.
- **[W]** No column is ever empty. Four words stand for a value that
  is not there: `unknown`, the value could not be read, or nothing
  reads it yet [D44]; `not_applicable`, the column has no meaning for
  this row; `not_checked`, the check did not read this pass (section
  8); `none`, a list with nothing in it, such as the marks, or an
  option that is not set, such as a time limit.
- In the row of a visit that was not measured, whatever its status,
  every column that only a measured visit gives holds
  `not_applicable`.
- Numbers are written so that reading them back gives the same bits.

### 13.2 A row of the visits

At least these columns. The names are **[free]**.

- **Key.** Run, job, round, rank of the visit in the round, cell name,
  target, build of the cell, hash of the code. The rank is the place
  of the visit in the order of its round: the cells as the shuffle
  puts them, and for each cell its visits in the order of the request.
  It is known from the seed before the round starts, so `resume` and
  the rows written ahead (13.4) use the same one.
- **Run-time values, as asked.** Set: kind, parameters, seed. Threads,
  or block size and device. Batch. A value left to its default holds
  `default` (6.1).
- **Run-time values, as obtained.** Threads, block size. Batch:
  systems, bytes, stride, and how it was sized (read, given, reduced).
  Size K of the table.
- **What happened.** Status and marks (13.5). Warm-up: passes, time,
  and whether it ended on its cap. Samples asked and taken. Time
  limit, if any. Dates of start and end, and the duration of the whole
  visit. The copy of the executable. On CPU the control time that
  closed the visit.
- **Times.** Per system: mean, median, smallest and largest sample.
  Systems per second. On CPU with several threads, two times per
  system: of a thread, and of the machine (9.1).
- **Check.** Smallest, median, mean and worst backward error; systems
  checked; solutions that are not finite; the counters of section 8;
  for a prescribed set the shares asked and counted; for a baseline
  the values that differ; with several threads on CPU, the values that
  differ from those of the first thread.
- **State, before and after the samples.** Section 12.2: frequencies,
  clocks, performance state, temperature, power, memory in use, and on
  GPU whether the device drives a display.
- **On GPU.** Registers per thread, stack frame, occupancy O, fill W,
  size of a wave, whole waves of a launch, resident blocks and threads
  per multiprocessor, the bytes of the stacks of the resident threads
  and the last cache of the device, the size set for the stacks,
  shared memory per block, memory of the device before the process
  touched it, after its first launch and at its end, the memory that
  the helper process held, launch bound.
- **On CPU.** Kind of the cores, binding, whether the batch of a thread
  fits its caches [N58], the bytes of the batch on huge pages, the
  stride of SoA.
- **Knobs.** The values of the stability knobs [N9], and every axis of
  the cell in a column of its own, so that a reader filters without
  parsing the name.

### 13.3 A row of the samples

Run, job, round, rank of the visit, rank of the sample, rank of its
table, and the idle time before the sample. On GPU: the time between
the events, and the host time. On CPU: median, mean and extremes over
the threads, and the slowest thread. The figures of the check for
this pass (section 8).

### 13.4 A run that stops, and `resume`

- The command `run` always makes a new run. The command `resume`
  takes the name of a run, and of a job where the run was cut into
  jobs (5.7), and goes on with it: it does the visits that have no
  row, in the folder of that run, with its seed and its settings. It
  goes on in the round that was interrupted, with a new copy of the
  executable; the row names the copy that ran.
- **[N69]** The rows of a visit are appended as soon as it ends: its
  samples first, then its row.
- **[D30]** A visit that is absent from the file did not happen and is
  done again. A crash loses the visit in progress and nothing else.
  When it starts, `resume` removes a last line that was cut and the
  samples of a visit that has no row.
- A cell process that `resume` starts again still allocates for the
  largest visit of its cell (9.1), then runs the visits that are
  missing.
- **[D30]** A run never mixes two builds: `resume` goes on only with
  the builds that the run recorded. A cell whose build changed is
  refused there, with its reason. **[W]** Its missing visits get no
  row: a later `resume` with the recorded build does them.
- A cell process that ends abnormally is started once more, for the
  visits that have no row. After a second failure the visit in
  progress gets that status, with the signal or the exit code, and a
  new process does the visits that follow it, under the same rule. The
  cell is started again in the next rounds.
- After a safety stop [D53] the visit in progress gets the status of
  the stop. Every other visit of the cell that has no row yet, in this
  round and in the next ones, gets a row at once, with the status "not
  run after a safety stop". `resume` then starts none of them.

### 13.5 Statuses and marks

- **[N18]** Every cell that a request names has a status, and so has
  every visit.
- The statuses and the marks are closed lists, written in one place. A
  new value is added to the list, never invented in the code.
- Status of a cell: built; over the compile limit; failed to compile;
  refused by the check of the link (5.4); refused by `resume`, since
  its build changed **[W]**; not valid in the space;
  stood for by another cell, which it names.
- Status of a visit: measured; cut by the time limit, with the samples
  kept; not launched, with its reason (the block size cannot be
  launched, the cell does not fit the memory or the shared memory, the
  threads asked were not obtained); not served, with its reason (a set
  that does not serve this cell); the process ended abnormally;
  the process was stopped by the safety stop [D53]; not run after a
  safety stop of its cell; not run, since the cell was not built; not
  run, since another cell of its hash was measured, which it names
  **[D18, W]**.
- Marks, several can apply: batch reduced; warm-up ended on its cap;
  table above a quarter of the cache; fixed addresses refused; display
  active on the device [D50]; no helper process could hold memory; the
  result of a baseline differs [D56]; the results of the threads
  differ.
- **[D26]** There is no status for a result of the check: the check
  gives figures, not a verdict.

### 13.6 Merging and reading

- **[N72, W]** Records merge across the jobs of a run, build trees and
  machines, by the names of their columns, for one major version of
  the schema. There is no state outside a row, its run, its job and
  its build.
- **[N73]** The whole measured space is kept. A tuning strategy is then
  evaluated offline against it, without running anything again.
- **[N85]** Two versions of the library are compared from two sets of
  records joined on the cell name, and split by placement, by batch
  layout, by matrix layout and by target: each axis has its column
  for that. An option of the build tree names
  the directory of the library to measure (5.3). A knob that one
  version does not have takes there the value that the declaration
  states for older versions. Section 5.3 says which versions can be
  measured.
- **[N86]** The autotuner reads the measurements with their noise, so
  that the cost of a choice against the best one is computed.

## 14. Requests, queries and reading

### 14.1 A request

- **[D32]** The cells of a request can be a plain list of names. This
  is the form that an AI writes when it explores.
- A request is a JSON file. It holds:
  - its target: `cpu_one_thread`, `cpu_every_core`, `cuda` or `hip`
    [D4]. A request has one target. One that gives a number of threads
    has `cpu_every_core`: the number is then in the key, in place of
    `default`;
  - the cells: a list of names, or parts. A part lists values for each
    axis and stands for their product; `"*"` stands for every value of
    the default sweep of an axis (4.1); an `exclude` list removes from
    the product the cells that match all its values. The cells of a
    request are the union of its names and of its parts. This is the
    matrix of Spack environments and of GitHub Actions, the form that
    the design recommends;
  - the run-time values: sets, threads, block sizes, batch. Each one
    is a value or a list, and the visits of a cell are the product of
    the lists;
  - the settings of the protocol that differ from their defaults
    (section 15).
- In a part, a knob left out takes the default of the library, which
  the declaration holds (4.1), and a launch bound left out is the
  default of 11.6. The second solver of a sequence and a knob of its
  second configuration, left out, take the value of the first **[W]**.
  Any other axis left out is an error, unless the other values fix it:
  the number of right-hand sides of `solve_inplace`, the batch layout
  of local operands.
- A product can hold points that are not cells: shared memory on CPU, a
  canonical case with more columns than N. They are dropped, and the
  driver says how many. **[W]** Where the place of an operand is `"*"`,
  the product keeps the forms of the default sweep only (4.2). A name
  given alone that is not a cell gets the status "not valid in the
  space" (13.5): the driver says so before it builds, goes on with the
  other cells, and ends with an exit code of its own.
- **[D55]** A request that names no set gets `uniform`.
- **[D52]** `aosoa_warp` in a request is resolved by the driver to the
  width of the device, a number.
- **[D18]** A request can ask for one measurement per hash. The cells
  of one hash are then all built, one is measured where 4.5 allows it,
  and the rows of the others name it.

An example, one cell with its default protocol:

```json
{
  "target": "cpu_one_thread",
  "cells": [
    "tiled_lupp/static/solve_inplace/dimension_12/double/right_hand_sides_1/pass_width_any/tile_size_4/schedule_right_looking/row_interchange_logical/pivot_search_in_column_deferred/relative_pivot_threshold_1/unroll_loops_forced/inline_functions_compiler_choice/runtime_indices_tested/layout_row_major/matrix_local/right_hand_side_local/pivots_local/batch_layout_any"
  ]
}
```

Another request, with a part, two sets and five rounds:

```json
{
  "target": "cuda",
  "parts": [
    {
      "family": "tiled_lupp", "solver": "static",
      "case": "solve_inplace", "dimension": [8, 12, 16],
      "precision": "*", "tile_size": [4, "single"],
      "matrix": "local", "right_hand_side": "local", "pivots": "local"
    }
  ],
  "sets": ["uniform", "prescribed(0.25, 1, 0, 1)"],
  "rounds": 5
}
```

The spelling of the keys is **[free]**; the content is not.

### 14.2 Queries

- **[D32]** Queries on the space need no build. The driver answers
  from the declaration alone, for a target that the query names. A
  default AoSoA width on a GPU also needs the warp size: the preset
  gives it, or the program of the core that runs the probe alone
  (12.1). The queries:
  - is this name a valid cell;
  - which cell stands for it (4.5);
  - which cells does this request name, and how many;
  - which of them are built, and which are measured, in a given tree.
- The declaration also gives, for a cell, the C++ spelling of each
  solver and of each configuration that it uses, so that a reader can
  paste it.

### 14.3 Commands, estimate and guards

- The commands of the driver: write the preset of this machine (5.3);
  list the cells of a request; describe one cell; estimate; build;
  run; resume; show the status of a run; merge records; read (14.4).
  Their names and their options are **[free]**.
- Every command can print its answer in JSON, and ends with an exit
  code from a list written in the guide: the one who drives is a
  program.
- **[D53]** The command that estimates launches nothing. It gives the
  number of cells, the time of the build and the time of the
  measurements, from the records already there for near cells, and
  from a rough model where there are none. It says which of the two it
  used. Above one hour of machine time, the AI that drives shows the
  estimate to the author and waits for his go.
- A cap on the number of cells of one request stops a mistake (section
  15). A request can raise it.
- **[N51]** The preset of a machine gives the architecture flags of its
  CPU and of its devices, and the sizes that cannot be read on the
  build host: caches, warp size (5.3).
- `benchmarks/README.md` is the guide of the one who drives: the
  commands, the format of a request, the columns, the exit codes, and
  what a default run can and cannot tell (14.4).

### 14.4 Reading the records

- **[N6, D7]** A small reader comes with the harness, in
  `benchmarks/tools/`. It concludes nothing: it computes.
- **[D46]** Its statistic for one cell and one set of run-time values:
  - on tables: for each table the median over the rounds, then the
    mean over the tables;
  - on a batch: the median of the passes of each round, then the
    median over the rounds;
  - never the mean over the rounds, and never the minimum;
  - the spread over the rounds is always shown beside.
- It also joins two cells table by table when their systems are the
  same, for a comparison on the same systems. Otherwise it compares
  their means and says so. It joins records on the cell name.
- **[N40]** Two cells are compared inside one run. The reader says so
  when it joins two runs: between two runs, with the other cores
  loaded, the ratio of two CPU configurations moved by 0.6 to 1.3 % in
  median and by 9 to 45 % at the 99th percentile (section 18.6). Two
  targets, or two host compilers, are always two runs: the reader says
  so there too.
- A round where the visit was not measured is left out whole, and the
  reader says how many rounds it used. A table that one of the other
  rounds lacks, after a time limit, is left out too, and the reader
  says how many tables it used.
- The reader says so when the values obtained (6.1) differ between two
  rounds of one visit.
- What a default run can tell: a time per cell, protected against one
  bad draw of the place of the code or of the memory, with its spread
  over three rounds. What it cannot tell: a gap of a few percent
  between two cells. Before a choice on such a gap: five rounds,
  twins, two sets, and a look at the state of the machine in the rows.
- The spread of the 32 samples of a visit on tables is not a noise:
  each sample solves other systems (9.2).
- A limit on GPU: with the display off, an interruption of about 1 ms
  still falls about every 100 ms on one card. The median of three
  rounds drops it from short launches and keeps it in launches above
  100 ms. Two cells whose launches differ much in length can then be
  off by 1 % (section 18.7).

## 15. Table of the settings

Every value is recorded with each run, the defaults too. Four kinds:

- locked: a rule. Changing one is the author's;
- of the declaration of the space: a part of the identity of the
  cells. A change makes other cells;
- of a machine or of a build tree: set by a preset or at the
  configuration;
- of a request.

In the tables 15.3 and 15.4, the defaults without a mark N or D are the
writer's, and so is the part that a row gives to W beside such a mark:
change them when a measurement says so, and say so in your report. Ask
before you change a value of the first two tables (0.3).

### 15.1 Locked

| What | Value | From |
|---|---|---|
| optimisation level | `-O3` | N44 |
| fixed addresses for the compilers | on, where the system allows | D41 |
| contraction in the generators and in the support unit | off | D25, W |
| reference clock on GPU | the events of the runtime | D33 |
| process | one per cell and per round, with all its visits | D45 |
| table | the most systems within 1 MiB, a power of two, 256 at least | N93 |
| time of a cell on tables | the whole cell; the baseline beside, never subtracted | D27, D51 |
| check | figures, no verdict, no threshold | D26 |
| OpenMP affinity variables | refused | D38 |

### 15.2 The declaration of the space

| What | Value | From |
|---|---|---|
| dimensions | 1 to 32; optional list 36 to 128 | N7 |
| tile sizes | 3, 4, 5, 6, and a single tile up to N = 20 | N97, D20 |
| right-hand sides | 2 to 6; also 1 for the two stages | N13 |
| pass widths | 0 to 6 | D40 |
| relative thresholds of the pivots | 1, 0.1, 0.01 | D60 |
| the three other stability knobs | their defaults | D62 |
| solver of the substitutions of a sequence | that of the factorization | D65 |
| AoSoA widths on CPU | 4, 8, 16, 32; on request another power of two up to 256 | N11, D62; the rule of the other widths W |
| AoSoA width on GPU | the warp size of the device, or a power of two up to 256 that the request gives | D22, D52, W |
| local arrays of a Dynamic cell | 32 per side up to N = 32, 128 up to N = 128, then the next power of two; 6 columns for several right-hand sides, then the next power of two | W |

### 15.3 A machine or a build tree

| What | Default | From |
|---|---|---|
| host compiler, GPU backends | those of the preset | N30, D16 |
| families | `tiled_lupp`; the build command can give another list | D11; the default W |
| architecture flags | those of the preset; a build needs one | N51 |
| directory of the library | the repository that holds the harness | N85 |
| compile limit of a unit | 180 s of processor time, 4 GiB; a request can give others (5.5) | N80; the two values W |
| compilations at once in a build | the allowed cores, fewer when the memory asks | N49 |
| lock file of the timings | `/var/tmp/tdls_benchmarks.lock`, a fixed path that does not follow `TMPDIR`: one path for the machine, on a disk of the node | W |
| sizes that cannot be read | none; a preset gives them | N51 |
| helper process on GPU | a list of amounts, one per round, taken again from its start when the rounds outnumber it: 0, 1 GiB, 3 GiB. A request can give another list. To be set from a first run | D46: nothing first, then two amounts far apart; the amounts and their repetition W |

### 15.4 A request

| What | Default | From |
|---|---|---|
| target | none: a request names it | D4 |
| sets | `uniform` | D55 |
| seed of a set | 1 | W |
| seed of the shuffle | drawn by the driver for each job of a run, and recorded | N40: the shuffle; its seed W |
| rounds | 3 | D46 |
| samples of a visit on tables, per round | 32 | N95, D48 |
| passes of a visit on a batch, per round | 5 | D48 |
| time limit of a visit | none | D42 |
| safety stop of a cell process | 1 hour; can be turned off | D53 |
| estimate above which the author is asked | 1 hour of machine time | D53 |
| end of the CPU warm-up | 9.2; cap 3 s | N36: a stable control time; how it is read and the cap W |
| end of the GPU warm-up | 9.2, with 300 ms of load at least; cap 3 s, tried after the rule of the end, two launches at least | N36: a stable control time; how it is read, the load and the cap W |
| baselines | on: the baseline of each cell, each one once; can be turned off | D51: beside the cell; on by default W |
| twins | none | D7 |
| one measurement per hash | off | D18 |
| systems checked | a table at each sample, a batch once, every system | D26; a batch once W |
| threads on CPU | 1, or every allowed physical core, by the target | D4 |
| kind of cores | the one of highest capacity | N57: one kind; which one W |
| batch of a CPU thread | 16 times its reach; 256 MiB when unread | N34 |
| huge pages asked for the batch | on | W |
| window of a CPU thread | a quarter of its share of the second-level cache; 256 KiB when unread | N94 |
| batch on GPU | whole waves, 16 times the last cache, 4 GiB at least | N35 |
| block size on GPU | the smallest that maximises O + W | N35 |
| launch of a cell on tables, GPU | the size of the batch | D34, D49 |
| launch bound | `(256, 1)` | D36, D47 |
| device | the first of the visible set | N60: the visible set; the first W |
| cap on the cells of a request | 10 000 | W |

## 16. Order of work

This order follows the one of the design, with the four targets from
the start [D4]. The first two steps test the design before anything is
built in number.

After each step, report to the author: what was built, what passed,
what was awkward, and your questions. Do not go to the next step with
an open question on a rule marked N or D.

A test or a tool grows with the steps: at each step it covers the
cells that exist then. The estimate, the reader, the self-test of the
equalities and the smoke subset start small and are extended at steps
3 to 5. A step never waits for a cell of a later step.

### Step 1. One CPU cell through the whole chain

- One cell name: `solve_inplace` of the Static solver, local operands,
  the `uniform` set. It is the first example of 14.1. Two requests
  hold it, one for each CPU target. Both turn the baselines off: the
  first baseline cell comes at step 2.
- The whole chain: query, estimate, generation, build, run with one
  thread and with every core, check, records, reading the records
  back.
- Two build trees: GCC and Clang.
- What this step must already have, each in its smallest form:
  - the preset of each of the two compilers, and the command that
    writes it, for a CPU;
  - the declaration of the space with every axis, able to name and to
    check the cells of steps 1 and 2;
  - the probe for what sizes a visit: allowed cores, caches, memory.
    A column that nothing reads yet holds `unknown`;
  - the two record files, the context and the build row, with their
    final keys;
  - the commands `run` and `resume`;
  - an estimate that counts the cells and says `unknown` where it has
    no record, and a reader that gives the statistic of 14.4 for one
    cell;
  - the size of the window, from the probe. The table has the fixed
    size of 7.3.
- The chain, in order, for this cell:
  1. CMake configures the tree, builds the core and writes the
     toolchain file.
  2. The query says that the name is a cell.
  3. The driver writes two small files: the timed unit under the path
     of the name, the support unit under the path of its own values
     (6.5). It compiles them under fixed
     addresses, links them with the core, checks the link, takes the
     hash and writes the build row.
  4. `run` makes three rounds. In each one it copies the executable
     and starts it. The process reads the machine, allocates, makes
     the tables, warms up by the long form, takes 32 samples, checks,
     and hands its rows.
  5. The reader gives the time per system and its spread over the
     rounds.
- Self-tests that plant a fault and see it:
  - a wrong solution shows in the worst backward error;
  - a cell that stores nothing shows as solutions that are not finite;
  - a function shared by the timed unit and the support unit is caught
    after the link;
  - a name that is not in the space is refused by the query;
  - a driver that is killed in a visit: `resume` does that visit
    again, and no other one. A cell process that is killed once is
    started again by the driver;
  - an OpenMP affinity variable makes the harness refuse to run;
  - an edit of a case header rebuilds the cell.
- Measure here what the support unit costs to compile (6.5).
- Try here the short form of the CPU warm-up, with one thread and with
  every core: it was computed on traces and never run (section 18.6).
  Until it holds, use the long form.
- It passes when: no column of the records is empty (13.1); the same
  request sent again rebuilds nothing; the name of the cell read in
  the records is the name that was asked.

### Step 2. The cells that stress the interface, and the two GPU backends

- On CPU, about fifteen cells, one of each hard kind: a substitution
  that needs factors made in advance, `factorize`,
  `forward_inplace_multirhs`, `backward_inplace_multirhs`,
  `substitute_canonical`, `substitute_canonical_multirhs`, a sequence
  with one configuration and one with two, several right-hand sides, a
  batch placement and the local one, AoS, SoA and AoSoA, a Dynamic
  cell, a baseline cell, a twin.
- On each GPU backend, two cells: one on tables, with an operand in
  shared memory and one local; one with every operand in the batch.
  With them comes what is specific to a device: the fresh process, the
  events, the launch bound, the occupancy rule, the table, shared
  memory, the stacks, the state of the device, the helper process,
  the preset command for a device, and the program that runs the
  probe alone.
- From this step the baselines are on, on CPU and on each GPU
  backend.
- `WORKSTATION.md` (0.1) says which toolchains and which devices the
  machine has. If a backend has no device there, tell the author before
  this step.
- The declaration names and checks, before the names are frozen, the
  forms of 6.1 that are built later: the third sequence, a second
  solver, the three stability knobs on request, the placements on
  request (4.2), `long double`.
- One mock cell of each other family, compiled against
  `core/cell.hpp` and not measured: a group of threads on one system,
  and a system with a shape of four integers.
- The size of a batch on CPU and on a device, from the probe (10.2,
  11.3).
- The columns of a prescribed set are in the records from this step.
  On another set they hold `not_applicable`.
- A second request that adds a few cells to the same tree. It must show
  that no old cell was rebuilt. A second `run` of the first request
  must give a second run beside the first.
- It passes when: the hash of a twin is the hash of its cell; the
  baseline passes its check bit for bit, and a baseline whose sums
  leave out one loaded element does not; the bits of the set are the
  same in the two build trees.
- Then stop and report on the interface: `core/cell.hpp`, the
  functions of the support unit, the names, the columns. The author
  answers, the interface is corrected once, and it is frozen: from
  there a change of it is the author's.

### Step 3. The space and the driver

- The declaration of the whole space of TiledLUpp, with the equalities
  and the queries. The self-test that builds both sides of each
  declared equality (4.5).
- Parts and exclusions in a request, the count, the cap and the
  estimate.
- The compile limits, every status, the jobs of a run for the
  scheduler of a cluster.
- The reader (14.4) and the guide `benchmarks/README.md`. The guide is
  tried by a fresh session on ten cells before step 4.
- The smoke subset in the CI.
- **[D55]** The generator of the prescribed family, with its shares
  checked by the counters on CPU.

### Step 4. Every placement, on every backend

- The 7 forms on CPU and the 43 forms on each GPU backend.
- The probe in full, a preset for a machine that is not the build
  host, and everything of section 12.2.
- The same sizes as before on every device and with a preset, and the
  reductions when the memory is short.
- The visits on tables that have an operand in the batch (7.3).

### Step 5. Every case and both solvers

- The 14 entry points and the three sequences, with their preparation.
  The sequences come under one configuration and under two.
- The three stability knobs, the placements (4.2) and `long double`,
  on request, and a second solver in a sequence once the Dynamic solver
  is there.
- The Dynamic solver.
- The other synthetic kinds.

### Step 6. The first requests

- Only on the word of the author: the first requests of an AI that
  explores, on the workstation, then on the clusters.
- On each new machine, first a request of 20 cells with ten rounds: it
  shows the spread of that machine. On GPU this request gives its own
  list of ten amounts for the helper process, and the default list is
  set from what it shows.

### Tests

- The self-tests live in `benchmarks/tests/`. They are registered with
  CTest and run with the tests of the library when the harness is on.
- Two kinds, told apart by a label:
  - tests that need no quiet machine and no device: the declaration,
    the names, the generated files, the rebuild rule, the hashes of
    the declared equalities and of the twins, the format of the
    records, `resume`, the bits of a set, and the planted faults of
    step 1. They run in the CI, on CPU with GCC and with Clang;
  - tests that need a device or a machine at rest: the GPU cells, the
    baseline on each device, the clocks. They are run by hand, on a
    machine that has the device.
- **[N84]** The smoke subset is small enough for the CI. It guards the
  harness against rot and measures no performance. Its content, once
  step 5 is done: one CPU cell per case and per form of 4.2 at one
  small dimension, a baseline, a twin, a cell over a compile limit set
  very low, a name that is not in the space, and a pair of equal
  cells.
- **[N52]** One job of the CI builds the core and one cell with the
  oldest compilers that the library supports.

## 17. Later, and out of scope

Later, each on the word of the author:

- **The law harness [N91, D28, D55].** It runs the solver inside a
  kernel of constitutive law, as MFront generates it: the kernel reads
  its state in memory, builds its operands and solves, and nothing is
  isolated. It holds several laws: a simple one, a moderate one and a
  really complicated one. Its inputs are the variables of MFront, its
  outputs the stress and the tangent operator. Its check is the
  convergence of Newton, and the number of Newton iterations is
  recorded. It is specified apart. The ready-made behaviours of
  MFront are listed in `benchmarks/MFRONT_BEHAVIOURS.md`, with the
  size of their linear systems and what was measured on them. The
  `TDLS` solver of MFront, on the `master` branch of TFEL, has an
  option for every knob but `layout`, and one configuration for the
  whole behaviour. Whether the default launch bound holds there is
  decided with it.
- **Warning for the law harness: the slowest states drag the time.**
  The time of a law over a set of states follows its slowest states,
  those where Newton iterates the most. On a GPU, a launch lasts as
  long as its slowest threads. Seen on one law of the inventory
  (`C1095`; `agents/pivot-study/compare/c1095/out/show.txt`), on the
  RTX 5080 in `float`, over 365 states and 12 settings of the solver:
  the median state takes 2.3 to 3.6 ms alone and the slowest 34 to
  137 ms. One state makes up to half of the time of the set, and ten
  make half to three quarters of it. Which states are slow changes
  with the setting. A ratio between two settings can then be the
  effect of a few states, and not a cost of the code. No answer is
  given here. It must be kept in mind when the law harness is
  specified, and wherever the work of a timed case depends on its
  data.
- **A layer of the autotuner by registers.** Said by the author, not a
  decision of this harness: the autotuner could be told whether the
  calling kernel uses few, some or many registers. The pure LU harness
  measures with every register free, and each GPU row records the
  registers per thread. The data of such a layer come from the law
  harness.
- **Captured and stored sets [N22 to N24].** The format of a stored set
  and its hosting are open. The design recommends the `.npy` format of
  NumPy, read in C++ by a short header parser. Candidate sources, none
  examined: the behaviours of the TFEL tests and of MFrontGallery, run
  by MTest; the cases of `mfem-mgis-examples` and of `mm-opera-hpc`;
  NEML, NEML2, ExaCMech, DAMASK; for larger dimensions, the Jacobians
  of chemical kinetics.
- **CooperativeLUpp and ArrowheadLUpp [N1, D11].** They use the same
  cell interface. Their spaces are declared when their turn comes. The
  streamed entry points of ArrowheadLUpp have no form without the
  counter [D12].
- **The autotuner, issue #7 [N86].** Which axes it takes as given and
  which it chooses is decided with it. The harness measures on any set
  that it is given; which set decides for the autotuner is left to #7.
- **Another solver, compared as a family of its own [N4].**
- **Timings on server cards**, NVIDIA and AMD: they wait for a cluster.
- **A second figure for a cell on tables [D51]**: the cost of one more
  solve in a thread that keeps its operands. It was tried and set
  aside (section 18.6).

Open on purpose: the author leaves it to the session that builds the
harness (2026-12-31).

- **The default values of the difficult sets [D63].** Which condition
  numbers, which pathological matrices, which ratios of the scales
  (7.1).

Open on the side of the writer, with no decision asked:

- On CPU the code may also run at another speed by its shift of a few
  bytes inside its file, which a fresh copy keeps. It was seen on a
  loaded machine and not separated from the place of the pages. A
  short trial would say whether each round should also link with
  another padding.
- With one compiler, fresh copies of one executable differed more
  than with the other (section 18.6). Three rounds may be few there.
- The search for wrong code of the compilers (section 18.3) was made
  under `InTile` with a relative threshold of 0.1. It is to be repeated
  with the present defaults of these two knobs.

Not harness work: ideas for the library itself, such as an exchange of
rows by selects.

Never, by the rules above:

- no verdict, no threshold, no choice made by the harness [D7, D26];
- no value written per architecture [D8];
- no root, no lock of the clocks of a device [N62];
- no MPI in the runner [N67];
- no other programming model [N27], no benchmark library;
- no code of one GPU architecture run on another (0.4).

## 18. Evidence

Facts that explain the rules. They bind nobody: a new measurement
replaces them.

- Every timing comes from one workstation: Ryzen 7 9800X3D, RTX 5080,
  GCC 15.3, Clang 22.1.8, nvcc 13.0.88, hipcc of ROCm 10.1, unless a
  line says otherwise. Dates are in December 2026.
- No server card was timed, NVIDIA or AMD, and no second processor.
  With HIP, programs ran on the RTX 5080 and on an integrated AMD GPU
  only. The author does not hold that integrated GPU for reliable.
- Every GPU timing was taken while the card drove a display, unless
  its line says "display off". With an active display, launches above
  about 2 ms read 4 to 14 % too long and shorter ones do not (18.7).
  The large gaps below hold. A gap under about 15 % between two GPU
  cells is then not established: the first requests of the harness
  will say.
- Unless a line says otherwise, these figures come from versions of the
  library that searched the pivot as `InTile` does, with a
  `relative_pivot_threshold` of 0.1: the default configuration named
  below has these two values.
- "Design" below is the deprecated design. The notes named in brackets
  are in the folder of the preparation, which the author hands with
  this document: `10-dossier/`, `20-measurements/`, `30-audits/`,
  `81-outlier-question/`, `agents/pivot-study/`. They are not in the
  repository.
- A line with "computed" was derived and not measured.

### 18.1 A cell alone in its unit and in its program

- GCC decides what to inline with budgets on the size of the whole
  unit. The same cell among 48 others runs 1.14 to 1.19 times slower
  than alone, for three configurations of four; the gap is a difference
  of code, the same in three runs (GCC 13.3, N = 12, `double`; design,
  3.5). Clang 20 gives the same code in the four units.
- On CPU the linker keeps one copy of a function that two units leave
  out of line. Two cells of one solver shared their 6 functions with
  Clang 22; with GCC 15, 13 cells of 64 held 1 or 2 such functions
  (`10-dossier/cell-interface.md`, 3.3). On the devices nothing is
  shared: 273 cells of 273 keep their bytes in one executable. There
  the reason for one process per cell is the state of the device.
- Inside one program, a timed unit and a support unit of the same
  solver: with Clang 22 and `CompilerChoice`, 6 functions of the 7 of
  the timed unit are defined under one name in both. With the
  namespace renamed in the support unit: none, with GCC 15 and
  Clang 22. Tried on one CPU cell, `substitute_inplace`, N = 12,
  `double`; its results were checked with Clang, and with GCC under
  `Forced`. Not run with CUDA or HIP
  (`20-measurements/data/support-unit-isolation.txt`).
- A linker that folds identical functions undoes the rename, and a
  check on names cannot see it: hence no folding at the link (5.4).
- A link costs 22 ms with a small main, against 1.1 s (GCC) and 2.9 s
  (nvcc) for the compilation of the cell. The executables are 29 kB
  and 130 kB. Not measured with a whole core, hipcc or Clang
  (`20-measurements/data/link-one-cell-per-executable.txt`).
- A unit of several cells does not always give the code of the cell
  alone: with hipcc one cell of five has another code when eight cells
  share a unit, in builds of the device code alone. With nvcc 73
  random cells of 73 keep their code by eight
  (`10-dossier/equivalence-census-gpu.md`).
- One measurement per hash [D18]. No timing has checked that two cells
  of one hash give one time. Equal kernels in two programs differed by
  0.4 % in median, 5.7 % at 99 % and 13 % at most, over 1032 pairs.
  The cause is not established: another kernel ran before the timed
  one and was not the same in the two programs
  (`10-dossier/measurement-protocol.md`, G9).

### 18.2 The overload, the strides, the header

- With and without the counter are two codes, in 48 pairs of 48 on CPU
  (`10-dossier/cell-interface-verified.md`, 3.4).
- A stride hidden from the compiler is another code in 32 pairs of 32,
  with up to 3.8 times the instructions with GCC and 1.85 with Clang.
  A literal and a template argument give one code in 32 pairs of 32
  with GCC and 29 with Clang
  (`10-dossier/design-review-verified.md`, 3.4).
- Including the whole library instead of the header of one solver
  costs 0.8 s more per unit with GCC and Clang and 2.7 s more with
  nvcc, and 0.60 GB instead of 0.25. A Static cell compiles in 0.72 s
  with GCC, 0.33 s with Clang and 1.99 s with nvcc on average, on a
  machine under load (`10-dossier/design-proposals.md`, 2.27).

### 18.3 Compiling

- None of 2110 units drawn at random, 70 of them with hipcc, exceeded
  60 s or 2 GB, on a busy machine where a single time is known within
  40 %. The heaviest took 1.6 GB and 52 s, under hipcc: `factorize`
  then several canonical columns at once, N = 32 in `double`, tiles of
  4. A single tile at N = 20 takes 34.6 s with nvcc. GCC at N = 64 on
  a single tile passed 4.7 GB in 7 s. Hence a limit in processor time
  with a margin (`10-dossier/campaign-cost-model.md`).
- Computed: the build of one case of the Static solver, N = 1 to 32,
  is 12.5 core-hours with GCC, 5.7 with Clang and 263 with nvcc (same
  note). It was counted before `pivot_search` and
  `relative_pivot_threshold` were swept: a case that factorizes now has
  nine times these cells.
- A first harness was written in August 2026, for CUDA and
  `solve_inplace` only. It had 5832 units, with a median compile time
  of 2.5 s under nvcc. 72 cells exceeded a limit of 300 s. A change in
  one header shared by every cell forced a rebuild of 2 h 30 to 3 h,
  which a shutdown interrupted. A few cells ran 12 to 29 s per sample
  (design, 6).
- One `Physical` cell on a single tile at N = 32 took 39.8 s with
  GCC 13.3 and 1.27 s with Clang 20.1 (design, 3.9).
- Fixed addresses. For the card of the workstation nvcc gave one code
  in every build tried, with random and with fixed addresses. hipcc
  gave one code in 24 builds of 24 for each of 8 units, in builds of
  the device code alone; GCC and Clang gave one object file in 20
  builds of 20 for each of 6 units. A compiler can still give two
  codes for one source: the rule is a guard that costs nothing
  (`20-measurements/nvcc-fixed-addresses.md`).
- On CPU two values of `oot_pivot_threshold` give one hash of the
  instructions alone: the constant lies elsewhere in the object. Hence
  the constants in the hash (`10-dossier/cell-interface-verified.md`,
  3.3).
- With hipcc, a build of the device code alone is not the code of an
  ordinary build: of 21 cells built both ways, not drawn at random,
  none kept its code (`10-dossier/equivalence-census-gpu.md`, 2.2).
  Hence the hash on the object that is linked (5.6).
- Where `inline_functions` and `unroll_loops` both vary, timing once
  per hash would save 57 % of the timings with nvcc and 39 % with
  hipcc, the second in builds of the device code alone
  (`10-dossier/design-proposals.md`, 2.41).
- A defect of Clang. Clang 22.1.8 and 23.1.6 return wrong solutions,
  with success, in two kinds of cells in `double`, built with the
  flags of two recent x86 processors: several tiles of 5 with
  `inline_functions` and `unroll_loops` both `Forced` (21.1.8 is wrong
  there too), and a single tile of 5 unknowns under `Indexed` with the
  matrix in memory (21.1.8 is right there). Clang 15 to 20 and GCC
  15.3 are right. With the default knobs no wrong code was found,
  under `InTile` and a relative threshold of 0.1. The flag
  `-fno-slp-vectorize` gave right results in every case run, and
  times that were faster or equal in every case timed: it is a choice
  for a Clang build tree, to be recorded as any flag. LLVM fixed the
  defect on its main branch on 2026-12-23
  (`30-audits/clang-wrong-results.md`).
- A defect of nvcc. nvcc 13.0.88 compiled 1 kernel of 15 318 with a
  wrong address; 13.1 to 13.3 did not
  (`10-dossier/measurement-protocol.md`).
- When GCC fuses operations in the solver, it accepts some matrices
  that are exactly singular, which the unfused code refuses. Of a
  million singular matrices of small integers, at N = 9 with tiles of
  4 in `double`: 115 at `-O2` and none at `-O3` with the default
  knobs, 470 at `-O3` under `LeftLooking`
  (`30-audits/fix-candidates.md`). The counts of refused systems can
  then differ between two compilers with no fault of the harness.

### 18.4 The knobs

- Inlining. Clang 16 to 20, 22 and 23 leave 5 to 9 functions of the
  Static solver out of line, the entry point included. Over 64 cases,
  forcing the inlining is 1.8 times faster in median and 32 % slower in
  one case. With GCC 12 and 14, forcing changes the time by -25 to
  +27 %, with no rule (design, 3.5).
- `runtime_indices`, single tile on the RTX 5080, N = 4, 6, 8 and 12
  in both precisions: `Indexed` takes 0.92 to 1.45 times the time of
  `Tested`, in geometric means over 56 cases each. The 0.92 is one
  point, `double` at N = 12.
- `runtime_indices`, several tiles on the RTX 5080, substitution from
  stored factors, matrix in the batch and local vectors, `float`,
  N = 12 and 16: under `Logical`, `Indexed` takes 0.60 to 0.72 of the
  time of `Tested`; under `Physical`, 0.98 and 1.03.
- `runtime_indices`, single tile on CPU, factorization and solves,
  uniform systems, default inlining: `Indexed` over `Tested` at
  N = 3, 4, 5, 6, 7, 8 and 12 is 1.09, 1.30, 1.39, 1.11, 1.00, 0.93
  and 0.86 with GCC; 0.70, 1.01, 1.04, 0.95, 1.02, 1.13 and 0.98 with
  Clang. With Clang under `Forced` the ratio goes from 3.23 to 0.99
  (`10-dossier/design-change-log.md`, C44, C45, C48).
- Single tile against tiles of 4, time per system in ns, local
  operands, uniform systems, each side under its faster row
  interchange. Factorization on the RTX 5080 in `float`: 0.079 against
  0.294 at N = 8, 0.386 against 0.800 at N = 12, 8.778 against 1.703
  at N = 16. These are best times of 15 launches with the time of a
  generation in the kernel taken off, which is not sound for a small
  gap: N = 13, at 1.099 against 1.044, is not decided. `solve` on CPU
  with GCC 15.3 in `double`: 92.9 against 76.8 at N = 8, 306 against
  162 at N = 12, where 306 is the mean of two runs 15 % apart
  (`10-dossier/design-change-log.md`, C43).
- Single tile above 16, for `substitute` alone, N = 18 and 20. On CPU
  with GCC and local operands it wins by 17 to 21 % in `float` and by
  5 to 14 % in `double`, and by 34 to 37 % in `float` when no row
  moves. In a batch on CPU it ties or loses with GCC; with Clang and
  `Forced` it still wins at N = 20 in `float`, by 28 to 36 %, and
  loses there in `double`; with Clang and its default inlining it
  loses from N = 12. On the RTX 5080 in `float`, at N = 17 and 18, it
  wins by 20 to 28 % with the systems one after the other, and loses
  with one array per entry. The entry points that factorize lose
  there: 2.2 to 10 times the time of several tiles on CPU
  (`10-dossier/design-proposals.md`, 2.40).
- `relative_pivot_threshold` with the whole column searched, worst
  backward error in `double`, on 72 094 systems of the Newton iterations
  of 561 MFront laws: 3.1e-16 at 1, 6.8e-16 at 0.1 and 5.1e-15 at
  0.01. The search of `InTile` at 0.1 gave 6.2e-10. Tiles of 4, on a
  prototype of the knob (`agents/pivot-study/C/out/screen.txt`).
- Pass width. In the Dynamic solver the widths 0 to 6 are 7 codes for
  3 columns, with GCC and with Clang. In the Static solver the widths
  0, 3, 4 and 6 are one code for 3 columns
  (`10-dossier/design-review-verified.md`, 3.4).
- Dynamic solver. With remote operands its code is the same at every
  dimension (26 cells of 26). With local arrays sized by N the code
  changes with N: GCC in 4 pairs of 12. Each tile size is another code
  (`10-dossier/design-change-log.md`, C34).

### 18.5 Places and layouts

- CPU, N = 12, `double`, 256 systems, GCC 13.3, time per system in ns,
  as AoS, SoA and local arrays: 341, 716 and 353 for the default
  configuration; 246, 1236 and 224 for tiles of 3 (design, 3.2). The
  SoA column also holds the effect of its stride.
- SoA stride on CPU. The cost follows the multiples of 4 KiB, 2 KiB
  and 1 KiB of the stride in bytes: 2 to 14 times more, 3045 against
  246 ns at N = 12; 256 systems more than 4096 still cost 1030 ns. Two
  runs, one thread, `double`
  (`10-dossier/cell-interface-verified.md`, 3.7).
- SoA stride on the RTX 5080. A power of two costs 1.1 % at most. A
  stride that is no multiple of 256 bytes costs up to 27 %: the rows
  of a warp are then not aligned
  (`10-dossier/cell-interface-device-verified.md`).
- No clean timing of the places on a GPU exists yet. The table of the
  design that compared local operands with shared memory included the
  transfers that the harness masks, and one of its rows ran blocks of
  half a warp: it is left out.
- AoSoA on the RTX 5080, matrix and right-hand side in the batch,
  pivots local, three cases with tiles
  of 4 under `Logical`: the widths 32 and 64 are equal within 2 % at
  every block size from 32 to 256 threads. Against the width 32: 8
  costs up to 14 %, 4 up to 46 %, 256 up to 13 %; AoS takes 1.7 to 4.3
  times. Single cells moved by up to 16 % between two passes. The card
  has a warp of 32: the rule "the warp size" on a device with a warp
  of 64 is an extrapolation
  (`20-measurements/aosoa-width-on-gpu.md`).
- Local arrays held in a structure lose the alignment of a plain local
  array. nvcc then stops pairing the accesses to local memory: 260
  loads and 203 stores instead of 166 and 134 at N = 8 in `double`
  with tiles of 4, and up to 12 % more time. With `alignas(16)` the
  counts are those of the plain kernel
  (`10-dossier/cell-interface-device-verified.md`, 3.1).

### 18.6 The batch, the table, the warm-up and the rounds

From the design, 3.5, measured on 2026-12-21, with GCC 14.2 on CPU:

- On CPU with 8 threads, a batch solved in place out of the caches is
  read at 3 GB/s per thread and written back at the same rate, for
  every N from 1 to 16. Out of the caches the time of a small system is
  the time of its loads and stores.
- On GPU, in place in the batch, the cell and its baseline agree within
  1 % at N = 2.
- On GPU, copying the operands to local arrays costs more when they
  come from the batch than from a table that stays in the cache: 1.0
  to 2.0 times in `double`; in `float` 4.2 times at N = 2, 2.8 at
  N = 4, then 1.0 to 1.9 from N = 6 to 32.
- On GPU, the same system for every thread is 15 to 26 % faster from
  N = 4 to 8 than a table: the threads of a warp then follow one path.
  The diversity inside a warp is what counts, and a table keeps it.
- On CPU a system solved again is solved faster than a new one: 5 to
  12 % from N = 8 to 32, 41 % at N = 6, up to 3.2 times at N = 4.
- On CPU a batch solved in place out of the caches costs 1.2 to 2.8
  times the time of a batch in the caches with 8 threads, and the same
  within 2 % with one thread up to N = 16: the cores share the memory.
  In the caches, 8 bound threads give the times of one thread within
  1 %, in median over 48 cells. Two busy hardware threads per core
  cost 56 %.
- On CPU the time per system stops moving when the batch of a thread
  reaches 16 times its reach: within 1.2 % with 8 threads and with 4.
  At 8 times it is still 3 to 6 % below. The factor was set on one
  machine.
- On GPU a launch on a table that the device never read lasts as long
  as the next one, within 0.5 %.
- With one cell per unit, twins ran within 1 % of each other, under
  GCC and under Clang. Another build on the workstation moved the times
  of a program by 30 to 60 % from one minute to the next.
- The mean of 32 tables of 256 systems stays within 0.5 % of the one of
  tables of 4096 (N = 8 to 24). A table of 256 systems costs under 2 %
  against a table within 1 MiB up to N = 64; one of 4096 costs 11 to
  18 % from N = 16.
- On GPU a table in packs of 32 systems costs 5 to 19 % less than a
  table that holds one system after the other, from N = 4 to 16.

The CPU warm-up (`10-dossier/measurement-protocol.md`, one core):

- After a rest of 0.3 s or more a core starts at a low clock, where a
  loop takes 1.27 times longer, for 0.14 to 0.77 s.
- Three readings that agree within 1 % do not prove a settled clock.
  On 32 traces that start low, the rule ends at the low clock 32 times
  with readings of 1 ms, 28 times with 10 ms, 18 times with 100 ms,
  and never with 0.3 s on the 21 traces long enough to tell.
- Computed on the same traces, never run: readings of 10 ms that must
  also agree with a reference end in 30 to 50 ms from a settled clock,
  and wait by themselves from a low one. Every core busy was not
  tried.
- `scaling_cur_freq` read on an idle core gave 2985 MHz for a core
  that runs at 5.1 GHz: a request, not a speed.

The place of the code on CPU, and the rounds:

- Two identical copies of a program ran at 344 ns and at 590 or 852
  ns, each stable on every core, with or without random addresses.
  The cause is the place of the code: its physical pages and its
  alignment. 1 fresh copy of 32 was slow, and 40 placements of 400
  drawn at random. A twin sees it, a repetition does not: a new
  process of the same file keeps its pages
  (`10-dossier/measurement-protocol.md`, C2).
- The same assembly shifted by 0, 16, 32 and 48 bytes: 1.1 % apart in
  median, 7 % at 90 %, 92 % at worst, on a loaded machine.
- On the 400 placements, those of the worst program known, the share
  of results more than 5 % off: one draw 12.5 %; the mean of three
  17.7 %; the median of three 2.9 %;
  the median of five 0.8 %. Hence three rounds and a median, never a
  mean (`81-outlier-question/`, three studies of one brief).
- Fresh copies of one executable differed by 0.4 % in median and 9 %
  at most with GCC, and by 7 % in median and up to 35 % with Clang
  (`20-measurements/repeated-solve-differencing.md`, 5).
- Between two runs 18 minutes apart, with the other cores loaded and
  other systems, the ratio of two CPU configurations moved by 0.6 to
  1.3 % in median and by 9 to 45 % at the 99th percentile
  (`10-dossier/measurement-protocol.md`, 3.3).

Baselines and the rest of a masked transfer:

- With no protection nvcc keeps 4, 8 or 12 loads of 20, 72 and 156.
  A count in the object read 92 loads for 156 executed where a loop
  stayed. A use value by value forbids vector loads on CPU: 38 ns
  against 9 at N = 12
  (`10-dossier/cell-interface-device-verified.md`, 3.3).
- A baseline is not a lower bound of its cell: on the RTX 5080 it is
  slower than the single tile in six lines of seven, and two forms
  with the same loads and stores differ by -34 to +25 %.
- Display off, 16 cases, N = 4 to 16
  (`20-measurements/repeated-solve-differencing.md`). At N = 4 in
  `float` the baseline takes 0.049 ns per system and the cell 0.031.
  The baseline over the cell, for `solve_inplace` and `solve`: in
  `double` 22 % at N = 4, 14 and 15 % at N = 8, 4, 11 and 12 % at
  N = 12, 9 % at N = 16; in `float` 157 % at N = 4, 15, 63 and 65 %
  at N = 8, 14 and 22 % at N = 12, 13 % at N = 16. For `factorize`:
  42 % at N = 8 in `double`, 31 % at N = 12 in `float`. The lowest
  figures are those of the slowest cells. No substitution was timed.
  A thread that solves several times must keep its operands: its
  registers go from 39 to 56, from 147 to 203, from 161 to 253, and
  the cost of one more solve is the one of a heavier kernel, 0.65 to
  1.35 times the plain cell, N = 4 in `float` apart. A clock read in
  the thread gives another value again. On CPU the baseline is 1 to
  11 % of its cell.

### 18.7 On a device

- Launch bound (`20-measurements/launch-bounds-nvidia.md`). 16 cases,
  blocks of 128 threads, local operands from a table, one card.
  `(128, 1)` and `(256, 1)` give one code, never more than 1 % slower
  than no bound, and faster in six cases, all on several tiles: by 6,
  7, 13, 30, 36 and 37 %. The same code read 6 % apart inside one
  pass, so the first two are not established. Most of the 37 % comes
  from the number of resident threads, not from better code. A
  one-argument bound of 128 makes 3 cases of 16 run 11 to 21 times
  slower: the assembler drops the kernel from 255 registers to 40.
  With `(512, 1)` and `(1024, 1)` the registers are capped and the
  large kernels slow down by up to 13 times. Without a bound, 11
  kernels of 12 cannot be launched with blocks of 1024 threads. Not
  tried: operands in the batch, the default block size, another card.
- The same note: the smallest block at the highest occupancy is 32
  threads for 16 kernels of 18 and 64 for the others, so a bound of 256
  did not limit the default block of these kernels.
- On AMD the bound was read, not timed: without one a HIP kernel is
  prepared for blocks of 1024 threads, and a bound raises the registers
  that it may use.
- Resident blocks [D37]. Without a bound one kernel takes 3.70 ns with
  blocks of 128 threads and 2.45 ns with blocks of 384. Under
  `(256, 1)` it stays within 4 % from 128 to 256 threads. The highest
  occupancy is not always the fastest: in `float` at N = 16 with tiles
  of 4 and local operands, three resident blocks per multiprocessor
  beat five by 1.55 to 1.82 times with the same code; with operands in
  global memory, fewer resident threads gained on 7 cells of 20, 1.2
  times at most; with local operands at N = 4, 8 and 12, nothing on 11
  cells (`10-dossier/design-proposals.md`, 2.30).
- A fresh process (`20-measurements/gpu-context-reset-trial.md`;
  display active for the first 13 CUDA holds, off afterwards). Gap
  of a cell to itself in a fresh process, median, 95 % and worst, with
  CUDA: 0.06, 0.53 and 1.3 % for a fresh process again; 0.79, 15 and
  25 % with nothing between two cells, and the gap follows the order
  of the cells. A device reset gives 0.07, 0.52 and 1.2 % with CUDA,
  and cleans nothing with HIP on the integrated AMD device. With HIP
  on that device: 0.24, 0.9 and 2.1 % on seven cells; two others have
  two levels, 14 and 8 % apart, drawn by the process: of 24 new
  processes, 8 took the rarer one. One round cannot see it.
- One process for all the visits of a cell
  (`20-measurements/process-per-visit-trial.md`): 0.07 % in median and
  1.3 % at most against one process per visit, on 7 cells and 720
  visits per arm, under the two rules of D45 (steps 2 and 3 of 9.1).
  CUDA only, 15 visits at most, no Dynamic cell. A buffer that grows
  between two visits moves, and the later visits with it.
- The place of the stacks. The same machine code ran from 14 % faster
  to 31 % slower in another process or an hour later, while all the
  launches of one process agree. The runtime keeps one pool of stacks
  per process, and its place depends on the memory already held on
  the card. It matters when the stacks of the resident threads nearly
  fill the last cache: at risk when their ratio r is between 0.5 and
  1.5. 0 of 61 kernels without a frame moved by more than 1 %. No call
  sets the place: it is sampled by the rounds
  (`10-dossier/measurement-protocol.md`, G1). Memory held by another
  process moved times by -14 to +29 %, and the ratio of two
  configurations by up to 18.5 %. Amounts of 16 or 64 MiB act like
  none; 0, 130 and 1000 MiB missed a cell that 3000 MiB showed.
- The reservation of the stacks, with CUDA: the largest frame launched
  in the process, 1024 bytes at least, times 1536 threads for each of
  the 84 multiprocessors, whatever the kernel. A Dynamic cell with a
  frame of 8832 bytes took 960 MiB more than the 126 MiB that a
  context holds from its creation
  (`10-dossier/cell-interface-device-verified.md`). Lowering the limit
  gave them back in 2.4 ms
  (`20-measurements/gpu-context-reset-trial.md`).
- What runs before a launch. Where another kernel ran just before the
  timed one, equal kernels differed by up to 13 % between two
  programs; with a plain copy before each launch, one program started
  twice gave 0.03 % in median and 1.0 % at most
  (`10-dossier/measurement-protocol.md`, G9).
- The GPU warm-up. On one cell four launches took 7.52 ms, then 8.0 to
  8.1 ms until the end: the card lowers its clock at its power limit,
  after 30 to 38 ms of load. Two equal launches end before it. A
  second step was seen on one cell, `float`, N = 12, single tile, on
  two sets, after a rest of 1.5 s: its launches become 1.3 to 1.4 %
  longer after 150 to 230 ms of load, and stay so; the clocks of the
  memory and of the multiprocessors fall at about that time. A
  warm-up of 300 ms absorbs it. A visit that starts on a rested card
  and one that follows another would otherwise differ by that much
  (`10-dossier/measurement-protocol.md`, P14). The clock that the
  vendor library reports lags by up to half a second.
- Clocks. The host clock reads 4 us above the events: 0.4 % of a
  launch of 1 ms, 0.1 % at 5 ms. With another program on the core of
  the host thread, the host read 6.0 ms for 4.3, and the events stayed
  right (`10-dossier/cell-interface-device-verified.md`, 3.4).
- The length of a launch, display off, 15 cells on tables
  (`20-measurements/launch-length-whole-waves.md`). An empty launch
  costs 1.4 to 2.8 us. The first 4 to 16 waves of a launch are slower
  than the steady rate: an excess of 5 us to 0.92 ms, up to about two
  steady waves, cause not found. One wave alone reads 3 to 117 % too
  long in 14 cells of 15. A launch of 2 ms reads 1.4 to 39 % too long
  in 7 cells of 15. The number of waves is what counts: 64 waves leave
  2.7 % at most, 128 leave 1.2 %, 256 leave 0.6 %. The size of 4 GiB
  is within 0.4 % of the longest launch in 14 cells and within 1.4 %
  in the last, with 24 to 417 waves. No rule that is right costs less:
  one sample of the 15 cells takes about 360 ms at 4 GiB and about
  440 ms with "64 waves and 1 ms" (computed from the raw rows of the
  note, a launch longer than the measured ones counted in proportion).
  Known
  limit: 4 GiB is a size in bytes and gives 24 waves only at N = 32 in
  `double`. These figures are lower quartiles of 30 samples; the
  statistic of 14.4, a median of three rounds then a mean, keeps a
  part of the interruptions of the next line.
- The display, same note. With the display of the card active,
  launches above 2.1 ms read 4 to 14 % too long, 9 to 11 % in median
  above 4 ms; launches under 1.9 ms are not touched. With the display off
  the steps vanish. Inferred cause, not proven: time slices shared
  with the desktop. With the display off an interruption of about
  1 ms still falls about every 100 ms, cause unknown. It hits 5 % of
  the samples of 2 to 10 ms, which then read 10 to 50 % too long, 16 %
  of those of 10 to 30 ms, half of those of 30 to 61 ms, and nearly
  all above 100 ms, which read 1 % too long. Every sample is kept, so
  a reader can set it aside.
- The cost of a run, computed with an older protocol: one Static case,
  one set and one round took about 11 h on the CPU of the workstation.
  On its GPU: 61 h for the cells whose operands are all masked; for
  the placements that mix the batch with a masked operand, 52 h if
  every operand counted in the size of the batch, and about 670 h
  under the rule of 11.3, where the operands in the batch count alone
  (`10-dossier/campaign-cost-model.md`). As in 18.3, a case that
  factorizes now has nine times these cells. The whole default sweep is
  out of reach; the estimate of the driver (14.3) replaces these
  figures.

### 18.8 Systems and their generation

- Entries that are only drawn with the hash have the same bits with
  GCC 15.3, Clang 22, nvcc on the RTX 5080, HIP on the integrated AMD
  GPU and HIP on the RTX 5080 (with nvcc 13.3.73). Arithmetic after
  the draw does not: b = A x from GCC differs from the four others in
  31 to 66 % of the entries at N = 12 and 32, by fused multiply-add.
  With contraction off, GCC, Clang, nvcc and HIP on the AMD GPU agree;
  HIP on the RTX 5080 was not tried that way
  (`20-measurements/generator-bits-and-check-cost.md`).
- Cost on one core, per system, from N = 4 to 32:
  generating a uniform system with the hash 7 to 130 ns; solving 20 to
  1858 ns; the backward error 5 to 566 ns when it is written with
  comparisons, and 27 to 1836 ns with `std::fmax`. Write it with
  comparisons (same note).
- What the kinds ask of TiledLUpp, default configuration, 100 000
  systems per kind, N = 4 to 32 (design, 3.3):
  - uniform entries: no system searches below the tile in `double`,
    0.02 to 0.05 % in `float`; 5.3 to 6.2 % of the steps choose another
    row with tiles of 4 (`10-dossier/data-sets.md`);
  - with 10, 25, 50 and 75 % of zero entries: 0.07, 3.5, 44 and 98 % of
    the systems search below the tile, and many are singular at small
    dimensions: 6.7 % at N = 8 with half of the entries zero;
  - identity-dominated systems: no row moves;
  - on CPU a factorization of uniform systems takes 5 times the one of
    dominant systems at N = 4, 2.1 times at N = 8 and 1.1 times at
    N = 32.
- The moves of the rows on a device, single tile, `float`, RTX 5080,
  time over the still set: rows exchanged at every step and alike in
  the whole set 1.0 to 2.5 times; `uniform` 1.9 to 3.1 times; rows
  exchanged at every step and each thread its own 2.4 to 5.9 times.
  Groups for the search below the tile were not timed
  (`10-dossier/data-sets.md`).
- The set chooses the winner between a single tile and several tiles
  (RTX 5080, `factorize` and `solve_inplace`). In `float`, N = 13 to
  16, a choice made
  on `uniform` alone loses up to 55 % on the still set, and the
  reverse loses up to 37 %. A set where a quarter of the steps take
  their row from outside the diagonal tile is the only one that
  changes the choice in `double` up to N = 9: 25 % lost without it
  (`20-measurements/gpu-row-behaviour.md`).
- With one set of prescribed moves at N = 7, a quarter of the steps
  move a row. The search below the tile fires at 15 % of the steps
  with tiles of 3 and at 9 % with tiles of 6: the split follows the
  tile size (`10-dossier/data-sets.md`).
- The Jacobians of real MFront behaviours do move rows, on a single
  tile under `RowMajor`: in 37 % of the systems for `Norton` and for
  `Chaboche`, in 89 % for `UO2`, in every system for `BetaRule`
  (`10-dossier/design-change-log.md`, C13). With tiles of 3 to 6,
  `BetaRule` also searches below the tile, 6 times per system
  (`10-dossier/constitutive-law-harness.md`). They belong to the law
  harness.
- Right cells with several tiles reach large errors on `uniform` at
  N = 12: near 1e-8 in `double` (`10-dossier/data-sets.md`), and
  1.5e-3 in `float` by growth alone. For the Clang defect of 18.3, in
  `double`, wrong solutions had errors of 2.1e-4 at least at N = 7,
  and right ones 2.5e-13 at most at N = 7 and 8
  (`30-audits/clang-wrong-results.md`). No single limit serves every
  cell.

### 18.9 Threads

- With the OpenMP library of GCC, `OMP_PLACES` or `OMP_PROC_BIND`
  reduces the affinity mask to one core before `main`. With the one of
  LLVM, these two, `GOMP_CPU_AFFINITY` and `KMP_AFFINITY` do the same
  at the first call of OpenMP (`10-dossier/detection-layer.md`, 2.1).
- The files of the system ignore the memory limit of a job: under a
  limit of 512 MiB, the available memory still read 26 GB (same note).

