# MFront behaviours: the inventory

Author: Tristan Chenaille. State of 2026-12-28.

This document lists the ready-made behaviours (constitutive laws)
written for MFront, the code generator of TFEL, and what was read and
measured on each: how it is integrated, which linear systems it
solves, what they weigh in its time on CPU and on GPU, how many values
its kernel keeps alive, how much arithmetic it does, and what TDLS
changes in the place of the default solver of MFront. It serves the
law harness (section 17 of `DESIGN.md`). It chooses no law.

The table is `mfront_behaviours.tsv`, beside this file: one row for
each behaviour text. This document says what a row is, how each column
was obtained, what the figures show, and how far each can be trusted.

Contents:

- 1. What is listed
- 2. Vocabulary
- 3. The facts
- 4. How the times were taken
- 5. Times on CPU
- 6. Times on the RTX 5080
- 7. Compile-time figures for NVIDIA cards
- 8. Compile-time figures for AMD cards
- 9. Laws that cannot be measured as published
- 10. Accuracy of the solvers on the systems of the laws
- 11. How the inventory was checked
- 12. Limits
- 13. The table
- 14. The places

## 1. What is listed

- **A behaviour** is a file that MFront reads and that holds the
  keyword `@Behaviour`. Ready-made means published: in TFEL and its
  documentation, in the gallery of MFront, in MGIS, in the codes that
  ship laws for MFront, and in the public repositories and records of
  their users.
- **The search.** Three searches were made apart. A fourth settled
  their differences and followed the forks and the homonyms. 61 places
  hold at least one behaviour. All are public. Section 14 names them
  with the commit that was read.
- **A row is a text.** Two files are the same text when they are equal
  once comments and layout are removed. There are 1222 texts, with the
  ids `C0001` to `C1222`. An id is a key of this table and nothing
  more.
- **Near copies.** Many texts differ from another by a name, a
  numerical value or one option. The column `same_as` gives the id
  that a text copies, under one rule: the facts of section 3 are equal
  and the code is equal but for name, comments, layout and numerical
  values; or the names and the facts are equal and 80 % of the tokens
  are common, in order. Under that rule the 1222 texts are 1044
  behaviours. With 70 % or 90 % they would be 1032 or 1058.
- **Categories.** The column `category` says what a text is for:
  - `law`: a law meant to be used;
  - `law_in_tests`: a law that works but lives only in folders of
    tests or benchmarks;
  - `documentation_listing`: a law that lives only in a
    documentation;
  - `generator_test`: a unit test of MFront itself, that exercises a
    keyword and models nothing;
  - `editor_test`: a test file of an editor extension;
  - `fragment`: a text that is not a complete behaviour.
  When a text has several copies, the most usable one decides.
- **The 900 laws.** The behaviours of the first three categories are
  900: 263 `law`, 584 `law_in_tests`, 53 `documentation_listing`. The
  counts of this document are on these 900 unless one says otherwise.
  The other rows of the table are 118 generator tests, 21 editor
  tests, 5 fragments, and the near copies.
- **Not listed.** Files of MFront that are not behaviours: 86 models
  and 107 material properties were met. So were 29 fragments quoted in
  pages, and 213 pages, notebooks and patches that quote a law listed
  here.
- **Not read.** Two data records could not be opened
  (`doi:10.57745/IUXPA3`, `doi:10.57745/KAFO01`), nor three records of
  Zenodo (24130720, 17623419, 16778695), nor 24 of the 130 forks and
  homonyms that were tried. The code search of GitHub was not used.
- **A recount.** Every file of every clone was searched again for the
  keyword afterwards: 5547 files hold it, and no `.mfront` text is
  missing from the table but two files of one fork, which copy rows
  of the table.

## 2. Vocabulary

- **One integration** is one call, for one integration point, of the
  function that an interface of MFront generates for the behaviour,
  with the consistent tangent operator requested and everything
  included: the copies made by the interface, the initialisation, the
  Newton loop, the update, the tangent operator. On GPU it is the work
  of one thread of the kernel for one point.
- **The linear systems** of a behaviour are every factorization,
  substitution and inverse of a matrix: those of the Newton
  iterations, those of the tangent operator, and the others (inverse
  of a stiffness, inverse written in the law, systems of a nested
  behaviour). Closed formulas for sizes 1 to 3 are counted apart.
- **K** is the number of Newton iterations of one integration. When
  the tangent operator factorizes again, the generated code makes
  K + 1 factorizations and K + 6 substitutions in 3D.
- **The parts** of the time of one integration:
  - `fixed`: what does not depend on K, tangent operator left out;
  - `residual`: one evaluation of the residual and of the Jacobian
    (with a numerical Jacobian, all the evaluations of one iteration);
  - `solve`: the linear system of one iteration;
  - `tangent_solve` and `tangent_rest`: the linear systems of the
    tangent operator, and the rest of it;
  - `other_solve`: the systems that are neither Newton's nor the
    tangent's, for one integration.
- **A share** is the part of the linear systems in the time of one
  integration. It depends on K, so none is given without its K. Two
  are given: at the K of the loading that was run, and at K = 3 from
  the parts.
- **A loading** is the set of states on which a behaviour was run:
  the points of its MTest tests, recorded and replayed, or a synthetic
  one when it has no test or when the device asks for one.
- **The default solver** is `TinyMatrixSolve`, the solver that MFront
  uses when the file asks for nothing. **TDLS at its defaults** is the
  keyword `@LinearSystemSolver TDLS;` and nothing else changed.
- **The gain of TDLS** is the time of one integration with the default
  solver over its time with TDLS, on the same states. Below 1, TDLS
  loses.
- Every figure says what it is: `measured` on that behaviour,
  `computed` from the code with no model, or `estimated`.

## 3. The facts

Each file went through `mfront` with the interface `generic`, with
TFEL `master` (`47a65c6df`) and with the prototype of the interface
`generic-parallel`, which generates the kernels of a behaviour for a
GPU. The facts were read in the generated code, under one rule for
each column. Nothing was built nor run for them.

- **`dsl`, `bricks`.** The language of the file and its bricks.
- **`integration`.** `implicit_newton`: a Newton method of MFront, the
  scalar one of the isotropic languages included. `implicit_other`:
  Broyden, Levenberg-Marquardt, dog leg. `explicit`: Runge-Kutta.
  `closed_form`: no nonlinear system and no scheme. `other`: a loop
  written by hand, a nested behaviour or an external program.
- **`algorithm`, `jacobian`.** The algorithm as MFront names it, and
  whether the Jacobian is `analytical`, `numerical` or `mixed`.
- **`newton_size_3d`, `newton_size_by_hypothesis`.** The number of
  unknowns of the nonlinear system, read in the solver class that the
  generated class inherits, in 3D and for each modelling hypothesis.
  0: no nonlinear system.
- **`tangent_system`, `tangent_right_hand_sides_3d`.** What the
  generated tangent operator solves: `factorize_and_substitute` (the
  Jacobian is factorized again and columns are solved), `inverse` (a
  whole inverse), `none`; and the number of columns solved in 3D.
- **`other_systems`.** Inverses and solves outside the Newton method
  and the tangent operator, the interface included.
- **`nested`.** Behaviours called from inside this one.
- **`state_bytes_3d`.** The memory of one point in `double`: gradients,
  forces, state variables and external variables at both ends of the
  step, material properties, time step, tangent blocks, energies.
- **`mtest_files`.** The number of MTest files that drive the
  behaviour in its repository.
- **`generates`, `generates_gpu`.** Whether the file as published is
  accepted by `master` and by the prototype. 64 refused files were
  read through a corrected copy.

### What they show, on the 900 laws

| Integration | Laws |
|---|---|
| Newton of MFront | 574 |
| Another implicit scheme | 4 |
| Closed form | 253 |
| Runge-Kutta | 44 |
| Something else | 25 |

| Size of the system in 3D | Laws |
|---|---|
| none | 322 |
| 1 (scalar Newton of the isotropic languages) | 57 |
| 2 to 3 | 5 |
| 6 | 69 |
| 7 | 233 |
| 8 | 48 |
| 9 | 22 |
| 10 to 15 | 50 |
| 18 | 50 |
| 19 to 21 | 23 |
| 24 to 36 | 11 |
| 60 | 1 |
| 210 | 1 |
| no 3D | 8 |

- 513 laws solve a system of size 2 or more, 508 of size 4 or more.
  No law has a size of 4, 5, 16, 17, 22 or 23.
- The sizes follow the bricks. With no brick, the `Implicit` language
  gives 6 plus the declared variables. `StandardElastoViscoPlasticity`
  gives 6, plus 1 for each flow, plus 6 for each kinematic hardening
  rule, plus 1 for the porosity and 1 for the damage.
  `FiniteStrainSingleCrystal` gives 6 plus 1 for each slip system.
  `DDIF2` adds 3 crack strains. The criterion, the isotropic hardening
  and the kind of flow change the cost of the residual, not the size.
- A symmetric tensor counts 6 unknowns in 3D, 4 in 2D and 3 in 1D, so
  a law of size 7 in 3D has size 5 in plane strain.
- Of the 513, 401 have an analytical Jacobian, 111 a numerical one, 1
  a mixed one.
- Of the 513, 486 factorize again for the tangent operator, 5 take a
  whole inverse, 22 solve nothing. 472 solve 6 columns; the others
  solve 1, 7, 9, 12 or 60.
- Outside the Newton method, 44 laws invert a 6x6 matrix at each
  integration in the logarithmic strain framework, and 20 invert
  their stiffness once. 7 laws call a nested behaviour.
- The largest systems: `Iwan` of the repository `psd` (210: 6 plus 34
  surfaces of 6), `Affine_tensors` of the gallery (60), then
  `T91ViscoplasticBehaviour` (36), three crystal laws of size 30, and
  viscoplastic laws with ageing or memory of sizes 24 to 27.
- 379 laws have MTest files; 266 of the 513 do.
- The prototype accepts 866 of the 900 files as published, and 493 of
  the 508 with a system of size 4 or more.
- The state of one point takes 648 bytes at the median of the 513
  (584 to 23752).

## 4. How the times were taken

- **Code.** The prototype of the interface `generic-parallel` of TFEL
  (repository `MMM-GPU-Proto`, commit `5d53314f`): it is the one
  installation at hand that both generates kernels for a GPU and calls
  TDLS. Its interface `generic` serves the CPU. TDLS: branch `main`,
  commit `ed52419`. The solver is chosen on the command line of
  `mfront`; a choice written in a file is taken out.
- **Scope.** The 508 laws with a system of size 4 or more in 3D, four
  laws without 3D in their largest hypothesis, then the near copies.
  The tangent operator is requested.
- **TDLS at its defaults**: tiles of 4, right-looking, `Logical` row
  interchange. Other settings were tried on samples (sections 5.3, 6.3
  and 7.3). `Physical` and the code generation knobs are not options
  of the keyword: the constant of the generated code was edited.
- **Machine.** One Ryzen 7 9800X3D and one RTX 5080. One version of
  each compiler: GCC 15.3, Clang 22 (with the standard library of
  GCC 13), nvcc 13.0, hipcc of ROCm 10.1.
- **A time is taken on code built for the device that runs it.** The
  figures for other GPUs (sections 7 and 8) are read at compile time:
  nothing built for them was run.
- **Load.** Most times were taken at night on a loaded machine. A
  sample was taken again on the quiet machine (sections 5.4 and 6.4).

## 5. Times on CPU

`double`, flags `-O3 -march=x86-64-v3 -DNDEBUG -std=c++20
-DTFEL_NO_RUNTIME_CHECK_BOUNDS`, one core. The unit is the cycle of the
time stamp counter.

- **Total.** Time of one integration with no clock inside: three
  passes, about 1 s in all, the smallest kept. Some laws were timed
  again later; when one solver has a later pass that the other lacks,
  both totals are taken on the passes they share.
- **Parts.** A clock read at each change of phase, its own cost
  removed. On 107 laws, `fixed + (K + 1) residual + K solve +
  tangent_solve + tangent_rest + other_solve` gives the time of the
  points with K of 2 or more within -8 to 0 %, and their share within
  3 points.
- **Second method of the share.** The calls counted, times the cost of
  the solver timed alone on matrices captured in the law.
- **Loadings.** 137 laws replay the points of an MTest file. The 344
  others have a synthetic monotonic loading, with properties taken
  from the prototype, from the law, from another law, or guessed by
  name. For 35 of them it is a second loading: the first did not
  leave the elastic regime of the law (section 5.4). For 23 others it
  was made for the law, the first ones giving no time (section 5.1).
  The column `cpu_loading_detail` describes the loading of each law.
- **Operations.** Floating-point operations of each part, counted by
  stepping through the machine code of the GCC build (columns
  `flops_*`).

### 5.1 Coverage

481 of the 508 laws are measured, each with both solvers and both
compilers. 23 of them had no time after the first campaign and were
taken up one by one:

- 19 had no state that converges. The cause was a property guessed by
  its name (10 laws), an initial variable left at 0 (8), a pressure or
  an external variable left at 0 (2); one law is in two groups. With
  values from a file of the law, of a twin law, or chosen by hand,
  they converge, and all leave their elastic regime on 74 % of their
  points or more.
- 3 needed a correction of their file: a misspelt constant (`C0086`,
  `C1095`), an integration variable that never gets a value (`C0221`).
- 1 needed the path of a header of its own project (`C0757`).

Three laws already measured were timed again, on a state taken from
a test of the law or of a twin law: `C0533` ran on properties guessed
by their name, `C0532` with a thermal strain of 293, `C0535` in a
phase that does not exist at its temperature (section 5.4).

The 27 others: 11 call a neural network library that is not
installed, 8 are listings or templates that are not complete laws, 3
use a name or a header that exists nowhere (`C0085`, `C0093`,
`C0368`), 2 are refused by the installed MFront (`C0568`, `C1082`), 2
are written to fail (`C0168`, `C0648`), 1 builds with TDLS only
(`C1016`). `cpu_status` gives the cause of each.

One measured law never iterates (`C0264`: its residual holds no term)
and is left out below. One iterates without solving a system (`C0357`,
which updates an inverse): its share is zero. Outside the 508, 77
smaller laws were timed with the default solver; for the 5 of them
that invert a 6x6 matrix at each integration (logarithmic strains),
that inverse takes 29 % of the time at the median.

### 5.2 Default solver and TDLS at its defaults

Medians on 480 laws. Share: part of the linear systems at the K of the
loading, in %. Gain: default solver over TDLS, at equal K, with the
range of 8 laws in 10 (10th to 90th percentile).

| Size | Laws | K | GCC: share, default | share, TDLS | gain, `solve` | gain, whole | Clang: share, default | share, TDLS | gain, `solve` | gain, whole |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 to 6 | 66 | 1.0 | 78 | 51 | 2.34 | 2.18 (1.18 to 2.63) | 64 | 60 | 0.71 | 0.87 (0.84 to 0.94) |
| 7 to 9 | 294 | 2.8 | 58 | 40 | 1.83 | 1.39 (1.12 to 1.72) | 40 | 43 | 0.71 | 0.90 (0.82 to 0.99) |
| 10 to 13 | 36 | 2.7 | 76 | 67 | 1.44 | 1.32 (1.12 to 1.46) | 62 | 59 | 1.06 | 1.01 (0.94 to 1.06) |
| 14 to 17 | 5 | 4.4 | 86 | 79 | 1.44 | 1.32 (1.25 to 1.47) | 76 | 72 | 1.14 | 1.09 (1.08 to 1.11) |
| 18 to 21 | 67 | 3.5 | 57 | 47 | 1.42 | 1.20 (1.04 to 1.49) | 55 | 45 | 1.27 | 1.12 (1.03 to 1.28) |
| 22 to 36 | 10 | 2.8 | 52 | 46 | 1.52 | 1.26 (1.14 to 1.82) | 56 | 48 | 1.33 | 1.19 (1.10 to 1.44) |
| 60, 210 | 2 | 12.7 | 88 | 88 | 1.54 | 1.36 | 86 | 86 | 1.75 | 1.58 |
| all | 480 | 2.7 | 62 | 43 | 1.79 | 1.36 (1.10 to 1.83) | 48 | 48 | 0.73 | 0.93 (0.83 to 1.11) |

- **The share is large and spread.** With the default solver and GCC
  the linear systems take 23 to 84 % of the integration for 8 laws in
  10, 62 % at the median; with Clang 16 to 72 %, 48 % at the median.
  Size does not order it: the median is 78 % at sizes 4 to 6 and 76 %
  at sizes 10 to 13.
- **The Jacobian separates the laws more than the size.** With GCC, an
  analytical Jacobian gives a share of 68 % and a gain on the whole of
  1.45; a numerical one, 30 % and 1.19.
- **The compiler changes the answer.** With GCC, TDLS wins on `solve`
  for every law. With Clang, TDLS at its defaults loses up to size 9:
  on `solve` for every law, and by more than 3 % on the whole for 303
  laws of 360. From size 14 up it wins on 83 laws of 84. GCC makes the
  default solver slow and Clang makes the defaults of TDLS slow: on
  71 laws timed on the quiet machine, the default solver built by
  Clang takes 1.23 times longer on the whole than TDLS built by GCC.
- **The gain is not in the operations.** At sizes 7 to 9 one solve
  counts 349 operations with the default solver and 313 with TDLS.
- **Two laws lose on the whole with GCC** (`C0459`, 0.91; `C0469`,
  0.96): their `solve` is faster, but their `residual` is 1.4 times
  slower in the build that holds TDLS. The cause was not looked for.
  A second measure, on another build, does not find the loss of
  `C0459`; a third one, on the build of the table, does (section 5.4).
- **K can differ between the solvers** on the same states (25 laws with
  GCC, 24 with Clang), when a state converges with one and not with
  the other. The gains above are then taken from the parts, at the K
  of the default solver, and `cpu_status` says so. They are the least
  sure: the parts of the two solvers then come from different states.

### 5.3 Settings of TDLS

Gain on `solve` over the defaults of TDLS, medians, GCC, 28 laws; the
last column is the gain on the whole. One knob changed at a time.

| Setting | 4-6 | 7-9 | 10-13 | 14-17 | 18-21 | 22-36 | all | whole |
|---|---|---|---|---|---|---|---|---|
| tile 2 | 0.65 | 0.91 | 1.04 | 1.19 | 1.03 | 1.07 | 1.00 | 0.98 |
| tile 3 | 1.18 | 0.98 | 1.17 | 1.07 | 1.14 | 0.93 | 1.13 | 1.03 |
| tile 6 | 1.01 | 1.44 | 1.01 | 0.75 | 0.67 | 0.73 | 0.96 | 0.99 |
| tile 8 | 1.01 | 1.05 | 1.06 | 0.75 | 0.58 | 0.47 | 0.89 | 0.99 |
| a single tile | 1.01 | 0.95 | 0.91 | 0.61 | 0.47 | 0.50 | 0.81 | 0.97 |
| `Physical` | 1.50 | 1.62 | 2.04 | 1.76 | 2.15 | 2.58 | 1.95 | 1.29 |
| left-looking | 1.03 | 0.95 | 0.94 | 0.79 | 0.75 | 0.60 | 0.86 | 0.95 |
| unroll, compiler's choice | 0.63 | 0.81 | 0.93 | 0.86 | 0.81 | 0.81 | 0.82 | 0.94 |
| unroll forbidden | 0.39 | 0.45 | 0.51 | 0.47 | 0.41 | 0.36 | 0.44 | 0.65 |
| inline forced | 1.17 | 0.98 | 1.03 | 0.91 | 1.00 | 0.97 | 0.99 | 0.99 |
| inline forbidden | 0.42 | 0.62 | 0.74 | 0.76 | 0.77 | 0.76 | 0.72 | 0.86 |
| `Indexed` | 0.68 | 0.93 | 1.09 | 1.12 | 1.06 | 0.97 | 1.02 | 0.99 |

- `Physical`, alone or combined, is the best setting on 27 laws of 28.
  Over the default solver it gains 3.00 on `solve` and 1.67 on the
  whole.
- Combined with `Physical` on 18 laws, no other knob beats `Physical`
  alone clearly.
- With Clang, on 17 laws: `Physical` gives 1.07 on `solve`, forced
  inlining 1.50, both together 1.70. With both, TDLS beats the default
  solver: 1.65 on `solve`, 1.21 on the whole. Five elastic laws of
  size 6 stay at 0.96 on the whole.
- `-O2` against `-O3`, 28 laws: the whole moves by 1 to 2 % at the
  median, 15 % at most.

### 5.4 How far to trust them

- **The clock.** With GCC, the parts explain 0.98 to 1.07 of the change
  of the total between the two solvers: the shares are right. With
  Clang up to size 9, the clock over-reads the small solves of the
  default solver: its share is an upper bound, and the second method
  is nearer. The rows concerned say so.
- **The load.** 71 laws were timed again on the quiet machine. From the
  night to the quiet machine, the gain on the whole moves by 2.1 % at
  the median with GCC and by 1.3 % with Clang, the share by 0.3 point.
  The two compilers were not timed under the same load at night: the
  table compares the solvers under one compiler, not the compilers.
- **A second measure.** 26 laws were built and timed again apart,
  without sight of the table: other builds, loadings chosen again,
  shares read by sampling the call stack, with no clock in the
  behaviour. The share at K = 3 differs from the table by 1.1 points at
  the median with GCC and 2.8 with Clang, and by 7 and 11 points at
  most for 9 laws in 10. The gain on the whole, at the K of the table,
  differs by 5 % at the median with GCC and 3 % with Clang, and by
  less than 10 and 8 % for 9 laws in 10. Four laws stand apart:
  - `C0917`: the first loading of the table left the law in its
    elastic regime, and this measure showed it. Under a tension to
    10 % one solve costs the same, the residual 5 times more, and the
    law solves 6.6 systems for each integration, not 2. The loadings
    were then examined (next point). On its new loading the table
    agrees: a share at K = 3 of 46 % with GCC in both measures.
  - `C1094`: K differs between the solvers in the table, whose gain
    from the parts is 1.75 with GCC. With the same K for both, the
    second measure gives 1.10.
  - `C0459`: the loss of the table with GCC (0.91) is not found
    (1.12): it is the one law with the opposite verdict. Timed a third
    time on the build of the table, the loss is there on both of its
    loadings (0.86 and 0.91).
  - `C0566`: with GCC, a build of the default solver that differs by
    one call around each solve is 1.5 times faster. The gain is 2.4
    and 2.5 in the two measures, and 1.7 against that build.
- **The regime of the loading.** A loading can leave a nonlinear law
  in its elastic regime: the residual is then cheap and the share of
  the linear systems too high. The loadings of the 196 laws that ran
  at 2.05 iterations or fewer, and of 20 others, were examined point
  by point (columns `cpu_regime`, `cpu_regime_points`). 64 laws have a
  single regime. 117 reach their other regime (flow, damage, creep) on
  28 % of their points or more, 93 % at the median. 33 did not reach
  it: amplitude too small (17), external variable left at 0 (6),
  temperature of 293 K (2), property guessed or set by the test (7), a
  source that ignores the strain (1). These 33, and 2 laws that
  reached it on 12 % of their points, were timed again on a synthetic
  loading that reaches it on 50 to 100 % of its points; the table
  holds these times, and `cpu_status` names these laws. Their
  operations were counted again on it. For the 13 porous laws of the
  family of `C0917`, with both loadings timed in the same calls, K
  goes from 2.0 to 6.8, the share from 74 to 42 % with GCC and from 69
  to 21 % with Clang, the gain on the whole from 1.58 to 1.25 with GCC
  and from 0.70 to 0.93 with Clang. Their residual counts 13 to 21
  times more operations, one solve as many as before. The share at
  K = 3 does not protect from this: it keeps the cheap residual. Over
  the 457 laws then measured the medians hardly moved: the share from
  64 to 63 % with GCC and from 50 to 48 % with Clang, the gain from
  1.39 to 1.37 and from 0.92 to 0.93. Of the 263 other laws of the
  first campaign, 20 were drawn and examined: all are in their other
  regime on 83 % of their points or more. The 241 left were not
  examined for their regime.
- **External variables left at 0.** A synthetic loading gives 0 to an
  external variable that no file sets. For the laws that iterate
  little this was caught by the check of the regime. 5 other laws
  were read one by one. For 3, with a nonlocal variable, 0 is the
  first increment of the coupled scheme of their project and K hardly
  depends on it. For 2 the state had no meaning and was replaced:
  `C0532` (a reference temperature of 0, hence a thermal strain of
  293: K falls from 23.8 to 7.9, the two solvers now iterate alike,
  where TDLS took 18.5 iterations, and the gain with GCC is 0.98) and
  `C0535` (K from 8.0 to 7.8, same shares and gains).
- **One law in two files.** `C0533` and `C0534` hold the same text
  but for one option of the language. On the same state Clang gives
  the same time within 0.1 %, and GCC 5463 and 6364 cycles, a share
  of 52 and 46 %, a gain of 1.43 and 1.36: with GCC a difference of
  16 % can come from the build alone.
- **A law that prints.** `C1079` writes a tensor on the standard
  output at each integration: 47 % of its cycles with GCC are in the
  part that holds it, for 276 operations. Its times do not describe
  the law, and `cpu_status` says so.
- The single knobs and `-O2` were timed on a loaded machine.

## 6. Times on the RTX 5080

`float`, `nvcc -O3 -std=c++20 -DNDEBUG -DTFEL_NO_RUNTIME_CHECK_BOUNDS
--expt-relaxed-constexpr -arch=sm_120`, blocks of 64 threads, no launch
bound. The times are in `float` because this card computes slowly in
`double`, which would inflate the arithmetic. Some `float` kernels
still compute a part in `double`: section 6.5 says which, and what it
costs. The unit is the
nanosecond for one integration: the time of a launch over its number
of points.

- **States.** Made by the kernel itself: 48 random strain directions,
  six amplitudes, eight monotonic steps. Kept: the lowest amplitude
  with 80 % of converged states and three iterations on average, else
  the one with the most iterations. These are not the points of MTest.
  All the threads of a block get the same state, except in the runs of
  mixed states. 41 laws were then given other states, which leave the
  elastic regime (section 6.4), and 35 laws were timed in a second
  campaign on states made for each of them (section 6.1);
  `gpu_loading_detail` describes the states of each law.
- **Time.** Median of launches of 1 to 60 ms, the two solvers in turn,
  two passes, 0.3 to 0.5 s of launches for each solver.
- **Share.** A copy of the kernel reads a clock around each solve.
  Second method: the calls counted, times the solver alone in a kernel
  of its own, pivots already in place.
- **Registers and frame** of these builds are the `float` figures of
  the inventory (columns `gpu_registers`, `gpu_frame_bytes`).

### 6.1 Coverage

472 of the 508 laws are measured. The others: 29 do not compile, 3
are not generated, 2 fail at launch (`C0017`, size 60: illegal memory
access; `C0440`, size 210: out of memory, with a frame of 187 kB for
each thread), 2 are written to fail (`C0168`, `C0648`).

32 of the 472 come from a second campaign, which took up 34 laws that
the first one had left without a time: the 17 without a converging
state, the 11 whose kernel the compiler empties (section 9), 4 whose
build had failed for an unclear cause and 2 that had not been tried.
19 run as published, 13 only with a change, which `gpu_status` names,
and 2 are written to fail.

- **The 17 without a converging state.** For 13 the states were at
  fault, not `float`: they do not converge in `double` either. Each
  law got the properties and the initial values of a test of the law,
  or of a law with the same variables, and a value by hand where no
  file gives one (`gpu_loading_detail`). Three crystal laws also
  needed 250 K in place of the 50 K of their test, where
  `exp(-DeltaG/kT)` is zero in `float`. 2 laws converge in `double`
  and not in `float`: a constant of their source, `8e-67`, is zero in
  `float`, and they run once their constants are in MPa (`C0210`,
  `C0213`). The 2 last are the laws written to fail.
- **The 4 builds.** `C0329` runs as published: its build had failed
  by a fault of the method. `C0748` holds the same constant and runs
  in MPa. `C0548` and `C1092` run once the functions of their text
  are marked for the device and, for `C1092`, rid of their
  exceptions.
- **The 2 not tried.** `C1219` runs as published once
  `tfel::raise_if`, a check that is not marked for the device, is
  taken out of the generated code, as the `throw` are. `C1205` does
  not compile for any target: its residual uses a name declared
  nowhere. It runs once the name is corrected.
- **The 11 emptied kernels.** `tfel::raise_if` alone empties 4
  (`C0547`, `C0549`, `C0958`, `C0959`): they run as published once it
  is taken out, as `C1219`. 6 call functions of their own text that
  have no device mark (`C0222`, `C0310`, `C1002`, `C1003`, `C1198`,
  `C1200`), and `C0080` two functions of TFEL that have none
  (`regularisedFischerBurmeisterFunction` and its derivatives): they
  run once these functions are marked. `C0310` also needs a
  convergence criterion of `3e-7`: its own, `1e-10`, is out of reach
  in `float`.

Three laws of the first campaign were timed again on corrected states
(`C0036`, `C0533`, `C0535`: section 6.4).

48 laws of the first campaign hold constants that are zero in `float`
(`8e-67`): they ran with stresses in MPa. So do 4 others (`C0169`,
`C0701`, `C0702`, `C1205`), where the third power of a stress in Pa
overflows a `float`, and 2 whose test is written in MPa (`C0532`,
`C0535`).

### 6.2 Default solver and TDLS at its defaults

Medians on 474 laws: the 470 measured laws that iterate, and four
laws without 3D. Size: that of the system that ran (one law of size 19
ran in plane stress, at size 14). Share: counters, at the K of the
loading, in %. Range: 10th to 90th percentile of the gain. Slower,
faster: beyond 3 %.

| Size | Laws | K | ns, default | ns, TDLS | gain | range | slower | faster | share, default | share, TDLS | registers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4-5 | 2 | 1.4 | 1.39 | 1.59 | 0.87 | 0.85, 0.89 | 2 | 0 | 58 | 43 | 82, 80 |
| 6 | 65 | 1.0 | 2.03 | 1.61 | 1.20 | 0.95-1.39 | 13 | 46 | 65 | 57 | 72, 96 |
| 7 | 223 | 3.4 | 3.46 | 3.38 | 0.99 | 0.92-1.12 | 88 | 72 | 65 | 50 | 108, 116 |
| 8 | 45 | 3.3 | 6.37 | 5.84 | 1.04 | 0.93-1.17 | 7 | 23 | 47 | 29 | 126, 128 |
| 9-10 | 27 | 3.3 | 5.87 | 4.03 | 1.43 | 1.07-1.60 | 1 | 26 | 88 | 64 | 114, 128 |
| 11-15 | 36 | 3.2 | 20 | 10.4 | 1.74 | 1.05-2.52 | 2 | 32 | 86 | 59 | 137, 128 |
| 18-21 | 66 | 3.9 | 85.7 | 36.6 | 2.27 | 1.10-3.02 | 0 | 65 | 78 | 36 | 203, 221 |
| 24-60 | 10 | 2.4 | 152 | 76.3 | 2.05 | 1.87-2.96 | 0 | 10 | 65 | 27 | 225, 243 |

- **From size 9 up TDLS gains on nearly every law**, up to 4.8
  (`C0566`, a crystal law of size 30).
- **At size 7, half of the laws, TDLS at its defaults brings nothing**
  at the median and loses more than 3 % on 88 laws of 223. By the
  counters its solves are 1.5 times faster there, and the rest of the
  integration 1.3 times slower. The cause was not found. It is neither
  the registers nor the iterations: on the 144 laws of size 7 that
  iterate alike with both solvers, within 1 %, the median gain is 0.99
  too.
- Largest losses: `C1105` (size 8, where the systems are 8 % of the
  time) and `C0939` (size 12), 0.78.
- At size 7 the share of the default solver is 27 % with a numerical
  Jacobian and 69 % with an analytical one.
- In `float` the two solvers do not always iterate alike on the same
  states: at size 7, 36 laws iterate more with TDLS, by more than
  1 %, and 43 fewer.
- Without the tangent operator the time falls by 21 to 42 %.
- **Laws of the second campaign weigh less at sizes 8 and 18.** At
  size 18, seven crystal laws with dislocation densities spend 6 to
  34 % of their time in the systems, where the median of sizes 18 to
  21 was 79 %, and TDLS gains 1.04 to 1.25 on them. One integration
  takes 85 to 934 ns: the rest of the law dominates. With the second
  campaign the median gain of sizes 18 to 21 goes from 2.37 to 2.27.
  At size 8, its six laws, five of them of the Cam-clay family, spend
  12 to 17 % of their time in the systems and gain 1.02 to 1.04: the
  median share of the size falls from 56 to 47 %. Operations in
  `double` are a large part of it (section 6.5): without them the
  five Cam-clay laws spend 65 to 72 % of their time in the systems,
  and the seven crystal laws 17 to 58 %.

### 6.3 Settings, blocks, mixed states

29 laws; time over that of the TDLS defaults in the same run, medians.
L: `Logical`, P: `Physical`.

| Size | default solver | tile 2 L | tile 2 P | tile 4 P | tile 6 L | tile 6 P | one tile L | one tile P |
|---|---|---|---|---|---|---|---|---|
| 5-8 (9 laws) | 1.00 | 1.07 | 1.04 | 0.98 | 0.98 | 0.96 | 1.00 | 0.98 |
| 9-14 (9) | 1.49 | 1.27 | 1.28 | 0.96 | 1.00 | 0.93 | 1.45 | 1.30 |
| 18-30 (11) | 2.29 | 1.59 | 1.48 | 0.96 | 0.96 | 0.94 | 4.45 | 3.10 |

- Tiles of 4 with `Physical` beat the defaults on 22 laws and lose on
  one. Tiles of 6 with `Physical` win on 18 and lose on 4.
- One tile is bad above size 8, and slow to compile (up to 527 s).
- **Blocks of 128 and 256 threads**: the medians stay within 7 % of
  those of blocks of 64, except at sizes 4 and 5.
- **Mixed states.** With another random state for each thread of a
  block, the default solver is 2.5 times slower at size 7, 3.4 at size
  8, 4.4 to 4.9 at sizes 11 to 21; TDLS 1.9, 2.1 and 2.3 to 2.6. The
  slowest thread of a warp sets its iterations, and threads that pivot
  differently part. The median gain of TDLS rises to 1.6 at size 8 and
  to 2.6 to 3.0 at sizes 9 to 21. Real neighbours are closer than
  random states: equal states and mixed states are two bounds.

### 6.4 How far to trust them

- **The share is poorly known at small sizes.** The counters slow a
  small kernel (10 % on the median law, more than 33 % on one in ten)
  and bound the share from above at sizes 6 to 8. The solver alone has
  the card for itself and bounds it from below. At size 6 the share of
  the default solver lies between about 15 and 66 %. At sizes 18 to
  21 the two methods differ by 12 points at the median for the default
  solver and by 3 for TDLS.
- **The pivots.** The solver alone depends on them: the default solver
  takes 0.17 ns at size 7 and 7.9 ns at size 18 when no row moves,
  0.97 and 43 ns when every row must be swapped; TDLS 0.22 and 2.3 ns,
  then 0.29 and 2.7 ns.
- **The regime of the states.** 109 laws were examined as on CPU
  (section 5.4): the 75 that ran at 2.05 iterations or fewer on the
  card and have more than one regime, the 19 whose first CPU loading
  had stayed elastic, and 15 drawn among the others. The states of 68
  leave the elastic regime, on 62 % of the states or more. Those of
  35 did not leave it, and those of 6 left it on less than half of the
  states. The causes, for the 39 that stayed elastic or almost: a
  guessed property in the wrong unit or of the wrong order (19) or out
  of range (4), an external variable kept constant (7), `float` (4),
  the amplitude (4), the time step (1). These 41 laws were timed again
  on states that leave the elastic regime on 56 to 100 % of the
  states, 81 % at the median, the first states in the same launches.
  From the first states to the new ones, at the median: K from 1.0 to
  2.3, share of the default solver from 72 to 65 %, share with TDLS
  from 55 to 40 %, gain from 1.10 to 1.09. One law moves much more:
  the gain of `C0038` goes from 1.15 to 2.76, the share of `C0938`
  falls by 58 points. Over the 442 laws then in the table of section
  6.2 the median share went from 69 to 68 % and the median gain stayed
  at 1.07. A low K is not a sign of an elastic state: 35 of the 75 laws
  flow at 2.05 iterations or fewer. The 271 other laws of the first
  campaign all iterate more and were not examined; 1 law of the 15
  drawn had stayed elastic. The states of the second campaign follow
  the same rule: 33 of its 35 laws leave the elastic regime, on 75 to
  100 % of the states but for 2 laws at 59 %, and 2 have a single
  regime. For 3 of the 41
  laws the new states do not run the law as published: a convergence
  criterion set to `3e-7` (`C0038`, `C0574`), a build without fused
  multiply-add (`C1010`); `gpu_status` says so.
- **States in error.** The first states of three laws were wrong.
  `C0533` and `C0036` do not declare the temperature among their
  external state variables, and 293.15 was written in the place of
  the first one: a phase ratio, without effect on the stress since the
  law divides by the sum of the ratios, and the capillary pressure.
  `C0535` was left in a phase that does not exist at its temperature.
  On corrected states, the first ones in the same launches: `C0533`
  goes from 18.1 to 9.8 ns and from 3.8 to 1.8 iterations, its
  properties now being those of its test; `C0036` from 32.9 to 26.5
  ns; `C0535` from 9.3 to 10.1 ns. Their shares move by 2 points at
  most. No other build of the card has an external variable in the
  place of the temperature.
- **Matrices with NaN.** In `float`, three crystal laws of the second
  campaign (`C0576`, `C0583`, `C0585`) build matrices that hold NaN on
  a part of their states, and the two solvers then part. When a matrix
  of the Newton loop holds NaN, TDLS refuses it, the step is halved
  and the loop goes on; the default solver returns a solution that is
  not finite, and the state is lost. When the matrix of the tangent
  operator holds NaN, TDLS refuses it and the integration fails; the
  default solver reports a success, with a tangent operator that is
  not finite. At the amplitude kept, of 204 to 270 states tried, both
  solvers converge on 167 to 239, the default solver alone on 3 or 4,
  each time with such a tangent operator, and TDLS alone on 14 to 16.
  Only the states where both converge are timed. TDLS refused no
  matrix without NaN on these states, and its pivot threshold plays
  no part. Whether other laws report a success with a tangent
  operator that is not finite was not looked for.
- **Load and display.** 57 laws were timed again on the quiet machine:
  the medians match those of the night within 2 %, and the gain of one
  law moves by 12 % at worst. A few percent on one law are not
  established. 38 rows of the first campaign, 31 of them laws of the
  table of section 6.2, had been timed with the display on. They were
  timed again with the screen in power save, same kernels and same
  states: the first times were 11 % higher at the median, from 5 %
  lower to 27 % higher. The gains move by 0.09 at most; the shares
  move by less than half a point at the median and by 12 points at
  most (`C0351`, not explained). The table holds the second times,
  and `gpu_status` gives the distance to the first. A second run of
  these laws agrees with them within 2 % on 69 of the 76 times and
  within 8 % on all. A display in use costs 7 to
  17 %: the 11 last laws of the second campaign were timed while the
  screen was used, then with the display off, and the times kept are
  the second ones; their gains move by 0.09 at most between the two.
  The 35 laws of that campaign were timed twice in a row: the two
  passes agree within 2.3 %, the smallest kernels moving most. The
  display was on for 5 of them (`C0036`, `C0532`, `C0533`, `C0535`,
  `C1092`): timed again with the display off, four give the same
  times within 1 %. The fifth, `C0535`, built again, gives a gain of
  0.97 in place of 1.02: the sign of its gain is not established.
- **A second measure.** 16 laws were built and timed again apart,
  without sight of the table, on states recorded from MTest runs and
  shuffled over the points. Registers are the same for the 32 kernels,
  the frame for 31. The gain differs from the table by 5 % at the
  median and by up to 33 % for 9 laws in 10, because the states
  differ: `C0566` gains 4.8 in the table, 3.2 on the shuffled states
  and 1.6 on equal states of the second measure. One law changes side
  (`C0865`: 0.91 in the table, 1.10). The shares were read by leaving
  the solves out, the iterations being imposed. For three of the five
  laws of sizes 6 and 7 they are far below the counters: 7 to 19 %
  against 68 to 71 %. From size 10 up the counters fall inside the
  range of the second measure, or within 7 points of it, for five of
  the six laws that can be compared. At sizes 6 to 8 the share on the
  card is not established.

### 6.5 Double precision left in the `float` kernels

A kernel generated in `float` is not all in `float`. A literal without
a suffix is a `double` in C++: in the text of a law, `1.5*s/seq` or
`a/1.5` is computed in `double`, and so is what an `auto` variable
keeps of it. On this card a `double` operation takes 30 to 80 times
its `float` form: 0.024 ns against 0.00075 for a division, 0.21 ns
against 0.003 for `pow`.

**Counted.** The additions, multiplications and fused operations in
`double` of the kernel with the default solver, read in its
disassembly (`gpu_double_operations`), for the 474 laws of the table
of section 6.2:

| Size | Laws | 1 | 2 to 20 | 21 to 200 | above 200 | median | largest |
|---|---|---|---|---|---|---|---|
| 4-5 | 2 | 1 | 1 | 0 | 0 | 4 | 6 |
| 6 | 65 | 52 | 6 | 2 | 5 | 1 | 1569 |
| 7 | 223 | 116 | 36 | 53 | 18 | 1 | 2780 |
| 8 | 45 | 26 | 3 | 2 | 14 | 1 | 2025 |
| 9-15 | 63 | 32 | 3 | 22 | 6 | 1 | 7631 |
| 18-21 | 66 | 16 | 2 | 11 | 37 | 291 | 2364 |
| 24-60 | 10 | 1 | 1 | 2 | 6 | 395 | 1901 |
| all | 474 | 244 | 52 | 92 | 86 | 1 | 7631 |

- Every kernel holds one, in the interface, where the scaling factor
  of the time step is a `double`. A count of 1 means none in the law.
- 178 laws hold more than 20: 17 of the 206 written with the brick
  `StandardElastoViscoPlasticity`, 50 of 120 with
  `StandardElasticity`, 92 of 123 without a brick. At sizes 18 and
  more, 43 laws of 76 hold more than 200.
- None belongs to a linear solver, by the source line of each
  instruction. The count is the same with TDLS for 501 kernels of 556.
- Main origin, for the 198 kernels above 20, near copies included: a
  `double` literal of the law (93), `pow` with an integer or `double`
  exponent (39), a variable declared `double` or made so by a literal
  (35), `sinf`, `cosf` and `tanf`, whose path for large arguments is
  in `double` (17), a material property of another file generated in
  `double` (7), the shared code of the `double` division and square
  root (4), code written by MFront (3).
- With literals, exponents and variables typed `float`, 162 of these
  kernels keep only the operation of the interface, and the 36 others
  only the path of the three functions.
- `C1092` does not run so: no state converges. The copy that was
  timed keeps 407 of its 710 operations.

**Timed.** 168 laws against such a copy without `double`: the law and
its copy in one run, with both solvers, on the states of the row of
the law. A state where one of the four kernels fails is left out: 15
laws are timed on a part of their states, which `gpu_status` gives
(`C1010`: 84 of 383, `C0512`: 20 of 48, `C0310`: 256 of 280, the
others more than 95 %). The iterations of the law and of its copy
agree within 5 % and their stresses within 5e-3. Time ratio: the law
as published over its copy. Shares in % and gain: with `double`, then
without, both from that run.

| Double, size | Laws | ratio, default | ratio, TDLS | share, default | share, TDLS | gain |
|---|---|---|---|---|---|---|
| above 200, size below 12 | 32 | 2.38 | 2.85 | 17, 65 | 8, 49 | 1.02, 1.04 |
| above 200, size 12 and more | 42 | 1.49 | 1.49 | 59, 75 | 24, 46 | 1.77, 1.83 |
| 21 to 200 | 89 | 1.02 | 1.00 | 72, 80 | 53, 61 | 1.05, 1.02 |
| 2 to 20 | 5 | 1.00 | 1.00 | 73, 73 | 64, 64 | 1.50, 1.50 |

- The `double` operations cost the default solver more than 10 % on
  77 of the 163 laws above 20, and a factor of 2 or more on 27, up to
  6.4 (`C0036`). `C0136`, which holds 7631, is 5.3 times slower for
  them with the default solver and 9.6 times with TDLS.
- The count is a poor guide: the cost is that of the operations that
  the states run. `C0689` holds 640: they cost 2 % on elastic states
  and a factor of 1.7 once the law flows. `C0442` holds 635, which
  cost the default solver nothing (ratio 0.94).
- Without them the share of the default solver is higher by more than
  10 points for 74 laws, by 60 points at most (`C0548`: 10 to 70 %).
- The gain of one law can move either way: from 1.03 to 1.84 for
  `C0136`, from 1.04 to 0.72 for `C0689`: without them its time falls
  by a factor of 1.71 with the default solver and of 1.18 with TDLS.
  The second case is not explained.
- The seven crystal laws of size 18 of the second campaign hold 307
  to 681 and are 1.5 to 2.8 times slower for them. Without them the
  systems take 17 to 23 % of the time for four of these laws and 55
  to 58 % for the three others, against 6 to 34 % as timed: `double`
  explains a part of their low share, not all.
- The five Cam-clay laws of size 8 of that campaign hold 941 to 1025
  and are 3.0 to 3.8 times slower: the share of the systems goes
  from 13 to 17 % to 65 to 72 %.
- The law timed in that run gives the times of its row within 5 % for
  135 of the 168 laws. 8 differ by more than 10 %: five for the
  states left out (`C1010`, `C0512`, `C0554`, `C0555`, `C0556`),
  three without a known cause (`C0038`, `C0567`, `C0610`). The shares
  of the default solver agree within 2 points for 158 laws.

**What it changes in section 6.2.** The medians of its table, as
timed, then with the figures of the copy for the 168 laws:

| Size | Laws | with a copy | share, default | share, TDLS | gain |
|---|---|---|---|---|---|
| 6 | 65 | 4 | 65, 65 | 57, 57 | 1.20, 1.20 |
| 7 | 223 | 69 | 65, 68 | 50, 55 | 0.99, 0.97 |
| 8 | 45 | 14 | 47, 64 | 29, 51 | 1.04, 1.07 |
| 9-10 | 27 | 20 | 88, 89 | 64, 65 | 1.43, 1.38 |
| 11-15 | 36 | 6 | 86, 88 | 59, 62 | 1.74, 1.84 |
| 18-21 | 66 | 46 | 78, 87 | 36, 51 | 2.27, 2.10 |
| 24-60 | 10 | 8 | 65, 78 | 27, 47 | 2.05, 1.96 |
| all | 474 | 168 | 67, 70 | 48, 55 | 1.07, 1.07 |

- The gains by size hold within 0.17. The shares of the systems are
  too low as timed, by 9 to 22 points at the median from size 18 up
  and at size 8.
- The losses of TDLS at size 7 do not come from there: 71 of the 88
  laws that lose more than 3 % hold 20 or fewer, and 86 still lose
  with the figures of the copy.
- For one law the table gives both, from the same run:
  `gpu_share_with_double` and `gpu_share_without_double`,
  `gpu_tdls_gain_with_double` and `gpu_tdls_gain_without_double`,
  with the two time ratios.

**Not known.** 47 laws that hold 2 to 20 were not timed against a
copy, nor 15 laws above 20: their copy does not iterate alike or
gives other stresses, or was timed on other states than those of the
row (`C0566`). No other card was measured: where `double` is not
slowed as it is here, these operations cost less.

## 7. Compile-time figures for NVIDIA cards

Nothing here was run. `double`, the same flags, an ordinary `nvcc -c`
for `sm_120` (RTX 5080), `sm_90` (H100) and `sm_80` (A100). Registers
and frame: `cuobjdump --dump-resource-usage` on the object, checked
against `ptxas -v`. A kernel may use 255 registers at most; what does
not fit goes to its stack frame.

### 7.1 Coverage

On `sm_120`, 796 of the 900 laws have figures with the default solver,
and 458 of the 508 with both solvers. `sm_90` has the same 458.
`sm_80` was built for 162 laws. A value of the table that was not
measured says so in `nvidia_how`: `computed` when the generated code is
that of another law up to the names, `estimated` by a model (section
7.4).

### 7.2 What the figures show

Medians on the laws compiled with both solvers, no launch bound.
Each cell: default solver / TDLS. Ceiling: laws at 250 registers or
more.

| Size | Laws | registers, `sm_120` | ceiling | frame, bytes | code, KiB | registers, `sm_90` | ceiling | code, KiB |
|---|---|---|---|---|---|---|---|---|
| 4-6 | 62 | 128 / 128 | 6 / 6 | 1456 / 1448 | 60 / 52 | 168 / 146 | 6 / 7 | 91 / 33 |
| 7 | 221 | 193 / 168 | 45 / 46 | 1752 / 1704 | 399 / 194 | 254 / 224 | 115 / 49 | 167 / 128 |
| 8-9 | 62 | 189 / 239 | 13 / 19 | 2144 / 2092 | 512 / 318 | 255 / 254 | 49 / 39 | 206 / 200 |
| 10-15 | 39 | 244 / 236 | 17 / 15 | 3032 / 2944 | 347 / 280 | 220 / 255 | 15 / 38 | 188 / 191 |
| 18-19 | 58 | 255 / 255 | 57 / 58 | 6632 / 6628 | 507 / 635 | 255 / 255 | 51 / 57 | 299 / 348 |
| 20-36 | 15 | 255 / 255 | 12 / 13 | 8152 / 8112 | 513 / 462 | 255 / 255 | 12 / 15 | 270 / 380 |

- **From 18 unknowns nearly every law is at the limit of 255.** Above
  it the registers no longer separate the laws: the frame does.
- **Registers read on one card do not hold for another.** At size 7
  with the default solver, 45 laws of 221 are at the ceiling on
  `sm_120` and 115 on `sm_90`. `sm_80` gives the registers of `sm_90`
  for 85 laws in 100.
- **The solver moves the registers both ways.** On `sm_120`, from the
  default solver to TDLS, the change is 0 at the median and between
  -29 and +30 for 8 laws in 10. The frame is 2 % smaller. The code is
  half as large at size 7 and 30 % larger at sizes 18 and 19.
- **`float` halves the pressure.** On `sm_120`, 114 registers at the
  median against 196 in `double`, half the frame, and 36 laws at the
  ceiling against 140 (434 laws, default solver).
- **The frame is far larger than the matrix** at small sizes: 4.5
  times `8 n^2` bytes at size 7, 1.7 times at size 19. The largest is
  375792 bytes for each thread (`C0440`, size 210).
- **The hypothesis matters.** The figures are those of the 3D kernel;
  the kernels of the plane hypotheses of one same law take fewer
  registers.
- Laws without a system, `sm_120`: 78 registers at the median for a
  closed form, 173 for an explicit scheme.

### 7.3 Launch bounds and settings of TDLS

The prototype sets no launch bound and has no option for one. For
these figures `__launch_bounds__(B, 1)` was added to the kernel in a
copy of a header: `B` = 256, 512 and 1024 leave 255, 128 and 64
registers. Laws of sizes 5 to 36. Each cell: medians of registers,
frame in bytes, bytes of spill stores, then the number of laws that
spill.

| Card, solver | Laws | no bound | `(256, 1)` | `(512, 1)` | `(1024, 1)` |
|---|---|---|---|---|---|
| `sm_120`, default | 46 | 253, 3336, 0, 19 | 253, 3336, 0, 20 | 128, 3808, 580, 45 | 64, 4320, 2065, 45 |
| `sm_120`, TDLS | 46 | 254, 3264, 4, 23 | 254, 3252, 8, 23 | 128, 3880, 844, 45 | 64, 4464, 3350, 45 |
| `sm_90`, default | 19 | 255, 2864, 16, 11 | 255, 2864, 16, 11 | 128, 3240, 788, 18 | 64, 3664, 2720, 19 |

- `(256, 1)` is not the same as no bound: 4 laws in 10 take more
  registers with it on `sm_120` (10 more at the median, 46 at most).
- At 128 registers nearly every law spills and the frame grows by 10 %
  at the median; at 64, by 23 % with the default solver and 28 % with
  TDLS.
- These figures say what the compiler does, not which bound is faster.

Settings of TDLS, 27 laws of sizes 6 to 36 on `sm_120`, medians:

| | defaults | tiles of 2 | tiles of 6 | a single tile | `Physical` |
|---|---|---|---|---|---|
| registers | 255 | 252 | 255 | 255 | 254 |
| frame, bytes | 4808 | 4744 | 4976 | 6576 | 4744 |
| code, KiB | 383 | 261 | 488 | 1514 | 374 |
| spill stores, bytes | 16 | 0 | 316 | 210900 | 0 |

Tiles of 2 take the fewest registers at sizes 8 to 13 (189 against
238). From size 13 the code of a single tile is 2 to 22 times larger.

### 7.4 How far to trust them

- These figures are what the compiler reports, and they repeat: the
  3099 measured rows match the log of `ptxas -v`; ten laws built again
  from their published text, with all their hypotheses and the flags
  of MFront, give the same figures; two more were generated and built
  again apart, with the same result.
- **Estimates.** Randomized trees fitted on the measures, checked on a
  quarter of the laws kept out of the fit. `sm_80` from `sm_90`:
  registers exact at the median, 2 away for nine laws in ten. `sm_90`
  from `sm_120`: 3 registers away at the median, 31 for nine in ten;
  frame within 16 %. From the generated code alone, for a law that
  does not compile: 7 registers at the median and 39 for nine in ten
  with a system; without a system the estimate says little.

## 8. Compile-time figures for AMD cards

Nothing here was run. `double`, backend `hip` of the prototype, an
ordinary `hipcc -c` of ROCm 10.1.0 (AMD clang 24) with `-O3 -std=c++20
-DNDEBUG -DTFEL_NO_RUNTIME_CHECK_BOUNDS`, for `gfx942` (MI300) and
`gfx90a` (MI200). Registers, spills, scratch memory (the stack of one
thread) and group memory are read in the notes of the code object; the
remark `kernel-resource-usage` of the compiler gives the same values.

### 8.1 Coverage

Of the 508 laws: `gfx942`, 457 measured with the default solver and
458 with TDLS; `gfx942` with a declared workgroup size of 256, 448;
`gfx90a`, 320 with the default solver and 446 with TDLS. Samples of
46 or 47 laws: a declared size of 64, `float`, TDLS with 256, `gfx90a`
with 256. A value of the table that was estimated says so in
`amd_how`.

### 8.2 What the figures show

Medians, `gfx942`, no declared workgroup size unless said. Scratch in
bytes, code in kB.

| Size | Laws | vector spills | scratch | code | registers, 256 | scratch, 256 | TDLS: vector spills | scratch | code |
|---|---|---|---|---|---|---|---|---|---|
| none | 274 | 0 | 0 | 5 | | | | | |
| 4-6 | 61 | 67 | 1464 | 41 | 209 | 1240 | 90 | 1640 | 29 |
| 7 | 221 | 106 | 1808 | 74 | 226 | 1504 | 154 | 2176 | 56 |
| 8-9 | 62 | 68 | 2484 | 80 | 234 | 2224 | 378 | 3184 | 82 |
| 10-14 | 38 | 177 | 3516 | 58 | 240 | 3152 | 383 | 4272 | 96 |
| 15-21 | 64 | 172 | 7528 | 96 | 272 | 6176 | 346 | 8608 | 193 |
| 24-60 | 11 | 374 | 8392 | 121 | 258 | 7872 | 381 | 9184 | 313 |

- **Without a declared workgroup size the registers separate
  nothing.** 420 of 457 laws stop at 128 vector registers: the
  compiler assumes groups of 1024 threads. The spills separate the
  laws weakly (rank correlation with the size: 0.29), the scratch
  bytes best (0.74).
- **With a declared size of 256 the registers do separate them**:
  227 at the median, up to 512, and 409 of 448 laws spill no vector
  register, against 29. The scratch falls by 17 % only. On the
  sample, a declared size of 64 needs the same registers and scratch
  as 256.
- **Group memory.** In 343 of 457 laws the compiler moves small arrays
  of the stack to the memory of the group, up to 32 bytes for each
  thread of the declared size: 32768 bytes for a group without a
  declared size, 8192 with 256, 2048 with 64. The prototype declares
  none.
- **TDLS at its defaults.** Without a declared size: more vector
  spills in 339 laws of 457 (1.4 times at the median) and 16 % more
  scratch. With 256, on 47 laws: the same scratch and 15 % more
  registers. The code is 0.75 times as large up to size 7 and 2 to
  2.6 times larger from size 15.
- **`float`**: half the scratch.
- **The stack has a limit** of 131056 bytes: `C0440` (size 210) builds
  on neither card.
- **Against nvcc.** The scratch over the frame of `sm_120`: 1.04 at
  the median, rank correlation 0.95. The two compilers order the laws
  alike by stack.
- **`gfx90a` against `gfx942`** (320 laws): same limit of 128
  registers, same scratch, 1.4 times more code.

### 8.3 How far to trust them

- The figures are what the compiler reports, and they repeat: 30
  builds drawn over the settings were made again with equal figures,
  and one more was generated and built apart with the same result. On
  five laws the linked library holds the same code object as the
  `hipcc -c` build.
- **They belong to a compiler version.** One law has 118 vector spills
  with clang 24 and 572 with clang 17.
- **Estimates.** A regression on the generated code and on the figures
  of `gfx942`, checked on a quarter of the laws kept out of its fit:
  the scratch of `gfx90a` is within 5 % for nine laws in ten. For a
  law that the compiler refuses, the estimate gives an order of
  magnitude, and its vector spills should not be used.

## 9. Laws that cannot be measured as published

- **For a GPU.** 99 of the 900 laws do not compile with nvcc; hipcc
  refuses 100, of which 96 are the same. By cause, for nvcc:

| Cause | Laws |
|---|---|
| the law throws a C++ exception, or prints | 24 |
| a header, a library or a template of its project is missing | 34 |
| the file does not compile for the CPU either | 7 |
| the law calls a CPU function of its own or of an external code | 13 |
| the law calls `tfel::raise` or `raise_if` | 7 |
| a static variable is set at run time | 5 |
| a function of TFEL has no device version | 6 |
| refused by nvcc only | 2 |
| reads a counter that only TDLS creates | 1 |

- **A silent case.** When a function without a device mark is called
  from a kernel through a template, nvcc only warns, and the kernel
  comes out empty: it returns success and writes nothing. The compile
  figures above were taken with that warning turned into an error. 11
  laws were found emptied in the timed builds of the first campaign.
  `tfel::raise_if` alone empties 4 of them; 6 call a function of
  their own text without a device mark, and one calls two functions
  of TFEL without one. They are timed now, the 4 as published and the
  7 once the functions are marked (section 6.1). 29 measured laws
  were checked sound, the others were not checked one by one.
- **On CPU.** 25 of the 508 laws do not build, are not generated or
  cannot run as published (section 5.1). 3 more run only once their
  file is corrected: a misspelt constant (`C0086`, `C1095`), and an
  integration variable that never gets a value (`C0221`), with which
  two runs of the same states do not iterate alike.
- **No converging state.** On CPU, 2 laws are written to fail. 19
  others had no converging state with the first loadings and have one
  now: each time a property, an initial variable or an external
  variable had no meaningful value (section 5.1). On the card, 17
  laws had none with the first states: 2 are the laws written to
  fail, the 15 others run now, 2 of them once their constants are in
  MPa (section 6.1). The states were at fault each time: they did not
  converge in `double` either.
- **`float`.** 51 of the laws measured on the card hold constants
  that are zero in `float`, with no message. In 4 others the third
  power of a stress in Pa overflows a `float` near the yield stress
  (`C0169`, `C0701`, `C0702`, `C1205`). Three crystal laws take the
  exponential of an activation energy over kT: at the 50 K of their
  test it is zero in `float` and nothing flows. Three build matrices
  that hold NaN, which the default solver accepts (section 6.4). With
  `C1010`, when the compiler fuses multiplications and additions,
  only the elastic states converge in `float` (one iteration at every
  amplitude); without the fusion its plastic states converge, in 17
  iterations. About 20 others mix
  `double` literals with the numerical type and do not compile in
  `float` as written. 178 of the laws timed on the card compute more
  than 20 operations in `double` in their `float` kernel, most often
  because of a literal without a suffix (section 6.5).

## 10. Accuracy of the solvers on the systems of the laws

The systems that the laws solve were captured on CPU, in `double`:
55791 systems of 444 laws. Each was solved by the default solver, by
TDLS at its defaults and by TDLS with a single tile, and the backward
error of each solve was computed.

- The default solver and the single tile stay at `8e-16` or better on
  every law.
- TDLS at its defaults is above `1e-14` for 5 laws: `C0136` (`6e-10`),
  `C1105` (`2e-10`), and three crystal laws of size 18 (`1e-13` to
  `4e-13`). In those systems a pivot near 1, found in its tile, is
  kept above entries of `1e6` to `1e9` further down the column: the
  search leaves the tile only below `oot_pivot_threshold`, an absolute
  value (`1e-10` in `double`).
- For `C0566`, TDLS at its defaults declares 11 systems of 642
  singular; the default solver and the single tile declare none.
- In the timed runs neither solver is the safer: on 293 synthetic
  loadings, TDLS alone fails to converge on one point of 5 laws, the
  default solver alone on one point of 4.
- What these systems look like (scaling, structure, conditioning) was
  not described law by law.

## 11. How the inventory was checked

- **Three inventories, then one.** Three searches and readings were
  made apart. They agreed on the facts but for 336 values, each
  settled afterwards with the line of generated code that proves it.
  Their shares of time did not agree, by 20 to 50 points for one same
  law: loadings, iterations, flags and what was counted all differed.
  The vocabulary of section 2 comes from there, and every time of this
  document follows it.
- **The facts, read twice.** 68 laws drawn at random over the kinds
  were read a second time in generated code, without sight of the
  table. Language, integration, algorithm: equal on 68. Size, Jacobian,
  tangent system: equal on 67. Right-hand sides: on 66. The three
  differences are conventions (a scalar Newton loop written by hand
  counted as size 0 or 1; an inverse of the tangent operator that is
  not that of the Jacobian; a law that has no 3D).
- **The list.** The recount of section 1.
- **The times.** The tables of sections 5 to 8 were recomputed from
  the rows of the table. 52 rows drawn at random were compared with
  the raw records of the runs. A sample was timed again on the quiet
  machine (sections 5.4 and 6.4). 26 laws on CPU and 16 on the card were
  timed a second time, apart and without sight of the table (same
  sections).
- **The regime of the loadings.** On CPU, the loadings of the laws
  that iterate little were examined point by point, and 35 laws were
  timed again on a loading that leaves their elastic regime (section
  5.4), then their operations counted again. The new rows were
  compared with the raw records of the runs, and the first loading,
  counted a second time, gave the counts of the table to the unit.
- **The regime of the states of the card.** 109 laws were examined
  state by state and 41 timed again on states that leave their
  elastic regime (section 6.4). The new rows were compared with the
  raw records of the runs, and the fraction of the first states in
  the other regime was computed a second time for 96 laws: equal but
  for 2 laws, where the criterion is another variable of the law.
- **The laws without a time.** The 50 laws that the first campaign
  could not time on CPU were taken up one by one: 23 are timed now,
  the 27 others have their cause (section 5.1). The new rows were
  compared with the raw records, the corrections with the sources.
- **The laws without a time on the card.** 34 laws that the first
  campaign could not time on the card were taken up one by one: 19
  are timed as published, 13 with a change, 2 are written to fail
  (section 6.1). Three laws were timed again on corrected states. The
  280 new rows were compared with the raw records of the runs, the
  fraction of the states in the other regime was computed a second
  time for 33 laws, and a second pass of the whole campaign gave the
  same times within 2.3 %. The matrices with NaN of section 6.4 were
  counted again from the records kept for each matrix.
- **Double precision in the `float` kernels.** The 1112 counts of
  section 6.5 were compared with the instructions recorded for each
  kernel, and with a count made apart on other builds of 117 laws:
  equal. The 864 rows of the times with and without `double` were
  compared with the raw records of the runs, and the time of the law
  in these runs with the time of its row (section 6.5).
- **Rows timed with the display on.** The comparison above showed
  them. The 76 times taken again were compared with the raw records
  of the runs, and their states, iterations and registers with those
  of the first campaign: the same.
- **The compile-time figures.** Sections 7.4 and 8.3.

## 12. Limits

- One machine, one processor, one card, one version of each compiler.
  Section 5.2 shows what one compiler changes.
- The times rest on the prototype of the interface `generic-parallel`,
  not on a release of TFEL.
- No time on an AMD card, nor on an NVIDIA card other than the RTX
  5080: for them the inventory gives what the compiler needs, which is
  not a time.
- The loadings are synthetic for 344 laws on CPU and for every law on
  the card. A share depends on the loading through K; the parts let it
  be computed for another K.
- A share and a gain belong to the regime that the loading reaches.
  On CPU the regime was examined for the laws that iterate little and
  for a sample of the others (section 5.4): `cpu_regime` says which.
  On the card likewise (section 6.4, `gpu_regime`): the 271 laws that
  were not examined all run above 2.05 iterations, and 1 law in 15 of
  a sample of them had stayed elastic.
- On the card the new states of 8 laws leave the elastic regime on
  56 to 73 % of the states only, and 20 laws have a property, an
  initial value or a time step set by hand (`gpu_loading_detail`).
- On the card 13 laws are timed with a change of their text, of
  their constants or of TFEL (section 6.1), and 3 with a parameter or
  a flag changed (section 6.4). `gpu_status` names each change.
- For 10 of the 23 laws timed last on CPU, a property, an initial
  value or an external variable was chosen by hand, no file giving
  one: their share depends on it (`cpu_loading_detail`).
- 57 of the laws measured on CPU run on material properties guessed
  from their names, no file giving values, and were not examined
  (`cpu_loading_detail`, `cpu_regime`). They iterate, but nothing
  says that their state is one the law is meant for. Three laws were
  given the state of a test afterwards: their share moved by less
  than 5 points. On the card, 72 laws run on properties taken from
  other laws or chosen by hand and were not examined either.
- On the card the external variables that no file sets are at 0, as
  they were on CPU; only the laws examined for their regime and those
  of the second campaign were looked at.
- On the card, the share of the linear systems is poorly known below
  size 9 (section 6.4).
- On the card the `float` kernel of 178 laws computes a part in
  `double`, which this card runs slowly: their share is too low as
  timed. Section 6.5 gives it without these operations for 168 laws.
- The settings of TDLS were tried on samples of 17 to 29 laws, one
  knob at a time, then a few together. They are not a tuning.
- Of the 384 laws of size 1 to 3 or without a system, 77 were timed on
  CPU, with the default solver, and none on the card.
- Nested behaviours and the inverses written in a law keep the default
  solver in the TDLS variant.
- 3D only. Other hypotheses give smaller systems and fewer registers.
- Not done: the MTest points replayed on the card, the second tier of
  near copies on the card, most of `sm_80`, 137 laws on `gfx90a` with
  the default solver.

## 13. The table

`mfront_behaviours.tsv`: tab-separated, one header line, one row for
each of the 1222 texts, 144 columns. `unknown`: the value is not
known. `not_applicable`: it has no meaning for that row. The rows of
near copies carry their own figures when they were measured.

- **Identity.** `id`, `behaviour`, `same_as`, `category`, `places`,
  `copies` (number of files with that text), `paths` (one path for
  each place, as `place:path`).
- **Facts** (section 3). `dsl`, `bricks`, `integration`, `algorithm`,
  `jacobian`, `newton_size_3d`, `newton_size_by_hypothesis`,
  `tangent_system`, `tangent_right_hand_sides_3d`, `other_systems`,
  `nested`, `state_bytes_3d`, `mtest_files`, `generates`,
  `generates_gpu`.
- **CPU** (section 5), in cycles. `cpu_loading` (`mtest` or
  `synthetic`), `cpu_loading_detail` (the test file, or the amplitude
  and where the properties come from), `cpu_iterations` (mean K),
  `cpu_regime` (`single
  regime`, `reached`: the loading goes through the other regime of the
  law, or `not checked`), `cpu_regime_points` (points of the loading
  in the other regime, in %). Then for `gcc` and `clang`,
  with the default solver: `cpu_<c>_cycles` (one integration),
  `cpu_<c>_fixed`, `_residual`, `_solve`, `_tangent_solve`,
  `_tangent_rest`, `_other_solve` (the parts), `cpu_<c>_share` (at the
  K of the loading, in %), `cpu_<c>_share_at_3`,
  `cpu_<c>_share_second_method`. With TDLS at its defaults:
  `cpu_<c>_tdls_cycles`, `cpu_<c>_tdls_solve`, `cpu_<c>_tdls_share`,
  `cpu_<c>_tdls_share_at_3`, `cpu_<c>_tdls_gain_solve`,
  `cpu_<c>_tdls_gain` (the whole integration, at equal K).
  `cpu_status`. For the laws of the `ImplicitFiniteStrain` language
  the systems of the tangent operator are counted in `other_solve`.
- **Operations** (section 5). `flops_iterations` (K of the point
  counted), `flops_fixed`, `flops_residual`, `flops_solve`,
  `flops_tangent_solve`, `flops_tangent_rest`, `flops_other_solve`,
  `flops_total` (one integration at that K), `flops_tdls_solve`.
- **RTX 5080** (section 6), `float`. `gpu_iterations`,
  `gpu_converged_fraction`, `gpu_ns` (one integration, default
  solver), `gpu_share` (counters, at the K of the loading, in %),
  `gpu_share_at_3`, `gpu_share_second_method`, `gpu_tdls_ns`,
  `gpu_tdls_iterations`, `gpu_tdls_share`, `gpu_tdls_gain`,
  `gpu_registers`, `gpu_frame_bytes`, `gpu_tdls_registers`,
  `gpu_tdls_frame_bytes`, `gpu_loading_detail` (the states and where
  the properties come from), `gpu_regime` and `gpu_regime_states` (as
  `cpu_regime`, in % of the states), `gpu_double_operations`
  (additions, multiplications and fused operations in `double` in the
  kernel with the default solver), `gpu_double_time_ratio` and
  `gpu_tdls_double_time_ratio` (time of the law over that of a copy
  without `double`, in one run), `gpu_share_with_double`,
  `gpu_share_without_double`, `gpu_tdls_share_with_double`,
  `gpu_tdls_share_without_double`, `gpu_tdls_gain_with_double`,
  `gpu_tdls_gain_without_double` (the law and its copy in that run;
  section 6.5), `gpu_status` (with any change made to the law or to
  its states, the states left out of that run, a first time taken
  with the display on).
- **NVIDIA, compiled only** (section 7), `double`, no launch bound.
  For `sm120`, `sm90` and `sm80`: `<card>_registers`,
  `<card>_frame_bytes`, `<card>_code_bytes`; with TDLS for `sm120` and
  `sm90`: `<card>_tdls_registers`, `<card>_tdls_frame_bytes`,
  `<card>_tdls_code_bytes`. `nvidia_how` says which of them are
  `measured`, `computed` or `estimated`. `nvidia_status`.
- **AMD, compiled only** (section 8), `double`, no declared workgroup
  size. For `gfx942` and `gfx90a`, with the default solver and with
  TDLS (`_tdls_`): `<card>_vector_registers`, `<card>_vector_spills`,
  `<card>_scalar_spills`, `<card>_scratch_bytes`, `<card>_group_bytes`
  (memory of the group), `<card>_code_bytes`. With a declared size of
  256, default solver: `gfx942_size256_vector_registers`,
  `gfx942_size256_vector_spills`, `gfx942_size256_scalar_spills`,
  `gfx942_size256_scratch_bytes`, `gfx942_size256_group_bytes`.
  `amd_how`, `amd_status`.

The rows of the samples (settings of TDLS, launch bounds, blocks,
`-O2`, `float` on AMD) are not in the table: sections 5.3, 6.3, 7.3
and 8.2 give their medians.

## 14. The places

The key of a place is what the column `places` holds. The commit is
the one that was read. Ids: texts found there; only: texts found in
that place alone. The prototype keeps its own trees of TFEL, of
MFEM-MGIS, of their examples and of MM-OPERA-HPC, so few texts are in
those repositories alone. In `mmm-gpu-proto` the paths under `mgis/`
are those of MGIS with the patches of the prototype applied; its other
paths are in the repository.

| Place | Repository or record | Commit, date | Ids | Only |
|---|---|---|---|---|
| `mmm-gpu-proto` | https://github.com/trsxvz/MMM-GPU-Proto | 5d53314 2026-12-19 | 765 | 91 |
| `tfel` | https://github.com/thelfer/tfel | 5055890 2026-12-27 | 698 | 62 |
| `MFrontGallery` | https://github.com/thelfer/MFrontGallery | 97ede8a 2026-11-20 | 59 | 9 |
| `vscode-mfront` | https://github.com/maxence-wz/vscode-mfront | c5de4a8 2026-11-20 | 55 | 22 |
| `nagelt-MFrontGallery` | https://github.com/nagelt/MFrontGallery | 5a0c110 2025-05-23 | 51 | 1 |
| `or-test` | https://github.com/Irvise/or-test | a8e46ba 2026-12-23 | 48 | 44 |
| `code_aster` | https://gitlab.com/codeaster/src | 059ac99 2026-12-24 | 45 | 45 |
| `lpec-ai-services-code_documentation` | https://github.com/lpec-ai-services/code_documentation | 6f1ebee 2026-12-18 | 34 | 1 |
| `ogs` | https://github.com/ufz/ogs | 1a78a37 2026-12-24 | 32 | 32 |
| `mgis` | https://github.com/thelfer/MFrontGenericInterfaceSupport | 718cf7d 2026-12-22 | 31 | 7 |
| `jax2mfront` | https://github.com/marius-duvillard/jax2mfront | 56a7490 2026-08-31 | 19 | 19 |
| `MGISdev` | https://github.com/Julien30127/MGISdev | de2b3bf 2026-03-30 | 18 | 0 |
| `mfem-mgis-examples` | https://github.com/thelfer/mfem-mgis-examples, https://github.com/latug0/mfem-mgis-examples | 06d23f3 2026-10-16, 61fdc40 2026-11-20 | 15 | 0 |
| `kinematics-driven-316l-strain-reconstruction` | https://github.com/jeffwitz/kinematics-driven-316l-strain-reconstruction | e520057 2026-10-15 | 14 | 14 |
| `rustfront` | https://github.com/Pyrucast/rustfront | bd55cfc 2026-12-21 | 12 | 12 |
| `psd` | https://github.com/mohd-afeef-badri/psd | 3ccfe97 2026-12-21 | 12 | 12 |
| `dolfinx_materials` | https://github.com/bleyerj/dolfinx_materials | 3fa1688 2026-04-12 | 12 | 9 |
| `or-benchmark` | https://github.com/Irvise/or-benchmark | 307c30d 2026-12-09 | 10 | 6 |
| `mfem-mgis` | https://github.com/thelfer/mfem-mgis | c495fbd 2026-12-27 | 10 | 2 |
| `code_aster_phase_field_models` | https://github.com/giuseppeabbiati1984/code_aster_phase_field_models | c8d3812 2026-08-05 | 10 | 0 |
| `zenodo-21503467` | https://zenodo.org/records/21503467 | record | 10 | 0 |
| `mofem` | https://bitbucket.org/mofem/mofem-cephas | cdc184a 2026-09-18 | 9 | 7 |
| `morphoGen` | https://github.com/jdirr/morphoGen | 5ca2c21 2026-12-27 | 8 | 8 |
| `dolly` | https://github.com/fparisio/dolly, https://github.com/mcacace/dolly | 5734971 2021-10-14, d67a430 2021-10-12 | 7 | 6 |
| `alouette` | https://github.com/tbarani/alouette | bdbc1f8 2026-12-24 | 6 | 6 |
| `formation-mfront-2022` | https://github.com/SRaude/formation-mfront-2022 | dc1b5b8 2022-10-17 | 6 | 6 |
| `mofem-mfront_interface` | https://bitbucket.org/mofem/mfront_interface | 05dbb63 2021-10-02 | 6 | 6 |
| `kuateric-MFrontGallery` | https://github.com/kuateric/MFrontGallery | d5e10a5 2023-09-05 | 5 | 5 |
| `fenicsx-mfront-gallery` | https://github.com/Navier-Geotechnique/fenicsx-mfront-gallery | 8738582 2026-07-21 | 4 | 3 |
| `mm-opera-hpc` | https://github.com/rprat-pro/mm-opera-hpc | 4a4f87c 2026-11-20, cf2476f 2026-11-20 | 4 | 2 |
| `WeaknessPlaneModel` | https://github.com/mehranqsb/WeaknessPlaneModel | c6ed93f 2025-07-01 | 4 | 3 |
| `MFEM-MGIS-Ballistic` | https://github.com/Julien30127/MFEM-MGIS-Ballistic | 0b3afc9 2026-07-27 | 3 | 2 |
| `diskpp` | https://github.com/wareHHOuse/diskpp | 45cdba7 2026-09-24 | 3 | 2 |
| `dune-mgis` | https://github.com/thelfer/dune-mgis | 75e9c18 2020-05-11 | 3 | 3 |
| `fenicsx-dynamic-phasefield-fracture` | https://github.com/lmersel/fenicsx-dynamic-phasefield-fracture | a471bc1 2026-01-10 | 3 | 3 |
| `AlirezaBGE-MFrontGallery` | https://github.com/AlirezaBGE/MFrontGallery | ed3abaf 2022-03-10 | 3 | 3 |
| `latinfe` | https://github.com/basileMarchand/latinfe | 38aa25b 2026-12-15 | 2 | 2 |
| `FFTix` | https://github.com/Antoine2022/FFTix | 1a60ac9 2026-10-15 | 2 | 2 |
| `SPFEM` | https://github.com/cenguo/SPFEM | ca57b4e 2021-09-04 | 2 | 1 |
| `Notch-Plasticity-Damage` | https://github.com/mrkearden/Notch-Plasticity-Damage | e544ce4 2026-05-06 | 2 | 1 |
| `mfront-gent` | https://github.com/lacorrep/mfront-gent | 2d86246 2026-11-21 | 2 | 2 |
| `TP_MEALOR` | https://github.com/MEALORII/TP_MEALOR | cb845b9 2023-09-08 | 2 | 2 |
| `HoekBrown-MFront` | https://github.com/mehranqsb/HoekBrown-MFront | d28b62a 2025-12-20 | 2 | 2 |
| `dfn-geos-workbench` | https://github.com/sadafiiman/dfn-geos-workbench | c952f61 2026-12-15 | 2 | 2 |
| `FM1-PETSc` | https://github.com/mehranqsb/FM1-PETSc | 4e36f4c 2025-06-17 | 2 | 1 |
| `MFrontLaws` | https://github.com/ngrilli/MFrontLaws | 07660bd 2024-01-31 | 1 | 1 |
| `RailTrackModellingToolbox` | https://github.com/jcugnoni-heig/RailTrackModellingToolbox | e4c36b2 2022-08-28 | 1 | 0 |
| `mauriceam-toolbox` | https://github.com/mauriceam/toolbox | a0f85d1 2024-10-28 | 1 | 0 |
| `3D-HoekBrown-TC` | https://github.com/mehranqsb/3D-HoekBrown-TC | 8f1b590 2024-04-30 | 1 | 1 |
| `oofem` | https://github.com/oofem/oofem | 7e2b8bb 2026-12-10 | 1 | 1 |
| `MFrontInterface.jl` | https://github.com/JuliaFEM/MFrontInterface.jl | b10ee72 2019-11-06 | 1 | 1 |
| `tammas` | https://github.com/Chanee2/tammas | 8ccadcd 2026-01-20 | 1 | 0 |
| `FailureCriteria` | https://github.com/thelfer/FailureCriteria | 2a2ece2 2026-03-05 | 1 | 1 |
| `compare_mgis_mtest` | https://github.com/NsmKsm/compare_mgis_mtest | d77565c 2024-09-19 | 1 | 1 |
| `zenodo-5575930` | https://zenodo.org/records/5575930 | record | 1 | 1 |
| `numgeo-mgis` | https://github.com/thelfer/numgeo-mgis | 10d4c8e 2025-01-29 | 1 | 1 |
| `madnex` | https://github.com/thelfer/madnex | 01a32f7 2026-11-15 | 1 | 1 |
| `FENixCSx` | https://github.com/mhpierre/FENixCSx | b6bd99e 2025-02-04 | 1 | 0 |
| `arcanefem` | https://github.com/arcaneframework/arcanefem | 84eb151 2026-12-23 | 1 | 1 |
| `envinf-MFrontGenericInterfaceSupport` | https://github.com/envinf/MFrontGenericInterfaceSupport | 273d02f 2022-06-17 | 1 | 1 |
| `IvanYashchuk-MFrontGenericInterfaceSupport` | https://github.com/IvanYashchuk/MFrontGenericInterfaceSupport | 8b5989f 2020-01-28 | 1 | 1 |
