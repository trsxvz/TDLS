# MFront behaviours: the inventory

Author: Tristan Chenaille. State of 2026-12-29 for the facts and the
measures, of 2027-01-01 for the list of texts.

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
- **The search of 2027-01-01.** The first four did not use the code
  search of GitHub, and missed texts. A fifth one went through:
  - the code search and the repository search of GitHub, and every
    branch of the 18 295 repositories that they led to;
  - the forks, the pull requests, and the repositories of the people
    and organisations met: 26 590 repositories;
  - 336 other hosts of repositories and the Software Heritage
    archive: 141 724 repositories;
  - 5565 data records, packages, container images, forum topics and
    tickets.
  It met 1093 texts that the table did not hold.
- **What enters the table.** A text that a public place holds today:
  on its default branch or on another one, in a pull request, in a
  release, in a version of a record or of a package. 896 of the 1093
  are in that case. The 197 others exist only in repositories closed
  since, which the Software Heritage archive keeps: they are left
  out. So are 824 texts that exist only in past commits. Two of the
  896 are not rows: a picture from which a row was already made, and
  a madnex file, which is a binary container. One text comes from
  the archive of AMITEX_FFTP, which its site gives against a name and
  an e-mail address. That makes 895 rows.
- **A row is a text.** Two files are the same text when they are equal
  once comments and layout are removed. There are 2117 texts, with the
  ids `C0001` to `C2117`: 1222 from the first four searches, 895 from
  the fifth. An id is a key of this table and nothing more.
- **Rows to fill.** The 895 rows of the fifth search, `C1223` to
  `C2117`, hold a name and a provenance. Every other column holds
  `to_do`: nothing was generated, read or measured on them. Every
  count and every figure of this document is on the 1222 other rows.
  A comparison of tokens alone, which is the rule of the near copies
  without the facts, was made on 894 of them: 206 have the code of
  one of the 1222 rows but for the name and the numerical values, 360
  bear the name of one and 80 % of its tokens, and the 328 others
  make 258 groups under the same rule. These are candidates: the
  facts are needed to decide.
- **Provenance.** The column `provenance` names, for every row, the
  places where its text was read: address, what was read, path.
  Section 13 gives its form.
- **Near copies.** Many texts differ from another by a name, a
  numerical value or one option. The column `same_as` gives the id
  that a text copies, under one rule: the facts of section 3 are equal
  and the code is equal but for name, comments, layout and numerical
  values; or the names and the facts are equal and 80 % of the tokens
  are common, in order. Under that rule the 1222 texts of the first
  four searches are 1044 behaviours. With 70 % or 90 % they would be
  1032 or 1058.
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
  The other rows of the first four searches are 118 generator tests,
  21 editor tests, 5 fragments, and the near copies.
- **Not listed.** Files of MFront that are not behaviours: 86 models
  and 107 material properties were met. So were 29 fragments quoted in
  pages, and 213 pages, notebooks and patches that quote a law listed
  here.
- **Not read.** One data record could not be opened
  (`doi:10.57745/KAFO01`, one file). On GitHub: the tags, the files
  of releases, the `.7z` and `.rar` archives. Elsewhere: the hosts
  that turn programs away or did not answer (codeberg.org, gitee.com,
  git.rwth-aachen.de, gitlab.ethz.ch, codebase.helmholtz.cloud,
  gricad-gitlab, plmlab, and the GitLab hosts of BRGM, CEMEF, LRZ,
  DLR, CEA and ASNR), the code of gitlab.com, which has no search
  without an account, three repositories that ask for an account, 44
  Dataverse sites, seven archives over 500 MB and 36 image layers
  over 400 MB. Of the projects listed on whole GitLab hosts, 36 219
  were not tried and 14 956 refused. Madnex files were not searched.
  So the table holds every text that the searches found, not every
  text that exists.
- **A recount.** Every file of every clone of the first four searches
  was searched again for the keyword afterwards: 5547 files hold it,
  and no `.mfront` text of those clones is missing from the table but
  two files of one fork, which copy rows of the table.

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
  K + 1 factorizations, K substitutions of one column, and one
  substitution of all the columns of the tangent operator, 6 in 3D.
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
  a law of size 7 in 3D has size 5 in plane strain. For the 508 laws:

| Hypothesis | 4 | 5 | 6 | 7 | 8, 9 | 10 to 15 | 16 to 21 | 24 and more | Laws |
|---|---|---|---|---|---|---|---|---|---|
| 3D | 0 | 0 | 69 | 233 | 70 | 50 | 73 | 13 | 508 |
| plane strain | 61 | 212 | 48 | 21 | 36 | 27 | 10 | 2 | 417 |
| axisymmetry | 61 | 210 | 48 | 21 | 36 | 27 | 10 | 2 | 415 |
| generalised plane strain | 61 | 212 | 48 | 21 | 36 | 27 | 10 | 2 | 417 |
| plane stress | 4 | 43 | 126 | 29 | 3 | 26 | 0 | 0 | 231 |

- 81 of the 508, mostly crystals, have 3D only, and 10 more (`C0830`
  to `C0839`) 3D and plane stress only. Plane strain, generalised
  plane strain and axisymmetry always give the same size. Of the 417
  laws that have generalised plane strain, 273 have size 4 or 5
  there, sizes that 3D does not have: 7 becomes 5 for 212 laws, 6
  becomes 4 for 61. Plane stress adds one unknown to plane strain for
  213 laws of 221.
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
- **The tangent operator in one call.** TFEL `master` solves the
  columns of the tangent operator in one call since 2026-12-21 (option
  `simultaneous_substitutions` of `@LinearSystemSolver`, true by
  default): one substitution whose right-hand side is a matrix with the
  default solver, one call of `substitute_canonical` with TDLS. The
  prototype solves them one at a time. The call of `master` was put in
  the place of that loop in the generated code, and nothing else was
  changed. The functions that solve the columns were then compared,
  statement by statement, with those that the MFront of `master`
  (commit `5055890f1`) writes for the same files, with both solvers: no
  difference, on the 546 texts timed on CPU that solve several columns
  or take an inverse, and on the 514 texts of the card whose code
  changes. Section 5.5 tells what this changed. The figures that were
  not taken again say so where they stand, and section 12 lists them.
- **TDLS at its defaults**: tiles of 4, right-looking, `Logical` row
  interchange. These are the defaults of commit `ed52419`: since then
  TDLS searches the pivot in the whole column, no longer in the tile
  first (`pivot_search = InColumnDeferred`), and
  `relative_pivot_threshold` is 1, no longer 0.1. Other settings were
  tried on samples (sections 5.3, 6.3 and 7.3). `Physical` and the code
  generation knobs were not options of the keyword then: the constant
  of the generated code was edited. Since 2026-12-31 TFEL `master` has
  an option for every knob but `layout`.
- **Machine.** One Ryzen 7 9800X3D and one RTX 5080. One version of
  each compiler: GCC 15.3, Clang 22 (with the standard library of
  GCC 13), nvcc 13.0, hipcc of ROCm 10.1.
- **A time is taken on code built for the device that runs it.** The
  figures for other GPUs (sections 7 and 8) are read at compile time:
  nothing built for them was run.
- **Load.** The times with the single call were taken in one series of
  runs: on CPU under a load of 1 to 8, on the card with the display
  off. The rows of the CPU whose code does not change were timed again
  in the same series, a part of them under a load of up to 29 (section
  5.4): the table holds no older time of the CPU. On the card 42 rows,
  31 of them laws, keep an earlier time, for their code did not change:
  15 had the single call from the start, 27 solve no column or take an
  inverse. The samples that were not timed again say so where they
  stand. These older times were taken on a loaded machine. Sections 5.4
  and 6.4 say what this does to them. "The first campaign" is the one
  whose times were published first, with the columns of the tangent
  operator solved one at a time; laws that it left without a time were
  taken up later (section 5.1). On the card "the second campaign" is
  the one that took them up (section 6.1).

## 5. Times on CPU

`double`, flags `-O3 -march=x86-64-v3 -DNDEBUG -std=c++20
-DTFEL_NO_RUNTIME_CHECK_BOUNDS`, one core. The unit is the cycle of the
time stamp counter.

- **The tangent operator.** 526 rows of the table were timed again
  with its columns solved in one call; `cpu_status` names them. The
  175 others were timed again as they were, for nothing changes in
  their code: 15 had the single call from the start, 5 take an
  inverse, 12 of sizes 1 to 3 have a single right-hand side, and 143
  have no tangent system.
- **Total.** Time of one integration with no clock inside: six passes
  in two runs, nine in three runs for 89 rows whose runs differed by
  more than 4 %, the smallest kept.
- **Parts.** A clock read at each change of phase, its own cost
  removed. On 107 laws of the first campaign, `fixed + (K + 1)
  residual + K solve + tangent_solve + tangent_rest + other_solve`
  gives the time of the points with K of 2 or more within -8 to 0 %,
  and their share within 3 points. On 11 rows (`C0311` to `C0313`,
  `C0317` to `C0319`, `C0527`, `C0552`, `C0554`, `C0555`, `C0758`) the
  parts fall 10 to 28 % under the total with GCC, and on all of them
  but `C0527` 12 to 30 % with Clang: a share computed there from the
  parts is up to 12 points above that of the table.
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
| 4 to 6 | 66 | 1.0 | 59 | 44 | 2.32 | 1.40 (1.08 to 1.77) | 53 | 60 | 0.69 | 0.85 (0.81 to 0.95) |
| 7 to 9 | 294 | 2.8 | 47 | 36 | 1.80 | 1.18 (1.06 to 1.42) | 33 | 41 | 0.69 | 0.90 (0.80 to 0.97) |
| 10 to 13 | 36 | 2.7 | 65 | 63 | 1.50 | 1.11 (1.02 to 1.27) | 56 | 56 | 1.06 | 0.99 (0.92 to 1.03) |
| 14 to 17 | 5 | 4.4 | 81 | 78 | 1.43 | 1.16 (1.15 to 1.19) | 71 | 67 | 1.13 | 1.01 (0.97 to 1.06) |
| 18 to 21 | 67 | 3.5 | 53 | 44 | 1.42 | 1.09 (1.01 to 1.25) | 50 | 43 | 1.25 | 1.06 (1.01 to 1.18) |
| 22 to 36 | 10 | 2.8 | 46 | 38 | 1.54 | 1.17 (1.08 to 1.44) | 46 | 45 | 1.31 | 1.07 (1.01 to 1.37) |
| 60, 210 | 2 | 12.7 | 88 | 88 | 1.55 | 1.36 | 86 | 86 | 1.75 | 1.55 |
| all | 480 | 2.7 | 52 | 40 | 1.76 | 1.17 (1.04 to 1.45) | 42 | 45 | 0.72 | 0.92 (0.81 to 1.05) |

- **The share is large and spread.** With the default solver and GCC
  the linear systems take 18 to 71 % of the integration for 8 laws in
  10, 52 % at the median; with Clang 13 to 62 %, 42 % at the median.
  Size does not order it: the median is 59 % at sizes 4 to 6, 47 % at
  sizes 7 to 9 and 65 % at sizes 10 to 13.
- **The Jacobian separates the laws more than the size.** With GCC, an
  analytical Jacobian gives a share of 58 % and a gain on the whole of
  1.23; a numerical one, 21 % and 1.09.
- **The compiler changes the answer.** With GCC, TDLS wins on `solve`
  for the 478 laws that have one, and by more than 3 % on the whole for
  434 of the 480. With Clang, TDLS at its defaults loses up to size 9:
  on `solve` for the 358 laws of 360 that have one, and by more than
  3 % on the whole for 327. From size 14 up it wins on 76 laws of 84,
  by more than 3 % on 52. Up to size 9 GCC makes the `solve` of the
  default solver slow, 1.5 times that of Clang at the median, and Clang
  makes the defaults of TDLS slow, 1.8 times that of GCC. On the whole
  the default solver built by Clang takes 1.28 times the time of TDLS
  built by GCC at the median of the 480 laws, and 1.03 times that of
  the default solver built by GCC.
- **The gain is not in the operations.** At sizes 7 to 9 one solve
  counts 349 operations with the default solver and 313 with TDLS.
- **Six laws lose more than 3 % on the whole with GCC**: `C0469`
  (0.84), `C0459` (0.90), `C0330` (0.92), `C0672` (0.94), `C0327`
  (0.95) and `C0532` (0.96), every pass with TDLS above every pass of
  the default solver. Their `solve` is faster, but their `residual` is
  slower in the build that holds TDLS: 1.2 to 1.4 times, and 1.06 for
  `C0532`, where it weighs most. For `C0469` and `C0532` the systems
  of the tangent operator are slower too, 1.28 and 1.16 times. The
  cause was not looked for. A second measure, on another build, does
  not find the loss of `C0459`; two others, on the build of the table,
  do (section 5.4).
- **K can differ between the solvers** on the same states, by more than
  1 % on 25 laws with GCC and 24 with Clang, when a state converges
  with one and not with the other. The gains above are then taken from
  the parts, at the K of the default solver, and `cpu_status` says so.
  They are the least sure: the parts of the two solvers then come from
  different states.

### 5.3 Settings of TDLS

Gain on `solve` over the defaults of TDLS, medians, GCC, 28 laws; the
last column is the gain on the whole. One knob changed at a time. One
`solve` does not depend on how the tangent operator is solved. Every
gain on the whole of this section was taken with its columns solved
one at a time and was not taken again.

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

- **The clock.** With GCC, the parts explain 1.02 times the change of
  the total between the two solvers at the median, 0.91 to 1.17 for 8
  laws in 10 (308 laws whose code changed, whose totals differ by more
  than 10 % and whose K is the same with both solvers): the shares are
  right. With Clang the clock read the small solves of the default
  solver too high while the columns of the tangent operator were solved
  one at a time: on the 195 rows where this was seen the parts summed
  to 1.21 times the total at the median. With the single call they sum
  to 0.99 times the total, and with Clang to more than 1.10 times on no
  row of the table, with the K of its own runs, which the table does
  not give. The two methods are 2.6 points apart at the median with GCC
  and 0.9 with Clang.
- **The state of the machine.** The 526 rows were timed in both forms
  in one series. The old form then gives the gain of the first table
  on the whole at the median, with either compiler (1.00; 0.96 to 1.04
  for 8 rows in 10 with GCC, 0.98 to 1.03 with Clang), and its share
  within 0.6 point for 8 rows in 10. The totals differ: those of GCC
  are 5 % lower at the median than in the first campaign, those of
  Clang the same. The build is not the cause: the first campaign timed
  the same files twice, and under a load below 10 they took 0.946
  times the cycles taken above 20 (68 laws). GCC had been timed under
  a load near 50, Clang under 6 to 8. The mechanism is not found: 50
  busy programs beside the timing add 1 to 2 % only.
- **The rows whose code does not change.** The 175 rows were timed
  again in the same series, in two runs. 172 of them had a time from
  the first campaign, with GCC under a load above 20 for 166. 129 of
  the 904 new runs were made under a load of 10 to 29, and their totals
  show no difference (0.946 at the median with GCC for the 31 rows
  whose total comes from these runs, 0.951 for the others). The new
  total over the old one is 0.950 at the median with GCC and 0.996 with
  Clang. The gain of the 51 rows timed with both solvers repeats (1.00
  at the median; 0.96 to 1.05 for 8 in 10). On a few rows the first
  total was off and the gain moves. It was far too high with Clang for
  `C1124` (1.09 to 0.91), `C1092` (0.87 to 0.97) and the near copy
  `C0561` (1.43 to 0.94). It was too low for `C0330`, with TDLS and GCC
  (1.03 to 0.92) and with the default solver and Clang (0.93 to 1.02).
  Both new runs agree on these four rows, and 15 runs of `C0330` repeat
  the new values. Six other gains move by 8 to 11 %, `C0264` with GCC
  the most (0.91 to 1.01); on one of them, `C0199`, the two new runs
  differ by as much. The code did not change: the scripts of the first
  campaign, run again, give the same machine code for the 452 libraries
  of these rows. Why the first totals were off is not known. Every CPU
  time of the table is now of one series; do not compare its cycles
  with GCC times published before.
- **A second measure.** 26 laws were built and timed again apart,
  without sight of the table: other builds, loadings chosen again,
  shares read by sampling the call stack, with no clock in the
  behaviour. This was done with the columns of the tangent operator
  solved one at a time, and is compared here with the table as it was
  then; it was not made again. The share at K = 3 differed from that
  table by 1.1 points at the median with GCC and 2.8 with Clang, and
  by 7 and 11 points at most for 9 laws in 10. The gain on the whole,
  at the K of the table, differed by 5 % at the median with GCC and
  3 % with Clang, and by less than 10 and 8 % for 9 laws in 10. Four
  laws stood apart:
  - `C0917`: the first loading of the table left the law in its
    elastic regime, and this measure showed it. Under a tension to
    10 % one solve costs the same, the residual 5 times more, and the
    law solves 6.6 systems for each integration, not 2. The loadings
    were then examined (next point). On its new loading the table
    agreed: a share at K = 3 of 46 % with GCC in both measures (34 %
    now).
  - `C1094`: K differs between the solvers in the table, whose gain
    from the parts was 1.75 with GCC (1.34 now). With the same K for
    both, the second measure gave 1.10.
  - `C0459`: the loss of the table with GCC (0.91) was not found
    (1.12): it was the one law with the opposite verdict. Timed a
    third time on the build of the table, the loss is there on both of
    its loadings (0.86 and 0.91), and once more now (0.90). This law
    had the single call from the start.
  - `C0566`: with GCC, a build of the default solver that differs by
    one call around each solve was 1.5 times faster. The gain was 2.4
    and 2.5 in the two measures (2.4 now), and 1.7 against that build.
- **The regime of the loading.** A loading can leave a nonlinear law in
  its elastic regime: the residual is then cheap and the share of the
  linear systems too high. The loadings of the 196 laws that ran at
  2.05 iterations or fewer, and of 20 others, were examined point by
  point (columns `cpu_regime`, `cpu_regime_points`). 64 laws have a
  single regime. 117 reach their other regime (flow, damage, creep) on
  28 % of their points or more, 93 % at the median. 33 did not reach
  it: amplitude too small (17), external variable left at 0 (6),
  temperature of 293 K (2), property guessed or set by the test (7), a
  source that ignores the strain (1). These 33, and 2 laws that reached
  it on 12 % of their points, were timed again on a synthetic loading
  that reaches it on 50 to 100 % of its points; the table holds these
  times, and `cpu_status` names these laws. Their operations were
  counted again on it. The two loadings were compared with the columns
  of the tangent operator solved one at a time, and not again since.
  For the 13 porous laws of the family of `C0917`, with both timed in
  the same calls, K went from 2.0 to 6.8, the share from 74 to 42 %
  with GCC and from 69 to 21 % with Clang, the gain on the whole from
  1.58 to 1.25 with GCC and from 0.70 to 0.93 with Clang. Their
  residual counts 13 to 21 times more operations, one solve as many as
  before. The share at K = 3 does not protect from this: it keeps the
  cheap residual. Over the 457 laws then measured the medians hardly
  moved: the share from 64 to 63 % with GCC and from 50 to 48 % with
  Clang, the gain from 1.39 to 1.37 and from 0.92 to 0.93. Of the 263
  other laws of the first campaign, 20 were drawn and examined: all are
  in their other regime on 83 % of their points or more. Two others got
  another state for another reason and reach their other regime
  (`C0532` and `C0535`, next point). The 241 left were not examined for
  their regime. One of them, `C0148`, was seen later to stay elastic
  (section 5.8): its `cpu_status` says so.
- **External variables left at 0.** A synthetic loading gives 0 to an
  external variable that no file sets. For the laws that iterate
  little this was caught by the check of the regime. 5 other laws
  were read one by one. For 3, with a nonlocal variable, 0 is the
  first increment of the coupled scheme of their project and K hardly
  depends on it. For 2 the state had no meaning and was replaced:
  `C0532` (a reference temperature of 0, hence a thermal strain of
  293: K falls from 23.8 to 7.9, the two solvers now iterate alike,
  where TDLS took 18.5 iterations, and the gain with GCC is 0.96) and
  `C0535` (K from 8.0 to 7.8; same shares and gains, columns of the
  tangent operator solved one at a time).
- **One law in two files.** `C0533` and `C0534` hold the same text
  but for one option of the language. On the same state Clang gives
  the same time within 0.1 %, and GCC 3836 and 4724 cycles, a share
  of 32 and 27 %, a gain of 1.17 and 1.16: with GCC a difference of
  23 % can come from the build alone.
- **A law that prints.** `C1079` writes a tensor on the standard
  output at each integration: 53 % of its cycles with GCC are in the
  part that holds it, for 276 operations. Its times do not describe
  the law, and `cpu_status` says so.
- The single knobs and `-O2` of section 5.3 were timed on a loaded
  machine.

### 5.5 The tangent operator among the linear systems

Part of the systems of the tangent operator in the time of all the
linear systems of one integration: `tangent_solve` over `K solve +
tangent_solve + other_solve`, in %, at the K of the loading. Medians on
479 laws; 17 of them solve no system for the tangent operator and
count 0. The last two columns give the time of these systems over
that of one `solve`, with GCC.

| Size | Laws | K | GCC: default | TDLS | Clang: default | TDLS | over one `solve`: default | TDLS |
|---|---|---|---|---|---|---|---|---|
| 4 to 6 | 66 | 1.0 | 50 | 49 | 62 | 58 | 1.0 | 1.1 |
| 7 to 9 | 293 | 2.8 | 26 | 31 | 34 | 34 | 1.0 | 1.4 |
| 10 to 13 | 36 | 2.7 | 27 | 39 | 29 | 35 | 1.1 | 1.7 |
| 14 to 17 | 5 | 4.4 | 19 | 27 | 21 | 26 | 1.1 | 1.6 |
| 18 to 21 | 67 | 3.5 | 24 | 30 | 24 | 30 | 1.1 | 1.5 |
| 22 to 36 | 10 | 2.8 | 32 | 45 | 35 | 42 | 1.1 | 1.6 |
| 60, 210 | 2 | 12.7 | 16 | 17 | 16 | 17 | 3.6 | 4.7 |
| all | 479 | 2.7 | 27 | 33 | 33 | 35 | 1.0 | 1.4 |

- **A quarter to a third of the time of the linear systems goes to the
  tangent operator**: 27 % at the median with GCC and the default
  solver, 12 to 50 % for 8 laws in 10, above half for 38 laws of 479;
  33 % with Clang. That is 12 % of the whole integration with GCC and
  11 % with Clang.
- **It falls as K grows.** 44 % for the 170 laws that run at 2.05
  iterations or fewer, 14 % for the 110 laws above 4.
- **Solved in one call, the columns cost one to one and a half
  solves.** With GCC they cost 1.0 solve with the default solver and
  1.4 with TDLS.
- **TDLS gains less there than on one solve.** With GCC the gain is
  1.49 on these systems against 1.76 on one `solve`: 2.1 at sizes 4 to
  6, 1.6 at sizes 7 to 9, 0.9 at sizes 10 to 17, where TDLS loses on
  them. With Clang, 0.74 against 0.72.

**What the single call changed.** The first form of this table solved
the columns one at a time, as the prototype writes them. Both forms
were timed in one series, on the same points. New time over old time,
then the gain of TDLS on the whole in the old form and with the single
call; geometric means, near copies left out. On CPU, 446 of the 448
laws whose code changes: `C0566` and `C1094` are left out, because
with GCC and TDLS they do not converge on the same points in the two
forms.

| Size | Laws | GCC: default | TDLS | gain | Clang: default | TDLS | gain |
|---|---|---|---|---|---|---|---|
| 4 to 6 | 52 | 0.57 | 0.84 | 2.15, 1.48 | 0.99 | 1.02 | 0.88, 0.86 |
| 7 to 9 | 281 | 0.77 | 0.89 | 1.40, 1.22 | 0.97 | 0.99 | 0.90, 0.88 |
| 10 to 13 | 34 | 0.76 | 0.89 | 1.30, 1.11 | 0.88 | 0.91 | 1.01, 0.98 |
| 14 to 17 | 5 | 0.78 | 0.91 | 1.36, 1.17 | 0.87 | 0.93 | 1.09, 1.01 |
| 18 to 21 | 66 | 0.87 | 0.95 | 1.21, 1.11 | 0.90 | 0.95 | 1.14, 1.08 |
| 22 to 36 | 7 | 0.85 | 0.91 | 1.22, 1.14 | 0.85 | 0.94 | 1.18, 1.06 |
| 210 | 1 | 0.98 | 0.99 | 1.70, 1.69 | 0.97 | 1.00 | 2.15, 2.08 |
| all | 446 | 0.76 | 0.89 | 1.43, 1.22 | 0.95 | 0.98 | 0.95, 0.92 |

On the card, in `float`, the 445 laws of section 6.2 whose code
changes:

| Size | Laws | default | TDLS | gain |
|---|---|---|---|---|
| 5 | 1 | 0.94 | 1.01 | 0.90, 0.84 |
| 6 | 52 | 0.88 | 0.77 | 1.15, 1.31 |
| 7 | 213 | 0.97 | 0.89 | 1.01, 1.10 |
| 8 | 43 | 1.00 | 1.01 | 1.05, 1.04 |
| 9-10 | 27 | 1.01 | 1.00 | 1.34, 1.36 |
| 11-15 | 35 | 0.93 | 1.00 | 1.61, 1.50 |
| 18-21 | 65 | 0.96 | 0.97 | 1.95, 1.93 |
| 26-30 | 9 | 0.96 | 0.95 | 2.32, 2.35 |
| all | 445 | 0.96 | 0.91 | 1.21, 1.27 |

- **With GCC the call serves the default solver most.** It takes 24 %
  off the integration with the default solver and 11 % off with TDLS,
  and the gain of TDLS at its defaults falls from 1.43 to 1.22. The
  systems of the tangent operator take 0.31 times their time with the
  default solver and 0.55 with TDLS, geometric means too; one `solve`
  does not move. TDLS still wins by more than 3 % on 405 of the 446
  laws, against 435, and loses by as much on 4, against none.
- **With Clang it changes less**: 5 % off with the default solver, 2 %
  with TDLS, a gain from 0.95 to 0.92. TDLS loses by more than 3 % on
  316 laws, against 281. 13 laws go from a gain to a loss, both beyond
  3 %; with GCC one does (`C0327`).
- **Some laws are slower with the single call**, by more than 3 % and
  with every pass above every pass of the old form: 31 laws with Clang
  and TDLS (`C1047` 23 %, `C0848` 17 %, `C0395` 13 %, and the near
  copy `C0703` 40 %), 3 with Clang and the default solver (`C0555`
  28 %), 2 with GCC and TDLS (`C0365` 17 %), none with GCC and the
  default solver.
- **The two forms did not run under one load.** The single call ran
  under a load near 5. The old form ran in the same hours for 87 laws,
  and after them, under a load near 1, for the others. No bias shows:
  with GCC the old form over the published total is 0.951 at the
  median for the first and 0.948 for the others, with Clang 0.999 and
  0.997.
- **On the card it serves TDLS most**, at sizes 6 and 7. Over all
  sizes it takes 4 % off with the default solver and 9 % off with
  TDLS. The gain goes from 1.21 to 1.27, and TDLS loses more than 3 %
  on 37 laws, against 102. At sizes 11 to 15 the gain falls.

### 5.6 Arithmetic intensity

Floating-point operations of one integration with the default solver,
over the bytes of the point that it reads and writes. `double`, GCC,
3D, at the K of the loading (columns `intensity_*`). It says whether a
law computes or moves memory, apart from any tuning of the solver.
These columns were counted with the columns of the tangent operator
solved one at a time, and were not counted again. With the single call
the operations of one integration (`flops_total`, counted again) move
by more than 1 % on 146 rows of 525, by -4.8 to +4.4 %. If the bytes
do not move, one class changes: `C0871`, at 8.03 operations per byte,
would fall just under 8.

- **Operations.** An addition, a subtraction, a multiplication, a
  division or a square root counts 1 for each number that the
  instruction computes, a fused multiply-add 2. Comparisons, minimum,
  maximum, changes of sign, conversions and rounding count 0. The
  mathematical library is counted alike. The points of the loading are
  counted for 449 laws: all of them for 439, all that converge for 2,
  one in 2 to one in 29 for 8 long loadings. 31 laws take the parts at
  the K of the loading, 1 the parts of one point (`intensity_how`).
  The loading is here the whole test record: for 50 laws the times
  replay 160 of its points.
- **Bytes.** Read: the two gradients, the stress, the material
  properties, the internal variables, the two sets of external
  variables. Written: the stress, the internal variables, the tangent
  operator. Every access of one integration was traced and matched
  with the arrays of the caller, on 479 laws. `state_bytes_3d` holds 8
  bytes more for 417 laws: the time step, one value for the batch. For
  54 others it holds 8 or 64 bytes less, for 10 others 16 to 416 bytes
  more: elastic constants that the interface asks for, an energy that
  is not read, or no tangent operator.
- **`float`.** The same operations on half the bytes: the ratio
  doubles.
- **Classes.** `low` under 8 operations per byte, `medium` from 8 to
  30, `high` from 30. The boundaries double in `float`, so a law keeps
  its class. The boundaries come from public figures of five
  machines, not from measures: the peak rate of operations over the
  peak rate of the memory, in operations per byte.

| Machine | `double` | `float` |
|---|---|---|
| EPYC 9654 | 8 to 12 | 16 to 24 |
| H100 SXM | 10 | 20 |
| Ryzen 7 9800X3D | 13 | 27 |
| MI300X | 15 | 31 |
| RTX 5080 | 0.9 | 59 |

  The figure of a machine is the ratio at which its two peak rates
  are reached together. A `low` law is under that of every machine:
  the memory can set its pace. A `high` law is above all of them, the
  RTX 5080 in `float` included (59, that is 29.5 on the scale of
  `double`). Between the two it depends on the machine. The `double`
  of the RTX 5080 is set aside: that card runs it slowly.

Operations per byte, 481 laws:

| Size | Laws | 10 % | median | 90 % | median at K = 3 | low | medium | high |
|---|---|---|---|---|---|---|---|---|
| 4 to 6 | 66 | 0.80 | 2.3 | 11 | 3.3 | 57 | 6 | 3 |
| 7 | 226 | 4.4 | 10 | 35 | 10 | 87 | 109 | 30 |
| 8, 9 | 68 | 5.8 | 20 | 61 | 15 | 21 | 25 | 22 |
| 10 to 13 | 36 | 7.8 | 23 | 50 | 21 | 4 | 21 | 11 |
| 14 to 21 | 72 | 24 | 50 | 200 | 41 | 0 | 14 | 58 |
| 22 to 210 | 13 | 49 | 100 | 3600 | 120 | 1 | 0 | 12 |
| all | 481 | 2.7 | 13 | 69 | 14 | 170 | 175 | 136 |

- **Three classes of about equal weight**: 170 low, 175 medium, 136
  high. The ratio goes from 0.44 to 24 100, median 13. The 27 other
  laws are those without a time (section 5.1).
- **The size alone does not give the class.** At size 7 the ratio
  goes from 2.8 to 372, with a median of 19 for a numerical Jacobian
  and 8.0 for an analytical one. Over all sizes: 34 and 9.7.
- **The low laws are those where the linear systems weigh most**:
  their share is 60 % at the median with GCC, against 43 % in the
  medium class and 32 % in the high one. They also iterate less: K
  is 1.4 at the median, against 2.9 and 4.2.
- **The class is a rough profile.** 149 laws are within 25 % of a
  boundary. 74 change class at K = 3, two of them by two classes
  (`C0342`, `C0623`); `intensity_class_at_3` gives it. The count sees
  one compiler: Clang 22 gives 1.05 times the operations of GCC
  at the median (0.72 to 3.15, 447 laws) and another class to 22 laws.
- **Outside the 508**, 82 laws have a ratio: 77 laws of size 0 to 3
  timed on CPU, 4 laws without 3D, and `C0783`, of size 1, counted
  but not timed. 76 are low, median 0.64.
- **What a sample shows.** On the card, in `float`, 16 laws ran the
  same integrations on a small footprint, then on 400 to 800 MB. 11 of
  them started at 1 to 2 MB: 4 low laws of 5 slow down by 31 to 65 %
  and the fifth by 1 %, one medium law of 4 by 23 % and the three
  others by 0 to 3 %, the two high laws by nothing. The time stops
  rising at 30 to 80 MB. The 5 others, one medium and four high,
  started at 10 to 19 MB and do not slow down from there: a weaker
  test, so close to the size where the rise of the others ends. On 26
  laws, moving four times the bytes multiplies the time by 2.2 at the
  median in the low class (1.7 to 2.6), by 1.7 in the medium one (1.2
  to 2.4), by 1.1 in the high one (1.0 to 1.4). The class is that of
  the row, at the K of the CPU loading. On one core of the CPU, no law
  of a sample of 20 slows down beyond the noise when its arrays leave
  the caches. These samples were timed with the columns of the tangent
  operator solved one at a time. The order of the classes holds at the
  median. The boundaries are not proved, and all the cores at once were
  not tried.

### 5.7 The architecture flag

The times above are taken with `-march=x86-64-v3`. `mfront --obuild`
passes `-march=native`, with `-O3` in `master` and `-O2` in the
prototype; `--obuild=level0` passes no `-march`. 43 laws, drawn over
the sizes and the kinds of Jacobian, were timed at the three levels,
back to back. The 40 of them that solve columns for their tangent
operator were timed again with the single call: the figures below are
theirs. Here `native` is `znver5`, with AVX-512. Medians; a time is
given over that of `x86-64-v3`. The rows by size give the two levels
with a flag.

| | GCC: no flag | `x86-64-v3` | `native` | Clang: no flag | `x86-64-v3` | `native` |
|---|---|---|---|---|---|---|
| time, default solver | 1.03 | 1 | 1.00 | 1.00 | 1 | 1.00 |
| time, TDLS | 1.17 | 1 | 0.96 | 1.08 | 1 | 0.99 |
| share of the linear systems, % | 43 | 48 | 47 | 42 | 46 | 44 |
| gain of TDLS on the whole | 1.04 | 1.15 | 1.16 | 0.92 | 0.97 | 0.98 |
| the same, sizes 4 to 6 (7 laws) | | 1.28 | 1.12 | | 0.88 | 0.90 |
| sizes 7 to 9 (12 laws) | | 1.14 | 1.09 | | 0.92 | 0.91 |
| sizes 10 to 17 (11 laws) | | 1.14 | 1.23 | | 1.00 | 1.04 |
| sizes 18 and more (10 laws) | | 1.10 | 1.21 | | 1.03 | 1.13 |

- **`native` would not change the conclusions.** With GCC no law goes
  from a loss to a gain, both beyond 3 %, nor back; with Clang one
  does (`C0247`, from 0.97 to 1.11), and `C0336` goes from 0.87 to
  1.03. With GCC the median gain stays at 1.15 to 1.16: it goes down
  up to size 9, where the default solver takes 0.92 of its time, and
  up from size 10. With Clang the times stay within 1 % at the median
  of the 40 laws; from size 18 TDLS takes 0.94 of its time, and its
  gain goes from 1.03 to 1.13.
- **Without any flag TDLS takes 8 to 17 % more time**, the default
  solver 0 to 3 % more: the fused operations are gone. With GCC TDLS
  then wins by more than 3 % on 21 laws of 40, against 33 with
  `x86-64-v3`, and loses by as much on 9, against none: 8 laws go from
  a gain to a loss.
- **The code stays almost scalar** at the three levels. On the 4 laws
  of sizes 6 and 7 that were tested with GCC, what `native` saves
  with the default solver comes from the tuning for the processor
  (`-mtune=znver5`), not from AVX-512; this test was made with the
  columns of the tangent operator solved one at a time. Vectors of 512
  bits slow two large laws: `C0087` and `C0018` take 1.27 and 1.29
  times longer with `native`, GCC and the default solver.
- The `x86-64-v3` rows of the sample give the gain of the table at the
  median, within 0.97 to 1.01 with GCC and 0.86 to 1.06 with Clang.
  For 6 laws whose K moves by 2 % or more with the level, the medians
  take the parts at equal K. Up to size 9 the laws of the sample have
  a lower share than the table, with GCC 41 against 59 % at sizes 4 to
  6 and 31 against 47 % at sizes 7 to 9, and from size 18 up 46
  against 53 %: compare the levels with each other, not with section
  5.2. `native` holds for this processor only.

### 5.8 Outside 3D: a sample

23 laws were timed in 3D and in plane strain in the same calls: sizes
6 to 26 in 3D, 4 to 18 in plane strain, 16 analytical Jacobians and 7
numerical ones. The strain path of the 3D row is reduced to the
hypothesis and integrated again by the law; for one law (`C0148`) its
steps are 61 times larger, the path of the table being elastic.
Medians, 3D then plane strain:

| | GCC | Clang |
|---|---|---|
| time of one integration, 3D over plane strain | 1.9 | 2.1 |
| share of the linear systems, default solver, % | 49, 53 | 37, 38 |
| gain of TDLS on the whole | 1.19, 1.26 | 0.94, 0.95 |
| the same, size 5 in plane strain (7 laws) | 1.27, 1.33 | 0.87, 0.91 |
| the same, size 4 in plane strain (3 laws) | 1.39, 1.34 | 0.89, 1.02 |

- **The hypothesis changes the time; the median gain moves little.**
  One integration takes 1.9 to 2.1 times less time, and the share
  rises by 1 point at the median of the laws. Law by law the gain
  moves by 0.88 to 1.38 times, by more than 5 % on 15 laws of 23 with
  GCC and on 11 with Clang. At size 5, where the same laws have size 7
  in 3D, TDLS at its defaults wins with GCC on the 7 laws, by 10 %
  more than in 3D at the median, and loses with Clang on the 7.
- **Size 4 is apart**: with Clang TDLS no longer loses (1.02 to 1.03
  on 3 laws, two of them elasticity alone); with GCC its gain falls
  from 1.39 to 1.34 at the median. Its default tile is 4, so a system
  of size 4 is a single tile.
- Axisymmetry gives the gain of plane strain within 4 % on 44 rows of
  46. Plane stress (17 laws, sizes 5 to 14): 1.41 with GCC, 0.93 with
  Clang.
- The 3D rows of the sample give the gain of the table within 0.97 to
  1.11. A gain within 5 % of 1 is not established. Generalised plane
  strain and 1D were not timed.

## 6. Times on the RTX 5080

`float`, `nvcc -O3 -std=c++20 -DNDEBUG -DTFEL_NO_RUNTIME_CHECK_BOUNDS
--expt-relaxed-constexpr -arch=sm_120`, blocks of 64 threads, no launch
bound. The times are in `float` because this card computes slowly in
`double`, which would inflate the arithmetic. Some `float` kernels
still compute a part in `double`: section 6.5 says which, and what it
costs. The unit is the nanosecond for one integration: the time of a
launch over its number of points.

- **States.** Made by the kernel itself: 48 random strain directions,
  six amplitudes, eight monotonic steps. Kept: the lowest amplitude
  with 80 % of converged states and three iterations on average, else
  the one with the most iterations. These are not the points of MTest.
  All the threads of a block get the same state, except in the runs of
  mixed states. 41 laws were then given other states, which leave the
  elastic regime (section 6.4), and 35 laws were timed in a second
  campaign on states made for each of them (section 6.1);
  `gpu_loading_detail` describes the states of each law.
- **The tangent operator.** Its columns are solved in one call
  (section 4). 529 rows of the table solve columns and were timed with
  it, near copies included. 15 of them had the single call from the
  start, because the law asks for the derivatives of its unknowns:
  they keep their first figures. `gpu_status` names the 514 others.
  The rows that solve no column keep their first figures too. 5 laws
  ran on fewer states than before: one state less for `C0559`,
  `C0826`, `C0830` and `C0834`, 198 states in place of 780 for
  `C0566`.
- **Time.** Median of launches of 2 ms or more, the two solvers in
  turn, two passes, about 0.5 s of launches for each solver, the
  display off.
- **Share.** A copy of the kernel reads a clock around each solve.
  Second method: the calls counted, times the solver alone in a kernel
  of its own, pivots already in place. Neither counts the 6x6 inverse
  that the interface makes for a law in logarithmic strain: on the card
  it is in the rest of the kernel, where the clock of the CPU counts it
  (`other_solve`). The shares of these laws are too low on the card: 20
  laws, the 18 named in section 6.6, `C0149` and `C1108`, and 5 near
  copies. The median share of the 20 is 29 % on the card and 42 % on
  CPU with GCC, where the inverse takes 1925 to 1986 cycles, 19 % of
  the integration at the median. It was so before the single call.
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
| 4-5 | 2 | 1.4 | 1.3 | 1.54 | 0.85 | 0.84, 0.85 | 2 | 0 | 57 | 37 | 82, 80 |
| 6 | 65 | 1.0 | 1.67 | 1.32 | 1.40 | 0.98-1.54 | 5 | 48 | 64 | 46 | 72, 96 |
| 7 | 223 | 3.4 | 3.3 | 3.12 | 1.05 | 0.97-1.33 | 23 | 137 | 61 | 43 | 96, 123 |
| 8 | 45 | 3.3 | 6.62 | 6.07 | 1.03 | 0.91-1.23 | 11 | 20 | 48 | 27 | 127, 127 |
| 9-10 | 27 | 3.3 | 5.79 | 4.03 | 1.39 | 1.08-1.59 | 1 | 26 | 89 | 61 | 114, 128 |
| 11-15 | 36 | 3.2 | 18 | 10.2 | 1.50 | 1.02-2.22 | 2 | 29 | 86 | 59 | 137, 128 |
| 18-21 | 66 | 3.9 | 82.8 | 34.9 | 2.19 | 1.10-3.07 | 0 | 65 | 77 | 30 | 202, 223 |
| 26-36 | 10 | 2.4 | 141 | 73 | 2.01 | 1.86-3.10 | 0 | 10 | 62 | 23 | 228, 243 |

- **From size 9 up TDLS gains on nearly every law**: by more than 3 %
  on 130 laws of 139, up to 5.8 (`C0566`, a crystal law of size 30, on
  198 of the 780 states of its first time: section 6.4).
- **At size 6 TDLS at its defaults gains 1.40 at the median**, and by
  more than 3 % on 48 laws of 65.
- **At size 7 (223 laws of 474) it gains 5 % at the median.** It wins
  by more than 3 % on 137 laws and loses by more than 3 % on 23. By
  the counters its solves are 1.8 times faster there, and the rest of
  the integration takes 1.25 times longer. Section 6.6 measures both
  without counters: at that size the systems of TDLS cost 0.90 times
  those of the default solver at the median of the laws, and without
  the systems the rest is not slower with TDLS (0.94 times the time).
  The iterations do not explain the gain: on the 145 laws of size 7
  that iterate alike with both solvers, within 1 %, the median gain is
  1.05 too.
- **At size 8 the median gain is 1.03 only**: 20 laws of 45 win by
  more than 3 % and 11 lose by as much.
- Largest losses: `C0939` (size 12) and `C1105` (size 8, where the
  systems are 8 % of the time), 0.78.
- At size 7 the share of the default solver is 23 % with a numerical
  Jacobian and 66 % with an analytical one.
- In `float` the two solvers do not always iterate alike on the same
  states: at size 7, 35 laws iterate more with TDLS, by more than
  1 %, and 43 fewer.
- Without the tangent operator the time falls by 16 to 31 % with the
  default solver and by 15 to 38 % with TDLS, at the median of each
  size.
- **Laws of the second campaign weigh less at sizes 8 and 18.** At
  size 18, seven crystal laws with dislocation densities spend 5 to
  32 % of their time in the systems, where the median of sizes 18 to
  21 is 79 % without that campaign, and TDLS gains 1.03 to 1.23 on
  them. One integration takes 84 to 925 ns: the rest of the law
  dominates. With the second campaign the median gain of sizes 18 to
  21 goes from 2.33 to 2.19. At size 8, its six laws, five of them of
  the Cam-clay family, spend 12 to 17 % of their time in the systems
  and gain 1.02 to 1.05: the median share of the size falls from 55 to
  48 %. Operations in `double` are a large part of it (section 6.5):
  without them the five Cam-clay laws spend 66 to 72 % of their time
  in the systems, and the seven crystal laws 16 to 56 %.

### 6.3 Settings, blocks, mixed states

28 laws; time over that of the TDLS defaults in the same run, medians.
L: `Logical`, P: `Physical`. Size: that of the system that ran. In the
first line tiles of 6 rest on 6 laws and a single tile on 7; in the
second a single tile rests on 8.

| Size | default solver | tile 2 L | tile 2 P | tile 4 P | tile 6 L | tile 6 P | one tile L | one tile P |
|---|---|---|---|---|---|---|---|---|
| 5-8 (9 laws) | 1.07 | 1.07 | 1.04 | 0.99 | 0.93 | 0.92 | 0.94 | 0.93 |
| 9-14 (9) | 1.43 | 1.28 | 1.24 | 0.99 | 0.93 | 0.89 | 1.29 | 1.21 |
| 18-30 (10) | 2.07 | 1.35 | 1.31 | 0.97 | 0.97 | 0.94 | not taken | not taken |

- **Tiles of 6 with `Physical` are the best setting of the table.**
  They win by more than 2 % on 19 laws of 25 and lose by as much on 3.
  Tiles of 4 with `Physical` win on 13 laws of 28 and lose on 4: 2 %
  at the median.
- One tile is bad above size 8 and slow to compile (up to 527 s). At
  sizes 5 to 8 it is 6 to 7 % faster than the defaults (7 laws). From
  size 18 it was timed only with the columns of the tangent operator
  solved one at a time, on 4 laws: 4.5 times the time of the defaults
  with `Logical`, 3.1 with `Physical`.
- **Blocks of 128 and 256 threads**, 149 laws, near copies included.
  From size 6 up, with 128, the medians stay within 4 % of those of
  blocks of 64. With 256 they do too, but for the default solver at
  sizes 9 and 10 (0.91 times the time) and TDLS at size 6 (0.86).
- **Mixed states.** With another random state for each thread of a
  block, on the same 149 laws, the default solver is 2.6 times slower
  at size 7, 3.7 at size 8, 3.6 to 4.6 at sizes 9 to 21; TDLS 1.5, 2.1
  and 1.9 to 2.6. The slowest thread of a warp sets its iterations, and
  threads that pivot differently part. The median gain of TDLS rises to
  1.4 at size 7, 1.6 at size 8 and 2.4 to 3.0 at sizes 9 to 21. Above,
  on 6 laws, the two solvers are 1.8 and 1.9 times slower and the gain
  stays at 2.0. Real neighbours are closer than random states: equal
  states and mixed states are two bounds.

### 6.4 How far to trust them

- **The same laws, timed again in the old form.** In the launches of
  the single call, 520 rows were timed a second time with the columns
  solved one at a time, on the states of their first time. The new time
  over the first is 0.990 at the median with the default solver (0.956
  to 1.019 for 8 laws in 10) and 0.993 with TDLS (0.969 to 1.011); the
  gain does not move (1.000, 0.972 to 1.010). Four laws take 14 to 21 %
  more than the first time (`C0255`, `C0258`, `C0930`, `C0931`),
  `C0249` 15 % more with TDLS and 8 % with the default solver, and
  `C1084` 11 % less with the default solver only. The cause is not
  known: they repeat within 1 %.
- **The share is poorly known at small sizes.** The counters change a
  small kernel. The copy that holds them takes 7 % more time at the
  median; on one law in ten, at least 38 % more with the default
  solver and 50 % with TDLS. At size 6 with the default solver it
  takes 22 % less. The counters read the share too high at sizes 6 to
  8. The solver alone has the card for itself and was taken for a
  bound from below: at size 6 the share of the default solver would
  lie between 17 and 64 %. Section 6.6 shows that the solver alone is
  not a bound from below: leaving the systems out of the kernel saves
  7, 17 and 26 % at sizes 6, 7 and 8. At sizes 18 to 21 the two
  methods are 12 points apart at the median for the default solver and
  7 for TDLS (65 laws).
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
  This comparison was made with the columns of the tangent operator
  solved one at a time and was not made again: from the first states
  to the new ones, at the median, K from 1.0 to 2.3, share of the
  default solver from 72 to 65 %, share with TDLS from 55 to 40 %,
  gain from 1.10 to 1.09. One law moves much more: the gain of `C0038`
  goes from 1.15 to 2.76, the share of `C0938` falls by 58 points. A
  low K is not a sign of an elastic state: 35 of the 75 laws flow at
  2.05 iterations or fewer. The 271 other laws of the first campaign
  were not examined: all but one iterate more, and 1 law of the 15
  drawn had stayed elastic. The states of the second campaign follow
  the same rule: 33 of its 35 laws leave the elastic regime, on 75 to
  100 % of the states but for 2 laws at 59 %, and 2 have a single
  regime. For 3 of the 41 laws the new states do not run the law as
  published: a convergence criterion set to `3e-7` (`C0038`, `C0574`),
  a build without fused multiply-add (`C1010`); `gpu_status` says so.
- **States in error.** The first states of three laws were wrong.
  `C0533` and `C0036` do not declare the temperature among their
  external state variables, and 293.15 was written in the place of
  the first one: a phase ratio, without effect on the stress since the
  law divides by the sum of the ratios, and the capillary pressure.
  `C0535` was left in a phase that does not exist at its temperature.
  On corrected states, the first ones in the same launches, columns
  solved one at a time: `C0533` goes from 18.1 to 9.8 ns and from 3.8
  to 1.8 iterations, its properties now being those of its test;
  `C0036` from 32.9 to 26.5 ns; `C0535` from 9.3 to 10.1 ns. Their
  shares move by 2 points at most. No other build of the card has an
  external variable in the place of the temperature.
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
  operator that is not finite was not looked for. This was counted
  with the columns solved one at a time.
- **Load and display.** Every time with the single call was taken with
  the display off, while CPU programs ran beside. The two passes of a
  time are 0.09 % apart at the median and 4.5 % at worst. A display
  in use costs 7 to 17 %: 38 rows of the first campaign had been timed
  so and were timed again with it off, and the first times were 11 %
  higher at the median, from 5 % lower to 27 % higher (`gpu_status`
  gives the distance, both times being of the first form of the code).
  A few percent on one law are not established. The gain of `C0535`,
  1.03, was 0.97 in another build: its sign is not established.
- **A second measure.** 16 laws were built and timed again apart,
  without sight of the table, on states recorded from MTest runs and
  shuffled over the points. This was done with the columns of the
  tangent operator solved one at a time, and is compared here with the
  table as it was then; it was not made again. Registers are the same
  for the 32 kernels, the frame for 31. The gain differs from that
  table by 5 % at the median and by up to 33 % for 9 laws in 10,
  because the states differ: `C0566` gained 4.8 in that table (5.8 now,
  on 198 of its 780 states, where the old form gives 5.6), 3.2 on the
  shuffled states and 1.6 on equal states of the second measure. One
  law changed side (`C0865`: 0.91 in that table, 0.97 now, 1.10 in the
  second measure). The shares were read by leaving the solves out, the
  iterations being imposed. For three of the five laws of sizes 6 and 7
  they were far below the counters: 7 to 19 % against 68 to 71 %. From
  size 10 up the counters fell inside the range of the second measure,
  or within 7 points of it, for five of the six laws that can be
  compared.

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
| 26-36 | 10 | 1 | 1 | 2 | 6 | 395 | 1901 |
| all | 474 | 244 | 52 | 92 | 86 | 1 | 7631 |

- Every kernel holds one, in the interface, where the scaling factor
  of the time step is a `double`. A count of 1 means none in the law.
- 178 laws hold more than 20: 17 of the 206 written with the brick
  `StandardElastoViscoPlasticity`, 50 of 120 with
  `StandardElasticity`, 92 of 123 without a brick. At sizes 18 and
  more, 43 laws of 76 hold more than 200.
- None belongs to a linear solver, by the source line of each
  instruction. The single call for the tangent operator moves the count
  of 3 laws with the default solver, by 1 or 2 (`C0468`, `C0517`,
  `C0574`), and of 3 with TDLS, by 1 to 3 (`C0136`, `C0574`, `C0578`).
  The count is the same with TDLS for 500 kernels of 556.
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
agree within 5 % and their stresses within 1e-4 on nine states in ten
of each law. Time ratio: the law as published over its copy. Shares in
% and gain: with `double`, then without, both from that run.

| Double, size | Laws | ratio, default | ratio, TDLS | share, default | share, TDLS | gain |
|---|---|---|---|---|---|---|
| above 200, size below 12 | 32 | 2.38 | 2.97 | 17, 64 | 7, 45 | 1.04, 1.08 |
| above 200, size 12 and more | 42 | 1.49 | 1.50 | 56, 72 | 19, 38 | 1.64, 1.77 |
| 21 to 200 | 89 | 1.02 | 1.00 | 68, 79 | 46, 55 | 1.12, 1.15 |
| 2 to 20 | 5 | 1.00 | 1.00 | 67, 68 | 48, 48 | 1.51, 1.51 |

- The `double` operations cost the default solver more than 10 % on
  81 of the 163 laws above 20, and a factor of 2 or more on 27, up to
  6.6 (`C0036`). `C0136`, which holds 7631, is 5.7 times slower for
  them with the default solver and 9.9 times with TDLS.
- The count is a poor guide: the cost is that of the operations that
  the states run. `C0689` holds 640: they cost a factor of 1.8 on the
  states of the table, where the law flows, and cost 2 % on elastic
  states (columns of the tangent operator then solved one at a time).
  `C0442` holds 635, which cost the default solver nothing (ratio
  0.92).
- 10 laws run faster with their `double` than without, by more than
  3 % with one of the solvers and 17 % at most (`C0874`). The cause was
  not looked for.
- Without them the share of the default solver is higher by more than
  10 points for 78 laws, by 58 points at most (`C0310`: 16 to 74 %).
- The gain of one law can move either way: from 1.02 to 1.76 for
  `C0136`, from 3.62 to 2.73 for `C1097`, from 1.04 to 0.81 for
  `C0689`: without them its time falls by a factor of 1.84 with the
  default solver and of 1.43 with TDLS. The last case is not
  explained.
- The seven crystal laws of size 18 of the second campaign hold 307
  to 681 and are 1.6 to 2.8 times slower for them with the default
  solver. Without them the systems take 16 to 23 % of the time for
  four of these laws and 55 to 56 % for the three others, against 5 to
  32 % as timed: `double` explains a part of their low share, not all.
- The five Cam-clay laws of size 8 of that campaign hold 941 to 1025
  and are 3.0 to 4.0 times slower with the default solver: the share
  of the systems goes from 12 to 17 % to 66 to 72 %.
- The row of a law and its run beside the copy come from the same
  launches, but where states were left out. Of the 157 laws of the 168
  that were timed with the single call, 6 are more than 5 % away from
  their row, all for the states left out, and 4 of them more than 10 %
  (`C0512`, `C0554`, `C0555`, `C0556`). The 11 other laws keep an
  earlier time in their row. Their gain beside the copy is within 1 %
  of that of the row, but for `C0916` (0.95 in the row, 1.12 beside the
  copy, on 579 of its 590 states) and `C1010` (1.92, then 1.32 on 84 of
  its 383 states).

**What it changes in section 6.2.** The medians of its table, as
timed, then with the figures of the copy for the 168 laws:

| Size | Laws | with a copy | share, default | share, TDLS | gain |
|---|---|---|---|---|---|
| 6 | 65 | 4 | 64, 64 | 46, 46 | 1.40, 1.40 |
| 7 | 223 | 69 | 61, 64 | 43, 48 | 1.05, 1.06 |
| 8 | 45 | 14 | 48, 63 | 27, 48 | 1.03, 1.07 |
| 9-10 | 27 | 20 | 89, 89 | 61, 61 | 1.39, 1.39 |
| 11-15 | 36 | 6 | 86, 87 | 59, 62 | 1.50, 1.58 |
| 18-21 | 66 | 46 | 77, 86 | 30, 48 | 2.19, 2.06 |
| 26-36 | 10 | 8 | 62, 76 | 23, 40 | 2.01, 1.84 |
| all | 474 | 168 | 65, 67 | 43, 48 | 1.12, 1.15 |

- The gains by size hold within 0.17. The shares of the systems are
  too low as timed, by 9 to 21 points at the median from size 18 up
  and at size 8.
- The losses of TDLS at size 7 do not come from there: 18 of the 23
  laws that lose more than 3 % hold 20 or fewer, and 22 still lose
  with the figures of the copy.
- For one law the table gives both, from the same run:
  `gpu_share_with_double` and `gpu_share_without_double`,
  `gpu_tdls_gain_with_double` and `gpu_tdls_gain_without_double`,
  with the two time ratios.

**Not known.** 47 laws that hold 2 to 20 were not timed against a copy,
nor 15 laws above 20: their copy does not iterate alike or gives other
stresses, or, for `C0566`, which holds 13, was timed on other states
than those of the row. No other card was measured: where `double` is
not slowed as it is here, these operations cost less.

### 6.6 The linear systems without counters

Sections 6.2 and 6.4 leave three points open: the share of the linear
systems at sizes 6 to 8, the slower rest of the integration that the
counters see with TDLS at size 7, and the part of the tangent operator
on the card. They were measured without a clock in the kernel, on 345
laws: 333 of the 334 measured laws of sizes 6 to 8, and 12 larger
ones. Both solvers, `float`, the states of the table; 95 laws on their
copy without `double` (section 6.5). Two measures had been made apart,
from the same brief, each on half of the laws and both on 32 of them.
Both were run again, by their own programs, on the 319 laws whose code
changes with the single call. The 26 others solve no column or had the
single call from the start, and keep their first figures.

- **Left out.** A first launch records the solution of every Newton
  solve. A copy of the kernel then reads these solutions in place of
  the solves and skips the systems of the tangent operator: same
  iterates, same K, same stresses bit for bit, but for one law
  (`C0515`) that differs by less than 1e-5. The share is the time that
  goes away with the systems. On 26 laws one system stays in the copy
  (named below).
- **Sampled.** On 182 laws a profiler samples where the threads of
  the card are, by groups of 32. The part of its samples that fall in
  the systems is the time spent there.
- **The rest** is the kernel without its systems: the time that stays.
- The two quantities differ. On a test kernel of the first measure,
  bound by memory, leaving a solve out saves 20 to 85 % of its cost
  at size 6: a part of a solve is hidden behind the rest of the
  kernel.

Medians, in %. Left out: columns `gpu_left_out_share` and
`gpu_tdls_left_out_share`. Counters: those of section 6.2, or of the
copy without `double`. Tangent part: the systems of the tangent
operator in the time that goes away; at size 6 it is known for 54
laws with the default solver and 52 with TDLS. Time: TDLS over the
default solver, in the runs of this measure. At size 6 it is not that
of the plain kernels, which take 0.71 (section 6.2): some copies are
faster than their plain kernel (last item of this section).

| Size | Laws | default: left out | counters | TDLS: left out | counters | tangent part: default | TDLS | time |
|---|---|---|---|---|---|---|---|---|
| 6 | 65 | 7 | 64 | 6 | 46 | 14 | 26 | 0.79 |
| 7 | 223 | 17 | 64 | 15 | 48 | 29 | 18 | 0.93 |
| 8 | 45 | 26 | 64 | 26 | 48 | 27 | 40 | 0.96 |
| 9-15 | 5 | 41 | 66 | 26 | 37 | 23 | 37 | 0.79 |
| 18-21 | 4 | 67 | 78 | 35 | 39 | 13 | 24 | 0.55 |
| 26-36 | 3 | 65 | 76 | 37 | 40 | 27 | 42 | 0.55 |

The same on the laws that were sampled:

| Size | Laws | default: left out | sampled | counters | TDLS: left out | sampled | counters |
|---|---|---|---|---|---|---|---|
| 6 | 32 | 7 | 38 | 51 | 5 | 12 | 32 |
| 7 | 115 | 16 | 55 | 61 | 16 | 37 | 48 |
| 8 | 23 | 20 | 58 | 63 | 26 | 42 | 42 |
| 9-15 | 5 | 41 | 71 | 66 | 26 | 42 | 37 |
| 18-21 | 4 | 67 | 74 | 78 | 35 | 42 | 39 |
| 26-36 | 3 | 65 | 74 | 76 | 37 | 40 | 40 |

- **At sizes 6 to 8, 7, 17 and 26 % of the time of a law goes away
  with the systems of the default solver** (8 laws in 10: 1 to 18, 5
  to 36, 8 to 42), where the threads spend 38, 55 and 58 % of their
  time in them. The counters read above the samples, at the median of
  the laws that have both: by 17 points at size 6, 4 at size 7, 5 at
  size 8. The error of a share is 4 points at the median: the share is
  not above its error for 15 laws of 65 at size 6 and 29 of 223 at
  size 7.
- **The share left out does not bound what a solver can gain.** A
  solver changes the rest of the kernel too. Once the laws whose copy
  is not at the speed of its row are set aside (last item of this
  section), TDLS saves 28 % of the time at the median at size 6, more
  than the share left out on 36 laws of 52. It does so on 36 laws of
  203 at size 7 and on 4 of 37 at size 8.
- **The solver alone is not a lower bound either.** Section 6.4 took
  it for one. The share left out is below the share given by the
  solver alone for 189 of the 240 laws of sizes 6 to 8 timed as
  published.
- **Size 7: without the systems, the rest is not slower with TDLS.**
  On the 145 laws that iterate alike, the rest with TDLS takes 0.94
  times the rest with the default solver (8 laws in 10: 0.75 to 1.02).
  With the systems in place, the samples see the threads 1.21 times
  longer in the rest with TDLS (71 laws): the 1.25 of section 6.2.
  That time goes away with the systems.
- **Size 7: the systems of TDLS cost 0.90 times those of the default
  solver**, at the median of the laws. One Newton solve costs 0.134 ns
  with the default solver and 0.148 with TDLS, the systems of the
  tangent operator 0.20 and 0.13 ns: what TDLS wins on the systems, it
  wins on the tangent operator. The time of the law is 0.93 times that
  of the default solver.
- **Size 6: TDLS takes 0.71 times the time** with the plain kernels
  (section 6.2), and 0.72 in this measure on the 52 laws whose copy is
  not off. Its systems explain a small part of it: on the 48 of them
  that iterate alike they save 2.5 % of the time, and the rest runs in
  0.76 times the time. The 13 laws that are off bring the figures of
  all the 65 to 0.79 for the time and 0.81 for the rest.
- **The cause of these moves of the rest is not established.** They
  go with the registers that nvcc gives to the kernel. At size 7 a
  kernel takes 96 registers at the median with the default solver and
  123 with TDLS, and its frame with TDLS is 0.70 times as large. When
  the single call took the place of the loop over the columns, the 43
  kernels with TDLS that got over 8 registers more fell to 0.79 times
  their time, the 449 that moved by 8 or fewer to 0.91, and the 22
  that lost more than 8 stayed at 0.99 (geometric means). Two tests
  were made with the columns solved one at a time and not made again:
  between two copies that differ only by code that never runs, the
  copy with more registers, hence fewer threads resident at once, ran
  its rest in 0.89 times the time (12 pairs of 13); and at size 7 the
  kernels with TDLS wrote to the stack near the limit of the card (1.9
  to 2.0 TB/s, where a kernel that only writes reaches 2.3). Neither
  was carried to the end.
- **The tangent operator** is 14, 29 and 27 % of the cost of the
  systems at sizes 6, 7 and 8 with the default solver, 26, 18 and 40 %
  with TDLS. Its cost is a difference of two close times: it comes out
  negative for 20 laws with the default solver and 7 with TDLS, which
  is noise.
- **On 8 laws of the second measure the systems have a third part**,
  which no column gives: the inverse of a 6x6 matrix, or for `C1002` a
  7x7 factorization. It is 58 to 75 % of the time that goes away with
  the default solver on `C0173`, `C0979`, `C1079` and `C1200`, 16 to
  30 % on `C0514`, `C0554`, `C0557` and `C1002`.
- **On 26 laws one system stays in the copy**, and its time in the
  rest: their share left out is too low (`gpu_left_out_how` says it on
  each row). On 8 laws of the first measure it is the 6x6 inverse that
  the text of the law writes (`C0136`, `C0310`, `C0515`, `C0555`,
  `C0556`, `C0980`, `C1198`) or a 6x6 factorization (`C1003`). The
  second measure leaves such systems out, so that laws close to each
  other read apart: `C0979` 18 % and `C0980` 10 %, `C0554` 41 % and
  `C0555` 29 %. On 18 laws in logarithmic strain it is the 6x6 inverse
  of the interface, in both measures (`C0023`, `C0279`, `C0307`,
  `C0334`, `C0463`, `C0478`, `C0480`, `C0481`, `C0483`, `C0486`,
  `C0488`, `C0490`, `C0492`, `C0494`, `C0495`, `C0646`, `C0956`,
  `C1084`). Without the 26 laws the medians of size 7 are 18 % with
  both solvers, for 17 and 15 % above, and those of sizes 6 and 8 do
  not move; at size 7 the ratios of the rest and of the systems, given
  above, move by less than 0.01. At sizes 9 to 15 `C0136` is one of 5
  laws: without it the median is 34.5 % with the default solver, for
  41.
- **From size 9 up the share left out reads low.** On the test kernel
  of the second measure it reads 28 % at size 12 with the default
  solver, where 46 % is known. On the 12 larger laws it is 14 points
  under the counters at the median, 50 at most. On the same kernel,
  samples and counters agree there within 6 points for 11 laws of 12:
  at these sizes the counters stand. For a law that computes in
  `double` they are those of its copy without it (section 6.5), not
  those of section 6.2.
- **Trust.** The two measures agree on the 31 laws that both timed on
  the same kernel: within 5 points on 19 laws for the default solver
  and 23 for TDLS, within 10 on 27 and 29, 19 points at worst. The
  columns `gpu_left_out_error` give 4 points at the median. The same
  measures made again on 28 laws each with the columns solved one at a
  time give the shares of the first time within 2 points at the median
  of every size.
- **The copy is not its plain kernel.** A copy that solves its systems
  can get other registers from nvcc than the plain kernel, and then
  runs at another speed: at size 6 it can be a third faster. In the
  first measure 130 laws were built again with a bound on the registers
  of the copy alone, and the build closest in time to the plain kernel
  was kept: it takes 4 % more time at the median with both solvers, and
  37 kernels of 356 stay 10 % away or more. In the second measure the
  plain kernel was not built again for 152 laws, and `gpu_left_out_ns`
  is the time of the copy. On the 109 of them that ran as published,
  this time is more than 10 % away from that of the row (`gpu_ns`,
  `gpu_tdls_ns`) on 24 laws, with one solver or the other: 12 of size
  6, 11 of size 7 and 1 of size 8. At size 6 the copy with the default
  solver takes down to 0.62 times the time of its row. By the same test
  19 laws of the first measure are off: 1 of size 6 (`C1003`), 9 of
  size 7, 7 of size 8 and 2 larger ones. Without all these laws, the
  time of TDLS over that of the default solver goes from 0.79 to 0.72
  at size 6, from 0.93 to 0.94 at size 7 and from 0.96 to 0.94 at size
  8. For 10 laws the run iterates differently from the row, by more
  than 5 % on K (`C0512`: 1.05 against 2.31, on 20 states):
  `gpu_left_out_how` gives the K of the run.

### 6.7 Outside 3D: a sample

The 23 laws of section 5.8, in 3D and in plane strain in the same
calls, on random directions reduced to the hypothesis at the amplitude
of the 3D row. 5 of them run as a copy without `double` (section 6.5).

- One integration takes 2.2 times less time in plane strain at the
  median (1.3 to 4.1). The share of the linear systems goes from 69 to
  63 %.
- **At size 5 TDLS brings nothing**: its gain is 0.97 at the median of
  7 laws (0.89 to 1.07), where the same laws, of size 7 in 3D, gain
  1.06.
- **Size 4 is apart**: 1.63, 1.89 and 2.52 on 3 laws, two of them
  elasticity alone, against 0.96, 1.57 and 0.97 in 3D. A system of
  size 4 is a single tile of TDLS at its defaults.
- From size 6 up in plane strain (13 laws) the gain is 1.17 against
  1.48 in 3D: the law moved to a smaller size.
- Plane stress, 17 laws: 0.98. In 3D the 23 published kernels give the
  gain of the table within 0.95 to 1.04, but for one law (`C0287`,
  0.88: its kernel with TDLS runs 15 % slower in this sample). For 3 of
  the 5 copies without `double` (`C0088`, `C0498`, `C0919`) the table
  has no gain to compare with.
- Few laws by size: 3 at size 4, 7 at size 5. The shares are those
  of the counters, which read too high below size 9 (section 6.6).

## 7. Compile-time figures for NVIDIA cards

Nothing here was run. `double`, the same flags, an ordinary `nvcc -c`
for `sm_120` (RTX 5080), `sm_90` (H100) and `sm_80` (A100). Registers
and frame: `cuobjdump --dump-resource-usage` on the object, checked
against `ptxas -v`. A kernel may use 255 registers at most; what does
not fit goes to its stack frame. Every kernel that solves the columns
of the tangent operator solves them in one call.

### 7.1 Coverage

On `sm_120`, 796 of the 900 laws have figures with the default solver,
and 458 of the 508 with both solvers. `sm_90` has the same 458.
`sm_80` was built with the default solver: 470 of the 900 laws have
its figures, 446 of the 508 among them. A value of the table that was
not measured says so in `nvidia_how`: `computed` when the generated
code is that of another law up to the names, `estimated` by a model
(section 7.4).

### 7.2 What the figures show

Medians on the laws compiled with both solvers, no launch bound.
Each cell: default solver / TDLS. Ceiling: laws at 250 registers or
more.

| Size | Laws | registers, `sm_120` | ceiling | frame, bytes | code, KiB | registers, `sm_90` | ceiling | code, KiB |
|---|---|---|---|---|---|---|---|---|
| 4-6 | 62 | 128 / 96 | 6 / 6 | 1372 / 1172 | 45 / 36 | 164 / 134 | 6 / 7 | 117 / 29 |
| 7 | 221 | 176 / 168 | 45 / 46 | 2008 / 1368 | 434 / 212 | 168 / 190 | 44 / 49 | 159 / 111 |
| 8-9 | 62 | 198 / 240 | 16 / 19 | 2468 / 2140 | 547 / 344 | 234 / 242 | 14 / 22 | 198 / 175 |
| 10-15 | 39 | 244 / 236 | 17 / 15 | 3784 / 3176 | 333 / 296 | 208 / 228 | 10 / 8 | 183 / 197 |
| 18-19 | 58 | 255 / 255 | 56 / 58 | 7780 / 7028 | 520 / 651 | 255 / 255 | 58 / 57 | 294 / 339 |
| 20-36 | 15 | 255 / 255 | 12 / 13 | 9944 / 8864 | 528 / 493 | 255 / 255 | 13 / 15 | 297 / 387 |

- **From 18 unknowns nearly every law is at the limit of 255.** Above
  it the registers no longer separate the laws: the frame does.
- **Registers read on one card do not hold for another, law by law.**
  At size 7 with the default solver the medians are close, 176 on
  `sm_120` and 168 on `sm_90`, and as many laws are at the ceiling (45
  and 44 of 221). One law moves by 8 registers at the median from one
  card to the other, and by more than 20 on 38 of the 221. `sm_80` and
  `sm_90` are close: 2 registers apart or fewer for nine laws in ten,
  the same number for 313 of 464.
- **The solver moves the registers both ways.** On `sm_120`, from the
  default solver to TDLS, the change is 0 at the median and between
  -21 and +23 for 8 laws in 10. The frame is 16 % smaller with TDLS.
  The code is half as large at size 7 and 31 % larger at sizes 18 and
  19.
- **`float` halves the frame.** On `sm_120`, 115 registers at the
  median against 189 in `double`, half the frame, and 37 laws at the
  ceiling against 150 (449 laws, default solver).
- **The frame is far larger than the matrix** at small sizes: 5.1
  times `8 n^2` bytes at size 7, 2.1 times at size 19. The largest is
  392304 bytes for each thread (`C0440`, size 210).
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
| `sm_120`, default | 46 | 254, 4128, 0, 18 | 254, 4128, 0, 20 | 128, 4508, 655, 45 | 64, 4980, 2709, 45 |
| `sm_120`, TDLS | 46 | 254, 3504, 0, 22 | 254, 3504, 8, 23 | 128, 4016, 806, 45 | 64, 4600, 4021, 45 |
| `sm_90`, default | 19 | 240, 3632, 0, 7 | 240, 3632, 0, 7 | 128, 4008, 768, 18 | 64, 4416, 3314, 19 |

- `(256, 1)` is not the same as no bound: on `sm_120`, 15 laws of 46
  take more registers with it with the default solver and 19 with TDLS
  (8 and 10 more at the median, 48 at most).
- At 128 registers nearly every law spills and the frame grows by 8 to
  9 % at the median; at 64, by 23 % with the default solver and 27 %
  with TDLS.
- These figures say what the compiler does, not which bound is faster.

Settings of TDLS, 27 laws of sizes 6 to 36 on `sm_120`, medians:

| | defaults | tiles of 2 | tiles of 6 | a single tile | `Physical` |
|---|---|---|---|---|---|
| registers | 255 | 252 | 255 | 255 | 255 |
| frame, bytes | 5128 | 5144 | 5296 | 6280 | 5136 |
| code, KiB | 384 | 267 | 540 | 1529 | 375 |
| spill stores, bytes | 8 | 0 | 344 | 222192 | 0 |

Tiles of 2 take the fewest registers at sizes 8 to 13 (189 against
241). From size 13 the code of a single tile is 2 to 22 times larger.

### 7.4 How far to trust them

- These figures are what the compiler reports, and they repeat. The
  3140 rows measured with the single call match the log of `ptxas -v`,
  registers and frame. 80 kernels of the first inventory, which solved
  the columns one at a time, were compiled again and give the same
  figures. In that inventory, ten laws built again from their
  published text, with all their hypotheses and the flags of MFront,
  gave the same figures, and two more, generated and built again
  apart, did too.
- **Estimates.** Randomized trees fitted on the measures, checked on a
  quarter of the laws kept out of the fit. `sm_80` from `sm_90`:
  registers exact at the median, 2 away for nine laws in ten. `sm_90`
  from `sm_120`: 4 registers away at the median, 26 for nine in ten;
  frame within 10 %. Fitted on the first inventory, for a law that does
  not compile, from the generated code alone: 7 registers at the median
  and 39 for nine in ten with a system; without a system the estimate
  says little.
- **What stays estimated.** On `sm_80`, 17 laws. On `sm_90`, 295 laws
  that solve no column keep the values of the first model, two of them
  with TDLS too (`C0369` and `C1093`, of size 1). That model can miss
  the frame of a small law: 14 of them were compiled since, and for 9
  it gave under 100 bytes where the compiler gives over 800.

## 8. Compile-time figures for AMD cards

Nothing here was run. `double`, backend `hip` of the prototype, an
ordinary `hipcc -c` of ROCm 10.1.0 (AMD clang 24) with `-O3 -std=c++20
-DNDEBUG -DTFEL_NO_RUNTIME_CHECK_BOUNDS`, for `gfx942` (MI300) and
`gfx90a` (MI200). Registers, spills, scratch memory (the stack of one
thread) and group memory are read in the notes of the code object; the
remark `kernel-resource-usage` of the compiler gives the same values.
Every kernel that solves the columns of the tangent operator solves
them in one call.

### 8.1 Coverage

Of the 508 laws: `gfx942`, 457 measured with the default solver and
458 with TDLS; `gfx942` with a declared workgroup size of 256, 448;
`gfx90a`, 455 with the default solver and 446 with TDLS. Samples of
46 or 47 laws: a declared size of 64, `float`, TDLS with 256, `gfx90a`
with 256. A value of the table that was estimated says so in
`amd_how`.

### 8.2 What the figures show

Medians, `gfx942`, no declared workgroup size unless said. Scratch in
bytes, code in kB.

| Size | Laws | vector spills | scratch | code | registers, 256 | scratch, 256 | TDLS: vector spills | scratch | code |
|---|---|---|---|---|---|---|---|---|---|
| none | 274 | 0 | 0 | 5 | | | | | |
| 4-6 | 61 | 172 | 1536 | 31 | 159 | 1432 | 8 | 1324 | 20 |
| 7 | 221 | 237 | 1912 | 64 | 173 | 1776 | 24 | 1696 | 46 |
| 8-9 | 62 | 324 | 2672 | 96 | 234 | 2224 | 120 | 2304 | 69 |
| 10-14 | 38 | 917 | 3940 | 89 | 256 | 3304 | 363 | 3560 | 103 |
| 15-21 | 64 | 462 | 8384 | 104 | 311 | 7224 | 1063 | 7936 | 212 |
| 24-60 | 11 | 810 | 10696 | 115 | 320 | 9632 | 381 | 12016 | 341 |

At sizes 4 to 6 the columns of TDLS rest on 62 laws: `C0710` has only an
estimate with the default solver.

- **Without a declared workgroup size the registers separate
  nothing.** 380 of 457 laws stop at 128 vector registers: the
  compiler assumes groups of 1024 threads. The spills separate the
  laws in part (rank correlation with the size: 0.50), the scratch
  bytes best (0.75).
- **With a declared size of 256 the registers do separate them**:
  222 at the median, up to 512, and 411 of 448 laws spill no vector
  register, against 16. The scratch falls by 9 % only. On the sample,
  a declared size of 64 needs the same registers and scratch as 256.
- **Group memory.** In 346 of 457 laws the compiler moves small arrays
  of the stack to the memory of the group, up to 32 bytes for each
  thread of the declared size: 32768 bytes for a group without a
  declared size, 8192 with 256, 2048 with 64. The prototype declares
  none.
- **TDLS at its defaults.** Without a declared size it spills fewer
  vector registers than the default solver up to size 14, and more in
  60 laws only of 457, 48 of them from size 15 up; its scratch is 11 %
  smaller at the median. With 256, on 47 laws: the same registers and
  13 % less scratch. The code is 0.72 times as large up to size 7 and
  2.0 times from size 15.
- **`float`**: half the scratch.
- **The stack has a limit** of 131056 bytes: `C0440` (size 210) builds
  on neither card.
- **Against nvcc.** The scratch over the frame of `sm_120`: 1.03 at
  the median, rank correlation 0.95. The two compilers order the laws
  alike by stack.
- **`gfx90a` against `gfx942`** (455 laws): same limit of 128
  registers, same scratch, 1.4 times more code.

### 8.3 How far to trust them

- The figures are what the compiler reports, and they repeat: 48
  kernels of the first inventory, which solved the columns one at a
  time, were compiled again and give the same figures. In that
  inventory 30 builds drawn over the settings had been made twice with
  equal figures, and one more generated and built apart with the same
  result. On five laws the linked library held the same code object
  as the `hipcc -c` build.
- **They belong to a compiler version.** One law had 118 vector spills
  with clang 24 and 572 with clang 17 (columns solved one at a time).
- **The laws that `hipcc` refuses** are `estimated` in the table. For
  62 texts with a system the figures were taken again. 40 of them, 22
  laws and their near copies, hold what the compiler gives for a copy
  corrected for the card: throws and prints taken out, functions of
  the law marked for the device. On 48 kernels of 16 laws that compile
  as published, such a copy gives the same registers, spills and
  scratch. The 22 others, all of them laws, hold a regression on the
  generated code: a file is missing, or the text is faulty. The table
  does not say which of the two a row holds.
- **The regression**, checked on a quarter of the laws kept out of its
  fit. For `gfx90a`, from the code and the figures of `gfx942`: the
  scratch is within 4 % for nine laws in ten. From the code alone, on
  `gfx942`, the scratch is off by a factor of 1.6 at the median and
  3.7 for nine in ten, the vector spills by 1.9 and 5.6: an order of
  magnitude for the first, and the second should not be used.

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
  two runs of the same states do not iterate alike. Five generator
  tests of size 1 (`C1180` to `C1183`, `C1185`) read values that their
  text never sets: with GCC one integration takes about 210 or 1320
  cycles in one same run, and the table holds the shorter time.
- **No converging state.** On CPU, 2 laws are written to fail. 19
  others had no converging state with the first loadings and have one
  now: each time a property, an initial variable or an external
  variable had no meaningful value (section 5.1). On the card, 17 laws
  had none with the first states: 2 are the laws written to fail, the
  15 others run now, 2 of them once their constants are in MPa (section
  6.1). The states were at fault on CPU, and for 13 of the 17 laws of
  the card, which did not converge in `double` either. The 2 laws now
  in MPa (`C0210`, `C0213`) converge in `double`: a constant of their
  source is zero in `float`.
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
  iterations. About 20 others mix `double` literals with the numerical
  type and do not compile in `float` as written. 178 of the laws timed
  on the card compute more than 20 operations in `double` in their
  `float` kernel, most often because of a literal without a suffix
  (section 6.5).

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
- **In the timed runs, points of 7 laws do not converge with TDLS at
  its defaults and GCC**, while all converge with the default solver.
  On the 526 rows timed with the single call: 3 points of 80 for
  `C0566`, 2 of 79 for `C1105`, 1 for `C0136`, `C0824`,
  `C0893`, `C0894` and `C1094`. The default solver loses more points
  than TDLS on no row. With Clang TDLS loses more points on 5 laws
  (`C0566`, `C0824`, `C1094`, `C1105`, `C1203`), and the default solver
  on `C1101` and on the near copies `C0312` and `C1102`, by 1 or 2
  points each time.
- **That count is not neutral.** The points of a loading are the
  states that the default solver built with GCC reaches when it marches
  the loading by itself. It loses none by construction.
- **Of the 10 points lost with GCC, 3 are a weakness of TDLS at its
  defaults, all of `C0566`. The 7 others are rounding.** Each point was
  run 200 times, the gradients of its step moved in their tenth digit.
  The 3 points of `C0566` converge 30, 149 and 23 times with TDLS at
  its defaults, against 176, 193 and 200 with the default solver and
  189, 193 and 200 with a single tile. On the 7 others no solver is
  steadily ahead:
  `C1105` converges 192 to 197 times with each, `C0824` 184 to 193,
  `C0893` and `C0894` once at most, `C1094` 58 times with the default
  solver and 104 with TDLS. `C0136` converges 141 times with the
  default solver and never with TDLS under GCC, 2 times and never
  under Clang.
- **The cause on `C0566`.** The first Newton step overshoots. The
  matrix, of size 30, then has 4 rows near `1e20` among rows near 1.
  TDLS keeps a pivot of 1 found in its tile above `3e20` further down
  the column. With the whole column searched
  (`.oot_pivot_threshold = 1e300, .oot_first_acceptable = false`), TDLS
  does as the default solver on the three points: 194, 190 and 200
  times of 200. Neither `relative_pivot_threshold` (0.01, 0.5 and 1
  tried), nor an `oot_pivot_threshold` up to 1, nor a tile up to 12
  repairs it.
- **Each solver marching by itself**, steps reached of 640 on the 8
  laws named above, GCC then Clang: the default solver 551 and 545,
  TDLS at its defaults 502 and 472, TDLS with the whole column searched
  542 and 557. `C0566` alone: 80, 41 and 80 steps of 80 with both
  compilers.
- **On the card**, in `float`, on the 70787 states where the default
  solver converges, TDLS at its defaults fails on 197 and TDLS with the
  whole column searched on 124. This count is not neutral either: the
  default solver is at 0 by construction.
- **The price of the whole column**, with the settings above and tiles
  of 4, on the whole integration: 3 to 15 % on CPU by size class, and
  on the card 1 to 4 % with equal states in a block, 4 to 18 % with a
  state per thread. Issue 39 of TDLS proposes a knob for this search.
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
  the raw records of the runs. The first form of the code was timed
  again beside the single call, on CPU and on the card (sections 5.4
  and 6.4). 26 laws on CPU and 16 on the card were timed a second
  time, apart and without sight of the table (same sections), before
  the single call. The sections added last (5.5 to 5.8, 6.6, 6.7) were
  read three times by readers who had the tables and not the checks:
  they recomputed each figure, and what differed was corrected. After
  the single call six more readings were made apart, with the raw
  records: most tables were recomputed, and what differed was
  corrected.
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
  compared with the raw records of the runs. Both checks were made on
  the first form of the code. With the single call the kernels were
  counted again, 3 laws change, and the time of the law beside its
  copy was compared with the time of its row (section 6.5).
- **Rows timed with the display on.** The comparison above showed
  them. The 76 times taken again were compared with the raw records
  of the runs, and their states, iterations and registers with those
  of the first campaign: the same.
- **The arithmetic intensity.** Two counts were made apart, from the
  same brief. On the same points each equals the method of section 5
  within one operation: one on 478 laws, against that method run
  again; the other on 43 laws of 44, against the columns of the table
  (`C0442` is counted there at two other points). Their bytes are
  equal but for 24 bytes on 6 laws and 8 on 4. Their operations for
  one integration are equal at the median and within 5 % for 417 laws
  of 481: one counts the points of the loading, the other takes the
  parts of two points at the K of the loading, and the two differ
  where the points of a loading do not cost alike (0.68 to 1.34). The
  table holds the count on the points of the loading. Its rows were
  compared with the raw records.
- **The operation counts of section 5.** The count of the arithmetic
  intensity ran the method of section 5 again, on the loading of the
  times. It equalled the columns `flops_*` on 446 laws of 456. Of the
  10 others, 4 still held the count of their first loading (`C0532`: 3
  times too high): they now hold the new one. The 6 last are counted
  at two other points of the same loading, chosen in its other regime.
  23 laws timed after the first campaign had no count: they hold the
  new one too. For these 27 laws the libraries were built again and
  counted with both solvers at the same points; the default solver
  gave its count again, to the operation. For one of them (`C1094`)
  TDLS does not converge at these points: its solve keeps the count of
  the first campaign. With the single call 525 of the 526 rows were
  counted again (`C0440` is too long), at the points of the count that
  the table held, and the table holds the new counts. For `C0534` that
  count was on an earlier state: the new one is on the state of the
  times. One solve counts as before. The systems of the tangent
  operator move by more than 1 % on one row with the default solver
  and on 69 with TDLS.
- **The sample outside 3D.** Its card rows were compared with the raw
  records, and its 3D rows with the table (sections 5.8 and 6.7).
- **The tangent operator in one call.** The code that was timed was
  compared with the one that the MFront of `master` writes (section 4):
  11 068 functions for the CPU and 2320 for the card, none different.
  The comparison was made again, by other programs, on 60 laws of the
  CPU and 6 of the card drawn at random. Around these functions
  `master` differs a little: it leaves the stiffness and the pivots of
  TDLS without a first value, and has other error branches. On 15 laws
  of the card the first gives 0.98 to 1.00 times the time; on CPU it
  was not timed. The results of the two forms were compared. On CPU,
  Clang gives the same bits on the 526 rows with both solvers. GCC
  rounds otherwise: the largest relative gap is `3e-13` with the
  default solver, and `1e-12` with TDLS on 519 rows. On 4 of the 7
  others TDLS takes another number of iterations on one or two points:
  `C0300` (17 to 23 and 70 to 38, a gap of `4e-4`), `C0081` (2 to 1 and
  1 to 2, `2e-5`), `C1101` and its near copy `C1102` (32 to 36,
  `9e-8`). On the 3 last (`C0528`, `C0336`, `C0078`) the iterations are
  the same and the gap is `1.1e-10` or less. These gaps are those of
  the points where both forms converge: with GCC and TDLS `C0566` loses
  one point more with the single call and `C1094` one fewer. On the
  card, 502 of 529 rows give the same bits, 26 differ by rounding, and
  `C0221` does not repeat itself (section 9). In `float` the rounding
  of a few states is large, for the laws as published: a relative gap
  of 0.23 at most for `C0582` and `C0515`, 0.10 for `C0469`, 0.08 for
  `C0552` and 0.03 for the near copy `C0489`, under `4e-3` for the 21
  others. It sits in the tangent operator, or in a state variable for
  `C0515`; the stresses stay within `7e-4`, but for `C0489` (`1.1e-2`).
  For the first three the two solvers are as far apart from each other.
  The 161 copies without `double` that were timed in both forms
  (section 6.5) were compared too: 154 give the same bits. Three of the
  7 others are copies of laws whose bits do not change: that of `C0512`
  has the largest gap, 0.81 in the tangent operator and 0.33 in a state
  variable with the default solver, on states where its two solvers are
  0.50 to 1.6 apart; those of `C0300` and `C0335` stay under `1e-5`.
  Built without fused multiply-add, the pairs tried again are equal bit
  for bit: 146 on CPU, the 30 worst included, the 26 of the card and
  the 7 copies. The times and the gains of the card were recomputed
  from the raw records on the 514 rows, and the 2556 totals of the CPU
  on the 701 rows timed: each is the smallest pass. The old form is not
  in the table: the figures of section 5.5 that compare the two forms
  come from the records of the same runs.
- **The tangent operator on CPU.** The clock and the operation count
  mark the tangent operator by one call of the generated code. The
  `ImplicitFiniteStrain` language generates another one: the systems
  of its tangent operator had been counted with the other systems,
  for 31 rows. The table gives them as tangent systems; these laws
  solve no other system.
- **The architecture flag.** The 528 rows of the first sample (the 43
  laws, and `C0459`, added by hand and kept out of the medians) were
  compared with the raw passes. The rows of the 40 laws timed again
  were compared with the table at `x86-64-v3` (section 5.7).
- **The systems left out on the card.** Two measures were made
  apart, from the same brief. Every row of both (380 and 374) was
  recomputed from the raw records: share, time of the plain kernel,
  display in power save before and after. About three hours after its
  start, one of the two saw the method and the medians of the other.
  Its method was older; it timed a part of its laws again after that,
  for a defect that its own tests had found. Both were run again with
  the single call. The 356 shares of the first were recomputed from
  its raw times, and with both the kernel without its systems goes
  through the same iterations as the one that solves them. On the 31
  laws that both timed on the same kernel the shares agree within 5
  points for 19 laws with the default solver and 23 with TDLS (section
  6.6).
- **The compile-time figures.** Sections 7.4 and 8.3.

- **The search of 2027-01-01.** Each text that it adds has its file
  kept, and was compared again with the tables. A list of 120 public
  texts that another reading of GitHub had found was not given to
  the search: it found the 120 again. Every repository of GitHub
  that the column `provenance` names answers a request made without
  account. 120 entries of that column drawn at random were fetched
  again at their commit and path: the 120 give the text of their
  row. The 2090 copies that the rows of the first four searches
  named were checked one by one. The fifth search met 1963 of them
  again, at the same address and path, with the same text. 97 were
  checked on the clones, 28 of them pages or pictures that quote the
  law. 30 are the files of MGIS that the prototype patches. That
  check corrected 25 cells: the path of 19 listings, which was the
  name given by their extraction and not their page, and one copy
  attached to the wrong row of two near copies (`C0259`, `C0262`).

## 12. Limits

- **The rows to fill.** 895 of the 2117 rows hold a name and a
  provenance only (section 1). They are in no count, share or time of
  this document.
- One machine, one processor, one card, one version of each compiler.
  Section 5.2 shows what one compiler changes. The CPU times are
  taken with `-march=x86-64-v3`, not with the `-march=native` of
  `mfront --obuild`: section 5.7 gives the difference on a sample.
- The times rest on the prototype of the interface `generic-parallel`,
  not on a release of TFEL.
- The code around the tangent operator is that of the prototype, not
  that of TFEL `master`. Only the call that solves the columns is that
  of `master` (sections 4 and 11).
- **What was not taken again with the single call**, and still solves
  the columns of the tangent operator one at a time:
  - on CPU, the settings of TDLS and `-O2`, for their gains on the
    whole (section 5.3); the comparison of the loadings (5.4); the
    arithmetic intensity and the samples behind its classes (5.6); the
    test of `-mtune` (5.7);
  - on the card, a single tile from size 18 up (6.3); the comparison
    of the first and new states, the states in error and the matrices
    with NaN (6.4); the elastic states of `C0689` (6.5); the two tests
    on the cause of the moves of the rest (6.6);
  - the second measures of sections 5.4 and 6.4, which compare with
    the table as it was;
  - at compile time, the figure of clang 17 (8.3).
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
  were not examined all run above 2.05 iterations but one, and 1 law
  in 15 of a sample of them had stayed elastic.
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
- On the card, below size 9, the counters and the samples say where
  the threads are, not what goes away with the systems: section 6.6
  measures the second, within 4 points at the median. From size 9 up
  that measure reads low, and neither is what a solver can gain. The
  cause of the moves of the rest of the kernel is not established.
- On the card the `float` kernel of 178 laws computes a part in
  `double`, which this card runs slowly: their share is too low as
  timed. Section 6.5 gives it without these operations for 168 laws.
- On the card the share of the 20 laws in logarithmic strain leaves out
  one 6x6 inverse, which the share on CPU holds (section 6).
- The settings of TDLS were tried on samples of 17 to 28 laws, one
  knob at a time, then a few together. They are not a tuning.
- Of the 384 laws of size 1 to 3 or without a system, 77 were timed on
  CPU with the default solver, 3 of them with TDLS too (`C0369`,
  `C0913`, `C1093`), and none on the card.
- Nested behaviours and the inverses written in a law keep the default
  solver in the TDLS variant.
- 3D, but for a sample of 23 laws in plane strain, axisymmetry and
  plane stress (sections 5.8 and 6.7). Other hypotheses give smaller
  systems and fewer registers.
- The arithmetic intensity is counted for one compiler and one
  loading, in 3D. Its classes rest on public figures of five
  machines; the samples of section 5.6 support their order, not their
  boundaries.
- Not done: the MTest points replayed on the card, the second tier of
  near copies on the card, `sm_80` with TDLS, and the `sm_90` figures
  of 295 laws that solve no column, which stay estimated.

## 13. The table

`mfront_behaviours.tsv`: tab-separated, one header line, one row for
each of the 2117 texts, 176 columns. `unknown`: the value is not
known. `not_applicable`: it has no meaning for that row. `to_do`: the
value was not looked for yet; the rows `C1223` to `C2117` hold it in
every column but `id`, `behaviour` and `provenance` (section 1). The
rows of near copies carry their own figures when they were measured.

- **Identity.** `id`, `behaviour`, `same_as`, `category`, `places`,
  `copies` (number of files with that text), `paths` (one path for
  each place, as `place:path`), `provenance`.
- **Provenance.** `provenance` names the places where the text was
  read, separated by ` | `, each as `address @ what was read : path`.
  - For the rows `C0001` to `C1222`: first the places of the column
    `places`, with the commit of section 14; then the other places
    where the search of 2027-01-01 met the same text.
  - What that search read is a branch, a pull or merge request, a
    release or a version, followed by the commit when the place has
    commits. When a place holds the text on several of them, one is
    named: the default branch if it is among them, else a branch
    before a request, the shortest name first.
  - Every repository that is not a fork is named. A fork, a record,
    a package or an image is named only for a text that no
    repository other than a fork holds. A fork is a repository that
    its host declares so.
  - A path that ends with `.md` or `.cxx` is a page or a picture
    that quotes the law. A path with `!/` is a file inside an
    archive.
  - In `MMM-GPU-Proto`, a path under `mgis/` is not a file of the
    repository: it is the file of MGIS with the patches of the
    prototype, folder `patches/mgis`, applied.
- **Facts** (section 3). `dsl`, `bricks`, `integration`, `algorithm`,
  `jacobian`, `newton_size_3d`, `newton_size_by_hypothesis`,
  `tangent_system`, `tangent_right_hand_sides_3d`, `other_systems`,
  `nested`, `state_bytes_3d`, `mtest_files`, `generates`,
  `generates_gpu`.
- **CPU** (section 5), in cycles. `cpu_loading` (`mtest` or
  `synthetic`), `cpu_loading_detail` (the test file, or the amplitude
  and where the properties come from), `cpu_iterations` (mean K),
  `cpu_regime` (`single regime`, `reached`: the loading goes through
  the other regime of the law, or `not checked`), `cpu_regime_points`
  (points of the loading in the other regime, in %). Then for `gcc`
  and `clang`, with the default solver: `cpu_<c>_cycles` (one
  integration), `cpu_<c>_fixed`, `_residual`, `_solve`,
  `_tangent_solve`, `_tangent_rest`, `_other_solve` (the parts),
  `cpu_<c>_share` (at the K of the loading, in %),
  `cpu_<c>_share_at_3`, `cpu_<c>_share_second_method`,
  `cpu_<c>_tangent_part` (the systems of the tangent operator in the
  time of all the linear systems, in %; section 5.5). With TDLS at its
  defaults: `cpu_<c>_tdls_cycles`, `cpu_<c>_tdls_solve`,
  `cpu_<c>_tdls_tangent_solve`, `cpu_<c>_tdls_share`,
  `cpu_<c>_tdls_share_at_3`, `cpu_<c>_tdls_tangent_part`,
  `cpu_<c>_tdls_gain_solve`, `cpu_<c>_tdls_gain` (the whole
  integration, at equal K). `cpu_status` (with `tangent operator
  solved in one call` on the 526 rows timed again for it, the columns
  `flops_*` included, and `timed again, code unchanged` on the 175
  others). A share and a tangent part are taken at the K of their own
  row. `cpu_iterations` is the K of the default solver with GCC, or
  with Clang where GCC has no row; K can differ from one solver or
  compiler to the other.
- **Operations** (section 5). `flops_iterations` (the systems solved
  in the Newton loop at the point counted: 0 for `C0357` and `C0360`,
  which iterate without one), `flops_fixed`, `flops_residual` (one
  evaluation), `flops_solve`, `flops_tangent_solve`,
  `flops_tangent_rest`, `flops_other_solve`, `flops_total` (one
  integration at that point: it holds every evaluation of the
  residual, more than K + 1 on 7 rows where the law evaluates it again
  without solving), `flops_tdls_solve`. They are counted on one or two
  points of the loading and describe these points: for 29 laws of 479
  the mean of the loading is more than 35 % away from `flops_total`.
  Two timed laws of the 508 have no count (`C0017` and `C0440`, of
  sizes 60 and 210).
- **Arithmetic intensity** (section 5.6), default solver, GCC,
  `double`, counted with the columns of the tangent operator solved
  one at a time. `intensity_operations` (one integration: the mean of
  the loading, the points of `flops_total` or the parts, as
  `intensity_how` says), `intensity_operations_at_3` (a point of three
  iterations, from the parts; taken from the second count where it has
  one, so the two columns do not always rest on the same points),
  `intensity_bytes_read`, `intensity_bytes_written`, `intensity` and
  `intensity_at_3` (operations per byte), `intensity_class` and
  `intensity_class_at_3` (`low`, `medium`, `high`), `intensity_how`.
- **RTX 5080** (section 6), `float`. `gpu_iterations`,
  `gpu_converged_fraction`, `gpu_ns` (one integration, default solver),
  `gpu_share` (counters, at the K of the loading, in %; the counters
  and the second method leave out the inverse of the logarithmic
  strain: section 6), `gpu_share_at_3`, `gpu_share_second_method`,
  `gpu_tdls_ns`, `gpu_tdls_iterations`, `gpu_tdls_share`,
  `gpu_tdls_gain`, `gpu_registers`, `gpu_frame_bytes`,
  `gpu_tdls_registers`, `gpu_tdls_frame_bytes`, `gpu_loading_detail`
  (the states and where the properties come from), `gpu_regime` and
  `gpu_regime_states` (as `cpu_regime`, in % of the states),
  `gpu_double_operations` (additions, multiplications and fused
  operations in `double` in the kernel with the default solver),
  `gpu_double_time_ratio` and `gpu_tdls_double_time_ratio` (time of the
  law over that of a copy without `double`, in one run),
  `gpu_share_with_double`, `gpu_share_without_double`,
  `gpu_tdls_share_with_double`, `gpu_tdls_share_without_double`,
  `gpu_tdls_gain_with_double`, `gpu_tdls_gain_without_double` (the law
  and its copy in that run; section 6.5), `gpu_status` (with any change
  made to the law or to its states, the states left out of that run, a
  first time taken with the display on, and `tangent operator solved in
  one call` on the 514 rows timed again for it).
- **RTX 5080, the systems left out** (section 6.6), `float`. For the
  default solver: `gpu_left_out_ns` (the plain kernel in that run, or
  its copy that solves its systems where `gpu_left_out_how` says so),
  `gpu_left_out_share` (time that goes away when the systems are left
  out, in %; on the 26 laws named in section 6.6 one system stays in),
  `gpu_left_out_share_at_3` (the same at three iterations, an estimate;
  `unknown` for 76 laws), `gpu_left_out_newton_solve_ns` (one Newton
  solve), `gpu_left_out_tangent_ns` (the systems of the tangent
  operator, solved in one call; a difference of two close times,
  negative for 20 laws; on 8 laws a third part of the systems has no
  column, section 6.6), `gpu_left_out_tangent_part` (their part of the
  time that goes away, in %), `gpu_left_out_error` (in points; first
  measure: the largest distance between its readings of the share;
  second measure: half the distance between its two readings, plus 4
  points up to size 9 and 10 beyond), `gpu_sampled_share` (second
  measure only: samples of the profiler that fall in the systems,
  in %). With TDLS at its defaults, without a share at three
  iterations: `gpu_tdls_left_out_ns`, `gpu_tdls_left_out_share`,
  `gpu_tdls_left_out_newton_solve_ns`, `gpu_tdls_left_out_tangent_ns`,
  `gpu_tdls_left_out_tangent_part`, `gpu_tdls_left_out_error`,
  `gpu_tdls_sampled_share`. `gpu_left_out_how`: the kernel that was
  timed, the measure that the row comes from (the first where a law has
  both and the first ran on 10 states or more), then the two shares of
  the second, and the K and the states of the run where its K is more
  than 5 % away from `gpu_iterations`. On 26 rows it ends with the
  system that stays in the copy, hence in the rest: `the copy keeps the
  6x6 inverse of the interface` (18 laws in logarithmic strain) or `the
  copy keeps the other system of the law` (8 laws of the first measure:
  the inverse that their text writes, or the factorization of `C1003`).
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

A share can fall outside 0 to 100, because it compares two separate
times: `gpu_share_second_method` passes 100 on 9 laws of sizes 13 to
20 whose systems take most of the time (130 at most),
`cpu_<c>_share_second_method` on `C0440`, and
`gpu_tdls_left_out_tangent_part` on `C0505`. The shares left out, at
the K of the loading or at three iterations, are negative on a few
laws of sizes 6 and 7 where the systems weigh little (-6.7 at worst),
and a tangent part is negative where its tangent time is.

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
| `mofem` | https://bitbucket.org/mofem/mofem-cephas | cdc184a 2026-09-18 | 9 | 8 |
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

The rows `C1223` to `C2117` have no key of place. Their places are in
the column `provenance`, with those that the search of 2027-01-01
added to the other rows. That column names 205 addresses:
115 for the rows `C0001` to `C1222`, and 90 more for
the rows to fill. The rows to fill, by host:

| Host | Places | Rows |
|---|---|---|
| github.com | 73 | 788 |
| gitlab.com | 14 | 100 |
| gitlab.opengeosys.org | 6 | 30 |
| src.koda.cnrs.fr | 5 | 22 |
| hub.docker.com | 5 | 20 |
| code-aster.org | 11 | 17 |
| sourceforge.net | 11 | 14 |
| search-data.ubfc.fr | 1 | 11 |
| bitbucket.org | 4 | 5 |
| gitlab.enpc.fr | 2 | 5 |
| anaconda.org | 1 | 2 |
| gitlab.cs.man.ac.uk | 1 | 2 |
| old.mdls.fr | 1 | 2 |
| quay.io | 1 | 2 |
| zenodo.org | 1 | 1 |
