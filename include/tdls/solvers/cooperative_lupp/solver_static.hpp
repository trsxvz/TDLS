#ifndef TDLS_SOLVERS_COOPERATIVE_LUPP_SOLVER_STATIC_HPP
#define TDLS_SOLVERS_COOPERATIVE_LUPP_SOLVER_STATIC_HPP



/* The elimination and substitution kernels of this file are derived from
   MAGMA 2.10.0, magmablas/zgesv_batched_small.cu, function
   zgesv_batched_small_device (authors Azzam Haidar and Ahmad Abdelfattah).
   Those portions are distributed under the MAGMA license, reproduced
   below as required by it:

   Copyright (c) 2009-2023, The University of Tennessee
   All rights reserved.

     Redistribution and use in source and binary forms, with or without
     modification, are permitted provided that the following conditions
     are met:

     * Redistributions of source code must retain the above copyright
       notice, this list of conditions and the following disclaimer.
     * Redistributions in binary form must reproduce the above copyright
       notice, this list of conditions and the following disclaimer in the
       documentation and/or other materials provided with the distribution.
     * Neither the name of the University of Tennessee, Knoxville nor the
       names of its contributors may be used to endorse or promote products
       derived from this software without specific prior written permission.

     This software is provided by the copyright holders and contributors
     ``as is'' and any express or implied warranties, including, but not
     limited to, the implied warranties of merchantability and fitness for
     a particular purpose are disclaimed. In no event shall the copyright
     holders or contributors be liable for any direct, indirect, incidental,
     special, exemplary, or consequential damages (including, but not
     limited to, procurement of substitute goods or services; loss of use,
     data, or profits; or business interruption) however caused and on any
     theory of liability, whether in contract, strict liability, or tort
     (including negligence or otherwise) arising in any way out of the use
     of this software, even if advised of the possibility of such damage.
*/



/// \file
/// \brief CooperativeLUpp solver: LU with partial pivoting held in the
/// registers of a group of threads, one system per group.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
/// \copyright The elimination and substitution kernels of this file are
/// derived from MAGMA 2.10.0 (Univ. of Tennessee, Knoxville; Univ. of
/// California, Berkeley; Univ. of Colorado, Denver), file
/// magmablas/zgesv_batched_small.cu, function zgesv_batched_small_device,
/// authors Azzam Haidar and Ahmad Abdelfattah. Those portions remain
/// subject to the MAGMA license (BSD 3-Clause), reproduced in full in the
/// comment at the top of this file as required by it.
///
/// One system is solved by a group of threads_per_system threads. The
/// solver factors S, the stored matrix read column-major: S = A under the
/// column-major layout, S = A^T under the row-major one, the default.
/// Thread tx holds rows tx, tx + threads_per_system,
/// tx + 2 * threads_per_system and so on of S, rows_per_thread of them,
/// in registers: rows of A under the column-major layout, columns of A
/// under the row-major one. In both layouts the threads of a group thus
/// read consecutive addresses, the access pattern the design of MAGMA
/// rests on. The threads cooperate through a small workspace (shared
/// memory on GPU) and a barrier, deduced or provided by the caller. The
/// factorization is the right-looking LU with partial pivoting of
/// MAGMA's register-blocked small-system kernel, applied to S: same
/// operations, same order and, with Config.relative_pivot_threshold = 1,
/// same pivot choice; a smaller threshold keeps the row in place more
/// often, and the pivots then differ. Under the column-major layout,
/// P A = L U and the solve is MAGMA's: L y = P b folded into the
/// factorization, then U x = y. Under the row-major layout, P A^T = L U,
/// so A = U^T L^T P: the pivoting interchanges columns of A, which is
/// partial pivoting of A^T and as stable, and the solve is the mirror of
/// MAGMA's: U^T z = b folded into the factorization, then L^T w = z,
/// which divides by nothing since L has a unit diagonal, and x = P^T w.
/// The rest of this documentation speaks of the rows of S. By default
/// pivoting is logical: rows never move, each thread tracks the position
/// of its rows in the pivoted order (MAGMA's rowid) and the pivot array
/// records it.
/// Config.row_interchange selects physical row interchanges instead,
/// the scheme of LAPACK: the rows move between the threads, so that the
/// row at position k always lives in slot k / threads_per_system of
/// thread k % threads_per_system. Both schemes choose the same pivots
/// and run the same operations in the same order. On a matrix they do
/// not declare singular, their solutions are bitwise identical, up to
/// the multiply-adds a compiler may fuse differently in each (see
/// CooperativeLUppConfig::row_interchange). The mapping of rows to
/// threads changes nothing in the arithmetic either, so every value of
/// rows_per_thread produces bitwise-identical results on identical
/// inputs. Config.relative_pivot_threshold below 1 relaxes the pivot
/// choice, the same way in both schemes. The runtime dimension variant
/// is CooperativeLUppSolverDynamic (solver_dynamic.hpp).
///
/// **Calling convention.** Every thread of the group calls the same entry
/// point, with the same template arguments, the same operands (or, for
/// an internal operand, its own slice), the same workspace and its own
/// rank tx in [0, threads_per_system). The solver never sees a global
/// thread index: callers pre-offset every remote pointer with the system
/// index and pass a runtime stride, as for the TiledLUpp solvers, or a
/// stride known at compile time as a template argument (see
/// tdls::dynamic_stride).
///
/// **Barrier.** The last argument, `sync`, is the barrier of the group,
/// and most calls omit it. By default, tdls::AutoSync, the solver deduces
/// it from the compilation target: nothing with one thread per system;
/// on GPU, the lanes of the group within their warp or wavefront,
/// checked on entry; on CPU, a barrier held in the workspace. A caller
/// passes its own barrier only where the compiler asks for one, or for a
/// group that the deduced barrier does not know, such as a group larger
/// than a warp. Any callable taking no argument serves, invoked by every
/// thread of the group, that makes the memory writes of each thread
/// visible to all of them, in the workspace and in the operands: a block,
/// SYCL group, Kokkos team or CPU thread barrier. It is then used as is,
/// without any check. make_sync returns the deduced barrier, for a caller
/// that also needs it for its own exchanges. tdls::NoSync, no barrier at
/// all, is refused at compile time for a group of several threads.
/// core/group.hpp details these cases, and what the solver checks.
///
/// **Fixed barrier sequence.** Every entry point executes a sequence of
/// barriers set by N, the row interchanges, the layout and the entry
/// point alone: it never depends on the data, not even on a singular
/// verdict, which is returned at the end instead of by an early exit. A
/// barrier wider than the group (a whole warp, a work-group, a team) is
/// therefore valid as well, provided every thread of its scope makes the
/// same sequence of calls.
/// Between two barriers, no workspace element is written by one thread
/// while another thread accesses it, so the solver is free of data races
/// even when the threads of a group do not run in lockstep.
///
/// **Inputs on entry.** Each thread reads only the entries of its own
/// rows of S and of the right-hand side: the matrix entries
/// S(tx + K * threads_per_system, c) and the right-hand-side entries
/// tx + K * threads_per_system. A caller that builds them in that thread
/// needs no barrier before the call: under the row-major layout, the
/// columns of A of the thread.
///
/// **Results on return.** Every entry point ends with a barrier. When a
/// thread returns, every thread of the group has written its results
/// (factored rows, pivot entries, solution entries), and they are
/// visible to the whole group, whatever the residency of the operands: a
/// thread may read the solution entries of the others at once. The
/// workspace is free again on return as well, so the caller may reuse it
/// immediately, for instance to exchange data between the threads.
///
/// **Residency.** Each operand has an *internal* mode, selected by the
/// `internal_rhs` / `internal_piv` / `internal_matrix` template booleans:
/// the operand is then the slice of the calling thread, a plain
/// caller-local array, and the stride is ignored. In *external* mode the
/// operand is the whole object, in memory reachable by every thread of
/// the group, walked with the stride.
///   - matrix: external element (r, c) of A lives at
///     `A[((r)*N+(c))*A_stride]` under the default row-major layout,
///     `A[((c)*N+(r))*A_stride]` under the column-major one. Element
///     (v, c) of S thus lives at `A[((c)*N+(v))*A_stride]` in both. The
///     internal slice holds the rows_per_thread rows of S of the thread:
///     element c of row tx + K * threads_per_system lives at
///     `A[c*rows_per_thread+K]`. It is the block of A made of these
///     vectors, stored in the layout of Config.layout: the
///     N x rows_per_thread block of the columns of the thread, row-major,
///     or the rows_per_thread x N block of its rows, column-major. With
///     one thread per system, the slice is the whole matrix in that
///     layout.
///   - pivot: under logical row interchanges, external entry r holds the
///     position of physical row r of S in the pivoted order. This maps
///     physical to logical rows, the inverse of the TiledLUpp convention.
///     Under physical ones, entry k holds the original index of the row of
///     S at position k, as in the TiledLUpp solvers. Under the row-major
///     layout, the rows of S are the columns of A. The internal slice holds
///     the entries of the rows of the thread, entry K for row
///     tx + K * threads_per_system.
///   - right-hand side and solution: external entry r is row r; the
///     internal slice holds entry tx + K * threads_per_system at index K.
///
/// Element offsets are computed in 64-bit arithmetic, as in the
/// TiledLUpp solvers. The single form `base[e*stride]` covers every
/// batched layout: AoS (stride 1), SoA (stride = batch size), AoSoA
/// (stride = W).
///
/// **Factored format.** S is factored in place, in the stored array.
/// Under logical row interchanges, the factorization stays in the
/// physical rows of S: physical row r holds, before the column of its
/// pivot step, the multipliers of L, and from that column on, its row of
/// U. Under physical ones, the rows end in the pivoted order, as in
/// LAPACK: row k holds the multipliers of L before column k, and its row
/// of U from column k on. Both formats hold the same rows, bit for bit,
/// at different places. Under the row-major layout, these rows of S are
/// the columns of the stored array. The diagonal holds the pivots
/// themselves, not their reciprocals. A factorization produced here must
/// be consumed by the substitution routines of this solver, under the
/// same configuration.
///
/// **Workspace.** Under logical row interchanges, 3 * N elements per
/// group, MAGMA's sB, sx and dsx, in this order. Under physical ones,
/// 2 * N + 2 * threads_per_system + 5 elements: the candidates of the
/// threads and their positions, the magnitude of the row in place, then
/// two exchange records of N + 2 elements, the rows that leave and
/// enter the position of the step. The substitutions use the first
/// 2 * N + 2 elements at most. Two more elements come first, those of
/// the deduced CPU barrier: on CPU, they must be zero before the first
/// call of a group of several threads, and the barrier then leaves the
/// counter at zero and the flag at 0 or 1 between calls. They keep their
/// place whatever the dimension and the configuration, so that a
/// workspace may serve other solves. workspace_size counts them all. The
/// workspace pointer carries no restrict qualifier: the other threads of the
/// group write the workspace between two barriers, and a restrict
/// pointer would let the compiler reuse a value read before the
/// barrier. Every other operand keeps the qualifier, since each thread
/// only accesses its own rows of it.
///
/// **Departures from the MAGMA kernel.** The arithmetic is MAGMA's, but
/// for the relative threshold of the pivot choice; the other changes are
/// structural.
///   - rows_per_thread rows per thread instead of one, so that several
///     systems share a warp, phantom rows skipped (at compile time in a
///     slot where no thread holds a real row, at run time otherwise).
///   - Device-callable entry points with a deduced or caller-provided
///     barrier, instead of a kernel with one system per block.
///   - The back substitution keeps the solution entry x_i in a register of
///     the thread owning entry i. MAGMA writes it to sB[i] in the very
///     barrier interval where every thread reads sB[i]: correct in
///     lockstep execution only, a data race otherwise.
///   - Under logical row interchanges, the pivot output is the logical
///     position of each row (rowid), not the LAPACK swap sequence, and the
///     matrix keeps its physical row order: a separate substitution can
///     then rebuild its state from the factored rows alone. The swap
///     sequence (sipiv) is not computed.
///   - Under the row-major layout, MAGMA's factorization of A^T and the
///     mirror solve U^T z = b, L^T w = z, x = P^T w: the threads hold
///     columns of A, so that a group still reads consecutive addresses.
///     Each substitution step takes one barrier instead of two, the
///     exchange being double-buffered.
///   - Physical row interchanges as an option, with the same pivots and
///     the same operations: one candidate per thread instead of one
///     magnitude per row, two barriers per column instead of three, and no
///     row moved while the pivot is in place. Under them a zero pivot row
///     is not scaled to zero: the factorization of a singular matrix is
///     unspecified, and a pivot reciprocal of 1 divides by no zero.
///   - A relative threshold of the pivot choice, threshold pivoting: 1
///     keeps the choice of MAGMA and LAPACK, a smaller value keeps the
///     row in place more often, and the pivots and the results then
///     differ.
///   - A pivot that does not reach Config.singular_floor, or that is not
///     finite, is singular, instead of an exactly zero one. The default
///     floor adds the subnormal pivots. This is the criterion of every TDLS
///     solver.
///   - Real scalar types: the magnitude of the pivot search is the
///     absolute value, as in the real-precision variants of MAGMA.



#include <type_traits>
#include <utility>

#include <tdls/core/group.hpp>
#include <tdls/core/macros.hpp>
#include <tdls/core/math.hpp>
#include <tdls/core/target.hpp>
#include <tdls/solvers/cooperative_lupp/config.hpp>



// Older gcc releases cannot prove that the rows of a thread are loaded
// before being read: the load of a phantom-capable row slot is guarded by
// the row index and its later uses by rowid, which starts equal to it and
// stays at or above N for a phantom row. The resulting
// -Wmaybe-uninitialized reports are spurious. Under UBSan instrumentation
// at -O2 and above, gcc additionally loses the value ranges of the fully
// unrolled loop indices and reports impossible subscripts through
// -Warray-bounds, exactly as in the TiledLUpp headers; the exercised paths
// are certified free of out-of-bounds accesses by the constexpr suite.
// Both suppressions are scoped to this header and to those warnings only.
#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif



// clang reports a forced unrolling that the optimizer could not perform
// through -Wpass-failed. The unrolling requested by TDLS_FORCE_UNROLL is
// a performance hint: a failed hint does not affect correctness. The
// suppression is scoped to this header and to that warning only.
#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif



// nvc++ reports through no_device_stack, under the managed memory of
// -stdpar=gpu, every lambda that captures local objects by reference:
// such a lambda handed to a parallel algorithm would read the host stack.
// The lambdas of this header are called on the spot, on the stack of the
// thread that runs the solver: the report is a false positive. The
// suppression is scoped to this header and to that warning only.
#if defined(TDLS_DETAIL_COMPILER_NVCXX)
#pragma diag_push
#pragma diag_suppress no_device_stack
#endif

namespace tdls {



/* Addressing macros. They expand inside member functions where the
   parameter names (tx, A, A_stride, piv, piv_stride, b, x, y,
   rhs_stride), the residency template booleans and the class constants
   are in scope. K is a row slot of the calling thread, its row is
   tx + K * threads_per_system. #undef'd at the end of this header. */

/// \def TDLS_COOP_LUPP_A
/// \brief Element (row of slot K, c) of S, the stored matrix read
/// column-major (A under the column-major layout, A^T under the row-major
/// one): slice of the calling thread under internal residency, whole
/// strided matrix otherwise. Consecutive threads hold consecutive rows of
/// S, thus consecutive addresses.
#define TDLS_COOP_LUPP_A(K, c)                                                                     \
    A[internal_matrix ? unsigned((c) * rows_per_thread + (K))                                      \
                      : TDLS_STRIDED((c) * N + tx + (K) * threads_per_system, A_stride)]
/// \def TDLS_COOP_LUPP_PIV
/// \brief Pivot entry of the row of slot K: slice of the calling thread
/// under internal residency, whole strided array otherwise.
#define TDLS_COOP_LUPP_PIV(K)                                                                      \
    piv[internal_piv ? unsigned(K) : TDLS_STRIDED(tx + (K) * threads_per_system, piv_stride)]
/// \def TDLS_COOP_LUPP_B
/// \brief Right-hand-side entry of the row of slot K: slice of the calling
/// thread under internal residency, whole strided vector otherwise.
#define TDLS_COOP_LUPP_B(K)                                                                        \
    b[internal_rhs ? unsigned(K) : TDLS_STRIDED(tx + (K) * threads_per_system, rhs_stride)]
/// \def TDLS_COOP_LUPP_X
/// \brief Solution entry of the row of slot K, addressed as
/// TDLS_COOP_LUPP_B.
#define TDLS_COOP_LUPP_X(K)                                                                        \
    x[internal_rhs ? unsigned(K) : TDLS_STRIDED(tx + (K) * threads_per_system, rhs_stride)]
/// \def TDLS_COOP_LUPP_Y
/// \brief Entry of the row of slot K of the right-hand side solved in
/// place, addressed as TDLS_COOP_LUPP_B.
#define TDLS_COOP_LUPP_Y(K)                                                                        \
    y[internal_rhs ? unsigned(K) : TDLS_STRIDED(tx + (K) * threads_per_system, rhs_stride)]



// The default configuration is given here, ahead of the copies of the body.
template<typename T, int N, CooperativeLUppConfig<T> Config = CooperativeLUppConfig<T>{}>
struct CooperativeLUppSolverStatic;

namespace detail {

/// \brief Body of CooperativeLUppSolverStatic: one partial specialization per value of
/// the inline_functions knob, from solver_static_body.inc.
/// \tparam T                scalar type
/// \tparam N                system dimension
/// \tparam Config           compile-time knobs
/// \tparam inline_functions inlining policy of the copy
template<typename T, int N, CooperativeLUppConfig<T> Config, CodegenPolicy inline_functions>
struct CooperativeLUppSolverStaticImpl {
    static_assert(detail::is_transformation_policy(inline_functions),
                  "CooperativeLUppSolverStatic: inline_functions must be Forced, CompilerChoice or "
                  "Forbidden");
};

} // namespace detail

} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/cooperative_lupp/solver_static_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

namespace tdls {

/// \brief Dense LU factorization with partial pivoting held in the
/// registers of a group of threads, solving one NxN system per group.
///
/// All entry points are static, host- and device-callable, called by
/// every thread of the group with its rank tx, and take raw pointers
/// pre-offset by the caller plus one runtime stride per array (see the
/// file documentation for the calling convention). Entry points:
///   - factorize:             S := P*L*U in place, pivot entries out (S
///     = A column-major, A^T row-major)
///   - substitute:            x := A^-1 b from a factorization (b and x
///     distinct)
///   - substitute_canonical:  idem with b = e_col (tangent-operator columns)
///   - substitute_inplace:    idem with b == x
///   - solve:                 factorize + substitute, the rows staying in
///     registers in between
///   - solve_inplace:         factorize with the forward pass folded in,
///     the original MAGMA kernel
///
/// factorize/substitute stay separate so a factorization can be reused
/// across several right-hand sides. solve, solve_inplace and factorize
/// followed by substitute produce bitwise-identical results.
///
/// The residency template booleans (internal_rhs / internal_piv /
/// internal_matrix) deliberately have no default: they describe what the
/// passed buffers ARE, so each call site must state them explicitly.
///
/// \tparam T      scalar type (float, double or long double)
/// \tparam N      system dimension (N >= 1)
/// \tparam Config compile-time knobs, passed as a constexpr value: rows per
///         thread, row interchanges, relative pivot threshold, singularity
///         floor, unroll policy, matrix layout; see CooperativeLUppConfig
///
/// The constants and the functions come from the base class, the copy of the body
/// that `Config.inline_functions` names (see solvers/foreach_inlining_policy.inc).
/// Config is `CooperativeLUppConfig<T>{}` when it is not given.
template<typename T, int N, CooperativeLUppConfig<T> Config>
struct CooperativeLUppSolverStatic
    : detail::CooperativeLUppSolverStaticImpl<T, N, Config, Config.inline_functions> {};



#undef TDLS_COOP_LUPP_A
#undef TDLS_COOP_LUPP_PIV
#undef TDLS_COOP_LUPP_B
#undef TDLS_COOP_LUPP_X
#undef TDLS_COOP_LUPP_Y



} // namespace tdls

#if defined(TDLS_DETAIL_COMPILER_NVCXX)
#pragma diag_pop
#endif

#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic pop
#endif

#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic pop
#endif



#endif // TDLS_SOLVERS_COOPERATIVE_LUPP_SOLVER_STATIC_HPP
