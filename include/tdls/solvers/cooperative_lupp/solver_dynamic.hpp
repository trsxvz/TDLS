#ifndef TDLS_SOLVERS_COOPERATIVE_LUPP_SOLVER_DYNAMIC_HPP
#define TDLS_SOLVERS_COOPERATIVE_LUPP_SOLVER_DYNAMIC_HPP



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
/// \brief Runtime-size variant of the CooperativeLUpp solver.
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
/// Same algorithm as CooperativeLUppSolverStatic (solver_static.hpp):
/// the LU with partial pivoting of MAGMA's register-blocked
/// small-system kernel applied to S, the stored matrix read column-major
/// (A under the column-major layout, A^T under the row-major one), the
/// solve S x = b or S^T x = b, logical or physical row interchanges, the
/// rows of S shared by a group of threads, a workspace and a deduced or
/// caller-provided barrier, the pivot entries as pivot output and the
/// pivots on the factored diagonal. The difference is that the
/// system dimension n is a runtime function parameter instead of a
/// template parameter. Only the number of rows per thread
/// (Config.rows_per_thread) stays compile-time: it sizes the pivot
/// entries and the right-hand-side entries kept by each thread, while
/// the number of threads, threads_per_system(n), and every loop bound
/// are runtime values.
///
/// Deliberate differences with the compile-time solver:
///   - No unroll pragma anywhere: with runtime bounds nothing can be
///     register-resident by full unrolling, so the unroll_loops
///     knob of CooperativeLUppConfig is ignored. So is runtime_indices:
///     the arrays of a thread are reached by loop counters only. The
///     values of both knobs are still checked.
///   - The rows of a thread are updated in place in the matrix instead of
///     a register copy: a row of runtime length cannot live in registers.
///   - Under the row-major layout, the substitutions publish the
///     positions of the rows once, and each thread loads the entries of S
///     it needs itself, before the barrier of each step, instead of
///     receiving a published row: the latency of the memory then sits off
///     the chain of the steps. The arithmetic is unchanged.
///   - No internal_rhs / internal_piv / internal_matrix booleans: every
///     operand is the whole object, plain pointer + stride, in memory
///     reachable by every thread of the group.
///   - The size of the group depends on n, so the deduced barrier checks
///     it at run time, and a pass that offers no deduced barrier refuses
///     tdls::AutoSync at compile time. tdls::NoSync is checked at run
///     time: n above Config.rows_per_thread, a group of several threads,
///     stops the program with a message, wherever the pass can stop it
///     (see core/group.hpp).
///
/// For equal shapes (n = N, same configuration), results are bitwise
/// identical to the compile-time solver: factored rows, pivot entries and
/// solution. The arithmetic sequence is the same, only the storage of the
/// rows and the loop mechanics differ. A compiler that fuses
/// multiplications and additions differently in the two (GCC with
/// -march=native does) changes the last bits. Build with
/// -ffp-contract=off (--fmad=false for nvcc) to compare them bit for bit.
///
/// The compile-time solver is the performance path; this variant is the
/// flexibility path (dimensions unknown at compile time, fast builds).
///
/// The calling convention, the factored format and the pivot convention
/// are those of the compile-time solver, described in solver_static.hpp.
/// So are the guarantees of the group: a fixed sequence of barriers, no
/// data race, inputs read by their owners on entry, results visible to the
/// whole group on return. One exception: under the row-major layout and
/// physical row interchanges, the substitutions read the factored matrix of the
/// other threads before any barrier, so it must be visible to the group before
/// the call, as it is after factorize. The workspace holds workspace_size(n)
/// elements, laid out as there with n for N, without the restrict qualifier,
/// for the reason given there. The matrix layout follows Config.layout,
/// row-major by default, and selects the solve at compile time, as there.
///
/// Preconditions: n >= 1 and 0 <= tx < threads_per_system(n). The flat
/// element index (for the matrix, n*n) must stay below 2^31; element
/// offsets, index times stride, are computed in 64-bit arithmetic.



#include <type_traits>

#include <tdls/core/group.hpp>
#include <tdls/core/macros.hpp>
#include <tdls/core/math.hpp>
#include <tdls/core/target.hpp>
#include <tdls/solvers/cooperative_lupp/config.hpp>



// gcc's flow analysis cannot prove that the right-hand-side entries of a
// thread are loaded before being read: the load stops at the first
// phantom row and every later use stops at the same row, a property
// validated bitwise against the compile-time solver. The resulting
// -Wmaybe-uninitialized reports are spurious. Under UBSan instrumentation
// at -O2 and above, gcc additionally loses the value ranges of the loop
// indices and reports impossible subscripts through -Warray-bounds,
// exactly as in the TiledLUpp headers; the exercised paths are certified
// free of out-of-bounds accesses by the constexpr suite. Both
// suppressions are scoped to this header and to those warnings only,
// exactly as in solver_static.hpp.
#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif

namespace tdls {



/* Addressing macros. They expand inside member functions where n, the
   parameter names (A, A_stride, piv, piv_stride, b, x, y, rhs_stride)
   and the Config value are in scope. #undef'd at the end of this
   header. */

/// \def TDLS_COOP_LUPP_DYN_A
/// \brief Strided element (r, c) of S, the stored matrix read
/// column-major (A under the column-major layout, A^T under the row-major
/// one): consecutive threads hold consecutive rows of S, thus consecutive
/// addresses.
#define TDLS_COOP_LUPP_DYN_A(r, c) A[TDLS_STRIDED((c) * n + (r), A_stride)]
/// \def TDLS_COOP_LUPP_DYN_PIV
/// \brief Strided pivot entry of row r.
#define TDLS_COOP_LUPP_DYN_PIV(r) piv[TDLS_STRIDED(r, piv_stride)]
/// \def TDLS_COOP_LUPP_DYN_B
/// \brief Strided entry r of the right-hand side.
#define TDLS_COOP_LUPP_DYN_B(r) b[TDLS_STRIDED(r, rhs_stride)]
/// \def TDLS_COOP_LUPP_DYN_X
/// \brief Strided entry r of the solution.
#define TDLS_COOP_LUPP_DYN_X(r) x[TDLS_STRIDED(r, rhs_stride)]
/// \def TDLS_COOP_LUPP_DYN_Y
/// \brief Strided entry r of the right-hand side solved in place.
#define TDLS_COOP_LUPP_DYN_Y(r) y[TDLS_STRIDED(r, rhs_stride)]



// The default configuration is given here, ahead of the copies of the body.
template<typename T, CooperativeLUppConfig<T> Config = CooperativeLUppConfig<T>{}>
struct CooperativeLUppSolverDynamic;

namespace detail {

/// \brief Body of CooperativeLUppSolverDynamic: one partial specialization per value of the
/// inline_functions knob, from solver_dynamic_body.inc.
/// \tparam T                scalar type
/// \tparam Config           compile-time knobs
/// \tparam inline_functions inlining policy of the copy
template<typename T, CooperativeLUppConfig<T> Config, CodegenPolicy inline_functions>
struct CooperativeLUppSolverDynamicImpl {
    static_assert(
        detail::is_transformation_policy(inline_functions),
        "CooperativeLUppSolverDynamic: inline_functions must be Forced, CompilerChoice or "
        "Forbidden");
};

} // namespace detail

} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/cooperative_lupp/solver_dynamic_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

namespace tdls {

/// \brief Runtime-size dense LU factorization with partial pivoting
/// shared by a group of threads, solving one n x n system per group.
///
/// All entry points are static, host- and device-callable, called by
/// every thread of the group with the dimension n and its rank tx, and
/// take raw pointers pre-offset by the caller with one runtime stride per
/// array. Entry points:
///   - factorize:             S := P*L*U in place, pivot entries out (S
///     = A column-major, A^T row-major)
///   - substitute:            x := A^-1 b from a factorization (b and x
///     distinct)
///   - substitute_canonical:  idem with b = e_col (tangent-operator columns)
///   - substitute_inplace:    idem with b == x
///   - solve:                 factorize + substitute
///   - solve_inplace:         factorize with the forward pass folded in,
///     the original MAGMA kernel
///
/// The factored matrix and the pivot array follow the format of
/// CooperativeLUppSolverStatic under the same configuration: a
/// factorization produced here must be consumed by the substitution
/// routines of this family.
///
/// \tparam T      scalar type (float, double or long double)
/// \tparam Config compile-time knobs, passed as a constexpr value: rows per
///         thread, row interchanges, relative pivot threshold, singularity
///         floor, matrix layout; see CooperativeLUppConfig (unroll_loops
///         and runtime_indices are ignored by this variant)
///
/// The constants and the functions come from the base class, the copy of the body
/// that `Config.inline_functions` names (see solvers/foreach_inlining_policy.inc).
/// Config is `CooperativeLUppConfig<T>{}` when it is not given.
template<typename T, CooperativeLUppConfig<T> Config>
struct CooperativeLUppSolverDynamic
    : detail::CooperativeLUppSolverDynamicImpl<T, Config, Config.inline_functions> {};



#undef TDLS_COOP_LUPP_DYN_A
#undef TDLS_COOP_LUPP_DYN_PIV
#undef TDLS_COOP_LUPP_DYN_B
#undef TDLS_COOP_LUPP_DYN_X
#undef TDLS_COOP_LUPP_DYN_Y



} // namespace tdls

#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic pop
#endif



#endif // TDLS_SOLVERS_COOPERATIVE_LUPP_SOLVER_DYNAMIC_HPP
