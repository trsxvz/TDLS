#ifndef TDLS_SOLVERS_TILED_LUPP_SOLVER_DYNAMIC_HPP
#define TDLS_SOLVERS_TILED_LUPP_SOLVER_DYNAMIC_HPP



/// \file
/// \brief Runtime-size variant of the TiledLUpp solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Same algorithm as TiledLUppSolverStatic (solver_static.hpp): tiled LU
/// with logical partial pivoting, in-tile threshold pivoting, out-of-tile
/// recovery,
/// reciprocal-diagonal factored format, right- and left-looking
/// schedules, and the same tiled elimination under the physical row
/// interchanges (Config.row_interchange). A matrix of at most tile_size
/// unknowns is eliminated in place as a single tile under both row
/// interchanges, a choice made at run time. The difference is that the
/// system dimension n is a
/// runtime function parameter instead of a template parameter. Only the
/// tile size (Config.tile_size) stays compile-time: register tiles keep
/// a fixed tile_size x tile_size footprint, while all loop bounds over
/// tiles and inside partial tiles are runtime values.
///
/// Deliberate differences with the compile-time solver:
///   - No unroll pragma anywhere: with runtime bounds nothing can be
///     register-resident by full unrolling, so the unroll_loops knob of
///     TiledLUppConfig is ignored. So is runtime_indices: every array is
///     reached by index, and no test of an unrolled range would keep it
///     in registers. The values of both knobs are still checked.
///   - No internal_rhs / internal_piv / internal_matrix booleans: without
///     unrolling, the internal residency mode degenerates into "external
///     with stride 1", so every array is plain pointer + stride. The
///     predicated register gathers/swaps of the static TiledLUpp solver become
///     direct indexed accesses or in-place cycle walks (same values,
///     simpler code).
///   - substitute_inplace dispatches at runtime (warp-uniform: n is the
///     same for every lane): a 64-bit visited bitmask up to n = 64, a
///     cycle-leader scan beyond: zero extra storage and no ceiling on n.
///
/// For equal shapes (same n, tile_size, schedule, TiledLUppConfig
/// thresholds), results are bitwise identical to the compile-time solver:
/// the arithmetic sequence is the same, only addressing and loop mechanics
/// differ. A compiler that contracts multiplications and additions into
/// fused multiply-adds differently in the two (GCC with -march=native
/// does) changes the last bits. -ffp-contract=off (--fmad=false for nvcc)
/// keeps them identical.
///
/// Every entry point passes its dimensions through
/// detail::runtime_dimension first: nvcc miscompiles this solver for
/// Blackwell GPUs (sm_100 and later) when a dimension known at compile
/// time propagates into its loops (issue #16), and the solver is meant
/// to run on runtime dimensions anyway. Nothing changes elsewhere.
///
/// The compile-time solver is the performance path; this variant is the
/// flexibility path (dimensions unknown at compile time, fast builds).
///
/// The matrix layout follows Config.layout, exactly as in the
/// compile-time solver. The solver factors S, the stored matrix read
/// row-major: S = A under the row-major layout, S = A^T under the
/// column-major one. The column-major solve runs through the transposed
/// factors: U^T z = b, L^T w = z, then x = P^T w (see
/// solver_static.hpp).
///
/// Preconditions: n >= 1. tile_size may exceed n (the grid is then a single
/// partial tile). The flat element index (for the matrix, n*n) must stay
/// below 2^31; element offsets, index times stride, are computed in
/// 64-bit arithmetic.



#include <tdls/core/math.hpp>
#include <tdls/core/target.hpp>
#include <type_traits>

#include <tdls/solvers/tiled_lupp/config.hpp>



// gcc's flow analysis cannot prove that the replay buffer of the
// out-of-tile search is written before being read (the loop structure
// guarantees it, a property validated bitwise against the static
// solver), and emits spurious -Wmaybe-uninitialized warnings at -O2.
//
// Under UBSan instrumentation (-fsanitize=undefined) at -O2 and
// above, gcc additionally loses the value ranges of the loop indices
// and reports impossible subscripts through -Warray-bounds: the
// unsigned cast of a provably non-negative index read as a wrapped
// negative, or a loop counter assumed below its own loop guard.
// Observed from gcc 12 to gcc 16; plain builds and clang are clean,
// and the exercised paths are certified free of out-of-bounds
// accesses by the constexpr suite.
//
// Both suppressions are scoped to this header and to those warnings
// only, exactly as in solver_static.hpp.
#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif

namespace tdls {



/* Addressing macros. They expand inside member functions where n, the
   parameter names (A, A_stride, piv, piv_stride, x, b, y, rhs_stride,
   xcol_stride) and the Config value are in scope. #undef'd at the end
   of this header. */

/// \def TDLS_LUPP_DYN_A
/// \brief Strided element (r, c) of S, the stored matrix read row-major
/// (A or A^T, see the file documentation).
#define TDLS_LUPP_DYN_A(r, c) A[TDLS_STRIDED((r) * n + (c), A_stride)]
/// \def TDLS_LUPP_DYN_PIV
/// \brief Strided pivot entry i.
#define TDLS_LUPP_DYN_PIV(i) piv[TDLS_STRIDED(i, piv_stride)]
/// \def TDLS_LUPP_DYN_ROW
/// \brief Stored row that holds row i of the pivoted order. The pivot array
/// gives it under the logical row interchanges. Under the physical ones the
/// rows are stored in that order: it is i itself, and the pivot array, which
/// then holds the interchanges, is not read.
#define TDLS_LUPP_DYN_ROW(i) (physical ? (i) : TDLS_LUPP_DYN_PIV(i))
/// \def TDLS_LUPP_DYN_X
/// \brief Strided entry i of the solution vector.
#define TDLS_LUPP_DYN_X(i) x[TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_LUPP_DYN_B
/// \brief Strided entry i of the right-hand side.
#define TDLS_LUPP_DYN_B(i) b[TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_LUPP_DYN_XW
/// \brief Strided entry i of column w of a multi right-hand-side block.
#define TDLS_LUPP_DYN_XW(w, i) x[TDLS_STRIDED(i, rhs_stride) + TDLS_STRIDED_WIDE(w, xcol_stride)]
/// \def TDLS_LUPP_DYN_BW
/// \brief Strided entry i of column w of a multi right-hand-side block of
/// b, addressed exactly as TDLS_LUPP_DYN_XW (b and x share both strides).
#define TDLS_LUPP_DYN_BW(w, i) b[TDLS_STRIDED(i, rhs_stride) + TDLS_STRIDED_WIDE(w, xcol_stride)]
/// \def TDLS_LUPP_DYN_Y
/// \brief Strided entry i of the right-hand side fused into the
/// factorization.
#define TDLS_LUPP_DYN_Y(i) y[TDLS_STRIDED(i, rhs_stride)]



// The default configuration is given here, ahead of the copies of the body.
template<typename T, TiledLUppConfig<T> Config = TiledLUppConfig<T>{}>
struct TiledLUppSolverDynamic;

namespace detail {

/// \brief Body of TiledLUppSolverDynamic: one partial specialization per value of the
/// inline_functions knob, from solver_dynamic_body.inc.
/// \tparam T                scalar type
/// \tparam Config           compile-time knobs
/// \tparam inline_functions inlining policy of the copy
template<typename T, TiledLUppConfig<T> Config, CodegenPolicy inline_functions>
struct TiledLUppSolverDynamicImpl {
    static_assert(detail::is_transformation_policy(inline_functions),
                  "TiledLUppSolverDynamic: inline_functions must be Forced, CompilerChoice or "
                  "Forbidden");
};

} // namespace detail

} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/tiled_lupp/solver_dynamic_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

namespace tdls {

/// \brief Runtime-size tiled dense LU factorization with logical partial
/// pivoting and out-of-tile pivot recovery, solving one n x n system per
/// call.
///
/// All entry points are static, host- and device-callable, and take the
/// dimension n plus raw pointers pre-offset by the caller with one runtime
/// stride per array. Entry points:
///   - factorize:             A := P*L*U in place, pivots out (RL or LL)
///   - substitute:            x := U^-1 L^-1 P b (b and x distinct)
///   - substitute_canonical:  idem with b = e_col (tangent-operator columns)
///   - substitute_inplace:    idem with b == x (cycle-decomposition permute)
///   - solve:                 factorize + substitute
///   - solve_inplace:         factorize with the forward pass folded in
///   - factorize_forward_inplace: the first half of solve_inplace, its
///     second half being backward_inplace_multirhs with nrhs = 1
///
/// These are the row-major formulas. Under the column-major layout every
/// substitution computes x := P^T L^-T U^-T b instead (see the layout
/// documentation of the compile-time solver).
///
/// Each substitution and solve entry point has a _multirhs twin taking
/// nrhs right-hand-side columns per call (substitute_multirhs,
/// substitute_canonical_multirhs, substitute_inplace_multirhs,
/// solve_multirhs, solve_inplace_multirhs).
/// The columns are solved in passes of Config.pass_width columns (0 = one
/// single pass); every L/U tile is loaded once per pass, and per-column
/// results match nrhs single-column calls bitwise whatever the cutting,
/// under the same contraction of multiply-adds (see above).
/// nrhs is a runtime argument here, as every dimension of this variant
/// (the compile-time solver takes it as a template parameter, under the
/// same name).
///
/// The factored diagonal holds the RECIPROCALS of the U pivots, exactly as
/// in TiledLUppSolverStatic: a factorization produced here must be consumed by the
/// substitution routines of this family, under a configuration of the same
/// format (see same_factor_format).
///
/// \tparam T      scalar type (float, double or long double)
/// \tparam Config compile-time knobs, passed as a constexpr value: tile
///         size (may exceed n), schedule, pivoting thresholds, pass
///         width; see TiledLUppConfig (unroll_loops and runtime_indices
///         are ignored by this variant)
///
/// The constants and the functions come from the base class, the copy of the body
/// that `Config.inline_functions` names (see solvers/foreach_inlining_policy.inc).
/// Config is `TiledLUppConfig<T>{}` when it is not given.
template<typename T, TiledLUppConfig<T> Config>
struct TiledLUppSolverDynamic
    : detail::TiledLUppSolverDynamicImpl<T, Config, Config.inline_functions> {};



#undef TDLS_LUPP_DYN_A
#undef TDLS_LUPP_DYN_PIV
#undef TDLS_LUPP_DYN_ROW
#undef TDLS_LUPP_DYN_X
#undef TDLS_LUPP_DYN_B
#undef TDLS_LUPP_DYN_XW
#undef TDLS_LUPP_DYN_BW
#undef TDLS_LUPP_DYN_Y



} // namespace tdls

#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic pop
#endif



#endif // TDLS_SOLVERS_TILED_LUPP_SOLVER_DYNAMIC_HPP
