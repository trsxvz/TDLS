#ifndef TDLS_SOLVERS_TILED_LUPP_SOLVER_STATIC_HPP
#define TDLS_SOLVERS_TILED_LUPP_SOLVER_STATIC_HPP



/// \file
/// \brief TiledLUpp solver: LU with partial pivoting on tile grids, one
/// thread / work-item per system.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The matrix is split into a grid of tile_size x tile_size tiles;
/// Gaussian elimination runs on tiles instead of scalars. The tiles of the
/// current step are copied into local arrays, the working set kept in
/// registers. The full matrix can stay in remote memory (shared, global or
/// plain host memory), walked with a stride, or be a caller-local array
/// (the residency booleans). Pivoting is logical by default
/// (Config.row_interchange): piv[] maps logical row -> physical row, rows
/// are physically swapped only inside the diagonal tile, and each tile
/// goes back to the physical rows that piv gives, an index known at run
/// time only. A caller-local matrix and its pivots are thus indexed at run
/// time: on GPU they live in the local memory of the thread, which the
/// caches serve, and only the working tiles stay in registers.
///
/// Config.pivot_search says where the pivot of a column is searched. By
/// default in the whole column: the candidates are the rows of the tile,
/// in registers, and the rows under it. Under
/// PivotSearchPolicy::InColumnDeferred the latter miss the eliminations of
/// the tile: each candidate is computed for the current column. Under
/// InColumnImmediate they receive each elimination in the stored matrix
/// before the next column is searched. Under InTile the search leaves the
/// tile only when its best candidate falls below
/// Config.oot_pivot_threshold (out-of-tile recovery). The row in place
/// keeps the pivot when it reaches Config.relative_pivot_threshold times
/// the largest candidate of the search and the floor of that search
/// (threshold pivoting): Config.singular_floor, or
/// Config.oot_pivot_threshold under InTile.
///
/// Under Config.row_interchange = RowInterchange::Physical, the same tiled
/// elimination runs, with the same tile size, the same schedule and the
/// same pivots, and the rows are exchanged in the stored matrix as in
/// LAPACK. Row i of the pivoted order is stored at row i, so that the
/// tiles are read and written at fixed rows, and the pivot array holds the
/// interchanges, piv[j] the row exchanged with row j at step j. The
/// factors and the solutions are bitwise those of the logical scheme, the
/// rows of the factors in the pivoted order. The two rows of an
/// interchange are indexed at run time, as the logical scheme indexes
/// every row: on GPU a caller-local matrix lives in the local memory of
/// the thread under both schemes.
///
/// With a tile size of at least N the matrix is a single tile, and one
/// kernel eliminates it under both schemes, on caller-local arrays: the
/// rows are exchanged as in LAPACK and the substitution runs on the rows
/// in that pivoted order. Under runtime_indices = Tested each row is
/// reached through a test of every unrolled row index against the pivot
/// row: every index is known at compile time, so that a caller-local
/// matrix, its pivots and its right-hand sides stay in registers on GPU,
/// for matrices small enough to fit there. Under runtime_indices = Indexed
/// the pivot row is the index. An operand in
/// memory is loaded into a local array before and stored after, the
/// right-hand sides one pass at a time. The schemes differ in what is
/// stored only: the physical one keeps the rows in the pivoted order with
/// the interchanges, the logical one puts every row back in its place and
/// stores the permutation. The pivots, the factors and the solutions are
/// those of the tiled elimination over that tile, bit for bit.
///
/// **Layout.** The solver factors S, the stored matrix read row-major:
/// element (r,c) of S lives at `A[((r)*N+(c))*A_stride]`. S = A under the
/// row-major layout, the default, and S = A^T under the column-major one.
/// The tiles are thus read in address order whatever the layout. Under
/// the row-major layout, P A = L U and the solve is L y = P b, folded
/// into the factorization by solve_inplace, then U x = y. Under the
/// column-major layout, P A^T = L U, so A = U^T L^T P. The pivoting
/// interchanges columns of A: this is partial pivoting of A^T, as
/// stable as partial pivoting of A. The solve is the mirror of the
/// row-major one. First U^T z = b, folded into the factorization by
/// solve_inplace. Then L^T w = z, which divides by nothing since L has a
/// unit diagonal, and x = P^T w. Both layouts run the same factorization
/// on the same bytes. A stored column-major gives, bitwise, the factored
/// array and the pivots of the row-major solver given A^T. The layout is a compile-time choice. The
/// rest of this documentation speaks of the rows of S.
///
/// **Addressing convention (backend-agnostic, no accessor objects).**
/// The solver never sees a thread index: callers pre-offset every remote
/// pointer with the lane/system index and pass a runtime stride, or a
/// stride known at compile time as a template argument (see
/// tdls::dynamic_stride). The pivot array and the right-hand sides follow
/// the same convention.
/// The flat element index (for the matrix, N*N) must stay below 2^31;
/// element offsets, index times stride, are computed in 64-bit
/// arithmetic. Each of the three arrays has an *internal* residency mode
/// (plain caller-local array, stride ignored) selected by the
/// `internal_rhs` / `internal_piv` / `internal_matrix` template
/// booleans. The ternary on a constexpr bool costs nothing. The single
/// form `base[e*stride]` covers every batched layout without touching
/// the solver: AoS (stride 1), SoA (stride = batch size), AoSoA
/// (stride = W).
///
/// **Tile grid.** full_tiles = N / tile_size full tiles per dimension,
/// plus a last tile of extent last_tile_tail = N - full_tiles * tile_size
/// when N is not a multiple of tile_size; tile_size may exceed N, the
/// grid then being that single partial tile (full_tiles = 0,
/// last_tile_tail = N). Every sweep is a runtime loop over the full
/// tiles followed by an `if constexpr (last_tile_tail > 0)` epilogue
/// instantiated with the tail extent; phantom slots of partial tiles are
/// skipped at compile time by the extent template parameters.
///
/// **Factored format.** The diagonal of the factored matrix holds the
/// RECIPROCALS of the U pivots (consumers multiply; each division is paid
/// once per pivot). This deliberately differs from the LAPACK `getrf`
/// convention. A factorization produced here must be consumed by the
/// substitution routines of TiledLUppSolverStatic or
/// TiledLUppSolverDynamic, under a configuration of the same format (see
/// tdls::same_factor_format).
///
/// Originally developed and validated in the tfelGPU project.



#include <tdls/core/math.hpp>
#include <tdls/core/target.hpp>
#include <type_traits>

#include <tdls/solvers/tiled_lupp/config.hpp>
#include <tdls/solvers/tiled_lupp/tile_operations.hpp>



// The flow analysis of older gcc releases (observed on the 11.4 of
// Ubuntu 22.04) cannot prove that the replay row of the out-of-tile
// search is written before being read: L_row[p] is only read for
// p < t, and slot t is written at the end of iteration t, a
// loop-carried property validated by the oracle suites. The resulting
// -Wmaybe-uninitialized reports are spurious.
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
// only, exactly as in solver_dynamic.hpp.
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

namespace tdls {



/* Addressing macros. They expand inside member functions where the
   parameter names (A, A_stride, piv, piv_stride, x, b, y, rhs_stride,
   xcol_stride), the residency template booleans and the Config value
   are in scope. #undef'd at the end of this header. */

/// \def TDLS_LUPP_A
/// \brief Element (r, c) of S, the stored matrix read row-major (A or
/// A^T, see the file documentation): contiguous under internal residency,
/// strided otherwise.
#define TDLS_LUPP_A(r, c)                                                                          \
    A[internal_matrix ? unsigned((r) * N + (c)) : TDLS_STRIDED((r) * N + (c), A_stride)]
/// \def TDLS_LUPP_PIV
/// \brief Pivot entry i: contiguous under internal residency, strided
/// otherwise.
#define TDLS_LUPP_PIV(i) piv[internal_piv ? unsigned(i) : TDLS_STRIDED(i, piv_stride)]
/// \def TDLS_LUPP_ROW
/// \brief Stored row that holds row i of the pivoted order. The pivot array
/// gives it under the logical row interchanges. Under the physical ones the
/// rows are stored in that order: it is i itself, and the pivot array, which
/// then holds the interchanges, is not read.
#define TDLS_LUPP_ROW(i) (physical ? (i) : TDLS_LUPP_PIV(i))
/// \def TDLS_LUPP_X
/// \brief Entry i of the solution vector: contiguous under internal
/// residency, strided otherwise.
#define TDLS_LUPP_X(i) x[internal_rhs ? unsigned(i) : TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_LUPP_B
/// \brief Entry i of the right-hand side: contiguous under internal
/// residency, strided otherwise.
#define TDLS_LUPP_B(i) b[internal_rhs ? unsigned(i) : TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_LUPP_XW
/// \brief Entry i of column w of a multi right-hand-side block:
/// pass_width contiguous columns under internal residency,
/// xcol_stride-strided columns in remote memory. pass_width = 1
/// collapses to TDLS_LUPP_X exactly.
#define TDLS_LUPP_XW(w, i)                                                                         \
    x[internal_rhs ? unsigned((w) * N + (i))                                                       \
                   : TDLS_STRIDED(i, rhs_stride) + TDLS_STRIDED_WIDE(w, xcol_stride)]
/// \def TDLS_LUPP_BW
/// \brief Entry i of column w of a multi right-hand-side block of b,
/// addressed exactly as TDLS_LUPP_XW (b and x share both strides).
#define TDLS_LUPP_BW(w, i)                                                                         \
    b[internal_rhs ? unsigned((w) * N + (i))                                                       \
                   : TDLS_STRIDED(i, rhs_stride) + TDLS_STRIDED_WIDE(w, xcol_stride)]
/// \def TDLS_LUPP_Y
/// \brief Entry i of the right-hand side fused into the factorization
/// (under the row-major layout y follows the matrix rows through pivoting).
#define TDLS_LUPP_Y(i) y[internal_rhs ? unsigned(i) : TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_LUPP_FOR
/// \brief Loop of the single tile and of the interchanges of the physical
/// scheme, unrolled under Config.unroll_loops: the bounds are compile-time
/// constants, the triangle selected inside the body, so that the counter
/// is known at compile time in every copy of the body.
#define TDLS_LUPP_FOR(i, first, last, ...)                                                         \
    if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {                                  \
        TDLS_FORCE_UNROLL                                                                          \
        for (int i = (first); i < (last); ++i) {                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {                   \
        for (int i = (first); i < (last); ++i) {                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    } else {                                                                                       \
        TDLS_NO_UNROLL                                                                             \
        for (int i = (first); i < (last); ++i) {                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    }



// The default configuration is given here, ahead of the copies of the body.
template<typename T, int N, TiledLUppConfig<T> Config = TiledLUppConfig<T>{}>
struct TiledLUppSolverStatic;

namespace detail {

/// \brief Body of TiledLUppSolverStatic: one partial specialization per value of the
/// inline_functions knob, from solver_static_body.inc.
/// \tparam T                scalar type
/// \tparam N                system dimension
/// \tparam Config           compile-time knobs
/// \tparam inline_functions inlining policy of the copy
template<typename T, int N, TiledLUppConfig<T> Config, CodegenPolicy inline_functions>
struct TiledLUppSolverStaticImpl {
    static_assert(detail::is_transformation_policy(inline_functions),
                  "TiledLUppSolverStatic: inline_functions must be Forced, CompilerChoice or "
                  "Forbidden");
};

} // namespace detail

} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/tiled_lupp/solver_static_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

namespace tdls {

/// \brief Tiled dense LU factorization with logical partial pivoting,
/// solving one NxN system per call.
///
/// All entry points are static, host- and device-callable, and take raw
/// pointers pre-offset by the caller plus one runtime stride per array
/// (see the file documentation for the addressing convention). Entry
/// points:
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
/// substitution computes x := P^T L^-T U^-T b instead (see the Layout
/// paragraph of the file documentation).
///
/// Each substitution and solve entry point has a _multirhs twin taking
/// nrhs right-hand-side columns per call (substitute_multirhs,
/// substitute_canonical_multirhs, substitute_inplace_multirhs,
/// solve_multirhs, solve_inplace_multirhs).
/// The columns are solved in passes of Config.pass_width columns (0 = one
/// single pass); every L/U tile is loaded once per pass, and per-column
/// results match nrhs single-column calls bitwise whatever the cutting.
/// A compiler that fuses multiplications and additions differently in
/// the two code paths (GCC with -march=native does) changes the last
/// bits. -ffp-contract=off (--fmad=false for nvcc) keeps them identical.
/// The same holds for every bitwise identity between two code paths
/// stated below.
/// nrhs is a template parameter here and a runtime argument of the
/// runtime solver, as the dimension itself. nrhs = 1 makes each twin
/// collapse to its single-column form.
///
/// factorize/substitute stay separate so a factorization can be reused
/// across several right-hand sides. Substitution is schedule-independent:
/// RL and LL produce the same L\\U layout. A substitution may take its own
/// configuration, provided that it reads the format of the factorization
/// (see same_factor_format).
///
/// The residency template booleans (internal_rhs / internal_piv /
/// internal_matrix) deliberately have no default: they describe what the
/// passed buffers ARE, so each call site must state them explicitly. A
/// silent default could mismatch the actual argument and corrupt results
/// without any diagnostic.
///
/// \tparam T      scalar type (float, double or long double)
/// \tparam N      system dimension (N >= 1)
/// \tparam Config compile-time knobs, passed as a constexpr value: tile
///         size, schedule, pivoting thresholds, pass width, unroll policy;
///         see TiledLUppConfig
///
/// The constants and the functions come from the base class, the copy of the body
/// that `Config.inline_functions` names (see solvers/foreach_inlining_policy.inc).
/// Config is `TiledLUppConfig<T>{}` when it is not given.
template<typename T, int N, TiledLUppConfig<T> Config>
struct TiledLUppSolverStatic
    : detail::TiledLUppSolverStaticImpl<T, N, Config, Config.inline_functions> {};



#undef TDLS_LUPP_A
#undef TDLS_LUPP_PIV
#undef TDLS_LUPP_ROW
#undef TDLS_LUPP_X
#undef TDLS_LUPP_B
#undef TDLS_LUPP_XW
#undef TDLS_LUPP_BW
#undef TDLS_LUPP_Y
#undef TDLS_LUPP_FOR



} // namespace tdls

#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic pop
#endif

#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic pop
#endif



#endif // TDLS_SOLVERS_TILED_LUPP_SOLVER_STATIC_HPP
