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
/// (Config.row_interchange): piv[] maps logical row -> physical row, rows are physically swapped only inside the diagonal
/// tile, and each tile goes back to the physical rows that piv gives, an
/// index known at run time only. A caller-local matrix and its pivots
/// are thus indexed at run time: on GPU they live in the local memory of
/// the thread, which the caches serve, and only the working tiles stay
/// in registers. Inside the tile, the row in
/// place keeps the pivot when it reaches both
/// Config.relative_pivot_threshold times the best in-tile candidate and
/// Config.oot_pivot_threshold (threshold pivoting, in-tile only).
/// When the best in-tile pivot falls below Config.oot_pivot_threshold, the
/// search extends below the tile (out-of-tile pivoting) and candidate
/// values are corrected on the fly for the eliminations they have not
/// received yet.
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
/// With a tile size of at least N the matrix is a single tile, and the
/// physical scheme eliminates it in place, without a copy, through a test
/// of every unrolled row index against the pivot row: every index is
/// known at compile time, so that a caller-local matrix, its pivots and
/// its right-hand sides stay in registers on GPU, for matrices small enough
/// to fit there. The pivots and the factors are still those of the logical
/// scheme over that tile; the substitutions sum in another order, and the
/// solutions agree within rounding errors.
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
/// substitution routines of this solver.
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
/// \brief Entry i of the fused right-hand side of solve_inplace (under the
/// row-major layout y follows the matrix rows through pivoting).
#define TDLS_LUPP_Y(i) y[internal_rhs ? unsigned(i) : TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_LUPP_FOR
/// \brief Loop of the physical row interchanges, unrolled under
/// Config.unroll_loops: the bounds are compile-time constants, the triangle
/// selected inside the body, so that every index is known at compile time.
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



/// \brief Tiled dense LU factorization with logical partial pivoting and
/// out-of-tile pivot recovery, solving one NxN system per call.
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
///
/// These are the row-major formulas. Under the column-major layout every
/// substitution computes x := P^T L^-T U^-T b instead (see the Layout
/// paragraph of the file documentation).
///
/// Each substitution and solve entry point has a _multirhs twin taking
/// nrhs right-hand-side columns per call (substitute_multirhs,
/// substitute_canonical_multirhs, substitute_inplace_multirhs,
/// solve_multirhs, solve_inplace_multirhs).
/// The columns are solved in passes of pass_width columns (0 = one
/// single pass); every L/U tile is loaded once per pass, and per-column
/// results match nrhs single-column calls bitwise whatever the cutting.
/// A compiler that fuses multiplications and additions differently in
/// the two code paths (GCC with -march=native does) changes the last
/// bits. -ffp-contract=off (--fmad=false for nvcc) keeps them identical.
/// The same holds for every bitwise identity between two code paths
/// stated below.
/// nrhs is a template parameter here and a runtime argument of the
/// runtime solver, as the dimension itself; pass_width, a scheduling
/// knob rather than a dimension, is a template parameter in both. It
/// trails with a default of 0 here, so the common case needs no
/// cutting argument at all. nrhs = 1 makes each twin collapse to its
/// single-column form.
///
/// factorize/substitute stay separate so a factorization can be reused
/// across several right-hand sides. Substitution is schedule-independent:
/// RL and LL produce the same L\\U layout.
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
///         size, schedule, pivoting thresholds, unroll policy; see
///         TiledLUppConfig
template<typename T, int N, TiledLUppConfig<T> Config = TiledLUppConfig<T>{}>
struct TiledLUppSolverStatic {

    static constexpr int tile_size = Config.tile_size; ///< tile size (int)
    static constexpr Schedule schedule =
        Config.schedule; ///< elimination schedule (RightLooking or LeftLooking)

    /// \brief Acceptable-pivot threshold of the out-of-tile search, read
    /// once from the configuration (see TiledLUppConfig::oot_pivot_threshold).
    static constexpr T oot_pivot_threshold = Config.oot_pivot_threshold;
    /// \brief Relative threshold of the in-tile pivot choice, read once
    /// from the configuration (see TiledLUppConfig::relative_pivot_threshold).
    static constexpr T relative_pivot_threshold = Config.relative_pivot_threshold;
    /// \brief Singularity floor of the out-of-tile recovery, read once
    /// from the configuration (see TiledLUppConfig::singular_floor).
    static constexpr T singular_floor = Config.singular_floor;
    /// \brief Whether the solve uses the transpose of the factored matrix.
    /// The solver factors S, the stored matrix read row-major, so that the
    /// tiles are read in address order whatever the layout. Under
    /// the row-major layout S = A and the solve is S x = b. Under the
    /// column-major layout S = A^T and the solve is S^T x = b (see the file
    /// documentation).
    static constexpr bool transposed = Config.layout == MatrixLayout::ColMajor;
    /// \brief Whether the rows are interchanged physically, in the stored
    /// matrix (see TiledLUppConfig::row_interchange).
    static constexpr bool physical = Config.row_interchange == RowInterchange::Physical;
    /// \brief Whether the matrix is a single tile under the physical row
    /// interchanges. It is then eliminated in place, every index known at
    /// compile time (the physical_ routines), instead of through a copy of
    /// that tile.
    static constexpr bool physical_one_tile = physical && tile_size >= N;

    static_assert(N >= 1, "TiledLUppSolverStatic: N must be >= 1");
    static_assert(Config.row_interchange != RowInterchange::Auto,
                  "TiledLUppSolverStatic: row_interchange must be Logical or Physical (Auto is "
                  "the default of the blocks of ArrowheadLUpp only)");
    static_assert(
        Config.oot_pivot_threshold.is_finite() && Config.singular_floor.is_finite(),
        "TiledLUppSolverStatic: oot_pivot_threshold and singular_floor must be finite (and fit a "
        "63-bit mantissa)");
    static_assert(Config.relative_pivot_threshold.is_finite(),
                  "TiledLUppSolverStatic: relative_pivot_threshold must be finite (and fit a "
                  "63-bit mantissa)");
    static_assert(relative_pivot_threshold > T(0) && relative_pivot_threshold <= T(1),
                  "TiledLUppSolverStatic: relative_pivot_threshold must be in (0, 1]");
    static_assert(singular_floor > T(0), "TiledLUppSolverStatic: singular_floor must be positive");
    static_assert(singular_floor <= oot_pivot_threshold,
                  "TiledLUppSolverStatic: singular_floor must not exceed oot_pivot_threshold (the "
                  "floor applies to the out-of-tile recovery path)");
    static_assert(tile_size >= 1, "TiledLUppSolverStatic: tile size must be >= 1");

    static constexpr int full_tiles = N / tile_size; ///< full tiles per dimension
    /// \brief Extent of the last, partial tile: 0 when N is a multiple of tile_size.
    static constexpr int last_tile_tail = N - full_tiles * tile_size;
    /// \brief Tiles per dimension, the partial one included.
    static constexpr int num_tiles = full_tiles + (last_tile_tail > 0 ? 1 : 0);

    /// \brief Tile micro-kernels instantiated for this configuration.
    using Operations = TiledLUppTileOperations<T, tile_size, Config.unroll_loops>;

    /* =====================================================================
       Remote <-> register tile movement.
       `load/store_tile` go through a cached physical-row segment (the RL
       schedule keeps one per tile); `load/store_tile_piv` read the
       permutation inline, once per row (LL schedule and the substitution
       do this; it adds no integer registers). Under the physical row
       interchanges the rows of a tile are its own (TDLS_LUPP_ROW): the
       pivot array is not read.
       ===================================================================== */

    /// \brief Load an RxC tile through a cached physical-row segment.
    /// \tparam row_extent      tile row extent
    /// \tparam col_extent      tile column extent
    /// \tparam internal_matrix residency of A
    /// \param[in]  A        matrix (caller-pre-offset)
    /// \param[in]  A_stride element stride of A (external mode)
    /// \param[in]  prow     physical rows of the tile
    /// \param[in]  col0     first global column of the tile
    /// \param[out] t        destination register tile
    template<int row_extent, int col_extent, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    load_tile(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT prow,
              const int col0, T* TDLS_RESTRICT t) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(prow[i], col0 + j);
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < row_extent; ++i) {
                for (int j = 0; j < col_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(prow[i], col0 + j);
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                TDLS_NO_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(prow[i], col0 + j);
            }
        }
    }

    /// \brief Store an RxC tile through a cached physical-row segment.
    /// \tparam row_extent      tile row extent
    /// \tparam col_extent      tile column extent
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A (external mode)
    /// \param[in]     prow     physical rows of the tile
    /// \param[in]     col0     first global column of the tile
    /// \param[in]     t        source register tile
    template<int row_extent, int col_extent, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    store_tile(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT prow,
               const int col0, const T* TDLS_RESTRICT t) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    TDLS_LUPP_A(prow[i], col0 + j) = t[i * tile_size + j];
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < row_extent; ++i) {
                for (int j = 0; j < col_extent; ++j)
                    TDLS_LUPP_A(prow[i], col0 + j) = t[i * tile_size + j];
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                TDLS_NO_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    TDLS_LUPP_A(prow[i], col0 + j) = t[i * tile_size + j];
            }
        }
    }

    /// \brief Load an RxC tile, reading the permutation inline (one read
    /// per row).
    /// \tparam row_extent      tile row extent
    /// \tparam col_extent      tile column extent
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]  A          matrix (caller-pre-offset)
    /// \param[in]  A_stride   element stride of A (external mode)
    /// \param[in]  piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]  piv_stride element stride of piv (external mode)
    /// \param[in]  row0       first global (logical) row of the tile
    /// \param[in]  col0       first global column of the tile
    /// \param[out] t          destination register tile
    template<int row_extent, int col_extent, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    load_tile_piv(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                  const int piv_stride, const int row0, const int col0,
                  T* TDLS_RESTRICT t) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_FORCE_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                for (int j = 0; j < col_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_NO_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        }
    }

    /// \brief Store an RxC tile, reading the permutation inline (one read
    /// per row).
    /// \tparam row_extent      tile row extent
    /// \tparam col_extent      tile column extent
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     row0       first global (logical) row of the tile
    /// \param[in]     col0       first global column of the tile
    /// \param[in]     t          source register tile
    template<int row_extent, int col_extent, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    store_tile_piv(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                   const int piv_stride, const int row0, const int col0,
                   const T* TDLS_RESTRICT t) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_FORCE_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    TDLS_LUPP_A(phys, col0 + j) = t[i * tile_size + j];
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                for (int j = 0; j < col_extent; ++j)
                    TDLS_LUPP_A(phys, col0 + j) = t[i * tile_size + j];
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_NO_UNROLL
                for (int j = 0; j < col_extent; ++j)
                    TDLS_LUPP_A(phys, col0 + j) = t[i * tile_size + j];
            }
        }
    }

    /// \brief Triangular variant of the diagonal-tile load for the forward
    /// substitution (the backward one under the column-major layout): only
    /// the strict lower triangle of L\\U is read.
    ///
    /// The untouched slots of the register tile are never read:
    /// compile-time loop bounds, no branches, results bitwise identical.
    /// \tparam row_extent      tile extent
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]  A          matrix (caller-pre-offset)
    /// \param[in]  A_stride   element stride of A (external mode)
    /// \param[in]  piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]  piv_stride element stride of piv (external mode)
    /// \param[in]  row0       first global (logical) row of the tile
    /// \param[in]  col0       first global column of the tile
    /// \param[out] t          destination register tile
    template<int row_extent, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    load_tile_piv_lower(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, const int row0, const int col0,
                        T* TDLS_RESTRICT t) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 1; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_FORCE_UNROLL
                for (int j = 0; j < i; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 1; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                for (int j = 0; j < i; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 1; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_NO_UNROLL
                for (int j = 0; j < i; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        }
    }

    /// \brief Triangular variant of the diagonal-tile load for the backward
    /// substitution (the forward one under the column-major layout): only
    /// the upper triangle including the diagonal is read.
    /// \tparam row_extent      tile extent
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]  A          matrix (caller-pre-offset)
    /// \param[in]  A_stride   element stride of A (external mode)
    /// \param[in]  piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]  piv_stride element stride of piv (external mode)
    /// \param[in]  row0       first global (logical) row of the tile
    /// \param[in]  col0       first global column of the tile
    /// \param[out] t          destination register tile
    template<int row_extent, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    load_tile_piv_upper(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, const int row0, const int col0,
                        T* TDLS_RESTRICT t) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_FORCE_UNROLL
                for (int j = i; j < row_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                for (int j = i; j < row_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                const int phys = TDLS_LUPP_ROW(row0 + i);
                TDLS_NO_UNROLL
                for (int j = i; j < row_extent; ++j)
                    t[i * tile_size + j] = TDLS_LUPP_A(phys, col0 + j);
            }
        }
    }

    /// \brief Exchanges rows j and r of the stored matrix over its N columns
    /// (physical row interchanges of the tiled elimination). The two rows
    /// are indexed at run time, as the logical scheme indexes every row
    /// through the pivot array: a caller-local matrix lives in the local
    /// memory of the thread on GPU under both schemes. A single tile keeps
    /// it in registers (physical_step).
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A (external mode)
    /// \param[in]     j        first row
    /// \param[in]     r        second row
    template<bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_interchange_rows(T* TDLS_RESTRICT A, const int A_stride, const int j,
                              const int r) noexcept {
        TDLS_LUPP_FOR(c, 0, N, const T t = TDLS_LUPP_A(j, c); TDLS_LUPP_A(j, c) = TDLS_LUPP_A(r, c);
                      TDLS_LUPP_A(r, c) = t;)
    }

    /* =====================================================================
       Diagonal-tile factorization with out-of-tile pivoting.
       Shared by both schedules; the only schedule-dependent part is the
       replay a candidate row needs before it can be compared:
         RL: the trailing matrix is already Schur-updated, so a candidate
             only misses the current tile's columns t < c.
         LL: rows below additionally miss every prior tile's L*U
             contribution (columns [0, k0)), replayed term by term.
       ===================================================================== */

    /// \brief One column step of the diagonal-tile factorization: pivot
    /// search (in-tile, then out-of-tile recovery), permutation update,
    /// row swap or cross-tile pull, column elimination.
    ///
    /// `tile` holds the (LL: prior-corrected) KExKE diagonal tile. Under
    /// the logical row interchanges, rows are swapped in the register tile
    /// only. Under the physical ones, the two rows are also exchanged in
    /// the stored matrix (physical_interchange_rows).
    /// \tparam k_extent        extent of the diagonal tile
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs        apply the pivot swaps to the fused RHS y
    ///         (row-major layout; the column-major one swaps nothing)
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     k0         first global row/column of the tile
    /// \param[in,out] tile       register-resident diagonal tile
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in]     c          tile column to factor
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \return false when the matrix is singular at this column.
    template<int k_extent, bool internal_piv, bool internal_matrix, bool oot_diagnostics,
             bool fuse_rhs, bool internal_rhs>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    factor_diag_column(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                       const int piv_stride, const int k0, T* TDLS_RESTRICT tile, int& oot_count,
                       const int c, T* TDLS_RESTRICT y, const int rhs_stride) noexcept {

        const int gc = k0 + c; // global column

        // In-tile pivot search (rows c..k_extent of the register tile)
        int best_r = c;
        T best     = detail::abs(tile[c * tile_size + c]);
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int r = c + 1; r < k_extent; ++r) {
                const T v = detail::abs(tile[r * tile_size + c]);
                if (v > best) {
                    best   = v;
                    best_r = r;
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int r = c + 1; r < k_extent; ++r) {
                const T v = detail::abs(tile[r * tile_size + c]);
                if (v > best) {
                    best   = v;
                    best_r = r;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int r = c + 1; r < k_extent; ++r) {
                const T v = detail::abs(tile[r * tile_size + c]);
                if (v > best) {
                    best   = v;
                    best_r = r;
                }
            }
        }

        // Threshold pivoting inside the tile: the row in place keeps the
        // pivot when it reaches both relative_pivot_threshold times the
        // best in-tile candidate and oot_pivot_threshold. The out-of-tile
        // recovery below keeps its own absolute trigger. A threshold of 1
        // compiles the test out: the best in-tile candidate wins.
        if constexpr (relative_pivot_threshold < T(1)) {
            const T in_place = detail::abs(tile[c * tile_size + c]);
            if (in_place >= relative_pivot_threshold * best && in_place >= oot_pivot_threshold)
                best_r = c;
        }

        int piv_row; // winning global (logical) row

        if (best >= oot_pivot_threshold) {
            piv_row = k0 + best_r;
        } else if constexpr (k_extent < tile_size) {
            // Trailing tile: no rows below to recover from. Diagnostic
            // order: singularity verdict first, then count the weak pivot
            // (full tiles count before the verdict).
            if (best < singular_floor) return false;
            if constexpr (oot_diagnostics) ++oot_count;
            piv_row = k0 + best_r;
        } else {
            // Out-of-tile recovery: scan the rows below the tile and
            // evaluate each candidate as if it had received the
            // eliminations it is missing, keeping the best (or, with
            // Config.oot_first_acceptable, the first to reach the threshold).
            // Cold path, never unroll-annotated.
            if constexpr (oot_diagnostics) ++oot_count;
            T gbest       = best;
            int gbest_row = k0 + best_r;

            for (int row = k0 + k_extent; row < N; ++row) {
                const int phys = TDLS_LUPP_ROW(row);

                T corrected = TDLS_LUPP_A(phys, gc);
                if constexpr (schedule == Schedule::LeftLooking) {
                    for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                        for (int p = 0; p < tile_size; ++p)
                            corrected -= TDLS_LUPP_A(phys, bj0 + p) *
                                         TDLS_LUPP_A(TDLS_LUPP_ROW(bj0 + p), gc);
                }

                if (c > 0) {
                    T L_row[tile_size];
                    for (int t = 0; t < c; ++t) {
                        T a_t = TDLS_LUPP_A(phys, k0 + t);
                        if constexpr (schedule == Schedule::LeftLooking) {
                            for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                                for (int p = 0; p < tile_size; ++p)
                                    a_t -= TDLS_LUPP_A(phys, bj0 + p) *
                                           TDLS_LUPP_A(TDLS_LUPP_ROW(bj0 + p), k0 + t);
                        }
                        for (int p = 0; p < t; ++p)
                            a_t -= L_row[p] * tile[p * tile_size + t];
                        L_row[t] = a_t * tile[t * tile_size + t]; // diag holds 1/pivot
                        corrected -= L_row[t] * tile[t * tile_size + c];
                    }
                }

                const T v = detail::abs(corrected);
                if (v > gbest) {
                    gbest     = v;
                    gbest_row = row;
                }

                // First-acceptable out-of-tile pivot: a candidate that
                // reaches the threshold already beats the sub-threshold
                // in-tile pivot, so stop scanning. The running max above is
                // kept as the fallback when no candidate is acceptable.
                if constexpr (Config.oot_first_acceptable)
                    if (v >= oot_pivot_threshold) break;
            }

            if (gbest < singular_floor) return false;
            piv_row = gbest_row;
        }

        {
            if constexpr (physical) {
                // The interchange is recorded and the two rows are exchanged
                // in the stored matrix, over all its columns: the factors
                // of the earlier columns and the trailing entries follow
                // their row. So do the entries of the columns of this tile,
                // which the register tile shadows until it is stored: they
                // are what a row leaves behind when a later column pulls
                // another one from below the tile.
                TDLS_LUPP_PIV(gc) = piv_row;
                if (piv_row != gc)
                    physical_interchange_rows<internal_matrix>(A, A_stride, gc, piv_row);
            } else {
                // Swap the permutation entries unconditionally: when
                // piv_row == gc the exchanges write back the same values
                // (bitwise no-ops), and removing the comparison removes a
                // divergent branch from the hot path (the lanes of a warp
                // can pick different pivots).
                const int tmp          = TDLS_LUPP_PIV(gc);
                TDLS_LUPP_PIV(gc)      = TDLS_LUPP_PIV(piv_row);
                TDLS_LUPP_PIV(piv_row) = tmp;
            }

            if constexpr (fuse_rhs && !transposed) {
                // The fused RHS follows the rows through pivoting. For an
                // internal y the swap is predicated over the unrolled index
                // range: y must never be dynamically indexed or it is
                // demoted to local memory. Under the column-major layout y
                // is indexed by the columns of S, which pivoting never moves.
                if constexpr (internal_rhs) {
                    if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                        TDLS_FORCE_UNROLL
                        for (int r = 0; r < N; ++r) {
                            if (r == piv_row) {
                                const T ty      = TDLS_LUPP_Y(gc);
                                TDLS_LUPP_Y(gc) = TDLS_LUPP_Y(r);
                                TDLS_LUPP_Y(r)  = ty;
                            }
                        }
                    } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                        for (int r = 0; r < N; ++r) {
                            if (r == piv_row) {
                                const T ty      = TDLS_LUPP_Y(gc);
                                TDLS_LUPP_Y(gc) = TDLS_LUPP_Y(r);
                                TDLS_LUPP_Y(r)  = ty;
                            }
                        }
                    } else {
                        TDLS_NO_UNROLL
                        for (int r = 0; r < N; ++r) {
                            if (r == piv_row) {
                                const T ty      = TDLS_LUPP_Y(gc);
                                TDLS_LUPP_Y(gc) = TDLS_LUPP_Y(r);
                                TDLS_LUPP_Y(r)  = ty;
                            }
                        }
                    }
                } else {
                    const T ty           = TDLS_LUPP_Y(gc);
                    TDLS_LUPP_Y(gc)      = TDLS_LUPP_Y(piv_row);
                    TDLS_LUPP_Y(piv_row) = ty;
                }
            }

            if (piv_row < k0 + k_extent) {
                Operations::template swap_rows<k_extent>(tile, c, piv_row - k0);
            } else {
                // Cross-tile swap: pull the new row into the tile and
                // replay everything it missed: prior tiles (LL), then
                // the current tile's factored columns, on the FULL row.
                const int phys = TDLS_LUPP_ROW(gc);
                if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < k_extent; ++j) {
                        tile[c * tile_size + j] = TDLS_LUPP_A(phys, k0 + j);
                        if constexpr (schedule == Schedule::LeftLooking) {
                            for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                                for (int p = 0; p < tile_size; ++p)
                                    tile[c * tile_size + j] -=
                                        TDLS_LUPP_A(phys, bj0 + p) *
                                        TDLS_LUPP_A(TDLS_LUPP_ROW(bj0 + p), k0 + j);
                        }
                    }
                } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                    for (int j = 0; j < k_extent; ++j) {
                        tile[c * tile_size + j] = TDLS_LUPP_A(phys, k0 + j);
                        if constexpr (schedule == Schedule::LeftLooking) {
                            for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                                for (int p = 0; p < tile_size; ++p)
                                    tile[c * tile_size + j] -=
                                        TDLS_LUPP_A(phys, bj0 + p) *
                                        TDLS_LUPP_A(TDLS_LUPP_ROW(bj0 + p), k0 + j);
                        }
                    }
                } else {
                    TDLS_NO_UNROLL
                    for (int j = 0; j < k_extent; ++j) {
                        tile[c * tile_size + j] = TDLS_LUPP_A(phys, k0 + j);
                        if constexpr (schedule == Schedule::LeftLooking) {
                            for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                                for (int p = 0; p < tile_size; ++p)
                                    tile[c * tile_size + j] -=
                                        TDLS_LUPP_A(phys, bj0 + p) *
                                        TDLS_LUPP_A(TDLS_LUPP_ROW(bj0 + p), k0 + j);
                        }
                    }
                }

                if (c > 0) {
                    T L_row[tile_size];
                    for (int t = 0; t < c; ++t) {
                        T a_t = tile[c * tile_size + t];
                        for (int p = 0; p < t; ++p)
                            a_t -= L_row[p] * tile[p * tile_size + t];
                        L_row[t] = a_t * tile[t * tile_size + t]; // diag holds 1/pivot
                        tile[c * tile_size + t] = L_row[t];
                    }
                    for (int j = c; j < k_extent; ++j) {
                        for (int t = 0; t < c; ++t)
                            tile[c * tile_size + j] -= L_row[t] * tile[t * tile_size + j];
                    }
                }
            }
        }

        Operations::template eliminate_column<k_extent, k_extent>(tile, c);
        return true;
    }

    /// \brief Factor the KExKE diagonal tile in registers, with
    /// out-of-tile pivot recovery (drives the per-column loop of
    /// factor_diag_column).
    /// \tparam k_extent        extent of the diagonal tile
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs        apply the pivot swaps to the fused RHS y
    ///         (row-major layout; the column-major one swaps nothing)
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     k0         first global row/column of the tile
    /// \param[in,out] tile       register-resident diagonal tile, loaded
    ///                (and, LL: prior-corrected) by the caller
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \return false on a singular matrix.
    template<int k_extent, bool internal_piv, bool internal_matrix, bool oot_diagnostics,
             bool fuse_rhs = false, bool internal_rhs = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    factor_diag_tile(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                     const int piv_stride, const int k0, T* TDLS_RESTRICT tile, int& oot_count,
                     T* TDLS_RESTRICT y = nullptr, const int rhs_stride = 1) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int c = 0; c < k_extent; ++c) {
                if (!factor_diag_column<k_extent, internal_piv, internal_matrix, oot_diagnostics,
                                        fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, k0,
                                                                tile, oot_count, c, y, rhs_stride))
                    return false;
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int c = 0; c < k_extent; ++c) {
                if (!factor_diag_column<k_extent, internal_piv, internal_matrix, oot_diagnostics,
                                        fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, k0,
                                                                tile, oot_count, c, y, rhs_stride))
                    return false;
            }
        } else {
            TDLS_NO_UNROLL
            for (int c = 0; c < k_extent; ++c) {
                if (!factor_diag_column<k_extent, internal_piv, internal_matrix, oot_diagnostics,
                                        fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, k0,
                                                                tile, oot_count, c, y, rhs_stride))
                    return false;
            }
        }
        return true;
    }

    /* =====================================================================
       RIGHT-LOOKING schedule. Step k: factor the diagonal tile, then push
       its factors into the trailing matrix (TRSM right over the row panel,
       TRSM down + Schur complement over the rows below). The physical-row
       segments pk/pi are cached per tile. Their entries are known at run
       time only, an internal permutation included: a caller-local matrix
       is indexed through them, so on GPU it lives in local memory. Under
       the physical row interchanges they hold the rows of the tile itself.
       ===================================================================== */

    /// \brief RL: one row-panel tile update, Akj := L^-1 Akj.
    /// \tparam k_extent        extent of the factored diagonal tile
    /// \tparam j_extent        column extent of the updated tile
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A (external mode)
    /// \param[in]     pk       physical rows of the diagonal block row
    /// \param[in]     tile     factored diagonal tile
    /// \param[in]     j0       first global column of the updated tile
    template<int k_extent, int j_extent, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    rl_trsm_right_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT pk,
                      const T* TDLS_RESTRICT tile, const int j0) noexcept {
        T Akj[tile_size * tile_size];
        load_tile<k_extent, j_extent, internal_matrix>(A, A_stride, pk, j0, Akj);
        Operations::template trsm_left_unit<k_extent, j_extent>(tile, Akj);
        store_tile<k_extent, j_extent, internal_matrix>(A, A_stride, pk, j0, Akj);
    }

    /// \brief RL, column-major layout, solve_inplace: rl_trsm_right_one,
    /// then the fused U^T forward push. Akj is then the final U(k,j)
    /// tile: the solved z_k segment is pushed into the y_j segment while
    /// the tile sits in registers.
    /// \tparam k_extent        extent of the factored diagonal tile
    /// \tparam j_extent        column extent of the updated tile
    /// \tparam internal_matrix residency of A
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     pk         physical rows of the diagonal block row
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     j0         first global column of the updated tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in,out] y          fused right-hand side
    /// \param[in]     rhs_stride element stride of y (external mode)
    template<int k_extent, int j_extent, bool internal_matrix, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    rl_trsm_right_push_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT pk,
                           const T* TDLS_RESTRICT tile, const int j0, const int k0,
                           T* TDLS_RESTRICT y, const int rhs_stride) noexcept {
        T Akj[tile_size * tile_size];
        load_tile<k_extent, j_extent, internal_matrix>(A, A_stride, pk, j0, Akj);
        Operations::template trsm_left_unit<k_extent, j_extent>(tile, Akj);
        store_tile<k_extent, j_extent, internal_matrix>(A, A_stride, pk, j0, Akj);
        transposed_push_one<k_extent, j_extent, 1, internal_rhs>(Akj, y, rhs_stride, 0, k0, j0);
    }

    /// \brief RL: one Schur-complement tile update, Aij -= Aik * Akj,
    /// streaming the factored Akj row by row from remote memory (it is not
    /// worth a third register tile).
    /// \tparam k_extent        inner extent (current step)
    /// \tparam i_extent        row extent of the updated tile
    /// \tparam j_extent        column extent of the updated tile
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A (external mode)
    /// \param[in]     pk       physical rows of the factored block row
    /// \param[in]     pi       physical rows of the updated block row
    /// \param[in]     Aik      register L panel of the updated block row
    /// \param[in]     j0       first global column of the updated tile
    template<int k_extent, int i_extent, int j_extent, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    rl_schur_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT pk,
                 const int* TDLS_RESTRICT pi, const T* TDLS_RESTRICT Aik, const int j0) noexcept {
        T Aij[tile_size * tile_size];
        load_tile<i_extent, j_extent, internal_matrix>(A, A_stride, pi, j0, Aij);

        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int p = 0; p < k_extent; ++p) {
                T Akj_row[tile_size];
                TDLS_FORCE_UNROLL
                for (int j = 0; j < j_extent; ++j)
                    Akj_row[j] = TDLS_LUPP_A(pk[p], j0 + j);
                TDLS_FORCE_UNROLL
                for (int i = 0; i < i_extent; ++i) {
                    const T L_ip = Aik[i * tile_size + p];
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < j_extent; ++j)
                        Aij[i * tile_size + j] -= L_ip * Akj_row[j];
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int p = 0; p < k_extent; ++p) {
                T Akj_row[tile_size];
                for (int j = 0; j < j_extent; ++j)
                    Akj_row[j] = TDLS_LUPP_A(pk[p], j0 + j);
                for (int i = 0; i < i_extent; ++i) {
                    const T L_ip = Aik[i * tile_size + p];
                    for (int j = 0; j < j_extent; ++j)
                        Aij[i * tile_size + j] -= L_ip * Akj_row[j];
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int p = 0; p < k_extent; ++p) {
                T Akj_row[tile_size];
                TDLS_NO_UNROLL
                for (int j = 0; j < j_extent; ++j)
                    Akj_row[j] = TDLS_LUPP_A(pk[p], j0 + j);
                TDLS_NO_UNROLL
                for (int i = 0; i < i_extent; ++i) {
                    const T L_ip = Aik[i * tile_size + p];
                    TDLS_NO_UNROLL
                    for (int j = 0; j < j_extent; ++j)
                        Aij[i * tile_size + j] -= L_ip * Akj_row[j];
                }
            }
        }

        store_tile<i_extent, j_extent, internal_matrix>(A, A_stride, pi, j0, Aij);
    }

    /// \brief RL: TRSM down + Schur sweep of one row block below the
    /// diagonal, with the optional fused forward-substitution push.
    /// \tparam k_extent        extent of the diagonal tile
    /// \tparam i_extent        row extent of the updated block row
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam fuse_rhs        push the fused RHS y along (solve_inplace)
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     pk         physical rows of the diagonal tile
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k          step index (k0 = k*tile_size)
    /// \param[in]     i0         first global row of the updated block row
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    template<int k_extent, int i_extent, bool internal_piv, bool internal_matrix,
             bool fuse_rhs = false, bool internal_rhs = true>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    rl_update_row_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                      const int piv_stride, const int* TDLS_RESTRICT pk,
                      const T* TDLS_RESTRICT tile, const int k, const int i0,
                      T* TDLS_RESTRICT y = nullptr, const int rhs_stride = 1) noexcept {
        const int k0 = k * tile_size;

        int pi[tile_size];
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < i_extent; ++i)
                pi[i] = TDLS_LUPP_ROW(i0 + i);
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < i_extent; ++i)
                pi[i] = TDLS_LUPP_ROW(i0 + i);
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < i_extent; ++i)
                pi[i] = TDLS_LUPP_ROW(i0 + i);
        }

        // TRSM down: Aik := Aik * U^-1
        T Aik[tile_size * tile_size];
        load_tile<i_extent, k_extent, internal_matrix>(A, A_stride, pi, k0, Aik);
        Operations::template trsm_right<k_extent, i_extent>(tile, Aik);
        store_tile<i_extent, k_extent, internal_matrix>(A, A_stride, pi, k0, Aik);

        // Fused forward substitution: push the solved y_k segment into this
        // row block while its L panel sits in registers (this is the whole
        // point of solve_inplace: the separate forward pass reloads vanish).
        // Under the column-major layout the forward pass runs on U^T and is
        // pushed from the U row panel instead (rl_trsm_right_push_one).
        if constexpr (fuse_rhs && !transposed) {
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int r = 0; r < i_extent; ++r) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += Aik[r * tile_size + j] * TDLS_LUPP_Y(k0 + j);
                    TDLS_LUPP_Y(i0 + r) -= sum;
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int r = 0; r < i_extent; ++r) {
                    T sum = T(0);
                    for (int j = 0; j < k_extent; ++j)
                        sum += Aik[r * tile_size + j] * TDLS_LUPP_Y(k0 + j);
                    TDLS_LUPP_Y(i0 + r) -= sum;
                }
            } else {
                TDLS_NO_UNROLL
                for (int r = 0; r < i_extent; ++r) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += Aik[r * tile_size + j] * TDLS_LUPP_Y(k0 + j);
                    TDLS_LUPP_Y(i0 + r) -= sum;
                }
            }
        }

        // Schur sweep over the trailing columns
        for (int j = k + 1; j < full_tiles; ++j)
            rl_schur_one<k_extent, i_extent, tile_size, internal_matrix>(A, A_stride, pk, pi, Aik,
                                                                         j * tile_size);
        if constexpr (last_tile_tail > 0 && k_extent == tile_size)
            rl_schur_one<k_extent, i_extent, last_tile_tail, internal_matrix>(
                A, A_stride, pk, pi, Aik, full_tiles * tile_size);
    }

    /// \brief RL: one full factorization step (diagonal tile + trailing
    /// updates).
    /// \tparam k_extent        extent of the diagonal tile of this step
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs        apply the step to the fused RHS y (solve_inplace)
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     k          step index (k0 = k*tile_size)
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \return false on a singular matrix.
    template<int k_extent, bool internal_piv, bool internal_matrix, bool oot_diagnostics,
             bool fuse_rhs = false, bool internal_rhs = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    rl_step(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv, const int piv_stride,
            const int k, int& oot_count, T* TDLS_RESTRICT y = nullptr,
            const int rhs_stride = 1) noexcept {
        const int k0 = k * tile_size;

        T tile[tile_size * tile_size];
        load_tile_piv<k_extent, k_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, k0, k0, tile);

        if (!factor_diag_tile<k_extent, internal_piv, internal_matrix, oot_diagnostics, fuse_rhs,
                              internal_rhs>(A, A_stride, piv, piv_stride, k0, tile, oot_count, y,
                                            rhs_stride))
            return false;

        // Physical rows of the tile after the swaps of this step
        int pk[tile_size];
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < k_extent; ++i)
                pk[i] = TDLS_LUPP_ROW(k0 + i);
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < k_extent; ++i)
                pk[i] = TDLS_LUPP_ROW(k0 + i);
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < k_extent; ++i)
                pk[i] = TDLS_LUPP_ROW(k0 + i);
        }

        store_tile<k_extent, k_extent, internal_matrix>(A, A_stride, pk, k0, tile);

        // Fused forward substitution: this tile's y segment is final from
        // here on: solve it while the tile is in registers, unit-lower
        // (row-major layout) or with U^T (column-major layout).
        if constexpr (fuse_rhs) {
            if constexpr (transposed) {
                transposed_solve_tile_upper<k_extent, 1, internal_rhs>(tile, y, rhs_stride, 0, k0);
            } else if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int kk = 0; kk < k_extent; ++kk) {
                    TDLS_FORCE_UNROLL
                    for (int i = kk + 1; i < k_extent; ++i)
                        TDLS_LUPP_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_Y(k0 + kk);
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int kk = 0; kk < k_extent; ++kk) {
                    for (int i = kk + 1; i < k_extent; ++i)
                        TDLS_LUPP_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_Y(k0 + kk);
                }
            } else {
                TDLS_NO_UNROLL
                for (int kk = 0; kk < k_extent; ++kk) {
                    TDLS_NO_UNROLL
                    for (int i = kk + 1; i < k_extent; ++i)
                        TDLS_LUPP_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_Y(k0 + kk);
                }
            }
        }

        // TRSM right over the row panel; under the column-major layout,
        // solve_inplace pushes the solved z_k segment along
        for (int j = k + 1; j < full_tiles; ++j) {
            if constexpr (fuse_rhs && transposed)
                rl_trsm_right_push_one<k_extent, tile_size, internal_matrix, internal_rhs>(
                    A, A_stride, pk, tile, j * tile_size, k0, y, rhs_stride);
            else
                rl_trsm_right_one<k_extent, tile_size, internal_matrix>(A, A_stride, pk, tile,
                                                                        j * tile_size);
        }
        if constexpr (last_tile_tail > 0 && k_extent == tile_size) {
            if constexpr (fuse_rhs && transposed)
                rl_trsm_right_push_one<k_extent, last_tile_tail, internal_matrix, internal_rhs>(
                    A, A_stride, pk, tile, full_tiles * tile_size, k0, y, rhs_stride);
            else
                rl_trsm_right_one<k_extent, last_tile_tail, internal_matrix>(
                    A, A_stride, pk, tile, full_tiles * tile_size);
        }

        // TRSM down + Schur over the rows below
        for (int i = k + 1; i < full_tiles; ++i)
            rl_update_row_one<k_extent, tile_size, internal_piv, internal_matrix, fuse_rhs,
                              internal_rhs>(A, A_stride, piv, piv_stride, pk, tile, k,
                                            i * tile_size, y, rhs_stride);
        if constexpr (last_tile_tail > 0 && k_extent == tile_size)
            rl_update_row_one<k_extent, last_tile_tail, internal_piv, internal_matrix, fuse_rhs,
                              internal_rhs>(A, A_stride, piv, piv_stride, pk, tile, k,
                                            full_tiles * tile_size, y, rhs_stride);
        return true;
    }

    /* =====================================================================
       LEFT-LOOKING schedule. Step k: pull every prior tile's L*U
       contribution into the current block column/row, then factor the
       diagonal tile and triangular-solve its panels. Each tile of the
       trailing matrix is written once per factorization (vs once per step
       for RL) at the cost of replaying prior tiles on each visit. The
       permutation is read inline (one read per row), never cached in
       segments.
       ===================================================================== */

    /// \brief LL: t (RExCE, rows row0.., cols col0..) -= sum over prior tiles
    /// bj < k0/tile_size of L(row0.., bj) * U(bj, col0..). All prior tiles are full.
    /// \tparam row_extent      row extent of the corrected tile
    /// \tparam col_extent      column extent of the corrected tile
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     row0       first global row of the corrected tile
    /// \param[in]     col0       first global column of the corrected tile
    /// \param[in]     k0         first row/column of the current step
    /// \param[in,out] t          register tile being corrected
    template<int row_extent, int col_extent, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    ll_correct_tile(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                    const int piv_stride, const int row0, const int col0, const int k0,
                    T* TDLS_RESTRICT t) noexcept {
        for (int bj0 = 0; bj0 < k0; bj0 += tile_size) {
            T Lt[tile_size * tile_size];
            load_tile_piv<row_extent, tile_size, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, row0, bj0, Lt);
            T Ut[tile_size * tile_size];
            load_tile_piv<tile_size, col_extent, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, bj0, col0, Ut);
            Operations::template gemm_sub<row_extent, col_extent, tile_size>(t, Lt, Ut);
        }
    }

    /// \brief LL: correct + TRSM one L-panel tile below the diagonal, with
    /// the optional fused forward-substitution push.
    /// \tparam k_extent        extent of the diagonal tile
    /// \tparam i_extent        row extent of the updated tile
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam fuse_rhs        push the fused RHS y along (solve_inplace)
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     i0         first global row of the updated tile
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    template<int k_extent, int i_extent, bool internal_piv, bool internal_matrix,
             bool fuse_rhs = false, bool internal_rhs = true>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    ll_update_below_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, const T* TDLS_RESTRICT tile, const int k0,
                        const int i0, T* TDLS_RESTRICT y = nullptr,
                        const int rhs_stride = 1) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv<i_extent, k_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, i0, k0, B);
        ll_correct_tile<i_extent, k_extent, internal_piv, internal_matrix>(
            A, A_stride, piv, piv_stride, i0, k0, k0, B);
        Operations::template trsm_right<k_extent, i_extent>(tile, B);
        store_tile_piv<i_extent, k_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                          piv_stride, i0, k0, B);

        // Fused forward substitution: B is the final L(i,k) panel, so push the
        // solved y_k segment into this row block while it is in registers.
        // Under the column-major layout the forward pass runs on U^T and is
        // pushed from the U row panel instead (ll_update_right_push_one).
        if constexpr (fuse_rhs && !transposed) {
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int r = 0; r < i_extent; ++r) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += B[r * tile_size + j] * TDLS_LUPP_Y(k0 + j);
                    TDLS_LUPP_Y(i0 + r) -= sum;
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int r = 0; r < i_extent; ++r) {
                    T sum = T(0);
                    for (int j = 0; j < k_extent; ++j)
                        sum += B[r * tile_size + j] * TDLS_LUPP_Y(k0 + j);
                    TDLS_LUPP_Y(i0 + r) -= sum;
                }
            } else {
                TDLS_NO_UNROLL
                for (int r = 0; r < i_extent; ++r) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += B[r * tile_size + j] * TDLS_LUPP_Y(k0 + j);
                    TDLS_LUPP_Y(i0 + r) -= sum;
                }
            }
        }
    }

    /// \brief LL: correct + TRSM one U-panel tile right of the diagonal.
    /// \tparam k_extent        extent of the diagonal tile
    /// \tparam j_extent        column extent of the updated tile
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     j0         first global column of the updated tile
    template<int k_extent, int j_extent, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    ll_update_right_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, const T* TDLS_RESTRICT tile, const int k0,
                        const int j0) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv<k_extent, j_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, k0, j0, B);
        ll_correct_tile<k_extent, j_extent, internal_piv, internal_matrix>(
            A, A_stride, piv, piv_stride, k0, j0, k0, B);
        Operations::template trsm_left_unit<k_extent, j_extent>(tile, B);
        store_tile_piv<k_extent, j_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                          piv_stride, k0, j0, B);
    }

    /// \brief LL, column-major layout, solve_inplace: ll_update_right_one,
    /// then the fused U^T forward push. B is then the final U(k,j) tile:
    /// the solved z_k segment is pushed into the y_j segment while the
    /// tile sits in registers.
    /// \tparam k_extent        extent of the diagonal tile
    /// \tparam j_extent        column extent of the updated tile
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     j0         first global column of the updated tile
    /// \param[in,out] y          fused right-hand side
    /// \param[in]     rhs_stride element stride of y (external mode)
    template<int k_extent, int j_extent, bool internal_piv, bool internal_matrix, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    ll_update_right_push_one(T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                             const int piv_stride, const T* TDLS_RESTRICT tile, const int k0,
                             const int j0, T* TDLS_RESTRICT y, const int rhs_stride) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv<k_extent, j_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, k0, j0, B);
        ll_correct_tile<k_extent, j_extent, internal_piv, internal_matrix>(
            A, A_stride, piv, piv_stride, k0, j0, k0, B);
        Operations::template trsm_left_unit<k_extent, j_extent>(tile, B);
        store_tile_piv<k_extent, j_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                          piv_stride, k0, j0, B);
        transposed_push_one<k_extent, j_extent, 1, internal_rhs>(B, y, rhs_stride, 0, k0, j0);
    }

    /// \brief LL: one full factorization step (correct + factor the
    /// diagonal tile, then its L and U panels).
    /// \tparam k_extent        extent of the diagonal tile of this step
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs        apply the step to the fused RHS y (solve_inplace)
    /// \tparam internal_rhs    residency of y
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_ROW)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     k          step index (k0 = k*tile_size)
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \return false on a singular matrix.
    template<int k_extent, bool internal_piv, bool internal_matrix, bool oot_diagnostics,
             bool fuse_rhs = false, bool internal_rhs = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    ll_step(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv, const int piv_stride,
            const int k, int& oot_count, T* TDLS_RESTRICT y = nullptr,
            const int rhs_stride = 1) noexcept {
        const int k0 = k * tile_size;

        T tile[tile_size * tile_size];
        load_tile_piv<k_extent, k_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, k0, k0, tile);
        ll_correct_tile<k_extent, k_extent, internal_piv, internal_matrix>(
            A, A_stride, piv, piv_stride, k0, k0, k0, tile);

        if (!factor_diag_tile<k_extent, internal_piv, internal_matrix, oot_diagnostics, fuse_rhs,
                              internal_rhs>(A, A_stride, piv, piv_stride, k0, tile, oot_count, y,
                                            rhs_stride))
            return false;

        store_tile_piv<k_extent, k_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                          piv_stride, k0, k0, tile);

        // Fused forward substitution: this tile's y segment is final from
        // here on: solve it while the tile is in registers, unit-lower
        // (row-major layout) or with U^T (column-major layout).
        if constexpr (fuse_rhs) {
            if constexpr (transposed) {
                transposed_solve_tile_upper<k_extent, 1, internal_rhs>(tile, y, rhs_stride, 0, k0);
            } else if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int kk = 0; kk < k_extent; ++kk) {
                    TDLS_FORCE_UNROLL
                    for (int i = kk + 1; i < k_extent; ++i)
                        TDLS_LUPP_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_Y(k0 + kk);
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int kk = 0; kk < k_extent; ++kk) {
                    for (int i = kk + 1; i < k_extent; ++i)
                        TDLS_LUPP_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_Y(k0 + kk);
                }
            } else {
                TDLS_NO_UNROLL
                for (int kk = 0; kk < k_extent; ++kk) {
                    TDLS_NO_UNROLL
                    for (int i = kk + 1; i < k_extent; ++i)
                        TDLS_LUPP_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_Y(k0 + kk);
                }
            }
        }

        // L panel below the diagonal
        for (int i = k + 1; i < full_tiles; ++i)
            ll_update_below_one<k_extent, tile_size, internal_piv, internal_matrix, fuse_rhs,
                                internal_rhs>(A, A_stride, piv, piv_stride, tile, k0, i * tile_size,
                                              y, rhs_stride);
        if constexpr (last_tile_tail > 0 && k_extent == tile_size)
            ll_update_below_one<k_extent, last_tile_tail, internal_piv, internal_matrix, fuse_rhs,
                                internal_rhs>(A, A_stride, piv, piv_stride, tile, k0,
                                              full_tiles * tile_size, y, rhs_stride);

        // U row panel right of the diagonal; under the column-major layout,
        // solve_inplace pushes the solved z_k segment along
        for (int j = k + 1; j < full_tiles; ++j) {
            if constexpr (fuse_rhs && transposed)
                ll_update_right_push_one<k_extent, tile_size, internal_piv, internal_matrix,
                                         internal_rhs>(A, A_stride, piv, piv_stride, tile, k0,
                                                       j * tile_size, y, rhs_stride);
            else
                ll_update_right_one<k_extent, tile_size, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, tile, k0, j * tile_size);
        }
        if constexpr (last_tile_tail > 0 && k_extent == tile_size) {
            if constexpr (fuse_rhs && transposed)
                ll_update_right_push_one<k_extent, last_tile_tail, internal_piv, internal_matrix,
                                         internal_rhs>(A, A_stride, piv, piv_stride, tile, k0,
                                                       full_tiles * tile_size, y, rhs_stride);
            else
                ll_update_right_one<k_extent, last_tile_tail, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, tile, k0, full_tiles * tile_size);
        }
        return true;
    }

    /* =====================================================================
       Physical row interchanges, the matrix a single tile
       (physical_one_tile): eliminated in place, the rows exchanged as in
       LAPACK. Every loop runs over a full range with the triangle selected
       inside: nvcc does not unroll a loop whose trip count depends on an
       outer index, and a run-time index would send a caller-local array to
       the stack. The diagonal blocks that ArrowheadLUpp eliminates in
       registers are single tiles. The tiled elimination shares the
       interchanges of the right-hand sides (physical_permute).
       ===================================================================== */

    /// \brief Interchanges rows j and r > j of the w columns of x (physical
    /// scheme, a single tile): a test of every unrolled row index against r.
    /// \tparam w            number of columns
    /// \tparam internal_rhs residency of x
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     j           first row
    /// \param[in]     r           second row
    template<int w, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_interchange_rhs(T* TDLS_RESTRICT x, const int rhs_stride,
                             [[maybe_unused]] const std::size_t xcol_stride, const int j,
                             const int r) noexcept {
        TDLS_LUPP_FOR(
            i, 0, N, if (i > j && i == r) {
                TDLS_LUPP_FOR(c, 0, w, const T t = TDLS_LUPP_XW(c, j);
                              TDLS_LUPP_XW(c, j) = TDLS_LUPP_XW(c, i); TDLS_LUPP_XW(c, i) = t;)
            })
    }

    /// \brief Interchanges rows j and r of the w columns of x, remote columns
    /// (physical scheme, the tiled elimination). The two rows are indexed
    /// at run time, as physical_interchange_rows indexes those of the
    /// matrix: a test of every row index would cost N tests for each of the
    /// N interchanges. A caller-local array takes
    /// physical_interchange_local, which keeps it in registers.
    /// \tparam w            number of columns
    /// \tparam internal_rhs residency of x
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     j           first row
    /// \param[in]     r           second row
    template<int w, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_interchange_indexed(T* TDLS_RESTRICT x, const int rhs_stride,
                                 [[maybe_unused]] const std::size_t xcol_stride, const int j,
                                 const int r) noexcept {
        TDLS_LUPP_FOR(c, 0, w, const T t = TDLS_LUPP_XW(c, j);
                      TDLS_LUPP_XW(c, j) = TDLS_LUPP_XW(c, r); TDLS_LUPP_XW(c, r) = t;)
    }

    /// \brief Interchanges rows j and r > j of the n columns of X, entry
    /// (i, c) at i * rs + c * cs, X a caller-local array (physical scheme):
    /// a test of every unrolled row index against r. Written with the
    /// strides as arguments, as the former register path of ArrowheadLUpp
    /// wrote it: through the addressing macros, nvcc dispatches the
    /// interchanges of several passes through more jump tables, 4 % slower
    /// on average on an RTX 5080.
    /// \tparam n number of columns
    /// \param[in,out] X  the columns
    /// \param[in]     j  first row
    /// \param[in]     r  second row
    /// \param[in]     cs column stride of X
    /// \param[in]     rs row stride of X
    template<int n>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_interchange_local(T* TDLS_RESTRICT X, const int j, const int r, const int cs,
                               const int rs) noexcept {
        TDLS_LUPP_FOR(
            i, 0, N, if (i > j && i == r) {
                TDLS_LUPP_FOR(c, 0, n, const T t = X[j * rs + c * cs];
                              X[j * rs + c * cs] = X[i * rs + c * cs]; X[i * rs + c * cs] = t;)
            })
    }

    /// \brief Applies the interchanges to w columns of x (physical scheme):
    /// in their order (P x), or in reverse order (P^T x).
    /// \tparam w            number of columns
    /// \tparam internal_rhs residency of x
    /// \tparam internal_piv residency of piv
    /// \tparam reverse      P^T instead of P
    /// \param[in]     piv         interchanges
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int w, bool internal_rhs, bool internal_piv, bool reverse>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_permute(const int* TDLS_RESTRICT piv, [[maybe_unused]] const int piv_stride,
                     T* TDLS_RESTRICT x, const int rhs_stride,
                     const std::size_t xcol_stride) noexcept {
        TDLS_LUPP_FOR(
            t, 0, N, const int j = reverse ? N - 1 - t : t; if (TDLS_LUPP_PIV(j) != j) {
                if constexpr (internal_rhs)
                    physical_interchange_local<w>(x, j, TDLS_LUPP_PIV(j), N, 1);
                else if constexpr (physical_one_tile)
                    physical_interchange_rhs<w, internal_rhs>(x, rhs_stride, xcol_stride, j,
                                                              TDLS_LUPP_PIV(j));
                else
                    physical_interchange_indexed<w, internal_rhs>(x, rhs_stride, xcol_stride, j,
                                                                  TDLS_LUPP_PIV(j));
            })
    }

    /// \brief Step j of the physical factorization: the pivot of column j
    /// by the rule of a single tile (threshold pivoting, the singularity
    /// floor), the interchange of the whole rows, the elimination below the
    /// pivot. Branch-free over the steps: a column without a candidate above
    /// singular_floor sets `singular` and the elimination goes on with a
    /// zero reciprocal, so that the unrolled steps run as straight-line code.
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam check           bound the multipliers by 1 / u
    /// \param[in,out] A          matrix, factored up to column j
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        interchanges
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     j          column
    /// \param[in]     u          bound of the check (check only)
    /// \param[in,out] singular   set when the column has no candidate above
    ///                           singular_floor
    /// \param[in,out] weak       incremented when the best candidate of the
    ///                           column falls below oot_pivot_threshold (the
    ///                           out-of-tile count of Logical over one tile)
    /// \return false when a multiplier of the column exceeds 1 / u (check)
    template<bool internal_piv, bool internal_matrix, bool check>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    physical_step(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                  const int piv_stride, const int j, [[maybe_unused]] const T u, bool& singular,
                  int& weak) noexcept {
        T best = detail::abs(TDLS_LUPP_A(j, j));
        int r  = j;
        TDLS_LUPP_FOR(
            i, 0, N, const T a = detail::abs(TDLS_LUPP_A(i, j)); if (i > j && a > best) {
                best = a;
                r    = i;
            })
        if constexpr (relative_pivot_threshold < T(1)) {
            const T in_place = detail::abs(TDLS_LUPP_A(j, j));
            if (in_place >= relative_pivot_threshold * best && in_place >= oot_pivot_threshold)
                r = j;
        }
        const bool pivot_ok = best >= singular_floor;
        singular            = singular || !pivot_ok;
        weak += best < oot_pivot_threshold ? 1 : 0;
        TDLS_LUPP_PIV(j) = r;
        // Rarely taken on matrices that keep their rows: uniform across a warp.
        if (r != j) {
            TDLS_LUPP_FOR(
                i, 0, N, if (i > j && i == r) {
                    TDLS_LUPP_FOR(c, 0, N, const T t = TDLS_LUPP_A(j, c);
                                  TDLS_LUPP_A(j, c) = TDLS_LUPP_A(i, c); TDLS_LUPP_A(i, c) = t;)
                })
        }
        const T inv       = pivot_ok ? T(1) / TDLS_LUPP_A(j, j) : T(0);
        TDLS_LUPP_A(j, j) = inv;
        bool ok           = true;
        TDLS_LUPP_FOR(
            i, 0, N, if (i > j) {
                const T l         = TDLS_LUPP_A(i, j) * inv;
                TDLS_LUPP_A(i, j) = l;
                if constexpr (check) ok = ok && u * detail::abs(l) <= T(1);
                TDLS_LUPP_FOR(c, 0, N, if (c > j) TDLS_LUPP_A(i, c) -= l * TDLS_LUPP_A(j, c);)
            })
        return ok;
    }

    /// \brief Physical factorization: P S = L U in place, L below the
    /// diagonal and U above it in the pivoted row order, 1 / pivot on the
    /// diagonal; piv[j] the row exchanged with row j at step j.
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A          matrix on entry, its factors on exit
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        interchanges
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[out]    weak       number of columns whose best candidate fell
    ///                           below oot_pivot_threshold
    /// \return false on a singular matrix
    template<bool internal_piv, bool internal_matrix>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    physical_factorize(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                       const int piv_stride, int& weak) noexcept {
        bool singular = false;
        weak          = 0;
        TDLS_LUPP_FOR(j, 0, N,
                      (void)physical_step<internal_piv, internal_matrix, false>(
                          A, A_stride, piv, piv_stride, j, T(0), singular, weak);)
        return !singular;
    }

    /// \brief Physical factorization with its multipliers bounded, the check
    /// fused into the elimination (the condensation of ArrowheadLUpp under
    /// RowInterchange::Physical): as physical_factorize, and
    /// every multiplier of L checked against 1 / u.
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in,out] A          matrix on entry, its factors on exit
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        interchanges
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     u          the multipliers must not exceed 1 / u
    /// \return 0 when every multiplier passes the check, 1 when one fails
    ///         it, 2 on a singular matrix
    template<bool internal_piv, bool internal_matrix>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    physical_factorize_checked(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                               const int piv_stride, const T u) noexcept {
        bool ok = true, singular = false;
        int weak = 0;
        TDLS_LUPP_FOR(j, 0, N,
                      ok = physical_step<internal_piv, internal_matrix, true>(
                               A, A_stride, piv, piv_stride, j, u, singular, weak) &&
                           ok;)
        return singular ? 2 : ok ? 0 : 1;
    }

    /// \brief First stage of the physical substitution of w columns:
    /// x := L^-1 P x under the row-major layout (the interchanges in their
    /// order, then the columns of L), x := U^-T x under the column-major one.
    /// \tparam w               number of columns
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factors of physical_factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         interchanges
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int w, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_forward(const T* TDLS_RESTRICT A, const int A_stride,
                     [[maybe_unused]] const int* TDLS_RESTRICT piv,
                     [[maybe_unused]] const int piv_stride, T* TDLS_RESTRICT x,
                     const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (!transposed) {
            physical_permute<w, internal_rhs, internal_piv, false>(piv, piv_stride, x, rhs_stride,
                                                                   xcol_stride);
            TDLS_LUPP_FOR(j, 0, N,
                          TDLS_LUPP_FOR(
                              i, 0, N, if (i > j) {
                                  const T l = TDLS_LUPP_A(i, j);
                                  TDLS_LUPP_FOR(c, 0, w,
                                                TDLS_LUPP_XW(c, i) -= l * TDLS_LUPP_XW(c, j);)
                              }))
        } else {
            TDLS_LUPP_FOR(
                j, 0, N,
                TDLS_LUPP_FOR(c, 0, w, TDLS_LUPP_XW(c, j) *= TDLS_LUPP_A(j, j);) TDLS_LUPP_FOR(
                    q, 0, N, if (q > j) {
                        const T uq = TDLS_LUPP_A(j, q);
                        TDLS_LUPP_FOR(c, 0, w, TDLS_LUPP_XW(c, q) -= uq * TDLS_LUPP_XW(c, j);)
                    }))
        }
    }

    /// \brief Second stage of the physical substitution of w columns:
    /// x := U^-1 x under the row-major layout, x := P^T L^-T x under the
    /// column-major one (the rows of L^T, then the interchanges in reverse
    /// order).
    /// \tparam w               number of columns
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factors of physical_factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         interchanges
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int w, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_backward(const T* TDLS_RESTRICT A, const int A_stride,
                      [[maybe_unused]] const int* TDLS_RESTRICT piv,
                      [[maybe_unused]] const int piv_stride, T* TDLS_RESTRICT x,
                      const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (!transposed) {
            TDLS_LUPP_FOR(
                t, 0, N, const int j = N - 1 - t; TDLS_LUPP_FOR(
                    c, 0, w, T v = TDLS_LUPP_XW(c, j);
                    TDLS_LUPP_FOR(q, 0, N, if (q > j) v -= TDLS_LUPP_A(j, q) * TDLS_LUPP_XW(c, q);)
                        TDLS_LUPP_XW(c, j) = v * TDLS_LUPP_A(j, j);))
        } else {
            TDLS_LUPP_FOR(t, 0, N, const int j = N - 1 - t; TDLS_LUPP_FOR(
                              q, 0, N, if (q > j) {
                                  const T l = TDLS_LUPP_A(q, j);
                                  TDLS_LUPP_FOR(c, 0, w,
                                                TDLS_LUPP_XW(c, j) -= l * TDLS_LUPP_XW(c, q);)
                              }))
            physical_permute<w, internal_rhs, internal_piv, true>(piv, piv_stride, x, rhs_stride,
                                                                  xcol_stride);
        }
    }

    /// \brief Physical substitution of nrhs columns in passes of
    /// pass_width columns: the first stage, the second, or both.
    /// \tparam nrhs            number of columns
    /// \tparam pass_width      columns per pass (0: one pass)
    /// \tparam stages          1 the first stage, 2 the second, 3 both
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factors of physical_factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         interchanges
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int nrhs, int pass_width, int stages, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    physical_multirhs(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                      const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                      const std::size_t xcol_stride) noexcept {
        constexpr int cpp    = (pass_width <= 0 || pass_width >= nrhs) ? nrhs : pass_width;
        constexpr int passes = nrhs / cpp;
        constexpr int tail   = nrhs % cpp;
        for (int p = 0; p < passes; ++p) {
            const int c0 = p * cpp;
            const std::size_t off =
                internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
            if constexpr ((stages & 1) != 0)
                physical_forward<cpp, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x + off, rhs_stride, xcol_stride);
            if constexpr ((stages & 2) != 0)
                physical_backward<cpp, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x + off, rhs_stride, xcol_stride);
        }
        if constexpr (tail > 0) {
            constexpr int c0 = nrhs - tail;
            const std::size_t off =
                internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
            if constexpr ((stages & 1) != 0)
                physical_forward<tail, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x + off, rhs_stride, xcol_stride);
            if constexpr ((stages & 2) != 0)
                physical_backward<tail, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x + off, rhs_stride, xcol_stride);
        }
    }

    /* =====================================================================
       FACTORIZE - public entry point.
       ===================================================================== */

    /// \brief Factor A := P*L*U in place.
    ///
    /// A becomes L\\U (unit lower L below the diagonal, U above including
    /// it, the diagonal holding the pivot RECIPROCALS), under logical row
    /// permutation piv (piv[i] = physical row holding logical row i). Under
    /// physical row interchanges (Config.row_interchange), L\\U is stored in
    /// the pivoted row order and piv[j] is the row exchanged with row j at
    /// step j.
    ///
    /// \tparam internal_piv true: piv is a caller-local int[N], stride
    ///         ignored; false: piv is remote, indexed with piv_stride
    /// \tparam internal_matrix true: A is a caller-local T[N*N], stride
    ///         ignored; false: A is remote, indexed with A_stride
    /// \tparam oot_diagnostics when false, the out-of-tile diagnostics are
    ///         compiled out entirely (no counter register, no increments,
    ///         oot_count untouched); use the overload without the
    ///         out-parameter
    /// \param[in,out] A          matrix, pre-offset by the caller
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \tparam fuse_rhs internal hook of solve_inplace: folds the forward
    ///         substitution of y into the factorization
    /// \tparam internal_rhs residency of the fused y (meaningful with
    ///         fuse_rhs only)
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of the fused y, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[out]    oot_count  number of columns whose best in-tile
    ///                pivot fell below oot_pivot_threshold
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \return false on a singular matrix.
    template<bool internal_piv, bool internal_matrix, bool oot_diagnostics = true,
             bool fuse_rhs = false, bool internal_rhs = true, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    factorize(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv, const int piv_stride,
              int& oot_count, T* TDLS_RESTRICT y = nullptr, const int rhs_stride = 1) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return factorize<internal_piv, internal_matrix, oot_diagnostics, fuse_rhs,
                             internal_rhs>(A, detail::stride_or<A_static_stride>(A_stride), piv,
                                           detail::stride_or<piv_static_stride>(piv_stride),
                                           oot_count, y,
                                           detail::stride_or<rhs_static_stride>(rhs_stride));
        } else {
            if constexpr (physical_one_tile) {
                int weak      = 0;
                const bool ok = physical_factorize<internal_piv, internal_matrix>(A, A_stride, piv,
                                                                                  piv_stride, weak);
                if constexpr (oot_diagnostics) oot_count = weak;
                if (!ok) return false;
                if constexpr (fuse_rhs)
                    physical_forward<1, internal_rhs, internal_piv, internal_matrix>(
                        A, A_stride, piv, piv_stride, y, rhs_stride, 0);
                return true;
            }

            if constexpr (oot_diagnostics) oot_count = 0;

            // Every row starts at its own position: the identity
            // permutation under the logical row interchanges, no interchange
            // under the physical ones, where each column then writes its
            // own. The pivot array is thus valid after a singular verdict
            // too, whatever the column that gave it.
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int i = 0; i < N; ++i)
                    TDLS_LUPP_PIV(i) = i;
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int i = 0; i < N; ++i)
                    TDLS_LUPP_PIV(i) = i;
            } else {
                TDLS_NO_UNROLL
                for (int i = 0; i < N; ++i)
                    TDLS_LUPP_PIV(i) = i;
            }

            if constexpr (schedule == Schedule::RightLooking) {
                for (int k = 0; k < full_tiles; ++k)
                    if (!rl_step<tile_size, internal_piv, internal_matrix, oot_diagnostics,
                                 fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, k, oot_count,
                                                         y, rhs_stride))
                        return false;
                if constexpr (last_tile_tail > 0)
                    if (!rl_step<last_tile_tail, internal_piv, internal_matrix, oot_diagnostics,
                                 fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, full_tiles,
                                                         oot_count, y, rhs_stride))
                        return false;
            } else {
                for (int k = 0; k < full_tiles; ++k)
                    if (!ll_step<tile_size, internal_piv, internal_matrix, oot_diagnostics,
                                 fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, k, oot_count,
                                                         y, rhs_stride))
                        return false;
                if constexpr (last_tile_tail > 0)
                    if (!ll_step<last_tile_tail, internal_piv, internal_matrix, oot_diagnostics,
                                 fuse_rhs, internal_rhs>(A, A_stride, piv, piv_stride, full_tiles,
                                                         oot_count, y, rhs_stride))
                        return false;
            }

            return true;
        }
    }

    /// \brief Diagnostics-free factorize overload: no out-of-tile
    /// out-parameter at all.
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \param[in,out] A          matrix, pre-offset by the caller
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \return false on a singular matrix.
    template<bool internal_piv, bool internal_matrix, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    factorize(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
              const int piv_stride) noexcept {
        int unused = 0;
        return factorize<internal_piv, internal_matrix, false, false, true, A_static_stride,
                         piv_static_stride>(A, A_stride, piv, piv_stride, unused);
    }

    /* =====================================================================
       SUBSTITUTION - schedule-independent.
       Forward: unit-lower solve tile by tile, each solved segment pushed
       into the tiles below it. Backward: each segment first pulls the
       trailing contributions, then upper-solves its diagonal tile.
       ===================================================================== */

    /// \brief Forward push: subtract L(m,k) * x_k from the x_m segment,
    /// for pass_width columns at once.
    /// \tparam k_extent        extent of the solved segment's tile
    /// \tparam m_extent        extent of the target segment's tile
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global row of the solved segment
    /// \param[in]     m0          first global row of the target segment
    template<int k_extent, int m_extent, int pass_width, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    fwd_push_one(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                 const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                 const std::size_t xcol_stride, const int k0, const int m0) noexcept {
        T Lmk[tile_size * tile_size];
        load_tile_piv<m_extent, k_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, m0, k0, Lmk);
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < m_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += Lmk[i * tile_size + j] * TDLS_LUPP_XW(w, k0 + j);
                    TDLS_LUPP_XW(w, m0 + i) -= sum;
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < m_extent; ++i) {
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    for (int j = 0; j < k_extent; ++j)
                        sum += Lmk[i * tile_size + j] * TDLS_LUPP_XW(w, k0 + j);
                    TDLS_LUPP_XW(w, m0 + i) -= sum;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < m_extent; ++i) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += Lmk[i * tile_size + j] * TDLS_LUPP_XW(w, k0 + j);
                    TDLS_LUPP_XW(w, m0 + i) -= sum;
                }
            }
        }
    }

    /// \brief Forward step: unit-lower solve the diagonal tile's segment,
    /// then push it into the tiles below.
    /// \tparam k_extent        extent of the diagonal tile of the step
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    template<int k_extent, int pass_width, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    fwd_step(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
             const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
             const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;

        T Lkk[tile_size * tile_size];
        load_tile_piv_lower<k_extent, internal_piv, internal_matrix>(A, A_stride, piv, piv_stride,
                                                                     k0, k0, Lkk);

        // In-tile unit-lower solve
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int kk = 0; kk < k_extent; ++kk) {
                TDLS_FORCE_UNROLL
                for (int i = kk + 1; i < k_extent; ++i) {
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -=
                            Lkk[i * tile_size + kk] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int kk = 0; kk < k_extent; ++kk) {
                for (int i = kk + 1; i < k_extent; ++i) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -=
                            Lkk[i * tile_size + kk] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int kk = 0; kk < k_extent; ++kk) {
                TDLS_NO_UNROLL
                for (int i = kk + 1; i < k_extent; ++i) {
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -=
                            Lkk[i * tile_size + kk] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        }

        // Push into the tiles below
        for (int m = k + 1; m < full_tiles; ++m)
            fwd_push_one<k_extent, tile_size, pass_width, internal_rhs, internal_piv,
                         internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride,
                                          k0, m * tile_size);
        if constexpr (last_tile_tail > 0 && k_extent == tile_size)
            fwd_push_one<k_extent, last_tile_tail, pass_width, internal_rhs, internal_piv,
                         internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride,
                                          k0, full_tiles * tile_size);
    }

    /// \brief Backward pull: subtract U(k,m) * x_m from the x_k segment,
    /// for pass_width columns at once.
    /// \tparam k_extent        extent of the updated segment's tile
    /// \tparam m_extent        extent of the trailing segment's tile
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global row of the updated segment
    /// \param[in]     m0          first global row of the trailing segment
    template<int k_extent, int m_extent, int pass_width, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    bwd_pull_one(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                 const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                 const std::size_t xcol_stride, const int k0, const int m0) noexcept {
        T Ukm[tile_size * tile_size];
        load_tile_piv<k_extent, m_extent, internal_piv, internal_matrix>(A, A_stride, piv,
                                                                         piv_stride, k0, m0, Ukm);
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < k_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < m_extent; ++j)
                        sum += Ukm[i * tile_size + j] * TDLS_LUPP_XW(w, m0 + j);
                    TDLS_LUPP_XW(w, k0 + i) -= sum;
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < k_extent; ++i) {
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    for (int j = 0; j < m_extent; ++j)
                        sum += Ukm[i * tile_size + j] * TDLS_LUPP_XW(w, m0 + j);
                    TDLS_LUPP_XW(w, k0 + i) -= sum;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < k_extent; ++i) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int j = 0; j < m_extent; ++j)
                        sum += Ukm[i * tile_size + j] * TDLS_LUPP_XW(w, m0 + j);
                    TDLS_LUPP_XW(w, k0 + i) -= sum;
                }
            }
        }
    }

    /// \brief Backward step: pull the trailing contributions, then
    /// upper-solve the diagonal tile's segment.
    /// \tparam k_extent        extent of the diagonal tile of the step
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    template<int k_extent, int pass_width, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    bwd_step(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
             const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
             const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;

        // Pull the trailing contributions
        for (int m = k + 1; m < full_tiles; ++m)
            bwd_pull_one<k_extent, tile_size, pass_width, internal_rhs, internal_piv,
                         internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride,
                                          k0, m * tile_size);
        if constexpr (last_tile_tail > 0 && k_extent == tile_size)
            bwd_pull_one<k_extent, last_tile_tail, pass_width, internal_rhs, internal_piv,
                         internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride,
                                          k0, full_tiles * tile_size);

        // In-tile upper solve
        T Ukk[tile_size * tile_size];
        load_tile_piv_upper<k_extent, internal_piv, internal_matrix>(A, A_stride, piv, piv_stride,
                                                                     k0, k0, Ukk);

        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int kk = k_extent - 1; kk >= 0; --kk) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, k0 + kk) *= Ukk[kk * tile_size + kk]; // diag holds 1/pivot
                TDLS_FORCE_UNROLL
                for (int i = 0; i < kk; ++i) {
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -=
                            Ukk[i * tile_size + kk] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int kk = k_extent - 1; kk >= 0; --kk) {
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, k0 + kk) *= Ukk[kk * tile_size + kk]; // diag holds 1/pivot
                for (int i = 0; i < kk; ++i) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -=
                            Ukk[i * tile_size + kk] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int kk = k_extent - 1; kk >= 0; --kk) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, k0 + kk) *= Ukk[kk * tile_size + kk]; // diag holds 1/pivot
                TDLS_NO_UNROLL
                for (int i = 0; i < kk; ++i) {
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -=
                            Ukk[i * tile_size + kk] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        }
    }

    /// \brief Backward pass alone, used by fwd_bwd and by solve_inplace
    /// (whose forward pass happens inside the factorization).
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    bwd_only(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
             const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
             const std::size_t xcol_stride) noexcept {
        if constexpr (last_tile_tail > 0)
            bwd_step<last_tile_tail, pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, full_tiles);
        for (int k = full_tiles - 1; k >= 0; --k)
            bwd_step<tile_size, pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
    }

    /// \brief Triangular solves on already-permuted column(s) x. pass_width columns
    /// are processed per tile visit, so every L/U tile is loaded once for
    /// the whole block instead of once per column (pass_width = 1 is the
    /// single-RHS case).
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    fwd_bwd(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
            const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
            const std::size_t xcol_stride) noexcept {
        for (int k = 0; k < full_tiles; ++k)
            fwd_step<tile_size, pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
        if constexpr (last_tile_tail > 0)
            fwd_step<last_tile_tail, pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, full_tiles);

        bwd_only<pass_width, internal_rhs, internal_piv, internal_matrix>(
            A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
    }

    /* =====================================================================
       TRANSPOSED SUBSTITUTION - column-major layout. With P S = L U and
       S = A^T, A = U^T L^T P, so A x = b is U^T z = b (forward, the U
       tiles read transposed, the diagonal holding 1/pivot), then
       L^T w = z (backward, the L tiles read transposed, unit diagonal),
       then x = P^T w. The right-hand side is indexed by the columns of S
       and is never permuted before the sweeps. The tile kernels below are
       shared by the fused forward pass of solve_inplace and by the
       separate passes, which therefore agree bitwise when the compiler
       contracts multiply-adds alike in both (-ffp-contract=off, or
       --fmad=false for nvcc).
       ===================================================================== */

    /// \brief In-tile forward solve with U^T: x_k segment := U(k,k)^-T x_k
    /// (the diagonal of the tile holds the pivot reciprocals).
    /// \tparam k_extent     extent of the diagonal tile
    /// \tparam pass_width   number of columns processed together
    /// \tparam internal_rhs residency of x
    /// \param[in]     t           factored diagonal tile
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global index of the segment
    template<int k_extent, int pass_width, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_solve_tile_upper(const T* TDLS_RESTRICT t, T* TDLS_RESTRICT x, const int rhs_stride,
                                const std::size_t xcol_stride, const int k0) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int kk = 0; kk < k_extent; ++kk) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, k0 + kk) *= t[kk * tile_size + kk]; // diag holds 1/pivot
                TDLS_FORCE_UNROLL
                for (int i = kk + 1; i < k_extent; ++i) {
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -= t[kk * tile_size + i] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int kk = 0; kk < k_extent; ++kk) {
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, k0 + kk) *= t[kk * tile_size + kk]; // diag holds 1/pivot
                for (int i = kk + 1; i < k_extent; ++i) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -= t[kk * tile_size + i] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int kk = 0; kk < k_extent; ++kk) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, k0 + kk) *= t[kk * tile_size + kk]; // diag holds 1/pivot
                TDLS_NO_UNROLL
                for (int i = kk + 1; i < k_extent; ++i) {
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -= t[kk * tile_size + i] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        }
    }

    /// \brief Forward push with U^T: x_m segment -= U(k,m)^T * x_k.
    /// \tparam k_extent     extent of the solved segment's tile
    /// \tparam m_extent     extent of the target segment's tile
    /// \tparam pass_width   number of columns processed together
    /// \tparam internal_rhs residency of x
    /// \param[in]     u           U(k,m) tile (k_extent rows, m_extent columns)
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global index of the solved segment
    /// \param[in]     m0          first global index of the target segment
    template<int k_extent, int m_extent, int pass_width, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_push_one(const T* TDLS_RESTRICT u, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride, const int k0, const int m0) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < m_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += u[j * tile_size + i] * TDLS_LUPP_XW(w, k0 + j);
                    TDLS_LUPP_XW(w, m0 + i) -= sum;
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < m_extent; ++i) {
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    for (int j = 0; j < k_extent; ++j)
                        sum += u[j * tile_size + i] * TDLS_LUPP_XW(w, k0 + j);
                    TDLS_LUPP_XW(w, m0 + i) -= sum;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < m_extent; ++i) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int j = 0; j < k_extent; ++j)
                        sum += u[j * tile_size + i] * TDLS_LUPP_XW(w, k0 + j);
                    TDLS_LUPP_XW(w, m0 + i) -= sum;
                }
            }
        }
    }

    /// \brief Backward pull with L^T: x_k segment -= L(m,k)^T * x_m.
    /// \tparam k_extent     extent of the updated segment's tile
    /// \tparam m_extent     extent of the trailing segment's tile
    /// \tparam pass_width   number of columns processed together
    /// \tparam internal_rhs residency of x
    /// \param[in]     l           L(m,k) tile (m_extent rows, k_extent columns)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global index of the updated segment
    /// \param[in]     m0          first global index of the trailing segment
    template<int k_extent, int m_extent, int pass_width, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_pull_one(const T* TDLS_RESTRICT l, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride, const int k0, const int m0) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < k_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < m_extent; ++j)
                        sum += l[j * tile_size + i] * TDLS_LUPP_XW(w, m0 + j);
                    TDLS_LUPP_XW(w, k0 + i) -= sum;
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < k_extent; ++i) {
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    for (int j = 0; j < m_extent; ++j)
                        sum += l[j * tile_size + i] * TDLS_LUPP_XW(w, m0 + j);
                    TDLS_LUPP_XW(w, k0 + i) -= sum;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < k_extent; ++i) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int j = 0; j < m_extent; ++j)
                        sum += l[j * tile_size + i] * TDLS_LUPP_XW(w, m0 + j);
                    TDLS_LUPP_XW(w, k0 + i) -= sum;
                }
            }
        }
    }

    /// \brief In-tile backward solve with L^T (unit diagonal: no division
    /// and no multiplication by the diagonal).
    /// \tparam k_extent     extent of the diagonal tile
    /// \tparam pass_width   number of columns processed together
    /// \tparam internal_rhs residency of x
    /// \param[in]     l           strictly lower part of the diagonal tile
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global index of the segment
    template<int k_extent, int pass_width, bool internal_rhs>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_solve_tile_lower_unit(const T* TDLS_RESTRICT l, T* TDLS_RESTRICT x,
                                     const int rhs_stride, const std::size_t xcol_stride,
                                     const int k0) noexcept {
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int kk = k_extent - 1; kk > 0; --kk) {
                TDLS_FORCE_UNROLL
                for (int i = 0; i < kk; ++i) {
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -= l[kk * tile_size + i] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int kk = k_extent - 1; kk > 0; --kk) {
                for (int i = 0; i < kk; ++i) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -= l[kk * tile_size + i] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int kk = k_extent - 1; kk > 0; --kk) {
                TDLS_NO_UNROLL
                for (int i = 0; i < kk; ++i) {
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, k0 + i) -= l[kk * tile_size + i] * TDLS_LUPP_XW(w, k0 + kk);
                }
            }
        }
    }

    /// \brief Transposed forward step: U^T-solve the diagonal tile's
    /// segment, then push it into the following segments.
    /// \tparam k_extent        extent of the diagonal tile of the step
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    template<int k_extent, int pass_width, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_fwd_step(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;
        T Ukk[tile_size * tile_size];
        load_tile_piv_upper<k_extent, internal_piv, internal_matrix>(A, A_stride, piv, piv_stride,
                                                                     k0, k0, Ukk);
        transposed_solve_tile_upper<k_extent, pass_width, internal_rhs>(Ukk, x, rhs_stride,
                                                                        xcol_stride, k0);
        for (int m = k + 1; m < full_tiles; ++m) {
            T Ukm[tile_size * tile_size];
            load_tile_piv<k_extent, tile_size, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, k0, m * tile_size, Ukm);
            transposed_push_one<k_extent, tile_size, pass_width, internal_rhs>(
                Ukm, x, rhs_stride, xcol_stride, k0, m * tile_size);
        }
        if constexpr (last_tile_tail > 0 && k_extent == tile_size) {
            T Ukm[tile_size * tile_size];
            load_tile_piv<k_extent, last_tile_tail, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, k0, full_tiles * tile_size, Ukm);
            transposed_push_one<k_extent, last_tile_tail, pass_width, internal_rhs>(
                Ukm, x, rhs_stride, xcol_stride, k0, full_tiles * tile_size);
        }
    }

    /// \brief Transposed backward step: pull the trailing contributions
    /// with L^T, then L^T-solve the diagonal tile's segment.
    /// \tparam k_extent        extent of the diagonal tile of the step
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    template<int k_extent, int pass_width, bool internal_rhs, bool internal_piv,
             bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_bwd_step(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;
        for (int m = k + 1; m < full_tiles; ++m) {
            T Lmk[tile_size * tile_size];
            load_tile_piv<tile_size, k_extent, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, m * tile_size, k0, Lmk);
            transposed_pull_one<k_extent, tile_size, pass_width, internal_rhs>(
                Lmk, x, rhs_stride, xcol_stride, k0, m * tile_size);
        }
        if constexpr (last_tile_tail > 0 && k_extent == tile_size) {
            T Lmk[tile_size * tile_size];
            load_tile_piv<last_tile_tail, k_extent, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, full_tiles * tile_size, k0, Lmk);
            transposed_pull_one<k_extent, last_tile_tail, pass_width, internal_rhs>(
                Lmk, x, rhs_stride, xcol_stride, k0, full_tiles * tile_size);
        }
        T Lkk[tile_size * tile_size];
        load_tile_piv_lower<k_extent, internal_piv, internal_matrix>(A, A_stride, piv, piv_stride,
                                                                     k0, k0, Lkk);
        transposed_solve_tile_lower_unit<k_extent, pass_width, internal_rhs>(Lkk, x, rhs_stride,
                                                                             xcol_stride, k0);
    }

    /// \brief Transposed backward pass alone, used by transposed_fwd_bwd and by
    /// solve_inplace (whose forward pass happens inside the factorization).
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_bwd_only(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride) noexcept {
        if constexpr (last_tile_tail > 0)
            transposed_bwd_step<last_tile_tail, pass_width, internal_rhs, internal_piv,
                                internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride,
                                                 xcol_stride, full_tiles);
        for (int k = full_tiles - 1; k >= 0; --k)
            transposed_bwd_step<tile_size, pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
    }

    /// \brief Transposed triangular sweeps on unpermuted column(s) x:
    /// U^T z = x, then L^T w = z, w left in x (x = P^T w is the caller's
    /// last step).
    /// \tparam pass_width      number of columns processed together
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           right-hand side column(s) on entry, w on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    transposed_fwd_bwd(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                       const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                       const std::size_t xcol_stride) noexcept {
        for (int k = 0; k < full_tiles; ++k)
            transposed_fwd_step<tile_size, pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
        if constexpr (last_tile_tail > 0)
            transposed_fwd_step<last_tile_tail, pass_width, internal_rhs, internal_piv,
                                internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride,
                                                 xcol_stride, full_tiles);

        transposed_bwd_only<pass_width, internal_rhs, internal_piv, internal_matrix>(
            A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
    }

    /// \brief x := P^T x in place (x[piv[i]] receives x[i]), the last step
    /// of the transposed solve, by cycle decomposition: the inverse of the
    /// rotation of substitute_inplace, each cycle carried once from its
    /// smallest index. Up to N = 64 a bitmask tracks the visited rows;
    /// beyond, a cycle-leader scan. Values are moved, never computed.
    /// \tparam pass_width   number of columns of x
    /// \tparam internal_rhs residency of x
    /// \tparam internal_piv residency of piv
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           w on entry, the solution on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    unpermute_cycles(const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                     const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (N <= 64) {
            using mask_t   = std::conditional_t<(N <= 32), unsigned, unsigned long long>;
            mask_t visited = mask_t(0);
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int s = 0; s < N; ++s) {
                    if ((visited >> s) & mask_t(1)) continue;
                    T carry[pass_width];
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        carry[w] = TDLS_LUPP_XW(w, s);
                    int dst = TDLS_LUPP_PIV(s);
                    while (dst != s) {
                        TDLS_FORCE_UNROLL
                        for (int w = 0; w < pass_width; ++w) {
                            const T displaced    = TDLS_LUPP_XW(w, dst);
                            TDLS_LUPP_XW(w, dst) = carry[w];
                            carry[w]             = displaced;
                        }
                        visited |= mask_t(1) << dst;
                        dst = TDLS_LUPP_PIV(dst);
                    }
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, s) = carry[w];
                    visited |= mask_t(1) << s;
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int s = 0; s < N; ++s) {
                    if ((visited >> s) & mask_t(1)) continue;
                    T carry[pass_width];
                    for (int w = 0; w < pass_width; ++w)
                        carry[w] = TDLS_LUPP_XW(w, s);
                    int dst = TDLS_LUPP_PIV(s);
                    while (dst != s) {
                        for (int w = 0; w < pass_width; ++w) {
                            const T displaced    = TDLS_LUPP_XW(w, dst);
                            TDLS_LUPP_XW(w, dst) = carry[w];
                            carry[w]             = displaced;
                        }
                        visited |= mask_t(1) << dst;
                        dst = TDLS_LUPP_PIV(dst);
                    }
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, s) = carry[w];
                    visited |= mask_t(1) << s;
                }
            } else {
                TDLS_NO_UNROLL
                for (int s = 0; s < N; ++s) {
                    if ((visited >> s) & mask_t(1)) continue;
                    T carry[pass_width];
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        carry[w] = TDLS_LUPP_XW(w, s);
                    int dst = TDLS_LUPP_PIV(s);
                    while (dst != s) {
                        TDLS_NO_UNROLL
                        for (int w = 0; w < pass_width; ++w) {
                            const T displaced    = TDLS_LUPP_XW(w, dst);
                            TDLS_LUPP_XW(w, dst) = carry[w];
                            carry[w]             = displaced;
                        }
                        visited |= mask_t(1) << dst;
                        dst = TDLS_LUPP_PIV(dst);
                    }
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, s) = carry[w];
                    visited |= mask_t(1) << s;
                }
            }
        } else {
            for (int s = 0; s < N; ++s) {
                int probe = TDLS_LUPP_PIV(s);
                while (probe > s)
                    probe = TDLS_LUPP_PIV(probe);
                if (probe != s) continue;

                T carry[pass_width];
                for (int w = 0; w < pass_width; ++w)
                    carry[w] = TDLS_LUPP_XW(w, s);
                int dst = TDLS_LUPP_PIV(s);
                while (dst != s) {
                    for (int w = 0; w < pass_width; ++w) {
                        const T displaced    = TDLS_LUPP_XW(w, dst);
                        TDLS_LUPP_XW(w, dst) = carry[w];
                        carry[w]             = displaced;
                    }
                    dst = TDLS_LUPP_PIV(dst);
                }
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, s) = carry[w];
            }
        }
    }

    /// \brief x := P^T x for an internal x, predicated over the unrolled
    /// index range: x must never be dynamically indexed or it is demoted
    /// to local memory. Written as the gather of substitute, a scalar
    /// selected over the sources (x[j] receives w[i] where piv[i] == j),
    /// which compiles to selects; a predicated store into x would compile
    /// to branches, divergent across the threads of a warp.
    /// \tparam pass_width   number of columns of x
    /// \tparam internal_piv residency of piv
    /// \param[in]     piv        permutation from factorize
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in,out] x          w on entry, the solution on exit (internal)
    template<int pass_width, bool internal_piv>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    unpermute_predicated(const int* TDLS_RESTRICT piv, const int piv_stride,
                         T* TDLS_RESTRICT x) noexcept {
        constexpr bool internal_rhs       = true;
        constexpr int rhs_stride          = 1;
        constexpr std::size_t xcol_stride = N;
        T w_copy[pass_width * N];
        int p[N];
        if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < pass_width * N; ++i)
                w_copy[i] = x[i];
            TDLS_FORCE_UNROLL
            for (int i = 0; i < N; ++i)
                p[i] = TDLS_LUPP_PIV(i);
            TDLS_FORCE_UNROLL
            for (int j = 0; j < N; ++j) {
                TDLS_FORCE_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T v = T(0);
                    TDLS_FORCE_UNROLL
                    for (int i = 0; i < N; ++i)
                        if (p[i] == j) v = w_copy[w * N + i];
                    TDLS_LUPP_XW(w, j) = v;
                }
            }
        } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < pass_width * N; ++i)
                w_copy[i] = x[i];
            for (int i = 0; i < N; ++i)
                p[i] = TDLS_LUPP_PIV(i);
            for (int j = 0; j < N; ++j) {
                for (int w = 0; w < pass_width; ++w) {
                    T v = T(0);
                    for (int i = 0; i < N; ++i)
                        if (p[i] == j) v = w_copy[w * N + i];
                    TDLS_LUPP_XW(w, j) = v;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < pass_width * N; ++i)
                w_copy[i] = x[i];
            TDLS_NO_UNROLL
            for (int i = 0; i < N; ++i)
                p[i] = TDLS_LUPP_PIV(i);
            TDLS_NO_UNROLL
            for (int j = 0; j < N; ++j) {
                TDLS_NO_UNROLL
                for (int w = 0; w < pass_width; ++w) {
                    T v = T(0);
                    TDLS_NO_UNROLL
                    for (int i = 0; i < N; ++i)
                        if (p[i] == j) v = w_copy[w * N + i];
                    TDLS_LUPP_XW(w, j) = v;
                }
            }
        }
    }

    /// \brief x := P^T x: under the logical row interchanges, predicated for
    /// an internal x, by cycles for a remote one; under the physical ones,
    /// the interchanges in reverse order.
    /// \tparam pass_width   number of columns of x
    /// \tparam internal_rhs residency of x
    /// \tparam internal_piv residency of piv
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           w on entry, the solution on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    unpermute(const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
              const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (physical)
            physical_permute<pass_width, internal_rhs, internal_piv, true>(piv, piv_stride, x,
                                                                           rhs_stride, xcol_stride);
        else if constexpr (internal_rhs)
            unpermute_predicated<pass_width, internal_piv>(piv, piv_stride, x);
        else
            unpermute_cycles<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x, rhs_stride,
                                                                     xcol_stride);
    }

    /* =====================================================================
       SUBSTITUTION - public entry points.
       ===================================================================== */

    /// \brief Solve x := U^-1 L^-1 P b from a prior factorize (column-major
    /// layout: x := P^T L^-T U^-T b). b and x must not alias (use
    /// substitute_inplace for the aliased single-buffer pattern).
    ///
    /// \tparam internal_rhs true: b and x are caller-local T[N], strides
    ///         ignored; false: remote, indexed with rhs_stride
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of b and x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]  A          factored matrix produced by factorize
    /// \param[in]  A_stride   element stride of A (external mode)
    /// \param[in]  piv        permutation produced by factorize
    /// \param[in]  piv_stride element stride of piv (external mode)
    /// \param[in]  b          right-hand side, in original (unpermuted) order
    /// \param[out] x          solution
    /// \param[in]  rhs_stride element stride of b and x (external mode)
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             int A_static_stride = dynamic_stride, int piv_static_stride = dynamic_stride,
             int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
               const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
               const int rhs_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return substitute<internal_rhs, internal_piv, internal_matrix>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), b, x,
                detail::stride_or<rhs_static_stride>(rhs_stride));
        } else {
            if constexpr (physical_one_tile) {
                TDLS_LUPP_FOR(i, 0, N, TDLS_LUPP_X(i) = TDLS_LUPP_B(i);)
                physical_multirhs<1, 0, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
                return;
            }
            if constexpr (transposed) {
                // Column-major layout: b is consumed unpermuted, the solution is
                // permuted at the end (x = P^T w).
                if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                    TDLS_FORCE_UNROLL
                    for (int i = 0; i < N; ++i)
                        TDLS_LUPP_X(i) = TDLS_LUPP_B(i);
                } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                    for (int i = 0; i < N; ++i)
                        TDLS_LUPP_X(i) = TDLS_LUPP_B(i);
                } else {
                    TDLS_NO_UNROLL
                    for (int i = 0; i < N; ++i)
                        TDLS_LUPP_X(i) = TDLS_LUPP_B(i);
                }
                transposed_fwd_bwd<1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
                unpermute<1, internal_rhs, internal_piv>(piv, piv_stride, x, rhs_stride, 0);
            } else {
                if constexpr (physical) {
                    // Physical row interchanges: applied in their order to a
                    // copy of b.
                    TDLS_LUPP_FOR(i, 0, N, TDLS_LUPP_X(i) = TDLS_LUPP_B(i);)
                    physical_permute<1, internal_rhs, internal_piv, false>(piv, piv_stride, x,
                                                                           rhs_stride, 0);
                } else if constexpr (internal_rhs) {
                    // Predicated gather: b[piv[i]] would index the internal b with
                    // a runtime value and demote it to local memory. The equality
                    // sweep keeps every index compile-time (measured: local memory
                    // eliminated, identical values).
                    if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                        TDLS_FORCE_UNROLL
                        for (int i = 0; i < N; ++i) {
                            const int p = TDLS_LUPP_PIV(i);
                            T v         = T(0);
                            TDLS_FORCE_UNROLL
                            for (int j = 0; j < N; ++j)
                                if (p == j) v = b[j];
                            TDLS_LUPP_X(i) = v;
                        }
                    } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                        for (int i = 0; i < N; ++i) {
                            const int p = TDLS_LUPP_PIV(i);
                            T v         = T(0);
                            for (int j = 0; j < N; ++j)
                                if (p == j) v = b[j];
                            TDLS_LUPP_X(i) = v;
                        }
                    } else {
                        TDLS_NO_UNROLL
                        for (int i = 0; i < N; ++i) {
                            const int p = TDLS_LUPP_PIV(i);
                            T v         = T(0);
                            TDLS_NO_UNROLL
                            for (int j = 0; j < N; ++j)
                                if (p == j) v = b[j];
                            TDLS_LUPP_X(i) = v;
                        }
                    }
                } else {
                    if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                        TDLS_FORCE_UNROLL
                        for (int i = 0; i < N; ++i)
                            TDLS_LUPP_X(i) = TDLS_LUPP_B(TDLS_LUPP_PIV(i));
                    } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                        for (int i = 0; i < N; ++i)
                            TDLS_LUPP_X(i) = TDLS_LUPP_B(TDLS_LUPP_PIV(i));
                    } else {
                        TDLS_NO_UNROLL
                        for (int i = 0; i < N; ++i)
                            TDLS_LUPP_X(i) = TDLS_LUPP_B(TDLS_LUPP_PIV(i));
                    }
                }
                fwd_bwd<1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            }
        }
    }

    /// \brief Solve with b = e_col generated on the fly: the
    /// consistent-tangent-operator path.
    ///
    /// Thin alias of the canonical pass engine below with pass_width = 1,
    /// which collapses to exactly the single-column code, so there is no
    /// separate implementation to maintain.
    /// \tparam internal_rhs residency of x
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]  A          factored matrix produced by factorize
    /// \param[in]  A_stride   element stride of A (external mode)
    /// \param[in]  piv        permutation produced by factorize
    /// \param[in]  piv_stride element stride of piv (external mode)
    /// \param[in]  col        index of the canonical column e_col
    /// \param[out] x          solution
    /// \param[in]  rhs_stride element stride of x (external mode)
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             int A_static_stride = dynamic_stride, int piv_static_stride = dynamic_stride,
             int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_canonical(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                         const int piv_stride, const int col, T* TDLS_RESTRICT x,
                         const int rhs_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return substitute_canonical<internal_rhs, internal_piv, internal_matrix>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), col, x,
                detail::stride_or<rhs_static_stride>(rhs_stride));
        } else {
            if constexpr (physical_one_tile) {
                TDLS_LUPP_FOR(i, 0, N, TDLS_LUPP_X(i) = i == col ? T(1) : T(0);)
                physical_multirhs<1, 0, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
                return;
            }
            substitute_canonical_multirhs_pass<1, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, col, x, rhs_stride, 0);
        }
    }

    /// \brief One pass of the canonical multi right-hand-side
    /// substitution: pass_width canonical columns e_col0 .. e_{col0+pass_width-1}
    /// generated in permuted order into x, then one triangular sweep
    /// for all pass_width columns together. Under the column-major layout
    /// the columns are generated unpermuted, swept through U^T then L^T,
    /// then permuted (x = P^T w). Internal engine of
    /// substitute_canonical_multirhs.
    /// \tparam pass_width      number of columns of this pass
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A (external mode)
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv (external mode)
    /// \param[in]  col0        index of the first canonical column
    /// \param[out] x           pass_width solution columns
    /// \param[in]  rhs_stride  element stride of x (external mode)
    /// \param[in]  xcol_stride element stride between columns of x
    ///             (external mode)
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_canonical_multirhs_pass(const T* TDLS_RESTRICT A, const int A_stride,
                                       const int* TDLS_RESTRICT piv, const int piv_stride,
                                       const int col0, T* TDLS_RESTRICT x, const int rhs_stride,
                                       const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            // Column-major layout: e_col unpermuted, the solution permuted at
            // the end (x = P^T w).
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int i = 0; i < N; ++i) {
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = (i == col0 + w) ? T(1) : T(0);
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int i = 0; i < N; ++i) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = (i == col0 + w) ? T(1) : T(0);
                }
            } else {
                TDLS_NO_UNROLL
                for (int i = 0; i < N; ++i) {
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = (i == col0 + w) ? T(1) : T(0);
                }
            }
            transposed_fwd_bwd<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            unpermute<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x, rhs_stride,
                                                              xcol_stride);
        } else {
            if constexpr (physical) {
                // Physical row interchanges: applied in their order to the
                // canonical columns.
                TDLS_LUPP_FOR(i, 0, N,
                              TDLS_LUPP_FOR(w, 0, pass_width,
                                            TDLS_LUPP_XW(w, i) = (i == col0 + w) ? T(1) : T(0);))
                physical_permute<pass_width, internal_rhs, internal_piv, false>(
                    piv, piv_stride, x, rhs_stride, xcol_stride);
            } else if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int i = 0; i < N; ++i) {
                    const int p = TDLS_LUPP_PIV(i);
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = (p == col0 + w) ? T(1) : T(0);
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int i = 0; i < N; ++i) {
                    const int p = TDLS_LUPP_PIV(i);
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = (p == col0 + w) ? T(1) : T(0);
                }
            } else {
                TDLS_NO_UNROLL
                for (int i = 0; i < N; ++i) {
                    const int p = TDLS_LUPP_PIV(i);
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = (p == col0 + w) ? T(1) : T(0);
                }
            }
            fwd_bwd<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief nrhs canonical columns e_col0 .. e_{col0+nrhs-1} solved from
    /// a prior factorize: the columns of the inverse that a consistent
    /// tangent operator needs.
    ///
    /// Column w lives at x + w*N (internal) or x + w*xcol_stride
    /// (remote). The columns are solved in passes of pass_width
    /// columns; within a pass, every L/U tile is loaded once for all the
    /// columns of the pass. Per-column arithmetic is identical whatever
    /// the cutting, and identical to nrhs separate substitute_canonical
    /// calls: results match them bitwise when the compiler contracts
    /// multiply-adds alike in both (see the class documentation; nrhs = 1
    /// collapses to substitute_canonical exactly).
    /// \tparam nrhs            number of consecutive canonical columns
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per pass; the default
    ///         0, or any value >= nrhs, means one single pass of nrhs
    ///         columns
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A (external mode)
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv (external mode)
    /// \param[in]  col0        index of the first canonical column
    /// \param[out] x           nrhs solution columns
    /// \param[in]  rhs_stride  element stride of x (external mode)
    /// \param[in]  xcol_stride element stride between columns of x
    ///             (external mode)
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_canonical_multirhs(const T* TDLS_RESTRICT A, const int A_stride,
                                  const int* TDLS_RESTRICT piv, const int piv_stride,
                                  const int col0, T* TDLS_RESTRICT x, const int rhs_stride,
                                  const std::size_t xcol_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return substitute_canonical_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                                 pass_width>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), col0, x,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride);
        } else {
            if constexpr (physical_one_tile) {
                TDLS_LUPP_FOR(
                    c, 0, nrhs,
                    TDLS_LUPP_FOR(i, 0, N, TDLS_LUPP_XW(c, i) = i == col0 + c ? T(1) : T(0);))
                physical_multirhs<nrhs, pass_width, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
                return;
            }
            static_assert(nrhs >= 1, "tdls: nrhs must be at least 1");
            static_assert(pass_width >= 0, "tdls: pass_width must not be negative");
            constexpr int columns_per_pass =
                (pass_width <= 0 || pass_width >= nrhs) ? nrhs : pass_width;
            for (int c0 = 0; c0 + columns_per_pass <= nrhs; c0 += columns_per_pass) {
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_canonical_multirhs_pass<columns_per_pass, internal_rhs, internal_piv,
                                                   internal_matrix>(
                    A, A_stride, piv, piv_stride, col0 + c0, x + off, rhs_stride, xcol_stride);
            }
            if constexpr (nrhs % columns_per_pass > 0) {
                constexpr int c0 = nrhs - nrhs % columns_per_pass;
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_canonical_multirhs_pass<nrhs % columns_per_pass, internal_rhs,
                                                   internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, col0 + c0, x + off, rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief One pass of the multi right-hand-side substitution: pass_width
    /// columns of b gathered in permuted order into x, then one
    /// triangular sweep for all pass_width columns together. Under the
    /// column-major layout the columns are copied unpermuted, swept
    /// through U^T then L^T, then permuted (x = P^T w). Internal engine of
    /// substitute_multirhs.
    /// \tparam pass_width      number of columns of this pass
    /// \tparam internal_rhs    residency of b and x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A (external mode)
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv (external mode)
    /// \param[in]  b           pass_width right-hand-side columns, in original
    ///             (unpermuted) order
    /// \param[out] x           pass_width solution columns
    /// \param[in]  rhs_stride  element stride of b and x (external mode)
    /// \param[in]  xcol_stride element stride between columns of b and x
    ///             (external mode)
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_multirhs_pass(const T* TDLS_RESTRICT A, const int A_stride,
                             const int* TDLS_RESTRICT piv, const int piv_stride,
                             const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x, const int rhs_stride,
                             const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            // Column-major layout, as in substitute.
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int i = 0; i < N; ++i) {
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, i);
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int i = 0; i < N; ++i) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, i);
                }
            } else {
                TDLS_NO_UNROLL
                for (int i = 0; i < N; ++i) {
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, i);
                }
            }
            transposed_fwd_bwd<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            unpermute<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x, rhs_stride,
                                                              xcol_stride);
        } else {
            if constexpr (physical) {
                // Physical row interchanges, as in substitute.
                TDLS_LUPP_FOR(
                    i, 0, N,
                    TDLS_LUPP_FOR(w, 0, pass_width, TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, i);))
                physical_permute<pass_width, internal_rhs, internal_piv, false>(
                    piv, piv_stride, x, rhs_stride, xcol_stride);
            } else if constexpr (internal_rhs) {
                // Predicated gather, exactly as in substitute: b[piv[i]] would
                // index the internal block with a runtime value and demote it
                // to local memory.
                if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                    TDLS_FORCE_UNROLL
                    for (int i = 0; i < N; ++i) {
                        const int p = TDLS_LUPP_PIV(i);
                        TDLS_FORCE_UNROLL
                        for (int w = 0; w < pass_width; ++w) {
                            T v = T(0);
                            TDLS_FORCE_UNROLL
                            for (int j = 0; j < N; ++j)
                                if (p == j) v = TDLS_LUPP_BW(w, j);
                            TDLS_LUPP_XW(w, i) = v;
                        }
                    }
                } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                    for (int i = 0; i < N; ++i) {
                        const int p = TDLS_LUPP_PIV(i);
                        for (int w = 0; w < pass_width; ++w) {
                            T v = T(0);
                            for (int j = 0; j < N; ++j)
                                if (p == j) v = TDLS_LUPP_BW(w, j);
                            TDLS_LUPP_XW(w, i) = v;
                        }
                    }
                } else {
                    TDLS_NO_UNROLL
                    for (int i = 0; i < N; ++i) {
                        const int p = TDLS_LUPP_PIV(i);
                        TDLS_NO_UNROLL
                        for (int w = 0; w < pass_width; ++w) {
                            T v = T(0);
                            TDLS_NO_UNROLL
                            for (int j = 0; j < N; ++j)
                                if (p == j) v = TDLS_LUPP_BW(w, j);
                            TDLS_LUPP_XW(w, i) = v;
                        }
                    }
                }
            } else {
                if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                    TDLS_FORCE_UNROLL
                    for (int i = 0; i < N; ++i) {
                        const int p = TDLS_LUPP_PIV(i);
                        TDLS_FORCE_UNROLL
                        for (int w = 0; w < pass_width; ++w)
                            TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, p);
                    }
                } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                    for (int i = 0; i < N; ++i) {
                        const int p = TDLS_LUPP_PIV(i);
                        for (int w = 0; w < pass_width; ++w)
                            TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, p);
                    }
                } else {
                    TDLS_NO_UNROLL
                    for (int i = 0; i < N; ++i) {
                        const int p = TDLS_LUPP_PIV(i);
                        TDLS_NO_UNROLL
                        for (int w = 0; w < pass_width; ++w)
                            TDLS_LUPP_XW(w, i) = TDLS_LUPP_BW(w, p);
                    }
                }
            }
            fwd_bwd<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief Solve nrhs right-hand-side columns from a prior factorize:
    /// X := U^-1 L^-1 P B (column-major layout: X := P^T L^-T U^-T B),
    /// column by column. b and x must not alias (use
    /// substitute_inplace_multirhs for the aliased single-buffer
    /// pattern).
    ///
    /// Column w lives at b/x + w*N (internal) or b/x + w*xcol_stride
    /// (remote); b and x share both strides, as they share rhs_stride in
    /// substitute. The columns are solved in passes of pass_width
    /// columns; within a pass, every L/U tile is loaded once for all the
    /// columns of the pass. Per-column arithmetic is identical whatever
    /// the cutting, and identical to nrhs separate substitute calls:
    /// results match them bitwise when the compiler contracts
    /// multiply-adds alike in both (see the class documentation; nrhs = 1
    /// collapses to substitute exactly).
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of b and x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per pass; the default
    ///         0, or any value >= nrhs, means one single pass of nrhs
    ///         columns
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of b and x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A (external mode)
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv (external mode)
    /// \param[in]  b           nrhs right-hand-side columns, in original
    ///             (unpermuted) order
    /// \param[out] x           nrhs solution columns
    /// \param[in]  rhs_stride  element stride of b and x (external mode)
    /// \param[in]  xcol_stride element stride between columns of b and x
    ///             (external mode)
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_multirhs(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                        const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
                        const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return substitute_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                       pass_width>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), b, x,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride);
        } else {
            if constexpr (physical_one_tile) {
                TDLS_LUPP_FOR(c, 0, nrhs,
                              TDLS_LUPP_FOR(i, 0, N, TDLS_LUPP_XW(c, i) = TDLS_LUPP_BW(c, i);))
                physical_multirhs<nrhs, pass_width, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
                return;
            }
            static_assert(nrhs >= 1, "tdls: nrhs must be at least 1");
            static_assert(pass_width >= 0, "tdls: pass_width must not be negative");
            constexpr int columns_per_pass =
                (pass_width <= 0 || pass_width >= nrhs) ? nrhs : pass_width;
            for (int c0 = 0; c0 + columns_per_pass <= nrhs; c0 += columns_per_pass) {
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_multirhs_pass<columns_per_pass, internal_rhs, internal_piv,
                                         internal_matrix>(A, A_stride, piv, piv_stride, b + off,
                                                          x + off, rhs_stride, xcol_stride);
            }
            if constexpr (nrhs % columns_per_pass > 0) {
                constexpr int c0 = nrhs - nrhs % columns_per_pass;
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_multirhs_pass<nrhs % columns_per_pass, internal_rhs, internal_piv,
                                         internal_matrix>(A, A_stride, piv, piv_stride, b + off,
                                                          x + off, rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief Solve in place: x already holds the unpermuted RHS on entry
    /// and the solution on exit.
    ///
    /// The permutation is applied in place by cycle decomposition, each
    /// cycle rotated once from its smallest index. Up to N = 64 a bitmask
    /// tracks the visited rows (a single 32- or 64-bit register); beyond,
    /// a cycle-leader scan is used instead (zero storage, an extra integer
    /// walk of each orbit). Both paths move the same values in the same
    /// order. Under the column-major layout, the sweeps run first on the
    /// unpermuted x and the inverse rotation (x = P^T w) comes last.
    /// \tparam internal_rhs residency of x
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]     A          factored matrix produced by factorize
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[in]     piv        permutation produced by factorize
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in,out] x          right-hand side on entry, solution on exit
    /// \param[in]     rhs_stride element stride of x (external mode)
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             int A_static_stride = dynamic_stride, int piv_static_stride = dynamic_stride,
             int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_inplace(const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
                       const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return substitute_inplace<internal_rhs, internal_piv, internal_matrix>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), x,
                detail::stride_or<rhs_static_stride>(rhs_stride));
        } else {
            if constexpr (physical_one_tile) {
                physical_multirhs<1, 0, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
                return;
            }
            if constexpr (transposed) {
                // Column-major layout: the sweeps on the unpermuted x, then the
                // inverse cycle rotation (x = P^T w).
                transposed_fwd_bwd<1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
                if constexpr (physical)
                    physical_permute<1, internal_rhs, internal_piv, true>(piv, piv_stride, x,
                                                                          rhs_stride, 0);
                else
                    unpermute_cycles<1, internal_rhs, internal_piv>(piv, piv_stride, x, rhs_stride,
                                                                    0);
            } else {
                if constexpr (physical) {
                    // Physical row interchanges: applied in their order.
                    physical_permute<1, internal_rhs, internal_piv, false>(piv, piv_stride, x,
                                                                           rhs_stride, 0);
                } else if constexpr (N <= 64) {
                    // Bitmask cycle decomposition: one visited bit per row, the
                    // whole state in a single 32- or 64-bit register.
                    using mask_t   = std::conditional_t<(N <= 32), unsigned, unsigned long long>;
                    mask_t visited = mask_t(0);
                    if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                        TDLS_FORCE_UNROLL
                        for (int s = 0; s < N; ++s) {
                            if ((visited >> s) & mask_t(1)) continue;
                            const T tmp = TDLS_LUPP_X(s);
                            int cur     = s;
                            int nxt     = TDLS_LUPP_PIV(cur);
                            while (nxt != s) {
                                TDLS_LUPP_X(cur) = TDLS_LUPP_X(nxt);
                                visited |= mask_t(1) << cur;
                                cur = nxt;
                                nxt = TDLS_LUPP_PIV(cur);
                            }
                            TDLS_LUPP_X(cur) = tmp;
                            visited |= mask_t(1) << cur;
                        }
                    } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                        for (int s = 0; s < N; ++s) {
                            if ((visited >> s) & mask_t(1)) continue;
                            const T tmp = TDLS_LUPP_X(s);
                            int cur     = s;
                            int nxt     = TDLS_LUPP_PIV(cur);
                            while (nxt != s) {
                                TDLS_LUPP_X(cur) = TDLS_LUPP_X(nxt);
                                visited |= mask_t(1) << cur;
                                cur = nxt;
                                nxt = TDLS_LUPP_PIV(cur);
                            }
                            TDLS_LUPP_X(cur) = tmp;
                            visited |= mask_t(1) << cur;
                        }
                    } else {
                        TDLS_NO_UNROLL
                        for (int s = 0; s < N; ++s) {
                            if ((visited >> s) & mask_t(1)) continue;
                            const T tmp = TDLS_LUPP_X(s);
                            int cur     = s;
                            int nxt     = TDLS_LUPP_PIV(cur);
                            while (nxt != s) {
                                TDLS_LUPP_X(cur) = TDLS_LUPP_X(nxt);
                                visited |= mask_t(1) << cur;
                                cur = nxt;
                                nxt = TDLS_LUPP_PIV(cur);
                            }
                            TDLS_LUPP_X(cur) = tmp;
                            visited |= mask_t(1) << cur;
                        }
                    }
                } else {
                    // Cycle-leader scan (no visited storage): a cycle is rotated
                    // only when reached from its smallest index, detected by
                    // walking the orbit. Values and order match the mask path.
                    for (int s = 0; s < N; ++s) {
                        int probe = TDLS_LUPP_PIV(s);
                        while (probe > s)
                            probe = TDLS_LUPP_PIV(probe);
                        if (probe != s) continue;

                        const T tmp = TDLS_LUPP_X(s);
                        int cur     = s;
                        int nxt     = TDLS_LUPP_PIV(cur);
                        while (nxt != s) {
                            TDLS_LUPP_X(cur) = TDLS_LUPP_X(nxt);
                            cur              = nxt;
                            nxt              = TDLS_LUPP_PIV(cur);
                        }
                        TDLS_LUPP_X(cur) = tmp;
                    }
                }
                fwd_bwd<1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            }
        }
    }

    /// \brief x := P x in place for pass_width columns (row i receives row
    /// piv[i]), by the cycle decomposition of substitute_inplace, each move
    /// carrying the pass_width column entries of its row: the permutation of
    /// substitute_inplace_multirhs_pass and forward_inplace_multirhs, the
    /// inverse of unpermute_cycles. Forced inline on CPU too
    /// (TDLS_FORCE_INLINE_ALL): an out-of-line call costs 20 to 27 % under
    /// gcc -O2, and inlined it leaves the code of
    /// substitute_inplace_multirhs as it was when these lines sat in it.
    /// \tparam pass_width   number of columns of x
    /// \tparam internal_rhs residency of x
    /// \tparam internal_piv residency of piv
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    template<int pass_width, bool internal_rhs, bool internal_piv>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_ALL static constexpr void
    permute_cycles(const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                   const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (N <= 64) {
            // Bitmask cycle decomposition, as in substitute_inplace; tmp
            // widens to one entry per column.
            using mask_t   = std::conditional_t<(N <= 32), unsigned, unsigned long long>;
            mask_t visited = mask_t(0);
            if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {
                TDLS_FORCE_UNROLL
                for (int s = 0; s < N; ++s) {
                    if ((visited >> s) & mask_t(1)) continue;
                    T tmp[pass_width];
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        tmp[w] = TDLS_LUPP_XW(w, s);
                    int cur = s;
                    int nxt = TDLS_LUPP_PIV(cur);
                    while (nxt != s) {
                        TDLS_FORCE_UNROLL
                        for (int w = 0; w < pass_width; ++w)
                            TDLS_LUPP_XW(w, cur) = TDLS_LUPP_XW(w, nxt);
                        visited |= mask_t(1) << cur;
                        cur = nxt;
                        nxt = TDLS_LUPP_PIV(cur);
                    }
                    TDLS_FORCE_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, cur) = tmp[w];
                    visited |= mask_t(1) << cur;
                }
            } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {
                for (int s = 0; s < N; ++s) {
                    if ((visited >> s) & mask_t(1)) continue;
                    T tmp[pass_width];
                    for (int w = 0; w < pass_width; ++w)
                        tmp[w] = TDLS_LUPP_XW(w, s);
                    int cur = s;
                    int nxt = TDLS_LUPP_PIV(cur);
                    while (nxt != s) {
                        for (int w = 0; w < pass_width; ++w)
                            TDLS_LUPP_XW(w, cur) = TDLS_LUPP_XW(w, nxt);
                        visited |= mask_t(1) << cur;
                        cur = nxt;
                        nxt = TDLS_LUPP_PIV(cur);
                    }
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, cur) = tmp[w];
                    visited |= mask_t(1) << cur;
                }
            } else {
                TDLS_NO_UNROLL
                for (int s = 0; s < N; ++s) {
                    if ((visited >> s) & mask_t(1)) continue;
                    T tmp[pass_width];
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        tmp[w] = TDLS_LUPP_XW(w, s);
                    int cur = s;
                    int nxt = TDLS_LUPP_PIV(cur);
                    while (nxt != s) {
                        TDLS_NO_UNROLL
                        for (int w = 0; w < pass_width; ++w)
                            TDLS_LUPP_XW(w, cur) = TDLS_LUPP_XW(w, nxt);
                        visited |= mask_t(1) << cur;
                        cur = nxt;
                        nxt = TDLS_LUPP_PIV(cur);
                    }
                    TDLS_NO_UNROLL
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, cur) = tmp[w];
                    visited |= mask_t(1) << cur;
                }
            }
        } else {
            // Cycle-leader scan, as in substitute_inplace.
            for (int s = 0; s < N; ++s) {
                int probe = TDLS_LUPP_PIV(s);
                while (probe > s)
                    probe = TDLS_LUPP_PIV(probe);
                if (probe != s) continue;

                T tmp[pass_width];
                for (int w = 0; w < pass_width; ++w)
                    tmp[w] = TDLS_LUPP_XW(w, s);
                int cur = s;
                int nxt = TDLS_LUPP_PIV(cur);
                while (nxt != s) {
                    for (int w = 0; w < pass_width; ++w)
                        TDLS_LUPP_XW(w, cur) = TDLS_LUPP_XW(w, nxt);
                    cur = nxt;
                    nxt = TDLS_LUPP_PIV(cur);
                }
                for (int w = 0; w < pass_width; ++w)
                    TDLS_LUPP_XW(w, cur) = tmp[w];
            }
        }
    }

    /// \brief One pass of the in-place multi right-hand-side
    /// substitution: pass_width columns of x permuted by the cycle decomposition
    /// of substitute_inplace (each move carrying the pass_width column entries of
    /// its row), then one triangular sweep for all pass_width columns together.
    /// Under the column-major layout the sweeps come first, then the cycle
    /// decomposition applies x = P^T w. Internal engine of
    /// substitute_inplace_multirhs.
    /// \tparam pass_width      number of columns of this pass
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           pass_width right-hand-side columns on entry, pass_width
    ///                solution columns on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    ///                (external mode)
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_inplace_multirhs_pass(const T* TDLS_RESTRICT A, const int A_stride,
                                     const int* TDLS_RESTRICT piv, const int piv_stride,
                                     T* TDLS_RESTRICT x, const int rhs_stride,
                                     const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            // Column-major layout, as in substitute_inplace.
            transposed_fwd_bwd<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            if constexpr (physical)
                physical_permute<pass_width, internal_rhs, internal_piv, true>(
                    piv, piv_stride, x, rhs_stride, xcol_stride);
            else
                unpermute_cycles<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x,
                                                                         rhs_stride, xcol_stride);
        } else {
            if constexpr (physical)
                physical_permute<pass_width, internal_rhs, internal_piv, false>(
                    piv, piv_stride, x, rhs_stride, xcol_stride);
            else
                permute_cycles<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x,
                                                                       rhs_stride, xcol_stride);
            fwd_bwd<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief Forward stage of one pass of substitute_inplace_multirhs: the
    /// permutation and the sweep with L under the row-major layout
    /// (x := L^-1 P x), the sweep with U^T under the column-major one
    /// (x := U^-T x). Internal engine of forward_inplace_multirhs.
    /// \tparam pass_width      number of columns of this pass
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           pass_width columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    ///                (external mode)
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    forward_inplace_multirhs_pass(const T* TDLS_RESTRICT A, const int A_stride,
                                  const int* TDLS_RESTRICT piv, const int piv_stride,
                                  T* TDLS_RESTRICT x, const int rhs_stride,
                                  const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            for (int k = 0; k < full_tiles; ++k)
                transposed_fwd_step<tile_size, pass_width, internal_rhs, internal_piv,
                                    internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride,
                                                     xcol_stride, k);
            if constexpr (last_tile_tail > 0)
                transposed_fwd_step<last_tile_tail, pass_width, internal_rhs, internal_piv,
                                    internal_matrix>(A, A_stride, piv, piv_stride, x, rhs_stride,
                                                     xcol_stride, full_tiles);
        } else {
            if constexpr (physical)
                physical_permute<pass_width, internal_rhs, internal_piv, false>(
                    piv, piv_stride, x, rhs_stride, xcol_stride);
            else
                permute_cycles<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x,
                                                                       rhs_stride, xcol_stride);
            for (int k = 0; k < full_tiles; ++k)
                fwd_step<tile_size, pass_width, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
            if constexpr (last_tile_tail > 0)
                fwd_step<last_tile_tail, pass_width, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, full_tiles);
        }
    }

    /// \brief Backward stage of one pass of substitute_inplace_multirhs: the
    /// sweep with U under the row-major layout (x := U^-1 x), the sweep with
    /// L^T then the inverse permutation under the column-major one
    /// (x := P^T L^-T x). Internal engine of backward_inplace_multirhs.
    /// \tparam pass_width      number of columns of this pass
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           pass_width columns
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    ///                (external mode)
    template<int pass_width, bool internal_rhs, bool internal_piv, bool internal_matrix>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    backward_inplace_multirhs_pass(const T* TDLS_RESTRICT A, const int A_stride,
                                   const int* TDLS_RESTRICT piv, const int piv_stride,
                                   T* TDLS_RESTRICT x, const int rhs_stride,
                                   const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            transposed_bwd_only<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            if constexpr (physical)
                physical_permute<pass_width, internal_rhs, internal_piv, true>(
                    piv, piv_stride, x, rhs_stride, xcol_stride);
            else
                unpermute_cycles<pass_width, internal_rhs, internal_piv>(piv, piv_stride, x,
                                                                         rhs_stride, xcol_stride);
        } else {
            bwd_only<pass_width, internal_rhs, internal_piv, internal_matrix>(
                A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief nrhs columns solved in place: x holds the nrhs unpermuted
    /// right-hand-side columns on entry and the nrhs solutions on exit.
    ///
    /// The permutation is applied by the same cycle decomposition as
    /// substitute_inplace. The columns are solved in passes of
    /// pass_width columns; within a pass, every L/U tile is loaded once
    /// for all the columns of the pass. Per-column values are identical
    /// whatever the cutting, and match nrhs separate substitute_inplace
    /// calls bitwise when the compiler contracts multiply-adds alike in
    /// both (see the class documentation; nrhs = 1 collapses to
    /// substitute_inplace exactly).
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per pass; the default
    ///         0, or any value >= nrhs, means one single pass of nrhs
    ///         columns
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    ///                (external mode)
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    substitute_inplace_multirhs(const T* TDLS_RESTRICT A, const int A_stride,
                                const int* TDLS_RESTRICT piv, const int piv_stride,
                                T* TDLS_RESTRICT x, const int rhs_stride,
                                const std::size_t xcol_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return substitute_inplace_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                               pass_width>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), x,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride);
        } else {
            if constexpr (physical_one_tile) {
                physical_multirhs<nrhs, pass_width, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
                return;
            }
            static_assert(nrhs >= 1, "tdls: nrhs must be at least 1");
            static_assert(pass_width >= 0, "tdls: pass_width must not be negative");
            constexpr int columns_per_pass =
                (pass_width <= 0 || pass_width >= nrhs) ? nrhs : pass_width;
            for (int c0 = 0; c0 + columns_per_pass <= nrhs; c0 += columns_per_pass) {
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_inplace_multirhs_pass<columns_per_pass, internal_rhs, internal_piv,
                                                 internal_matrix>(A, A_stride, piv, piv_stride,
                                                                  x + off, rhs_stride, xcol_stride);
            }
            if constexpr (nrhs % columns_per_pass > 0) {
                constexpr int c0 = nrhs - nrhs % columns_per_pass;
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_inplace_multirhs_pass<nrhs % columns_per_pass, internal_rhs,
                                                 internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x + off, rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief First of the two stages of substitute_inplace_multirhs, in
    /// passes of pass_width columns: x := L^-1 P x under the row-major
    /// layout, x := U^-T x under the column-major one. The caller may read
    /// or update the intermediate columns, then backward_inplace_multirhs
    /// completes the solve; the two stages in a row match
    /// substitute_inplace_multirhs bitwise.
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns per pass, as in substitute_inplace_multirhs
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           nrhs right-hand-side columns on entry,
    ///                the intermediate columns on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    ///                (external mode)
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    forward_inplace_multirhs(const T* TDLS_RESTRICT A, const int A_stride,
                             const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                             const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return forward_inplace_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                            pass_width>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), x,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride);
        } else {
            if constexpr (physical_one_tile) {
                physical_multirhs<nrhs, pass_width, 1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
                return;
            }
            static_assert(nrhs >= 1, "tdls: nrhs must be at least 1");
            static_assert(pass_width >= 0, "tdls: pass_width must not be negative");
            constexpr int columns_per_pass =
                (pass_width <= 0 || pass_width >= nrhs) ? nrhs : pass_width;
            for (int c0 = 0; c0 + columns_per_pass <= nrhs; c0 += columns_per_pass) {
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                forward_inplace_multirhs_pass<columns_per_pass, internal_rhs, internal_piv,
                                              internal_matrix>(A, A_stride, piv, piv_stride,
                                                               x + off, rhs_stride, xcol_stride);
            }
            if constexpr (nrhs % columns_per_pass > 0) {
                constexpr int c0 = nrhs - nrhs % columns_per_pass;
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                forward_inplace_multirhs_pass<nrhs % columns_per_pass, internal_rhs, internal_piv,
                                              internal_matrix>(A, A_stride, piv, piv_stride,
                                                               x + off, rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief Second of the two stages of substitute_inplace_multirhs, in
    /// passes of pass_width columns: x := U^-1 x under the row-major
    /// layout, x := P^T L^-T x under the column-major one.
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns per pass, as in substitute_inplace_multirhs
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] x           the intermediate columns on entry, the
    ///                nrhs solutions on exit
    /// \param[in]     rhs_stride  element stride of x (external mode)
    /// \param[in]     xcol_stride element stride between columns of x
    ///                (external mode)
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr void
    backward_inplace_multirhs(const T* TDLS_RESTRICT A, const int A_stride,
                              const int* TDLS_RESTRICT piv, const int piv_stride,
                              T* TDLS_RESTRICT x, const int rhs_stride,
                              const std::size_t xcol_stride) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return backward_inplace_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                             pass_width>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), x,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride);
        } else {
            if constexpr (physical_one_tile) {
                physical_multirhs<nrhs, pass_width, 2, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
                return;
            }
            static_assert(nrhs >= 1, "tdls: nrhs must be at least 1");
            static_assert(pass_width >= 0, "tdls: pass_width must not be negative");
            constexpr int columns_per_pass =
                (pass_width <= 0 || pass_width >= nrhs) ? nrhs : pass_width;
            for (int c0 = 0; c0 + columns_per_pass <= nrhs; c0 += columns_per_pass) {
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                backward_inplace_multirhs_pass<columns_per_pass, internal_rhs, internal_piv,
                                               internal_matrix>(A, A_stride, piv, piv_stride,
                                                                x + off, rhs_stride, xcol_stride);
            }
            if constexpr (nrhs % columns_per_pass > 0) {
                constexpr int c0 = nrhs - nrhs % columns_per_pass;
                const std::size_t off =
                    internal_rhs ? unsigned(c0) * unsigned(N) : TDLS_STRIDED_WIDE(c0, xcol_stride);
                backward_inplace_multirhs_pass<nrhs % columns_per_pass, internal_rhs, internal_piv,
                                               internal_matrix>(A, A_stride, piv, piv_stride,
                                                                x + off, rhs_stride, xcol_stride);
            }
        }
    }

    /* =====================================================================
       SOLVE - convenience wrappers.
       ===================================================================== */

    /// \brief factorize + substitute in one call.
    /// \tparam internal_rhs residency of b and x
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam oot_diagnostics     compile the out-of-tile counter in or out
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of b and x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization (usable for
    ///                further substitute* calls)
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     b          right-hand side, in original order
    /// \param[out]    x          solution
    /// \param[in]     rhs_stride element stride of b and x (external mode)
    /// \param[out]    oot_count  number of columns whose best in-tile
    ///                pivot fell below oot_pivot_threshold
    /// \return false on a singular matrix.
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             bool oot_diagnostics = true, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv, const int piv_stride,
          const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x, const int rhs_stride,
          int& oot_count) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return solve<internal_rhs, internal_piv, internal_matrix, oot_diagnostics>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), b, x,
                detail::stride_or<rhs_static_stride>(rhs_stride), oot_count);
        } else {
            if (!factorize<internal_piv, internal_matrix, oot_diagnostics>(A, A_stride, piv,
                                                                           piv_stride, oot_count))
                return false;
            substitute<internal_rhs, internal_piv, internal_matrix>(A, A_stride, piv, piv_stride, b,
                                                                    x, rhs_stride);
            return true;
        }
    }

    /// \brief Diagnostics-free solve overload: no out-of-tile
    /// out-parameter at all.
    /// \tparam internal_rhs residency of b and x
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of b and x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in]     b          right-hand side, in original order
    /// \param[out]    x          solution
    /// \param[in]     rhs_stride element stride of b and x (external mode)
    /// \return false on a singular matrix.
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             int A_static_stride = dynamic_stride, int piv_static_stride = dynamic_stride,
             int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv, const int piv_stride,
          const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x, const int rhs_stride) noexcept {
        int unused = 0;
        return solve<internal_rhs, internal_piv, internal_matrix, false, A_static_stride,
                     piv_static_stride, rhs_static_stride>(A, A_stride, piv, piv_stride, b, x,
                                                           rhs_stride, unused);
    }

    /// \brief factorize + substitute_multirhs in one call.
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of b and x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per substitution pass;
    ///         the default 0, or any value >= nrhs, means one single
    ///         pass
    /// \tparam oot_diagnostics     compile the out-of-tile counter in or out
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of b and x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization (usable for
    ///                further substitute* calls)
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in]     b           nrhs right-hand-side columns, in
    ///                original order
    /// \param[out]    x           nrhs solution columns
    /// \param[in]     rhs_stride  element stride of b and x (external mode)
    /// \param[in]     xcol_stride element stride between columns of b and
    ///                x (external mode)
    /// \param[out]    oot_count   number of columns whose best in-tile
    ///                pivot fell below oot_pivot_threshold
    /// \return false on a singular matrix.
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, bool oot_diagnostics = true, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve_multirhs(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                   const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
                   const int rhs_stride, const std::size_t xcol_stride, int& oot_count) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return solve_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix, pass_width,
                                  oot_diagnostics>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), b, x,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride, oot_count);
        } else {
            if (!factorize<internal_piv, internal_matrix, oot_diagnostics>(A, A_stride, piv,
                                                                           piv_stride, oot_count))
                return false;
            substitute_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix, pass_width>(
                A, A_stride, piv, piv_stride, b, x, rhs_stride, xcol_stride);
            return true;
        }
    }

    /// \brief Diagnostics-free solve_multirhs overload: no out-of-tile
    /// out-parameter at all.
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of b and x
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per substitution pass;
    ///         the default 0, or any value >= nrhs, means one single
    ///         pass
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of b and x, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in]     b           nrhs right-hand-side columns, in
    ///                original order
    /// \param[out]    x           nrhs solution columns
    /// \param[in]     rhs_stride  element stride of b and x (external mode)
    /// \param[in]     xcol_stride element stride between columns of b and
    ///                x (external mode)
    /// \return false on a singular matrix.
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve_multirhs(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                   const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
                   const int rhs_stride, const std::size_t xcol_stride) noexcept {
        int unused = 0;
        return solve_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix, pass_width, false,
                              A_static_stride, piv_static_stride, rhs_static_stride>(
            A, A_stride, piv, piv_stride, b, x, rhs_stride, xcol_stride, unused);
    }

    /// \brief Factorization with the forward substitution folded in.
    ///
    /// y holds the unpermuted RHS on entry and the solution on exit. Each
    /// L panel is applied to y while it sits in registers during the
    /// factorization, so the separate forward pass disappears, and all
    /// its tile reloads with it; only the backward pass remains. y follows the
    /// rows through pivoting (swap hook in factor_diag_column), which
    /// makes the result bitwise-identical to factorize +
    /// substitute_inplace when the compiler contracts multiply-adds alike
    /// in both (see the class documentation). Under the column-major
    /// layout, the U panels are applied instead (U^T z = b, each diagonal
    /// tile solved as soon as it is factored), y is not swapped, and the
    /// backward pass L^T w = z is followed by x = P^T w: the same sweep
    /// kernels as substitute_inplace, and a final permutation that only
    /// moves values, hence the same bitwise identity.
    ///
    /// \tparam internal_rhs residency of y
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam oot_diagnostics     compile the out-of-tile counter in or out
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of y, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in,out] y          right-hand side on entry, solution on exit
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \param[out]    oot_count  number of columns whose best in-tile
    ///                pivot fell below oot_pivot_threshold
    /// \return false on a singular matrix (y left partially updated).
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             bool oot_diagnostics = true, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve_inplace(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                  const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride,
                  int& oot_count) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return solve_inplace<internal_rhs, internal_piv, internal_matrix, oot_diagnostics>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), y,
                detail::stride_or<rhs_static_stride>(rhs_stride), oot_count);
        } else {
            if constexpr (physical_one_tile) {
                int weak      = 0;
                const bool ok = physical_factorize<internal_piv, internal_matrix>(A, A_stride, piv,
                                                                                  piv_stride, weak);
                if constexpr (oot_diagnostics) oot_count = weak;
                if (!ok) return false;
                physical_multirhs<1, 0, 3, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, y, rhs_stride, 0);
                return true;
            }
            if (!factorize<internal_piv, internal_matrix, oot_diagnostics, true, internal_rhs>(
                    A, A_stride, piv, piv_stride, oot_count, y, rhs_stride))
                return false;

            // Backward pass only: the forward one happened inside factorize.
            if constexpr (transposed) {
                // Column-major layout: L^T w = z, then x = P^T w.
                transposed_bwd_only<1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, y, rhs_stride, 0);
                unpermute<1, internal_rhs, internal_piv>(piv, piv_stride, y, rhs_stride, 0);
            } else {
                bwd_only<1, internal_rhs, internal_piv, internal_matrix>(
                    A, A_stride, piv, piv_stride, y, rhs_stride, 0);
            }
            return true;
        }
    }

    /// \brief Diagnostics-free solve_inplace overload: no out-of-tile
    /// out-parameter at all.
    /// \tparam internal_rhs residency of y
    /// \tparam internal_piv residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of y, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A (external mode)
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv (external mode)
    /// \param[in,out] y          right-hand side on entry, solution on exit
    /// \param[in]     rhs_stride element stride of y (external mode)
    /// \return false on a singular matrix (y left partially updated).
    template<bool internal_rhs, bool internal_piv, bool internal_matrix,
             int A_static_stride = dynamic_stride, int piv_static_stride = dynamic_stride,
             int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve_inplace(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                  const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride) noexcept {
        int unused = 0;
        return solve_inplace<internal_rhs, internal_piv, internal_matrix, false, A_static_stride,
                             piv_static_stride, rhs_static_stride>(A, A_stride, piv, piv_stride, y,
                                                                   rhs_stride, unused);
    }

    /// \brief factorize + substitute_inplace_multirhs in one call: y holds
    /// the nrhs unpermuted right-hand-side columns on entry and the nrhs
    /// solutions on exit.
    ///
    /// Unlike solve_inplace, the forward pass is not folded into the
    /// factorization: a pass amortizes the forward tile loads across its
    /// columns, which removes most of what the folding saves.
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of y
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per substitution pass;
    ///         the default 0, or any value >= nrhs, means one single
    ///         pass
    /// \tparam oot_diagnostics     compile the out-of-tile counter in or out
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of y, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] y           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of y (external mode)
    /// \param[in]     xcol_stride element stride between columns of y
    ///                (external mode)
    /// \param[out]    oot_count   number of columns whose best in-tile
    ///                pivot fell below oot_pivot_threshold
    /// \return false on a singular matrix (y left untouched).
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, bool oot_diagnostics = true, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve_inplace_multirhs(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                           const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride,
                           const std::size_t xcol_stride, int& oot_count) noexcept {
        if constexpr (detail::any_static_stride<A_static_stride, piv_static_stride,
                                                rhs_static_stride>) {
            return solve_inplace_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                          pass_width, oot_diagnostics>(
                A, detail::stride_or<A_static_stride>(A_stride), piv,
                detail::stride_or<piv_static_stride>(piv_stride), y,
                detail::stride_or<rhs_static_stride>(rhs_stride), xcol_stride, oot_count);
        } else {
            if (!factorize<internal_piv, internal_matrix, oot_diagnostics>(A, A_stride, piv,
                                                                           piv_stride, oot_count))
                return false;
            substitute_inplace_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix,
                                        pass_width>(A, A_stride, piv, piv_stride, y, rhs_stride,
                                                    xcol_stride);
            return true;
        }
    }

    /// \brief Diagnostics-free solve_inplace_multirhs overload: no
    /// out-of-tile out-parameter at all.
    /// \tparam nrhs            total number of right-hand-side columns
    /// \tparam internal_rhs    residency of y
    /// \tparam internal_piv    residency of piv
    /// \tparam internal_matrix residency of A
    /// \tparam pass_width      columns solved together per substitution pass;
    ///         the default 0, or any value >= nrhs, means one single
    ///         pass
    /// \tparam A_static_stride compile-time stride of A, used instead of
    ///         A_stride; tdls::dynamic_stride (the default) reads A_stride
    /// \tparam piv_static_stride compile-time stride of piv, used instead of
    ///         piv_stride; tdls::dynamic_stride (the default) reads piv_stride
    /// \tparam rhs_static_stride compile-time stride of y, used instead of
    ///         rhs_stride; tdls::dynamic_stride (the default) reads rhs_stride
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride    element stride of A (external mode)
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv (external mode)
    /// \param[in,out] y           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of y (external mode)
    /// \param[in]     xcol_stride element stride between columns of y
    ///                (external mode)
    /// \return false on a singular matrix (y left untouched).
    template<int nrhs, bool internal_rhs, bool internal_piv, bool internal_matrix,
             int pass_width = 0, int A_static_stride = dynamic_stride,
             int piv_static_stride = dynamic_stride, int rhs_static_stride = dynamic_stride>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr bool
    solve_inplace_multirhs(T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                           const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride,
                           const std::size_t xcol_stride) noexcept {
        int unused = 0;
        return solve_inplace_multirhs<nrhs, internal_rhs, internal_piv, internal_matrix, pass_width,
                                      false, A_static_stride, piv_static_stride, rhs_static_stride>(
            A, A_stride, piv, piv_stride, y, rhs_stride, xcol_stride, unused);
    }

    /* =====================================================================
       Note on pivot ownership: the pivot storage is ALWAYS caller-provided
       (internal array or remote scratch), for every entry point: one
       uniform calling convention. A solver-internal pivot would only be
       expressible for the single combination {solve/solve_inplace x internal
       pivot}; externalizing it there costs nothing (the caller's int
       piv[N] inlines to the exact same codegen), so no special case is
       kept. For one-shot solves the contents are simply treated as
       scratch; for factorize + substitute* (consistent tangent), the same
       storage carries the permutation across the calls.
       ===================================================================== */
};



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
