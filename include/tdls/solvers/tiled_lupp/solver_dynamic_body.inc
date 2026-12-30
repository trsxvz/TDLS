/// \file
/// \brief Body of tdls::TiledLUppSolverDynamic, compiled once per value of
/// the inline_functions knob.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Not a header: included by solvers/tiled_lupp/solver_dynamic.hpp through
/// solvers/foreach_inlining_policy.inc, which documents the two macros
/// read here, TDLS_DETAIL_INLINING_VALUE and TDLS_DETAIL_INLINING_POLICY.

#if !defined(TDLS_DETAIL_INLINING_VALUE) || !defined(TDLS_DETAIL_INLINING_POLICY)
#error                                                                                             \
    "solver_dynamic_body.inc is a body file: include <tdls/solvers/tiled_lupp/solver_dynamic.hpp>"
#endif

namespace tdls {
namespace detail {

/// \brief TiledLUppSolverDynamic under one inlining policy: its constants and its
/// functions, documented here.
/// \tparam T      scalar type (float, double or long double)
/// \tparam Config compile-time knobs; see TiledLUppConfig
template<typename T, TiledLUppConfig<T> Config>
struct TiledLUppSolverDynamicImpl<T, Config, TDLS_DETAIL_INLINING_VALUE> {

    static constexpr int tile_size = Config.tile_size; ///< tile size (int)
    static constexpr Schedule schedule =
        Config.schedule; ///< elimination schedule (RightLooking or LeftLooking)

    /// \brief Acceptable-pivot threshold of the out-of-tile search, read
    /// once from the configuration (see TiledLUppConfig::oot_pivot_threshold).
    static constexpr T oot_pivot_threshold = Config.oot_pivot_threshold;
    /// \brief Relative threshold of the pivot choice, read once from the
    /// configuration (see TiledLUppConfig::relative_pivot_threshold).
    static constexpr T relative_pivot_threshold = Config.relative_pivot_threshold;
    /// \brief Singularity floor, read once from the configuration (see
    /// TiledLUppConfig::singular_floor).
    static constexpr T singular_floor = Config.singular_floor;
    /// \brief Whether the pivot is searched in the tile first, the rows
    /// under it being a recovery (see TiledLUppConfig::pivot_search).
    static constexpr bool in_tile = Config.pivot_search == PivotSearchPolicy::InTile;
    /// \brief Whether the rows under the tile receive each elimination of
    /// the tile before the next column is searched, in the stored matrix
    /// (see TiledLUppConfig::pivot_search).
    static constexpr bool immediate = Config.pivot_search == PivotSearchPolicy::InColumnImmediate;
    /// \brief Whether the multiply-adds that eliminate a row are fused
    /// explicitly where the target has the instruction. Under
    /// PivotSearchPolicy::InColumnDeferred a value is computed twice, to be
    /// compared and to be eliminated, and both must be the same bits. A single
    /// tile rounds alike, to keep the bits of the tiled elimination.
    static constexpr bool single_rounding =
        Config.pivot_search == PivotSearchPolicy::InColumnDeferred;
    /// \brief Magnitude that a candidate must reach to be preferred to a
    /// larger one, besides the relative threshold: oot_pivot_threshold for
    /// a search in the tile, singular_floor for a search in the column.
    static constexpr T kept_pivot_floor = in_tile ? oot_pivot_threshold : singular_floor;
    /// \brief Whether the solve uses the transpose of the factored matrix:
    /// S = A^T under the column-major layout (see the file documentation of
    /// solver_static.hpp).
    static constexpr bool transposed = Config.layout == MatrixLayout::ColMajor;
    /// \brief Whether the rows are interchanged physically, in the stored
    /// matrix (see TiledLUppConfig::row_interchange).
    static constexpr bool physical = Config.row_interchange == RowInterchange::Physical;
    /// \brief Columns solved together in one pass of a substitution, 0 for
    /// all of them (see TiledLUppConfig::pass_width).
    static constexpr int pass_width = Config.pass_width;

    static_assert(detail::is_transformation_policy(Config.unroll_loops),
                  "TiledLUppSolverDynamic: unroll_loops must be Forced, CompilerChoice or "
                  "Forbidden");
    static_assert(detail::is_runtime_index_policy(Config.runtime_indices),
                  "TiledLUppSolverDynamic: runtime_indices must be Indexed or Tested");
    static_assert(Config.row_interchange != RowInterchange::Auto,
                  "TiledLUppSolverDynamic: row_interchange must be Logical or Physical (Auto is "
                  "the default of the blocks of ArrowheadLUpp only)");
    static_assert(
        Config.oot_pivot_threshold.is_finite() && Config.singular_floor.is_finite(),
        "TiledLUppSolverDynamic: oot_pivot_threshold and singular_floor must be finite (and fit a "
        "63-bit mantissa)");
    static_assert(Config.relative_pivot_threshold.is_finite(),
                  "TiledLUppSolverDynamic: relative_pivot_threshold must be finite (and fit a "
                  "63-bit mantissa)");
    static_assert(relative_pivot_threshold > T(0) && relative_pivot_threshold <= T(1),
                  "TiledLUppSolverDynamic: relative_pivot_threshold must be in (0, 1]");
    static_assert(singular_floor > T(0), "TiledLUppSolverDynamic: singular_floor must be positive");
    static_assert(singular_floor <= oot_pivot_threshold,
                  "TiledLUppSolverDynamic: singular_floor must not exceed oot_pivot_threshold "
                  "(InTile accepts any pivot of the tile that reaches this threshold)");
    static_assert(tile_size >= 1, "TiledLUppSolverDynamic: tile size must be >= 1");
    static_assert(pass_width >= 0, "TiledLUppSolverDynamic: pass_width must not be negative");

    /// \brief Number of tiles per dimension (last one possibly partial).
    /// \param[in] n system dimension
    /// \return ceil(n / tile_size)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr int
    num_tiles(const int n) noexcept {
        return (n + tile_size - 1) / tile_size;
    }

    /// \brief Whether a matrix of n unknowns is a single tile. It is then
    /// eliminated in place under both row interchanges (the one_tile_
    /// routines), with the operations of the single-tile kernel of
    /// TiledLUppSolverStatic. The dispatch is warp-uniform on GPU: n is the
    /// same for every lane. The functions that test it carry
    /// TDLS_NO_ICF: the code they run for a single tile is the same
    /// whatever the tile size.
    /// \param[in] n system dimension
    /// \return n <= tile_size
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    one_tile(const int n) noexcept {
        return n <= tile_size;
    }

    /// \brief Extent of the tile starting at row/column t0: tile_size, or
    /// less for the last tile.
    /// \param[in] t0 first global row/column of the tile
    /// \param[in] n  system dimension
    /// \return min(tile_size, n - t0)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr int
    tile_size_at(const int t0, const int n) noexcept {
        return (n - t0 < tile_size) ? (n - t0) : tile_size;
    }

    /* =====================================================================
       Register-tile micro-kernels, runtime extents. A tile is a
       tile_size x tile_size array with row stride tile_size; the runtime
       extents bound the active part.
       ===================================================================== */

    /// \brief Row swap k <-> r inside the tile (direct, first ke columns).
    /// \param[in,out] t  register tile
    /// \param[in]     k  destination row (elimination column)
    /// \param[in]     r  source row to swap in
    /// \param[in]     ke active extent of the tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ops_swap_rows(T* TDLS_RESTRICT t, const int k, const int r, const int ke) noexcept {
        for (int j = 0; j < ke; ++j) {
            const T tmp          = t[k * tile_size + j];
            t[k * tile_size + j] = t[r * tile_size + j];
            t[r * tile_size + j] = tmp;
        }
    }

    /// \brief Gaussian elimination of column k inside the diagonal tile.
    ///
    /// Scales the sub-column by 1/pivot and updates the trailing block.
    /// The RECIPROCAL of the pivot is stored at the diagonal slot: every
    /// downstream consumer multiplies instead of dividing.
    /// \param[in,out] t  register tile
    /// \param[in]     k  column to eliminate
    /// \param[in]     re active row extent of the tile
    /// \param[in]     ce active column extent of the tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ops_eliminate_column(T* TDLS_RESTRICT t, const int k, const int re, const int ce) noexcept {
        const T inv_pivot    = T(1) / t[k * tile_size + k];
        t[k * tile_size + k] = inv_pivot;
        for (int i = k + 1; i < re; ++i) {
            t[i * tile_size + k] *= inv_pivot;
            for (int j = k + 1; j < ce; ++j)
                TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, t[i * tile_size + j],
                                             t[i * tile_size + k], t[k * tile_size + j]);
        }
    }

    /// \brief B := L^-1 B, with L the unit lower part of the factored
    /// diagonal tile. L is kd x kd, B is kd x ce.
    /// \param[in]     lu factored diagonal tile (L\\U)
    /// \param[in,out] B  updated register tile
    /// \param[in]     kd extent of the factored diagonal tile
    /// \param[in]     ce column extent of B
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ops_trsm_left_unit(const T* TDLS_RESTRICT lu, T* TDLS_RESTRICT B, const int kd,
                       const int ce) noexcept {
        for (int k = 0; k < kd; ++k) {
            for (int i = k + 1; i < kd; ++i) {
                const T L_ik = lu[i * tile_size + k];
                for (int j = 0; j < ce; ++j)
                    B[i * tile_size + j] -= L_ik * B[k * tile_size + j];
            }
        }
    }

    /// \brief B := B U^-1, with U the upper part of the factored diagonal
    /// tile. U is kd x kd, B is re x kd.
    ///
    /// The diagonal of `lu` already holds the pivot reciprocals: no
    /// divisions here.
    /// \param[in]     lu factored diagonal tile (L\\U, reciprocal diagonal)
    /// \param[in,out] B  updated register tile
    /// \param[in]     kd extent of the factored diagonal tile
    /// \param[in]     re row extent of B
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ops_trsm_right(const T* TDLS_RESTRICT lu, T* TDLS_RESTRICT B, const int kd,
                   const int re) noexcept {
        for (int k = 0; k < kd; ++k) {
            const T U_kk_inv = lu[k * tile_size + k];
            for (int i = 0; i < re; ++i)
                B[i * tile_size + k] *= U_kk_inv;
            for (int j = k + 1; j < kd; ++j) {
                const T U_kj = lu[k * tile_size + j];
                for (int i = 0; i < re; ++i)
                    TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, B[i * tile_size + j],
                                                 B[i * tile_size + k], U_kj);
            }
        }
    }

    /// \brief Ct -= At*Bt with per-element dot-product accumulation.
    /// At is re x kd, Bt is kd x ce, Ct is re x ce.
    /// \param[in,out] Ct accumulator tile
    /// \param[in]     At left factor tile
    /// \param[in]     Bt right factor tile
    /// \param[in]     re row extent of Ct and At
    /// \param[in]     ce column extent of Ct and Bt
    /// \param[in]     kd inner extent (columns of At, rows of Bt)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ops_gemm_sub(T* TDLS_RESTRICT Ct, const T* TDLS_RESTRICT At, const T* TDLS_RESTRICT Bt,
                 const int re, const int ce, const int kd) noexcept {
        for (int i = 0; i < re; ++i) {
            for (int j = 0; j < ce; ++j) {
                T sum = T(0);
                for (int k = 0; k < kd; ++k)
                    TDLS_DETAIL_ADD_PRODUCT(single_rounding, sum, At[i * tile_size + k],
                                            Bt[k * tile_size + j]);
                Ct[i * tile_size + j] -= sum;
            }
        }
    }

    /* =====================================================================
       Remote <-> register tile movement, runtime extents.
       ===================================================================== */

    /// \brief Load a re x ce tile through a cached physical-row segment.
    /// \param[in]  n        system dimension
    /// \param[in]  A        matrix (caller-pre-offset)
    /// \param[in]  A_stride element stride of A
    /// \param[in]  prow     physical rows of the tile
    /// \param[in]  col0     first global column of the tile
    /// \param[out] t        destination register tile
    /// \param[in]  re       tile row extent
    /// \param[in]  ce       tile column extent
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    load_tile(const int n, const T* TDLS_RESTRICT A, const int A_stride,
              const int* TDLS_RESTRICT prow, const int col0, T* TDLS_RESTRICT t, const int re,
              const int ce) noexcept {
        for (int i = 0; i < re; ++i) {
            for (int j = 0; j < ce; ++j)
                t[i * tile_size + j] = TDLS_LUPP_DYN_A(prow[i], col0 + j);
        }
    }

    /// \brief Store a re x ce tile through a cached physical-row segment.
    /// \param[in]     n        system dimension
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A
    /// \param[in]     prow     physical rows of the tile
    /// \param[in]     col0     first global column of the tile
    /// \param[in]     t        source register tile
    /// \param[in]     re       tile row extent
    /// \param[in]     ce       tile column extent
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    store_tile(const int n, T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT prow,
               const int col0, const T* TDLS_RESTRICT t, const int re, const int ce) noexcept {
        for (int i = 0; i < re; ++i) {
            for (int j = 0; j < ce; ++j)
                TDLS_LUPP_DYN_A(prow[i], col0 + j) = t[i * tile_size + j];
        }
    }

    /// \brief Load a re x ce tile, reading the permutation inline (one
    /// read per row).
    /// \param[in]  n          system dimension
    /// \param[in]  A          matrix (caller-pre-offset)
    /// \param[in]  A_stride   element stride of A
    /// \param[in]  piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]  piv_stride element stride of piv
    /// \param[in]  row0       first global (logical) row of the tile
    /// \param[in]  col0       first global column of the tile
    /// \param[out] t          destination register tile
    /// \param[in]  re         tile row extent
    /// \param[in]  ce         tile column extent
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    load_tile_piv(const int n, const T* TDLS_RESTRICT A, const int A_stride,
                  const int* TDLS_RESTRICT piv, const int piv_stride, const int row0,
                  const int col0, T* TDLS_RESTRICT t, const int re, const int ce) noexcept {
        for (int i = 0; i < re; ++i) {
            const int phys = TDLS_LUPP_DYN_ROW(row0 + i);
            for (int j = 0; j < ce; ++j)
                t[i * tile_size + j] = TDLS_LUPP_DYN_A(phys, col0 + j);
        }
    }

    /// \brief Store a re x ce tile, reading the permutation inline (one
    /// read per row).
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     row0       first global (logical) row of the tile
    /// \param[in]     col0       first global column of the tile
    /// \param[in]     t          source register tile
    /// \param[in]     re         tile row extent
    /// \param[in]     ce         tile column extent
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    store_tile_piv(const int n, T* TDLS_RESTRICT A, const int A_stride,
                   const int* TDLS_RESTRICT piv, const int piv_stride, const int row0,
                   const int col0, const T* TDLS_RESTRICT t, const int re, const int ce) noexcept {
        for (int i = 0; i < re; ++i) {
            const int phys = TDLS_LUPP_DYN_ROW(row0 + i);
            for (int j = 0; j < ce; ++j)
                TDLS_LUPP_DYN_A(phys, col0 + j) = t[i * tile_size + j];
        }
    }

    /// \brief Triangular variant of the diagonal-tile load for the forward
    /// substitution (the backward one under the column-major layout): only
    /// the strict lower triangle of L\\U is read.
    /// \param[in]  n          system dimension
    /// \param[in]  A          matrix (caller-pre-offset)
    /// \param[in]  A_stride   element stride of A
    /// \param[in]  piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]  piv_stride element stride of piv
    /// \param[in]  row0       first global (logical) row of the tile
    /// \param[in]  col0       first global column of the tile
    /// \param[out] t          destination register tile
    /// \param[in]  re         tile extent
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    load_tile_piv_lower(const int n, const T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride, const int row0,
                        const int col0, T* TDLS_RESTRICT t, const int re) noexcept {
        for (int i = 1; i < re; ++i) {
            const int phys = TDLS_LUPP_DYN_ROW(row0 + i);
            for (int j = 0; j < i; ++j)
                t[i * tile_size + j] = TDLS_LUPP_DYN_A(phys, col0 + j);
        }
    }

    /// \brief Triangular variant of the diagonal-tile load for the
    /// backward substitution (the forward one under the column-major
    /// layout): only the upper triangle including the diagonal is read.
    /// \param[in]  n          system dimension
    /// \param[in]  A          matrix (caller-pre-offset)
    /// \param[in]  A_stride   element stride of A
    /// \param[in]  piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]  piv_stride element stride of piv
    /// \param[in]  row0       first global (logical) row of the tile
    /// \param[in]  col0       first global column of the tile
    /// \param[out] t          destination register tile
    /// \param[in]  re         tile extent
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    load_tile_piv_upper(const int n, const T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride, const int row0,
                        const int col0, T* TDLS_RESTRICT t, const int re) noexcept {
        for (int i = 0; i < re; ++i) {
            const int phys = TDLS_LUPP_DYN_ROW(row0 + i);
            for (int j = i; j < re; ++j)
                t[i * tile_size + j] = TDLS_LUPP_DYN_A(phys, col0 + j);
        }
    }

    /// \brief Exchanges rows j and r of the stored matrix over its n columns
    /// (physical row interchanges of the tiled elimination).
    /// \param[in]     n        system dimension
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A
    /// \param[in]     j        first row
    /// \param[in]     r        second row
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    physical_interchange_rows(const int n, T* TDLS_RESTRICT A, const int A_stride, const int j,
                              const int r) noexcept {
        for (int c = 0; c < n; ++c) {
            const T t             = TDLS_LUPP_DYN_A(j, c);
            TDLS_LUPP_DYN_A(j, c) = TDLS_LUPP_DYN_A(r, c);
            TDLS_LUPP_DYN_A(r, c) = t;
        }
    }

    /* =====================================================================
       Diagonal-tile factorization and search of its pivots. Same
       algorithm as the static TiledLUpp solver, runtime column/extent parameters,
       direct (unpredicated) fused-RHS swap.
       ===================================================================== */

    /// \brief Elimination of column c of the diagonal tile in one row under
    /// it, in the stored matrix (PivotSearchPolicy::InColumnImmediate): the
    /// row receives its multiplier in column c and the update of the columns
    /// after it, up to the last one of the tile.
    /// \param[in]     n        system dimension
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A
    /// \param[in]     phys     physical row
    /// \param[in]     k0       first global column of the tile
    /// \param[in]     tile     diagonal tile, factored up to column c
    /// \param[in]     c        tile column to eliminate
    /// \param[in]     ke       extent of the diagonal tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    eliminate_row_below(const int n, T* TDLS_RESTRICT A, const int A_stride, const int phys,
                        const int k0, const T* TDLS_RESTRICT tile, const int c,
                        const int ke) noexcept {
        const T l = TDLS_LUPP_DYN_A(phys, k0 + c) * tile[c * tile_size + c]; // diag holds 1/pivot
        TDLS_LUPP_DYN_A(phys, k0 + c) = l;
        for (int j = c + 1; j < ke; ++j)
            TDLS_LUPP_DYN_A(phys, k0 + j) -= l * tile[c * tile_size + j];
    }

    /// \brief One column step of the diagonal-tile factorization: pivot
    /// search (in the tile, then under it as Config.pivot_search asks),
    /// permutation update, row swap or cross-tile pull, column elimination.
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs apply the pivot swaps to the fused RHS y
    ///         (row-major layout; the column-major one swaps nothing)
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     k0         first global row/column of the tile
    /// \param[in,out] tile       register-resident diagonal tile
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in]     c          tile column to factor
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    /// \return false when the matrix is singular at this column.
    template<bool oot_diagnostics, bool fuse_rhs>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    factor_diag_column(const int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                       const int piv_stride, const int k0, T* TDLS_RESTRICT tile, int& oot_count,
                       const int c, const int ke, T* TDLS_RESTRICT y,
                       const int rhs_stride) noexcept {

        const int gc = k0 + c; // global column

        // In-tile pivot search (rows c..ke of the register tile)
        int best_r = c;
        T best     = detail::abs(tile[c * tile_size + c]);
        for (int r = c + 1; r < ke; ++r) {
            const T v = detail::abs(tile[r * tile_size + c]);
            if (v > best) {
                best   = v;
                best_r = r;
            }
        }

        // Threshold pivoting inside the tile: the row in place keeps the
        // pivot when it reaches both relative_pivot_threshold times the
        // best in-tile candidate and kept_pivot_floor. The out-of-tile
        // recovery below keeps its own absolute trigger. A search of the
        // whole column decides after it, but for the trailing tile, which
        // has no rows below. A threshold of 1 compiles the test out: the
        // best in-tile candidate wins.
        if constexpr (relative_pivot_threshold < T(1)) {
            const T in_place = detail::abs(tile[c * tile_size + c]);
            if ((in_tile || ke < tile_size) && in_place >= relative_pivot_threshold * best &&
                in_place >= kept_pivot_floor)
                best_r = c;
        }

        int piv_row; // winning global (logical) row

        if (in_tile && best >= oot_pivot_threshold) {
            piv_row = k0 + best_r;
        } else if (ke < tile_size) {
            // Trailing tile: no rows below to recover from. Diagnostic
            // order: singularity verdict first, then count the weak pivot
            // (full tiles count before the verdict). The verdict asks the
            // pivot to reach the floor, which a NaN never does.
            if (!(best >= singular_floor)) return false;
            if constexpr (in_tile && oot_diagnostics) ++oot_count;
            piv_row = k0 + best_r;
        } else {
            // Search below the tile: scan the rows and evaluate each
            // candidate as if it had received the eliminations it is
            // missing, keeping the best (or, in an out-of-tile recovery
            // with Config.oot_first_acceptable, the first to reach the
            // threshold).
            if constexpr (in_tile && oot_diagnostics) ++oot_count;
            T gbest       = best;
            int gbest_row = k0 + best_r;

            for (int row = k0 + ke; row < n; ++row) {
                const int phys = TDLS_LUPP_DYN_ROW(row);

                if constexpr (immediate)
                    if (c > 0) eliminate_row_below(n, A, A_stride, phys, k0, tile, c - 1, ke);

                T corrected = TDLS_LUPP_DYN_A(phys, gc);
                if constexpr (!immediate) {
                    if constexpr (schedule == Schedule::LeftLooking && in_tile) {
                        for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                            for (int p = 0; p < tile_size; ++p)
                                corrected -= TDLS_LUPP_DYN_A(phys, bj0 + p) *
                                             TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(bj0 + p), gc);
                    } else if constexpr (schedule == Schedule::LeftLooking) {
                        ll_correct_tile(n, A, A_stride, piv, piv_stride, row, gc, k0, &corrected, 1,
                                        1);
                    }

                    if (c > 0) {
                        T L_row[tile_size];
                        for (int t = 0; t < c; ++t) {
                            T a_t = TDLS_LUPP_DYN_A(phys, k0 + t);
                            if constexpr (schedule == Schedule::LeftLooking && in_tile) {
                                for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                                    for (int p = 0; p < tile_size; ++p)
                                        a_t -= TDLS_LUPP_DYN_A(phys, bj0 + p) *
                                               TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(bj0 + p), k0 + t);
                            } else if constexpr (schedule == Schedule::LeftLooking) {
                                ll_correct_tile(n, A, A_stride, piv, piv_stride, row, k0 + t, k0,
                                                &a_t, 1, 1);
                            }
                            for (int p = 0; p < t; ++p)
                                TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, a_t, L_row[p],
                                                             tile[p * tile_size + t]);
                            L_row[t] = a_t * tile[t * tile_size + t]; // diag holds 1/pivot
                            TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, corrected, L_row[t],
                                                         tile[t * tile_size + c]);
                        }
                    }
                }

                const T v = detail::abs(corrected);
                if (v > gbest) {
                    gbest     = v;
                    gbest_row = row;
                }

                // First-acceptable out-of-tile pivot: a candidate that
                // reaches the threshold already beats the sub-threshold
                // in-tile pivot, so stop scanning.
                if constexpr (in_tile && Config.oot_first_acceptable)
                    if (v >= oot_pivot_threshold) break;
            }

            // The pivot must reach the floor, which a NaN never does.
            if (!(gbest >= singular_floor)) return false;
            piv_row = gbest_row;

            // Threshold pivoting over the whole column: the row in place,
            // then the best row of the tile, takes the pivot when it
            // reaches both relative_pivot_threshold times the largest
            // candidate and kept_pivot_floor.
            if constexpr (!in_tile && relative_pivot_threshold < T(1)) {
                const T in_place = detail::abs(tile[c * tile_size + c]);
                const T bound    = relative_pivot_threshold * gbest;
                if (in_place >= bound && in_place >= kept_pivot_floor)
                    piv_row = gc;
                else if (best >= bound && best >= kept_pivot_floor)
                    piv_row = k0 + best_r;
            }
            if constexpr (!in_tile && oot_diagnostics)
                if (piv_row >= k0 + ke) ++oot_count;
        }

        {
            if constexpr (physical) {
                // The interchange is recorded and the two rows are exchanged
                // in the stored matrix, over all its columns, those of this
                // tile included (see TiledLUppSolverStatic).
                TDLS_LUPP_DYN_PIV(gc) = piv_row;
                if (piv_row != gc) physical_interchange_rows(n, A, A_stride, gc, piv_row);
            } else {
                // Swap the permutation entries unconditionally (self-swap is
                // a bitwise no-op, and the branch would diverge on GPU).
                const int tmp              = TDLS_LUPP_DYN_PIV(gc);
                TDLS_LUPP_DYN_PIV(gc)      = TDLS_LUPP_DYN_PIV(piv_row);
                TDLS_LUPP_DYN_PIV(piv_row) = tmp;
            }

            if constexpr (fuse_rhs && !transposed) {
                // The fused RHS follows the rows through pivoting (row-major
                // layout; under the column-major one y is indexed by the
                // columns of S, which pivoting never moves).
                const T ty               = TDLS_LUPP_DYN_Y(gc);
                TDLS_LUPP_DYN_Y(gc)      = TDLS_LUPP_DYN_Y(piv_row);
                TDLS_LUPP_DYN_Y(piv_row) = ty;
            }

            if (piv_row < k0 + ke) {
                ops_swap_rows(tile, c, piv_row - k0, ke);
            } else if constexpr (immediate) {
                // Cross-tile swap of two rows that received the same
                // eliminations: the new row enters the tile, and the stored
                // matrix takes the one it replaces, multipliers included.
                const int entering = TDLS_LUPP_DYN_ROW(gc);
                const int leaving  = TDLS_LUPP_DYN_ROW(piv_row);
                for (int j = 0; j < ke; ++j) {
                    const T t                        = tile[c * tile_size + j];
                    tile[c * tile_size + j]          = TDLS_LUPP_DYN_A(entering, k0 + j);
                    TDLS_LUPP_DYN_A(leaving, k0 + j) = t;
                }
            } else {
                // Cross-tile swap: pull the new row into the tile and
                // replay everything it missed: prior tiles (LL), then
                // the current tile's factored columns, on the FULL row.
                const int phys = TDLS_LUPP_DYN_ROW(gc);
                for (int j = 0; j < ke; ++j) {
                    tile[c * tile_size + j] = TDLS_LUPP_DYN_A(phys, k0 + j);
                    if constexpr (schedule == Schedule::LeftLooking && in_tile) {
                        for (int bj0 = 0; bj0 < k0; bj0 += tile_size)
                            for (int p = 0; p < tile_size; ++p)
                                tile[c * tile_size + j] -=
                                    TDLS_LUPP_DYN_A(phys, bj0 + p) *
                                    TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(bj0 + p), k0 + j);
                    }
                }
                if constexpr (schedule == Schedule::LeftLooking && !in_tile)
                    ll_correct_tile(n, A, A_stride, piv, piv_stride, gc, k0, k0,
                                    &tile[c * tile_size], 1, ke);

                if (c > 0) {
                    T L_row[tile_size];
                    for (int t = 0; t < c; ++t) {
                        T a_t = tile[c * tile_size + t];
                        for (int p = 0; p < t; ++p)
                            TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, a_t, L_row[p],
                                                         tile[p * tile_size + t]);
                        L_row[t] = a_t * tile[t * tile_size + t]; // diag holds 1/pivot
                        tile[c * tile_size + t] = L_row[t];
                    }
                    for (int j = c; j < ke; ++j) {
                        for (int t = 0; t < c; ++t)
                            TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, tile[c * tile_size + j],
                                                         L_row[t], tile[t * tile_size + j]);
                    }
                }

                // The compiler may have evaluated the candidate otherwise:
                // the pivot itself must reach the floor.
                if constexpr (!in_tile)
                    if (!(detail::abs(tile[c * tile_size + c]) >= singular_floor)) return false;
            }
        }

        ops_eliminate_column(tile, c, ke, ke);
        return true;
    }

    /// \brief Factor the ke x ke diagonal tile in registers, its pivots
    /// searched as Config.pivot_search asks (drives the per-column loop of
    /// factor_diag_column).
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs apply the pivot swaps to the fused RHS y
    ///         (row-major layout; the column-major one swaps nothing)
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     k0         first global row/column of the tile
    /// \param[in,out] tile       register-resident diagonal tile, loaded
    ///                (and, LL: prior-corrected) by the caller
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    /// \return false on a singular matrix.
    template<bool oot_diagnostics, bool fuse_rhs>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    factor_diag_tile(const int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                     const int piv_stride, const int k0, T* TDLS_RESTRICT tile, int& oot_count,
                     const int ke, T* TDLS_RESTRICT y = nullptr,
                     const int rhs_stride = 1) noexcept {
        for (int c = 0; c < ke; ++c) {
            if (!factor_diag_column<oot_diagnostics, fuse_rhs>(
                    n, A, A_stride, piv, piv_stride, k0, tile, oot_count, c, ke, y, rhs_stride))
                return false;
        }
        // No search follows the last column of the tile
        if constexpr (immediate) {
            for (int row = k0 + ke; row < n; ++row)
                eliminate_row_below(n, A, A_stride, TDLS_LUPP_DYN_ROW(row), k0, tile, ke - 1, ke);
        }
        return true;
    }

    /* =====================================================================
       RIGHT-LOOKING schedule.
       ===================================================================== */

    /// \brief RL: one row-panel tile update, Akj := L^-1 Akj.
    /// \param[in]     n        system dimension
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A
    /// \param[in]     pk       physical rows of the diagonal block row
    /// \param[in]     tile     factored diagonal tile
    /// \param[in]     j0       first global column of the updated tile
    /// \param[in]     ke       extent of the factored diagonal tile
    /// \param[in]     je       column extent of the updated tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    rl_trsm_right_one(const int n, T* TDLS_RESTRICT A, const int A_stride,
                      const int* TDLS_RESTRICT pk, const T* TDLS_RESTRICT tile, const int j0,
                      const int ke, const int je) noexcept {
        T Akj[tile_size * tile_size];
        load_tile(n, A, A_stride, pk, j0, Akj, ke, je);
        ops_trsm_left_unit(tile, Akj, ke, je);
        store_tile(n, A, A_stride, pk, j0, Akj, ke, je);
    }

    /// \brief RL, column-major layout, solve_inplace: rl_trsm_right_one,
    /// then the fused U^T forward push. Akj is then the final U(k,j)
    /// tile: the solved z_k segment is pushed into the y_j segment while
    /// the tile sits in registers.
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     pk         physical rows of the diagonal block row
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     j0         first global column of the updated tile
    /// \param[in]     ke         extent of the factored diagonal tile
    /// \param[in]     je         column extent of the updated tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in,out] y          fused right-hand side
    /// \param[in]     rhs_stride element stride of y
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    rl_trsm_right_push_one(const int n, T* TDLS_RESTRICT A, const int A_stride,
                           const int* TDLS_RESTRICT pk, const T* TDLS_RESTRICT tile, const int j0,
                           const int ke, const int je, const int k0, T* TDLS_RESTRICT y,
                           const int rhs_stride) noexcept {
        T Akj[tile_size * tile_size];
        load_tile(n, A, A_stride, pk, j0, Akj, ke, je);
        ops_trsm_left_unit(tile, Akj, ke, je);
        store_tile(n, A, A_stride, pk, j0, Akj, ke, je);
        transposed_push_one(Akj, y, rhs_stride, 0, 1, k0, j0, ke, je);
    }

    /// \brief RL: one Schur-complement tile update, Aij -= Aik * Akj,
    /// streaming the factored Akj row by row from remote memory.
    /// \param[in]     n        system dimension
    /// \param[in,out] A        matrix (caller-pre-offset)
    /// \param[in]     A_stride element stride of A
    /// \param[in]     pk       physical rows of the factored block row
    /// \param[in]     pi       physical rows of the updated block row
    /// \param[in]     Aik      register L panel of the updated block row
    /// \param[in]     j0       first global column of the updated tile
    /// \param[in]     ke       inner extent (current step)
    /// \param[in]     ie       row extent of the updated tile
    /// \param[in]     je       column extent of the updated tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    rl_schur_one(const int n, T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT pk,
                 const int* TDLS_RESTRICT pi, const T* TDLS_RESTRICT Aik, const int j0,
                 const int ke, const int ie, const int je) noexcept {
        T Aij[tile_size * tile_size];
        load_tile(n, A, A_stride, pi, j0, Aij, ie, je);

        for (int p = 0; p < ke; ++p) {
            T Akj_row[tile_size];
            for (int j = 0; j < je; ++j)
                Akj_row[j] = TDLS_LUPP_DYN_A(pk[p], j0 + j);
            for (int i = 0; i < ie; ++i) {
                const T L_ip = Aik[i * tile_size + p];
                for (int j = 0; j < je; ++j)
                    Aij[i * tile_size + j] -= L_ip * Akj_row[j];
            }
        }

        store_tile(n, A, A_stride, pi, j0, Aij, ie, je);
    }

    /// \brief RL: TRSM down + Schur sweep of one row block below the
    /// diagonal, with the optional fused forward-substitution push. Under
    /// PivotSearchPolicy::InColumnImmediate the block holds its L panel
    /// already.
    /// \tparam fuse_rhs push the fused RHS y along (solve_inplace)
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     pk         physical rows of the diagonal tile
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k          step index (k0 = k*tile_size)
    /// \param[in]     i0         first global row of the updated block row
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in]     ie         row extent of the updated block row
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    template<bool fuse_rhs>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    rl_update_row_one(const int n, T* TDLS_RESTRICT A, const int A_stride,
                      const int* TDLS_RESTRICT piv, const int piv_stride,
                      const int* TDLS_RESTRICT pk, const T* TDLS_RESTRICT tile, const int k,
                      const int i0, const int ke, const int ie, T* TDLS_RESTRICT y = nullptr,
                      const int rhs_stride = 1) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);

        int pi[tile_size];
        for (int i = 0; i < ie; ++i)
            pi[i] = TDLS_LUPP_DYN_ROW(i0 + i);

        // TRSM down: Aik := Aik * U^-1
        T Aik[tile_size * tile_size];
        load_tile(n, A, A_stride, pi, k0, Aik, ie, ke);
        if constexpr (!immediate) {
            ops_trsm_right(tile, Aik, ke, ie);
            store_tile(n, A, A_stride, pi, k0, Aik, ie, ke);
        }

        // Fused forward substitution: push the solved y_k segment into
        // this row block while its L panel sits in registers (row-major
        // layout; the column-major one pushes from the U row panel).
        if constexpr (fuse_rhs && !transposed) {
            for (int r = 0; r < ie; ++r) {
                T sum = T(0);
                for (int j = 0; j < ke; ++j)
                    sum += Aik[r * tile_size + j] * TDLS_LUPP_DYN_Y(k0 + j);
                TDLS_LUPP_DYN_Y(i0 + r) -= sum;
            }
        }

        // Schur sweep over the trailing columns
        for (int tj = k + 1; tj < nt; ++tj)
            rl_schur_one(n, A, A_stride, pk, pi, Aik, tj * tile_size, ke, ie,
                         tile_size_at(tj * tile_size, n));
    }

    /// \brief RL: one full factorization step (diagonal tile + trailing
    /// updates).
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs apply the step to the fused RHS y (solve_inplace)
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     k          step index (k0 = k*tile_size)
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    /// \return false on a singular matrix.
    template<bool oot_diagnostics, bool fuse_rhs>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    rl_step(const int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
            const int piv_stride, const int k, int& oot_count, T* TDLS_RESTRICT y = nullptr,
            const int rhs_stride = 1) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);
        const int ke = tile_size_at(k0, n);

        T tile[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, k0, k0, tile, ke, ke);

        if (!factor_diag_tile<oot_diagnostics, fuse_rhs>(n, A, A_stride, piv, piv_stride, k0, tile,
                                                         oot_count, ke, y, rhs_stride))
            return false;

        // Physical rows of the tile after the swaps of this step
        int pk[tile_size];
        for (int i = 0; i < ke; ++i)
            pk[i] = TDLS_LUPP_DYN_ROW(k0 + i);

        store_tile(n, A, A_stride, pk, k0, tile, ke, ke);

        // Fused forward substitution: this tile's y segment is final from
        // here on: solve it while the tile is in registers, unit-lower
        // (row-major layout) or with U^T (column-major layout).
        if constexpr (fuse_rhs && transposed) {
            transposed_solve_tile_upper(tile, y, rhs_stride, 0, 1, k0, ke);
        } else if constexpr (fuse_rhs) {
            for (int kk = 0; kk < ke; ++kk) {
                for (int i = kk + 1; i < ke; ++i)
                    TDLS_LUPP_DYN_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_DYN_Y(k0 + kk);
            }
        }

        // TRSM right over the row panel; under the column-major layout,
        // solve_inplace pushes the solved z_k segment along
        for (int tj = k + 1; tj < nt; ++tj) {
            if constexpr (fuse_rhs && transposed)
                rl_trsm_right_push_one(n, A, A_stride, pk, tile, tj * tile_size, ke,
                                       tile_size_at(tj * tile_size, n), k0, y, rhs_stride);
            else
                rl_trsm_right_one(n, A, A_stride, pk, tile, tj * tile_size, ke,
                                  tile_size_at(tj * tile_size, n));
        }

        // TRSM down + Schur over the rows below
        for (int ti = k + 1; ti < nt; ++ti)
            rl_update_row_one<fuse_rhs>(n, A, A_stride, piv, piv_stride, pk, tile, k,
                                        ti * tile_size, ke, tile_size_at(ti * tile_size, n), y,
                                        rhs_stride);
        return true;
    }

    /* =====================================================================
       LEFT-LOOKING schedule.
       ===================================================================== */

    /// \brief LL: t (re x ce, rows row0.., cols col0..) -= sum over prior
    /// tiles bj < k0/tile_size of L(row0.., bj) * U(bj, col0..). All prior tiles
    /// are full.
    /// \param[in]     n          system dimension
    /// \param[in]     A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     row0       first global row of the corrected tile
    /// \param[in]     col0       first global column of the corrected tile
    /// \param[in]     k0         first row/column of the current step
    /// \param[in,out] t          register tile being corrected
    /// \param[in]     re         row extent of the corrected tile
    /// \param[in]     ce         column extent of the corrected tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ll_correct_tile(const int n, const T* TDLS_RESTRICT A, const int A_stride,
                    const int* TDLS_RESTRICT piv, const int piv_stride, const int row0,
                    const int col0, const int k0, T* TDLS_RESTRICT t, const int re,
                    const int ce) noexcept {
        for (int bj0 = 0; bj0 < k0; bj0 += tile_size) {
            T Lt[tile_size * tile_size];
            load_tile_piv(n, A, A_stride, piv, piv_stride, row0, bj0, Lt, re, tile_size);
            T Ut[tile_size * tile_size];
            load_tile_piv(n, A, A_stride, piv, piv_stride, bj0, col0, Ut, tile_size, ce);
            ops_gemm_sub(t, Lt, Ut, re, ce, tile_size);
        }
    }

    /// \brief LL: correct one L-panel tile below the diagonal in the stored
    /// matrix, before the diagonal tile is factored
    /// (PivotSearchPolicy::InColumnImmediate).
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     i0         first global row of the updated tile
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in]     ie         row extent of the updated tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ll_correct_below_one(const int n, T* TDLS_RESTRICT A, const int A_stride,
                         const int* TDLS_RESTRICT piv, const int piv_stride, const int k0,
                         const int i0, const int ke, const int ie) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, i0, k0, B, ie, ke);
        ll_correct_tile(n, A, A_stride, piv, piv_stride, i0, k0, k0, B, ie, ke);
        store_tile_piv(n, A, A_stride, piv, piv_stride, i0, k0, B, ie, ke);
    }

    /// \brief LL: correct + TRSM one L-panel tile below the diagonal, with
    /// the optional fused forward-substitution push. Under
    /// PivotSearchPolicy::InColumnImmediate the matrix holds that tile
    /// already: the push alone is left.
    /// \tparam fuse_rhs push the fused RHS y along (solve_inplace)
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     i0         first global row of the updated tile
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in]     ie         row extent of the updated tile
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    template<bool fuse_rhs>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void ll_update_below_one(
        const int n, T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
        const int piv_stride, const T* TDLS_RESTRICT tile, const int k0, const int i0, const int ke,
        const int ie, T* TDLS_RESTRICT y = nullptr, const int rhs_stride = 1) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, i0, k0, B, ie, ke);
        if constexpr (!immediate) {
            ll_correct_tile(n, A, A_stride, piv, piv_stride, i0, k0, k0, B, ie, ke);
            ops_trsm_right(tile, B, ke, ie);
            store_tile_piv(n, A, A_stride, piv, piv_stride, i0, k0, B, ie, ke);
        }

        // Fused forward substitution: B is the final L(i,k) panel, so push
        // the solved y_k segment into this row block (row-major layout; the
        // column-major one pushes from the U row panel).
        if constexpr (fuse_rhs && !transposed) {
            for (int r = 0; r < ie; ++r) {
                T sum = T(0);
                for (int j = 0; j < ke; ++j)
                    sum += B[r * tile_size + j] * TDLS_LUPP_DYN_Y(k0 + j);
                TDLS_LUPP_DYN_Y(i0 + r) -= sum;
            }
        }
    }

    /// \brief LL: correct + TRSM one U-panel tile right of the diagonal.
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     j0         first global column of the updated tile
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in]     je         column extent of the updated tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ll_update_right_one(const int n, T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride,
                        const T* TDLS_RESTRICT tile, const int k0, const int j0, const int ke,
                        const int je) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, k0, j0, B, ke, je);
        ll_correct_tile(n, A, A_stride, piv, piv_stride, k0, j0, k0, B, ke, je);
        ops_trsm_left_unit(tile, B, ke, je);
        store_tile_piv(n, A, A_stride, piv, piv_stride, k0, j0, B, ke, je);
    }

    /// \brief LL, column-major layout, solve_inplace: ll_update_right_one,
    /// then the fused U^T forward push. B is then the final U(k,j) tile:
    /// the solved z_k segment is pushed into the y_j segment while the
    /// tile sits in registers.
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     tile       factored diagonal tile
    /// \param[in]     k0         first global row/column of the step
    /// \param[in]     j0         first global column of the updated tile
    /// \param[in]     ke         extent of the diagonal tile
    /// \param[in]     je         column extent of the updated tile
    /// \param[in,out] y          fused right-hand side
    /// \param[in]     rhs_stride element stride of y
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    ll_update_right_push_one(const int n, T* TDLS_RESTRICT A, const int A_stride,
                             const int* TDLS_RESTRICT piv, const int piv_stride,
                             const T* TDLS_RESTRICT tile, const int k0, const int j0, const int ke,
                             const int je, T* TDLS_RESTRICT y, const int rhs_stride) noexcept {
        T B[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, k0, j0, B, ke, je);
        ll_correct_tile(n, A, A_stride, piv, piv_stride, k0, j0, k0, B, ke, je);
        ops_trsm_left_unit(tile, B, ke, je);
        store_tile_piv(n, A, A_stride, piv, piv_stride, k0, j0, B, ke, je);
        transposed_push_one(B, y, rhs_stride, 0, 1, k0, j0, ke, je);
    }

    /// \brief LL: one full factorization step (correct + factor the
    /// diagonal tile, then its L and U panels).
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs apply the step to the fused RHS y (solve_inplace)
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[in,out] piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     k          step index (k0 = k*tile_size)
    /// \param[in,out] oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    /// \return false on a singular matrix.
    template<bool oot_diagnostics, bool fuse_rhs>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    ll_step(const int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
            const int piv_stride, const int k, int& oot_count, T* TDLS_RESTRICT y = nullptr,
            const int rhs_stride = 1) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);
        const int ke = tile_size_at(k0, n);

        T tile[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, k0, k0, tile, ke, ke);
        ll_correct_tile(n, A, A_stride, piv, piv_stride, k0, k0, k0, tile, ke, ke);

        // The rows below take part in the factorization of the tile
        if constexpr (immediate) {
            for (int ti = k + 1; ti < nt; ++ti)
                ll_correct_below_one(n, A, A_stride, piv, piv_stride, k0, ti * tile_size, ke,
                                     tile_size_at(ti * tile_size, n));
        }

        if (!factor_diag_tile<oot_diagnostics, fuse_rhs>(n, A, A_stride, piv, piv_stride, k0, tile,
                                                         oot_count, ke, y, rhs_stride))
            return false;

        store_tile_piv(n, A, A_stride, piv, piv_stride, k0, k0, tile, ke, ke);

        // Fused forward substitution: this tile's y segment is final from
        // here on: solve it while the tile is in registers, unit-lower
        // (row-major layout) or with U^T (column-major layout).
        if constexpr (fuse_rhs && transposed) {
            transposed_solve_tile_upper(tile, y, rhs_stride, 0, 1, k0, ke);
        } else if constexpr (fuse_rhs) {
            for (int kk = 0; kk < ke; ++kk) {
                for (int i = kk + 1; i < ke; ++i)
                    TDLS_LUPP_DYN_Y(k0 + i) -= tile[i * tile_size + kk] * TDLS_LUPP_DYN_Y(k0 + kk);
            }
        }

        // L panel below the diagonal
        for (int ti = k + 1; ti < nt; ++ti)
            ll_update_below_one<fuse_rhs>(n, A, A_stride, piv, piv_stride, tile, k0, ti * tile_size,
                                          ke, tile_size_at(ti * tile_size, n), y, rhs_stride);

        // U row panel right of the diagonal; under the column-major layout,
        // solve_inplace pushes the solved z_k segment along
        for (int tj = k + 1; tj < nt; ++tj) {
            if constexpr (fuse_rhs && transposed)
                ll_update_right_push_one(n, A, A_stride, piv, piv_stride, tile, k0, tj * tile_size,
                                         ke, tile_size_at(tj * tile_size, n), y, rhs_stride);
            else
                ll_update_right_one(n, A, A_stride, piv, piv_stride, tile, k0, tj * tile_size, ke,
                                    tile_size_at(tj * tile_size, n));
        }
        return true;
    }

    /* =====================================================================
       The matrix a single tile (one_tile): eliminated in place by the same
       routines under both row interchanges, with the operations of the
       single-tile kernel of TiledLUppSolverStatic in the same order, so
       that both solvers agree bit for bit. The pivoted row i is row
       TDLS_LUPP_DYN_ROW(i) of the matrix: under the physical row
       interchanges the rows are exchanged as in LAPACK, and it is row i;
       under the logical ones no row moves, the entries of the permutation
       are exchanged, and it is row piv[i]. The two schemes then differ in
       what is stored only. The tiled elimination never runs on a single
       tile; it shares the interchanges of the right-hand sides
       (physical_permute). The diagonal blocks of ArrowheadLUpp call these
       routines directly.
       ===================================================================== */

    /// \brief Factorization of a single tile: P S = L U in place, 1 / pivot
    /// on the diagonal. Under the physical row interchanges L and U sit in
    /// the pivoted row order and piv[j] is the row exchanged with row j at
    /// step j; under the logical ones every row stays in its place and piv
    /// is the permutation, the pivoted row i being row piv[i]. With check,
    /// every multiplier of L is also checked against 1 / u.
    /// \tparam check bound the multipliers by 1 / u
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix on entry, its factors on exit
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        interchanges or permutation
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     u          bound of the check (check only)
    /// \param[out]    weak       out-of-tile count of a single tile: number
    ///                           of columns whose best candidate fell below
    ///                           oot_pivot_threshold under
    ///                           PivotSearchPolicy::InTile, 0 under the
    ///                           other values
    /// \return 0 when every multiplier passes the check (always without
    ///         check), 1 when one fails it, 2 on a singular matrix
    template<bool check>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr int
    one_tile_factorize_impl(const int n, T* TDLS_RESTRICT A, const int A_stride,
                            int* TDLS_RESTRICT piv, const int piv_stride,
                            [[maybe_unused]] const T u, int& weak) noexcept {
        bool ok       = true;
        bool singular = false;
        weak          = 0;
        if constexpr (!physical) {
            for (int i = 0; i < n; ++i)
                TDLS_LUPP_DYN_PIV(i) = i;
        }
        for (int j = 0; j < n; ++j) {
            T best = detail::abs(TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(j), j));
            int r  = j;
            for (int i = j + 1; i < n; ++i) {
                const T a = detail::abs(TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(i), j));
                if (a > best) {
                    best = a;
                    r    = i;
                }
            }
            if constexpr (relative_pivot_threshold < T(1)) {
                const T in_place = detail::abs(TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(j), j));
                if (in_place >= relative_pivot_threshold * best && in_place >= kept_pivot_floor)
                    r = j;
            }
            const bool pivot_ok = best >= singular_floor;
            singular            = singular || !pivot_ok;
            if constexpr (in_tile) weak += best < oot_pivot_threshold ? 1 : 0;
            if constexpr (physical) {
                TDLS_LUPP_DYN_PIV(j) = r;
                if (r != j) {
                    for (int c = 0; c < n; ++c) {
                        const T t             = TDLS_LUPP_DYN_A(j, c);
                        TDLS_LUPP_DYN_A(j, c) = TDLS_LUPP_DYN_A(r, c);
                        TDLS_LUPP_DYN_A(r, c) = t;
                    }
                }
            } else {
                if (r != j) {
                    const int t          = TDLS_LUPP_DYN_PIV(j);
                    TDLS_LUPP_DYN_PIV(j) = TDLS_LUPP_DYN_PIV(r);
                    TDLS_LUPP_DYN_PIV(r) = t;
                }
            }
            const int rj           = TDLS_LUPP_DYN_ROW(j);
            const T inv            = pivot_ok ? T(1) / TDLS_LUPP_DYN_A(rj, j) : T(0);
            TDLS_LUPP_DYN_A(rj, j) = inv;
            for (int i = j + 1; i < n; ++i) {
                const int ri           = TDLS_LUPP_DYN_ROW(i);
                const T l              = TDLS_LUPP_DYN_A(ri, j) * inv;
                TDLS_LUPP_DYN_A(ri, j) = l;
                if constexpr (check) ok = ok && u * detail::abs(l) <= T(1);
                for (int c = j + 1; c < n; ++c)
                    TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, TDLS_LUPP_DYN_A(ri, c), l,
                                                 TDLS_LUPP_DYN_A(rj, c));
            }
        }
        return singular ? 2 : ok ? 0 : 1;
    }

    /// \brief Factorization of a single tile (see one_tile_factorize_impl).
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix on entry, its factors on exit
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        interchanges or permutation
    /// \param[in]     piv_stride element stride of piv
    /// \param[out]    weak       out-of-tile count (see
    ///                           one_tile_factorize_impl)
    /// \return false on a singular matrix
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    one_tile_factorize(const int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                       const int piv_stride, int& weak) noexcept {
        return one_tile_factorize_impl<false>(n, A, A_stride, piv, piv_stride, T(0), weak) != 2;
    }

    /// \brief Factorization of a single tile with its multipliers bounded,
    /// the check fused into the elimination (the condensation of
    /// ArrowheadLUpp under RowInterchange::Physical).
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix on entry, its factors on exit
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        interchanges or permutation
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     u          the multipliers must not exceed 1 / u
    /// \return 0 when every multiplier passes the check, 1 when one fails
    ///         it, 2 on a singular matrix
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr int
    one_tile_factorize_checked(const int n, T* TDLS_RESTRICT A, const int A_stride,
                               int* TDLS_RESTRICT piv, const int piv_stride, const T u) noexcept {
        int weak = 0;
        return one_tile_factorize_impl<true>(n, A, A_stride, piv, piv_stride, u, weak);
    }

    /// \brief Applies the interchanges to w columns of x, in their order
    /// (P x) or in reverse order (P^T x).
    /// \param[in]     n           system dimension
    /// \param[in]     w           number of columns
    /// \param[in]     piv         interchanges
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     reverse     P^T instead of P
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    physical_permute(const int n, const int w, const int* TDLS_RESTRICT piv, const int piv_stride,
                     T* TDLS_RESTRICT x, const int rhs_stride, const std::size_t xcol_stride,
                     const bool reverse) noexcept {
        for (int t = 0; t < n; ++t) {
            const int j = reverse ? n - 1 - t : t;
            const int r = TDLS_LUPP_DYN_PIV(j);
            if (r != j)
                for (int c = 0; c < w; ++c) {
                    const T v              = TDLS_LUPP_DYN_XW(c, j);
                    TDLS_LUPP_DYN_XW(c, j) = TDLS_LUPP_DYN_XW(c, r);
                    TDLS_LUPP_DYN_XW(c, r) = v;
                }
        }
    }

    /// \brief First stage of the substitution of w columns on a single
    /// tile: x := L^-1 P x under the row-major layout, x := U^-T x under the
    /// column-major one. P is applied in place: the interchanges under the
    /// physical row interchanges, the cycles of the permutation under the
    /// logical ones (permute_inplace).
    /// \param[in]     n           system dimension
    /// \param[in]     w           number of columns
    /// \param[in]     A           factors of one_tile_factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         interchanges or permutation
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    one_tile_forward(const int n, const int w, const T* TDLS_RESTRICT A, const int A_stride,
                     const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                     const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (!transposed) {
            if constexpr (physical) {
                physical_permute(n, w, piv, piv_stride, x, rhs_stride, xcol_stride, false);
            } else {
                for (int c = 0; c < w; ++c)
                    permute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(c, xcol_stride),
                                    rhs_stride);
            }
            for (int j = 0; j < n; ++j)
                for (int i = j + 1; i < n; ++i) {
                    const T l = TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(i), j);
                    for (int c = 0; c < w; ++c)
                        TDLS_LUPP_DYN_XW(c, i) -= l * TDLS_LUPP_DYN_XW(c, j);
                }
        } else {
            for (int j = 0; j < n; ++j) {
                const int rj = TDLS_LUPP_DYN_ROW(j);
                for (int c = 0; c < w; ++c)
                    TDLS_LUPP_DYN_XW(c, j) *= TDLS_LUPP_DYN_A(rj, j);
                for (int q = j + 1; q < n; ++q) {
                    const T uq = TDLS_LUPP_DYN_A(rj, q);
                    for (int c = 0; c < w; ++c)
                        TDLS_LUPP_DYN_XW(c, q) -= uq * TDLS_LUPP_DYN_XW(c, j);
                }
            }
        }
    }

    /// \brief Second stage of the substitution of w columns on a single
    /// tile: x := U^-1 x under the row-major layout, x := P^T L^-T x under
    /// the column-major one. Each entry loses the solved entries below it
    /// in descending order, as in the tiled elimination: the rounding is
    /// that of a matrix cut in tiles. The entry is accumulated on its own:
    /// shedding each solved entry from the entries above it gives the same
    /// values, and is up to 17 % slower in the blocks of ArrowheadLUpp
    /// (gcc 14). P^T is applied in place: the interchanges in reverse under
    /// the physical row interchanges, the cycles of the permutation under
    /// the logical ones (unpermute_inplace).
    /// \param[in]     n           system dimension
    /// \param[in]     w           number of columns
    /// \param[in]     A           factors of one_tile_factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         interchanges or permutation
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    one_tile_backward(const int n, const int w, const T* TDLS_RESTRICT A, const int A_stride,
                      const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                      const int rhs_stride, const std::size_t xcol_stride) noexcept {
        if constexpr (!transposed) {
            for (int j = n - 1; j >= 0; --j) {
                const int rj = TDLS_LUPP_DYN_ROW(j);
                for (int c = 0; c < w; ++c) {
                    T v = TDLS_LUPP_DYN_XW(c, j);
                    for (int q = n - 1; q > j; --q)
                        v -= TDLS_LUPP_DYN_A(rj, q) * TDLS_LUPP_DYN_XW(c, q);
                    TDLS_LUPP_DYN_XW(c, j) = v * TDLS_LUPP_DYN_A(rj, j);
                }
            }
        } else {
            for (int j = n - 1; j >= 0; --j)
                for (int q = n - 1; q > j; --q) {
                    const T l = TDLS_LUPP_DYN_A(TDLS_LUPP_DYN_ROW(q), j);
                    for (int c = 0; c < w; ++c)
                        TDLS_LUPP_DYN_XW(c, j) -= l * TDLS_LUPP_DYN_XW(c, q);
                }
            if constexpr (physical) {
                physical_permute(n, w, piv, piv_stride, x, rhs_stride, xcol_stride, true);
            } else {
                for (int c = 0; c < w; ++c)
                    unpermute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(c, xcol_stride),
                                      rhs_stride);
            }
        }
    }

    /// \brief Substitution of nrhs columns on a single tile, in passes of
    /// width columns: the first stage, the second, or both.
    /// \tparam width  columns per pass (0: one pass)
    /// \tparam stages 1 the first stage, 2 the second, 3 both
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns
    /// \param[in]     A           factors of one_tile_factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         interchanges or permutation
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           the columns
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    template<int width, int stages>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    one_tile_multirhs(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                      const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                      const int rhs_stride, const std::size_t xcol_stride) noexcept {
        const int cpp = (width == 0 || width >= nrhs) ? nrhs : width;
        for (int c0 = 0; c0 < nrhs; c0 += cpp) {
            const int w         = nrhs - c0 < cpp ? nrhs - c0 : cpp;
            T* TDLS_RESTRICT xp = x + TDLS_STRIDED_WIDE(c0, xcol_stride);
            if constexpr ((stages & 1) != 0)
                one_tile_forward(n, w, A, A_stride, piv, piv_stride, xp, rhs_stride, xcol_stride);
            if constexpr ((stages & 2) != 0)
                one_tile_backward(n, w, A, A_stride, piv, piv_stride, xp, rhs_stride, xcol_stride);
        }
    }

    /* =====================================================================
       FACTORIZE - public entry points.
       ===================================================================== */

    /// \brief Internal engine of factorize and of factorize_forward_inplace:
    /// the factorization of the whole matrix, with or without the forward
    /// stage of y folded in. Their overloads with the count are forced
    /// inline on CPU too, as those of TiledLUppSolverStatic.
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \tparam fuse_rhs        fold the forward stage of y into the
    ///         factorization
    /// \param[in]     n          system dimension
    /// \param[in,out] A          matrix (caller-pre-offset)
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        pivot array (see TDLS_LUPP_DYN_ROW)
    /// \param[in]     piv_stride element stride of piv
    /// \param[out]    oot_count  out-of-tile search counter (oot_diagnostics)
    /// \param[in,out] y          fused right-hand side (fuse_rhs only)
    /// \param[in]     rhs_stride element stride of y
    /// \return false on a singular matrix.
    template<bool oot_diagnostics, bool fuse_rhs>
    [[nodiscard]] TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    factorize_impl(const int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                   const int piv_stride, int& oot_count, T* TDLS_RESTRICT y,
                   const int rhs_stride) noexcept {
        if (one_tile(n)) {
            int weak      = 0;
            const bool ok = one_tile_factorize(n, A, A_stride, piv, piv_stride, weak);
            if constexpr (oot_diagnostics) oot_count = weak;
            if (!ok) return false;
            if constexpr (fuse_rhs)
                one_tile_forward(n, 1, A, A_stride, piv, piv_stride, y, rhs_stride, 0);
            return true;
        }

        if constexpr (oot_diagnostics) oot_count = 0;

        // Every row starts at its own position: the identity permutation
        // under the logical row interchanges, no interchange under the
        // physical ones (see TiledLUppSolverStatic).
        for (int i = 0; i < n; ++i)
            TDLS_LUPP_DYN_PIV(i) = i;

        const int nt = num_tiles(n);
        for (int k = 0; k < nt; ++k) {
            if constexpr (schedule == Schedule::RightLooking) {
                if (!rl_step<oot_diagnostics, fuse_rhs>(n, A, A_stride, piv, piv_stride, k,
                                                        oot_count, y, rhs_stride))
                    return false;
            } else {
                if (!ll_step<oot_diagnostics, fuse_rhs>(n, A, A_stride, piv, piv_stride, k,
                                                        oot_count, y, rhs_stride))
                    return false;
            }
        }

        return true;
    }

    /// \brief Factor A := P*L*U in place.
    ///
    /// A becomes L\\U (unit lower L below the diagonal, U above including
    /// it, the diagonal holding the pivot RECIPROCALS), under logical row
    /// permutation piv (piv[i] = physical row holding logical row i). Under
    /// physical row interchanges (Config.row_interchange), L\\U is stored in
    /// the pivoted row order and piv[j] is the row exchanged with row j at
    /// step j.
    ///
    /// A substitution reads the factors under the configuration of the
    /// factorization, or under any other of the same format (see
    /// same_factor_format).
    /// \tparam oot_diagnostics when false, the out-of-tile diagnostics are
    ///         compiled out entirely; use the overload without the
    ///         out-parameter
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          matrix, pre-offset by the caller
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[out]    oot_count  out-of-tile count (see
    ///                TiledLUppConfig::pivot_search)
    /// \return false on a singular matrix.
    template<bool oot_diagnostics = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE static constexpr bool
    factorize(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
              const int piv_stride, int& oot_count) noexcept {
        n = detail::runtime_dimension(n);
        return factorize_impl<oot_diagnostics, false>(n, A, A_stride, piv, piv_stride, oot_count,
                                                      nullptr, 1);
    }

    /// \brief Diagnostics-free factorize overload: no out-of-tile
    /// out-parameter at all.
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          matrix, pre-offset by the caller
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \return false on a singular matrix.
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    factorize(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
              const int piv_stride) noexcept {
        n          = detail::runtime_dimension(n);
        int unused = 0;
        return factorize<false>(n, A, A_stride, piv, piv_stride, unused);
    }

    /// \brief First half of solve_inplace: factor A := P*L*U in place, the
    /// forward substitution folded in.
    ///
    /// y holds the unpermuted RHS on entry. On exit it holds L^-1 P y under
    /// the row-major layout, U^-T y under the column-major one: bitwise what
    /// factorize then forward_inplace_multirhs with nrhs = 1 leave in it. A
    /// and piv are those of factorize.
    ///
    /// The second half is backward_inplace_multirhs with nrhs = 1. The two
    /// calls under one configuration are bitwise-identical to solve_inplace
    /// (see the file documentation). The second half may take another
    /// configuration, for a tile size of its own for instance. The pair
    /// then solves the system when the two configurations have the same
    /// format of the factors (see same_factor_format) and the same layout.
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] y          right-hand side on entry, the column that
    ///                the second half reads on exit
    /// \param[in]     rhs_stride element stride of y
    /// \param[out]    oot_count  out-of-tile count (see
    ///                TiledLUppConfig::pivot_search)
    /// \return false on a singular matrix (y then unspecified: partially
    ///         updated or untouched, depending on the path).
    template<bool oot_diagnostics = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE static constexpr bool
    factorize_forward_inplace(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                              const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride,
                              int& oot_count) noexcept {
        n = detail::runtime_dimension(n);
        return factorize_impl<oot_diagnostics, true>(n, A, A_stride, piv, piv_stride, oot_count, y,
                                                     rhs_stride);
    }

    /// \brief Diagnostics-free factorize_forward_inplace overload: no
    /// out-of-tile out-parameter at all.
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] y          right-hand side on entry, the column that
    ///                the second half reads on exit
    /// \param[in]     rhs_stride element stride of y
    /// \return false on a singular matrix (y then unspecified: partially
    ///         updated or untouched, depending on the path).
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    factorize_forward_inplace(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                              const int piv_stride, T* TDLS_RESTRICT y,
                              const int rhs_stride) noexcept {
        n          = detail::runtime_dimension(n);
        int unused = 0;
        return factorize_forward_inplace<false>(n, A, A_stride, piv, piv_stride, y, rhs_stride,
                                                unused);
    }

    /* =====================================================================
       SUBSTITUTION - schedule-independent.
       ===================================================================== */

    /// \brief Forward push: subtract L(m,k) * x_k from the x_m segment,
    /// for nrhs columns at once.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global row of the solved segment
    /// \param[in]     m0          first global row of the target segment
    /// \param[in]     ke          extent of the solved segment's tile
    /// \param[in]     me          extent of the target segment's tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    fwd_push_one(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                 const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                 const int rhs_stride, const std::size_t xcol_stride, const int k0, const int m0,
                 const int ke, const int me) noexcept {
        T Lmk[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, m0, k0, Lmk, me, ke);
        for (int i = 0; i < me; ++i) {
            for (int w = 0; w < nrhs; ++w) {
                T sum = T(0);
                for (int j = 0; j < ke; ++j)
                    sum += Lmk[i * tile_size + j] * TDLS_LUPP_DYN_XW(w, k0 + j);
                TDLS_LUPP_DYN_XW(w, m0 + i) -= sum;
            }
        }
    }

    /// \brief Forward step: unit-lower solve the diagonal tile's segment,
    /// then push it into the tiles below.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    fwd_step(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
             const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
             const int rhs_stride, const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);
        const int ke = tile_size_at(k0, n);

        T Lkk[tile_size * tile_size];
        load_tile_piv_lower(n, A, A_stride, piv, piv_stride, k0, k0, Lkk, ke);

        // In-tile unit-lower solve
        for (int kk = 0; kk < ke; ++kk) {
            for (int i = kk + 1; i < ke; ++i) {
                for (int w = 0; w < nrhs; ++w)
                    TDLS_LUPP_DYN_XW(w, k0 + i) -=
                        Lkk[i * tile_size + kk] * TDLS_LUPP_DYN_XW(w, k0 + kk);
            }
        }

        // Push into the tiles below
        for (int m = k + 1; m < nt; ++m)
            fwd_push_one(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k0,
                         m * tile_size, ke, tile_size_at(m * tile_size, n));
    }

    /// \brief Backward pull: subtract U(k,m) * x_m from the x_k segment,
    /// for nrhs columns at once.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k0          first global row of the updated segment
    /// \param[in]     m0          first global row of the trailing segment
    /// \param[in]     ke          extent of the updated segment's tile
    /// \param[in]     me          extent of the trailing segment's tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    bwd_pull_one(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                 const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                 const int rhs_stride, const std::size_t xcol_stride, const int k0, const int m0,
                 const int ke, const int me) noexcept {
        T Ukm[tile_size * tile_size];
        load_tile_piv(n, A, A_stride, piv, piv_stride, k0, m0, Ukm, ke, me);
        for (int i = 0; i < ke; ++i) {
            for (int w = 0; w < nrhs; ++w) {
                T sum = T(0);
                for (int j = 0; j < me; ++j)
                    sum += Ukm[i * tile_size + j] * TDLS_LUPP_DYN_XW(w, m0 + j);
                TDLS_LUPP_DYN_XW(w, k0 + i) -= sum;
            }
        }
    }

    /// \brief Backward step: pull the trailing contributions, then
    /// upper-solve the diagonal tile's segment.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    bwd_step(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
             const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
             const int rhs_stride, const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);
        const int ke = tile_size_at(k0, n);

        // Pull the trailing contributions
        for (int m = k + 1; m < nt; ++m)
            bwd_pull_one(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k0,
                         m * tile_size, ke, tile_size_at(m * tile_size, n));

        // In-tile upper solve
        T Ukk[tile_size * tile_size];
        load_tile_piv_upper(n, A, A_stride, piv, piv_stride, k0, k0, Ukk, ke);

        for (int kk = ke - 1; kk >= 0; --kk) {
            for (int w = 0; w < nrhs; ++w)
                TDLS_LUPP_DYN_XW(w, k0 + kk) *= Ukk[kk * tile_size + kk]; // diag holds 1/pivot
            for (int i = 0; i < kk; ++i) {
                for (int w = 0; w < nrhs; ++w)
                    TDLS_LUPP_DYN_XW(w, k0 + i) -=
                        Ukk[i * tile_size + kk] * TDLS_LUPP_DYN_XW(w, k0 + kk);
            }
        }
    }

    /// \brief Backward pass alone, used by fwd_bwd and by solve_inplace
    /// (whose forward pass happens inside the factorization).
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    bwd_only(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
             const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
             const int rhs_stride, const std::size_t xcol_stride) noexcept {
        for (int k = num_tiles(n) - 1; k >= 0; --k)
            bwd_step(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
    }

    /// \brief Triangular solves on already-permuted column(s) x. nrhs
    /// columns are processed per tile visit, so every L/U tile is loaded
    /// once for the whole block instead of once per column (nrhs = 1 = the
    /// single-RHS case).
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    fwd_bwd(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
            const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
            const int rhs_stride, const std::size_t xcol_stride) noexcept {
        const int nt = num_tiles(n);
        for (int k = 0; k < nt; ++k)
            fwd_step(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);

        bwd_only(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
    }

    /// \brief In-place application of the permutation to one strided
    /// column x, by cycle decomposition: the permute half of
    /// substitute_inplace, shared with substitute_inplace_multirhs (which
    /// applies it to each of its columns). Under the physical row
    /// interchanges, the interchanges in their order instead.
    ///
    /// Each cycle is rotated once from its smallest index. Up to n = 64 a
    /// 64-bit bitmask tracks the visited rows; beyond, a cycle-leader scan
    /// is used instead (zero storage, an extra integer walk of each
    /// orbit). The dispatch is warp-uniform on GPU (n is the same for
    /// every lane). Both paths move the same values in the same order.
    /// \param[in]     n          system dimension
    /// \param[in]     piv        permutation from factorize
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] x          column to permute
    /// \param[in]     rhs_stride element stride of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    permute_inplace(const int n, const int* TDLS_RESTRICT piv, const int piv_stride,
                    T* TDLS_RESTRICT x, const int rhs_stride) noexcept {
        if constexpr (physical) {
            physical_permute(n, 1, piv, piv_stride, x, rhs_stride, 0, false);
            return;
        }
        if (n <= 64) {
            // Bitmask cycle decomposition: one visited bit per row, the
            // whole state in a single 64-bit register.
            unsigned long long visited = 0ull;
            for (int s = 0; s < n; ++s) {
                if ((visited >> s) & 1ull) continue;
                const T tmp = TDLS_LUPP_DYN_X(s);
                int cur     = s;
                int nxt     = TDLS_LUPP_DYN_PIV(cur);
                while (nxt != s) {
                    TDLS_LUPP_DYN_X(cur) = TDLS_LUPP_DYN_X(nxt);
                    visited |= 1ull << cur;
                    cur = nxt;
                    nxt = TDLS_LUPP_DYN_PIV(cur);
                }
                TDLS_LUPP_DYN_X(cur) = tmp;
                visited |= 1ull << cur;
            }
        } else {
            // Cycle-leader scan (no visited storage): a cycle is rotated
            // only when reached from its smallest index, detected by
            // walking the orbit. Values and order match the mask path.
            for (int s = 0; s < n; ++s) {
                int probe = TDLS_LUPP_DYN_PIV(s);
                while (probe > s)
                    probe = TDLS_LUPP_DYN_PIV(probe);
                if (probe != s) continue;

                const T tmp = TDLS_LUPP_DYN_X(s);
                int cur     = s;
                int nxt     = TDLS_LUPP_DYN_PIV(cur);
                while (nxt != s) {
                    TDLS_LUPP_DYN_X(cur) = TDLS_LUPP_DYN_X(nxt);
                    cur                  = nxt;
                    nxt                  = TDLS_LUPP_DYN_PIV(cur);
                }
                TDLS_LUPP_DYN_X(cur) = tmp;
            }
        }
    }

    /* =====================================================================
       TRANSPOSED SUBSTITUTION - column-major layout, as in the
       compile-time solver: A = U^T L^T P, so A x = b is U^T z = b, then
       L^T w = z, then x = P^T w, with the same tile kernels for the fused
       forward pass of solve_inplace and for the separate passes.
       ===================================================================== */

    /// \brief In-tile forward solve with U^T (the diagonal of the tile holds
    /// the pivot reciprocals).
    /// \param[in]     t           factored diagonal tile
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     k0          first global index of the segment
    /// \param[in]     ke          extent of the diagonal tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_solve_tile_upper(const T* TDLS_RESTRICT t, T* TDLS_RESTRICT x, const int rhs_stride,
                                const std::size_t xcol_stride, const int nrhs, const int k0,
                                const int ke) noexcept {
        for (int kk = 0; kk < ke; ++kk) {
            for (int w = 0; w < nrhs; ++w)
                TDLS_LUPP_DYN_XW(w, k0 + kk) *= t[kk * tile_size + kk]; // diag holds 1/pivot
            for (int i = kk + 1; i < ke; ++i) {
                for (int w = 0; w < nrhs; ++w)
                    TDLS_LUPP_DYN_XW(w, k0 + i) -=
                        t[kk * tile_size + i] * TDLS_LUPP_DYN_XW(w, k0 + kk);
            }
        }
    }

    /// \brief Forward push with U^T: x_m segment -= U(k,m)^T * x_k.
    /// \param[in]     u           U(k,m) tile (ke rows, me columns)
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     k0          first global index of the solved segment
    /// \param[in]     m0          first global index of the target segment
    /// \param[in]     ke          extent of the solved segment's tile
    /// \param[in]     me          extent of the target segment's tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_push_one(const T* TDLS_RESTRICT u, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride, const int nrhs, const int k0, const int m0,
                        const int ke, const int me) noexcept {
        for (int i = 0; i < me; ++i) {
            for (int w = 0; w < nrhs; ++w) {
                T sum = T(0);
                for (int j = 0; j < ke; ++j)
                    sum += u[j * tile_size + i] * TDLS_LUPP_DYN_XW(w, k0 + j);
                TDLS_LUPP_DYN_XW(w, m0 + i) -= sum;
            }
        }
    }

    /// \brief Backward pull with L^T: x_k segment -= L(m,k)^T * x_m.
    /// \param[in]     l           L(m,k) tile (me rows, ke columns)
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     k0          first global index of the updated segment
    /// \param[in]     m0          first global index of the trailing segment
    /// \param[in]     ke          extent of the updated segment's tile
    /// \param[in]     me          extent of the trailing segment's tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_pull_one(const T* TDLS_RESTRICT l, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride, const int nrhs, const int k0, const int m0,
                        const int ke, const int me) noexcept {
        for (int i = 0; i < ke; ++i) {
            for (int w = 0; w < nrhs; ++w) {
                T sum = T(0);
                for (int j = 0; j < me; ++j)
                    sum += l[j * tile_size + i] * TDLS_LUPP_DYN_XW(w, m0 + j);
                TDLS_LUPP_DYN_XW(w, k0 + i) -= sum;
            }
        }
    }

    /// \brief In-tile backward solve with L^T (unit diagonal).
    /// \param[in]     l           strictly lower part of the diagonal tile
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     k0          first global index of the segment
    /// \param[in]     ke          extent of the diagonal tile
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_solve_tile_lower_unit(const T* TDLS_RESTRICT l, T* TDLS_RESTRICT x,
                                     const int rhs_stride, const std::size_t xcol_stride,
                                     const int nrhs, const int k0, const int ke) noexcept {
        for (int kk = ke - 1; kk > 0; --kk) {
            for (int i = 0; i < kk; ++i) {
                for (int w = 0; w < nrhs; ++w)
                    TDLS_LUPP_DYN_XW(w, k0 + i) -=
                        l[kk * tile_size + i] * TDLS_LUPP_DYN_XW(w, k0 + kk);
            }
        }
    }

    /// \brief Transposed forward step: U^T-solve the diagonal tile's
    /// segment, then push it into the following segments.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           right-hand side column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_fwd_step(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                        const int rhs_stride, const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);
        const int ke = tile_size_at(k0, n);
        T Ukk[tile_size * tile_size];
        load_tile_piv_upper(n, A, A_stride, piv, piv_stride, k0, k0, Ukk, ke);
        transposed_solve_tile_upper(Ukk, x, rhs_stride, xcol_stride, nrhs, k0, ke);
        for (int m = k + 1; m < nt; ++m) {
            const int me = tile_size_at(m * tile_size, n);
            T Ukm[tile_size * tile_size];
            load_tile_piv(n, A, A_stride, piv, piv_stride, k0, m * tile_size, Ukm, ke, me);
            transposed_push_one(Ukm, x, rhs_stride, xcol_stride, nrhs, k0, m * tile_size, ke, me);
        }
    }

    /// \brief Transposed backward step: pull the trailing contributions
    /// with L^T, then L^T-solve the diagonal tile's segment.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    /// \param[in]     k           step index (k0 = k*tile_size)
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_bwd_step(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                        const int rhs_stride, const std::size_t xcol_stride, const int k) noexcept {
        const int k0 = k * tile_size;
        const int nt = num_tiles(n);
        const int ke = tile_size_at(k0, n);
        for (int m = k + 1; m < nt; ++m) {
            const int me = tile_size_at(m * tile_size, n);
            T Lmk[tile_size * tile_size];
            load_tile_piv(n, A, A_stride, piv, piv_stride, m * tile_size, k0, Lmk, me, ke);
            transposed_pull_one(Lmk, x, rhs_stride, xcol_stride, nrhs, k0, m * tile_size, ke, me);
        }
        T Lkk[tile_size * tile_size];
        load_tile_piv_lower(n, A, A_stride, piv, piv_stride, k0, k0, Lkk, ke);
        transposed_solve_tile_lower_unit(Lkk, x, rhs_stride, xcol_stride, nrhs, k0, ke);
    }

    /// \brief Transposed backward pass alone, used by transposed_fwd_bwd and by
    /// solve_inplace (whose forward pass happens inside the factorization).
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           solution column(s)
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_bwd_only(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                        const int rhs_stride, const std::size_t xcol_stride) noexcept {
        for (int k = num_tiles(n) - 1; k >= 0; --k)
            transposed_bwd_step(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride,
                                k);
    }

    /// \brief Transposed triangular sweeps on unpermuted column(s) x:
    /// U^T z = x, then L^T w = z, w left in x (x = P^T w is the caller's
    /// last step).
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns processed together
    /// \param[in]     A           factored matrix (caller-pre-offset)
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation from factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           right-hand side column(s) on entry, w on exit
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    transposed_fwd_bwd(const int n, const int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                       const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                       const int rhs_stride, const std::size_t xcol_stride) noexcept {
        const int nt = num_tiles(n);
        for (int k = 0; k < nt; ++k)
            transposed_fwd_step(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride,
                                k);
        transposed_bwd_only(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
    }

    /// \brief x := P^T x in place for one strided column (x[piv[i]]
    /// receives x[i]): the inverse rotation of permute_inplace, each cycle
    /// carried once from its smallest index, a 64-bit bitmask up to n = 64,
    /// a cycle-leader scan beyond. Values are moved, never computed. Under
    /// the physical row interchanges, the interchanges in reverse order
    /// instead.
    /// \param[in]     n          system dimension
    /// \param[in]     piv        permutation from factorize
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] x          w on entry, the solution on exit
    /// \param[in]     rhs_stride element stride of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    unpermute_inplace(const int n, const int* TDLS_RESTRICT piv, const int piv_stride,
                      T* TDLS_RESTRICT x, const int rhs_stride) noexcept {
        if constexpr (physical) {
            physical_permute(n, 1, piv, piv_stride, x, rhs_stride, 0, true);
            return;
        }
        if (n <= 64) {
            unsigned long long visited = 0ull;
            for (int s = 0; s < n; ++s) {
                if ((visited >> s) & 1ull) continue;
                T carry = TDLS_LUPP_DYN_X(s);
                int dst = TDLS_LUPP_DYN_PIV(s);
                while (dst != s) {
                    const T displaced    = TDLS_LUPP_DYN_X(dst);
                    TDLS_LUPP_DYN_X(dst) = carry;
                    carry                = displaced;
                    visited |= 1ull << dst;
                    dst = TDLS_LUPP_DYN_PIV(dst);
                }
                TDLS_LUPP_DYN_X(s) = carry;
                visited |= 1ull << s;
            }
        } else {
            for (int s = 0; s < n; ++s) {
                int probe = TDLS_LUPP_DYN_PIV(s);
                while (probe > s)
                    probe = TDLS_LUPP_DYN_PIV(probe);
                if (probe != s) continue;

                T carry = TDLS_LUPP_DYN_X(s);
                int dst = TDLS_LUPP_DYN_PIV(s);
                while (dst != s) {
                    const T displaced    = TDLS_LUPP_DYN_X(dst);
                    TDLS_LUPP_DYN_X(dst) = carry;
                    carry                = displaced;
                    dst                  = TDLS_LUPP_DYN_PIV(dst);
                }
                TDLS_LUPP_DYN_X(s) = carry;
            }
        }
    }

    /* =====================================================================
       SUBSTITUTION - public entry points.
       ===================================================================== */

    /// \brief Solve x := U^-1 L^-1 P b from a prior factorize (column-major
    /// layout: x := P^T L^-T U^-T b). b and x must not alias (use
    /// substitute_inplace for the aliased single-buffer pattern).
    ///
    /// The configuration may differ from that of the factorization, provided
    /// that the two have the same format (see same_factor_format).
    /// \param[in]  n          system dimension
    /// \param[in]  A          factored matrix produced by factorize
    /// \param[in]  A_stride   element stride of A
    /// \param[in]  piv        permutation produced by factorize
    /// \param[in]  piv_stride element stride of piv
    /// \param[in]  b          right-hand side, in original (unpermuted) order
    /// \param[out] x          solution
    /// \param[in]  rhs_stride element stride of b and x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute(int n, const T* TDLS_RESTRICT A, const int A_stride, const int* TDLS_RESTRICT piv,
               const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
               const int rhs_stride) noexcept {
        n = detail::runtime_dimension(n);
        if (one_tile(n)) {
            for (int i = 0; i < n; ++i)
                TDLS_LUPP_DYN_X(i) = TDLS_LUPP_DYN_B(i);
            one_tile_multirhs<0, 3>(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            return;
        }
        if constexpr (transposed) {
            // Column-major layout: b consumed unpermuted, x = P^T w at the end.
            for (int i = 0; i < n; ++i)
                TDLS_LUPP_DYN_X(i) = TDLS_LUPP_DYN_B(i);
            transposed_fwd_bwd(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            unpermute_inplace(n, piv, piv_stride, x, rhs_stride);
        } else {
            if constexpr (physical) {
                // Physical row interchanges: applied in their order to a
                // copy of b.
                for (int i = 0; i < n; ++i)
                    TDLS_LUPP_DYN_X(i) = TDLS_LUPP_DYN_B(i);
                physical_permute(n, 1, piv, piv_stride, x, rhs_stride, 0, false);
            } else {
                for (int i = 0; i < n; ++i)
                    TDLS_LUPP_DYN_X(i) = TDLS_LUPP_DYN_B(TDLS_LUPP_DYN_PIV(i));
            }
            fwd_bwd(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
        }
    }

    /// \brief Solve with b = e_col generated on the fly: the
    /// consistent-tangent-operator path.
    ///
    /// Thin alias of the canonical pass engine below with nrhs = 1, which
    /// collapses to exactly the single-column code, so there is no
    /// separate implementation to maintain.
    /// \param[in]  n          system dimension
    /// \param[in]  A          factored matrix produced by factorize
    /// \param[in]  A_stride   element stride of A
    /// \param[in]  piv        permutation produced by factorize
    /// \param[in]  piv_stride element stride of piv
    /// \param[in]  col        index of the canonical column e_col
    /// \param[out] x          solution
    /// \param[in]  rhs_stride element stride of x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_canonical(int n, const T* TDLS_RESTRICT A, const int A_stride,
                         const int* TDLS_RESTRICT piv, const int piv_stride, const int col,
                         T* TDLS_RESTRICT x, const int rhs_stride) noexcept {
        n = detail::runtime_dimension(n);
        if (one_tile(n)) {
            for (int i = 0; i < n; ++i)
                TDLS_LUPP_DYN_X(i) = i == col ? T(1) : T(0);
            one_tile_multirhs<0, 3>(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            return;
        }
        substitute_canonical_multirhs_pass(n, 1, A, A_stride, piv, piv_stride, col, x, rhs_stride,
                                           0);
    }

    /// \brief One pass of the canonical multi right-hand-side
    /// substitution: nrhs canonical columns e_col0 .. e_{col0+nrhs-1}
    /// generated in permuted order into x, then one triangular sweep
    /// for all nrhs columns together. Under the column-major layout the
    /// columns are generated unpermuted, swept through U^T then L^T, then
    /// permuted (x = P^T w). Internal engine of
    /// substitute_canonical_multirhs.
    /// \param[in]  n           system dimension
    /// \param[in]  nrhs        number of columns of this pass
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv
    /// \param[in]  col0        index of the first canonical column
    /// \param[out] x           nrhs solution columns
    /// \param[in]  rhs_stride  element stride of x
    /// \param[in]  xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_canonical_multirhs_pass(const int n, const int nrhs, const T* TDLS_RESTRICT A,
                                       const int A_stride, const int* TDLS_RESTRICT piv,
                                       const int piv_stride, const int col0, T* TDLS_RESTRICT x,
                                       const int rhs_stride,
                                       const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            // Column-major layout: e_col unpermuted, x = P^T w at the end.
            for (int i = 0; i < n; ++i)
                for (int w = 0; w < nrhs; ++w)
                    TDLS_LUPP_DYN_XW(w, i) = (i == col0 + w) ? T(1) : T(0);
            transposed_fwd_bwd(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            for (int w = 0; w < nrhs; ++w)
                unpermute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(w, xcol_stride),
                                  rhs_stride);
        } else {
            if constexpr (physical) {
                // Physical row interchanges: applied in their order to the
                // canonical columns.
                for (int i = 0; i < n; ++i)
                    for (int w = 0; w < nrhs; ++w)
                        TDLS_LUPP_DYN_XW(w, i) = (i == col0 + w) ? T(1) : T(0);
                physical_permute(n, nrhs, piv, piv_stride, x, rhs_stride, xcol_stride, false);
            } else {
                for (int i = 0; i < n; ++i) {
                    const int p = TDLS_LUPP_DYN_PIV(i);
                    for (int w = 0; w < nrhs; ++w)
                        TDLS_LUPP_DYN_XW(w, i) = (p == col0 + w) ? T(1) : T(0);
                }
            }
            fwd_bwd(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief nrhs canonical columns e_col0 .. e_{col0+nrhs-1} solved from
    /// a prior factorize: the columns of the inverse that a consistent
    /// tangent operator needs.
    ///
    /// Column w lives at x + w*xcol_stride. The columns are solved in
    /// passes of Config.pass_width columns; within a pass, every L/U tile is
    /// loaded once for all the columns of the pass. Per-column
    /// arithmetic is identical whatever the cutting, and identical to
    /// nrhs separate substitute_canonical calls: results match them
    /// bitwise under the same contraction of multiply-adds (see the file
    /// documentation; nrhs = 1 collapses to substitute_canonical exactly).
    /// \param[in]  n           system dimension
    /// \param[in]  nrhs        number of consecutive canonical columns
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv
    /// \param[in]  col0        index of the first canonical column
    /// \param[out] x           nrhs solution columns
    /// \param[in]  rhs_stride  element stride of x
    /// \param[in]  xcol_stride element stride between columns of x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_canonical_multirhs(int n, int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                                  const int* TDLS_RESTRICT piv, const int piv_stride,
                                  const int col0, T* TDLS_RESTRICT x, const int rhs_stride,
                                  const std::size_t xcol_stride) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (one_tile(n)) {
            for (int c = 0; c < nrhs; ++c)
                for (int i = 0; i < n; ++i)
                    TDLS_LUPP_DYN_XW(c, i) = i == col0 + c ? T(1) : T(0);
            one_tile_multirhs<pass_width, 3>(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                             xcol_stride);
            return;
        }
        if constexpr (pass_width == 0) {
            substitute_canonical_multirhs_pass(n, nrhs, A, A_stride, piv, piv_stride, col0, x,
                                               rhs_stride, xcol_stride);
        } else {
            // A pass_width of nrhs or more runs the loop once, the whole
            // block being its single pass.
            for (int c0 = 0; c0 < nrhs; c0 += pass_width) {
                const int cw          = (pass_width > nrhs - c0) ? nrhs - c0 : pass_width;
                const std::size_t off = TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_canonical_multirhs_pass(n, cw, A, A_stride, piv, piv_stride, col0 + c0,
                                                   x + off, rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief One pass of the multi right-hand-side substitution: nrhs
    /// columns of b gathered in permuted order into x, then one
    /// triangular sweep for all nrhs columns together. Under the
    /// column-major layout the columns are copied unpermuted, swept
    /// through U^T then L^T, then permuted (x = P^T w). Internal engine
    /// of substitute_multirhs.
    /// \param[in]  n           system dimension
    /// \param[in]  nrhs        number of columns of this pass
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv
    /// \param[in]  b           nrhs right-hand-side columns, in original
    ///             (unpermuted) order
    /// \param[out] x           nrhs solution columns
    /// \param[in]  rhs_stride  element stride of b and x
    /// \param[in]  xcol_stride element stride between columns of b and x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_multirhs_pass(const int n, const int nrhs, const T* TDLS_RESTRICT A,
                             const int A_stride, const int* TDLS_RESTRICT piv, const int piv_stride,
                             const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x, const int rhs_stride,
                             const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            // Column-major layout, as in substitute.
            for (int i = 0; i < n; ++i)
                for (int w = 0; w < nrhs; ++w)
                    TDLS_LUPP_DYN_XW(w, i) = TDLS_LUPP_DYN_BW(w, i);
            transposed_fwd_bwd(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            for (int w = 0; w < nrhs; ++w)
                unpermute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(w, xcol_stride),
                                  rhs_stride);
        } else {
            if constexpr (physical) {
                // Physical row interchanges, as in substitute.
                for (int i = 0; i < n; ++i)
                    for (int w = 0; w < nrhs; ++w)
                        TDLS_LUPP_DYN_XW(w, i) = TDLS_LUPP_DYN_BW(w, i);
                physical_permute(n, nrhs, piv, piv_stride, x, rhs_stride, xcol_stride, false);
            } else {
                for (int i = 0; i < n; ++i) {
                    const int p = TDLS_LUPP_DYN_PIV(i);
                    for (int w = 0; w < nrhs; ++w)
                        TDLS_LUPP_DYN_XW(w, i) = TDLS_LUPP_DYN_BW(w, p);
                }
            }
            fwd_bwd(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief Solve nrhs right-hand-side columns from a prior factorize:
    /// X := U^-1 L^-1 P B (column-major layout: X := P^T L^-T U^-T B),
    /// column by column. b and x must not alias (use
    /// substitute_inplace_multirhs for the aliased single-buffer
    /// pattern).
    ///
    /// Column w lives at b/x + w*xcol_stride; b and x share both strides,
    /// as they share rhs_stride in substitute. The columns are solved in
    /// passes of Config.pass_width columns; within a pass, every L/U tile is
    /// loaded once for all the columns of the pass. Per-column
    /// arithmetic is identical whatever the cutting, and identical to
    /// nrhs separate substitute calls: results match them bitwise under
    /// the same contraction of multiply-adds (see the file documentation;
    /// nrhs = 1 collapses to substitute exactly).
    /// \param[in]  n           system dimension
    /// \param[in]  nrhs        total number of right-hand-side columns
    /// \param[in]  A           factored matrix produced by factorize
    /// \param[in]  A_stride    element stride of A
    /// \param[in]  piv         permutation produced by factorize
    /// \param[in]  piv_stride  element stride of piv
    /// \param[in]  b           nrhs right-hand-side columns, in original
    ///             (unpermuted) order
    /// \param[out] x           nrhs solution columns
    /// \param[in]  rhs_stride  element stride of b and x
    /// \param[in]  xcol_stride element stride between columns of b and x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_multirhs(int n, int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                        const int* TDLS_RESTRICT piv, const int piv_stride,
                        const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x, const int rhs_stride,
                        const std::size_t xcol_stride) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (one_tile(n)) {
            for (int c = 0; c < nrhs; ++c)
                for (int i = 0; i < n; ++i)
                    TDLS_LUPP_DYN_XW(c, i) = TDLS_LUPP_DYN_BW(c, i);
            one_tile_multirhs<pass_width, 3>(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                             xcol_stride);
            return;
        }
        if constexpr (pass_width == 0) {
            substitute_multirhs_pass(n, nrhs, A, A_stride, piv, piv_stride, b, x, rhs_stride,
                                     xcol_stride);
        } else {
            // A pass_width of nrhs or more runs the loop once, the whole
            // block being its single pass.
            for (int c0 = 0; c0 < nrhs; c0 += pass_width) {
                const int cw          = (pass_width > nrhs - c0) ? nrhs - c0 : pass_width;
                const std::size_t off = TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_multirhs_pass(n, cw, A, A_stride, piv, piv_stride, b + off, x + off,
                                         rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief Solve in place: x already holds the unpermuted RHS on entry
    /// and the solution on exit.
    ///
    /// The permutation is applied in place by cycle decomposition (see
    /// permute_inplace). Under the column-major layout, the sweeps run
    /// first on the unpermuted x and the inverse rotation (x = P^T w)
    /// comes last (see unpermute_inplace).
    ///
    /// The configuration may differ from that of the factorization, as in
    /// substitute.
    /// \param[in]     n          system dimension
    /// \param[in]     A          factored matrix produced by factorize
    /// \param[in]     A_stride   element stride of A
    /// \param[in]     piv        permutation produced by factorize
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] x          right-hand side on entry, solution on exit
    /// \param[in]     rhs_stride element stride of x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_inplace(int n, const T* TDLS_RESTRICT A, const int A_stride,
                       const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                       const int rhs_stride) noexcept {
        n = detail::runtime_dimension(n);
        if (one_tile(n)) {
            one_tile_multirhs<0, 3>(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            return;
        }
        if constexpr (transposed) {
            // Column-major layout: the sweeps on the unpermuted x, then the
            // inverse cycle rotation (x = P^T w).
            transposed_fwd_bwd(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
            unpermute_inplace(n, piv, piv_stride, x, rhs_stride);
        } else {
            permute_inplace(n, piv, piv_stride, x, rhs_stride);
            fwd_bwd(n, 1, A, A_stride, piv, piv_stride, x, rhs_stride, 0);
        }
    }

    /// \brief One pass of the in-place multi right-hand-side
    /// substitution: nrhs columns of x permuted by the cycle
    /// decomposition of permute_inplace, then one triangular sweep for
    /// all nrhs columns together. Under the column-major layout the
    /// sweeps come first, then the cycle decomposition of
    /// unpermute_inplace applies x = P^T w. Internal engine of
    /// substitute_inplace_multirhs.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns of this pass
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_inplace_multirhs_pass(const int n, const int nrhs, const T* TDLS_RESTRICT A,
                                     const int A_stride, const int* TDLS_RESTRICT piv,
                                     const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                                     const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            // Column-major layout, as in substitute_inplace.
            transposed_fwd_bwd(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            for (int w = 0; w < nrhs; ++w)
                unpermute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(w, xcol_stride),
                                  rhs_stride);
        } else {
            for (int w = 0; w < nrhs; ++w)
                permute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(w, xcol_stride),
                                rhs_stride);
            fwd_bwd(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief Forward stage of one pass of substitute_inplace_multirhs: the
    /// permutation and the sweep with L under the row-major layout
    /// (x := L^-1 P x), the sweep with U^T under the column-major one
    /// (x := U^-T x). Internal engine of forward_inplace_multirhs.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns of this pass
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           nrhs columns
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    forward_inplace_multirhs_pass(const int n, const int nrhs, const T* TDLS_RESTRICT A,
                                  const int A_stride, const int* TDLS_RESTRICT piv,
                                  const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                                  const std::size_t xcol_stride) noexcept {
        const int nt = num_tiles(n);
        if constexpr (transposed) {
            for (int k = 0; k < nt; ++k)
                transposed_fwd_step(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                    xcol_stride, k);
        } else {
            for (int w = 0; w < nrhs; ++w)
                permute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(w, xcol_stride),
                                rhs_stride);
            for (int k = 0; k < nt; ++k)
                fwd_step(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride, k);
        }
    }

    /// \brief Backward stage of one pass of substitute_inplace_multirhs: the
    /// sweep with U under the row-major layout (x := U^-1 x), the sweep with
    /// L^T then the inverse permutation under the column-major one
    /// (x := P^T L^-T x). Internal engine of backward_inplace_multirhs.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        number of columns of this pass
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           nrhs columns
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    backward_inplace_multirhs_pass(const int n, const int nrhs, const T* TDLS_RESTRICT A,
                                   const int A_stride, const int* TDLS_RESTRICT piv,
                                   const int piv_stride, T* TDLS_RESTRICT x, const int rhs_stride,
                                   const std::size_t xcol_stride) noexcept {
        if constexpr (transposed) {
            transposed_bwd_only(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
            for (int w = 0; w < nrhs; ++w)
                unpermute_inplace(n, piv, piv_stride, x + TDLS_STRIDED_WIDE(w, xcol_stride),
                                  rhs_stride);
        } else {
            bwd_only(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride, xcol_stride);
        }
    }

    /// \brief nrhs columns solved in place: x holds the nrhs unpermuted
    /// right-hand-side columns on entry and the nrhs solutions on exit.
    ///
    /// The permutation is applied to each column by the cycle
    /// decomposition of permute_inplace (under the column-major layout,
    /// after the sweeps, by that of unpermute_inplace). The columns are solved in
    /// passes of Config.pass_width columns; within a pass, every L/U tile is
    /// loaded once for all the columns of the pass. Per-column values
    /// are identical whatever the cutting, and match nrhs separate
    /// substitute_inplace calls bitwise under the same contraction of
    /// multiply-adds (see the file documentation; nrhs = 1 collapses to
    /// substitute_inplace exactly).
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    substitute_inplace_multirhs(int n, int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                                const int* TDLS_RESTRICT piv, const int piv_stride,
                                T* TDLS_RESTRICT x, const int rhs_stride,
                                const std::size_t xcol_stride) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (one_tile(n)) {
            one_tile_multirhs<pass_width, 3>(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                             xcol_stride);
            return;
        }
        if constexpr (pass_width == 0) {
            substitute_inplace_multirhs_pass(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                             xcol_stride);
        } else {
            // A pass_width of nrhs or more runs the loop once, the whole
            // block being its single pass.
            for (int c0 = 0; c0 < nrhs; c0 += pass_width) {
                const int cw          = (pass_width > nrhs - c0) ? nrhs - c0 : pass_width;
                const std::size_t off = TDLS_STRIDED_WIDE(c0, xcol_stride);
                substitute_inplace_multirhs_pass(n, cw, A, A_stride, piv, piv_stride, x + off,
                                                 rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief First of the two stages of substitute_inplace_multirhs, in
    /// passes of Config.pass_width columns: x := L^-1 P x under the row-major
    /// layout, x := U^-T x under the column-major one. The caller may read
    /// or update the intermediate columns, then backward_inplace_multirhs
    /// completes the solve; the two stages in a row match
    /// substitute_inplace_multirhs bitwise.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           nrhs right-hand-side columns on entry,
    ///                the intermediate columns on exit
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    forward_inplace_multirhs(int n, int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                             const int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT x,
                             const int rhs_stride, const std::size_t xcol_stride) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (one_tile(n)) {
            one_tile_multirhs<pass_width, 1>(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                             xcol_stride);
            return;
        }
        if constexpr (pass_width == 0) {
            forward_inplace_multirhs_pass(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                          xcol_stride);
        } else {
            for (int c0 = 0; c0 < nrhs; c0 += pass_width) {
                const int cw          = (pass_width > nrhs - c0) ? nrhs - c0 : pass_width;
                const std::size_t off = TDLS_STRIDED_WIDE(c0, xcol_stride);
                forward_inplace_multirhs_pass(n, cw, A, A_stride, piv, piv_stride, x + off,
                                              rhs_stride, xcol_stride);
            }
        }
    }

    /// \brief Second of the two stages of substitute_inplace_multirhs, in
    /// passes of Config.pass_width columns: x := U^-1 x under the row-major
    /// layout, x := P^T L^-T x under the column-major one. With nrhs = 1, one
    /// pass whatever the width, it is also the second half of solve_inplace,
    /// after factorize_forward_inplace.
    /// \param[in]     n           system dimension
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in]     A           factored matrix produced by factorize
    /// \param[in]     A_stride    element stride of A
    /// \param[in]     piv         permutation produced by factorize
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] x           the intermediate columns on entry, the
    ///                nrhs solutions on exit
    /// \param[in]     rhs_stride  element stride of x
    /// \param[in]     xcol_stride element stride between columns of x
    TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    backward_inplace_multirhs(int n, int nrhs, const T* TDLS_RESTRICT A, const int A_stride,
                              const int* TDLS_RESTRICT piv, const int piv_stride,
                              T* TDLS_RESTRICT x, const int rhs_stride,
                              const std::size_t xcol_stride) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (one_tile(n)) {
            one_tile_multirhs<pass_width, 2>(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                             xcol_stride);
            return;
        }
        if constexpr (pass_width == 0) {
            backward_inplace_multirhs_pass(n, nrhs, A, A_stride, piv, piv_stride, x, rhs_stride,
                                           xcol_stride);
        } else {
            for (int c0 = 0; c0 < nrhs; c0 += pass_width) {
                const int cw          = (pass_width > nrhs - c0) ? nrhs - c0 : pass_width;
                const std::size_t off = TDLS_STRIDED_WIDE(c0, xcol_stride);
                backward_inplace_multirhs_pass(n, cw, A, A_stride, piv, piv_stride, x + off,
                                               rhs_stride, xcol_stride);
            }
        }
    }

    /* =====================================================================
       SOLVE - convenience wrappers.
       ===================================================================== */

    /// \brief factorize + substitute in one call.
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization (usable for
    ///                further substitute* calls)
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     b          right-hand side, in original order
    /// \param[out]    x          solution
    /// \param[in]     rhs_stride element stride of b and x
    /// \param[out]    oot_count  out-of-tile count (see
    ///                TiledLUppConfig::pivot_search)
    /// \return false on a singular matrix.
    template<bool oot_diagnostics = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
          const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x, const int rhs_stride,
          int& oot_count) noexcept {
        n = detail::runtime_dimension(n);
        if (!factorize<oot_diagnostics>(n, A, A_stride, piv, piv_stride, oot_count)) return false;
        substitute(n, A, A_stride, piv, piv_stride, b, x, rhs_stride);
        return true;
    }

    /// \brief Diagnostics-free solve overload: no out-of-tile
    /// out-parameter at all.
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in]     b          right-hand side, in original order
    /// \param[out]    x          solution
    /// \param[in]     rhs_stride element stride of b and x
    /// \return false on a singular matrix.
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
          const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
          const int rhs_stride) noexcept {
        n          = detail::runtime_dimension(n);
        int unused = 0;
        return solve<false>(n, A, A_stride, piv, piv_stride, b, x, rhs_stride, unused);
    }

    /// \brief factorize + substitute_multirhs in one call.
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \param[in]     n           system dimension (n >= 1)
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization (usable for
    ///                further substitute* calls)
    /// \param[in]     A_stride    element stride of A
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in]     b           nrhs right-hand-side columns, in
    ///                original order
    /// \param[out]    x           nrhs solution columns
    /// \param[in]     rhs_stride  element stride of b and x
    /// \param[in]     xcol_stride element stride between columns of b and x
    /// \param[out]    oot_count   out-of-tile count (see
    ///                TiledLUppConfig::pivot_search)
    /// \return false on a singular matrix.
    template<bool oot_diagnostics = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve_multirhs(int n, int nrhs, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                   const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
                   const int rhs_stride, const std::size_t xcol_stride, int& oot_count) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (!factorize<oot_diagnostics>(n, A, A_stride, piv, piv_stride, oot_count)) return false;
        substitute_multirhs(n, nrhs, A, A_stride, piv, piv_stride, b, x, rhs_stride, xcol_stride);
        return true;
    }

    /// \brief Diagnostics-free solve_multirhs overload: no out-of-tile
    /// out-parameter at all.
    /// \param[in]     n           system dimension (n >= 1)
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride    element stride of A
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in]     b           nrhs right-hand-side columns, in
    ///                original order
    /// \param[out]    x           nrhs solution columns
    /// \param[in]     rhs_stride  element stride of b and x
    /// \param[in]     xcol_stride element stride between columns of b and x
    /// \return false on a singular matrix.
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve_multirhs(int n, int nrhs, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                   const int piv_stride, const T* TDLS_RESTRICT b, T* TDLS_RESTRICT x,
                   const int rhs_stride, const std::size_t xcol_stride) noexcept {
        n          = detail::runtime_dimension(n);
        nrhs       = detail::runtime_dimension(nrhs);
        int unused = 0;
        return solve_multirhs<false>(n, nrhs, A, A_stride, piv, piv_stride, b, x, rhs_stride,
                                     xcol_stride, unused);
    }

    /// \brief Factorization with the forward substitution folded in.
    ///
    /// y holds the unpermuted RHS on entry and the solution on exit. Each
    /// L panel is applied to y while it sits in registers during the
    /// factorization, so the separate forward pass disappears, and all
    /// its tile reloads with it; only the backward pass remains. y follows the
    /// rows through pivoting (swap hook in factor_diag_column), which
    /// makes the result bitwise-identical to factorize +
    /// substitute_inplace under the same contraction of multiply-adds
    /// (see the file documentation). Under the column-major layout, the U panels
    /// are applied instead (U^T z = b, each diagonal tile solved as soon
    /// as it is factored), y is not swapped, and the backward pass
    /// L^T w = z is followed by x = P^T w: the same sweep kernels as
    /// substitute_inplace, and a final permutation that only moves
    /// values, hence the same bitwise identity.
    ///
    /// The result is also bitwise-identical to that of the two halves of
    /// the solve, factorize_forward_inplace then backward_inplace_multirhs
    /// with nrhs = 1. Each half may take its own configuration (see
    /// factorize_forward_inplace).
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] y          right-hand side on entry, solution on exit
    /// \param[in]     rhs_stride element stride of y
    /// \param[out]    oot_count  out-of-tile count (see
    ///                TiledLUppConfig::pivot_search)
    /// \return false on a singular matrix (y then unspecified: partially
    ///         updated or untouched, depending on the path).
    template<bool oot_diagnostics = true>
    [[nodiscard]] TDLS_NO_ICF TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve_inplace(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                  const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride,
                  int& oot_count) noexcept {
        n = detail::runtime_dimension(n);
        if (one_tile(n)) {
            int weak      = 0;
            const bool ok = one_tile_factorize(n, A, A_stride, piv, piv_stride, weak);
            if constexpr (oot_diagnostics) oot_count = weak;
            if (!ok) return false;
            one_tile_multirhs<0, 3>(n, 1, A, A_stride, piv, piv_stride, y, rhs_stride, 0);
            return true;
        }
        if (!factorize_forward_inplace<oot_diagnostics>(n, A, A_stride, piv, piv_stride, y,
                                                        rhs_stride, oot_count))
            return false;

        // Backward pass only: the forward one happened inside
        // factorize_forward_inplace.
        if constexpr (transposed) {
            // Column-major layout: L^T w = z, then x = P^T w.
            transposed_bwd_only(n, 1, A, A_stride, piv, piv_stride, y, rhs_stride, 0);
            unpermute_inplace(n, piv, piv_stride, y, rhs_stride);
        } else {
            bwd_only(n, 1, A, A_stride, piv, piv_stride, y, rhs_stride, 0);
        }
        return true;
    }

    /// \brief Diagnostics-free solve_inplace overload: no out-of-tile
    /// out-parameter at all.
    /// \param[in]     n          system dimension (n >= 1)
    /// \param[in,out] A          on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride   element stride of A
    /// \param[out]    piv        permutation storage (always caller-provided)
    /// \param[in]     piv_stride element stride of piv
    /// \param[in,out] y          right-hand side on entry, solution on exit
    /// \param[in]     rhs_stride element stride of y
    /// \return false on a singular matrix (y then unspecified: partially
    ///         updated or untouched, depending on the path).
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve_inplace(int n, T* TDLS_RESTRICT A, const int A_stride, int* TDLS_RESTRICT piv,
                  const int piv_stride, T* TDLS_RESTRICT y, const int rhs_stride) noexcept {
        n          = detail::runtime_dimension(n);
        int unused = 0;
        return solve_inplace<false>(n, A, A_stride, piv, piv_stride, y, rhs_stride, unused);
    }

    /// \brief factorize + substitute_inplace_multirhs in one call: y holds
    /// the nrhs unpermuted right-hand-side columns on entry and the nrhs
    /// solutions on exit.
    ///
    /// Unlike solve_inplace, the forward pass is not folded into the
    /// factorization: a pass amortizes the forward tile loads across its
    /// columns, which removes most of what the folding saves.
    /// \tparam oot_diagnostics compile the out-of-tile counter in or out
    /// \param[in]     n           system dimension (n >= 1)
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride    element stride of A
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] y           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of y
    /// \param[in]     xcol_stride element stride between columns of y
    /// \param[out]    oot_count   out-of-tile count (see
    ///                TiledLUppConfig::pivot_search)
    /// \return false on a singular matrix (y left untouched).
    template<bool oot_diagnostics = true>
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve_inplace_multirhs(int n, int nrhs, T* TDLS_RESTRICT A, const int A_stride,
                           int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT y,
                           const int rhs_stride, const std::size_t xcol_stride,
                           int& oot_count) noexcept {
        n    = detail::runtime_dimension(n);
        nrhs = detail::runtime_dimension(nrhs);
        if (!factorize<oot_diagnostics>(n, A, A_stride, piv, piv_stride, oot_count)) return false;
        substitute_inplace_multirhs(n, nrhs, A, A_stride, piv, piv_stride, y, rhs_stride,
                                    xcol_stride);
        return true;
    }

    /// \brief Diagnostics-free solve_inplace_multirhs overload: no
    /// out-of-tile out-parameter at all.
    /// \param[in]     n           system dimension (n >= 1)
    /// \param[in]     nrhs        total number of right-hand-side columns
    /// \param[in,out] A           on entry the matrix (pre-offset by the
    ///                caller), on exit its factorization
    /// \param[in]     A_stride    element stride of A
    /// \param[out]    piv         permutation storage (always
    ///                caller-provided)
    /// \param[in]     piv_stride  element stride of piv
    /// \param[in,out] y           nrhs right-hand-side columns on entry,
    ///                nrhs solution columns on exit
    /// \param[in]     rhs_stride  element stride of y
    /// \param[in]     xcol_stride element stride between columns of y
    /// \return false on a singular matrix (y left untouched).
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr bool
    solve_inplace_multirhs(int n, int nrhs, T* TDLS_RESTRICT A, const int A_stride,
                           int* TDLS_RESTRICT piv, const int piv_stride, T* TDLS_RESTRICT y,
                           const int rhs_stride, const std::size_t xcol_stride) noexcept {
        n          = detail::runtime_dimension(n);
        nrhs       = detail::runtime_dimension(nrhs);
        int unused = 0;
        return solve_inplace_multirhs<false>(n, nrhs, A, A_stride, piv, piv_stride, y, rhs_stride,
                                             xcol_stride, unused);
    }
};

} // namespace detail
} // namespace tdls
