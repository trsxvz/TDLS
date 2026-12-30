/// \file
/// \brief Body of tdls::TileOperations, compiled once per value of
/// the inline_functions knob.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Not a header: included by solvers/tile_operations.hpp through
/// solvers/foreach_inlining_policy.inc, which documents the two macros
/// read here, TDLS_DETAIL_INLINING_VALUE and TDLS_DETAIL_INLINING_POLICY.

#if !defined(TDLS_DETAIL_INLINING_VALUE) || !defined(TDLS_DETAIL_INLINING_POLICY)
#error "tile_operations_body.inc is a body file: include <tdls/solvers/tile_operations.hpp>"
#endif

namespace tdls {

/// \brief The micro-kernels of TileOperations under one inlining policy.
/// \tparam T            scalar type
/// \tparam tile_size    tile size (int, row stride of the register tiles)
/// \tparam unroll_loops unroll knob, forwarded from the solver configuration
template<typename T, int tile_size, CodegenPolicy unroll_loops>
struct TileOperations<T, tile_size, unroll_loops, TDLS_DETAIL_INLINING_VALUE> {

    /// \brief Row swap k <-> r inside the KExKE active part of the tile,
    /// compile-time indexed on both sides.
    ///
    /// The equality test against every unrolled row index keeps the tile
    /// addressing static; a dynamic t[r*tile_size+j] would spill the tile.
    /// k_extent bounds both loops, so the phantom slots of trailing tiles
    /// are never touched, as in every other micro-kernel.
    /// \tparam k_extent active extent of the tile
    /// \param[in,out] t register tile
    /// \param[in]     k destination row
    /// \param[in]     r source row to swap in
    template<int k_extent>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    swap_rows(T* TDLS_RESTRICT t, int k, int r) noexcept {
        if constexpr (unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int row = 0; row < k_extent; ++row) {
                if (row == r) {
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < k_extent; ++j) {
                        const T tmp            = t[k * tile_size + j];
                        t[k * tile_size + j]   = t[row * tile_size + j];
                        t[row * tile_size + j] = tmp;
                    }
                }
            }
        } else if constexpr (unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int row = 0; row < k_extent; ++row) {
                if (row == r) {
                    for (int j = 0; j < k_extent; ++j) {
                        const T tmp            = t[k * tile_size + j];
                        t[k * tile_size + j]   = t[row * tile_size + j];
                        t[row * tile_size + j] = tmp;
                    }
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int row = 0; row < k_extent; ++row) {
                if (row == r) {
                    TDLS_NO_UNROLL
                    for (int j = 0; j < k_extent; ++j) {
                        const T tmp            = t[k * tile_size + j];
                        t[k * tile_size + j]   = t[row * tile_size + j];
                        t[row * tile_size + j] = tmp;
                    }
                }
            }
        }
    }

    /// \brief B := L^-1 B, with L the unit lower part of the factored
    /// diagonal tile. L is KDxKD, B is KDxC.
    /// \tparam diag_extent extent of the factored diagonal tile
    /// \tparam col_extent  column extent of B
    /// \param[in]     lu factored diagonal tile (L\\U)
    /// \param[in,out] B  updated register tile
    template<int diag_extent, int col_extent>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    trsm_left_unit(const T* TDLS_RESTRICT lu, T* TDLS_RESTRICT B) noexcept {
        if constexpr (unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int k = 0; k < diag_extent; ++k) {
                TDLS_FORCE_UNROLL
                for (int i = k + 1; i < diag_extent; ++i) {
                    const T L_ik = lu[i * tile_size + k];
                    TDLS_FORCE_UNROLL
                    for (int j = 0; j < col_extent; ++j)
                        B[i * tile_size + j] -= L_ik * B[k * tile_size + j];
                }
            }
        } else if constexpr (unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int k = 0; k < diag_extent; ++k) {
                for (int i = k + 1; i < diag_extent; ++i) {
                    const T L_ik = lu[i * tile_size + k];
                    for (int j = 0; j < col_extent; ++j)
                        B[i * tile_size + j] -= L_ik * B[k * tile_size + j];
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int k = 0; k < diag_extent; ++k) {
                TDLS_NO_UNROLL
                for (int i = k + 1; i < diag_extent; ++i) {
                    const T L_ik = lu[i * tile_size + k];
                    TDLS_NO_UNROLL
                    for (int j = 0; j < col_extent; ++j)
                        B[i * tile_size + j] -= L_ik * B[k * tile_size + j];
                }
            }
        }
    }

    /// \brief B := B U^-1, with U the upper part of the factored diagonal
    /// tile. U is KDxKD, B is RxKD.
    ///
    /// The diagonal of `lu` must already hold the pivot RECIPROCALS: no
    /// divisions here.
    /// \tparam diag_extent extent of the factored diagonal tile
    /// \tparam row_extent  row extent of B
    /// \tparam single_rounding whether the multiply-adds are fused explicitly
    ///         where the target has the instruction
    /// \param[in]     lu factored diagonal tile (L\\U, reciprocal diagonal)
    /// \param[in,out] B  updated register tile
    template<int diag_extent, int row_extent, bool single_rounding = false>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    trsm_right(const T* TDLS_RESTRICT lu, T* TDLS_RESTRICT B) noexcept {
        if constexpr (unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int k = 0; k < diag_extent; ++k) {
                const T U_kk_inv = lu[k * tile_size + k];
                TDLS_FORCE_UNROLL
                for (int i = 0; i < row_extent; ++i)
                    B[i * tile_size + k] *= U_kk_inv;
                TDLS_FORCE_UNROLL
                for (int j = k + 1; j < diag_extent; ++j) {
                    const T U_kj = lu[k * tile_size + j];
                    TDLS_FORCE_UNROLL
                    for (int i = 0; i < row_extent; ++i)
                        TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, B[i * tile_size + j],
                                                     B[i * tile_size + k], U_kj);
                }
            }
        } else if constexpr (unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int k = 0; k < diag_extent; ++k) {
                const T U_kk_inv = lu[k * tile_size + k];
                for (int i = 0; i < row_extent; ++i)
                    B[i * tile_size + k] *= U_kk_inv;
                for (int j = k + 1; j < diag_extent; ++j) {
                    const T U_kj = lu[k * tile_size + j];
                    for (int i = 0; i < row_extent; ++i)
                        TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, B[i * tile_size + j],
                                                     B[i * tile_size + k], U_kj);
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int k = 0; k < diag_extent; ++k) {
                const T U_kk_inv = lu[k * tile_size + k];
                TDLS_NO_UNROLL
                for (int i = 0; i < row_extent; ++i)
                    B[i * tile_size + k] *= U_kk_inv;
                TDLS_NO_UNROLL
                for (int j = k + 1; j < diag_extent; ++j) {
                    const T U_kj = lu[k * tile_size + j];
                    TDLS_NO_UNROLL
                    for (int i = 0; i < row_extent; ++i)
                        TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, B[i * tile_size + j],
                                                     B[i * tile_size + k], U_kj);
                }
            }
        }
    }

    /// \brief Ct -= At*Bt with per-element dot-product accumulation.
    /// At is RxK, Bt is KxC, Ct is RxC.
    /// \tparam row_extent row extent of Ct and At
    /// \tparam col_extent column extent of Ct and Bt
    /// \tparam k_extent   inner extent (columns of At, rows of Bt)
    /// \tparam single_rounding whether the multiply-adds are fused explicitly
    ///         where the target has the instruction
    /// \param[in,out] Ct accumulator tile
    /// \param[in]     At left factor tile
    /// \param[in]     Bt right factor tile
    template<int row_extent, int col_extent, int k_extent, bool single_rounding = false>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    gemm_sub(T* TDLS_RESTRICT Ct, const T* TDLS_RESTRICT At, const T* TDLS_RESTRICT Bt) noexcept {
        if constexpr (unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                TDLS_FORCE_UNROLL
                for (int j = 0; j < col_extent; ++j) {
                    T sum = T(0);
                    TDLS_FORCE_UNROLL
                    for (int k = 0; k < k_extent; ++k)
                        TDLS_DETAIL_ADD_PRODUCT(single_rounding, sum, At[i * tile_size + k],
                                                Bt[k * tile_size + j]);
                    Ct[i * tile_size + j] -= sum;
                }
            }
        } else if constexpr (unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = 0; i < row_extent; ++i) {
                for (int j = 0; j < col_extent; ++j) {
                    T sum = T(0);
                    for (int k = 0; k < k_extent; ++k)
                        TDLS_DETAIL_ADD_PRODUCT(single_rounding, sum, At[i * tile_size + k],
                                                Bt[k * tile_size + j]);
                    Ct[i * tile_size + j] -= sum;
                }
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = 0; i < row_extent; ++i) {
                TDLS_NO_UNROLL
                for (int j = 0; j < col_extent; ++j) {
                    T sum = T(0);
                    TDLS_NO_UNROLL
                    for (int k = 0; k < k_extent; ++k)
                        TDLS_DETAIL_ADD_PRODUCT(single_rounding, sum, At[i * tile_size + k],
                                                Bt[k * tile_size + j]);
                    Ct[i * tile_size + j] -= sum;
                }
            }
        }
    }
};

} // namespace tdls
