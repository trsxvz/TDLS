/// \file
/// \brief Body of tdls::TiledLUppTileOperations, compiled once per value of
/// the inline_functions knob.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Not a header: included by solvers/tiled_lupp/tile_operations.hpp through
/// solvers/foreach_inlining_policy.inc, which documents the two macros
/// read here, TDLS_DETAIL_INLINING_VALUE and TDLS_DETAIL_INLINING_POLICY.

#if !defined(TDLS_DETAIL_INLINING_VALUE) || !defined(TDLS_DETAIL_INLINING_POLICY)
#error                                                                                             \
    "tile_operations_body.inc is a body file: include <tdls/solvers/tiled_lupp/tile_operations.hpp>"
#endif

namespace tdls {

/// \brief The micro-kernels of TiledLUppTileOperations under one inlining policy.
/// \tparam T            scalar type
/// \tparam tile_size    tile size (int, row stride of the register tiles)
/// \tparam unroll_loops unroll knob, forwarded from the TiledLUpp solver configuration
template<typename T, int tile_size, CodegenPolicy unroll_loops>
struct TiledLUppTileOperations<T, tile_size, unroll_loops, TDLS_DETAIL_INLINING_VALUE>
    : TileOperations<T, tile_size, unroll_loops, TDLS_DETAIL_INLINING_VALUE> {

    /// \brief Gaussian elimination of column k inside the diagonal tile.
    ///
    /// Scales the sub-column by 1/pivot and updates the trailing block.
    /// Extents <row_extent, col_extent> bound the active part of the tile.
    /// The RECIPROCAL of the pivot is stored at the diagonal slot: every
    /// downstream consumer (trsm_right, backward substitution, out-of-tile
    /// replays) multiplies instead of dividing. The division is paid once
    /// here, where it already had to happen.
    /// \tparam row_extent active row extent of the tile
    /// \tparam col_extent active column extent of the tile
    /// \tparam single_rounding whether the multiply-adds are fused explicitly
    ///         where the target has the instruction
    /// \param[in,out] t register tile
    /// \param[in]     k column to eliminate
    template<int row_extent, int col_extent, bool single_rounding = false>
    TDLS_HOST_DEVICE TDLS_DETAIL_INLINING_POLICY static constexpr void
    eliminate_column(T* TDLS_RESTRICT t, int k) noexcept {
        const T inv_pivot    = T(1) / t[k * tile_size + k];
        t[k * tile_size + k] = inv_pivot;
        if constexpr (unroll_loops == CodegenPolicy::Forced) {
            TDLS_FORCE_UNROLL
            for (int i = k + 1; i < row_extent; ++i) {
                t[i * tile_size + k] *= inv_pivot;
                TDLS_FORCE_UNROLL
                for (int j = k + 1; j < col_extent; ++j)
                    TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, t[i * tile_size + j],
                                                 t[i * tile_size + k], t[k * tile_size + j]);
            }
        } else if constexpr (unroll_loops == CodegenPolicy::CompilerChoice) {
            for (int i = k + 1; i < row_extent; ++i) {
                t[i * tile_size + k] *= inv_pivot;
                for (int j = k + 1; j < col_extent; ++j)
                    TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, t[i * tile_size + j],
                                                 t[i * tile_size + k], t[k * tile_size + j]);
            }
        } else {
            TDLS_NO_UNROLL
            for (int i = k + 1; i < row_extent; ++i) {
                t[i * tile_size + k] *= inv_pivot;
                TDLS_NO_UNROLL
                for (int j = k + 1; j < col_extent; ++j)
                    TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, t[i * tile_size + j],
                                                 t[i * tile_size + k], t[k * tile_size + j]);
            }
        }
    }
};

} // namespace tdls
