/// \file
/// \brief Documentation snippet: the search of the pivots.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.

#include <tdls/tdls.hpp>

#include "check.hpp"

int main() {
    const double A0[4 * 4]   = {1e-7, 1, 0, 2, 1e-6, 5, 1, 0, 1, 1, 6, 1, 3, 0, 1, 7};
    const double b0[4]       = {10, 13, 24, 31};
    const double expected[4] = {0, 2, 3, 4};
    double A1[4 * 4], A2[4 * 4], A3[4 * 4], y1[4], y2[4], y3[4];
    for (int k = 0; k < 4 * 4; ++k)
        A1[k] = A2[k] = A3[k] = A0[k];
    for (int i = 0; i < 4; ++i)
        y1[i] = y2[i] = y3[i] = b0[i];

    // snippet begin
    using tdls::PivotSearchPolicy;
    constexpr auto in_tile =
        tdls::TiledLUppConfig<double>{.tile_size = 2, .pivot_search = PivotSearchPolicy::InTile};
    constexpr auto deferred  = tdls::TiledLUppConfig<double>{.tile_size = 2}; // InColumnDeferred
    constexpr auto immediate = tdls::TiledLUppConfig<double>{
        .tile_size = 2, .pivot_search = PivotSearchPolicy::InColumnImmediate};

    using InTile    = tdls::TiledLUppSolverStatic<double, 4, in_tile>;
    using Deferred  = tdls::TiledLUppSolverStatic<double, 4, deferred>;
    using Immediate = tdls::TiledLUppSolverStatic<double, 4, immediate>;

    int piv1[4], piv2[4], piv3[4];
    const bool ok1 = InTile::solve_inplace<true, true, true>(A1, 1, piv1, 1, y1, 1);
    const bool ok2 = Deferred::solve_inplace<true, true, true>(A2, 1, piv2, 1, y2, 1);
    const bool ok3 = Immediate::solve_inplace<true, true, true>(A3, 1, piv3, 1, y3, 1);

    // in the tile, 1e-6 is acceptable: row 1; in the whole column, the largest entry: row 3
    const bool rows = piv1[0] == 1 && piv2[0] == 3 && piv3[0] == 3;
    // snippet end

    if (!ok1 || !ok2 || !ok3 || !rows) return 1;
    return snippets::check(y1, expected, 4, 1e-8) | snippets::check(y2, expected, 4) |
           snippets::check(y3, expected, 4);
}
