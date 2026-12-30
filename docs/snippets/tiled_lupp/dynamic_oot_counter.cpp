/// \file
/// \brief Documentation snippet: the out-of-tile counter, runtime dimension.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.

#include <vector>

#include <tdls/tdls.hpp>

#include "check.hpp"

int main() {
    const int n                        = 5;
    std::vector<double> A              = {1e-12, 1, 0, 0, 1, 2e-12, 6, 1, 0, 0, 3, 1, 7,
                                          1,     0, 0, 0, 1, 8,     1, 0, 0, 0, 1, 9};
    const std::vector<double> b        = {7, 15, 27, 40, 49};
    const std::vector<double> expected = {0, 2, 3, 4, 5};
    std::vector<double> x(n);

    // snippet begin
    constexpr auto config = tdls::TiledLUppConfig<double>{.tile_size = 2};
    using Solver          = tdls::TiledLUppSolverDynamic<double, config>;

    std::vector<int> piv(n);

    // one more argument: the number of pivots taken from a row under the tile
    int oot_count;
    if (!Solver::factorize(n, A.data(), 1, piv.data(), 1, oot_count)) return 1;

    const bool took_row_2 = oot_count == 1 && piv[0] == 2;
    // snippet end

    if (!took_row_2) return 1;
    Solver::substitute(n, A.data(), 1, piv.data(), 1, b.data(), x.data(), 1);
    return snippets::check(x.data(), expected.data(), n);
}
