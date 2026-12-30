/// \file
/// \brief Documentation snippet: two configurations of the same factor format.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.

#include <tdls/tdls.hpp>

#include "check.hpp"

int main() {
    double A[6 * 6]          = {8, 1, 0, 0, 2, 0, 1, 8, 1, 0, 0, 2, 0, 1, 8, 1, 0, 0,
                                0, 0, 1, 8, 1, 0, 2, 0, 0, 1, 8, 1, 0, 2, 0, 0, 1, 8};
    double y[6]              = {20, 32, 30, 40, 52, 57};
    const double expected[6] = {1, 2, 3, 4, 5, 6};

    // snippet begin
    constexpr auto factorization = tdls::TiledLUppConfig<double>{.tile_size = 4};
    constexpr auto substitution  = tdls::TiledLUppConfig<double>{.tile_size = 3};
    static_assert(tdls::same_factor_format(factorization, substitution));

    using Factorization = tdls::TiledLUppSolverStatic<double, 6, factorization>;
    using Substitution  = tdls::TiledLUppSolverStatic<double, 6, substitution>;

    int piv[6];

    // the factors written in tiles of 4 are read in tiles of 3
    const bool ok = Factorization::factorize<true, true>(A, 1, piv, 1);
    if (ok) Substitution::substitute_inplace<true, true, true>(A, 1, piv, 1, y, 1);
    // snippet end

    return ok ? snippets::check(y, expected, 6) : 1;
}
