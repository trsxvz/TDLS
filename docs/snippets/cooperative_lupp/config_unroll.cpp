/// \file
/// \brief Documentation snippet: the unroll policy.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.

#include <cstring>

#include <tdls/tdls.hpp>

#include "check.hpp"

int main() {
    double A_unrolled[4 * 4] = {4, 1, 0, 2, 1, 5, 1, 0, 0, 1, 6, 1, 2, 0, 1, 7};
    double A_rolled[4 * 4]   = {4, 1, 0, 2, 1, 5, 1, 0, 0, 1, 6, 1, 2, 0, 1, 7};
    double y_unrolled[4]     = {14, 14, 24, 33};
    double y_rolled[4]       = {14, 14, 24, 33};
    const double expected[4] = {1, 2, 3, 4};

    // snippet begin
    constexpr auto unrolled = tdls::CooperativeLUppConfig<double>{.rows_per_thread = 4};
    constexpr auto rolled   = tdls::CooperativeLUppConfig<double>{
        .rows_per_thread = 4, .unroll_loops = tdls::CodegenPolicy::CompilerChoice};
    using Unrolled = tdls::CooperativeLUppSolverStatic<double, 4, unrolled>;
    using Rolled   = tdls::CooperativeLUppSolverStatic<double, 4, rolled>;

    double work[Unrolled::workspace_size];
    int piv[4];

    // no unroll pragma: the same values when the compiler contracts multiply-adds alike,
    // smaller code and faster builds, the choice for CPU code
    const bool ok1 =
        Unrolled::solve_inplace<true, true, true>(0, A_unrolled, 1, piv, 1, y_unrolled, 1, work);
    const bool ok2 =
        Rolled::solve_inplace<true, true, true>(0, A_rolled, 1, piv, 1, y_rolled, 1, work);
    // snippet end

    if (!ok1 || !ok2) return 1;
    if (std::memcmp(y_unrolled, y_rolled, sizeof y_rolled) != 0) return 1;
    return snippets::check(y_rolled, expected, 4);
}
