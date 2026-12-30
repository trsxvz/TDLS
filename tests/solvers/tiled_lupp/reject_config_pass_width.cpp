/// \file
/// \brief Negative compilation test: a configuration whose pass_width is
/// negative must be rejected by the compile-time solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// This translation unit must NOT compile. ctest builds it on purpose and
/// passes only when the compiler emits the contract diagnostic of the
/// compile-time TiledLUpp solver on pass_width. The call has one
/// right-hand side: the solver checks the value even where it ignores it.

#include <tdls/tdls.hpp>

namespace {

constexpr auto config = tdls::TiledLUppConfig<double>{.pass_width = -1};

} // namespace

int main() {
    double M[81];
    double y[9];
    int piv[9];
    using Solver = tdls::TiledLUppSolverStatic<double, 9, config>;
    return Solver::solve_inplace<true, true, true>(M, 1, piv, 1, y, 1) ? 0 : 1;
}
