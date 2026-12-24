/// \file
/// \brief Negative compilation test: a configuration whose runtime_indices
/// holds a value of another knob must be rejected by the compile-time
/// solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// This translation unit must NOT compile. ctest builds it on purpose and
/// passes only when the compiler emits the contract diagnostic of the
/// compile-time TiledLUpp solver on the values of runtime_indices (Forced
/// belongs to unroll_loops and inline_functions: the solver would take it
/// for Indexed without a word).

#include <tdls/tdls.hpp>

namespace {

constexpr auto config =
    tdls::TiledLUppConfig<double>{.runtime_indices = tdls::CodegenPolicy::Forced};

} // namespace

int main() {
    double M[81];
    double y[9];
    int piv[9];
    using Solver = tdls::TiledLUppSolverStatic<double, 9, config>;
    return Solver::solve_inplace<true, true, true>(M, 1, piv, 1, y, 1) ? 0 : 1;
}
