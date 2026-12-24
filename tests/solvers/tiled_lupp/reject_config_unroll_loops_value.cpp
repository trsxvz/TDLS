/// \file
/// \brief Negative compilation test: a configuration whose unroll_loops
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
/// compile-time TiledLUpp solver on the values of unroll_loops (Tested
/// belongs to runtime_indices: the three-branch unrolling would take it for
/// Forbidden without a word).

#include <tdls/tdls.hpp>

namespace {

constexpr auto config = tdls::TiledLUppConfig<double>{.unroll_loops = tdls::CodegenPolicy::Tested};

} // namespace

int main() {
    double M[81];
    double y[9];
    int piv[9];
    using Solver = tdls::TiledLUppSolverStatic<double, 9, config>;
    return Solver::solve_inplace<true, true, true>(M, 1, piv, 1, y, 1) ? 0 : 1;
}
