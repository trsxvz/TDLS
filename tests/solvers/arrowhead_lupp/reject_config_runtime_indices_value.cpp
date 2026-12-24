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
/// compile-time ArrowheadLUpp solver on the values of runtime_indices
/// (Forced belongs to unroll_loops and inline_functions: the solver would
/// take it for Indexed without a word).

#include <tdls/tdls.hpp>

namespace {

constexpr auto shape = tdls::ArrowheadShape{6, 2, 3, 0};
constexpr auto config =
    tdls::ArrowheadLUppConfig<double>{.runtime_indices = tdls::CodegenPolicy::Forced};

} // namespace

int main() {
    double M[1024] = {};
    double w[1024] = {};
    double y[64]   = {};
    using Solver   = tdls::ArrowheadLUppSolverStatic<double, shape, config>;
    return Solver::solve_inplace<true, true, true>(M, 1, w, 1, y, 1) ? 0 : 1;
}
