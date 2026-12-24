/// \file
/// \brief Negative compilation test: a configuration whose runtime_indices
/// holds a value of another knob must be rejected by the run-time solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// This translation unit must NOT compile. ctest builds it on purpose and
/// passes only when the compiler emits the contract diagnostic of the
/// run-time CooperativeLUpp solver on the values of runtime_indices (Forced
/// belongs to unroll_loops and inline_functions: the run-time solver
/// ignores runtime_indices and still checks its value).

#include <tdls/tdls.hpp>

namespace {

constexpr auto config = tdls::CooperativeLUppConfig<double>{
    .rows_per_thread = 9, .runtime_indices = tdls::CodegenPolicy::Forced};

} // namespace

int main() {
    double M[81] = {};
    double y[9]  = {};
    double work[64];
    int piv[9];
    using Solver = tdls::CooperativeLUppSolverDynamic<double, config>;
    return Solver::solve_inplace(9, 0, M, 1, piv, 1, y, 1, work, tdls::NoSync{}) ? 0 : 1;
}
