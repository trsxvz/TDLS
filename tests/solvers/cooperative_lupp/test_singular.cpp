/// \file
/// \brief Suite of the singularity verdicts.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The solver declares a matrix singular when the best pivot of a column
/// does not reach the singularity floor (numeric_limits::min() by
/// default: a zero or subnormal pivot) or is not finite, the criterion of
/// the reference solver and of the TiledLUpp solvers. A matrix that holds
/// a NaN or an infinite, or whose elimination overflows, is thus refused
/// as well. On a set of structurally singular constructions (zero column
/// at several positions, zero row, all-zero matrix, fully subnormal
/// matrix), on a NaN and on an infinite of each sign planted at every
/// position in turn, on an elimination that overflows and on solvable
/// extreme cases (uniformly tiny but normal entries, pivots at the
/// largest finite value), the verdicts of solve(), solve_inplace() and
/// factorize() of both solvers must match the reference and be uniform
/// across the threads of the group, on the sequential path, on a full
/// group and on a group with a mixed slot, under both row interchanges.
/// The three values are planted again under the threshold of LAPACK. The
/// verdict is returned after a full sequence of barriers, never by an
/// early exit, so every path also runs to completion on a singular
/// matrix.

#include <algorithm>
#include <limits>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "group_runner.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

constexpr int N = 12;

/// \brief Checks the verdicts of every path under one mapping.
/// \tparam rows_per_thread rows held by each thread
/// \tparam interchange     row interchanges
/// \tparam lapack          relative_pivot_threshold of 1, the pivot choice
///                         of LAPACK, instead of the default
/// \tparam indices         runtime_indices
/// \param[in] A0       matrix, contiguous row-major
/// \param[in] b0       right-hand side
/// \param[in] solvable expected verdict
template<int rows_per_thread, tdls::RowInterchange interchange = tdls::RowInterchange::Logical,
         bool lapack = false, tdls::CodegenPolicy indices = tdls::CodegenPolicy::Tested>
void check_mapping(const double* A0, const double* b0, const bool solvable) {
    constexpr auto config = [] {
        tdls::CooperativeLUppConfig<double> c;
        c.rows_per_thread = rows_per_thread;
        c.row_interchange = interchange;
        c.unroll_loops    = tdls_tests::test_unroll<N, rows_per_thread>;
        c.runtime_indices = indices;
        if (lapack) c.relative_pivot_threshold = 1.0;
        return c;
    }();
    using Runner = tdls_tests::GroupRunner<double, N, config, false, false, false>;
    std::vector<double> A_out(N * N), x(N);
    std::vector<int> piv(N);
    tdls_tests::for_paths<tdls_tests::Path::combined, tdls_tests::Path::fused,
                          tdls_tests::Path::split>([&](auto tag) {
        constexpr auto path = decltype(tag)::value;
        bool uniform        = false;
        const bool ok =
            Runner::template run<path>(A0, b0, A_out.data(), piv.data(), x.data(), uniform);
        TDLS_CHECK(uniform);
        TDLS_CHECK(ok == solvable);
    });
}

/// \brief Checks the verdicts of every path of the dynamic solver under
/// one mapping.
/// \tparam rows_per_thread rows held by each thread
/// \tparam interchange     row interchanges
/// \tparam lapack          relative_pivot_threshold of 1, the pivot choice
///                         of LAPACK, instead of the default
/// \param[in] A0       matrix, contiguous row-major
/// \param[in] b0       right-hand side
/// \param[in] solvable expected verdict
template<int rows_per_thread, tdls::RowInterchange interchange = tdls::RowInterchange::Logical,
         bool lapack = false>
void check_mapping_dynamic(const double* A0, const double* b0, const bool solvable) {
    constexpr auto config = [] {
        tdls::CooperativeLUppConfig<double> c;
        c.rows_per_thread = rows_per_thread;
        c.row_interchange = interchange;
        if (lapack) c.relative_pivot_threshold = 1.0;
        return c;
    }();
    using Runner = tdls_tests::DynamicGroupRunner<double, config>;
    std::vector<double> A_out(N * N), x(N);
    std::vector<int> piv(N);
    tdls_tests::for_paths<tdls_tests::Path::combined, tdls_tests::Path::fused,
                          tdls_tests::Path::split>([&](auto tag) {
        constexpr auto path = decltype(tag)::value;
        bool uniform        = false;
        const bool ok =
            Runner::template run<path>(N, A0, b0, A_out.data(), piv.data(), x.data(), uniform);
        TDLS_CHECK(uniform);
        TDLS_CHECK(ok == solvable);
    });
}

/// \brief Runs every mapping of both solvers and the reference on one
/// contiguous system and checks that every verdict matches the
/// expectation: one thread for the whole system, four full threads and a
/// group with a mixed slot, each under both row interchanges, and under
/// both values of runtime_indices under the physical ones, where the knob
/// acts.
/// \param[in] A0       matrix, contiguous row-major
/// \param[in] b0       right-hand side
/// \param[in] solvable expected verdict
void check_verdicts(const double* A0, const double* b0, const bool solvable) {
    constexpr auto physical = tdls::RowInterchange::Physical;
    check_mapping<N>(A0, b0, solvable);
    check_mapping<3>(A0, b0, solvable);
    check_mapping<5>(A0, b0, solvable);
    check_mapping_dynamic<N>(A0, b0, solvable);
    check_mapping_dynamic<3>(A0, b0, solvable);
    check_mapping_dynamic<5>(A0, b0, solvable);
    check_mapping<N, physical>(A0, b0, solvable);
    check_mapping<3, physical>(A0, b0, solvable);
    check_mapping<5, physical>(A0, b0, solvable);
    check_mapping_dynamic<N, physical>(A0, b0, solvable);
    check_mapping_dynamic<3, physical>(A0, b0, solvable);
    check_mapping_dynamic<5, physical>(A0, b0, solvable);
    constexpr auto indexed = tdls::CodegenPolicy::Indexed;
    check_mapping<N, physical, false, indexed>(A0, b0, solvable);
    check_mapping<3, physical, false, indexed>(A0, b0, solvable);
    check_mapping<5, physical, false, indexed>(A0, b0, solvable);

    std::vector<double> A(A0, A0 + N * N), xr(N);
    std::vector<int> piv(N);
    const bool ok_ref = tdls_tests::reference_solve(A.data(), piv.data(), b0, xr.data(), N);
    TDLS_CHECK(ok_ref == solvable);
}

} // namespace

TDLS_TEST_CASE("cooperativelupp/singular/zero-column-first") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 660100, 0.5);
    tdls_tests::zero_column(batch, 0, 0);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("cooperativelupp/singular/zero-column-middle") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 660200, 0.5);
    tdls_tests::zero_column(batch, 0, 5);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("cooperativelupp/singular/zero-column-last") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 660300, 0.5);
    tdls_tests::zero_column(batch, 0, N - 1);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("cooperativelupp/singular/zero-row") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 660400, 0.5);
    for (int j = 0; j < N; ++j)
        batch.matrix(0)[3 * N + j] = 0.0;
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("cooperativelupp/singular/all-zero-matrix") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 660500, 0.5);
    std::fill(batch.matrix(0), batch.matrix(0) + N * N, 0.0);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("cooperativelupp/singular/subnormal-matrix") {
    // Every entry is subnormal, so every pivot candidate is below the
    // singularity floor (MAGMA's exact zero test would accept them).
    auto batch = tdls_tests::make_batch<double>(N, 1, 660600, 1e-310);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("cooperativelupp/singular/tiny-but-normal-matrix-is-solvable") {
    // Uniformly tiny normal entries stay well above the floor: a small
    // scale is not a singularity.
    auto batch = tdls_tests::make_batch<double>(N, 1, 660700, 1e-30);
    check_verdicts(batch.matrix(0), batch.rhs(0), true);
}

TDLS_TEST_CASE("cooperativelupp/singular/largest-finite-pivots-are-solvable") {
    // Every pivot is the largest finite value: accepted.
    auto batch = tdls_tests::make_batch<double>(N, 1, 660710, 0.5);
    tdls_tests::scaled_identity(batch, 0, std::numeric_limits<double>::max());
    check_verdicts(batch.matrix(0), batch.rhs(0), true);
}

TDLS_TEST_CASE("cooperativelupp/singular/overflow-in-the-elimination") {
    // Finite entries only: pivot k + 1 is twice the largest finite value.
    for (int k = 0; k < N - 1; ++k) {
        auto batch = tdls_tests::make_batch<double>(N, 1, 660720, 0.5);
        tdls_tests::overflowing_pivot(batch, 0, k);
        check_verdicts(batch.matrix(0), batch.rhs(0), false);
    }
}

TDLS_TEST_CASE("cooperativelupp/singular/not-finite-at-every-position") {
    // In its column, an infinite is the largest candidate. A NaN in place
    // stops the search and keeps the pivot, under every threshold.
    // Elsewhere the value spreads to its row and to the rows below until
    // one of them comes in place. Either way the pivot is refused.
    auto batch = tdls_tests::make_batch<double>(N, 1, 660800, 0.5);
    for (int e = 0; e < N * N; ++e) {
        const double kept = batch.matrix(0)[e];
        for (const double value : tdls_tests::not_finite<double>) {
            batch.matrix(0)[e] = value;
            check_verdicts(batch.matrix(0), batch.rhs(0), false);
        }
        batch.matrix(0)[e] = kept;
    }
}

TDLS_TEST_CASE("cooperativelupp/singular/not-finite-under-the-threshold-of-lapack") {
    // With relative_pivot_threshold = 1 the row in place keeps the pivot
    // only when it holds the largest magnitude: another branch of the
    // pivot choice. The matrix is accepted without the planted value.
    constexpr auto logical  = tdls::RowInterchange::Logical;
    constexpr auto physical = tdls::RowInterchange::Physical;
    auto batch              = tdls_tests::make_batch<double>(N, 1, 660900, 0.5);
    // Case 3 * N * N stands for the matrix without a planted value.
    for (int e = 0; e <= 3 * N * N; ++e) {
        const bool solvable = e == 3 * N * N;
        const double kept   = solvable ? 0.0 : batch.matrix(0)[e / 3];
        if (!solvable) batch.matrix(0)[e / 3] = tdls_tests::not_finite<double>[e % 3];
        check_mapping<5, logical, true>(batch.matrix(0), batch.rhs(0), solvable);
        check_mapping<5, physical, true>(batch.matrix(0), batch.rhs(0), solvable);
        check_mapping<5, physical, true, tdls::CodegenPolicy::Indexed>(batch.matrix(0),
                                                                       batch.rhs(0), solvable);
        check_mapping_dynamic<3, logical, true>(batch.matrix(0), batch.rhs(0), solvable);
        check_mapping_dynamic<3, physical, true>(batch.matrix(0), batch.rhs(0), solvable);
        if (!solvable) batch.matrix(0)[e / 3] = kept;
    }
}

TDLS_TEST_MAIN
