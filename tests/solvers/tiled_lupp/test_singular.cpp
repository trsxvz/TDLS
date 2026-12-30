/// \file
/// \brief Suite of the singularity verdicts.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The solvers declare a matrix singular when the best available pivot
/// does not reach the singularity floor (numeric_limits::min() by
/// default: a zero or subnormal pivot) or is not finite, mirroring the
/// reference solver. A matrix that holds a NaN or an infinite, or whose
/// elimination overflows, is thus refused as well. On a set of
/// structurally singular constructions (zero column at several positions,
/// zero row, all-zero matrix, fully subnormal matrix), on a NaN and on an
/// infinite of each sign planted at every position in turn, on an
/// elimination that overflows and on solvable extreme cases (uniformly
/// tiny but normal entries, pivots at the largest finite value), the
/// verdicts of both TiledLUpp solvers and of the reference must all
/// agree, under both row interchanges, both schedules and the three
/// values of pivot_search, with several tiles, a partial last tile and a
/// single tile. The three values are planted again under the other knobs
/// that steer the pivot choice (layout, relative threshold, scan to the
/// best candidate), in single and double precision, through every other
/// entry point that returns a verdict.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

constexpr int N = 12;

/// \brief Runs both solvers under one configuration on one contiguous
/// system and checks that their verdicts match the expectation.
/// \tparam interchange row interchanges
/// \tparam tile        tile size
/// \tparam schedule    schedule
/// \tparam indices     runtime_indices
/// \tparam search      pivot_search
/// \param[in] A0       matrix, contiguous row-major
/// \param[in] b0       right-hand side
/// \param[in] solvable expected verdict
template<tdls::RowInterchange interchange, int tile, tdls::Schedule schedule,
         tdls::CodegenPolicy indices    = tdls::CodegenPolicy::Tested,
         tdls::PivotSearchPolicy search = tdls::PivotSearchPolicy::InTile>
void check_config(const double* A0, const double* b0, const bool solvable) {
    constexpr auto config = tdls::TiledLUppConfig<double>{.tile_size       = tile,
                                                          .schedule        = schedule,
                                                          .row_interchange = interchange,
                                                          .pivot_search    = search,
                                                          .runtime_indices = indices};
    std::vector<double> A(N * N), x(N);
    std::vector<int> piv(N);

    std::copy(A0, A0 + N * N, A.begin());
    const bool ok_static =
        tdls::TiledLUppSolverStatic<double, N, config>::template solve<false, false, false>(
            A.data(), 1, piv.data(), 1, b0, x.data(), 1);
    TDLS_CHECK(ok_static == solvable);

    std::copy(A0, A0 + N * N, A.begin());
    const bool ok_dynamic = tdls::TiledLUppSolverDynamic<double, config>::solve(
        N, A.data(), 1, piv.data(), 1, b0, x.data(), 1);
    TDLS_CHECK(ok_dynamic == solvable);
}

/// \brief Runs both solvers under every configuration of the suite, and
/// the reference, on one contiguous system and checks that every verdict
/// matches the expectation: tiles of 3 (four full tiles) and of 5 (a
/// partial last tile) under both schedules, a single tile, each under
/// both row interchanges, the single tile under both values of
/// runtime_indices, which the local arrays of its kernel follow. These use
/// the search InTile. The searches of the whole column run on both tile
/// sizes and on a single tile.
/// \param[in] A0       matrix, contiguous row-major
/// \param[in] b0       right-hand side
/// \param[in] solvable expected verdict
void check_verdicts(const double* A0, const double* b0, const bool solvable) {
    constexpr auto logical  = tdls::RowInterchange::Logical;
    constexpr auto physical = tdls::RowInterchange::Physical;
    constexpr auto right    = tdls::Schedule::RightLooking;
    constexpr auto left     = tdls::Schedule::LeftLooking;
    check_config<logical, 3, right>(A0, b0, solvable);
    check_config<logical, 3, left>(A0, b0, solvable);
    check_config<logical, 5, right>(A0, b0, solvable);
    check_config<logical, 5, left>(A0, b0, solvable);
    check_config<logical, N, right>(A0, b0, solvable);
    check_config<physical, 3, right>(A0, b0, solvable);
    check_config<physical, 3, left>(A0, b0, solvable);
    check_config<physical, 5, right>(A0, b0, solvable);
    check_config<physical, 5, left>(A0, b0, solvable);
    check_config<physical, N, right>(A0, b0, solvable);
    check_config<logical, N, right, tdls::CodegenPolicy::Indexed>(A0, b0, solvable);
    check_config<physical, N, right, tdls::CodegenPolicy::Indexed>(A0, b0, solvable);

    constexpr auto tested    = tdls::CodegenPolicy::Tested;
    constexpr auto deferred  = tdls::PivotSearchPolicy::InColumnDeferred;
    constexpr auto immediate = tdls::PivotSearchPolicy::InColumnImmediate;
    check_config<logical, 3, right, tested, deferred>(A0, b0, solvable);
    check_config<physical, 3, left, tested, deferred>(A0, b0, solvable);
    check_config<logical, 5, left, tested, deferred>(A0, b0, solvable);
    check_config<physical, 5, right, tested, deferred>(A0, b0, solvable);
    check_config<logical, N, right, tested, deferred>(A0, b0, solvable);
    check_config<logical, 3, right, tested, immediate>(A0, b0, solvable);
    check_config<physical, 3, left, tested, immediate>(A0, b0, solvable);
    check_config<logical, 5, left, tested, immediate>(A0, b0, solvable);
    check_config<physical, 5, right, tested, immediate>(A0, b0, solvable);
    check_config<physical, N, right, tested, immediate>(A0, b0, solvable);

    std::vector<double> A(A0, A0 + N * N), xr(N);
    std::vector<int> piv(N);
    const bool ok_ref = tdls_tests::reference_solve(A.data(), piv.data(), b0, xr.data(), N);
    TDLS_CHECK(ok_ref == solvable);
}

/// \brief A NaN, then an infinite of each sign, at every position of a
/// matrix under one configuration of the knobs that steer the pivot choice:
/// factorize(), factorize_forward_inplace(), solve_inplace() and the solves
/// of two right-hand sides of both solvers must refuse the matrix, with
/// operands in memory, and solve_inplace() with caller-local ones as well.
/// They must accept the matrix without the planted value: a refusal for
/// another reason would hide a value that is accepted. Only the verdicts
/// are read: after a refusal the operands are unspecified.
/// \tparam T           scalar type
/// \tparam interchange row interchanges
/// \tparam tile        tile size
/// \tparam schedule    schedule
/// \tparam layout      layout of the matrix
/// \tparam largest     relative_pivot_threshold of 1, which takes the
///                     largest candidate, instead of 0.1
/// \tparam first       oot_first_acceptable
/// \tparam indices     runtime_indices
/// \tparam search      pivot_search
/// \param[in] seed generator seed
template<typename T, tdls::RowInterchange interchange, int tile, tdls::Schedule schedule,
         tdls::MatrixLayout layout, bool largest, bool first,
         tdls::CodegenPolicy indices    = tdls::CodegenPolicy::Tested,
         tdls::PivotSearchPolicy search = tdls::PivotSearchPolicy::InTile>
void check_not_finite_knobs(const std::uint64_t seed) {
    constexpr int n       = 7;
    constexpr auto config = [] {
        tdls::TiledLUppConfig<T> c;
        c.tile_size                = tile;
        c.schedule                 = schedule;
        c.row_interchange          = interchange;
        c.pivot_search             = search;
        c.layout                   = layout;
        c.oot_first_acceptable     = first;
        c.relative_pivot_threshold = largest ? T(1) : T(0.1);
        c.runtime_indices          = indices;
        return c;
    }();
    using Static  = tdls::TiledLUppSolverStatic<T, n, config>;
    using Dynamic = tdls::TiledLUppSolverDynamic<T, config>;
    auto batch    = tdls_tests::make_batch<T>(n, 1, seed, 0.5);
    T* const A0   = batch.matrix(0);
    std::vector<T> A(n * n), y(n), Y(2 * n), X(2 * n);
    std::vector<int> piv(n);
    // Case 3 * n * n stands for the matrix without a planted value.
    for (int e = 0; e <= 3 * n * n; ++e) {
        const bool solvable = e == 3 * n * n;
        const T kept        = solvable ? T(0) : A0[e / 3];
        if (!solvable) A0[e / 3] = tdls_tests::not_finite<T>[e % 3];
        int oot = 0;

        std::copy(A0, A0 + n * n, A.begin());
        const bool factorized_static =
            Static::template factorize<false, false>(A.data(), 1, piv.data(), 1, oot);
        TDLS_CHECK(factorized_static == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        std::copy(batch.rhs(0), batch.rhs(0) + n, y.begin());
        const bool solved_static = Static::template solve_inplace<false, false, false>(
            A.data(), 1, piv.data(), 1, y.data(), 1);
        TDLS_CHECK(solved_static == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        std::copy(batch.rhs(0), batch.rhs(0) + n, y.begin());
        const bool half_static = Static::template factorize_forward_inplace<false, false, false>(
            A.data(), 1, piv.data(), 1, y.data(), 1);
        TDLS_CHECK(half_static == solvable);

        T A_local[n * n], y_local[n];
        int piv_local[n];
        std::copy(A0, A0 + n * n, A_local);
        std::copy(batch.rhs(0), batch.rhs(0) + n, y_local);
        const bool solved_local =
            Static::template solve_inplace<true, true, true>(A_local, 1, piv_local, 1, y_local, 1);
        TDLS_CHECK(solved_local == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        const bool factorized_dynamic = Dynamic::factorize(n, A.data(), 1, piv.data(), 1, oot);
        TDLS_CHECK(factorized_dynamic == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        std::copy(batch.rhs(0), batch.rhs(0) + n, y.begin());
        const bool solved_dynamic =
            Dynamic::solve_inplace(n, A.data(), 1, piv.data(), 1, y.data(), 1);
        TDLS_CHECK(solved_dynamic == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        std::copy(batch.rhs(0), batch.rhs(0) + n, y.begin());
        const bool half_dynamic =
            Dynamic::factorize_forward_inplace(n, A.data(), 1, piv.data(), 1, y.data(), 1);
        TDLS_CHECK(half_dynamic == solvable);

        // Two right-hand sides, the same column twice.
        for (int i = 0; i < 2 * n; ++i)
            Y[i] = batch.rhs(0)[i % n];
        std::copy(A0, A0 + n * n, A.begin());
        const bool block_static = Static::template solve_multirhs<2, false, false, false>(
            A.data(), 1, piv.data(), 1, Y.data(), X.data(), 1, n);
        TDLS_CHECK(block_static == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        const bool block_dynamic =
            Dynamic::solve_multirhs(n, 2, A.data(), 1, piv.data(), 1, Y.data(), X.data(), 1, n);
        TDLS_CHECK(block_dynamic == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        X                         = Y;
        const bool inplace_static = Static::template solve_inplace_multirhs<2, false, false, false>(
            A.data(), 1, piv.data(), 1, X.data(), 1, n);
        TDLS_CHECK(inplace_static == solvable);

        std::copy(A0, A0 + n * n, A.begin());
        X = Y;
        const bool inplace_dynamic =
            Dynamic::solve_inplace_multirhs(n, 2, A.data(), 1, piv.data(), 1, X.data(), 1, n);
        TDLS_CHECK(inplace_dynamic == solvable);

        if (!solvable) A0[e / 3] = kept;
    }
}

} // namespace

TDLS_TEST_CASE("tiledlupp/singular/zero-column-first") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 180100, 0.5);
    tdls_tests::zero_column(batch, 0, 0);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("tiledlupp/singular/zero-column-middle") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 180200, 0.5);
    tdls_tests::zero_column(batch, 0, 5);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("tiledlupp/singular/zero-column-last") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 180300, 0.5);
    tdls_tests::zero_column(batch, 0, N - 1);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("tiledlupp/singular/zero-row") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 180400, 0.5);
    for (int j = 0; j < N; ++j)
        batch.matrix(0)[3 * N + j] = 0.0;
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("tiledlupp/singular/all-zero-matrix") {
    auto batch = tdls_tests::make_batch<double>(N, 1, 180500, 0.5);
    std::fill(batch.matrix(0), batch.matrix(0) + N * N, 0.0);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("tiledlupp/singular/subnormal-matrix") {
    // Every entry is subnormal, so every pivot candidate is below the
    // singularity floor.
    auto batch = tdls_tests::make_batch<double>(N, 1, 180600, 1e-310);
    check_verdicts(batch.matrix(0), batch.rhs(0), false);
}

TDLS_TEST_CASE("tiledlupp/singular/tiny-but-normal-matrix-is-solvable") {
    // Uniformly tiny normal entries stay well above the floor: a small
    // scale is not a singularity (this is the rationale of the
    // numeric_limits::min() criterion).
    auto batch = tdls_tests::make_batch<double>(N, 1, 180700, 1e-30);
    check_verdicts(batch.matrix(0), batch.rhs(0), true);
}

TDLS_TEST_CASE("tiledlupp/singular/largest-finite-pivots-are-solvable") {
    // Every pivot is the largest finite value: accepted.
    auto batch = tdls_tests::make_batch<double>(N, 1, 180710, 0.5);
    tdls_tests::scaled_identity(batch, 0, std::numeric_limits<double>::max());
    check_verdicts(batch.matrix(0), batch.rhs(0), true);
}

TDLS_TEST_CASE("tiledlupp/singular/overflow-in-the-elimination") {
    // Finite entries only: pivot k + 1 is twice the largest finite value,
    // in the tile of pivot k or in the next one.
    for (int k = 0; k < N - 1; ++k) {
        auto batch = tdls_tests::make_batch<double>(N, 1, 180720, 0.5);
        tdls_tests::overflowing_pivot(batch, 0, k);
        check_verdicts(batch.matrix(0), batch.rhs(0), false);
    }
}

TDLS_TEST_CASE("tiledlupp/singular/not-finite-at-every-position") {
    // Wherever the value sits, it reaches a pivot. In its column, an
    // infinite is the largest candidate and a NaN in place stops the
    // search. Elsewhere the value spreads to its row and to the rows below,
    // its product by zero being a NaN.
    auto batch = tdls_tests::make_batch<double>(N, 1, 180800, 0.5);
    for (int e = 0; e < N * N; ++e) {
        const double kept = batch.matrix(0)[e];
        for (const double value : tdls_tests::not_finite<double>) {
            batch.matrix(0)[e] = value;
            check_verdicts(batch.matrix(0), batch.rhs(0), false);
        }
        batch.matrix(0)[e] = kept;
    }
}

TDLS_TEST_CASE("tiledlupp/singular/not-finite-under-the-other-knobs") {
    constexpr auto logical  = tdls::RowInterchange::Logical;
    constexpr auto physical = tdls::RowInterchange::Physical;
    constexpr auto right    = tdls::Schedule::RightLooking;
    constexpr auto left     = tdls::Schedule::LeftLooking;
    constexpr auto row      = tdls::MatrixLayout::RowMajor;
    constexpr auto col      = tdls::MatrixLayout::ColMajor;
    // Two full tiles and a partial one, in single precision: every
    // combination of the schedule, the row interchanges and the layout,
    // the two thresholds and the two scans on half of them each.
    check_not_finite_knobs<float, logical, 3, right, row, false, true>(180900);
    check_not_finite_knobs<float, physical, 3, right, row, true, false>(180910);
    check_not_finite_knobs<float, logical, 3, left, row, true, true>(180920);
    check_not_finite_knobs<float, physical, 3, left, row, false, false>(180930);
    check_not_finite_knobs<float, logical, 3, right, col, true, false>(180940);
    check_not_finite_knobs<float, physical, 3, right, col, false, true>(180950);
    check_not_finite_knobs<float, logical, 3, left, col, false, false>(180960);
    check_not_finite_knobs<float, physical, 3, left, col, true, true>(180970);
    // A single tile under the left-looking schedule, in double precision.
    check_not_finite_knobs<double, logical, 7, left, row, true, false>(180980);
    check_not_finite_knobs<double, physical, 7, left, row, false, true>(180990);
    check_not_finite_knobs<double, logical, 7, left, col, false, true>(181000);
    check_not_finite_knobs<double, physical, 7, left, col, true, false>(181010);
    // runtime_indices = Indexed: the caller-local vectors on several tiles,
    // the local arrays of the kernel on a single tile.
    constexpr auto indexed = tdls::CodegenPolicy::Indexed;
    check_not_finite_knobs<float, logical, 3, right, row, false, true, indexed>(181020);
    check_not_finite_knobs<float, physical, 3, left, col, true, false, indexed>(181030);
    check_not_finite_knobs<double, logical, 7, left, row, true, false, indexed>(181040);
    check_not_finite_knobs<double, physical, 7, left, col, false, true, indexed>(181050);
    // The searches of the whole column, which ignore the scan: both
    // schedules, row interchanges, layouts and thresholds.
    constexpr auto tested    = tdls::CodegenPolicy::Tested;
    constexpr auto deferred  = tdls::PivotSearchPolicy::InColumnDeferred;
    constexpr auto immediate = tdls::PivotSearchPolicy::InColumnImmediate;
    check_not_finite_knobs<float, logical, 3, right, row, true, true, tested, deferred>(181060);
    check_not_finite_knobs<float, physical, 3, right, col, false, true, tested, deferred>(181070);
    check_not_finite_knobs<double, physical, 3, left, row, true, true, tested, deferred>(181080);
    check_not_finite_knobs<double, logical, 3, left, col, false, true, tested, deferred>(181090);
    check_not_finite_knobs<float, logical, 3, right, row, false, true, tested, immediate>(181100);
    check_not_finite_knobs<float, physical, 3, right, col, true, true, tested, immediate>(181110);
    check_not_finite_knobs<double, physical, 3, left, row, false, true, tested, immediate>(181120);
    check_not_finite_knobs<double, logical, 3, left, col, true, true, tested, immediate>(181130);
}

TDLS_TEST_MAIN
