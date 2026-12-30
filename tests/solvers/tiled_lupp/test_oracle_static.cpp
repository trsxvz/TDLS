/// \file
/// \brief Anchor suite of the static TiledLUpp solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// TiledLUppSolverStatic::solve is compared against the independent
/// reference LU (tests/common/reference_lu.hpp) on a grid of shapes
/// covering the structural boundaries of the factorization: minimal N,
/// trailing tiles, tile_size = N, and dimensions up to 128. Both schedules,
/// the three values of pivot_search, the three scalar types and both input
/// regimes (default +-0.5 and out-of-tile stress +-5e-10) are covered. The
/// verdict of every case is the normwise backward error of both solvers,
/// plus the exact agreement of the singularity verdicts (one structurally
/// singular system is injected in every batch).

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

/// \brief Runs one anchor comparison on a reproducible batch: solves with
/// the tiled solver (contiguous external storage, pivot in a local array)
/// and with the reference, requires identical verdicts, exactly one
/// singular report on each side, and both backward errors under the
/// tolerance.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \tparam Search    pivot_search
/// \param[in] count     number of systems
/// \param[in] bound     half-width of the entry distribution
/// \param[in] tolerance backward-error bound
/// \param[in] seed      generator seed
template<typename T, int N, int tile_size, tdls::Schedule Schedule, tdls::PivotSearchPolicy Search>
void anchor_case(const int count, const double bound, const double tolerance,
                 const std::uint64_t seed) {
    using Solver = tdls::TiledLUppSolverStatic<T, N,
                                               tdls::TiledLUppConfig<T>{.tile_size    = tile_size,
                                                                        .schedule     = Schedule,
                                                                        .pivot_search = Search}>;
    auto batch   = tdls_tests::make_batch<T>(N, count, seed, bound);
    tdls_tests::zero_column(batch, 0, 0);

    bool verdicts_agree    = true;
    int singular_tiled     = 0;
    int singular_reference = 0;
    double be_tiled        = 0.0;
    double be_reference    = 0.0;

    std::vector<T> At(N * N), Ar(N * N), x(N), xr(N);
    int piv[N], pivr[N];
    for (int s = 0; s < count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, At.begin());
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, Ar.begin());
        const bool ok_tiled = Solver::template solve<false, true, false>(At.data(), 1, piv, 1,
                                                                         batch.rhs(s), x.data(), 1);
        const bool ok_reference =
            tdls_tests::reference_solve(Ar.data(), pivr, batch.rhs(s), xr.data(), N);
        if (ok_tiled != ok_reference) verdicts_agree = false;
        if (!ok_tiled) ++singular_tiled;
        if (!ok_reference) ++singular_reference;
        if (ok_tiled && ok_reference) {
            be_tiled = std::max(
                be_tiled, tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
            be_reference =
                std::max(be_reference,
                         tdls_tests::backward_error(batch.matrix(s), xr.data(), batch.rhs(s), N));
        }
    }
    TDLS_CHECK(verdicts_agree);
    TDLS_CHECK(singular_tiled == 1);
    TDLS_CHECK(singular_reference == 1);
    TDLS_CHECK_LE(be_tiled, tolerance);
    TDLS_CHECK_LE(be_reference, tolerance);
}

} // namespace

/// Emits the RL and LL anchor cases of one (type, N, tile_size,
/// search, regime) cell.
#define TDLS_ANCHOR_CASES(T, N, TILE_SIZE, SEARCH, REGIME, COUNT, BOUND, TOL, SEED)                \
    TDLS_TEST_CASE("tiledlupp/oracle/static/" #T "/N=" #N ",tile_size=" #TILE_SIZE ",RL," #SEARCH  \
                   "," REGIME) {                                                                   \
        anchor_case<T, N, TILE_SIZE, tdls::Schedule::RightLooking,                                 \
                    tdls::PivotSearchPolicy::SEARCH>(COUNT, BOUND, TOL, SEED);                     \
    }                                                                                              \
    TDLS_TEST_CASE("tiledlupp/oracle/static/" #T "/N=" #N ",tile_size=" #TILE_SIZE ",LL," #SEARCH  \
                   "," REGIME) {                                                                   \
        anchor_case<T, N, TILE_SIZE, tdls::Schedule::LeftLooking,                                  \
                    tdls::PivotSearchPolicy::SEARCH>(COUNT, BOUND, TOL, SEED + 1);                 \
    }

// Default regime, double: the whole shape grid.
TDLS_ANCHOR_CASES(double, 2, 2, InColumnDeferred, "default", 1000, 0.5, 1e-9, 100220)
TDLS_ANCHOR_CASES(double, 7, 4, InColumnDeferred, "default", 1000, 0.5, 1e-9, 100740)
TDLS_ANCHOR_CASES(double, 12, 3, InColumnDeferred, "default", 1000, 0.5, 1e-9, 101230)
TDLS_ANCHOR_CASES(double, 13, 6, InColumnDeferred, "default", 1000, 0.5, 1e-9, 101360)
TDLS_ANCHOR_CASES(double, 25, 5, InColumnDeferred, "default", 400, 0.5, 1e-9, 102550)
TDLS_ANCHOR_CASES(double, 32, 4, InColumnDeferred, "default", 400, 0.5, 1e-9, 103240)
TDLS_ANCHOR_CASES(double, 33, 5, InColumnDeferred, "default", 400, 0.5, 1e-9, 103350)
TDLS_ANCHOR_CASES(double, 64, 8, InColumnDeferred, "default", 120, 0.5, 1e-8, 106480)
TDLS_ANCHOR_CASES(double, 128, 4, InColumnDeferred, "default", 40, 0.5, 1e-8, 112840)
// Scalar corner: a 1 x 1 system on a 1 x 1 tile grid.
TDLS_ANCHOR_CASES(double, 1, 1, InColumnDeferred, "default", 1000, 0.5, 1e-9, 100110)

// The other search of the whole column, and the search in the tile when it
// seldom leaves it.
TDLS_ANCHOR_CASES(double, 7, 4, InColumnImmediate, "default", 1000, 0.5, 1e-9, 120740)
TDLS_ANCHOR_CASES(double, 12, 3, InColumnImmediate, "default", 1000, 0.5, 1e-9, 121230)
TDLS_ANCHOR_CASES(double, 33, 5, InColumnImmediate, "default", 400, 0.5, 1e-9, 123350)
TDLS_ANCHOR_CASES(double, 12, 3, InTile, "default", 1000, 0.5, 1e-9, 131230)
TDLS_ANCHOR_CASES(double, 33, 5, InTile, "default", 400, 0.5, 1e-9, 133350)

// Stress regime, double: tiny entries put every in-tile pivot below
// oot_pivot_threshold, so the out-of-tile recovery fires on most columns.
TDLS_ANCHOR_CASES(double, 2, 2, InTile, "stress", 1000, 5e-10, 1e-9, 200220)
TDLS_ANCHOR_CASES(double, 7, 4, InTile, "stress", 1000, 5e-10, 1e-9, 200740)
TDLS_ANCHOR_CASES(double, 12, 3, InTile, "stress", 1000, 5e-10, 1e-9, 201230)
TDLS_ANCHOR_CASES(double, 13, 6, InTile, "stress", 1000, 5e-10, 1e-9, 201360)
TDLS_ANCHOR_CASES(double, 25, 5, InTile, "stress", 400, 5e-10, 1e-9, 202550)
TDLS_ANCHOR_CASES(double, 32, 4, InTile, "stress", 400, 5e-10, 1e-9, 203240)
TDLS_ANCHOR_CASES(double, 33, 5, InTile, "stress", 400, 5e-10, 1e-9, 203350)
TDLS_ANCHOR_CASES(double, 64, 8, InTile, "stress", 120, 5e-10, 1e-8, 206480)
TDLS_ANCHOR_CASES(double, 128, 4, InTile, "stress", 40, 5e-10, 1e-8, 212840)

// Float: representative shapes. A search of the whole column bounds the
// multipliers by 1, and the error stays near eps_float.
TDLS_ANCHOR_CASES(float, 12, 3, InColumnDeferred, "default", 1000, 0.5, 1e-5, 301230)
TDLS_ANCHOR_CASES(float, 13, 6, InColumnDeferred, "default", 1000, 0.5, 1e-5, 301360)
TDLS_ANCHOR_CASES(float, 12, 3, InColumnImmediate, "default", 1000, 0.5, 1e-5, 301230)
TDLS_ANCHOR_CASES(float, 13, 6, InColumnImmediate, "default", 1000, 0.5, 1e-5, 301360)
// Float under InTile: the acceptable-pivot threshold (oot_pivot_threshold =
// 1e-4) deliberately keeps in-tile pivots as small as 1e-4, so the
// worst-case element growth is |A|max / 1e-4 and the backward error can
// legitimately reach n * eps_float * growth, around 1e-2 on this grid. The
// gap with the reference solver (full partial pivoting) is the documented
// cost of the policy, checked here, not a defect.
TDLS_ANCHOR_CASES(float, 12, 3, InTile, "default", 1000, 0.5, 1e-2, 301230)
TDLS_ANCHOR_CASES(float, 13, 6, InTile, "default", 1000, 0.5, 1e-2, 301360)
// Entries under that threshold: the out-of-tile search fires on every
// column.
TDLS_ANCHOR_CASES(float, 12, 3, InTile, "stress", 1000, 5e-10, 1e-2, 401230)

// Long double: the same two shapes under the default configuration,
// whose thresholds are double literals. The backward error accumulates
// in double, so the double tolerance applies.
TDLS_ANCHOR_CASES(long double, 12, 3, InColumnDeferred, "default", 1000, 0.5, 1e-9, 501230)
TDLS_ANCHOR_CASES(long double, 13, 6, InColumnDeferred, "default", 1000, 0.5, 1e-9, 501360)

TDLS_TEST_MAIN
