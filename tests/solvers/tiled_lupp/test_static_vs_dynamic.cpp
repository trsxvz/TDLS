/// \file
/// \brief Bridge suite: the dynamic TiledLUpp solver reproduces the static TiledLUpp solver
/// bitwise.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// At equal shape (N, tile_size, schedule, configuration) and on identical
/// inputs, TiledLUppSolverDynamic and TiledLUppSolverStatic execute the same
/// arithmetic sequence: the factored matrix, the pivot, the solution and
/// the out-of-tile counter must be bitwise identical. The bridge runs on
/// the boundary-covering shape grid so that the structural code paths of
/// factorize and substitute (trailing tiles, tile_size = N, tile_size > N, the scalar
/// corner) are crossed by the equivalence proof, under the three values of
/// pivot_search.

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"

namespace {

/// \brief Solves every system of a reproducible batch with both solvers
/// on contiguous external storage and checks the bitwise equality of all
/// outputs, including the singularity verdicts and the out-of-tile
/// counters.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \tparam Search    pivot_search
/// \param[in] count number of systems
/// \param[in] bound half-width of the entry distribution
/// \param[in] seed  generator seed
template<typename T, int N, int tile_size, tdls::Schedule Schedule, tdls::PivotSearchPolicy Search>
void bridge_case(const int count, const double bound, const std::uint64_t seed) {
    constexpr auto config = tdls::TiledLUppConfig<T>{
        .tile_size = tile_size, .schedule = Schedule, .pivot_search = Search};
    using Static  = tdls::TiledLUppSolverStatic<T, N, config>;
    using Dynamic = tdls::TiledLUppSolverDynamic<T, config>;
    auto batch    = tdls_tests::make_batch<T>(N, count, seed, bound);
    tdls_tests::zero_column(batch, 0, 0);

    bool verdicts_agree = true;
    int matched         = 0;

    std::vector<T> As(N * N), Ad(N * N), xs(N), xd(N);
    int pivs[N], pivd[N];
    for (int s = 0; s < count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, As.begin());
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, Ad.begin());
        int oot_static       = 0;
        int oot_dynamic      = 0;
        const bool ok_static = Static::template solve<false, true, false>(
            As.data(), 1, pivs, 1, batch.rhs(s), xs.data(), 1, oot_static);
        const bool ok_dynamic =
            Dynamic::solve(N, Ad.data(), 1, pivd, 1, batch.rhs(s), xd.data(), 1, oot_dynamic);
        if (ok_static != ok_dynamic) verdicts_agree = false;
        if (!ok_static || !ok_dynamic) continue;
        ++matched;
        TDLS_CHECK_BITWISE(As.data(), Ad.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(xs.data(), xd.data(), static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(pivs, pivd, static_cast<std::size_t>(N));
        TDLS_CHECK(oot_static == oot_dynamic);
    }
    TDLS_CHECK(verdicts_agree);
    TDLS_CHECK(matched == count - 1); // every system but the singular one
}

} // namespace

/// Emits the RL and LL bridge cases of one (type, N, tile_size,
/// search, regime) cell.
#define TDLS_BRIDGE_CASES(T, N, TILE_SIZE, SEARCH, REGIME, COUNT, BOUND, SEED)                     \
    TDLS_TEST_CASE("tiledlupp/bridge/static-dynamic/" #T "/N=" #N ",tile_size=" #TILE_SIZE         \
                   ",RL," #SEARCH "," REGIME) {                                                    \
        bridge_case<T, N, TILE_SIZE, tdls::Schedule::RightLooking,                                 \
                    tdls::PivotSearchPolicy::SEARCH>(COUNT, BOUND, SEED);                          \
    }                                                                                              \
    TDLS_TEST_CASE("tiledlupp/bridge/static-dynamic/" #T "/N=" #N ",tile_size=" #TILE_SIZE         \
                   ",LL," #SEARCH "," REGIME) {                                                    \
        bridge_case<T, N, TILE_SIZE, tdls::Schedule::LeftLooking,                                  \
                    tdls::PivotSearchPolicy::SEARCH>(COUNT, BOUND, SEED + 1);                      \
    }

// Default regime over the boundary-covering grid, double.
TDLS_BRIDGE_CASES(double, 2, 2, InColumnDeferred, "default", 400, 0.5, 810220)
TDLS_BRIDGE_CASES(double, 7, 4, InColumnDeferred, "default", 400, 0.5, 810740)
TDLS_BRIDGE_CASES(double, 12, 3, InColumnDeferred, "default", 400, 0.5, 811230)
TDLS_BRIDGE_CASES(double, 12, 12, InColumnDeferred, "default", 400, 0.5, 811212)
TDLS_BRIDGE_CASES(double, 13, 6, InColumnDeferred, "default", 400, 0.5, 811360)
TDLS_BRIDGE_CASES(double, 25, 5, InColumnDeferred, "default", 200, 0.5, 812550)
TDLS_BRIDGE_CASES(double, 32, 4, InColumnDeferred, "default", 200, 0.5, 813240)
TDLS_BRIDGE_CASES(double, 33, 5, InColumnDeferred, "default", 200, 0.5, 813350)
TDLS_BRIDGE_CASES(double, 64, 8, InColumnDeferred, "default", 60, 0.5, 816480)
TDLS_BRIDGE_CASES(double, 128, 4, InColumnDeferred, "default", 30, 0.5, 822840)
// Scalar corner and a tile size exceeding the dimension (single
// partial tile).
TDLS_BRIDGE_CASES(double, 1, 1, InColumnDeferred, "default", 400, 0.5, 810110)
TDLS_BRIDGE_CASES(double, 5, 8, InColumnDeferred, "default", 400, 0.5, 810580)

// The other search of the whole column: several tiles, a trailing one, a
// single one.
TDLS_BRIDGE_CASES(double, 12, 3, InColumnImmediate, "default", 400, 0.5, 831230)
TDLS_BRIDGE_CASES(double, 13, 6, InColumnImmediate, "default", 400, 0.5, 831360)
TDLS_BRIDGE_CASES(double, 33, 5, InColumnImmediate, "default", 200, 0.5, 833350)
TDLS_BRIDGE_CASES(double, 5, 8, InColumnImmediate, "default", 400, 0.5, 830580)

// Stress regime: the out-of-tile recovery and its counter are exercised
// on most columns, so the counter equality check carries real weight.
TDLS_BRIDGE_CASES(double, 12, 3, InTile, "stress", 400, 5e-10, 911230)
TDLS_BRIDGE_CASES(double, 13, 6, InTile, "stress", 400, 5e-10, 911360)
TDLS_BRIDGE_CASES(double, 33, 5, InTile, "stress", 200, 5e-10, 913350)
TDLS_BRIDGE_CASES(double, 128, 4, InTile, "stress", 30, 5e-10, 922840)
// Single partial tile under stress: the sub-threshold trailing branch
// (singularity verdict, then counter) fires on most columns.
TDLS_BRIDGE_CASES(double, 5, 8, InTile, "stress", 400, 5e-10, 910580)

// The search in the tile when it seldom leaves it.
TDLS_BRIDGE_CASES(double, 12, 3, InTile, "default", 400, 0.5, 841230)
TDLS_BRIDGE_CASES(double, 13, 6, InTile, "default", 400, 0.5, 841360)

// Float: one nominal and one trailing-tile shape.
TDLS_BRIDGE_CASES(float, 12, 3, InColumnDeferred, "default", 400, 0.5, 951230)
TDLS_BRIDGE_CASES(float, 13, 6, InColumnDeferred, "default", 400, 0.5, 951360)

TDLS_TEST_MAIN
