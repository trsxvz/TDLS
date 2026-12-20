/// \file
/// \brief Edge suite of the dynamic TiledLUpp solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Covers the tile-grid helper functions on assorted runtime shapes,
/// the smallest full-tile grid, and a dimension well beyond the static
/// test grid, anchored on the backward error against the reference LU.
/// The same shapes under the physical row interchanges, plus a dimension
/// one above the tile size: a single tile, then tiles.

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

/// \brief Anchors the dynamic TiledLUpp solver on the backward error for one
/// runtime shape.
/// \tparam tile_size   tile size
/// \tparam Interchange row interchanges
/// \param[in] n         system dimension
/// \param[in] count     number of systems
/// \param[in] tolerance backward-error bound
/// \param[in] seed      generator seed
template<int tile_size, tdls::RowInterchange Interchange = tdls::RowInterchange::Logical>
void anchor(const int n, const int count, const double tolerance, const std::uint64_t seed) {
    using Solver =
        tdls::TiledLUppSolverDynamic<double,
                                     tdls::TiledLUppConfig<double>{.tile_size       = tile_size,
                                                                   .row_interchange = Interchange}>;
    const auto batch = tdls_tests::make_batch<double>(n, count, seed, 0.5);
    std::vector<double> A(static_cast<std::size_t>(n) * n), x(n);
    std::vector<int> piv(n);
    double be_max = 0.0;
    for (int s = 0; s < count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + n * n, A.begin());
        TDLS_CHECK(Solver::solve(n, A.data(), 1, piv.data(), 1, batch.rhs(s), x.data(), 1));
        be_max = std::max(be_max,
                          tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), n));
    }
    TDLS_CHECK_LE(be_max, tolerance);
}

} // namespace

TDLS_TEST_CASE("tiledlupp/dynamic-edges/tile-grid-helpers") {
    using S4 = tdls::TiledLUppSolverDynamic<double, tdls::TiledLUppConfig<double>{.tile_size = 4}>;
    // Divisible, partial-tile and single-tile grids.
    TDLS_CHECK(S4::num_tiles(4) == 1);
    TDLS_CHECK(S4::num_tiles(8) == 2);
    TDLS_CHECK(S4::num_tiles(9) == 3);
    TDLS_CHECK(S4::num_tiles(2) == 1);
    TDLS_CHECK(S4::tile_size_at(0, 9) == 4);
    TDLS_CHECK(S4::tile_size_at(4, 9) == 4);
    TDLS_CHECK(S4::tile_size_at(8, 9) == 1);
    TDLS_CHECK(S4::tile_size_at(0, 2) == 2);
    using S6 = tdls::TiledLUppSolverDynamic<double, tdls::TiledLUppConfig<double>{.tile_size = 6}>;
    TDLS_CHECK(S6::num_tiles(13) == 3);
    TDLS_CHECK(S6::tile_size_at(12, 13) == 1);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/smallest-full-tile-grid/n=2,tile_size=2") {
    anchor<2>(2, 300, 1e-9, 230100);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/single-partial-tile/n=3,tile_size=8") {
    anchor<8>(3, 300, 1e-9, 230200);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/large-dimension/n=200,tile_size=6") {
    anchor<6>(200, 8, 1e-8, 230300);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/physical/smallest-full-tile-grid/n=2,tile_size=2") {
    anchor<2, tdls::RowInterchange::Physical>(2, 300, 1e-9, 230400);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/physical/single-partial-tile/n=3,tile_size=8") {
    anchor<8, tdls::RowInterchange::Physical>(3, 300, 1e-9, 230500);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/physical/one-above-the-tile/n=7,tile_size=6") {
    anchor<6, tdls::RowInterchange::Physical>(7, 300, 1e-9, 230600);
}

TDLS_TEST_CASE("tiledlupp/dynamic-edges/physical/large-dimension/n=200,tile_size=6") {
    anchor<6, tdls::RowInterchange::Physical>(200, 8, 1e-8, 230700);
}

TDLS_TEST_MAIN
