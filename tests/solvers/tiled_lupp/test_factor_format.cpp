/// \file
/// \brief Suite of the format of the factors: what one configuration
/// writes, every configuration of the same format reads.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The suite pairs the configurations of a grid: tiles of one row, tiles
/// that leave a partial last tile, a single tile, both schedules, both row
/// interchanges, both layouts, the pivot search, the pivot thresholds, the
/// pass width and the code generation knobs, on both solvers. One
/// factorizes, the other substitutes. Every pair that
/// tdls::same_factor_format accepts solves the system of the layout that
/// substitutes, within the tolerance of the oracle. The solution keeps its
/// bits as long as the tile size and the layout that substitute are the
/// same, whatever the solver and the other knobs.
///
/// The same pairs run the two halves of solve_inplace,
/// factorize_forward_inplace then backward_inplace_multirhs, when they
/// also share the layout. The first half leaves the factors, the pivots
/// and the count of factorize, and in the right-hand side the column of
/// factorize then forward_inplace_multirhs. The two halves give the bits of
/// solve_inplace when they have the same tile size. On a refused matrix
/// the first half leaves what solve_inplace leaves.
///
/// Configurations that differ by pivot_search alone can choose other
/// pivots. They read the factors of each other, bit for bit.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

using tdls::CodegenPolicy;
using tdls::MatrixLayout;
using tdls::PivotSearchPolicy;
using tdls::RowInterchange;
using tdls::Schedule;

// The row interchanges fix the format, and no other knob does.
using Config = tdls::TiledLUppConfig<double>;
constexpr Config logical{};
constexpr Config logical_other_knobs{.tile_size                = 7,
                                     .schedule                 = Schedule::LeftLooking,
                                     .pivot_search             = PivotSearchPolicy::InTile,
                                     .oot_pivot_threshold      = 1e-3,
                                     .oot_first_acceptable     = false,
                                     .relative_pivot_threshold = 0.1,
                                     .singular_floor           = 1e-200,
                                     .pass_width               = 2,
                                     .unroll_loops             = CodegenPolicy::Forbidden,
                                     .inline_functions         = CodegenPolicy::Forced,
                                     .runtime_indices          = CodegenPolicy::Indexed,
                                     .layout                   = MatrixLayout::ColMajor};
constexpr Config physical{.row_interchange = RowInterchange::Physical};
static_assert(tdls::same_factor_format(logical, logical));
static_assert(tdls::same_factor_format(logical, logical_other_knobs));
static_assert(tdls::same_factor_format(physical, physical));
static_assert(!tdls::same_factor_format(logical, physical));
static_assert(!tdls::same_factor_format(physical, logical));
static_assert(noexcept(tdls::same_factor_format(logical, physical)));

/// \brief One solver under one configuration of the grid, every operand
/// contiguous.
/// \tparam T scalar type
template<typename T>
struct Participant {
    tdls::TiledLUppConfig<T> config; ///< configuration
    /// factorize, with its out-of-tile count
    bool (*factorize)(T* A, int* piv, int& oot);
    /// factorize_forward_inplace, with its out-of-tile count
    bool (*first_half)(T* A, int* piv, T* y, int& oot);
    /// forward_inplace_multirhs, with one column
    void (*first_stage)(const T* A, const int* piv, T* y);
    /// backward_inplace_multirhs, with one column
    void (*second_half)(const T* A, const int* piv, T* y);
    /// solve_inplace, with its out-of-tile count
    bool (*solve_inplace)(T* A, int* piv, T* y, int& oot);
    /// substitute_inplace
    void (*substitute_inplace)(const T* A, const int* piv, T* x);
};

/// \brief The compile-time solver as a participant.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration
/// \return the participant
template<typename T, int N, tdls::TiledLUppConfig<T> config>
constexpr Participant<T> compile_time_dimension() {
    using S = tdls::TiledLUppSolverStatic<T, N, config>;
    return {config,
            [](T* A, int* piv, int& oot) {
                return S::template factorize<true, true>(A, 1, piv, 1, oot);
            },
            [](T* A, int* piv, T* y, int& oot) {
                return S::template factorize_forward_inplace<true, true, true>(A, 1, piv, 1, y, 1,
                                                                               oot);
            },
            [](const T* A, const int* piv, T* y) {
                S::template forward_inplace_multirhs<1, true, true, true>(A, 1, piv, 1, y, 1, 0);
            },
            [](const T* A, const int* piv, T* y) {
                S::template backward_inplace_multirhs<1, true, true, true>(A, 1, piv, 1, y, 1, 0);
            },
            [](T* A, int* piv, T* y, int& oot) {
                return S::template solve_inplace<true, true, true>(A, 1, piv, 1, y, 1, oot);
            },
            [](const T* A, const int* piv, T* x) {
                S::template substitute_inplace<true, true, true>(A, 1, piv, 1, x, 1);
            }};
}

/// \brief The run-time solver as a participant.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration
/// \return the participant
template<typename T, int N, tdls::TiledLUppConfig<T> config>
constexpr Participant<T> run_time_dimension() {
    using S = tdls::TiledLUppSolverDynamic<T, config>;
    return {
        config,
        [](T* A, int* piv, int& oot) { return S::factorize(N, A, 1, piv, 1, oot); },
        [](T* A, int* piv, T* y, int& oot) {
            return S::factorize_forward_inplace(N, A, 1, piv, 1, y, 1, oot);
        },
        [](const T* A, const int* piv, T* y) {
            S::forward_inplace_multirhs(N, 1, A, 1, piv, 1, y, 1, 0);
        },
        [](const T* A, const int* piv, T* y) {
            S::backward_inplace_multirhs(N, 1, A, 1, piv, 1, y, 1, 0);
        },
        [](T* A, int* piv, T* y, int& oot) { return S::solve_inplace(N, A, 1, piv, 1, y, 1, oot); },
        [](const T* A, const int* piv, T* x) { S::substitute_inplace(N, A, 1, piv, 1, x, 1); }};
}

/// \brief Configurations of the grid: five tile sizes, two schedules, two
/// row interchanges, two layouts.
constexpr int grid_size = 5 * 2 * 2 * 2;

/// \brief Configuration i of the grid. The pivot search, the thresholds, the
/// pass width and the code generation knobs rotate along it. Every tile size
/// meets the three searches under each schedule, each row interchange and
/// each layout.
/// \tparam T scalar type
/// \tparam N dimension
/// \param[in] i index, below grid_size
/// \return the configuration
template<typename T, int N>
constexpr tdls::TiledLUppConfig<T> grid_config(const int i) {
    constexpr int tiles[]                  = {1, 3, 4, N, N + 5};
    constexpr PivotSearchPolicy searches[] = {PivotSearchPolicy::InTile,
                                              PivotSearchPolicy::InColumnDeferred,
                                              PivotSearchPolicy::InColumnImmediate};
    constexpr CodegenPolicy policies[]     = {CodegenPolicy::Forced, CodegenPolicy::CompilerChoice,
                                              CodegenPolicy::Forbidden};
    tdls::TiledLUppConfig<T> config;
    config.tile_size       = tiles[i % 5];
    config.schedule        = (i / 5) % 2 == 0 ? Schedule::RightLooking : Schedule::LeftLooking;
    config.row_interchange = (i / 10) % 2 == 0 ? RowInterchange::Logical : RowInterchange::Physical;
    config.pivot_search    = searches[(i + i / 10) % 3];
    if (i % 7 >= 4) config.oot_pivot_threshold = T(1e-2);
    if (i % 6 >= 3) config.singular_floor = T(1e-20);
    config.oot_first_acceptable     = i % 4 < 2;
    config.relative_pivot_threshold = i % 3 == 0 ? T(1) : T(0.1);
    config.pass_width               = (i / 2) % 3;
    config.unroll_loops             = policies[i % 3];
    config.inline_functions         = policies[(i / 3) % 3];
    config.runtime_indices          = i % 2 == 0 ? CodegenPolicy::Tested : CodegenPolicy::Indexed;
    config.layout                   = i < 20 ? MatrixLayout::RowMajor : MatrixLayout::ColMajor;
    return config;
}

/// \brief Both solvers under every configuration of the grid.
/// \tparam T scalar type
/// \tparam N dimension
/// \return the participants
template<typename T, int N>
constexpr std::array<Participant<T>, 2 * grid_size> participants() {
    return []<int... i>(std::integer_sequence<int, i...>) {
        return std::array<Participant<T>, 2 * grid_size>{
            compile_time_dimension<T, N, grid_config<T, N>(i)>()...,
            run_time_dimension<T, N, grid_config<T, N>(i)>()...};
    }(std::make_integer_sequence<int, grid_size>{});
}

/// \brief Every pair of the grid on a batch of systems.
/// \tparam T scalar type
/// \tparam N dimension
/// \param[in] seed      generator seed
/// \param[in] bound     half-width of the entry distribution
/// \param[in] tolerance backward-error bound
template<typename T, int N>
void pairs_case(const std::uint64_t seed, const double bound, const double tolerance) {
    constexpr int count            = 10;
    constexpr std::size_t n        = N;
    static constexpr auto everyone = participants<T, N>();
    const auto batch               = tdls_tests::make_batch<T>(N, count, seed, bound);
    const auto same_tiles          = [](const auto& a, const auto& b) {
        return std::min(a.tile_size, N) == std::min(b.tile_size, N);
    };
    int substitutions = 0, halves = 0, whole_solves = 0, refused_pairs = 0, moved = 0;
    for (int s = 0; s < count; ++s) {
        const T* const A0 = batch.matrix(s);
        const T* const b  = batch.rhs(s);
        T transposed[N * N];
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                transposed[i * N + j] = A0[j * N + i];
        for (const auto& writer : everyone) {
            T A[N * N], A_half[N * N], A_whole[N * N], y[N], y_stage[N], y_whole[N];
            int piv[N], piv_half[N], piv_whole[N];
            int oot = -1, oot_half = -1, oot_whole = -1;
            std::copy_n(A0, N * N, A);
            std::copy_n(A0, N * N, A_half);
            std::copy_n(A0, N * N, A_whole);
            std::copy_n(b, N, y);
            std::copy_n(b, N, y_stage);
            std::copy_n(b, N, y_whole);
            TDLS_CHECK(writer.factorize(A, piv, oot));
            TDLS_CHECK(writer.first_half(A_half, piv_half, y, oot_half));
            TDLS_CHECK(writer.solve_inplace(A_whole, piv_whole, y_whole, oot_whole));
            TDLS_CHECK(oot_half == oot && oot_whole == oot);
            TDLS_CHECK_BITWISE(A_half, A, n * n);
            TDLS_CHECK_BITWISE(piv_half, piv, n);
            writer.first_stage(A, piv, y_stage);
            TDLS_CHECK_BITWISE(y, y_stage, n);
            TDLS_CHECK_BITWISE(A_whole, A, n * n);
            TDLS_CHECK_BITWISE(piv_whole, piv, n);
            for (int i = 0; i < N; ++i)
                moved += piv[i] != i;

            // The solution of the first reader of each layout and tile size.
            std::vector<std::pair<tdls::TiledLUppConfig<T>, std::array<T, N>>> solutions;
            for (const auto& reader : everyone) {
                if (!tdls::same_factor_format(writer.config, reader.config)) {
                    ++refused_pairs;
                    continue;
                }
                const T* const system =
                    reader.config.layout == MatrixLayout::RowMajor ? A0 : transposed;
                std::array<T, N> x;
                std::copy_n(b, N, x.data());
                reader.substitute_inplace(A, piv, x.data());
                TDLS_CHECK_LE(tdls_tests::backward_error(system, x.data(), b, N), tolerance);
                ++substitutions;
                const auto first =
                    std::find_if(solutions.begin(), solutions.end(), [&](const auto& other) {
                        return other.first.layout == reader.config.layout &&
                               same_tiles(other.first, reader.config);
                    });
                if (first == solutions.end())
                    solutions.emplace_back(reader.config, x);
                else
                    TDLS_CHECK_BITWISE(x.data(), first->second.data(), n);

                if (writer.config.layout != reader.config.layout) continue;
                std::copy_n(y, N, x.data());
                reader.second_half(A_half, piv_half, x.data());
                TDLS_CHECK_LE(tdls_tests::backward_error(system, x.data(), b, N), tolerance);
                ++halves;
                if (same_tiles(writer.config, reader.config)) {
                    TDLS_CHECK_BITWISE(x.data(), y_whole, n);
                    ++whole_solves;
                }
            }
        }
    }
    // Floors: half of the pairs share the row interchanges, a quarter share
    // the layout too. 7 of the 25 pairs of tile sizes have the same tiles:
    // N and N + 5 are the same single tile. Rows left their places, without
    // which the two formats would hold the same factors.
    constexpr int pairs = count * 2 * grid_size * 2 * grid_size;
    TDLS_CHECK(substitutions == pairs / 2);
    TDLS_CHECK(refused_pairs == pairs / 2);
    TDLS_CHECK(halves == pairs / 4);
    TDLS_CHECK(whole_solves == pairs / 4 * 7 / 25);
    TDLS_CHECK(moved > count * 2 * grid_size);
}

/// \brief Refused matrices: a zero column at every position. The first half
/// gives the verdict and the count of solve_inplace, and leaves the
/// matrix, the pivots and the right-hand side as solve_inplace leaves
/// them.
/// \tparam T scalar type
/// \tparam N dimension
/// \param[in] seed generator seed
template<typename T, int N>
void refused_case(const std::uint64_t seed) {
    static constexpr auto everyone = participants<T, N>();
    auto batch                     = tdls_tests::make_batch<T>(N, N, seed, 0.5);
    for (int s = 0; s < N; ++s) {
        tdls_tests::zero_column(batch, s, s);
        for (const auto& participant : everyone) {
            T A_half[N * N], A_whole[N * N], y[N], y_whole[N];
            int piv_half[N], piv_whole[N];
            int oot_half = -1, oot_whole = -1;
            std::copy_n(batch.matrix(s), N * N, A_half);
            std::copy_n(batch.matrix(s), N * N, A_whole);
            std::copy_n(batch.rhs(s), N, y);
            std::copy_n(batch.rhs(s), N, y_whole);
            TDLS_CHECK(!participant.first_half(A_half, piv_half, y, oot_half));
            TDLS_CHECK(!participant.solve_inplace(A_whole, piv_whole, y_whole, oot_whole));
            TDLS_CHECK(oot_half == oot_whole);
            TDLS_CHECK_BITWISE(A_half, A_whole, static_cast<std::size_t>(N) * N);
            TDLS_CHECK_BITWISE(piv_half, piv_whole, static_cast<std::size_t>(N));
            TDLS_CHECK_BITWISE(y, y_whole, static_cast<std::size_t>(N));
        }
    }
}

/// \brief Configurations that differ by pivot_search alone, on both
/// solvers. One factorizes, each of them substitutes and runs the second
/// half: the bits of the one that factorized.
/// \tparam N      dimension
/// \tparam config configuration, whose pivot_search is replaced
/// \param[in] seed generator seed
template<int N, Config config>
void searches_case(const std::uint64_t seed) {
    constexpr auto with = [](const PivotSearchPolicy search) {
        auto c         = config;
        c.pivot_search = search;
        return c;
    };
    constexpr auto in_tile   = with(PivotSearchPolicy::InTile);
    constexpr auto deferred  = with(PivotSearchPolicy::InColumnDeferred);
    constexpr auto immediate = with(PivotSearchPolicy::InColumnImmediate);
    static_assert(tdls::same_factor_format(in_tile, deferred));
    static_assert(tdls::same_factor_format(in_tile, immediate));
    static_assert(tdls::same_factor_format(deferred, immediate));
    static constexpr std::array<Participant<double>, 6> everyone{
        compile_time_dimension<double, N, in_tile>(),
        compile_time_dimension<double, N, deferred>(),
        compile_time_dimension<double, N, immediate>(),
        run_time_dimension<double, N, in_tile>(),
        run_time_dimension<double, N, deferred>(),
        run_time_dimension<double, N, immediate>()};
    constexpr int count = 50;
    const auto batch    = tdls_tests::make_batch<double>(N, count, seed, 0.5);
    int other_pivots    = 0;
    for (int s = 0; s < count; ++s) {
        const double* const A0 = batch.matrix(s);
        const double* const b  = batch.rhs(s);
        int piv_in_tile[N];
        for (const auto& writer : everyone) {
            double A[N * N], A_half[N * N], own[N], y[N];
            int piv[N], piv_half[N], oot = -1;
            std::copy_n(A0, N * N, A);
            std::copy_n(A0, N * N, A_half);
            std::copy_n(b, N, own);
            std::copy_n(b, N, y);
            TDLS_CHECK(writer.factorize(A, piv, oot));
            TDLS_CHECK(writer.first_half(A_half, piv_half, y, oot));
            writer.substitute_inplace(A, piv, own);
            TDLS_CHECK_LE(tdls_tests::backward_error(A0, own, b, N), 1e-9);
            if (&writer == &everyone[0]) std::copy_n(piv, N, piv_in_tile);
            other_pivots += !std::equal(piv, piv + N, piv_in_tile);
            for (const auto& reader : everyone) {
                double x[N];
                std::copy_n(b, N, x);
                reader.substitute_inplace(A, piv, x);
                TDLS_CHECK_BITWISE(x, own, static_cast<std::size_t>(N));
                std::copy_n(y, N, x);
                reader.second_half(A_half, piv_half, x);
                TDLS_CHECK_BITWISE(x, own, static_cast<std::size_t>(N));
            }
        }
    }
    // Floor: the search changes the pivots, hence the factors that are shared.
    TDLS_CHECK(other_pivots >= count);
}

} // namespace

TDLS_TEST_CASE("tiledlupp/factor-format/double/N=7/default") {
    pairs_case<double, 7>(220100, 0.5, 1e-9);
}
TDLS_TEST_CASE("tiledlupp/factor-format/double/N=7/stress") {
    pairs_case<double, 7>(220200, 5e-10, 1e-9);
}
TDLS_TEST_CASE("tiledlupp/factor-format/float/N=6/default") {
    pairs_case<float, 6>(220300, 0.5, 1e-2);
}
TDLS_TEST_CASE("tiledlupp/factor-format/double/N=7/refused") {
    refused_case<double, 7>(220400);
}
TDLS_TEST_CASE("tiledlupp/factor-format/float/N=6/refused") {
    refused_case<float, 6>(220500);
}
TDLS_TEST_CASE("tiledlupp/factor-format/double/N=8/pivot-search-alone") {
    searches_case<8, Config{.tile_size = 3}>(220600);
    searches_case<8, Config{.tile_size       = 3,
                            .schedule        = Schedule::LeftLooking,
                            .row_interchange = RowInterchange::Physical}>(220700);
}

TDLS_TEST_MAIN
