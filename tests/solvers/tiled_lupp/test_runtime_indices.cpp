/// \file
/// \brief runtime_indices suite: both values of the knob leave the same
/// bits on a matrix cut in several tiles.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The knob chooses how a caller-local array is reached where the index
/// is known at run time only: by a test of every unrolled index (Tested)
/// or by that index (Indexed). It moves no operation. Every entry point
/// of the compile-time solver, under every residency of the matrix, of
/// the pivots and of the right-hand sides, must then leave the same
/// verdict, out-of-tile count, pivot array, factors and solutions under
/// both values, and those of the run-time solver, which ignores the knob.
///
/// The suite covers both row interchanges, both layouts, both schedules,
/// a relative pivot threshold, a matrix with a partial last tile, float
/// and double, on plain entries and on entries small enough to send every
/// column to the out-of-tile search. Singular matrices of finite entries
/// get the verdict of the run-time solver under both values, which then
/// leave the same values, after the substitutions that follow a refused
/// factorization too. The single tile is locked by the single-tile suite,
/// the rejected values by the negative compilation tests.

#include <algorithm>
#include <cstdint>

#include <tdls/tdls.hpp>

#include "entry_runner.hpp"
#include "generators.hpp"
#include "harness.hpp"

namespace {

using tdls_tests::columns;
using tdls_tests::entries;
using tdls_tests::Entry;
using tdls_tests::in_passes;
using tdls_tests::run_dynamic;
using tdls_tests::run_static;
using tdls_tests::same;
using tdls_tests::same_values;
using tdls_tests::W;

/// \brief Configuration of a case, under runtime_indices = Tested. The search
/// InTile sends the columns of small entries under the tiles.
/// \tparam T scalar type
/// \param[in] tile_size   tile size, below the dimension
/// \param[in] schedule    schedule
/// \param[in] interchange row interchanges
/// \param[in] layout      layout of the stored matrix
/// \param[in] relative    relative pivot threshold
/// \return the configuration
template<typename T>
constexpr tdls::TiledLUppConfig<T>
tiled(const int tile_size, const tdls::Schedule schedule, const tdls::RowInterchange interchange,
      const tdls::MatrixLayout layout, const double relative = 1.0) {
    return tdls::TiledLUppConfig<T>{.tile_size                = tile_size,
                                    .schedule                 = schedule,
                                    .row_interchange          = interchange,
                                    .pivot_search             = tdls::PivotSearchPolicy::InTile,
                                    .relative_pivot_threshold = static_cast<T>(relative),
                                    .runtime_indices          = tdls::CodegenPolicy::Tested,
                                    .layout                   = layout};
}

/// \brief The same configuration with the rows reached by their index.
/// \tparam T scalar type
/// \param[in] config configuration
/// \return the configuration under runtime_indices = Indexed
template<typename T>
constexpr tdls::TiledLUppConfig<T> indexed(tdls::TiledLUppConfig<T> config) {
    config.runtime_indices = tdls::CodegenPolicy::Indexed;
    return config;
}

/// \brief Runs every entry point on every system of a batch under one
/// residency: the compile-time solver under both values of the knob, each
/// against the run-time solver.
/// \tparam T               scalar type
/// \tparam N               dimension
/// \tparam Config          configuration (runtime_indices = Tested)
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \param[in]  batch systems
/// \param[out] moved number of systems with a row out of its place
/// \return number of systems solved by every entry point
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix>
int compare(const tdls_tests::SystemBatch<T>& batch, int& moved) {
    static_assert(Config.runtime_indices == tdls::CodegenPolicy::Tested && Config.tile_size < N,
                  "the suite is about several tiles");
    constexpr auto Indexed = indexed(Config);
    int count              = 0;
    moved                  = 0;
    for (int s = 0; s < batch.count; ++s) {
        const T* const A0 = batch.matrix(s);
        T b[W * N];
        for (int c = 0; c < W; ++c)
            std::copy_n(batch.rhs((s + c) % batch.count), N, b + c * N);
        bool solved = true, row_moved = false;
        for (const Entry entry : entries) {
            const int width      = columns<N>(entry);
            const auto runtime   = run_dynamic<T, N, Config>(entry, A0, b);
            const bool ok_tested = same(
                run_static<T, N, Config, internal_rhs, internal_piv, internal_matrix>(entry, A0, b),
                runtime, width);
            const bool ok_indexed =
                same(run_static<T, N, Indexed, internal_rhs, internal_piv, internal_matrix>(entry,
                                                                                            A0, b),
                     runtime, width);
            solved = solved && ok_tested && ok_indexed;
            // A row out of its place: an interchange under the physical
            // scheme, an entry of the permutation under the logical one.
            for (int i = 0; i < N; ++i)
                row_moved = row_moved || runtime.piv[i] != i;
        }
        count += solved ? 1 : 0;
        moved += row_moved ? 1 : 0;
    }
    return count;
}

/// \brief Runs the comparison on two batches: plain entries, and entries
/// small enough to send every column to the out-of-tile search.
/// \tparam T               scalar type
/// \tparam N               dimension
/// \tparam Config          configuration (runtime_indices = Tested)
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix>
void tiled_case(const std::uint64_t seed) {
    constexpr int count = 40;
    const auto plain    = tdls_tests::make_batch<T>(N, count, seed, 0.5);
    const auto weak     = tdls_tests::make_batch<T>(N, count, seed + 1, 5e-10);
    int moved_plain = 0, moved_weak = 0;
    // Floors: every generated system is solved; rows leave their places in
    // the plain batch, or in the weak one under a relative pivot threshold,
    // which keeps most pivots of plain entries in place.
    TDLS_CHECK((compare<T, N, Config, internal_rhs, internal_piv, internal_matrix>(
                   plain, moved_plain)) == count);
    TDLS_CHECK((compare<T, N, Config, internal_rhs, internal_piv, internal_matrix>(
                   weak, moved_weak)) == count);
    TDLS_CHECK(moved_plain + moved_weak >= count / 4);
}

/// \brief Singular matrices of finite entries on several tiles: a zero
/// column and a null matrix, refused by both solvers, and two equal rows,
/// which rounding may leave solvable. Every entry point that factors gets
/// the verdict of the run-time solver under both values of the knob, which
/// leave the same values, the solve refused or not. So do the
/// substitutions run on the factors of a refused matrix, as ArrowheadLUpp
/// runs them.
/// \tparam T               scalar type
/// \tparam N               dimension
/// \tparam Config          configuration (runtime_indices = Tested)
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix>
void singular_case(const std::uint64_t seed) {
    constexpr int count    = 60;
    constexpr auto Tested  = in_passes(Config, 2);
    constexpr auto Indexed = indexed(Tested);
    auto batch             = tdls_tests::make_batch<T>(N, count, seed, 0.5);
    for (int s = 0; s < count; ++s) {
        T* const A = batch.matrix(s);
        if (s % 3 == 0)
            tdls_tests::zero_column(batch, s, s % N);
        else if (s % 3 == 1)
            std::fill_n(A, N * N, T(0));
        else
            std::copy_n(A + (s % N) * N, N, A + ((s + 1) % N) * N);
    }
    int refused = 0;
    for (int s = 0; s < count; ++s) {
        T b[W * N];
        for (int c = 0; c < W; ++c)
            std::copy_n(batch.rhs((s + c) % count), N, b + c * N);
        for (const Entry entry :
             {Entry::solve, Entry::solve_inplace, Entry::solve_multirhs,
              Entry::solve_inplace_multirhs, Entry::factorize_forward_inplace, Entry::substitute}) {
            const auto tested =
                run_static<T, N, Tested, internal_rhs, internal_piv, internal_matrix>(
                    entry, batch.matrix(s), b);
            same_values(tested,
                        run_static<T, N, Indexed, internal_rhs, internal_piv, internal_matrix>(
                            entry, batch.matrix(s), b),
                        columns<N>(entry));
            TDLS_CHECK(tested.ok == (run_dynamic<T, N, Tested>(entry, batch.matrix(s), b)).ok);
            if (s % 3 != 2) TDLS_CHECK(!tested.ok);
            refused += tested.ok ? 0 : 1;
        }
        for (const Entry entry :
             {Entry::substitute, Entry::substitute_inplace, Entry::substitute_multirhs,
              Entry::substitute_inplace_multirhs, Entry::substitute_canonical, Entry::two_stages}) {
            same_values(
                run_static<T, N, Tested, internal_rhs, internal_piv, internal_matrix, true>(
                    entry, batch.matrix(s), b),
                run_static<T, N, Indexed, internal_rhs, internal_piv, internal_matrix, true>(
                    entry, batch.matrix(s), b),
                columns<N>(entry));
        }
    }
    // Floor: the zero columns and the null matrices, on six entry points.
    TDLS_CHECK(refused >= 6 * 2 * (count / 3));
}

/// \brief The eight residencies of one configuration, in one pass.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam Config configuration (runtime_indices = Tested)
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config>
void every_residency(const std::uint64_t seed) {
    tiled_case<T, N, Config, true, true, true>(seed);
    tiled_case<T, N, Config, false, true, true>(seed + 10);
    tiled_case<T, N, Config, true, false, true>(seed + 20);
    tiled_case<T, N, Config, false, false, true>(seed + 30);
    tiled_case<T, N, Config, true, true, false>(seed + 40);
    tiled_case<T, N, Config, false, true, false>(seed + 50);
    tiled_case<T, N, Config, true, false, false>(seed + 60);
    tiled_case<T, N, Config, false, false, false>(seed + 70);
}

using tdls::MatrixLayout;
using tdls::RowInterchange;
using tdls::Schedule;

} // namespace

TDLS_TEST_CASE("tiledlupp/runtime_indices/double/N=8,tile_size=4,RL,logical,row-major") {
    constexpr auto config =
        tiled<double>(4, Schedule::RightLooking, RowInterchange::Logical, MatrixLayout::RowMajor);
    every_residency<double, 8, config>(210100);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/double/N=8,tile_size=4,RL,physical,row-major") {
    constexpr auto config =
        tiled<double>(4, Schedule::RightLooking, RowInterchange::Physical, MatrixLayout::RowMajor);
    every_residency<double, 8, config>(210200);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/double/N=7,tile_size=3,LL,logical,col-major") {
    constexpr auto config =
        tiled<double>(3, Schedule::LeftLooking, RowInterchange::Logical, MatrixLayout::ColMajor);
    tiled_case<double, 7, in_passes(config, 1), true, true, true>(210300);
    tiled_case<double, 7, in_passes(config, 2), true, false, false>(210310);
    tiled_case<double, 7, config, false, true, true>(210320);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/double/N=7,tile_size=3,LL,physical,col-major") {
    constexpr auto config =
        tiled<double>(3, Schedule::LeftLooking, RowInterchange::Physical, MatrixLayout::ColMajor);
    tiled_case<double, 7, in_passes(config, 1), true, true, true>(210400);
    tiled_case<double, 7, in_passes(config, 2), true, false, false>(210410);
    tiled_case<double, 7, config, false, true, true>(210420);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/double/N=6,tile_size=4,RL,relative") {
    constexpr auto logical  = tiled<double>(4, Schedule::RightLooking, RowInterchange::Logical,
                                            MatrixLayout::RowMajor, 0.01);
    constexpr auto physical = tiled<double>(4, Schedule::RightLooking, RowInterchange::Physical,
                                            MatrixLayout::ColMajor, 0.01);
    tiled_case<double, 6, in_passes(logical, 2), true, true, true>(210500);
    tiled_case<double, 6, logical, true, false, false>(210510);
    tiled_case<double, 6, in_passes(physical, 1), true, true, true>(210520);
    tiled_case<double, 6, physical, true, false, false>(210530);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/float/N=9,tile_size=3,LL,row-major") {
    constexpr auto logical =
        tiled<float>(3, Schedule::LeftLooking, RowInterchange::Logical, MatrixLayout::RowMajor);
    constexpr auto physical =
        tiled<float>(3, Schedule::LeftLooking, RowInterchange::Physical, MatrixLayout::RowMajor);
    tiled_case<float, 9, logical, true, true, true>(210600);
    tiled_case<float, 9, in_passes(physical, 2), true, true, true>(210610);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/singular/N=8,tile_size=4,RL,row-major") {
    constexpr auto logical =
        tiled<double>(4, Schedule::RightLooking, RowInterchange::Logical, MatrixLayout::RowMajor);
    constexpr auto physical =
        tiled<double>(4, Schedule::RightLooking, RowInterchange::Physical, MatrixLayout::RowMajor);
    singular_case<double, 8, logical, true, true, true>(210700);
    singular_case<double, 8, logical, true, false, false>(210710);
    singular_case<double, 8, physical, true, true, true>(210720);
    singular_case<double, 8, physical, true, false, false>(210730);
}
TDLS_TEST_CASE("tiledlupp/runtime_indices/singular/N=7,tile_size=3,LL,col-major") {
    constexpr auto logical =
        tiled<double>(3, Schedule::LeftLooking, RowInterchange::Logical, MatrixLayout::ColMajor);
    constexpr auto physical =
        tiled<double>(3, Schedule::LeftLooking, RowInterchange::Physical, MatrixLayout::ColMajor);
    singular_case<double, 7, logical, true, true, true>(210800);
    singular_case<double, 7, physical, false, true, true>(210810);
}

TDLS_TEST_MAIN
