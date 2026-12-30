/// \file
/// \brief Suite of the TiledLUppConfig knobs.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Each compile-time knob is checked through its observable contract:
/// unroll_loops never changes any value (bitwise equivalence of both
/// settings), and neither does runtime_indices, with and without
/// unrolled loops; oot_first_acceptable changes which acceptable pivot wins
/// but keeps both settings anchored on the backward error;
/// relative_pivot_threshold keeps the row in place in the tile, never a
/// pivot below oot_pivot_threshold, and keeps both 1 and 0.1 anchored on
/// the backward error;
/// the out-of-tile counter stays at zero in the default regime, fires in
/// the stress regime, and counts every column when the threshold is
/// raised above any entry. These cases name the search InTile, the only one
/// that reads the two out-of-tile knobs. The searches of the whole column
/// ignore them and count the pivots taken under the tiles; pivot_search
/// has its own suite. A raised singular_floor turns tiny-pivot batches
/// into singular verdicts under the three searches; a long double
/// configuration takes its thresholds as double literals, stored exactly.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

/// \brief Configuration changing only unroll_loops and inline_functions.
template<typename T, int tile_size, tdls::Schedule Schedule, tdls::CodegenPolicy Unroll,
         tdls::CodegenPolicy Inline, tdls::PivotSearchPolicy Search>
constexpr auto codegen_config = tdls::TiledLUppConfig<T>{.tile_size        = tile_size,
                                                         .schedule         = Schedule,
                                                         .pivot_search     = Search,
                                                         .unroll_loops     = Unroll,
                                                         .inline_functions = Inline};

/// \brief Configuration of the cases of runtime_indices: the knob, the
/// row interchanges and unroll_loops.
template<int tile_size, tdls::RowInterchange Interchange, tdls::CodegenPolicy Unroll,
         tdls::CodegenPolicy Indices>
constexpr auto indices_config = tdls::TiledLUppConfig<double>{.tile_size       = tile_size,
                                                              .row_interchange = Interchange,
                                                              .unroll_loops    = Unroll,
                                                              .runtime_indices = Indices};

/// \brief Configuration of the search InTile, a row in place kept from a
/// tenth of the largest in-tile candidate.
template<typename T, int tile_size>
constexpr auto in_tile_config =
    tdls::TiledLUppConfig<T>{.tile_size                = tile_size,
                             .pivot_search             = tdls::PivotSearchPolicy::InTile,
                             .relative_pivot_threshold = T(0.1)};

/// \brief Configuration restoring the full-panel out-of-tile scan.
template<typename T, int tile_size>
constexpr auto max_scan_config =
    tdls::TiledLUppConfig<T>{.tile_size                = tile_size,
                             .pivot_search             = tdls::PivotSearchPolicy::InTile,
                             .oot_first_acceptable     = false,
                             .relative_pivot_threshold = T(0.1)};

/// \brief Configuration whose threshold no entry can reach: the
/// out-of-tile search fires on every column.
template<typename T, int tile_size>
constexpr auto always_oot_config =
    tdls::TiledLUppConfig<T>{.tile_size           = tile_size,
                             .pivot_search        = tdls::PivotSearchPolicy::InTile,
                             .oot_pivot_threshold = T(1e30)};

/// \brief Configuration declaring every pivot below 1e-3 singular. Under
/// InTile the floor only guards the out-of-tile recovery path, so the
/// acceptance threshold is raised together with it (the TiledLUpp solvers
/// enforce singular_floor <= oot_pivot_threshold at compile time, whatever
/// the search).
template<typename T, int tile_size, tdls::PivotSearchPolicy Search>
constexpr auto strict_floor_config = tdls::TiledLUppConfig<T>{.tile_size           = tile_size,
                                                              .pivot_search        = Search,
                                                              .oot_pivot_threshold = T(1e-3),
                                                              .singular_floor      = T(1e-3)};

/// \brief Checks that other values of unroll_loops and inline_functions
/// reproduce the default bitwise, in the compile-time solver and in the
/// runtime one: the knobs move pragmas and attributes, never values.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \tparam Unroll    value of unroll_loops compared with the default
/// \tparam Inline    value of inline_functions compared with the default
/// \tparam Search    value of pivot_search of both configurations
/// \param[in] count number of systems
/// \param[in] bound half-width of the entry distribution
/// \param[in] seed  generator seed
template<typename T, int N, int tile_size, tdls::Schedule Schedule, tdls::CodegenPolicy Unroll,
         tdls::CodegenPolicy Inline     = tdls::CodegenPolicy::CompilerChoice,
         tdls::PivotSearchPolicy Search = tdls::PivotSearchPolicy::InColumnDeferred>
void codegen_case(const int count, const double bound, const std::uint64_t seed) {
    constexpr auto config = tdls::TiledLUppConfig<T>{
        .tile_size = tile_size, .schedule = Schedule, .pivot_search = Search};
    constexpr auto other = codegen_config<T, tile_size, Schedule, Unroll, Inline, Search>;
    using Default        = tdls::TiledLUppSolverStatic<T, N, config>;
    using Other          = tdls::TiledLUppSolverStatic<T, N, other>;
    using RuntimeDefault = tdls::TiledLUppSolverDynamic<T, config>;
    // Each solver inherits the copy of its body that the knob names.
    static_assert(
        std::is_base_of_v<tdls::detail::TiledLUppSolverStaticImpl<T, N, other, Inline>, Other>);
    static_assert(std::is_base_of_v<tdls::detail::TiledLUppSolverDynamicImpl<T, other, Inline>,
                                    tdls::TiledLUppSolverDynamic<T, other>>);
    // The tile kernels of the compile-time solver get both knobs.
    static_assert(std::is_same_v<typename Other::Operations,
                                 tdls::TiledLUppTileOperations<T, tile_size, Unroll, Inline>>);
    using RuntimeOther = tdls::TiledLUppSolverDynamic<T, other>;
    const auto batch   = tdls_tests::make_batch<T>(N, count, seed, bound);

    std::vector<T> A_def(N * N), A_alt(N * N), x_def(N), x_alt(N);
    std::vector<T> A_run_def(N * N), A_run_alt(N * N), x_run_def(N), x_run_alt(N);
    int piv_def[N], piv_alt[N], piv_run_def[N], piv_run_alt[N];
    int solved = 0;
    for (int s = 0; s < count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A_def.begin());
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A_alt.begin());
        const bool ok_def = Default::template solve<false, true, false>(
            A_def.data(), 1, piv_def, 1, batch.rhs(s), x_def.data(), 1);
        const bool ok_alt = Other::template solve<false, true, false>(
            A_alt.data(), 1, piv_alt, 1, batch.rhs(s), x_alt.data(), 1);
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A_run_def.begin());
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A_run_alt.begin());
        const bool ok_run_def = RuntimeDefault::solve(N, A_run_def.data(), 1, piv_run_def, 1,
                                                      batch.rhs(s), x_run_def.data(), 1);
        const bool ok_run_alt = RuntimeOther::solve(N, A_run_alt.data(), 1, piv_run_alt, 1,
                                                    batch.rhs(s), x_run_alt.data(), 1);
        TDLS_CHECK(ok_def == ok_alt);
        TDLS_CHECK(ok_def == ok_run_def);
        TDLS_CHECK(ok_def == ok_run_alt);
        if (!ok_def) continue;
        ++solved;
        TDLS_CHECK_BITWISE(A_def.data(), A_alt.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv_def, piv_alt, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x_def.data(), x_alt.data(), static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(A_run_def.data(), A_run_alt.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv_run_def, piv_run_alt, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x_run_def.data(), x_run_alt.data(), static_cast<std::size_t>(N));
    }
    // Floor: every generated system must have been solved.
    TDLS_CHECK(solved == count);
}

/// \brief Checks that runtime_indices = Indexed reproduces Tested bitwise
/// under a value of unroll_loops, with every operand caller-local then
/// every operand in memory: the knob changes how an element is reached,
/// never a value.
/// \tparam N           system dimension
/// \tparam tile_size   tile size
/// \tparam Interchange row interchanges
/// \tparam Unroll      value of unroll_loops of both configurations
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<int N, int tile_size, tdls::RowInterchange Interchange, tdls::CodegenPolicy Unroll>
void indices_case(const int count, const std::uint64_t seed) {
    using Tested = tdls::TiledLUppSolverStatic<
        double, N, indices_config<tile_size, Interchange, Unroll, tdls::CodegenPolicy::Tested>>;
    using Indexed = tdls::TiledLUppSolverStatic<
        double, N, indices_config<tile_size, Interchange, Unroll, tdls::CodegenPolicy::Indexed>>;
    const auto batch = tdls_tests::make_batch<double>(N, count, seed, 0.5);
    int solved       = 0;
    for (int s = 0; s < count; ++s) {
        // Every operand caller-local, then every operand in memory.
        double A_t[N * N], A_i[N * N], x_t[N], x_i[N], b[N];
        int piv_t[N], piv_i[N];
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A_t);
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A_i);
        std::copy(batch.rhs(s), batch.rhs(s) + N, b);
        const bool ok_t = Tested::template solve<true, true, true>(A_t, 1, piv_t, 1, b, x_t, 1);
        const bool ok_i = Indexed::template solve<true, true, true>(A_i, 1, piv_i, 1, b, x_i, 1);
        TDLS_CHECK(ok_t == ok_i);
        std::vector<double> M_t(batch.matrix(s), batch.matrix(s) + N * N), M_i(M_t);
        std::vector<double> y_t(N), y_i(N);
        std::vector<int> q_t(N), q_i(N);
        const bool mem_t = Tested::template solve<false, false, false>(M_t.data(), 1, q_t.data(), 1,
                                                                       batch.rhs(s), y_t.data(), 1);
        const bool mem_i = Indexed::template solve<false, false, false>(
            M_i.data(), 1, q_i.data(), 1, batch.rhs(s), y_i.data(), 1);
        TDLS_CHECK(mem_t == mem_i);
        TDLS_CHECK(ok_t == mem_t);
        if (!ok_t || !mem_t) continue;
        ++solved;
        TDLS_CHECK_BITWISE(A_t, A_i, static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv_t, piv_i, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x_t, x_i, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(M_t.data(), M_i.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(q_t.data(), q_i.data(), static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(y_t.data(), y_i.data(), static_cast<std::size_t>(N));
        // The residency changes no value either.
        TDLS_CHECK_BITWISE(A_t, M_t.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(x_t, y_t.data(), static_cast<std::size_t>(N));
    }
    // Floor: every generated system must have been solved.
    TDLS_CHECK(solved == count);
}

} // namespace

TDLS_TEST_CASE(
    "tiledlupp/config/unroll_loops-compiler-choice-is-bitwise/N=12,tile_size=3,RL,default") {
    codegen_case<double, 12, 3, tdls::Schedule::RightLooking, tdls::CodegenPolicy::CompilerChoice>(
        200, 0.5, 190100);
}
TDLS_TEST_CASE(
    "tiledlupp/config/unroll_loops-compiler-choice-is-bitwise/N=13,tile_size=6,LL,stress") {
    codegen_case<double, 13, 6, tdls::Schedule::LeftLooking, tdls::CodegenPolicy::CompilerChoice,
                 tdls::CodegenPolicy::CompilerChoice, tdls::PivotSearchPolicy::InTile>(200, 5e-10,
                                                                                       190200);
}
TDLS_TEST_CASE("tiledlupp/config/unroll_loops-forbidden-is-bitwise/N=12,tile_size=3,RL,default") {
    codegen_case<double, 12, 3, tdls::Schedule::RightLooking, tdls::CodegenPolicy::Forbidden>(
        200, 0.5, 190300);
}
TDLS_TEST_CASE("tiledlupp/config/unroll_loops-forbidden-is-bitwise/N=13,tile_size=6,LL,stress") {
    codegen_case<double, 13, 6, tdls::Schedule::LeftLooking, tdls::CodegenPolicy::Forbidden,
                 tdls::CodegenPolicy::CompilerChoice, tdls::PivotSearchPolicy::InTile>(200, 5e-10,
                                                                                       190400);
}
TDLS_TEST_CASE("tiledlupp/config/inline_functions-forced-is-bitwise/N=12,tile_size=3,RL,default") {
    codegen_case<double, 12, 3, tdls::Schedule::RightLooking, tdls::CodegenPolicy::Forced,
                 tdls::CodegenPolicy::Forced>(200, 0.5, 190500);
}
TDLS_TEST_CASE("tiledlupp/config/inline_functions-forced-is-bitwise/N=13,tile_size=6,LL,stress") {
    codegen_case<double, 13, 6, tdls::Schedule::LeftLooking, tdls::CodegenPolicy::Forced,
                 tdls::CodegenPolicy::Forced, tdls::PivotSearchPolicy::InTile>(200, 5e-10, 190600);
}
TDLS_TEST_CASE(
    "tiledlupp/config/inline_functions-forbidden-is-bitwise/N=12,tile_size=3,RL,default") {
    codegen_case<double, 12, 3, tdls::Schedule::RightLooking, tdls::CodegenPolicy::Forced,
                 tdls::CodegenPolicy::Forbidden>(200, 0.5, 190700);
}
TDLS_TEST_CASE(
    "tiledlupp/config/inline_functions-forbidden-is-bitwise/N=13,tile_size=6,LL,stress") {
    codegen_case<double, 13, 6, tdls::Schedule::LeftLooking, tdls::CodegenPolicy::Forced,
                 tdls::CodegenPolicy::Forbidden, tdls::PivotSearchPolicy::InTile>(200, 5e-10,
                                                                                  190800);
}
TDLS_TEST_CASE("tiledlupp/config/unroll_loops-and-inline_functions-forbidden-is-bitwise/N=12") {
    codegen_case<double, 12, 3, tdls::Schedule::RightLooking, tdls::CodegenPolicy::Forbidden,
                 tdls::CodegenPolicy::Forbidden>(200, 0.5, 190900);
}

// The loops of the searches of the whole column follow unroll_loops.
TDLS_TEST_CASE("tiledlupp/config/codegen-is-bitwise/N=13,tile_size=6,whole-column") {
    using tdls::CodegenPolicy;
    using tdls::PivotSearchPolicy;
    using tdls::Schedule;
    codegen_case<double, 13, 6, Schedule::LeftLooking, CodegenPolicy::CompilerChoice,
                 CodegenPolicy::CompilerChoice, PivotSearchPolicy::InColumnDeferred>(200, 0.5,
                                                                                     190910);
    codegen_case<double, 13, 6, Schedule::LeftLooking, CodegenPolicy::Forbidden,
                 CodegenPolicy::Forced, PivotSearchPolicy::InColumnDeferred>(200, 0.5, 190920);
    codegen_case<double, 13, 6, Schedule::RightLooking, CodegenPolicy::CompilerChoice,
                 CodegenPolicy::Forbidden, PivotSearchPolicy::InColumnImmediate>(200, 0.5, 190930);
    codegen_case<double, 13, 6, Schedule::LeftLooking, CodegenPolicy::Forbidden,
                 CodegenPolicy::CompilerChoice, PivotSearchPolicy::InColumnImmediate>(200, 0.5,
                                                                                      190940);
}

TDLS_TEST_CASE("tiledlupp/config/runtime_indices-indexed-is-bitwise/one-tile") {
    using tdls::CodegenPolicy;
    using tdls::RowInterchange;
    indices_case<7, 7, RowInterchange::Logical, CodegenPolicy::Forced>(100, 191000);
    indices_case<7, 7, RowInterchange::Physical, CodegenPolicy::Forced>(100, 191100);
    indices_case<6, 8, RowInterchange::Logical, CodegenPolicy::CompilerChoice>(100, 191200);
    indices_case<6, 8, RowInterchange::Physical, CodegenPolicy::CompilerChoice>(100, 191300);
    indices_case<7, 7, RowInterchange::Logical, CodegenPolicy::Forbidden>(100, 191400);
    indices_case<7, 7, RowInterchange::Physical, CodegenPolicy::Forbidden>(100, 191500);
}
TDLS_TEST_CASE("tiledlupp/config/runtime_indices-indexed-is-bitwise/several-tiles") {
    using tdls::CodegenPolicy;
    using tdls::RowInterchange;
    indices_case<12, 3, RowInterchange::Logical, CodegenPolicy::Forced>(100, 191600);
    indices_case<12, 3, RowInterchange::Physical, CodegenPolicy::Forced>(100, 191700);
    indices_case<11, 4, RowInterchange::Logical, CodegenPolicy::CompilerChoice>(100, 191800);
    indices_case<11, 4, RowInterchange::Physical, CodegenPolicy::Forbidden>(100, 191900);
}

TDLS_TEST_CASE("tiledlupp/config/oot_first_acceptable-both-anchored/N=25,tile_size=5,stress") {
    // The two search strategies may pick different acceptable pivots, so
    // the results differ; both must stay anchored on the backward error.
    constexpr int N  = 25;
    using FirstOk    = tdls::TiledLUppSolverStatic<double, N, in_tile_config<double, 5>>;
    using MaxScan    = tdls::TiledLUppSolverStatic<double, N, max_scan_config<double, 5>>;
    const auto batch = tdls_tests::make_batch<double>(N, 300, 190300, 5e-10);
    std::vector<double> A(N * N), x(N);
    std::vector<int> piv(N);
    double be_first = 0.0, be_max_scan = 0.0;
    int solved_first = 0, solved_scan = 0;
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        if (FirstOk::solve<false, false, false>(A.data(), 1, piv.data(), 1, batch.rhs(s), x.data(),
                                                1)) {
            ++solved_first;
            be_first = std::max(
                be_first, tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
        }
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        if (MaxScan::solve<false, false, false>(A.data(), 1, piv.data(), 1, batch.rhs(s), x.data(),
                                                1)) {
            ++solved_scan;
            be_max_scan =
                std::max(be_max_scan,
                         tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
        }
    }
    // Floor: every generated system must have been solved on both paths.
    TDLS_CHECK(solved_first == batch.count);
    TDLS_CHECK(solved_scan == batch.count);
    TDLS_CHECK_LE(be_first, 1e-9);
    TDLS_CHECK_LE(be_max_scan, 1e-9);
}

namespace {

/// \brief Configuration taking the largest in-tile candidate, the choice
/// of TiledLUpp up to version 0.2.0.
template<typename T, int tile_size>
constexpr auto largest_in_tile_config =
    tdls::TiledLUppConfig<T>{.tile_size                = tile_size,
                             .pivot_search             = tdls::PivotSearchPolicy::InTile,
                             .relative_pivot_threshold = T(1)};

} // namespace

TDLS_TEST_CASE("tiledlupp/config/relative_pivot_threshold-keeps-row-in-place/N=4,tile_size=2") {
    // Column 0 of the first tile holds 3 in place and 4 below it: a
    // threshold of 1 takes 4, one of 0.1 keeps 3 (3 >= 0.1 * 4), and
    // every later pivot stays in place too. Static and dynamic agree.
    constexpr int N        = 4;
    const double A0[N * N] = {3, 1, 0, 0, 4, 6, 1, 0, 0, 1, 5, 1, 0, 0, 1, 4};
    const double b0[N]     = {5, 19, 21, 19};
    const double xref[N]   = {1, 2, 3, 4};
    constexpr auto relaxed = in_tile_config<double, 2>;
    constexpr auto largest = largest_in_tile_config<double, 2>;
    using RelaxedStatic    = tdls::TiledLUppSolverStatic<double, N, relaxed>;
    using LargestStatic    = tdls::TiledLUppSolverStatic<double, N, largest>;
    using RelaxedDynamic   = tdls::TiledLUppSolverDynamic<double, relaxed>;
    using LargestDynamic   = tdls::TiledLUppSolverDynamic<double, largest>;

    double A[4][N * N], y[4][N];
    int piv[4][N];
    for (int v = 0; v < 4; ++v) {
        std::copy(A0, A0 + N * N, A[v]);
        std::copy(b0, b0 + N, y[v]);
    }
    TDLS_CHECK((RelaxedStatic::solve_inplace<true, true, true>(A[0], 1, piv[0], 1, y[0], 1)));
    TDLS_CHECK((LargestStatic::solve_inplace<true, true, true>(A[1], 1, piv[1], 1, y[1], 1)));
    TDLS_CHECK(RelaxedDynamic::solve_inplace(N, A[2], 1, piv[2], 1, y[2], 1));
    TDLS_CHECK(LargestDynamic::solve_inplace(N, A[3], 1, piv[3], 1, y[3], 1));
    for (int i = 0; i < N; ++i)
        TDLS_CHECK(piv[0][i] == i);
    TDLS_CHECK(piv[1][0] == 1 && piv[1][1] == 0);
    TDLS_CHECK_BITWISE(piv[0], piv[2], static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(piv[1], piv[3], static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(y[0], y[2], static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(y[1], y[3], static_cast<std::size_t>(N));
    for (int v = 0; v < 4; ++v)
        for (int i = 0; i < N; ++i)
            TDLS_CHECK_LE(std::abs(y[v][i] - xref[i]), 1e-14);
}

TDLS_TEST_CASE("tiledlupp/config/relative_pivot_threshold-is-in-tile-only/N=4,tile_size=2") {
    // The first tile holds 1e-12 in place and 2e-12 below it, under
    // oot_pivot_threshold: the row in place reaches 0.1 * 2e-12 but not
    // the absolute trigger, so the out-of-tile recovery still pulls row 2.
    constexpr int N        = 4;
    const double A0[N * N] = {1e-12, 1, 0, 0, 2e-12, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1};
    const double b0[N]     = {1, 2, 3, 4};
    using Static           = tdls::TiledLUppSolverStatic<double, N, in_tile_config<double, 2>>;
    using Dynamic          = tdls::TiledLUppSolverDynamic<double, in_tile_config<double, 2>>;
    double A1[N * N], A2[N * N], x1[N], x2[N];
    int piv1[N], piv2[N];
    std::copy(A0, A0 + N * N, A1);
    std::copy(A0, A0 + N * N, A2);
    int oot1 = 0, oot2 = 0;
    TDLS_CHECK((Static::solve<true, true, true>(A1, 1, piv1, 1, b0, x1, 1, oot1)));
    TDLS_CHECK(Dynamic::solve(N, A2, 1, piv2, 1, b0, x2, 1, oot2));
    TDLS_CHECK(piv1[0] == 2);
    TDLS_CHECK(oot1 >= 1);
    TDLS_CHECK(oot1 == oot2);
    TDLS_CHECK_BITWISE(piv1, piv2, static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(x1, x2, static_cast<std::size_t>(N));
    TDLS_CHECK_LE(tdls_tests::backward_error(A0, x1, b0, N), 1e-15);
}

TDLS_TEST_CASE("tiledlupp/config/relative_pivot_threshold-both-anchored/N=24,tile_size=4") {
    // The two thresholds pick different pivots, so the results differ;
    // both must stay anchored on the backward error, and the smaller one
    // must move fewer rows.
    constexpr int N  = 24;
    using Relaxed    = tdls::TiledLUppSolverStatic<double, N, in_tile_config<double, 4>>;
    using Largest    = tdls::TiledLUppSolverStatic<double, N, largest_in_tile_config<double, 4>>;
    const auto batch = tdls_tests::make_batch<double>(N, 300, 190350, 0.5);
    std::vector<double> A(N * N), x(N);
    std::vector<int> piv(N);
    double be_relaxed = 0.0, be_largest = 0.0;
    int solved_relaxed = 0, solved_largest = 0, moved_relaxed = 0, moved_largest = 0;
    auto moved = [&] {
        for (int i = 0; i < N; ++i)
            if (piv[i] != i) return 1;
        return 0;
    };
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        if (Relaxed::solve<false, false, false>(A.data(), 1, piv.data(), 1, batch.rhs(s), x.data(),
                                                1)) {
            ++solved_relaxed;
            moved_relaxed += moved();
            be_relaxed = std::max(
                be_relaxed, tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
        }
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        if (Largest::solve<false, false, false>(A.data(), 1, piv.data(), 1, batch.rhs(s), x.data(),
                                                1)) {
            ++solved_largest;
            moved_largest += moved();
            be_largest = std::max(
                be_largest, tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
        }
    }
    // Floor: every generated system must have been solved on both paths.
    TDLS_CHECK(solved_relaxed == batch.count);
    TDLS_CHECK(solved_largest == batch.count);
    TDLS_CHECK(moved_relaxed < moved_largest);
    TDLS_CHECK_LE(be_relaxed, 1e-9);
    TDLS_CHECK_LE(be_largest, 1e-9);
}

TDLS_TEST_CASE("tiledlupp/config/oot-counter/silent-in-default-regime/N=12,tile_size=3") {
    constexpr int N  = 12;
    using Solver     = tdls::TiledLUppSolverStatic<double, N, in_tile_config<double, 3>>;
    const auto batch = tdls_tests::make_batch<double>(N, 200, 190400, 0.5);
    std::vector<double> A(N * N), x(N);
    int piv[N];
    int solved = 0;
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        int oot = -1;
        if (Solver::solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s), x.data(), 1,
                                              oot)) {
            ++solved;
            TDLS_CHECK(oot == 0);
        }
    }
    // Floor: every generated system must have been solved.
    TDLS_CHECK(solved == batch.count);
}

TDLS_TEST_CASE("tiledlupp/config/oot-counter/fires-in-stress-regime/N=12,tile_size=3") {
    constexpr int N  = 12;
    using Solver     = tdls::TiledLUppSolverStatic<double, N, in_tile_config<double, 3>>;
    const auto batch = tdls_tests::make_batch<double>(N, 200, 190500, 5e-10);
    std::vector<double> A(N * N), x(N);
    int piv[N];
    long total = 0;
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        int oot = 0;
        if (Solver::solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s), x.data(), 1, oot))
            total += oot;
    }
    TDLS_CHECK(total > 0);
}

TDLS_TEST_CASE(
    "tiledlupp/config/oot-counter/every-column-when-threshold-unreachable/N=12,tile_size=3") {
    constexpr int N  = 12;
    using Solver     = tdls::TiledLUppSolverStatic<double, N, always_oot_config<double, 3>>;
    const auto batch = tdls_tests::make_batch<double>(N, 100, 190600, 0.5);
    std::vector<double> A(N * N), x(N);
    int piv[N];
    double be_max = 0.0;
    int solved    = 0;
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        int oot = 0;
        if (Solver::solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s), x.data(), 1,
                                              oot)) {
            ++solved;
            TDLS_CHECK(oot == N);
            be_max = std::max(
                be_max, tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
        }
    }
    // Floor: every generated system must have been solved.
    TDLS_CHECK(solved == batch.count);
    TDLS_CHECK_LE(be_max, 1e-9);
}

namespace {

/// \brief Stress entries never exceed 5e-10: with singular_floor = 1e-3
/// every system is declared singular, while the default floor solves them.
/// \tparam Search pivot_search
template<tdls::PivotSearchPolicy Search>
void strict_floor_case() {
    constexpr int N = 12;
    using Strict  = tdls::TiledLUppSolverStatic<double, N, strict_floor_config<double, 3, Search>>;
    using Default = tdls::TiledLUppSolverStatic<
        double, N, tdls::TiledLUppConfig<double>{.tile_size = 3, .pivot_search = Search}>;
    const auto batch = tdls_tests::make_batch<double>(N, 100, 190700, 5e-10);
    std::vector<double> A(N * N), x(N);
    int piv[N];
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        TDLS_CHECK((!Strict::template solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s),
                                                                x.data(), 1)));
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        TDLS_CHECK((Default::template solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s),
                                                                x.data(), 1)));
    }
}

} // namespace

TDLS_TEST_CASE("tiledlupp/config/strict-singular_floor-rejects-tiny-pivots/N=12,tile_size=3") {
    strict_floor_case<tdls::PivotSearchPolicy::InTile>();
    strict_floor_case<tdls::PivotSearchPolicy::InColumnDeferred>();
    strict_floor_case<tdls::PivotSearchPolicy::InColumnImmediate>();
}

TDLS_TEST_CASE("tiledlupp/config/oot-knobs-are-ignored-by-a-whole-column-search/N=12,tile_size=3") {
    // The threshold that no entry reaches and the scan to the best
    // candidate, with a relative threshold: the bits of the defaults, and a
    // counter that holds the pivots taken under the tiles only.
    constexpr int N = 12;
    constexpr auto plain =
        tdls::TiledLUppConfig<double>{.tile_size = 3, .relative_pivot_threshold = 0.1};
    constexpr auto other = tdls::TiledLUppConfig<double>{.tile_size                = 3,
                                                         .oot_pivot_threshold      = 1e30,
                                                         .oot_first_acceptable     = false,
                                                         .relative_pivot_threshold = 0.1};
    using Plain          = tdls::TiledLUppSolverStatic<double, N, plain>;
    using Other          = tdls::TiledLUppSolverStatic<double, N, other>;
    const auto batch     = tdls_tests::make_batch<double>(N, 100, 190750, 0.5);
    std::vector<double> A(N * N), B(N * N), x(N), y(N);
    int piv[N], piv_other[N];
    long total = 0;
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, B.begin());
        int oot = -1, oot_other = -1;
        TDLS_CHECK((
            Plain::solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s), x.data(), 1, oot)));
        TDLS_CHECK((Other::solve<false, true, false>(B.data(), 1, piv_other, 1, batch.rhs(s),
                                                     y.data(), 1, oot_other)));
        TDLS_CHECK_BITWISE(A.data(), B.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv, piv_other, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x.data(), y.data(), static_cast<std::size_t>(N));
        TDLS_CHECK(oot == oot_other);
        TDLS_CHECK(oot >= 0 && oot < N);
        total += oot;
    }
    TDLS_CHECK(total > 0);
}

TDLS_TEST_CASE("tiledlupp/config/long-double-thresholds-from-double-literals/N=12,tile_size=3") {
    // Double literals are stored exactly and read back bit for bit by a
    // long double solver, which stays anchored on the backward error.
    constexpr int N       = 12;
    constexpr auto config = tdls::TiledLUppConfig<long double>{
        .tile_size = 3, .oot_pivot_threshold = 1e-12, .singular_floor = 1e-300};
    using Solver = tdls::TiledLUppSolverStatic<long double, N, config>;
    static_assert(Solver::oot_pivot_threshold == static_cast<long double>(1e-12));
    static_assert(Solver::singular_floor == static_cast<long double>(1e-300));
    const auto batch = tdls_tests::make_batch<long double>(N, 100, 190800, 0.5);
    std::vector<long double> A(N * N), x(N);
    int piv[N];
    int solved    = 0;
    double be_max = 0.0;
    for (int s = 0; s < batch.count; ++s) {
        std::copy(batch.matrix(s), batch.matrix(s) + N * N, A.begin());
        if (!Solver::solve<false, true, false>(A.data(), 1, piv, 1, batch.rhs(s), x.data(), 1))
            continue;
        ++solved;
        be_max = std::max(be_max,
                          tdls_tests::backward_error(batch.matrix(s), x.data(), batch.rhs(s), N));
    }
    TDLS_CHECK(solved == batch.count);
    TDLS_CHECK_LE(be_max, 1e-9);
}

TDLS_TEST_MAIN
