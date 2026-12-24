/// \file
/// \brief Suite of the CooperativeLUppConfig knobs.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Each compile-time knob is checked through its observable contract:
/// unroll_loops and inline_functions never change any value (bitwise
/// equivalence of their three settings, on the sequential path of a small
/// system and on a group of threads, fused and split, under both row
/// interchanges), and neither does runtime_indices (its two settings, the
/// second one with and without unrolled loops); a relative
/// pivot threshold keeps the row in place exactly when it reaches its
/// fraction of the column maximum and the singularity floor; a raised
/// singular_floor turns tiny-pivot batches into singular verdicts, which
/// the default floor solves; a long double configuration takes its
/// floating-point knobs as double literals, stored exactly; and the
/// default configuration carries the documented values. rows_per_thread,
/// row_interchange and layout have their own bridge suites.

#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <tdls/tdls.hpp>

// Under inline_functions = Forced the whole solve is inlined into the
// functions of the group runner, and clang reports there, through
// -Wpass-failed, a forced unrolling that it could not perform: a failed
// performance hint, out of reach of the suppression scoped to the TDLS
// headers.
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

#include "generators.hpp"
#include "group_runner.hpp"
#include "harness.hpp"

namespace {

/// \brief Compares three configurations on one reproducible batch: the
/// three values of a code generation knob, which never change any value.
/// \tparam N               system dimension
/// \tparam First           reference configuration
/// \tparam Second          configuration compared with the first
/// \tparam Third           configuration compared with the first
/// \tparam internal_rhs    residency of the right-hand side and solution
/// \tparam internal_piv    residency of the pivot
/// \tparam internal_matrix residency of the matrix
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<int N, tdls::CooperativeLUppConfig<double> First,
         tdls::CooperativeLUppConfig<double> Second, tdls::CooperativeLUppConfig<double> Third,
         bool internal_rhs = false, bool internal_piv = true, bool internal_matrix = false>
void same_values_case(const int count, const std::uint64_t seed) {
    using RunnerA =
        tdls_tests::GroupRunner<double, N, First, internal_rhs, internal_piv, internal_matrix>;
    using RunnerB =
        tdls_tests::GroupRunner<double, N, Second, internal_rhs, internal_piv, internal_matrix>;
    using RunnerC =
        tdls_tests::GroupRunner<double, N, Third, internal_rhs, internal_piv, internal_matrix>;
    const auto batch = tdls_tests::make_batch<double>(N, count, seed, 0.5);
    std::vector<double> A_a(N * N), A_b(N * N), A_c(N * N);
    int piv_a[N], piv_b[N], piv_c[N];
    double x_a[N], x_b[N], x_c[N];
    int compared = 0;
    for (int s = 0; s < count; ++s) {
        tdls_tests::for_paths<tdls_tests::Path::fused, tdls_tests::Path::split>([&](auto tag) {
            constexpr auto path = decltype(tag)::value;
            bool uniform_a = false, uniform_b = false, uniform_c = false;
            const bool ok_a = RunnerA::template run<path>(batch.matrix(s), batch.rhs(s), A_a.data(),
                                                          piv_a, x_a, uniform_a);
            const bool ok_b = RunnerB::template run<path>(batch.matrix(s), batch.rhs(s), A_b.data(),
                                                          piv_b, x_b, uniform_b);
            const bool ok_c = RunnerC::template run<path>(batch.matrix(s), batch.rhs(s), A_c.data(),
                                                          piv_c, x_c, uniform_c);
            TDLS_CHECK(ok_a && ok_b && ok_c && uniform_a && uniform_b && uniform_c);
            TDLS_CHECK_BITWISE(A_a.data(), A_b.data(), static_cast<std::size_t>(N) * N);
            TDLS_CHECK_BITWISE(piv_a, piv_b, static_cast<std::size_t>(N));
            TDLS_CHECK_BITWISE(x_a, x_b, static_cast<std::size_t>(N));
            TDLS_CHECK_BITWISE(A_a.data(), A_c.data(), static_cast<std::size_t>(N) * N);
            TDLS_CHECK_BITWISE(piv_a, piv_c, static_cast<std::size_t>(N));
            TDLS_CHECK_BITWISE(x_a, x_c, static_cast<std::size_t>(N));
            ++compared;
        });
    }
    // Floor: both paths compared on every system.
    TDLS_CHECK(compared == 2 * count);
}

/// \brief Compares the three unroll settings on one reproducible batch.
/// \tparam N               system dimension
/// \tparam rows_per_thread rows held by each thread
/// \tparam interchange     row interchanges
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<int N, int rows_per_thread,
         tdls::RowInterchange interchange = tdls::RowInterchange::Logical>
void unroll_case(const int count, const std::uint64_t seed) {
    constexpr auto unrolled =
        tdls::CooperativeLUppConfig<double>{.rows_per_thread = rows_per_thread,
                                            .row_interchange = interchange,
                                            .unroll_loops    = tdls::CodegenPolicy::Forced};
    constexpr auto rolled =
        tdls::CooperativeLUppConfig<double>{.rows_per_thread = rows_per_thread,
                                            .row_interchange = interchange,
                                            .unroll_loops    = tdls::CodegenPolicy::CompilerChoice};
    constexpr auto forbidden =
        tdls::CooperativeLUppConfig<double>{.rows_per_thread = rows_per_thread,
                                            .row_interchange = interchange,
                                            .unroll_loops    = tdls::CodegenPolicy::Forbidden};
    same_values_case<N, unrolled, rolled, forbidden>(count, seed);
}

/// \brief Compares the three inlining settings on one reproducible batch,
/// with the compile-time solver then with the runtime one.
/// \tparam N               system dimension
/// \tparam rows_per_thread rows held by each thread
/// \tparam interchange     row interchanges
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<int N, int rows_per_thread,
         tdls::RowInterchange interchange = tdls::RowInterchange::Logical>
void inline_case(const int count, const std::uint64_t seed) {
    constexpr auto left_to_compiler = tdls::CooperativeLUppConfig<double>{
        .rows_per_thread  = rows_per_thread,
        .row_interchange  = interchange,
        .inline_functions = tdls::CodegenPolicy::CompilerChoice};
    constexpr auto forced =
        tdls::CooperativeLUppConfig<double>{.rows_per_thread  = rows_per_thread,
                                            .row_interchange  = interchange,
                                            .inline_functions = tdls::CodegenPolicy::Forced};
    constexpr auto forbidden =
        tdls::CooperativeLUppConfig<double>{.rows_per_thread  = rows_per_thread,
                                            .row_interchange  = interchange,
                                            .inline_functions = tdls::CodegenPolicy::Forbidden};
    same_values_case<N, left_to_compiler, forced, forbidden>(count, seed);
    // Each solver inherits the copy of its body that the knob names.
    static_assert(std::is_base_of_v<tdls::detail::CooperativeLUppSolverStaticImpl<
                                        double, N, forced, tdls::CodegenPolicy::Forced>,
                                    tdls::CooperativeLUppSolverStatic<double, N, forced>>);
    static_assert(std::is_base_of_v<tdls::detail::CooperativeLUppSolverStaticImpl<
                                        double, N, forbidden, tdls::CodegenPolicy::Forbidden>,
                                    tdls::CooperativeLUppSolverStatic<double, N, forbidden>>);
    static_assert(std::is_base_of_v<tdls::detail::CooperativeLUppSolverDynamicImpl<
                                        double, forced, tdls::CodegenPolicy::Forced>,
                                    tdls::CooperativeLUppSolverDynamic<double, forced>>);
    static_assert(std::is_base_of_v<tdls::detail::CooperativeLUppSolverDynamicImpl<
                                        double, forbidden, tdls::CodegenPolicy::Forbidden>,
                                    tdls::CooperativeLUppSolverDynamic<double, forbidden>>);

    // The runtime solver follows the knob in the same way.
    using RuntimeA   = tdls_tests::DynamicGroupRunner<double, left_to_compiler>;
    using RuntimeB   = tdls_tests::DynamicGroupRunner<double, forced>;
    using RuntimeC   = tdls_tests::DynamicGroupRunner<double, forbidden>;
    const auto batch = tdls_tests::make_batch<double>(N, count, seed, 0.5);
    std::vector<double> A_a(N * N), A_b(N * N), A_c(N * N);
    int piv_a[N], piv_b[N], piv_c[N];
    double x_a[N], x_b[N], x_c[N];
    int compared = 0;
    for (int s = 0; s < count; ++s) {
        bool uniform_a = false, uniform_b = false, uniform_c = false;
        const bool ok_a = RuntimeA::template run<tdls_tests::Path::fused>(
            N, batch.matrix(s), batch.rhs(s), A_a.data(), piv_a, x_a, uniform_a);
        const bool ok_b = RuntimeB::template run<tdls_tests::Path::fused>(
            N, batch.matrix(s), batch.rhs(s), A_b.data(), piv_b, x_b, uniform_b);
        const bool ok_c = RuntimeC::template run<tdls_tests::Path::fused>(
            N, batch.matrix(s), batch.rhs(s), A_c.data(), piv_c, x_c, uniform_c);
        TDLS_CHECK(ok_a && ok_b && ok_c && uniform_a && uniform_b && uniform_c);
        TDLS_CHECK_BITWISE(A_a.data(), A_b.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv_a, piv_b, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x_a, x_b, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(A_a.data(), A_c.data(), static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv_a, piv_c, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x_a, x_c, static_cast<std::size_t>(N));
        ++compared;
    }
    // Floor: every system compared with the runtime solver too.
    TDLS_CHECK(compared == count);
}

/// \brief Configuration of a case of runtime_indices.
/// \param[in] rows_per_thread rows held by each thread
/// \param[in] interchange     row interchanges
/// \param[in] layout          layout of the stored matrix
/// \param[in] lapack          relative_pivot_threshold of 1, the pivot
///            choice of LAPACK, instead of the default
/// \param[in] unroll          unroll_loops
/// \param[in] indices         runtime_indices
/// \return the configuration
constexpr tdls::CooperativeLUppConfig<double>
indices_config(const int rows_per_thread, const tdls::RowInterchange interchange,
               const tdls::MatrixLayout layout, const bool lapack, const tdls::CodegenPolicy unroll,
               const tdls::CodegenPolicy indices) {
    tdls::CooperativeLUppConfig<double> c;
    c.rows_per_thread = rows_per_thread;
    c.row_interchange = interchange;
    c.unroll_loops    = unroll;
    c.runtime_indices = indices;
    c.layout          = layout;
    if (lapack) c.relative_pivot_threshold = 1.0;
    return c;
}

/// \brief Compares the two settings of runtime_indices on one reproducible
/// batch: the pivot row copied from and to its slot by selects, by the
/// slot index, and by the slot index with the loops left to the compiler.
/// Three residencies: the pivots alone caller-local, every operand
/// caller-local, the pivots alone in memory. Under the column-major
/// layout the fused solve carries the right-hand side with the rows, and
/// the pivot row is copied with its entry.
/// \tparam N               system dimension
/// \tparam rows_per_thread rows held by each thread
/// \tparam interchange     row interchanges
/// \tparam layout          layout of the stored matrix
/// \tparam lapack          relative_pivot_threshold of 1, the pivot choice
///         of LAPACK, instead of the default
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<int N, int rows_per_thread, tdls::RowInterchange interchange,
         tdls::MatrixLayout layout = tdls::MatrixLayout::RowMajor, bool lapack = false>
void runtime_indices_case(const int count, const std::uint64_t seed) {
    using tdls::CodegenPolicy;
    constexpr auto tested  = indices_config(rows_per_thread, interchange, layout, lapack,
                                            CodegenPolicy::Forced, CodegenPolicy::Tested);
    constexpr auto indexed = indices_config(rows_per_thread, interchange, layout, lapack,
                                            CodegenPolicy::Forced, CodegenPolicy::Indexed);
    constexpr auto indexed_rolled =
        indices_config(rows_per_thread, interchange, layout, lapack, CodegenPolicy::CompilerChoice,
                       CodegenPolicy::Indexed);
    same_values_case<N, tested, indexed, indexed_rolled>(count, seed);
    same_values_case<N, tested, indexed, indexed_rolled, true, true, true>(count, seed + 1);
    same_values_case<N, tested, indexed, indexed_rolled, true, false, true>(count, seed + 2);
}

/// \brief Solves one 4 x 4 system on a group of two threads through the
/// fused path and returns the pivot entry of row 0 of S, the matrix the
/// solver factors: 0 when the row in place kept the first pivot, 1 when
/// row 1 took it. Both row interchanges record the exchange of rows 0
/// and 1 the same way.
/// \tparam Config solver configuration
/// \param[in]  S0 matrix S, contiguous row-major: the matrix A itself
///             under the column-major layout, its transpose under the
///             row-major one
/// \param[in]  b0 right-hand side
/// \param[out] ok verdict, uniform across the group
/// \return the pivot entry of row 0 of S
template<tdls::CooperativeLUppConfig<double> Config>
int first_pivot(const double* S0, const double* b0, bool& ok) {
    using Runner = tdls_tests::GroupRunner<double, 4, Config, false, false, false>;
    double A0[16];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A0[r * 4 + c] =
                Config.layout == tdls::MatrixLayout::RowMajor ? S0[c * 4 + r] : S0[r * 4 + c];
    std::vector<double> A_out(16), x(4);
    int piv[4];
    bool uniform = false;
    ok =
        Runner::template run<tdls_tests::Path::fused>(A0, b0, A_out.data(), piv, x.data(), uniform);
    ok = ok && uniform;
    return piv[0];
}

/// \brief Configuration of a group of two threads with the given
/// relative threshold and singularity floor, built by member assignment.
/// \param[in] threshold relative pivot threshold
/// \param[in] floor     singularity floor
/// \return the configuration, under logical row interchanges
constexpr tdls::CooperativeLUppConfig<double>
threshold_config(const double threshold, const double floor = std::numeric_limits<double>::min()) {
    tdls::CooperativeLUppConfig<double> config{};
    config.rows_per_thread          = 2;
    config.relative_pivot_threshold = threshold;
    config.singular_floor           = floor;
    config.unroll_loops             = tdls::CodegenPolicy::CompilerChoice;
    return config;
}

/// \brief The given configuration under physical row interchanges.
/// \param[in] config configuration under logical row interchanges
/// \return the same configuration, with physical row interchanges
constexpr tdls::CooperativeLUppConfig<double> physical(tdls::CooperativeLUppConfig<double> config) {
    config.row_interchange = tdls::RowInterchange::Physical;
    return config;
}

/// \brief The given configuration under the column-major layout.
/// \param[in] config configuration under the row-major layout
/// \return the same configuration, column-major
constexpr tdls::CooperativeLUppConfig<double>
column_major(tdls::CooperativeLUppConfig<double> config) {
    config.layout = tdls::MatrixLayout::ColMajor;
    return config;
}

/// \brief Checks the pivot choice of one configuration under both row
/// interchanges and both layouts.
/// \tparam Config solver configuration, under logical row interchanges
///         and the row-major layout
/// \param[in] S0     matrix S, contiguous row-major
/// \param[in] b0     right-hand side
/// \param[in] expect expected pivot entry of row 0 of S
template<tdls::CooperativeLUppConfig<double> Config>
void check_first_pivot(const double* S0, const double* b0, const int expect) {
    bool ok_l = false, ok_p = false, ok_lc = false, ok_pc = false;
    TDLS_CHECK(first_pivot<Config>(S0, b0, ok_l) == expect);
    TDLS_CHECK(first_pivot<physical(Config)>(S0, b0, ok_p) == expect);
    TDLS_CHECK(first_pivot<column_major(Config)>(S0, b0, ok_lc) == expect);
    TDLS_CHECK(first_pivot<column_major(physical(Config))>(S0, b0, ok_pc) == expect);
    TDLS_CHECK(ok_l && ok_p && ok_lc && ok_pc);
}

/// \brief Solves a batch of tiny-entry systems under the given floor and
/// counts the singular verdicts.
/// \tparam Config solver configuration
/// \param[in] batch the systems
/// \return the number of singular verdicts
template<tdls::CooperativeLUppConfig<double> Config>
int singular_count(const tdls_tests::SystemBatch<double>& batch) {
    using Runner = tdls_tests::GroupRunner<double, 12, Config, false, false, false>;
    std::vector<double> A_out(144), x(12);
    int piv[12];
    int singular = 0;
    for (int s = 0; s < batch.count; ++s) {
        bool uniform = false;
        if (!Runner::template run<tdls_tests::Path::fused>(batch.matrix(s), batch.rhs(s),
                                                           A_out.data(), piv, x.data(), uniform))
            ++singular;
        TDLS_CHECK(uniform);
    }
    return singular;
}

} // namespace

TDLS_TEST_CASE("cooperativelupp/knobs/unroll/double/N=7,rows_per_thread=7") {
    unroll_case<7, 7>(100, 670707);
}
TDLS_TEST_CASE("cooperativelupp/knobs/unroll/double/N=8,rows_per_thread=3") {
    unroll_case<8, 3>(30, 670803);
}
TDLS_TEST_CASE("cooperativelupp/knobs/unroll/double/N=7,rows_per_thread=7,physical") {
    unroll_case<7, 7, tdls::RowInterchange::Physical>(100, 670717);
}
TDLS_TEST_CASE("cooperativelupp/knobs/unroll/double/N=8,rows_per_thread=3,physical") {
    unroll_case<8, 3, tdls::RowInterchange::Physical>(30, 670813);
}
TDLS_TEST_CASE("cooperativelupp/knobs/inline/double/N=7,rows_per_thread=7") {
    inline_case<7, 7>(100, 680707);
}
TDLS_TEST_CASE("cooperativelupp/knobs/inline/double/N=8,rows_per_thread=3") {
    inline_case<8, 3>(30, 680803);
}
TDLS_TEST_CASE("cooperativelupp/knobs/inline/double/N=8,rows_per_thread=3,physical") {
    inline_case<8, 3, tdls::RowInterchange::Physical>(30, 680813);
}

TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=7,rows_per_thread=7,physical") {
    runtime_indices_case<7, 7, tdls::RowInterchange::Physical>(100, 690717);
}
TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=8,rows_per_thread=3,physical") {
    runtime_indices_case<8, 3, tdls::RowInterchange::Physical>(30, 690813);
}
TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=9,rows_per_thread=2,physical") {
    runtime_indices_case<9, 2, tdls::RowInterchange::Physical>(30, 690912);
}
TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=8,rows_per_thread=3") {
    runtime_indices_case<8, 3, tdls::RowInterchange::Logical>(30, 690803);
}
TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=7,rows_per_thread=7,col-major") {
    runtime_indices_case<7, 7, tdls::RowInterchange::Physical, tdls::MatrixLayout::ColMajor>(
        100, 690727);
}
TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=8,rows_per_thread=3,col-major") {
    runtime_indices_case<8, 3, tdls::RowInterchange::Physical, tdls::MatrixLayout::ColMajor>(
        30, 690823);
}
TDLS_TEST_CASE("cooperativelupp/knobs/runtime_indices/double/N=9,rows_per_thread=2,lapack") {
    runtime_indices_case<9, 2, tdls::RowInterchange::Physical, tdls::MatrixLayout::ColMajor, true>(
        30, 690922);
    runtime_indices_case<9, 2, tdls::RowInterchange::Physical, tdls::MatrixLayout::RowMajor, true>(
        30, 690932);
}
TDLS_TEST_CASE("cooperativelupp/knobs/relative-pivot-threshold") {
    // Column 0 of S: the row in place holds 0.5, row 1 the maximum 1. The
    // other columns are diagonally dominant, and keep their pivots in
    // place.
    const double S0[16] = {0.5, 0.1, 0.0, 0.0, 1.0, 4.0, 0.1, 0.0,
                           0.1, 0.0, 4.0, 0.1, 0.0, 0.1, 0.0, 4.0};
    const double b0[4]  = {1.0, 2.0, 3.0, 4.0};
    check_first_pivot<threshold_config(1.0)>(S0, b0, 1);  // LAPACK: the maximum wins
    check_first_pivot<threshold_config(0.6)>(S0, b0, 1);  // 0.5 below 0.6 * 1
    check_first_pivot<threshold_config(0.5)>(S0, b0, 0);  // 0.5 reaches 0.5 * 1: kept
    check_first_pivot<threshold_config(0.25)>(S0, b0, 0); // kept a fortiori
}

TDLS_TEST_CASE("cooperativelupp/knobs/relative-pivot-threshold-below-floor") {
    // The row in place holds 5e-4, above 0.001 times the maximum 0.1 but
    // below the floor 1e-3: it must not keep the pivot, which goes to row 1.
    const double S0[16] = {5e-4, 0.1, 0.0, 0.0, 0.1, 4.0, 0.1, 0.0,
                           0.0,  0.1, 4.0, 0.1, 0.0, 0.0, 0.1, 4.0};
    const double b0[4]  = {1.0, 2.0, 3.0, 4.0};
    check_first_pivot<threshold_config(0.001, 1e-3)>(S0, b0, 1);
}

TDLS_TEST_CASE("cooperativelupp/knobs/singular-floor") {
    // Entries of magnitude at most 1e-6: every pivot falls below a 1e-3
    // floor, none below the default one.
    const auto batch = tdls_tests::make_batch<double>(12, 50, 670400, 1e-6);
    constexpr auto raised =
        tdls::CooperativeLUppConfig<double>{.rows_per_thread = 3,
                                            .singular_floor  = 1e-3,
                                            .unroll_loops    = tdls::CodegenPolicy::CompilerChoice};
    constexpr auto standard = tdls::CooperativeLUppConfig<double>{
        .rows_per_thread = 3, .unroll_loops = tdls::CodegenPolicy::CompilerChoice};
    TDLS_CHECK(singular_count<raised>(batch) == batch.count);
    TDLS_CHECK(singular_count<standard>(batch) == 0);
}

TDLS_TEST_CASE("cooperativelupp/knobs/long-double-knobs-are-exact") {
    constexpr auto config = tdls::CooperativeLUppConfig<long double>{
        .relative_pivot_threshold = 0.1, .singular_floor = 1e-300};
    using Solver  = tdls::CooperativeLUppSolverStatic<long double, 12, config>;
    using Dynamic = tdls::CooperativeLUppSolverDynamic<long double, config>;
    TDLS_CHECK(Solver::relative_pivot_threshold == static_cast<long double>(0.1));
    TDLS_CHECK(Solver::singular_floor == static_cast<long double>(1e-300));
    TDLS_CHECK(Dynamic::relative_pivot_threshold == static_cast<long double>(0.1));
}

TDLS_TEST_CASE("cooperativelupp/knobs/defaults") {
    constexpr auto config = tdls::CooperativeLUppConfig<double>{};
    TDLS_CHECK(config.rows_per_thread == 1);
    TDLS_CHECK(config.row_interchange == tdls::RowInterchange::Logical);
    TDLS_CHECK(static_cast<double>(config.relative_pivot_threshold) == 0.1);
    TDLS_CHECK(static_cast<double>(config.singular_floor) == std::numeric_limits<double>::min());
    TDLS_CHECK(config.unroll_loops == tdls::CodegenPolicy::Forced);
    TDLS_CHECK(config.inline_functions == tdls::CodegenPolicy::CompilerChoice);
    TDLS_CHECK(config.runtime_indices == tdls::CodegenPolicy::Tested);
    TDLS_CHECK(config.layout == tdls::MatrixLayout::RowMajor);
    using Solver = tdls::CooperativeLUppSolverStatic<double, 12>;
    TDLS_CHECK(Solver::rows_per_thread == 1 && Solver::threads_per_system == 12);
    TDLS_CHECK(Solver::relative_pivot_threshold == 0.1 && Solver::workspace_size == 3 * 12 + 2);
}

TDLS_TEST_MAIN
