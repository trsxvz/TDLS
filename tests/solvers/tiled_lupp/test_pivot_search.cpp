/// \file
/// \brief The searches of a whole column (TiledLUppConfig::pivot_search):
/// their pivots, their multipliers and the bits of their results.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The oracle is a scalar elimination of the stored matrix, row by row,
/// which applies the rule of the InColumn values and knows the tiles only
/// to name the best row of the current one. With a
/// relative_pivot_threshold of 1 its pivots are those of
/// reference_factorize, the partial pivoting of LAPACK, and each case
/// checks it.
///
/// Each case solves one system under PivotSearchPolicy::InColumnDeferred
/// and InColumnImmediate. Under each: the pivots of the oracle, multipliers
/// bounded by the inverse of the threshold, as many pivots counted under
/// the tile as the interchanges hold, a small backward error. The same bits
/// under both row interchanges, from both solvers, caller-local or in
/// memory with a stride of 3, from the fused solve, its two halves, the
/// split one and the blocks of right-hand sides. The same bits from the two
/// values, under both schedules, where the target has no fused multiply-add:
/// the suites are built without contraction (tests/solvers/CMakeLists.txt).
/// Where it has one, InColumnDeferred alone fuses, and the last bits differ.
///
/// Four families of matrices. Random entries. Small entries in the columns
/// of a tile, in its rows only: InTile accepts them and loses digits, which
/// the last cases show. Entries of 2^63 shared by a row of the first tile
/// and a row under it, the others near 1: a candidate computed in another
/// order than the elimination reads a rounding error of the large entries
/// where the elimination finds zero, and the matrix looks singular. Two
/// rows of leading entries 1 and -1 at every other column, zero before it:
/// ties that no rounding breaks.
///
/// Two rows that share large entries up to their last bits, in the columns
/// of the first tile, then of the second, where a left-looking candidate
/// replays a tile. Rounding decides the pivots there, and no oracle knows
/// them: bounded multipliers and a small backward error, and the same bits
/// from the two values on the condition above.
///
/// Columns written by hand, whose pivot is known: at the bound of the
/// threshold, at singular_floor and under it, between the two floors.
///
/// The three values on one tile, and the systems that InTile loses: solved
/// with multipliers that nothing bounds under the tile, and an error that
/// follows them.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <tdls/tdls.hpp>

#include "entry_runner.hpp"
#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

using tdls::PivotSearchPolicy;

/// \brief Whether InColumnDeferred rounds as the two other values:
/// it fuses its multiply-adds where the target can.
/// \tparam T scalar type
template<typename T>
inline constexpr bool same_rounding = !tdls::detail::has_fused_multiply_add<T>;

/// \brief Families of matrices.
enum class Family {
    Random,    ///< entries in [-0.5, 0.5]
    SmallTile, ///< each diagonal tile scaled by small_entry
    Shared,    ///< two rows share large entries in the columns of the first tile
    Ties       ///< two candidates of magnitude 1 at every other column
};

/// \brief Scale of the diagonal tiles of Family::SmallTile: above the
/// default oot_pivot_threshold, so that InTile accepts them as pivots.
/// \tparam T scalar type
template<typename T>
inline constexpr T small_entry = std::is_same_v<T, float> ? T(1e-2) : T(1e-7);

/// \brief Events seen by the cases: a suite whose matrices stopped pivoting
/// must not pass.
struct Tally {
    long solved = 0; ///< systems solved
    long moved  = 0; ///< pivots taken away from the row in place
    long below  = 0; ///< pivots taken under the tile
    long kept   = 0; ///< rows kept in place of a larger candidate
};

/// \brief One system: the stored matrix, read row-major by the solvers
/// whatever the layout, and three right-hand sides.
/// \tparam T scalar type
template<typename T>
struct System {
    std::vector<T> A; ///< matrix, n x n
    std::vector<T> B; ///< right-hand sides, 3 columns of n
};

/// \brief Builds one system of a family.
/// \tparam T scalar type
/// \param[in]     n         dimension
/// \param[in]     tile_size tile size
/// \param[in]     family    family of the matrix
/// \param[in,out] g         generator over [-0.5, 0.5]
/// \return the system
template<typename T>
System<T> make_system(const int n, const int tile_size, const Family family,
                      tdls_tests::UniformGenerator& g) {
    System<T> s;
    for (int e = 0; e < n * n; ++e)
        s.A.push_back(T(g.next()));
    for (int e = 0; e < 3 * n; ++e)
        s.B.push_back(T(g.next()));
    if (family == Family::SmallTile)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (i / tile_size == j / tile_size) s.A[i * n + j] *= small_entry<T>;
    if (family == Family::Ties)
        for (int i = 0; i < n; ++i) {
            const int lead = 2 * std::min(i, n - 1 - i);
            std::fill_n(&s.A[i * n], lead, T(0));
            s.A[i * n + lead] = T(2 * i < n ? 1 : -1);
        }
    if (family == Family::Shared && n > tile_size) {
        s.A[0] = T(0.5);
        for (int j = 0; j < tile_size; ++j)
            s.A[(n - 1) * n + j] = s.A[j] *= T(0x1p64);
    }
    return s;
}

/// \brief Pivots of the rule of the InColumn values, from a scalar
/// elimination with physical row swaps.
/// \tparam T scalar type
/// \param[in]     n         dimension
/// \param[in]     tile_size tile size
/// \param[in]     threshold relative_pivot_threshold
/// \param[in]     A         matrix, eliminated on return
/// \param[in,out] tally     events seen
/// \return the row exchanged with row j at each column j
template<typename T>
std::vector<int> expected_pivots(const int n, const int tile_size, const T threshold,
                                 std::vector<T> A, Tally& tally) {
    std::vector<int> pivots(n);
    for (int j = 0; j < n; ++j) {
        const auto largest = [&](const int end) {
            int r = j;
            for (int i = j + 1; i < end; ++i)
                if (std::fabs(A[i * n + j]) > std::fabs(A[r * n + j])) r = i;
            return r;
        };
        const int end     = std::min((j / tile_size + 1) * tile_size, n);
        const int in_tile = largest(end);
        const int overall = largest(n);
        const T bound     = threshold * std::fabs(A[overall * n + j]);
        int r             = overall;
        if (std::fabs(A[in_tile * n + j]) >= bound) r = in_tile;
        if (std::fabs(A[j * n + j]) >= bound) r = j;
        pivots[j] = r;
        tally.moved += r != j;
        tally.below += r >= end;
        tally.kept += r != overall;
        if (r != j) std::swap_ranges(&A[j * n], &A[j * n] + n, &A[r * n]);
        for (int i = j + 1; i < n; ++i) {
            const T l = A[i * n + j] / A[j * n + j];
            for (int k = j + 1; k < n; ++k)
                A[i * n + k] -= l * A[j * n + k];
        }
    }
    return pivots;
}

/// \brief What a search leaves, the rows in the pivoted order.
/// \tparam T scalar type
template<typename T>
struct Outcome {
    std::vector<T> F;        ///< factors, n x n
    std::vector<int> pivots; ///< interchanges
    std::vector<T> X;        ///< solutions of the three right-hand sides
};

/// \brief Largest multiplier of a factorization with physical row
/// interchanges.
/// \tparam T scalar type
/// \param[in] n dimension
/// \param[in] F factors, n x n
/// \return the largest magnitude under the diagonal
template<typename T>
double largest_multiplier(const int n, const std::vector<T>& F) {
    double largest = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            largest = std::max(largest, std::fabs(double(F[i * n + j])));
    return largest;
}

/// \brief Number of interchanges that took a row under its tile.
/// \param[in] tile_size tile size
/// \param[in] pivots    row exchanged with row j at each column j
/// \return their number
int pivots_below(const int tile_size, const std::vector<int>& pivots) {
    int below = 0;
    for (int j = 0; j < static_cast<int>(pivots.size()); ++j)
        below += pivots[j] >= (j / tile_size + 1) * tile_size;
    return below;
}

/// \brief Solves one system with one configuration, by every path, and
/// checks them against each other and against the oracle.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration, with logical row interchanges
/// \param[in] s        system
/// \param[in] expected pivots of the oracle
/// \param[in] below    number of those taken under their tile
/// \return the factors, the interchanges and the solutions
template<typename T, int N, tdls::TiledLUppConfig<T> config>
Outcome<T> check_search(const System<T>& s, const std::vector<int>& expected, const long below) {
    constexpr auto physical = [] {
        auto c            = config;
        c.row_interchange = tdls::RowInterchange::Physical;
        return c;
    }();
    using Log               = tdls::TiledLUppSolverStatic<T, N, config>;
    using Phy               = tdls::TiledLUppSolverStatic<T, N, physical>;
    using LogDyn            = tdls::TiledLUppSolverDynamic<T, config>;
    using PhyDyn            = tdls::TiledLUppSolverDynamic<T, physical>;
    using LogCut            = tdls::TiledLUppSolverStatic<T, N, tdls_tests::in_passes(config, 2)>;
    using PhyCut            = tdls::TiledLUppSolverStatic<T, N, tdls_tests::in_passes(physical, 2)>;
    using PhyDynCut         = tdls::TiledLUppSolverDynamic<T, tdls_tests::in_passes(physical, 2)>;
    constexpr std::size_t n = N, n3 = 3 * n, nn = n * n;

    // The factors. Row i of the pivoted order lives at row pl[i] under the
    // logical interchanges, at row i under the physical ones.
    std::vector<T> Fl = s.A, Fp = s.A, Gl = s.A, Gp = s.A;
    std::vector<int> pl(n), pp(n), ql(n), qp(n);
    int cl = -1, cp = -1, dl = -1, dp = -1;
    TDLS_CHECK((Log::template factorize<true, true>(Fl.data(), 1, pl.data(), 1, cl)));
    TDLS_CHECK((Phy::template factorize<true, true>(Fp.data(), 1, pp.data(), 1, cp)));
    TDLS_CHECK(LogDyn::factorize(N, Gl.data(), 1, ql.data(), 1, dl));
    TDLS_CHECK(PhyDyn::factorize(N, Gp.data(), 1, qp.data(), 1, dp));
    TDLS_CHECK_BITWISE(Gl.data(), Fl.data(), nn);
    TDLS_CHECK_BITWISE(Gp.data(), Fp.data(), nn);
    TDLS_CHECK_BITWISE(ql.data(), pl.data(), n);
    TDLS_CHECK_BITWISE(qp.data(), pp.data(), n);
    std::vector<int> order(n);
    for (int i = 0; i < N; ++i)
        order[i] = i;
    for (int j = 0; j < N; ++j)
        std::swap(order[j], order[expected[j]]);
    TDLS_CHECK_BITWISE(pp.data(), expected.data(), n);
    TDLS_CHECK_BITWISE(pl.data(), order.data(), n);
    for (int i = 0; i < N; ++i)
        TDLS_CHECK_BITWISE(Fl.data() + order[i] * n, Fp.data() + i * n, n);
    for (const int count : {cl, cp, dl, dp})
        TDLS_CHECK(count == below);

    // Two roundings separate a multiplier from the ratio of the rule.
    constexpr double threshold = config.relative_pivot_threshold;
    TDLS_CHECK_LE(largest_multiplier(N, Fp) * threshold,
                  1 + 4 * double(std::numeric_limits<T>::epsilon()));

    // The solutions: one right-hand side, then three in passes of 2.
    std::vector<T> x(s.B.begin(), s.B.begin() + N), xp = x, xd = x, X = s.B, Xp = s.B, Xd = s.B;
    Log::template substitute_inplace<true, true, true>(Fl.data(), 1, pl.data(), 1, x.data(), 1);
    Phy::template substitute_inplace<true, true, true>(Fp.data(), 1, pp.data(), 1, xp.data(), 1);
    LogDyn::substitute_inplace(N, Gl.data(), 1, ql.data(), 1, xd.data(), 1);
    TDLS_CHECK_BITWISE(xp.data(), x.data(), n);
    TDLS_CHECK_BITWISE(xd.data(), x.data(), n);
    std::vector<T> F = s.A, G = s.A, H = s.A;
    TDLS_CHECK((LogCut::template solve_inplace_multirhs<3, true, true, true>(F.data(), 1, pl.data(),
                                                                             1, X.data(), 1, N)));
    TDLS_CHECK((PhyCut::template solve_inplace_multirhs<3, true, true, true>(G.data(), 1, pp.data(),
                                                                             1, Xp.data(), 1, N)));
    TDLS_CHECK(PhyDynCut::solve_inplace_multirhs(N, 3, H.data(), 1, qp.data(), 1, Xd.data(), 1, N));
    TDLS_CHECK_BITWISE(X.data(), x.data(), n);
    TDLS_CHECK_BITWISE(Xp.data(), X.data(), n3);
    TDLS_CHECK_BITWISE(Xd.data(), X.data(), n3);

    // The fused solve, then its two halves, on operands in memory with a
    // stride of 3.
    const auto strided = [&](const auto& solve, const std::vector<T>& factors,
                             const std::vector<int>& pivots) {
        std::vector<T> A(3 * nn), y(n3);
        std::vector<int> piv(n3);
        for (std::size_t e = 0; e < nn; ++e)
            A[3 * e] = s.A[e];
        for (std::size_t e = 0; e < n; ++e)
            y[3 * e] = s.B[e];
        TDLS_CHECK(solve(A.data(), piv.data(), y.data()));
        bool same = true;
        for (std::size_t e = 0; e < nn; ++e)
            same = same && std::memcmp(&A[3 * e], &factors[e], sizeof(T)) == 0;
        for (std::size_t e = 0; e < n; ++e)
            same = same && std::memcmp(&y[3 * e], &x[e], sizeof(T)) == 0 && piv[3 * e] == pivots[e];
        TDLS_CHECK(same);
    };
    strided(
        [](T* A, int* piv, T* y) {
            return Log::template solve_inplace<false, false, false>(A, 3, piv, 3, y, 3);
        },
        Fl, pl);
    strided(
        [](T* A, int* piv, T* y) {
            return Phy::template solve_inplace<false, false, false>(A, 3, piv, 3, y, 3);
        },
        Fp, pp);
    strided([](T* A, int* piv, T* y) { return LogDyn::solve_inplace(N, A, 3, piv, 3, y, 3); }, Fl,
            pl);
    strided([](T* A, int* piv, T* y) { return PhyDyn::solve_inplace(N, A, 3, piv, 3, y, 3); }, Fp,
            pp);
    strided(
        [](T* A, int* piv, T* y) {
            const bool ok =
                Log::template factorize_forward_inplace<false, false, false>(A, 3, piv, 3, y, 3);
            if (ok)
                Log::template backward_inplace_multirhs<1, false, false, false>(A, 3, piv, 3, y, 3,
                                                                                0);
            return ok;
        },
        Fl, pl);
    strided(
        [](T* A, int* piv, T* y) {
            const bool ok =
                Phy::template factorize_forward_inplace<false, false, false>(A, 3, piv, 3, y, 3);
            if (ok)
                Phy::template backward_inplace_multirhs<1, false, false, false>(A, 3, piv, 3, y, 3,
                                                                                0);
            return ok;
        },
        Fp, pp);
    strided(
        [](T* A, int* piv, T* y) {
            const bool ok = LogDyn::factorize_forward_inplace(N, A, 3, piv, 3, y, 3);
            if (ok) LogDyn::backward_inplace_multirhs(N, 1, A, 3, piv, 3, y, 3, 0);
            return ok;
        },
        Fl, pl);
    strided(
        [](T* A, int* piv, T* y) {
            const bool ok = PhyDyn::factorize_forward_inplace(N, A, 3, piv, 3, y, 3);
            if (ok) PhyDyn::backward_inplace_multirhs(N, 1, A, 3, piv, 3, y, 3, 0);
            return ok;
        },
        Fp, pp);
    return {Fp, pp, X};
}

/// \brief Largest backward error of the solutions of a system.
/// \tparam T scalar type
/// \param[in] n      dimension
/// \param[in] s      system
/// \param[in] layout layout of the stored matrix
/// \param[in] X      solutions, columns of n
/// \return the largest backward error
template<typename T>
double worst_error(const int n, const System<T>& s, const tdls::MatrixLayout layout,
                   const std::vector<T>& X) {
    std::vector<T> A = s.A;
    if (layout == tdls::MatrixLayout::ColMajor)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                A[i * n + j] = s.A[j * n + i];
    double worst = 0;
    for (int c = 0; c * n < static_cast<int>(X.size()); ++c)
        worst = std::max(
            worst, tdls_tests::backward_error(A.data(), X.data() + c * n, s.B.data() + c * n, n));
    return worst;
}

/// \brief One system under the two searches of the whole column.
/// \tparam T    scalar type
/// \tparam N    dimension
/// \tparam base configuration, whose pivot_search is replaced
/// \param[in]     family family of the matrix
/// \param[in,out] g      generator
/// \param[in,out] tally  events seen
template<typename T, int N, tdls::TiledLUppConfig<T> base>
void search_case(const Family family, tdls_tests::UniformGenerator& g, Tally& tally) {
    constexpr auto with = [](const PivotSearchPolicy search) {
        auto c         = base;
        c.pivot_search = search;
        return c;
    };
    constexpr T threshold = base.relative_pivot_threshold;
    const System<T> s     = make_system<T>(N, base.tile_size, family, g);
    std::vector<T> R      = s.A;
    std::vector<int> lapack(N);
    if (!tdls_tests::reference_factorize(R.data(), lapack.data(), N)) return;
    Tally seen;
    const std::vector<int> expected = expected_pivots<T>(N, base.tile_size, threshold, s.A, seen);
    if constexpr (threshold == T(1))
        TDLS_CHECK_BITWISE(expected.data(), lapack.data(), std::size_t(N));

    const Outcome<T> deferred =
        check_search<T, N, with(PivotSearchPolicy::InColumnDeferred)>(s, expected, seen.below);
    const Outcome<T> immediate =
        check_search<T, N, with(PivotSearchPolicy::InColumnImmediate)>(s, expected, seen.below);
    const double tolerance = 64 * double(std::numeric_limits<T>::epsilon()) / double(threshold);
    TDLS_CHECK_LE(worst_error(N, s, base.layout, deferred.X), tolerance);
    TDLS_CHECK_LE(worst_error(N, s, base.layout, immediate.X), tolerance);
    if constexpr (same_rounding<T>) {
        TDLS_CHECK_BITWISE(immediate.F.data(), deferred.F.data(), std::size_t(N) * N);
        TDLS_CHECK_BITWISE(immediate.X.data(), deferred.X.data(), std::size_t(3 * N));
    }
    ++tally.solved;
    tally.moved += seen.moved;
    tally.below += seen.below;
    tally.kept += seen.kept;
}

/// \brief Eight systems of each family. Enough of them must be solved, and
/// their pivots must leave the row in place and, when rows live under a
/// tile, the tile.
/// \tparam T    scalar type
/// \tparam N    dimension
/// \tparam base configuration, whose pivot_search is replaced
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> base>
void search_grid(const std::uint64_t seed) {
    tdls_tests::UniformGenerator g(seed, 0.5);
    Tally tally;
    for (const Family family : {Family::Random, Family::SmallTile, Family::Shared, Family::Ties})
        for (int rep = 0; rep < 8; ++rep)
            search_case<T, N, base>(family, g, tally);
    TDLS_CHECK(tally.solved >= 24);
    TDLS_CHECK(tally.moved >= 24);
    if constexpr (N > base.tile_size) TDLS_CHECK(tally.below >= 24);
    if constexpr (base.relative_pivot_threshold < T(1)) TDLS_CHECK(tally.kept >= 8);
}

/// \brief Factors one system with physical row interchanges, by both
/// solvers.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration, with physical row interchanges
/// \param[in] s system
/// \return the factors, the interchanges and the solution of the first
///         right-hand side
template<typename T, int N, tdls::TiledLUppConfig<T> config>
Outcome<T> factor_both(const System<T>& s) {
    static_assert(config.row_interchange == tdls::RowInterchange::Physical);
    using Static  = tdls::TiledLUppSolverStatic<T, N, config>;
    using Dynamic = tdls::TiledLUppSolverDynamic<T, config>;
    Outcome<T> r{s.A, std::vector<int>(N), {s.B.begin(), s.B.begin() + N}};
    std::vector<T> F = s.A;
    std::vector<int> pivots(N);
    int count = -1, count_dynamic = -1;
    TDLS_CHECK((Static::template factorize<true, true>(r.F.data(), 1, r.pivots.data(), 1, count)));
    TDLS_CHECK(Dynamic::factorize(N, F.data(), 1, pivots.data(), 1, count_dynamic));
    TDLS_CHECK_BITWISE(F.data(), r.F.data(), std::size_t(N) * N);
    TDLS_CHECK_BITWISE(pivots.data(), r.pivots.data(), std::size_t(N));
    const int below = pivots_below(config.tile_size, r.pivots);
    TDLS_CHECK(count == below);
    TDLS_CHECK(count_dynamic == below);
    Static::template substitute_inplace<true, true, true>(r.F.data(), 1, r.pivots.data(), 1,
                                                          r.X.data(), 1);
    return r;
}

/// \brief 200 systems with two rows that share large entries up to their
/// last bits, in the columns of one tile, under the two searches of the
/// whole column: bounded multipliers, a small backward error, and the same
/// bits where both round alike.
/// \tparam T     scalar type
/// \tparam N     dimension
/// \tparam base  configuration, whose pivot_search and row_interchange are
///         replaced
/// \tparam first first column of the tile, and first of the two rows
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> base, int first>
void cancellation_case(const std::uint64_t seed) {
    static_assert(first % base.tile_size == 0 && first + base.tile_size < N,
                  "the second row must live under the tile");
    constexpr auto with = [](const PivotSearchPolicy search) {
        auto c            = base;
        c.row_interchange = tdls::RowInterchange::Physical;
        c.pivot_search    = search;
        return c;
    };
    constexpr double epsilon = std::numeric_limits<T>::epsilon();
    constexpr T scale        = T(1 / epsilon);
    tdls_tests::UniformGenerator g(seed, 0.5);
    for (int rep = 0; rep < 200; ++rep) {
        System<T> s = make_system<T>(N, base.tile_size, Family::Random, g);
        for (int j = first; j < first + base.tile_size; ++j) {
            s.A[first * N + j] *= scale;
            s.A[(N - 1) * N + j] += s.A[first * N + j];
        }
        const Outcome<T> deferred = factor_both<T, N, with(PivotSearchPolicy::InColumnDeferred)>(s);
        const Outcome<T> immediate =
            factor_both<T, N, with(PivotSearchPolicy::InColumnImmediate)>(s);
        if constexpr (same_rounding<T>) {
            TDLS_CHECK_BITWISE(immediate.F.data(), deferred.F.data(), std::size_t(N) * N);
            TDLS_CHECK_BITWISE(immediate.pivots.data(), deferred.pivots.data(), std::size_t(N));
            TDLS_CHECK_BITWISE(immediate.X.data(), deferred.X.data(), std::size_t(N));
        }
        for (const Outcome<T>& r : {deferred, immediate}) {
            TDLS_CHECK_LE(largest_multiplier(N, r.F), 1 + 4 * epsilon);
            TDLS_CHECK_LE(worst_error(N, s, base.layout, r.X), 64 * epsilon);
        }
    }
}

/// \brief One column written by hand, the first of the tile that starts at
/// row first, under the two searches of the whole column and the two
/// schedules: the row that takes the pivot. oot_pivot_threshold is 1 and
/// singular_floor 1e-2.
/// \tparam N         dimension
/// \tparam tile_size tile size
/// \tparam first     first row of the tile, the rows before it diagonal
/// \tparam percent   relative_pivot_threshold, in hundredths
/// \param[in] column   entries of the column, from row first
/// \param[in] expected row that takes the pivot
template<int N, int tile_size, int first, int percent>
void column_case(const double (&column)[N - first], const int expected) {
    constexpr auto with = [](const PivotSearchPolicy search, const tdls::Schedule schedule) {
        return tdls::TiledLUppConfig<double>{.tile_size           = tile_size,
                                             .schedule            = schedule,
                                             .row_interchange     = tdls::RowInterchange::Physical,
                                             .pivot_search        = search,
                                             .oot_pivot_threshold = 1.0,
                                             .relative_pivot_threshold = percent / 100.0,
                                             .singular_floor           = 1e-2};
    };
    // After the column: ones above the diagonal, and a full last row.
    System<double> s{std::vector<double>(N * N), std::vector<double>(N, 1.0)};
    for (int i = 0; i < first; ++i)
        s.A[i * N + i] = 4;
    for (int i = first; i < N; ++i) {
        s.A[i * N + first] = column[i - first];
        for (int j = first + 1; j < N; ++j)
            s.A[i * N + j] = i == N - 1 ? 2 * (j - first) + 1 : j == i + 1;
    }
    const auto check = [&](const Outcome<double>& r) { TDLS_CHECK(r.pivots[first] == expected); };
    using tdls::Schedule;
    check(factor_both<double, N, with(PivotSearchPolicy::InColumnDeferred, Schedule::RightLooking)>(
        s));
    check(factor_both<double, N, with(PivotSearchPolicy::InColumnDeferred, Schedule::LeftLooking)>(
        s));
    check(
        factor_both<double, N, with(PivotSearchPolicy::InColumnImmediate, Schedule::RightLooking)>(
            s));
    check(factor_both<double, N, with(PivotSearchPolicy::InColumnImmediate, Schedule::LeftLooking)>(
        s));
}

/// \brief A configuration of the cases.
/// \tparam T scalar type
/// \param[in] tile      tile size
/// \param[in] schedule  schedule
/// \param[in] layout    layout
/// \param[in] threshold relative_pivot_threshold
/// \param[in] unroll    unroll policy
/// \return the configuration
template<typename T>
constexpr tdls::TiledLUppConfig<T>
searched(const int tile, const tdls::Schedule schedule, const tdls::MatrixLayout layout,
         const T threshold = T(1), const tdls::CodegenPolicy unroll = tdls::CodegenPolicy::Forced) {
    return {.tile_size                = tile,
            .schedule                 = schedule,
            .relative_pivot_threshold = threshold,
            .unroll_loops             = unroll,
            .layout                   = layout};
}

} // namespace

/// \brief Row-major layout.
constexpr auto RowMajor = tdls::MatrixLayout::RowMajor;
/// \brief Column-major layout.
constexpr auto ColMajor = tdls::MatrixLayout::ColMajor;
/// \brief Right-looking schedule.
constexpr auto RightLooking = tdls::Schedule::RightLooking;
/// \brief Left-looking schedule.
constexpr auto LeftLooking = tdls::Schedule::LeftLooking;

// Tiles of 3 in a matrix of 7: two full tiles and a tail of one row, the
// two schedules under the two layouts.
TDLS_TEST_CASE("tiledlupp/pivot_search/double/N=7,tile_size=3") {
    search_grid<double, 7, searched<double>(3, RightLooking, RowMajor)>(701);
    search_grid<double, 7, searched<double>(3, LeftLooking, RowMajor)>(702);
    search_grid<double, 7, searched<double>(3, RightLooking, ColMajor)>(703);
    search_grid<double, 7, searched<double>(3, LeftLooking, ColMajor)>(704);
}

// The default tile size in a matrix it divides, a threshold that keeps
// rows in place.
TDLS_TEST_CASE("tiledlupp/pivot_search/double/N=12,tile_size=4,threshold=0.1") {
    search_grid<double, 12, searched<double>(4, RightLooking, RowMajor, 0.1)>(711);
    search_grid<double, 12, searched<double>(4, LeftLooking, ColMajor, 0.1)>(712);
}

// The loops kept, then forbidden to unroll.
TDLS_TEST_CASE("tiledlupp/pivot_search/double/N=13,tile_size=6,unroll off") {
    search_grid<double, 13,
                searched<double>(6, LeftLooking, RowMajor, 1.0,
                                 tdls::CodegenPolicy::CompilerChoice)>(721);
    search_grid<double, 13,
                searched<double>(6, RightLooking, ColMajor, 0.5, tdls::CodegenPolicy::Forbidden)>(
        722);
}

TDLS_TEST_CASE("tiledlupp/pivot_search/float/N=11,tile_size=4") {
    search_grid<float, 11, searched<float>(4, RightLooking, ColMajor)>(731);
    search_grid<float, 11, searched<float>(4, LeftLooking, RowMajor)>(732);
    search_grid<float, 11, searched<float>(4, LeftLooking, ColMajor, 0.1f)>(733);
}

// The edges: tiles of one row, one row under the tile, a single tile that
// the matrix fills or not.
TDLS_TEST_CASE("tiledlupp/pivot_search/double/edges") {
    search_grid<double, 5, searched<double>(1, RightLooking, RowMajor)>(741);
    search_grid<double, 5, searched<double>(1, LeftLooking, RowMajor)>(742);
    search_grid<double, 9, searched<double>(2, LeftLooking, RowMajor, 0.5)>(743);
    search_grid<double, 6, searched<double>(5, RightLooking, RowMajor)>(744);
    search_grid<double, 6, searched<double>(6, RightLooking, RowMajor)>(745);
    search_grid<double, 5, searched<double>(8, RightLooking, RowMajor, 0.1)>(746);
}

namespace {

/// \brief The three values on one matrix that fits in a tile: the same
/// factors, pivots and solutions.
/// \tparam T    scalar type
/// \tparam N    dimension
/// \tparam base configuration of a single tile, whose pivot_search is
///         replaced
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> base>
void single_tile_case(const std::uint64_t seed) {
    static_assert(base.tile_size >= N, "one tile must hold the matrix");
    constexpr auto with = [](const PivotSearchPolicy search) {
        auto c         = base;
        c.pivot_search = search;
        return c;
    };
    const auto batch = tdls_tests::make_batch<T>(N, 16, seed, 0.5);
    const auto solve = [&]<PivotSearchPolicy search>(const int s, std::vector<T>& A,
                                                     std::vector<int>& piv, std::vector<T>& x) {
        A.assign(batch.matrix(s), batch.matrix(s) + N * N);
        x.assign(batch.rhs(s), batch.rhs(s) + N);
        piv.assign(N, -1);
        return tdls::TiledLUppSolverStatic<T, N, with(search)>::template solve_inplace<false, false,
                                                                                       false>(
            A.data(), 1, piv.data(), 1, x.data(), 1);
    };
    for (int s = 0; s < batch.count; ++s) {
        std::vector<T> A, x, A_other, x_other;
        std::vector<int> piv, piv_other;
        TDLS_CHECK(solve.template operator()<PivotSearchPolicy::InTile>(s, A, piv, x));
        const auto same = [&](const bool ok, const bool same_bits) {
            TDLS_CHECK(ok);
            TDLS_CHECK_BITWISE(piv_other.data(), piv.data(), std::size_t(N));
            if (!same_bits) return;
            TDLS_CHECK_BITWISE(A_other.data(), A.data(), std::size_t(N) * N);
            TDLS_CHECK_BITWISE(x_other.data(), x.data(), std::size_t(N));
        };
        same(solve.template operator()<PivotSearchPolicy::InColumnDeferred>(s, A_other, piv_other,
                                                                            x_other),
             same_rounding<T>);
        same(solve.template operator()<PivotSearchPolicy::InColumnImmediate>(s, A_other, piv_other,
                                                                             x_other),
             true);
    }
}

/// \brief Largest multiplier and largest backward error of one search on
/// systems whose diagonal tiles hold small entries.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration, with physical row interchanges
/// \param[in]  seed       generator seed
/// \param[out] multiplier largest multiplier of the easiest system
/// \param[out] error      backward error, the smallest and the largest
template<typename T, int N, tdls::TiledLUppConfig<T> config>
void small_tile_case(const std::uint64_t seed, double& multiplier, double (&error)[2]) {
    static_assert(config.row_interchange == tdls::RowInterchange::Physical);
    using Solver = tdls::TiledLUppSolverStatic<T, N, config>;
    tdls_tests::UniformGenerator g(seed, 0.5);
    multiplier = std::numeric_limits<double>::infinity();
    error[0]   = std::numeric_limits<double>::infinity();
    error[1]   = 0;
    for (int rep = 0; rep < 32; ++rep) {
        const System<T> s = make_system<T>(N, config.tile_size, Family::SmallTile, g);
        std::vector<T> F = s.A, X = s.B;
        int piv[N];
        TDLS_CHECK((Solver::template solve_inplace_multirhs<3, false, false, false>(
            F.data(), 1, piv, 1, X.data(), 1, N)));
        const double e = worst_error(N, s, config.layout, X);
        multiplier     = std::min(multiplier, largest_multiplier(N, F));
        error[0]       = std::min(error[0], e);
        error[1]       = std::max(error[1], e);
    }
}

} // namespace

// The large entries in the columns of the first tile, where a candidate
// replays the columns of that tile, then of the second, where it also
// replays the first tile under the left-looking schedule.
TDLS_TEST_CASE("tiledlupp/pivot_search/large-entries-cancel") {
    cancellation_case<double, 13, searched<double>(6, RightLooking, RowMajor), 0>(771);
    cancellation_case<double, 12, searched<double>(4, LeftLooking, RowMajor), 4>(772);
    cancellation_case<double, 8, searched<double>(3, LeftLooking, RowMajor), 3>(773);
    cancellation_case<
        double, 13,
        searched<double>(5, LeftLooking, RowMajor, 1.0, tdls::CodegenPolicy::CompilerChoice), 5>(
        774);
    cancellation_case<
        float, 13, searched<float>(4, LeftLooking, ColMajor, 1.0f, tdls::CodegenPolicy::Forbidden),
        4>(775);
}

// Each column on a full tile with rows under it, on the last partial tile
// and on a single tile.
TDLS_TEST_CASE("tiledlupp/pivot_search/columns-at-the-bounds") {
    // A row at exactly half of the largest entry keeps the pivot at 0.5.
    column_case<4, 2, 0, 50>({1, 1.5, 2, 0}, 0);
    column_case<4, 2, 0, 50>({0, 1, 2, 0}, 1);
    column_case<5, 3, 3, 50>({1, 2}, 3);
    column_case<2, 3, 0, 50>({1, 2}, 0);
    // The largest entry at exactly singular_floor: accepted.
    column_case<4, 2, 0, 50>({0, 0, 1e-2, 0}, 2);
    column_case<5, 3, 3, 50>({0, 1e-2}, 4);
    column_case<2, 3, 0, 50>({0, 1e-2}, 1);
    // A quarter of the largest entry at 0.1, but under singular_floor.
    column_case<4, 2, 0, 10>({5e-3, 0, 2e-2, 0}, 2);
    column_case<4, 2, 0, 10>({0, 5e-3, 2e-2, 0}, 2);
    column_case<5, 3, 3, 10>({5e-3, 2e-2}, 4);
    column_case<2, 3, 0, 10>({5e-3, 2e-2}, 1);
    // The same between singular_floor and oot_pivot_threshold: kept.
    column_case<4, 2, 0, 10>({5e-2, 0, 2e-1, 0}, 0);
    column_case<4, 2, 0, 10>({0, 5e-2, 2e-1, 0}, 1);
    column_case<5, 3, 3, 10>({5e-2, 2e-1}, 3);
    column_case<2, 3, 0, 10>({5e-2, 2e-1}, 0);
}

TDLS_TEST_CASE("tiledlupp/pivot_search/one-tile-holds-the-whole-column") {
    constexpr auto physical = [](tdls::TiledLUppConfig<double> c) {
        c.row_interchange = tdls::RowInterchange::Physical;
        return c;
    };
    single_tile_case<double, 7, searched<double>(7, RightLooking, RowMajor)>(751);
    single_tile_case<double, 7, searched<double>(7, RightLooking, RowMajor, 0.1)>(752);
    single_tile_case<double, 5, physical(searched<double>(6, LeftLooking, ColMajor, 0.1))>(753);
    single_tile_case<float, 6, searched<float>(8, LeftLooking, RowMajor)>(754);
}

TDLS_TEST_CASE("tiledlupp/pivot_search/in-tile-loses-digits-on-small-tiles/N=12,tile_size=4") {
    constexpr auto with = [](const PivotSearchPolicy search, const double threshold) {
        return tdls::TiledLUppConfig<double>{.tile_size       = 4,
                                             .row_interchange = tdls::RowInterchange::Physical,
                                             .pivot_search    = search,
                                             .relative_pivot_threshold = threshold};
    };
    double multiplier = 0, error[2] = {0, 0};
    // The pivots of a tile are near 1e-7, the entries under it near 1:
    // every system loses at least five digits.
    small_tile_case<double, 12, with(PivotSearchPolicy::InTile, 1.0)>(761, multiplier, error);
    TDLS_CHECK(multiplier >= 1e6);
    TDLS_CHECK(error[0] >= 1e-11);
    small_tile_case<double, 12, with(PivotSearchPolicy::InColumnDeferred, 1.0)>(761, multiplier,
                                                                                error);
    TDLS_CHECK_LE(error[1], 1e-15);
    small_tile_case<double, 12, with(PivotSearchPolicy::InColumnImmediate, 1.0)>(761, multiplier,
                                                                                 error);
    TDLS_CHECK_LE(error[1], 1e-15);
    small_tile_case<double, 12, with(PivotSearchPolicy::InColumnDeferred, 0.1)>(761, multiplier,
                                                                                error);
    TDLS_CHECK_LE(error[1], 1e-13);
}

TDLS_TEST_MAIN
