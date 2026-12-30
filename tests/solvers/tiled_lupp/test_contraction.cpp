/// \file
/// \brief The deferred search of a whole column
/// (PivotSearchPolicy::InColumnDeferred) where the compiler may fuse the
/// multiply-adds.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The deferred search computes a candidate under the tile twice: to
/// compare it, then to eliminate its row. A compiler that fuses a
/// multiply-add at one of the two places only rounds the two values
/// differently. This suite is built twice for it, with the FMA instructions
/// of x86 where the processor has them (tests/solvers/CMakeLists.txt). The
/// first build, contraction, allows the contraction at -O2. The second,
/// contraction_off, forbids it as the other suites do: the explicit
/// multiply-adds alone are fused.
///
/// Two families of systems turn such a difference into a wrong solution.
/// Their entries have magnitude 1 at most. A candidate cancels to zero or to
/// a rounding error, by the way the multiply-adds are rounded, and a tiny
/// pivot competes with it. The difference shows in the row pulled into the
/// tile, or in the sums over an earlier tile that the left-looking schedule
/// replays. The oracle is the backward error, and the bound of the
/// multipliers.
///
/// The third family has matrices of a rank below their dimension, over three
/// tiles and two more rows. Past the rank every candidate is a rounding error,
/// so that a difference in any product before it can break the bound of the
/// multipliers, the only oracle there.
///
/// No tie of bits with another search: rounding decides the pivots here.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

/// \brief One system.
/// \tparam T scalar type
template<typename T>
struct System {
    std::vector<T> A; ///< matrix, n x n
    std::vector<T> b; ///< right-hand side
};

/// \brief A tiny number whose square stays above the default
/// singular_floor.
/// \tparam T scalar type
template<typename T>
inline constexpr T tiny = std::numeric_limits<T>::digits > 24 ? T(0x1p-66) : T(0x1p-30);

/// \brief Draws of a system that must separate the two roundings. The bound
/// is for a compiler whose std::fma rounds twice, where no draw does.
inline constexpr int max_attempts = 100;

/// \brief x * y rounded to T, whatever the compiler fuses around the call.
/// \tparam T scalar type
/// \param[in] x first factor
/// \param[in] y second factor
/// \return the rounded product
template<typename T>
T rounded_product(const T x, const T y) {
    const volatile T product = x * y;
    return product;
}

/// \brief A system of size tile_size + 2 whose last tile column takes its
/// pivot under the tile. Two rows under the tile cancel there: to
/// tiny * tiny and to zero when each operation is rounded, to the rounding
/// errors of two products when it is fused, the larger one in the first of
/// the two rows.
/// \tparam T scalar type
/// \param[in]     tile_size tile size, at least 3
/// \param[in,out] g         generator over [-0.375, 0.375]
/// \return the system
template<typename T>
System<T> pulled_row_system(const int tile_size, tdls_tests::UniformGenerator& g) {
    const int n = tile_size + 2, c = tile_size - 1;
    T u, l, q, p, r;
    int attempts = 0;
    do {
        u = T(0.625 + g.next());
        l = T(0.625 + g.next());
        q = T(0.625 + g.next());
        p = rounded_product(l, u);
        r = rounded_product(q, u);
    } while (++attempts < max_attempts &&
             !(std::fabs(std::fma(l, u, -p)) > std::fabs(std::fma(q, u, -r))));
    System<T> s{std::vector<T>(n * n), std::vector<T>(n)};
    const auto a = [&](const int i, const int j) -> T& { return s.A[i * n + j]; };
    for (int i = 0; i < c; ++i)
        a(i, i) = 1;
    a(0, c)         = u;
    a(1, c)         = -tiny<T>;
    a(c, c + 2)     = 1;
    a(c + 1, 0)     = l;
    a(c + 1, 1)     = tiny<T>;
    a(c + 1, c)     = p;
    a(c + 1, c + 1) = 1;
    a(c + 2, 0)     = q;
    a(c + 2, c)     = r;
    a(c + 2, c + 1) = 1;
    a(c + 2, c + 2) = 1;
    for (int i = c; i < n; ++i)
        s.b[i] = T(0.5 + g.next());
    return s;
}

/// \brief A system of size 2 * tile_size + 1 whose second tile starts on a
/// pivot of tiny * tiny. The row under that tile holds a sum of two products
/// of the first tile, rounded in one of the two ways: its candidate is zero
/// when the elimination sums them the same way.
/// \tparam T scalar type
/// \param[in]     tile_size tile size, at least 2
/// \param[in]     fused     whether the sum stored is the fused one
/// \param[in,out] g         generator over [-0.375, 0.375]
/// \return the system
template<typename T>
System<T> earlier_tile_system(const int tile_size, const bool fused,
                              tdls_tests::UniformGenerator& g) {
    const int n = 2 * tile_size + 1, k = tile_size;
    T u[2], l[2], sums[2];
    int attempts = 0;
    do {
        for (int i = 0; i < 2; ++i) {
            u[i] = T(0.625 + g.next()) / 2;
            l[i] = T(0.625 + g.next());
        }
        const T product           = rounded_product(l[0], u[0]);
        const volatile T separate = product + rounded_product(l[1], u[1]);
        sums[0]                   = separate;
        sums[1]                   = std::fma(l[1], u[1], product);
    } while (++attempts < max_attempts && sums[0] == sums[1]);
    System<T> s{std::vector<T>(n * n), std::vector<T>(n)};
    const auto a = [&](const int i, const int j) -> T& { return s.A[i * n + j]; };
    for (int i = 0; i < n; ++i)
        a(i, i) = 1;
    for (int i = 0; i < 2; ++i) {
        a(i, k)     = u[i];
        a(n - 1, i) = l[i];
    }
    a(k, k)     = tiny<T> * tiny<T>;
    a(k, n - 1) = 1;
    a(n - 1, k) = sums[fused];
    for (int i = k; i < n; ++i)
        s.b[i] = T(0.5 + g.next());
    return s;
}

/// \brief A matrix of a rank below n: the product of an n x rank and of a
/// rank x n matrix, rounded.
/// \tparam T scalar type
/// \param[in]     n    dimension
/// \param[in]     rank rank before rounding
/// \param[in,out] g    generator
/// \return the matrix
template<typename T>
std::vector<T> deficient_matrix(const int n, const int rank, tdls_tests::UniformGenerator& g) {
    std::vector<double> X(n * rank), Y(rank * n);
    for (auto& x : X)
        x = T(g.next());
    for (auto& y : Y)
        y = T(g.next());
    std::vector<T> A(n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0;
            for (int k = 0; k < rank; ++k)
                sum += X[i * rank + k] * Y[k * n + j];
            A[i * n + j] = T(sum);
        }
    }
    return A;
}

/// \brief Checks that no multiplier exceeds the inverse of the threshold, 1.
/// \tparam T scalar type
/// \param[in] n dimension
/// \param[in] F factors, physical row interchanges
template<typename T>
void check_multipliers(const int n, const std::vector<T>& F) {
    double multiplier = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            multiplier = std::max(multiplier, std::fabs(double(F[i * n + j])));
    TDLS_CHECK_LE(multiplier, 1 + 4 * double(std::numeric_limits<T>::epsilon()));
}

/// \brief Checks one solve: the verdict, the multipliers and the backward
/// error.
/// \tparam T scalar type
/// \param[in] n     dimension
/// \param[in] s     system
/// \param[in] solve solver called on (A, piv, x), physical row interchanges
/// \return number of rows interchanged
template<typename T, typename Solve>
int check_solve(const int n, const System<T>& s, const Solve& solve) {
    constexpr double epsilon = std::numeric_limits<T>::epsilon();
    std::vector<T> F = s.A, x = s.b;
    std::vector<int> piv(n);
    TDLS_CHECK(solve(F.data(), piv.data(), x.data()));
    int moved = 0;
    for (int i = 0; i < n; ++i)
        moved += piv[i] != i;
    check_multipliers(n, F);
    TDLS_CHECK_LE(tdls_tests::backward_error(s.A.data(), x.data(), s.b.data(), n), 64 * epsilon);
    return moved;
}

/// \brief One system by the compile-time solver, then by the runtime one.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration
/// \param[in] s system
/// \return number of rows interchanged by the two solves
template<typename T, int N, tdls::TiledLUppConfig<T> config>
int check_system(const System<T>& s) {
    return check_solve<T>(N, s,
                          [](T* A, int* piv, T* x) {
                              return tdls::TiledLUppSolverStatic<
                                  T, N, config>::template solve_inplace<true, true, true>(A, 1, piv,
                                                                                          1, x, 1);
                          }) +
           check_solve<T>(N, s, [](T* A, int* piv, T* x) {
               return tdls::TiledLUppSolverDynamic<T, config>::solve_inplace(N, A, 1, piv, 1, x, 1);
           });
}

/// \brief One matrix of a deficient rank factored by the compile-time solver,
/// then by the runtime one. Rounding decides the verdict: the multipliers are
/// checked where it is true.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam config configuration
/// \param[in] A matrix
/// \return number of pivots taken from under a tile by the factorizations
/// checked
template<typename T, int N, tdls::TiledLUppConfig<T> config>
int check_deficient(const std::vector<T>& A) {
    int piv[N], taken = 0;
    const auto check = [&](const auto& factorize) {
        std::vector<T> F = A;
        int count        = 0;
        if (!factorize(F.data(), count)) return;
        check_multipliers(N, F);
        taken += count;
    };
    check([&](T* F, int& count) {
        return tdls::TiledLUppSolverStatic<T, N, config>::template factorize<true, true>(F, 1, piv,
                                                                                         1, count);
    });
    check([&](T* F, int& count) {
        return tdls::TiledLUppSolverDynamic<T, config>::factorize(N, F, 1, piv, 1, count);
    });
    return taken;
}

/// \brief 100 systems of each solvable family, and 20 matrices of each
/// deficient rank, under both schedules.
/// \tparam T         scalar type
/// \tparam tile_size tile size
/// \tparam unroll    unroll policy
/// \param[in] seed generator seed
template<typename T, int tile_size, tdls::CodegenPolicy unroll = tdls::CodegenPolicy::Forced>
void contraction_case(const std::uint64_t seed) {
    constexpr auto with = [](const tdls::Schedule schedule) {
        return tdls::TiledLUppConfig<T>{.tile_size       = tile_size,
                                        .schedule        = schedule,
                                        .row_interchange = tdls::RowInterchange::Physical,
                                        .pivot_search = tdls::PivotSearchPolicy::InColumnDeferred,
                                        .unroll_loops = unroll};
    };
    constexpr auto right  = with(tdls::Schedule::RightLooking);
    constexpr auto left   = with(tdls::Schedule::LeftLooking);
    constexpr int pulled  = tile_size + 2;
    constexpr int earlier = 2 * tile_size + 1;
    constexpr int large   = 3 * tile_size + 2;
    tdls_tests::UniformGenerator g(seed, 0.375);
    int moved = 0, taken = 0;
    for (int rep = 0; rep < 100; ++rep) {
        const System<T> s = pulled_row_system<T>(tile_size, g);
        moved += check_system<T, pulled, right>(s) + check_system<T, pulled, left>(s);
        for (const bool fused : {false, true}) {
            const System<T> t = earlier_tile_system<T>(tile_size, fused, g);
            check_system<T, earlier, right>(t);
            check_system<T, earlier, left>(t);
        }
    }
    // Each system of the first family takes a row from under its tile.
    TDLS_CHECK(moved >= 400);
    for (int rep = 0; rep < 20; ++rep) {
        for (int rank = 1; rank < large; ++rank) {
            const std::vector<T> A = deficient_matrix<T>(large, rank, g);
            taken += check_deficient<T, large, right>(A) + check_deficient<T, large, left>(A);
        }
    }
    // More than one pivot from under a tile for each factorization.
    TDLS_CHECK(taken >= 80 * (large - 1));
}

} // namespace

TDLS_TEST_CASE("tiledlupp/contraction/double/tile_size=3") {
    contraction_case<double, 3>(781);
}

// The default tile size.
TDLS_TEST_CASE("tiledlupp/contraction/double/tile_size=4") {
    contraction_case<double, 4>(782);
}
TDLS_TEST_CASE("tiledlupp/contraction/double/tile_size=4,unroll off") {
    contraction_case<double, 4, tdls::CodegenPolicy::CompilerChoice>(783);
    contraction_case<double, 4, tdls::CodegenPolicy::Forbidden>(784);
}

TDLS_TEST_CASE("tiledlupp/contraction/double/tile_size=5,unroll off") {
    contraction_case<double, 5, tdls::CodegenPolicy::CompilerChoice>(788);
    contraction_case<double, 5, tdls::CodegenPolicy::Forbidden>(789);
}

TDLS_TEST_CASE("tiledlupp/contraction/double/tile_size=6") {
    contraction_case<double, 6>(785);
}

TDLS_TEST_CASE("tiledlupp/contraction/float/tile_size=4") {
    contraction_case<float, 4>(786);
}
TDLS_TEST_CASE("tiledlupp/contraction/float/tile_size=6") {
    contraction_case<float, 6>(787);
}

TDLS_TEST_MAIN
