/// \file
/// \brief Physical row interchanges (TiledLUppConfig::row_interchange)
/// against the logical ones, and the runtime solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// RowInterchange::Physical runs the tiled elimination of
/// RowInterchange::Logical, with the same tile size, the same schedule and
/// the same pivots, the rows exchanged in the stored matrix.
///
/// Tiles smaller than the matrix: everything agrees bitwise with the
/// logical scheme. The verdicts, the counts of out-of-tile searches, the
/// factors (their rows in the pivoted order), the interchanges once
/// composed, every substitution and every solve, the strided residency.
/// Both schedules, both layouts, loops unrolled or not, the first
/// acceptable out-of-tile pivot or the best one, float and double. An
/// out-of-tile threshold of 0.25 sends random matrices below their tiles,
/// and each case checks that rows were exchanged and that searches left
/// the tile. Singular matrices: the same verdict and the same count, and
/// pivot arrays that stay valid, so that a substitution run after an
/// ignored verdict stays inside its right-hand side.
///
/// A single tile (a tile_size of at least N): one kernel eliminates the
/// matrix under both schemes. On solvable matrices the factors agree
/// bitwise with the logical scheme, the rows of the physical factors in
/// the pivoted order, and so do the solutions.
///
/// Every solution has a small backward error. The runtime solver
/// reproduces the static one bitwise in both cases: factors, interchanges,
/// the count of weak pivots, every substitution and every solve. The two
/// halves of its solve_inplace reproduce it bitwise on strided storage,
/// under both schemes. The runtime solver also runs alone on larger
/// systems, physical against logical, across the dimension where a matrix
/// stops being a single tile. Matrices that keep their rows, that pivot at
/// every column, and random ones.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include <tdls/tdls.hpp>

#include "entry_runner.hpp"
#include "harness.hpp"

namespace {

/// \brief Backward error of x for A x = b: |A x - b|_inf / (|A|_inf |x|_inf
/// + |b|_inf), in double.
/// \tparam T scalar type
/// \param[in] n   dimension
/// \param[in] A   matrix, row-major (column-major when col)
/// \param[in] col whether A is stored by columns
/// \param[in] x   solution
/// \param[in] b   right-hand side
/// \return the backward error
template<typename T>
double backward_error(const int n, const std::vector<T>& A, const bool col, const T* x,
                      const T* b) {
    double r = 0, an = 0, xn = 0, bn = 0;
    for (int i = 0; i < n; ++i) {
        double s = -double(b[i]), row = 0;
        for (int j = 0; j < n; ++j) {
            const double a = col ? A[j * n + i] : A[i * n + j];
            s += a * double(x[j]);
            row += std::fabs(a);
        }
        r  = std::max(r, std::fabs(s));
        an = std::max(an, row);
        xn = std::max(xn, std::fabs(double(x[i])));
        bn = std::max(bn, std::fabs(double(b[i])));
    }
    return r / (an * xn + bn);
}

/// \brief One matrix of a family: 0 keeps its rows (dominant diagonal), 1
/// pivots at every column (dominant exchange matrix), 2 random.
/// \tparam T scalar type
/// \param[in]     n      dimension
/// \param[in]     family family
/// \param[in,out] g      generator
/// \return the matrix, row-major
template<typename T>
std::vector<T> family_matrix(const int n, const int family, std::mt19937_64& g) {
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    std::vector<T> A(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double v = u(g);
            if (family == 0 && i == j) v += 2;
            if (family == 1 && j == n - 1 - i) v += 2;
            A[static_cast<std::size_t>(i) * n + j] = T(v);
        }
    return A;
}

/// \brief The two halves of solve_inplace of the runtime solver against
/// solve_inplace, bitwise, on strided storage (stride 3). Both overloads
/// of the first half.
/// \tparam Dyn runtime solver
/// \tparam T   scalar type
/// \param[in] n dimension
/// \param[in] A solvable matrix, contiguous
/// \param[in] b right-hand side, contiguous
template<typename Dyn, typename T>
void strided_halves(const int n, const std::vector<T>& A, const std::vector<T>& b) {
    std::vector<T> F(3 * A.size()), y(3 * b.size());
    std::vector<int> piv(3 * b.size(), -1);
    for (std::size_t e = 0; e < A.size(); ++e)
        F[3 * e] = A[e];
    for (std::size_t e = 0; e < b.size(); ++e)
        y[3 * e] = b[e];
    std::vector<T> F1 = F, F2 = F, y1 = y, y2 = y;
    std::vector<int> piv1 = piv, piv2 = piv;
    int weak = -1, weak1 = -1;
    TDLS_CHECK(Dyn::solve_inplace(n, F.data(), 3, piv.data(), 3, y.data(), 3, weak));
    TDLS_CHECK(
        Dyn::factorize_forward_inplace(n, F1.data(), 3, piv1.data(), 3, y1.data(), 3, weak1));
    TDLS_CHECK(Dyn::factorize_forward_inplace(n, F2.data(), 3, piv2.data(), 3, y2.data(), 3));
    TDLS_CHECK(weak1 == weak);
    Dyn::backward_inplace_multirhs(n, 1, F1.data(), 3, piv1.data(), 3, y1.data(), 3, 0);
    Dyn::backward_inplace_multirhs(n, 1, F2.data(), 3, piv2.data(), 3, y2.data(), 3, 0);
    for (const std::vector<T>* X : {&F1, &F2})
        TDLS_CHECK_BITWISE(X->data(), F.data(), F.size());
    for (const std::vector<int>* p : {&piv1, &piv2})
        TDLS_CHECK_BITWISE(p->data(), piv.data(), piv.size());
    for (const std::vector<T>* x : {&y1, &y2})
        TDLS_CHECK_BITWISE(x->data(), y.data(), y.size());
}

/// \brief Checks one matrix, a single tile, against the logical scheme and
/// the runtime solver.
/// \tparam T scalar type
/// \tparam N dimension
/// \tparam L layout
/// \param[in]     family family of the matrix
/// \param[in,out] g      generator
template<typename T, int N, tdls::MatrixLayout L>
void physical_case(const int family, std::mt19937_64& g) {
    constexpr bool col = L == tdls::MatrixLayout::ColMajor;
    constexpr tdls::TiledLUppConfig<T> lc{.tile_size    = N,
                                          .pivot_search = tdls::PivotSearchPolicy::InTile,
                                          .relative_pivot_threshold = T(0.1),
                                          .layout                   = L};
    constexpr tdls::TiledLUppConfig<T> pc{.tile_size       = N,
                                          .row_interchange = tdls::RowInterchange::Physical,
                                          .pivot_search    = tdls::PivotSearchPolicy::InTile,
                                          .relative_pivot_threshold = T(0.1),
                                          .layout                   = L};
    using Log = tdls::TiledLUppSolverStatic<T, N, lc>;
    using Phy = tdls::TiledLUppSolverStatic<T, N, pc>;
    using Dyn = tdls::TiledLUppSolverDynamic<T, pc>;

    // The physical solvers, the substitutions in passes of 2 columns.
    using PhyCut = tdls::TiledLUppSolverStatic<T, N, tdls_tests::in_passes(pc, 2)>;
    using DynCut = tdls::TiledLUppSolverDynamic<T, tdls_tests::in_passes(pc, 2)>;

    const double tol       = std::is_same_v<T, float> ? 1e-5 : 1e-13;
    const std::vector<T> A = family_matrix<T>(N, family, g);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    std::vector<T> b(N), B3(3 * N);
    for (auto& v : b)
        v = T(u(g));
    for (auto& v : B3)
        v = T(u(g));

    // The factors: the logical row i lives at row pl[i] of the logical
    // factors, at row i of the physical ones.
    std::vector<T> Fl = A, Fp = A, Fd = A;
    int pl[N], pp[N], pd[N];
    int cl = -1, cp = -1, cd = -1;
    const bool okl = Log::template factorize<true, true>(Fl.data(), 1, pl, 1, cl);
    const bool okp = Phy::template factorize<true, true>(Fp.data(), 1, pp, 1, cp);
    const bool okd = Dyn::factorize(N, Fd.data(), 1, pd, 1, cd);
    TDLS_CHECK(okl == okp);
    TDLS_CHECK(okp == okd);
    if (!okl) return;
    // the weak pivots, counted as by the logical scheme over one tile
    TDLS_CHECK(cp == cl);
    TDLS_CHECK(cd == cl);
    bool same = true;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            same = same && Fl[pl[i] * N + j] == Fp[i * N + j];
    TDLS_CHECK(same);
    TDLS_CHECK_BITWISE(Fp.data(), Fd.data(), static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(pp, pd, static_cast<std::size_t>(N));

    // substitute and substitute_inplace
    std::vector<T> xl(N), xp(N), xd(N);
    Log::template substitute<true, true, true>(Fl.data(), 1, pl, 1, b.data(), xl.data(), 1);
    Phy::template substitute<true, true, true>(Fp.data(), 1, pp, 1, b.data(), xp.data(), 1);
    Dyn::substitute(N, Fd.data(), 1, pd, 1, b.data(), xd.data(), 1);
    TDLS_CHECK_LE(backward_error(N, A, col, xp.data(), b.data()), tol);
    TDLS_CHECK_BITWISE(xp.data(), xd.data(), static_cast<std::size_t>(N));
    // One kernel under both schemes: the solutions agree bit for bit.
    TDLS_CHECK_BITWISE(xl.data(), xp.data(), static_cast<std::size_t>(N));
    std::vector<T> yp = b;
    Phy::template substitute_inplace<true, true, true>(Fp.data(), 1, pp, 1, yp.data(), 1);
    TDLS_CHECK_BITWISE(yp.data(), xp.data(), static_cast<std::size_t>(N));

    // solve_inplace on strided storage (stride 3)
    std::vector<T> As(3 * N * N), ys(3 * N), Ad(3 * N * N), yd(3 * N);
    int ps[3 * N], pds[3 * N];
    for (int e = 0; e < N * N; ++e)
        As[3 * e] = Ad[3 * e] = A[e];
    for (int e = 0; e < N; ++e)
        ys[3 * e] = yd[3 * e] = b[e];
    TDLS_CHECK(
        (Phy::template solve_inplace<false, false, false>(As.data(), 3, ps, 3, ys.data(), 3)));
    TDLS_CHECK(Dyn::solve_inplace(N, Ad.data(), 3, pds, 3, yd.data(), 3));
    TDLS_CHECK_BITWISE(ys.data(), yd.data(), static_cast<std::size_t>(3 * N));
    for (int e = 0; e < N; ++e)
        TDLS_CHECK(ys[3 * e] == xp[e]);
    strided_halves<tdls::TiledLUppSolverDynamic<T, lc>>(N, A, b);
    strided_halves<Dyn>(N, A, b);

    // Three right-hand sides in passes of 2; the two stages; canonical
    // columns.
    std::vector<T> Xp = B3, Xd = B3, Yp = B3;
    PhyCut::template substitute_inplace_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1,
                                                                      Xp.data(), 1, N);
    DynCut::substitute_inplace_multirhs(N, 3, Fd.data(), 1, pd, 1, Xd.data(), 1, N);
    TDLS_CHECK_BITWISE(Xp.data(), Xd.data(), static_cast<std::size_t>(3 * N));
    Phy::template forward_inplace_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1, Yp.data(), 1,
                                                                N);
    Phy::template backward_inplace_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1, Yp.data(), 1,
                                                                 N);
    TDLS_CHECK_BITWISE(Xp.data(), Yp.data(), static_cast<std::size_t>(3 * N));
    for (int c = 0; c < 3; ++c)
        TDLS_CHECK_LE(backward_error(N, A, col, Xp.data() + c * N, B3.data() + c * N), tol);
    std::vector<T> Cp(2 * N), Cd(2 * N);
    Phy::template substitute_canonical_multirhs<2, true, true, true>(Fp.data(), 1, pp, 1, 0,
                                                                     Cp.data(), 1, N);
    Dyn::substitute_canonical_multirhs(N, 2, Fd.data(), 1, pd, 1, 0, Cd.data(), 1, N);
    TDLS_CHECK_BITWISE(Cp.data(), Cd.data(), static_cast<std::size_t>(2 * N));

    // One canonical column, the last of the two above.
    constexpr int last = N > 1 ? 1 : 0;
    std::vector<T> cs(N), cds(N);
    Phy::template substitute_canonical<true, true, true>(Fp.data(), 1, pp, 1, last, cs.data(), 1);
    Dyn::substitute_canonical(N, Fd.data(), 1, pd, 1, last, cds.data(), 1);
    TDLS_CHECK_BITWISE(cs.data(), cds.data(), static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(cs.data(), Cp.data() + last * N, static_cast<std::size_t>(N));

    // The other substitutions of the runtime solver and the out-of-place
    // multi-column ones, against the results above.
    std::vector<T> yds = b, Yd = B3, Mp(3 * N), Md(3 * N);
    Dyn::substitute_inplace(N, Fd.data(), 1, pd, 1, yds.data(), 1);
    TDLS_CHECK_BITWISE(yds.data(), xp.data(), static_cast<std::size_t>(N));
    Dyn::forward_inplace_multirhs(N, 3, Fd.data(), 1, pd, 1, Yd.data(), 1, N);
    Dyn::backward_inplace_multirhs(N, 3, Fd.data(), 1, pd, 1, Yd.data(), 1, N);
    TDLS_CHECK_BITWISE(Yd.data(), Xp.data(), static_cast<std::size_t>(3 * N));
    PhyCut::template substitute_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1, B3.data(),
                                                              Mp.data(), 1, N);
    DynCut::substitute_multirhs(N, 3, Fd.data(), 1, pd, 1, B3.data(), Md.data(), 1, N);
    TDLS_CHECK_BITWISE(Mp.data(), Xp.data(), static_cast<std::size_t>(3 * N));
    TDLS_CHECK_BITWISE(Md.data(), Xp.data(), static_cast<std::size_t>(3 * N));

    // The solves: the factorization and the substitutions above.
    std::vector<T> F1 = A, F2 = A, F3 = A, F4 = A, F5 = A, F6 = A;
    std::vector<T> s1(N), s2(N), S3(3 * N), S4(3 * N), S5 = B3, S6 = B3;
    int q1[N], q2[N], q3[N], q4[N], q5[N], q6[N];
    TDLS_CHECK(
        (Phy::template solve<true, true, true>(F1.data(), 1, q1, 1, b.data(), s1.data(), 1)));
    TDLS_CHECK(Dyn::solve(N, F2.data(), 1, q2, 1, b.data(), s2.data(), 1));
    TDLS_CHECK((PhyCut::template solve_multirhs<3, true, true, true>(F3.data(), 1, q3, 1, B3.data(),
                                                                     S3.data(), 1, N)));
    TDLS_CHECK(DynCut::solve_multirhs(N, 3, F4.data(), 1, q4, 1, B3.data(), S4.data(), 1, N));
    TDLS_CHECK((PhyCut::template solve_inplace_multirhs<3, true, true, true>(F5.data(), 1, q5, 1,
                                                                             S5.data(), 1, N)));
    TDLS_CHECK(DynCut::solve_inplace_multirhs(N, 3, F6.data(), 1, q6, 1, S6.data(), 1, N));
    TDLS_CHECK_BITWISE(s1.data(), xp.data(), static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(s2.data(), xp.data(), static_cast<std::size_t>(N));
    for (const std::vector<T>* X : {&S3, &S4, &S5, &S6})
        TDLS_CHECK_BITWISE(X->data(), Xp.data(), static_cast<std::size_t>(3 * N));
}

/// \brief Events seen by the tiled cases: a suite whose matrices stopped
/// pivoting must not pass.
struct Tally {
    long solved       = 0; ///< systems factored and solved
    long interchanges = 0; ///< rows exchanged by the physical factorizations
    long out_of_tile  = 0; ///< columns whose search went below their tile
    long singular     = 0; ///< singular verdicts
};

/// \brief Logical configuration of a tiled case. Under the search InTile, the
/// out-of-tile threshold of 0.25 sends the search of a random matrix below
/// its tiles.
/// \tparam T scalar type
/// \param[in] tile   tile size
/// \param[in] s      schedule
/// \param[in] l      layout
/// \param[in] unroll unroll policy
/// \param[in] first  first acceptable out-of-tile pivot, or the best one
/// \return the configuration
template<typename T>
constexpr tdls::TiledLUppConfig<T>
tiled(const int tile, const tdls::Schedule s, const tdls::MatrixLayout l,
      const tdls::CodegenPolicy unroll = tdls::CodegenPolicy::Forced, const bool first = true) {
    return {.tile_size                = tile,
            .schedule                 = s,
            .pivot_search             = tdls::PivotSearchPolicy::InTile,
            .oot_pivot_threshold      = T(0.25),
            .oot_first_acceptable     = first,
            .relative_pivot_threshold = T(0.1),
            .unroll_loops             = unroll,
            .layout                   = l};
}

/// \brief A configuration with physical row interchanges.
/// \tparam T scalar type
/// \param[in] c configuration
/// \return c, its rows interchanged physically
template<typename T>
constexpr tdls::TiledLUppConfig<T> physical_of(tdls::TiledLUppConfig<T> c) {
    c.row_interchange = tdls::RowInterchange::Physical;
    return c;
}

/// \brief Checks that the interchanges pp, applied in their order to the
/// identity, give the logical permutation pl, and counts the rows moved.
/// \param[in]     n     dimension
/// \param[in]     pp    interchanges of the physical scheme
/// \param[in]     pl    permutation of the logical scheme
/// \param[in,out] tally events seen
inline void check_interchanges(const int n, const int* pp, const int* pl, Tally& tally) {
    std::vector<int> q(n);
    for (int i = 0; i < n; ++i)
        q[i] = i;
    bool in_range = true;
    for (int j = 0; j < n; ++j) {
        in_range = in_range && pp[j] >= j && pp[j] < n;
        if (!in_range) break;
        std::swap(q[j], q[pp[j]]);
        tally.interchanges += pp[j] != j;
    }
    TDLS_CHECK(in_range);
    if (in_range) TDLS_CHECK_BITWISE(q.data(), pl, static_cast<std::size_t>(n));
}

/// \brief Checks one matrix cut in tiles: the physical scheme against the
/// logical one with the same tile size and schedule, bitwise, and the
/// runtime solver against the static one.
/// \tparam T  scalar type
/// \tparam N  dimension, larger than the tile size
/// \tparam lc logical configuration
/// \param[in]     family family of the matrix
/// \param[in,out] g      generator
/// \param[in,out] tally  events seen
template<typename T, int N, tdls::TiledLUppConfig<T> lc>
void tiled_case(const int family, std::mt19937_64& g, Tally& tally) {
    static_assert(lc.tile_size < N, "a tiled case needs more than one tile");
    constexpr bool col                    = lc.layout == tdls::MatrixLayout::ColMajor;
    constexpr tdls::TiledLUppConfig<T> pc = physical_of(lc);
    using Log                             = tdls::TiledLUppSolverStatic<T, N, lc>;
    using Phy                             = tdls::TiledLUppSolverStatic<T, N, pc>;
    using Dyn                             = tdls::TiledLUppSolverDynamic<T, pc>;

    // The same solvers, the substitutions in passes of 2 columns.
    using LogCut = tdls::TiledLUppSolverStatic<T, N, tdls_tests::in_passes(lc, 2)>;
    using PhyCut = tdls::TiledLUppSolverStatic<T, N, tdls_tests::in_passes(pc, 2)>;
    using DynCut = tdls::TiledLUppSolverDynamic<T, tdls_tests::in_passes(pc, 2)>;

    constexpr std::size_t n1 = N, n2 = 2 * N, n3 = 3 * N, nn = N * N;
    const double tol       = std::is_same_v<T, float> ? 1e-4 : 1e-12;
    const std::vector<T> A = family_matrix<T>(N, family, g);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    std::vector<T> b(N), B3(3 * N);
    for (auto& v : b)
        v = T(u(g));
    for (auto& v : B3)
        v = T(u(g));

    // The factors: row i of the pivoted order lives at row pl[i] of the
    // logical factors, at row i of the physical ones.
    std::vector<T> Fl = A, Fp = A, Fd = A;
    int pl[N], pp[N], pd[N];
    int cl = -1, cp = -1, cd = -1;
    const bool okl = Log::template factorize<true, true>(Fl.data(), 1, pl, 1, cl);
    const bool okp = Phy::template factorize<true, true>(Fp.data(), 1, pp, 1, cp);
    const bool okd = Dyn::factorize(N, Fd.data(), 1, pd, 1, cd);
    TDLS_CHECK(okl == okp);
    TDLS_CHECK(okp == okd);
    if (!(okl && okp && okd)) return;
    TDLS_CHECK(cp == cl);
    TDLS_CHECK(cd == cl);
    tally.out_of_tile += cp;
    check_interchanges(N, pp, pl, tally);
    for (int i = 0; i < N; ++i)
        TDLS_CHECK_BITWISE(Fl.data() + pl[i] * N, Fp.data() + i * N, n1);
    TDLS_CHECK_BITWISE(Fp.data(), Fd.data(), nn);
    TDLS_CHECK_BITWISE(pp, pd, n1);

    // One right-hand side: substitute, substitute_inplace and a canonical
    // column, caller-local operands.
    std::vector<T> xl(N), xp(N), xd(N), yp = b, yd = b, el(N), ep(N), ed(N);
    Log::template substitute<true, true, true>(Fl.data(), 1, pl, 1, b.data(), xl.data(), 1);
    Phy::template substitute<true, true, true>(Fp.data(), 1, pp, 1, b.data(), xp.data(), 1);
    Dyn::substitute(N, Fd.data(), 1, pd, 1, b.data(), xd.data(), 1);
    TDLS_CHECK_LE(backward_error(N, A, col, xp.data(), b.data()), tol);
    TDLS_CHECK_BITWISE(xp.data(), xl.data(), n1);
    TDLS_CHECK_BITWISE(xd.data(), xl.data(), n1);
    Phy::template substitute_inplace<true, true, true>(Fp.data(), 1, pp, 1, yp.data(), 1);
    Dyn::substitute_inplace(N, Fd.data(), 1, pd, 1, yd.data(), 1);
    TDLS_CHECK_BITWISE(yp.data(), xl.data(), n1);
    TDLS_CHECK_BITWISE(yd.data(), xl.data(), n1);
    Log::template substitute_canonical<true, true, true>(Fl.data(), 1, pl, 1, 1, el.data(), 1);
    Phy::template substitute_canonical<true, true, true>(Fp.data(), 1, pp, 1, 1, ep.data(), 1);
    Dyn::substitute_canonical(N, Fd.data(), 1, pd, 1, 1, ed.data(), 1);
    TDLS_CHECK_BITWISE(ep.data(), el.data(), n1);
    TDLS_CHECK_BITWISE(ed.data(), el.data(), n1);

    // The same on strided storage (stride 3), and the fused solve_inplace:
    // its factors are those of factorize.
    std::vector<T> As(3 * nn), ys(n3), ws(n3), zs(n3), Ad(3 * nn), yd3(n3);
    std::vector<int> ps(n3), pds(n3);
    for (std::size_t e = 0; e < nn; ++e)
        As[3 * e] = Ad[3 * e] = A[e];
    for (int e = 0; e < N; ++e)
        ys[3 * e] = yd3[3 * e] = ws[3 * e] = b[e];
    TDLS_CHECK((Phy::template solve_inplace<false, false, false>(As.data(), 3, ps.data(), 3,
                                                                 ys.data(), 3)));
    TDLS_CHECK(Dyn::solve_inplace(N, Ad.data(), 3, pds.data(), 3, yd3.data(), 3));
    TDLS_CHECK_BITWISE(ys.data(), yd3.data(), n3);
    TDLS_CHECK_BITWISE(As.data(), Ad.data(), 3 * nn);
    Phy::template substitute_inplace<false, false, false>(As.data(), 3, ps.data(), 3, ws.data(), 3);
    Phy::template substitute<false, false, false>(As.data(), 3, ps.data(), 3, yd3.data(), zs.data(),
                                                  3);
    bool strided = true;
    for (int e = 0; e < N; ++e) {
        strided = strided && ps[3 * e] == pp[e];
        strided = strided && std::memcmp(&ys[3 * e], &xl[e], sizeof(T)) == 0;
        strided = strided && std::memcmp(&ws[3 * e], &xl[e], sizeof(T)) == 0;
    }
    for (std::size_t e = 0; e < nn; ++e)
        strided = strided && std::memcmp(&As[3 * e], &Fp[e], sizeof(T)) == 0;
    TDLS_CHECK(strided);
    strided_halves<tdls::TiledLUppSolverDynamic<T, lc>>(N, A, b);
    strided_halves<Dyn>(N, A, b);

    // Three right-hand sides in passes of 2, the two stages, two canonical
    // columns, in place and out of place.
    std::vector<T> Xl = B3, Xp = B3, Xd = B3, Yp = B3, Yd = B3, Ml(n3), Mp(n3), Md(n3);
    std::vector<T> Cl(n2), Cp(n2), Cd(n2);
    LogCut::template substitute_inplace_multirhs<3, true, true, true>(Fl.data(), 1, pl, 1,
                                                                      Xl.data(), 1, N);
    PhyCut::template substitute_inplace_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1,
                                                                      Xp.data(), 1, N);
    DynCut::substitute_inplace_multirhs(N, 3, Fd.data(), 1, pd, 1, Xd.data(), 1, N);
    TDLS_CHECK_BITWISE(Xp.data(), Xl.data(), n3);
    TDLS_CHECK_BITWISE(Xd.data(), Xl.data(), n3);
    for (int c = 0; c < 3; ++c)
        TDLS_CHECK_LE(backward_error(N, A, col, Xp.data() + c * N, B3.data() + c * N), tol);
    Phy::template forward_inplace_multirhs<3, false, false, false>(Fp.data(), 1, pp, 1, Yp.data(),
                                                                   1, N);
    Phy::template backward_inplace_multirhs<3, false, false, false>(Fp.data(), 1, pp, 1, Yp.data(),
                                                                    1, N);
    Dyn::forward_inplace_multirhs(N, 3, Fd.data(), 1, pd, 1, Yd.data(), 1, N);
    Dyn::backward_inplace_multirhs(N, 3, Fd.data(), 1, pd, 1, Yd.data(), 1, N);
    TDLS_CHECK_BITWISE(Yp.data(), Xl.data(), n3);
    TDLS_CHECK_BITWISE(Yd.data(), Xl.data(), n3);
    LogCut::template substitute_multirhs<3, true, true, true>(Fl.data(), 1, pl, 1, B3.data(),
                                                              Ml.data(), 1, N);
    PhyCut::template substitute_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1, B3.data(),
                                                              Mp.data(), 1, N);
    DynCut::substitute_multirhs(N, 3, Fd.data(), 1, pd, 1, B3.data(), Md.data(), 1, N);
    TDLS_CHECK_BITWISE(Mp.data(), Ml.data(), n3);
    TDLS_CHECK_BITWISE(Md.data(), Ml.data(), n3);
    Log::template substitute_canonical_multirhs<2, true, true, true>(Fl.data(), 1, pl, 1, 0,
                                                                     Cl.data(), 1, N);
    Phy::template substitute_canonical_multirhs<2, true, true, true>(Fp.data(), 1, pp, 1, 0,
                                                                     Cp.data(), 1, N);
    Dyn::substitute_canonical_multirhs(N, 2, Fd.data(), 1, pd, 1, 0, Cd.data(), 1, N);
    TDLS_CHECK_BITWISE(Cp.data(), Cl.data(), n2);
    TDLS_CHECK_BITWISE(Cd.data(), Cl.data(), n2);

    // The other residency of each entry point above: the blocks of
    // right-hand sides and the canonical columns on remote operands, the
    // two stages and the fused solve on caller-local ones.
    std::vector<T> Xr = B3, Mr(n3), Cr(n2), er(N), Yi = B3, Fi = A, yi = b;
    int qi[N];
    PhyCut::template substitute_inplace_multirhs<3, false, false, false>(Fp.data(), 1, pp, 1,
                                                                         Xr.data(), 1, N);
    PhyCut::template substitute_multirhs<3, false, false, false>(Fp.data(), 1, pp, 1, B3.data(),
                                                                 Mr.data(), 1, N);
    Phy::template substitute_canonical_multirhs<2, false, false, false>(Fp.data(), 1, pp, 1, 0,
                                                                        Cr.data(), 1, N);
    Phy::template substitute_canonical<false, false, false>(Fp.data(), 1, pp, 1, 1, er.data(), 1);
    Phy::template forward_inplace_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1, Yi.data(), 1,
                                                                N);
    Phy::template backward_inplace_multirhs<3, true, true, true>(Fp.data(), 1, pp, 1, Yi.data(), 1,
                                                                 N);
    TDLS_CHECK((Phy::template solve_inplace<true, true, true>(Fi.data(), 1, qi, 1, yi.data(), 1)));
    TDLS_CHECK_BITWISE(Xr.data(), Xl.data(), n3);
    TDLS_CHECK_BITWISE(Mr.data(), Ml.data(), n3);
    TDLS_CHECK_BITWISE(Cr.data(), Cl.data(), n2);
    TDLS_CHECK_BITWISE(er.data(), el.data(), n1);
    TDLS_CHECK_BITWISE(Yi.data(), Xl.data(), n3);
    TDLS_CHECK_BITWISE(yi.data(), xl.data(), n1);
    TDLS_CHECK_BITWISE(Fi.data(), Fp.data(), nn);
    TDLS_CHECK_BITWISE(qi, pp, n1);

    // The solves: the factorization and the substitutions above.
    std::vector<T> F1 = A, F2 = A, F3 = A, F4 = A, F5 = A, F6 = A;
    std::vector<T> s1(N), s2(N), S3(n3), S4(n3), S5 = B3, S6 = B3;
    int q1[N], q2[N], q3[N], q4[N], q5[N], q6[N];
    TDLS_CHECK(
        (Phy::template solve<true, true, true>(F1.data(), 1, q1, 1, b.data(), s1.data(), 1)));
    TDLS_CHECK(Dyn::solve(N, F2.data(), 1, q2, 1, b.data(), s2.data(), 1));
    TDLS_CHECK((PhyCut::template solve_multirhs<3, true, true, true>(F3.data(), 1, q3, 1, B3.data(),
                                                                     S3.data(), 1, N)));
    TDLS_CHECK(DynCut::solve_multirhs(N, 3, F4.data(), 1, q4, 1, B3.data(), S4.data(), 1, N));
    TDLS_CHECK((PhyCut::template solve_inplace_multirhs<3, true, true, true>(F5.data(), 1, q5, 1,
                                                                             S5.data(), 1, N)));
    TDLS_CHECK(DynCut::solve_inplace_multirhs(N, 3, F6.data(), 1, q6, 1, S6.data(), 1, N));
    TDLS_CHECK_BITWISE(s1.data(), xl.data(), n1);
    TDLS_CHECK_BITWISE(s2.data(), xl.data(), n1);
    for (const std::vector<T>* X : {&S3, &S4, &S5, &S6})
        TDLS_CHECK_BITWISE(X->data(), Xl.data(), n3);
    ++tally.solved;
}

/// \brief Checks one singular matrix cut in tiles: three false verdicts
/// with the same count, and pivot arrays that stay valid. A substitution
/// run after an ignored verdict then stays inside its right-hand side.
/// \tparam T  scalar type
/// \tparam N  dimension, larger than the tile size
/// \tparam lc logical configuration
/// \param[in]     zero  entry set to zero in every row of the buffer: a
///                      zero column of the matrix in row-major order, a
///                      zero row in column-major order
/// \param[in,out] g     generator
/// \param[in,out] tally events seen
template<typename T, int N, tdls::TiledLUppConfig<T> lc>
void singular_case(const int zero, std::mt19937_64& g, Tally& tally) {
    static_assert(lc.tile_size < N, "a tiled case needs more than one tile");
    constexpr tdls::TiledLUppConfig<T> pc = physical_of(lc);
    using Log                             = tdls::TiledLUppSolverStatic<T, N, lc>;
    using Phy                             = tdls::TiledLUppSolverStatic<T, N, pc>;
    using Dyn                             = tdls::TiledLUppSolverDynamic<T, pc>;
    std::vector<T> A                      = family_matrix<T>(N, 1, g);
    for (int i = 0; i < N; ++i)
        A[static_cast<std::size_t>(i) * N + zero] = T(0);

    // Every pivot entry starts out of range: one left unwritten is caught.
    std::vector<T> Fl = A, Fp = A, Fd = A;
    int pl[N], pp[N], pd[N];
    for (int i = 0; i < N; ++i)
        pl[i] = pp[i] = pd[i] = -1;
    int cl = -1, cp = -1, cd = -1;
    const bool okl = Log::template factorize<true, true>(Fl.data(), 1, pl, 1, cl);
    const bool okp = Phy::template factorize<true, true>(Fp.data(), 1, pp, 1, cp);
    const bool okd = Dyn::factorize(N, Fd.data(), 1, pd, 1, cd);
    TDLS_CHECK(!okl);
    TDLS_CHECK(!okp);
    TDLS_CHECK(!okd);
    TDLS_CHECK(cp == cl);
    TDLS_CHECK(cd == cl);
    tally.singular += !okl && !okp && !okd;

    // A permutation under the logical scheme, interchanges inside the
    // matrix under the physical one, for both solvers: the substitutions
    // below index the right-hand sides by these arrays.
    std::vector<int> seen(N, 0);
    bool valid = true;
    for (int j = 0; j < N && valid; ++j) {
        valid = pl[j] >= 0 && pl[j] < N && pp[j] >= j && pp[j] < N && pd[j] >= j && pd[j] < N;
        if (!valid) break;
        ++seen[pl[j]];
        tally.interchanges += pp[j] != j;
    }
    for (int j = 0; j < N && valid; ++j)
        valid = seen[j] == 1;
    TDLS_CHECK(valid);
    TDLS_CHECK_BITWISE(pp, pd, static_cast<std::size_t>(N));
    if (!valid) return;

    // The verdict ignored: the interchanges of a remote right-hand side
    // index it at run time, and leave the guards around it untouched.
    constexpr int guard = 4;
    const T mark        = T(77);
    std::vector<T> xp(N + 2 * guard, mark), xd(N + 2 * guard, mark);
    for (int i = 0; i < N; ++i)
        xp[guard + i] = xd[guard + i] = T(i + 1);
    Phy::template substitute_inplace<false, false, false>(Fp.data(), 1, pp, 1, xp.data() + guard,
                                                          1);
    Dyn::substitute_inplace(N, Fd.data(), 1, pd, 1, xd.data() + guard, 1);
    bool intact = true;
    for (int i = 0; i < guard; ++i)
        intact = intact && xp[i] == mark && xp[guard + N + i] == mark && xd[i] == mark &&
                 xd[guard + N + i] == mark;
    TDLS_CHECK(intact);
}

/// \brief Checks one matrix of n unknowns on the runtime solver alone:
/// physical against logical, bitwise, the matrix cut in tiles or a single
/// tile (n <= tile_size), which both schemes eliminate in place.
/// \tparam T  scalar type
/// \tparam lc logical configuration
/// \param[in]     n      dimension
/// \param[in]     family family of the matrix
/// \param[in,out] g      generator
/// \param[in,out] tally  events seen
template<typename T, tdls::TiledLUppConfig<T> lc>
void runtime_case(const int n, const int family, std::mt19937_64& g, Tally& tally) {
    constexpr bool col = lc.layout == tdls::MatrixLayout::ColMajor;
    using Log          = tdls::TiledLUppSolverDynamic<T, lc>;
    using Phy          = tdls::TiledLUppSolverDynamic<T, physical_of(lc)>;
    const bool tiles   = n > lc.tile_size;
    const auto n1 = static_cast<std::size_t>(n), n2 = 2 * n1;
    const double tol       = std::is_same_v<T, float> ? 1e-3 : 1e-11;
    const std::vector<T> A = family_matrix<T>(n, family, g);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    std::vector<T> B2(n2);
    for (auto& v : B2)
        v = T(u(g));

    std::vector<T> Fl = A, Fp = A;
    std::vector<int> pl(n), pp(n);
    int cl = -1, cp = -1;
    const bool okl = Log::factorize(n, Fl.data(), 1, pl.data(), 1, cl);
    const bool okp = Phy::factorize(n, Fp.data(), 1, pp.data(), 1, cp);
    TDLS_CHECK(okl == okp);
    if (!(okl && okp)) return;
    TDLS_CHECK(cp == cl);
    tally.out_of_tile += tiles ? cp : 0;
    check_interchanges(n, pp.data(), pl.data(), tally);
    for (int i = 0; i < n; ++i)
        TDLS_CHECK_BITWISE(Fl.data() + static_cast<std::size_t>(pl[i]) * n1,
                           Fp.data() + static_cast<std::size_t>(i) * n1, n1);

    // Two right-hand sides: out of place, in place, and the fused solve of
    // the first one.
    std::vector<T> Xl(n2), Xp(n2), Yl = B2, Yp = B2, Gl = A, Gp = A;
    std::vector<T> sl(B2.begin(), B2.begin() + n), sp = sl;
    std::vector<int> rl(n), rp(n);
    Log::substitute_multirhs(n, 2, Fl.data(), 1, pl.data(), 1, B2.data(), Xl.data(), 1, n1);
    Phy::substitute_multirhs(n, 2, Fp.data(), 1, pp.data(), 1, B2.data(), Xp.data(), 1, n1);
    Log::substitute_inplace_multirhs(n, 2, Fl.data(), 1, pl.data(), 1, Yl.data(), 1, n1);
    Phy::substitute_inplace_multirhs(n, 2, Fp.data(), 1, pp.data(), 1, Yp.data(), 1, n1);
    TDLS_CHECK(Log::solve_inplace(n, Gl.data(), 1, rl.data(), 1, sl.data(), 1));
    TDLS_CHECK(Phy::solve_inplace(n, Gp.data(), 1, rp.data(), 1, sp.data(), 1));
    for (int c = 0; c < 2; ++c)
        TDLS_CHECK_LE(backward_error(n, A, col, Xp.data() + c * n1, B2.data() + c * n1), tol);
    TDLS_CHECK_BITWISE(Yp.data(), Xp.data(), n2);
    TDLS_CHECK_BITWISE(sp.data(), Xp.data(), n1);
    TDLS_CHECK_BITWISE(Gp.data(), Fp.data(), n1 * n1);
    TDLS_CHECK_BITWISE(Xp.data(), Xl.data(), n2);
    TDLS_CHECK_BITWISE(Yp.data(), Yl.data(), n2);
    TDLS_CHECK_BITWISE(sp.data(), sl.data(), n1);
    ++tally.solved;
}

/// \brief A column whose best candidate falls below oot_pivot_threshold,
/// above singular_floor: the physical factorizations count it, as the
/// logical scheme over one tile does, and still solve.
/// \tparam T scalar type
/// \tparam N dimension
template<typename T, int N>
void weak_pivot_case() {
    constexpr tdls::TiledLUppConfig<T> lc{.tile_size    = N,
                                          .pivot_search = tdls::PivotSearchPolicy::InTile};
    constexpr tdls::TiledLUppConfig<T> pc{.row_interchange = tdls::RowInterchange::Physical,
                                          .pivot_search    = tdls::PivotSearchPolicy::InTile};
    using Log    = tdls::TiledLUppSolverStatic<T, N, lc>;
    using Phy    = tdls::TiledLUppSolverStatic<T, N, pc>;
    using Dyn    = tdls::TiledLUppSolverDynamic<T, pc>;
    const T weak = Phy::oot_pivot_threshold / T(100);
    TDLS_CHECK(weak > Phy::singular_floor);
    std::vector<T> A(static_cast<std::size_t>(N) * N, T(0));
    for (int i = 0; i < N; ++i)
        A[static_cast<std::size_t>(i) * N + i] = i == N - 1 ? weak : T(1);
    std::vector<T> Fl = A, Fp = A, Fd = A;
    int pl[N], pp[N], pd[N];
    int cl = -1, cp = -1, cd = -1;
    TDLS_CHECK((Log::template factorize<true, true>(Fl.data(), 1, pl, 1, cl)));
    TDLS_CHECK((Phy::template factorize<true, true>(Fp.data(), 1, pp, 1, cp)));
    TDLS_CHECK(Dyn::factorize(N, Fd.data(), 1, pd, 1, cd));
    TDLS_CHECK(cl == 1);
    TDLS_CHECK(cp == 1);
    TDLS_CHECK(cd == 1);
}

/// \brief Every family, 8 matrices each, cut in tiles: N unknowns under the
/// logical configuration lc. At least 16 systems solved, 16 rows exchanged
/// and one out-of-tile search.
/// \tparam T  scalar type
/// \tparam N  dimension
/// \tparam lc logical configuration
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> lc>
void tiled_grid(const std::uint64_t seed) {
    std::mt19937_64 g(seed);
    Tally tally;
    for (int family = 0; family < 3; ++family)
        for (int rep = 0; rep < 8; ++rep)
            tiled_case<T, N, lc>(family, g, tally);
    TDLS_CHECK(tally.solved >= 16);
    TDLS_CHECK(tally.interchanges >= 16);
    TDLS_CHECK(tally.out_of_tile >= 1);
}

/// \brief Singular matrices cut in tiles: the zero entries at the first, a
/// middle and the last position, 4 matrices each. 12 singular verdicts and
/// at least 8 rows exchanged before them.
/// \tparam T  scalar type
/// \tparam N  dimension
/// \tparam lc logical configuration
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> lc>
void singular_grid(const std::uint64_t seed) {
    std::mt19937_64 g(seed);
    Tally tally;
    for (const int zero : {0, N / 2, N - 1})
        for (int rep = 0; rep < 4; ++rep)
            singular_case<T, N, lc>(zero, g, tally);
    TDLS_CHECK(tally.singular == 12);
    TDLS_CHECK(tally.interchanges >= 8);
}

/// \brief Every family, 4 matrices each, on the runtime solver alone, for
/// the dimensions ns. At least one system solved per dimension and family,
/// rows exchanged and out-of-tile searches.
/// \tparam T  scalar type
/// \tparam lc logical configuration
/// \param[in] seed generator seed
/// \param[in] ns   dimensions
template<typename T, tdls::TiledLUppConfig<T> lc>
void runtime_grid(const std::uint64_t seed, const std::vector<int>& ns) {
    std::mt19937_64 g(seed);
    Tally tally;
    for (const int n : ns)
        for (int family = 0; family < 3; ++family)
            for (int rep = 0; rep < 4; ++rep)
                runtime_case<T, lc>(n, family, g, tally);
    TDLS_CHECK(tally.solved >= static_cast<long>(3 * ns.size()));
    TDLS_CHECK(tally.interchanges >= 16);
    TDLS_CHECK(tally.out_of_tile >= 1);
}

/// \brief Every family, 8 matrices each, a single tile, for the dimensions
/// Ns.
/// \tparam T  scalar type
/// \tparam L  layout
/// \tparam Ns dimensions
/// \param[in] seed generator seed
template<typename T, tdls::MatrixLayout L, int... Ns>
void physical_grid(const std::uint64_t seed) {
    std::mt19937_64 g(seed);
    for (int family = 0; family < 3; ++family)
        for (int rep = 0; rep < 8; ++rep)
            (physical_case<T, Ns, L>(family, g), ...);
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

TDLS_TEST_CASE("tiledlupp/physical/weak_pivot") {
    weak_pivot_case<double, 4>();
    weak_pivot_case<float, 4>();
    weak_pivot_case<double, 1>();
}

TDLS_TEST_CASE("tiledlupp/physical/single_tile/double") {
    physical_grid<double, RowMajor, 1, 2, 3, 5, 6, 8, 10, 13>(601);
    physical_grid<double, ColMajor, 1, 2, 3, 5, 6, 8, 10, 13>(602);
}

TDLS_TEST_CASE("tiledlupp/physical/single_tile/float") {
    physical_grid<float, RowMajor, 1, 3, 6, 9, 14>(603);
    physical_grid<float, ColMajor, 1, 3, 6, 9, 14>(604);
}

// Tiles of 3 in a matrix of 7: two full tiles and a tail of one row, the
// two schedules under the two layouts.
TDLS_TEST_CASE("tiledlupp/physical/tiled/double/N=7,tile_size=3") {
    tiled_grid<double, 7, tiled<double>(3, RightLooking, RowMajor)>(611);
    tiled_grid<double, 7, tiled<double>(3, LeftLooking, RowMajor)>(612);
    tiled_grid<double, 7, tiled<double>(3, RightLooking, ColMajor)>(613);
    tiled_grid<double, 7, tiled<double>(3, LeftLooking, ColMajor)>(614);
}

// The default tile size in a matrix it divides, and tiles of 5 with the
// loops kept.
TDLS_TEST_CASE("tiledlupp/physical/tiled/double/N=12,tile_size=4") {
    tiled_grid<double, 12, tiled<double>(4, RightLooking, RowMajor)>(621);
    tiled_grid<double, 12, tiled<double>(4, LeftLooking, ColMajor)>(622);
}
TDLS_TEST_CASE("tiledlupp/physical/tiled/double/N=13,tile_size=5,unroll off") {
    tiled_grid<double, 13,
               tiled<double>(5, LeftLooking, RowMajor, tdls::CodegenPolicy::CompilerChoice)>(631);
    tiled_grid<double, 13,
               tiled<double>(5, RightLooking, ColMajor, tdls::CodegenPolicy::CompilerChoice)>(632);
}

// The edges: tiles of one row, the last tile one row below a single tile,
// and the best out-of-tile pivot instead of the first acceptable one.
TDLS_TEST_CASE("tiledlupp/physical/tiled/double/edges") {
    tiled_grid<double, 5, tiled<double>(1, RightLooking, RowMajor)>(641);
    tiled_grid<double, 6, tiled<double>(5, LeftLooking, RowMajor)>(642);
    tiled_grid<double, 9,
               tiled<double>(2, LeftLooking, RowMajor, tdls::CodegenPolicy::Forced, false)>(643);
    tiled_grid<double, 9,
               tiled<double>(2, RightLooking, ColMajor, tdls::CodegenPolicy::Forced, false)>(644);
}

TDLS_TEST_CASE("tiledlupp/physical/tiled/float/N=10,tile_size=3") {
    tiled_grid<float, 10, tiled<float>(3, RightLooking, RowMajor)>(651);
    tiled_grid<float, 10, tiled<float>(3, LeftLooking, ColMajor)>(652);
}

// Singular matrices: the verdict, the count and the pivot arrays left
// behind, the two schedules under the two layouts.
TDLS_TEST_CASE("tiledlupp/physical/tiled/singular") {
    singular_grid<double, 6, tiled<double>(2, RightLooking, RowMajor)>(681);
    singular_grid<double, 6, tiled<double>(2, LeftLooking, RowMajor)>(682);
    singular_grid<double, 7, tiled<double>(3, RightLooking, ColMajor)>(683);
    singular_grid<double, 7, tiled<double>(3, LeftLooking, ColMajor)>(684);
    singular_grid<float, 9, tiled<float>(4, LeftLooking, RowMajor)>(685);
}

// The runtime solver alone, from a single tile (n <= 4) to the cycle-leader
// scan of the logical permutation (n > 64).
TDLS_TEST_CASE("tiledlupp/physical/runtime/double") {
    const std::vector<int> ns{1, 2, 4, 5, 8, 17, 33, 70};
    runtime_grid<double, tiled<double>(4, RightLooking, RowMajor)>(661, ns);
    runtime_grid<double, tiled<double>(4, LeftLooking, RowMajor)>(662, ns);
    runtime_grid<double, tiled<double>(4, RightLooking, ColMajor)>(663, ns);
    runtime_grid<double, tiled<double>(4, LeftLooking, ColMajor)>(664, ns);
}
TDLS_TEST_CASE("tiledlupp/physical/runtime/float") {
    const std::vector<int> ns{3, 4, 7, 16, 40};
    runtime_grid<float, tiled<float>(3, RightLooking, RowMajor)>(671, ns);
    runtime_grid<float, tiled<float>(3, LeftLooking, ColMajor)>(672, ns);
}

TDLS_TEST_MAIN
