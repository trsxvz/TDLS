/// \file
/// \brief Compile-time certificate suite of the TiledLUpp solvers.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Every static_assert below constant-evaluates a whole solve, and the
/// standard requires constant evaluation to reject undefined behaviour:
/// an out-of-bounds index, a read of an uninitialized value or a signed
/// overflow fails the compilation. Each assertion that compiles is
/// therefore a machine-checked certificate that the exercised path is
/// free of undefined behaviour. The grid crosses the structural
/// boundaries of the solver: divisible grids, trailing tiles, tile_size = N,
/// tile_size > N (single partial tile), the 1 x 1 corner, both schedules,
/// internal and external residencies, the out-of-tile recovery, the
/// column-major layout, the entry-point equivalences and the singular
/// verdict. It covers both the
/// compile-time and the runtime TiledLUpp solvers, plus the
/// static/dynamic bitwise bridge, itself evaluated at compile time.
/// The physical row interchanges have their certificates, in tiles and on
/// a single tile, against the logical ones. Their pivot arrays start
/// uninitialized: an entry the solver did not write fails the compilation
/// where it is read, after a singular verdict included.
/// runtime_indices = Indexed has its certificates against Tested, in
/// tiles and on a single tile: an index out of an array fails the
/// compilation. So have the two halves of solve_inplace, under one
/// configuration and under two of the same format.
/// The certificates are also re-run at run time, so the suite reports
/// like any other. The default configuration certifies the
/// unroll_loops branches; one no-unroll cell certifies the others.

#include <type_traits>

#include <tdls/tdls.hpp>

#include "harness.hpp"

namespace {

/// \brief Deterministic congruential step mapped to [-0.5, 0.5).
/// \param[in,out] state generator state
/// \return the next value of the stream
constexpr double lcg(unsigned& state) {
    state = state * 1664525u + 1013904223u;
    return static_cast<double>(state >> 16) / 65536.0 - 0.5;
}

/// \brief Configuration changing only unroll_loops, so the two other
/// branches of the three-branch unroll trick get their certificate too.
/// \tparam T         scalar type
/// \tparam tile_size tile size
/// \tparam Unroll    value of unroll_loops
/// \tparam Inline    value of inline_functions, which names the copy of
///         the solver body
template<typename T, int tile_size, tdls::CodegenPolicy Unroll, tdls::CodegenPolicy Inline>
constexpr auto no_unroll_config = tdls::TiledLUppConfig<T>{
    .tile_size = tile_size, .unroll_loops = Unroll, .inline_functions = Inline};

/// \brief Normwise backward error |A0 x - b| / (|A0| |x| + |b|),
/// accumulated in double and computable during constant evaluation.
/// \tparam T  scalar type
/// \tparam N system dimension
/// \param[in] A0 original matrix, contiguous row-major
/// \param[in] x  computed solution
/// \param[in] b  right-hand side
/// \return the backward error
template<typename T, int N>
constexpr double backward_error(const T* A0, const T* x, const T* b) {
    double rmax = 0.0;
    double amax = 0.0;
    double xmax = 0.0;
    double bmax = 0.0;
    for (int i = 0; i < N; ++i) {
        double acc = 0.0;
        for (int j = 0; j < N; ++j) {
            acc            = acc + static_cast<double>(A0[i * N + j]) * static_cast<double>(x[j]);
            const double a = tdls::detail::abs(static_cast<double>(A0[i * N + j]));
            if (a > amax) amax = a;
        }
        const double r = tdls::detail::abs(acc - static_cast<double>(b[i]));
        if (r > rmax) rmax = r;
        const double xa = tdls::detail::abs(static_cast<double>(x[i]));
        if (xa > xmax) xmax = xa;
        const double ba = tdls::detail::abs(static_cast<double>(b[i]));
        if (ba > bmax) bmax = ba;
    }
    return rmax / (amax * xmax + bmax);
}

/// \brief Certificate: one solve through the no-pragma loop branches.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when the solve succeeded within the tolerance
template<typename T, int N, int tile_size,
         tdls::CodegenPolicy Unroll = tdls::CodegenPolicy::CompilerChoice,
         tdls::CodegenPolicy Inline = tdls::CodegenPolicy::CompilerChoice>
constexpr bool no_unroll_certificate(const unsigned seed, const double tolerance) {
    using Solver =
        tdls::TiledLUppSolverStatic<T, N, no_unroll_config<T, tile_size, Unroll, Inline>>;
    T A[N * N]  = {};
    T A0[N * N] = {};
    T b[N]      = {};
    T x[N]      = {};
    int piv[N]  = {};
    unsigned s  = seed;
    for (int e = 0; e < N * N; ++e) {
        A[e]  = static_cast<T>(lcg(s));
        A0[e] = A[e];
    }
    for (int i = 0; i < N; ++i)
        b[i] = static_cast<T>(lcg(s));
    if (!Solver::template solve<true, true, true>(A, 1, piv, 1, b, x, 1)) return false;
    return backward_error<T, N>(A0, x, b) <= tolerance;
}

/// \brief Certificate: one solve on internal (caller-local) storage,
/// verdict on the backward error.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when the solve succeeded within the tolerance
template<typename T, int N, int tile_size, tdls::Schedule Schedule>
constexpr bool solve_internal_certificate(const unsigned seed, const double tolerance) {
    using Solver = tdls::TiledLUppSolverStatic<
        T, N, tdls::TiledLUppConfig<T>{.tile_size = tile_size, .schedule = Schedule}>;
    T A[N * N]  = {};
    T A0[N * N] = {};
    T b[N]      = {};
    T x[N]      = {};
    int piv[N]  = {};
    unsigned s  = seed;
    for (int e = 0; e < N * N; ++e) {
        A[e]  = static_cast<T>(lcg(s));
        A0[e] = A[e];
    }
    for (int i = 0; i < N; ++i)
        b[i] = static_cast<T>(lcg(s));
    if (!Solver::template solve<true, true, true>(A, 1, piv, 1, b, x, 1)) return false;
    return backward_error<T, N>(A0, x, b) <= tolerance;
}

/// \brief Certificate: one solve with every operand external, mapped on
/// a stride-2 arena.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when the solve succeeded within the tolerance
template<typename T, int N, int tile_size, tdls::Schedule Schedule>
constexpr bool solve_external_certificate(const unsigned seed, const double tolerance) {
    using Solver = tdls::TiledLUppSolverStatic<
        T, N, tdls::TiledLUppConfig<T>{.tile_size = tile_size, .schedule = Schedule}>;
    T A[2 * N * N] = {};
    T A0[N * N]    = {};
    T b[2 * N]     = {};
    T x[2 * N]     = {};
    int piv[2 * N] = {};
    unsigned s     = seed;
    for (int e = 0; e < N * N; ++e) {
        const T v = static_cast<T>(lcg(s));
        A[2 * e]  = v;
        A0[e]     = v;
    }
    for (int i = 0; i < N; ++i)
        b[2 * i] = static_cast<T>(lcg(s));
    if (!Solver::template solve<false, false, false>(A, 2, piv, 2, b, x, 2)) return false;
    T xc[N] = {};
    T bc[N] = {};
    for (int i = 0; i < N; ++i) {
        xc[i] = x[2 * i];
        bc[i] = b[2 * i];
    }
    return backward_error<T, N>(A0, xc, bc) <= tolerance;
}

/// \brief Configuration of the search InTile whose threshold no entry can
/// reach: the out-of-tile recovery fires on every full-tile column.
/// \tparam T         scalar type
/// \tparam tile_size tile size
template<typename T, int tile_size>
constexpr auto always_oot_config =
    tdls::TiledLUppConfig<T>{.tile_size           = tile_size,
                             .pivot_search        = tdls::PivotSearchPolicy::InTile,
                             .oot_pivot_threshold = T(1e30)};

/// \brief Certificate: the out-of-tile recovery path (candidate replay
/// included) is exercised on every column.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when the solve succeeded within the tolerance
template<typename T, int N, int tile_size>
constexpr bool oot_certificate(const unsigned seed, const double tolerance) {
    using Solver = tdls::TiledLUppSolverStatic<T, N, always_oot_config<T, tile_size>>;
    T A[N * N]   = {};
    T A0[N * N]  = {};
    T b[N]       = {};
    T x[N]       = {};
    int piv[N]   = {};
    unsigned s   = seed;
    for (int e = 0; e < N * N; ++e) {
        A[e]  = static_cast<T>(lcg(s));
        A0[e] = A[e];
    }
    for (int i = 0; i < N; ++i)
        b[i] = static_cast<T>(lcg(s));
    if (!Solver::template solve<true, true, true>(A, 1, piv, 1, b, x, 1)) return false;
    return backward_error<T, N>(A0, x, b) <= tolerance;
}

/// \brief Certificate: solve_inplace reproduces solve bitwise, factored
/// matrix and pivots included.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \param[in] seed generator seed
/// \return true when every output matches exactly
template<typename T, int N, int tile_size, tdls::Schedule Schedule>
constexpr bool fused_matches_solve_certificate(const unsigned seed) {
    using Solver = tdls::TiledLUppSolverStatic<
        T, N, tdls::TiledLUppConfig<T>{.tile_size = tile_size, .schedule = Schedule}>;
    T As[N * N] = {};
    T Af[N * N] = {};
    T b[N]      = {};
    T x[N]      = {};
    T y[N]      = {};
    int pivs[N] = {};
    int pivf[N] = {};
    unsigned s  = seed;
    for (int e = 0; e < N * N; ++e) {
        As[e] = static_cast<T>(lcg(s));
        Af[e] = As[e];
    }
    for (int i = 0; i < N; ++i) {
        b[i] = static_cast<T>(lcg(s));
        y[i] = b[i];
    }
    const bool oks = Solver::template solve<true, true, true>(As, 1, pivs, 1, b, x, 1);
    const bool okf = Solver::template solve_inplace<true, true, true>(Af, 1, pivf, 1, y, 1);
    if (!oks || !okf) return false;
    for (int e = 0; e < N * N; ++e)
        if (As[e] != Af[e]) return false;
    for (int i = 0; i < N; ++i)
        if (x[i] != y[i] || pivs[i] != pivf[i]) return false;
    return true;
}

/// \brief Certificate: the canonical columns solve A x = e_col from one
/// factorization: the tangent-operator path.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when every column stayed within the tolerance
template<typename T, int N, int tile_size>
constexpr bool canonical_certificate(const unsigned seed, const double tolerance) {
    using Solver =
        tdls::TiledLUppSolverStatic<T, N, tdls::TiledLUppConfig<T>{.tile_size = tile_size}>;
    T A[N * N]  = {};
    T A0[N * N] = {};
    T x[N]      = {};
    T e[N]      = {};
    int piv[N]  = {};
    unsigned s  = seed;
    for (int el = 0; el < N * N; ++el) {
        A[el]  = static_cast<T>(lcg(s));
        A0[el] = A[el];
    }
    if (!Solver::template factorize<true, true>(A, 1, piv, 1)) return false;
    for (int col = 0; col < N; ++col) {
        Solver::template substitute_canonical<true, true, true>(A, 1, piv, 1, col, x, 1);
        for (int i = 0; i < N; ++i)
            e[i] = (i == col) ? T(1) : T(0);
        if (backward_error<T, N>(A0, x, e) > tolerance) return false;
    }
    return true;
}

/// \brief Certificate: the runtime TiledLUpp solver solves at a dimension
/// only known through a function parameter (a constant here, so the
/// whole call constant-evaluates).
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when the solve succeeded within the tolerance
template<typename T, int N, int tile_size>
constexpr bool dynamic_solve_certificate(const unsigned seed, const double tolerance) {
    using Solver =
        tdls::TiledLUppSolverDynamic<T, tdls::TiledLUppConfig<T>{.tile_size = tile_size}>;
    T A[N * N]  = {};
    T A0[N * N] = {};
    T b[N]      = {};
    T x[N]      = {};
    int piv[N]  = {};
    unsigned s  = seed;
    for (int e = 0; e < N * N; ++e) {
        A[e]  = static_cast<T>(lcg(s));
        A0[e] = A[e];
    }
    for (int i = 0; i < N; ++i)
        b[i] = static_cast<T>(lcg(s));
    if (!Solver::solve(N, A, 1, piv, 1, b, x, 1)) return false;
    return backward_error<T, N>(A0, x, b) <= tolerance;
}

/// \brief Certificate: the static and the dynamic TiledLUpp solvers produce
/// bitwise-identical outputs at equal shape: the bridge invariant,
/// checked here during constant evaluation.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \param[in] seed generator seed
/// \return true when every output matches exactly
template<typename T, int N, int tile_size>
constexpr bool bridge_certificate(const unsigned seed) {
    constexpr auto config = tdls::TiledLUppConfig<T>{.tile_size = tile_size};
    using Static          = tdls::TiledLUppSolverStatic<T, N, config>;
    using Dynamic         = tdls::TiledLUppSolverDynamic<T, config>;
    T As[N * N]           = {};
    T Ad[N * N]           = {};
    T b[N]                = {};
    T xs[N]               = {};
    T xd[N]               = {};
    int ps[N]             = {};
    int pd[N]             = {};
    unsigned s            = seed;
    for (int e = 0; e < N * N; ++e) {
        As[e] = static_cast<T>(lcg(s));
        Ad[e] = As[e];
    }
    for (int i = 0; i < N; ++i)
        b[i] = static_cast<T>(lcg(s));
    const bool oks = Static::template solve<true, true, true>(As, 1, ps, 1, b, xs, 1);
    const bool okd = Dynamic::solve(N, Ad, 1, pd, 1, b, xd, 1);
    if (!oks || !okd) return false;
    for (int e = 0; e < N * N; ++e)
        if (As[e] != Ad[e]) return false;
    for (int i = 0; i < N; ++i)
        if (xs[i] != xd[i] || ps[i] != pd[i]) return false;
    return true;
}

/// \brief Certificate: the column-major layout runs the row-major
/// factorization on the stored array, which holds A^T, bitwise; its solve,
/// through the transposed factors, solves A x = b; the fused and two-call
/// entry points of both solvers agree with it bitwise.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound of the column-major solve
/// \return true when every output matches exactly and the solve is
///         within the tolerance
template<typename T, int N, int tile_size, tdls::Schedule Schedule = tdls::Schedule::RightLooking>
constexpr bool colmajor_certificate(const unsigned seed, const double tolerance) {
    constexpr auto config_row =
        tdls::TiledLUppConfig<T>{.tile_size = tile_size, .schedule = Schedule};
    constexpr auto config_col = tdls::TiledLUppConfig<T>{
        .tile_size = tile_size, .schedule = Schedule, .layout = tdls::MatrixLayout::ColMajor};
    using RowSolver  = tdls::TiledLUppSolverStatic<T, N, config_row>;
    using ColSolver  = tdls::TiledLUppSolverStatic<T, N, config_col>;
    using ColDynamic = tdls::TiledLUppSolverDynamic<T, config_col>;
    T A0[N * N]      = {}; // A, row-major
    T Ar[N * N]      = {}; // the column-major array of A, read row-major: A^T
    T Ac[N * N]      = {};
    T Ad[N * N]      = {};
    T Ai[N * N]      = {};
    T Aj[N * N]      = {};
    T b[N]           = {};
    T xc[N]          = {};
    T xd[N]          = {};
    T y[N]           = {};
    T yj[N]          = {};
    int pr[N]        = {};
    int pc[N]        = {};
    int pd[N]        = {};
    int pi[N]        = {};
    int pj[N]        = {};
    unsigned s       = seed;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            const T v     = static_cast<T>(lcg(s));
            A0[r * N + c] = v;
            Ar[c * N + r] = v;
            Ac[c * N + r] = v;
            Ad[c * N + r] = v;
            Ai[c * N + r] = v;
            Aj[c * N + r] = v;
        }
    for (int i = 0; i < N; ++i) {
        b[i]  = static_cast<T>(lcg(s));
        y[i]  = b[i];
        yj[i] = b[i];
    }
    const bool okr = RowSolver::template factorize<true, true>(Ar, 1, pr, 1);
    const bool okc = ColSolver::template solve<true, true, true>(Ac, 1, pc, 1, b, xc, 1);
    const bool okd = ColDynamic::solve(N, Ad, 1, pd, 1, b, xd, 1);
    const bool oki = ColSolver::template solve_inplace<true, true, true>(Ai, 1, pi, 1, y, 1);
    const bool okj = ColDynamic::solve_inplace(N, Aj, 1, pj, 1, yj, 1);
    if (!okr || !okc || !okd || !oki || !okj) return false;
    for (int e = 0; e < N * N; ++e)
        if (Ar[e] != Ac[e] || Ac[e] != Ad[e] || Ac[e] != Ai[e] || Ac[e] != Aj[e]) return false;
    for (int i = 0; i < N; ++i)
        if (pr[i] != pc[i] || pc[i] != pd[i] || pc[i] != pi[i] || pc[i] != pj[i] ||
            xc[i] != xd[i] || xc[i] != y[i] || xc[i] != yj[i])
            return false;
    return backward_error<T, N>(A0, xc, b) <= tolerance;
}

/// \brief Certificate: the multi right-hand-side blocks hold their
/// documented equivalences during constant evaluation, whatever
/// TiledLUppConfig::pass_width: substitute_multirhs matches nrhs separate
/// substitutes bitwise, substitute_inplace_multirhs matches the two-buffer
/// block, and the runtime solver's blocks match the compile-time solver's.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam nrhs         number of right-hand-side columns per block
/// \param[in] seed generator seed
/// \return true when every output matches exactly
template<typename T, int N, int tile_size, int nrhs>
constexpr bool multirhs_certificate(const unsigned seed) {
    constexpr auto config = tdls::TiledLUppConfig<T>{.tile_size = tile_size};
    using Static          = tdls::TiledLUppSolverStatic<T, N, config>;
    using Dynamic         = tdls::TiledLUppSolverDynamic<T, config>;
    T A[N * N];
    T B[nrhs * N];
    T X_ref[nrhs * N];
    T X[nrhs * N];
    int piv[N];
    unsigned s = seed;
    for (int e = 0; e < N * N; ++e)
        A[e] = static_cast<T>(lcg(s));
    for (int e = 0; e < nrhs * N; ++e)
        B[e] = static_cast<T>(lcg(s));
    if (!Static::template factorize<true, true>(A, 1, piv, 1)) return false;
    for (int w = 0; w < nrhs; ++w)
        Static::template substitute<true, true, true>(A, 1, piv, 1, B + w * N, X_ref + w * N, 1);
    Static::template substitute_multirhs<nrhs, true, true, true>(A, 1, piv, 1, B, X, 1, 0);
    for (int e = 0; e < nrhs * N; ++e)
        if (X[e] != X_ref[e]) return false;
    for (int e = 0; e < nrhs * N; ++e)
        X[e] = B[e];
    Static::template substitute_inplace_multirhs<nrhs, true, true, true>(A, 1, piv, 1, X, 1, 0);
    for (int e = 0; e < nrhs * N; ++e)
        if (X[e] != X_ref[e]) return false;
    Dynamic::substitute_multirhs(N, nrhs, A, 1, piv, 1, B, X, 1, N);
    for (int e = 0; e < nrhs * N; ++e)
        if (X[e] != X_ref[e]) return false;
    for (int e = 0; e < nrhs * N; ++e)
        X[e] = B[e];
    Dynamic::substitute_inplace_multirhs(N, nrhs, A, 1, piv, 1, X, 1, N);
    for (int e = 0; e < nrhs * N; ++e)
        if (X[e] != X_ref[e]) return false;
    // The pass cutting must not change a single bit, on either solver.
    constexpr auto cut = tdls::TiledLUppConfig<T>{.tile_size = tile_size, .pass_width = 2};
    using StaticCut    = tdls::TiledLUppSolverStatic<T, N, cut>;
    using DynamicCut   = tdls::TiledLUppSolverDynamic<T, cut>;
    for (int e = 0; e < nrhs * N; ++e)
        X[e] = B[e];
    StaticCut::template substitute_multirhs<nrhs, true, true, true>(A, 1, piv, 1, B, X, 1, 0);
    for (int e = 0; e < nrhs * N; ++e)
        if (X[e] != X_ref[e]) return false;
    for (int e = 0; e < nrhs * N; ++e)
        X[e] = B[e];
    DynamicCut::substitute_multirhs(N, nrhs, A, 1, piv, 1, B, X, 1, N);
    for (int e = 0; e < nrhs * N; ++e)
        if (X[e] != X_ref[e]) return false;
    return true;
}

/// \brief Certificate: a structurally singular matrix (all zeros) is
/// rejected, with no division ever reached.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \return true when the solver reports the singularity
template<typename T, int N, int tile_size>
constexpr bool singular_rejected_certificate() {
    using Solver =
        tdls::TiledLUppSolverStatic<T, N, tdls::TiledLUppConfig<T>{.tile_size = tile_size}>;
    T A[N * N] = {};
    T b[N]     = {};
    T x[N]     = {};
    int piv[N] = {};
    return !Solver::template solve<true, true, true>(A, 1, piv, 1, b, x, 1);
}

/// \brief The configuration, with the physical row interchanges.
/// \tparam T scalar type
/// \param[in] config a configuration
/// \return the same configuration under RowInterchange::Physical
template<typename T>
constexpr tdls::TiledLUppConfig<T> physical_of(tdls::TiledLUppConfig<T> config) {
    config.row_interchange = tdls::RowInterchange::Physical;
    return config;
}

/// \brief The configuration, under runtime_indices = Indexed.
/// \tparam T scalar type
/// \param[in] config a configuration
/// \return the same configuration under CodegenPolicy::Indexed
template<typename T>
constexpr tdls::TiledLUppConfig<T> indexed_of(tdls::TiledLUppConfig<T> config) {
    config.runtime_indices = tdls::CodegenPolicy::Indexed;
    return config;
}

/// \brief Certificate: runtime_indices = Indexed against Tested on
/// caller-local operands, where the knob acts. A solve, then the
/// substitutions from its factors, in place on one column and on two:
/// the same pivots, factors and solutions, bit for bit. The pivot arrays
/// start uninitialized, and the rows must move.
/// \tparam T           scalar type
/// \tparam N           system dimension
/// \tparam tile_size   tile size
/// \tparam Schedule    elimination schedule
/// \tparam Interchange row interchanges
/// \param[in] seed generator seed
/// \return true when both values leave the same bits
template<typename T, int N, int tile_size, tdls::Schedule Schedule,
         tdls::RowInterchange Interchange>
constexpr bool indexed_certificate(const unsigned seed) {
    // No entry reaches the threshold: every search leaves its tile.
    constexpr tdls::TiledLUppConfig<T> tc{.tile_size           = tile_size,
                                          .schedule            = Schedule,
                                          .row_interchange     = Interchange,
                                          .pivot_search        = tdls::PivotSearchPolicy::InTile,
                                          .oot_pivot_threshold = T(1e30)};
    using Tested  = tdls::TiledLUppSolverStatic<T, N, tc>;
    using Indexed = tdls::TiledLUppSolverStatic<T, N, indexed_of(tc)>;
    T Ft[N * N]   = {};
    T Fi[N * N]   = {};
    T B[2 * N]    = {};
    T xt[N]       = {};
    T xi[N]       = {};
    T yt[N]       = {};
    T yi[N]       = {};
    T Xt[2 * N]   = {};
    T Xi[2 * N]   = {};
    int pt[N];
    int pi[N];
    unsigned s = seed;
    for (int e = 0; e < N * N; ++e)
        Ft[e] = Fi[e] = static_cast<T>(lcg(s));
    for (int e = 0; e < 2 * N; ++e)
        B[e] = Xt[e] = Xi[e] = static_cast<T>(lcg(s));
    for (int i = 0; i < N; ++i)
        yt[i] = yi[i] = B[i];
    if (!Tested::template solve<true, true, true>(Ft, 1, pt, 1, B, xt, 1)) return false;
    if (!Indexed::template solve<true, true, true>(Fi, 1, pi, 1, B, xi, 1)) return false;
    Tested::template substitute_inplace<true, true, true>(Ft, 1, pt, 1, yt, 1);
    Indexed::template substitute_inplace<true, true, true>(Fi, 1, pi, 1, yi, 1);
    Tested::template substitute_inplace_multirhs<2, true, true, true>(Ft, 1, pt, 1, Xt, 1, N);
    Indexed::template substitute_inplace_multirhs<2, true, true, true>(Fi, 1, pi, 1, Xi, 1, N);
    bool moved = false;
    for (int i = 0; i < N; ++i) {
        if (pt[i] != pi[i] || xt[i] != xi[i] || yt[i] != yi[i]) return false;
        moved = moved || pt[i] != i;
    }
    for (int e = 0; e < N * N; ++e)
        if (Ft[e] != Fi[e]) return false;
    for (int e = 0; e < 2 * N; ++e)
        if (Xt[e] != Xi[e]) return false;
    return moved;
}

/// \brief Certificate: the two searches of the whole column, on both solvers.
/// The same pivots. The same factors and solutions, bit for bit: from both
/// solvers, and from both searches where they round alike. At run time the
/// deferred one fuses its multiply-adds where the target can. A small
/// backward error, and rows moved.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when every output matches
template<typename T, int N, int tile_size, tdls::Schedule Schedule>
constexpr bool search_certificate(const unsigned seed, const double tolerance) {
    constexpr tdls::TiledLUppConfig<T> dc{.tile_size = tile_size,
                                          .schedule  = Schedule,
                                          .pivot_search =
                                              tdls::PivotSearchPolicy::InColumnDeferred};
    constexpr tdls::TiledLUppConfig<T> ic{.tile_size = tile_size,
                                          .schedule  = Schedule,
                                          .pivot_search =
                                              tdls::PivotSearchPolicy::InColumnImmediate};
    T A0[N * N]   = {};
    T F[4][N * N] = {};
    T b[N]        = {};
    T x[4][N]     = {};
    int piv[4][N];
    unsigned s = seed;
    for (int e = 0; e < N * N; ++e)
        A0[e] = F[0][e] = F[1][e] = F[2][e] = F[3][e] = static_cast<T>(lcg(s));
    for (int i = 0; i < N; ++i)
        b[i] = static_cast<T>(lcg(s));
    if (!tdls::TiledLUppSolverStatic<T, N, dc>::template solve<true, true, true>(F[0], 1, piv[0], 1,
                                                                                 b, x[0], 1))
        return false;
    if (!tdls::TiledLUppSolverStatic<T, N, ic>::template solve<true, true, true>(F[1], 1, piv[1], 1,
                                                                                 b, x[1], 1))
        return false;
    if (!tdls::TiledLUppSolverDynamic<T, dc>::solve(N, F[2], 1, piv[2], 1, b, x[2], 1))
        return false;
    if (!tdls::TiledLUppSolverDynamic<T, ic>::solve(N, F[3], 1, piv[3], 1, b, x[3], 1))
        return false;
    bool alike = !tdls::detail::has_fused_multiply_add<T>;
    if (std::is_constant_evaluated()) alike = true;
    bool moved = false;
    for (int i = 0; i < N; ++i) {
        if (piv[1][i] != piv[0][i] || piv[2][i] != piv[0][i] || piv[3][i] != piv[0][i])
            return false;
        if (x[2][i] != x[0][i] || x[3][i] != x[1][i] || (alike && x[1][i] != x[0][i])) return false;
        moved = moved || piv[0][i] != i;
    }
    for (int e = 0; e < N * N; ++e)
        if (F[2][e] != F[0][e] || F[3][e] != F[1][e] || (alike && F[1][e] != F[0][e])) return false;
    return moved && backward_error<T, N>(A0, x[0], b) <= tolerance &&
           backward_error<T, N>(A0, x[1], b) <= tolerance;
}

/// \brief Certificate: the physical row interchanges against the logical
/// ones, on both solvers. The pivot arrays start uninitialized, so that
/// every entry read was written by the solver. The interchanges, composed,
/// give the logical permutation, and the factors are the logical ones,
/// their rows in the pivoted order. Tiles smaller than the matrix: the
/// solutions of a system and of a block agree bitwise with the logical
/// ones. A single tile: they have a small backward error. The runtime
/// solver agrees bitwise with the compile-time one in both cases.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \tparam Layout    matrix layout
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when every output matches and rows were exchanged
template<typename T, int N, int tile_size, tdls::Schedule Schedule, tdls::MatrixLayout Layout>
constexpr bool physical_certificate(const unsigned seed, const double tolerance) {
    // No entry reaches the threshold: every search leaves its tile.
    constexpr tdls::TiledLUppConfig<T> lc{.tile_size           = tile_size,
                                          .schedule            = Schedule,
                                          .pivot_search        = tdls::PivotSearchPolicy::InTile,
                                          .oot_pivot_threshold = T(1e30),
                                          .layout              = Layout};
    using Log            = tdls::TiledLUppSolverStatic<T, N, lc>;
    using Phy            = tdls::TiledLUppSolverStatic<T, N, physical_of(lc)>;
    using Dyn            = tdls::TiledLUppSolverDynamic<T, physical_of(lc)>;
    constexpr bool tiles = tile_size < N;
    T A0[N * N]          = {};
    T Fl[N * N]          = {};
    T Fp[N * N]          = {};
    T Fd[N * N]          = {};
    T B[2 * N]           = {};
    T xl[N]              = {};
    T xp[N]              = {};
    T xd[N]              = {};
    T Xl[2 * N]          = {};
    T Xp[2 * N]          = {};
    T Xd[2 * N]          = {};
    int pl[N];
    int pp[N];
    int pd[N];
    unsigned s = seed;
    for (int e = 0; e < N * N; ++e) {
        const T a = static_cast<T>(lcg(s));
        // the matrix the solvers see, row-major, for the backward error
        A0[Layout == tdls::MatrixLayout::ColMajor ? (e % N) * N + e / N : e] = a;
        Fl[e] = Fp[e] = Fd[e] = a;
    }
    for (int e = 0; e < 2 * N; ++e)
        B[e] = Xl[e] = Xp[e] = Xd[e] = static_cast<T>(lcg(s));
    if (!Log::template solve<true, true, true>(Fl, 1, pl, 1, B, xl, 1)) return false;
    if (!Phy::template solve<true, true, true>(Fp, 1, pp, 1, B, xp, 1)) return false;
    if (!Dyn::solve(N, Fd, 1, pd, 1, B, xd, 1)) return false;
    Log::template substitute_inplace_multirhs<2, true, true, true>(Fl, 1, pl, 1, Xl, 1, N);
    Phy::template substitute_inplace_multirhs<2, true, true, true>(Fp, 1, pp, 1, Xp, 1, N);
    Dyn::substitute_inplace_multirhs(N, 2, Fd, 1, pd, 1, Xd, 1, N);

    // The interchanges stay inside the matrix; composed, they give the
    // logical permutation.
    int q[N]       = {};
    bool exchanged = N == 1;
    for (int i = 0; i < N; ++i)
        q[i] = i;
    for (int j = 0; j < N; ++j) {
        const int r = pp[j];
        if (r < j || r >= N || pd[j] != r) return false;
        const int t = q[j];
        q[j]        = q[r];
        q[r]        = t;
        exchanged   = exchanged || r != j;
    }
    for (int i = 0; i < N; ++i) {
        if (q[i] != pl[i]) return false;
        // row i of the stored physical factors, row pl[i] of the logical
        for (int j = 0; j < N; ++j)
            if (Fp[i * N + j] != Fl[pl[i] * N + j] || Fd[i * N + j] != Fp[i * N + j]) return false;
    }
    for (int i = 0; i < N; ++i)
        if (xd[i] != xp[i] || (tiles && xp[i] != xl[i])) return false;
    for (int e = 0; e < 2 * N; ++e)
        if (Xd[e] != Xp[e] || (tiles && Xp[e] != Xl[e])) return false;
    return exchanged && backward_error<T, N>(A0, xp, B) <= tolerance &&
           backward_error<T, N>(A0, Xp + N, B + N) <= tolerance;
}

/// \brief Certificate: a singular matrix under the physical row
/// interchanges, on both solvers. Column zero of the stored matrix is
/// zero and the pivot arrays start uninitialized: after the false
/// verdict, every entry is read, so that one the solver left unwritten
/// fails the compilation. Each holds a row of the matrix at or below its
/// own.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \tparam zero      zero column of the stored matrix
/// \param[in] seed generator seed
/// \return true when both solvers report the singularity and leave a
///         valid pivot array, the same for both
template<typename T, int N, int tile_size, tdls::Schedule Schedule, int zero>
constexpr bool physical_singular_certificate(const unsigned seed) {
    constexpr tdls::TiledLUppConfig<T> pc{.tile_size       = tile_size,
                                          .schedule        = Schedule,
                                          .row_interchange = tdls::RowInterchange::Physical};
    using Phy   = tdls::TiledLUppSolverStatic<T, N, pc>;
    using Dyn   = tdls::TiledLUppSolverDynamic<T, pc>;
    T Fp[N * N] = {};
    T Fd[N * N] = {};
    int pp[N];
    int pd[N];
    unsigned s = seed;
    for (int e = 0; e < N * N; ++e)
        Fp[e] = Fd[e] = e % N == zero ? T(0) : static_cast<T>(lcg(s));
    if (Phy::template factorize<true, true>(Fp, 1, pp, 1)) return false;
    if (Dyn::factorize(N, Fd, 1, pd, 1)) return false;
    for (int j = 0; j < N; ++j)
        if (pp[j] < j || pp[j] >= N || pd[j] != pp[j]) return false;
    return true;
}

/// \brief Certificate: the two halves of solve_inplace, each under its own
/// configuration, on both solvers. The pivot arrays start uninitialized.
/// \tparam T      scalar type
/// \tparam N      system dimension
/// \tparam first  configuration of factorize_forward_inplace
/// \tparam second configuration of backward_inplace_multirhs, of the same
///         format and layout
/// \param[in] seed      generator seed
/// \param[in] tolerance backward-error bound
/// \return true when the solution is within the tolerance, the same on both
///         solvers, and that of solve_inplace when the two configurations
///         have the same tile size
template<typename T, int N, tdls::TiledLUppConfig<T> first, tdls::TiledLUppConfig<T> second>
constexpr bool two_halves_certificate(const unsigned seed, const double tolerance) {
    static_assert(tdls::same_factor_format(first, second) && first.layout == second.layout);
    T A0[N * N] = {};
    T As[N * N] = {};
    T Ad[N * N] = {};
    T Aw[N * N] = {};
    T b[N]      = {};
    T ys[N]     = {};
    T yd[N]     = {};
    T yw[N]     = {};
    int ps[N];
    int pd[N];
    int pw[N];
    unsigned s = seed;
    for (int e = 0; e < N * N; ++e) {
        As[e] = Ad[e] = Aw[e] = static_cast<T>(lcg(s));
        // the matrix the solvers see, row-major, for the backward error
        A0[first.layout == tdls::MatrixLayout::ColMajor ? (e % N) * N + e / N : e] = As[e];
    }
    for (int i = 0; i < N; ++i)
        b[i] = ys[i] = yd[i] = yw[i] = static_cast<T>(lcg(s));
    if (!tdls::TiledLUppSolverStatic<T, N, first>::template factorize_forward_inplace<true, true,
                                                                                      true>(
            As, 1, ps, 1, ys, 1))
        return false;
    tdls::TiledLUppSolverStatic<T, N, second>::template backward_inplace_multirhs<1, true, true,
                                                                                  true>(
        As, 1, ps, 1, ys, 1, 0);
    if (!tdls::TiledLUppSolverDynamic<T, first>::factorize_forward_inplace(N, Ad, 1, pd, 1, yd, 1))
        return false;
    tdls::TiledLUppSolverDynamic<T, second>::backward_inplace_multirhs(N, 1, Ad, 1, pd, 1, yd, 1,
                                                                       0);
    if (!tdls::TiledLUppSolverStatic<T, N, first>::template solve_inplace<true, true, true>(
            Aw, 1, pw, 1, yw, 1))
        return false;
    for (int e = 0; e < N * N; ++e)
        if (As[e] != Aw[e] || Ad[e] != Aw[e]) return false;
    for (int i = 0; i < N; ++i) {
        if (ps[i] != pw[i] || pd[i] != pw[i] || yd[i] != ys[i]) return false;
        if (first.tile_size == second.tile_size && ys[i] != yw[i]) return false;
    }
    return backward_error<T, N>(A0, ys, b) <= tolerance;
}

constexpr auto RightLooking = tdls::Schedule::RightLooking;
constexpr auto LeftLooking  = tdls::Schedule::LeftLooking;

// Divisible grids, both schedules.
static_assert(solve_internal_certificate<double, 4, 2, RightLooking>(101, 1e-9));
static_assert(solve_internal_certificate<double, 4, 2, LeftLooking>(102, 1e-9));
static_assert(solve_internal_certificate<double, 6, 3, RightLooking>(103, 1e-9));
// Trailing tiles.
static_assert(solve_internal_certificate<double, 5, 3, RightLooking>(104, 1e-9));
static_assert(solve_internal_certificate<double, 5, 3, LeftLooking>(105, 1e-9));
// tile_size = N, tile_size > N (single partial tile) and the scalar corner.
static_assert(solve_internal_certificate<double, 4, 4, RightLooking>(106, 1e-9));
static_assert(solve_internal_certificate<double, 3, 8, RightLooking>(107, 1e-9));
static_assert(solve_internal_certificate<double, 1, 1, RightLooking>(108, 1e-9));
// Float cell (tolerance calibrated as in the oracle suites).
static_assert(solve_internal_certificate<float, 4, 2, RightLooking>(109, 1e-2));
// External residency on a strided arena.
static_assert(solve_external_certificate<double, 5, 3, RightLooking>(110, 1e-9));
// Out-of-tile recovery on every full-tile column.
static_assert(oot_certificate<double, 6, 3>(111, 1e-9));
// Entry-point equivalence and the tangent-operator path.
static_assert(fused_matches_solve_certificate<double, 5, 3, RightLooking>(112));
static_assert(canonical_certificate<double, 4, 2>(113, 1e-9));
// The no-pragma loop branches (unroll_loops = CompilerChoice), then the
// branches of the forbidding pragma (unroll_loops = Forbidden).
static_assert(no_unroll_certificate<double, 5, 3>(114, 1e-9));
static_assert(no_unroll_certificate<double, 5, 3, tdls::CodegenPolicy::Forbidden>(115, 1e-9));
// The two other copies of the solver body (inline_functions = Forced, then
// Forbidden).
static_assert(no_unroll_certificate<double, 5, 3, tdls::CodegenPolicy::Forced,
                                    tdls::CodegenPolicy::Forced>(116, 1e-9));
static_assert(no_unroll_certificate<double, 5, 3, tdls::CodegenPolicy::Forced,
                                    tdls::CodegenPolicy::Forbidden>(117, 1e-9));
// Singular verdict.
static_assert(singular_rejected_certificate<double, 4, 2>());
// The runtime TiledLUpp solver: divisible, trailing, tile_size > n, scalar corner.
static_assert(dynamic_solve_certificate<double, 6, 3>(120, 1e-9));
static_assert(dynamic_solve_certificate<double, 5, 3>(121, 1e-9));
static_assert(dynamic_solve_certificate<double, 3, 8>(122, 1e-9));
static_assert(dynamic_solve_certificate<double, 1, 1>(123, 1e-9));
// The static/dynamic bitwise bridge, at compile time.
static_assert(bridge_certificate<double, 5, 3>(124));
static_assert(bridge_certificate<double, 4, 2>(125));
// The column-major layout: the row-major factorization of the stored
// array (A^T), bitwise, and a solve of A x = b, both solvers.
static_assert(colmajor_certificate<double, 5, 3>(140, 1e-9));
static_assert(colmajor_certificate<double, 6, 3>(141, 1e-9));
static_assert(colmajor_certificate<double, 6, 3, tdls::Schedule::LeftLooking>(142, 1e-9));
// The multi right-hand-side blocks, on both solvers.
static_assert(multirhs_certificate<double, 5, 3, 2>(130));
static_assert(multirhs_certificate<double, 4, 2, 5>(131));
// Physical row interchanges: tiles (a divisible grid, a trailing tile, the
// column-major layout, float), then a single tile (tile_size = N and
// tile_size > N).
constexpr auto RowMajor = tdls::MatrixLayout::RowMajor;
constexpr auto ColMajor = tdls::MatrixLayout::ColMajor;
static_assert(physical_certificate<double, 6, 3, RightLooking, RowMajor>(150, 1e-9));
static_assert(physical_certificate<double, 5, 3, LeftLooking, RowMajor>(151, 1e-9));
static_assert(physical_certificate<double, 5, 2, RightLooking, ColMajor>(152, 1e-9));
static_assert(physical_certificate<float, 5, 2, LeftLooking, ColMajor>(153, 1e-2));
static_assert(physical_certificate<double, 4, 4, RightLooking, RowMajor>(154, 1e-9));
static_assert(physical_certificate<double, 3, 8, RightLooking, ColMajor>(155, 1e-9));
// Singular under the physical row interchanges: the verdict at the first
// column of a tile, inside a tile, and on a single tile.
static_assert(physical_singular_certificate<double, 6, 2, RightLooking, 4>(160));
static_assert(physical_singular_certificate<double, 6, 2, LeftLooking, 3>(161));
static_assert(physical_singular_certificate<double, 5, 3, RightLooking, 1>(162));
static_assert(physical_singular_certificate<double, 4, 4, RightLooking, 2>(163));
// runtime_indices = Indexed against Tested: tiles under both row
// interchanges and both schedules, then a single tile under both.
constexpr auto Logical  = tdls::RowInterchange::Logical;
constexpr auto Physical = tdls::RowInterchange::Physical;
static_assert(indexed_certificate<double, 6, 3, RightLooking, Logical>(170));
static_assert(indexed_certificate<double, 5, 2, LeftLooking, Physical>(171));
static_assert(indexed_certificate<double, 4, 4, RightLooking, Logical>(172));
static_assert(indexed_certificate<double, 4, 4, RightLooking, Physical>(174));
// The two searches of the whole column: a divisible grid, a trailing tile,
// both schedules. Under the left-looking one, tiles of 2 in a matrix of 7:
// the candidates replay up to two earlier tiles.
static_assert(search_certificate<double, 6, 3, RightLooking>(190, 1e-14));
static_assert(search_certificate<double, 7, 2, LeftLooking>(191, 1e-14));
static_assert(search_certificate<float, 5, 2, RightLooking>(192, 1e-6));

// The two halves of solve_inplace, in pairs: one configuration, two tile
// sizes, then the same under the physical row interchanges and the
// column-major layout, a single tile written and read in tiles. The three
// configurations cut in tiles take one value of pivot_search each.
constexpr auto InTile    = tdls::PivotSearchPolicy::InTile;
constexpr auto Immediate = tdls::PivotSearchPolicy::InColumnImmediate;
constexpr tdls::TiledLUppConfig<double> tiles_of_3{.tile_size = 3};
constexpr tdls::TiledLUppConfig<double> tiles_of_2{
    .tile_size = 2, .schedule = LeftLooking, .pivot_search = Immediate};
constexpr tdls::TiledLUppConfig<double> physical_of_2{
    .tile_size = 2, .row_interchange = Physical, .pivot_search = InTile, .layout = ColMajor};
constexpr tdls::TiledLUppConfig<double> physical_single_tile{
    .tile_size = 8, .row_interchange = Physical, .layout = ColMajor};
static_assert(two_halves_certificate<double, 5, tiles_of_3, tiles_of_3>(180, 1e-9));
static_assert(two_halves_certificate<double, 5, tiles_of_3, tiles_of_2>(181, 1e-9));
static_assert(two_halves_certificate<double, 5, tiles_of_2, tiles_of_2>(184, 1e-9));
static_assert(two_halves_certificate<double, 5, physical_of_2, physical_of_2>(182, 1e-9));
static_assert(two_halves_certificate<double, 5, physical_single_tile, physical_of_2>(183, 1e-9));

} // namespace

TDLS_TEST_CASE("tiledlupp/constexpr/certificates-also-hold-at-run-time") {
    TDLS_CHECK((solve_internal_certificate<double, 4, 2, RightLooking>(101, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 4, 2, LeftLooking>(102, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 6, 3, RightLooking>(103, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 5, 3, RightLooking>(104, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 5, 3, LeftLooking>(105, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 4, 4, RightLooking>(106, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 3, 8, RightLooking>(107, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<double, 1, 1, RightLooking>(108, 1e-9)));
    TDLS_CHECK((solve_internal_certificate<float, 4, 2, RightLooking>(109, 1e-2)));
    TDLS_CHECK((solve_external_certificate<double, 5, 3, RightLooking>(110, 1e-9)));
    TDLS_CHECK((oot_certificate<double, 6, 3>(111, 1e-9)));
    TDLS_CHECK((search_certificate<double, 6, 3, RightLooking>(190, 1e-14)));
    TDLS_CHECK((search_certificate<double, 7, 2, LeftLooking>(191, 1e-14)));
    TDLS_CHECK((search_certificate<float, 5, 2, RightLooking>(192, 1e-6)));
    TDLS_CHECK((fused_matches_solve_certificate<double, 5, 3, RightLooking>(112)));
    TDLS_CHECK((canonical_certificate<double, 4, 2>(113, 1e-9)));
    TDLS_CHECK((no_unroll_certificate<double, 5, 3>(114, 1e-9)));
    TDLS_CHECK((no_unroll_certificate<double, 5, 3, tdls::CodegenPolicy::Forbidden>(115, 1e-9)));
    TDLS_CHECK((no_unroll_certificate<double, 5, 3, tdls::CodegenPolicy::Forced,
                                      tdls::CodegenPolicy::Forced>(116, 1e-9)));
    TDLS_CHECK((no_unroll_certificate<double, 5, 3, tdls::CodegenPolicy::Forced,
                                      tdls::CodegenPolicy::Forbidden>(117, 1e-9)));
    TDLS_CHECK((singular_rejected_certificate<double, 4, 2>()));
    TDLS_CHECK((dynamic_solve_certificate<double, 6, 3>(120, 1e-9)));
    TDLS_CHECK((dynamic_solve_certificate<double, 5, 3>(121, 1e-9)));
    TDLS_CHECK((dynamic_solve_certificate<double, 3, 8>(122, 1e-9)));
    TDLS_CHECK((dynamic_solve_certificate<double, 1, 1>(123, 1e-9)));
    TDLS_CHECK((bridge_certificate<double, 5, 3>(124)));
    TDLS_CHECK((bridge_certificate<double, 4, 2>(125)));
    TDLS_CHECK((colmajor_certificate<double, 5, 3>(140, 1e-9)));
    TDLS_CHECK((colmajor_certificate<double, 6, 3>(141, 1e-9)));
    TDLS_CHECK((colmajor_certificate<double, 6, 3, tdls::Schedule::LeftLooking>(142, 1e-9)));
    TDLS_CHECK((multirhs_certificate<double, 5, 3, 2>(130)));
    TDLS_CHECK((multirhs_certificate<double, 4, 2, 5>(131)));
    TDLS_CHECK((physical_certificate<double, 6, 3, RightLooking, RowMajor>(150, 1e-9)));
    TDLS_CHECK((physical_certificate<double, 5, 3, LeftLooking, RowMajor>(151, 1e-9)));
    TDLS_CHECK((physical_certificate<double, 5, 2, RightLooking, ColMajor>(152, 1e-9)));
    TDLS_CHECK((physical_certificate<float, 5, 2, LeftLooking, ColMajor>(153, 1e-2)));
    TDLS_CHECK((physical_certificate<double, 4, 4, RightLooking, RowMajor>(154, 1e-9)));
    TDLS_CHECK((physical_certificate<double, 3, 8, RightLooking, ColMajor>(155, 1e-9)));
    TDLS_CHECK((physical_singular_certificate<double, 6, 2, RightLooking, 4>(160)));
    TDLS_CHECK((physical_singular_certificate<double, 6, 2, LeftLooking, 3>(161)));
    TDLS_CHECK((physical_singular_certificate<double, 5, 3, RightLooking, 1>(162)));
    TDLS_CHECK((physical_singular_certificate<double, 4, 4, RightLooking, 2>(163)));
    TDLS_CHECK((indexed_certificate<double, 6, 3, RightLooking, Logical>(170)));
    TDLS_CHECK((indexed_certificate<double, 5, 2, LeftLooking, Physical>(171)));
    TDLS_CHECK((indexed_certificate<double, 4, 4, RightLooking, Logical>(172)));
    TDLS_CHECK((indexed_certificate<double, 4, 4, RightLooking, Physical>(174)));
    TDLS_CHECK((two_halves_certificate<double, 5, tiles_of_3, tiles_of_3>(180, 1e-9)));
    TDLS_CHECK((two_halves_certificate<double, 5, tiles_of_3, tiles_of_2>(181, 1e-9)));
    TDLS_CHECK((two_halves_certificate<double, 5, tiles_of_2, tiles_of_2>(184, 1e-9)));
    TDLS_CHECK((two_halves_certificate<double, 5, physical_of_2, physical_of_2>(182, 1e-9)));
    TDLS_CHECK((two_halves_certificate<double, 5, physical_single_tile, physical_of_2>(183, 1e-9)));
}

TDLS_TEST_MAIN
