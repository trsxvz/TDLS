#ifndef TDLS_TESTS_SOLVERS_ENTRY_RUNNER_HPP
#define TDLS_TESTS_SOLVERS_ENTRY_RUNNER_HPP



/// \file
/// \brief Shared plumbing of the suites that compare whole entry points.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Calls one entry point of the compile-time TiledLUpp solver on a copy of
/// a system, under one residency of the matrix, of the pivots and of the
/// right-hand sides (the operands in memory strided), and the same entry
/// point of the run-time solver. Both calls return what they leave in
/// contiguous storage: verdict, out-of-tile count, pivot array, factors
/// and solutions, compared bit for bit.



#include <algorithm>
#include <cmath>
#include <cstddef>

#include <tdls/tdls.hpp>

#include "harness.hpp"



namespace tdls_tests {



/// \brief Columns of the solves with several right-hand sides.
inline constexpr int W = 3;

/// \brief Canonical columns of a system of N unknowns: the last ones.
/// \tparam N dimension
template<int N>
inline constexpr int canonical_columns = N < W ? N : W;

/// \brief Element strides of the operands in memory: matrix, pivots,
/// right-hand sides. A caller-local operand is contiguous.
inline constexpr int matrix_stride = 2;
inline constexpr int pivot_stride  = 2;
inline constexpr int rhs_stride    = 3;

/// \brief Stride between two columns of right-hand sides in memory.
/// \tparam N dimension
template<int N>
inline constexpr std::size_t column_stride = static_cast<std::size_t>(rhs_stride) * N + 2;

/// \brief The same configuration under another pass width.
/// \tparam T scalar type
/// \param[in] config     configuration
/// \param[in] pass_width columns per pass of the solves with several
///            right-hand sides
/// \return the configuration under this width
template<typename T>
constexpr tdls::TiledLUppConfig<T> in_passes(tdls::TiledLUppConfig<T> config,
                                             const int pass_width) {
    config.pass_width = pass_width;
    return config;
}

/// \brief Entry points. The first six factor the matrix; the others run
/// after factorize, on its factors.
enum class Entry {
    solve,
    solve_inplace,
    solve_multirhs,
    solve_inplace_multirhs,
    factorize_forward_inplace,
    two_halves, ///< factorize_forward_inplace then backward_inplace_multirhs
    substitute,
    substitute_inplace,
    substitute_multirhs,
    substitute_inplace_multirhs,
    substitute_canonical,
    substitute_canonical_multirhs,
    two_stages ///< forward_inplace_multirhs then backward_inplace_multirhs
};

/// \brief Every entry point.
inline constexpr Entry entries[] = {Entry::solve,
                                    Entry::solve_inplace,
                                    Entry::solve_multirhs,
                                    Entry::solve_inplace_multirhs,
                                    Entry::factorize_forward_inplace,
                                    Entry::two_halves,
                                    Entry::substitute,
                                    Entry::substitute_inplace,
                                    Entry::substitute_multirhs,
                                    Entry::substitute_inplace_multirhs,
                                    Entry::substitute_canonical,
                                    Entry::substitute_canonical_multirhs,
                                    Entry::two_stages};

/// \brief Whether an entry point reads its right-hand sides from the
/// solution array.
/// \param[in] entry entry point
/// \return true for the entry points that solve in place
constexpr bool in_place(const Entry entry) {
    return entry == Entry::solve_inplace || entry == Entry::solve_inplace_multirhs ||
           entry == Entry::factorize_forward_inplace || entry == Entry::two_halves ||
           entry == Entry::substitute_inplace || entry == Entry::substitute_inplace_multirhs ||
           entry == Entry::two_stages;
}

/// \brief Columns that an entry point writes.
/// \tparam N dimension
/// \param[in] entry entry point
/// \return the number of columns of its solution
template<int N>
constexpr int columns(const Entry entry) {
    switch (entry) {
    case Entry::solve_multirhs:
    case Entry::solve_inplace_multirhs:
    case Entry::substitute_multirhs:
    case Entry::substitute_inplace_multirhs:
    case Entry::two_stages:
        return W;
    case Entry::substitute_canonical_multirhs:
        return canonical_columns<N>;
    default:
        return 1;
    }
}

/// \brief What one call leaves.
/// \tparam T scalar type
/// \tparam N dimension
template<typename T, int N>
struct Outcome {
    bool ok = false; ///< verdict
    int oot = -1;    ///< out-of-tile count
    int piv[N]{};    ///< pivot array
    T A[N * N]{};    ///< factors
    T x[W * N]{};    ///< solutions
};

/// \brief Calls one entry point of the compile-time solver on a copy of a
/// system. A caller-local operand is contiguous, an operand in memory
/// strided. The solution array starts from the right-hand sides on the
/// entry points that solve in place, from zeros on the others.
/// \tparam T               scalar type
/// \tparam N               dimension
/// \tparam Config          configuration
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \tparam despite_refusal whether the substitutions also run on the
///         factors of a refused matrix, as ArrowheadLUpp runs them
/// \param[in] entry entry point
/// \param[in] A0    matrix
/// \param[in] b0    W right-hand sides, column after column
/// \return what the call leaves
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix, bool despite_refusal = false>
Outcome<T, N> run_static(const Entry entry, const T* const A0, const T* const b0) {
    using Solver             = tdls::TiledLUppSolverStatic<T, N, Config>;
    constexpr int sa         = internal_matrix ? 1 : matrix_stride;
    constexpr int sp         = internal_piv ? 1 : pivot_stride;
    constexpr int sr         = internal_rhs ? 1 : rhs_stride;
    constexpr std::size_t sc = internal_rhs ? static_cast<std::size_t>(N) : column_stride<N>;
    constexpr int WC         = canonical_columns<N>;
    T A[N * N * matrix_stride]{};
    int piv[N * pivot_stride];
    // Every pivot entry starts from the last row: a valid index, wrong
    // wherever the solver would fail to write it.
    std::fill_n(piv, N * pivot_stride, N - 1);
    T b[W * column_stride<N>]{};
    T x[W * column_stride<N>]{};
    for (int k = 0; k < N * N; ++k)
        A[k * sa] = A0[k];
    for (int c = 0; c < W; ++c)
        for (int i = 0; i < N; ++i) {
            b[c * sc + i * sr] = b0[c * N + i];
            if (in_place(entry)) x[c * sc + i * sr] = b0[c * N + i];
        }
    Outcome<T, N> out;
    switch (entry) {
    case Entry::solve:
        out.ok = Solver::template solve<internal_rhs, internal_piv, internal_matrix>(
            A, sa, piv, sp, b, x, sr, out.oot);
        break;
    case Entry::solve_inplace:
        out.ok = Solver::template solve_inplace<internal_rhs, internal_piv, internal_matrix>(
            A, sa, piv, sp, x, sr, out.oot);
        break;
    case Entry::solve_multirhs:
        out.ok = Solver::template solve_multirhs<W, internal_rhs, internal_piv, internal_matrix>(
            A, sa, piv, sp, b, x, sr, sc, out.oot);
        break;
    case Entry::solve_inplace_multirhs:
        out.ok =
            Solver::template solve_inplace_multirhs<W, internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, x, sr, sc, out.oot);
        break;
    case Entry::factorize_forward_inplace:
    case Entry::two_halves:
        out.ok =
            Solver::template factorize_forward_inplace<internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, x, sr, out.oot);
        break;
    default:
        out.ok = Solver::template factorize<internal_piv, internal_matrix>(A, sa, piv, sp, out.oot);
        break;
    }
    if (out.ok || despite_refusal) {
        switch (entry) {
        case Entry::two_halves:
            Solver::template backward_inplace_multirhs<1, internal_rhs, internal_piv,
                                                       internal_matrix>(A, sa, piv, sp, x, sr, sc);
            break;
        case Entry::substitute:
            Solver::template substitute<internal_rhs, internal_piv, internal_matrix>(A, sa, piv, sp,
                                                                                     b, x, sr);
            break;
        case Entry::substitute_inplace:
            Solver::template substitute_inplace<internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, x, sr);
            break;
        case Entry::substitute_multirhs:
            Solver::template substitute_multirhs<W, internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, b, x, sr, sc);
            break;
        case Entry::substitute_inplace_multirhs:
            Solver::template substitute_inplace_multirhs<W, internal_rhs, internal_piv,
                                                         internal_matrix>(A, sa, piv, sp, x, sr,
                                                                          sc);
            break;
        case Entry::substitute_canonical:
            Solver::template substitute_canonical<internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, N - 1, x, sr);
            break;
        case Entry::substitute_canonical_multirhs:
            Solver::template substitute_canonical_multirhs<WC, internal_rhs, internal_piv,
                                                           internal_matrix>(A, sa, piv, sp, N - WC,
                                                                            x, sr, sc);
            break;
        case Entry::two_stages:
            Solver::template forward_inplace_multirhs<W, internal_rhs, internal_piv,
                                                      internal_matrix>(A, sa, piv, sp, x, sr, sc);
            Solver::template backward_inplace_multirhs<W, internal_rhs, internal_piv,
                                                       internal_matrix>(A, sa, piv, sp, x, sr, sc);
            break;
        default:
            break;
        }
    }
    for (int k = 0; k < N * N; ++k)
        out.A[k] = A[k * sa];
    for (int i = 0; i < N; ++i)
        out.piv[i] = piv[i * sp];
    for (int c = 0; c < W; ++c)
        for (int i = 0; i < N; ++i)
            out.x[c * N + i] = x[c * sc + i * sr];
    return out;
}

/// \brief Calls the same entry point of the run-time solver, every
/// operand contiguous.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam Config configuration
/// \param[in] entry entry point
/// \param[in] A0    matrix
/// \param[in] b0    W right-hand sides, column after column
/// \return what the call leaves
template<typename T, int N, tdls::TiledLUppConfig<T> Config>
Outcome<T, N> run_dynamic(const Entry entry, const T* const A0, const T* const b0) {
    using Solver     = tdls::TiledLUppSolverDynamic<T, Config>;
    constexpr int WC = canonical_columns<N>;
    Outcome<T, N> out;
    T b[W * N];
    std::fill_n(out.piv, N, N - 1); // as in run_static
    std::copy_n(A0, N * N, out.A);
    std::copy_n(b0, W * N, b);
    if (in_place(entry)) std::copy_n(b0, W * N, out.x);
    T* const A   = out.A;
    int* const p = out.piv;
    T* const x   = out.x;
    switch (entry) {
    case Entry::solve:
        out.ok = Solver::solve(N, A, 1, p, 1, b, x, 1, out.oot);
        break;
    case Entry::solve_inplace:
        out.ok = Solver::solve_inplace(N, A, 1, p, 1, x, 1, out.oot);
        break;
    case Entry::solve_multirhs:
        out.ok = Solver::solve_multirhs(N, W, A, 1, p, 1, b, x, 1, N, out.oot);
        break;
    case Entry::solve_inplace_multirhs:
        out.ok = Solver::solve_inplace_multirhs(N, W, A, 1, p, 1, x, 1, N, out.oot);
        break;
    case Entry::factorize_forward_inplace:
    case Entry::two_halves:
        out.ok = Solver::factorize_forward_inplace(N, A, 1, p, 1, x, 1, out.oot);
        break;
    default:
        out.ok = Solver::factorize(N, A, 1, p, 1, out.oot);
        break;
    }
    if (out.ok) {
        switch (entry) {
        case Entry::two_halves:
            Solver::backward_inplace_multirhs(N, 1, A, 1, p, 1, x, 1, N);
            break;
        case Entry::substitute:
            Solver::substitute(N, A, 1, p, 1, b, x, 1);
            break;
        case Entry::substitute_inplace:
            Solver::substitute_inplace(N, A, 1, p, 1, x, 1);
            break;
        case Entry::substitute_multirhs:
            Solver::substitute_multirhs(N, W, A, 1, p, 1, b, x, 1, N);
            break;
        case Entry::substitute_inplace_multirhs:
            Solver::substitute_inplace_multirhs(N, W, A, 1, p, 1, x, 1, N);
            break;
        case Entry::substitute_canonical:
            Solver::substitute_canonical(N, A, 1, p, 1, N - 1, x, 1);
            break;
        case Entry::substitute_canonical_multirhs:
            Solver::substitute_canonical_multirhs(N, WC, A, 1, p, 1, N - WC, x, 1, N);
            break;
        case Entry::two_stages:
            Solver::forward_inplace_multirhs(N, W, A, 1, p, 1, x, 1, N);
            Solver::backward_inplace_multirhs(N, W, A, 1, p, 1, x, 1, N);
            break;
        default:
            break;
        }
    }
    return out;
}

/// \brief Checks that the two solvers left the same bits, after a
/// refused solve too.
/// \tparam T scalar type
/// \tparam N dimension
/// \param[in] kernel  outcome of the compile-time solver
/// \param[in] runtime outcome of the run-time solver
/// \param[in] width   columns of the solution to compare
/// \return whether both calls solved the system
template<typename T, int N>
bool same(const Outcome<T, N>& kernel, const Outcome<T, N>& runtime, const int width) {
    TDLS_CHECK(kernel.ok == runtime.ok);
    TDLS_CHECK(kernel.oot == runtime.oot);
    TDLS_CHECK_BITWISE(kernel.piv, runtime.piv, static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(kernel.A, runtime.A, static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(kernel.x, runtime.x, static_cast<std::size_t>(width) * N);
    return kernel.ok && runtime.ok;
}

/// \brief Checks that two calls left the same values, a NaN standing for
/// any NaN: the factors of a refused matrix may hold some, whose sign and
/// payload no compiler promises.
/// \tparam T scalar type
/// \tparam N dimension
/// \param[in] first  outcome of a call
/// \param[in] second outcome of the other call
/// \param[in] width  columns of the solution to compare
template<typename T, int N>
void same_values(const Outcome<T, N>& first, const Outcome<T, N>& second, const int width) {
    TDLS_CHECK(first.ok == second.ok);
    TDLS_CHECK(first.oot == second.oot);
    TDLS_CHECK_BITWISE(first.piv, second.piv, static_cast<std::size_t>(N));
    const auto same_value = [](const T a, const T b) {
        return (a != a && b != b) || (a == b && std::signbit(a) == std::signbit(b));
    };
    int different = 0;
    for (int k = 0; k < N * N; ++k)
        different += same_value(first.A[k], second.A[k]) ? 0 : 1;
    for (int k = 0; k < width * N; ++k)
        different += same_value(first.x[k], second.x[k]) ? 0 : 1;
    TDLS_CHECK(different == 0);
}


} // namespace tdls_tests



#endif // TDLS_TESTS_SOLVERS_ENTRY_RUNNER_HPP
