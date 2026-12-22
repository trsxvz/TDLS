/// \file
/// \brief Single-tile suite: the kernel of the compile-time solver, under
/// both row interchanges, against the run-time solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// A matrix that fits in one tile is eliminated by one kernel of the
/// compile-time solver, on caller-local arrays, under both row
/// interchanges: an operand in memory is loaded before and stored after,
/// and the row interchanges only decide what is stored. The suite locks
/// four things, bit for bit.
///
/// Every entry point, under every residency of the matrix, of the pivots
/// and of the right-hand sides (the operands in memory strided), leaves
/// what the run-time solver leaves: verdict, out-of-tile count, pivot
/// array, factors and solutions. The run-time solver eliminates the tile
/// in place with loops over a dimension known at run time, the rows
/// exchanged under the physical row interchanges and reached through the
/// permutation under the logical ones: another writing of the same
/// operations in the same order. The entry
/// points are solve, solve_inplace, solve_multirhs,
/// solve_inplace_multirhs, factorize alone and with its fused first
/// stage, and after factorize every substitution: substitute,
/// substitute_inplace, substitute_multirhs, substitute_inplace_multirhs,
/// substitute_canonical, substitute_canonical_multirhs, and
/// forward_inplace_multirhs then backward_inplace_multirhs. The solves of
/// several columns run in one pass and in passes of one and two columns.
///
/// The two row interchanges agree: same verdict, same count, same
/// solutions, the rows of the physical factors those of the logical ones
/// in the pivoted order, the physical interchanges composed into the
/// logical permutation.
///
/// A singular matrix of finite entries (a zero column, a null matrix, two
/// equal rows) gets the verdict of the run-time solver on every entry
/// point that factors, and a refused solve leaves what the run-time
/// solver leaves: count, pivot array, matrix and right-hand sides.
///
/// The kernel gives the values of the tiled elimination, which runs on no
/// single tile: the matrix is also solved as the leading tile of
/// diag(A, 1), one unknown more, cut in tiles of N. Verdict, count,
/// pivots, factors and solution are those of the kernel, under both row
/// interchanges, on plain, weak and dominant entries, on columns whose
/// largest entries tie, and on a pivot under the singularity floor.
///
/// The suite covers both layouts, both schedules, a relative pivot
/// threshold, tiles of the dimension and larger ones, float and double,
/// entries that make every pivot weak and rows that stay in place. Two
/// compile-time certificates solve one system whose rows are interchanged.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"

namespace {

/// \brief Columns of the solves with several right-hand sides.
constexpr int W = 3;

/// \brief Canonical columns of a system of N unknowns: the last ones.
/// \tparam N dimension
template<int N>
constexpr int canonical_columns = N < W ? N : W;

/// \brief Configuration of a case: one tile, logical row interchanges.
/// \tparam T scalar type
/// \param[in] tile_size tile size, at least the dimension
/// \param[in] schedule  schedule
/// \param[in] layout    layout of the stored matrix
/// \param[in] relative  relative pivot threshold
/// \return the configuration
template<typename T>
constexpr tdls::TiledLUppConfig<T> one_tile(const int tile_size, const tdls::Schedule schedule,
                                            const tdls::MatrixLayout layout,
                                            const double relative = 1.0) {
    return tdls::TiledLUppConfig<T>{.tile_size                = tile_size,
                                    .schedule                 = schedule,
                                    .relative_pivot_threshold = static_cast<T>(relative),
                                    .layout                   = layout};
}

/// \brief The same configuration under the physical row interchanges.
/// \tparam T scalar type
/// \param[in] config configuration
/// \return the configuration, its rows interchanged physically
template<typename T>
constexpr tdls::TiledLUppConfig<T> physical(tdls::TiledLUppConfig<T> config) {
    config.row_interchange = tdls::RowInterchange::Physical;
    return config;
}

/// \brief Element strides of the operands in memory: matrix, pivots,
/// right-hand sides. A caller-local operand is contiguous.
constexpr int matrix_stride = 2;
constexpr int pivot_stride  = 2;
constexpr int rhs_stride    = 3;

/// \brief Stride between two columns of right-hand sides in memory.
/// \tparam N dimension
template<int N>
constexpr std::size_t column_stride = static_cast<std::size_t>(rhs_stride) * N + 2;

/// \brief Entry points. The first five factor the matrix; the others run
/// after factorize, on its factors.
enum class Entry {
    solve,
    solve_inplace,
    solve_multirhs,
    solve_inplace_multirhs,
    factorize_fused, ///< factorize with the first stage of the substitution
    substitute,
    substitute_inplace,
    substitute_multirhs,
    substitute_inplace_multirhs,
    substitute_canonical,
    substitute_canonical_multirhs,
    two_stages ///< forward_inplace_multirhs then backward_inplace_multirhs
};

/// \brief Every entry point.
constexpr Entry entries[] = {Entry::solve,
                             Entry::solve_inplace,
                             Entry::solve_multirhs,
                             Entry::solve_inplace_multirhs,
                             Entry::factorize_fused,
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
           entry == Entry::factorize_fused || entry == Entry::substitute_inplace ||
           entry == Entry::substitute_inplace_multirhs || entry == Entry::two_stages;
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
/// \tparam pass_width      columns per pass of the solves with several
///         right-hand sides
/// \param[in] entry entry point
/// \param[in] A0    matrix
/// \param[in] b0    W right-hand sides, column after column
/// \return what the call leaves
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix, int pass_width>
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
        out.ok = Solver::template solve_multirhs<W, internal_rhs, internal_piv, internal_matrix,
                                                 pass_width>(A, sa, piv, sp, b, x, sr, sc, out.oot);
        break;
    case Entry::solve_inplace_multirhs:
        out.ok =
            Solver::template solve_inplace_multirhs<W, internal_rhs, internal_piv, internal_matrix,
                                                    pass_width>(A, sa, piv, sp, x, sr, sc, out.oot);
        break;
    case Entry::factorize_fused:
        out.ok =
            Solver::template factorize<internal_piv, internal_matrix, true, true, internal_rhs>(
                A, sa, piv, sp, out.oot, x, sr);
        break;
    default:
        out.ok = Solver::template factorize<internal_piv, internal_matrix>(A, sa, piv, sp, out.oot);
        break;
    }
    if (out.ok) {
        switch (entry) {
        case Entry::substitute:
            Solver::template substitute<internal_rhs, internal_piv, internal_matrix>(A, sa, piv, sp,
                                                                                     b, x, sr);
            break;
        case Entry::substitute_inplace:
            Solver::template substitute_inplace<internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, x, sr);
            break;
        case Entry::substitute_multirhs:
            Solver::template substitute_multirhs<W, internal_rhs, internal_piv, internal_matrix,
                                                 pass_width>(A, sa, piv, sp, b, x, sr, sc);
            break;
        case Entry::substitute_inplace_multirhs:
            Solver::template substitute_inplace_multirhs<W, internal_rhs, internal_piv,
                                                         internal_matrix, pass_width>(
                A, sa, piv, sp, x, sr, sc);
            break;
        case Entry::substitute_canonical:
            Solver::template substitute_canonical<internal_rhs, internal_piv, internal_matrix>(
                A, sa, piv, sp, N - 1, x, sr);
            break;
        case Entry::substitute_canonical_multirhs:
            Solver::template substitute_canonical_multirhs<WC, internal_rhs, internal_piv,
                                                           internal_matrix, pass_width>(
                A, sa, piv, sp, N - WC, x, sr, sc);
            break;
        case Entry::two_stages:
            Solver::template forward_inplace_multirhs<W, internal_rhs, internal_piv,
                                                      internal_matrix, pass_width>(A, sa, piv, sp,
                                                                                   x, sr, sc);
            Solver::template backward_inplace_multirhs<W, internal_rhs, internal_piv,
                                                       internal_matrix, pass_width>(A, sa, piv, sp,
                                                                                    x, sr, sc);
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
/// \tparam T          scalar type
/// \tparam N          dimension
/// \tparam Config     configuration
/// \tparam pass_width columns per pass of the solves with several
///         right-hand sides
/// \param[in] entry entry point
/// \param[in] A0    matrix
/// \param[in] b0    W right-hand sides, column after column
/// \return what the call leaves
template<typename T, int N, tdls::TiledLUppConfig<T> Config, int pass_width>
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
        out.ok = Solver::template solve_multirhs<pass_width>(N, W, A, 1, p, 1, b, x, 1, N, out.oot);
        break;
    case Entry::solve_inplace_multirhs:
        out.ok =
            Solver::template solve_inplace_multirhs<pass_width>(N, W, A, 1, p, 1, x, 1, N, out.oot);
        break;
    case Entry::factorize_fused:
        out.ok = Solver::template factorize<true, true>(N, A, 1, p, 1, out.oot, x, 1);
        break;
    default:
        out.ok = Solver::factorize(N, A, 1, p, 1, out.oot);
        break;
    }
    if (out.ok) {
        switch (entry) {
        case Entry::substitute:
            Solver::substitute(N, A, 1, p, 1, b, x, 1);
            break;
        case Entry::substitute_inplace:
            Solver::substitute_inplace(N, A, 1, p, 1, x, 1);
            break;
        case Entry::substitute_multirhs:
            Solver::template substitute_multirhs<pass_width>(N, W, A, 1, p, 1, b, x, 1, N);
            break;
        case Entry::substitute_inplace_multirhs:
            Solver::template substitute_inplace_multirhs<pass_width>(N, W, A, 1, p, 1, x, 1, N);
            break;
        case Entry::substitute_canonical:
            Solver::substitute_canonical(N, A, 1, p, 1, N - 1, x, 1);
            break;
        case Entry::substitute_canonical_multirhs:
            Solver::template substitute_canonical_multirhs<pass_width>(N, WC, A, 1, p, 1, N - WC, x,
                                                                       1, N);
            break;
        case Entry::two_stages:
            Solver::template forward_inplace_multirhs<pass_width>(N, W, A, 1, p, 1, x, 1, N);
            Solver::template backward_inplace_multirhs<pass_width>(N, W, A, 1, p, 1, x, 1, N);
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

/// \brief Checks that the two row interchanges agree on one call: the
/// count and the solutions, the rows of the physical factors those of
/// the logical ones in the pivoted order, the interchanges composed into
/// the permutation.
/// \tparam T scalar type
/// \tparam N dimension
/// \param[in] logical  outcome under the logical row interchanges
/// \param[in] physical outcome under the physical ones
/// \param[in] width    columns of the solution to compare
/// \return whether a row left its place
template<typename T, int N>
bool agree(const Outcome<T, N>& logical, const Outcome<T, N>& physical, const int width) {
    TDLS_CHECK(logical.oot == physical.oot);
    TDLS_CHECK_BITWISE(logical.x, physical.x, static_cast<std::size_t>(width) * N);
    int row[N];
    for (int i = 0; i < N; ++i)
        row[i] = i;
    for (int j = 0; j < N; ++j)
        std::swap(row[j], row[physical.piv[j]]);
    TDLS_CHECK_BITWISE(row, logical.piv, static_cast<std::size_t>(N));
    bool moved = false;
    for (int i = 0; i < N; ++i) {
        TDLS_CHECK_BITWISE(physical.A + i * N, logical.A + logical.piv[i] * N,
                           static_cast<std::size_t>(N));
        moved = moved || logical.piv[i] != i;
    }
    return moved;
}

/// \brief Runs every entry point on every system of a batch, under both
/// row interchanges and one residency: each call against the run-time
/// solver, then the two row interchanges against each other.
/// \tparam T               scalar type
/// \tparam N               dimension
/// \tparam Config          configuration (logical row interchanges)
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \tparam pass_width      columns per pass of the solves with several
///         right-hand sides
/// \param[in]  batch  systems
/// \param[out] moved  number of systems with a row out of its place
/// \return number of systems solved by every entry point
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix, int pass_width>
int compare(const tdls_tests::SystemBatch<T>& batch, int& moved) {
    static_assert(Config.row_interchange == tdls::RowInterchange::Logical && Config.tile_size >= N,
                  "the suite is about a single tile");
    constexpr auto Physical = physical(Config);
    int count               = 0;
    moved                   = 0;
    for (int s = 0; s < batch.count; ++s) {
        const T* const A0 = batch.matrix(s);
        T b[W * N];
        for (int c = 0; c < W; ++c)
            std::copy_n(batch.rhs((s + c) % batch.count), N, b + c * N);
        bool solved = true, row_moved = false;
        for (const Entry entry : entries) {
            const int width = columns<N>(entry);
            const auto logical =
                run_static<T, N, Config, internal_rhs, internal_piv, internal_matrix, pass_width>(
                    entry, A0, b);
            const auto swapped =
                run_static<T, N, Physical, internal_rhs, internal_piv, internal_matrix, pass_width>(
                    entry, A0, b);
            const bool ok_logical =
                same(logical, run_dynamic<T, N, Config, pass_width>(entry, A0, b), width);
            const bool ok_physical =
                same(swapped, run_dynamic<T, N, Physical, pass_width>(entry, A0, b), width);
            TDLS_CHECK(ok_logical == ok_physical);
            solved = solved && ok_logical && ok_physical;
            if (ok_logical && ok_physical) row_moved = agree(logical, swapped, width) || row_moved;
        }
        count += solved ? 1 : 0;
        moved += row_moved ? 1 : 0;
    }
    return count;
}

/// \brief Runs the comparison on three batches: plain entries, entries
/// small enough to make every pivot weak, rows that stay in place.
/// \tparam T               scalar type
/// \tparam N               dimension
/// \tparam Config          configuration (logical row interchanges)
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \tparam pass_width      columns per pass of the solves with several
///         right-hand sides
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix, int pass_width = 0>
void single_tile_case(const std::uint64_t seed) {
    constexpr int count = 40;
    const auto plain    = tdls_tests::make_batch<T>(N, count, seed, 0.5);
    const auto weak     = tdls_tests::make_batch<T>(N, count, seed + 1, 5e-10);
    auto dominant       = tdls_tests::make_batch<T>(N, count, seed + 2, 0.5);
    for (int s = 0; s < count; ++s)
        for (int i = 0; i < N; ++i)
            dominant.matrix(s)[i * N + i] += static_cast<T>(4 * N);
    int moved_plain = 0, moved_weak = 0, moved_dominant = 0;
    // Floors: every generated system is solved; rows leave their places in
    // the plain batch, or in the weak one under a relative pivot threshold,
    // which keeps most pivots of plain entries in place (a matrix of one
    // unknown has no row to move); they stay there in the dominant one.
    TDLS_CHECK((compare<T, N, Config, internal_rhs, internal_piv, internal_matrix, pass_width>(
                   plain, moved_plain)) == count);
    TDLS_CHECK((compare<T, N, Config, internal_rhs, internal_piv, internal_matrix, pass_width>(
                   weak, moved_weak)) == count);
    TDLS_CHECK((compare<T, N, Config, internal_rhs, internal_piv, internal_matrix, pass_width>(
                   dominant, moved_dominant)) == count);
    TDLS_CHECK(N == 1 || moved_plain + moved_weak >= count / 4);
    TDLS_CHECK(moved_dominant == 0);
}

/// \brief The eight residencies of one configuration, in one pass.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam Config configuration (logical row interchanges)
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config>
void every_residency(const std::uint64_t seed) {
    single_tile_case<T, N, Config, true, true, true>(seed);
    single_tile_case<T, N, Config, false, true, true>(seed + 10);
    single_tile_case<T, N, Config, true, false, true>(seed + 20);
    single_tile_case<T, N, Config, false, false, true>(seed + 30);
    single_tile_case<T, N, Config, true, true, false>(seed + 40);
    single_tile_case<T, N, Config, false, true, false>(seed + 50);
    single_tile_case<T, N, Config, true, false, false>(seed + 60);
    single_tile_case<T, N, Config, false, false, false>(seed + 70);
}

/// \brief Singular matrices of finite entries: a zero column and a null
/// matrix, refused by both solvers, and two equal rows, which rounding
/// may leave solvable. The verdict of the kernel is the one of the
/// run-time solver, under both row interchanges and on every entry point
/// that factors; what the two solvers leave agrees bit for bit, the solve
/// refused or not.
/// \tparam T               scalar type
/// \tparam N               dimension, at least 2
/// \tparam Config          configuration (logical row interchanges)
/// \tparam internal_rhs    residency of the right-hand sides
/// \tparam internal_piv    residency of the pivots
/// \tparam internal_matrix residency of the matrix
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config, bool internal_rhs, bool internal_piv,
         bool internal_matrix>
void singular_case(const std::uint64_t seed) {
    constexpr int count     = 60;
    constexpr auto Physical = physical(Config);
    auto batch              = tdls_tests::make_batch<T>(N, count, seed, 0.5);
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
              Entry::solve_inplace_multirhs, Entry::factorize_fused, Entry::substitute}) {
            const int width = columns<N>(entry);
            const auto logical =
                run_static<T, N, Config, internal_rhs, internal_piv, internal_matrix, 2>(
                    entry, batch.matrix(s), b);
            const auto swapped =
                run_static<T, N, Physical, internal_rhs, internal_piv, internal_matrix, 2>(
                    entry, batch.matrix(s), b);
            (void)same(logical, run_dynamic<T, N, Config, 2>(entry, batch.matrix(s), b), width);
            (void)same(swapped, run_dynamic<T, N, Physical, 2>(entry, batch.matrix(s), b), width);
            TDLS_CHECK(logical.ok == swapped.ok);
            if (s % 3 != 2) TDLS_CHECK(!logical.ok);
            refused += logical.ok ? 0 : 1;
        }
    }
    // Floor: the zero columns and the null matrices, on six entry points.
    TDLS_CHECK(refused >= 6 * 2 * (count / 3));
}

/// \brief Solves one system by the kernel and as the leading tile of
/// diag(A, 1), a matrix of N + 1 unknowns that the same configuration
/// cuts in tiles of N. The zeros around the tile add nothing to its rows:
/// the tiled elimination must leave there the verdict, the count, the
/// pivots, the factors and the solution of the kernel, bit for bit.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam Config configuration, its tile size N
/// \param[in] A0 matrix
/// \param[in] b0 right-hand side
/// \return whether the system was solved
template<typename T, int N, tdls::TiledLUppConfig<T> Config>
bool as_leading_tile(const T* const A0, const T* const b0) {
    static_assert(Config.tile_size == N, "the larger matrix must be cut in tiles of N");
    constexpr int M = N + 1;
    using Tiled     = tdls::TiledLUppSolverStatic<T, M, Config>;
    T columns_b[W * N]{};
    std::copy_n(b0, N, columns_b);
    const auto kernel = run_static<T, N, Config, true, true, true, 0>(Entry::solve, A0, columns_b);
    T A[M * M]{};
    T b[M]{};
    T x[M]{};
    int piv[M];
    std::fill_n(piv, M, N);
    for (int i = 0; i < N; ++i) {
        std::copy_n(A0 + i * N, N, A + i * M);
        b[i] = b0[i];
    }
    A[N * M + N]  = T(1);
    b[N]          = T(0.5);
    int oot       = -1;
    const bool ok = Tiled::template solve<true, true, true>(A, 1, piv, 1, b, x, 1, oot);
    TDLS_CHECK(ok == kernel.ok);
    if (!ok || !kernel.ok) return false;
    TDLS_CHECK(oot == kernel.oot);
    TDLS_CHECK_BITWISE(piv, kernel.piv, static_cast<std::size_t>(N));
    TDLS_CHECK(piv[N] == N);
    for (int i = 0; i < N; ++i)
        TDLS_CHECK_BITWISE(A + i * M, kernel.A + i * N, static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(x, kernel.x, static_cast<std::size_t>(N));
    return true;
}

/// \brief The kernel against the tiled elimination (as_leading_tile),
/// under both row interchanges, on five batches: plain entries, entries
/// that make every pivot weak, rows that stay in place, small integers
/// whose largest entries tie in a column, and matrices whose last pivot
/// sits under the singularity floor.
/// \tparam T      scalar type
/// \tparam N      dimension
/// \tparam Config configuration (logical row interchanges), its tile size N
/// \param[in] seed generator seed
template<typename T, int N, tdls::TiledLUppConfig<T> Config>
void tiled_case(const std::uint64_t seed) {
    constexpr int count     = 40;
    constexpr auto Physical = physical(Config);
    const auto plain        = tdls_tests::make_batch<T>(N, count, seed, 0.5);
    const auto weak         = tdls_tests::make_batch<T>(N, count, seed + 1, 5e-10);
    auto dominant           = tdls_tests::make_batch<T>(N, count, seed + 2, 0.5);
    auto ties               = tdls_tests::make_batch<T>(N, count, seed + 3, 0.5);
    auto floored            = tdls_tests::make_batch<T>(N, count, seed + 4, 0.5);
    int tied                = 0;
    for (int s = 0; s < count; ++s) {
        for (int i = 0; i < N; ++i)
            dominant.matrix(s)[i * N + i] += static_cast<T>(4 * N);
        // Entries of magnitude 1 or 2: the largest of a column is rarely alone.
        T* const E = ties.matrix(s);
        for (int k = 0; k < N * N; ++k)
            E[k] = (E[k] < T(0) ? T(-1) : T(1)) * (E[k] * E[k] < T(0.0625) ? T(1) : T(2));
        T largest   = T(0);
        int holders = 0;
        for (int i = 0; i < N; ++i) {
            const T a = E[i * N] < T(0) ? -E[i * N] : E[i * N];
            holders   = a > largest ? 1 : holders + (a == largest ? 1 : 0);
            largest   = a > largest ? a : largest;
        }
        tied += holders > 1 ? 1 : 0;
        // The identity, its last entry half the smallest normal number.
        T* const F = floored.matrix(s);
        std::fill_n(F, N * N, T(0));
        for (int i = 0; i < N; ++i)
            F[i * N + i] = T(1);
        F[N * N - 1] = std::numeric_limits<T>::min() / T(2);
    }
    int solved_ties = 0;
    for (int s = 0; s < count; ++s) {
        for (const tdls_tests::SystemBatch<T>* const batch :
             {&plain, &weak, &std::as_const(dominant)}) {
            TDLS_CHECK((as_leading_tile<T, N, Config>(batch->matrix(s), batch->rhs(s))));
            TDLS_CHECK((as_leading_tile<T, N, Physical>(batch->matrix(s), batch->rhs(s))));
        }
        const bool logical = as_leading_tile<T, N, Config>(ties.matrix(s), ties.rhs(s));
        TDLS_CHECK((as_leading_tile<T, N, Physical>(ties.matrix(s), ties.rhs(s))) == logical);
        solved_ties += logical ? 1 : 0;
        TDLS_CHECK(!(as_leading_tile<T, N, Config>(floored.matrix(s), floored.rhs(s))));
        TDLS_CHECK(!(as_leading_tile<T, N, Physical>(floored.matrix(s), floored.rhs(s))));
    }
    // Floors: ties in the first column of a quarter of the matrices of
    // more than one unknown, and half of these matrices solved.
    TDLS_CHECK(N == 1 || tied >= count / 4);
    TDLS_CHECK(solved_ties >= count / 2);
}

/// \brief Compile-time certificate: a caller-local system whose first two
/// rows are interchanged, every division exact.
/// \tparam interchange row interchanges
/// \return whether the solve gave the exact solution and pivot array
template<tdls::RowInterchange interchange>
constexpr bool solved_at_compile_time() {
    constexpr auto base =
        one_tile<double>(4, tdls::Schedule::RightLooking, tdls::MatrixLayout::RowMajor);
    constexpr bool swaps = interchange == tdls::RowInterchange::Physical;
    using Solver         = tdls::TiledLUppSolverStatic<double, 3, swaps ? physical(base) : base>;
    double A[9]          = {0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 8.0};
    const double b[3]    = {2.0, 4.0, 8.0};
    double x[3]          = {};
    int piv[3]           = {};
    const bool ok        = Solver::template solve<true, true, true>(A, 1, piv, 1, b, x, 1);
    // Rows 0 and 1 exchanged: the permutation (1, 0, 2), or the
    // interchanges (1, 1, 2).
    return ok && x[0] == 1.0 && x[1] == 1.0 && x[2] == 1.0 && piv[0] == 1 &&
           piv[1] == (swaps ? 1 : 0) && piv[2] == 2;
}
static_assert(solved_at_compile_time<tdls::RowInterchange::Logical>());
static_assert(solved_at_compile_time<tdls::RowInterchange::Physical>());

using tdls::MatrixLayout;
using tdls::Schedule;

} // namespace

TDLS_TEST_CASE("tiledlupp/single_tile/double/N=4,tile_size=4,RL,row-major") {
    constexpr auto config = one_tile<double>(4, Schedule::RightLooking, MatrixLayout::RowMajor);
    every_residency<double, 4, config>(170100);
}
TDLS_TEST_CASE("tiledlupp/single_tile/double/N=4,tile_size=4,LL,col-major") {
    constexpr auto config = one_tile<double>(4, Schedule::LeftLooking, MatrixLayout::ColMajor);
    every_residency<double, 4, config>(170200);
}
TDLS_TEST_CASE("tiledlupp/single_tile/double/N=5,tile_size=5,passes") {
    constexpr auto rows = one_tile<double>(5, Schedule::RightLooking, MatrixLayout::RowMajor);
    constexpr auto cols = one_tile<double>(5, Schedule::RightLooking, MatrixLayout::ColMajor);
    single_tile_case<double, 5, rows, true, true, true, 1>(170300);
    single_tile_case<double, 5, rows, false, false, false, 1>(170310);
    single_tile_case<double, 5, rows, true, true, true, 2>(170320);
    single_tile_case<double, 5, rows, false, false, false, 2>(170330);
    single_tile_case<double, 5, cols, true, false, true, 1>(170340);
    single_tile_case<double, 5, cols, false, true, false, 2>(170350);
}
TDLS_TEST_CASE("tiledlupp/single_tile/double/N=6,tile_size=6,RL,col-major,relative") {
    constexpr auto config =
        one_tile<double>(6, Schedule::RightLooking, MatrixLayout::ColMajor, 0.01);
    single_tile_case<double, 6, config, true, true, true>(170400);
    single_tile_case<double, 6, config, false, false, false>(170410);
    single_tile_case<double, 6, config, false, true, true, 2>(170420);
}
TDLS_TEST_CASE("tiledlupp/single_tile/double/N=3,tile_size=6,LL,row-major,relative") {
    constexpr auto config =
        one_tile<double>(6, Schedule::LeftLooking, MatrixLayout::RowMajor, 0.01);
    single_tile_case<double, 3, config, true, true, true>(170500);
    single_tile_case<double, 3, config, false, false, false>(170510);
    single_tile_case<double, 3, config, true, false, false, 1>(170520);
}
TDLS_TEST_CASE("tiledlupp/single_tile/double/N=8,tile_size=8,RL,row-major") {
    constexpr auto config = one_tile<double>(8, Schedule::RightLooking, MatrixLayout::RowMajor);
    single_tile_case<double, 8, config, true, true, true>(170600);
    single_tile_case<double, 8, config, false, false, false, 2>(170610);
}
TDLS_TEST_CASE("tiledlupp/single_tile/float/N=5,tile_size=8,RL,row-major") {
    constexpr auto config = one_tile<float>(8, Schedule::RightLooking, MatrixLayout::RowMajor);
    single_tile_case<float, 5, config, true, true, true>(170700);
    single_tile_case<float, 5, config, false, false, false, 2>(170710);
}
TDLS_TEST_CASE("tiledlupp/single_tile/float/N=2,tile_size=2,LL,col-major") {
    constexpr auto config = one_tile<float>(2, Schedule::LeftLooking, MatrixLayout::ColMajor);
    single_tile_case<float, 2, config, true, true, true>(170800);
    single_tile_case<float, 2, config, false, false, false, 1>(170810);
}
TDLS_TEST_CASE("tiledlupp/single_tile/double/N=1,tile_size=1") {
    constexpr auto config = one_tile<double>(1, Schedule::RightLooking, MatrixLayout::RowMajor);
    single_tile_case<double, 1, config, true, true, true>(170900);
    single_tile_case<double, 1, config, false, false, false>(170910);
}
TDLS_TEST_CASE("tiledlupp/single_tile/singular") {
    constexpr auto rows = one_tile<double>(4, Schedule::RightLooking, MatrixLayout::RowMajor);
    singular_case<double, 4, rows, true, true, true>(171000);
    singular_case<double, 4, rows, false, false, false>(171010);
    singular_case<double, 5,
                  one_tile<double>(6, Schedule::LeftLooking, MatrixLayout::ColMajor, 0.01), true,
                  false, false>(171020);
    singular_case<float, 3, one_tile<float>(3, Schedule::RightLooking, MatrixLayout::ColMajor),
                  false, true, true>(171030);
}
TDLS_TEST_CASE("tiledlupp/single_tile/tiled") {
    tiled_case<double, 4, one_tile<double>(4, Schedule::RightLooking, MatrixLayout::RowMajor)>(
        171100);
    tiled_case<double, 4, one_tile<double>(4, Schedule::LeftLooking, MatrixLayout::ColMajor)>(
        171110);
    tiled_case<double, 6,
               one_tile<double>(6, Schedule::RightLooking, MatrixLayout::ColMajor, 0.01)>(171120);
    tiled_case<double, 5, one_tile<double>(5, Schedule::LeftLooking, MatrixLayout::RowMajor, 0.01)>(
        171130);
    tiled_case<float, 3, one_tile<float>(3, Schedule::RightLooking, MatrixLayout::ColMajor)>(
        171140);
    tiled_case<float, 2, one_tile<float>(2, Schedule::LeftLooking, MatrixLayout::RowMajor)>(171150);
    tiled_case<double, 1, one_tile<double>(1, Schedule::RightLooking, MatrixLayout::RowMajor)>(
        171160);
}

TDLS_TEST_MAIN
