/// \file
/// \brief Bridge suite of the multi right-hand-side blocks.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The _multirhs entry points document one property: per-column
/// results match the same columns solved one by one, bitwise, whatever
/// TiledLUppConfig::pass_width. The suite checks it on identical inputs for
/// both solvers: substitute_multirhs against nrhs separate substitute
/// calls (the baseline, itself anchored by the oracle suites), the
/// pass_width cuttings against the single pass, the in-place twins
/// against the two-buffer forms, the two stages forward_inplace_multirhs
/// then backward_inplace_multirhs against the in-place block, the
/// canonical block against single canonical columns, the solve_multirhs /
/// solve_inplace_multirhs wrappers against their split forms, the
/// diagnostics-free overloads against the counting ones, and the
/// runtime solver against the compile-time one on the same systems.
/// Internal and external residencies are both exercised on the
/// compile-time solver. The column-major cells run the same checks
/// through the transposed passes (U^T then L^T sweeps, then x = P^T w),
/// one of them without unroll pragmas.

#include <cstdint>
#include <vector>

#include <tdls/tdls.hpp>

#include "entry_runner.hpp"
#include "generators.hpp"
#include "harness.hpp"

namespace {

/// \brief Runs every block equivalence on one reproducible batch.
/// \tparam T         scalar type
/// \tparam N         system dimension
/// \tparam tile_size tile size
/// \tparam Schedule  elimination schedule
/// \tparam nrhs      number of right-hand-side columns per block
/// \tparam Layout    matrix layout
/// \tparam unroll    value of the unroll_loops knob
/// \tparam Search    pivot_search
/// \param[in] count number of systems
/// \param[in] bound half-width of the entry distribution
/// \param[in] seed  generator seed
template<typename T, int N, int tile_size, tdls::Schedule Schedule, int nrhs,
         tdls::MatrixLayout Layout      = tdls::MatrixLayout::RowMajor,
         tdls::CodegenPolicy unroll     = tdls::CodegenPolicy::Forced,
         tdls::PivotSearchPolicy Search = tdls::PivotSearchPolicy::InColumnDeferred>
void multirhs_case(const int count, const double bound, const std::uint64_t seed) {
    constexpr auto config = tdls::TiledLUppConfig<T>{.tile_size    = tile_size,
                                                     .schedule     = Schedule,
                                                     .pivot_search = Search,
                                                     .unroll_loops = unroll,
                                                     .layout       = Layout};
    using Static          = tdls::TiledLUppSolverStatic<T, N, config>;
    using Dynamic         = tdls::TiledLUppSolverDynamic<T, config>;
    // The same solvers, the substitutions in passes of 2 columns. Their
    // outputs start from zeros, so that a column left unwritten shows.
    constexpr auto cut = tdls_tests::in_passes(config, 2);
    using StaticCut    = tdls::TiledLUppSolverStatic<T, N, cut>;
    using DynamicCut   = tdls::TiledLUppSolverDynamic<T, cut>;
    // The results are the same under every width. The constants show the
    // value that the solvers hold, no test shows that an entry point reads
    // it.
    static_assert(StaticCut::pass_width == 2 && DynamicCut::pass_width == 2);
    static_assert(StaticCut::template pass_width_for<3> == 2);

    const auto batch = tdls_tests::make_batch<T>(N, count, seed, bound);
    tdls_tests::UniformGenerator extra(seed + 1, bound);

    std::vector<T> A_split(N * N), A_other(N * N);
    int solved = 0;
    for (int s = 0; s < count; ++s) {
        const T* A0 = batch.matrix(s);

        // nrhs right-hand-side columns: the batch one plus generated ones,
        // stored column after column (the internal block convention).
        T B[nrhs * N];
        for (int i = 0; i < N; ++i)
            B[i] = batch.rhs(s)[i];
        for (int e = N; e < nrhs * N; ++e)
            B[e] = static_cast<T>(extra.next());

        // Baseline: factorize once, nrhs separate single-column
        // substitutes.
        std::copy(A0, A0 + N * N, A_split.begin());
        int piv_split[N], oot_split = 0;
        const bool ok =
            Static::template factorize<true, false>(A_split.data(), 1, piv_split, 1, oot_split);
        if (!ok) continue;
        ++solved;
        T X_ref[nrhs * N];
        for (int w = 0; w < nrhs; ++w)
            Static::template substitute<true, true, false>(A_split.data(), 1, piv_split, 1,
                                                           B + w * N, X_ref + w * N, 1);

        // substitute_multirhs, internal residency.
        {
            T X[nrhs * N];
            Static::template substitute_multirhs<nrhs, true, true, false>(A_split.data(), 1,
                                                                          piv_split, 1, B, X, 1, 0);
            TDLS_CHECK_BITWISE(X_ref, X, static_cast<std::size_t>(nrhs) * N);

            // The pass cutting must not change a single bit: passes of 2
            // columns (plus a remainder when nrhs is odd) land on the
            // same solutions.
            T Xc[nrhs * N] = {};
            StaticCut::template substitute_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, B, Xc, 1, 0);
            TDLS_CHECK_BITWISE(X_ref, Xc, static_cast<std::size_t>(nrhs) * N);

            T Yc[nrhs * N];
            for (int e = 0; e < nrhs * N; ++e)
                Yc[e] = B[e];
            StaticCut::template substitute_inplace_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, Yc, 1, 0);
            TDLS_CHECK_BITWISE(X_ref, Yc, static_cast<std::size_t>(nrhs) * N);
        }

        // The canonical block: NC consecutive canonical columns solved
        // together must match NC single canonical columns bitwise, in
        // one pass and under a pass cutting, on both solvers (the
        // runtime one reads the factorization the compile-time one
        // produced, identical by the static-dynamic bridge).
        {
            constexpr int NC = nrhs < N ? nrhs : N;
            T Xc_ref[NC * N];
            for (int w = 0; w < NC; ++w)
                Static::template substitute_canonical<true, true, false>(
                    A_split.data(), 1, piv_split, 1, w, Xc_ref + w * N, 1);
            T Xc[NC * N];
            Static::template substitute_canonical_multirhs<NC, true, true, false>(
                A_split.data(), 1, piv_split, 1, 0, Xc, 1, 0);
            TDLS_CHECK_BITWISE(Xc_ref, Xc, static_cast<std::size_t>(NC) * N);
            T Xcc[NC * N] = {};
            StaticCut::template substitute_canonical_multirhs<NC, true, true, false>(
                A_split.data(), 1, piv_split, 1, 0, Xcc, 1, 0);
            TDLS_CHECK_BITWISE(Xc_ref, Xcc, static_cast<std::size_t>(NC) * N);
            T Xd[NC * N];
            Dynamic::substitute_canonical_multirhs(N, NC, A_split.data(), 1, piv_split, 1, 0, Xd, 1,
                                                   N);
            TDLS_CHECK_BITWISE(Xc_ref, Xd, static_cast<std::size_t>(NC) * N);
            T Xdc[NC * N] = {};
            DynamicCut::substitute_canonical_multirhs(N, NC, A_split.data(), 1, piv_split, 1, 0,
                                                      Xdc, 1, N);
            TDLS_CHECK_BITWISE(Xc_ref, Xdc, static_cast<std::size_t>(NC) * N);
        }

        // substitute_multirhs, external residency, interleaved columns
        // (element stride nrhs, column stride 1).
        {
            std::vector<T> Bx(static_cast<std::size_t>(nrhs) * N), Xx(Bx.size());
            for (int w = 0; w < nrhs; ++w)
                for (int i = 0; i < N; ++i)
                    Bx[static_cast<std::size_t>(i) * nrhs + w] = B[w * N + i];
            Static::template substitute_multirhs<nrhs, false, true, false>(
                A_split.data(), 1, piv_split, 1, Bx.data(), Xx.data(), nrhs, 1);
            for (int w = 0; w < nrhs; ++w)
                for (int i = 0; i < N; ++i)
                    TDLS_CHECK_BITWISE(&X_ref[w * N + i],
                                       &Xx[static_cast<std::size_t>(i) * nrhs + w], 1);
        }

        // substitute_inplace_multirhs must reproduce the two-buffer block.
        {
            T Y[nrhs * N];
            for (int e = 0; e < nrhs * N; ++e)
                Y[e] = B[e];
            Static::template substitute_inplace_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, Y, 1, 0);
            TDLS_CHECK_BITWISE(X_ref, Y, static_cast<std::size_t>(nrhs) * N);
        }

        // The two stages, forward_inplace_multirhs then
        // backward_inplace_multirhs, must reproduce the block bitwise, in
        // one pass and under a pass cutting, internal and external
        // residency, on both solvers.
        {
            T Y[nrhs * N], Yc[nrhs * N], Yd[nrhs * N], Ydc[nrhs * N];
            for (int e = 0; e < nrhs * N; ++e)
                Y[e] = Yc[e] = Yd[e] = Ydc[e] = B[e];
            Static::template forward_inplace_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, Y, 1, 0);
            Static::template backward_inplace_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, Y, 1, 0);
            TDLS_CHECK_BITWISE(X_ref, Y, static_cast<std::size_t>(nrhs) * N);
            StaticCut::template forward_inplace_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, Yc, 1, 0);
            StaticCut::template backward_inplace_multirhs<nrhs, true, true, false>(
                A_split.data(), 1, piv_split, 1, Yc, 1, 0);
            TDLS_CHECK_BITWISE(X_ref, Yc, static_cast<std::size_t>(nrhs) * N);
            Dynamic::forward_inplace_multirhs(N, nrhs, A_split.data(), 1, piv_split, 1, Yd, 1, N);
            Dynamic::backward_inplace_multirhs(N, nrhs, A_split.data(), 1, piv_split, 1, Yd, 1, N);
            TDLS_CHECK_BITWISE(X_ref, Yd, static_cast<std::size_t>(nrhs) * N);
            DynamicCut::forward_inplace_multirhs(N, nrhs, A_split.data(), 1, piv_split, 1, Ydc, 1,
                                                 N);
            DynamicCut::backward_inplace_multirhs(N, nrhs, A_split.data(), 1, piv_split, 1, Ydc, 1,
                                                  N);
            TDLS_CHECK_BITWISE(X_ref, Ydc, static_cast<std::size_t>(nrhs) * N);

            // External residency, interleaved columns (element stride
            // nrhs, column stride 1).
            std::vector<T> Yx(static_cast<std::size_t>(nrhs) * N);
            for (int w = 0; w < nrhs; ++w)
                for (int i = 0; i < N; ++i)
                    Yx[static_cast<std::size_t>(i) * nrhs + w] = B[w * N + i];
            StaticCut::template forward_inplace_multirhs<nrhs, false, true, false>(
                A_split.data(), 1, piv_split, 1, Yx.data(), nrhs, 1);
            StaticCut::template backward_inplace_multirhs<nrhs, false, true, false>(
                A_split.data(), 1, piv_split, 1, Yx.data(), nrhs, 1);
            for (int w = 0; w < nrhs; ++w)
                for (int i = 0; i < N; ++i)
                    TDLS_CHECK_BITWISE(&X_ref[w * N + i],
                                       &Yx[static_cast<std::size_t>(i) * nrhs + w], 1);
        }

        // solve_multirhs and solve_inplace_multirhs must reproduce factorize +
        // their substitution, counting and diagnostics-free overloads
        // alike.
        {
            std::copy(A0, A0 + N * N, A_other.begin());
            int piv[N], oot = 0;
            T X[nrhs * N];
            const bool ok_solve = Static::template solve_multirhs<nrhs, true, true, false>(
                A_other.data(), 1, piv, 1, B, X, 1, 0, oot);
            TDLS_CHECK(ok_solve);
            TDLS_CHECK_BITWISE(A_split.data(), A_other.data(), static_cast<std::size_t>(N) * N);
            TDLS_CHECK_BITWISE(piv_split, piv, static_cast<std::size_t>(N));
            TDLS_CHECK_BITWISE(X_ref, X, static_cast<std::size_t>(nrhs) * N);
            TDLS_CHECK(oot_split == oot);

            std::copy(A0, A0 + N * N, A_other.begin());
            T Y[nrhs * N];
            for (int e = 0; e < nrhs * N; ++e)
                Y[e] = B[e];
            const bool ok_inpl = Static::template solve_inplace_multirhs<nrhs, true, true, false>(
                A_other.data(), 1, piv, 1, Y, 1, 0);
            TDLS_CHECK(ok_inpl);
            TDLS_CHECK_BITWISE(X_ref, Y, static_cast<std::size_t>(nrhs) * N);
        }

        // The runtime solver's multi-RHS entries must match the
        // compile-time solver's on the same systems (contiguous
        // storage, column stride N), including under a pass cutting.
        {
            std::copy(A0, A0 + N * N, A_other.begin());
            int piv[N], oot = 0;
            T X[nrhs * N];
            const bool ok_dyn =
                Dynamic::solve_multirhs(N, nrhs, A_other.data(), 1, piv, 1, B, X, 1, N, oot);
            T Xc[nrhs * N] = {};
            DynamicCut::substitute_multirhs(N, nrhs, A_other.data(), 1, piv, 1, B, Xc, 1, N);
            TDLS_CHECK_BITWISE(X_ref, Xc, static_cast<std::size_t>(nrhs) * N);
            TDLS_CHECK(ok_dyn);
            TDLS_CHECK_BITWISE(A_split.data(), A_other.data(), static_cast<std::size_t>(N) * N);
            TDLS_CHECK_BITWISE(piv_split, piv, static_cast<std::size_t>(N));
            TDLS_CHECK_BITWISE(X_ref, X, static_cast<std::size_t>(nrhs) * N);
            TDLS_CHECK(oot_split == oot);

            T Y[nrhs * N];
            for (int e = 0; e < nrhs * N; ++e)
                Y[e] = B[e];
            Dynamic::substitute_inplace_multirhs(N, nrhs, A_other.data(), 1, piv, 1, Y, 1, N);
            TDLS_CHECK_BITWISE(X_ref, Y, static_cast<std::size_t>(nrhs) * N);
            for (int e = 0; e < nrhs * N; ++e)
                Y[e] = B[e];
            DynamicCut::substitute_inplace_multirhs(N, nrhs, A_other.data(), 1, piv, 1, Y, 1, N);
            TDLS_CHECK_BITWISE(X_ref, Y, static_cast<std::size_t>(nrhs) * N);

            std::copy(A0, A0 + N * N, A_other.begin());
            for (int e = 0; e < nrhs * N; ++e)
                Y[e] = B[e];
            const bool ok_free =
                Dynamic::solve_inplace_multirhs(N, nrhs, A_other.data(), 1, piv, 1, Y, 1, N);
            TDLS_CHECK(ok_free);
            TDLS_CHECK_BITWISE(X_ref, Y, static_cast<std::size_t>(nrhs) * N);
        }
    }
    // Floor: the generator produces well-conditioned systems, so every
    // one must have been solved (a suite green on zero solved systems
    // would assert nothing).
    TDLS_CHECK(solved == count);
}

} // namespace

TDLS_TEST_CASE("tiledlupp/bridge/multirhs/double/N=12,tile_size=3,RL,nrhs=4,default") {
    multirhs_case<double, 12, 3, tdls::Schedule::RightLooking, 4>(100, 0.5, 240100);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/double/N=12,tile_size=3,RL,nrhs=4,stress") {
    multirhs_case<double, 12, 3, tdls::Schedule::RightLooking, 4, tdls::MatrixLayout::RowMajor,
                  tdls::CodegenPolicy::Forced, tdls::PivotSearchPolicy::InTile>(100, 5e-10, 240200);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/double/N=13,tile_size=6,LL,nrhs=5,default") {
    multirhs_case<double, 13, 6, tdls::Schedule::LeftLooking, 5>(100, 0.5, 240300);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/double/N=12,tile_size=3,RL,nrhs=1,collapse") {
    multirhs_case<double, 12, 3, tdls::Schedule::RightLooking, 1>(100, 0.5, 240400);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/double/N=5,tile_size=8,RL,nrhs=7,single-tile") {
    multirhs_case<double, 5, 8, tdls::Schedule::RightLooking, 7>(100, 0.5, 240500);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/float/N=12,tile_size=3,RL,nrhs=3,default") {
    multirhs_case<float, 12, 3, tdls::Schedule::RightLooking, 3>(100, 0.5, 240600);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/colmajor/double/N=12,tile_size=3,RL,nrhs=4,default") {
    multirhs_case<double, 12, 3, tdls::Schedule::RightLooking, 4, tdls::MatrixLayout::ColMajor>(
        100, 0.5, 240700);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/colmajor/double/N=13,tile_size=6,LL,nrhs=5,default") {
    multirhs_case<double, 13, 6, tdls::Schedule::LeftLooking, 5, tdls::MatrixLayout::ColMajor>(
        100, 0.5, 240800);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/colmajor/double/N=12,tile_size=3,RL,nrhs=1,collapse") {
    multirhs_case<double, 12, 3, tdls::Schedule::RightLooking, 1, tdls::MatrixLayout::ColMajor>(
        100, 0.5, 240900);
}
TDLS_TEST_CASE("tiledlupp/bridge/multirhs/colmajor/double/N=12,tile_size=3,RL,nrhs=4,no-unroll") {
    multirhs_case<double, 12, 3, tdls::Schedule::RightLooking, 4, tdls::MatrixLayout::ColMajor,
                  tdls::CodegenPolicy::CompilerChoice>(100, 0.5, 241000);
}

TDLS_TEST_MAIN
