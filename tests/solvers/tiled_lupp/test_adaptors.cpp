/// \file
/// \brief Suite of the generic dense adaptors.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The adaptors are designed for the TFEL math types and recognize them
/// structurally, without naming or including TFEL. The suite exercises the
/// three recognized data() shapes through minimal mock types (contiguous
/// object, strided view returning a (pointer, stride) pair, strided view
/// with a separate getStride()), checks the residency classification at
/// compile time, rejects a gather-like type, and requires every adaptor
/// call to reproduce the raw pointer API bitwise. An explicit
/// configuration value passed through the adaptors is bridged against
/// the raw API configured with the same value, on both solvers and under
/// both row interchanges. The counting overloads are bridged against the
/// raw out-of-tile counters, on both solvers too. The two halves of
/// solve_inplace are bridged against the raw ones, on both solvers, under
/// one configuration and under two of the same format, a strided column
/// included.

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <tdls/tdls.hpp>

#include "generators.hpp"
#include "harness.hpp"

namespace {

constexpr int N = 12;

/// \brief Indexing policy of the matrix mocks, row-major contiguous.
struct MockMatrixPolicy {
    using size_type            = int;
    static constexpr int arity = 2;
    constexpr int size(const int d) const {
        return d >= 0 ? N : N;
    }
    constexpr int getIndex(const int i, const int j) const {
        return i * N + j;
    }
};

/// \brief Indexing policy of the vector mocks, contiguous.
struct MockVectorPolicy {
    using size_type            = int;
    static constexpr int arity = 1;
    constexpr int size(const int) const {
        return N;
    }
    constexpr int getIndex(const int i) const {
        return i;
    }
};

/// \brief Contiguous matrix mock: data() returns a plain pointer.
struct MockMatrix {
    using indexing_policy = MockMatrixPolicy;
    double v[N * N];
    double* data() {
        return v;
    }
    const double* data() const {
        return v;
    }
};

/// \brief Contiguous vector mock.
struct MockVector {
    using indexing_policy = MockVectorPolicy;
    double v[N];
    double* data() {
        return v;
    }
    const double* data() const {
        return v;
    }
};

/// \brief Contiguous int vector mock, used as a dense pivot.
struct MockIntVector {
    using indexing_policy = MockVectorPolicy;
    int v[N];
    int* data() {
        return v;
    }
    const int* data() const {
        return v;
    }
};

/// \brief Strided matrix view mock: data() returns a (pointer, stride)
/// pair, the shape adopted by tfel::math::StridedView.
struct MockPairMatrixView {
    using indexing_policy = MockMatrixPolicy;
    double* pointer;
    std::size_t stride_value;
    std::pair<double*, std::size_t> data() const {
        return {pointer, stride_value};
    }
};

/// \brief Strided vector view mock: plain data() plus a separate
/// getStride().
struct MockGetStrideVectorView {
    using indexing_policy = MockVectorPolicy;
    double* pointer;
    int stride_value;
    double* data() const {
        return pointer;
    }
    int getStride() const {
        return stride_value;
    }
};

/// \brief Gather-like mock: one pointer per element and no data() at
/// all, hence outside the dense contract.
struct MockGatherView {
    using indexing_policy = MockMatrixPolicy;
    double* pointers[N * N];
};

//! \brief column count of the fixed-size right-hand-side blocks
constexpr int M = 5;

/// \brief Indexing policy of the fixed-size right-hand-side block mock:
/// N x M, row-major contiguous: the shape of a tmatrix<N, M>.
struct MockRhsMatrixPolicy {
    using size_type            = int;
    static constexpr int arity = 2;
    constexpr int size(const int d) const {
        return d == 0 ? N : M;
    }
    constexpr int getIndex(const int i, const int j) const {
        return i * M + j;
    }
};

/// \brief Fixed-size right-hand-side block mock, one system per column.
struct MockRhsMatrix {
    using indexing_policy = MockRhsMatrixPolicy;
    double v[N * M];
    double* data() {
        return v;
    }
    const double* data() const {
        return v;
    }
};

/// \brief Indexing policy of the runtime matrix mock: extents as data
/// members, zero by default: the shape of tfel::math::matrix.
struct MockRuntimeMatrixPolicy {
    using size_type            = std::size_t;
    static constexpr int arity = 2;
    std::size_t rows           = 0;
    std::size_t cols           = 0;
    constexpr std::size_t size(const int d) const {
        return d == 0 ? rows : cols;
    }
    constexpr std::size_t getIndex(const std::size_t i, const std::size_t j) const {
        return i * cols + j;
    }
};

/// \brief Indexing policy of the runtime vector mock.
struct MockRuntimeVectorPolicy {
    using size_type            = std::size_t;
    static constexpr int arity = 1;
    std::size_t len            = 0;
    constexpr std::size_t size(const int) const {
        return len;
    }
    constexpr std::size_t getIndex(const std::size_t i) const {
        return i;
    }
};

/// \brief Runtime-sized matrix mock: heap storage, policy instance.
struct MockRuntimeMatrix {
    using indexing_policy = MockRuntimeMatrixPolicy;
    std::vector<double> v;
    MockRuntimeMatrixPolicy policy;
    explicit MockRuntimeMatrix(const std::size_t n) : v(n * n), policy{n, n} {
    }
    MockRuntimeMatrix(const std::size_t r, const std::size_t c) : v(r * c), policy{r, c} {
    }
    double* data() {
        return v.data();
    }
    const double* data() const {
        return v.data();
    }
    MockRuntimeMatrixPolicy getIndexingPolicy() const {
        return policy;
    }
};

/// \brief Runtime-sized vector mock.
struct MockRuntimeVector {
    using indexing_policy = MockRuntimeVectorPolicy;
    std::vector<double> v;
    MockRuntimeVectorPolicy policy;
    explicit MockRuntimeVector(const std::size_t n) : v(n), policy{n} {
    }
    double* data() {
        return v.data();
    }
    const double* data() const {
        return v.data();
    }
    MockRuntimeVectorPolicy getIndexingPolicy() const {
        return policy;
    }
};

// Compile-time classification contract.
static_assert(!tdls::detail::is_dense_v<MockGatherView>);
static_assert(tdls::storage_traits<MockMatrix>::is_internal);
static_assert(tdls::storage_traits<MockVector>::is_internal);
static_assert(!tdls::storage_traits<MockPairMatrixView>::is_internal);
static_assert(!tdls::storage_traits<MockGetStrideVectorView>::is_internal);
static_assert(!tdls::storage_traits<MockMatrix>::has_runtime_extents);
static_assert(!tdls::storage_traits<MockVector>::has_runtime_extents);
static_assert(tdls::storage_traits<MockRuntimeMatrix>::has_runtime_extents);
static_assert(tdls::storage_traits<MockRuntimeVector>::has_runtime_extents);

// the default configuration, that of the adaptors without a configuration argument
using RawSolver = tdls::TiledLUppSolverStatic<double, N, tdls::TiledLUppConfig<double>{}>;

// the default configuration, the blocks of right-hand sides solved in passes
constexpr tdls::TiledLUppConfig<double> in_passes_of_2{.pass_width = 2};
constexpr tdls::TiledLUppConfig<double> in_passes_of_3{.pass_width = 3};

// The results are the same under every width: the solvers that the adaptors
// resolve show the value that they receive.
using ContextInPasses =
    tdls::detail::adaptor_context<MockMatrix,
                                  tdls::detail::checked_config<MockMatrix, in_passes_of_2>()>;
static_assert(ContextInPasses::solver::pass_width == 2);
static_assert(ContextInPasses::dynamic_solver::pass_width == 2);

/// \brief An explicit configuration value passed to the adaptors must
/// resolve the same solver as the raw API configured with the same value,
/// on both the fixed-size and the runtime paths. Under the physical row
/// interchanges, rows must be exchanged on both: without an exchange, the
/// factors and the pivots would be those of the logical ones.
/// \tparam config configuration
/// \param[in] seed generator seed
template<tdls::TiledLUppConfig<double> config>
void explicit_config_case(const std::uint64_t seed) {
    using RawTuned          = tdls::TiledLUppSolverStatic<double, N, config>;
    constexpr bool physical = config.row_interchange == tdls::RowInterchange::Physical;
    tdls_tests::UniformGenerator gen(seed, 0.5);
    int exchanged = 0;
    for (int repeat = 0; repeat < 50; ++repeat) {
        MockMatrix A;
        MockVector b, x;
        double A_raw[N * N], b_raw[N], x_raw[N];
        int piv[N], piv_raw[N];
        for (int e = 0; e < N * N; ++e)
            A.v[e] = A_raw[e] = gen.next();
        for (int i = 0; i < N; ++i)
            b.v[i] = b_raw[i] = gen.next();
        const bool ok = tdls::solve<config>(A, piv, b, x);
        const bool ok_raw =
            RawTuned::template solve<true, true, true>(A_raw, 1, piv_raw, 1, b_raw, x_raw, 1);
        TDLS_CHECK(ok == ok_raw);
        TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x.v, x_raw, static_cast<std::size_t>(N));
        for (int j = 0; j < N; ++j)
            exchanged += piv_raw[j] != j;
    }
    TDLS_CHECK(!physical || exchanged > 0);

    // The runtime path resolves the dynamic solver on the same value.
    using RawDynamicTuned = tdls::TiledLUppSolverDynamic<double, config>;
    const int n           = 12;
    MockRuntimeMatrix A(n);
    MockRuntimeVector b(n), x(n);
    std::vector<double> A_raw(static_cast<std::size_t>(n) * n), b_raw(n), x_raw(n);
    std::vector<int> piv(n), piv_raw(n);
    for (int e = 0; e < n * n; ++e)
        A.v[e] = A_raw[e] = gen.next();
    for (int i = 0; i < n; ++i)
        b.v[i] = b_raw[i] = gen.next();
    int* piv_p        = piv.data();
    const bool ok     = tdls::solve<config>(A, piv_p, b, x);
    const bool ok_raw = RawDynamicTuned::solve(n, A_raw.data(), 1, piv_raw.data(), 1, b_raw.data(),
                                               x_raw.data(), 1);
    TDLS_CHECK(ok == ok_raw);
    TDLS_CHECK_BITWISE(A.v.data(), A_raw.data(), static_cast<std::size_t>(n) * n);
    TDLS_CHECK_BITWISE(piv.data(), piv_raw.data(), static_cast<std::size_t>(n));
    TDLS_CHECK_BITWISE(x.v.data(), x_raw.data(), static_cast<std::size_t>(n));
    exchanged = 0;
    for (int j = 0; j < n; ++j)
        exchanged += piv_raw[j] != j;
    TDLS_CHECK(!physical || exchanged > 0);
}

/// \brief The two halves of solve_inplace through the adaptors, each
/// under its own configuration, must reproduce the raw calls bitwise on
/// both the fixed-size and the runtime paths: the verdict, the out-of-tile
/// count, the factors, the pivots, the column between the halves and the
/// solution. Under one configuration the solution is that of
/// solve_inplace.
/// \tparam first  configuration of the first half
/// \tparam second configuration of the second half
/// \param[in] seed generator seed
template<tdls::TiledLUppConfig<double> first, tdls::TiledLUppConfig<double> second>
void two_halves_case(const std::uint64_t seed) {
    static_assert(tdls::same_factor_format(first, second));
    using RawFirst         = tdls::TiledLUppSolverStatic<double, N, first>;
    using RawSecond        = tdls::TiledLUppSolverStatic<double, N, second>;
    using RawDynamicFirst  = tdls::TiledLUppSolverDynamic<double, first>;
    using RawDynamicSecond = tdls::TiledLUppSolverDynamic<double, second>;
    tdls_tests::UniformGenerator gen(seed, 0.5);
    for (int repeat = 0; repeat < 50; ++repeat) {
        MockMatrix A, A_whole;
        MockVector y, y_whole;
        MockRuntimeMatrix Ad(N);
        MockRuntimeVector yd(N);
        double A_raw[N * N], y_raw[N], Ad_raw[N * N], yd_raw[N];
        int piv[N], piv_whole[N], piv_raw[N], pivd[N], pivd_raw[N];
        for (int e = 0; e < N * N; ++e)
            A.v[e] = A_whole.v[e] = Ad.v[e] = A_raw[e] = Ad_raw[e] = gen.next();
        for (int i = 0; i < N; ++i)
            y.v[i] = y_whole.v[i] = yd.v[i] = y_raw[i] = yd_raw[i] = gen.next();

        int oot = -1, oot_raw = -1;
        TDLS_CHECK(tdls::factorize_forward_inplace<first>(A, piv, y, oot));
        TDLS_CHECK((RawFirst::template factorize_forward_inplace<true, true, true>(
            A_raw, 1, piv_raw, 1, y_raw, 1, oot_raw)));
        TDLS_CHECK(oot == oot_raw);
        TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(y.v, y_raw, static_cast<std::size_t>(N));
        tdls::backward_inplace_multirhs<second>(A, piv, y);
        RawSecond::template backward_inplace_multirhs<1, true, true, true>(A_raw, 1, piv_raw, 1,
                                                                           y_raw, 1, 0);
        TDLS_CHECK_BITWISE(y.v, y_raw, static_cast<std::size_t>(N));
        if constexpr (first.tile_size == second.tile_size) {
            TDLS_CHECK(tdls::solve_inplace<first>(A_whole, piv_whole, y_whole));
            TDLS_CHECK_BITWISE(y.v, y_whole.v, static_cast<std::size_t>(N));
        }

        // The runtime path, through the diagnostics-free overload.
        TDLS_CHECK(tdls::factorize_forward_inplace<first>(Ad, pivd, yd));
        TDLS_CHECK(
            RawDynamicFirst::factorize_forward_inplace(N, Ad_raw, 1, pivd_raw, 1, yd_raw, 1));
        TDLS_CHECK_BITWISE(Ad.v.data(), Ad_raw, static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(yd.v.data(), yd_raw, static_cast<std::size_t>(N));
        tdls::backward_inplace_multirhs<second>(Ad, pivd, yd);
        RawDynamicSecond::backward_inplace_multirhs(N, 1, Ad_raw, 1, pivd_raw, 1, yd_raw, 1, 0);
        TDLS_CHECK_BITWISE(yd.v.data(), yd_raw, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(yd.v.data(), y.v, static_cast<std::size_t>(N));
    }
}

} // namespace

TDLS_TEST_CASE("tiledlupp/adaptors/contiguous-mocks-reproduce-raw-internal") {
    tdls_tests::UniformGenerator gen(210100, 0.5);
    for (int repeat = 0; repeat < 100; ++repeat) {
        MockMatrix A;
        MockVector b, x;
        double A_raw[N * N], b_raw[N], x_raw[N];
        int piv[N], piv_raw[N];
        for (int e = 0; e < N * N; ++e)
            A.v[e] = A_raw[e] = gen.next();
        for (int i = 0; i < N; ++i)
            b.v[i] = b_raw[i] = gen.next();
        const bool ok = tdls::solve(A, piv, b, x);
        const bool ok_raw =
            RawSolver::solve<true, true, true>(A_raw, 1, piv_raw, 1, b_raw, x_raw, 1);
        TDLS_CHECK(ok == ok_raw);
        TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
        TDLS_CHECK_BITWISE(x.v, x_raw, static_cast<std::size_t>(N));
    }
}

TDLS_TEST_CASE("tiledlupp/adaptors/strided-mocks-reproduce-raw-external") {
    // Matrix through the pair shape, vectors through the getStride shape,
    // all mapped on one SoA batch.
    constexpr int count = 64;
    tdls_tests::UniformGenerator gen(210200, 0.5);
    std::vector<double> gA(static_cast<std::size_t>(N) * N * count);
    std::vector<double> gb(static_cast<std::size_t>(N) * count);
    std::vector<double> gx(static_cast<std::size_t>(N) * count, 0.0);
    for (auto& v : gA)
        v = gen.next();
    for (auto& v : gb)
        v = gen.next();
    std::vector<double> gA_raw(gA), gx_raw(static_cast<std::size_t>(N) * count, 0.0);

    for (int s = 0; s < count; ++s) {
        MockPairMatrixView A{gA.data() + s, static_cast<std::size_t>(count)};
        MockGetStrideVectorView b{gb.data() + s, count}, x{gx.data() + s, count};
        int piv[N], piv_raw[N];
        const bool ok = tdls::solve(A, piv, b, x);
        const bool ok_raw =
            RawSolver::factorize<true, false>(gA_raw.data() + s, count, piv_raw, 1) &&
            (RawSolver::substitute<false, true, false>(gA_raw.data() + s, count, piv_raw, 1,
                                                       gb.data() + s, gx_raw.data() + s, count),
             true);
        TDLS_CHECK(ok == ok_raw);
        TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
    }
    TDLS_CHECK_BITWISE(gA.data(), gA_raw.data(), gA.size());
    TDLS_CHECK_BITWISE(gx.data(), gx_raw.data(), gx.size());
}

TDLS_TEST_CASE("tiledlupp/adaptors/dense-int-pivot") {
    tdls_tests::UniformGenerator gen(210300, 0.5);
    MockMatrix A;
    double A_raw[N * N];
    MockIntVector piv;
    int piv_raw[N];
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_raw[e] = gen.next();
    const bool ok     = tdls::factorize(A, piv);
    const bool ok_raw = RawSolver::factorize<true, true>(A_raw, 1, piv_raw, 1);
    TDLS_CHECK(ok == ok_raw);
    TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(piv.v, piv_raw, static_cast<std::size_t>(N));
}

TDLS_TEST_CASE("tiledlupp/adaptors/runtime-sized-mocks-route-to-the-dynamic-solver") {
    // A runtime-sized matrix resolves TiledLUppSolverDynamic: every call
    // must reproduce the raw runtime API bitwise. The pivot mixes both
    // accepted shapes (raw int pointer, then dense int storage through
    // the same raw pointer path).
    using RawDynamic = tdls::TiledLUppSolverDynamic<double>;
    const int n      = 12;
    tdls_tests::UniformGenerator gen(210500, 0.5);
    for (int repeat = 0; repeat < 50; ++repeat) {
        MockRuntimeMatrix A(n);
        MockRuntimeVector b(n), x(n);
        std::vector<double> A_raw(static_cast<std::size_t>(n) * n), b_raw(n), x_raw(n);
        std::vector<int> piv(n), piv_raw(n);
        for (int e = 0; e < n * n; ++e)
            A.v[e] = A_raw[e] = gen.next();
        for (int i = 0; i < n; ++i)
            b.v[i] = b_raw[i] = gen.next();

        int* piv_p    = piv.data();
        const bool ok = tdls::solve(A, piv_p, b, x);
        const bool ok_raw =
            RawDynamic::solve(n, A_raw.data(), 1, piv_raw.data(), 1, b_raw.data(), x_raw.data(), 1);
        TDLS_CHECK(ok == ok_raw);
        TDLS_CHECK_BITWISE(A.v.data(), A_raw.data(), static_cast<std::size_t>(n) * n);
        TDLS_CHECK_BITWISE(piv.data(), piv_raw.data(), static_cast<std::size_t>(n));
        TDLS_CHECK_BITWISE(x.v.data(), x_raw.data(), static_cast<std::size_t>(n));

        // The factored matrix is reusable: canonical columns and the
        // in-place substitution must reproduce the raw calls too.
        MockRuntimeVector z(n);
        std::vector<double> z_raw(n);
        for (int c = 0; c < n; ++c) {
            tdls::substitute_canonical(A, piv_p, c, z);
            RawDynamic::substitute_canonical(n, A_raw.data(), 1, piv_raw.data(), 1, c, z_raw.data(),
                                             1);
            TDLS_CHECK_BITWISE(z.v.data(), z_raw.data(), static_cast<std::size_t>(n));
        }
        for (int i = 0; i < n; ++i) {
            z.v[i]   = b.v[i];
            z_raw[i] = b_raw[i];
        }
        tdls::substitute_inplace(A, piv_p, z);
        RawDynamic::substitute_inplace(n, A_raw.data(), 1, piv_raw.data(), 1, z_raw.data(), 1);
        TDLS_CHECK_BITWISE(z.v.data(), z_raw.data(), static_cast<std::size_t>(n));
    }

    // The fused path on fresh systems.
    MockRuntimeMatrix A2(n);
    MockRuntimeVector y2(n);
    std::vector<double> A2_raw(static_cast<std::size_t>(n) * n), y2_raw(n);
    std::vector<int> piv2(n), piv2_raw(n);
    for (int e = 0; e < n * n; ++e)
        A2.v[e] = A2_raw[e] = gen.next();
    for (int i = 0; i < n; ++i)
        y2.v[i] = y2_raw[i] = gen.next();
    int* piv2_p         = piv2.data();
    const bool ok_fused = tdls::solve_inplace(A2, piv2_p, y2);
    const bool ok_fused_raw =
        RawDynamic::solve_inplace(n, A2_raw.data(), 1, piv2_raw.data(), 1, y2_raw.data(), 1);
    TDLS_CHECK(ok_fused == ok_fused_raw);
    TDLS_CHECK_BITWISE(y2.v.data(), y2_raw.data(), static_cast<std::size_t>(n));
}

TDLS_TEST_CASE("tiledlupp/adaptors/matrix-rhs-routes-to-the-multirhs-entry-points") {
    // A matrix-like right-hand side (arity 2) is solved column by column
    // against one factorization, through the _multirhs raw entry points in
    // external addressing (row stride M, column stride 1 for the
    // row-major mocks). Every call must reproduce the raw block API
    // bitwise, whatever the pass width.
    tdls_tests::UniformGenerator gen(210600, 0.5);
    MockMatrix A;
    MockRhsMatrix B, X;
    double A_raw[N * N], X_raw[N * M];
    int piv[N], piv_raw[N];
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_raw[e] = gen.next();
    for (int e = 0; e < N * M; ++e)
        B.v[e] = gen.next();

    // One-call solve, all columns in one pass.
    TDLS_CHECK(tdls::solve(A, piv, B, X));
    TDLS_CHECK(
        (RawSolver::solve_multirhs<M, false, true, true>(A_raw, 1, piv_raw, 1, B.v, X_raw, M, 1)));
    TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(X.v, X_raw, static_cast<std::size_t>(N) * M);

    // Passes of 2 columns plus a remainder of 1 must land on the same
    // solutions bitwise (per-column arithmetic is identical).
    MockRhsMatrix Xw{};
    tdls::substitute<in_passes_of_2>(A, piv, B, Xw);
    TDLS_CHECK_BITWISE(Xw.v, X_raw, static_cast<std::size_t>(N) * M);

    // In-place block on the factored matrix.
    MockRhsMatrix Y;
    double Y_raw[N * M];
    for (int e = 0; e < N * M; ++e)
        Y.v[e] = Y_raw[e] = B.v[e];
    tdls::substitute_inplace(A, piv, Y);
    RawSolver::substitute_inplace_multirhs<M, false, true, true>(A_raw, 1, piv_raw, 1, Y_raw, M, 1);
    TDLS_CHECK_BITWISE(Y.v, Y_raw, static_cast<std::size_t>(N) * M);

    // One-call in-place solve on a fresh system, in passes of 3.
    MockMatrix A2;
    double A2_raw[N * N];
    for (int e = 0; e < N * N; ++e)
        A2.v[e] = A2_raw[e] = A.v[e] * 0.5 + 0.25;
    for (int e = 0; e < N * M; ++e)
        Y.v[e] = Y_raw[e] = B.v[e];
    using RawInPasses = tdls::TiledLUppSolverStatic<double, N, in_passes_of_3>;
    TDLS_CHECK((tdls::solve_inplace<in_passes_of_3>(A2, piv, Y)));
    TDLS_CHECK((RawInPasses::solve_inplace_multirhs<M, false, true, true>(A2_raw, 1, piv_raw, 1,
                                                                          Y_raw, M, 1)));
    TDLS_CHECK_BITWISE(Y.v, Y_raw, static_cast<std::size_t>(N) * M);

    // Canonical block on the factored matrix: M consecutive canonical
    // columns solved together.
    MockRhsMatrix Xc;
    double Xc_raw[N * M];
    tdls::substitute_canonical(A, piv, 3, Xc);
    RawSolver::substitute_canonical_multirhs<M, false, true, true>(A_raw, 1, piv_raw, 1, 3, Xc_raw,
                                                                   M, 1);
    TDLS_CHECK_BITWISE(Xc.v, Xc_raw, static_cast<std::size_t>(N) * M);

    // A pass cutting on the canonical block lands on the same values.
    MockRhsMatrix Xcc{};
    tdls::substitute_canonical<in_passes_of_2>(A, piv, 3, Xcc);
    TDLS_CHECK_BITWISE(Xcc.v, Xc_raw, static_cast<std::size_t>(N) * M);
}

TDLS_TEST_CASE("tiledlupp/adaptors/runtime-matrix-rhs-routes-to-the-dynamic-multirhs") {
    // Runtime-sized matrix right-hand sides: the column count is read on
    // the object and the dynamic _multirhs entry points are resolved. Every
    // call must reproduce the raw runtime block API bitwise.
    using RawDynamic = tdls::TiledLUppSolverDynamic<double>;
    const int n = 12, m = 5;
    tdls_tests::UniformGenerator gen(210700, 0.5);
    MockRuntimeMatrix A(n), B(n, m), X(n, m);
    std::vector<double> A_raw(static_cast<std::size_t>(n) * n),
        X_raw(static_cast<std::size_t>(n) * m);
    std::vector<int> piv(n), piv_raw(n);
    for (int e = 0; e < n * n; ++e)
        A.v[e] = A_raw[e] = gen.next();
    for (int e = 0; e < n * m; ++e)
        B.v[e] = gen.next();

    int* piv_p = piv.data();
    TDLS_CHECK(tdls::solve(A, piv_p, B, X));
    TDLS_CHECK(RawDynamic::solve_multirhs(n, m, A_raw.data(), 1, piv_raw.data(), 1, B.v.data(),
                                          X_raw.data(), m, 1));
    TDLS_CHECK_BITWISE(A.v.data(), A_raw.data(), static_cast<std::size_t>(n) * n);
    TDLS_CHECK_BITWISE(piv.data(), piv_raw.data(), static_cast<std::size_t>(n));
    TDLS_CHECK_BITWISE(X.v.data(), X_raw.data(), static_cast<std::size_t>(n) * m);

    // Passes of 2 columns on the runtime path.
    MockRuntimeMatrix Xw(n, m);
    tdls::substitute<in_passes_of_2>(A, piv_p, B, Xw);
    TDLS_CHECK_BITWISE(Xw.v.data(), X_raw.data(), static_cast<std::size_t>(n) * m);

    // In-place block on the factored matrix.
    MockRuntimeMatrix Y(n, m);
    std::vector<double> Y_raw(B.v);
    Y.v = B.v;
    tdls::substitute_inplace(A, piv_p, Y);
    RawDynamic::substitute_inplace_multirhs(n, m, A_raw.data(), 1, piv_raw.data(), 1, Y_raw.data(),
                                            m, 1);
    TDLS_CHECK_BITWISE(Y.v.data(), Y_raw.data(), static_cast<std::size_t>(n) * m);

    // Canonical block on a runtime-sized x: the column count is read on
    // the object, as for B above, and the dynamic canonical entry is
    // resolved with it.
    MockRuntimeMatrix Xc(n, m);
    std::vector<double> Xc_raw(static_cast<std::size_t>(n) * m);
    tdls::substitute_canonical(A, piv_p, 4, Xc);
    RawDynamic::substitute_canonical_multirhs(n, m, A_raw.data(), 1, piv_raw.data(), 1, 4,
                                              Xc_raw.data(), m, 1);
    TDLS_CHECK_BITWISE(Xc.v.data(), Xc_raw.data(), static_cast<std::size_t>(n) * m);

    // A fixed-size x is accepted on the runtime path too (its extents
    // are the caller's responsibility), with the column count read from
    // its policy.
    MockRhsMatrix Xf;
    tdls::substitute_canonical(A, piv_p, 4, Xf);
    TDLS_CHECK_BITWISE(Xf.v, Xc_raw.data(), static_cast<std::size_t>(n) * m);

    // A pass cutting on the runtime canonical block lands on the same
    // values.
    MockRuntimeMatrix Xcc(n, m);
    tdls::substitute_canonical<in_passes_of_2>(A, piv_p, 4, Xcc);
    TDLS_CHECK_BITWISE(Xcc.v.data(), Xc_raw.data(), static_cast<std::size_t>(n) * m);
}

TDLS_TEST_CASE("tiledlupp/adaptors/vector-rhs-ignores-the-pass-width") {
    // On a vector, every entry point must leave the bits of the default
    // configuration under a pass width.
    tdls_tests::UniformGenerator gen(211100, 0.5);
    MockMatrix A, A_ref;
    MockVector b, x, x_ref;
    int piv[N], piv_ref[N];
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_ref.v[e] = gen.next();
    for (int i = 0; i < N; ++i)
        b.v[i] = gen.next();

    TDLS_CHECK((tdls::solve<in_passes_of_2>(A, piv, b, x)));
    TDLS_CHECK(tdls::solve(A_ref, piv_ref, b, x_ref));
    TDLS_CHECK_BITWISE(A.v, A_ref.v, static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(piv, piv_ref, static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(x.v, x_ref.v, static_cast<std::size_t>(N));

    x = b;
    tdls::substitute<in_passes_of_2>(A, piv, b, x);
    TDLS_CHECK_BITWISE(x.v, x_ref.v, static_cast<std::size_t>(N));
    x = b;
    tdls::substitute_inplace<in_passes_of_2>(A, piv, x);
    TDLS_CHECK_BITWISE(x.v, x_ref.v, static_cast<std::size_t>(N));

    tdls::substitute_canonical<in_passes_of_2>(A, piv, 3, x);
    tdls::substitute_canonical(A_ref, piv_ref, 3, x_ref);
    TDLS_CHECK_BITWISE(x.v, x_ref.v, static_cast<std::size_t>(N));

    MockMatrix A_half;
    MockVector x_half;
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_ref.v[e] = A_half.v[e] = gen.next();
    x = x_ref = x_half = b;
    TDLS_CHECK((tdls::solve_inplace<in_passes_of_2>(A, piv, x)));
    TDLS_CHECK(tdls::solve_inplace(A_ref, piv_ref, x_ref));
    TDLS_CHECK_BITWISE(x.v, x_ref.v, static_cast<std::size_t>(N));
    TDLS_CHECK((tdls::factorize_forward_inplace<in_passes_of_2>(A_half, piv, x_half)));
    tdls::backward_inplace_multirhs<in_passes_of_2>(A_half, piv, x_half);
    TDLS_CHECK_BITWISE(x_half.v, x_ref.v, static_cast<std::size_t>(N));
}

TDLS_TEST_CASE("tiledlupp/adaptors/substitution-entry-points-reproduce-raw") {
    tdls_tests::UniformGenerator gen(210400, 0.5);
    MockMatrix A;
    MockVector b, x;
    double A_raw[N * N], b_raw[N], x_raw[N];
    int piv[N], piv_raw[N];
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_raw[e] = gen.next();
    for (int i = 0; i < N; ++i)
        b.v[i] = b_raw[i] = gen.next();

    TDLS_CHECK(tdls::factorize(A, piv));
    TDLS_CHECK((RawSolver::factorize<true, true>(A_raw, 1, piv_raw, 1)));

    tdls::substitute(A, piv, b, x);
    RawSolver::substitute<true, true, true>(A_raw, 1, piv_raw, 1, b_raw, x_raw, 1);
    TDLS_CHECK_BITWISE(x.v, x_raw, static_cast<std::size_t>(N));

    MockVector y;
    double y_raw[N];
    for (int i = 0; i < N; ++i) {
        y.v[i]   = b.v[i];
        y_raw[i] = b_raw[i];
    }
    tdls::substitute_inplace(A, piv, y);
    RawSolver::substitute_inplace<true, true, true>(A_raw, 1, piv_raw, 1, y_raw, 1);
    TDLS_CHECK_BITWISE(y.v, y_raw, static_cast<std::size_t>(N));

    for (int c = 0; c < N; ++c) {
        tdls::substitute_canonical(A, piv, c, x);
        RawSolver::substitute_canonical<true, true, true>(A_raw, 1, piv_raw, 1, c, x_raw, 1);
        TDLS_CHECK_BITWISE(x.v, x_raw, static_cast<std::size_t>(N));
    }

    MockMatrix A2;
    double A2_raw[N * N];
    for (int e = 0; e < N * N; ++e)
        A2.v[e] = A2_raw[e] = A.v[e] * 0.5 + 0.25;
    MockVector z;
    double z_raw[N];
    for (int i = 0; i < N; ++i) {
        z.v[i]   = b.v[i];
        z_raw[i] = b_raw[i];
    }
    const bool ok_fused = tdls::solve_inplace(A2, piv, z);
    const bool ok_fused_raw =
        RawSolver::solve_inplace<true, true, true>(A2_raw, 1, piv_raw, 1, z_raw, 1);
    TDLS_CHECK(ok_fused == ok_fused_raw);
    TDLS_CHECK_BITWISE(z.v, z_raw, static_cast<std::size_t>(N));
}

TDLS_TEST_CASE("tiledlupp/adaptors/oot-counter-reproduces-raw") {
    // Random entries: some pivots come from under their tile, so that the
    // counters carry real weight.
    tdls_tests::UniformGenerator gen(210900, 0.5);
    MockMatrix A;
    MockVector b, x;
    double A_raw[N * N], b_raw[N], x_raw[N];
    int piv[N], piv_raw[N];
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_raw[e] = gen.next();
    for (int i = 0; i < N; ++i)
        b.v[i] = b_raw[i] = gen.next();
    int oot = -1, oot_raw = -1;
    TDLS_CHECK(tdls::solve(A, piv, b, x, oot));
    TDLS_CHECK(
        (RawSolver::solve<true, true, true>(A_raw, 1, piv_raw, 1, b_raw, x_raw, 1, oot_raw)));
    TDLS_CHECK(oot == oot_raw);
    TDLS_CHECK(oot > 0);
    TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(x.v, x_raw, static_cast<std::size_t>(N));

    // Counting factorize on a fresh system.
    MockMatrix A2;
    double A2_raw[N * N];
    for (int e = 0; e < N * N; ++e)
        A2.v[e] = A2_raw[e] = gen.next();
    int oot2 = -1, oot2_raw = -1;
    TDLS_CHECK(tdls::factorize(A2, piv, oot2));
    TDLS_CHECK((RawSolver::factorize<true, true>(A2_raw, 1, piv_raw, 1, oot2_raw)));
    TDLS_CHECK(oot2 == oot2_raw);
    TDLS_CHECK_BITWISE(A2.v, A2_raw, static_cast<std::size_t>(N) * N);

    // Counting solve_inplace on a fresh system.
    MockMatrix A3;
    MockVector y;
    double A3_raw[N * N], y_raw[N];
    for (int e = 0; e < N * N; ++e)
        A3.v[e] = A3_raw[e] = gen.next();
    for (int i = 0; i < N; ++i)
        y.v[i] = y_raw[i] = gen.next();
    int oot3 = -1, oot3_raw = -1;
    TDLS_CHECK(tdls::solve_inplace(A3, piv, y, oot3));
    TDLS_CHECK(
        (RawSolver::solve_inplace<true, true, true>(A3_raw, 1, piv_raw, 1, y_raw, 1, oot3_raw)));
    TDLS_CHECK(oot3 == oot3_raw);
    TDLS_CHECK_BITWISE(y.v, y_raw, static_cast<std::size_t>(N));

    // The runtime path counts through the dynamic solver.
    using RawDynamic = tdls::TiledLUppSolverDynamic<double>;
    const int n      = 12;
    MockRuntimeMatrix Ad(n);
    MockRuntimeVector bd(n), xd(n);
    std::vector<double> Ad_raw(static_cast<std::size_t>(n) * n), bd_raw(n), xd_raw(n);
    std::vector<int> pivd(n), pivd_raw(n);
    for (int e = 0; e < n * n; ++e)
        Ad.v[e] = Ad_raw[e] = gen.next();
    for (int i = 0; i < n; ++i)
        bd.v[i] = bd_raw[i] = gen.next();
    int* pivd_p = pivd.data();
    int ootd = -1, ootd_raw = -1;
    TDLS_CHECK(tdls::solve(Ad, pivd_p, bd, xd, ootd));
    TDLS_CHECK(RawDynamic::solve(n, Ad_raw.data(), 1, pivd_raw.data(), 1, bd_raw.data(),
                                 xd_raw.data(), 1, ootd_raw));
    TDLS_CHECK(ootd == ootd_raw);
    TDLS_CHECK(ootd > 0);
    TDLS_CHECK_BITWISE(xd.v.data(), xd_raw.data(), static_cast<std::size_t>(n));
}

TDLS_TEST_CASE("tiledlupp/adaptors/explicit-config-value-reproduces-raw") {
    explicit_config_case<tdls::TiledLUppConfig<double>{
        .tile_size = 4, .schedule = tdls::Schedule::LeftLooking}>(210800);
}

TDLS_TEST_CASE("tiledlupp/adaptors/explicit-config-value-reproduces-raw/physical") {
    // The physical row interchanges, in tiles then on a single tile.
    explicit_config_case<tdls::TiledLUppConfig<double>{
        .tile_size = 4, .row_interchange = tdls::RowInterchange::Physical}>(210900);
    explicit_config_case<tdls::TiledLUppConfig<double>{
        .tile_size = 12, .row_interchange = tdls::RowInterchange::Physical}>(211000);
}

TDLS_TEST_CASE("tiledlupp/adaptors/explicit-config-value-reproduces-raw/every-entry-point") {
    // A block of right-hand sides through every entry point that takes one,
    // against the raw solver of the same configuration. The diagonal is
    // zero, so that rows are exchanged: the factors and the pivots are then
    // not those of the default configuration.
    constexpr tdls::TiledLUppConfig<double> config{
        .row_interchange = tdls::RowInterchange::Physical, .pass_width = 2};
    using RawTuned = tdls::TiledLUppSolverStatic<double, N, config>;
    tdls_tests::UniformGenerator gen(211200, 0.5);
    MockMatrix A0;
    MockRhsMatrix B;
    double A_raw[N * N], X_raw[N * M];
    int piv_raw[N], oot_raw = 0;
    for (int e = 0; e < N * N; ++e)
        A0.v[e] = A_raw[e] = e % (N + 1) == 0 ? 0.0 : gen.next();
    for (int e = 0; e < N * M; ++e)
        B.v[e] = gen.next();
    TDLS_CHECK((RawTuned::solve_multirhs<M, false, true, true>(A_raw, 1, piv_raw, 1, B.v, X_raw, M,
                                                               1, oot_raw)));
    int exchanged = 0;
    for (int j = 0; j < N; ++j)
        exchanged += piv_raw[j] != j;
    TDLS_CHECK(exchanged > 0);

    MockMatrix A;
    MockRhsMatrix X;
    int piv[N], oot = 0;
    const auto check_factors = [&] {
        TDLS_CHECK_BITWISE(A.v, A_raw, static_cast<std::size_t>(N) * N);
        TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
    };
    const auto check_solutions = [&] {
        TDLS_CHECK_BITWISE(X.v, X_raw, static_cast<std::size_t>(N) * M);
    };

    // The solves, without the count of out-of-tile searches then with it.
    A = A0;
    X = B;
    TDLS_CHECK((tdls::solve<config>(A, piv, B, X)));
    check_factors();
    check_solutions();
    A = A0;
    X = B;
    TDLS_CHECK((tdls::solve<config>(A, piv, B, X, oot)));
    check_factors();
    check_solutions();
    TDLS_CHECK(oot == oot_raw);
    A = A0;
    X = B;
    TDLS_CHECK((tdls::solve_inplace<config>(A, piv, X)));
    check_factors();
    check_solutions();
    A = A0;
    X = B;
    TDLS_CHECK((tdls::solve_inplace<config>(A, piv, X, oot)));
    check_factors();
    check_solutions();

    // The factorizations, then the substitutions on the factors.
    A = A0;
    TDLS_CHECK((tdls::factorize<config>(A, piv, oot)));
    check_factors();
    A = A0;
    TDLS_CHECK((tdls::factorize<config>(A, piv)));
    check_factors();
    X = B;
    tdls::substitute<config>(A, piv, B, X);
    check_solutions();
    X = B;
    tdls::substitute_inplace<config>(A, piv, X);
    check_solutions();
    X = B;
    tdls::substitute_canonical<config>(A, piv, 3, X);
    RawTuned::substitute_canonical_multirhs<M, false, true, true>(A_raw, 1, piv_raw, 1, 3, X_raw, M,
                                                                  1);
    check_solutions();
}

TDLS_TEST_CASE("tiledlupp/adaptors/two-halves-reproduce-raw") {
    constexpr auto tiles_of_4 = tdls::TiledLUppConfig<double>{.tile_size = 4};
    constexpr auto tiles_of_5 =
        tdls::TiledLUppConfig<double>{.tile_size = 5, .schedule = tdls::Schedule::LeftLooking};
    constexpr auto physical = tdls::TiledLUppConfig<double>{
        .tile_size = 4, .row_interchange = tdls::RowInterchange::Physical};
    constexpr auto physical_single_tile = tdls::TiledLUppConfig<double>{
        .tile_size = N, .row_interchange = tdls::RowInterchange::Physical};
    two_halves_case<tiles_of_4, tiles_of_4>(211300);
    two_halves_case<tiles_of_4, tiles_of_5>(211400);
    two_halves_case<physical, physical>(211500);
    two_halves_case<physical_single_tile, physical>(211600);
    constexpr auto in_tile = tdls::TiledLUppConfig<double>{
        .tile_size = 4, .pivot_search = tdls::PivotSearchPolicy::InTile};
    constexpr auto immediate = tdls::TiledLUppConfig<double>{
        .tile_size = 4, .pivot_search = tdls::PivotSearchPolicy::InColumnImmediate};
    two_halves_case<in_tile, immediate>(212100);
    two_halves_case<immediate, tiles_of_4>(212200);
}

TDLS_TEST_CASE("tiledlupp/adaptors/two-halves-default-config-and-strided") {
    // The default-configuration overloads, on strided views: both halves
    // reach the external residency of the default solver. The matrix and
    // the column have a stride each. Random entries: some pivots come from
    // under their tile.
    constexpr int stride = 3, y_stride = 2;
    tdls_tests::UniformGenerator gen(211700, 0.5);
    double A[N * N * stride]{}, y[N * y_stride]{}, A_raw[N * N * stride]{}, y_raw[N * y_stride]{};
    double A_free[N * N * stride]{}, y_free[N * y_stride]{};
    int piv[N], piv_raw[N], piv_free[N];
    for (int e = 0; e < N * N; ++e)
        A[e * stride] = A_raw[e * stride] = A_free[e * stride] = gen.next();
    for (int i = 0; i < N; ++i)
        y[i * y_stride] = y_raw[i * y_stride] = y_free[i * y_stride] = gen.next();
    MockPairMatrixView A_view{A, stride};
    MockGetStrideVectorView y_view{y, y_stride};
    int oot = -1, oot_raw = -1;
    TDLS_CHECK(tdls::factorize_forward_inplace(A_view, piv, y_view, oot));
    TDLS_CHECK((RawSolver::factorize_forward_inplace<false, true, false>(
        A_raw, stride, piv_raw, 1, y_raw, y_stride, oot_raw)));
    TDLS_CHECK(oot == oot_raw);
    TDLS_CHECK(oot > 0);
    TDLS_CHECK_BITWISE(y, y_raw, static_cast<std::size_t>(N) * y_stride);
    MockPairMatrixView A_free_view{A_free, stride};
    MockGetStrideVectorView y_free_view{y_free, y_stride};
    TDLS_CHECK(tdls::factorize_forward_inplace(A_free_view, piv_free, y_free_view));
    TDLS_CHECK_BITWISE(y_free, y_raw, static_cast<std::size_t>(N) * y_stride);
    tdls::backward_inplace_multirhs(A_view, piv, y_view);
    RawSolver::backward_inplace_multirhs<1, false, true, false>(A_raw, stride, piv_raw, 1, y_raw,
                                                                y_stride, 0);
    TDLS_CHECK_BITWISE(y, y_raw, static_cast<std::size_t>(N) * y_stride);
    TDLS_CHECK_BITWISE(A, A_raw, static_cast<std::size_t>(N) * N * stride);
}

TDLS_TEST_CASE("tiledlupp/adaptors/two-halves-runtime-matrix-and-strided-column") {
    using RawDynamic       = tdls::TiledLUppSolverDynamic<double>;
    constexpr int y_stride = 2;
    tdls_tests::UniformGenerator gen(211800, 0.5);
    MockRuntimeMatrix A(N);
    double A_raw[N * N], y[N * y_stride]{}, y_raw[N * y_stride]{};
    int piv[N], piv_raw[N];
    for (int e = 0; e < N * N; ++e)
        A.v[e] = A_raw[e] = gen.next();
    for (int i = 0; i < N; ++i)
        y[i * y_stride] = y_raw[i * y_stride] = gen.next();
    MockGetStrideVectorView y_view{y, y_stride};
    TDLS_CHECK(tdls::factorize_forward_inplace(A, piv, y_view));
    TDLS_CHECK(RawDynamic::factorize_forward_inplace(N, A_raw, 1, piv_raw, 1, y_raw, y_stride));
    TDLS_CHECK_BITWISE(A.v.data(), A_raw, static_cast<std::size_t>(N) * N);
    TDLS_CHECK_BITWISE(piv, piv_raw, static_cast<std::size_t>(N));
    TDLS_CHECK_BITWISE(y, y_raw, static_cast<std::size_t>(N) * y_stride);
    tdls::backward_inplace_multirhs(A, piv, y_view);
    RawDynamic::backward_inplace_multirhs(N, 1, A_raw, 1, piv_raw, 1, y_raw, y_stride, 0);
    TDLS_CHECK_BITWISE(y, y_raw, static_cast<std::size_t>(N) * y_stride);
}

TDLS_TEST_CASE("tiledlupp/adaptors/explicit-config-value-reproduces-raw/pivot_search") {
    explicit_config_case<tdls::TiledLUppConfig<double>{
        .tile_size = 3, .pivot_search = tdls::PivotSearchPolicy::InTile}>(211900);
    explicit_config_case<tdls::TiledLUppConfig<double>{
        .tile_size = 3, .pivot_search = tdls::PivotSearchPolicy::InColumnImmediate}>(212000);
}

TDLS_TEST_MAIN
