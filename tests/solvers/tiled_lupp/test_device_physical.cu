/// \file
/// \brief Device suite: the physical row interchanges of TiledLUpp called
/// from a kernel.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// One thread factors and solves one system under
/// RowInterchange::Physical or RowInterchange::Logical, through the
/// compile-time solver or the runtime one, its operands in thread-local
/// memory or in device memory with a stride of 2. The large entry of each
/// column sits half a matrix under the diagonal, back to the first rows
/// past the last one, and the others under the out-of-tile threshold: half
/// of the columns at least exchange two rows, and every tile with rows
/// under it takes a pivot from there, under each value of pivot_search.
///
/// Each case runs its eight variants on the device and on the host, and
/// compares within 1e-12, the device contracting products and sums its own
/// way: the device against the host, the physical scheme against the
/// logical one (solutions, count of out-of-tile searches, factors with
/// their rows in the pivoted order, interchanges once composed), the
/// runtime solver against the compile-time one, the device memory against
/// the thread-local one, the two halves of the solve in place, the second
/// under another tile size, against the whole solve. Tiles smaller than the
/// matrix under both schedules, and a single tile, both layouts. Built with
/// the GPU example toolchain; returns 77 without a device.

#include <cmath>
#include <cstdio>

#include <tdls/tdls.hpp>

#include "gpu_runtime.hpp"

namespace {

/// \brief Number of right-hand sides of a block.
constexpr int nrhs = 3;

/// \brief Configuration of one variant. Under the search InTile, the
/// out-of-tile threshold of 0.25 sits above the small entries of the matrix.
///
/// Written member by member: in a template, the host pass of nvcc 12.0
/// drops the designated initializers that follow a skipped member, and the
/// host would then run another configuration than the device.
/// \tparam R     row interchanges
/// \tparam S     schedule
/// \tparam L     layout of the matrix
/// \tparam P     where the pivots are searched
/// \tparam tile  tile size
/// \tparam width pass width
/// \return the configuration
template<tdls::RowInterchange R, tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P,
         int tile, int width = 0>
TDLS_HOST_DEVICE constexpr tdls::TiledLUppConfig<double> case_config() {
    tdls::TiledLUppConfig<double> c;
    c.tile_size           = tile;
    c.schedule            = S;
    c.row_interchange     = R;
    c.pivot_search        = P;
    c.oot_pivot_threshold = 0.25;
    c.pass_width          = width;
    c.layout              = L;
    return c;
}

/// \brief Entry e of the stored matrix: n + 2 in row (j + n / 2) mod n of
/// column j, between 0.02 and 0.18 elsewhere.
/// \param[in] e index in the stored matrix, n * n entries
/// \param[in] n dimension
/// \return the entry
TDLS_HOST_DEVICE double entry(const int e, const int n) {
    const int i = e / n, j = e % n;
    return (i == (j + n / 2) % n ? n + 2.0 : 0.0) + 0.02 + 0.01 * ((i * 7 + j * 3) % 17);
}

/// \brief Entry i of right-hand side w.
/// \param[in] i entry
/// \param[in] w right-hand side
/// \return the entry
TDLS_HOST_DEVICE double rhs(const int i, const int w) {
    return 0.3 * ((i * 3 + w * 5) % 7) - 1.0;
}

/// \brief Number of results of a variant: the factors, the pivots, the four
/// single columns, the three blocks of nrhs columns, two canonical
/// columns, the column of the two halves, the count of out-of-tile
/// searches and the mark of a complete run.
/// \tparam n dimension
template<int n>
constexpr int results = n * n + n + 4 * n + 3 * nrhs * n + 2 * n + n + 2;

/// \brief First result of the fused solve_inplace.
/// \tparam n dimension
template<int n>
constexpr int whole_solve = n * n + n + 3 * n;

/// \brief First result of the two halves of the solve in place.
/// \tparam n dimension
template<int n>
constexpr int two_halves = results<n> - 2 - n;

/// \brief Loads the first columns of the right-hand sides into a block.
/// \param[out] b    the block
/// \param[in]  n    dimension
/// \param[in]  cols number of columns
/// \param[in]  st   element stride of the block, its columns st * n apart
TDLS_HOST_DEVICE void load(double* b, const int n, const int cols, const int st) {
    for (int w = 0; w < cols; ++w)
        for (int i = 0; i < n; ++i)
            b[(w * n + i) * st] = rhs(i, w);
}

/// \brief Copies the first columns of a block into the results.
/// \param[out] out  the results, column after column
/// \param[in]  x    the block
/// \param[in]  n    dimension
/// \param[in]  cols number of columns
/// \param[in]  st   element stride of the block, its columns st * n apart
TDLS_HOST_DEVICE void store(double* out, const double* x, const int n, const int cols,
                            const int st) {
    for (int e = 0; e < cols * n; ++e)
        out[e] = x[e * st];
}

/// \brief The results of one variant, written to out in the order of
/// results: one factorization, then substitute, substitute_inplace,
/// substitute_canonical and the fused solve_inplace on one column, then
/// substitute_multirhs, substitute_inplace_multirhs in passes of 2, the
/// two stages and substitute_canonical_multirhs on a block.
/// \tparam R       row interchanges
/// \tparam S       schedule
/// \tparam L       layout of the matrix
/// \tparam P       where the pivots are searched
/// \tparam n       dimension
/// \tparam tile    tile size
/// \tparam runtime runtime solver (true) or compile-time solver
/// \tparam remote  operands in work and iwork with a stride of 2 (true) or
///                 in thread-local arrays
/// \param[out] out   results<n> results
/// \param[out] work  4 * n * n + 4 * nrhs * n entries, used when remote
/// \param[out] iwork 4 * n entries, used when remote
template<tdls::RowInterchange R, tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P,
         int n, int tile, bool runtime, bool remote>
TDLS_HOST_DEVICE void solve_case(double* out, [[maybe_unused]] double* work,
                                 [[maybe_unused]] int* iwork) {
    using Sta          = tdls::TiledLUppSolverStatic<double, n, case_config<R, S, L, P, tile>()>;
    using Dyn          = tdls::TiledLUppSolverDynamic<double, case_config<R, S, L, P, tile>()>;
    constexpr bool own = !remote;
    constexpr int st   = remote ? 2 : 1;
    constexpr std::size_t xs = static_cast<std::size_t>(st) * n;
    constexpr int block      = nrhs * n;
    [[maybe_unused]] double own_F[n * n], own_A[n * n], own_x[nrhs * n], own_b[nrhs * n];
    [[maybe_unused]] int own_piv[n], own_fpiv[n];
    double *F = own_F, *A = own_A, *x = own_x, *b = own_b;
    int *piv = own_piv, *fpiv = own_fpiv;
    if constexpr (remote) {
        F    = work;
        A    = work + st * n * n;
        x    = work + 2 * st * n * n;
        b    = work + 2 * st * n * n + st * block;
        piv  = iwork;
        fpiv = iwork + st * n;
    }
    double* const single = out + n * n + n;
    double* const multi  = single + 4 * n;
    out[results<n> - 1]  = 0.0;

    // The factors, the pivots and the count of out-of-tile searches.
    for (int e = 0; e < n * n; ++e)
        F[e * st] = entry(e, n);
    int searches = 0;
    bool ok      = false;
    if constexpr (runtime)
        ok = Dyn::factorize(n, F, st, piv, st, searches);
    else
        ok = Sta::template factorize<own, own>(F, st, piv, st, searches);
    if (!ok) return;
    store(out, F, n, n, st);
    for (int i = 0; i < n; ++i)
        out[n * n + i] = piv[i * st];
    out[results<n> - 2] = searches;

    // One column: out of place, in place, canonical column 1, fused.
    load(b, n, 1, st);
    if constexpr (runtime)
        Dyn::substitute(n, F, st, piv, st, b, x, st);
    else
        Sta::template substitute<own, own, own>(F, st, piv, st, b, x, st);
    store(single, x, n, 1, st);
    load(x, n, 1, st);
    if constexpr (runtime)
        Dyn::substitute_inplace(n, F, st, piv, st, x, st);
    else
        Sta::template substitute_inplace<own, own, own>(F, st, piv, st, x, st);
    store(single + n, x, n, 1, st);
    if constexpr (runtime)
        Dyn::substitute_canonical(n, F, st, piv, st, 1, x, st);
    else
        Sta::template substitute_canonical<own, own, own>(F, st, piv, st, 1, x, st);
    store(single + 2 * n, x, n, 1, st);
    for (int e = 0; e < n * n; ++e)
        A[e * st] = entry(e, n);
    load(x, n, 1, st);
    if constexpr (runtime)
        ok = Dyn::solve_inplace(n, A, st, fpiv, st, x, st);
    else
        ok = Sta::template solve_inplace<own, own, own>(A, st, fpiv, st, x, st);
    if (!ok) return;
    store(single + 3 * n, x, n, 1, st);

    // A block: out of place and in place in passes of 2, the two stages,
    // two canonical columns.
    using StaCut = tdls::TiledLUppSolverStatic<double, n, case_config<R, S, L, P, tile, 2>()>;
    using DynCut = tdls::TiledLUppSolverDynamic<double, case_config<R, S, L, P, tile, 2>()>;
    load(b, n, nrhs, st);
    if constexpr (runtime)
        DynCut::substitute_multirhs(n, nrhs, F, st, piv, st, b, x, st, xs);
    else
        StaCut::template substitute_multirhs<nrhs, own, own, own>(F, st, piv, st, b, x, st, xs);
    store(multi, x, n, nrhs, st);
    load(x, n, nrhs, st);
    if constexpr (runtime)
        DynCut::substitute_inplace_multirhs(n, nrhs, F, st, piv, st, x, st, xs);
    else
        StaCut::template substitute_inplace_multirhs<nrhs, own, own, own>(F, st, piv, st, x, st,
                                                                          xs);
    store(multi + block, x, n, nrhs, st);
    load(x, n, nrhs, st);
    if constexpr (runtime) {
        Dyn::forward_inplace_multirhs(n, nrhs, F, st, piv, st, x, st, xs);
        Dyn::backward_inplace_multirhs(n, nrhs, F, st, piv, st, x, st, xs);
    } else {
        Sta::template forward_inplace_multirhs<nrhs, own, own, own>(F, st, piv, st, x, st, xs);
        Sta::template backward_inplace_multirhs<nrhs, own, own, own>(F, st, piv, st, x, st, xs);
    }
    store(multi + 2 * block, x, n, nrhs, st);
    if constexpr (runtime)
        Dyn::substitute_canonical_multirhs(n, 2, F, st, piv, st, 0, x, st, xs);
    else
        Sta::template substitute_canonical_multirhs<2, own, own, own>(F, st, piv, st, 0, x, st, xs);
    store(multi + 3 * block, x, n, 2, st);
    out[results<n> - 1] = 1.0;
}

/// \brief The two halves of the solve in place of one variant, the second
/// under another tile size, written to out from two_halves on. They run in
/// a kernel of their own: that of solve_case is large already.
/// \tparam R       row interchanges
/// \tparam S       schedule
/// \tparam L       layout of the matrix
/// \tparam P       where the pivots are searched
/// \tparam n       dimension
/// \tparam tile    tile size of the first half
/// \tparam runtime runtime solver (true) or compile-time solver
/// \tparam remote  operands in work and iwork with a stride of 2 (true) or
///                 in thread-local arrays
/// \param[out] out   results<n> results
/// \param[out] work  2 * n * n + 2 * n entries, used when remote
/// \param[out] iwork 2 * n entries, used when remote
template<tdls::RowInterchange R, tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P,
         int n, int tile, bool runtime, bool remote>
TDLS_HOST_DEVICE void halves_case(double* out, [[maybe_unused]] double* work,
                                  [[maybe_unused]] int* iwork) {
    constexpr int other = tile == 2 ? 3 : 2;
    constexpr bool own  = !remote;
    constexpr int st    = remote ? 2 : 1;
    [[maybe_unused]] double own_A[n * n], own_y[n];
    [[maybe_unused]] int own_piv[n];
    double *A = own_A, *y = own_y;
    int* piv = own_piv;
    if constexpr (remote) {
        A   = work;
        y   = work + st * n * n;
        piv = iwork;
    }
    // This zero stays after a refusal: no entry of the solution is zero.
    out[two_halves<n>] = 0.0;
    for (int e = 0; e < n * n; ++e)
        A[e * st] = entry(e, n);
    load(y, n, 1, st);
    if constexpr (runtime) {
        using First  = tdls::TiledLUppSolverDynamic<double, case_config<R, S, L, P, tile>()>;
        using Second = tdls::TiledLUppSolverDynamic<double, case_config<R, S, L, P, other>()>;
        if (!First::factorize_forward_inplace(n, A, st, piv, st, y, st)) return;
        Second::backward_inplace_multirhs(n, 1, A, st, piv, st, y, st, 0);
    } else {
        using First  = tdls::TiledLUppSolverStatic<double, n, case_config<R, S, L, P, tile>()>;
        using Second = tdls::TiledLUppSolverStatic<double, n, case_config<R, S, L, P, other>()>;
        if (!First::template factorize_forward_inplace<own, own, own>(A, st, piv, st, y, st))
            return;
        Second::template backward_inplace_multirhs<1, own, own, own>(A, st, piv, st, y, st, 0);
    }
    store(out + two_halves<n>, y, n, 1, st);
}

/// \brief One thread runs one variant on the device.
/// \tparam R       row interchanges
/// \tparam S       schedule
/// \tparam L       layout of the matrix
/// \tparam P       where the pivots are searched
/// \tparam n       dimension
/// \tparam tile    tile size
/// \tparam runtime runtime solver or compile-time solver
/// \tparam remote  operands in device memory or in thread-local arrays
/// \param[out] out   the results
/// \param[out] work  device memory of the operands
/// \param[out] iwork device memory of the pivots
template<tdls::RowInterchange R, tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P,
         int n, int tile, bool runtime, bool remote>
__global__ void device_case(double* out, double* work, int* iwork) {
    solve_case<R, S, L, P, n, tile, runtime, remote>(out, work, iwork);
}

/// \brief One thread runs the two halves of one variant on the device.
/// \tparam R       row interchanges
/// \tparam S       schedule
/// \tparam L       layout of the matrix
/// \tparam P       where the pivots are searched
/// \tparam n       dimension
/// \tparam tile    tile size of the first half
/// \tparam runtime runtime solver or compile-time solver
/// \tparam remote  operands in device memory or in thread-local arrays
/// \param[out] out   the results
/// \param[out] work  device memory of the operands
/// \param[out] iwork device memory of the pivots
template<tdls::RowInterchange R, tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P,
         int n, int tile, bool runtime, bool remote>
__global__ void device_halves_case(double* out, double* work, int* iwork) {
    halves_case<R, S, L, P, n, tile, runtime, remote>(out, work, iwork);
}

/// \brief The results of one variant, on the device and on the host.
/// \tparam n dimension
template<int n>
struct Results {
    double device[results<n>]; ///< results of the kernel
    double host[results<n>];   ///< results of the same function on the host
};

/// \brief Runs one variant on the device and on the host.
/// \tparam R       row interchanges
/// \tparam S       schedule
/// \tparam L       layout of the matrix
/// \tparam P       where the pivots are searched
/// \tparam n       dimension
/// \tparam tile    tile size
/// \tparam runtime runtime solver or compile-time solver
/// \tparam remote  operands in device memory or in thread-local arrays
/// \param[out] r the results
template<tdls::RowInterchange R, tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P,
         int n, int tile, bool runtime, bool remote>
void run_variant(Results<n>& r) {
    constexpr int work_size  = 4 * n * n + 4 * nrhs * n;
    constexpr int iwork_size = 4 * n;
    double *d_out = nullptr, *d_work = nullptr;
    int* d_iwork = nullptr;
    GPU_CHECK(gpuMalloc(&d_out, sizeof(double) * results<n>));
    GPU_CHECK(gpuMalloc(&d_work, sizeof(double) * work_size));
    GPU_CHECK(gpuMalloc(&d_iwork, sizeof(int) * iwork_size));
    device_case<R, S, L, P, n, tile, runtime, remote><<<1, 1>>>(d_out, d_work, d_iwork);
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuDeviceSynchronize());
    device_halves_case<R, S, L, P, n, tile, runtime, remote><<<1, 1>>>(d_out, d_work, d_iwork);
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuDeviceSynchronize());
    GPU_CHECK(gpuMemcpy(r.device, d_out, sizeof r.device, gpuMemcpyDeviceToHost));
    GPU_CHECK(gpuFree(d_out));
    GPU_CHECK(gpuFree(d_work));
    GPU_CHECK(gpuFree(d_iwork));
    double work[work_size];
    int iwork[iwork_size];
    solve_case<R, S, L, P, n, tile, runtime, remote>(r.host, work, iwork);
    halves_case<R, S, L, P, n, tile, runtime, remote>(r.host, work, iwork);
}

/// \brief Number of entries of a that are off those of b by more than
/// 1e-12, a missing mark of a complete run counted as one.
/// \param[in] a     results of a variant
/// \param[in] b     results of another variant
/// \param[in] first first entry compared
/// \param[in] size  number of results of a variant
/// \return the number of wrong entries
int mismatches(const double* a, const double* b, const int first, const int size) {
    int wrong = a[size - 1] == 1.0 && b[size - 1] == 1.0 ? 0 : 1;
    for (int e = first; e < size; ++e)
        if (!(std::fabs(a[e] - b[e]) <= 1e-12)) ++wrong;
    return wrong;
}

/// \brief Checks the device results of the physical scheme against those
/// of the logical one: row i of the stored physical factors is row pl[i]
/// of the stored logical ones, the interchanges, applied in their order to
/// the identity, give the logical permutation, and everything after the
/// pivots agrees.
/// \tparam n dimension
/// \param[in]  p    results of the physical scheme
/// \param[in]  l    results of the logical scheme
/// \param[out] rows number of rows exchanged by the physical scheme
/// \return the number of wrong entries
template<int n>
int physical_against_logical(const double* p, const double* l, int& rows) {
    int wrong = mismatches(p, l, n * n + n, results<n>);
    int q[n];
    for (int i = 0; i < n; ++i)
        q[i] = i;
    rows = 0;
    for (int j = 0; j < n; ++j) {
        const int r = static_cast<int>(p[n * n + j]);
        if (r < j || r >= n) return wrong + 1;
        const int t = q[j];
        q[j]        = q[r];
        q[r]        = t;
        rows += r != j;
    }
    for (int i = 0; i < n; ++i) {
        const int li = static_cast<int>(l[n * n + i]);
        if (q[i] != li || li < 0 || li >= n) return wrong + 1;
        for (int j = 0; j < n; ++j)
            if (!(std::fabs(p[i * n + j] - l[li * n + j]) <= 1e-12)) ++wrong;
    }
    return wrong;
}

/// \brief Number of tiles with rows under them whose columns took no pivot
/// from there.
/// \tparam n dimension
/// \param[in] p    results of the physical scheme
/// \param[in] tile tile size
/// \return the number of such tiles
template<int n>
int tiles_without_pivot_under(const double* p, const int tile) {
    int tiles = 0;
    for (int k0 = 0; k0 + tile < n; k0 += tile) {
        bool under = false;
        for (int j = k0; j < k0 + tile; ++j)
            under = under || static_cast<int>(p[n * n + j]) >= k0 + tile;
        if (!under) ++tiles;
    }
    return tiles;
}

/// \brief Runs the eight variants of one case and compares them.
/// \tparam S    schedule
/// \tparam L    layout of the matrix
/// \tparam P    where the pivots are searched
/// \tparam n    dimension
/// \tparam tile tile size
/// \return the number of wrong entries
template<tdls::Schedule S, tdls::MatrixLayout L, tdls::PivotSearchPolicy P, int n, int tile>
int run_case() {
    constexpr auto Physical = tdls::RowInterchange::Physical;
    constexpr auto Logical  = tdls::RowInterchange::Logical;
    constexpr bool col      = L == tdls::MatrixLayout::ColMajor;
    // Index: 4 for the physical scheme, 2 for the runtime solver, 1 for
    // the operands in device memory.
    Results<n> r[8]{};
    run_variant<Logical, S, L, P, n, tile, false, false>(r[0]);
    run_variant<Logical, S, L, P, n, tile, false, true>(r[1]);
    run_variant<Logical, S, L, P, n, tile, true, false>(r[2]);
    run_variant<Logical, S, L, P, n, tile, true, true>(r[3]);
    run_variant<Physical, S, L, P, n, tile, false, false>(r[4]);
    run_variant<Physical, S, L, P, n, tile, false, true>(r[5]);
    run_variant<Physical, S, L, P, n, tile, true, false>(r[6]);
    run_variant<Physical, S, L, P, n, tile, true, true>(r[7]);
    int wrong = 0;
    for (int v = 0; v < 8; ++v) {
        wrong += mismatches(r[v].device, r[v].host, 0, results<n>);
        // the runtime solver against the compile-time one, the device
        // memory against the thread-local one
        if (v & 2) wrong += mismatches(r[v].device, r[v - 2].device, 0, results<n>);
        if (v & 1) wrong += mismatches(r[v].device, r[v - 1].device, 0, results<n>);
        // the two halves of the solve in place against the whole solve
        const double* const halves = r[v].device + two_halves<n>;
        const double* const whole  = r[v].device + whole_solve<n>;
        for (int i = 0; i < n; ++i)
            if (!(std::fabs(halves[i] - whole[i]) <= 1e-12)) ++wrong;
    }
    for (int v = 4; v < 8; ++v) {
        int rows = 0;
        wrong += physical_against_logical<n>(r[v].device, r[v - 4].device, rows);
        // A case whose matrix stopped pivoting, or whose tiles stopped
        // taking rows from under them, must not pass.
        if (rows < n / 2) ++wrong;
        if (tile < n && !(r[v].device[results<n> - 2] >= 1.0)) ++wrong;
        wrong += tiles_without_pivot_under<n>(r[v].device, tile);
    }
    if (wrong > 0)
        std::printf("FAIL n=%d tile_size=%d %s %s: %d wrong entries\n", n, tile,
                    S == tdls::Schedule::RightLooking ? "right-looking" : "left-looking",
                    col ? "column-major" : "row-major", wrong);
    return wrong;
}

} // namespace

int main() {
    if (!gpu_device_available()) {
        std::printf("no device available, skipping\n");
        return gpu_skip_code;
    }
    constexpr auto RightLooking = tdls::Schedule::RightLooking;
    constexpr auto LeftLooking  = tdls::Schedule::LeftLooking;
    constexpr auto RowMajor     = tdls::MatrixLayout::RowMajor;
    constexpr auto ColMajor     = tdls::MatrixLayout::ColMajor;
    constexpr auto InTile       = tdls::PivotSearchPolicy::InTile;
    constexpr auto Deferred     = tdls::PivotSearchPolicy::InColumnDeferred;
    constexpr auto Immediate    = tdls::PivotSearchPolicy::InColumnImmediate;
    // Two tiles of 3 and a row, three tiles of 2, two tiles of 4, then a
    // single tile. The matrices stay small: the other entry points sit in one
    // kernel, and the compiler of ROCm 5.3 fails to allocate the registers
    // of that kernel from a matrix of 10.
    const int wrong = run_case<RightLooking, RowMajor, InTile, 7, 3>() +
                      run_case<LeftLooking, ColMajor, InTile, 7, 3>() +
                      run_case<LeftLooking, RowMajor, InTile, 6, 2>() +
                      run_case<RightLooking, ColMajor, InTile, 8, 4>() +
                      run_case<RightLooking, RowMajor, InTile, 6, 6>() +
                      run_case<RightLooking, ColMajor, InTile, 6, 6>() +
                      run_case<RightLooking, RowMajor, Deferred, 7, 3>() +
                      run_case<LeftLooking, ColMajor, Deferred, 7, 3>() +
                      run_case<RightLooking, RowMajor, Immediate, 7, 3>() +
                      run_case<LeftLooking, ColMajor, Immediate, 7, 3>();
    std::printf("%s\n",
                wrong == 0 ? "device physical: all cases match" : "device physical: FAILED");
    return wrong == 0 ? 0 : 1;
}
