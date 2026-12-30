/// \file
/// \brief Bridge suite: each knob of ArrowheadLUppConfig changes what it
/// should and nothing else.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The performance knobs keep the arithmetic: every rhs_pass_width from 0
/// to border + 1, gather_rhs, unroll_loops at CompilerChoice and at
/// Forbidden, inline_functions at Forced and at Forbidden,
/// runtime_indices at Indexed, and schur_in_place give
/// the solutions and the counts of refused blocks of the default
/// configuration, bit for bit, under both layouts and both couplings, on
/// systems whose pivot checks stay clear of the threshold (under the
/// column-major layout, a pass width can move a block across it: see
/// ArrowheadLUppConfig::rhs_pass_width). schur_in_place leaves the Schur
/// complement in the border entries of A, so only the solutions compare.
/// The condensation MinTraffic keeps the arithmetic too where it does not
/// act (the diagonal coupling, the column-major layout); under the
/// row-major layout with the dense coupling it refuses the same blocks,
/// keeps the backward error at the level of the reference, and leaves the
/// accepted blocks as stored in A. The thresholds change the pivots on
/// purpose, and are checked against the reference LU: the refusals grow
/// with condensation_pivot_threshold, 0 refusing only the singular
/// blocks, and every threshold of the pivot check and of the blocks
/// keeps the backward error at the level of the reference, but the
/// threshold 0, which keeps the pivot-poor blocks and their growth.
/// block_pivot_search reaches the solvers of the blocks and not that of
/// the border: a search of the whole column refuses fewer blocks cut in
/// tiles, and changes no bit of a block that is one tile, unless it fuses
/// its multiply-adds.

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <tdls/tdls.hpp>

// Under inline_functions = Forced the whole solve is inlined into the
// functions of this file, and clang 12 reports there, through
// -Wpass-failed, a forced unrolling that it could not perform (the
// multiplier pass): a failed performance hint, out of reach of the
// suppression scoped to the TDLS headers.
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

#include "arrowhead_problems.hpp"
#include "harness.hpp"
#include "reference_lu.hpp"

namespace {

using tdls::ArrowheadLUppConfig;
using tdls::ArrowheadShape;

/// \brief The base configuration of a cell: Packed storage, a coupling,
/// a layout.
/// \param[in] diag diagonal coupling
/// \param[in] col  column-major layout
/// \return the configuration
constexpr ArrowheadLUppConfig<double> base(const bool diag, const bool col) {
    ArrowheadLUppConfig<double> c;
    c.block_row_interchange = tdls::RowInterchange::Logical;
    c.coupling = diag ? tdls::ArrowheadCoupling::Diagonal : tdls::ArrowheadCoupling::Dense;
    c.layout   = col ? tdls::MatrixLayout::ColMajor : tdls::MatrixLayout::RowMajor;
    c.storage  = tdls::ArrowheadStorage::Packed;
    return c;
}

/// \brief Result of one solve.
struct Run {
    bool ok     = false;
    int refused = 0;
    std::vector<double> x;
};

/// \brief Solves a problem under a configuration.
/// \tparam Shape  shape
/// \tparam Config configuration
/// \param[in] p problem
/// \return the result
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
Run run(const tdls_tests::ArrowProblem<double>& p) {
    using Solver = tdls::ArrowheadLUppSolverStatic<double, Shape, Config>;
    auto M       = tdls_tests::store_arrow<typename Solver::storage_map>(p);
    std::vector<double> w(Solver::workspace_size);
    Run r;
    r.x  = p.b;
    r.ok = Solver::template solve_inplace<true, true, true>(M.data(), 1, w.data(), 1, r.x.data(), 1,
                                                            r.refused);
    return r;
}

/// \brief Solves a problem with the runtime solver under a configuration.
/// \tparam Shape  shape
/// \tparam Config configuration
/// \param[in] p problem
/// \return the result
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
Run run_runtime(const tdls_tests::ArrowProblem<double>& p) {
    using Static = tdls::ArrowheadLUppSolverStatic<double, Shape, Config>;
    using Solver = tdls::ArrowheadLUppSolverDynamic<double, Config>;
    auto M       = tdls_tests::store_arrow<typename Static::storage_map>(p);
    std::vector<double> w(static_cast<std::size_t>(Solver::workspace_size(Shape)));
    std::vector<int> piv(static_cast<std::size_t>(Solver::pivot_size(Shape)));
    Run r;
    r.x  = p.b;
    r.ok = Solver::solve_inplace(Shape, M.data(), 1, piv.data(), 1, w.data(), 1, r.x.data(), 1,
                                 r.refused);
    return r;
}

/// \brief Bitwise comparison of a variant with the base configuration on
/// a standard batch.
/// \tparam Shape   shape
/// \tparam Base    base configuration
/// \tparam Variant configuration differing by a performance knob
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Base,
         ArrowheadLUppConfig<double> Variant>
void same_case(const int count, const std::uint64_t seed) {
    constexpr bool diag = Base.coupling == tdls::ArrowheadCoupling::Diagonal;
    for (int s = 0; s < count; ++s) {
        const auto p = tdls_tests::batch_problem<double>(Shape, diag, s, seed);
        const Run a = run<Shape, Base>(p), b = run<Shape, Variant>(p);
        TDLS_CHECK(a.ok && b.ok);
        TDLS_CHECK(a.refused == b.refused);
        TDLS_CHECK(tdls_tests::same_bits(a.x, b.x));
    }
}

/// \brief same_case with the runtime solver.
/// \tparam Shape   shape
/// \tparam Base    base configuration
/// \tparam Variant configuration differing by a performance knob
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Base,
         ArrowheadLUppConfig<double> Variant>
void same_runtime_case(const int count, const std::uint64_t seed) {
    constexpr bool diag = Base.coupling == tdls::ArrowheadCoupling::Diagonal;
    for (int s = 0; s < count; ++s) {
        const auto p = tdls_tests::batch_problem<double>(Shape, diag, s, seed);
        const Run a = run_runtime<Shape, Base>(p), b = run_runtime<Shape, Variant>(p);
        TDLS_CHECK(a.ok && b.ok);
        TDLS_CHECK(a.refused == b.refused);
        TDLS_CHECK(tdls_tests::same_bits(a.x, b.x));
    }
}

/// \brief Whether both solvers of a configuration inherit the copy of
/// their body that its inline_functions names, and pass the knob on to
/// the configurations of their TiledLUpp solvers.
/// \tparam Shape  shape
/// \tparam Config configuration
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
constexpr bool follows_inlining =
    std::is_base_of_v<
        tdls::detail::ArrowheadLUppSolverStaticImpl<double, Shape, Config, Config.inline_functions>,
        tdls::ArrowheadLUppSolverStatic<double, Shape, Config>> &&
    std::is_base_of_v<
        tdls::detail::ArrowheadLUppSolverDynamicImpl<double, Config, Config.inline_functions>,
        tdls::ArrowheadLUppSolverDynamic<double, Config>> &&
    tdls::detail::arrowhead_block_config(Config).inline_functions == Config.inline_functions &&
    tdls::detail::arrowhead_physical_block_config(Config, Shape.block).inline_functions ==
        Config.inline_functions &&
    tdls::detail::arrowhead_border_config(Config).inline_functions == Config.inline_functions;

/// \brief Whether a configuration passes unroll_loops and runtime_indices
/// on to the configurations of its TiledLUpp solvers.
/// \tparam Shape  shape
/// \tparam Config configuration
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
constexpr bool passes_codegen_on =
    tdls::detail::arrowhead_block_config(Config).unroll_loops == Config.unroll_loops &&
    tdls::detail::arrowhead_physical_block_config(Config, Shape.block).unroll_loops ==
        Config.unroll_loops &&
    tdls::detail::arrowhead_border_config(Config).unroll_loops == Config.unroll_loops &&
    tdls::detail::arrowhead_block_config(Config).runtime_indices == Config.runtime_indices &&
    tdls::detail::arrowhead_physical_block_config(Config, Shape.block).runtime_indices ==
        Config.runtime_indices &&
    tdls::detail::arrowhead_border_config(Config).runtime_indices == Config.runtime_indices;

/// \brief A configuration with one knob changed.
/// \param[in] c     configuration
/// \param[in] pass  rhs_pass_width
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_pass(ArrowheadLUppConfig<double> c, const int pass) {
    c.rhs_pass_width = pass;
    return c;
}
/// \brief The configuration with gather_rhs.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_gather(ArrowheadLUppConfig<double> c) {
    c.gather_rhs = true;
    return c;
}
/// \brief The configuration with schur_in_place.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_in_place(ArrowheadLUppConfig<double> c) {
    c.schur_in_place = true;
    return c;
}
/// \brief The configuration without unroll pragmas.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> without_unroll(ArrowheadLUppConfig<double> c) {
    c.unroll_loops = tdls::CodegenPolicy::CompilerChoice;
    return c;
}
/// \brief The configuration with the pragmas that forbid the unrolling.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> forbidden_unroll(ArrowheadLUppConfig<double> c) {
    c.unroll_loops = tdls::CodegenPolicy::Forbidden;
    return c;
}
/// \brief The configuration with the condensation MinTraffic.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> min_traffic(ArrowheadLUppConfig<double> c) {
    c.condensation = tdls::ArrowheadCondensation::MinTraffic;
    return c;
}
/// \brief The configuration with an inlining policy.
/// \param[in] c      configuration
/// \param[in] policy inline_functions
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_inlining(ArrowheadLUppConfig<double> c,
                                                    const tdls::CodegenPolicy policy) {
    c.inline_functions = policy;
    return c;
}
/// \brief The configuration with the run-time indices used as they are.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> indexed(ArrowheadLUppConfig<double> c) {
    c.runtime_indices = tdls::CodegenPolicy::Indexed;
    return c;
}
/// \brief The configuration with the blocks eliminated in registers.
/// \param[in] c configuration
/// \return the configuration
constexpr ArrowheadLUppConfig<double> registers(ArrowheadLUppConfig<double> c) {
    c.block_row_interchange = tdls::RowInterchange::Physical;
    return c;
}
/// \brief The configuration with a condensation threshold.
/// \param[in] c configuration
/// \param[in] u condensation_pivot_threshold
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_threshold(ArrowheadLUppConfig<double> c,
                                                     const double u) {
    c.condensation_pivot_threshold = u;
    return c;
}
/// \brief The configuration with block thresholds and tile sizes.
/// \param[in] c        configuration
/// \param[in] relative block_relative_pivot_threshold
/// \param[in] oot      block_oot_pivot_threshold
/// \param[in] tile     block_tile_size
/// \param[in] border   border_tile_size
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_blocks(ArrowheadLUppConfig<double> c,
                                                  const double relative, const double oot,
                                                  const int tile, const int border) {
    c.block_relative_pivot_threshold = relative;
    c.block_oot_pivot_threshold      = oot;
    c.block_tile_size                = tile;
    c.border_tile_size               = border;
    return c;
}

/// \brief The configuration with a search of the pivots of the blocks.
/// \param[in] c      configuration
/// \param[in] search block_pivot_search
/// \return the configuration
constexpr ArrowheadLUppConfig<double> with_search(ArrowheadLUppConfig<double> c,
                                                  const tdls::PivotSearchPolicy search) {
    c.block_pivot_search = search;
    return c;
}

/// \brief Whether a configuration passes block_pivot_search on to the
/// configurations of its block solvers, the border system keeping the
/// defaults of TiledLUpp.
/// \tparam Shape  shape
/// \tparam Config configuration
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
constexpr bool passes_search_on =
    tdls::detail::arrowhead_block_config(Config).pivot_search == Config.block_pivot_search &&
    tdls::detail::arrowhead_physical_block_config(Config, Shape.block).pivot_search ==
        Config.block_pivot_search &&
    tdls::detail::arrowhead_border_config(Config).pivot_search ==
        tdls::TiledLUppConfig<double>{}.pivot_search &&
    tdls::detail::arrowhead_border_config(Config).relative_pivot_threshold ==
        tdls::TiledLUppConfig<double>{}.relative_pivot_threshold;

/// \brief The runtime solver against the compile-time one on a standard
/// batch: the same refusals and solutions, bit for bit.
/// \tparam Shape  shape
/// \tparam Config configuration
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
void both_solvers_case(const int count, const std::uint64_t seed) {
    constexpr bool diag = Config.coupling == tdls::ArrowheadCoupling::Diagonal;
    for (int s = 0; s < count; ++s) {
        const auto p = tdls_tests::batch_problem<double>(Shape, diag, s, seed);
        const Run a = run<Shape, Config>(p), b = run_runtime<Shape, Config>(p);
        TDLS_CHECK(a.ok && b.ok);
        TDLS_CHECK(a.refused == b.refused);
        TDLS_CHECK(tdls_tests::same_bits(a.x, b.x));
    }
}

/// \brief Every pass width of a shape against one pass.
/// \tparam Shape shape
/// \tparam Base  base configuration
/// \tparam ws    pass widths
/// \param[in] seed generator seed
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Base, int... ws>
void passes_case(const std::uint64_t seed) {
    (same_case<Shape, Base, with_pass(Base, ws)>(6, seed + static_cast<std::uint64_t>(ws)), ...);
}

/// \brief Refusals and backward errors under a threshold configuration.
/// \tparam Shape  shape
/// \tparam Config configuration
/// \param[in]  count number of systems
/// \param[in]  seed  generator seed
/// \param[out] be    worst backward error
/// \return the number of refused blocks
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Config>
int refusals(const int count, const std::uint64_t seed, double& be) {
    constexpr bool diag = Config.coupling == tdls::ArrowheadCoupling::Diagonal;
    int refused         = 0;
    be                  = 0.0;
    for (int s = 0; s < count; ++s) {
        const auto p = tdls_tests::batch_problem<double>(Shape, diag, s, seed);
        const Run r  = run<Shape, Config>(p);
        TDLS_CHECK(r.ok);
        refused += r.refused;
        be = std::max(be, tdls_tests::backward_error(p.A.data(), r.x.data(), p.b.data(), p.n()));
    }
    return refused;
}

/// \brief MinTraffic against MinFlops under the row-major layout with the
/// dense coupling, where they condense differently: the same verdicts and
/// counts of refused blocks (the pivot check is the same), both backward
/// errors at the level of the reference, and the knob at work in A: the
/// blocks that MinTraffic leaves as stored and MinFlops does not are
/// exactly the accepted ones, where MinFlops writes U (a refused block
/// receives H_k in both, which may equal D_k: a singular block of one
/// unknown).
/// \tparam Shape shape
/// \tparam Base  base configuration (MinFlops, row-major, dense coupling)
/// \param[in] count number of systems
/// \param[in] seed  generator seed
template<ArrowheadShape Shape, ArrowheadLUppConfig<double> Base>
void condensation_case(const int count, const std::uint64_t seed) {
    constexpr auto Variant = min_traffic(Base);
    using Flops            = tdls::ArrowheadLUppSolverStatic<double, Shape, Base>;
    using Traffic          = tdls::ArrowheadLUppSolverStatic<double, Shape, Variant>;
    using Map              = typename Flops::storage_map;
    static_assert(Base.condensation == tdls::ArrowheadCondensation::MinFlops &&
                  Base.layout == tdls::MatrixLayout::RowMajor &&
                  Base.coupling == tdls::ArrowheadCoupling::Dense);
    std::vector<double> wf(Flops::workspace_size), wt(Traffic::workspace_size);
    int refused = 0, kept = 0;
    double be = 0.0;
    for (int s = 0; s < count; ++s) {
        const auto p   = tdls_tests::batch_problem<double>(Shape, false, s, seed);
        const auto M0  = tdls_tests::store_arrow<Map>(p);
        auto Mf        = M0;
        auto Mt        = M0;
        auto xf        = p.b;
        auto xt        = p.b;
        int rf         = 0;
        int rt         = 0;
        const bool okf = Flops::template solve_inplace<true, true, true>(Mf.data(), 1, wf.data(), 1,
                                                                         xf.data(), 1, rf);
        const bool okt = Traffic::template solve_inplace<true, true, true>(Mt.data(), 1, wt.data(),
                                                                           1, xt.data(), 1, rt);
        TDLS_CHECK(okf && okt);
        TDLS_CHECK(rf == rt);
        refused += rt;
        be = std::max(be, tdls_tests::backward_error(p.A.data(), xf.data(), p.b.data(), p.n()));
        be = std::max(be, tdls_tests::backward_error(p.A.data(), xt.data(), p.b.data(), p.n()));
        for (int k = 0; k < Shape.blocks; ++k) {
            bool same_f = true, same_t = true;
            for (int i = 0; i < Shape.block; ++i) {
                for (int j = 0; j < Shape.block; ++j) {
                    const auto e = static_cast<std::size_t>(Map::d(Shape, k, i, j));
                    same_f       = same_f && Mf[e] == M0[e];
                    same_t       = same_t && Mt[e] == M0[e];
                }
            }
            kept += same_t && !same_f ? 1 : 0;
        }
    }
    TDLS_CHECK_LE(be, 1e-12);
    TDLS_CHECK(kept == count * Shape.blocks - refused);
    // Floor: the injected blocks are refused, so that the second pass runs.
    TDLS_CHECK(refused >= 2 * (count / 3));
}

constexpr ArrowheadShape polycrystal{12, 6, 10, 6};
constexpr ArrowheadShape dense_shape{8, 6, 10, 0};
constexpr ArrowheadShape thin{3, 6, 8, 0};
constexpr ArrowheadShape iwan{6, 1, 24, 0};

} // namespace

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/rhs_pass_width") {
    passes_case<polycrystal, base(true, false), 1, 2, 3, 5, 12, 13>(900100);
    passes_case<polycrystal, base(true, true), 1, 2, 4, 7, 13>(900200);
    passes_case<dense_shape, base(false, false), 1, 2, 4, 9>(900300);
    passes_case<dense_shape, base(false, true), 1, 3, 8, 9>(900400);
    passes_case<thin, base(false, true), 1, 2, 4>(900500);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/gather_rhs") {
    same_case<polycrystal, base(true, false), with_gather(base(true, false))>(9, 901100);
    same_case<polycrystal, with_pass(base(true, true), 2),
              with_gather(with_pass(base(true, true), 2))>(9, 901200);
    same_case<dense_shape, with_pass(base(false, true), 3),
              with_gather(with_pass(base(false, true), 3))>(9, 901300);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/schur_in_place") {
    same_case<polycrystal, base(true, false), with_in_place(base(true, false))>(9, 902100);
    same_case<polycrystal, base(true, true), with_in_place(base(true, true))>(9, 902200);
    same_case<dense_shape, base(false, false), with_in_place(base(false, false))>(9, 902300);
    same_case<dense_shape, with_pass(base(false, true), 2),
              with_in_place(with_pass(base(false, true), 2))>(9, 902400);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/unroll_loops") {
    same_case<polycrystal, base(true, false), without_unroll(base(true, false))>(9, 903100);
    same_case<dense_shape, base(false, true), without_unroll(base(false, true))>(9, 903200);
    same_case<polycrystal, base(true, false), forbidden_unroll(base(true, false))>(9, 903300);
    same_case<dense_shape, base(false, true), forbidden_unroll(base(false, true))>(9, 903400);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/runtime_indices") {
    same_case<polycrystal, base(true, false), indexed(base(true, false))>(9, 904100);
    same_case<dense_shape, base(false, true), indexed(base(false, true))>(9, 904200);
    // The blocks eliminated in registers are single tiles of TiledLUpp,
    // whose kernel the knob governs.
    same_case<polycrystal, registers(base(true, false)), indexed(registers(base(true, false)))>(
        9, 904300);
    same_case<dense_shape, registers(base(false, true)), indexed(registers(base(false, true)))>(
        9, 904400);
    same_case<dense_shape, registers(base(false, false)), indexed(registers(base(false, false)))>(
        9, 904500);
    // The blocks as single tiles under the logical row interchanges, and
    // the border as a single tile: tile sizes of at least their dimensions.
    same_case<polycrystal, with_blocks(base(true, false), 0.01, 1e-12, 6, 12),
              indexed(with_blocks(base(true, false), 0.01, 1e-12, 6, 12))>(9, 904700);
    same_case<dense_shape, with_blocks(base(false, true), 0.01, 1e-12, 8, 8),
              indexed(with_blocks(base(false, true), 0.01, 1e-12, 8, 8))>(9, 904800);
    // The runtime solver ignores the knob.
    same_runtime_case<polycrystal, base(true, false), indexed(base(true, false))>(9, 904600);
    // Both code generation knobs of the loops reach the TiledLUpp solvers
    // of the blocks and of the border.
    static_assert(passes_codegen_on<polycrystal, base(true, false)>);
    static_assert(passes_codegen_on<polycrystal, indexed(base(true, false))>);
    static_assert(passes_codegen_on<polycrystal, without_unroll(base(true, false))>);
    static_assert(passes_codegen_on<polycrystal, forbidden_unroll(indexed(base(true, false)))>);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/inline_functions") {
    using tdls::CodegenPolicy;
    same_case<polycrystal, base(true, false),
              with_inlining(base(true, false), CodegenPolicy::Forced)>(9, 903500);
    same_case<dense_shape, base(false, true),
              with_inlining(base(false, true), CodegenPolicy::Forced)>(9, 903600);
    same_case<polycrystal, base(true, false),
              with_inlining(base(true, false), CodegenPolicy::Forbidden)>(9, 903700);
    same_case<dense_shape, registers(base(false, true)),
              with_inlining(registers(base(false, true)), CodegenPolicy::Forbidden)>(9, 903800);
    // The runtime solver follows the knob in the same way.
    same_runtime_case<polycrystal, base(true, false),
                      with_inlining(base(true, false), CodegenPolicy::Forced)>(9, 903900);
    same_runtime_case<dense_shape, base(false, true),
                      with_inlining(base(false, true), CodegenPolicy::Forbidden)>(9, 904000);
    // Each value selects its own copy of the two bodies and reaches the
    // TiledLUpp solvers of the blocks and of the border.
    static_assert(follows_inlining<polycrystal, base(true, false)>);
    static_assert(
        follows_inlining<polycrystal, with_inlining(base(true, false), CodegenPolicy::Forced)>);
    static_assert(
        follows_inlining<polycrystal, with_inlining(base(true, false), CodegenPolicy::Forbidden)>);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/condensation") {
    // Where the knob does not act, the same operations.
    same_case<polycrystal, base(true, false), min_traffic(base(true, false))>(9, 906100);
    same_case<polycrystal, base(true, true), min_traffic(base(true, true))>(9, 906200);
    same_case<dense_shape, base(false, true), min_traffic(base(false, true))>(9, 906300);
    same_case<dense_shape, with_pass(base(false, true), 3),
              min_traffic(with_pass(base(false, true), 3))>(9, 906400);
    same_case<polycrystal, registers(base(true, false)), min_traffic(registers(base(true, false)))>(
        9, 906500);
    same_case<dense_shape, registers(base(false, true)), min_traffic(registers(base(false, true)))>(
        9, 906600);
    // Under the row-major layout with the dense coupling, every path.
    condensation_case<dense_shape, base(false, false)>(12, 906700);
    condensation_case<dense_shape, with_pass(base(false, false), 3)>(12, 906800);
    condensation_case<dense_shape, with_gather(base(false, false))>(12, 906900);
    condensation_case<dense_shape, with_in_place(base(false, false))>(12, 907000);
    condensation_case<dense_shape, without_unroll(base(false, false))>(12, 907100);
    condensation_case<dense_shape, registers(base(false, false))>(12, 907200);
    condensation_case<dense_shape, registers(with_pass(base(false, false), 2))>(12, 907300);
    condensation_case<thin, base(false, false)>(12, 907400);
    condensation_case<iwan, base(false, false)>(12, 907500);
    condensation_case<iwan, registers(base(false, false))>(12, 907600);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/condensation_pivot_threshold") {
    double be0 = 0, be1 = 0, be2 = 0;
    const int r0 = refusals<polycrystal, with_threshold(base(true, false), 0.0)>(12, 904100, be0);
    const int r1 = refusals<polycrystal, base(true, false)>(12, 904100, be1);
    const int r2 = refusals<polycrystal, with_threshold(base(true, false), 1.0)>(12, 904100, be2);
    // 0 refuses only the singular blocks, one per third system of the
    // batch; the pivot-poor blocks then pass, with their growth.
    TDLS_CHECK(r0 == 4);
    TDLS_CHECK(r1 >= r0 + 4);
    TDLS_CHECK(r2 >= r1);
    TDLS_CHECK_LE(be1, 1e-12);
    TDLS_CHECK_LE(be2, 1e-12);
    // The pivot-poor blocks kept at 0 grow the error, within bounds here.
    TDLS_CHECK_LE(be0, 1e-8);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/block_pivot_search") {
    using tdls::PivotSearchPolicy;
    static_assert(ArrowheadLUppConfig<double>{}.block_pivot_search == PivotSearchPolicy::InTile);
    static_assert(passes_search_on<polycrystal, base(true, false)>);
    static_assert(passes_search_on<polycrystal, with_search(base(true, false),
                                                            PivotSearchPolicy::InColumnDeferred)>);
    static_assert(passes_search_on<polycrystal, with_search(base(true, false),
                                                            PivotSearchPolicy::InColumnImmediate)>);
    // Blocks of 6 in tiles of 2: the search of the whole column refuses
    // fewer of them.
    constexpr auto tiles     = with_blocks(base(false, false), 0.1, 1e-12, 2, 8);
    constexpr auto deferred  = with_search(tiles, PivotSearchPolicy::InColumnDeferred);
    constexpr auto immediate = with_search(tiles, PivotSearchPolicy::InColumnImmediate);
    double be_tile = 0, be_column = 0;
    const int in_tile   = refusals<dense_shape, tiles>(60, 907700, be_tile);
    const int in_column = refusals<dense_shape, deferred>(60, 907700, be_column);
    TDLS_CHECK(in_column < in_tile);
    TDLS_CHECK_LE(be_tile, 1e-12);
    TDLS_CHECK_LE(be_column, 1e-12);
    // The deferred search fuses its multiply-adds where the target can.
    // Elsewhere both searches of the whole column leave the same bits.
    constexpr bool same_rounding = !tdls::detail::has_fused_multiply_add<double>;
    if constexpr (same_rounding) same_case<dense_shape, deferred, immediate>(12, 907800);
    both_solvers_case<dense_shape, deferred>(12, 907900);
    both_solvers_case<dense_shape, immediate>(12, 908000);
    // A block in one tile: the search changes nothing.
    constexpr auto one_tile = with_blocks(base(true, false), 0.01, 1e-12, 6, 12);
    if constexpr (same_rounding)
        same_case<polycrystal, one_tile,
                  with_search(one_tile, PivotSearchPolicy::InColumnDeferred)>(9, 908100);
    same_case<polycrystal, registers(one_tile),
              with_search(registers(one_tile), PivotSearchPolicy::InColumnImmediate)>(9, 908200);
}

TDLS_TEST_CASE("arrowheadlupp/bridge/config_knobs/blocks_and_border") {
    double be = 0;
    (void)refusals<polycrystal, with_blocks(base(true, false), 1.0, 1e-12, 3, 3)>(12, 905100, be);
    TDLS_CHECK_LE(be, 1e-12);
    (void)refusals<polycrystal, with_blocks(base(true, true), 0.1, 1e-6, 2, 4)>(12, 905200, be);
    TDLS_CHECK_LE(be, 1e-12);
    (void)refusals<dense_shape, with_blocks(base(false, false), 0.5, 1e-10, 6, 8)>(12, 905300, be);
    TDLS_CHECK_LE(be, 1e-12);
    (void)refusals<thin, with_blocks(base(false, true), 0.01, 1e-12, 1, 1)>(12, 905400, be);
    TDLS_CHECK_LE(be, 1e-12);
}

TDLS_TEST_MAIN
