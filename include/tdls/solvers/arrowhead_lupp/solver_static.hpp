#ifndef TDLS_SOLVERS_ARROWHEAD_LUPP_SOLVER_STATIC_HPP
#define TDLS_SOLVERS_ARROWHEAD_LUPP_SOLVER_STATIC_HPP



/// \file
/// \brief Compile-time-shape solver of arrowhead (bordered block-diagonal)
/// systems by static condensation, built on TiledLUpp.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The system has B border unknowns first, then NB blocks of S unknowns:
///
///     [ Abb  Ab0  Ab1 ... ] [xb]   [yb]
///     [ A0b  D0           ] [x0]   [y0]
///     [ A1b       D1      ] [x1] = [y1]
///     [ ...           ... ] [..]   [..]
///
/// Two blocks never couple. The solver reads only the entries of this
/// pattern: the zeros are never read, so they need not be stored (see
/// storage_map.hpp).
///
/// Algorithm. First pass, per block k:
///   1. D_k is copied into a local array and factored by TiledLUpp, a
///      TiledLUppSolverStatic of dimension S.
///   2. The pivots are checked on the factors: no multiplier of the
///      elimination of the block exceeds 1 / condensation_pivot_threshold,
///      for its own rows (L) and for the border rows that share its
///      columns (M = Cb U^-1). A block that fails, singular included, is
///      refused and left untouched for the second pass.
///   3. Otherwise the block is condensed: its contribution goes to the
///      Schur complement of the border, its recovery data in place of A_kb
///      and y_k (see below; none for the canonical solves).
/// Second pass, only when blocks were refused, in the workspace: each
/// refused block is eliminated together with the border rows, by partial
/// pivoting over its S rows and the B border rows. A border row may serve
/// as pivot; a row of the block then takes its place in the border. A
/// column whose best candidate does not reach BlockSolver::singular_floor
/// makes the matrix singular: every candidate is zero, subnormal or a
/// NaN. So does an infinite candidate. The border keeps B rows whatever
/// the number of refused blocks. Its rows carry their couplings to the
/// refused blocks still to come through a mixing matrix T (B x S under the
/// diagonal coupling, B x B otherwise).
/// Each refused block leaves x_k = c_k - G_k xb - H_k w, where w gathers
/// the couplings A_bj x_j of the refused blocks after it.
/// Then the border system (B x B) is solved by TiledLUpp, a
/// TiledLUppSolverStatic of dimension B, and the blocks are recovered,
/// the last one first.
///
/// Condensation of an accepted block, per layout:
///   - column-major, in one pass: the forward stage U^-T [A_kb | y_k] of
///     the solve (TiledLUpp's forward_inplace_multirhs) holds the border
///     multipliers of the check; the backward stage completes
///     W_k = D_k^-1 [A_kb | y_k], stored in place of A_kb and y_k; the
///     Schur complement receives -A_bk W_k; x_k = W_k(:, B) - W_k(:, 0:B) xb;
///   - row-major, diagonal coupling, or dense coupling under
///     ArrowheadCondensation::MinTraffic (and column-major in several
///     passes): the same with the whole solve, the check computing
///     M = Cb U^-1 apart;
///   - row-major, dense coupling under ArrowheadCondensation::MinFlops,
///     the default: V_k = L^-1 P [A_kb | y_k], the forward stage alone, is
///     stored in place of A_kb and y_k, U in the upper triangle of D_k; the
///     Schur complement receives -M V_k (M from the check: A_bk D_k^-1 =
///     M L^-1 P); x_k = U^-1 (V_k(:, B) - V_k(:, 0:B) xb).
///
/// A refused block costs the second pass, never a failure: the solver
/// succeeds whenever the full matrix is invertible, rounding aside. Like
/// TiledLUpp, the solver declares singular a matrix that holds a NaN or an
/// infinite: a multiplier that is not finite fails the pivot check, its
/// block goes to the second pass, and no pivot that is not finite is
/// accepted, there or in the border system. The second pass skips a row
/// whose multiplier is exactly zero, so such a value of a pivot row would
/// not spread to that row: it refuses a pivot row that holds one. The
/// right-hand side and the recovery data are not tested: a true return is
/// no proof of a finite solution.
///
/// On exit y holds the solution. A holds the recovery data in place of
/// A_kb, and in place of D_k for the refused blocks and, under the
/// row-major layout with the dense coupling and MinFlops, for the accepted
/// ones too;
/// with schur_in_place, the coupled border rows of A hold the Schur
/// complement of the accepted blocks. The other entries are only read.
/// The canonical solves recover nothing and store no recovery data: they
/// write in A only the Schur complement under schur_in_place and,
/// streamed, the refused blocks. Without schur_in_place, a stored A thus
/// comes out unchanged and serves the next columns.
///
/// The caller pre-offsets every remote pointer with the system index and
/// passes a runtime stride, as for the other families, or a stride known
/// at compile time as a template argument (see tdls::dynamic_stride); the
/// `internal_rhs` / `internal_work` / `internal_matrix` template booleans
/// declare a caller-local array instead (stride ignored). The workspace
/// holds the front of the second pass: it is touched only when blocks are
/// refused.
///
/// Streamed blocks. The *_streamed entry points take the blocks from a
/// provider, called exactly once per block and in order when the solver
/// condenses it, instead of reading them from A: the caller stores only
/// the border, and the provider writes every entry of the block, zeros
/// included, in the working arrays of the solver (StreamedBlock). A
/// refused block is stored as given for the second pass. The arithmetic
/// is that of the stored path, bit for bit when the compiler contracts
/// multiply-adds alike in the two paths (-ffp-contract=off, or
/// --fmad=false for nvcc, guarantees it; GCC with -march=native does
/// not). The streamed path is selected at compile time: the stored entry
/// points keep their signatures and their code. The entry points are
/// noexcept: the provider must not throw.



#include <cmath>
#include <type_traits>
#include <utility>

#include <tdls/core/macros.hpp>
#include <tdls/core/math.hpp>
#include <tdls/core/target.hpp>
#include <tdls/solvers/arrowhead_lupp/config.hpp>
#include <tdls/solvers/arrowhead_lupp/storage_map.hpp>
#include <tdls/solvers/tiled_lupp/solver_static.hpp>



// The unrolling requested by TDLS_FORCE_UNROLL is a performance hint: a
// failed or misplaced one does not affect correctness. clang reports a
// forced unrolling that the optimizer could not perform through
// -Wpass-failed (clang 12 does, on the multiplier pass). nvcc 12.0 places
// the _Pragma of a loop nested in the body of another TDLS_ARROW_LUPP_FOR,
// a macro argument, before the enclosing statement, and reports #20058
// ("the #pragma unroll must precede a loop"); nvcc 12.9 and 13.0 place it
// on the loop. Both suppressions are scoped to this header and to those
// warnings only.
#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif
#if defined(TDLS_DETAIL_COMPILER_NVCC)
#pragma nv_diagnostic push
#pragma nv_diag_suppress 20058
#endif

namespace tdls {



/* Addressing macros. They expand inside member functions where the
   parameter names (A, A_stride, y, rhs_stride, work, work_stride), the
   residency template booleans and the class constants are in scope.
   #undef'd at the end of this header. */

/// \def TDLS_ARROW_LUPP_A
/// \brief Stored entry at index idx of the matrix: contiguous under
/// internal residency, strided otherwise.
#define TDLS_ARROW_LUPP_A(idx) A[internal_matrix ? unsigned(idx) : TDLS_STRIDED(idx, A_stride)]
/// \def TDLS_ARROW_LUPP_Y
/// \brief Entry i of the right-hand side and solution: contiguous under
/// internal residency, strided otherwise.
#define TDLS_ARROW_LUPP_Y(i) y[internal_rhs ? unsigned(i) : TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_ARROW_LUPP_YW
/// \brief Entry i of column m of the right-hand sides and solutions:
/// columns of dimension contiguous entries under internal residency,
/// xcol_stride-strided columns otherwise. The function declares ycols,
/// its number of columns: with one, m is ignored and the macro is
/// TDLS_ARROW_LUPP_Y exactly.
#define TDLS_ARROW_LUPP_YW(m, i)                                                                   \
    y[internal_rhs ? unsigned((ycols == 1 ? 0 : (m)) * dimension + (i))                            \
                   : TDLS_STRIDED(i, rhs_stride) +                                                 \
                         (ycols == 1 ? std::size_t(0) : TDLS_STRIDED_WIDE(m, xcol_stride))]
/// \def TDLS_ARROW_LUPP_W
/// \brief Entry e of the workspace: contiguous under internal residency,
/// strided otherwise.
#define TDLS_ARROW_LUPP_W(e) work[internal_work ? unsigned(e) : TDLS_STRIDED(e, work_stride)]
/// \def TDLS_ARROW_LUPP_F
/// \brief Entry (r, c) of the front of the second pass, row-major at the
/// start of the workspace, fcols columns per row.
#define TDLS_ARROW_LUPP_F(r, c) TDLS_ARROW_LUPP_W((r) * fcols + (c))
/// \def TDLS_ARROW_LUPP_SIDED
/// \brief Under the side dispatch of nvc++ (TDLS_TARGET_GPU), when the host
/// and the device choose differently (sided), returns the call, the
/// variadic argument, run by the solver of the side of the code: SolverGpu
/// on the device, SolverCpu on the host; nothing elsewhere and in constant
/// expressions.
#if defined(TDLS_DETAIL_SIDE_DISPATCH)
#define TDLS_ARROW_LUPP_SIDED(...)                                                                 \
    if constexpr (sided) {                                                                         \
        if (!std::is_constant_evaluated()) {                                                       \
            if (detail::on_device_side()) return SolverGpu::__VA_ARGS__;                           \
            return SolverCpu::__VA_ARGS__;                                                         \
        }                                                                                          \
    }
#else
#define TDLS_ARROW_LUPP_SIDED(...)
#endif
/// \def TDLS_ARROW_LUPP_FOR
/// \brief `for (int i = first; i < last; ++i) { body }` under the unroll
/// policy of the configuration: the three-branch `if constexpr` of the
/// other families, the forced-unroll pragma lexically present in the
/// first branch, none in the second, the pragma that forbids the unrolling
/// in the third. The body is the variadic argument.
#define TDLS_ARROW_LUPP_FOR(i, first, last, ...)                                                   \
    if constexpr (Config.unroll_loops == CodegenPolicy::Forced) {                                  \
        TDLS_FORCE_UNROLL                                                                          \
        for (int i = (first); i < (last); ++i) {                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    } else if constexpr (Config.unroll_loops == CodegenPolicy::CompilerChoice) {                   \
        for (int i = (first); i < (last); ++i) {                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    } else {                                                                                       \
        TDLS_NO_UNROLL                                                                             \
        for (int i = (first); i < (last); ++i) {                                                   \
            __VA_ARGS__                                                                            \
        }                                                                                          \
    }



namespace detail {

/// \brief Block k of a streamed solve of ArrowheadLUppSolverStatic
/// (ArrowheadLUppSolverStatic::StreamedBlock): the working arrays of the
/// solver themselves, which the caller fills through the accessors when
/// the solver asks for the block; the factorization and the solve then
/// run in place. Only a save is copied (D_k, and [A_kb | y_k] when the
/// column-major check reads the forward stage), to store a refused
/// block as given. Entries in logical order whatever the
/// layout and the storage. The arrays come uninitialized, or holding
/// another block: the caller writes every entry, zeros included, by
/// assignment.
/// \tparam T    scalar type
/// \tparam S    unknowns of a block
/// \tparam B    border unknowns
/// \tparam col  column-major layout
/// \tparam diag diagonal coupling
template<typename T, int S, int B, bool col, bool diag>
struct ArrowheadStreamedBlock {
    T Dl[S * S];             ///< D_k in the layout of the factorization
    T W[(B + 1) * S];        ///< [A_kb | y_k], column c at c * S
    T Abk[diag ? S : B * S]; ///< A_bk: coupled rows (diagonal) or B x S (dense)
    /// \param[in] i row of the block
    /// \param[in] j column of the block
    /// \return entry (i, j) of D_k
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE constexpr T& d(const int i, const int j) noexcept {
        return Dl[col ? j * S + i : i * S + j];
    }
    /// \param[in] i row of the block
    /// \param[in] c border column
    /// \return entry (i, c) of A_kb
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE constexpr T& akb(const int i, const int c) noexcept {
        return W[c * S + i];
    }
    /// \param[in] i row of the block
    /// \return entry i of y_k, the right-hand side on the rows of the
    ///         block
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE constexpr T& y(const int i) noexcept {
        return W[B * S + i];
    }
    /// \param[in] i row and column of the block
    /// \return the coupling A_bk(coupling_row + i, i) (diagonal coupling)
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE constexpr T& coupling(const int i) noexcept {
        return Abk[i];
    }
    /// \param[in] r border row
    /// \param[in] i column of the block
    /// \return entry (r, i) of A_bk (dense coupling)
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE constexpr T& abk(const int r, const int i) noexcept {
        return Abk[r * S + i];
    }
};


/// \brief Block k of a recomputed solve (solve_inplace_recomputed,
/// solve_inplace_recomputed_or_tangent): a StreamedBlock, the same
/// accessors, and whether the solver asks for the block again, in its
/// recovery. A provider taking a StreamedBlock& serves too; one taking a
/// RecomputedBlock&, or auto&, reads the flag. The streamed entry points
/// keep the StreamedBlock alone, so that their code is that of a solver
/// without the recomputed ones.
/// \tparam T    scalar type
/// \tparam S    unknowns of a block
/// \tparam B    border unknowns
/// \tparam col  column-major layout
/// \tparam diag diagonal coupling
template<typename T, int S, int B, bool col, bool diag>
struct ArrowheadRecomputedBlock : ArrowheadStreamedBlock<T, S, B, col, diag> {
    /// Set when the solver asks for the block again, in its recovery: the
    /// provider may then skip what it accumulates once per pass, a
    /// residual for instance. False while it condenses the block.
    bool recovery = false;
};

/// \brief Outcome of ArrowheadLUppSolverStatic::solve_inplace_streamed_or_tangent.
enum class ArrowheadStreamedOutcome {
    solved,  ///< y holds the solution (converged() returned false)
    tangent, ///< converged: x holds the canonical border columns, y
             ///< intermediate values
    singular ///< the matrix is singular
};

/// \brief Outcome of ArrowheadLUppSolverStatic::solve_inplace_recomputed and
/// solve_inplace_recomputed_or_tangent.
enum class ArrowheadRecomputedOutcome {
    solved,   ///< y holds the solution
    tangent,  ///< converged (solve_inplace_recomputed_or_tangent): x holds
              ///< the tangent columns, y is untouched
    singular, ///< the matrix is singular; y is untouched
    deferred  ///< more blocks refused than the capacity of the store; y is
              ///< untouched, for a solve that stores them
              ///< (solve_inplace_streamed)
};

} // namespace detail



template<typename T, ArrowheadShape Shape, ArrowheadLUppConfig<T> Config>
struct ArrowheadLUppSolverStatic;

namespace detail {

/// \brief Body of ArrowheadLUppSolverStatic: one partial specialization per value of
/// the inline_functions knob, from solver_static_body.inc.
/// \tparam T                scalar type
/// \tparam Shape            shape of the matrix
/// \tparam Config           configuration
/// \tparam inline_functions inlining policy of the copy
template<typename T, ArrowheadShape Shape, ArrowheadLUppConfig<T> Config,
         CodegenPolicy inline_functions>
struct ArrowheadLUppSolverStaticImpl {
    static_assert(detail::is_transformation_policy(inline_functions),
                  "ArrowheadLUppSolverStatic: inline_functions must be Forced, CompilerChoice or "
                  "Forbidden");
};

} // namespace detail

} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/arrowhead_lupp/solver_static_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

namespace tdls {

/// \brief Arrowhead solver with a compile-time shape.
/// \tparam T      scalar type (float, double or long double)
/// \tparam Shape  shape of the matrix (valid for the storage and the
///                coupling of Config)
/// \tparam Config configuration (see ArrowheadLUppConfig)
///
/// The constants and the functions come from the base class, the copy of the body
/// that `Config.inline_functions` names (see solvers/foreach_inlining_policy.inc).
template<typename T, ArrowheadShape Shape, ArrowheadLUppConfig<T> Config>
struct ArrowheadLUppSolverStatic
    : detail::ArrowheadLUppSolverStaticImpl<T, Shape, Config, Config.inline_functions> {};



#undef TDLS_ARROW_LUPP_A
#undef TDLS_ARROW_LUPP_Y
#undef TDLS_ARROW_LUPP_YW
#undef TDLS_ARROW_LUPP_W
#undef TDLS_ARROW_LUPP_F
#undef TDLS_ARROW_LUPP_FOR
#undef TDLS_ARROW_LUPP_SIDED



} // namespace tdls

#if defined(TDLS_DETAIL_COMPILER_NVCC)
#pragma nv_diagnostic pop
#endif
#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic pop
#endif



#endif // TDLS_SOLVERS_ARROWHEAD_LUPP_SOLVER_STATIC_HPP
