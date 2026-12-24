#ifndef TDLS_SOLVERS_ARROWHEAD_LUPP_SOLVER_DYNAMIC_HPP
#define TDLS_SOLVERS_ARROWHEAD_LUPP_SOLVER_DYNAMIC_HPP



/// \file
/// \brief Runtime-shape variant of the ArrowheadLUpp solver.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Same algorithm as ArrowheadLUppSolverStatic (solver_static.hpp): static
/// condensation of the blocks with the pivot check, second pass of the
/// refused blocks, border solve, recovery. The difference is that the
/// shape is a runtime function argument instead of a template argument.
/// The storage, the coupling, the layout and the knobs stay compile-time.
/// The blocks and the border are solved by TiledLUppSolverDynamic.
///
/// Deliberate differences with the compile-time solver:
///   - No local array: a device has no array of runtime size. Every
///     temporary of the solver (the copy of a block, its border
///     multipliers, the solved right-hand sides, the accumulated Schur
///     complement, the border system...) lives in the workspace, of
///     workspace_size(shape) entries, and the pivots of the blocks and of
///     the border in a caller array of pivot_size(shape) ints.
///   - No residency booleans and no unroll pragma: every array is a
///     pointer plus a stride, and the unroll_loops and runtime_indices
///     knobs are ignored, their values still checked.
///   - A streamed block (StreamedBlock) is a view of the workspace, where
///     the provider writes every entry of the block, zeros included, and
///     the solver factors and solves it;
///     the streamed entry points need streamed_workspace_size(shape)
///     entries: the block is written where the stored path copies it, and
///     A_bk under the dense coupling and the copies that restore a refused
///     block come after the areas of the stored path.
///     The provider must not throw: the entry points are noexcept.
///
/// For equal shapes and configurations, the results are bitwise identical
/// to the compile-time solver: the arithmetic sequence is the same, only
/// the addressing and the loop mechanics differ. A compiler that fuses
/// multiplications and additions differently in the two (GCC with
/// -march=native does) changes the last bits. -ffp-contract=off
/// (--fmad=false for nvcc) keeps them identical.
///
/// The compile-time solver is the performance path; this variant is the
/// flexibility path (shapes unknown at compile time, faster builds).
///
/// Preconditions: a workspace and a pivot array of the sizes above. The
/// entry points check the shape first, valid(shape, nrhs), and return
/// false on a shape they reject. An rhs_pass_width above border + nrhs
/// counts as border + nrhs, one pass (the compile-time solver rejects a
/// width above border + 1, its border being known). Element offsets,
/// index times stride, are computed in 64-bit arithmetic.



#include <limits>

#include <tdls/core/macros.hpp>
#include <tdls/core/math.hpp>
#include <tdls/solvers/arrowhead_lupp/config.hpp>
#include <tdls/solvers/arrowhead_lupp/storage_map.hpp>
#include <tdls/solvers/tiled_lupp/solver_dynamic.hpp>



namespace tdls {



/* Addressing macros. They expand inside member functions where the
   parameter names (A, A_stride, y, rhs_stride, work, work_stride, piv,
   piv_stride) are in scope. #undef'd at the end of this header. */

/// \def TDLS_ARROW_LUPP_DYN_A
/// \brief Strided stored entry at index idx of the matrix.
#define TDLS_ARROW_LUPP_DYN_A(idx) A[TDLS_STRIDED(idx, A_stride)]
/// \def TDLS_ARROW_LUPP_DYN_Y
/// \brief Strided entry i of the right-hand side and solution.
#define TDLS_ARROW_LUPP_DYN_Y(i) y[TDLS_STRIDED(i, rhs_stride)]
/// \def TDLS_ARROW_LUPP_DYN_YW
/// \brief Strided entry i of column m of the right-hand sides and
/// solutions. The function declares ycols, its number of columns when
/// fixed at compile time (0 otherwise): with one, m is ignored and the
/// macro is TDLS_ARROW_LUPP_DYN_Y exactly.
#define TDLS_ARROW_LUPP_DYN_YW(m, i)                                                               \
    y[TDLS_STRIDED(i, rhs_stride) +                                                                \
      (ycols == 1 ? std::size_t(0) : TDLS_STRIDED_WIDE(m, xcol_stride))]
/// \def TDLS_ARROW_LUPP_DYN_W
/// \brief Strided entry e of the workspace.
#define TDLS_ARROW_LUPP_DYN_W(e) work[TDLS_STRIDED(e, work_stride)]
/// \def TDLS_ARROW_LUPP_DYN_F
/// \brief Entry (r, c) of the front of the second pass, row-major at the
/// start of the workspace.
#define TDLS_ARROW_LUPP_DYN_F(r, c) TDLS_ARROW_LUPP_DYN_W((r) * front_cols + (c))
/// \def TDLS_ARROW_LUPP_DYN_LU
/// \brief Entry (i, j) of the factors of the block in the workspace, by
/// rows (physical_solve).
#define TDLS_ARROW_LUPP_DYN_LU(i, j) TDLS_ARROW_LUPP_DYN_W(o.Dl + (i) * S + (j))
/// \def TDLS_ARROW_LUPP_DYN_RC
/// \brief Entry i of column c of the right-hand sides of the block in the
/// workspace (physical_solve).
#define TDLS_ARROW_LUPP_DYN_RC(c, i) TDLS_ARROW_LUPP_DYN_W(o.W + (c) * S + (i))



namespace detail {

/// \brief Body of ArrowheadLUppSolverDynamic: one partial specialization per value of the
/// inline_functions knob, from solver_dynamic_body.inc.
/// \tparam T                scalar type
/// \tparam Config           configuration
/// \tparam inline_functions inlining policy of the copy
template<typename T, ArrowheadLUppConfig<T> Config, CodegenPolicy inline_functions>
struct ArrowheadLUppSolverDynamicImpl {
    static_assert(detail::is_transformation_policy(inline_functions),
                  "ArrowheadLUppSolverDynamic: inline_functions must be Forced, CompilerChoice or "
                  "Forbidden");
};

} // namespace detail

} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/arrowhead_lupp/solver_dynamic_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

namespace tdls {

/// \brief Arrowhead solver with a runtime shape.
/// \tparam T      scalar type (float, double or long double)
/// \tparam Config configuration (see ArrowheadLUppConfig)
///
/// The constants and the functions come from the base class, the copy of the body
/// that `Config.inline_functions` names (see solvers/foreach_inlining_policy.inc).
template<typename T, ArrowheadLUppConfig<T> Config>
struct ArrowheadLUppSolverDynamic
    : detail::ArrowheadLUppSolverDynamicImpl<T, Config, Config.inline_functions> {};



#undef TDLS_ARROW_LUPP_DYN_A
#undef TDLS_ARROW_LUPP_DYN_Y
#undef TDLS_ARROW_LUPP_DYN_YW
#undef TDLS_ARROW_LUPP_DYN_W
#undef TDLS_ARROW_LUPP_DYN_F
#undef TDLS_ARROW_LUPP_DYN_LU
#undef TDLS_ARROW_LUPP_DYN_RC



} // namespace tdls



#endif // TDLS_SOLVERS_ARROWHEAD_LUPP_SOLVER_DYNAMIC_HPP
