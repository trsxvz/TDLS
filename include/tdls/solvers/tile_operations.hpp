#ifndef TDLS_SOLVERS_TILE_OPERATIONS_HPP
#define TDLS_SOLVERS_TILE_OPERATIONS_HPP



/// \file
/// \brief Register-tile micro-kernels shared by the solver families.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// A tile is a tile_size x tile_size register array with row stride
/// tile_size; partial (trailing) tiles use the same storage with extent
/// template parameters bounding every loop, so phantom slots are never
/// read or written and cost nothing.
///
/// These operate on register arrays only. Remote-memory movement lives
/// in the solvers, next to the addressing macros. Family-specific
/// kernels extend this struct in their own header.
///
/// Every loop is subject to the `unroll_loops` knob of the family
/// configuration: with it, the loops must effectively unroll or the
/// tiles are demoted to local memory on GPU backends; without it, no
/// pragma is emitted at all.
///
/// Every kernel is subject to the `inline_functions` knob too: the body
/// of the struct lives in tile_operations_body.inc, compiled once per
/// value of the knob (see solvers/foreach_inlining_policy.inc).



#include <tdls/core/macros.hpp>
#include <tdls/core/target.hpp>
#include <tdls/solvers/options.hpp>



// clang reports a forced unrolling that the optimizer could not perform
// through -Wpass-failed. The unrolling requested by TDLS_FORCE_UNROLL is
// a performance hint: a failed hint does not affect correctness. The
// suppression is scoped to this header and to that warning only.
#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace tdls {



/// \brief tile_size x tile_size register-tile micro-kernels shared by the
/// solver families.
/// \tparam T            scalar type
/// \tparam tile_size    tile size (int, row stride of the register tiles)
/// \tparam unroll_loops unroll knob, forwarded from the solver configuration
/// \tparam inline_functions inlining knob, forwarded from the solver configuration:
///         it names the copy of the kernels (see solvers/foreach_inlining_policy.inc)
template<typename T, int tile_size, CodegenPolicy unroll_loops, CodegenPolicy inline_functions>
struct TileOperations;



} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/tile_operations_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic pop
#endif



#endif // TDLS_SOLVERS_TILE_OPERATIONS_HPP
