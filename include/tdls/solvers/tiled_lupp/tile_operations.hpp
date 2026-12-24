#ifndef TDLS_SOLVERS_TILED_LUPP_TILE_OPERATIONS_HPP
#define TDLS_SOLVERS_TILED_LUPP_TILE_OPERATIONS_HPP



/// \file
/// \brief LU register-tile micro-kernel of the TiledLUpp solver family.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// TiledLUppTileOperations extends the shared TileOperations of solvers/tile_operations.hpp
/// with the elimination kernel of the family, whose factored format
/// stores the RECIPROCAL of each pivot on the diagonal. Tile storage,
/// extent bounding and the `unroll_loops` knob follow the shared
/// header.



#include <tdls/core/macros.hpp>
#include <tdls/core/target.hpp>
#include <tdls/solvers/tile_operations.hpp>



// clang reports a forced unrolling that the optimizer could not perform
// through -Wpass-failed. The unrolling requested by TDLS_FORCE_UNROLL is
// a performance hint: a failed hint does not affect correctness. The
// suppression is scoped to this header and to that warning only.
#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace tdls {



/// \brief tile_size x tile_size register-tile micro-kernels of the TiledLUpp
/// solvers: the shared kernels plus the LU column elimination.
/// \tparam T            scalar type
/// \tparam tile_size    tile size (int, row stride of the register tiles)
/// \tparam unroll_loops unroll knob, forwarded from the TiledLUpp solver configuration
/// \tparam inline_functions inlining knob, forwarded from the TiledLUpp solver configuration:
///         it names the copy of the kernels (see solvers/foreach_inlining_policy.inc)
template<typename T, int tile_size, CodegenPolicy unroll_loops, CodegenPolicy inline_functions>
struct TiledLUppTileOperations;



} // namespace tdls

/// Body file compiled once per value of inline_functions (see
/// solvers/foreach_inlining_policy.inc).
#define TDLS_DETAIL_INLINING_BODY "tdls/solvers/tiled_lupp/tile_operations_body.inc"
#include <tdls/solvers/foreach_inlining_policy.inc>
#undef TDLS_DETAIL_INLINING_BODY

#if defined(TDLS_DETAIL_COMPILER_CLANG)
#pragma clang diagnostic pop
#endif



#endif // TDLS_SOLVERS_TILED_LUPP_TILE_OPERATIONS_HPP
