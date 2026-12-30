#ifndef TDLS_SOLVERS_TILED_LUPP_CONFIG_HPP
#define TDLS_SOLVERS_TILED_LUPP_CONFIG_HPP



/// \file
/// \brief Compile-time configuration of the TiledLUpp solver family.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// Every knob is a member of the TiledLUppConfig aggregate. A constexpr
/// instance of it is passed as the `Config` non-type template argument
/// of the TiledLUpp solvers. The default-constructed value carries the
/// tuned defaults; a caller overrides individual knobs with designated
/// initializers, in declaration order:
///
///   constexpr auto config = tdls::TiledLUppConfig<double>{.tile_size = 4};
///
/// The aggregate is a structural type, as class-type non-type template
/// parameters require: every member is public, and two configurations
/// with equal members name the same solver instantiation. The
/// floating-point knobs are held as tdls::StructuralReal values: exact,
/// built and read back implicitly, and admissible as template arguments
/// on every compiler supporting class-type template parameters (a
/// plain floating-point member would need P1907R1, absent from GCC 10
/// and from every nvcc before CUDA 13.0).



#include <limits>
#include <type_traits>

#include <tdls/core/macros.hpp>
#include <tdls/core/structural_real.hpp>
#include <tdls/solvers/options.hpp>



namespace tdls {



/// \brief Compile-time knobs of the TiledLUpp solvers, carrying the tuned
/// defaults.
/// \tparam T scalar type (float, double or long double)
template<typename T>
struct TiledLUppConfig {

    /// Tile extent: the matrix is processed as a grid of tile_size x
    /// tile_size register tiles. This is the main performance axis of the
    /// solvers. Tune it per system dimension: the optimum measured in
    /// tfelGPU, the source project, depends on N. On an RTX 5080, one
    /// thread per system inside implicit MFront behaviours (N = 12 to 19,
    /// double), tiles of 4 or 5 were the fastest, and 3 was up to 28 %
    /// slower at N = 19 (tile 4, left-looking, best there); 4, the default
    /// (3 up to version 0.3.0). Both TiledLUpp solvers
    /// only require tile_size >= 1. The tile size may exceed the
    /// dimension (the grid is then a single partial tile), and
    /// tile_size = 1 degenerates into an untiled scalar elimination.
    int tile_size = 4;

    /// Elimination schedule of the tiled factorization, see Schedule.
    Schedule schedule = Schedule::RightLooking;

    /// Row interchanges of the partial pivoting. Both values run the same
    /// tiled elimination, with the tile size, the schedule and the pivots
    /// of the configuration. They differ by where the rows are stored.
    ///
    /// Logical, the default: rows never move in the stored matrix, the pivot
    /// array maps each position to its row, and the tiles go back to the
    /// rows it gives, an index known at run time only.
    ///
    /// Physical: the two rows of an interchange are exchanged in the stored
    /// matrix, as in LAPACK. Row i of the pivoted order is stored at row i,
    /// the tiles are read and written at fixed rows, and the pivot array
    /// holds the interchanges: piv[j] is the row exchanged with row j at
    /// step j. The factors agree bitwise with those of Logical, rows
    /// reordered, and so do the solutions. An interchange moves two whole
    /// rows of the matrix, where Logical moves two integers. This knob is
    /// the format of the factors: a substitution takes the value of the
    /// factorization it reads (see same_factor_format).
    ///
    /// On GPU, a caller-local matrix is indexed at run time under both
    /// values, through the pivot array or by the rows of an interchange: it
    /// lives in the local memory of the thread.
    ///
    /// A single tile (a tile_size of at least N) keeps it in registers
    /// under both values, under runtime_indices = Tested. The compile-time
    /// solver eliminates it with one kernel, on caller-local arrays: the
    /// rows are exchanged as in LAPACK, each through a test of every row
    /// index against the pivot row under Tested, so that once the loops
    /// are unrolled every index is known at compile time. A caller-local
    /// matrix, its pivots and its right-hand sides then stay in registers
    /// (Clang 18 as CUDA compiler needs inline_functions = Forced for
    /// that, Clang 22 does not). Under runtime_indices = Indexed the
    /// pivot row is the index, and they leave the registers. An
    /// operand in memory is loaded into a local array before and
    /// stored after, the right-hand sides one pass at a time. The
    /// two values then differ in what is stored only: Physical
    /// keeps the rows in the pivoted order with the interchanges, Logical
    /// puts every row back in its place and stores the permutation. On a
    /// solvable matrix, the pivots, the factors and the solutions are
    /// those of the tiled elimination over that tile, bit for bit, under
    /// both values. For small systems only: the elimination is unrolled
    /// over the whole matrix, N^3 operations in the code, and it pays only
    /// while the matrix fits in the registers of a thread, about
    /// N^2 sizeof(T) / 4 <= 200 on NVIDIA GPUs, less what the caller keeps
    /// alive. Beyond it, the compiler spills the matrix, and smaller tiles
    /// keep only the working tiles in registers. The run-time solver
    /// eliminates a single tile in place under both values, with the same
    /// operations: Physical exchanges the rows, Logical leaves them where
    /// they are and reaches them through the permutation.
    ///
    /// Auto is rejected at compile time: it is the default of the blocks of
    /// ArrowheadLUpp only (ArrowheadLUppConfig::block_row_interchange),
    /// which choose by block size, precision and target and hand TiledLUpp
    /// Physical or Logical.
    RowInterchange row_interchange = RowInterchange::Logical;

    /// Acceptable-pivot threshold of the out-of-tile search. The
    /// floating-point knobs carry the scalar type T by construction, stored
    /// exactly as tdls::StructuralReal values so that the configuration
    /// stays a template argument everywhere; write them as plain T
    /// values, the conversions are implicit (a long double value must
    /// fit a 63-bit odd mantissa, as every double literal does). An in-tile
    /// pivot candidate whose magnitude reaches this value is accepted
    /// without looking outside the tile; below it, the search extends to
    /// the rows under the tile (out-of-tile pivoting) and the best
    /// corrected candidate wins.
    StructuralReal<T> oot_pivot_threshold = std::is_same_v<T, float> ? T(1e-4f) : T(1e-10);

    /// Out-of-tile pivot search strategy. When true, the below-tile scan
    /// stops at the first candidate whose corrected magnitude reaches
    /// oot_pivot_threshold instead of scanning the whole panel for the maximum;
    /// the running maximum is still kept as the fallback when no candidate
    /// is acceptable. Cheaper in the OOT-heavy regime (especially
    /// left-looking, where every candidate replays the prior tiles), at
    /// the cost of a possibly smaller (but still >= oot_pivot_threshold) pivot.
    /// Set false to restore the full-panel partial-pivoting scan.
    bool oot_first_acceptable = true;

    /// Relative threshold of the pivot choice inside the diagonal tile,
    /// in (0, 1]. At each column, the row in place keeps the pivot when
    /// its magnitude reaches both this fraction of the largest in-tile
    /// candidate and oot_pivot_threshold. Otherwise the largest in-tile
    /// candidate wins, the first one on ties. This threshold governs the
    /// in-tile choice only: the out-of-tile recovery keeps its absolute
    /// trigger, oot_pivot_threshold. The in-tile multipliers stay bounded
    /// by its inverse.
    ///
    /// The default 0.1 is the one of CooperativeLUpp. It keeps most rows
    /// in place: fewer row swaps, and pivot arrays that stay alike across
    /// the threads of a warp, whose pivot-driven reads then hit the same
    /// offsets. A value of 1 takes the largest in-tile candidate, the
    /// choice of TiledLUpp up to version 0.2.0, and the solvers then
    /// compile the test out. The solvers enforce the range at compile
    /// time.
    StructuralReal<T> relative_pivot_threshold = T(0.1);

    /// Singularity floor: the factorization is declared singular when even
    /// the best candidate of the out-of-tile recovery does not reach it,
    /// or when the best pivot of the last diagonal tile does not, where no
    /// row is left to search. A NaN never reaches it: a matrix that holds
    /// a NaN is declared singular, under every configuration. Infinite
    /// entries are not looked for: one is refused only when the
    /// elimination makes a NaN pivot of it. The verdict on a NaN needs
    /// IEEE comparisons: -ffast-math and -ffinite-math-only void it. The
    /// floor only guards the pivots below
    /// oot_pivot_threshold (a pivot reaching it is accepted directly), so
    /// it must not exceed oot_pivot_threshold, and it must be positive, a
    /// zero floor letting a zero pivot through; the solvers enforce both
    /// contracts at compile time. Among the pivots that are numbers,
    /// `numeric_limits<T>::min()` rejects only a zero or subnormal one. As
    /// in LAPACK, this tests the pivots, not the conditioning: after
    /// rounding, a singular matrix can pass. A merely
    /// small pivot is kept on purpose: the loss of stability is surfaced
    /// by the backward error and overflow is caught downstream by the
    /// caller, whereas an absolute floor wrongly flags well-conditioned
    /// matrices at small scale.
    StructuralReal<T> singular_floor = std::numeric_limits<T>::min();

    /// Right-hand sides solved together in one pass of a substitution. 0,
    /// the default, solves them all in one pass, and so does a width of at
    /// least their number. The last pass takes the remainder. With several
    /// tiles, every L/U tile is loaded once per pass: a large width loads
    /// the tiles fewer times, a small one works on fewer columns at once.
    /// The solutions are bitwise the same under every width, under the same
    /// contraction of multiply-adds (see TiledLUppSolverStatic). The solvers
    /// reject a negative value at compile time.
    ///
    /// The _multirhs entry points of both solvers read it, and so do the
    /// adaptors on a matrix-like right-hand side. The entry points with one
    /// right-hand side ignore it, as the adaptors do on a vector. The
    /// factors do not depend on it: configurations that differ by this knob
    /// alone can share them (see same_factor_format). Two widths in one
    /// program are two solvers: the factorization is compiled for each.
    /// Distinct from ArrowheadLUppConfig::rhs_pass_width, which can also
    /// decide how the pivots of a block are checked.
    int pass_width = 0;

    /// Unroll policy, applied through a three-branch `if constexpr` (the
    /// pragma dialects themselves live in core/macros.hpp). The knob does
    /// not govern every loop on purpose: only the loops where offering the
    /// choice can noticeably change the performance. These are the loops
    /// indexing the register tiles (the in-tile scalar loops) and, in the
    /// compile-time solver, the loops over the N entries of the pivot and
    /// vector operands. Forced: they carry a forced-unroll pragma, the
    /// guard that keeps the tiles in registers on GPU backends, where a
    /// rolled loop indexes them dynamically and demotes them to slow local
    /// memory. A caller-local matrix stays in local memory anyway: its
    /// rows are indexed at run time, by the pivots or by the rows of an
    /// interchange (a single tile under runtime_indices = Tested
    /// excepted, see row_interchange).
    /// Caller-local pivots and right-hand sides may too, depending on the
    /// dimension and the compiler. Inside implicit behaviours,
    /// CompilerChoice was 10 to 23 %
    /// slower (RTX 5080, double). CompilerChoice: no unroll pragma
    /// anywhere, for faster compiles, GPU performance not guaranteed.
    /// Forbidden: they carry a pragma that forbids the unrolling, where
    /// the compiler has one, for tests and measurements. The tile sweeps
    /// walk memory, not registers, and carry no pragma in any branch. The
    /// runtime solver carries no pragma and ignores the knob. Every TDLS
    /// family names this knob unroll_loops.
    CodegenPolicy unroll_loops = CodegenPolicy::Forced;

    /// Inlining policy of the functions of both solvers, their entry
    /// points and their tile kernels included. CompilerChoice, the
    /// default: plain `inline`, the heuristics of the compiler decide.
    /// Forced: every function is inlined into its caller, on every
    /// target. Whether Forced pays depends on the compiler: nvcc already
    /// inlines the whole solve by itself, the compilers built on Clang
    /// keep calls that Forced removes, on CPU and on GPU. To measure.
    /// Under Forced, each call of an entry point holds a full copy of the
    /// solve: a program that calls one from many places grows
    /// accordingly, and so does its build time. Forbidden: no function is
    /// inlined, where the compiler has an attribute for it, for tests and
    /// measurements. An attribute cannot depend on a template parameter,
    /// so the body of each solver is compiled once per value and the knob
    /// names the copy used (see solvers/foreach_inlining_policy.inc). A
    /// few functions stay inlined under every value (TDLS_FORCE_INLINE in
    /// the body). Every TDLS family names this knob inline_functions.
    CodegenPolicy inline_functions = CodegenPolicy::CompilerChoice;

    /// How a caller-local array is reached where the index is known at run
    /// time only, the row of a pivot for instance. Tested, the default:
    /// every index of an unrolled range is compared with the value, so
    /// that every access keeps an index known at compile time. On a GPU
    /// this keeps the array in registers, where an array indexed at run
    /// time goes to the local memory of the thread. Indexed: the value is
    /// the index. Both values give the same results, bit for bit.
    ///
    /// On a single tile the kernel works on caller-local arrays, which the
    /// knob governs: the rows that the elimination exchanges, the
    /// interchanges of the right-hand sides, and the permutation of the
    /// logical row interchanges. An operand in memory is reached by index
    /// under both values, through that permutation under the logical row
    /// interchanges: no register holds it.
    ///
    /// On several tiles it governs the caller-local right-hand sides and
    /// solutions, but the permutation in place of the substitutions under
    /// the logical row interchanges, which follows the cycles of the
    /// permutation by index under both values. The stored matrix and the
    /// pivot array are indexed under both values, as the tile sweeps walk
    /// them (see unroll_loops). The rows of a register tile are exchanged
    /// by tests under both values: the indexed form was slower on every
    /// target measured.
    ///
    /// The tests keep an array in registers only where the loops are
    /// unrolled (see unroll_loops). The runtime solver unrolls no loop
    /// and ignores the knob. Every TDLS family names this knob
    /// runtime_indices.
    CodegenPolicy runtime_indices = CodegenPolicy::Tested;

    /// Memory layout of the matrix, in both solvers and both residency
    /// modes. The solver adapts its design to it, at compile time. It
    /// factors S, the stored matrix read row-major, so that the tiles are
    /// read in address order in both layouts. Row-major, the TFEL
    /// convention and the default: S = A and P A = L U. The forward pass
    /// is folded into the factorization by solve_inplace, then U x = y.
    /// Column-major: S = A^T, and the pivoting interchanges columns of A.
    /// This is partial pivoting of A^T, as stable as partial pivoting of
    /// A. Since A = U^T L^T P, the solve runs through the transposed
    /// factors. First U^T z = b, folded into the factorization by
    /// solve_inplace. Then L^T w = z, which divides by nothing, and
    /// x = P^T w. A matrix stored column-major and its transpose stored
    /// row-major are thus the same array, factored the same way bit for
    /// bit. The first solves A x = b, the second A^T x = b. The layout is
    /// thus not part of the format of the factors: a substitution under the
    /// other layout solves the transposed system (see same_factor_format).
    /// The vector operands and the pivot are one-dimensional and
    /// unaffected.
    MatrixLayout layout = MatrixLayout::RowMajor;
};



/// \brief Whether the factors and the pivots written under one
/// configuration are read correctly under another.
///
/// The format of the factors is fixed by row_interchange alone. No other
/// knob changes it, nor does the solver: TiledLUppSolverStatic and
/// TiledLUppSolverDynamic read the factors of each other. A factorization
/// and each of its substitutions may thus take their own configuration, a
/// tile size each for instance. The tile size of a substitution can
/// change the rounding of its solution. Its schedule, its pivot thresholds,
/// its pass width and its code generation knobs do not change a bit of it,
/// under the same contraction of multiply-adds.
///
/// Factors written under one layout and read under the other solve the
/// transposed system. The function is true for such a pair. The two halves
/// of a solve in place (factorize_forward_inplace, then
/// backward_inplace_multirhs) also share a column, whose content depends
/// on the layout: they need the same layout as well.
///
/// The entry points cannot check the pair. The caller does:
///
///   static_assert(tdls::same_factor_format(factorization, substitution));
///
/// \tparam T scalar type
/// \param[in] a configuration of the factorization
/// \param[in] b configuration of the substitution
/// \return true when the two configurations have the same row interchanges
template<typename T>
[[nodiscard]] TDLS_HOST_DEVICE constexpr bool
same_factor_format(const TiledLUppConfig<T>& a, const TiledLUppConfig<T>& b) noexcept {
    return a.row_interchange == b.row_interchange;
}



} // namespace tdls



#endif // TDLS_SOLVERS_TILED_LUPP_CONFIG_HPP
