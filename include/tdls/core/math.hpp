#ifndef TDLS_CORE_MATH_HPP
#define TDLS_CORE_MATH_HPP



/// \file
/// \brief Scalar math helpers usable in constant expressions.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.



#include <cmath>
#include <limits>

#include <tdls/core/macros.hpp>
#include <tdls/core/target.hpp>



namespace tdls {



namespace detail {

// gcc 10 and gcc 11 report in this function, through
// -Wmaybe-uninitialized, the first read of an operand that they cannot
// prove written (the streamed block of ArrowheadLUpp, when the single
// tile of TiledLUpp eliminates it in place): the report is spurious, and
// the suppressions scoped to the solver headers do not reach a function
// inlined from this file (gcc 12 and later do not report it). The
// suppression is scoped to this function and to that warning only.
#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
/// \brief Absolute value usable in constant expressions.
///
/// std::fabs is not constexpr before C++23, so constant evaluation
/// falls back to a ternary, indistinguishable from std::fabs in the
/// magnitude comparisons of the solvers (signed zeros compare equal,
/// NaNs propagate either way). At run time the function IS std::fabs:
/// the naive ternary alone would forbid the single sign-bit
/// instruction (it must preserve -0.0) and was measured 3% heavier in
/// device code on the pivot search.
/// \tparam T scalar type
/// \param[in] x value
/// \return the absolute value of x
template<typename T>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr T abs(const T x) noexcept {
#if defined(__has_builtin)
#if __has_builtin(__builtin_is_constant_evaluated)
    if (__builtin_is_constant_evaluated()) return x < T(0) ? -x : x;
#endif
#elif defined(TDLS_DETAIL_COMPILER_MSVC) && _MSC_VER >= 1925
    if (__builtin_is_constant_evaluated()) return x < T(0) ? -x : x;
#endif
    return std::fabs(x);
}
#if defined(TDLS_DETAIL_COMPILER_GCC)
#pragma GCC diagnostic pop
#endif

/// \brief Whether the target has an instruction for the fused multiply-add
/// on T, x * y + z rounded once. Without it std::fma is a slow library call.
///
/// True for double and float in every device pass but those of AMD. Some
/// compilers build the host and the device code in one such pass (nvc++ for
/// a GPU, the generic mode of AdaptiveCpp): on a processor without the
/// instruction their host code calls the library function.
///
/// Elsewhere, and for AMD, the compiler announces the instruction: by
/// FP_FAST_FMA (double) and FP_FAST_FMAF (float), which the C library
/// derives from macros of the compiler, by __FMA__ on x86, where clang
/// defines this one only, or by __AVX2__ under MSVC. The host pass of HIP
/// holds the FP_FAST_FMA of the device: it reads __FMA__ only. GCC defines
/// __FMA__ on 32-bit x86 too, where it computes on the x87 by default and
/// std::fma is the library call. False for long double, and where nothing
/// announces the instruction.
/// \tparam T scalar type
template<typename T>
inline constexpr bool has_fused_multiply_add = false;
#if (TDLS_DETAIL_TARGET_GPU && !defined(TDLS_DETAIL_PASS_AMDGCN)) || defined(__FMA__) ||           \
    (defined(TDLS_DETAIL_COMPILER_MSVC) && defined(__AVX2__))
template<>
inline constexpr bool has_fused_multiply_add<double> = true;
template<>
inline constexpr bool has_fused_multiply_add<float> = true;
#elif !(defined(TDLS_DETAIL_COMPILER_HIP_CLANG) && defined(TDLS_DETAIL_PASS_HOST))
#if defined(FP_FAST_FMA) || defined(__FP_FAST_FMA)
template<>
inline constexpr bool has_fused_multiply_add<double> = true;
#endif
#if defined(FP_FAST_FMAF) || defined(__FP_FAST_FMAF)
template<>
inline constexpr bool has_fused_multiply_add<float> = true;
#endif
#endif

/// \brief x * y + z rounded once, usable in constant expressions.
///
/// std::fma is not constexpr before C++23: a constant evaluation rounds the
/// product and the sum.
/// \tparam T scalar type
/// \param[in] x first factor
/// \param[in] y second factor
/// \param[in] z term
/// \return x * y + z
template<typename T>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr T
fused_multiply_add(const T x, const T y, const T z) noexcept {
    if (__builtin_is_constant_evaluated()) return x * y + z;
    return std::fma(x, y, z);
}

/// \def TDLS_DETAIL_ADD_PRODUCT
/// \brief The statement value += x * y on the scalar type T of the scope.
///
/// A compiler may fuse this statement at one place and not at another. Two
/// places that must compute the same bits set the constant single_rounding:
/// both are then fused wherever has_fused_multiply_add holds. Elsewhere, and
/// without the constant, the statement is left to the compiler. A macro, not
/// a function: once inlined, a function gives other instructions with GCC.
#define TDLS_DETAIL_ADD_PRODUCT(single_rounding, value, x, y)                                      \
    if constexpr ((single_rounding) && ::tdls::detail::has_fused_multiply_add<T>)                  \
        value = ::tdls::detail::fused_multiply_add<T>(x, y, value);                                \
    else                                                                                           \
        value += (x) * (y)

/// \def TDLS_DETAIL_SUBTRACT_PRODUCT
/// \brief The statement value -= x * y, the pair of TDLS_DETAIL_ADD_PRODUCT.
#define TDLS_DETAIL_SUBTRACT_PRODUCT(single_rounding, value, x, y)                                 \
    if constexpr ((single_rounding) && ::tdls::detail::has_fused_multiply_add<T>)                  \
        value = ::tdls::detail::fused_multiply_add<T>(-(x), y, value);                             \
    else                                                                                           \
        value -= (x) * (y)

/// \brief A dimension hidden from the optimizer of nvcc when it compiles
/// device code for Blackwell (sm_100 and later), the identity elsewhere.
///
/// nvcc miscompiles TiledLUppSolverDynamic for these targets when a
/// dimension passed by the caller is a compile-time constant and
/// propagates into its loops (TDLS issue #16). Every entry point of that
/// solver passes its dimensions through this function first, so that the
/// solver is compiled for a runtime dimension, as it is meant to be. The
/// runtime solvers of CooperativeLUpp and ArrowheadLUpp were found
/// correct; ArrowheadLUpp reaches TiledLUpp through these entry points.
/// nvc++ compiles the solver correctly for these targets (checked with
/// -stdpar=gpu for cc120), so the statement is limited to nvcc. The empty
/// assembly statement costs no instruction.
/// \param[in] v dimension
/// \return v
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr int runtime_dimension(int v) noexcept {
#if defined(TDLS_DETAIL_COMPILER_NVCC) && defined(TDLS_DETAIL_PASS_CUDA) && __CUDA_ARCH__ >= 1000
    if (!__builtin_is_constant_evaluated()) asm volatile("" : "+r"(v));
#endif
    return v;
}

/// \brief Whether a magnitude is finite: false for an infinite and for a
/// NaN.
/// \tparam T scalar type
/// \param[in] magnitude absolute value
/// \return true when the magnitude is finite
template<typename T>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
is_finite_magnitude(const T magnitude) noexcept {
    constexpr T largest = std::numeric_limits<T>::max();
    return magnitude <= largest;
}

/// \brief Whether a solver accepts a pivot: its magnitude reaches the
/// singularity floor and is finite. A NaN fails both comparisons. Every
/// solver takes its verdict from this test. Both comparisons are always
/// evaluated: the verdict stays one condition, as the test of the floor
/// alone was.
/// \tparam T scalar type
/// \param[in] magnitude absolute value of the pivot
/// \param[in] floor     magnitude to reach, positive
/// \return true when the pivot is accepted
template<typename T>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
accepts_pivot(const T magnitude, const T floor) noexcept {
    return (magnitude >= floor) & is_finite_magnitude(magnitude);
}

} // namespace detail



} // namespace tdls



#endif // TDLS_CORE_MATH_HPP
