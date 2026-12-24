/// \file
/// \brief Includes a body file once per value of the inline_functions knob.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// An attribute cannot depend on a template parameter: a function gets its
/// inlining attribute from the text of its declaration. The class of a
/// solver is therefore written once, in a body file, and compiled three
/// times, once per value of the inline_functions knob. Each
/// copy is a partial specialization for one value. The knob of a
/// configuration names the copy a solver is made of; the two others are
/// parsed and never instantiated.
///
/// The including header defines TDLS_DETAIL_INLINING_BODY, the path of the
/// body file between double quotes, then includes this file. A body file
/// reads two macros, defined here for each copy:
/// - TDLS_DETAIL_INLINING_VALUE, the value of CodegenPolicy of the copy;
/// - TDLS_DETAIL_INLINING_POLICY, the inlining attribute of that value:
///   TDLS_FORCE_INLINE under Forced, `inline` under CompilerChoice,
///   TDLS_NO_INLINE under Forbidden.
///
/// A body file includes nothing: its header includes what it needs first.
/// No include guard: this file is included once per body file.

#if !defined(TDLS_DETAIL_INLINING_BODY)
#error "TDLS_DETAIL_INLINING_BODY must name the body file to include"
#endif
#if defined(TDLS_DETAIL_INLINING_VALUE) || defined(TDLS_DETAIL_INLINING_POLICY)
#error "a body file cannot include another body file"
#endif

/// Value of CodegenPolicy of the copy being included: Forced.
#define TDLS_DETAIL_INLINING_VALUE ::tdls::CodegenPolicy::Forced
/// Inlining attribute of that copy.
#define TDLS_DETAIL_INLINING_POLICY TDLS_FORCE_INLINE
#include TDLS_DETAIL_INLINING_BODY
#undef TDLS_DETAIL_INLINING_POLICY
#undef TDLS_DETAIL_INLINING_VALUE

/// Value of CodegenPolicy of the copy being included: CompilerChoice.
#define TDLS_DETAIL_INLINING_VALUE ::tdls::CodegenPolicy::CompilerChoice
/// Inlining attribute of that copy.
#define TDLS_DETAIL_INLINING_POLICY inline
#include TDLS_DETAIL_INLINING_BODY
#undef TDLS_DETAIL_INLINING_POLICY
#undef TDLS_DETAIL_INLINING_VALUE

/// Value of CodegenPolicy of the copy being included: Forbidden.
#define TDLS_DETAIL_INLINING_VALUE ::tdls::CodegenPolicy::Forbidden
/// Inlining attribute of that copy.
#define TDLS_DETAIL_INLINING_POLICY TDLS_NO_INLINE
#include TDLS_DETAIL_INLINING_BODY
#undef TDLS_DETAIL_INLINING_POLICY
#undef TDLS_DETAIL_INLINING_VALUE
