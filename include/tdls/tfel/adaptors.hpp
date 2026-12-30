#ifndef TDLS_TFEL_ADAPTORS_HPP
#define TDLS_TFEL_ADAPTORS_HPP



/// \file
/// \brief TFEL adaptors: call the TiledLUpp solvers directly on the
/// tfel::math objects (matrices, vectors, views) instead of raw pointers.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// The adaptors are designed for the TFEL math types, recognized
/// STRUCTURALLY: TFEL is never named or included, so the library stays
/// dependency-free, and any type following the TFEL protocol is
/// accepted. Three families are recognized:
///
///   - contiguous fixed-size objects and views, tfel::math tmatrix /
///     tvector / View: expose data() and an indexing_policy type whose
///     extents are constexpr;
///   - element-strided views, tfel::math StridedView, i.e. the
///     map_strided SoA views: expose their runtime stride through a
///     data() member returning a (pointer, stride) pair, or through a
///     stride() / getStride() member next to a plain data();
///   - runtime-sized objects, tfel::math matrix / vector: their
///     indexing policy carries its extents as data members, so its
///     default-constructed instance reports a zero extent. They also
///     expose getIndexingPolicy(), from which the dimension is read at
///     run time.
///
/// A fixed-size matrix resolves the compile-time TiledLUpp solver, with the
/// dimension deduced from the indexing policy and the residency
/// template booleans of the raw API inferred from the argument types
/// (contiguous object -> internal, strided view -> external), mixed
/// freely. A runtime-sized matrix resolves the runtime TiledLUpp solver,
/// every argument reduced to its (pointer, stride) pair. On that path
/// the extents cannot be checked at compile time: the matrix must be
/// square and every vector extent must match its dimension. These are
/// unchecked preconditions, exactly as in the raw API.
///
/// solve, solve_inplace, substitute and substitute_inplace also accept a
/// matrix-like right-hand side holding one right-hand side per column:
/// A X = B, every column solved against the one factorization through
/// the _multirhs entry points of the raw API. substitute_canonical
/// accepts a matrix-like x the same way: its columns receive the
/// consecutive canonical columns e_col .. e_{col+M-1}. On all five,
/// TiledLUppConfig::pass_width cuts the substitution into passes. A
/// vector-like right-hand side ignores it.
///
/// factorize_forward_inplace and backward_inplace_multirhs, the two halves
/// of solve_inplace, take a vector-like right-hand side only. They ignore
/// TiledLUppConfig::pass_width.
///
/// Two families are rejected at compile time with an explicit message:
/// row-strided matrix views (sub-matrix views, whose stride between rows
/// is unrelated to the column count) cannot be expressed by the TiledLUpp solvers'
/// single-stride addressing, and gather views holding one pointer per
/// element expose no data() at all.
///
/// TFEL stores matrices row-major and the adaptors follow that
/// convention: a configuration selecting the column-major layout is
/// rejected at compile time.
///
/// The detection can be overridden for non-TFEL types by specializing
/// tdls::storage_traits.
///
/// Every entry point comes in two overloads: a default-configuration
/// form, and an explicit-configuration form taking a constexpr
/// TiledLUppConfig value of the matrix scalar type as its first template
/// argument. Only the TiledLUpp family exists today; a configuration
/// value of another family can select it when one lands.
///
/// factorize, factorize_forward_inplace, solve and solve_inplace also come
/// in counting overloads taking a trailing int& out-parameter: the
/// out-of-tile search counter of the raw API. Without it the diagnostic is
/// compiled out.



#include <cstddef>
#include <type_traits>

#include <tdls/core/macros.hpp>
#include <tdls/solvers/tiled_lupp/solver_dynamic.hpp>
#include <tdls/solvers/tiled_lupp/solver_static.hpp>



namespace tdls {



namespace detail {

/// \brief Detects a data() member returning a pointer.
template<typename T, typename = void>
struct has_data : std::false_type {};
template<typename T>
struct has_data<T, std::void_t<decltype(std::declval<const T&>().data())>>
    : std::is_pointer<decltype(std::declval<const T&>().data())> {};

/// \brief Detects a data() member returning a (pointer, stride) pair:
/// the shape of strided views, whose data pointer must not be mistaken
/// for contiguous storage.
template<typename T, typename = void>
struct has_pair_data : std::false_type {};
template<typename T>
struct has_pair_data<T, std::void_t<decltype(std::declval<const T&>().data().first),
                                    decltype(std::declval<const T&>().data().second)>>
    : std::bool_constant<std::is_pointer_v<decltype(std::declval<const T&>().data().first)> &&
                         std::is_integral_v<decltype(std::declval<const T&>().data().second)>> {};

/// \brief Element pointer type of a dense object, const flavour.
template<typename T, bool = has_pair_data<T>::value>
struct const_data_pointer {
    //! \brief pointer type returned by data()
    using type = decltype(std::declval<const T&>().data());
};
/// \brief Element pointer type of a dense object whose data() returns a
/// (pointer, stride) pair, const flavour.
template<typename T>
struct const_data_pointer<T, true> {
    //! \brief pointer type of the first pair member of data()
    using type = decltype(std::declval<const T&>().data().first);
};

/// \brief Element pointer type of a dense object, mutable flavour.
template<typename T, bool = has_pair_data<T>::value>
struct mutable_data_pointer {
    //! \brief pointer type returned by data()
    using type = decltype(std::declval<T&>().data());
};
/// \brief Element pointer type of a dense object whose data() returns a
/// (pointer, stride) pair, mutable flavour.
template<typename T>
struct mutable_data_pointer<T, true> {
    //! \brief pointer type of the first pair member of data()
    using type = decltype(std::declval<T&>().data().first);
};

/// \brief Detects a stride() member.
template<typename T, typename = void>
struct has_stride : std::false_type {};
template<typename T>
struct has_stride<T, std::void_t<decltype(std::declval<const T&>().stride())>> : std::true_type {};

/// \brief Detects a getStride() member.
template<typename T, typename = void>
struct has_get_stride : std::false_type {};
template<typename T>
struct has_get_stride<T, std::void_t<decltype(std::declval<const T&>().getStride())>>
    : std::true_type {};

/// \brief Detects a nested indexing_policy type.
template<typename T, typename = void>
struct has_indexing_policy : std::false_type {};
template<typename T>
struct has_indexing_policy<T, std::void_t<typename T::indexing_policy>> : std::true_type {};

/// \brief A type is "dense" when it exposes both a data pointer and an
/// indexing policy, the structural core of the TFEL protocol.
template<typename T>
inline constexpr bool is_dense_v =
    (has_data<T>::value || has_pair_data<T>::value) && has_indexing_policy<T>::value;

} // namespace detail



/// \brief Storage description of a dense object: element type, extents,
/// element pointer and element stride.
///
/// The primary template covers, structurally, every type following the
/// TFEL protocol: a data() member and an indexing_policy type (see the
/// file documentation). Specialize it for other types, with the
/// members the entry points read: value_type, is_mutable, arity,
/// extent0, extent1, has_runtime_extents, has_runtime_stride,
/// policy_stride, is_internal, pointer(o), stride(o),
/// runtime_extent0(o), columns(o), row_stride(o) and col_stride(o),
/// with the meanings documented on the structural specialization below.
/// \tparam DenseType dense object type (without cv-qualifiers/references)
template<typename DenseType, typename = void>
struct storage_traits;

/// \brief Storage description of dense objects matching the structural
/// contract: a data() member (plain pointer or (pointer, stride) pair)
/// and an indexing_policy type with constexpr extents.
/// \tparam DenseType dense object type (without cv-qualifiers/references)
template<typename DenseType>
struct storage_traits<DenseType, std::enable_if_t<detail::is_dense_v<DenseType>>> {
    //! \brief indexing policy of the object
    using indexing_policy = typename DenseType::indexing_policy;
    //! \brief a shorthand for the indexing size type
    using policy_size_type = typename indexing_policy::size_type;
    //! \brief element type (without cv-qualifiers)
    using value_type = std::remove_cv_t<
        std::remove_pointer_t<typename detail::const_data_pointer<DenseType>::type>>;
    //! \brief true when data() yields a mutable pointer
    static constexpr bool is_mutable = !std::is_const_v<
        std::remove_pointer_t<typename detail::mutable_data_pointer<DenseType>::type>>;
    //! \brief number of indices (1 = vector-like, 2 = matrix-like)
    static constexpr int arity = static_cast<int>(indexing_policy::arity);
    static_assert(arity == 1 || arity == 2, "tdls adaptors: only vector-like (arity 1) and "
                                            "matrix-like (arity 2) objects are supported");
    //! \brief extent along the first dimension
    static constexpr int extent0 = static_cast<int>(indexing_policy{}.size(0));
    //! \brief extent along the second dimension (1 for vectors)
    static constexpr int extent1 = (arity == 2) ? static_cast<int>(indexing_policy{}.size(1)) : 1;

    //! \return the compile-time part of the element stride, read from the
    //! indexing policy (distance between two column-consecutive elements)
    static constexpr int compute_policy_stride() {
        if constexpr (arity == 1) {
            return static_cast<int>(indexing_policy{}.getIndex(policy_size_type(1)));
        } else {
            return static_cast<int>(
                indexing_policy{}.getIndex(policy_size_type(0), policy_size_type(1)));
        }
    }
    //! \brief compile-time part of the element stride
    static constexpr int policy_stride = compute_policy_stride();

    //! \return true when the distance between rows is exactly extent1
    //! times the distance between columns (vectors: always true)
    [[nodiscard]] static constexpr bool has_uniform_rows() {
        if constexpr (arity == 1) {
            return true;
        } else {
            return static_cast<int>(indexing_policy{}.getIndex(
                       policy_size_type(1), policy_size_type(0))) == extent1 * policy_stride;
        }
    }
    // Single-stride addressing requires uniform rows. Row-strided matrix
    // views (sub-matrix views) violate this and cannot be passed to the
    // solvers; solve the full matrix or use an element-strided
    // view instead.
    static_assert(has_uniform_rows(),
                  "tdls adaptors: row-strided matrix views (sub-matrix views) cannot "
                  "be expressed by the single-stride addressing of the TiledLUpp solvers");

    //! \brief true when the object carries a runtime element stride
    static constexpr bool has_runtime_stride = detail::has_pair_data<DenseType>::value ||
                                               detail::has_stride<DenseType>::value ||
                                               detail::has_get_stride<DenseType>::value;
    //! \brief true when the storage is compile-time contiguous: the raw
    //! API may then use the internal residency mode (direct indexing)
    static constexpr bool is_internal = (policy_stride == 1) && !has_runtime_stride;

    //! \brief true when the extents are only known at run time: the
    //! default-constructed indexing policy then reports a zero extent,
    //! the signature of policies carrying their sizes as data members
    static constexpr bool has_runtime_extents = (extent0 == 0);

    //! \return the run-time extent along the first dimension, read from
    //! the indexing policy instance of the object (only instantiated on
    //! the runtime-sized path)
    //! \param[in] o dense object
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    runtime_extent0(const DenseType& o) noexcept {
        return static_cast<int>(o.getIndexingPolicy().size(0));
    }

    //! \return the run-time extent along the second dimension, read from
    //! the indexing policy instance of the object (only instantiated on
    //! the runtime-sized path, for matrix-like right-hand-side blocks)
    //! \param[in] o dense object
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    runtime_extent1(const DenseType& o) noexcept {
        return static_cast<int>(o.getIndexingPolicy().size(1));
    }

    //! \return the run-time distance between two row-consecutive elements,
    //! read from the indexing policy instance of the object (only
    //! instantiated on the runtime-sized path); to be scaled by
    //! runtime_view_stride
    //! \param[in] o dense object
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    runtime_row_stride(const DenseType& o) noexcept {
        return static_cast<int>(
            o.getIndexingPolicy().getIndex(policy_size_type(1), policy_size_type(0)));
    }

    //! \return the run-time distance between two column-consecutive
    //! elements, read from the indexing policy instance of the object
    //! (only instantiated on the runtime-sized path); to be scaled by
    //! runtime_view_stride
    //! \param[in] o dense object
    [[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    runtime_col_stride(const DenseType& o) noexcept {
        return static_cast<int>(
            o.getIndexingPolicy().getIndex(policy_size_type(0), policy_size_type(1)));
    }

    //! \return the pointer to the first element (const-ness is erased;
    //! mutating entry points check is_mutable beforehand)
    //! \param[in] o dense object
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr value_type*
    pointer(const DenseType& o) noexcept {
        if constexpr (detail::has_pair_data<DenseType>::value) {
            return const_cast<value_type*>(static_cast<const value_type*>(o.data().first));
        } else {
            return const_cast<value_type*>(static_cast<const value_type*>(o.data()));
        }
    }

    //! \return the runtime stride of the view (1 when the object carries
    //! none): the factor scaling every distance of the indexing policy
    //! \param[in] o dense object
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    runtime_view_stride(const DenseType& o) noexcept {
        if constexpr (detail::has_pair_data<DenseType>::value) {
            return static_cast<int>(o.data().second);
        } else if constexpr (detail::has_stride<DenseType>::value) {
            return static_cast<int>(o.stride());
        } else if constexpr (detail::has_get_stride<DenseType>::value) {
            return static_cast<int>(o.getStride());
        } else {
            return 1;
        }
    }

    //! \return the total element stride (compile-time part times the
    //! runtime stride of the view, when any)
    //! \param[in] o dense object
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    stride(const DenseType& o) noexcept {
        return policy_stride * runtime_view_stride(o);
    }

    // The three accessors below describe a matrix-like block as the
    // _multirhs entry points of the raw API see it: a column count, a
    // total distance between row-consecutive elements and a total
    // distance between column-consecutive elements. Each reads the
    // policy type when the extents are compile-time and the policy
    // instance of the object otherwise, so a fixed-size block needs no
    // getIndexingPolicy() member, as the structural contract states.

    //! \return the number of columns of a matrix-like block
    //! \param[in] o dense object
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    columns(const DenseType& o) noexcept {
        if constexpr (has_runtime_extents) {
            return runtime_extent1(o);
        } else {
            return extent1;
        }
    }

    //! \return the total distance between two row-consecutive elements
    //! of a matrix-like block (the rhs_stride of the _multirhs raw
    //! entry points)
    //! \param[in] o dense object
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    row_stride(const DenseType& o) noexcept {
        if constexpr (has_runtime_extents) {
            return runtime_row_stride(o) * runtime_view_stride(o);
        } else {
            return extent1 * stride(o);
        }
    }

    //! \return the total distance between two column-consecutive
    //! elements of a matrix-like block (the xcol_stride of the _multirhs
    //! raw entry points)
    //! \param[in] o dense object
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr std::size_t
    col_stride(const DenseType& o) noexcept {
        if constexpr (has_runtime_extents) {
            return static_cast<std::size_t>(runtime_col_stride(o)) *
                   static_cast<std::size_t>(runtime_view_stride(o));
        } else {
            return static_cast<std::size_t>(stride(o));
        }
    }
};



namespace detail {

/// \brief Detects a complete storage_traits: the structural contract or
/// a user specialization.
template<typename T, typename = void>
struct has_storage_traits : std::false_type {};
template<typename T>
struct has_storage_traits<T, std::void_t<typename storage_traits<T>::value_type>> : std::true_type {
};

/// \brief Scalar type of a dense matrix argument, read from its storage
/// description; a matrix argument without storage_traits is rejected
/// here with an explicit message.
/// \tparam MatrixType dense matrix type
template<typename MatrixType>
struct matrix_scalar_of {
    static_assert(has_storage_traits<std::remove_cv_t<MatrixType>>::value,
                  "tdls adaptors: A must be a dense object exposing data() and an indexing_policy "
                  "type (a gather view holding one pointer per element is not one)");
    //! \brief scalar type of the matrix
    using type = typename storage_traits<std::remove_cv_t<MatrixType>>::value_type;
};

/// \brief Scalar type of a dense matrix argument, see matrix_scalar_of.
/// \tparam MatrixType dense matrix type
template<typename MatrixType>
using matrix_scalar = typename matrix_scalar_of<MatrixType>::type;

/// \brief Detects the configuration value types accepted by the entry
/// points. Only the TiledLUpp family exists today; a specialization per
/// family can join when another one lands.
/// \tparam ConfigType candidate configuration type
template<typename ConfigType>
struct is_solver_config : std::false_type {};
/// \brief TiledLUppConfig values are accepted.
/// \tparam Scalar scalar type of the configuration
template<typename Scalar>
struct is_solver_config<TiledLUppConfig<Scalar>> : std::true_type {};

/// \brief Concept gating the explicit-configuration entry points.
///
/// The constraint removes those overloads when the first explicit
/// template argument is a value of another type: such a call matches no
/// overload. remove_cvref_t absorbs the reference-flavoured type some
/// compilers (nvcc) report for class-type non-type template parameters.
/// \tparam ConfigType candidate configuration type
template<typename ConfigType>
concept solver_config = is_solver_config<std::remove_cvref_t<ConfigType>>::value;

/// \brief Validates a user configuration value against the matrix scalar
/// type and returns it with its concrete type.
/// \tparam MatrixType dense matrix type
/// \tparam UserConfig user configuration value
/// \return the configuration value
template<typename MatrixType, auto UserConfig>
consteval auto checked_config() {
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(UserConfig)>,
                                 TiledLUppConfig<matrix_scalar<MatrixType>>>,
                  "tdls adaptors: the config scalar type must match the matrix element type");
    return UserConfig;
}

/// \brief Common compile-time context of the adaptor entry points:
/// resolves the scalar type, the dimension and the TiledLUpp solvers from
/// the matrix argument and the configuration value.
/// \tparam MatrixType dense matrix type
/// \tparam Config     configuration value, validated by checked_config
template<typename MatrixType, TiledLUppConfig<matrix_scalar<MatrixType>> Config>
struct adaptor_context {
    //! \brief storage description of the matrix
    using mtraits = storage_traits<std::remove_cv_t<MatrixType>>;
    //! \brief scalar type of the system
    using scalar = typename mtraits::value_type;
    static_assert(std::is_floating_point_v<scalar>,
                  "tdls adaptors: the element type must be float, double or long double");
    static_assert(mtraits::arity == 2, "tdls adaptors: A must be matrix-like");
    //! \brief true when the matrix is runtime-sized (dynamic solver path)
    static constexpr bool runtime_sized = mtraits::has_runtime_extents;
    static_assert(runtime_sized || mtraits::extent0 == mtraits::extent1,
                  "tdls adaptors: A must be square");
    static_assert(Config.layout == MatrixLayout::RowMajor,
                  "tdls adaptors: dense objects are addressed row-major, the TFEL convention; "
                  "a column-major configuration cannot be used through the adaptors");
    //! \brief system dimension (fixed-size path; zero on the runtime path)
    static constexpr int N = mtraits::extent0;
    //! \brief resolved compile-time solver (never instantiated on the
    //! runtime path: the discarded if-constexpr branches keep it unused)
    using solver = TiledLUppSolverStatic<scalar, N, Config>;
    //! \brief resolved runtime solver (never instantiated on the
    //! fixed-size path)
    using dynamic_solver = TiledLUppSolverDynamic<scalar, Config>;
};

/// \brief Checks that a vector-like argument matches the system: arity 1,
/// extent N, same scalar type. The extent is only checkable when both
/// the matrix and the vector are fixed-size; when either side is
/// runtime-sized (N == 0, or a runtime-sized vector), the extent match
/// is an unchecked precondition, as everywhere in the raw API.
/// \tparam VectorType dense vector type
/// \tparam Scalar     scalar type of the system
/// \tparam N          system dimension (0 on the runtime path)
template<typename VectorType, typename Scalar, int N>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void check_vector() {
    using vtraits = storage_traits<std::remove_cv_t<VectorType>>;
    static_assert(vtraits::arity == 1, "tdls adaptors: expected a vector-like object");
    static_assert(N == 0 || vtraits::has_runtime_extents || vtraits::extent0 == N,
                  "tdls adaptors: vector extent does not match the system dimension");
    static_assert(std::is_same_v<typename vtraits::value_type, Scalar>,
                  "tdls adaptors: mixed scalar types");
}

/// \brief Checks that the right-hand side and the solution share one
/// residency and one compile-time stride: the raw API carries a single
/// rhs_stride for both. Their extents must match whenever both are
/// fixed-size. With runtime-strided views, both must be mapped on the
/// same batch (equal runtime strides), which is the caller's
/// responsibility.
/// \tparam RhsType      right-hand-side type
/// \tparam SolutionType solution type
template<typename RhsType, typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void check_rhs_pair() {
    using bt = storage_traits<std::remove_cv_t<RhsType>>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(bt::is_internal == xt::is_internal && bt::policy_stride == xt::policy_stride &&
                      bt::has_runtime_stride == xt::has_runtime_stride,
                  "tdls adaptors: b and x must share the same residency and "
                  "stride (the raw API carries a single rhs_stride for both)");
    static_assert(bt::has_runtime_extents || xt::has_runtime_extents || bt::extent0 == xt::extent0,
                  "tdls adaptors: b and x extents do not match");
}

/// \brief Checks a matrix-like right-hand-side block pair (B, X): matching
/// scalar, matching extents where compile-time knowledge allows, one
/// shared layout. On any runtime-sized side the extents are unchecked
/// preconditions, as everywhere in the raw API: B and X must have N rows
/// and the same column count.
/// \tparam RhsType      right-hand-side block type
/// \tparam SolutionType solution block type
/// \tparam Scalar       scalar type of the system
/// \tparam N            system dimension (0 on the runtime path)
template<typename RhsType, typename SolutionType, typename Scalar, int N>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void check_multirhs_pair() {
    using bt = storage_traits<std::remove_cv_t<RhsType>>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(xt::arity == 2, "tdls adaptors: a matrix-like right-hand side requires a "
                                  "matrix-like solution");
    static_assert(std::is_same_v<typename bt::value_type, Scalar> &&
                      std::is_same_v<typename xt::value_type, Scalar>,
                  "tdls adaptors: mixed scalar types");
    static_assert(bt::has_runtime_extents == xt::has_runtime_extents,
                  "tdls adaptors: B and X must both be fixed-size or both runtime-sized");
    static_assert(N == 0 || !bt::has_runtime_extents,
                  "tdls adaptors: a runtime-sized right-hand-side block requires a "
                  "runtime-sized matrix A");
    static_assert(bt::has_runtime_extents ||
                      (bt::extent0 == xt::extent0 && bt::extent1 == xt::extent1 &&
                       (N == 0 || bt::extent0 == N)),
                  "tdls adaptors: B and X must have N rows and the same column count");
    static_assert(bt::policy_stride == xt::policy_stride &&
                      bt::has_runtime_stride == xt::has_runtime_stride,
                  "tdls adaptors: B and X must share the same layout (the raw API "
                  "carries a single stride pair for both)");
}

/// \brief Pivot argument unwrapping: accepts a raw int pointer/array
/// (treated as contiguous caller-local storage) or any int object with
/// storage_traits, vector-like and of the system dimension when both
/// are fixed-size.
/// \tparam PivotType pivot argument type (without references)
/// \tparam N         system dimension (0 on the runtime path)
template<typename PivotType, int N>
struct pivot_access {
    //! \brief true for a raw int pointer or int array
    static constexpr bool is_raw =
        std::is_pointer_v<std::decay_t<PivotType>> &&
        std::is_same_v<std::remove_cv_t<std::remove_pointer_t<std::decay_t<PivotType>>>, int>;
    //! \brief true for an object with storage_traits
    static constexpr bool is_dense = has_storage_traits<std::remove_cv_t<PivotType>>::value;
    static_assert(is_raw || is_dense, "tdls adaptors: the pivot must be an int pointer/array or "
                                      "a dense int object");

    //! \brief true when the pivot is vector-like, of the system
    //! dimension when both are fixed-size
    static constexpr bool has_matching_shape = [] {
        if constexpr (is_raw) {
            return true;
        } else {
            using pt = storage_traits<std::remove_cv_t<PivotType>>;
            return pt::arity == 1 && (N == 0 || pt::has_runtime_extents || pt::extent0 == N);
        }
    }();
    static_assert(has_matching_shape, "tdls adaptors: the pivot must be vector-like, of the "
                                      "system dimension when both are fixed-size");

    //! \brief true when the pivot argument may be written (non-const
    //! object, non-const pointee for raw pointers)
    static constexpr bool is_mutable = [] {
        if constexpr (is_raw) {
            return !std::is_const_v<std::remove_pointer_t<std::decay_t<PivotType>>>;
        } else {
            return !std::is_const_v<PivotType> &&
                   storage_traits<std::remove_cv_t<PivotType>>::is_mutable;
        }
    }();

    //! \brief true when the pivot storage is compile-time contiguous
    static constexpr bool is_internal = [] {
        if constexpr (is_raw) {
            return true;
        } else {
            return storage_traits<std::remove_cv_t<PivotType>>::is_internal;
        }
    }();

    //! \return the pivot element pointer
    //! \param[in] p pivot argument
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int*
    pointer(const PivotType& p) noexcept {
        if constexpr (is_raw) {
            return const_cast<int*>(static_cast<const int*>(p));
        } else {
            using pt = storage_traits<std::remove_cv_t<PivotType>>;
            static_assert(std::is_same_v<typename pt::value_type, int>,
                          "tdls adaptors: the pivot element type must be int");
            return pt::pointer(p);
        }
    }

    //! \return the pivot element stride
    //! \param[in] p pivot argument
    TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU static constexpr int
    stride(const PivotType& p) noexcept {
        if constexpr (is_raw) {
            return 1;
        } else {
            return storage_traits<std::remove_cv_t<PivotType>>::stride(p);
        }
    }
};

/// \brief Shared translator of the matrix right-hand-side entry points:
/// reduces the dense objects to raw arguments and forwards to the
/// _multirhs entry points, which do the pass cutting themselves.
/// Matrix right-hand sides are always routed through the external
/// addressing of the raw API: the register convention of its internal
/// mode is not the row-major layout of dense matrix objects.
/// \tparam Ctx     adaptor context of the entry point
/// \tparam inplace false: read B, write X; true: overwrite X in place (b
///                 is then ignored and may alias x)
/// \param[in]     A   factored matrix-like object
/// \param[in]     piv pivot storage produced by factorize
/// \param[in]     b   matrix-like right-hand-side block, one right-hand
///                side per column (ignored when inplace)
/// \param[in,out] x   matrix-like solution block, of the same shape as b
///                (the right-hand sides on entry when inplace)
template<typename Ctx, bool inplace, typename MatrixType, typename PivotType, typename RhsType,
         typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute_multirhs_dispatch(const MatrixType& A, const PivotType& piv, const RhsType& b,
                             SolutionType& x) {
    using mt = typename Ctx::mtraits;
    using pa = pivot_access<PivotType, Ctx::N>;
    using bt = storage_traits<std::remove_cv_t<RhsType>>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    if constexpr (Ctx::runtime_sized) {
        const int n            = mt::runtime_extent0(A);
        const int m            = bt::columns(b);
        const int rs           = xt::row_stride(x);
        const std::size_t xcol = xt::col_stride(x);
        if constexpr (inplace) {
            Ctx::dynamic_solver::substitute_inplace_multirhs(n, m, mt::pointer(A), mt::stride(A),
                                                             pa::pointer(piv), pa::stride(piv),
                                                             xt::pointer(x), rs, xcol);
        } else {
            Ctx::dynamic_solver::substitute_multirhs(n, m, mt::pointer(A), mt::stride(A),
                                                     pa::pointer(piv), pa::stride(piv),
                                                     bt::pointer(b), xt::pointer(x), rs, xcol);
        }
    } else {
        constexpr int M = bt::extent1;
        static_assert(M >= 1, "tdls adaptors: B must have at least one column");
        const int rs           = xt::row_stride(x);
        const std::size_t xcol = xt::col_stride(x);
        if constexpr (inplace) {
            Ctx::solver::template substitute_inplace_multirhs<M, false, pa::is_internal,
                                                              mt::is_internal>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), xt::pointer(x),
                rs, xcol);
        } else {
            Ctx::solver::template substitute_multirhs<M, false, pa::is_internal, mt::is_internal>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), bt::pointer(b),
                xt::pointer(x), rs, xcol);
        }
    }
}

/// \brief Shared engine of the factorize entry points: reduces the dense
/// objects to raw arguments and forwards to the raw factorize, with or
/// without the out-of-tile counter.
/// \tparam UserConfig configuration value, validated by checked_config
/// \tparam oot_diagnostics   compile the out-of-tile counter in or out
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage
/// \param[out]    oot_count out-of-tile search counter (oot_diagnostics)
/// \return false on a singular matrix.
template<auto UserConfig, bool oot_diagnostics, typename MatrixType, typename PivotType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize_dispatch(MatrixType& A, PivotType& piv, int& oot_count) {
    using ctx = adaptor_context<MatrixType, checked_config<MatrixType, UserConfig>()>;
    using mt  = typename ctx::mtraits;
    using pa  = pivot_access<PivotType, ctx::N>;
    static_assert(mt::is_mutable, "tdls adaptors: factorize writes into A");
    static_assert(!std::is_const_v<MatrixType>, "tdls adaptors: A must not be const here "
                                                "(factorize writes it)");
    static_assert(pa::is_mutable, "tdls adaptors: the pivot must be mutable here "
                                  "(factorize writes it)");
    if constexpr (ctx::runtime_sized) {
        return ctx::dynamic_solver::template factorize<oot_diagnostics>(
            mt::runtime_extent0(A), mt::pointer(A), mt::stride(A), pa::pointer(piv),
            pa::stride(piv), oot_count);
    } else {
        return ctx::solver::template factorize<pa::is_internal, mt::is_internal, oot_diagnostics>(
            mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), oot_count);
    }
}

/// \brief Shared engine of the solve entry points: factorize +
/// substitute on dense objects, with or without the out-of-tile counter.
/// \tparam UserConfig configuration value, validated by checked_config
/// \tparam oot_diagnostics   compile the out-of-tile counter in or out
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage
/// \param[in]     b         right-hand side
/// \param[out]    x         solution
/// \param[out]    oot_count out-of-tile search counter (oot_diagnostics)
/// \return false on a singular matrix.
template<auto UserConfig, bool oot_diagnostics, typename MatrixType, typename PivotType,
         typename RhsType, typename SolutionType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve_dispatch(MatrixType& A, PivotType& piv, const RhsType& b, SolutionType& x, int& oot_count) {
    using ctx = adaptor_context<MatrixType, checked_config<MatrixType, UserConfig>()>;
    using mt  = typename ctx::mtraits;
    using pa  = pivot_access<PivotType, ctx::N>;
    using bt  = storage_traits<std::remove_cv_t<RhsType>>;
    using xt  = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(mt::is_mutable, "tdls adaptors: solve factors A in place");
    static_assert(xt::is_mutable, "tdls adaptors: solve writes into x");
    static_assert(!std::is_const_v<MatrixType> && !std::is_const_v<SolutionType>,
                  "tdls adaptors: A and x must not be const here (solve writes them)");
    static_assert(pa::is_mutable, "tdls adaptors: the pivot must be mutable here "
                                  "(solve writes it)");
    if constexpr (bt::arity == 2) {
        check_multirhs_pair<RhsType, SolutionType, typename ctx::scalar, ctx::N>();
        if (!factorize_dispatch<UserConfig, oot_diagnostics>(A, piv, oot_count)) return false;
        substitute_multirhs_dispatch<ctx, false>(A, piv, b, x);
        return true;
    } else {
        check_vector<RhsType, typename ctx::scalar, ctx::N>();
        check_vector<SolutionType, typename ctx::scalar, ctx::N>();
        check_rhs_pair<RhsType, SolutionType>();
        if constexpr (ctx::runtime_sized) {
            return ctx::dynamic_solver::template solve<oot_diagnostics>(
                mt::runtime_extent0(A), mt::pointer(A), mt::stride(A), pa::pointer(piv),
                pa::stride(piv), bt::pointer(b), xt::pointer(x), xt::stride(x), oot_count);
        } else {
            return ctx::solver::template solve<xt::is_internal, pa::is_internal, mt::is_internal,
                                               oot_diagnostics>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), bt::pointer(b),
                xt::pointer(x), xt::stride(x), oot_count);
        }
    }
}

/// \brief Shared engine of the solve_inplace entry points: fused
/// factorization on dense objects, with or without the out-of-tile
/// counter.
/// \tparam UserConfig configuration value, validated by checked_config
/// \tparam oot_diagnostics   compile the out-of-tile counter in or out
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage
/// \param[in,out] y         right-hand side on entry, solution on exit
/// \param[out]    oot_count out-of-tile search counter (oot_diagnostics)
/// \return false on a singular matrix.
template<auto UserConfig, bool oot_diagnostics, typename MatrixType, typename PivotType,
         typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve_inplace_dispatch(MatrixType& A, PivotType& piv, VectorType& y, int& oot_count) {
    using ctx = adaptor_context<MatrixType, checked_config<MatrixType, UserConfig>()>;
    using mt  = typename ctx::mtraits;
    using pa  = pivot_access<PivotType, ctx::N>;
    using yt  = storage_traits<std::remove_cv_t<VectorType>>;
    static_assert(mt::is_mutable, "tdls adaptors: solve_inplace factors A in place");
    static_assert(yt::is_mutable, "tdls adaptors: solve_inplace writes into y");
    static_assert(!std::is_const_v<MatrixType> && !std::is_const_v<VectorType>,
                  "tdls adaptors: A and y must not be const here (solve_inplace writes them)");
    static_assert(pa::is_mutable, "tdls adaptors: the pivot must be mutable here "
                                  "(solve_inplace writes it)");
    if constexpr (yt::arity == 2) {
        check_multirhs_pair<VectorType, VectorType, typename ctx::scalar, ctx::N>();
        if (!factorize_dispatch<UserConfig, oot_diagnostics>(A, piv, oot_count)) return false;
        substitute_multirhs_dispatch<ctx, true>(A, piv, y, y);
        return true;
    } else {
        check_vector<VectorType, typename ctx::scalar, ctx::N>();
        if constexpr (ctx::runtime_sized) {
            return ctx::dynamic_solver::template solve_inplace<oot_diagnostics>(
                mt::runtime_extent0(A), mt::pointer(A), mt::stride(A), pa::pointer(piv),
                pa::stride(piv), yt::pointer(y), yt::stride(y), oot_count);
        } else {
            return ctx::solver::template solve_inplace<yt::is_internal, pa::is_internal,
                                                       mt::is_internal, oot_diagnostics>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), yt::pointer(y),
                yt::stride(y), oot_count);
        }
    }
}

/// \brief Shared engine of the factorize_forward_inplace entry points:
/// first half of solve_inplace on dense objects, with or without the
/// out-of-tile counter.
/// \tparam UserConfig configuration value, validated by checked_config
/// \tparam oot_diagnostics   compile the out-of-tile counter in or out
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage
/// \param[in,out] y         right-hand side on entry, the column that the
///                second half reads on exit
/// \param[out]    oot_count out-of-tile search counter (oot_diagnostics)
/// \return false on a singular matrix.
template<auto UserConfig, bool oot_diagnostics, typename MatrixType, typename PivotType,
         typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize_forward_inplace_dispatch(MatrixType& A, PivotType& piv, VectorType& y, int& oot_count) {
    using ctx = adaptor_context<MatrixType, checked_config<MatrixType, UserConfig>()>;
    using mt  = typename ctx::mtraits;
    using pa  = pivot_access<PivotType, ctx::N>;
    using yt  = storage_traits<std::remove_cv_t<VectorType>>;
    static_assert(mt::is_mutable, "tdls adaptors: factorize_forward_inplace factors A in place");
    static_assert(yt::is_mutable, "tdls adaptors: factorize_forward_inplace writes into y");
    static_assert(!std::is_const_v<MatrixType> && !std::is_const_v<VectorType>,
                  "tdls adaptors: A and y must not be const here "
                  "(factorize_forward_inplace writes them)");
    static_assert(pa::is_mutable, "tdls adaptors: the pivot must be mutable here "
                                  "(factorize_forward_inplace writes it)");
    check_vector<VectorType, typename ctx::scalar, ctx::N>();
    if constexpr (ctx::runtime_sized) {
        return ctx::dynamic_solver::template factorize_forward_inplace<oot_diagnostics>(
            mt::runtime_extent0(A), mt::pointer(A), mt::stride(A), pa::pointer(piv),
            pa::stride(piv), yt::pointer(y), yt::stride(y), oot_count);
    } else {
        return ctx::solver::template factorize_forward_inplace<yt::is_internal, pa::is_internal,
                                                               mt::is_internal, oot_diagnostics>(
            mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), yt::pointer(y),
            yt::stride(y), oot_count);
    }
}

} // namespace detail



/// \brief Factor a dense matrix object in place, A := P*L*U.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \return false on a singular matrix.
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool factorize(MatrixType& A,
                                                                              PivotType& piv) {
    int unused = 0;
    return detail::factorize_dispatch<UserConfig, false>(A, piv, unused);
}

/// \brief Default-configuration overload of factorize.
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \return false on a singular matrix.
template<typename MatrixType, typename PivotType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool factorize(MatrixType& A,
                                                                              PivotType& piv) {
    return factorize<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv);
}

/// \brief Counting overload of factorize: also reports the number of
/// columns whose best in-tile pivot fell below oot_pivot_threshold.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix.
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize(MatrixType& A, PivotType& piv, int& oot_count) {
    return detail::factorize_dispatch<UserConfig, true>(A, piv, oot_count);
}

/// \brief Default-configuration counting overload of factorize.
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix.
template<typename MatrixType, typename PivotType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize(MatrixType& A, PivotType& piv, int& oot_count) {
    return factorize<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, oot_count);
}

/// \brief Solve A x = b on dense objects: factorize + substitute.
///
/// With a matrix-like b (and x), all its columns are solved against the
/// one factorization: A X = B. TiledLUppConfig::pass_width then cuts the
/// substitution into passes. The forward pass is not folded into the
/// factorization on that path (see the raw solve_multirhs).
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \param[in]     b   right-hand side, in original order: vector-like, or
///                matrix-like holding one right-hand side per column
/// \param[out]    x   solution, of the same shape as b
/// \return false on a singular matrix.
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename RhsType, typename SolutionType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve(MatrixType& A, PivotType& piv, const RhsType& b, SolutionType& x) {
    int unused = 0;
    return detail::solve_dispatch<UserConfig, false>(A, piv, b, x, unused);
}

/// \brief Default-configuration overload of solve.
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \param[in]     b   right-hand side, in original order: vector-like, or
///                matrix-like holding one right-hand side per column
/// \param[out]    x   solution, of the same shape as b
/// \return false on a singular matrix.
template<typename MatrixType, typename PivotType, typename RhsType, typename SolutionType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve(MatrixType& A, PivotType& piv, const RhsType& b, SolutionType& x) {
    return solve<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, b, x);
}

/// \brief Counting overload of solve: also reports the number of
/// columns whose best in-tile pivot fell below oot_pivot_threshold.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[in]     b         right-hand side, in original order
/// \param[out]    x         solution, of the same shape as b
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix.
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename RhsType, typename SolutionType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve(MatrixType& A, PivotType& piv, const RhsType& b, SolutionType& x, int& oot_count) {
    return detail::solve_dispatch<UserConfig, true>(A, piv, b, x, oot_count);
}

/// \brief Default-configuration counting overload of solve.
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[in]     b         right-hand side, in original order
/// \param[out]    x         solution, of the same shape as b
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix.
template<typename MatrixType, typename PivotType, typename RhsType, typename SolutionType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve(MatrixType& A, PivotType& piv, const RhsType& b, SolutionType& x, int& oot_count) {
    return solve<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, b, x, oot_count);
}

/// \brief Solve A y = y on dense objects with the fused factorization
/// (forward substitution folded into factorize, backward pass after).
///
/// With a matrix-like y, all its columns are overwritten by the
/// solutions against the one factorization. TiledLUppConfig::pass_width
/// then cuts the substitution into passes. The forward pass is not folded
/// into the factorization on that path (see the raw
/// solve_inplace_multirhs).
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \param[in,out] y   right-hand side on entry, solution on exit:
///                vector-like, or matrix-like holding one right-hand
///                side per column
/// \return false on a singular matrix (a vector-like y is then
///         unspecified, partially updated or untouched depending on the
///         path; a matrix-like y is untouched).
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve_inplace(MatrixType& A, PivotType& piv, VectorType& y) {
    int unused = 0;
    return detail::solve_inplace_dispatch<UserConfig, false>(A, piv, y, unused);
}

/// \brief Default-configuration overload of solve_inplace.
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \param[in,out] y   right-hand side on entry, solution on exit:
///                vector-like, or matrix-like holding one right-hand
///                side per column
/// \return false on a singular matrix (a vector-like y is then
///         unspecified, partially updated or untouched depending on the
///         path; a matrix-like y is untouched).
template<typename MatrixType, typename PivotType, typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve_inplace(MatrixType& A, PivotType& piv, VectorType& y) {
    return solve_inplace<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, y);
}

/// \brief Counting overload of solve_inplace: also reports the number
/// of columns whose best in-tile pivot fell below oot_pivot_threshold.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[in,out] y         right-hand side on entry, solution on exit
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix (a vector-like y is then
///         unspecified, partially updated or untouched depending on the
///         path; a matrix-like y is untouched).
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve_inplace(MatrixType& A, PivotType& piv, VectorType& y, int& oot_count) {
    return detail::solve_inplace_dispatch<UserConfig, true>(A, piv, y, oot_count);
}

/// \brief Default-configuration counting overload of solve_inplace.
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[in,out] y         right-hand side on entry, solution on exit
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix (a vector-like y is then
///         unspecified, partially updated or untouched depending on the
///         path; a matrix-like y is untouched).
template<typename MatrixType, typename PivotType, typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
solve_inplace(MatrixType& A, PivotType& piv, VectorType& y, int& oot_count) {
    return solve_inplace<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, y,
                                                                               oot_count);
}

/// \brief First half of solve_inplace on dense objects: the
/// factorization with the forward substitution folded in.
///
/// The second half is backward_inplace_multirhs. The two calls under one
/// configuration give the bits of solve_inplace. The second half may take
/// another configuration of the same format (see same_factor_format). Both
/// have one right-hand side and ignore TiledLUppConfig::pass_width.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \param[in,out] y   vector-like: right-hand side on entry, L^-1 P y on
///                exit, the column that the second half reads
/// \return false on a singular matrix (y is then unspecified, partially
///         updated or untouched depending on the path).
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize_forward_inplace(MatrixType& A, PivotType& piv, VectorType& y) {
    int unused = 0;
    return detail::factorize_forward_inplace_dispatch<UserConfig, false>(A, piv, y, unused);
}

/// \brief Default-configuration overload of factorize_forward_inplace.
/// \param[in,out] A   matrix-like object (factored in place)
/// \param[in,out] piv pivot storage: int pointer/array or dense int object
/// \param[in,out] y   vector-like: right-hand side on entry, L^-1 P y on
///                exit, the column that the second half reads
/// \return false on a singular matrix (y is then unspecified, partially
///         updated or untouched depending on the path).
template<typename MatrixType, typename PivotType, typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize_forward_inplace(MatrixType& A, PivotType& piv, VectorType& y) {
    return factorize_forward_inplace<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv,
                                                                                           y);
}

/// \brief Counting overload of factorize_forward_inplace: also reports the
/// number of columns whose best in-tile pivot fell below
/// oot_pivot_threshold.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[in,out] y         vector-like: right-hand side on entry, L^-1 P y
///                on exit, the column that the second half reads
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix (y is then unspecified, partially
///         updated or untouched depending on the path).
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize_forward_inplace(MatrixType& A, PivotType& piv, VectorType& y, int& oot_count) {
    return detail::factorize_forward_inplace_dispatch<UserConfig, true>(A, piv, y, oot_count);
}

/// \brief Default-configuration counting overload of
/// factorize_forward_inplace.
/// \param[in,out] A         matrix-like object (factored in place)
/// \param[in,out] piv       pivot storage: int pointer/array or dense int object
/// \param[in,out] y         vector-like: right-hand side on entry, L^-1 P y
///                on exit, the column that the second half reads
/// \param[out]    oot_count number of columns whose best in-tile
///                pivot fell below oot_pivot_threshold
/// \return false on a singular matrix (y is then unspecified, partially
///         updated or untouched depending on the path).
template<typename MatrixType, typename PivotType, typename VectorType>
[[nodiscard]] TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr bool
factorize_forward_inplace(MatrixType& A, PivotType& piv, VectorType& y, int& oot_count) {
    return factorize_forward_inplace<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(
        A, piv, y, oot_count);
}

/// \brief Solve x := U^-1 L^-1 P b on dense objects, from a prior
/// factorize. b and x must not alias.
///
/// With a matrix-like b (and x), every column of b is solved into the
/// matching column of x. TiledLUppConfig::pass_width then cuts the
/// substitution into passes.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in]  A   factored matrix-like object
/// \param[in]  piv pivot storage produced by factorize
/// \param[in]  b   right-hand side, in original order: vector-like, or
///             matrix-like holding one right-hand side per column
/// \param[out] x   solution, of the same shape as b
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename RhsType, typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute(const MatrixType& A, const PivotType& piv, const RhsType& b, SolutionType& x) {
    using ctx =
        detail::adaptor_context<MatrixType, detail::checked_config<MatrixType, UserConfig>()>;
    using mt = typename ctx::mtraits;
    using pa = detail::pivot_access<PivotType, ctx::N>;
    using bt = storage_traits<std::remove_cv_t<RhsType>>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(xt::is_mutable, "tdls adaptors: substitute writes into x");
    static_assert(!std::is_const_v<SolutionType>,
                  "tdls adaptors: x must not be const here (substitute writes it)");
    if constexpr (bt::arity == 2) {
        detail::check_multirhs_pair<RhsType, SolutionType, typename ctx::scalar, ctx::N>();
        detail::substitute_multirhs_dispatch<ctx, false>(A, piv, b, x);
    } else {
        detail::check_vector<RhsType, typename ctx::scalar, ctx::N>();
        detail::check_vector<SolutionType, typename ctx::scalar, ctx::N>();
        detail::check_rhs_pair<RhsType, SolutionType>();
        if constexpr (ctx::runtime_sized) {
            ctx::dynamic_solver::substitute(mt::runtime_extent0(A), mt::pointer(A), mt::stride(A),
                                            pa::pointer(piv), pa::stride(piv), bt::pointer(b),
                                            xt::pointer(x), xt::stride(x));
        } else {
            ctx::solver::template substitute<xt::is_internal, pa::is_internal, mt::is_internal>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), bt::pointer(b),
                xt::pointer(x), xt::stride(x));
        }
    }
}

/// \brief Default-configuration overload of substitute.
/// \param[in]  A   factored matrix-like object
/// \param[in]  piv pivot storage produced by factorize
/// \param[in]  b   right-hand side, in original order: vector-like, or
///             matrix-like holding one right-hand side per column
/// \param[out] x   solution, of the same shape as b
template<typename MatrixType, typename PivotType, typename RhsType, typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute(const MatrixType& A, const PivotType& piv, const RhsType& b, SolutionType& x) {
    substitute<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, b, x);
}

/// \brief Solve in place on dense objects: x holds the unpermuted
/// right-hand side on entry and the solution on exit.
///
/// With a matrix-like x, every column is overwritten by its solution.
/// TiledLUppConfig::pass_width then cuts the substitution into passes.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in]     A   factored matrix-like object
/// \param[in]     piv pivot storage produced by factorize
/// \param[in,out] x   right-hand side, then solution: vector-like, or
///                matrix-like holding one right-hand side per column
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute_inplace(const MatrixType& A, const PivotType& piv, SolutionType& x) {
    using ctx =
        detail::adaptor_context<MatrixType, detail::checked_config<MatrixType, UserConfig>()>;
    using mt = typename ctx::mtraits;
    using pa = detail::pivot_access<PivotType, ctx::N>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(xt::is_mutable, "tdls adaptors: substitute_inplace writes into x");
    static_assert(!std::is_const_v<SolutionType>,
                  "tdls adaptors: x must not be const here (substitute_inplace writes it)");
    if constexpr (xt::arity == 2) {
        detail::check_multirhs_pair<SolutionType, SolutionType, typename ctx::scalar, ctx::N>();
        detail::substitute_multirhs_dispatch<ctx, true>(A, piv, x, x);
    } else {
        detail::check_vector<SolutionType, typename ctx::scalar, ctx::N>();
        if constexpr (ctx::runtime_sized) {
            ctx::dynamic_solver::substitute_inplace(mt::runtime_extent0(A), mt::pointer(A),
                                                    mt::stride(A), pa::pointer(piv),
                                                    pa::stride(piv), xt::pointer(x), xt::stride(x));
        } else {
            ctx::solver::template substitute_inplace<xt::is_internal, pa::is_internal,
                                                     mt::is_internal>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), xt::pointer(x),
                xt::stride(x));
        }
    }
}

/// \brief Default-configuration overload of substitute_inplace.
/// \param[in]     A   factored matrix-like object
/// \param[in]     piv pivot storage produced by factorize
/// \param[in,out] x   right-hand side, then solution: vector-like, or
///                matrix-like holding one right-hand side per column
template<typename MatrixType, typename PivotType, typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute_inplace(const MatrixType& A, const PivotType& piv, SolutionType& x) {
    substitute_inplace<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, x);
}

/// \brief Second half of solve_inplace on dense objects, after
/// factorize_forward_inplace: x := U^-1 x.
///
/// The backward_inplace_multirhs of the raw API with one column, solved in
/// one pass: TiledLUppConfig::pass_width is ignored.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type, of the format of the
///         factorization (see same_factor_format)
/// \param[in]     A   factored matrix-like object
/// \param[in]     piv pivot storage produced by the first half
/// \param[in,out] x   vector-like: the column left by the first half on
///                entry, the solution on exit
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
backward_inplace_multirhs(const MatrixType& A, const PivotType& piv, SolutionType& x) {
    using ctx =
        detail::adaptor_context<MatrixType, detail::checked_config<MatrixType, UserConfig>()>;
    using mt = typename ctx::mtraits;
    using pa = detail::pivot_access<PivotType, ctx::N>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(xt::is_mutable, "tdls adaptors: backward_inplace_multirhs writes into x");
    static_assert(!std::is_const_v<SolutionType>,
                  "tdls adaptors: x must not be const here (backward_inplace_multirhs writes it)");
    detail::check_vector<SolutionType, typename ctx::scalar, ctx::N>();
    if constexpr (ctx::runtime_sized) {
        ctx::dynamic_solver::backward_inplace_multirhs(
            mt::runtime_extent0(A), 1, mt::pointer(A), mt::stride(A), pa::pointer(piv),
            pa::stride(piv), xt::pointer(x), xt::stride(x), 0);
    } else {
        ctx::solver::template backward_inplace_multirhs<1, xt::is_internal, pa::is_internal,
                                                        mt::is_internal>(
            mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), xt::pointer(x),
            xt::stride(x), 0);
    }
}

/// \brief Default-configuration overload of backward_inplace_multirhs.
/// \param[in]     A   factored matrix-like object
/// \param[in]     piv pivot storage produced by the first half
/// \param[in,out] x   vector-like: the column left by the first half on
///                entry, the solution on exit
template<typename MatrixType, typename PivotType, typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
backward_inplace_multirhs(const MatrixType& A, const PivotType& piv, SolutionType& x) {
    backward_inplace_multirhs<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, x);
}

/// \brief Solve A x = e_col on dense objects, from a prior factorize:
/// the consistent-tangent-operator path.
///
/// With a matrix-like x, its columns receive the solutions of the
/// consecutive canonical columns e_col .. e_{col+M-1}, M being the
/// column count of x, every L/U tile loaded once for the block. M is
/// read from x: at compile time on the fixed-size path, at run time
/// for a runtime-sized x, which the runtime-sized matrix path accepts
/// exactly as substitute does for its right-hand-side block.
/// TiledLUppConfig::pass_width then cuts the substitution into passes.
/// \tparam UserConfig compile-time knobs, a constexpr TiledLUppConfig
///         value of the matrix scalar type
/// \param[in]  A   factored matrix-like object
/// \param[in]  piv pivot storage produced by factorize
/// \param[in]  col index of the canonical column e_col (the first one
///             with a matrix-like x)
/// \param[out] x   vector-like solution, or matrix-like holding one
///             solution per canonical column
template<detail::solver_config auto UserConfig, typename MatrixType, typename PivotType,
         typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute_canonical(const MatrixType& A, const PivotType& piv, const int col, SolutionType& x) {
    using ctx =
        detail::adaptor_context<MatrixType, detail::checked_config<MatrixType, UserConfig>()>;
    using mt = typename ctx::mtraits;
    using pa = detail::pivot_access<PivotType, ctx::N>;
    using xt = storage_traits<std::remove_cv_t<SolutionType>>;
    static_assert(xt::is_mutable, "tdls adaptors: substitute_canonical writes into x");
    static_assert(!std::is_const_v<SolutionType>,
                  "tdls adaptors: x must not be const here (substitute_canonical writes it)");
    if constexpr (xt::arity == 2) {
        detail::check_multirhs_pair<SolutionType, SolutionType, typename ctx::scalar, ctx::N>();
        if constexpr (ctx::runtime_sized) {
            ctx::dynamic_solver::substitute_canonical_multirhs(
                mt::runtime_extent0(A), xt::columns(x), mt::pointer(A), mt::stride(A),
                pa::pointer(piv), pa::stride(piv), col, xt::pointer(x), xt::row_stride(x),
                xt::col_stride(x));
        } else {
            constexpr int M = xt::extent1;
            static_assert(M >= 1, "tdls adaptors: x must have at least one column");
            ctx::solver::template substitute_canonical_multirhs<M, false, pa::is_internal,
                                                                mt::is_internal>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), col,
                xt::pointer(x), xt::row_stride(x), xt::col_stride(x));
        }
    } else {
        detail::check_vector<SolutionType, typename ctx::scalar, ctx::N>();
        if constexpr (ctx::runtime_sized) {
            ctx::dynamic_solver::substitute_canonical(
                mt::runtime_extent0(A), mt::pointer(A), mt::stride(A), pa::pointer(piv),
                pa::stride(piv), col, xt::pointer(x), xt::stride(x));
        } else {
            ctx::solver::template substitute_canonical<xt::is_internal, pa::is_internal,
                                                       mt::is_internal>(
                mt::pointer(A), mt::stride(A), pa::pointer(piv), pa::stride(piv), col,
                xt::pointer(x), xt::stride(x));
        }
    }
}

/// \brief Default-configuration overload of substitute_canonical.
/// \param[in]  A   factored matrix-like object
/// \param[in]  piv pivot storage produced by factorize
/// \param[in]  col index of the canonical column e_col (the first one
///             with a matrix-like x)
/// \param[out] x   vector-like solution, or matrix-like holding one
///             solution per canonical column
template<typename MatrixType, typename PivotType, typename SolutionType>
TDLS_HOST_DEVICE TDLS_FORCE_INLINE_GPU constexpr void
substitute_canonical(const MatrixType& A, const PivotType& piv, const int col, SolutionType& x) {
    substitute_canonical<TiledLUppConfig<detail::matrix_scalar<MatrixType>>{}>(A, piv, col, x);
}



} // namespace tdls



#endif // TDLS_TFEL_ADAPTORS_HPP
