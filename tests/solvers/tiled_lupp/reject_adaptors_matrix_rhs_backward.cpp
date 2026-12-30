/// \file
/// \brief Negative compilation test: backward_inplace_multirhs of the
/// adaptors, the second half of solve_inplace, must reject a matrix-like
/// right-hand side.
/// \author Tristan Chenaille
/// \copyright Copyright (C) 2026 CEA. All rights reserved.
/// This project is publicly released under the BSD 3-Clause License
/// (see the LICENSE file). CEA may also distribute it under specific
/// licensing conditions.
///
/// This translation unit must NOT compile. ctest builds it on purpose
/// and passes only when the compiler emits the shape diagnostic of the
/// adaptors: the two halves of a solve in place take one column.

#include <tdls/tdls.hpp>

namespace {

/// \brief Row-major indexing policy of the matrix mock: the shape of
/// tfel::math::RowMajorIndexingPolicy.
/// \tparam N number of rows
/// \tparam M number of columns
template<int N, int M>
struct MockMatrixPolicy {
    using size_type            = int;
    static constexpr int arity = 2;
    constexpr int size(const int d) const {
        return d == 0 ? N : M;
    }
    constexpr int getIndex(const int i, const int j) const {
        return i * M + j;
    }
};

/// \brief Fixed-size contiguous matrix mock.
/// \tparam N number of rows
/// \tparam M number of columns
template<int N, int M>
struct MockMatrix {
    using indexing_policy = MockMatrixPolicy<N, M>;
    double v[N * M];
    double* data() {
        return v;
    }
    const double* data() const {
        return v;
    }
};

} // namespace

int main() {
    MockMatrix<3, 3> A{};
    MockMatrix<3, 2> Y{};
    int piv[3]{};
    tdls::backward_inplace_multirhs(A, piv, Y);
    return 0;
}
