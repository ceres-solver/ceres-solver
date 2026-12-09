// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2023 Google Inc. All rights reserved.
// http://code.google.com/p/ceres-solver/
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of Google Inc. nor the names of its contributors may be
//   used to endorse or promote products derived from this software without
//   specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Author: vitus@google.com (Michael Vitus)

#ifndef CERES_PUBLIC_INTERNAL_HOUSEHOLDER_VECTOR_H_
#define CERES_PUBLIC_INTERNAL_HOUSEHOLDER_VECTOR_H_

// IWYU pragma: private

#include <cmath>
#include <limits>

#include "Eigen/Core"
#include "absl/log/absl_check.h"
#include "ceres/internal/accurate_norm.h"

namespace ceres::internal {

// Algorithm 5.1.1 from 'Matrix Computations' by Golub et al. (Johns Hopkins
// Studies in Mathematical Sciences) but using the nth element of the input
// vector as pivot instead of first. This computes the vector v with v(n) = 1
// and beta such that H = I - beta * v * v^T is orthogonal and
// H * x = ||x||_2 * e_n.
//
// With s = ||x(1:n-1)||_2 and mu = ||x||_2, the pivot is v_n = x_n - mu. The
// computation uses these norms instead of their squares so that it neither
// overflows nor underflows, and it avoids the cancellation in x_n - mu for a
// positive x_n by expanding v_n = -s^2 / (x_n + mu). Computing
// beta = 2 / ||v||_2^2 from the normalized v instead of from s keeps H
// orthogonal even if s is subnormal and has lost precision.
//
// NOTE: Some versions of MSVC have trouble deducing the type of v if
// you do not specify all the template arguments explicitly.
template <typename XVectorType, typename Scalar, int N>
void ComputeHouseholderVector(const XVectorType& x,
                              Eigen::Matrix<Scalar, N, 1>* v,
                              Scalar* beta) {
  ABSL_CHECK(beta != nullptr);
  ABSL_CHECK(v != nullptr);
  ABSL_CHECK_GT(x.rows(), 1);
  ABSL_CHECK_EQ(x.rows(), v->rows());

  using std::fpclassify;

  // A head of fixed size lets Eigen unroll the loops over its coefficients.
  const auto head = [](auto& vector) {
    if constexpr (N == Eigen::Dynamic) {
      return vector.head(vector.rows() - 1);
    } else {
      return vector.template head<N - 1>();
    }
  };

  const Eigen::Index n = x.rows();
  const Scalar s = AccurateNorm(head(x));
  const Scalar x_pivot = x(n - 1);
  const Scalar mu = AccurateNorm(s, x_pivot);

  *v = x;
  (*v)(n - 1) = Scalar(1.0);

  // The reflection of the zero vector is arbitrary. The identity keeps it.
  if (fpclassify(mu) == FP_ZERO) {
    *beta = Scalar(0.0);
    return;
  }

  if (x_pivot <= Scalar(0.0)) {
    // Both terms of x_n - mu are nonpositive, which leaves no cancellation and
    // gives |v_n| >= mu >= s. Dividing by mu first keeps the factor
    // x_n / mu - 1 within [-2, -1], whereas x_n - mu overflows once |x_n|
    // exceeds half the largest finite value.
    head(*v) /= mu;
    head(*v) /= x_pivot / mu - Scalar(1.0);
  } else {
    // A head below the rounding error of x_n leaves x already aligned with e_n
    // to working precision. The identity then reflects it, and a zero head
    // keeps v' * y as small as y_n for any y. The check also bounds
    // (x_n + mu) / s and thus ||v||_2 by about 2 / epsilon.
    if (s <= std::numeric_limits<Scalar>::epsilon() * x_pivot) {
      head(*v).setZero();
      *beta = Scalar(0.0);
      return;
    }

    // Dividing x(1:n-1) by v_n = -s^2 / (x_n + mu) in two bounded factors
    // avoids the underflow of s^2. Dividing x_n and mu by s separately avoids
    // the overflow of x_n + mu once x_n exceeds half the largest finite value,
    // since both quotients are bounded by about 1 / epsilon.
    head(*v) /= s;
    head(*v) *= -(x_pivot / s + mu / s);
  }

  // The square of ||v(1:n-1)||_2 cannot overflow because of its bound, and
  // squares that underflow are negligible compared to v_n^2 = 1.
  *beta = Scalar(2.0) / (Scalar(1.0) + head(*v).squaredNorm());
}

template <typename XVectorType, typename Derived>
typename Derived::PlainObject ApplyHouseholderVector(
    const XVectorType& y,
    const Eigen::MatrixBase<Derived>& v,
    const typename Derived::Scalar& beta) {
  return (y - v * (beta * (v.transpose() * y)));
}

}  // namespace ceres::internal

#endif  // CERES_PUBLIC_INTERNAL_HOUSEHOLDER_VECTOR_H_
