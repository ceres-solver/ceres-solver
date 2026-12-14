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

#include "ceres/internal/householder_vector.h"

#include <Eigen/Core>
#include <cmath>
#include <limits>

#include "ceres/eigen.h"
#include "ceres/test_util.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::internal {

using ::testing::DoubleNear;

// Checks that H * x = ||x|| * [0 ... 0 1]' and that H is orthogonal. The
// comparison is relative to ||x|| so that it applies to vectors of any
// magnitude.
template <int N>
static void ExpectHouseholderReflectsOntoLastAxis(const Vector& x) {
  const double kTolerance = 1e-14;
  using FixedVector = Eigen::Matrix<double, N, 1>;
  using FixedMatrix = Eigen::Matrix<double, N, N>;

  const FixedVector fixed_x = x;  // NOLINT(performance-unnecessary-copy-initialization)
  FixedVector v(x.rows());
  double beta;

  // NOTE: The explicit template arguments are needed here because
  // ComputeHouseholderVector is templated and some versions of MSVC
  // have trouble deducing the type of v automatically.
  ComputeHouseholderVector<FixedVector, double, N>(fixed_x, &v, &beta);
  ASSERT_TRUE(std::isfinite(beta));
  ASSERT_TRUE(v.allFinite());
  EXPECT_EQ(v(x.rows() - 1), 1.0);
  // ||v|| is at most about 2 / epsilon, so that applying H to a vector of any
  // representable magnitude does not overflow because of v.
  constexpr double kVectorNormBound =
      2.0 / std::numeric_limits<double>::epsilon() + 2.0;
  EXPECT_LE(v.norm(), kVectorNormBound);

  // H is linear, so applying it to x / ||x|| checks the reflection without
  // the update x_n - (x_n - ||x||), which overflows for |x_n| > DBL_MAX / 2.
  const double norm = x.stableNorm();
  const FixedVector unit_x = fixed_x / norm;
  const Vector result = ApplyHouseholderVector(unit_x, v, beta);
  const Vector expected_result = Vector::Unit(x.rows(), x.rows() - 1);

  EXPECT_THAT(result, MatrixPointwise(DoubleNear(kTolerance), expected_result));

  const FixedMatrix identity = FixedMatrix::Identity(x.rows(), x.rows());
  const FixedMatrix householder = identity - beta * v * v.transpose();
  const Matrix product = householder.transpose() * householder;
  EXPECT_THAT(product,
              MatrixPointwise(DoubleNear(kTolerance), Matrix(identity)));
}

// Checks the vector of dynamic size and of the matching fixed size.
static void HouseholderTestHelper(const Vector& x) {
  constexpr int kSize3 = 3;
  constexpr int kSize4 = 4;

  {
    SCOPED_TRACE("dynamic size");
    ExpectHouseholderReflectsOntoLastAxis<Eigen::Dynamic>(x);
  }

  SCOPED_TRACE("fixed size");
  if (x.rows() == kSize3) {
    ExpectHouseholderReflectsOntoLastAxis<kSize3>(x);
  } else {
    ASSERT_EQ(x.rows(), kSize4);
    ExpectHouseholderReflectsOntoLastAxis<kSize4>(x);
  }
}

TEST(HouseholderVector, ZeroPositive) {
  Vector x(3);
  x << 0.0, 0.0, 0.25;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, ZeroNegative) {
  Vector x(3);
  x << 0.0, 0.0, -0.25;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NearZeroPositive) {
  Vector x(3);
  x << 1e-18, 1e-18, 0.25;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NearZeroNegative) {
  Vector x(3);
  x << 1e-18, 1e-18, -0.25;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NonZeroNegative) {
  Vector x(3);
  x << 1.0, 0.0, -3.0;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NonZeroPositive) {
  Vector x(3);
  x << 1.0, 1.0, 1.0;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NonZeroPositive_Size4) {
  Vector x(4);
  x << 1.0, 1.0, 0.0, 2.0;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, ZeroVector) {
  Vector x = Vector::Zero(3);
  Vector v(3);
  double beta;

  ComputeHouseholderVector<Vector, double, Eigen::Dynamic>(x, &v, &beta);

  EXPECT_EQ(beta, 0.0);
  EXPECT_EQ(v(2), 1.0);
}

TEST(HouseholderVector, SmallHeadRelativeToNegativePivot) {
  Vector x(3);
  x << 1e-9, 1e-9, -1e9;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, SmallHeadRelativeToPositivePivot) {
  Vector x(3);
  x << 1e-9, 1e-9, 1e9;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, SmallVector) {
  Vector x(3);
  x << 1e-9, -2e-9, 3e-9;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NegligibleHeadOfNegativePivot) {
  Vector x(3);
  x << 1e-30, 1e-30, -1.0;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NegligibleHeadOfHugePositivePivot) {
  Vector x(3);
  x << 1e-300, 1e-300, 1e300;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, HugePositivePivot) {
  Vector x(3);
  x << 1e200, -2e200, 3e200;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, HugeNegativePivot) {
  Vector x(3);
  x << 1e200, -2e200, -3e200;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NegativePivotBelowHalfOfLargestDouble) {
  // x_n - ||x|| overflows to -inf.
  Vector x(3);
  x << 1e307, 1e307, -1e308;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, PositivePivotAboveHalfOfLargestDouble) {
  // x_n + ||x|| overflows to +inf.
  Vector x(3);
  x << 1e307, 1e307, 1e308;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, NegligibleHeadOfLargestPositivePivot) {
  // The head is negligible, but its product with a vector of magnitude x_n
  // overflows unless the head of v is zero.
  Vector x(3);
  x << 1e290, 1e290, 1e308;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, TinyPositivePivot) {
  Vector x(3);
  x << 1e-200, -2e-200, 3e-200;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, TinyNegativePivot) {
  Vector x(3);
  x << 1e-200, -2e-200, -3e-200;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, SubnormalHeadOfPositivePivot) {
  Vector x(3);
  x << 1e-310, 1e-310, 1e-300;

  HouseholderTestHelper(x);
}

TEST(HouseholderVector, LastElementZero) {
  Vector x(4);
  x << 1.0, 1.0, 0.0, 0.0;

  HouseholderTestHelper(x);
}

}  // namespace ceres::internal
