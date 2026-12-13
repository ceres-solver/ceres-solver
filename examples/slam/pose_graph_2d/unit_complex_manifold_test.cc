// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2026 Google Inc. All rights reserved.
// http://ceres-solver.org/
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
// Author: sergiu.deitsch@gmail.com (Sergiu Deitsch)

#include "unit_complex_manifold.h"

#include <cmath>
#include <limits>
#include <memory>

#include "Eigen/Core"
#include "ceres/constants.h"
#include "ceres/eigen.h"
#include "ceres/manifold.h"
#include "ceres/manifold_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::examples {
namespace {

using ::testing::DoubleNear;
using ::testing::Pointwise;

constexpr double kTolerance = 1e-14;
constexpr double kInvariantTolerance = 1e-9;

Eigen::Vector2d UnitComplex(double yaw_radians) {
  return {std::cos(yaw_radians), std::sin(yaw_radians)};
}

// The yaw of the point x on the circle at which Plus and Minus are evaluated.
class UnitComplexManifoldAt : public ::testing::TestWithParam<double> {
 protected:
  std::unique_ptr<Manifold> manifold_{UnitComplexManifold::Create()};
};

TEST_P(UnitComplexManifoldAt, SatisfiesManifoldInvariants) {
  constexpr double kDelta = 0.7;
  constexpr double kOffset = -2.9;
  const Eigen::Vector2d x = UnitComplex(GetParam());
  const Eigen::Vector2d y = UnitComplex(GetParam() + kOffset);
  const Vector delta = Vector::Constant(1, kDelta);
  const Manifold& manifold = *manifold_;
  EXPECT_THAT_MANIFOLD_INVARIANTS_HOLD(
      manifold, x, delta, y, kInvariantTolerance);
}

TEST_P(UnitComplexManifoldAt, PlusRotatesCounterclockwiseByDelta) {
  constexpr double kDelta = 0.5;
  const Eigen::Vector2d x = UnitComplex(GetParam());
  Eigen::Vector2d x_plus_delta;
  ASSERT_TRUE(manifold_->Plus(x.data(), &kDelta, x_plus_delta.data()));
  EXPECT_THAT(
      x_plus_delta,
      Pointwise(DoubleNear(kTolerance), UnitComplex(GetParam() + kDelta)));
}

TEST_P(UnitComplexManifoldAt, MinusIsSignedYawDifference) {
  constexpr double kDelta = -2.5;
  const Eigen::Vector2d x = UnitComplex(GetParam());
  const Eigen::Vector2d y = UnitComplex(GetParam() + kDelta);
  double y_minus_x = 0.0;
  ASSERT_TRUE(manifold_->Minus(y.data(), x.data(), &y_minus_x));
  EXPECT_NEAR(y_minus_x, kDelta, kTolerance);
}

// A yaw difference just short of +/-pi keeps its sign instead of wrapping to
// the other side of the branch cut.
TEST_P(UnitComplexManifoldAt, MinusKeepsSignNextToPi) {
  constexpr double kDistanceToPi = 1e-9;
  for (const double delta :
       {constants::pi - kDistanceToPi, -(constants::pi - kDistanceToPi)}) {
    SCOPED_TRACE(delta);
    const Eigen::Vector2d x = UnitComplex(GetParam());
    const Eigen::Vector2d y = UnitComplex(GetParam() + delta);
    double y_minus_x = 0.0;
    ASSERT_TRUE(manifold_->Minus(y.data(), x.data(), &y_minus_x));
    EXPECT_NEAR(y_minus_x, delta, kTolerance);
  }
}

// The base points include the four axes, since a tangent basis built from a
// Householder reflection degenerates at one of them, and yaws next to +/-pi,
// where a step crosses the branch cut of an angle.
INSTANTIATE_TEST_SUITE_P(Yaws,
                         UnitComplexManifoldAt,
                         ::testing::Values(-constants::pi,
                                           -constants::pi / 2,
                                           0.0,
                                           constants::pi / 2,
                                           3.0,
                                           -3.0));

TEST(UnitComplexManifold, MinusTakesTheShorterWayAcrossPi) {
  constexpr double kYawY = 3.0;
  constexpr double kYawX = -3.0;
  const std::unique_ptr<Manifold> manifold{UnitComplexManifold::Create()};
  const Eigen::Vector2d y = UnitComplex(kYawY);
  const Eigen::Vector2d x = UnitComplex(kYawX);
  double y_minus_x = 0.0;
  ASSERT_TRUE(manifold->Minus(y.data(), x.data(), &y_minus_x));
  EXPECT_NEAR(y_minus_x, kYawY - kYawX - 2 * constants::pi, kTolerance);
}

// The antipode -x of x lies on the branch cut, where Minus returns +pi for
// every x: the imaginary part x0 x1 - x0 x1 of conj(x) (-x) rounds to +0, also
// for zero components of either sign, so atan2 never returns -pi. Plus then
// takes x back to -x.
TEST(UnitComplexManifold, MinusOfAntipodeIsPi) {
  const std::unique_ptr<Manifold> manifold{UnitComplexManifold::Create()};
  for (const Eigen::Vector2d& x : {Eigen::Vector2d(1.0, 0.0),
                                   Eigen::Vector2d(1.0, -0.0),
                                   Eigen::Vector2d(-1.0, 0.0),
                                   Eigen::Vector2d(-1.0, -0.0),
                                   Eigen::Vector2d(0.0, 1.0),
                                   UnitComplex(3.0)}) {
    SCOPED_TRACE(::testing::PrintToString(x.transpose()));
    const Eigen::Vector2d y = -x;
    double y_minus_x = 0.0;
    ASSERT_TRUE(manifold->Minus(y.data(), x.data(), &y_minus_x));
    EXPECT_EQ(y_minus_x, constants::pi);
    Eigen::Vector2d x_plus_y_minus_x;
    ASSERT_TRUE(manifold->Plus(x.data(), &y_minus_x, x_plus_y_minus_x.data()));
    EXPECT_THAT(x_plus_y_minus_x, Pointwise(DoubleNear(kTolerance), y));
  }
}

TEST(UnitComplexManifold, PlusProjectsOntoUnitCircle) {
  constexpr double kModulus = 2.0;
  constexpr double kYaw = 0.3;
  constexpr double kDelta = 0.4;
  const std::unique_ptr<Manifold> manifold{UnitComplexManifold::Create()};
  const Eigen::Vector2d x = kModulus * UnitComplex(kYaw);
  Eigen::Vector2d x_plus_delta;
  ASSERT_TRUE(manifold->Plus(x.data(), &kDelta, x_plus_delta.data()));
  EXPECT_THAT(x_plus_delta,
              Pointwise(DoubleNear(kTolerance), UnitComplex(kYaw + kDelta)));
}

// Rounding errors in the modulus do not accumulate over repeated steps.
TEST(UnitComplexManifold, PlusKeepsUnitModulusOverManySteps) {
  constexpr int kNumSteps = 1000000;
  constexpr double kMaxDelta = 0.5;
  constexpr double kMaxModulusError =
      4 * std::numeric_limits<double>::epsilon();
  const std::unique_ptr<Manifold> manifold{UnitComplexManifold::Create()};
  Eigen::Vector2d x = UnitComplex(0.0);
  for (int i = 0; i < kNumSteps; ++i) {
    const double delta = kMaxDelta * std::sin(i);
    Eigen::Vector2d x_plus_delta;
    ASSERT_TRUE(manifold->Plus(x.data(), &delta, x_plus_delta.data()));
    x = x_plus_delta;
  }
  EXPECT_NEAR(x.norm(), 1.0, kMaxModulusError);
}

}  // namespace
}  // namespace ceres::examples
