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

#include "pose_graph_2d_error_term.h"

#include <cmath>

#include "Eigen/Core"
#include "ceres/constants.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::examples {
namespace {

using ::testing::DoubleNear;
using ::testing::Pointwise;

using Residuals = Eigen::Matrix<double, PoseGraph2dErrorTerm::kNumResiduals, 1>;

constexpr double kTolerance = 1e-14;
constexpr double kRelativeTolerance = 1e-14;
constexpr double kSqrtYawInformation = 2.0;
constexpr double kYawA = 1.1;
constexpr double kYawAB = 0.4;

Eigen::Vector2d UnitComplex(double yaw_radians) {
  return {std::cos(yaw_radians), std::sin(yaw_radians)};
}

// Evaluates the residuals of the measurement term between the poses A and B.
Residuals Evaluate(const PoseGraph2dErrorTerm& term,
                   const Eigen::Vector2d& p_a,
                   double yaw_a,
                   const Eigen::Vector2d& p_b,
                   double yaw_b) {
  const Eigen::Vector2d rotation_a = UnitComplex(yaw_a);
  const Eigen::Vector2d rotation_b = UnitComplex(yaw_b);
  Residuals residuals;
  EXPECT_TRUE(term(&p_a.x(),
                   &p_a.y(),
                   rotation_a.data(),
                   &p_b.x(),
                   &p_b.y(),
                   rotation_b.data(),
                   residuals.data()));
  return residuals;
}

// Evaluates the residuals of a term with a diagonal information matrix whose
// yaw information is kSqrtYawInformation squared, for poses at the same
// position whose relative yaw differs from the measurement by yaw_error.
Residuals EvaluateAtYawError(double yaw_error) {
  const Eigen::Matrix3d sqrt_information =
      Eigen::Vector3d(1.0, 1.0, kSqrtYawInformation).asDiagonal();
  const PoseGraph2dErrorTerm term(
      0.0, 0.0, UnitComplex(kYawAB), sqrt_information);
  const Eigen::Vector2d position = Eigen::Vector2d::Zero();
  return Evaluate(term, position, kYawA, position, kYawA + kYawAB + yaw_error);
}

// The difference of the relative yaw of the poses from the measured one.
class PoseGraph2dErrorTermAtYawError : public ::testing::TestWithParam<double> {
};

TEST_P(PoseGraph2dErrorTermAtYawError, ResidualIsChordOfYawError) {
  const double yaw_error = GetParam();
  Residuals expected;
  expected << 0.0, 0.0, kSqrtYawInformation * std::sin(yaw_error),
      kSqrtYawInformation * (1.0 - std::cos(yaw_error));
  EXPECT_THAT(EvaluateAtYawError(yaw_error),
              Pointwise(DoubleNear(kTolerance), expected));
}

// Half the squared norm of the residuals is the negative log-likelihood of
// the von Mises distribution with the concentration kappa, up to a constant.
TEST_P(PoseGraph2dErrorTermAtYawError, CostIsVonMisesNegativeLogLikelihood) {
  const double yaw_error = GetParam();
  const double kappa = kSqrtYawInformation * kSqrtYawInformation;
  const double expected = kappa * (1.0 - std::cos(yaw_error));
  const double cost = 0.5 * EvaluateAtYawError(yaw_error).squaredNorm();
  EXPECT_NEAR(cost, expected, kRelativeTolerance * (1.0 + expected));
}

INSTANTIATE_TEST_SUITE_P(
    YawErrors,
    PoseGraph2dErrorTermAtYawError,
    ::testing::Values(0.0, 0.3, -2.0, 3.0, -3.0, constants::pi, 4.0));

// The residuals are a continuous function of the poses, also where the yaw
// error passes through +/-pi, at which a wrapped angle jumps by 2 pi.
TEST(PoseGraph2dErrorTerm, ResidualIsContinuousAcrossPi) {
  constexpr double kStep = 1e-7;
  const Residuals before = EvaluateAtYawError(constants::pi - kStep);
  const Residuals after = EvaluateAtYawError(constants::pi + kStep);
  // The residuals change at most by the yaw step times their Lipschitz
  // constant, the square root of the yaw information.
  constexpr double kSlack = 1.0 + 1e-6;
  EXPECT_LE((after - before).norm(), kSlack * 2 * kStep * kSqrtYawInformation);
}

// With a square root S of the information matrix Lambda = S^T S whose yaw
// couples to the position, the squared norm of the residuals is
//
//   p^T A p + 2 b^T p sin(D) + 2 kappa (1 - cos(D))
//
// where A is the position block of Lambda, b its column coupling position
// and yaw, kappa its yaw entry, p the position error and D the yaw error.
// The yaw part is the von Mises term and the coupling enters through sin(D).
TEST(PoseGraph2dErrorTerm, CoupledInformationKeepsVonMisesYawCost) {
  constexpr double kYawError = 2.5;
  Eigen::Matrix3d sqrt_information;
  // clang-format off
  sqrt_information << 2.0, 0.5, 0.3,
                      0.0, 3.0, 0.4,
                      0.0, 0.0, 1.5;
  // clang-format on
  const Eigen::Matrix3d information =
      sqrt_information.transpose() * sqrt_information;
  const Eigen::Vector2d p_ab(0.7, -0.2);
  const PoseGraph2dErrorTerm term(
      p_ab.x(), p_ab.y(), UnitComplex(kYawAB), sqrt_information);

  // Pose A is at the origin facing along the x axis, so the position error is
  // p_b - p_ab.
  const Eigen::Vector2d p_b(1.2, 0.4);
  const Residuals residuals =
      Evaluate(term, Eigen::Vector2d::Zero(), 0.0, p_b, kYawAB + kYawError);

  const Eigen::Vector2d position_error = p_b - p_ab;
  const Eigen::Matrix2d position_information =
      information.topLeftCorner<2, 2>();
  const Eigen::Vector2d coupling = information.topRightCorner<2, 1>();
  const double kappa = information(2, 2);
  const double expected =
      position_error.dot(position_information * position_error) +
      2 * coupling.dot(position_error) * std::sin(kYawError) +
      2 * kappa * (1.0 - std::cos(kYawError));
  EXPECT_NEAR(residuals.squaredNorm(), expected, kRelativeTolerance * expected);
}

TEST(PoseGraph2dErrorTerm, PositionResidualIsExpressedInFrameA) {
  constexpr double kYawAFacingY = constants::pi / 2;
  const Eigen::Vector2d p_ab(0.25, 0.0);
  const PoseGraph2dErrorTerm term(
      p_ab.x(), p_ab.y(), UnitComplex(kYawAB), Eigen::Matrix3d::Identity());
  // B lies one unit along the y axis of the world from A, which is one unit
  // along the x axis of A.
  const Eigen::Vector2d p_a(1.0, 2.0);
  const Eigen::Vector2d p_b(1.0, 3.0);
  Residuals expected;
  expected << 0.75, 0.0, 0.0, 0.0;
  EXPECT_THAT(Evaluate(term, p_a, kYawAFacingY, p_b, kYawAFacingY + kYawAB),
              Pointwise(DoubleNear(kTolerance), expected));
}

}  // namespace
}  // namespace ceres::examples
