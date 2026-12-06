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

#include "chordal_initialization.h"

#include <cmath>
#include <complex>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Core"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "rotation_matrix_2d.h"
#include "types.h"

namespace ceres::examples {
namespace {

using ::testing::DoubleNear;
using ::testing::IsEmpty;
using ::testing::Pointwise;

constexpr double kTolerance = 1e-12;

Eigen::Vector2d UnitComplex(double yaw) {
  return {std::cos(yaw), std::sin(yaw)};
}

Pose2d Pose(double x, double y, double yaw) { return {x, y, UnitComplex(yaw)}; }

// The information matrix with identity position block and the yaw entry.
Eigen::Matrix3d Information(double yaw_information) {
  return Eigen::Vector3d(1.0, 1.0, yaw_information).asDiagonal();
}

Eigen::Matrix3d CorrelatedInformation() {
  Eigen::Matrix3d information;
  // clang-format off
  information << 2.0, 0.5, 0.0,
                 0.5, 1.0, 0.0,
                 0.0, 0.0, 4.0;
  // clang-format on
  return information;
}

// The relative pose of b in the frame of a, as an exact measurement.
Constraint2d Measure(int id_a,
                     const Pose2d& a,
                     int id_b,
                     const Pose2d& b,
                     const Eigen::Matrix3d& information) {
  const Eigen::Matrix2d r_a_transpose =
      RotationMatrix2D(a.rotation.data()).transpose();
  const Eigen::Vector2d p_ab =
      r_a_transpose * Eigen::Vector2d(b.x - a.x, b.y - a.y);
  return {
      id_a, id_b, p_ab.x(), p_ab.y(), r_a_transpose * b.rotation, information};
}

// A constraint with the given measured yaw, a unit position and unit
// information.
Constraint2d Edge(int id_begin, int id_end, double yaw) {
  return {id_begin, id_end, 1.0, 0.0, UnitComplex(yaw), Information(1.0)};
}

void ExpectPosesEqual(const std::map<int, Pose2d>& actual,
                      const std::map<int, Pose2d>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (const auto& [id, pose] : expected) {
    SCOPED_TRACE(id);
    EXPECT_EQ(actual.at(id).x, pose.x);
    EXPECT_EQ(actual.at(id).y, pose.y);
    EXPECT_EQ(actual.at(id).rotation, pose.rotation);
  }
}

void ExpectPoseNear(const Pose2d& actual, const Pose2d& expected) {
  EXPECT_NEAR(actual.x, expected.x, kTolerance);
  EXPECT_NEAR(actual.y, expected.y, kTolerance);
  EXPECT_THAT(actual.rotation,
              Pointwise(DoubleNear(kTolerance), expected.rotation));
}

// A loop whose yaws cross the branch cut at pi, with a first pose away from
// the origin and initial poses that carry no information.
TEST(InitializeChordally, RecoversPosesOfConsistentGraph) {
  const std::map<int, Pose2d> truth = {{10, Pose(1.0, -2.0, 0.5)},
                                       {11, Pose(3.0, -1.0, 3.0)},
                                       {12, Pose(2.0, 2.0, -3.0)},
                                       {13, Pose(0.0, 1.0, -1.5)}};
  const Eigen::Matrix3d information = CorrelatedInformation();
  std::vector<Constraint2d> constraints;
  for (const auto& [a, b] :
       {std::pair{10, 11}, {11, 12}, {12, 13}, {13, 10}, {10, 12}}) {
    constraints.push_back(Measure(a, truth.at(a), b, truth.at(b), information));
  }
  std::map<int, Pose2d> poses = {{10, truth.at(10)},
                                 {11, Pose(0.0, 0.0, 0.0)},
                                 {12, Pose(0.0, 0.0, 0.0)},
                                 {13, Pose(0.0, 0.0, 0.0)}};

  ASSERT_TRUE(InitializeChordally(constraints, &poses));

  for (const auto& [id, pose] : truth) {
    SCOPED_TRACE(id);
    ExpectPoseNear(poses.at(id), pose);
  }
}

TEST(InitializeChordally, KeepsFirstPose) {
  const Pose2d first = Pose(7.0, 7.0, 2.0);
  std::map<int, Pose2d> poses = {{0, first}, {1, Pose(0.0, 0.0, 0.0)}};
  const std::vector<Constraint2d> constraints = {Measure(
      0, Pose(0.0, 0.0, 0.0), 1, Pose(1.0, 0.0, 0.5), CorrelatedInformation())};

  ASSERT_TRUE(InitializeChordally(constraints, &poses));

  EXPECT_EQ(poses.at(0).x, first.x);
  EXPECT_EQ(poses.at(0).y, first.y);
  EXPECT_EQ(poses.at(0).rotation, first.rotation);
}

// Two measurements of the same yaw: the estimate is the direction of their
// unit complex numbers weighted by their yaw information.
TEST(InitializeChordally, WeightsYawByInformation) {
  constexpr double kYaw1 = 0.2;
  constexpr double kYaw2 = 0.6;
  constexpr double kInformation1 = 3.0;
  constexpr double kInformation2 = 1.0;
  std::map<int, Pose2d> poses = {{0, Pose(0.0, 0.0, 0.0)},
                                 {1, Pose(5.0, 5.0, 1.0)}};
  const std::vector<Constraint2d> constraints = {
      {0, 1, 0.0, 0.0, UnitComplex(kYaw1), Information(kInformation1)},
      {0, 1, 0.0, 0.0, UnitComplex(kYaw2), Information(kInformation2)}};

  ASSERT_TRUE(InitializeChordally(constraints, &poses));

  const double expected = std::arg(kInformation1 * std::polar(1.0, kYaw1) +
                                   kInformation2 * std::polar(1.0, kYaw2));
  ExpectPoseNear(poses.at(1), Pose(0.0, 0.0, expected));
}

// Two measurements of the same position with correlated information: the
// estimate is their mean weighted by the full information matrices.
TEST(InitializeChordally, WeightsPositionsByInformation) {
  Eigen::Matrix3d information1 = Eigen::Matrix3d::Identity();
  // clang-format off
  information1.topLeftCorner<2, 2>() << 4.0, 1.0,
                                        1.0, 2.0;
  // clang-format on
  const Eigen::Matrix3d information2 = Eigen::Matrix3d::Identity();
  const Eigen::Vector2d p1(1.0, 0.0);
  const Eigen::Vector2d p2(0.0, 3.0);
  std::map<int, Pose2d> poses = {{0, Pose(0.0, 0.0, 0.0)},
                                 {1, Pose(0.0, 0.0, 0.0)}};
  const std::vector<Constraint2d> constraints = {
      {0, 1, p1.x(), p1.y(), UnitComplex(0.0), information1},
      {0, 1, p2.x(), p2.y(), UnitComplex(0.0), information2}};

  ASSERT_TRUE(InitializeChordally(constraints, &poses));

  const Eigen::Matrix2d lambda1 = information1.topLeftCorner<2, 2>();
  const Eigen::Matrix2d lambda2 = information2.topLeftCorner<2, 2>();
  const Eigen::Vector2d expected =
      (lambda1 + lambda2).ldlt().solve(lambda1 * p1 + lambda2 * p2);
  ExpectPoseNear(poses.at(1), Pose(expected.x(), expected.y(), 0.0));
}

TEST(InitializeChordally, AcceptsEmptyGraph) {
  std::map<int, Pose2d> poses;

  EXPECT_TRUE(InitializeChordally({}, &poses));

  EXPECT_THAT(poses, IsEmpty());
}

TEST(InitializeChordally, KeepsSinglePose) {
  const std::map<int, Pose2d> expected = {{3, Pose(1.0, 2.0, 0.5)}};
  std::map<int, Pose2d> poses = expected;

  EXPECT_TRUE(InitializeChordally({}, &poses));

  ExpectPosesEqual(poses, expected);
}

// Constraints that leave poses without a connection to the first one do not
// determine those poses.
TEST(InitializeChordally, RejectsDisconnectedGraph) {
  const std::map<int, Pose2d> expected = {{0, Pose(0.0, 0.0, 0.0)},
                                          {1, Pose(1.0, 1.0, 1.0)},
                                          {2, Pose(2.0, 2.0, 2.0)},
                                          {3, Pose(3.0, 3.0, 3.0)},
                                          {4, Pose(4.0, 4.0, -2.0)}};
  const std::map<std::string, std::vector<Constraint2d>> graphs = {
      {"component with a loop",
       {Edge(0, 1, 0.1), Edge(2, 3, 0.3), Edge(3, 4, 0.4), Edge(2, 4, 0.5)}},
      {"component without a loop",
       {Edge(0, 1, 0.1), Edge(2, 3, 0.3), Edge(3, 4, 0.4)}},
      {"pose without constraints",
       {Edge(0, 1, 0.1), Edge(1, 2, 0.2), Edge(2, 3, 0.3)}}};
  for (const auto& [name, constraints] : graphs) {
    SCOPED_TRACE(name);
    std::map<int, Pose2d> poses = expected;

    EXPECT_FALSE(InitializeChordally(constraints, &poses));

    ExpectPosesEqual(poses, expected);
  }
}

// Constraints without yaw information connect the poses but determine none of
// their orientations.
TEST(InitializeChordally, RejectsUndeterminedOrientations) {
  const std::map<int, Pose2d> expected = {{0, Pose(0.0, 0.0, 0.0)},
                                          {1, Pose(1.0, 1.0, 1.0)},
                                          {2, Pose(2.0, 2.0, 2.0)}};
  std::map<int, Pose2d> poses = expected;
  const std::vector<Constraint2d> constraints = {
      {0, 1, 1.0, 0.0, UnitComplex(0.1), Information(0.0)},
      {1, 2, 1.0, 0.0, UnitComplex(0.2), Information(0.0)}};

  EXPECT_FALSE(InitializeChordally(constraints, &poses));

  ExpectPosesEqual(poses, expected);
}

// Constraints without position information determine the orientations but
// none of the positions.
TEST(InitializeChordally, RejectsUndeterminedPositions) {
  const std::map<int, Pose2d> expected = {{0, Pose(0.0, 0.0, 0.0)},
                                          {1, Pose(1.0, 1.0, 1.0)},
                                          {2, Pose(2.0, 2.0, 2.0)}};
  std::map<int, Pose2d> poses = expected;
  const Eigen::Matrix3d information =
      Eigen::Vector3d(0.0, 0.0, 1.0).asDiagonal();
  const std::vector<Constraint2d> constraints = {
      {0, 1, 1.0, 0.0, UnitComplex(0.1), information},
      {1, 2, 1.0, 0.0, UnitComplex(0.2), information}};

  EXPECT_FALSE(InitializeChordally(constraints, &poses));

  ExpectPosesEqual(poses, expected);
}

}  // namespace
}  // namespace ceres::examples
