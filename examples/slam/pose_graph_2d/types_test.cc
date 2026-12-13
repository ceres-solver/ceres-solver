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

#include "types.h"

#include <cmath>
#include <ios>
#include <sstream>

#include "Eigen/Core"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::examples {
namespace {

using ::testing::DoubleEq;
using ::testing::ElementsAre;

// A yaw beyond pi, which the unit complex number represents without
// normalizing it.
constexpr double kYaw = 4.0;

TEST(Pose2d, ReadsYawAsUnitComplexNumber) {
  std::istringstream input{"1.5 -2.5 4.0"};
  Pose2d pose;
  ASSERT_TRUE(input >> pose);
  EXPECT_EQ(pose.x, 1.5);
  EXPECT_EQ(pose.y, -2.5);
  EXPECT_THAT(pose.rotation,
              ElementsAre(DoubleEq(std::cos(kYaw)), DoubleEq(std::sin(kYaw))));
}

TEST(Constraint2d, ReadsFieldsInG2oOrder) {
  std::istringstream input{"3 7 1.5 -2.5 4.0 11 12 13 22 23 33"};
  Constraint2d constraint;
  ASSERT_TRUE(input >> constraint);
  EXPECT_EQ(constraint.id_begin, 3);
  EXPECT_EQ(constraint.id_end, 7);
  EXPECT_EQ(constraint.x, 1.5);
  EXPECT_EQ(constraint.y, -2.5);
  EXPECT_THAT(constraint.rotation,
              ElementsAre(DoubleEq(std::cos(kYaw)), DoubleEq(std::sin(kYaw))));
  Eigen::Matrix3d expected;
  // clang-format off
  expected << 11, 12, 13,
              12, 22, 23,
              13, 23, 33;
  // clang-format on
  EXPECT_EQ(constraint.information, expected);
}

// A pose whose coordinates need all significant digits of a double.
Pose2d PoseWithManyDigits() {
  return {1.0 / 3.0, -20.0 / 3.0, {std::cos(kYaw), std::sin(kYaw)}};
}

TEST(WritePoses, ReadsBackEveryValueExactly) {
  constexpr int kId = 7;
  const Pose2d pose = PoseWithManyDigits();
  std::ostringstream output;
  WritePoses(output, {{kId, pose}});

  std::istringstream input{output.str()};
  int id = 0;
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  ASSERT_TRUE(input >> id >> x >> y >> yaw) << output.str();
  EXPECT_EQ(id, kId);
  EXPECT_EQ(x, pose.x);
  EXPECT_EQ(y, pose.y);
  EXPECT_EQ(yaw, std::atan2(pose.rotation.y(), pose.rotation.x()));
}

TEST(WritePoses, KeepsPrecisionOfStream) {
  constexpr std::streamsize kPrecision = 3;
  std::ostringstream output;
  output.precision(kPrecision);
  WritePoses(output, {{0, PoseWithManyDigits()}});
  EXPECT_EQ(output.precision(), kPrecision);
}

}  // namespace
}  // namespace ceres::examples
