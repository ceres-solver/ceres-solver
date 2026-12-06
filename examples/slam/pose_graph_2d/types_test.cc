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

#include <sstream>

#include "gtest/gtest.h"

namespace ceres::examples {
namespace {

// A pose whose values need all significant digits of a double.
Pose2d PoseWithManyDigits() { return {1.0 / 3.0, -20.0 / 3.0, 2.0 / 3.0}; }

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
  EXPECT_EQ(yaw, pose.yaw_radians);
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
