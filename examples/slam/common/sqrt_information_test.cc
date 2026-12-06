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

#include "common/sqrt_information.h"

#include "Eigen/Core"
#include "gtest/gtest.h"

namespace ceres::examples {
namespace {

constexpr double kRelativeTolerance = 1e-14;

template <int N>
void ExpectSquareOfSqrtIsInformation(
    const Eigen::Matrix<double, N, N>& information) {
  const Eigen::Matrix<double, N, N> sqrt_information =
      SqrtInformation(information);
  const Eigen::Matrix<double, N, N> square =
      sqrt_information.transpose() * sqrt_information;
  EXPECT_LE((square - information).norm(),
            kRelativeTolerance * information.norm())
      << "S^T S =\n"
      << square << "\nexpected the information matrix\n"
      << information;
}

// The information matrix of the first edge of the INTEL dataset, whose
// positions are correlated.
TEST(SqrtInformation, SquaresToCorrelatedPoseGraph2dInformation) {
  Eigen::Matrix3d information;
  // clang-format off
  information << 11.111271, -0.249667,    0.0,
                 -0.249667, 399.999840,   0.0,
                  0.0,        0.0,     2496.793089;
  // clang-format on
  ExpectSquareOfSqrtIsInformation(information);
}

// A 6x6 information matrix of a 3D pose whose entries are all correlated:
// the identity plus the Hilbert matrix.
TEST(SqrtInformation, SquaresToFullyCorrelatedPoseGraph3dInformation) {
  constexpr int kSize = 6;
  const Eigen::Matrix<double, kSize, kSize> information =
      Eigen::Matrix<double, kSize, kSize>::Identity() +
      Eigen::Matrix<double, kSize, kSize>::NullaryExpr(
          [](Eigen::Index row, Eigen::Index col) {
            return 1.0 / static_cast<double>(row + col + 1);
          });
  ExpectSquareOfSqrtIsInformation(information);
}

}  // namespace
}  // namespace ceres::examples
