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
// Author: sameeragarwal@google.com (Sameer Agarwal)

#include "ceres/eigensparse.h"

#include <algorithm>
#include <string>
#include <vector>

#include "Eigen/SparseCore"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/linear_solver.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::internal {
namespace {

#ifdef CERES_USE_EIGEN_SPARSE

std::vector<OrderingType> AvailableOrderingTypes() {
  std::vector<OrderingType> types = {OrderingType::AMD};
  if (EigenSparse::IsNestedDissectionAvailable()) {
    types.push_back(OrderingType::NESDIS);
  }
  return types;
}

Eigen::SparseMatrix<int> MakeStarPattern(const int num_vertices,
                                         const int center) {
  std::vector<Eigen::Triplet<int>> triplets;
  for (int i = 0; i < num_vertices; ++i) {
    triplets.emplace_back(i, i, 1);
    if (i != center) {
      triplets.emplace_back(center, i, 1);
      triplets.emplace_back(i, center, 1);
    }
  }
  Eigen::SparseMatrix<int> matrix(num_vertices, num_vertices);
  matrix.setFromTriplets(triplets.begin(), triplets.end());
  return matrix;
}

TEST(EigenSparseOrderingTest, EliminatesStarCenterNearEnd) {
  constexpr int kNumVertices = 7;
  constexpr int kCenter = 3;
  const Eigen::SparseMatrix<int> star = MakeStarPattern(kNumVertices, kCenter);

  for (const OrderingType ordering_type : AvailableOrderingTypes()) {
    SCOPED_TRACE(ordering_type);
    const absl::StatusOr<std::vector<int>> ordering =
        EigenSparse::Ordering(star, ordering_type);
    ASSERT_TRUE(ordering.ok()) << ordering.status();
    EXPECT_THAT(*ordering,
                ::testing::UnorderedElementsAre(0, 1, 2, 3, 4, 5, 6));

    // Ordering maps new index -> old index; eliminating the hub after the
    // leaves places it in the last two positions with zero fill-in.
    const auto center_pos =
        std::find(ordering->begin(), ordering->end(), kCenter) -
        ordering->begin();
    EXPECT_GE(center_pos, kNumVertices - 2);
  }
}

TEST(EigenSparseOrderingTest, EmptyMatrixReturnsEmptyOrdering) {
  const Eigen::SparseMatrix<int> empty(0, 0);
  for (const OrderingType ordering_type : AvailableOrderingTypes()) {
    SCOPED_TRACE(ordering_type);
    const absl::StatusOr<std::vector<int>> ordering =
        EigenSparse::Ordering(empty, ordering_type);
    ASSERT_TRUE(ordering.ok()) << ordering.status();
    EXPECT_TRUE(ordering->empty());
  }
}

TEST(EigenSparseOrderingTest, RejectsInvalidArguments) {
  const Eigen::SparseMatrix<int> matrix = MakeStarPattern(4, 1);
  EXPECT_EQ(
      EigenSparse::Ordering(matrix, OrderingType::NATURAL).status().code(),
      absl::StatusCode::kInvalidArgument);

  const Eigen::SparseMatrix<int> non_square(3, 4);
  EXPECT_EQ(
      EigenSparse::Ordering(non_square, OrderingType::AMD).status().code(),
      absl::StatusCode::kInvalidArgument);
}

#ifdef CERES_NO_EIGEN_METIS
TEST(EigenSparseOrderingTest, NestedDissectionUnavailableWithoutMetis) {
  EXPECT_FALSE(EigenSparse::IsNestedDissectionAvailable());
  const Eigen::SparseMatrix<int> matrix = MakeStarPattern(4, 1);
  const absl::StatusOr<std::vector<int>> ordering =
      EigenSparse::Ordering(matrix, OrderingType::NESDIS);
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kUnimplemented);
  EXPECT_THAT(std::string(ordering.status().message()),
              ::testing::HasSubstr("-DWITH_EIGENMETIS=ON"));
}
#endif  // CERES_NO_EIGEN_METIS

#else  // CERES_USE_EIGEN_SPARSE

TEST(EigenSparseOrderingTest, ReturnsUnimplementedWithoutEigenSparse) {
  EXPECT_FALSE(EigenSparse::IsNestedDissectionAvailable());
  const Eigen::SparseMatrix<int> matrix(2, 2);
  const absl::StatusOr<std::vector<int>> ordering =
      EigenSparse::Ordering(matrix, OrderingType::AMD);
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kUnimplemented);
  EXPECT_THAT(std::string(ordering.status().message()),
              ::testing::HasSubstr("-DWITH_EIGENSPARSE=ON"));
}

#endif  // CERES_USE_EIGEN_SPARSE

}  // namespace
}  // namespace ceres::internal
