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

#include "ceres/suitesparse.h"

#include <algorithm>
#include <initializer_list>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/linear_solver.h"
#include "ceres/triplet_sparse_matrix.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::internal {
namespace {

using ::testing::HasSubstr;

TripletSparseMatrix MakePatternMatrix(
    const int num_rows,
    const int num_cols,
    const std::initializer_list<std::pair<int, int>> entries) {
  const int num_nonzeros = static_cast<int>(entries.size());
  TripletSparseMatrix matrix(num_rows, num_cols, num_nonzeros);
  int* rows = matrix.mutable_rows();
  int* cols = matrix.mutable_cols();
  double* values = matrix.mutable_values();
  int i = 0;
  for (const auto& [row, col] : entries) {
    rows[i] = row;
    cols[i] = col;
    values[i] = 1.0;
    ++i;
  }
  matrix.set_num_nonzeros(num_nonzeros);
  return matrix;
}

#ifndef CERES_NO_SUITESPARSE

std::vector<OrderingType> AvailableOrderingTypes() {
  std::vector<OrderingType> types = {OrderingType::AMD};
  if (SuiteSparse::IsNestedDissectionAvailable()) {
    types.push_back(OrderingType::NESDIS);
  }
  return types;
}

void ExpectValidPermutation(const std::vector<int>& ordering,
                            const int expected_size) {
  ASSERT_EQ(static_cast<int>(ordering.size()), expected_size);
  std::vector<int> sorted = ordering;
  std::sort(sorted.begin(), sorted.end());
  std::vector<int> expected(expected_size);
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(sorted, expected);
}

// 7-vertex star graph whose center sits in the middle (row 3) so that neither
// the identity permutation nor its reversal avoids fill-in. Any zero-fill
// ordering must eliminate the center in one of the last two positions (once at
// most one leaf remains, the final two vertices form an edge with zero fill in
// either order).
constexpr int kStarCenter = 3;

TripletSparseMatrix MakeStarSparsityPattern() {
  return MakePatternMatrix(7,
                           6,
                           {{kStarCenter, 0},
                            {0, 0},
                            {kStarCenter, 1},
                            {1, 1},
                            {kStarCenter, 2},
                            {2, 2},
                            {kStarCenter, 3},
                            {4, 3},
                            {kStarCenter, 4},
                            {5, 4},
                            {kStarCenter, 5},
                            {6, 5}});
}

void ExpectZeroFillStarOrdering(const std::vector<int>& ordering) {
  ExpectValidPermutation(ordering, 7);
  const auto it = std::find(ordering.begin(), ordering.end(), kStarCenter);
  ASSERT_NE(it, ordering.end());
  EXPECT_GE(it - ordering.begin(), static_cast<int>(ordering.size()) - 2);
}

TripletSparseMatrix MakeSampleSparsityPattern() {
  return MakePatternMatrix(6,
                           5,
                           {{0, 0},
                            {0, 1},
                            {1, 0},
                            {1, 2},
                            {2, 1},
                            {2, 3},
                            {3, 2},
                            {3, 4},
                            {4, 3},
                            {4, 4},
                            {5, 0},
                            {5, 4}});
}

TEST(SuiteSparseOrderingTest, RejectsNaturalOrdering) {
  const TripletSparseMatrix matrix = MakeSampleSparsityPattern();
  const absl::StatusOr<std::vector<int>> ordering =
      SuiteSparse::Ordering(matrix, OrderingType::NATURAL, {});
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SuiteSparseOrderingTest, RejectsMismatchedEliminationGroupsSize) {
  const TripletSparseMatrix matrix = MakeSampleSparsityPattern();
  const std::vector<int> wrong_size_groups = {0, 1};
  const absl::StatusOr<std::vector<int>> ordering =
      SuiteSparse::Ordering(matrix, OrderingType::AMD, wrong_size_groups);
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SuiteSparseOrderingTest, RejectsEliminationGroupsWithNesdis) {
  const TripletSparseMatrix matrix = MakeSampleSparsityPattern();
  const std::vector<int> elimination_groups = {0, 1, 0, 1, 0, 1};
  const absl::StatusOr<std::vector<int>> ordering =
      SuiteSparse::Ordering(matrix, OrderingType::NESDIS, elimination_groups);
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST(SuiteSparseOrderingTest, EmptyMatrixReturnsEmptyOrdering) {
  const TripletSparseMatrix empty(0, 0, 0);
  for (const OrderingType ordering_type : AvailableOrderingTypes()) {
    SCOPED_TRACE(ordering_type);
    const absl::StatusOr<std::vector<int>> ordering =
        SuiteSparse::Ordering(empty, ordering_type, {});
    ASSERT_TRUE(ordering.ok()) << ordering.status();
    EXPECT_TRUE(ordering->empty());
  }
}

TEST(SuiteSparseOrderingTest, MalformedTripletMatrixReturnsInternalError) {
  // Out-of-bounds row index causes cholmod_triplet_to_sparse to fail.
  const TripletSparseMatrix invalid = MakePatternMatrix(2, 2, {{10, 0}});
  for (const OrderingType ordering_type : AvailableOrderingTypes()) {
    SCOPED_TRACE(ordering_type);
    const absl::StatusOr<std::vector<int>> ordering =
        SuiteSparse::Ordering(invalid, ordering_type, {});
    EXPECT_EQ(ordering.status().code(), absl::StatusCode::kInternal);
    EXPECT_THAT(std::string(ordering.status().message()),
                HasSubstr("cholmod status"));
  }
}

TEST(SuiteSparseOrderingTest, AvoidsStarFillIn) {
  const TripletSparseMatrix matrix = MakeStarSparsityPattern();
  for (const OrderingType ordering_type : AvailableOrderingTypes()) {
    SCOPED_TRACE(ordering_type);
    const absl::StatusOr<std::vector<int>> ordering =
        SuiteSparse::Ordering(matrix, ordering_type, {});
    ASSERT_TRUE(ordering.ok()) << ordering.status();
    ExpectZeroFillStarOrdering(*ordering);
  }
}

TEST(SuiteSparseOrderingTest, AmdWithEliminationGroupsPreservesGroupOrder) {
  const TripletSparseMatrix matrix = MakeSampleSparsityPattern();
  // Exercise MapValuesToContiguousRange with both non-contiguous positive and
  // negative group IDs.
  for (const std::vector<int>& elimination_groups :
       {std::vector<int>{30, 10, 30, 20, 10, 20},
        std::vector<int>{-5, 10, -5, 0, 10, 0}}) {
    const absl::StatusOr<std::vector<int>> ordering =
        SuiteSparse::Ordering(matrix, OrderingType::AMD, elimination_groups);
    ASSERT_TRUE(ordering.ok()) << ordering.status();
    ExpectValidPermutation(*ordering, matrix.num_rows());

    for (int i = 1; i < matrix.num_rows(); ++i) {
      EXPECT_LE(elimination_groups[(*ordering)[i - 1]],
                elimination_groups[(*ordering)[i]])
          << "Group order violated at position " << i;
    }
  }
}

#ifndef CERES_NO_CHOLMOD_PARTITION
TEST(SuiteSparseOrderingTest, IsNestedDissectionAvailable) {
  EXPECT_TRUE(SuiteSparse::IsNestedDissectionAvailable());
}
#else
TEST(SuiteSparseOrderingTest, NesdisUnavailableWithoutPartitionSupport) {
  EXPECT_FALSE(SuiteSparse::IsNestedDissectionAvailable());
  const TripletSparseMatrix matrix = MakeSampleSparsityPattern();
  const absl::StatusOr<std::vector<int>> ordering =
      SuiteSparse::Ordering(matrix, OrderingType::NESDIS, {});
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kUnimplemented);
}
#endif  // CERES_NO_CHOLMOD_PARTITION

#else  // CERES_NO_SUITESPARSE

TEST(SuiteSparseOrderingTest, ReturnsUnimplementedWithoutSuiteSparse) {
  EXPECT_FALSE(SuiteSparse::IsNestedDissectionAvailable());
  const TripletSparseMatrix matrix = MakePatternMatrix(2, 2, {{0, 0}, {1, 1}});
  for (const OrderingType ordering_type :
       {OrderingType::AMD, OrderingType::NESDIS, OrderingType::NATURAL}) {
    SCOPED_TRACE(ordering_type);
    const absl::StatusOr<std::vector<int>> ordering =
        SuiteSparse::Ordering(matrix, ordering_type, {});
    EXPECT_EQ(ordering.status().code(), absl::StatusCode::kUnimplemented);
    EXPECT_THAT(std::string(ordering.status().message()),
                HasSubstr("-DWITH_SUITESPARSE=ON"));
  }
}

#endif  // CERES_NO_SUITESPARSE

}  // namespace
}  // namespace ceres::internal
