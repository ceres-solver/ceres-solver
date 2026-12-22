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

#include "ceres/mkl_sparse.h"

#include <string>
#include <vector>

#include "Eigen/SparseCore"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/linear_solver.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#ifndef CERES_NO_MKL
#include <algorithm>
#include <limits>
#include <numeric>
#include <type_traits>

#include "ceres/compressed_row_sparse_matrix.h"
#include "mkl.h"

namespace ceres::internal {
namespace {

CompressedRowSparseMatrix CreateUpperTriangularMatrix(
    const int num_rows,
    const std::vector<int>& rows,
    const std::vector<int>& cols,
    const std::vector<double>& values) {
  CompressedRowSparseMatrix matrix(
      num_rows, num_rows, static_cast<int>(values.size()));
  std::copy(rows.begin(), rows.end(), matrix.mutable_rows());
  std::copy(cols.begin(), cols.end(), matrix.mutable_cols());
  std::copy(values.begin(), values.end(), matrix.mutable_values());
  matrix.set_storage_type(
      CompressedRowSparseMatrix::StorageType::UPPER_TRIANGULAR);
  return matrix;
}

// A = [4 1; 1 3]
CompressedRowSparseMatrix CreateUpperPositiveDefiniteMatrix() {
  return CreateUpperTriangularMatrix(2, {0, 2, 3}, {0, 1, 1}, {4.0, 1.0, 3.0});
}

// Factorizes matrix and expects that solving it for rhs yields expected.
void ExpectSolution(SparseCholesky& solver,
                    CompressedRowSparseMatrix* matrix,
                    const std::vector<double>& rhs,
                    const std::vector<double>& expected,
                    const double tolerance) {
  std::string message;
  ASSERT_EQ(solver.Factorize(matrix, &message),
            LinearSolverTerminationType::SUCCESS)
      << message;
  std::vector<double> solution(rhs.size());
  ASSERT_EQ(solver.Solve(rhs.data(), solution.data(), &message),
            LinearSolverTerminationType::SUCCESS)
      << message;
  EXPECT_THAT(solution,
              ::testing::Pointwise(::testing::DoubleNear(tolerance), expected));
}

constexpr double kDoubleTolerance = 1e-12;
constexpr double kSingleTolerance = 1e-6;

// Switching to 64-bit integers is only a remedy if they are not used yet.
template <typename Integer>
struct SuggestsIlp64Interface;

template <>
struct SuggestsIlp64Interface<int> : std::true_type {};

template <>
struct SuggestsIlp64Interface<MKL_INT64> : std::false_type {};

Eigen::SparseMatrix<int> CreateSymmetricTridiagonalPattern(const int num_rows) {
  std::vector<Eigen::Triplet<int>> triplets;
  for (int row = 0; row < num_rows; ++row) {
    triplets.emplace_back(row, row, 1);
    if (row + 1 < num_rows) {
      triplets.emplace_back(row, row + 1, 1);
      triplets.emplace_back(row + 1, row, 1);
    }
  }
  Eigen::SparseMatrix<int> matrix(num_rows, num_rows);
  matrix.setFromTriplets(triplets.begin(), triplets.end());
  return matrix;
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

}  // namespace

// Requesting more threads than oneMKL allows would oversubscribe the
// processor. The previous limit applies again once the scope ends.
TEST(ScopedMklThreads, DoesNotExceedMklThreadLimit) {
  const int limit = mkl_get_max_threads();
  {
    const ScopedMklThreads scope(limit + 1);
    EXPECT_EQ(mkl_get_max_threads(), limit);
  }
  EXPECT_EQ(mkl_get_max_threads(), limit);
}

// oneMKL treats a thread count of zero as a request to restore its global
// default, which may use every core, instead of a single thread.
TEST(ScopedMklThreads, RejectsNonPositiveThreadCount) {
  EXPECT_DEATH_IF_SUPPORTED(ScopedMklThreads(0), "num_threads > 0");
  EXPECT_DEATH_IF_SUPPORTED(ScopedMklThreads(-1), "num_threads > 0");
}

// The solver keeps the structure of the first factorization, as the
// iterations of a solve do, and only copies the new values.
TEST(MklSparseCholesky, RefactorizesMatrixWithSortedRows) {
  auto matrix = CreateUpperPositiveDefiniteMatrix();
  auto solver = MklSparseCholesky<double>::Create(OrderingType::AMD, 1);
  ASSERT_NO_FATAL_FAILURE(ExpectSolution(*solver,
                                         &matrix,
                                         {1.0, 2.0},
                                         {1.0 / 11.0, 7.0 / 11.0},
                                         kDoubleTolerance));

  // A = [6 2; 2 5]
  const std::vector<double> values{6.0, 2.0, 5.0};
  std::copy(values.begin(), values.end(), matrix.mutable_values());
  ExpectSolution(
      *solver, &matrix, {1.0, 2.0}, {1.0 / 26.0, 5.0 / 13.0}, kDoubleTolerance);
}

// The conversion to the storage of PARDISO relies on sorted columns within
// each row, as every matrix that Ceres factorizes has.
TEST(MklSparseCholesky, DiesOnUnsortedRows) {
  // A = [4 1 0; 1 3 1; 0 1 2] with the columns of the first two rows reversed
  auto matrix = CreateUpperTriangularMatrix(
      3, {0, 2, 5, 6}, {1, 0, 2, 1, 0, 2}, {1.0, 4.0, 1.0, 3.0, 1.0, 2.0});
  auto solver = MklSparseCholesky<double>::Create(OrderingType::AMD, 1);
  std::string message;
  EXPECT_DEATH_IF_SUPPORTED(solver->Factorize(&matrix, &message),
                            "Row 0 has unsorted column indices");
}

// PARDISO requires every diagonal entry. A missing one takes the value zero,
// which makes the matrix indefinite instead of invalid.
TEST(MklSparseCholesky, TreatsMissingDiagonalAsZero) {
  // A = [4 1; 1 0] without the entry (1, 1)
  auto matrix = CreateUpperTriangularMatrix(2, {0, 2, 2}, {0, 1}, {4.0, 1.0});
  auto solver = MklSparseCholesky<double>::Create(OrderingType::AMD, 1);
  std::string message;
  EXPECT_EQ(solver->Factorize(&matrix, &message),
            LinearSolverTerminationType::FAILURE);
  EXPECT_THAT(message, ::testing::HasSubstr("zero pivot"));
}

TEST(MklSparseCholesky, SolvesInSinglePrecision) {
  auto matrix = CreateUpperPositiveDefiniteMatrix();
  auto solver = MklSparseCholesky<float>::Create(OrderingType::NESDIS, 1);
  ExpectSolution(
      *solver, &matrix, {1.0, 2.0}, {1.0 / 11.0, 7.0 / 11.0}, kSingleTolerance);
}

#ifndef NDEBUG
// The solver keeps the structure of the first factorization. Copying the values
// of a matrix with other dimensions would read past the end of its arrays.
TEST(MklSparseCholesky, DiesOnChangedDimensionsInDebugBuilds) {
  auto matrix = CreateUpperPositiveDefiniteMatrix();
  auto solver = MklSparseCholesky<double>::Create(OrderingType::AMD, 1);
  std::string message;
  ASSERT_EQ(solver->Factorize(&matrix, &message),
            LinearSolverTerminationType::SUCCESS)
      << message;

  auto diagonal = CreateUpperTriangularMatrix(2, {0, 1, 2}, {0, 1}, {4.0, 3.0});
  EXPECT_DEATH_IF_SUPPORTED(solver->Factorize(&diagonal, &message),
                            "num_nonzeros");

  // As many nonzeros as the first matrix, but one more row.
  auto larger =
      CreateUpperTriangularMatrix(3, {0, 1, 2, 3}, {0, 1, 2}, {4.0, 3.0, 2.0});
  EXPECT_DEATH_IF_SUPPORTED(solver->Factorize(&larger, &message), "num_rows");
}
#endif  // NDEBUG

TEST(MklSparseCholesky, ReportsIndefiniteMatrixAsNumericalFailure) {
  auto matrix = CreateUpperPositiveDefiniteMatrix();
  matrix.mutable_values()[0] = -4.0;

  auto solver = MklSparseCholesky<double>::Create(OrderingType::AMD, 1);
  std::string message;
  EXPECT_EQ(solver->Factorize(&matrix, &message),
            LinearSolverTerminationType::FAILURE);
  EXPECT_THAT(message,
              ::testing::HasSubstr("PARDISO factorization returned zero pivot "
                                   "or numerical factorization problem (-4)"));
}

// Levenberg-Marquardt increases the regularization after a numerical failure
// and factorizes again with the same solver and the existing analysis.
TEST(MklSparseCholesky, FactorizesAgainAfterNumericalFailure) {
  auto matrix = CreateUpperPositiveDefiniteMatrix();
  matrix.mutable_values()[0] = -4.0;

  auto solver = MklSparseCholesky<double>::Create(OrderingType::AMD, 1);
  std::string message;
  ASSERT_EQ(solver->Factorize(&matrix, &message),
            LinearSolverTerminationType::FAILURE);

  matrix.mutable_values()[0] = 4.0;
  ExpectSolution(
      *solver, &matrix, {1.0, 2.0}, {1.0 / 11.0, 7.0 / 11.0}, kDoubleTolerance);
}

// The count PARDISO reported for the factor of the Schur complement of
// final/problem-13682-4456117 from the BAL dataset with 32-bit integers.
constexpr MKL_INT kNegativeFactorNonzeros = -1763537418;

TEST(MklSparseCholesky, ChecksReportedFactorNonzeroCount) {
  std::string message;
  EXPECT_TRUE(ValidatePardisoFactorNonzeros(0, &message)) << message;
  EXPECT_FALSE(
      ValidatePardisoFactorNonzeros(kNegativeFactorNonzeros, &message));
  EXPECT_THAT(message,
              ::testing::AllOf(
                  ::testing::HasSubstr(std::to_string(kNegativeFactorNonzeros)),
                  ::testing::HasSubstr(
                      std::to_string(std::numeric_limits<MKL_INT>::max()))));
  EXPECT_THAT(message,
              ::testing::Conditional(
                  SuggestsIlp64Interface<MKL_INT>::value,
                  ::testing::HasSubstr("intel_ilp64"),
                  ::testing::Not(::testing::HasSubstr("intel_ilp64"))));
}

class MklSparseOrderingTest : public ::testing::TestWithParam<OrderingType> {};

TEST_P(MklSparseOrderingTest, ReturnsPermutation) {
  constexpr int kNumRows = 4;
  const Eigen::SparseMatrix<int> matrix =
      CreateSymmetricTridiagonalPattern(kNumRows);
  const absl::StatusOr<std::vector<int>> ordering =
      MklSparse::Ordering(matrix, GetParam(), 1);
  ASSERT_TRUE(ordering.ok()) << ordering.status();
  ExpectValidPermutation(*ordering, kNumRows);
}

INSTANTIATE_TEST_SUITE_P(MklSparse,
                         MklSparseOrderingTest,
                         ::testing::Values(OrderingType::AMD,
                                           OrderingType::NESDIS));

// PARDISO requires every diagonal entry. MklSparse::Ordering inserts missing
// diagonals for rows with upper-triangular entries, isolated rows, and rows
// with only lower-triangular entries.
TEST(MklSparseOrdering, InsertsMissingDiagonals) {
  constexpr int kNumRows = 3;
  const std::vector<Eigen::Triplet<int>> triplets = {{0, 2, 1}, {2, 0, 1}};
  Eigen::SparseMatrix<int> matrix(kNumRows, kNumRows);
  matrix.setFromTriplets(triplets.begin(), triplets.end());
  const absl::StatusOr<std::vector<int>> ordering =
      MklSparse::Ordering(matrix, OrderingType::AMD, 1);
  ASSERT_TRUE(ordering.ok()) << ordering.status();
  ExpectValidPermutation(*ordering, kNumRows);
}

TEST(MklSparseOrdering, EmptyMatrixReturnsEmptyOrdering) {
  const Eigen::SparseMatrix<int> empty(0, 0);
  const absl::StatusOr<std::vector<int>> ordering =
      MklSparse::Ordering(empty, OrderingType::AMD, 1);
  ASSERT_TRUE(ordering.ok()) << ordering.status();
  EXPECT_TRUE(ordering->empty());
}

TEST(MklSparseOrdering, RejectsInvalidArguments) {
  const Eigen::SparseMatrix<int> matrix = CreateSymmetricTridiagonalPattern(4);
  EXPECT_EQ(
      MklSparse::Ordering(matrix, OrderingType::NATURAL, 1).status().code(),
      absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(MklSparse::Ordering(matrix, OrderingType::AMD, 0).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(MklSparse::Ordering(matrix, OrderingType::AMD, -1).status().code(),
            absl::StatusCode::kInvalidArgument);

  const Eigen::SparseMatrix<int> non_square(3, 4);
  EXPECT_EQ(
      MklSparse::Ordering(non_square, OrderingType::AMD, 1).status().code(),
      absl::StatusCode::kInvalidArgument);
}

}  // namespace ceres::internal

#else

namespace ceres::internal {

TEST(MklSparseOrdering, ReturnsUnimplementedWithoutMkl) {
  const Eigen::SparseMatrix<int> matrix(2, 2);
  const absl::StatusOr<std::vector<int>> ordering =
      MklSparse::Ordering(matrix, OrderingType::AMD, 1);
  EXPECT_EQ(ordering.status().code(), absl::StatusCode::kUnimplemented);
  EXPECT_THAT(std::string(ordering.status().message()),
              ::testing::HasSubstr("-DWITH_MKL=ON"));
}

}  // namespace ceres::internal

#endif  // CERES_NO_MKL
