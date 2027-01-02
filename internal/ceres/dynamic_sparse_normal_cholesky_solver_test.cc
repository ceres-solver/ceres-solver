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

#include "ceres/dynamic_sparse_normal_cholesky_solver.h"

#include <memory>
#include <string>
#include <utility>

#include "Eigen/Cholesky"
#include "ceres/casts.h"
#include "ceres/compressed_row_sparse_matrix.h"
#include "ceres/context_impl.h"
#include "ceres/eigen.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/linear_least_squares_problems.h"
#include "ceres/linear_solver.h"
#include "ceres/test_util.h"
#include "ceres/triplet_sparse_matrix.h"
#include "ceres/types.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres {
namespace internal {

using ::testing::DoubleNear;
using ::testing::HasSubstr;

// TODO(sameeragarwal): These tests needs to be re-written to be more
// thorough, they do not really test the dynamic nature of the
// sparsity.
class DynamicSparseNormalCholeskySolverTest : public ::testing::Test {
 protected:
  void SetUp() final {
    std::unique_ptr<LinearLeastSquaresProblem> problem =
        CreateLinearLeastSquaresProblemFromId(1);
    A_ = CompressedRowSparseMatrix::FromTripletSparseMatrix(
        *down_cast<TripletSparseMatrix*>(problem->A.get()));
    b_ = std::move(problem->b);
    D_ = std::move(problem->D);
  }

  // Solves the regularized normal equations with a dense double precision
  // Cholesky factorization.
  Vector ExpectedSolution(const double* D) const {
    Matrix dense_A;
    A_->ToDenseMatrix(&dense_A);
    Matrix lhs = dense_A.transpose() * dense_A;
    if (D != nullptr) {
      lhs += (ConstVectorRef(D, A_->num_cols()).array() *
              ConstVectorRef(D, A_->num_cols()).array())
                 .matrix()
                 .asDiagonal();
    }

    Vector rhs(A_->num_cols());
    rhs.setZero();
    A_->LeftMultiplyAndAccumulate(b_.get(), rhs.data());
    return lhs.llt().solve(rhs);
  }

  Vector ActualSolution(const LinearSolver::Options& options, double* D) {
    std::unique_ptr<LinearSolver> solver(LinearSolver::Create(options));
    LinearSolver::PerSolveOptions per_solve_options;
    per_solve_options.D = D;
    Vector actual_solution(A_->num_cols());
    LinearSolver::Summary summary;
    summary = solver->Solve(
        A_.get(), b_.get(), per_solve_options, actual_solution.data());

    EXPECT_EQ(summary.termination_type, LinearSolverTerminationType::SUCCESS)
        << summary.message;
    return actual_solution;
  }

  void TestSolver(const LinearSolver::Options& options, double* D) {
    EXPECT_THAT(ActualSolution(options, D),
                MatrixPointwise(DoubleNear(kTolerance), ExpectedSolution(D)));
  }

  void TestSolver(
      const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
      const OrderingType ordering_type,
      const bool use_mixed_precision_solves = false) {
    LinearSolver::Options options;
    options.type = SPARSE_NORMAL_CHOLESKY;
    options.dynamic_sparsity = true;
    options.sparse_linear_algebra_library_type =
        sparse_linear_algebra_library_type;
    options.ordering_type = ordering_type;
    options.use_mixed_precision_solves = use_mixed_precision_solves;
    if (use_mixed_precision_solves) {
      options.max_num_refinement_iterations =
          kMixedPrecisionRefinementIterations;
    }
    ContextImpl context;
#ifndef CERES_NO_CUDA
    if (sparse_linear_algebra_library_type == CUDA_SPARSE) {
      std::string message;
      ASSERT_TRUE(context.InitCuda(&message)) << message;
    }
#endif  // CERES_NO_CUDA
    options.context = &context;
    TestSolver(options, nullptr);
    TestSolver(options, D_.get());
  }

  // Returns the largest deviation of a mixed precision solution from the
  // double precision one.
  double MixedPrecisionError(
      const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
      const int max_num_refinement_iterations) {
    ContextImpl context;
    LinearSolver::Options options;
    options.type = SPARSE_NORMAL_CHOLESKY;
    options.dynamic_sparsity = true;
    options.sparse_linear_algebra_library_type =
        sparse_linear_algebra_library_type;
    options.use_mixed_precision_solves = true;
    options.max_num_refinement_iterations = max_num_refinement_iterations;
    options.context = &context;
    return (ActualSolution(options, D_.get()) - ExpectedSolution(D_.get()))
        .lpNorm<Eigen::Infinity>();
  }

  // Iterative refinement improves the solution of the single precision
  // factorization up to the tolerance.
  void TestMixedPrecisionRefinement(
      const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type) {
    const double unrefined_error =
        MixedPrecisionError(sparse_linear_algebra_library_type, 0);
    const double refined_error =
        MixedPrecisionError(sparse_linear_algebra_library_type,
                            kMixedPrecisionRefinementIterations);
    EXPECT_GT(unrefined_error, refined_error);
    EXPECT_LT(refined_error, kTolerance);
  }

  // Solving with a library Ceres was built without reports the CMake option
  // that enables it. The solver is constructed directly, since
  // LinearSolver::Create returns no sparse solver in a build without any
  // sparse library.
  void TestMissingLibrary(
      const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
      const std::string& cmake_option) {
    LinearSolver::Options options;
    options.type = SPARSE_NORMAL_CHOLESKY;
    options.dynamic_sparsity = true;
    options.sparse_linear_algebra_library_type =
        sparse_linear_algebra_library_type;
    ContextImpl context;
    options.context = &context;
    DynamicSparseNormalCholeskySolver solver(options);
    Vector solution(A_->num_cols());
    const LinearSolver::Summary summary = solver.Solve(
        A_.get(), b_.get(), LinearSolver::PerSolveOptions(), solution.data());
    EXPECT_EQ(summary.termination_type,
              LinearSolverTerminationType::FATAL_ERROR);
    EXPECT_THAT(summary.message, HasSubstr(cmake_option));
  }

  static constexpr double kTolerance = 1e-8;
  // Single precision solves reach the tolerance after a few refinement
  // iterations.
  static constexpr int kMixedPrecisionRefinementIterations = 5;

  std::unique_ptr<CompressedRowSparseMatrix> A_;
  std::unique_ptr<double[]> b_;
  std::unique_ptr<double[]> D_;
};

#ifndef CERES_NO_SUITESPARSE
TEST_F(DynamicSparseNormalCholeskySolverTest, SuiteSparseAMD) {
  TestSolver(SUITE_SPARSE, OrderingType::AMD);
}

#ifndef CERES_NO_CHOLMOD_PARTITION
TEST_F(DynamicSparseNormalCholeskySolverTest, SuiteSparseNESDIS) {
  TestSolver(SUITE_SPARSE, OrderingType::NESDIS);
}
#endif
#endif

#ifndef CERES_NO_MKL
TEST_F(DynamicSparseNormalCholeskySolverTest, MklAMD) {
  TestSolver(MKL_SPARSE, OrderingType::AMD);
}

TEST_F(DynamicSparseNormalCholeskySolverTest, MklNESDIS) {
  TestSolver(MKL_SPARSE, OrderingType::NESDIS);
}

TEST_F(DynamicSparseNormalCholeskySolverTest, MklMixedPrecision) {
  TestSolver(
      MKL_SPARSE, OrderingType::AMD, /*use_mixed_precision_solves=*/true);
}
#endif  // CERES_NO_MKL

#ifndef CERES_NO_CUDSS
TEST_F(DynamicSparseNormalCholeskySolverTest, CudaAMD) {
  TestSolver(CUDA_SPARSE, OrderingType::AMD);
}

TEST_F(DynamicSparseNormalCholeskySolverTest, CudaMixedPrecision) {
  TestSolver(
      CUDA_SPARSE, OrderingType::AMD, /*use_mixed_precision_solves=*/true);
}
#endif  // CERES_NO_CUDSS

#ifdef CERES_USE_EIGEN_SPARSE
TEST_F(DynamicSparseNormalCholeskySolverTest, EigenAMD) {
  TestSolver(EIGEN_SPARSE, OrderingType::AMD);
}

TEST_F(DynamicSparseNormalCholeskySolverTest, EigenMixedPrecision) {
  TestMixedPrecisionRefinement(EIGEN_SPARSE);
}

#ifndef CERES_NO_EIGEN_METIS
TEST_F(DynamicSparseNormalCholeskySolverTest, EigenNESDIS) {
  TestSolver(EIGEN_SPARSE, OrderingType::NESDIS);
}
#endif
#endif  // CERES_USE_EIGEN_SPARSE

#ifdef CERES_NO_SUITESPARSE
TEST_F(DynamicSparseNormalCholeskySolverTest, MissingSuiteSparse) {
  TestMissingLibrary(SUITE_SPARSE, "-DWITH_SUITESPARSE=ON");
}
#endif  // CERES_NO_SUITESPARSE

#ifndef CERES_USE_EIGEN_SPARSE
TEST_F(DynamicSparseNormalCholeskySolverTest, MissingEigenSparse) {
  TestMissingLibrary(EIGEN_SPARSE, "-DWITH_EIGENSPARSE=ON");
}
#endif  // CERES_USE_EIGEN_SPARSE

}  // namespace internal
}  // namespace ceres
