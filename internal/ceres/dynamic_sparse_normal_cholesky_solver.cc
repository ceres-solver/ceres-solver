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

#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include "Eigen/Core"
#include "Eigen/SparseCore"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "ceres/compressed_row_sparse_matrix.h"
#include "ceres/eigen.h"
#include "ceres/event_logger.h"
#include "ceres/internal/config.h"
#include "ceres/linear_solver.h"
#include "ceres/sparse_cholesky.h"
#include "ceres/suitesparse.h"
#include "ceres/types.h"

#ifndef CERES_NO_SUITESPARSE
#include "cholmod.h"
#endif

namespace ceres::internal {
namespace {

// Reports that Ceres was built without the sparse linear algebra library.
[[maybe_unused]] LinearSolver::Summary UnavailableLibrary(std::string message) {
  LinearSolver::Summary summary;
  summary.num_iterations = 0;
  summary.termination_type = LinearSolverTerminationType::FATAL_ERROR;
  summary.message = std::move(message);
  return summary;
}

}  // namespace

DynamicSparseNormalCholeskySolver::DynamicSparseNormalCholeskySolver(
    LinearSolver::Options options)
    : options_(std::move(options)) {}

LinearSolver::Summary DynamicSparseNormalCholeskySolver::SolveImpl(
    CompressedRowSparseMatrix* A,
    const double* b,
    const LinearSolver::PerSolveOptions& per_solve_options,
    double* x) {
  const int num_cols = A->num_cols();
  VectorRef(x, num_cols).setZero();
  A->LeftMultiplyAndAccumulate(b, x);

  if (per_solve_options.D != nullptr) {
    // Temporarily append a diagonal block to the A matrix, but undo
    // it before returning the matrix to the user.
    std::unique_ptr<CompressedRowSparseMatrix> regularizer;
    if (!A->col_blocks().empty()) {
      regularizer = CompressedRowSparseMatrix::CreateBlockDiagonalMatrix(
          per_solve_options.D, A->col_blocks());
    } else {
      regularizer = std::make_unique<CompressedRowSparseMatrix>(
          per_solve_options.D, num_cols);
    }
    A->AppendRows(*regularizer);
  }

  LinearSolver::Summary summary;
  switch (options_.sparse_linear_algebra_library_type) {
    case SUITE_SPARSE:
#ifdef CERES_NO_SUITESPARSE
      summary = UnavailableLibrary(
          "SPARSE_NORMAL_CHOLESKY cannot be used with SUITE_SPARSE "
          "because Ceres was not built with support for SuiteSparse. "
          "This requires enabling building with -DWITH_SUITESPARSE=ON.");
#else
      summary = SolveImplUsingSuiteSparse(A, x);
#endif  // CERES_NO_SUITESPARSE
      break;
    case EIGEN_SPARSE:
#ifndef CERES_USE_EIGEN_SPARSE
      summary = UnavailableLibrary(
          "SPARSE_NORMAL_CHOLESKY cannot be used with EIGEN_SPARSE "
          "because Ceres was not built with support for "
          "Eigen's SimplicialLDLT decomposition. "
          "This requires enabling building with -DWITH_EIGENSPARSE=ON.");
#else
      summary = SolveImplUsingSparseCholesky(A, x);
#endif  // CERES_USE_EIGEN_SPARSE
      break;
    case CUDA_SPARSE:
#ifdef CERES_NO_CUDSS
      summary = UnavailableLibrary(
          "SPARSE_NORMAL_CHOLESKY cannot be used with CUDA_SPARSE "
          "because Ceres was not built with support for cuDSS. "
          "This requires enabling building with -DWITH_CUDA=ON and ensuring "
          "that cuDSS is found.");
#else
      summary = SolveImplUsingSparseCholesky(A, x);
#endif  // CERES_NO_CUDSS
      break;
    default:
      LOG(FATAL) << "Unsupported sparse linear algebra library for "
                 << "dynamic sparsity: "
                 << SparseLinearAlgebraLibraryTypeToString(
                        options_.sparse_linear_algebra_library_type);
  }

  if (per_solve_options.D != nullptr) {
    A->DeleteRows(num_cols);
  }

  return summary;
}

LinearSolver::Summary
DynamicSparseNormalCholeskySolver::SolveImplUsingSparseCholesky(
    CompressedRowSparseMatrix* A, double* rhs_and_solution) {
  EventLogger event_logger(
      absl::StrCat("DynamicSparseNormalCholeskySolver::",
                   SparseLinearAlgebraLibraryTypeToString(
                       options_.sparse_linear_algebra_library_type),
                   "::Solve"));

  auto sparse_cholesky = SparseCholesky::Create(options_);
  const CompressedRowSparseMatrix::StorageType storage_type =
      sparse_cholesky->StorageType();

  // TODO: Consider computing A^T*A on device via cuSPARSE for CUDA_SPARSE
  // https://github.com/ceres-solver/ceres-solver/issues/1066
  Eigen::Map<Eigen::SparseMatrix<double, Eigen::RowMajor>> a(
      A->num_rows(),
      A->num_cols(),
      A->num_nonzeros(),
      A->mutable_rows(),
      A->mutable_cols(),
      A->mutable_values());
  Eigen::SparseMatrix<double, Eigen::RowMajor> ata;
  if (storage_type ==
      CompressedRowSparseMatrix::StorageType::UPPER_TRIANGULAR) {
    ata = (a.transpose() * a).triangularView<Eigen::Upper>();
  } else {
    ata = (a.transpose() * a).triangularView<Eigen::Lower>();
  }

  CompressedRowSparseMatrix lhs(ata.rows(), ata.cols(), ata.nonZeros());
  std::copy_n(ata.outerIndexPtr(), lhs.num_rows() + 1, lhs.mutable_rows());
  std::copy_n(ata.innerIndexPtr(), lhs.num_nonzeros(), lhs.mutable_cols());
  std::copy_n(ata.valuePtr(), lhs.num_nonzeros(), lhs.mutable_values());
  lhs.set_storage_type(storage_type);
  event_logger.AddEvent("Compute A^T * A");

  LinearSolver::Summary summary;
  summary.num_iterations = 1;
  summary.termination_type = sparse_cholesky->Factorize(&lhs, &summary.message);
  if (summary.termination_type != LinearSolverTerminationType::SUCCESS) {
    return summary;
  }
  event_logger.AddEvent("Factorize");

  const Vector rhs = ConstVectorRef(rhs_and_solution, A->num_cols());
  summary.termination_type =
      sparse_cholesky->Solve(rhs.data(), rhs_and_solution, &summary.message);
  event_logger.AddEvent("Solve");
  return summary;
}

#ifndef CERES_NO_SUITESPARSE
LinearSolver::Summary
DynamicSparseNormalCholeskySolver::SolveImplUsingSuiteSparse(
    CompressedRowSparseMatrix* A, double* rhs_and_solution) {
  EventLogger event_logger(
      "DynamicSparseNormalCholeskySolver::SuiteSparse::Solve");
  LinearSolver::Summary summary;
  summary.termination_type = LinearSolverTerminationType::SUCCESS;
  summary.num_iterations = 1;
  summary.message = "Success.";

  SuiteSparse ss;
  const int num_cols = A->num_cols();
  cholmod_sparse lhs = ss.CreateSparseMatrixTransposeView(A);
  event_logger.AddEvent("Setup");
  cholmod_factor* factor =
      ss.AnalyzeCholesky(&lhs, options_.ordering_type, &summary.message);
  event_logger.AddEvent("Analysis");

  if (factor == nullptr) {
    summary.termination_type = LinearSolverTerminationType::FATAL_ERROR;
    return summary;
  }

  summary.termination_type = ss.Cholesky(&lhs, factor, &summary.message);
  if (summary.termination_type == LinearSolverTerminationType::SUCCESS) {
    cholmod_dense cholmod_rhs =
        ss.CreateDenseVectorView(rhs_and_solution, num_cols);
    cholmod_dense* solution = ss.Solve(factor, &cholmod_rhs, &summary.message);
    event_logger.AddEvent("Solve");
    if (solution != nullptr) {
      memcpy(
          rhs_and_solution, solution->x, num_cols * sizeof(*rhs_and_solution));
      ss.Free(solution);
    } else {
      summary.termination_type = LinearSolverTerminationType::FAILURE;
    }
  }

  ss.Free(factor);
  event_logger.AddEvent("Teardown");
  return summary;
}
#endif  // CERES_NO_SUITESPARSE

}  // namespace ceres::internal
