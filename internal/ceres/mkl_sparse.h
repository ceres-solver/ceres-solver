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

#ifndef CERES_INTERNAL_MKL_SPARSE_H_
#define CERES_INTERNAL_MKL_SPARSE_H_

#include "ceres/internal/config.h"

#ifndef CERES_NO_MKL

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ceres/compressed_row_sparse_matrix.h"
#include "ceres/eigen.h"
#include "ceres/internal/export.h"
#include "ceres/linear_solver.h"
#include "ceres/sparse_cholesky.h"

namespace ceres::internal {

// Limits the number of threads oneMKL uses in the calling thread for the
// lifetime of the scope. The requested count never exceeds the current oneMKL
// maximum, which respects MKL_NUM_THREADS and MKL_DYNAMIC. Otherwise, a large
// requested count could oversubscribe the processor. The count must be
// positive.
class CERES_NO_EXPORT ScopedMklThreads final {
 public:
  explicit ScopedMklThreads(int num_threads) noexcept;
  ~ScopedMklThreads() noexcept;

  ScopedMklThreads(const ScopedMklThreads&) = delete;
  ScopedMklThreads& operator=(const ScopedMklThreads&) = delete;

 private:
  int previous_num_threads_;
};

// Returns false and describes the problem in message if the number of
// nonzeros in the Cholesky factor that PARDISO reports after symbolic analysis
// is negative. PARDISO reports the count as an MKL_INT, so a count beyond the
// range of 32-bit integers turns negative unless oneMKL uses 64-bit integers.
CERES_NO_EXPORT bool ValidatePardisoFactorNonzeros(std::int64_t factor_nonzeros,
                                                   std::string* message);

// Computes a fill reducing ordering of matrix using the reordering phase of
// PARDISO. matrix is expected to use upper triangular storage. ordering_type
// must be AMD or NESDIS.
CERES_NO_EXPORT bool ComputePardisoOrdering(
    const CompressedRowSparseMatrix& matrix,
    OrderingType ordering_type,
    int max_num_threads,
    int* ordering,
    std::string* message);

template <typename Scalar>
class PardisoSolver;

// Sparse Cholesky factorization using oneMKL PARDISO. Scalar selects the
// precision of the factorization, while the right-hand side and the solution
// are always in double precision.
template <typename Scalar>
class CERES_NO_EXPORT MklSparseCholesky final : public SparseCholesky {
 public:
  static std::unique_ptr<SparseCholesky> Create(OrderingType ordering_type,
                                                int max_num_threads);

  ~MklSparseCholesky() final;

  CompressedRowSparseMatrix::StorageType StorageType() const final;
  LinearSolverTerminationType Factorize(CompressedRowSparseMatrix* lhs,
                                        std::string* message) final;
  LinearSolverTerminationType Solve(const double* rhs,
                                    double* solution,
                                    std::string* message) final;

 private:
  MklSparseCholesky(OrderingType ordering_type, int max_num_threads);

  std::unique_ptr<PardisoSolver<Scalar>> solver_;
  // The right-hand side and the solution in the precision of the
  // factorization, reused across solves. Unused if Scalar is double.
  Eigen::Matrix<Scalar, Eigen::Dynamic, 1> scalar_rhs_;
  Eigen::Matrix<Scalar, Eigen::Dynamic, 1> scalar_solution_;
};

}  // namespace ceres::internal

#endif  // CERES_NO_MKL

#endif  // CERES_INTERNAL_MKL_SPARSE_H_
