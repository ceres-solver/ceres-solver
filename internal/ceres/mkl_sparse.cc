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

#include <vector>

#include "Eigen/SparseCore"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/linear_solver.h"

#ifndef CERES_NO_MKL

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "ceres/compressed_row_sparse_matrix.h"
#include "ceres/eigen.h"
#include "ceres/event_logger.h"
#include "mkl.h"

namespace ceres::internal {

namespace {

// PARDISO phases, matrix types, iparm indices and iparm values. The iparm
// indices are zero-based as in C. See
// https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/pardiso-iparm-parameter.html
// for the iparm parameters.
constexpr int kPardisoParameterCount = 64;
constexpr MKL_INT kPardisoAnalysis = 11;
constexpr MKL_INT kPardisoNumericalFactorization = 22;
constexpr MKL_INT kPardisoSolve = 33;
constexpr MKL_INT kPardisoRelease = -1;
constexpr MKL_INT kPardisoPositiveDefinite = 2;
constexpr int kPardisoUseDefaultValuesParameter = 0;
constexpr int kPardisoOrderingParameter = 1;
constexpr int kPardisoUserPermutationParameter = 4;
constexpr int kPardisoIterativeRefinementParameter = 7;
constexpr int kPardisoFactorNonzerosParameter = 17;
constexpr int kPardisoFactorOperationsParameter = 18;
constexpr int kPardisoMatrixCheckerParameter = 26;
constexpr int kPardisoPrecisionParameter = 27;
constexpr int kPardisoIndexBaseParameter = 34;
constexpr MKL_INT kPardisoUserParameters = 1;
constexpr MKL_INT kPardisoZeroBasedIndexing = 1;
constexpr MKL_INT kPardisoEnableMatrixChecker = 1;
constexpr MKL_INT kPardisoDisabled = 0;
constexpr MKL_INT kPardisoMinimumDegreeOrdering = 0;
constexpr MKL_INT kPardisoParallelNestedDissectionOrdering = 3;
constexpr MKL_INT kPardisoUseUserPermutation = 1;
constexpr MKL_INT kPardisoReturnPermutation = 2;
constexpr MKL_INT kPardisoNoIterativeRefinement = 0;
constexpr MKL_INT kPardisoEnableReport = -1;
constexpr MKL_INT kPardisoDoublePrecision = 0;
constexpr MKL_INT kPardisoSinglePrecision = 1;

// Errors that PARDISO reports. Numerical breakdowns of the factorization map
// to FAILURE because the caller can recover from them, e.g., by increasing the
// regularization. Every other error maps to FATAL_ERROR.
constexpr MKL_INT kPardisoNumericalFactorizationProblem = -4;
constexpr MKL_INT kPardisoSingularDiagonalMatrix = -7;

std::string_view PardisoErrorToString(const MKL_INT error) {
  switch (error) {
    case PARDISO_NO_ERROR:
      return "success";
    case -1:
      return "input inconsistent";
    case -2:
      return "not enough memory";
    case -3:
      return "reordering problem";
    case kPardisoNumericalFactorizationProblem:
      return "zero pivot or numerical factorization problem";
    case -5:
      return "internal problem";
    case -6:
      return "reordering failed for a nonsymmetric matrix";
    case kPardisoSingularDiagonalMatrix:
      return "singular diagonal matrix";
    case -8:
      return "32-bit integer overflow";
    case -9:
      return "not enough memory for out-of-core execution";
    case -10:
      return "error opening out-of-core files";
    case -11:
      return "read or write error with out-of-core files";
    default:
      return "unknown";
  }
}

// Maps the error of a PARDISO operation to the termination type of Ceres and
// describes the error in message unless the operation succeeded.
LinearSolverTerminationType PardisoErrorToTerminationType(
    const MKL_INT error,
    const std::string_view operation,
    std::string* message) {
  if (error != PARDISO_NO_ERROR) {
    *message = absl::StrFormat("PARDISO %s returned %s (%d), expected %s (%d).",
                               operation,
                               PardisoErrorToString(error),
                               error,
                               PardisoErrorToString(PARDISO_NO_ERROR),
                               PARDISO_NO_ERROR);
  }
  switch (error) {
    case PARDISO_NO_ERROR:
      return LinearSolverTerminationType::SUCCESS;
    case kPardisoNumericalFactorizationProblem:
    case kPardisoSingularDiagonalMatrix:
      return LinearSolverTerminationType::FAILURE;
    default:
      return LinearSolverTerminationType::FATAL_ERROR;
  }
}

// PARDISO-compatible CSR matrix and the map back to the Ceres values.
template <typename Scalar>
struct PardisoMatrixState {
  std::vector<MKL_INT> rows;
  std::vector<MKL_INT> columns;
  // The entries PARDISO keeps from a row are contiguous and start at the source
  // index stored here for each row.
  std::vector<int> source_offsets;
  // Allocated by the first UpdateValues, so that computing an ordering does
  // not allocate values.
  std::vector<Scalar> values;
  // Dimensions of the source matrix that the offsets above refer to.
  int input_num_rows = 0;
  int input_num_nonzeros = 0;
};

}  // namespace

ScopedMklThreads::ScopedMklThreads(const int num_threads) noexcept {
  // oneMKL interprets a thread count of zero as the global default, which must
  // not replace a single thread.
  CHECK_GT(num_threads, 0);
  previous_num_threads_ =
      mkl_set_num_threads_local(std::min(num_threads, mkl_get_max_threads()));
}

ScopedMklThreads::~ScopedMklThreads() noexcept {
  mkl_set_num_threads_local(previous_num_threads_);
}

namespace {

// Describes how to avoid an overflow of the factor nonzero count that PARDISO
// reports using Integer, which is only possible by switching from 32-bit to
// 64-bit integers.
template <typename Integer>
struct FactorNonzerosOverflowRemedy;

template <>
struct FactorNonzerosOverflowRemedy<int> {
  static constexpr std::string_view kText =
      " Configure Ceres with MKL_INTERFACE_FULL=intel_ilp64 to use 64-bit "
      "integers.";
};

template <>
struct FactorNonzerosOverflowRemedy<MKL_INT64> {
  static constexpr std::string_view kText{};
};

}  // namespace

bool ValidatePardisoFactorNonzeros(const std::int64_t factor_nonzeros,
                                   std::string* message) {
  if (factor_nonzeros >= 0) {
    return true;
  }

  *message = absl::StrFormat(
      "PARDISO symbolic analysis reports %d nonzeros in the Cholesky factor, "
      "expected a value in [0, %d].%s",
      factor_nonzeros,
      std::numeric_limits<MKL_INT>::max(),
      FactorNonzerosOverflowRemedy<MKL_INT>::kText);
  return false;
}

template <typename Scalar>
class CERES_NO_EXPORT PardisoSolver final {
 public:
  PardisoSolver(OrderingType ordering_type, int max_num_threads)
      : ordering_type_(ordering_type), max_num_threads_(max_num_threads) {
    constexpr MKL_INT matrix_type = kPardisoPositiveDefinite;
    // pardisoinit sets the defaults for the matrix type, which the settings
    // below override.
    pardisoinit(pparam_, &matrix_type, iparm_.data());
    iparm_[kPardisoUseDefaultValuesParameter] = kPardisoUserParameters;
    iparm_[kPardisoIndexBaseParameter] = kPardisoZeroBasedIndexing;
    iparm_[kPardisoPrecisionParameter] = std::is_same_v<Scalar, float>
                                             ? kPardisoSinglePrecision
                                             : kPardisoDoublePrecision;
    // pardisoinit enables two steps of iterative refinement. Ceres refines
    // solutions itself if max_num_refinement_iterations is positive.
    iparm_[kPardisoIterativeRefinementParameter] =
        kPardisoNoIterativeRefinement;
    switch (ordering_type_) {
      case OrderingType::NATURAL:
        iparm_[kPardisoUserPermutationParameter] = kPardisoUseUserPermutation;
        break;
      case OrderingType::AMD:
        iparm_[kPardisoOrderingParameter] = kPardisoMinimumDegreeOrdering;
        break;
      case OrderingType::NESDIS:
        iparm_[kPardisoOrderingParameter] =
            kPardisoParallelNestedDissectionOrdering;
        break;
    }
    // Request the factor nonzero count, so that AnalyzeStructure can detect an
    // overflow of iparm[17], which shows as a negative count. pardisoinit also
    // enables counting the operations, which slows down the symbolic analysis
    // and is unused.
    iparm_[kPardisoFactorNonzerosParameter] = kPardisoEnableReport;
    iparm_[kPardisoFactorOperationsParameter] = kPardisoDisabled;
  }

  ~PardisoSolver() {
    if (matrix_) {
      Call(kPardisoRelease, nullptr, nullptr, nullptr, nullptr);
    }
  }

  // Convert Ceres upper triangular storage to PARDISO scalar CSR.
  void ConvertStructure(const CompressedRowSparseMatrix& matrix) {
    CHECK_EQ(matrix.storage_type(),
             CompressedRowSparseMatrix::StorageType::UPPER_TRIANGULAR);
    if (matrix_) {
      // SparseCholesky requires the sparsity structure to stay fixed after
      // the first factorization. UpdateValues relies on the dimensions.
      DCHECK_EQ(matrix.num_rows(), matrix_->input_num_rows);
      DCHECK_EQ(matrix.num_nonzeros(), matrix_->input_num_nonzeros);
      return;
    }

    // PARDISO requires sorted columns and an explicit diagonal, which is the
    // first entry of an upper triangular row.
    const int num_rows = matrix.num_rows();
    const int* source_rows = matrix.rows();
    const int* source_columns = matrix.cols();
    std::vector<MKL_INT> rows(num_rows + 1);
    std::vector<MKL_INT> columns;
    std::vector<int> source_offsets(num_rows);
    columns.reserve(matrix.num_nonzeros() + num_rows);
    for (int row = 0; row < num_rows; ++row) {
      const int* row_begin = source_columns + source_rows[row];
      const int* row_end = source_columns + source_rows[row + 1];
      CHECK(std::is_sorted(row_begin, row_end))
          << "Row " << row << " has unsorted column indices.";
      // Block upper triangular matrices store their diagonal blocks in full.
      // The entries below the diagonal precede the kept ones and are skipped.
      const int* kept = std::lower_bound(row_begin, row_end, row);
      rows[row] = static_cast<MKL_INT>(columns.size());
      // UpdateValues copies the values from the first kept entry on.
      source_offsets[row] = static_cast<int>(kept - source_columns);
      // A missing diagonal entry is inserted and keeps the value zero.
      if (kept == row_end || *kept != row) {
        columns.push_back(row);
      }
      columns.insert(columns.end(), kept, row_end);
    }
    rows.back() = static_cast<MKL_INT>(columns.size());

    PardisoMatrixState<Scalar>& state = matrix_.emplace();
    state.rows = std::move(rows);
    state.columns = std::move(columns);
    state.source_offsets = std::move(source_offsets);
    state.input_num_rows = matrix.num_rows();
    state.input_num_nonzeros = matrix.num_nonzeros();
  }

  // Update the PARDISO value array from the source matrix. Diagonal entries
  // inserted by ConvertStructure stay zero.
  void UpdateValues(const CompressedRowSparseMatrix& matrix) {
    if (matrix_->values.empty()) {
      matrix_->values.resize(matrix_->columns.size());
    }
    // The kept entries of a row end the PARDISO row, after a possibly inserted
    // diagonal entry, so the copied entries end at rows[row + 1].
    for (int row = 0; row < matrix_->input_num_rows; ++row) {
      const int source_begin = matrix_->source_offsets[row];
      const int count = matrix.rows()[row + 1] - source_begin;
      std::transform(
          matrix.values() + source_begin,
          matrix.values() + source_begin + count,
          matrix_->values.data() + matrix_->rows[row + 1] - count,
          [](const double value) { return static_cast<Scalar>(value); });
    }
  }

  LinearSolverTerminationType AnalyzeStructure(std::string* message) {
    if (analyzed_) {
      return LinearSolverTerminationType::SUCCESS;
    }

    // The identity keeps the order of the columns that Ceres computed.
    std::vector<MKL_INT> permutation;
    if (ordering_type_ == OrderingType::NATURAL) {
      permutation.resize(matrix_->input_num_rows);
      std::iota(permutation.begin(), permutation.end(), 0);
    }
    const MKL_INT status =
        Call(kPardisoAnalysis,
             matrix_->values.data(),
             permutation.empty() ? nullptr : permutation.data(),
             nullptr,
             nullptr);
    if (const LinearSolverTerminationType termination_type =
            PardisoErrorToTerminationType(status, "symbolic analysis", message);
        termination_type != LinearSolverTerminationType::SUCCESS) {
      return termination_type;
    }
    if (!ValidatePardisoFactorNonzeros(iparm_[kPardisoFactorNonzerosParameter],
                                       message)) {
      return LinearSolverTerminationType::FATAL_ERROR;
    }
    VLOG(2) << "PARDISO symbolic analysis reported "
            << iparm_[kPardisoFactorNonzerosParameter]
            << " nonzeros of the factor.";
    analyzed_ = true;
    return LinearSolverTerminationType::SUCCESS;
  }

  // PARDISO reads the permutation only during the symbolic analysis.
  LinearSolverTerminationType Factorize(std::string* message) {
    const MKL_INT status = Call(kPardisoNumericalFactorization,
                                matrix_->values.data(),
                                nullptr,
                                nullptr,
                                nullptr);
    return PardisoErrorToTerminationType(status, "factorization", message);
  }

  LinearSolverTerminationType Solve(const Scalar* rhs,
                                    Scalar* solution,
                                    std::string* message) {
    const MKL_INT status =
        Call(kPardisoSolve, matrix_->values.data(), nullptr, rhs, solution);
    return PardisoErrorToTerminationType(status, "solve", message);
  }

  // Number of rows of the matrix whose structure was converted.
  int num_rows() const { return matrix_->input_num_rows; }

  absl::StatusOr<std::vector<int>> ComputeOrdering(
      const Eigen::SparseMatrix<int>& symmetric_pattern) {
    // PARDISO requires upper-triangular MKL_INT CSR with an explicit diagonal
    // at the start of every row. Because symmetric_pattern is symmetric, its
    // column-major storage holds the rows.
    const int num_rows = static_cast<int>(symmetric_pattern.rows());
    PardisoMatrixState<Scalar>& state = matrix_.emplace();
    state.rows.resize(num_rows + 1);
    state.columns.reserve(
        static_cast<std::size_t>(symmetric_pattern.nonZeros()) / 2 +
        static_cast<std::size_t>(num_rows));
    for (int row = 0; row < num_rows; ++row) {
      state.rows[row] = static_cast<MKL_INT>(state.columns.size());
      state.columns.push_back(row);
      for (Eigen::SparseMatrix<int>::InnerIterator it(symmetric_pattern, row);
           it;
           ++it) {
        if (it.index() > row) {
          state.columns.push_back(it.index());
        }
      }
    }
    state.rows.back() = static_cast<MKL_INT>(state.columns.size());
    state.input_num_rows = num_rows;

    iparm_[kPardisoUserPermutationParameter] = kPardisoReturnPermutation;
    std::vector<MKL_INT> permutation(num_rows);
    const MKL_INT status =
        Call(kPardisoAnalysis, nullptr, permutation.data(), nullptr, nullptr);
    std::string message;
    if (PardisoErrorToTerminationType(status, "ordering", &message) !=
        LinearSolverTerminationType::SUCCESS) {
      return absl::InternalError(message);
    }
    std::vector<int> ordering(permutation.size());
    std::transform(permutation.begin(),
                   permutation.end(),
                   ordering.begin(),
                   [](const MKL_INT index) { return static_cast<int>(index); });
    return ordering;
  }

 private:
  MKL_INT Call(MKL_INT phase,
               const Scalar* values,
               MKL_INT* permutation,
               const Scalar* rhs,
               Scalar* solution) {
    const ScopedMklThreads scoped_threads(max_num_threads_);
    constexpr MKL_INT max_factors = 1;
    constexpr MKL_INT factor_number = 1;
    constexpr MKL_INT rhs_count = 1;
    constexpr MKL_INT message_level = 0;
    constexpr MKL_INT matrix_type = kPardisoPositiveDefinite;
    MKL_INT error = 0;
    // Every phase, including the release, follows structure conversion.
    CHECK(matrix_.has_value());
    const MKL_INT size = static_cast<MKL_INT>(matrix_->rows.size()) - 1;
    // The matrix checker rejects invalid structures, which PARDISO can
    // otherwise accept silently. The structure stays fixed after the symbolic
    // analysis, so the later phases skip the check.
    iparm_[kPardisoMatrixCheckerParameter] = phase == kPardisoAnalysis
                                                 ? kPardisoEnableMatrixChecker
                                                 : kPardisoDisabled;
    pardiso(pparam_,
            &max_factors,
            &factor_number,
            &matrix_type,
            &phase,
            &size,
            values,
            matrix_->rows.data(),
            matrix_->columns.data(),
            permutation,
            &rhs_count,
            iparm_.data(),
            &message_level,
            const_cast<Scalar*>(rhs),
            solution,
            &error);
    return error;
  }

  const OrderingType ordering_type_;
  const int max_num_threads_;
  std::array<MKL_INT, kPardisoParameterCount> iparm_{};
  void* pparam_[kPardisoParameterCount] = {};
  bool analyzed_ = false;
  std::optional<PardisoMatrixState<Scalar>> matrix_;
};

absl::StatusOr<std::vector<int>> MklSparse::Ordering(
    const Eigen::SparseMatrix<int>& symmetric_pattern,
    const OrderingType ordering_type,
    const int max_num_threads) {
  if (ordering_type != OrderingType::AMD &&
      ordering_type != OrderingType::NESDIS) {
    return absl::InvalidArgumentError(
        "MklSparse::Ordering requires AMD or NESDIS ordering.");
  }
  if (max_num_threads <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "MklSparse::Ordering requires max_num_threads > 0, got %d.",
        max_num_threads));
  }
  if (symmetric_pattern.rows() != symmetric_pattern.cols()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "MklSparse::Ordering requires a square matrix, got %dx%d.",
        symmetric_pattern.rows(),
        symmetric_pattern.cols()));
  }
  if (symmetric_pattern.rows() == 0) {
    return std::vector<int>{};
  }
  PardisoSolver<double> solver(ordering_type, max_num_threads);
  return solver.ComputeOrdering(symmetric_pattern);
}

template <typename Scalar>
MklSparseCholesky<Scalar>::MklSparseCholesky(const OrderingType ordering_type,
                                             const int max_num_threads)
    : solver_(std::make_unique<PardisoSolver<Scalar>>(ordering_type,
                                                      max_num_threads)) {}

template <typename Scalar>
MklSparseCholesky<Scalar>::~MklSparseCholesky() = default;

template <typename Scalar>
std::unique_ptr<SparseCholesky> MklSparseCholesky<Scalar>::Create(
    const OrderingType ordering_type, const int max_num_threads) {
  return std::unique_ptr<SparseCholesky>(
      new MklSparseCholesky<Scalar>(ordering_type, max_num_threads));
}

template <typename Scalar>
CompressedRowSparseMatrix::StorageType MklSparseCholesky<Scalar>::StorageType()
    const {
  return CompressedRowSparseMatrix::StorageType::UPPER_TRIANGULAR;
}

template <typename Scalar>
LinearSolverTerminationType MklSparseCholesky<Scalar>::Factorize(
    CompressedRowSparseMatrix* lhs, std::string* message) {
  EventLogger event_logger("MklSparseCholesky::Factorize");
  solver_->ConvertStructure(*lhs);
  event_logger.AddEvent("Convert structure");
  solver_->UpdateValues(*lhs);
  event_logger.AddEvent("Update values");
  if (const LinearSolverTerminationType analysis_termination_type =
          solver_->AnalyzeStructure(message);
      analysis_termination_type != LinearSolverTerminationType::SUCCESS) {
    return analysis_termination_type;
  }
  event_logger.AddEvent("Analyze structure");
  const LinearSolverTerminationType termination_type =
      solver_->Factorize(message);
  event_logger.AddEvent("Factorize");
  return termination_type;
}

template <>
LinearSolverTerminationType MklSparseCholesky<double>::Solve(
    const double* rhs, double* solution, std::string* message) {
  return solver_->Solve(rhs, solution, message);
}

// PARDISO expects the right-hand side and the solution in the precision of
// the factorization.
template <>
LinearSolverTerminationType MklSparseCholesky<float>::Solve(
    const double* rhs, double* solution, std::string* message) {
  const int num_rows = solver_->num_rows();
  scalar_rhs_ = ConstVectorRef(rhs, num_rows).cast<float>();
  scalar_solution_.resize(num_rows);
  const LinearSolverTerminationType termination_type =
      solver_->Solve(scalar_rhs_.data(), scalar_solution_.data(), message);
  VectorRef(solution, num_rows) = scalar_solution_.cast<double>();
  return termination_type;
}

template class MklSparseCholesky<double>;
template class MklSparseCholesky<float>;

}  // namespace ceres::internal

#else

namespace ceres::internal {

absl::StatusOr<std::vector<int>> MklSparse::Ordering(
    const Eigen::SparseMatrix<int>& /*symmetric_pattern*/,
    OrderingType /*ordering_type*/,
    int /*max_num_threads*/) {
  return absl::UnimplementedError(
      "Ceres was compiled without support for Intel oneMKL. "
      "This requires enabling building with -DWITH_MKL=ON.");
}

}  // namespace ceres::internal

#endif  // CERES_NO_MKL
