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

#include "ceres/reorder_program.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "Eigen/Core"
#include "Eigen/SparseCore"
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "ceres/eigensparse.h"
#include "ceres/linear_solver.h"
#include "ceres/mkl_sparse.h"
#include "ceres/ordered_groups.h"
#include "ceres/parameter_block.h"
#include "ceres/parameter_block_ordering.h"
#include "ceres/problem.h"
#include "ceres/problem_impl.h"
#include "ceres/program.h"
#include "ceres/residual_block.h"
#include "ceres/suitesparse.h"
#include "ceres/triplet_sparse_matrix.h"
#include "ceres/types.h"

namespace ceres::internal {

namespace {

Eigen::SparseMatrix<int> CreateBlockJacobian(
    const TripletSparseMatrix& block_jacobian_transpose) {
  using SparseMatrix = Eigen::SparseMatrix<int>;
  using Triplet = Eigen::Triplet<int>;

  const int* rows = block_jacobian_transpose.rows();
  const int* cols = block_jacobian_transpose.cols();
  int num_nonzeros = block_jacobian_transpose.num_nonzeros();
  std::vector<Triplet> triplets;
  triplets.reserve(num_nonzeros);
  for (int i = 0; i < num_nonzeros; ++i) {
    triplets.emplace_back(cols[i], rows[i], 1);
  }

  SparseMatrix block_jacobian(block_jacobian_transpose.num_cols(),
                              block_jacobian_transpose.num_rows());
  block_jacobian.setFromTriplets(triplets.begin(), triplets.end());
  return block_jacobian;
}

OrderingType ToOrderingType(const LinearSolverOrderingType ordering_type) {
  switch (ordering_type) {
    case ceres::AMD:
      return OrderingType::AMD;
    case ceres::NESDIS:
      return OrderingType::NESDIS;
    default:
      LOG(FATAL) << "Congratulations you have discovered a bug in Ceres "
                 << "Solver. Please report it to the developers. "
                 << ordering_type;
      return OrderingType::NATURAL;
  }
}

void ApplyParameterBlockPermutation(const absl::Span<const int> ordering,
                                    Program* program) {
  std::vector<ParameterBlock*>& parameter_blocks =
      *program->mutable_parameter_blocks();
  CHECK_EQ(ordering.size(), parameter_blocks.size());
  const std::vector<ParameterBlock*> parameter_blocks_copy(parameter_blocks);
  for (std::size_t i = 0; i < ordering.size(); ++i) {
    parameter_blocks[i] = parameter_blocks_copy[ordering[i]];
  }
  program->SetParameterOffsetsAndIndex();
}

std::vector<int> ParameterBlockGroupIds(
    const absl::Span<ParameterBlock* const> parameter_blocks,
    const ParameterBlockOrdering& parameter_block_ordering) {
  std::vector<int> group_ids;
  group_ids.reserve(parameter_blocks.size());
  for (auto* parameter_block : parameter_blocks) {
    group_ids.push_back(parameter_block_ordering.GroupId(
        parameter_block->mutable_user_state()));
  }
  return group_ids;
}

absl::StatusOr<std::vector<int>>
OrderingForSparseNormalCholeskyUsingSuiteSparse(
    const LinearSolverOrderingType linear_solver_ordering_type,
    const TripletSparseMatrix& tsm_block_jacobian_transpose,
    const std::vector<ParameterBlock*>& parameter_blocks,
    const ParameterBlockOrdering& parameter_block_ordering) {
  const OrderingType ordering_type =
      ToOrderingType(linear_solver_ordering_type);
  std::vector<int> elimination_groups;
  if (ordering_type == OrderingType::AMD &&
      parameter_block_ordering.NumGroups() > 1) {
    elimination_groups =
        ParameterBlockGroupIds(parameter_blocks, parameter_block_ordering);
  }
  return SuiteSparse::Ordering(
      tsm_block_jacobian_transpose, ordering_type, elimination_groups);
}

// Computes a fill reducing ordering of the symmetric block sparsity pattern
// using the sparse linear algebra library. When elimination_groups is
// non-empty, sparse_linear_algebra_library_type must be SUITE_SPARSE and
// linear_solver_ordering_type must be AMD (CAMD).
absl::StatusOr<std::vector<int>> ComputeFillReducingOrdering(
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const LinearSolverOrderingType linear_solver_ordering_type,
    const Eigen::SparseMatrix<int>& symmetric_pattern,
    const absl::Span<const int> elimination_groups,
    const int max_num_threads) {
  const OrderingType ordering_type =
      ToOrderingType(linear_solver_ordering_type);
  switch (sparse_linear_algebra_library_type) {
    case SUITE_SPARSE:
      return SuiteSparse::SymmetricOrdering(
          symmetric_pattern, ordering_type, elimination_groups);
    case EIGEN_SPARSE:
      DCHECK(elimination_groups.empty());
      return EigenSparse::Ordering(symmetric_pattern, ordering_type);
    case MKL_SPARSE:
      DCHECK(elimination_groups.empty());
      return MklSparse::Ordering(
          symmetric_pattern, ordering_type, max_num_threads);
    default:
      LOG(FATAL) << "Congratulations, you found a Ceres bug! "
                 << "Please report this error to the developers.";
      return absl::InternalError("Unsupported sparse linear algebra library.");
  }
}

// Computes a fill reducing ordering of the block sparsity pattern of the
// normal equations using the sparse linear algebra library.
absl::StatusOr<std::vector<int>> OrderingForSparseNormalCholesky(
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const LinearSolverOrderingType ordering_type,
    const TripletSparseMatrix& tsm_block_jacobian_transpose,
    const int max_num_threads) {
  // TODO(sameeragarwal): This conversion from a TripletSparseMatrix
  // to a Eigen::Triplet matrix is unfortunate, but unavoidable for
  // now. It is not a significant performance penalty in the grand
  // scheme of things. The right thing to do here would be to get a
  // compressed row sparse matrix representation of the jacobian and
  // go from there. But that is a project for another day.
  using SparseMatrix = Eigen::SparseMatrix<int>;
  const SparseMatrix block_jacobian =
      CreateBlockJacobian(tsm_block_jacobian_transpose);
  const SparseMatrix block_hessian =
      block_jacobian.transpose() * block_jacobian;
  return ComputeFillReducingOrdering(sparse_linear_algebra_library_type,
                                     ordering_type,
                                     block_hessian,
                                     /*elimination_groups=*/{},
                                     max_num_threads);
}

// Returns the bucket index for residual_block: the smallest non-constant
// parameter block index it references, clamped to
// size_of_first_elimination_group for residuals that only reference later
// elimination groups.
int ResidualBucketIndex(const ResidualBlock& residual_block,
                        const int size_of_first_elimination_group) {
  int min_index = size_of_first_elimination_group;
  for (int i = 0; i < residual_block.NumParameterBlocks(); ++i) {
    const ParameterBlock* parameter_block =
        residual_block.parameter_blocks()[i];
    if (!parameter_block->IsConstant()) {
      CHECK_GE(parameter_block->index(), 0)
          << "Did you forget to call Program::SetParameterOffsetsAndIndex()? "
          << "This is a Ceres bug; please contact the developers!";
      min_index = std::min(parameter_block->index(), min_index);
    }
  }
  return min_index;
}

}  // namespace

absl::Status ApplyOrdering(const ParameterBlockOrdering& ordering,
                           Program* program) {
  const int num_parameter_blocks = program->NumParameterBlocks();
  if (ordering.NumElements() != num_parameter_blocks) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "The program has %d parameter blocks, but the parameter block "
        "ordering has %d parameter blocks.",
        num_parameter_blocks,
        ordering.NumElements()));
  }

  // Assign each group its starting slot in the reordered parameter_blocks
  // vector so elements keep their original relative order within each group.
  const std::map<int, std::set<double*>>& group_to_elements =
      ordering.group_to_elements();
  absl::flat_hash_map<int, int> group_cursor;
  group_cursor.reserve(group_to_elements.size());
  int next_index = 0;
  for (const auto& [group_id, elements] : group_to_elements) {
    group_cursor[group_id] = next_index;
    next_index += static_cast<int>(elements.size());
  }

  const std::unordered_map<double*, int>& element_to_group =
      ordering.element_to_group();
  std::vector<ParameterBlock*> reordered(num_parameter_blocks);
  for (ParameterBlock* block : program->parameter_blocks()) {
    const auto it = element_to_group.find(block->mutable_user_state());
    if (it == element_to_group.end()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "No ordering specified for parameter block: %d", block->index()));
    }
    reordered[group_cursor[it->second]++] = block;
  }

  std::swap(*program->mutable_parameter_blocks(), reordered);
  program->SetParameterOffsetsAndIndex();
  return absl::OkStatus();
}

void LexicographicallyOrderResidualBlocks(
    const int size_of_first_elimination_group, Program* program) {
  CHECK_GE(size_of_first_elimination_group, 1);

  std::vector<ResidualBlock*>& residual_blocks =
      *program->mutable_residual_blocks();

  // Buckets 0..size_of_first_elimination_group-1 hold residuals for each
  // parameter block in the first elimination group; the final bucket holds
  // residuals that only reference later elimination groups.
  std::vector<int> bucket_sizes(size_of_first_elimination_group + 1, 0);
  std::vector<int> residual_buckets(residual_blocks.size());
  for (std::size_t i = 0; i < residual_blocks.size(); ++i) {
    const int bucket = ResidualBucketIndex(*residual_blocks[i],
                                           size_of_first_elimination_group);
    residual_buckets[i] = bucket;
    ++bucket_sizes[bucket];
  }

  // Every parameter block in the first elimination group of a reduced program
  // must appear in at least one residual.
  const absl::Span<const int> first_group_counts =
      absl::MakeConstSpan(bucket_sizes).first(size_of_first_elimination_group);
  CHECK(absl::c_find(first_group_counts, 0) == first_group_counts.end())
      << "A parameter block in the first elimination group has no associated "
      << "residual blocks.";

  // Exclusive prefix sum gives the starting write cursor for each bucket.
  std::vector<int> bucket_cursor(size_of_first_elimination_group + 1, 0);
  for (int i = 0; i < size_of_first_elimination_group; ++i) {
    bucket_cursor[i + 1] = bucket_cursor[i] + bucket_sizes[i];
  }

  std::vector<ResidualBlock*> reordered(residual_blocks.size());
  for (std::size_t i = 0; i < residual_blocks.size(); ++i) {
    reordered[bucket_cursor[residual_buckets[i]]++] = residual_blocks[i];
  }

  std::swap(residual_blocks, reordered);
}

// Orders the f_blocks, i.e., the columns of the Schur complement, using a fill
// reducing ordering of its block sparsity pattern computed by the sparse
// linear algebra library. The e_blocks keep their order.
static absl::Status ReorderSchurComplementColumns(
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const LinearSolverOrderingType ordering_type,
    const ParameterBlockOrdering& parameter_block_ordering,
    const int size_of_first_elimination_group,
    const int max_num_threads,
    Program* program) {
  std::unique_ptr<TripletSparseMatrix> tsm_block_jacobian_transpose(
      program->CreateJacobianBlockSparsityTranspose());
  using SparseMatrix = Eigen::SparseMatrix<int>;
  const SparseMatrix block_jacobian =
      CreateBlockJacobian(*tsm_block_jacobian_transpose);
  const int num_rows = block_jacobian.rows();
  const int num_cols = block_jacobian.cols();
  const int num_f_blocks = num_cols - size_of_first_elimination_group;

  // Vertically partition the jacobian in parameter blocks of type E
  // and F.
  const SparseMatrix E =
      block_jacobian.block(0, 0, num_rows, size_of_first_elimination_group);
  const SparseMatrix F = block_jacobian.block(
      0, size_of_first_elimination_group, num_rows, num_f_blocks);

  // Block sparsity pattern of the Schur complement. All entries are positive,
  // so the sum of both products has the union of their sparsity patterns.
  const SparseMatrix ef = E.transpose() * F;
  const SparseMatrix block_schur_complement =
      F.transpose() * F + ef.transpose() * ef;

  const std::vector<ParameterBlock*>& parameter_blocks =
      program->parameter_blocks();
  std::vector<int> f_elimination_groups;
  if (sparse_linear_algebra_library_type == SUITE_SPARSE &&
      ordering_type == ceres::AMD && parameter_block_ordering.NumGroups() > 2) {
    f_elimination_groups = ParameterBlockGroupIds(
        absl::MakeConstSpan(parameter_blocks).last(num_f_blocks),
        parameter_block_ordering);
  }

  const absl::StatusOr<std::vector<int>> f_ordering =
      ComputeFillReducingOrdering(sparse_linear_algebra_library_type,
                                  ordering_type,
                                  block_schur_complement,
                                  f_elimination_groups,
                                  max_num_threads);
  if (!f_ordering.ok()) {
    return f_ordering.status();
  }

  std::vector<ParameterBlock*> ordering(num_cols);

  // The ordering of the first size_of_first_elimination_group does
  // not matter, so we preserve the existing ordering.
  for (int i = 0; i < size_of_first_elimination_group; ++i) {
    ordering[i] = parameter_blocks[i];
  }

  // For the rest of the blocks, use the fill reducing ordering.
  for (int i = 0; i < num_f_blocks; ++i) {
    ordering[size_of_first_elimination_group + i] =
        parameter_blocks[size_of_first_elimination_group + (*f_ordering)[i]];
  }

  std::swap(*program->mutable_parameter_blocks(), ordering);
  program->SetParameterOffsetsAndIndex();
  return absl::OkStatus();
}

bool ReorderProgramForSchurTypeLinearSolver(
    const LinearSolverType linear_solver_type,
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const LinearSolverOrderingType linear_solver_ordering_type,
    const ProblemImpl::ParameterMap& /*parameter_map*/,
    const int max_num_threads,
    ParameterBlockOrdering* parameter_block_ordering,
    Program* program,
    std::string* error) {
  CHECK_NE(linear_solver_ordering_type, ceres::AUTO);
  if (parameter_block_ordering->NumElements() !=
      program->NumParameterBlocks()) {
    *error = absl::StrFormat(
        "The program has %d parameter blocks, but the parameter block "
        "ordering has %d parameter blocks.",
        program->NumParameterBlocks(),
        parameter_block_ordering->NumElements());
    return false;
  }

  if (parameter_block_ordering->NumGroups() == 1) {
    // If the user supplied a parameter_block_ordering with just one
    // group, it is equivalent to the user supplying nullptr as an
    // parameter_block_ordering. Ceres is completely free to choose the
    // parameter block ordering as it sees fit. For Schur type solvers,
    // this means that the user wishes for Ceres to identify the
    // e_blocks, which we do by computing a maximal independent set.
    std::vector<ParameterBlock*> schur_ordering;
    const int size_of_first_elimination_group =
        ComputeStableSchurOrdering(*program, &schur_ordering);

    CHECK_EQ(schur_ordering.size(), program->NumParameterBlocks())
        << "Congratulations, you found a Ceres bug! Please report this error "
        << "to the developers.";

    // Update the parameter_block_ordering object.
    for (int i = 0; i < schur_ordering.size(); ++i) {
      double* parameter_block = schur_ordering[i]->mutable_user_state();
      const int group_id = (i < size_of_first_elimination_group) ? 0 : 1;
      parameter_block_ordering->AddElementToGroup(parameter_block, group_id);
    }

    // We could call ApplyOrdering but this is cheaper and
    // simpler.
    std::swap(*program->mutable_parameter_blocks(), schur_ordering);
    program->SetParameterOffsetsAndIndex();
  } else {
    // The user provided an ordering with more than one elimination
    // group.

    // Verify that the first elimination group is an independent set.

    // TODO(sameeragarwal): Investigate if this should be a set or an
    // unordered_set.
    const std::set<double*>& first_elimination_group =
        parameter_block_ordering->group_to_elements().begin()->second;
    if (!program->IsParameterBlockSetIndependent(first_elimination_group)) {
      *error = absl::StrFormat(
          "The first elimination group in the parameter block "
          "ordering of size %zd is not an independent set",
          first_elimination_group.size());
      return false;
    }

    const absl::Status status =
        ApplyOrdering(*parameter_block_ordering, program);
    if (!status.ok()) {
      *error = std::string(status.message());
      return false;
    }
  }

  const int size_of_first_elimination_group =
      parameter_block_ordering->group_to_elements().begin()->second.size();

  // The Schur complement has no columns to order if every parameter block is
  // eliminated. METIS cannot order such an empty graph.
  if (linear_solver_type == SPARSE_SCHUR &&
      size_of_first_elimination_group < program->NumParameterBlocks() &&
      (sparse_linear_algebra_library_type == SUITE_SPARSE ||
       sparse_linear_algebra_library_type == EIGEN_SPARSE ||
       sparse_linear_algebra_library_type == MKL_SPARSE)) {
    if (const absl::Status status =
            ReorderSchurComplementColumns(sparse_linear_algebra_library_type,
                                          linear_solver_ordering_type,
                                          *parameter_block_ordering,
                                          size_of_first_elimination_group,
                                          max_num_threads,
                                          program);
        !status.ok()) {
      *error = std::string(status.message());
      return false;
    }
  }

  // Schur type solvers also require that their residual blocks be
  // lexicographically ordered.
  LexicographicallyOrderResidualBlocks(size_of_first_elimination_group,
                                       program);
  return true;
}

bool ReorderProgramForSparseCholesky(
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const LinearSolverOrderingType linear_solver_ordering_type,
    const ParameterBlockOrdering& parameter_block_ordering,
    const int start_row_block,
    const int max_num_threads,
    Program* program,
    std::string* error) {
  CHECK_NE(linear_solver_ordering_type, ceres::AUTO);
  if (parameter_block_ordering.NumElements() != program->NumParameterBlocks()) {
    *error = absl::StrFormat(
        "The program has %d parameter blocks, but the parameter block "
        "ordering has %d parameter blocks.",
        program->NumParameterBlocks(),
        parameter_block_ordering.NumElements());
    return false;
  }

  switch (sparse_linear_algebra_library_type) {
    case ACCELERATE_SPARSE:
      // Accelerate does not provide a function to perform reordering without
      // performing a full symbolic factorisation. As such, we have nothing
      // to gain from trying to reorder the problem here, as it will happen
      // in AppleAccelerateCholesky::Factorize() (once) and reordering here
      // would involve performing two symbolic factorisations instead of one
      // which would have a negative overall impact on performance.
      return true;
    case CUDA_SPARSE:
      // cuDSS has the same limitation as Accelerate.
      return true;
    case SUITE_SPARSE:
    case EIGEN_SPARSE:
    case MKL_SPARSE:
      break;
    default:
      *error = absl::StrFormat(
          "Unsupported sparse linear algebra library for sparse Cholesky "
          "reordering: %s.",
          SparseLinearAlgebraLibraryTypeToString(
              sparse_linear_algebra_library_type));
      return false;
  }

  // Compute a block sparse presentation of J'.
  std::unique_ptr<TripletSparseMatrix> tsm_block_jacobian_transpose(
      program->CreateJacobianBlockSparsityTranspose(start_row_block));

  const absl::StatusOr<std::vector<int>> ordering =
      sparse_linear_algebra_library_type == SUITE_SPARSE
          ? OrderingForSparseNormalCholeskyUsingSuiteSparse(
                linear_solver_ordering_type,
                *tsm_block_jacobian_transpose,
                program->parameter_blocks(),
                parameter_block_ordering)
          : OrderingForSparseNormalCholesky(sparse_linear_algebra_library_type,
                                            linear_solver_ordering_type,
                                            *tsm_block_jacobian_transpose,
                                            max_num_threads);
  if (!ordering.ok()) {
    *error = std::string(ordering.status().message());
    return false;
  }

  ApplyParameterBlockPermutation(*ordering, program);
  return true;
}

int ReorderResidualBlocksByPartition(
    const std::unordered_set<ResidualBlockId>& bottom_residual_blocks,
    Program* program) {
  std::vector<ResidualBlock*>& residual_blocks =
      *program->mutable_residual_blocks();
  const auto partition_point = absl::c_partition(
      residual_blocks, [&bottom_residual_blocks](ResidualBlock* r) {
        return bottom_residual_blocks.count(r) == 0;
      });
  return static_cast<int>(partition_point - residual_blocks.begin());
}

bool AreJacobianColumnsOrdered(
    const LinearSolverType linear_solver_type,
    const PreconditionerType preconditioner_type,
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const LinearSolverOrderingType linear_solver_ordering_type) {
  CHECK_NE(linear_solver_ordering_type, ceres::AUTO);
  if (sparse_linear_algebra_library_type == SUITE_SPARSE ||
      sparse_linear_algebra_library_type == ceres::EIGEN_SPARSE ||
      sparse_linear_algebra_library_type == ceres::MKL_SPARSE) {
    if (linear_solver_type == SPARSE_NORMAL_CHOLESKY ||
        linear_solver_type == SPARSE_SCHUR ||
        (linear_solver_type == CGNR && preconditioner_type == SUBSET)) {
      return true;
    }
    return false;
  }

  if (sparse_linear_algebra_library_type == ceres::ACCELERATE_SPARSE) {
    // Apple's accelerate framework does not allow direct access to
    // ordering algorithms, so jacobian columns are never pre-ordered.
    return false;
  }

  return false;
}

LinearSolverOrderingType DefaultLinearSolverOrderingType(
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type) {
  // The default ordering of PARDISO for symmetric positive definite matrices
  // is its parallel nested dissection.
  if (sparse_linear_algebra_library_type == MKL_SPARSE) {
    return NESDIS;
  }
  return AMD;
}

}  // namespace ceres::internal
