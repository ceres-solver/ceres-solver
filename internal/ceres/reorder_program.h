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

#ifndef CERES_INTERNAL_REORDER_PROGRAM_H_
#define CERES_INTERNAL_REORDER_PROGRAM_H_

#include <unordered_set>

#include "absl/base/attributes.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "ceres/internal/disable_warnings.h"
#include "ceres/internal/export.h"
#include "ceres/linear_solver.h"
#include "ceres/parameter_block_ordering.h"
#include "ceres/problem.h"
#include "ceres/types.h"

namespace ceres::internal {

class Program;

// Configuration for ReorderProgram.
struct ReorderProgramOptions {
  LinearSolverType linear_solver_type ABSL_REQUIRE_EXPLICIT_INIT;
  PreconditionerType preconditioner_type ABSL_REQUIRE_EXPLICIT_INIT;
  SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type
      ABSL_REQUIRE_EXPLICIT_INIT;
  OrderingType ordering_type ABSL_REQUIRE_EXPLICIT_INIT;
  bool dynamic_sparsity ABSL_REQUIRE_EXPLICIT_INIT;
  int max_num_threads ABSL_REQUIRE_EXPLICIT_INIT;

  // Required (non-null) when linear_solver_type == CGNR and
  // preconditioner_type == SUBSET; ignored otherwise.
  const std::unordered_set<ResidualBlockId>*
      residual_blocks_for_subset_preconditioner ABSL_REQUIRE_EXPLICIT_INIT;
};

// Outputs from ReorderProgram consumed when configuring the LinearSolver.
struct ReorderProgramResult {
  // Ordering to pass to the linear solver: OrderingType::NATURAL when
  // ReorderProgram already ordered the columns or when the linear solver does
  // not use a sparse fill-reducing ordering, otherwise options.ordering_type.
  OrderingType linear_solver_ordering_type ABSL_REQUIRE_EXPLICIT_INIT;

  // Start index in program->residual_blocks() of the subset preconditioner
  // residuals (0 unless linear_solver_type == CGNR and
  // preconditioner_type == SUBSET).
  int subset_preconditioner_start_row_block ABSL_REQUIRE_EXPLICIT_INIT;
};

// Reorders the parameter blocks and residual blocks of program so that the
// Jacobian has the layout required by options.linear_solver_type and, when
// supported, low fill-in during sparse factorization.
//
// The reordering depends on the linear solver:
//
// - Schur solvers (DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR):
//   Parameter blocks are ordered by elimination group so that the first group
//   forms an independent set. If parameter_block_ordering has only one group,
//   Ceres computes a maximal independent set automatically and updates
//   parameter_block_ordering in place. For SPARSE_SCHUR, the remaining
//   parameter blocks (the Schur complement columns) are ordered together to
//   reduce fill-in (respecting additional elimination groups only when
//   SUITE_SPARSE is used with AMD). Residual blocks are then grouped by their
//   smallest first-group parameter block index, as required by the Schur
//   eliminator.
//
// - SPARSE_NORMAL_CHOLESKY:
//   Parameter blocks are ordered to reduce fill-in in the normal equations.
//
// - CGNR with SUBSET preconditioner:
//   Residual blocks in options.residual_blocks_for_subset_preconditioner are
//   moved to the end of program->residual_blocks(), and their starting index
//   is returned in subset_preconditioner_start_row_block. Parameter blocks are
//   then ordered to reduce fill-in in the normal equations of that subset.
//
// - All other solvers (DENSE_QR, DENSE_NORMAL_CHOLESKY, CGNR without SUBSET):
//   program is left unchanged.
//
// Fill-reducing column ordering is computed for SUITE_SPARSE, EIGEN_SPARSE,
// and MKL_SPARSE. It is skipped when options.ordering_type is NATURAL or
// options.dynamic_sparsity is true. When ReorderProgram orders the columns,
// or when the linear solver does not use a sparse ordering (dense solvers,
// DENSE_SCHUR, CGNR without SUBSET, and ITERATIVE_SCHUR without
// CLUSTER_JACOBI or CLUSTER_TRIDIAGONAL), linear_solver_ordering_type is set
// to NATURAL; otherwise it remains options.ordering_type so the linear solver
// computes the ordering itself. When SUITE_SPARSE is used with AMD and
// parameter_block_ordering is non-null, its elimination groups constrain the
// ordering.
//
// Caller preconditions (as established by Program::CreateReducedProgram):
//
// - program is a reduced program: every parameter block is non-constant,
//   appears in at least one residual block, and has its index synchronized
//   with program->parameter_blocks().
//
// Validated inputs (violating any returns InvalidArgumentError without
// modifying program or parameter_block_ordering):
//
// - program is non-null. If program has no parameter blocks, ReorderProgram
//   returns {OrderingType::NATURAL, 0} without modifying program and skips
//   the remaining checks.
// - parameter_block_ordering is non-null for Schur solvers and matches the
//   parameter blocks in program whenever non-null for Schur solvers,
//   SPARSE_NORMAL_CHOLESKY, or CGNR with SUBSET (ignored otherwise).
// - For Schur solvers with multiple elimination groups, the first group is an
//   independent set.
// - options.residual_blocks_for_subset_preconditioner is non-null when
//   options.linear_solver_type is CGNR and options.preconditioner_type is
//   SUBSET.
//
// Sparse backend failures (such as an uncompiled library or failed ordering)
// return UnimplementedError or InternalError and may leave program and
// parameter_block_ordering partially modified.
CERES_NO_EXPORT absl::StatusOr<ReorderProgramResult> ReorderProgram(
    const ReorderProgramOptions& options,
    ParameterBlockOrdering* parameter_block_ordering,
    Program* program);

// Resolves LinearSolverOrderingType::AUTO to a concrete fill-reducing ordering
// for the given sparse linear algebra library (NESDIS for MKL_SPARSE, AMD for
// all other libraries).
CERES_NO_EXPORT LinearSolverOrderingType DefaultLinearSolverOrderingType(
    SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type);

// Exposed for testing.

// Reorders the parameter blocks in program using ordering and updates
// parameter block offsets and indices. Leaves program unchanged on error.
CERES_NO_EXPORT absl::Status ApplyOrdering(
    const ParameterBlockOrdering& ordering, Program* program);

// Groups the residual blocks in program by their smallest non-constant
// parameter block index in the first elimination group, preserving relative
// order within each bucket and placing residuals that do not reference the
// first group at the end. This is required by the Schur eliminator, which
// works on contiguous row blocks for each eliminated block.
//
// Preconditions:
// - program->parameter_blocks() is ordered so the first elimination group
//   occupies the contiguous prefix [0, size_of_first_elimination_group), and
//   each block in that prefix appears in at least one residual.
// - Parameter block indices are synchronized with program->parameter_blocks()
//   (e.g. via ApplyOrdering or Program::SetParameterOffsetsAndIndex).
CERES_NO_EXPORT void LexicographicallyOrderResidualBlocks(
    int size_of_first_elimination_group, Program* program);

// Reorder the residual blocks in the program so that all the residual
// blocks in bottom_residual_blocks are at the bottom. The return
// value is the number of residual blocks in the program in "top" part
// of the Program, i.e., the ones not included in
// bottom_residual_blocks.
//
// This number can be different from program->NumResidualBlocks() -
// bottom_residual_blocks.size() because we allow
// bottom_residual_blocks to contain residual blocks not present in
// the Program.
CERES_NO_EXPORT int ReorderResidualBlocksByPartition(
    const std::unordered_set<ResidualBlockId>& bottom_residual_blocks,
    Program* program);

}  // namespace ceres::internal

#include "ceres/internal/reenable_warnings.h"

#endif  // CERES_INTERNAL_REORDER_PROGRAM_H_
