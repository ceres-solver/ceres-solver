// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2023 Google Inc. All rights reserved.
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

#ifndef CERES_INTERNAL_PARAMETER_BLOCK_ORDERING_H_
#define CERES_INTERNAL_PARAMETER_BLOCK_ORDERING_H_

#include <vector>

#include "Eigen/SparseCore"
#include "ceres/graph.h"
#include "ceres/internal/disable_warnings.h"
#include "ceres/internal/export.h"
#include "ceres/ordered_groups.h"

namespace ceres::internal {

class Program;
class ParameterBlock;

struct CERES_NO_EXPORT SchurOrdering {
  // Parameter blocks laid out as:
  //   [independent set (e_blocks),
  //    complement of the independent set (f_blocks),
  //    constant blocks]
  std::vector<ParameterBlock*> parameter_blocks;
  // Number of leading elements in parameter_blocks belonging to the
  // independent set (e_blocks).
  int independent_set_size = 0;
};

// Uses an approximate independent set ordering to order the parameter
// blocks of a problem so that it is suitable for use with Schur-
// complement-based solvers. Equal-degree ties are broken by the order in
// which parameter blocks appear in the program. Constant parameters are
// placed at the end.
CERES_NO_EXPORT SchurOrdering ComputeSchurOrdering(const Program& program);

// Uses an approximate independent set ordering to decompose the non-constant
// parameter blocks of a problem into a sequence of independent sets (groups
// 0, 1, ...), breaking equal-degree ties by program order.
CERES_NO_EXPORT ParameterBlockOrdering
ComputeRecursiveIndependentSetOrdering(const Program& program);

// Builds a graph on the parameter blocks of a Problem, whose
// structure reflects the sparsity structure of the Hessian. Each
// vertex corresponds to a parameter block in the Problem except for
// parameter blocks that are marked constant. An edge connects two
// parameter blocks if they co-occur in a residual block.
CERES_NO_EXPORT Graph<ParameterBlock*> CreateHessianGraph(
    const Program& program);

// Returns the binary symmetric block sparsity pattern of the Hessian J'J
// (size num_parameter_blocks x num_parameter_blocks) over residual blocks in
// [start_row_block, NumResidualBlocks()). Constant parameter blocks referenced
// by residual blocks are ignored.
//
// Preconditions:
// - program has no constant blocks in program.parameter_blocks() (as
//   established by Program::CreateReducedProgram).
// - Program::SetParameterOffsetsAndIndex() has been called.
// - 0 <= start_row_block <= program.NumResidualBlocks().
CERES_NO_EXPORT Eigen::SparseMatrix<int> CreateHessianBlockSparsity(
    const Program& program, int start_row_block);

// Returns the binary symmetric block sparsity pattern of the Schur complement
// F'F - F'E (E'E)^{-1} E'F (size num_f_blocks x num_f_blocks), where the first
// num_e_blocks parameter blocks form an independent set (E) and the remaining
// parameter blocks form F. Constant parameter blocks referenced by residual
// blocks are ignored.
//
// Preconditions:
// - program has no constant blocks in program.parameter_blocks() (as
//   established by Program::CreateReducedProgram).
// - Program::SetParameterOffsetsAndIndex() has been called.
// - 0 <= num_e_blocks <= program.NumParameterBlocks().
// - parameter_blocks[0, num_e_blocks) forms an independent set.
CERES_NO_EXPORT Eigen::SparseMatrix<int> CreateSchurComplementBlockSparsity(
    const Program& program, int num_e_blocks);

// Returns the size of each non-empty group in ordering in ascending order of
// group id, or an empty vector when ordering is nullptr.
CERES_NO_EXPORT std::vector<int> OrderingToGroupSizes(
    const ParameterBlockOrdering* ordering);

}  // namespace ceres::internal

#include "ceres/internal/reenable_warnings.h"

#endif  // CERES_INTERNAL_PARAMETER_BLOCK_ORDERING_H_
