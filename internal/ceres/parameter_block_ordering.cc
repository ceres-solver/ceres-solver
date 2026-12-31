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

#include "ceres/parameter_block_ordering.h"

#include <algorithm>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "Eigen/SparseCore"
#include "absl/log/check.h"
#include "ceres/event_logger.h"
#include "ceres/graph.h"
#include "ceres/graph_algorithms.h"
#include "ceres/ordered_groups.h"
#include "ceres/parameter_block.h"
#include "ceres/program.h"
#include "ceres/residual_block.h"

namespace ceres::internal {

SchurOrdering ComputeSchurOrdering(const Program& program) {
  EventLogger event_logger("ComputeSchurOrdering");
  Graph<ParameterBlock*> graph = CreateHessianGraph(program);
  event_logger.AddEvent("CreateHessianGraph");

  // CreateHessianGraph inserts every non-constant parameter block as a vertex,
  // so partitioning parameter_blocks by IsConstant() preserves program order
  // for tie-breaking and constant blocks without probing graph.vertices().
  const std::vector<ParameterBlock*>& parameter_blocks =
      program.parameter_blocks();
  std::vector<ParameterBlock*> active_blocks;
  active_blocks.reserve(graph.vertices().size());
  std::vector<ParameterBlock*> constant_blocks;
  for (ParameterBlock* parameter_block : parameter_blocks) {
    if (parameter_block->IsConstant()) {
      constant_blocks.push_back(parameter_block);
    } else {
      active_blocks.push_back(parameter_block);
    }
  }
  event_logger.AddEvent("Preordering");

  IndependentSetPartition<ParameterBlock*> partition =
      IndependentSetOrdering(graph, active_blocks);
  SchurOrdering result;
  result.independent_set_size =
      static_cast<int>(partition.independent_set.size());
  result.parameter_blocks = std::move(partition.independent_set);
  result.parameter_blocks.reserve(parameter_blocks.size());
  result.parameter_blocks.insert(result.parameter_blocks.end(),
                                 partition.complement.begin(),
                                 partition.complement.end());
  event_logger.AddEvent("IndependentSet");

  result.parameter_blocks.insert(result.parameter_blocks.end(),
                                 constant_blocks.begin(),
                                 constant_blocks.end());
  event_logger.AddEvent("ConstantParameterBlocks");

  return result;
}

ParameterBlockOrdering ComputeRecursiveIndependentSetOrdering(
    const Program& program) {
  ParameterBlockOrdering ordering;
  Graph<ParameterBlock*> graph = CreateHessianGraph(program);

  // Seed the tie-breaking order with non-constant blocks in program order (the
  // exact vertex set of graph).
  std::vector<ParameterBlock*> remaining;
  remaining.reserve(graph.vertices().size());
  for (ParameterBlock* parameter_block : program.parameter_blocks()) {
    if (!parameter_block->IsConstant()) {
      remaining.push_back(parameter_block);
    }
  }

  int round = 0;
  while (!remaining.empty()) {
    IndependentSetPartition<ParameterBlock*> partition =
        IndependentSetOrdering(graph, remaining);
    for (ParameterBlock* parameter_block : partition.independent_set) {
      ordering.AddElementToGroup(parameter_block->mutable_user_state(), round);
      graph.RemoveVertex(parameter_block);
    }
    // Keep remaining in program order rather than adopting
    // partition.complement (which is sorted by this round's degree) so
    // equal-degree ties in later rounds still break by program order.
    remaining.erase(
        std::remove_if(remaining.begin(),
                       remaining.end(),
                       [&graph](ParameterBlock* parameter_block) {
                         return !graph.vertices().contains(parameter_block);
                       }),
        remaining.end());
    ++round;
  }
  return ordering;
}

Graph<ParameterBlock*> CreateHessianGraph(const Program& program) {
  Graph<ParameterBlock*> graph;
  for (auto* parameter_block : program.parameter_blocks()) {
    if (!parameter_block->IsConstant()) {
      graph.AddVertex(parameter_block);
    }
  }

  for (auto* residual_block : program.residual_blocks()) {
    const int num_parameter_blocks = residual_block->NumParameterBlocks();
    ParameterBlock* const* parameter_blocks =
        residual_block->parameter_blocks();
    for (int j = 0; j < num_parameter_blocks; ++j) {
      if (parameter_blocks[j]->IsConstant()) {
        continue;
      }

      for (int k = j + 1; k < num_parameter_blocks; ++k) {
        if (parameter_blocks[k]->IsConstant()) {
          continue;
        }

        graph.AddEdge(parameter_blocks[j], parameter_blocks[k]);
      }
    }
  }

  return graph;
}

Eigen::SparseMatrix<int> CreateHessianBlockSparsity(const Program& program,
                                                    const int start_row_block) {
  const int num_parameter_blocks = program.NumParameterBlocks();
  const std::vector<ResidualBlock*>& residual_blocks =
      program.residual_blocks();
  const int num_residual_blocks = static_cast<int>(residual_blocks.size());
  CHECK_GE(start_row_block, 0)
      << "Congratulations, you found a bug in Ceres. Please report it.";
  CHECK_LE(start_row_block, num_residual_blocks)
      << "Congratulations, you found a bug in Ceres. Please report it.";
  const int num_cols = num_residual_blocks - start_row_block;
  std::vector<int> column_sizes(num_cols);
  bool has_entries = false;
  for (int c = 0; c < num_cols; ++c) {
    column_sizes[c] =
        residual_blocks[start_row_block + c]->NumParameterBlocks();
    if (column_sizes[c] > 0) {
      has_entries = true;
    }
  }
  // Eigen 3.4's reserve(vector) + makeCompressed() reads out of bounds when
  // cols() == 0; returning early also avoids an empty sparse product.
  if (!has_entries) {
    return Eigen::SparseMatrix<int>(num_parameter_blocks, num_parameter_blocks);
  }

  // Build the binary transpose of the active block Jacobian J' via per-column
  // reserve to avoid a triplet buffer, then form J' * J so memory stays
  // O(nnz(J) + nnz(H)) even for high-arity residuals.
  Eigen::SparseMatrix<int> jt(num_parameter_blocks, num_cols);
  jt.reserve(column_sizes);
  for (int c = 0; c < num_cols; ++c) {
    const ResidualBlock* residual_block = residual_blocks[start_row_block + c];
    for (int j = 0; j < residual_block->NumParameterBlocks(); ++j) {
      const ParameterBlock* pb = residual_block->parameter_blocks()[j];
      if (pb->IsConstant()) {
        continue;
      }
      const int row = pb->index();
      CHECK_GE(row, 0)
          << "Did you forget to call Program::SetParameterOffsetsAndIndex()? "
          << "Congratulations, you found a bug in Ceres. Please report it.";
      CHECK_LT(row, num_parameter_blocks)
          << "Congratulations, you found a bug in Ceres. Please report it.";
      jt.coeffRef(row, c) = 1;
    }
  }
  jt.makeCompressed();

  if (jt.nonZeros() == 0) {
    return Eigen::SparseMatrix<int>(num_parameter_blocks, num_parameter_blocks);
  }
  Eigen::SparseMatrix<int> hessian = jt * jt.transpose();
  if (hessian.nonZeros() > 0) {
    hessian.coeffs().setOnes();
  }
  return hessian;
}

Eigen::SparseMatrix<int> CreateSchurComplementBlockSparsity(
    const Program& program, const int num_e_blocks) {
  const int num_parameter_blocks = program.NumParameterBlocks();
  CHECK_GE(num_e_blocks, 0)
      << "Congratulations, you found a bug in Ceres. Please report it.";
  CHECK_LE(num_e_blocks, num_parameter_blocks)
      << "Congratulations, you found a bug in Ceres. Please report it.";
  const int num_f_blocks = num_parameter_blocks - num_e_blocks;

  // Two F-blocks are coupled in the Schur complement if they share a residual
  // directly or if both share residuals with the same E-block (eliminating an
  // E-block connects all of its neighboring F-blocks into a clique).
  //
  // Build a binary matrix B with one row per F-block and one column per clique.
  // The first num_e_blocks columns hold the F-blocks adjacent to each E-block,
  // and each remaining column holds the F-blocks of a residual with no E-block.
  // Entry (i, j) of B * B' is then nonzero iff F-blocks i and j appear together
  // in some column, which is the block sparsity pattern of the Schur
  // complement.
  std::vector<Eigen::Triplet<int>> triplets;
  triplets.reserve(program.NumResidualBlocks());
  int num_cols = num_e_blocks;
  std::vector<int> residual_f_blocks;
  for (const ResidualBlock* residual_block : program.residual_blocks()) {
    int e_block = -1;
    residual_f_blocks.clear();
    for (int j = 0; j < residual_block->NumParameterBlocks(); ++j) {
      const ParameterBlock* pb = residual_block->parameter_blocks()[j];
      if (pb->IsConstant()) {
        continue;
      }
      const int idx = pb->index();
      CHECK_GE(idx, 0)
          << "Did you forget to call Program::SetParameterOffsetsAndIndex()? "
          << "Congratulations, you found a bug in Ceres. Please report it.";
      CHECK_LT(idx, num_parameter_blocks)
          << "Congratulations, you found a bug in Ceres. Please report it.";
      if (idx < num_e_blocks) {
        CHECK_EQ(e_block, -1)
            << "E-blocks must form an independent set. "
            << "Congratulations, you found a bug in Ceres. Please report it.";
        e_block = idx;
      } else {
        residual_f_blocks.push_back(idx - num_e_blocks);
      }
    }
    // Residuals with no F-blocks contribute nothing to the Schur complement.
    if (residual_f_blocks.empty()) {
      continue;
    }
    // Merge residuals touching E-block e into column e; give each F-only
    // residual its own trailing column.
    const int col = (e_block >= 0) ? e_block : num_cols++;
    for (const int f_block : residual_f_blocks) {
      triplets.emplace_back(f_block, col, 1);
    }
  }

  if (triplets.empty()) {
    return Eigen::SparseMatrix<int>(num_f_blocks, num_f_blocks);
  }
  Eigen::SparseMatrix<int> b(num_f_blocks, num_cols);
  b.setFromTriplets(triplets.begin(), triplets.end());
  if (b.nonZeros() > 0) {
    // setFromTriplets sums repeated observations; clamp to 1 so B * B' entries
    // are bounded by num_cols and cannot overflow signed int.
    b.coeffs().setOnes();
  }

  Eigen::SparseMatrix<int> schur_complement = b * b.transpose();
  if (schur_complement.nonZeros() > 0) {
    schur_complement.coeffs().setOnes();
  }
  return schur_complement;
}

std::vector<int> OrderingToGroupSizes(const ParameterBlockOrdering* ordering) {
  std::vector<int> group_sizes;
  if (ordering == nullptr) {
    return group_sizes;
  }

  const std::map<int, std::set<double*>>& group_to_elements =
      ordering->group_to_elements();
  group_sizes.reserve(group_to_elements.size());
  for (const auto& [group_id, elements] : group_to_elements) {
    group_sizes.push_back(static_cast<int>(elements.size()));
  }
  return group_sizes;
}

}  // namespace ceres::internal
