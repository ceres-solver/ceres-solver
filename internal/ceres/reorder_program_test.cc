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
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/linear_solver.h"
#include "ceres/manifold.h"
#include "ceres/ordered_groups.h"
#include "ceres/parameter_block.h"
#include "ceres/problem.h"
#include "ceres/problem_impl.h"
#include "ceres/program.h"
#include "ceres/residual_block.h"
#include "ceres/sized_cost_function.h"
#include "ceres/types.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres {
namespace internal {

using ::testing::AnyOfArray;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::UnorderedElementsAreArray;

// Returns the user states of the parameter blocks.
static std::vector<const double*> UserStates(
    const std::vector<ParameterBlock*>& parameter_blocks) {
  std::vector<const double*> user_states;
  user_states.reserve(parameter_blocks.size());
  for (const ParameterBlock* parameter_block : parameter_blocks) {
    user_states.push_back(parameter_block->user_state());
  }
  return user_states;
}

static ReorderProgramOptions MakeReorderProgramOptions(
    const LinearSolverType linear_solver_type,
    const SparseLinearAlgebraLibraryType sparse_linear_algebra_library_type,
    const OrderingType ordering_type) {
  return ReorderProgramOptions{
      /*linear_solver_type=*/linear_solver_type,
      /*preconditioner_type=*/IDENTITY,
      /*sparse_linear_algebra_library_type=*/sparse_linear_algebra_library_type,
      /*ordering_type=*/ordering_type,
      /*dynamic_sparsity=*/false,
      /*max_num_threads=*/1,
      /*residual_blocks_for_subset_preconditioner=*/nullptr,
  };
}

// Templated base class for the CostFunction signatures.
template <int kNumResiduals, int... Ns>
class MockCostFunctionBase : public SizedCostFunction<kNumResiduals, Ns...> {
 public:
  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const final {
    // Do nothing. This is never called.
    return true;
  }
};

class UnaryCostFunction : public MockCostFunctionBase<2, 1> {};
class BinaryCostFunction : public MockCostFunctionBase<2, 1, 1> {};
class TernaryCostFunction : public MockCostFunctionBase<2, 1, 1, 1> {};

TEST(ReorderProgram, ReorderResidualBlockNormalFunction) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.AddParameterBlock(&z, 1);

  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &z, &x);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &z, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &z);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &z);

  const std::vector<ResidualBlock*>& residual_blocks =
      problem.program().residual_blocks();

  // Residuals are grouped by their smallest first-group block index,
  // preserving original relative order within each bucket, with trailing
  // residuals at the end.
  std::vector<ResidualBlock*> expected_residual_blocks = {
      residual_blocks[0],  // x
      residual_blocks[1],  // z, x
      residual_blocks[4],  // x, y
      residual_blocks[2],  // z, y
      residual_blocks[5],  // y
      residual_blocks[3],  // z (trailing)
      residual_blocks[6],  // z (trailing)
  };

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  LexicographicallyOrderResidualBlocks(2, program);
  EXPECT_EQ(residual_blocks, expected_residual_blocks);
}

TEST(ReorderProgram,
     LexicographicallyOrderResidualBlocksIgnoresConstantBlocks) {
  ProblemImpl problem;
  double c = 0.0;
  double x = 0.0;
  double y = 0.0;

  problem.AddParameterBlock(&c, 1);
  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.SetParameterBlockConstant(&c);

  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &c, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &c);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &c, &x);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);

  Program program(problem.program());
  ParameterBlock* constant_block = program.parameter_blocks()[0];
  // Reduced programs omit constant parameter blocks, so
  // SetParameterOffsetsAndIndex assigns them index -1.
  program.mutable_parameter_blocks()->erase(
      program.mutable_parameter_blocks()->begin());
  program.SetParameterOffsetsAndIndex();
  ASSERT_EQ(constant_block->index(), -1);

  const std::vector<ResidualBlock*>& residual_blocks =
      program.residual_blocks();
  std::vector<ResidualBlock*> expected_residual_blocks = {
      residual_blocks[2],  // c, x
      residual_blocks[3],  // x
      residual_blocks[0],  // c, y (trailing)
      residual_blocks[1],  // c only (trailing)
  };

  LexicographicallyOrderResidualBlocks(1, &program);
  EXPECT_EQ(residual_blocks, expected_residual_blocks);
}

TEST(ReorderProgram, LexicographicallyOrderResidualBlocksEmptyTrailingBucket) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;

  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);

  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const std::vector<ResidualBlock*>& residual_blocks =
      program->residual_blocks();
  std::vector<ResidualBlock*> expected_residual_blocks = {
      residual_blocks[1],  // x
      residual_blocks[3],  // x, y
      residual_blocks[0],  // y
      residual_blocks[2],  // y
  };

  LexicographicallyOrderResidualBlocks(2, program);
  EXPECT_EQ(residual_blocks, expected_residual_blocks);
}

TEST(LexicographicallyOrderResidualBlocksDeathTest,
     RejectsNonPositiveGroupSize) {
  ProblemImpl problem;
  double x = 0.0;
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();
  EXPECT_DEATH_IF_SUPPORTED(LexicographicallyOrderResidualBlocks(0, program),
                            "size_of_first_elimination_group");
}

TEST(LexicographicallyOrderResidualBlocksDeathTest,
     RejectsUnindexedParameters) {
  ProblemImpl problem;
  double x = 0.0;
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  Program* program = problem.mutable_program();
  program->mutable_parameter_blocks()->front()->set_index(-1);
  EXPECT_DEATH_IF_SUPPORTED(LexicographicallyOrderResidualBlocks(1, program),
                            "SetParameterOffsetsAndIndex");
}

TEST(LexicographicallyOrderResidualBlocksDeathTest,
     RejectsEmptyFirstGroupBucket) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.AddParameterBlock(&z, 1);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &z);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &z);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();
  EXPECT_DEATH_IF_SUPPORTED(LexicographicallyOrderResidualBlocks(2, program),
                            "no associated residual blocks");
}

TEST(ReorderProgram, ApplyOrderingOrderingTooSmall) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.AddParameterBlock(&z, 1);

  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(&x, 0);
  linear_solver_ordering.AddElementToGroup(&y, 1);

  Program program(problem.program());
  const absl::Status status = ApplyOrdering(linear_solver_ordering, &program);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(UserStates(program.parameter_blocks()), ElementsAre(&x, &y, &z));
}

TEST(ReorderProgram, ApplyOrderingOrderingTooLarge) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  double extra = 0.0;

  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);

  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(&x, 0);
  linear_solver_ordering.AddElementToGroup(&y, 1);
  linear_solver_ordering.AddElementToGroup(&extra, 2);

  Program* program = problem.mutable_program();
  const absl::Status status = ApplyOrdering(linear_solver_ordering, program);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(UserStates(program->parameter_blocks()), ElementsAre(&x, &y));
}

TEST(ReorderProgram, ApplyOrderingLeavesProgramUnchangedOnError) {
  ProblemImpl problem;
  double x[2] = {};
  double y[3] = {};
  double stray = 0.0;
  problem.AddParameterBlock(x, 2);
  problem.AddParameterBlock(y, 3);

  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(x, 1);
  linear_solver_ordering.AddElementToGroup(&stray, 0);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();
  const absl::Status status = ApplyOrdering(linear_solver_ordering, program);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_THAT(UserStates(program->parameter_blocks()), ElementsAre(x, y));
  EXPECT_EQ(program->parameter_blocks()[0]->index(), 0);
  EXPECT_EQ(program->parameter_blocks()[0]->state_offset(), 0);
  EXPECT_EQ(program->parameter_blocks()[0]->delta_offset(), 0);
  EXPECT_EQ(program->parameter_blocks()[1]->index(), 1);
  EXPECT_EQ(program->parameter_blocks()[1]->state_offset(), 2);
  EXPECT_EQ(program->parameter_blocks()[1]->delta_offset(), 2);
}

TEST(ReorderProgram, ApplyOrderingNormal) {
  ProblemImpl problem;
  double x[2] = {};
  double y[3] = {};
  double z[4] = {};

  problem.AddParameterBlock(x, 2);
  problem.AddParameterBlock(y, 3);
  problem.AddParameterBlock(z, 4);

  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(x, 0);
  linear_solver_ordering.AddElementToGroup(y, 2);
  linear_solver_ordering.AddElementToGroup(z, 1);

  Program* program = problem.mutable_program();

  const absl::Status status = ApplyOrdering(linear_solver_ordering, program);
  ASSERT_TRUE(status.ok()) << status;
  EXPECT_THAT(UserStates(program->parameter_blocks()), ElementsAre(x, z, y));
  const std::vector<int> expected_offsets = {0, 2, 6};
  for (int i = 0; i < program->NumParameterBlocks(); ++i) {
    EXPECT_EQ(program->parameter_blocks()[i]->index(), i);
    EXPECT_EQ(program->parameter_blocks()[i]->state_offset(),
              expected_offsets[i]);
    EXPECT_EQ(program->parameter_blocks()[i]->delta_offset(),
              expected_offsets[i]);
  }
}

TEST(ReorderProgram, ApplyOrderingEmptyProgram) {
  ProblemImpl problem;
  ParameterBlockOrdering ordering;
  Program* program = problem.mutable_program();
  const absl::Status status = ApplyOrdering(ordering, program);
  EXPECT_TRUE(status.ok()) << status;
  EXPECT_TRUE(program->parameter_blocks().empty());
}

// Test that ApplyOrdering preserves the original program order within each
// group. This is essential for deterministic behavior - without preserving
// the original order, the ordering would depend on pointer addresses which
// can vary between runs due to ASLR or different memory allocation patterns.
TEST(ReorderProgram, ApplyOrderingPreservesOrderWithinGroups) {
  // Use heap-allocated parameter blocks to ensure pointer addresses are
  // not in any predictable order (simulating what happens in real usage).
  std::vector<std::unique_ptr<double[]>> params;
  std::vector<double*> param_ptrs;
  const int kNumParams = 10;

  for (int i = 0; i < kNumParams; ++i) {
    params.push_back(std::make_unique<double[]>(3));
    param_ptrs.push_back(params.back().get());
  }

  // Shuffle the parameter pointers to generate non-deterministic addresses
  // in case the allocator happens to return addresses in a specific order.
  // We add them to the problem in a specific order, which
  // should be preserved within each group after ApplyOrdering.
  std::mt19937 rng(42);  // Fixed seed for reproducibility
  absl::c_shuffle(param_ptrs, rng);

  ProblemImpl problem;

  // Add parameter blocks in the order of their index (0, 1, 2, ..., 9)
  // but use the original param_ptrs which may have any address ordering.
  for (int i = 0; i < kNumParams; ++i) {
    problem.AddParameterBlock(param_ptrs[i], 3);
  }

  // Assign parameters to groups:
  // Group 0: params 0, 2, 4, 6, 8 (evens)
  // Group 1: params 1, 3, 5, 7, 9 (odds)
  ParameterBlockOrdering linear_solver_ordering;
  for (int i = 0; i < kNumParams; ++i) {
    linear_solver_ordering.AddElementToGroup(param_ptrs[i], i % 2);
  }

  Program* program = problem.mutable_program();

  const absl::Status status = ApplyOrdering(linear_solver_ordering, program);
  ASSERT_TRUE(status.ok()) << status;

  // Group 0 elements (evens) come first and group 1 elements (odds) come
  // second. Both maintain their original relative order.
  EXPECT_THAT(UserStates(program->parameter_blocks()),
              ElementsAre(param_ptrs[0],
                          param_ptrs[2],
                          param_ptrs[4],
                          param_ptrs[6],
                          param_ptrs[8],
                          param_ptrs[1],
                          param_ptrs[3],
                          param_ptrs[5],
                          param_ptrs[7],
                          param_ptrs[9]));
}

namespace {

struct ParameterBlockMeta {
  int index;
  int state_offset;
  int delta_offset;

  bool operator==(const ParameterBlockMeta& other) const {
    return index == other.index && state_offset == other.state_offset &&
           delta_offset == other.delta_offset;
  }
};

struct ProgramSnapshot {
  std::vector<ParameterBlock*> parameter_blocks;
  std::vector<ResidualBlock*> residual_blocks;
  std::vector<ParameterBlockMeta> param_meta;
};

ProgramSnapshot SnapshotProgram(const Program& program) {
  ProgramSnapshot snapshot;
  snapshot.parameter_blocks = program.parameter_blocks();
  snapshot.residual_blocks = program.residual_blocks();
  snapshot.param_meta.reserve(snapshot.parameter_blocks.size());
  for (const ParameterBlock* pb : snapshot.parameter_blocks) {
    snapshot.param_meta.push_back(
        ParameterBlockMeta{/*index=*/pb->index(),
                           /*state_offset=*/pb->state_offset(),
                           /*delta_offset=*/pb->delta_offset()});
  }
  return snapshot;
}

void ExpectProgramUnchanged(const Program& program,
                            const ProgramSnapshot& before) {
  EXPECT_EQ(program.parameter_blocks(), before.parameter_blocks);
  EXPECT_EQ(program.residual_blocks(), before.residual_blocks);
  ASSERT_EQ(program.parameter_blocks().size(), before.param_meta.size());
  for (int i = 0; i < program.NumParameterBlocks(); ++i) {
    const ParameterBlock* pb = program.parameter_blocks()[i];
    EXPECT_EQ(pb->index(), before.param_meta[i].index);
    EXPECT_EQ(pb->state_offset(), before.param_meta[i].state_offset);
    EXPECT_EQ(pb->delta_offset(), before.param_meta[i].delta_offset);
  }
}

void ExpectValidProgramOffsetsAndIndices(const Program& program) {
  int expected_state_offset = 0;
  int expected_delta_offset = 0;
  for (int i = 0; i < program.NumParameterBlocks(); ++i) {
    const ParameterBlock* pb = program.parameter_blocks()[i];
    EXPECT_EQ(pb->index(), i);
    EXPECT_EQ(pb->state_offset(), expected_state_offset);
    EXPECT_EQ(pb->delta_offset(), expected_delta_offset);
    expected_state_offset += pb->Size();
    expected_delta_offset += pb->TangentSize();
  }
}

int PositionOf(const Program& program, const double* user_state) {
  for (int i = 0; i < program.NumParameterBlocks(); ++i) {
    if (program.parameter_blocks()[i]->user_state() == user_state) {
      return i;
    }
  }
  return -1;
}

// On a star graph (one center connected to k >= 3 leaves), eliminating the
// center while m leaves remain creates m*(m-1)/2 fill-in edges. An ordering
// achieves zero fill-in if and only if at most one leaf is eliminated after
// the center (the last remaining leaf and center form a 2-clique).
void ExpectZeroFillInStarOrdering(const Program& program,
                                  const double* center,
                                  absl::Span<const double* const> leaves) {
  const int center_pos = PositionOf(program, center);
  ASSERT_GE(center_pos, 0);
  int leaves_after_center = 0;
  for (const double* leaf : leaves) {
    const int leaf_pos = PositionOf(program, leaf);
    ASSERT_GE(leaf_pos, 0);
    if (leaf_pos > center_pos) {
      ++leaves_after_center;
    }
  }
  EXPECT_LE(leaves_after_center, 1)
      << "Eliminating star center while " << leaves_after_center
      << " leaves remain causes fill-in.";
}

void ExpectGroupOrderRespected(const Program& program,
                               const ParameterBlockOrdering& ordering) {
  int prev_group = -1;
  for (const ParameterBlock* pb : program.parameter_blocks()) {
    const int group = ordering.GroupId(const_cast<double*>(pb->user_state()));
    EXPECT_GE(group, 0);
    EXPECT_GE(group, prev_group);
    prev_group = group;
  }
}

void ExpectFirstGroupIsIndependentSet(const Program& program,
                                      const ParameterBlockOrdering& ordering) {
  ASSERT_GT(ordering.NumGroups(), 0);
  const int first_group_id = ordering.MinNonZeroGroup();
  const std::set<double*>& first_group =
      ordering.group_to_elements().at(first_group_id);
  EXPECT_TRUE(program.IsParameterBlockSetIndependent(first_group));
  ASSERT_GE(program.parameter_blocks().size(), first_group.size());

  std::vector<const double*> expected_first(first_group.begin(),
                                            first_group.end());
  const std::vector<const double*> actual_states =
      UserStates(program.parameter_blocks());
  EXPECT_THAT(absl::MakeConstSpan(actual_states).subspan(0, first_group.size()),
              UnorderedElementsAreArray(expected_first));
}

void ExpectFirstGroupIsMaximalIndependentSet(
    const Program& program, const ParameterBlockOrdering& ordering) {
  ASSERT_NO_FATAL_FAILURE(ExpectFirstGroupIsIndependentSet(program, ordering));
  EXPECT_EQ(ordering.NumElements(), program.NumParameterBlocks());

  const int first_group_id = ordering.MinNonZeroGroup();
  const std::set<double*>& first_group =
      ordering.group_to_elements().at(first_group_id);

  absl::flat_hash_set<const double*> in_program;
  for (const ParameterBlock* pb : program.parameter_blocks()) {
    in_program.insert(pb->user_state());
  }

  // Every parameter block outside the first group must share at least one
  // residual block with a parameter block inside the first group.
  absl::flat_hash_set<const double*> neighbors_of_first_group;
  for (const ResidualBlock* rb : program.residual_blocks()) {
    bool touches_first_group = false;
    for (int i = 0; i < rb->NumParameterBlocks(); ++i) {
      double* state = rb->parameter_blocks()[i]->mutable_user_state();
      if (first_group.count(state) > 0) {
        touches_first_group = true;
        break;
      }
    }
    if (touches_first_group) {
      for (int i = 0; i < rb->NumParameterBlocks(); ++i) {
        const double* state = rb->parameter_blocks()[i]->user_state();
        if (in_program.contains(state)) {
          neighbors_of_first_group.insert(state);
        }
      }
    }
  }

  for (const ParameterBlock* pb : program.parameter_blocks()) {
    double* state = const_cast<double*>(pb->user_state());
    if (first_group.count(state) == 0) {
      EXPECT_TRUE(neighbors_of_first_group.contains(state))
          << "First group is not maximal: parameter block at " << state
          << " is independent of the first group.";
    }
  }
}

void ExpectSchurResidualOrdering(
    const Program& program,
    const int first_group_size,
    const std::vector<ResidualBlock*>& original_residuals) {
  EXPECT_THAT(program.residual_blocks(),
              UnorderedElementsAreArray(original_residuals));

  absl::flat_hash_map<const ResidualBlock*, int> original_pos;
  for (int i = 0; i < static_cast<int>(original_residuals.size()); ++i) {
    original_pos[original_residuals[i]] = i;
  }

  int prev_bucket = -1;
  int prev_orig_pos = -1;
  for (const ResidualBlock* rb : program.residual_blocks()) {
    int bucket = first_group_size;
    for (int i = 0; i < rb->NumParameterBlocks(); ++i) {
      const int idx = rb->parameter_blocks()[i]->index();
      if (idx >= 0 && idx < first_group_size) {
        bucket = std::min(bucket, idx);
      }
    }
    EXPECT_GE(bucket, prev_bucket)
        << "Residual blocks not monotonically ordered by first-group index.";
    if (bucket == prev_bucket) {
      EXPECT_GT(original_pos.at(rb), prev_orig_pos)
          << "Relative residual order within bucket " << bucket
          << " was not preserved.";
    }
    prev_bucket = bucket;
    prev_orig_pos = original_pos.at(rb);
  }
}

void ExpectSubsetPartition(
    const Program& program,
    const std::unordered_set<ResidualBlockId>& bottom,
    const int start_row_block,
    const std::vector<ResidualBlock*>& original_residuals) {
  int num_matching = 0;
  for (ResidualBlock* rb : original_residuals) {
    if (bottom.count(rb) > 0) {
      ++num_matching;
    }
  }
  const int expected_start =
      static_cast<int>(original_residuals.size()) - num_matching;
  ASSERT_EQ(start_row_block, expected_start);
  EXPECT_THAT(program.residual_blocks(),
              UnorderedElementsAreArray(original_residuals));
  for (int i = 0; i < start_row_block; ++i) {
    EXPECT_EQ(bottom.count(program.residual_blocks()[i]), 0)
        << "Subset residual found before start_row_block at index " << i;
  }
  for (int i = start_row_block; i < program.NumResidualBlocks(); ++i) {
    EXPECT_EQ(bottom.count(program.residual_blocks()[i]), 1)
        << "Non-subset residual found at or after start_row_block at index "
        << i;
  }
}

std::vector<SparseLinearAlgebraLibraryType> AllFillReducingLibraries() {
  std::vector<SparseLinearAlgebraLibraryType> libraries;
#ifndef CERES_NO_SUITESPARSE
  libraries.push_back(SUITE_SPARSE);
#endif  // CERES_NO_SUITESPARSE
#ifdef CERES_USE_EIGEN_SPARSE
  libraries.push_back(EIGEN_SPARSE);
#endif  // CERES_USE_EIGEN_SPARSE
#ifndef CERES_NO_MKL
  libraries.push_back(MKL_SPARSE);
#endif  // CERES_NO_MKL
  return libraries;
}

bool IsLibraryOrderingSupported(const SparseLinearAlgebraLibraryType library,
                                const OrderingType ordering_type) {
#ifdef CERES_NO_SUITESPARSE
  if (library == SUITE_SPARSE) {
    return false;
  }
#endif  // CERES_NO_SUITESPARSE
#ifdef CERES_NO_CHOLMOD_PARTITION
  if (library == SUITE_SPARSE && ordering_type == OrderingType::NESDIS) {
    return false;
  }
#endif  // CERES_NO_CHOLMOD_PARTITION
#ifndef CERES_USE_EIGEN_SPARSE
  if (library == EIGEN_SPARSE) {
    return false;
  }
#endif  // CERES_USE_EIGEN_SPARSE
#ifdef CERES_NO_EIGEN_METIS
  if (library == EIGEN_SPARSE && ordering_type == OrderingType::NESDIS) {
    return false;
  }
#endif  // CERES_NO_EIGEN_METIS
#ifdef CERES_NO_MKL
  if (library == MKL_SPARSE) {
    return false;
  }
#endif  // CERES_NO_MKL
  return library == SUITE_SPARSE || library == EIGEN_SPARSE ||
         library == MKL_SPARSE;
}

using LibraryAndOrderingType =
    std::tuple<SparseLinearAlgebraLibraryType, OrderingType>;

std::string LibraryAndOrderingTypeToString(
    const ::testing::TestParamInfo<LibraryAndOrderingType>& info) {
  const char* ordering_name =
      std::get<1>(info.param) == OrderingType::AMD ? "AMD" : "NESDIS";
  return std::string(
             SparseLinearAlgebraLibraryTypeToString(std::get<0>(info.param))) +
         "_" + ordering_name;
}

}  // namespace

// ============================================================================
// SPARSE_NORMAL_CHOLESKY tests
// ============================================================================

class SparseNormalCholeskyOrderingTest
    : public ::testing::TestWithParam<LibraryAndOrderingType> {
 protected:
  void SetUp() override {
    const auto [library, ordering_type] = GetParam();
    if (!IsLibraryOrderingSupported(library, ordering_type)) {
      GTEST_SKIP() << "Library/ordering combination not compiled in.";
    }
  }
};

// Eliminating the center of a star first fills in the whole matrix, whereas
// eliminating it last causes no fill-in. The center sits in the middle of the
// program so that neither the identity nor its reversal moves it last.
TEST_P(SparseNormalCholeskyOrderingTest,
       EliminatesStarCenterLastWithSingleGroupOrdering) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kNumParameterBlocks = 5;
  constexpr int kCenter = 2;
  ProblemImpl problem;
  double parameters[kNumParameterBlocks] = {};
  for (double& parameter : parameters) {
    problem.AddParameterBlock(&parameter, 1);
  }
  ParameterBlockOrdering ordering;
  for (int i = 0; i < kNumParameterBlocks; ++i) {
    ordering.AddElementToGroup(&parameters[i], 0);
    if (i != kCenter) {
      problem.AddResidualBlock(new BinaryCostFunction(),
                               nullptr,
                               &parameters[kCenter],
                               &parameters[i]);
    }
  }

  Program* program = problem.mutable_program();
  const std::vector<ParameterBlock*> original_params =
      program->parameter_blocks();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();

  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_NORMAL_CHOLESKY, library, ordering_type);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  EXPECT_THAT(program->parameter_blocks(),
              UnorderedElementsAreArray(original_params));
  EXPECT_EQ(program->residual_blocks(), original_residuals);
  std::vector<const double*> leaves;
  for (int i = 0; i < kNumParameterBlocks; ++i) {
    if (i != kCenter) {
      leaves.push_back(&parameters[i]);
    }
  }
  ExpectZeroFillInStarOrdering(*program, &parameters[kCenter], leaves);
  ExpectValidProgramOffsetsAndIndices(*program);
}

TEST_P(SparseNormalCholeskyOrderingTest,
       EliminatesStarCenterLastWithNullOrdering) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kNumParameterBlocks = 5;
  constexpr int kCenter = 2;
  ProblemImpl problem;
  double parameters[kNumParameterBlocks] = {};
  for (double& parameter : parameters) {
    problem.AddParameterBlock(&parameter, 1);
  }
  for (int i = 0; i < kNumParameterBlocks; ++i) {
    if (i != kCenter) {
      problem.AddResidualBlock(new BinaryCostFunction(),
                               nullptr,
                               &parameters[kCenter],
                               &parameters[i]);
    }
  }

  Program* program = problem.mutable_program();
  const std::vector<ParameterBlock*> original_params =
      program->parameter_blocks();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();

  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_NORMAL_CHOLESKY, library, ordering_type);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, nullptr, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  EXPECT_THAT(program->parameter_blocks(),
              UnorderedElementsAreArray(original_params));
  EXPECT_EQ(program->residual_blocks(), original_residuals);
  std::vector<const double*> leaves;
  for (int i = 0; i < kNumParameterBlocks; ++i) {
    if (i != kCenter) {
      leaves.push_back(&parameters[i]);
    }
  }
  ExpectZeroFillInStarOrdering(*program, &parameters[kCenter], leaves);
  ExpectValidProgramOffsetsAndIndices(*program);
}

TEST_P(SparseNormalCholeskyOrderingTest,
       SkipsOrderingWhenNaturalOrDynamicSparsity) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kNumParameterBlocks = 5;
  constexpr int kCenter = 2;

  for (const bool dynamic_sparsity : {false, true}) {
    const OrderingType requested_ordering =
        dynamic_sparsity ? ordering_type : OrderingType::NATURAL;
    ProblemImpl problem;
    double parameters[kNumParameterBlocks] = {};
    for (double& parameter : parameters) {
      problem.AddParameterBlock(&parameter, 1);
    }
    ParameterBlockOrdering ordering;
    for (int i = 0; i < kNumParameterBlocks; ++i) {
      ordering.AddElementToGroup(&parameters[i], 0);
      if (i != kCenter) {
        problem.AddResidualBlock(new BinaryCostFunction(),
                                 nullptr,
                                 &parameters[kCenter],
                                 &parameters[i]);
      }
    }

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();
    const ProgramSnapshot before = SnapshotProgram(*program);

    ReorderProgramOptions options = MakeReorderProgramOptions(
        SPARSE_NORMAL_CHOLESKY, library, requested_ordering);
    options.dynamic_sparsity = dynamic_sparsity;
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, requested_ordering);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    ExpectProgramUnchanged(*program, before);
  }
}

TEST_P(SparseNormalCholeskyOrderingTest,
       HandlesIsolatedParameterBlockAlongsideStar) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kNumStarNodes = 5;
  constexpr int kCenter = 2;
  ProblemImpl problem;
  double star[kNumStarNodes] = {};
  double isolated = 0.0;
  for (double& p : star) {
    problem.AddParameterBlock(&p, 1);
  }
  problem.AddParameterBlock(&isolated, 1);
  for (int i = 0; i < kNumStarNodes; ++i) {
    if (i != kCenter) {
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &star[kCenter], &star[i]);
    }
  }

  Program* program = problem.mutable_program();
  const std::vector<ParameterBlock*> original_params =
      program->parameter_blocks();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();

  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_NORMAL_CHOLESKY, library, ordering_type);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, nullptr, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  EXPECT_THAT(program->parameter_blocks(),
              UnorderedElementsAreArray(original_params));
  EXPECT_EQ(program->residual_blocks(), original_residuals);
  ExpectValidProgramOffsetsAndIndices(*program);

  std::vector<const double*> leaves;
  for (int i = 0; i < kNumStarNodes; ++i) {
    if (i != kCenter) {
      leaves.push_back(&star[i]);
    }
  }
  ExpectZeroFillInStarOrdering(*program, &star[kCenter], leaves);
}

INSTANTIATE_TEST_SUITE_P(
    AllLibraries,
    SparseNormalCholeskyOrderingTest,
    ::testing::Combine(::testing::ValuesIn(AllFillReducingLibraries()),
                       ::testing::Values(OrderingType::AMD,
                                         OrderingType::NESDIS)),
    LibraryAndOrderingTypeToString);

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SparseNormalCholeskyOrderingTest);

#ifndef CERES_NO_SUITESPARSE
// With SUITE_SPARSE + AMD, CAMD must obey elimination group constraints
// (contiguous, gapped, non-zero start, and large group IDs) even when
// unconstrained AMD would eliminate the star center last.
TEST(SparseNormalCholeskySuiteSparseTest,
     AmdRespectsGroupConstraintsAcrossGroupLayouts) {
  struct GroupSpec {
    int first_group;
    int second_group;
    int third_group;
  };
  for (const GroupSpec spec : {GroupSpec{0, 1, 2},
                               GroupSpec{0, 2, 5},
                               GroupSpec{2, 4, 9},
                               GroupSpec{100, 5000, 50000}}) {
    ProblemImpl problem;
    double leaves[4] = {};
    double center = 0.0;
    double extra = 0.0;

    // Place center in the middle of the leaves so neither identity nor
    // reversal puts it in group order.
    problem.AddParameterBlock(&leaves[0], 1);
    problem.AddParameterBlock(&leaves[1], 1);
    problem.AddParameterBlock(&center, 1);
    problem.AddParameterBlock(&leaves[2], 1);
    problem.AddParameterBlock(&leaves[3], 1);
    problem.AddParameterBlock(&extra, 1);

    for (double& leaf : leaves) {
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &center, &leaf);
    }
    problem.AddResidualBlock(
        new BinaryCostFunction(), nullptr, &center, &extra);

    ParameterBlockOrdering ordering;
    ordering.AddElementToGroup(&center, spec.first_group);
    ordering.AddElementToGroup(&leaves[0], spec.second_group);
    ordering.AddElementToGroup(&leaves[1], spec.second_group);
    ordering.AddElementToGroup(&leaves[2], spec.third_group);
    ordering.AddElementToGroup(&leaves[3], spec.third_group);
    ordering.AddElementToGroup(&extra, spec.third_group);

    Program* program = problem.mutable_program();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();
    const ReorderProgramOptions options = MakeReorderProgramOptions(
        SPARSE_NORMAL_CHOLESKY, SUITE_SPARSE, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    EXPECT_EQ(program->residual_blocks(), original_residuals);
    ExpectGroupOrderRespected(*program, ordering);
    EXPECT_EQ(program->parameter_blocks()[0]->user_state(), &center);
    ExpectValidProgramOffsetsAndIndices(*program);
  }
}

// SUITE_SPARSE + AMD should both respect group boundaries AND reduce fill-in
// within each constrained group.
TEST(SparseNormalCholeskySuiteSparseTest,
     AmdReducesFillInWithinEachConstrainedGroup) {
  ProblemImpl problem;
  double group_a[5] = {};
  double group_b[5] = {};
  constexpr int kCenter = 2;

  // Interleave group_a and group_b blocks in input order, with each star's
  // center in the middle of its group.
  for (int i = 0; i < 5; ++i) {
    problem.AddParameterBlock(&group_b[i], 1);
    problem.AddParameterBlock(&group_a[i], 1);
  }

  ParameterBlockOrdering ordering;
  for (int i = 0; i < 5; ++i) {
    ordering.AddElementToGroup(&group_a[i], 2);
    ordering.AddElementToGroup(&group_b[i], 7);
    if (i != kCenter) {
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &group_a[kCenter], &group_a[i]);
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &group_b[kCenter], &group_b[i]);
    }
  }

  Program* program = problem.mutable_program();
  const ReorderProgramOptions options = MakeReorderProgramOptions(
      SPARSE_NORMAL_CHOLESKY, SUITE_SPARSE, OrderingType::AMD);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  ExpectGroupOrderRespected(*program, ordering);
  ExpectValidProgramOffsetsAndIndices(*program);

  // Within group 2 (indices 0..4), star A's center must come last.
  EXPECT_EQ(program->parameter_blocks()[4]->user_state(), &group_a[kCenter]);
  // Within group 7 (indices 5..9), star B's center must come last.
  EXPECT_EQ(program->parameter_blocks()[9]->user_state(), &group_b[kCenter]);
}

#ifndef CERES_NO_CHOLMOD_PARTITION
// Per reorder_program.h, elimination groups constrain ordering only for
// SUITE_SPARSE with AMD, not NESDIS. Putting the star center in group 0 and
// all 4 leaves in group 1 would force 4 leaves after the center if constrained,
// whereas unconstrained NESDIS achieves zero fill-in (<= 1 leaf after center).
TEST(SparseNormalCholeskySuiteSparseTest,
     NesdisIgnoresMultiGroupConstraintsAndAchievesZeroFillIn) {
  ProblemImpl problem;
  double params[5] = {};
  constexpr int kCenter = 2;
  for (double& p : params) {
    problem.AddParameterBlock(&p, 1);
  }
  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&params[kCenter], 0);
  std::vector<const double*> leaves;
  for (int i = 0; i < 5; ++i) {
    if (i != kCenter) {
      ordering.AddElementToGroup(&params[i], 1);
      leaves.push_back(&params[i]);
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &params[kCenter], &params[i]);
    }
  }

  Program* program = problem.mutable_program();
  const ReorderProgramOptions options = MakeReorderProgramOptions(
      SPARSE_NORMAL_CHOLESKY, SUITE_SPARSE, OrderingType::NESDIS);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  ExpectZeroFillInStarOrdering(*program, &params[kCenter], leaves);
  ExpectValidProgramOffsetsAndIndices(*program);
}

TEST(SparseNormalCholeskySuiteSparseTest,
     NesdisAchievesZeroFillInOnStarsAcrossSizes) {
  for (const int num_nodes : {5, 10, 25}) {
    const int center = num_nodes / 2;
    ProblemImpl problem;
    std::vector<double> params(num_nodes, 0.0);
    std::vector<const double*> leaves;
    for (int i = 0; i < num_nodes; ++i) {
      problem.AddParameterBlock(&params[i], 1);
    }
    for (int i = 0; i < num_nodes; ++i) {
      if (i != center) {
        leaves.push_back(&params[i]);
        problem.AddResidualBlock(
            new BinaryCostFunction(), nullptr, &params[center], &params[i]);
      }
    }

    Program* program = problem.mutable_program();
    const ReorderProgramOptions options = MakeReorderProgramOptions(
        SPARSE_NORMAL_CHOLESKY, SUITE_SPARSE, OrderingType::NESDIS);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, nullptr, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    ExpectZeroFillInStarOrdering(*program, &params[center], leaves);
    ExpectValidProgramOffsetsAndIndices(*program);
  }
}
#endif  // CERES_NO_CHOLMOD_PARTITION
#endif  // CERES_NO_SUITESPARSE

TEST(SparseNormalCholeskyTest, DeferredLibrariesLeaveProgramUnchanged) {
  for (const SparseLinearAlgebraLibraryType library :
       {ACCELERATE_SPARSE, CUDA_SPARSE, NO_SPARSE}) {
    for (const OrderingType ordering_type :
         {OrderingType::NATURAL, OrderingType::AMD, OrderingType::NESDIS}) {
      for (const bool pass_ordering : {false, true}) {
        ProblemImpl problem;
        double params[5] = {};
        constexpr int kCenter = 2;
        for (double& p : params) {
          problem.AddParameterBlock(&p, 1);
        }
        ParameterBlockOrdering ordering;
        for (int i = 0; i < 5; ++i) {
          ordering.AddElementToGroup(&params[i], i % 2);
          if (i != kCenter) {
            problem.AddResidualBlock(new BinaryCostFunction(),
                                     nullptr,
                                     &params[kCenter],
                                     &params[i]);
          }
        }
        Program* program = problem.mutable_program();
        program->SetParameterOffsetsAndIndex();
        const ProgramSnapshot before = SnapshotProgram(*program);

        const ReorderProgramOptions options = MakeReorderProgramOptions(
            SPARSE_NORMAL_CHOLESKY, library, ordering_type);
        const absl::StatusOr<ReorderProgramResult> result = ReorderProgram(
            options, pass_ordering ? &ordering : nullptr, program);
        ASSERT_TRUE(result.ok()) << result.status();
        EXPECT_EQ(result->linear_solver_ordering_type, ordering_type);
        EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
        ExpectProgramUnchanged(*program, before);
      }
    }
  }
}

// ============================================================================
// Schur solver tests (SPARSE_SCHUR, DENSE_SCHUR, ITERATIVE_SCHUR)
// ============================================================================

// A bundle adjustment problem, whose points SPARSE_SCHUR eliminates.
class SchurOrderingTest
    : public ::testing::TestWithParam<LibraryAndOrderingType> {
 protected:
  static constexpr int kNumCameras = 4;

  void SetUp() override {
    const auto [library, ordering_type] = GetParam();
    if (!IsLibraryOrderingSupported(library, ordering_type)) {
      GTEST_SKIP() << "Library/ordering combination not compiled in.";
    }
    // Add cameras before points so ReorderProgram must actually move points
    // (group 0) ahead of cameras (group 1).
    for (double& camera : cameras_) {
      problem_.AddParameterBlock(&camera, 1);
      ordering_.AddElementToGroup(&camera, 1);
    }
  }

  // Adds a point observed by the given cameras.
  void AddPoint(const std::vector<int>& observed_cameras) {
    double& point = points_.emplace_back(0.0);
    problem_.AddParameterBlock(&point, 1);
    ordering_.AddElementToGroup(&point, 0);
    for (const int camera : observed_cameras) {
      problem_.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &point, &cameras_[camera]);
    }
  }

  // Adds a residual block that depends on two cameras but no point.
  void CoupleCameras(const int first, const int second) {
    problem_.AddResidualBlock(
        new BinaryCostFunction(), nullptr, &cameras_[first], &cameras_[second]);
  }

  void Reorder() {
    const auto [library, ordering_type] = GetParam();
    Program* program = problem_.mutable_program();
    const std::vector<ParameterBlock*> original_params =
        program->parameter_blocks();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();

    const ReorderProgramOptions options =
        MakeReorderProgramOptions(SPARSE_SCHUR, library, ordering_type);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering_, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    EXPECT_THAT(program->parameter_blocks(),
                UnorderedElementsAreArray(original_params));
    ExpectValidProgramOffsetsAndIndices(*program);
    ExpectFirstGroupIsIndependentSet(*program, ordering_);
    const int first_group_size =
        ordering_.GroupSize(ordering_.MinNonZeroGroup());
    ExpectSchurResidualOrdering(*program, first_group_size, original_residuals);
  }

  const std::vector<ParameterBlock*>& parameter_blocks() const {
    return problem_.program().parameter_blocks();
  }

  ProblemImpl problem_;
  double cameras_[kNumCameras] = {};
  // A deque keeps the addresses of the points stable as points are added.
  std::deque<double> points_;
  ParameterBlockOrdering ordering_;
};

// Camera 1 shares a point with every other camera. Only the E'F part of the
// Schur complement couples it with them, which makes it the center of a star
// that must be eliminated last.
TEST_P(SchurOrderingTest, EliminatesCameraSharingPointsWithAllCamerasLast) {
  constexpr int kCenter = 1;
  for (int camera = 0; camera < kNumCameras; ++camera) {
    if (camera != kCenter) {
      AddPoint({kCenter, camera});
    }
  }
  ASSERT_NO_FATAL_FAILURE(Reorder());
  EXPECT_EQ(parameter_blocks().back()->user_state(), &cameras_[kCenter]);
}

// Here, only the F'F part of the Schur complement couples camera 1 with the
// other cameras.
TEST_P(SchurOrderingTest, EliminatesCameraCoupledWithAllCamerasLast) {
  constexpr int kCenter = 1;
  for (int camera = 0; camera < kNumCameras; ++camera) {
    AddPoint({camera});
    if (camera != kCenter) {
      CoupleCameras(kCenter, camera);
    }
  }
  ASSERT_NO_FATAL_FAILURE(Reorder());
  EXPECT_EQ(parameter_blocks().back()->user_state(), &cameras_[kCenter]);
}

// Camera 1 shares one residual block and one point with every other camera.
// Both parts of the Schur complement then contribute a count of 1 to its
// coupling with each camera, which F'F - F'EE'F would cancel, while the
// coupling still belongs to the sparsity pattern.
TEST_P(SchurOrderingTest, KeepsCouplingWhoseCountsCancel) {
  constexpr int kCenter = 1;
  for (int camera = 0; camera < kNumCameras; ++camera) {
    if (camera != kCenter) {
      AddPoint({kCenter, camera});
      CoupleCameras(kCenter, camera);
    }
  }
  ASSERT_NO_FATAL_FAILURE(Reorder());
  EXPECT_EQ(parameter_blocks().back()->user_state(), &cameras_[kCenter]);
}

// Non-zero, non-contiguous group IDs (e.g. points in group 3, cameras in
// group 7) should behave identically to groups 0 and 1.
TEST_P(SchurOrderingTest, NonZeroNonContiguousGroupIds) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kCenter = 1;
  ProblemImpl problem;
  double cameras[kNumCameras] = {};
  double points[kNumCameras - 1] = {};
  ParameterBlockOrdering ordering;
  for (double& c : cameras) {
    problem.AddParameterBlock(&c, 1);
    ordering.AddElementToGroup(&c, 7);
  }
  // Trailing f-only unary residual before point residuals to exercise
  // bucketing without introducing non-star camera coupling.
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &cameras[0]);
  int p_idx = 0;
  for (int camera = 0; camera < kNumCameras; ++camera) {
    if (camera != kCenter) {
      problem.AddParameterBlock(&points[p_idx], 1);
      ordering.AddElementToGroup(&points[p_idx], 3);
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &points[p_idx], &cameras[kCenter]);
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &points[p_idx], &cameras[camera]);
      ++p_idx;
    }
  }

  Program* program = problem.mutable_program();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();
  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_SCHUR, library, ordering_type);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  EXPECT_EQ(program->parameter_blocks().back()->user_state(),
            &cameras[kCenter]);
  ExpectValidProgramOffsetsAndIndices(*program);
  ExpectFirstGroupIsIndependentSet(*program, ordering);
  ExpectSchurResidualOrdering(*program, kNumCameras - 1, original_residuals);
}

// Repeated observations of the same (point, camera) pair must collapse to a
// single incidence entry without changing the Schur complement sparsity pattern
// or risking signed integer overflow.
TEST_P(SchurOrderingTest, DeduplicatesRepeatedObservations) {
  constexpr int kCenter = 1;
  for (int camera = 0; camera < kNumCameras; ++camera) {
    if (camera != kCenter) {
      std::vector<int> repeated_cameras;
      for (int rep = 0; rep < 20; ++rep) {
        repeated_cameras.push_back(kCenter);
        repeated_cameras.push_back(camera);
      }
      AddPoint(repeated_cameras);
    }
  }
  ASSERT_NO_FATAL_FAILURE(Reorder());
  EXPECT_EQ(parameter_blocks().back()->user_state(), &cameras_[kCenter]);
}

// Every camera observes the same point, producing a dense Schur complement.
TEST_P(SchurOrderingTest, HandlesDenseSchurComplement) {
  AddPoint({0, 1, 2, 3});
  ASSERT_NO_FATAL_FAILURE(Reorder());
  EXPECT_EQ(parameter_blocks().size(), kNumCameras + 1);
  EXPECT_EQ(parameter_blocks().front()->user_state(), &points_.front());
}

// There is nothing to order in the Schur complement if every parameter block
// is eliminated (0 f-blocks).
TEST_P(SchurOrderingTest, AcceptsProblemWithoutSchurBlocks) {
  const auto [library, ordering_type] = GetParam();
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);

  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&x, 0);
  ordering.AddElementToGroup(&y, 0);

  Program* program = problem.mutable_program();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();
  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_SCHUR, library, ordering_type);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  EXPECT_THAT(UserStates(program->parameter_blocks()),
              UnorderedElementsAreArray({&x, &y}));
  EXPECT_EQ(ordering.GroupSize(ordering.MinNonZeroGroup()), 2);
  ExpectValidProgramOffsetsAndIndices(*program);
  ExpectSchurResidualOrdering(*program, 2, original_residuals);
}

// Single Schur complement block (1 f-block) boundary case.
TEST_P(SchurOrderingTest, AcceptsSingleSchurBlock) {
  const auto [library, ordering_type] = GetParam();
  ProblemImpl problem;
  double f = 0.0;
  double e1 = 0.0;
  double e2 = 0.0;
  problem.AddParameterBlock(&f, 1);
  problem.AddParameterBlock(&e1, 1);
  problem.AddParameterBlock(&e2, 1);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &f);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e2, &f);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e1, &f);

  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&e1, 0);
  ordering.AddElementToGroup(&e2, 0);
  ordering.AddElementToGroup(&f, 1);

  Program* program = problem.mutable_program();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();
  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_SCHUR, library, ordering_type);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  EXPECT_EQ(program->parameter_blocks().back()->user_state(), &f);
  ExpectValidProgramOffsetsAndIndices(*program);
  ExpectFirstGroupIsIndependentSet(*program, ordering);
  ExpectSchurResidualOrdering(*program, 2, original_residuals);
}

INSTANTIATE_TEST_SUITE_P(
    AllLibraries,
    SchurOrderingTest,
    ::testing::Combine(::testing::ValuesIn(AllFillReducingLibraries()),
                       ::testing::Values(OrderingType::AMD,
                                         OrderingType::NESDIS)),
    LibraryAndOrderingTypeToString);

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SchurOrderingTest);

#ifndef CERES_NO_SUITESPARSE
// With three groups under SUITE_SPARSE AMD, CAMD must respect the relative
// order of the f_block groups even when unconstrained AMD would eliminate the
// star center last to avoid fill-in, AND still order residuals for Schur.
TEST(ReorderProgramForSchurSuiteSparse, ThreeGroupsRespectsGroupConstraints) {
  ProblemImpl problem;
  double points[4] = {};
  double leaves[4] = {};
  double center = 0.0;

  // Place center in the middle of the leaves so neither identity nor reversal
  // puts it first among the f_blocks.
  problem.AddParameterBlock(&leaves[0], 1);
  problem.AddParameterBlock(&leaves[1], 1);
  problem.AddParameterBlock(&center, 1);
  problem.AddParameterBlock(&leaves[2], 1);
  problem.AddParameterBlock(&leaves[3], 1);

  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&center, 5);
  // Add a trailing f-only residual first to test residual bucketing.
  problem.AddResidualBlock(
      new BinaryCostFunction(), nullptr, &center, &leaves[0]);
  for (int i = 0; i < 4; ++i) {
    problem.AddParameterBlock(&points[i], 1);
    ordering.AddElementToGroup(&points[i], 2);
    ordering.AddElementToGroup(&leaves[i], 10);
    problem.AddResidualBlock(
        new TernaryCostFunction(), nullptr, &points[i], &center, &leaves[i]);
  }

  Program* program = problem.mutable_program();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();
  const ReorderProgramOptions options =
      MakeReorderProgramOptions(SPARSE_SCHUR, SUITE_SPARSE, OrderingType::AMD);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);

  const std::vector<const double*> ordered =
      UserStates(program->parameter_blocks());
  ASSERT_EQ(ordered.size(), 9);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(ordering.GroupId(const_cast<double*>(ordered[i])), 2);
  }
  EXPECT_EQ(ordered[4], &center);
  for (int i = 5; i < 9; ++i) {
    EXPECT_EQ(ordering.GroupId(const_cast<double*>(ordered[i])), 10);
  }
  ExpectValidProgramOffsetsAndIndices(*program);
  ExpectSchurResidualOrdering(*program, 4, original_residuals);
}
#endif  // CERES_NO_SUITESPARSE

// Probe 3-group behavior for SPARSE_SCHUR under unconstrained ordering
// libraries/algorithms (EIGEN_SPARSE AMD/NESDIS and SUITE_SPARSE NESDIS):
// the first group (group 2) must stay first, residuals must be ordered by
// first-group index, and per reorder_program.h ("When SUITE_SPARSE is used
// with AMD and parameter_block_ordering is non-null, its elimination groups
// constrain the ordering"), unconstrained f-block ordering eliminates the star
// center last despite being in group 5 < group 10.
TEST(ReorderProgramSchurTest,
     SparseSchurThreeGroupsUnconstrainedOrdersAllSchurColumns) {
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const OrderingType ordering_type :
         {OrderingType::AMD, OrderingType::NESDIS}) {
      if (library == SUITE_SPARSE && ordering_type == OrderingType::AMD) {
        continue;
      }
      if (!IsLibraryOrderingSupported(library, ordering_type)) {
        continue;
      }

      ProblemImpl problem;
      double points[4] = {};
      double leaves[4] = {};
      double center = 0.0;

      problem.AddParameterBlock(&leaves[0], 1);
      problem.AddParameterBlock(&leaves[1], 1);
      problem.AddParameterBlock(&center, 1);
      problem.AddParameterBlock(&leaves[2], 1);
      problem.AddParameterBlock(&leaves[3], 1);

      ParameterBlockOrdering ordering;
      ordering.AddElementToGroup(&center, 5);
      for (int i = 0; i < 4; ++i) {
        problem.AddParameterBlock(&points[i], 1);
        ordering.AddElementToGroup(&points[i], 2);
        ordering.AddElementToGroup(&leaves[i], 10);
        problem.AddResidualBlock(new TernaryCostFunction(),
                                 nullptr,
                                 &points[i],
                                 &center,
                                 &leaves[i]);
      }

      Program* program = problem.mutable_program();
      const std::vector<ResidualBlock*> original_residuals =
          program->residual_blocks();
      const ReorderProgramOptions options =
          MakeReorderProgramOptions(SPARSE_SCHUR, library, ordering_type);
      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, &ordering, program);
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
      ExpectValidProgramOffsetsAndIndices(*program);
      ExpectFirstGroupIsIndependentSet(*program, ordering);
      ExpectSchurResidualOrdering(*program, 4, original_residuals);
      EXPECT_EQ(program->parameter_blocks().back()->user_state(), &center)
          << SparseLinearAlgebraLibraryTypeToString(library) << " / "
          << ordering_type;
    }
  }
}

// ============================================================================
// CGNR with SUBSET preconditioner tests
// ============================================================================

class CgnrSubsetOrderingTest
    : public ::testing::TestWithParam<LibraryAndOrderingType> {
 protected:
  void SetUp() override {
    const auto [library, ordering_type] = GetParam();
    if (!IsLibraryOrderingSupported(library, ordering_type)) {
      GTEST_SKIP() << "Library/ordering combination not compiled in.";
    }
  }
};

// Constructs a graph where the subset residuals form a star centered at p[2]
// with leaves p[0,1,3,4], whereas the non-subset (top) residuals turn
// {p[0], p[1], p[3], p[4]} into a high-degree clique connected to p[5..9]
// without touching p[2].
// - Ordering by SUBSET only: p[2] has degree 4 and leaves have degree 1, so
//   p[2] must be eliminated strictly after all of p[0,1,3,4].
// - Ordering by ALL residuals (wrong): p[2] is a degree-4 simplicial vertex
//   whose neighbors have degree 9, so p[2] would be eliminated before
//   p[0,1,3,4].
TEST_P(CgnrSubsetOrderingTest, OrdersUsingOnlySubsetResiduals) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kNumParams = 10;
  constexpr int kCenter = 2;
  const int leaves[4] = {0, 1, 3, 4};

  ProblemImpl problem;
  double p[kNumParams] = {};
  for (double& param : p) {
    problem.AddParameterBlock(&param, 1);
  }

  std::unordered_set<ResidualBlockId> bottom;
  // Interleave top and subset residuals so partitioning actually moves them.
  for (int i = 0; i < 4; ++i) {
    const int leaf = leaves[i];
    // Subset star edge.
    bottom.insert(problem.AddResidualBlock(
        new BinaryCostFunction(), nullptr, &p[kCenter], &p[leaf]));
    // Top residuals coupling leaves with each other and with p[5..9].
    for (int j = i + 1; j < 4; ++j) {
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &p[leaf], &p[leaves[j]]);
    }
    for (int k = 5; k < kNumParams; ++k) {
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &p[leaf], &p[k]);
    }
  }

  ParameterBlockOrdering ordering;
  for (double& param : p) {
    ordering.AddElementToGroup(&param, 0);
  }

  Program* program = problem.mutable_program();
  const std::vector<ParameterBlock*> original_params =
      program->parameter_blocks();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();

  ReorderProgramOptions options =
      MakeReorderProgramOptions(CGNR, library, ordering_type);
  options.preconditioner_type = SUBSET;
  options.residual_blocks_for_subset_preconditioner = &bottom;

  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  ExpectSubsetPartition(*program,
                        bottom,
                        result->subset_preconditioner_start_row_block,
                        original_residuals);
  EXPECT_THAT(program->parameter_blocks(),
              UnorderedElementsAreArray(original_params));
  ExpectValidProgramOffsetsAndIndices(*program);

  std::vector<const double*> leaf_ptrs;
  for (const int leaf : leaves) {
    leaf_ptrs.push_back(&p[leaf]);
  }
  ExpectZeroFillInStarOrdering(*program, &p[kCenter], leaf_ptrs);
}

TEST_P(CgnrSubsetOrderingTest, AcceptsNullOrdering) {
  const auto [library, ordering_type] = GetParam();
  constexpr int kNumParams = 5;
  constexpr int kCenter = 2;
  ProblemImpl problem;
  double p[kNumParams] = {};
  for (double& param : p) {
    problem.AddParameterBlock(&param, 1);
  }
  std::unordered_set<ResidualBlockId> bottom;
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &p[0]);
  std::vector<const double*> leaf_ptrs;
  for (int i = 0; i < kNumParams; ++i) {
    if (i != kCenter) {
      leaf_ptrs.push_back(&p[i]);
      bottom.insert(problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]));
    }
  }
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &p[4]);

  Program* program = problem.mutable_program();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();

  ReorderProgramOptions options =
      MakeReorderProgramOptions(CGNR, library, ordering_type);
  options.preconditioner_type = SUBSET;
  options.residual_blocks_for_subset_preconditioner = &bottom;

  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, nullptr, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  ExpectSubsetPartition(*program,
                        bottom,
                        result->subset_preconditioner_start_row_block,
                        original_residuals);
  ExpectZeroFillInStarOrdering(*program, &p[kCenter], leaf_ptrs);
  ExpectValidProgramOffsetsAndIndices(*program);
}

TEST_P(CgnrSubsetOrderingTest, EmptyAllAndStraySubsets) {
  const auto [library, ordering_type] = GetParam();

  // Create a stray ResidualBlockId belonging to a separate problem.
  ProblemImpl foreign_problem;
  double foreign_x = 0.0;
  const ResidualBlockId foreign_rb = foreign_problem.AddResidualBlock(
      new UnaryCostFunction(), nullptr, &foreign_x);

  enum class SubsetMode { kEmpty, kOnlyStray, kMixedWithStray, kAll };
  for (const SubsetMode mode : {SubsetMode::kEmpty,
                                SubsetMode::kOnlyStray,
                                SubsetMode::kMixedWithStray,
                                SubsetMode::kAll}) {
    ProblemImpl problem;
    double p[5] = {};
    constexpr int kCenter = 2;
    for (double& param : p) {
      problem.AddParameterBlock(&param, 1);
    }
    std::vector<ResidualBlockId> rbs;
    for (int i = 0; i < 5; ++i) {
      if (i != kCenter) {
        rbs.push_back(problem.AddResidualBlock(
            new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]));
      }
    }

    std::unordered_set<ResidualBlockId> bottom;
    if (mode == SubsetMode::kOnlyStray) {
      bottom.insert(foreign_rb);
    } else if (mode == SubsetMode::kMixedWithStray) {
      bottom.insert(foreign_rb);
      bottom.insert(rbs[0]);
      bottom.insert(rbs[2]);
    } else if (mode == SubsetMode::kAll) {
      bottom.insert(rbs.begin(), rbs.end());
    }

    Program* program = problem.mutable_program();
    const std::vector<ParameterBlock*> original_params =
        program->parameter_blocks();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();

    ReorderProgramOptions options =
        MakeReorderProgramOptions(CGNR, library, ordering_type);
    options.preconditioner_type = SUBSET;
    options.residual_blocks_for_subset_preconditioner = &bottom;

    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, nullptr, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    ExpectSubsetPartition(*program,
                          bottom,
                          result->subset_preconditioner_start_row_block,
                          original_residuals);
    EXPECT_THAT(program->parameter_blocks(),
                UnorderedElementsAreArray(original_params));
    ExpectValidProgramOffsetsAndIndices(*program);
    if (mode == SubsetMode::kAll) {
      std::vector<const double*> leaf_ptrs;
      for (int i = 0; i < 5; ++i) {
        if (i != kCenter) {
          leaf_ptrs.push_back(&p[i]);
        }
      }
      ExpectZeroFillInStarOrdering(*program, &p[kCenter], leaf_ptrs);
    }
  }
}

TEST_P(CgnrSubsetOrderingTest,
       SkipsColumnOrderingButStillPartitionsWhenNaturalOrDynamicSparsity) {
  const auto [library, ordering_type] = GetParam();

  for (const bool dynamic_sparsity : {false, true}) {
    const OrderingType requested_ordering =
        dynamic_sparsity ? ordering_type : OrderingType::NATURAL;
    ProblemImpl problem;
    double p[5] = {};
    constexpr int kCenter = 2;
    for (double& param : p) {
      problem.AddParameterBlock(&param, 1);
    }
    std::unordered_set<ResidualBlockId> bottom;
    for (int i = 0; i < 5; ++i) {
      if (i != kCenter) {
        const ResidualBlockId rb = problem.AddResidualBlock(
            new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]);
        if (i < kCenter) {
          bottom.insert(rb);
        }
      }
    }

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();
    const std::vector<ParameterBlock*> original_params =
        program->parameter_blocks();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();

    ReorderProgramOptions options =
        MakeReorderProgramOptions(CGNR, library, requested_ordering);
    options.preconditioner_type = SUBSET;
    options.dynamic_sparsity = dynamic_sparsity;
    options.residual_blocks_for_subset_preconditioner = &bottom;

    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, nullptr, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, requested_ordering);
    EXPECT_EQ(program->parameter_blocks(), original_params);
    ExpectSubsetPartition(*program,
                          bottom,
                          result->subset_preconditioner_start_row_block,
                          original_residuals);
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllLibraries,
    CgnrSubsetOrderingTest,
    ::testing::Combine(::testing::ValuesIn(AllFillReducingLibraries()),
                       ::testing::Values(OrderingType::AMD,
                                         OrderingType::NESDIS)),
    LibraryAndOrderingTypeToString);

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(CgnrSubsetOrderingTest);

#ifndef CERES_NO_SUITESPARSE
TEST(CgnrSubsetSuiteSparseTest, AmdRespectsGroupConstraints) {
  ProblemImpl problem;
  double leaves[4] = {};
  double center = 0.0;
  problem.AddParameterBlock(&leaves[0], 1);
  problem.AddParameterBlock(&leaves[1], 1);
  problem.AddParameterBlock(&center, 1);
  problem.AddParameterBlock(&leaves[2], 1);
  problem.AddParameterBlock(&leaves[3], 1);

  std::unordered_set<ResidualBlockId> bottom;
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &leaves[0]);
  for (double& leaf : leaves) {
    bottom.insert(problem.AddResidualBlock(
        new BinaryCostFunction(), nullptr, &center, &leaf));
  }

  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&center, 2);
  for (double& leaf : leaves) {
    ordering.AddElementToGroup(&leaf, 5);
  }

  Program* program = problem.mutable_program();
  const std::vector<ResidualBlock*> original_residuals =
      program->residual_blocks();
  ReorderProgramOptions options =
      MakeReorderProgramOptions(CGNR, SUITE_SPARSE, OrderingType::AMD);
  options.preconditioner_type = SUBSET;
  options.residual_blocks_for_subset_preconditioner = &bottom;

  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  ExpectSubsetPartition(*program,
                        bottom,
                        result->subset_preconditioner_start_row_block,
                        original_residuals);
  ExpectGroupOrderRespected(*program, ordering);
  EXPECT_EQ(program->parameter_blocks().front()->user_state(), &center);
  ExpectValidProgramOffsetsAndIndices(*program);
}
#endif  // CERES_NO_SUITESPARSE

TEST(CgnrSubsetTest, DeferredLibrariesPartitionResidualsAndPreserveOrdering) {
  for (const SparseLinearAlgebraLibraryType library :
       {ACCELERATE_SPARSE, CUDA_SPARSE, NO_SPARSE}) {
    for (const OrderingType ordering_type :
         {OrderingType::NATURAL, OrderingType::AMD, OrderingType::NESDIS}) {
      ProblemImpl problem;
      double p[5] = {};
      constexpr int kCenter = 2;
      for (double& param : p) {
        problem.AddParameterBlock(&param, 1);
      }
      std::unordered_set<ResidualBlockId> bottom;
      for (int i = 0; i < 5; ++i) {
        if (i != kCenter) {
          const ResidualBlockId rb = problem.AddResidualBlock(
              new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]);
          if (i % 2 == 0) {
            bottom.insert(rb);
          }
        }
      }
      Program* program = problem.mutable_program();
      program->SetParameterOffsetsAndIndex();
      const std::vector<ParameterBlock*> original_params =
          program->parameter_blocks();
      const std::vector<ResidualBlock*> original_residuals =
          program->residual_blocks();

      ReorderProgramOptions options =
          MakeReorderProgramOptions(CGNR, library, ordering_type);
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;

      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, nullptr, program);
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_EQ(result->linear_solver_ordering_type, ordering_type);
      EXPECT_EQ(program->parameter_blocks(), original_params);
      ExpectSubsetPartition(*program,
                            bottom,
                            result->subset_preconditioner_start_row_block,
                            original_residuals);
    }
  }
}

TEST(ReorderProgram, ReorderResidualBlocksbyPartition) {
  ProblemImpl problem;
  double x;
  double y;
  double z;

  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.AddParameterBlock(&z, 1);

  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &z, &x);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &z, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &z);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);

  std::vector<ResidualBlockId> residual_block_ids;
  problem.GetResidualBlocks(&residual_block_ids);
  std::vector<ResidualBlock*> residual_blocks =
      problem.program().residual_blocks();
  auto rng = std::mt19937{};
  for (int i = 0; i <= 6; ++i) {
    absl::c_shuffle(residual_block_ids, rng);
    std::unordered_set<ResidualBlockId> bottom(residual_block_ids.begin(),
                                               residual_block_ids.begin() + i);
    const int start_bottom =
        ReorderResidualBlocksByPartition(bottom, problem.mutable_program());
    std::vector<ResidualBlock*> actual_residual_blocks =
        problem.program().residual_blocks();
    EXPECT_THAT(actual_residual_blocks,
                UnorderedElementsAreArray(residual_blocks));
    ASSERT_EQ(start_bottom, residual_blocks.size() - i);
    EXPECT_THAT(
        absl::MakeConstSpan(actual_residual_blocks).subspan(start_bottom),
        Each(AnyOfArray(bottom.begin(), bottom.end())));
  }
}

// ============================================================================
// Additional Schur solver contract tests
// ============================================================================

TEST(ReorderProgramSchurTest,
     DenseAndIterativeSchurApplyGroupOrderAndLexOrderResiduals) {
  for (const LinearSolverType solver : {DENSE_SCHUR, ITERATIVE_SCHUR}) {
    ProblemImpl problem;
    double f_late_1 = 0.0;
    double f_mid_1 = 0.0;
    double e1 = 0.0;
    double f_late_2 = 0.0;
    double e2 = 0.0;
    double f_mid_2 = 0.0;

    // Deliberately interleave groups out of order: 10, 5, 2, 10, 2, 5.
    problem.AddParameterBlock(&f_late_1, 1);
    problem.AddParameterBlock(&f_mid_1, 1);
    problem.AddParameterBlock(&e1, 1);
    problem.AddParameterBlock(&f_late_2, 1);
    problem.AddParameterBlock(&e2, 1);
    problem.AddParameterBlock(&f_mid_2, 1);

    // Interleave residuals including trailing f-only residuals and multiple
    // residuals per e-block.
    problem.AddResidualBlock(
        new BinaryCostFunction(), nullptr, &f_mid_1, &f_late_1);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e2, &f_mid_1);
    problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &f_late_2);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e1, &f_late_1);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e2, &f_late_2);
    problem.AddResidualBlock(
        new TernaryCostFunction(), nullptr, &e1, &f_mid_2, &f_late_2);

    ParameterBlockOrdering ordering;
    ordering.AddElementToGroup(&e1, 2);
    ordering.AddElementToGroup(&e2, 2);
    ordering.AddElementToGroup(&f_mid_1, 5);
    ordering.AddElementToGroup(&f_mid_2, 5);
    ordering.AddElementToGroup(&f_late_1, 10);
    ordering.AddElementToGroup(&f_late_2, 10);
    const auto ordering_before = ordering.group_to_elements();

    Program* program = problem.mutable_program();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();

    const ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, EIGEN_SPARSE, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    EXPECT_EQ(ordering.group_to_elements(), ordering_before);
    EXPECT_THAT(
        UserStates(program->parameter_blocks()),
        ElementsAre(&e1, &e2, &f_mid_1, &f_mid_2, &f_late_1, &f_late_2));
    ExpectValidProgramOffsetsAndIndices(*program);
    ExpectSchurResidualOrdering(*program, 2, original_residuals);
  }
}

TEST(ReorderProgramSchurTest,
     IterativeAndDenseSchurOrderingTypeMatrixAcrossPreconditioners) {
  const std::vector<PreconditionerType> all_preconditioners = {
      IDENTITY,
      JACOBI,
      SCHUR_JACOBI,
      SCHUR_POWER_SERIES_EXPANSION,
      CLUSTER_JACOBI,
      CLUSTER_TRIDIAGONAL,
      SUBSET};
  const std::vector<SparseLinearAlgebraLibraryType> libraries = {
      SUITE_SPARSE, EIGEN_SPARSE, ACCELERATE_SPARSE, CUDA_SPARSE, NO_SPARSE};

  for (const LinearSolverType solver : {DENSE_SCHUR, ITERATIVE_SCHUR}) {
    for (const PreconditionerType preconditioner : all_preconditioners) {
      for (const SparseLinearAlgebraLibraryType library : libraries) {
        for (const OrderingType ordering_type :
             {OrderingType::NATURAL, OrderingType::AMD, OrderingType::NESDIS}) {
          for (const bool dynamic_sparsity : {false, true}) {
            ProblemImpl problem;
            double f1 = 0.0;
            double f2 = 0.0;
            double e = 0.0;
            problem.AddParameterBlock(&f1, 1);
            problem.AddParameterBlock(&f2, 1);
            problem.AddParameterBlock(&e, 1);
            problem.AddResidualBlock(
                new BinaryCostFunction(), nullptr, &f1, &f2);
            problem.AddResidualBlock(
                new BinaryCostFunction(), nullptr, &e, &f1);
            problem.AddResidualBlock(
                new BinaryCostFunction(), nullptr, &e, &f2);

            ParameterBlockOrdering ordering;
            ordering.AddElementToGroup(&e, 0);
            ordering.AddElementToGroup(&f1, 1);
            ordering.AddElementToGroup(&f2, 1);

            Program* program = problem.mutable_program();
            const std::vector<ResidualBlock*> original_residuals =
                program->residual_blocks();

            ReorderProgramOptions options =
                MakeReorderProgramOptions(solver, library, ordering_type);
            options.preconditioner_type = preconditioner;
            options.dynamic_sparsity = dynamic_sparsity;
            // residual_blocks_for_subset_preconditioner stays nullptr even
            // when preconditioner == SUBSET; doc says it is ignored unless
            // linear_solver_type == CGNR && preconditioner_type == SUBSET.

            const absl::StatusOr<ReorderProgramResult> result =
                ReorderProgram(options, &ordering, program);
            ASSERT_TRUE(result.ok()) << result.status();
            const bool uses_visibility_sparse_cholesky =
                solver == ITERATIVE_SCHUR &&
                (preconditioner == CLUSTER_JACOBI ||
                 preconditioner == CLUSTER_TRIDIAGONAL);
            const OrderingType expected_ordering_type =
                uses_visibility_sparse_cholesky ? ordering_type
                                                : OrderingType::NATURAL;
            EXPECT_EQ(result->linear_solver_ordering_type,
                      expected_ordering_type)
                << LinearSolverTypeToString(solver) << " / "
                << PreconditionerTypeToString(preconditioner) << " / "
                << SparseLinearAlgebraLibraryTypeToString(library) << " / "
                << ordering_type << " / dynamic=" << dynamic_sparsity;
            EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
            ExpectValidProgramOffsetsAndIndices(*program);
            ExpectFirstGroupIsIndependentSet(*program, ordering);
            ExpectSchurResidualOrdering(*program, 1, original_residuals);
          }
        }
      }
    }
  }
}

// Single-group ordering for all Schur solvers must automatically compute a
// maximal independent set, update parameter_block_ordering in place, reorder
// parameters and residuals accordingly, and be idempotent on a second call.
TEST(ReorderProgramSchurTest, AutomaticMaximalIndependentSetForSingleGroup) {
  struct SolverConfig {
    LinearSolverType solver;
    SparseLinearAlgebraLibraryType library;
    OrderingType ordering_type;
  };
  std::vector<SolverConfig> configs = {
      {DENSE_SCHUR, NO_SPARSE, OrderingType::NATURAL},
      {ITERATIVE_SCHUR, NO_SPARSE, OrderingType::NATURAL},
      {SPARSE_SCHUR, ACCELERATE_SPARSE, OrderingType::AMD},
      {SPARSE_SCHUR, NO_SPARSE, OrderingType::AMD},
  };
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const OrderingType ordering_type :
         {OrderingType::AMD, OrderingType::NESDIS}) {
      if (IsLibraryOrderingSupported(library, ordering_type)) {
        configs.push_back({SPARSE_SCHUR, library, ordering_type});
      }
    }
  }

  enum class Topology {
    kBipartiteBA,
    kCompleteGraphK4,
    kAllIndependentUnaries,
    kNonZeroInitialGroupId,
    kDisconnectedComponents,
  };

  for (const SolverConfig& cfg : configs) {
    for (const Topology topology : {Topology::kBipartiteBA,
                                    Topology::kCompleteGraphK4,
                                    Topology::kAllIndependentUnaries,
                                    Topology::kNonZeroInitialGroupId,
                                    Topology::kDisconnectedComponents}) {
      ProblemImpl problem;
      std::deque<double> vars;
      auto add_var = [&]() -> double* {
        double& v = vars.emplace_back(0.0);
        problem.AddParameterBlock(&v, 1);
        return &v;
      };

      const int initial_group =
          (topology == Topology::kNonZeroInitialGroupId) ? 5 : 0;

      if (topology == Topology::kBipartiteBA ||
          topology == Topology::kNonZeroInitialGroupId) {
        double* c0 = add_var();
        double* c1 = add_var();
        double* c2 = add_var();
        double* p0 = add_var();
        double* p1 = add_var();
        double* p2 = add_var();
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, c0, c1);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, p0, c0);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, p0, c1);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, p1, c1);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, p1, c2);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, p2, c0);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, p2, c2);
      } else if (topology == Topology::kCompleteGraphK4) {
        double* v[4] = {add_var(), add_var(), add_var(), add_var()};
        for (int i = 0; i < 4; ++i) {
          for (int j = i + 1; j < 4; ++j) {
            problem.AddResidualBlock(
                new BinaryCostFunction(), nullptr, v[i], v[j]);
          }
        }
      } else if (topology == Topology::kAllIndependentUnaries) {
        double* v0 = add_var();
        double* v1 = add_var();
        double* v2 = add_var();
        problem.AddResidualBlock(new UnaryCostFunction(), nullptr, v2);
        problem.AddResidualBlock(new UnaryCostFunction(), nullptr, v0);
        problem.AddResidualBlock(new UnaryCostFunction(), nullptr, v1);
      } else if (topology == Topology::kDisconnectedComponents) {
        // Component 1: triangle
        double* a0 = add_var();
        double* a1 = add_var();
        double* a2 = add_var();
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, a0, a1);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, a1, a2);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, a2, a0);
        // Component 2: single edge
        double* b0 = add_var();
        double* b1 = add_var();
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, b0, b1);
        // Component 3: unary
        double* u = add_var();
        problem.AddResidualBlock(new UnaryCostFunction(), nullptr, u);
      }

      ParameterBlockOrdering ordering;
      for (double& v : vars) {
        ordering.AddElementToGroup(&v, initial_group);
      }

      Program* program = problem.mutable_program();
      const std::vector<ParameterBlock*> original_params =
          program->parameter_blocks();
      const std::vector<ResidualBlock*> original_residuals =
          program->residual_blocks();

      const ReorderProgramOptions options =
          MakeReorderProgramOptions(cfg.solver, cfg.library, cfg.ordering_type);
      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, &ordering, program);
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
      EXPECT_THAT(program->parameter_blocks(),
                  UnorderedElementsAreArray(original_params));
      ExpectValidProgramOffsetsAndIndices(*program);
      ExpectFirstGroupIsMaximalIndependentSet(*program, ordering);

      const int first_group_id = ordering.MinNonZeroGroup();
      const int first_group_size = ordering.GroupSize(first_group_id);
      if (topology == Topology::kCompleteGraphK4) {
        EXPECT_EQ(first_group_size, 1);
        EXPECT_EQ(ordering.NumGroups(), 2);
      } else if (topology == Topology::kAllIndependentUnaries) {
        EXPECT_EQ(first_group_size, 3);
        EXPECT_EQ(ordering.NumGroups(), 1);
      } else {
        EXPECT_GT(first_group_size, 0);
        EXPECT_LT(first_group_size, static_cast<int>(vars.size()));
        EXPECT_EQ(ordering.NumGroups(), 2);
      }
      ExpectSchurResidualOrdering(
          *program, first_group_size, original_residuals);

      // Idempotence: calling ReorderProgram again with the updated ordering
      // must succeed and preserve all Schur invariants.
      const std::vector<ResidualBlock*> residuals_before_second =
          program->residual_blocks();
      const absl::StatusOr<ReorderProgramResult> second_result =
          ReorderProgram(options, &ordering, program);
      ASSERT_TRUE(second_result.ok()) << second_result.status();
      ExpectValidProgramOffsetsAndIndices(*program);
      ExpectFirstGroupIsMaximalIndependentSet(*program, ordering);
      ExpectSchurResidualOrdering(
          *program,
          ordering.GroupSize(ordering.MinNonZeroGroup()),
          residuals_before_second);
    }
  }
}

// Even when fill-reducing ordering is skipped (deferred library,
// dynamic_sparsity, or NATURAL), SPARSE_SCHUR must still order parameter blocks
// by elimination group, lexicographically order residual blocks, and NOT apply
// fill-reducing ordering to the Schur complement blocks.
TEST(ReorderProgramSchurTest,
     SparseSchurSkippedFillOrderingStillOrdersGroupsAndResiduals) {
  struct SkipCase {
    SparseLinearAlgebraLibraryType library;
    OrderingType ordering_type;
    bool dynamic_sparsity;
    OrderingType expected_result_ordering;
  };
  std::vector<SkipCase> cases = {
      {ACCELERATE_SPARSE, OrderingType::AMD, false, OrderingType::AMD},
      {ACCELERATE_SPARSE, OrderingType::NESDIS, false, OrderingType::NESDIS},
      {ACCELERATE_SPARSE, OrderingType::NATURAL, false, OrderingType::NATURAL},
      {CUDA_SPARSE, OrderingType::AMD, false, OrderingType::AMD},
      {NO_SPARSE, OrderingType::AMD, false, OrderingType::AMD},
      {NO_SPARSE, OrderingType::NESDIS, false, OrderingType::NESDIS},
  };
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    cases.push_back(
        {library, OrderingType::NATURAL, false, OrderingType::NATURAL});
    cases.push_back({library, OrderingType::AMD, true, OrderingType::AMD});
    cases.push_back(
        {library, OrderingType::NESDIS, true, OrderingType::NESDIS});
  }

  for (const SkipCase& c : cases) {
    ProblemImpl problem;
    double cams[4] = {};
    constexpr int kCenter = 1;
    double pts[3] = {};

    // Add cameras BEFORE points so group ordering must actually move points
    // to the front; center camera is at index 1 so fill-reducing ordering
    // would move it to the back if erroneously executed.
    for (double& cam : cams) {
      problem.AddParameterBlock(&cam, 1);
    }
    for (double& pt : pts) {
      problem.AddParameterBlock(&pt, 1);
    }

    ParameterBlockOrdering ordering;
    for (double& cam : cams) {
      ordering.AddElementToGroup(&cam, 1);
    }
    for (double& pt : pts) {
      ordering.AddElementToGroup(&pt, 0);
    }

    // Add trailing residual first, then point residuals in reverse point order.
    problem.AddResidualBlock(
        new BinaryCostFunction(), nullptr, &cams[0], &cams[2]);
    int p_idx = 0;
    for (int cam = 0; cam < 4; ++cam) {
      if (cam != kCenter) {
        problem.AddResidualBlock(
            new BinaryCostFunction(), nullptr, &pts[p_idx], &cams[kCenter]);
        problem.AddResidualBlock(
            new BinaryCostFunction(), nullptr, &pts[p_idx], &cams[cam]);
        ++p_idx;
      }
    }

    Program* program = problem.mutable_program();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();

    ReorderProgramOptions options =
        MakeReorderProgramOptions(SPARSE_SCHUR, c.library, c.ordering_type);
    options.dynamic_sparsity = c.dynamic_sparsity;

    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, c.expected_result_ordering)
        << SparseLinearAlgebraLibraryTypeToString(c.library) << " / "
        << c.ordering_type << " / dynamic=" << c.dynamic_sparsity;
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    EXPECT_THAT(
        UserStates(program->parameter_blocks()),
        ElementsAre(
            &pts[0], &pts[1], &pts[2], &cams[0], &cams[1], &cams[2], &cams[3]));
    ExpectValidProgramOffsetsAndIndices(*program);
    ExpectSchurResidualOrdering(*program, 3, original_residuals);
  }
}

// Corner case: SPARSE_SCHUR when all parameter blocks are eliminated (0 Schur
// blocks) with a deferred library or dynamic_sparsity.
TEST(ReorderProgramSchurTest,
     SparseSchurWithoutSchurBlocksAndDeferredOrdering) {
  for (const SparseLinearAlgebraLibraryType library :
       {ACCELERATE_SPARSE, CUDA_SPARSE, NO_SPARSE}) {
    ProblemImpl problem;
    double x = 0.0;
    double y = 0.0;
    problem.AddParameterBlock(&x, 1);
    problem.AddParameterBlock(&y, 1);
    problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
    problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);

    ParameterBlockOrdering ordering;
    ordering.AddElementToGroup(&x, 0);
    ordering.AddElementToGroup(&y, 0);

    Program* program = problem.mutable_program();
    const std::vector<ResidualBlock*> original_residuals =
        program->residual_blocks();
    const ReorderProgramOptions options =
        MakeReorderProgramOptions(SPARSE_SCHUR, library, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::AMD);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    ExpectValidProgramOffsetsAndIndices(*program);
    ExpectSchurResidualOrdering(*program, 2, original_residuals);
  }
}

// ============================================================================
// No-op solvers (DENSE_QR, DENSE_NORMAL_CHOLESKY, CGNR without SUBSET)
// ============================================================================

TEST(ReorderProgramNoOpSolversTest,
     DenseSolversAndNonSubsetCgnrLeaveProgramAndOrderingUnchanged) {
  const std::vector<PreconditionerType> all_preconditioners = {
      IDENTITY,
      JACOBI,
      SCHUR_JACOBI,
      SCHUR_POWER_SERIES_EXPANSION,
      CLUSTER_JACOBI,
      CLUSTER_TRIDIAGONAL,
      SUBSET};

  for (const LinearSolverType solver :
       {DENSE_QR, DENSE_NORMAL_CHOLESKY, CGNR}) {
    for (const PreconditionerType preconditioner : all_preconditioners) {
      if (solver == CGNR && preconditioner == SUBSET) {
        continue;
      }
      for (const SparseLinearAlgebraLibraryType library :
           {SUITE_SPARSE, EIGEN_SPARSE, ACCELERATE_SPARSE, NO_SPARSE}) {
        for (const OrderingType ordering_type :
             {OrderingType::NATURAL, OrderingType::AMD, OrderingType::NESDIS}) {
          for (const bool dynamic_sparsity : {false, true}) {
            ProblemImpl problem;
            double params[5] = {};
            constexpr int kCenter = 2;
            for (double& p : params) {
              problem.AddParameterBlock(&p, 1);
            }
            std::unordered_set<ResidualBlockId> ignored_bottom;
            for (int i = 0; i < 5; ++i) {
              if (i != kCenter) {
                const ResidualBlockId rb =
                    problem.AddResidualBlock(new BinaryCostFunction(),
                                             nullptr,
                                             &params[kCenter],
                                             &params[i]);
                if (i == 0) {
                  ignored_bottom.insert(rb);
                }
              }
            }

            // Deliberately out-of-group-order ParameterBlockOrdering.
            ParameterBlockOrdering ordering;
            ordering.AddElementToGroup(&params[0], 5);
            ordering.AddElementToGroup(&params[1], 4);
            ordering.AddElementToGroup(&params[2], 3);
            ordering.AddElementToGroup(&params[3], 2);
            ordering.AddElementToGroup(&params[4], 1);
            const auto ordering_before = ordering.group_to_elements();

            Program* program = problem.mutable_program();
            program->SetParameterOffsetsAndIndex();
            const ProgramSnapshot before = SnapshotProgram(*program);

            ReorderProgramOptions options =
                MakeReorderProgramOptions(solver, library, ordering_type);
            options.preconditioner_type = preconditioner;
            options.dynamic_sparsity = dynamic_sparsity;
            // For DENSE_* with SUBSET, keep nullptr to verify ignored; for
            // non-SUBSET CGNR, pass non-null subset to verify ignored.
            options.residual_blocks_for_subset_preconditioner =
                (solver == CGNR) ? &ignored_bottom : nullptr;

            const absl::StatusOr<ReorderProgramResult> result =
                ReorderProgram(options, &ordering, program);
            ASSERT_TRUE(result.ok()) << result.status();
            EXPECT_EQ(result->linear_solver_ordering_type,
                      OrderingType::NATURAL)
                << LinearSolverTypeToString(solver) << " / "
                << PreconditionerTypeToString(preconditioner);
            EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
            ExpectProgramUnchanged(*program, before);
            EXPECT_EQ(ordering.group_to_elements(), ordering_before);
          }
        }
      }
    }
  }
}

// ============================================================================
// Preconditions, error handling, and state preservation on error
// ============================================================================

TEST(ReorderProgramPreconditionsTest, RejectsNullProgramForAllSolvers) {
  double x = 0.0;
  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&x, 0);
  const std::unordered_set<ResidualBlockId> bottom;

  for (const LinearSolverType solver : {DENSE_NORMAL_CHOLESKY,
                                        DENSE_QR,
                                        SPARSE_NORMAL_CHOLESKY,
                                        DENSE_SCHUR,
                                        SPARSE_SCHUR,
                                        ITERATIVE_SCHUR,
                                        CGNR}) {
    ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, EIGEN_SPARSE, OrderingType::AMD);
    if (solver == CGNR) {
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;
    }
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, nullptr);
    EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
        << LinearSolverTypeToString(solver);
  }
}

TEST(ReorderProgramPreconditionsTest, RejectsNullOrderingForAllSchurSolvers) {
  for (const LinearSolverType solver :
       {DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR}) {
    ProblemImpl problem;
    double x = 0.0;
    double y = 0.0;
    problem.AddParameterBlock(&x, 1);
    problem.AddParameterBlock(&y, 1);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();
    const ProgramSnapshot before = SnapshotProgram(*program);

    const ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, EIGEN_SPARSE, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, nullptr, program);
    EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
        << LinearSolverTypeToString(solver);
    ExpectProgramUnchanged(*program, before);
  }
}

TEST(ReorderProgramPreconditionsTest, RejectsNullSubsetResidualsForCgnrSubset) {
  for (const SparseLinearAlgebraLibraryType library :
       {SUITE_SPARSE, EIGEN_SPARSE, ACCELERATE_SPARSE, NO_SPARSE}) {
    for (const bool pass_ordering : {false, true}) {
      ProblemImpl problem;
      double x = 0.0;
      double y = 0.0;
      problem.AddParameterBlock(&x, 1);
      problem.AddParameterBlock(&y, 1);
      problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
      ParameterBlockOrdering ordering;
      ordering.AddElementToGroup(&x, 0);
      ordering.AddElementToGroup(&y, 0);
      const auto ordering_before = ordering.group_to_elements();

      Program* program = problem.mutable_program();
      program->SetParameterOffsetsAndIndex();
      const ProgramSnapshot before = SnapshotProgram(*program);

      ReorderProgramOptions options =
          MakeReorderProgramOptions(CGNR, library, OrderingType::AMD);
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = nullptr;

      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, pass_ordering ? &ordering : nullptr, program);
      EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument);
      ExpectProgramUnchanged(*program, before);
      EXPECT_EQ(ordering.group_to_elements(), ordering_before);
    }
  }
}

namespace {

enum class SchurMismatchKind {
  kEmpty,
  kTooSmallSingleGroup,
  kTooSmallMultiGroup,
  kTooLargeSingleGroup,
  kTooLargeMultiGroup,
  kSameSizeStraySingleGroup,
  kSameSizeStrayMultiGroup,
};

void VerifySchurRejectsMismatchedOrderingForSolver(
    const LinearSolverType solver, const SchurMismatchKind kind) {
  ProblemImpl problem;
  double e = 0.0;
  double f1 = 0.0;
  double f2 = 0.0;
  double stray = 0.0;
  problem.AddParameterBlock(&f1, 1);
  problem.AddParameterBlock(&f2, 1);
  problem.AddParameterBlock(&e, 1);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e, &f1);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e, &f2);

  ParameterBlockOrdering ordering;
  switch (kind) {
    case SchurMismatchKind::kEmpty:
      break;
    case SchurMismatchKind::kTooSmallSingleGroup:
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 0);
      break;
    case SchurMismatchKind::kTooSmallMultiGroup:
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 1);
      break;
    case SchurMismatchKind::kTooLargeSingleGroup:
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 0);
      ordering.AddElementToGroup(&f2, 0);
      ordering.AddElementToGroup(&stray, 0);
      break;
    case SchurMismatchKind::kTooLargeMultiGroup:
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 1);
      ordering.AddElementToGroup(&f2, 1);
      ordering.AddElementToGroup(&stray, 1);
      break;
    case SchurMismatchKind::kSameSizeStraySingleGroup:
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 0);
      ordering.AddElementToGroup(&stray, 0);
      break;
    case SchurMismatchKind::kSameSizeStrayMultiGroup:
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 1);
      ordering.AddElementToGroup(&stray, 1);
      break;
  }
  const auto ordering_before = ordering.group_to_elements();

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();
  const ProgramSnapshot before = SnapshotProgram(*program);

  const ReorderProgramOptions options =
      MakeReorderProgramOptions(solver, EIGEN_SPARSE, OrderingType::AMD);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
      << LinearSolverTypeToString(solver);
  ExpectProgramUnchanged(*program, before);
  EXPECT_EQ(ordering.group_to_elements(), ordering_before);
}

void VerifySchurRejectsMismatchedOrdering(const SchurMismatchKind kind) {
  for (const LinearSolverType solver :
       {DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR}) {
    VerifySchurRejectsMismatchedOrderingForSolver(solver, kind);
  }
}

}  // namespace

TEST(ReorderProgramPreconditionsTest, RejectsEmptyOrderingForSchurSolvers) {
  VerifySchurRejectsMismatchedOrdering(SchurMismatchKind::kEmpty);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsTooSmallSingleGroupOrderingForSchurSolvers) {
  VerifySchurRejectsMismatchedOrdering(SchurMismatchKind::kTooSmallSingleGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsTooSmallMultiGroupOrderingForSchurSolvers) {
  VerifySchurRejectsMismatchedOrdering(SchurMismatchKind::kTooSmallMultiGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsTooLargeSingleGroupOrderingForSchurSolvers) {
  VerifySchurRejectsMismatchedOrdering(SchurMismatchKind::kTooLargeSingleGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsTooLargeMultiGroupOrderingForSchurSolvers) {
  VerifySchurRejectsMismatchedOrdering(SchurMismatchKind::kTooLargeMultiGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsSameSizeStraySingleGroupOrderingForDenseSchur) {
  VerifySchurRejectsMismatchedOrderingForSolver(
      DENSE_SCHUR, SchurMismatchKind::kSameSizeStraySingleGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsSameSizeStraySingleGroupOrderingForSparseSchur) {
  VerifySchurRejectsMismatchedOrderingForSolver(
      SPARSE_SCHUR, SchurMismatchKind::kSameSizeStraySingleGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsSameSizeStraySingleGroupOrderingForIterativeSchur) {
  VerifySchurRejectsMismatchedOrderingForSolver(
      ITERATIVE_SCHUR, SchurMismatchKind::kSameSizeStraySingleGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsSameSizeStrayMultiGroupOrderingForSchurSolvers) {
  VerifySchurRejectsMismatchedOrdering(
      SchurMismatchKind::kSameSizeStrayMultiGroup);
}

TEST(ReorderProgramPreconditionsTest,
     RejectsNonIndependentFirstGroupForAllSchurSolvers) {
  for (const LinearSolverType solver :
       {DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR}) {
    for (const SparseLinearAlgebraLibraryType library :
         {SUITE_SPARSE, EIGEN_SPARSE, ACCELERATE_SPARSE, NO_SPARSE}) {
      // Case 1: 2 groups, two blocks in group 0 share a binary residual.
      {
        ProblemImpl problem;
        double f = 0.0;
        double e1 = 0.0;
        double e2 = 0.0;
        problem.AddParameterBlock(&f, 1);
        problem.AddParameterBlock(&e1, 1);
        problem.AddParameterBlock(&e2, 1);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e1, &e2);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e1, &f);

        ParameterBlockOrdering ordering;
        ordering.AddElementToGroup(&e1, 0);
        ordering.AddElementToGroup(&e2, 0);
        ordering.AddElementToGroup(&f, 1);
        const auto ordering_before = ordering.group_to_elements();

        Program* program = problem.mutable_program();
        program->SetParameterOffsetsAndIndex();
        const ProgramSnapshot before = SnapshotProgram(*program);

        const ReorderProgramOptions options =
            MakeReorderProgramOptions(solver, library, OrderingType::AMD);
        const absl::StatusOr<ReorderProgramResult> result =
            ReorderProgram(options, &ordering, program);
        EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
            << LinearSolverTypeToString(solver) << " / "
            << SparseLinearAlgebraLibraryTypeToString(library);
        ExpectProgramUnchanged(*program, before);
        EXPECT_EQ(ordering.group_to_elements(), ordering_before);
      }

      // Case 2: 3 non-zero groups, two blocks in the minimum group (group 2)
      // share a ternary residual with a group-5 block.
      {
        ProblemImpl problem;
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        double d = 0.0;
        problem.AddParameterBlock(&d, 1);
        problem.AddParameterBlock(&c, 1);
        problem.AddParameterBlock(&a, 1);
        problem.AddParameterBlock(&b, 1);
        problem.AddResidualBlock(
            new TernaryCostFunction(), nullptr, &a, &b, &c);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &c, &d);

        ParameterBlockOrdering ordering;
        ordering.AddElementToGroup(&a, 2);
        ordering.AddElementToGroup(&b, 2);
        ordering.AddElementToGroup(&c, 5);
        ordering.AddElementToGroup(&d, 9);
        const auto ordering_before = ordering.group_to_elements();

        Program* program = problem.mutable_program();
        program->SetParameterOffsetsAndIndex();
        const ProgramSnapshot before = SnapshotProgram(*program);

        const ReorderProgramOptions options =
            MakeReorderProgramOptions(solver, library, OrderingType::AMD);
        const absl::StatusOr<ReorderProgramResult> result =
            ReorderProgram(options, &ordering, program);
        EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
            << LinearSolverTypeToString(solver) << " / "
            << SparseLinearAlgebraLibraryTypeToString(library);
        ExpectProgramUnchanged(*program, before);
        EXPECT_EQ(ordering.group_to_elements(), ordering_before);
      }
    }
  }
}

#ifndef CERES_NO_SUITESPARSE
TEST(ReorderProgramPreconditionsTest,
     RejectsMismatchedOrderingForSparseNormalCholeskySuiteSparseAmd) {
  enum class MismatchKind { kEmpty, kTooSmall, kTooLarge, kSameSizeStray };
  for (const MismatchKind kind : {MismatchKind::kEmpty,
                                  MismatchKind::kTooSmall,
                                  MismatchKind::kTooLarge,
                                  MismatchKind::kSameSizeStray}) {
    ProblemImpl problem;
    double x = 0.0;
    double y = 0.0;
    double stray = 0.0;
    problem.AddParameterBlock(&x, 1);
    problem.AddParameterBlock(&y, 1);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);

    ParameterBlockOrdering ordering;
    switch (kind) {
      case MismatchKind::kEmpty:
        break;
      case MismatchKind::kTooSmall:
        ordering.AddElementToGroup(&x, 0);
        break;
      case MismatchKind::kTooLarge:
        ordering.AddElementToGroup(&x, 0);
        ordering.AddElementToGroup(&y, 1);
        ordering.AddElementToGroup(&stray, 2);
        break;
      case MismatchKind::kSameSizeStray:
        ordering.AddElementToGroup(&x, 0);
        ordering.AddElementToGroup(&stray, 1);
        break;
    }

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();
    const ProgramSnapshot before = SnapshotProgram(*program);

    const ReorderProgramOptions options = MakeReorderProgramOptions(
        SPARSE_NORMAL_CHOLESKY, SUITE_SPARSE, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
        << "kind=" << static_cast<int>(kind);
    ExpectProgramUnchanged(*program, before);
  }
}
#endif  // CERES_NO_SUITESPARSE

TEST(ReorderProgramPreconditionsTest,
     RejectsMismatchedOrderingForCgnrSubsetBeforeMutatingResiduals) {
  enum class MismatchKind { kEmpty, kTooSmall, kTooLarge, kSameSizeStray };
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const MismatchKind kind : {MismatchKind::kEmpty,
                                    MismatchKind::kTooSmall,
                                    MismatchKind::kTooLarge,
                                    MismatchKind::kSameSizeStray}) {
      ProblemImpl problem;
      double x = 0.0;
      double y = 0.0;
      double stray = 0.0;
      problem.AddParameterBlock(&x, 1);
      problem.AddParameterBlock(&y, 1);
      const ResidualBlockId r0 =
          problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
      problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
      const std::unordered_set<ResidualBlockId> bottom = {r0};

      ParameterBlockOrdering ordering;
      switch (kind) {
        case MismatchKind::kEmpty:
          break;
        case MismatchKind::kTooSmall:
          ordering.AddElementToGroup(&x, 0);
          break;
        case MismatchKind::kTooLarge:
          ordering.AddElementToGroup(&x, 0);
          ordering.AddElementToGroup(&y, 1);
          ordering.AddElementToGroup(&stray, 2);
          break;
        case MismatchKind::kSameSizeStray:
          ordering.AddElementToGroup(&x, 0);
          ordering.AddElementToGroup(&stray, 1);
          break;
      }

      Program* program = problem.mutable_program();
      program->SetParameterOffsetsAndIndex();
      const ProgramSnapshot before = SnapshotProgram(*program);

      ReorderProgramOptions options =
          MakeReorderProgramOptions(CGNR, library, OrderingType::AMD);
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;

      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, &ordering, program);
      EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
          << SparseLinearAlgebraLibraryTypeToString(library)
          << " kind=" << static_cast<int>(kind);
      ExpectProgramUnchanged(*program, before);
    }
  }
}

// Probe how mismatched non-null ordering is handled when column ordering is
// unconstrained (EIGEN_SPARSE AMD/NESDIS, SUITE_SPARSE NESDIS) or skipped
// (NATURAL, dynamic_sparsity, deferred library) for SPARSE_NORMAL_CHOLESKY.
TEST(ReorderProgramPreconditionsTest,
     RejectsMismatchedNonNullOrderingForSparseNormalCholeskyUnconstrained) {
  enum class MismatchKind { kTooSmall, kSameSizeStray };
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const OrderingType ordering_type :
         {OrderingType::AMD, OrderingType::NESDIS}) {
      if (library == SUITE_SPARSE && ordering_type == OrderingType::AMD) {
        continue;
      }
      if (!IsLibraryOrderingSupported(library, ordering_type)) {
        continue;
      }
      for (const MismatchKind kind :
           {MismatchKind::kTooSmall, MismatchKind::kSameSizeStray}) {
        ProblemImpl problem;
        double x = 0.0;
        double y = 0.0;
        double stray = 0.0;
        problem.AddParameterBlock(&x, 1);
        problem.AddParameterBlock(&y, 1);
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);

        ParameterBlockOrdering ordering;
        ordering.AddElementToGroup(&x, 0);
        if (kind == MismatchKind::kSameSizeStray) {
          ordering.AddElementToGroup(&stray, 0);
        }

        Program* program = problem.mutable_program();
        program->SetParameterOffsetsAndIndex();
        const ProgramSnapshot before = SnapshotProgram(*program);

        const ReorderProgramOptions options = MakeReorderProgramOptions(
            SPARSE_NORMAL_CHOLESKY, library, ordering_type);
        const absl::StatusOr<ReorderProgramResult> result =
            ReorderProgram(options, &ordering, program);
        EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
            << SparseLinearAlgebraLibraryTypeToString(library) << " / "
            << ordering_type << " kind=" << static_cast<int>(kind);
        ExpectProgramUnchanged(*program, before);
      }
    }
  }
}

// Probe mismatched non-null ordering for no-op solvers (DENSE_QR,
// DENSE_NORMAL_CHOLESKY, CGNR without SUBSET): ordering is not used so
// ReorderProgram should succeed and leave program unchanged.
TEST(ReorderProgramPreconditionsTest,
     NoOpSolversIgnoreMismatchedNonNullOrdering) {
  for (const LinearSolverType solver :
       {DENSE_QR, DENSE_NORMAL_CHOLESKY, CGNR}) {
    ProblemImpl problem;
    double x = 0.0;
    double y = 0.0;
    double stray = 0.0;
    problem.AddParameterBlock(&x, 1);
    problem.AddParameterBlock(&y, 1);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);

    ParameterBlockOrdering mismatched;
    mismatched.AddElementToGroup(&stray, 0);

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();
    const ProgramSnapshot before = SnapshotProgram(*program);

    const ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, EIGEN_SPARSE, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &mismatched, program);
    ASSERT_TRUE(result.ok())
        << LinearSolverTypeToString(solver) << ": " << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    ExpectProgramUnchanged(*program, before);
  }
}

// Even when column ordering is skipped (NATURAL, dynamic_sparsity, or deferred
// library), SPARSE_NORMAL_CHOLESKY and CGNR + SUBSET validate non-null
// parameter_block_ordering size before mutating the program.
TEST(ReorderProgramPreconditionsTest,
     RejectsWrongSizeOrderingEvenWhenColumnOrderingSkipped) {
  struct Case {
    LinearSolverType solver;
    SparseLinearAlgebraLibraryType library;
    OrderingType ordering_type;
    bool dynamic_sparsity;
  };
  const std::vector<Case> cases = {
      {SPARSE_NORMAL_CHOLESKY, EIGEN_SPARSE, OrderingType::NATURAL, false},
      {SPARSE_NORMAL_CHOLESKY, EIGEN_SPARSE, OrderingType::AMD, true},
      {SPARSE_NORMAL_CHOLESKY, ACCELERATE_SPARSE, OrderingType::AMD, false},
      {SPARSE_NORMAL_CHOLESKY, NO_SPARSE, OrderingType::AMD, false},
      {CGNR, EIGEN_SPARSE, OrderingType::NATURAL, false},
      {CGNR, EIGEN_SPARSE, OrderingType::AMD, true},
      {CGNR, ACCELERATE_SPARSE, OrderingType::AMD, false},
      {CGNR, NO_SPARSE, OrderingType::AMD, false},
  };

  for (const Case& c : cases) {
    ProblemImpl problem;
    double x = 0.0;
    double y = 0.0;
    problem.AddParameterBlock(&x, 1);
    problem.AddParameterBlock(&y, 1);
    const ResidualBlockId r0 =
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
    problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);
    const std::unordered_set<ResidualBlockId> bottom = {r0};

    ParameterBlockOrdering too_small;
    too_small.AddElementToGroup(&x, 0);

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();
    const ProgramSnapshot before = SnapshotProgram(*program);

    ReorderProgramOptions options =
        MakeReorderProgramOptions(c.solver, c.library, c.ordering_type);
    options.dynamic_sparsity = c.dynamic_sparsity;
    if (c.solver == CGNR) {
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;
    }

    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &too_small, program);
    EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
        << LinearSolverTypeToString(c.solver) << " / "
        << SparseLinearAlgebraLibraryTypeToString(c.library) << " / "
        << c.ordering_type << " / dynamic=" << c.dynamic_sparsity;
    ExpectProgramUnchanged(*program, before);
  }
}

#ifndef CERES_NO_SUITESPARSE
// Same-size stray ordering with multiple missing blocks on a 5-node star under
// SUITE_SPARSE + AMD (where CAMD actively queries GroupId() for every block).
TEST(ReorderProgramPreconditionsTest,
     RejectsSameSizeStrayMultipleMissingSuiteSparseAmd) {
  ProblemImpl problem;
  double p[5] = {};
  double stray1 = 0.0;
  double stray2 = 0.0;
  constexpr int kCenter = 2;
  for (double& param : p) {
    problem.AddParameterBlock(&param, 1);
  }
  for (int i = 0; i < 5; ++i) {
    if (i != kCenter) {
      problem.AddResidualBlock(
          new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]);
    }
  }

  // Same size (5), but p[3] and p[4] are missing and replaced by stray1/stray2.
  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&p[0], 0);
  ordering.AddElementToGroup(&p[1], 0);
  ordering.AddElementToGroup(&p[2], 1);
  ordering.AddElementToGroup(&stray1, 2);
  ordering.AddElementToGroup(&stray2, 2);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();
  const ProgramSnapshot before = SnapshotProgram(*program);

  const ReorderProgramOptions options = MakeReorderProgramOptions(
      SPARSE_NORMAL_CHOLESKY, SUITE_SPARSE, OrderingType::AMD);
  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, &ordering, program);
  EXPECT_EQ(result.status().code(), absl::StatusCode::kInvalidArgument)
      << "Status: " << result.status();
  ExpectProgramUnchanged(*program, before);
}
#endif  // CERES_NO_SUITESPARSE

// ============================================================================
// Empty, degenerate, reduced, manifold, and edge-case tests
// ============================================================================

// Per reorder_program.h: "If program has no parameter blocks, ReorderProgram
// returns {OrderingType::NATURAL, 0} without modifying program and skips the
// remaining checks."
TEST(ReorderProgramEmptyAndDegenerateTest,
     EmptyProgramReturnsNaturalZeroAndSkipsRemainingChecks) {
  double stray = 0.0;
  ParameterBlockOrdering non_empty_stray_ordering;
  non_empty_stray_ordering.AddElementToGroup(&stray, 0);
  const auto stray_before = non_empty_stray_ordering.group_to_elements();

  const std::vector<LinearSolverType> all_solvers = {DENSE_NORMAL_CHOLESKY,
                                                     DENSE_QR,
                                                     SPARSE_NORMAL_CHOLESKY,
                                                     DENSE_SCHUR,
                                                     SPARSE_SCHUR,
                                                     ITERATIVE_SCHUR,
                                                     CGNR};

  for (const LinearSolverType solver : all_solvers) {
    for (const SparseLinearAlgebraLibraryType library : {SUITE_SPARSE,
                                                         EIGEN_SPARSE,
                                                         ACCELERATE_SPARSE,
                                                         CUDA_SPARSE,
                                                         NO_SPARSE}) {
      for (const bool pass_stray_ordering : {false, true}) {
        ProblemImpl empty_problem;
        ReorderProgramOptions options =
            MakeReorderProgramOptions(solver, library, OrderingType::AMD);
        if (solver == CGNR) {
          // Intentionally leave residual_blocks_for_subset_preconditioner null
          // to verify remaining precondition checks are skipped.
          options.preconditioner_type = SUBSET;
          options.residual_blocks_for_subset_preconditioner = nullptr;
        } else if (solver == ITERATIVE_SCHUR) {
          options.preconditioner_type = CLUSTER_JACOBI;
        }
        options.dynamic_sparsity = true;

        const absl::StatusOr<ReorderProgramResult> result = ReorderProgram(
            options,
            pass_stray_ordering ? &non_empty_stray_ordering : nullptr,
            empty_problem.mutable_program());
        ASSERT_TRUE(result.ok())
            << LinearSolverTypeToString(solver) << " / "
            << SparseLinearAlgebraLibraryTypeToString(library) << ": "
            << result.status();
        EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
        EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
        EXPECT_TRUE(empty_problem.program().parameter_blocks().empty());
        EXPECT_TRUE(empty_problem.program().residual_blocks().empty());
        EXPECT_EQ(non_empty_stray_ordering.group_to_elements(), stray_before);
      }
    }
  }
}

// Program with 0 parameter blocks in program->parameter_blocks() but non-empty
// residual_blocks() (e.g. a residual referencing only removed constant blocks).
TEST(ReorderProgramEmptyAndDegenerateTest,
     EmptyParametersWithResidualLeavesProgramUnchanged) {
  ProblemImpl problem;
  double c = 0.0;
  problem.AddParameterBlock(&c, 1);
  problem.SetParameterBlockConstant(&c);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &c);

  Program program(problem.program());
  program.mutable_parameter_blocks()->clear();
  program.SetParameterOffsetsAndIndex();
  const ProgramSnapshot before = SnapshotProgram(program);

  ReorderProgramOptions options =
      MakeReorderProgramOptions(CGNR, EIGEN_SPARSE, OrderingType::AMD);
  options.preconditioner_type = SUBSET;
  options.residual_blocks_for_subset_preconditioner = nullptr;

  const absl::StatusOr<ReorderProgramResult> result =
      ReorderProgram(options, nullptr, &program);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
  EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
  ExpectProgramUnchanged(program, before);
}

TEST(ReorderProgramEmptyAndDegenerateTest,
     ParametersWithZeroResidualsNonSchurSolvers) {
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const OrderingType ordering_type :
         {OrderingType::AMD, OrderingType::NESDIS}) {
      if (!IsLibraryOrderingSupported(library, ordering_type)) {
        continue;
      }

      // SPARSE_NORMAL_CHOLESKY with 3 parameter blocks and 0 residuals.
      {
        ProblemImpl problem;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        problem.AddParameterBlock(&x, 1);
        problem.AddParameterBlock(&y, 1);
        problem.AddParameterBlock(&z, 1);
        ParameterBlockOrdering ordering;
        ordering.AddElementToGroup(&x, 0);
        ordering.AddElementToGroup(&y, 0);
        ordering.AddElementToGroup(&z, 0);

        Program* program = problem.mutable_program();
        const std::vector<ParameterBlock*> original_params =
            program->parameter_blocks();
        const ReorderProgramOptions options = MakeReorderProgramOptions(
            SPARSE_NORMAL_CHOLESKY, library, ordering_type);
        const absl::StatusOr<ReorderProgramResult> result =
            ReorderProgram(options, &ordering, program);
        ASSERT_TRUE(result.ok()) << result.status();
        EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
        EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
        EXPECT_THAT(program->parameter_blocks(),
                    UnorderedElementsAreArray(original_params));
        ExpectValidProgramOffsetsAndIndices(*program);
      }

      // CGNR + SUBSET with 3 parameter blocks and 0 residuals.
      {
        ProblemImpl problem;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        problem.AddParameterBlock(&x, 1);
        problem.AddParameterBlock(&y, 1);
        problem.AddParameterBlock(&z, 1);
        const std::unordered_set<ResidualBlockId> bottom;

        Program* program = problem.mutable_program();
        const std::vector<ParameterBlock*> original_params =
            program->parameter_blocks();
        ReorderProgramOptions options =
            MakeReorderProgramOptions(CGNR, library, ordering_type);
        options.preconditioner_type = SUBSET;
        options.residual_blocks_for_subset_preconditioner = &bottom;
        const absl::StatusOr<ReorderProgramResult> result =
            ReorderProgram(options, nullptr, program);
        ASSERT_TRUE(result.ok()) << result.status();
        EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
        EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
        EXPECT_THAT(program->parameter_blocks(),
                    UnorderedElementsAreArray(original_params));
        ExpectValidProgramOffsetsAndIndices(*program);
      }
    }
  }
}

// Orphan parameter block in the SECOND (Schur complement) elimination group.
TEST(ReorderProgramEmptyAndDegenerateTest,
     SchurSolverWithOrphanSecondGroupParameterBlock) {
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const OrderingType ordering_type :
         {OrderingType::AMD, OrderingType::NESDIS}) {
      if (!IsLibraryOrderingSupported(library, ordering_type)) {
        continue;
      }
      ProblemImpl problem;
      double f1 = 0.0;
      double f_orphan = 0.0;
      double e1 = 0.0;
      double e2 = 0.0;
      problem.AddParameterBlock(&f1, 1);
      problem.AddParameterBlock(&f_orphan, 1);
      problem.AddParameterBlock(&e1, 1);
      problem.AddParameterBlock(&e2, 1);
      problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e2, &f1);
      problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e1, &f1);

      ParameterBlockOrdering ordering;
      ordering.AddElementToGroup(&e1, 0);
      ordering.AddElementToGroup(&e2, 0);
      ordering.AddElementToGroup(&f1, 1);
      ordering.AddElementToGroup(&f_orphan, 1);

      Program* program = problem.mutable_program();
      const std::vector<ParameterBlock*> original_params =
          program->parameter_blocks();
      const std::vector<ResidualBlock*> original_residuals =
          program->residual_blocks();
      const ReorderProgramOptions options =
          MakeReorderProgramOptions(SPARSE_SCHUR, library, ordering_type);
      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, &ordering, program);
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
      EXPECT_THAT(program->parameter_blocks(),
                  UnorderedElementsAreArray(original_params));
      ExpectValidProgramOffsetsAndIndices(*program);
      ExpectFirstGroupIsIndependentSet(*program, ordering);
      ExpectSchurResidualOrdering(*program, 2, original_residuals);
    }
  }
}

TEST(ReorderProgramEmptyAndDegenerateTest, SingleParameterBlockAllSolvers) {
  const std::vector<SparseLinearAlgebraLibraryType> libraries =
      AllFillReducingLibraries();
  const SparseLinearAlgebraLibraryType library =
      libraries.empty() ? NO_SPARSE : libraries.front();

  for (const LinearSolverType solver : {DENSE_NORMAL_CHOLESKY,
                                        DENSE_QR,
                                        SPARSE_NORMAL_CHOLESKY,
                                        DENSE_SCHUR,
                                        SPARSE_SCHUR,
                                        ITERATIVE_SCHUR,
                                        CGNR}) {
    ProblemImpl problem;
    double x = 0.0;
    problem.AddParameterBlock(&x, 1);
    const ResidualBlockId r0 =
        problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
    ParameterBlockOrdering ordering;
    ordering.AddElementToGroup(&x, 0);
    const std::unordered_set<ResidualBlockId> bottom = {r0};

    ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, library, OrderingType::AMD);
    if (solver == CGNR) {
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;
    }

    Program* program = problem.mutable_program();
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok())
        << LinearSolverTypeToString(solver) << ": " << result.status();
    const OrderingType expected_ordering =
        (libraries.empty() && (solver == SPARSE_NORMAL_CHOLESKY ||
                               solver == SPARSE_SCHUR || solver == CGNR))
            ? OrderingType::AMD
            : OrderingType::NATURAL;
    EXPECT_EQ(result->linear_solver_ordering_type, expected_ordering);
    EXPECT_EQ(result->subset_preconditioner_start_row_block, 0);
    EXPECT_THAT(UserStates(program->parameter_blocks()), ElementsAre(&x));
    if (IsSchurType(solver) ||
        (!libraries.empty() &&
         (solver == SPARSE_NORMAL_CHOLESKY || solver == CGNR))) {
      ExpectValidProgramOffsetsAndIndices(*program);
    }
  }
}

// Parameter blocks with varying sizes and a SubsetManifold (AmbientSize !=
// TangentSize) must produce synchronized state_offset and delta_offset.
TEST(ReorderProgramEmptyAndDegenerateTest,
     VaryingBlockSizesAndManifoldSynchronizesOffsetsAndIndices) {
  class SizedBinary24 : public MockCostFunctionBase<2, 2, 4> {};
  class SizedBinary34 : public MockCostFunctionBase<2, 3, 4> {};
  class SizedBinary13 : public MockCostFunctionBase<2, 1, 3> {};

  const std::vector<SparseLinearAlgebraLibraryType> libraries =
      AllFillReducingLibraries();
  const SparseLinearAlgebraLibraryType library =
      libraries.empty() ? NO_SPARSE : libraries.front();
  std::vector<LinearSolverType> solvers = {
      DENSE_SCHUR, SPARSE_SCHUR, ITERATIVE_SCHUR};
  if (!libraries.empty()) {
    solvers.push_back(SPARSE_NORMAL_CHOLESKY);
    solvers.push_back(CGNR);
  }

  for (const LinearSolverType solver : solvers) {
    ProblemImpl problem;
    double p4[4] = {};
    double p3[3] = {};
    double p2[2] = {};
    double p1[1] = {};

    problem.AddParameterBlock(p4, 4, new SubsetManifold(4, {0}));
    problem.AddParameterBlock(p3, 3);
    problem.AddParameterBlock(p2, 2);
    problem.AddParameterBlock(p1, 1);

    const ResidualBlockId r0 =
        problem.AddResidualBlock(new SizedBinary24(), nullptr, p2, p4);
    problem.AddResidualBlock(new SizedBinary34(), nullptr, p3, p4);
    const ResidualBlockId r2 =
        problem.AddResidualBlock(new SizedBinary13(), nullptr, p1, p3);

    ParameterBlockOrdering ordering;
    ordering.AddElementToGroup(p2, 0);
    ordering.AddElementToGroup(p1, 0);
    ordering.AddElementToGroup(p4, 1);
    ordering.AddElementToGroup(p3, 1);

    const std::unordered_set<ResidualBlockId> bottom = {r0, r2};
    ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, library, OrderingType::AMD);
    if (solver == CGNR) {
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;
    }

    Program* program = problem.mutable_program();
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    ASSERT_TRUE(result.ok())
        << LinearSolverTypeToString(solver) << ": " << result.status();
    ExpectValidProgramOffsetsAndIndices(*program);
    // Verify ambient vs tangent offset divergence actually occurred.
    const ParameterBlock* last = program->parameter_blocks().back();
    EXPECT_EQ(last->state_offset() + last->Size(), 10);
    EXPECT_EQ(last->delta_offset() + last->TangentSize(), 9);
  }
}

// Unindexed parameters (-1) fail fast in CreateJacobianBlockSparsityTranspose
// rather than indexing out of bounds during sparse normal-equations ordering.
TEST(ReorderProgramDeathTest, RejectsUnindexedParametersInNormalEquations) {
  const std::vector<SparseLinearAlgebraLibraryType> libraries =
      AllFillReducingLibraries();
  if (libraries.empty()) {
    GTEST_SKIP() << "No sparse library with standalone ordering enabled.";
  }

  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  problem.AddParameterBlock(&x, 1);
  problem.AddParameterBlock(&y, 1);
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);

  Program* program = problem.mutable_program();
  for (ParameterBlock* pb : *program->mutable_parameter_blocks()) {
    pb->set_index(-1);
  }

  const ReorderProgramOptions options = MakeReorderProgramOptions(
      SPARSE_NORMAL_CHOLESKY, libraries.front(), OrderingType::AMD);
  EXPECT_DEATH_IF_SUPPORTED((void)ReorderProgram(options, nullptr, program),
                            "Program::SetParameterOffsetsAndIndex");
}

// Reduced program created via Program::CreateReducedProgram, where constant
// parameter blocks are stripped from program->parameter_blocks() and carry
// index() == -1 while still referenced by residual blocks.
TEST(ReorderProgramEmptyAndDegenerateTest, ReducedProgramWithConstantBlocks) {
  class ZeroUnaryCostFunction : public SizedCostFunction<2, 1> {
   public:
    bool Evaluate(double const* const* parameters,
                  double* residuals,
                  double** jacobians) const final {
      residuals[0] = 0.0;
      residuals[1] = 0.0;
      return true;
    }
  };

  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const LinearSolverType solver : {DENSE_SCHUR,
                                          SPARSE_SCHUR,
                                          ITERATIVE_SCHUR,
                                          SPARSE_NORMAL_CHOLESKY,
                                          CGNR}) {
      ProblemImpl problem;
      double c = 0.0;
      double f[4] = {};
      constexpr int kCenter = 1;
      double e[3] = {};

      problem.AddParameterBlock(&c, 1);
      problem.SetParameterBlockConstant(&c);
      for (double& cam : f) {
        problem.AddParameterBlock(&cam, 1);
      }
      for (double& pt : e) {
        problem.AddParameterBlock(&pt, 1);
      }

      // Residual touching only constant block (stripped by
      // CreateReducedProgram).
      problem.AddResidualBlock(new ZeroUnaryCostFunction(), nullptr, &c);
      // Trailing residual touching constant block and a single f-block (keeps
      // the camera Schur complement a pure star centered at f[kCenter]).
      problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &c, &f[0]);

      std::unordered_set<ResidualBlockId> bottom;
      int e_idx = 0;
      for (int i = 0; i < 4; ++i) {
        if (i != kCenter) {
          bottom.insert(problem.AddResidualBlock(
              new TernaryCostFunction(), nullptr, &c, &e[e_idx], &f[kCenter]));
          bottom.insert(problem.AddResidualBlock(
              new TernaryCostFunction(), nullptr, &c, &e[e_idx], &f[i]));
          ++e_idx;
        }
      }

      std::vector<double*> removed;
      double fixed_cost = 0.0;
      std::string error;
      auto reduced =
          problem.program().CreateReducedProgram(&removed, &fixed_cost, &error);
      ASSERT_NE(reduced, nullptr) << error;
      ASSERT_EQ(reduced->NumParameterBlocks(), 7);

      ParameterBlockOrdering ordering;
      for (double& pt : e) {
        ordering.AddElementToGroup(&pt, 0);
      }
      for (double& cam : f) {
        ordering.AddElementToGroup(&cam, 1);
      }

      const std::vector<ResidualBlock*> original_residuals =
          reduced->residual_blocks();
      ReorderProgramOptions options =
          MakeReorderProgramOptions(solver, library, OrderingType::AMD);
      if (solver == CGNR) {
        options.preconditioner_type = SUBSET;
        options.residual_blocks_for_subset_preconditioner = &bottom;
      }

      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, &ordering, reduced.get());
      ASSERT_TRUE(result.ok())
          << LinearSolverTypeToString(solver) << " / "
          << SparseLinearAlgebraLibraryTypeToString(library) << ": "
          << result.status();
      ExpectValidProgramOffsetsAndIndices(*reduced);
      if (IsSchurType(solver)) {
        ExpectFirstGroupIsIndependentSet(*reduced, ordering);
        ExpectSchurResidualOrdering(*reduced, 3, original_residuals);
        if (solver == SPARSE_SCHUR) {
          EXPECT_EQ(reduced->parameter_blocks().back()->user_state(),
                    &f[kCenter]);
        }
      } else if (solver == CGNR) {
        ExpectSubsetPartition(*reduced,
                              bottom,
                              result->subset_preconditioner_start_row_block,
                              original_residuals);
      }
    }
  }
}

// Duplicate / parallel residual blocks connecting the same parameter pairs.
TEST(ReorderProgramEmptyAndDegenerateTest, ParallelResidualBlocks) {
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    ProblemImpl problem;
    double p[5] = {};
    constexpr int kCenter = 2;
    for (double& param : p) {
      problem.AddParameterBlock(&param, 1);
    }
    for (int i = 0; i < 5; ++i) {
      if (i != kCenter) {
        // Add three parallel residuals per star edge.
        for (int rep = 0; rep < 3; ++rep) {
          problem.AddResidualBlock(
              new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]);
        }
      }
    }

    Program* program = problem.mutable_program();
    const ReorderProgramOptions options = MakeReorderProgramOptions(
        SPARSE_NORMAL_CHOLESKY, library, OrderingType::AMD);
    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, nullptr, program);
    ASSERT_TRUE(result.ok()) << result.status();
    EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
    EXPECT_EQ(program->parameter_blocks().back()->user_state(), &p[kCenter]);
    ExpectValidProgramOffsetsAndIndices(*program);
  }
}

// Multi-threaded ordering (max_num_threads > 1) produces valid results.
TEST(ReorderProgramEmptyAndDegenerateTest, MultiThreadedOrderingSucceeds) {
  for (const SparseLinearAlgebraLibraryType library :
       AllFillReducingLibraries()) {
    for (const OrderingType ordering_type :
         {OrderingType::AMD, OrderingType::NESDIS}) {
      if (!IsLibraryOrderingSupported(library, ordering_type)) {
        continue;
      }
      ProblemImpl problem;
      double p[5] = {};
      constexpr int kCenter = 2;
      for (double& param : p) {
        problem.AddParameterBlock(&param, 1);
      }
      std::vector<const double*> leaves;
      for (int i = 0; i < 5; ++i) {
        if (i != kCenter) {
          leaves.push_back(&p[i]);
          problem.AddResidualBlock(
              new BinaryCostFunction(), nullptr, &p[kCenter], &p[i]);
        }
      }

      Program* program = problem.mutable_program();
      ReorderProgramOptions options = MakeReorderProgramOptions(
          SPARSE_NORMAL_CHOLESKY, library, ordering_type);
      options.max_num_threads = 4;

      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, nullptr, program);
      ASSERT_TRUE(result.ok()) << result.status();
      EXPECT_EQ(result->linear_solver_ordering_type, OrderingType::NATURAL);
      ExpectZeroFillInStarOrdering(*program, &p[kCenter], leaves);
      ExpectValidProgramOffsetsAndIndices(*program);
    }
  }
}

#ifdef CERES_NO_MKL
// When MKL_SPARSE is requested in a build without MKL, ReorderProgram forwards
// the backend's UnimplementedError.
TEST(ReorderProgramEmptyAndDegenerateTest,
     UncompiledMklSparseReturnsUnimplemented) {
  for (const LinearSolverType solver :
       {SPARSE_NORMAL_CHOLESKY, SPARSE_SCHUR, CGNR}) {
    ProblemImpl problem;
    double f1 = 0.0;
    double f2 = 0.0;
    double e = 0.0;
    problem.AddParameterBlock(&f1, 1);
    problem.AddParameterBlock(&f2, 1);
    problem.AddParameterBlock(&e, 1);
    const ResidualBlockId r0 =
        problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e, &f1);
    problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e, &f2);
    ParameterBlockOrdering ordering;
    ordering.AddElementToGroup(&e, 0);
    ordering.AddElementToGroup(&f1, 1);
    ordering.AddElementToGroup(&f2, 1);
    const std::unordered_set<ResidualBlockId> bottom = {r0};

    Program* program = problem.mutable_program();
    program->SetParameterOffsetsAndIndex();

    ReorderProgramOptions options =
        MakeReorderProgramOptions(solver, MKL_SPARSE, OrderingType::NESDIS);
    if (solver == CGNR) {
      options.preconditioner_type = SUBSET;
      options.residual_blocks_for_subset_preconditioner = &bottom;
    }

    const absl::StatusOr<ReorderProgramResult> result =
        ReorderProgram(options, &ordering, program);
    EXPECT_EQ(result.status().code(), absl::StatusCode::kUnimplemented)
        << LinearSolverTypeToString(solver) << ": " << result.status();
  }
}

// Even without MKL compiled in, MKL_SPARSE should succeed when column ordering
// is skipped (NATURAL or dynamic_sparsity) or for solvers that do not perform
// sparse column ordering.
TEST(ReorderProgramEmptyAndDegenerateTest,
     UncompiledMklSparseSucceedsWhenColumnOrderingSkipped) {
  for (const bool dynamic_sparsity : {false, true}) {
    const OrderingType req =
        dynamic_sparsity ? OrderingType::NESDIS : OrderingType::NATURAL;
    for (const LinearSolverType solver : {SPARSE_NORMAL_CHOLESKY,
                                          SPARSE_SCHUR,
                                          CGNR,
                                          DENSE_SCHUR,
                                          ITERATIVE_SCHUR,
                                          DENSE_QR,
                                          DENSE_NORMAL_CHOLESKY}) {
      ProblemImpl problem;
      double f1 = 0.0;
      double f2 = 0.0;
      double e = 0.0;
      problem.AddParameterBlock(&f1, 1);
      problem.AddParameterBlock(&f2, 1);
      problem.AddParameterBlock(&e, 1);
      const ResidualBlockId r0 =
          problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e, &f1);
      problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &e, &f2);
      ParameterBlockOrdering ordering;
      ordering.AddElementToGroup(&e, 0);
      ordering.AddElementToGroup(&f1, 1);
      ordering.AddElementToGroup(&f2, 1);
      const std::unordered_set<ResidualBlockId> bottom = {r0};

      ReorderProgramOptions options =
          MakeReorderProgramOptions(solver, MKL_SPARSE, req);
      options.dynamic_sparsity = dynamic_sparsity;
      if (solver == CGNR) {
        options.preconditioner_type = SUBSET;
        options.residual_blocks_for_subset_preconditioner = &bottom;
      }

      const absl::StatusOr<ReorderProgramResult> result =
          ReorderProgram(options, &ordering, problem.mutable_program());
      ASSERT_TRUE(result.ok())
          << LinearSolverTypeToString(solver) << " dynamic=" << dynamic_sparsity
          << ": " << result.status();
    }
  }
}
#endif  // CERES_NO_MKL

TEST(DefaultLinearSolverOrderingType, IsNesdisForMklSparse) {
  EXPECT_EQ(DefaultLinearSolverOrderingType(MKL_SPARSE), NESDIS);
}

TEST(DefaultLinearSolverOrderingType, IsAmdForOtherLibraries) {
  for (const SparseLinearAlgebraLibraryType type : {SUITE_SPARSE,
                                                    EIGEN_SPARSE,
                                                    ACCELERATE_SPARSE,
                                                    CUDA_SPARSE,
                                                    NO_SPARSE}) {
    EXPECT_EQ(DefaultLinearSolverOrderingType(type), AMD)
        << SparseLinearAlgebraLibraryTypeToString(type);
  }
}

}  // namespace internal
}  // namespace ceres
