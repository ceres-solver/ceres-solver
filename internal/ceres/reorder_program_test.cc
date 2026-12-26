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

#include <deque>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "ceres/internal/config.h"
#include "ceres/ordered_groups.h"
#include "ceres/parameter_block.h"
#include "ceres/problem.h"
#include "ceres/problem_impl.h"
#include "ceres/program.h"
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

  Program* program = problem.mutable_program();
  ParameterBlock* constant_block = program->parameter_blocks()[0];
  // Reduced programs omit constant parameter blocks, so
  // SetParameterOffsetsAndIndex assigns them index -1.
  program->mutable_parameter_blocks()->erase(
      program->mutable_parameter_blocks()->begin());
  program->SetParameterOffsetsAndIndex();
  ASSERT_EQ(constant_block->index(), -1);

  const std::vector<ResidualBlock*>& residual_blocks =
      program->residual_blocks();
  std::vector<ResidualBlock*> expected_residual_blocks = {
      residual_blocks[2],  // c, x
      residual_blocks[3],  // x
      residual_blocks[0],  // c, y (trailing)
      residual_blocks[1],  // c only (trailing)
  };

  LexicographicallyOrderResidualBlocks(1, program);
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

#ifndef CERES_NO_SUITESPARSE
class ReorderProgramForSparseCholeskyUsingSuiteSparseTest
    : public ::testing::Test {
 protected:
  void SetUp() override {
    problem_.AddResidualBlock(new UnaryCostFunction(), nullptr, &x_);
    problem_.AddResidualBlock(new BinaryCostFunction(), nullptr, &z_, &x_);
    problem_.AddResidualBlock(new BinaryCostFunction(), nullptr, &z_, &y_);
    problem_.AddResidualBlock(new UnaryCostFunction(), nullptr, &z_);
    problem_.AddResidualBlock(new BinaryCostFunction(), nullptr, &x_, &y_);
    problem_.AddResidualBlock(new UnaryCostFunction(), nullptr, &y_);
  }

  void ComputeAndValidateOrdering(
      const ParameterBlockOrdering& linear_solver_ordering) {
    Program* program = problem_.mutable_program();
    std::vector<ParameterBlock*> unordered_parameter_blocks =
        program->parameter_blocks();

    std::string error;
    ASSERT_TRUE(ReorderProgramForSparseCholesky(ceres::SUITE_SPARSE,
                                                ceres::AMD,
                                                linear_solver_ordering,
                                                0, /* use all rows */
                                                1,
                                                program,
                                                &error))
        << error;
    EXPECT_THAT(program->parameter_blocks(),
                UnorderedElementsAreArray(unordered_parameter_blocks));
  }

  ProblemImpl problem_;
  double x_;
  double y_;
  double z_;
};

TEST_F(ReorderProgramForSparseCholeskyUsingSuiteSparseTest,
       EverythingInGroupZero) {
  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(&x_, 0);
  linear_solver_ordering.AddElementToGroup(&y_, 0);
  linear_solver_ordering.AddElementToGroup(&z_, 0);

  ComputeAndValidateOrdering(linear_solver_ordering);
}

TEST_F(ReorderProgramForSparseCholeskyUsingSuiteSparseTest, ContiguousGroups) {
  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(&x_, 0);
  linear_solver_ordering.AddElementToGroup(&y_, 1);
  linear_solver_ordering.AddElementToGroup(&z_, 2);

  ComputeAndValidateOrdering(linear_solver_ordering);
}

TEST_F(ReorderProgramForSparseCholeskyUsingSuiteSparseTest, GroupsWithGaps) {
  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(&x_, 0);
  linear_solver_ordering.AddElementToGroup(&y_, 2);
  linear_solver_ordering.AddElementToGroup(&z_, 2);

  ComputeAndValidateOrdering(linear_solver_ordering);
}

TEST_F(ReorderProgramForSparseCholeskyUsingSuiteSparseTest,
       NonContiguousStartingAtTwo) {
  ParameterBlockOrdering linear_solver_ordering;
  linear_solver_ordering.AddElementToGroup(&x_, 2);
  linear_solver_ordering.AddElementToGroup(&y_, 4);
  linear_solver_ordering.AddElementToGroup(&z_, 4);

  ComputeAndValidateOrdering(linear_solver_ordering);
}

// With three groups under SUITE_SPARSE AMD, CAMD must respect the relative
// order of the f_block groups even when unconstrained AMD would eliminate the
// star center last to avoid fill-in.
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
  for (int i = 0; i < 4; ++i) {
    problem.AddParameterBlock(&points[i], 1);
    ordering.AddElementToGroup(&points[i], 2);
    ordering.AddElementToGroup(&leaves[i], 10);
    problem.AddResidualBlock(
        new TernaryCostFunction(), nullptr, &points[i], &center, &leaves[i]);
  }

  std::string error;
  ASSERT_TRUE(ReorderProgramForSchurTypeLinearSolver(SPARSE_SCHUR,
                                                     SUITE_SPARSE,
                                                     AMD,
                                                     problem.parameter_map(),
                                                     /*max_num_threads=*/1,
                                                     &ordering,
                                                     problem.mutable_program(),
                                                     &error))
      << error;

  const std::vector<const double*> ordered =
      UserStates(problem.program().parameter_blocks());
  ASSERT_EQ(ordered.size(), 9);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(ordering.GroupId(const_cast<double*>(ordered[i])), 2);
  }
  EXPECT_EQ(ordered[4], &center);
  for (int i = 5; i < 9; ++i) {
    EXPECT_EQ(ordering.GroupId(const_cast<double*>(ordered[i])), 10);
  }
}
#endif  // CERES_NO_SUITESPARSE

namespace {

// The sparse linear algebra libraries for which Ceres computes the fill
// reducing ordering of the normal equations without constraining it by the
// ordering groups.
std::vector<SparseLinearAlgebraLibraryType> UnconstrainedOrderingLibraries() {
  std::vector<SparseLinearAlgebraLibraryType> libraries;
#ifdef CERES_USE_EIGEN_SPARSE
  libraries.push_back(EIGEN_SPARSE);
#endif  // CERES_USE_EIGEN_SPARSE
#ifndef CERES_NO_MKL
  libraries.push_back(MKL_SPARSE);
#endif  // CERES_NO_MKL
  return libraries;
}

// The sparse linear algebra libraries for which Ceres pre-orders the columns
// of the Schur complement.
std::vector<SparseLinearAlgebraLibraryType> SchurOrderingLibraries() {
  std::vector<SparseLinearAlgebraLibraryType> libraries =
      UnconstrainedOrderingLibraries();
#ifndef CERES_NO_SUITESPARSE
  libraries.push_back(SUITE_SPARSE);
#endif  // CERES_NO_SUITESPARSE
  return libraries;
}

using LibraryAndOrderingType =
    std::tuple<SparseLinearAlgebraLibraryType, LinearSolverOrderingType>;

std::string LibraryAndOrderingTypeToString(
    const ::testing::TestParamInfo<LibraryAndOrderingType>& info) {
  return std::string(
             SparseLinearAlgebraLibraryTypeToString(std::get<0>(info.param))) +
         "_" + LinearSolverOrderingTypeToString(std::get<1>(info.param));
}

}  // namespace

class FillReducingOrderingTest
    : public ::testing::TestWithParam<LibraryAndOrderingType> {};

// Eliminating the center of a star first fills in the whole matrix, whereas
// eliminating it last causes no fill-in. The center sits in the middle of the
// program so that neither the identity nor its reversal moves it last.
TEST_P(FillReducingOrderingTest, EliminatesStarCenterLast) {
  const auto [library, ordering_type] = GetParam();
#ifdef CERES_NO_EIGEN_METIS
  if (library == EIGEN_SPARSE && ordering_type == NESDIS) {
    GTEST_SKIP() << "Eigen nested dissection requires METIS.";
  }
#endif  // CERES_NO_EIGEN_METIS
  constexpr int kNumParameterBlocks = 5;
  constexpr int kCenter = 2;
  ProblemImpl problem;
  double parameters[kNumParameterBlocks];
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
  std::string error;
  ASSERT_TRUE(ReorderProgramForSparseCholesky(
      library, ordering_type, ordering, 0, 1, program, &error))
      << error;
  EXPECT_EQ(program->parameter_blocks().back()->user_state(),
            &parameters[kCenter]);
}

// A bundle adjustment problem, whose points SPARSE_SCHUR eliminates.
class SchurOrderingTest
    : public ::testing::TestWithParam<LibraryAndOrderingType> {
 protected:
  static constexpr int kNumCameras = 4;

  void SetUp() override {
#ifdef CERES_NO_EIGEN_METIS
    if (std::get<0>(GetParam()) == EIGEN_SPARSE &&
        std::get<1>(GetParam()) == NESDIS) {
      GTEST_SKIP() << "Eigen nested dissection requires METIS.";
    }
#endif  // CERES_NO_EIGEN_METIS
#ifdef CERES_NO_CHOLMOD_PARTITION
    if (std::get<0>(GetParam()) == SUITE_SPARSE &&
        std::get<1>(GetParam()) == NESDIS) {
      GTEST_SKIP()
          << "SuiteSparse nested dissection requires CHOLMOD partition.";
    }
#endif  // CERES_NO_CHOLMOD_PARTITION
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
    EXPECT_TRUE(AreJacobianColumnsOrdered(
        SPARSE_SCHUR, IDENTITY, library, ordering_type));
    std::string error;
    ASSERT_TRUE(
        ReorderProgramForSchurTypeLinearSolver(SPARSE_SCHUR,
                                               library,
                                               ordering_type,
                                               problem_.parameter_map(),
                                               1,
                                               &ordering_,
                                               problem_.mutable_program(),
                                               &error))
        << error;
  }

  const std::vector<ParameterBlock*>& parameter_blocks() const {
    return problem_.program().parameter_blocks();
  }

  ProblemImpl problem_;
  double cameras_[kNumCameras];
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

// There is nothing to order if every parameter block is eliminated.
TEST_P(SchurOrderingTest, AcceptsProblemWithoutSchurBlocks) {
  const auto [library, ordering_type] = GetParam();
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &x);
  problem.AddResidualBlock(new UnaryCostFunction(), nullptr, &y);

  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&x, 0);
  ordering.AddElementToGroup(&y, 0);

  std::string error;
  ASSERT_TRUE(ReorderProgramForSchurTypeLinearSolver(SPARSE_SCHUR,
                                                     library,
                                                     ordering_type,
                                                     problem.parameter_map(),
                                                     1,
                                                     &ordering,
                                                     problem.mutable_program(),
                                                     &error))
      << error;
  EXPECT_THAT(UserStates(problem.program().parameter_blocks()),
              UnorderedElementsAreArray({&x, &y}));
  EXPECT_EQ(ordering.GroupSize(0), 2);
}

INSTANTIATE_TEST_SUITE_P(
    Unconstrained,
    FillReducingOrderingTest,
    ::testing::Combine(::testing::ValuesIn(UnconstrainedOrderingLibraries()),
                       ::testing::Values(AMD, NESDIS)),
    LibraryAndOrderingTypeToString);

INSTANTIATE_TEST_SUITE_P(
    Unconstrained,
    SchurOrderingTest,
    ::testing::Combine(::testing::ValuesIn(SchurOrderingLibraries()),
                       ::testing::Values(AMD, NESDIS)),
    LibraryAndOrderingTypeToString);

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FillReducingOrderingTest);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SchurOrderingTest);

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

// Three parameter blocks coupled pairwise by residual blocks, so that each
// fill reducing ordering has a nonempty graph to order.
class ReorderProgramDeathTest : public ::testing::Test {
 protected:
  void SetUp() override {
    problem_.AddResidualBlock(new BinaryCostFunction(), nullptr, &x_, &y_);
    problem_.AddResidualBlock(new BinaryCostFunction(), nullptr, &y_, &z_);
    problem_.AddResidualBlock(new BinaryCostFunction(), nullptr, &z_, &x_);
    for (double* parameter_block : {&x_, &y_, &z_}) {
      parameter_block_ordering_.AddElementToGroup(parameter_block, 0);
    }
  }

  ProblemImpl problem_;
  ParameterBlockOrdering parameter_block_ordering_;
  double x_ = 0.0;
  double y_ = 0.0;
  double z_ = 0.0;
};

TEST_F(ReorderProgramDeathTest, AreJacobianColumnsOrderedRejectsAuto) {
  EXPECT_DEATH_IF_SUPPORTED(
      AreJacobianColumnsOrdered(SPARSE_SCHUR, IDENTITY, EIGEN_SPARSE, AUTO),
      "AUTO");
}

TEST_F(ReorderProgramDeathTest, ReorderProgramForSparseCholeskyRejectsAuto) {
  std::string error;
  EXPECT_DEATH_IF_SUPPORTED(
      ReorderProgramForSparseCholesky(EIGEN_SPARSE,
                                      AUTO,
                                      parameter_block_ordering_,
                                      /*start_row_block=*/0,
                                      /*max_num_threads=*/1,
                                      problem_.mutable_program(),
                                      &error),
      "AUTO");
}

TEST_F(ReorderProgramDeathTest,
       ReorderProgramForSchurTypeLinearSolverRejectsAuto) {
  std::string error;
  EXPECT_DEATH_IF_SUPPORTED(
      ReorderProgramForSchurTypeLinearSolver(SPARSE_SCHUR,
                                             EIGEN_SPARSE,
                                             AUTO,
                                             problem_.parameter_map(),
                                             /*max_num_threads=*/1,
                                             &parameter_block_ordering_,
                                             problem_.mutable_program(),
                                             &error),
      "AUTO");
}

TEST(ReorderProgramForSparseCholesky,
     LeavesParameterBlocksUnchangedForAccelerateAndCuda) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&x, 0);
  ordering.AddElementToGroup(&y, 0);

  const std::vector<const double*> before =
      UserStates(problem.program().parameter_blocks());
  for (const SparseLinearAlgebraLibraryType library :
       {ACCELERATE_SPARSE, CUDA_SPARSE}) {
    std::string error;
    EXPECT_TRUE(ReorderProgramForSparseCholesky(
        library, AMD, ordering, 0, 1, problem.mutable_program(), &error))
        << error;
    EXPECT_EQ(UserStates(problem.program().parameter_blocks()), before);
  }
}

TEST(ReorderProgramForSparseCholesky, RejectsNoSparseWithoutModifyingProgram) {
  ProblemImpl problem;
  double x = 0.0;
  double y = 0.0;
  problem.AddResidualBlock(new BinaryCostFunction(), nullptr, &x, &y);
  ParameterBlockOrdering ordering;
  ordering.AddElementToGroup(&x, 0);
  ordering.AddElementToGroup(&y, 0);

  const std::vector<const double*> before =
      UserStates(problem.program().parameter_blocks());
  std::string error;
  EXPECT_FALSE(ReorderProgramForSparseCholesky(
      NO_SPARSE, AMD, ordering, 0, 1, problem.mutable_program(), &error));
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(UserStates(problem.program().parameter_blocks()), before);
}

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
