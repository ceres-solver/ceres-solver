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
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "Eigen/SparseCore"
#include "absl/strings/str_format.h"
#include "ceres/graph.h"
#include "ceres/ordered_groups.h"
#include "ceres/parameter_block.h"
#include "ceres/problem_impl.h"
#include "ceres/program.h"
#include "ceres/sized_cost_function.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::internal {

void PrintTo(const SchurOrdering& ordering, std::ostream* os) {
  *os << "{independent_set_size: " << ordering.independent_set_size
      << ", parameter_blocks: "
      << ::testing::PrintToString(ordering.parameter_blocks) << "}";
}

namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::ExplainMatchResult;
using ::testing::IsEmpty;
using ::testing::Pair;
using ::testing::StringMatchResultListener;
using ::testing::UnorderedElementsAre;

std::vector<int> ColumnRows(const Eigen::SparseMatrix<int>& matrix, int col) {
  std::vector<int> rows;
  for (Eigen::SparseMatrix<int>::InnerIterator it(matrix, col); it; ++it) {
    rows.push_back(static_cast<int>(it.row()));
  }
  return rows;
}

std::vector<int> StoredValues(const Eigen::SparseMatrix<int>& matrix) {
  std::vector<int> values;
  values.reserve(matrix.nonZeros());
  for (int col = 0; col < matrix.outerSize(); ++col) {
    for (Eigen::SparseMatrix<int>::InnerIterator it(matrix, col); it; ++it) {
      values.push_back(it.value());
    }
  }
  return values;
}

MATCHER_P2(SchurOrderingIs, independent_set_size_matcher, blocks_matcher, "") {
  bool ok = true;
  StringMatchResultListener size_listener;
  if (!ExplainMatchResult(independent_set_size_matcher,
                          arg.independent_set_size,
                          &size_listener)) {
    *result_listener << "independent_set_size " << size_listener.str();
    ok = false;
  }
  StringMatchResultListener blocks_listener;
  if (!ExplainMatchResult(
          blocks_matcher, arg.parameter_blocks, &blocks_listener)) {
    if (!ok) {
      *result_listener << "; ";
    }
    *result_listener << "parameter_blocks " << blocks_listener.str();
    ok = false;
  }
  return ok;
}

template <int M, int... Ns>
class DummyCostFunction : public SizedCostFunction<M, Ns...> {
  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const final {
    std::fill_n(residuals, M, 0.0);
    return true;
  }
};

class FourBlockProblemTest : public ::testing::Test {
 protected:
  void SetUp() final {
    // The explicit calls to AddParameterBlock are necessary because
    // the below tests depend on the specific numbering of the
    // parameter blocks.
    problem_.AddParameterBlock(x_, 3);
    problem_.AddParameterBlock(y_, 4);
    problem_.AddParameterBlock(z_, 5);
    problem_.AddParameterBlock(w_, 6);

    problem_.AddResidualBlock(new DummyCostFunction<2, 3>, nullptr, x_);
    problem_.AddResidualBlock(new DummyCostFunction<6, 5, 4>, nullptr, z_, y_);
    problem_.AddResidualBlock(new DummyCostFunction<3, 3, 5>, nullptr, x_, z_);
    problem_.AddResidualBlock(new DummyCostFunction<7, 5, 3>, nullptr, z_, x_);
    problem_.AddResidualBlock(
        new DummyCostFunction<1, 5, 3, 6>, nullptr, z_, x_, w_);
  }

  ProblemImpl problem_;
  double x_[3] = {};
  double y_[4] = {};
  double z_[5] = {};
  double w_[6] = {};
};

class CreateHessianGraphTest : public FourBlockProblemTest {};
class CreateHessianBlockSparsityTest : public FourBlockProblemTest {};
class CreateHessianBlockSparsityDeathTest : public FourBlockProblemTest {};
class ComputeSchurOrderingTest : public FourBlockProblemTest {};
class ComputeRecursiveIndependentSetOrderingTest : public FourBlockProblemTest {
};

TEST_F(CreateHessianGraphTest, NoFixed) {
  const Program& program = problem_.program();
  const std::vector<ParameterBlock*>& parameter_blocks =
      program.parameter_blocks();
  const Graph<ParameterBlock*> graph = CreateHessianGraph(program);

  EXPECT_THAT(graph.vertices(),
              UnorderedElementsAre(parameter_blocks[0],
                                   parameter_blocks[1],
                                   parameter_blocks[2],
                                   parameter_blocks[3]));
  EXPECT_THAT(graph.Neighbors(parameter_blocks[0]),
              UnorderedElementsAre(parameter_blocks[2], parameter_blocks[3]));
  EXPECT_THAT(graph.Neighbors(parameter_blocks[1]),
              UnorderedElementsAre(parameter_blocks[2]));
  EXPECT_THAT(
      graph.Neighbors(parameter_blocks[2]),
      UnorderedElementsAre(
          parameter_blocks[0], parameter_blocks[1], parameter_blocks[3]));
  EXPECT_THAT(graph.Neighbors(parameter_blocks[3]),
              UnorderedElementsAre(parameter_blocks[0], parameter_blocks[2]));
}

TEST_F(CreateHessianGraphTest, AllFixed) {
  problem_.SetParameterBlockConstant(x_);
  problem_.SetParameterBlockConstant(y_);
  problem_.SetParameterBlockConstant(z_);
  problem_.SetParameterBlockConstant(w_);

  const Graph<ParameterBlock*> graph = CreateHessianGraph(problem_.program());
  EXPECT_THAT(graph.vertices(), IsEmpty());
}

TEST_F(CreateHessianGraphTest, OneFixed) {
  problem_.SetParameterBlockConstant(x_);

  const Program& program = problem_.program();
  const std::vector<ParameterBlock*>& parameter_blocks =
      program.parameter_blocks();
  const Graph<ParameterBlock*> graph = CreateHessianGraph(program);

  EXPECT_THAT(
      graph.vertices(),
      UnorderedElementsAre(
          parameter_blocks[1], parameter_blocks[2], parameter_blocks[3]));
  EXPECT_THAT(graph.Neighbors(parameter_blocks[1]),
              UnorderedElementsAre(parameter_blocks[2]));
  EXPECT_THAT(graph.Neighbors(parameter_blocks[2]),
              UnorderedElementsAre(parameter_blocks[1], parameter_blocks[3]));
  EXPECT_THAT(graph.Neighbors(parameter_blocks[3]),
              UnorderedElementsAre(parameter_blocks[2]));
}

TEST_F(CreateHessianBlockSparsityTest, NoFixed) {
  Program* program = problem_.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> hessian =
      CreateHessianBlockSparsity(*program, /*start_row_block=*/0);
  ASSERT_EQ(hessian.rows(), 4);
  ASSERT_EQ(hessian.cols(), 4);
  EXPECT_THAT(StoredValues(hessian), Each(1));
  EXPECT_THAT(ColumnRows(hessian, 0), ElementsAre(0, 2, 3));
  EXPECT_THAT(ColumnRows(hessian, 1), ElementsAre(1, 2));
  EXPECT_THAT(ColumnRows(hessian, 2), ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(ColumnRows(hessian, 3), ElementsAre(0, 2, 3));
}

TEST_F(CreateHessianBlockSparsityTest, StartRowBlockSlicesTrailingResiduals) {
  Program* program = problem_.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> hessian =
      CreateHessianBlockSparsity(*program, /*start_row_block=*/3);
  ASSERT_EQ(hessian.rows(), 4);
  ASSERT_EQ(hessian.cols(), 4);
  EXPECT_THAT(StoredValues(hessian), Each(1));
  EXPECT_THAT(ColumnRows(hessian, 0), ElementsAre(0, 2, 3));
  EXPECT_THAT(ColumnRows(hessian, 1), IsEmpty());
  EXPECT_THAT(ColumnRows(hessian, 2), ElementsAre(0, 2, 3));
  EXPECT_THAT(ColumnRows(hessian, 3), ElementsAre(0, 2, 3));

  const Eigen::SparseMatrix<int> empty_slice =
      CreateHessianBlockSparsity(*program, /*start_row_block=*/5);
  EXPECT_EQ(empty_slice.rows(), 4);
  EXPECT_EQ(empty_slice.cols(), 4);
  EXPECT_EQ(empty_slice.nonZeros(), 0);
}

TEST_F(CreateHessianBlockSparsityTest, SkipsConstantBlocks) {
  problem_.SetParameterBlockConstant(x_);
  std::vector<double*> removed;
  double fixed_cost = 0.0;
  std::string error;
  auto reduced =
      problem_.program().CreateReducedProgram(&removed, &fixed_cost, &error);
  ASSERT_NE(reduced, nullptr) << error;
  ASSERT_EQ(problem_.program().parameter_blocks()[0]->index(), -1);

  // Remaining parameter blocks are y_ (0), z_ (1), w_ (2). Residuals touching
  // the removed constant block x_ still reference it with index -1.
  const Eigen::SparseMatrix<int> hessian =
      CreateHessianBlockSparsity(*reduced, /*start_row_block=*/0);
  ASSERT_EQ(hessian.rows(), 3);
  ASSERT_EQ(hessian.cols(), 3);
  EXPECT_THAT(StoredValues(hessian), Each(1));
  EXPECT_THAT(ColumnRows(hessian, 0), ElementsAre(0, 1));
  EXPECT_THAT(ColumnRows(hessian, 1), ElementsAre(0, 1, 2));
  EXPECT_THAT(ColumnRows(hessian, 2), ElementsAre(1, 2));
}

TEST(CreateHessianBlockSparsity, SkipsResidualWithOnlyRemovedConstantBlock) {
  ProblemImpl problem;
  double x[1] = {};
  double c[1] = {};
  problem.AddParameterBlock(x, 1);
  problem.AddParameterBlock(c, 1);
  problem.SetParameterBlockConstant(c);
  problem.AddResidualBlock(new DummyCostFunction<1, 1>, nullptr, c);

  Program program(problem.program());
  ParameterBlock* constant_block = program.parameter_blocks()[1];
  program.mutable_parameter_blocks()->pop_back();
  program.SetParameterOffsetsAndIndex();
  ASSERT_EQ(constant_block->index(), -1);

  const Eigen::SparseMatrix<int> hessian =
      CreateHessianBlockSparsity(program, /*start_row_block=*/0);
  EXPECT_EQ(hessian.rows(), 1);
  EXPECT_EQ(hessian.cols(), 1);
  EXPECT_EQ(hessian.nonZeros(), 0);
}

TEST(CreateHessianBlockSparsity, EmptyProgram) {
  ProblemImpl problem;
  const Eigen::SparseMatrix<int> hessian =
      CreateHessianBlockSparsity(problem.program(), /*start_row_block=*/0);
  EXPECT_EQ(hessian.rows(), 0);
  EXPECT_EQ(hessian.cols(), 0);
  EXPECT_EQ(hessian.nonZeros(), 0);
}

TEST_F(CreateHessianBlockSparsityDeathTest, RejectsUnindexedParameters) {
  Program* program = problem_.mutable_program();
  program->parameter_blocks()[0]->set_index(-1);
  EXPECT_DEATH_IF_SUPPORTED(
      CreateHessianBlockSparsity(*program, /*start_row_block=*/0),
      "SetParameterOffsetsAndIndex");
}

TEST_F(CreateHessianBlockSparsityDeathTest, RejectsNegativeStartRowBlock) {
  Program* program = problem_.mutable_program();
  program->SetParameterOffsetsAndIndex();
  EXPECT_DEATH_IF_SUPPORTED(
      CreateHessianBlockSparsity(*program, /*start_row_block=*/-1),
      "bug in Ceres");
}

TEST_F(CreateHessianBlockSparsityDeathTest, RejectsStartRowBlockPastEnd) {
  Program* program = problem_.mutable_program();
  program->SetParameterOffsetsAndIndex();
  EXPECT_DEATH_IF_SUPPORTED(
      CreateHessianBlockSparsity(*program, /*start_row_block=*/6),
      "bug in Ceres");
}

TEST(CreateSchurComplementBlockSparsity, FillInAndFOnlyCouplings) {
  // E-blocks: e0 (0), e1 (1); F-blocks: f0 (2), f1 (3), f2 (4), f3 (5).
  // Residuals:
  //   r0: (e0)     -> E-only, contributes nothing
  //   r1: (e0, f0) and r2: (e0, f1) -> eliminating e0 couples f0 and f1
  //   r3: (e1, f2) -> diagonal on f2 only
  //   r4: (f2, f3) -> F-only residual couples f2 and f3
  ProblemImpl problem;
  double e0[1], e1[1], f0[1], f1[1], f2[1], f3[1];
  problem.AddParameterBlock(e0, 1);
  problem.AddParameterBlock(e1, 1);
  problem.AddParameterBlock(f0, 1);
  problem.AddParameterBlock(f1, 1);
  problem.AddParameterBlock(f2, 1);
  problem.AddParameterBlock(f3, 1);
  problem.AddResidualBlock(new DummyCostFunction<1, 1>, nullptr, e0);
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, e0, f0);
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, e0, f1);
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, e1, f2);
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, f2, f3);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> schur =
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/2);
  ASSERT_EQ(schur.rows(), 4);
  ASSERT_EQ(schur.cols(), 4);
  EXPECT_THAT(StoredValues(schur), Each(1));
  EXPECT_THAT(ColumnRows(schur, 0), ElementsAre(0, 1));
  EXPECT_THAT(ColumnRows(schur, 1), ElementsAre(0, 1));
  EXPECT_THAT(ColumnRows(schur, 2), ElementsAre(2, 3));
  EXPECT_THAT(ColumnRows(schur, 3), ElementsAre(2, 3));
}

TEST(CreateSchurComplementBlockSparsity, ClampsRepeatedObservationsToBinary) {
  ProblemImpl problem;
  double e0[1], f0[1], f1[1];
  problem.AddParameterBlock(e0, 1);
  problem.AddParameterBlock(f0, 1);
  problem.AddParameterBlock(f1, 1);
  for (int i = 0; i < 5; ++i) {
    problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, e0, f0);
  }
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, e0, f1);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> schur =
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/1);
  ASSERT_EQ(schur.rows(), 2);
  ASSERT_EQ(schur.cols(), 2);
  EXPECT_THAT(StoredValues(schur), Each(1));
  EXPECT_THAT(ColumnRows(schur, 0), ElementsAre(0, 1));
  EXPECT_THAT(ColumnRows(schur, 1), ElementsAre(0, 1));
}

TEST(CreateSchurComplementBlockSparsity, ZeroResiduals) {
  ProblemImpl problem;
  double e0[1], f0[1], f1[1];
  problem.AddParameterBlock(e0, 1);
  problem.AddParameterBlock(f0, 1);
  problem.AddParameterBlock(f1, 1);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> schur =
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/1);
  EXPECT_EQ(schur.rows(), 2);
  EXPECT_EQ(schur.cols(), 2);
  EXPECT_EQ(schur.nonZeros(), 0);
}

TEST(CreateSchurComplementBlockSparsity, SkipsConstantBlocks) {
  ProblemImpl problem;
  double e0[1] = {};
  double f0[1] = {};
  double c0[1] = {};
  problem.AddParameterBlock(e0, 1);
  problem.AddParameterBlock(f0, 1);
  problem.AddParameterBlock(c0, 1);
  problem.SetParameterBlockConstant(c0);
  problem.AddResidualBlock(
      new DummyCostFunction<1, 1, 1, 1>, nullptr, e0, f0, c0);

  std::vector<double*> removed;
  double fixed_cost = 0.0;
  std::string error;
  auto reduced =
      problem.program().CreateReducedProgram(&removed, &fixed_cost, &error);
  ASSERT_NE(reduced, nullptr) << error;
  ASSERT_EQ(problem.program().parameter_blocks()[2]->index(), -1);

  const Eigen::SparseMatrix<int> schur =
      CreateSchurComplementBlockSparsity(*reduced, /*num_e_blocks=*/1);
  ASSERT_EQ(schur.rows(), 1);
  ASSERT_EQ(schur.cols(), 1);
  EXPECT_THAT(StoredValues(schur), Each(1));
  EXPECT_THAT(ColumnRows(schur, 0), ElementsAre(0));
}

TEST(CreateSchurComplementBlockSparsity, ZeroAndAllEBlocks) {
  ProblemImpl problem;
  double a[1], b[1];
  problem.AddParameterBlock(a, 1);
  problem.AddParameterBlock(b, 1);
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, a, b);

  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> no_e =
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/0);
  ASSERT_EQ(no_e.rows(), 2);
  ASSERT_EQ(no_e.cols(), 2);
  EXPECT_THAT(StoredValues(no_e), Each(1));
  EXPECT_THAT(ColumnRows(no_e, 0), ElementsAre(0, 1));
  EXPECT_THAT(ColumnRows(no_e, 1), ElementsAre(0, 1));

  ProblemImpl independent_problem;
  double x[1], y[1];
  independent_problem.AddParameterBlock(x, 1);
  independent_problem.AddParameterBlock(y, 1);
  independent_problem.AddResidualBlock(new DummyCostFunction<1, 1>, nullptr, x);
  independent_problem.AddResidualBlock(new DummyCostFunction<1, 1>, nullptr, y);
  Program* independent_program = independent_problem.mutable_program();
  independent_program->SetParameterOffsetsAndIndex();

  const Eigen::SparseMatrix<int> all_e = CreateSchurComplementBlockSparsity(
      *independent_program, /*num_e_blocks=*/2);
  EXPECT_EQ(all_e.rows(), 0);
  EXPECT_EQ(all_e.cols(), 0);
  EXPECT_EQ(all_e.nonZeros(), 0);
}

TEST(CreateSchurComplementBlockSparsityDeathTest,
     RejectsNonIndependentEBlocks) {
  ProblemImpl problem;
  double e0[1], e1[1], f0[1];
  problem.AddParameterBlock(e0, 1);
  problem.AddParameterBlock(e1, 1);
  problem.AddParameterBlock(f0, 1);
  problem.AddResidualBlock(
      new DummyCostFunction<1, 1, 1, 1>, nullptr, e0, e1, f0);
  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  EXPECT_DEATH_IF_SUPPORTED(
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/2),
      "independent set");
}

TEST(CreateSchurComplementBlockSparsityDeathTest, RejectsUnindexedParameters) {
  ProblemImpl problem;
  double e0[1], f0[1];
  problem.AddParameterBlock(e0, 1);
  problem.AddParameterBlock(f0, 1);
  problem.AddResidualBlock(new DummyCostFunction<1, 1, 1>, nullptr, e0, f0);
  Program* program = problem.mutable_program();
  program->parameter_blocks()[0]->set_index(-1);

  EXPECT_DEATH_IF_SUPPORTED(
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/1),
      "SetParameterOffsetsAndIndex");
}

TEST(CreateSchurComplementBlockSparsityDeathTest, RejectsNegativeNumEBlocks) {
  ProblemImpl problem;
  double a[1];
  problem.AddParameterBlock(a, 1);
  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  EXPECT_DEATH_IF_SUPPORTED(
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/-1),
      "bug in Ceres");
}

TEST(CreateSchurComplementBlockSparsityDeathTest, RejectsNumEBlocksPastEnd) {
  ProblemImpl problem;
  double a[1];
  problem.AddParameterBlock(a, 1);
  Program* program = problem.mutable_program();
  program->SetParameterOffsetsAndIndex();

  EXPECT_DEATH_IF_SUPPORTED(
      CreateSchurComplementBlockSparsity(*program, /*num_e_blocks=*/2),
      "bug in Ceres");
}

TEST_F(ComputeSchurOrderingTest, NoFixed) {
  const Program& program = problem_.program();
  const std::vector<ParameterBlock*>& parameter_blocks =
      program.parameter_blocks();

  // Degrees: y (1), x (2), w (2), z (3). Independent set gets y then x (first
  // of the degree-2 pair in program order); complement gets w then z.
  EXPECT_THAT(ComputeSchurOrdering(program),
              SchurOrderingIs(2,
                              ElementsAre(parameter_blocks[1],
                                          parameter_blocks[0],
                                          parameter_blocks[3],
                                          parameter_blocks[2])));
}

TEST_F(ComputeSchurOrderingTest, AllFixed) {
  problem_.SetParameterBlockConstant(x_);
  problem_.SetParameterBlockConstant(y_);
  problem_.SetParameterBlockConstant(z_);
  problem_.SetParameterBlockConstant(w_);

  const Program& program = problem_.program();
  EXPECT_THAT(ComputeSchurOrdering(program),
              SchurOrderingIs(0, ElementsAreArray(program.parameter_blocks())));
}

TEST_F(ComputeSchurOrderingTest, OneFixed) {
  problem_.SetParameterBlockConstant(x_);

  const Program& program = problem_.program();
  const std::vector<ParameterBlock*>& parameter_blocks =
      program.parameter_blocks();

  // Active graph is the path y - z - w; constant block x is placed at the end.
  EXPECT_THAT(ComputeSchurOrdering(program),
              SchurOrderingIs(2,
                              ElementsAre(parameter_blocks[1],
                                          parameter_blocks[3],
                                          parameter_blocks[2],
                                          parameter_blocks[0])));
}

TEST_F(ComputeSchurOrderingTest, MultipleConstantBlocksPreserveProgramOrder) {
  problem_.SetParameterBlockConstant(x_);
  problem_.SetParameterBlockConstant(z_);

  const Program& program = problem_.program();
  const std::vector<ParameterBlock*>& parameter_blocks =
      program.parameter_blocks();

  // Active blocks y and w have no edges (both in independent set, empty
  // complement); constant blocks x and z follow in program order.
  EXPECT_THAT(ComputeSchurOrdering(program),
              SchurOrderingIs(2,
                              ElementsAre(parameter_blocks[1],
                                          parameter_blocks[3],
                                          parameter_blocks[0],
                                          parameter_blocks[2])));
}

TEST(ComputeSchurOrdering, EmptyProgram) {
  ProblemImpl problem;
  EXPECT_THAT(ComputeSchurOrdering(problem.program()),
              SchurOrderingIs(0, IsEmpty()));
}

TEST(ComputeSchurOrdering, BreaksTiesByProgramOrder) {
  // Complete graph on 3 blocks: all vertices have degree 2, so the ordering
  // must follow the order parameter blocks were added to the problem
  // regardless of memory addresses.
  double blocks[3] = {0.0, 0.0, 0.0};
  for (int first : {0, 2}) {
    SCOPED_TRACE(absl::StrFormat("first=%d", first));
    ProblemImpl problem;
    problem.AddParameterBlock(&blocks[first], 1);
    problem.AddParameterBlock(&blocks[1], 1);
    problem.AddParameterBlock(&blocks[2 - first], 1);
    problem.AddResidualBlock(new DummyCostFunction<1, 1, 1, 1>,
                             nullptr,
                             &blocks[0],
                             &blocks[1],
                             &blocks[2]);

    const Program& program = problem.program();
    EXPECT_THAT(
        ComputeSchurOrdering(program),
        SchurOrderingIs(1, ElementsAreArray(program.parameter_blocks())));
  }
}

TEST_F(ComputeRecursiveIndependentSetOrderingTest, SkipsConstant) {
  problem_.SetParameterBlockConstant(x_);

  // Active graph is the path y - z - w: group 0 gets {y, w} (degree 1),
  // group 1 gets {z} (degree 2), and constant block x is excluded.
  EXPECT_THAT(ComputeRecursiveIndependentSetOrdering(problem_.program())
                  .group_to_elements(),
              ElementsAre(Pair(0, UnorderedElementsAre(y_, w_)),
                          Pair(1, UnorderedElementsAre(z_))));
}

TEST_F(ComputeRecursiveIndependentSetOrderingTest, AllConstantIsEmpty) {
  problem_.SetParameterBlockConstant(x_);
  problem_.SetParameterBlockConstant(y_);
  problem_.SetParameterBlockConstant(z_);
  problem_.SetParameterBlockConstant(w_);

  EXPECT_THAT(ComputeRecursiveIndependentSetOrdering(problem_.program())
                  .group_to_elements(),
              IsEmpty());
}

TEST(ComputeRecursiveIndependentSetOrdering, EmptyProgram) {
  ProblemImpl problem;
  EXPECT_THAT(ComputeRecursiveIndependentSetOrdering(problem.program())
                  .group_to_elements(),
              IsEmpty());
}

TEST(ComputeRecursiveIndependentSetOrdering, BreaksTiesByProgramOrder) {
  // Complete graph on 3 blocks: all vertices have degree 2, so groups 0, 1, 2
  // must follow program order regardless of memory addresses.
  double blocks[3] = {0.0, 0.0, 0.0};
  for (int first : {0, 2}) {
    SCOPED_TRACE(absl::StrFormat("first=%d", first));
    ProblemImpl problem;
    problem.AddParameterBlock(&blocks[first], 1);
    problem.AddParameterBlock(&blocks[1], 1);
    problem.AddParameterBlock(&blocks[2 - first], 1);
    problem.AddResidualBlock(new DummyCostFunction<1, 1, 1, 1>,
                             nullptr,
                             &blocks[0],
                             &blocks[1],
                             &blocks[2]);

    EXPECT_THAT(ComputeRecursiveIndependentSetOrdering(problem.program())
                    .group_to_elements(),
                ElementsAre(Pair(0, UnorderedElementsAre(&blocks[first])),
                            Pair(1, UnorderedElementsAre(&blocks[1])),
                            Pair(2, UnorderedElementsAre(&blocks[2 - first]))));
  }
}

TEST(ComputeRecursiveIndependentSetOrdering, KeepsProgramOrderAcrossRounds) {
  // Edges (0, 1), (0, 2), (0, 3), (1, 4):
  // Round 0 degrees are v2(1), v3(1), v4(1), v1(2), v0(3), so group 0 is
  // always {v2, v3, v4}. In round 1, v0 and v1 both have degree 1 and must
  // break their tie by program order rather than round-0 degree.
  double blocks[5] = {};
  for (bool v0_first : {true, false}) {
    SCOPED_TRACE(absl::StrFormat("v0_first=%d", v0_first));
    ProblemImpl problem;
    if (v0_first) {
      problem.AddParameterBlock(&blocks[0], 1);
      problem.AddParameterBlock(&blocks[1], 1);
    } else {
      problem.AddParameterBlock(&blocks[1], 1);
      problem.AddParameterBlock(&blocks[0], 1);
    }
    problem.AddParameterBlock(&blocks[2], 1);
    problem.AddParameterBlock(&blocks[3], 1);
    problem.AddParameterBlock(&blocks[4], 1);

    problem.AddResidualBlock(
        new DummyCostFunction<1, 1, 1>, nullptr, &blocks[0], &blocks[1]);
    problem.AddResidualBlock(
        new DummyCostFunction<1, 1, 1>, nullptr, &blocks[0], &blocks[2]);
    problem.AddResidualBlock(
        new DummyCostFunction<1, 1, 1>, nullptr, &blocks[0], &blocks[3]);
    problem.AddResidualBlock(
        new DummyCostFunction<1, 1, 1>, nullptr, &blocks[1], &blocks[4]);

    EXPECT_THAT(
        ComputeRecursiveIndependentSetOrdering(problem.program())
            .group_to_elements(),
        ElementsAre(
            Pair(0, UnorderedElementsAre(&blocks[2], &blocks[3], &blocks[4])),
            Pair(1, UnorderedElementsAre(v0_first ? &blocks[0] : &blocks[1])),
            Pair(2, UnorderedElementsAre(v0_first ? &blocks[1] : &blocks[0]))));
  }
}

TEST(ParameterBlockOrderingTest, OrderingToGroupSizes) {
  EXPECT_THAT(OrderingToGroupSizes(nullptr), IsEmpty());

  double a = 0.0;
  double b = 0.0;
  double c = 0.0;
  ParameterBlockOrdering ordering;
  EXPECT_THAT(OrderingToGroupSizes(&ordering), IsEmpty());

  ordering.AddElementToGroup(&a, 10);
  ordering.AddElementToGroup(&b, 2);
  ordering.AddElementToGroup(&c, 10);
  EXPECT_THAT(OrderingToGroupSizes(&ordering), ElementsAre(1, 2));
}

}  // namespace
}  // namespace ceres::internal
