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

#include <algorithm>
#include <cstddef>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "Eigen/QR"
#include "benchmark/benchmark.h"
#include "ceres/cost_function.h"
#include "ceres/covariance.h"
#include "ceres/covariance_impl.h"
#include "ceres/eigen.h"
#include "ceres/internal/config.h"  // IWYU pragma: keep
#include "ceres/problem.h"
#include "ceres/types.h"

namespace ceres::internal {
namespace {

// A residual block with a fixed Jacobian, so the benchmark problem does not
// depend on autodiff.
class UnaryCostFunction : public CostFunction {
 public:
  UnaryCostFunction(int num_residuals,
                    int parameter_block_size,
                    const double* jacobian)
      : jacobian_(jacobian, jacobian + num_residuals * parameter_block_size) {
    set_num_residuals(num_residuals);
    mutable_parameter_block_sizes()->push_back(parameter_block_size);
  }

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const final {
    std::fill_n(residuals, num_residuals(), 1.0);
    if (jacobians != nullptr && jacobians[0] != nullptr) {
      std::copy(jacobian_.begin(), jacobian_.end(), jacobians[0]);
    }
    return true;
  }

 private:
  std::vector<double> jacobian_;
};

// Couples two parameter blocks so J'J is not block-diagonal.
class BinaryCostFunction : public CostFunction {
 public:
  BinaryCostFunction(int num_residuals,
                     int parameter_block1_size,
                     int parameter_block2_size,
                     const double* jacobian1,
                     const double* jacobian2)
      : jacobian1_(jacobian1,
                   jacobian1 + num_residuals * parameter_block1_size),
        jacobian2_(jacobian2,
                   jacobian2 + num_residuals * parameter_block2_size) {
    set_num_residuals(num_residuals);
    mutable_parameter_block_sizes()->push_back(parameter_block1_size);
    mutable_parameter_block_sizes()->push_back(parameter_block2_size);
  }

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const final {
    std::fill_n(residuals, num_residuals(), 1.0);
    if (jacobians != nullptr) {
      if (jacobians[0] != nullptr) {
        std::copy(jacobian1_.begin(), jacobian1_.end(), jacobians[0]);
      }
      if (jacobians[1] != nullptr) {
        std::copy(jacobian2_.begin(), jacobian2_.end(), jacobians[1]);
      }
    }
    return true;
  }

 private:
  std::vector<double> jacobian1_;
  std::vector<double> jacobian2_;
};

// Which parameter blocks are coupled by binary residuals. kBlockDiagonal
// couples none. kGrid couples consecutive blocks into a chain and closes a
// loop from each block to the one a lap earlier, where a lap spans about the
// square root of the number of blocks, like a robot that sweeps an area in
// parallel tracks. J'J then has the sparsity of a 2D grid, whose sparse QR
// factorization fills in, unlike the one of a chain.
enum class ProblemTopology { kBlockDiagonal, kGrid };

// Which covariance blocks are requested. Affects sparsity bookkeeping cost
// independent of the algorithm, so it is varied separately.
enum class CovarianceRequestPattern { kDiagonal, kBanded, kFullUpperTriangle };

constexpr int kBandWidth = 5;

struct BenchmarkProblem {
  std::unique_ptr<Problem> problem;
  std::unique_ptr<double[]> parameters;
  std::vector<std::pair<const double*, const double*>> covariance_blocks;
};

// Builds a synthetic problem of num_parameter_blocks parameter blocks of
// size parameter_block_size. Each block has a unary residual with a random
// orthogonal Jacobian, so J'J - I is positive semidefinite and the smallest
// eigenvalue of J'J is at least 1. The binary residuals have dense random
// Jacobians, and since every block has at most four of them, the largest
// eigenvalue of J'J and with it the condition number are bounded
// independent of the number of blocks.
BenchmarkProblem CreateBenchmarkProblem(int num_parameter_blocks,
                                        int parameter_block_size,
                                        ProblemTopology topology,
                                        CovarianceRequestPattern pattern) {
  BenchmarkProblem result;
  result.parameters = std::make_unique<double[]>(
      static_cast<std::size_t>(num_parameter_blocks) * parameter_block_size);
  result.problem = std::make_unique<Problem>();

  // Fixed seed for reproducible timings.
  std::mt19937 prng(42);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  const auto random_block = [parameter_block_size, &prng, &distribution] {
    return Matrix::NullaryExpr(
        parameter_block_size, parameter_block_size, [&prng, &distribution] {
          return distribution(prng);
        });
  };
  const auto parameter_block = [&result, parameter_block_size](int i) {
    return result.parameters.get() +
           static_cast<std::size_t>(i) * parameter_block_size;
  };

  for (int i = 0; i < num_parameter_blocks; ++i) {
    const Matrix unary_jacobian = random_block().householderQr().householderQ();
    result.problem->AddResidualBlock(
        new UnaryCostFunction(
            parameter_block_size, parameter_block_size, unary_jacobian.data()),
        nullptr,
        parameter_block(i));
  }

  const auto add_binary_residual =
      [&result, parameter_block_size, &random_block, &parameter_block](int i,
                                                                       int j) {
        const Matrix jacobian1 = random_block();
        const Matrix jacobian2 = random_block();
        result.problem->AddResidualBlock(
            new BinaryCostFunction(parameter_block_size,
                                   parameter_block_size,
                                   parameter_block_size,
                                   jacobian1.data(),
                                   jacobian2.data()),
            nullptr,
            parameter_block(i),
            parameter_block(j));
      };

  if (topology == ProblemTopology::kGrid) {
    // The smallest lap whose square covers all blocks.
    int lap = 1;
    while (lap * lap < num_parameter_blocks) {
      ++lap;
    }
    for (int i = 0; i + 1 < num_parameter_blocks; ++i) {
      add_binary_residual(i, i + 1);
    }
    for (int i = 0; i + lap < num_parameter_blocks; ++i) {
      add_binary_residual(i, i + lap);
    }
  }

  for (int i = 0; i < num_parameter_blocks; ++i) {
    double* block_i = parameter_block(i);
    switch (pattern) {
      case CovarianceRequestPattern::kDiagonal:
        result.covariance_blocks.emplace_back(block_i, block_i);
        break;
      case CovarianceRequestPattern::kBanded: {
        const int j_end = std::min(i + kBandWidth, num_parameter_blocks);
        for (int j = i; j < j_end; ++j) {
          result.covariance_blocks.emplace_back(block_i, parameter_block(j));
        }
        break;
      }
      case CovarianceRequestPattern::kFullUpperTriangle:
        for (int j = i; j < num_parameter_blocks; ++j) {
          result.covariance_blocks.emplace_back(block_i, parameter_block(j));
        }
        break;
    }
  }
  return result;
}

// Primary comparison: algorithm x backend x problem size x thread count.
template <CovarianceAlgorithmType kAlgorithm,
          SparseLinearAlgebraLibraryType kLibrary>
void BM_ComputeCovariance(benchmark::State& state) {
  const int num_parameter_blocks = static_cast<int>(state.range(0));
  const int parameter_block_size = static_cast<int>(state.range(1));
  const int num_threads = static_cast<int>(state.range(2));

  BenchmarkProblem benchmark_problem =
      CreateBenchmarkProblem(num_parameter_blocks,
                             parameter_block_size,
                             ProblemTopology::kGrid,
                             CovarianceRequestPattern::kDiagonal);

  Covariance::Options options;
  options.algorithm_type = kAlgorithm;
  options.sparse_linear_algebra_library_type = kLibrary;
  options.num_threads = num_threads;

  state.counters["num_cols"] = num_parameter_blocks * parameter_block_size;
  for (auto _ : state) {
    Covariance covariance(options);
    if (!covariance.Compute(benchmark_problem.covariance_blocks,
                            benchmark_problem.problem.get())) {
      state.SkipWithError("Covariance estimation failed.");
      break;
    }
  }
}

// DENSE_SVD does not scale to the sizes SPARSE_QR handles, so it gets a
// smaller grid. Its decomposition runs in a single thread.
const auto kDenseSvdSizes = [](auto* b) {
  for (int num_blocks : {10, 50, 100}) {
    for (int block_size : {3, 9}) {
      b->Args({num_blocks, block_size, /*num_threads=*/1});
    }
  }
};

// The number of parameter blocks of the SPARSE_QR benchmarks. Computing the
// covariance solves one system with R for each column, so the time grows
// with the number of columns times the nonzeros of R, which the fill-in of
// the grid makes superlinear in the number of blocks. The largest size keeps
// a run of EIGEN_SPARSE, the slowest backend, within seconds.
constexpr int kSparseQrNumBlocks[] = {100, 200, 400};

// The main thread's CPU time excludes the work of the other threads, so
// benchmarks that use several threads measure the elapsed time instead.
const auto kSparseQrSizes = [](auto* b) {
  b->UseRealTime();
  for (int num_blocks : kSparseQrNumBlocks) {
    for (int block_size : {3, 9}) {
      for (int num_threads : {1, 4, 8}) {
        b->Args({num_blocks, block_size, num_threads});
      }
    }
  }
};

// DENSE_SVD ignores the library argument; EIGEN_SPARSE is a placeholder.
BENCHMARK_TEMPLATE2(BM_ComputeCovariance, DENSE_SVD, EIGEN_SPARSE)
    ->Apply(kDenseSvdSizes);

BENCHMARK_TEMPLATE2(BM_ComputeCovariance, SPARSE_QR, EIGEN_SPARSE)
    ->Apply(kSparseQrSizes);

#ifndef CERES_NO_SUITESPARSE
BENCHMARK_TEMPLATE2(BM_ComputeCovariance, SPARSE_QR, SUITE_SPARSE)
    ->Apply(kSparseQrSizes);
#endif  // CERES_NO_SUITESPARSE

// Isolates the cost of the covariance-block request pattern from the
// algorithm/backend choice. Fixed to SPARSE_QR / EIGEN_SPARSE, which is
// always available.
template <CovarianceRequestPattern kPattern>
void BM_CovarianceRequestPattern(benchmark::State& state) {
  const int num_parameter_blocks = static_cast<int>(state.range(0));
  constexpr int kParameterBlockSize = 5;
  constexpr int kNumThreads = 4;

  BenchmarkProblem benchmark_problem =
      CreateBenchmarkProblem(num_parameter_blocks,
                             kParameterBlockSize,
                             ProblemTopology::kBlockDiagonal,
                             kPattern);

  Covariance::Options options;
  options.algorithm_type = SPARSE_QR;
  options.sparse_linear_algebra_library_type = EIGEN_SPARSE;
  options.num_threads = kNumThreads;

  state.counters["num_covariance_blocks"] =
      static_cast<double>(benchmark_problem.covariance_blocks.size());
  for (auto _ : state) {
    Covariance covariance(options);
    if (!covariance.Compute(benchmark_problem.covariance_blocks,
                            benchmark_problem.problem.get())) {
      state.SkipWithError("Covariance estimation failed.");
      break;
    }
  }
}

const auto kRequestPatternSizes = [](auto* b) {
  b->UseRealTime();
  for (int num_blocks : {100, 500, 1000, 2000}) {
    b->Arg(num_blocks);
  }
};
BENCHMARK_TEMPLATE(BM_CovarianceRequestPattern,
                   CovarianceRequestPattern::kDiagonal)
    ->Apply(kRequestPatternSizes);
BENCHMARK_TEMPLATE(BM_CovarianceRequestPattern,
                   CovarianceRequestPattern::kBanded)
    ->Apply(kRequestPatternSizes);
BENCHMARK_TEMPLATE(BM_CovarianceRequestPattern,
                   CovarianceRequestPattern::kFullUpperTriangle)
    ->Apply(kRequestPatternSizes);

// Phase breakdown: computing the sparsity pattern versus the values, which
// evaluates the Jacobian, factorizes it and solves for the requested entries.
void BM_ComputeCovarianceSparsity(benchmark::State& state) {
  const int num_parameter_blocks = static_cast<int>(state.range(0));
  constexpr int kParameterBlockSize = 5;

  BenchmarkProblem benchmark_problem =
      CreateBenchmarkProblem(num_parameter_blocks,
                             kParameterBlockSize,
                             ProblemTopology::kGrid,
                             CovarianceRequestPattern::kDiagonal);
  const Covariance::Options options;  // Unused by ComputeCovarianceSparsity.

  for (auto _ : state) {
    CovarianceImpl impl(options);
    if (!impl.ComputeCovarianceSparsity(
            benchmark_problem.covariance_blocks,
            benchmark_problem.problem->mutable_impl())) {
      state.SkipWithError("Computing the covariance sparsity failed.");
      break;
    }
  }
}
BENCHMARK(BM_ComputeCovarianceSparsity)->Arg(100)->Arg(1000)->Arg(5000);

template <CovarianceAlgorithmType kAlgorithm,
          SparseLinearAlgebraLibraryType kLibrary>
void BM_ComputeCovarianceValues(benchmark::State& state) {
  const int num_parameter_blocks = static_cast<int>(state.range(0));
  constexpr int kParameterBlockSize = 5;

  BenchmarkProblem benchmark_problem =
      CreateBenchmarkProblem(num_parameter_blocks,
                             kParameterBlockSize,
                             ProblemTopology::kGrid,
                             CovarianceRequestPattern::kDiagonal);

  Covariance::Options options;
  options.algorithm_type = kAlgorithm;
  options.sparse_linear_algebra_library_type = kLibrary;

  CovarianceImpl impl(options);
  if (!impl.ComputeCovarianceSparsity(
          benchmark_problem.covariance_blocks,
          benchmark_problem.problem->mutable_impl())) {
    state.SkipWithError("Computing the covariance sparsity failed.");
    return;
  }

  for (auto _ : state) {
    if (!impl.ComputeCovarianceValues()) {
      state.SkipWithError("Computing the covariance values failed.");
      break;
    }
  }
}

const auto kSparseQrValuesSizes = [](auto* b) {
  for (int num_blocks : kSparseQrNumBlocks) {
    b->Arg(num_blocks);
  }
};

BENCHMARK_TEMPLATE2(BM_ComputeCovarianceValues, SPARSE_QR, EIGEN_SPARSE)
    ->Apply(kSparseQrValuesSizes);

#ifndef CERES_NO_SUITESPARSE
BENCHMARK_TEMPLATE2(BM_ComputeCovarianceValues, SPARSE_QR, SUITE_SPARSE)
    ->Apply(kSparseQrValuesSizes);
#endif  // CERES_NO_SUITESPARSE

}  // namespace
}  // namespace ceres::internal

BENCHMARK_MAIN();
