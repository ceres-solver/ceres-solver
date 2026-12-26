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
// Author: vitus@google.com (Michael Vitus)

#include "ceres/parallel_for.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "ceres/context_impl.h"
#include "ceres/eigen.h"
#include "ceres/eigen_vector_ops.h"
#include "ceres/parallel_vector_ops.h"
#include "ceres/partition_range_for_parallel_for.h"
#include "ceres/test_util.h"
#include "ceres/thread_pool.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::internal {

using testing::Each;
using testing::ElementsAreArray;
using testing::UnorderedElementsAreArray;

// Tests the parallel for loop computes the correct result for various number of
// threads.
TEST(ParallelFor, NumThreads) {
  ContextImpl context;
  context.EnsureMinimumThreads(/*num_threads=*/2);

  const int size = 16;
  std::vector<int> expected_results(size, 0);
  for (int i = 0; i < size; ++i) {
    expected_results[i] = std::sqrt(i);
  }

  for (int num_threads = 1; num_threads <= 8; ++num_threads) {
    std::vector<int> values(size, 0);
    ParallelFor(&context, 0, size, num_threads, [&values](int i) {
      values[i] = std::sqrt(i);
    });
    EXPECT_THAT(values, ElementsAreArray(expected_results));
  }
}

// Tests parallel for loop with ranges
TEST(ParallelForWithRange, NumThreads) {
  ContextImpl context;
  context.EnsureMinimumThreads(/*num_threads=*/2);

  const int size = 16;
  std::vector<int> expected_results(size, 0);
  for (int i = 0; i < size; ++i) {
    expected_results[i] = std::sqrt(i);
  }

  for (int num_threads = 1; num_threads <= 8; ++num_threads) {
    std::vector<int> values(size, 0);
    ParallelForRange(
        &context, 0, size, num_threads, [&values](int start, int end) {
          for (int i = start; i < end; ++i) {
            values[i] = std::sqrt(i);
          }
        });
    EXPECT_THAT(values, ElementsAreArray(expected_results));

    std::fill(values.begin(), values.end(), 0);
    ParallelForRange(&context,
                     0,
                     size,
                     num_threads,
                     [&values](int /*thread_id*/, int start, int end) {
                       for (int i = start; i < end; ++i) {
                         values[i] = std::sqrt(i);
                       }
                     });
    EXPECT_THAT(values, ElementsAreArray(expected_results));
  }
}

// Tests parallel for loop with ranges and lower bound on minimal range size
TEST(ParallelForWithRange, MinimalSize) {
  ContextImpl context;
  constexpr int kNumThreads = 4;
  static constexpr int kMinBlockSize = 5;
  context.EnsureMinimumThreads(kNumThreads);

  for (int size = kMinBlockSize; size <= 25; ++size) {
    std::atomic<bool> failed(false);
    ParallelForRange(
        &context,
        0,
        size,
        kNumThreads,
        [&failed](int start, int end) {
          if (end - start < kMinBlockSize) {
            failed.store(true, std::memory_order_relaxed);
          }
        },
        kMinBlockSize);
    EXPECT_FALSE(failed.load(std::memory_order_relaxed));
  }
}

// Tests the parallel for loop with the thread ID interface computes the correct
// result for various number of threads.
TEST(ParallelForWithThreadId, NumThreads) {
  ContextImpl context;
  context.EnsureMinimumThreads(/*num_threads=*/2);

  const int size = 16;
  std::vector<int> expected_results(size, 0);
  for (int i = 0; i < size; ++i) {
    expected_results[i] = std::sqrt(i);
  }

  for (int num_threads = 1; num_threads <= 8; ++num_threads) {
    std::vector<int> values(size, 0);
    ParallelFor(
        &context, 0, size, num_threads, [&values](int thread_id, int i) {
          values[i] = std::sqrt(i);
        });
    EXPECT_THAT(values, ElementsAreArray(expected_results));
  }
}

// Tests nested for loops do not result in a deadlock.
TEST(ParallelFor, NestedParallelForDeadlock) {
  ContextImpl context;
  context.EnsureMinimumThreads(/*num_threads=*/2);

  // Increment each element in the 2D matrix.
  std::vector<std::vector<int>> x(3, {1, 2, 3});
  ParallelFor(&context, 0, 3, 2, [&x, &context](int i) {
    std::vector<int>& y = x.at(i);
    ParallelFor(&context, 0, 3, 2, [&y](int j) { ++y.at(j); });
  });

  const std::vector<int> results = {2, 3, 4};
  for (const std::vector<int>& value : x) {
    EXPECT_THAT(value, ElementsAreArray(results));
  }
}

// Tests nested for loops do not result in a deadlock for the parallel for with
// thread ID interface.
TEST(ParallelForWithThreadId, NestedParallelForDeadlock) {
  ContextImpl context;
  context.EnsureMinimumThreads(/*num_threads=*/2);

  // Increment each element in the 2D matrix.
  std::vector<std::vector<int>> x(3, {1, 2, 3});
  ParallelFor(&context, 0, 3, 2, [&x, &context](int thread_id, int i) {
    std::vector<int>& y = x.at(i);
    ParallelFor(&context, 0, 3, 2, [&y](int thread_id, int j) { ++y.at(j); });
  });

  const std::vector<int> results = {2, 3, 4};
  for (const std::vector<int>& value : x) {
    EXPECT_THAT(value, ElementsAreArray(results));
  }
}

TEST(ParallelForWithThreadId, UniqueThreadIds) {
  const int num_hardware_threads = ThreadPool::MaxNumThreadsAvailable();
  const int num_threads = std::min(4, num_hardware_threads);
  if (num_threads <= 1) {
    GTEST_SKIP() << "Requires more than 1 hardware thread.";
  }

  ContextImpl context;
  context.EnsureMinimumThreads(num_threads);
  std::vector<int> observed_ids(num_threads, -1);
  absl::Mutex mutex;
  int arrived = 0;
  ParallelFor(&context, 0, num_threads, num_threads, [&](int thread_id, int i) {
    absl::MutexLock lock(mutex);
    observed_ids[i] = thread_id;
    ++arrived;
    const auto all_arrived = [&]() { return arrived == num_threads; };
    mutex.Await(absl::Condition(&all_arrived));
  });

  std::vector<int> expected_ids(num_threads);
  std::iota(expected_ids.begin(), expected_ids.end(), 0);
  EXPECT_THAT(observed_ids, UnorderedElementsAreArray(expected_ids));
}

// Helper function for partition tests
bool BruteForcePartition(
    int* costs, int start, int end, int max_partitions, int max_cost);
// Basic test if MaxPartitionCostIsFeasible and BruteForcePartition agree on
// simple test-cases
TEST(GuidedParallelFor, MaxPartitionCostIsFeasible) {
  std::vector<int> costs, cumulative_costs, partition;
  costs = {1, 2, 3, 5, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0};
  cumulative_costs.resize(costs.size());
  absl::c_partial_sum(costs, cumulative_costs.begin());
  const auto dummy_getter = [](const int v) { return v; };

  // [1, 2, 3] [5], [0 ... 0, 7, 0, ... 0]
  EXPECT_TRUE(MaxPartitionCostIsFeasible(0,
                                         costs.size(),
                                         3,
                                         7,
                                         0,
                                         cumulative_costs.data(),
                                         dummy_getter,
                                         &partition));
  EXPECT_TRUE(BruteForcePartition(costs.data(), 0, costs.size(), 3, 7));
  // [1, 2, 3, 5, 0 ... 0, 7, 0, ... 0]
  EXPECT_TRUE(MaxPartitionCostIsFeasible(0,
                                         costs.size(),
                                         3,
                                         18,
                                         0,
                                         cumulative_costs.data(),
                                         dummy_getter,
                                         &partition));
  EXPECT_TRUE(BruteForcePartition(costs.data(), 0, costs.size(), 3, 18));
  // Impossible since there is item of cost 7
  EXPECT_FALSE(MaxPartitionCostIsFeasible(0,
                                          costs.size(),
                                          3,
                                          6,
                                          0,
                                          cumulative_costs.data(),
                                          dummy_getter,
                                          &partition));
  EXPECT_FALSE(BruteForcePartition(costs.data(), 0, costs.size(), 3, 6));
  // Impossible
  EXPECT_FALSE(MaxPartitionCostIsFeasible(0,
                                          costs.size(),
                                          2,
                                          10,
                                          0,
                                          cumulative_costs.data(),
                                          dummy_getter,
                                          &partition));
  EXPECT_FALSE(BruteForcePartition(costs.data(), 0, costs.size(), 2, 10));
}

// Randomized tests for MaxPartitionCostIsFeasible
TEST(GuidedParallelFor, MaxPartitionCostIsFeasibleRandomized) {
  std::vector<int> costs, cumulative_costs, partition;
  const auto dummy_getter = [](const int v) { return v; };

  // Random tests
  const int kNumTests = 1000;
  const int kMaxElements = 32;
  const int kMaxPartitions = 16;
  const int kMaxElCost = 8;
  std::mt19937 rng;
  std::uniform_int_distribution<int> rng_N(1, kMaxElements);
  std::uniform_int_distribution<int> rng_M(1, kMaxPartitions);
  std::uniform_int_distribution<int> rng_e(0, kMaxElCost);
  for (int t = 0; t < kNumTests; ++t) {
    const int N = rng_N(rng);
    const int M = rng_M(rng);
    int total = 0;
    costs.clear();
    for (int i = 0; i < N; ++i) {
      costs.push_back(rng_e(rng));
      total += costs.back();
    }

    cumulative_costs.resize(N);
    absl::c_partial_sum(costs, cumulative_costs.begin());

    std::uniform_int_distribution<int> rng_seg(0, N - 1);
    int start = rng_seg(rng);
    int end = rng_seg(rng);
    if (start > end) std::swap(start, end);
    ++end;

    int first_admissible = 0;
    for (int threshold = 1; threshold <= total; ++threshold) {
      const bool bruteforce =
          BruteForcePartition(costs.data(), start, end, M, threshold);
      if (bruteforce && !first_admissible) {
        first_admissible = threshold;
      }
      const bool binary_search =
          MaxPartitionCostIsFeasible(start,
                                     end,
                                     M,
                                     threshold,
                                     start ? cumulative_costs[start - 1] : 0,
                                     cumulative_costs.data(),
                                     dummy_getter,
                                     &partition);
      EXPECT_EQ(bruteforce, binary_search);
      EXPECT_LE(partition.size(), M + 1);
      // check partition itself
      if (binary_search) {
        ASSERT_GT(partition.size(), 1);
        EXPECT_EQ(partition.front(), start);
        EXPECT_EQ(partition.back(), end);

        const int num_partitions = partition.size() - 1;
        EXPECT_LE(num_partitions, M);
        for (int j = 0; j < num_partitions; ++j) {
          int total = 0;
          for (int k = partition[j]; k < partition[j + 1]; ++k) {
            EXPECT_LT(k, end);
            EXPECT_GE(k, start);
            total += costs[k];
          }
          EXPECT_LE(total, threshold);
        }
      }
    }
  }
}

TEST(GuidedParallelFor, PartitionRangeForParallelFor) {
  std::vector<int> costs, cumulative_costs, partition;
  const auto dummy_getter = [](const int v) { return v; };

  // Random tests
  const int kNumTests = 1000;
  const int kMaxElements = 32;
  const int kMaxPartitions = 16;
  const int kMaxElCost = 8;
  std::mt19937 rng;
  std::uniform_int_distribution<int> rng_N(1, kMaxElements);
  std::uniform_int_distribution<int> rng_M(1, kMaxPartitions);
  std::uniform_int_distribution<int> rng_e(0, kMaxElCost);
  for (int t = 0; t < kNumTests; ++t) {
    const int N = rng_N(rng);
    const int M = rng_M(rng);
    int total = 0;
    costs.clear();
    for (int i = 0; i < N; ++i) {
      costs.push_back(rng_e(rng));
      total += costs.back();
    }

    cumulative_costs.resize(N);
    absl::c_partial_sum(costs, cumulative_costs.begin());

    std::uniform_int_distribution<int> rng_seg(0, N - 1);
    int start = rng_seg(rng);
    int end = rng_seg(rng);
    if (start > end) std::swap(start, end);
    ++end;

    int first_admissible = 0;
    for (int threshold = 1; threshold <= total; ++threshold) {
      const bool bruteforce =
          BruteForcePartition(costs.data(), start, end, M, threshold);
      if (bruteforce) {
        first_admissible = threshold;
        break;
      }
    }
    EXPECT_TRUE(first_admissible != 0 || total == 0);
    partition = PartitionRangeForParallelFor(
        start, end, M, cumulative_costs.data(), dummy_getter);
    ASSERT_GT(partition.size(), 1);
    EXPECT_EQ(partition.front(), start);
    EXPECT_EQ(partition.back(), end);

    const int num_partitions = partition.size() - 1;
    EXPECT_LE(num_partitions, M);
    for (int j = 0; j < num_partitions; ++j) {
      int total = 0;
      for (int k = partition[j]; k < partition[j + 1]; ++k) {
        EXPECT_LT(k, end);
        EXPECT_GE(k, start);
        total += costs[k];
      }
      EXPECT_LE(total, first_admissible);
    }
  }
}

TEST(GuidedParallelFor, PartitionRangeForParallelForInt64Costs) {
  constexpr int64_t kUnit = 1'000'000'000;
  // Individual costs [3, 1, 2, 2] * 1e9 -> total 8e9 (> INT_MAX).
  const std::vector<int64_t> cumulative_costs = {
      3 * kUnit, 4 * kUnit, 6 * kUnit, 8 * kUnit};
  const std::vector<int> partition = PartitionRangeForParallelFor(
      0, cumulative_costs.size(), 2, cumulative_costs.data(), [](int64_t cost) {
        return cost;
      });
  EXPECT_THAT(partition, ::testing::ElementsAre(0, 2, 4));
}

// Recursively try to partition range into segements of total cost
// less than max_cost
bool BruteForcePartition(
    int* costs, int start, int end, int max_partitions, int max_cost) {
  if (start == end) return true;
  if (start < end && max_partitions == 0) return false;
  int total_cost = 0;
  for (int last_curr = start + 1; last_curr <= end; ++last_curr) {
    total_cost += costs[last_curr - 1];
    if (total_cost > max_cost) break;
    if (BruteForcePartition(
            costs, last_curr, end, max_partitions - 1, max_cost)) {
      return true;
    }
  }
  return false;
}

// Tests if guided parallel for loop computes the correct result for various
// number of threads.
TEST(GuidedParallelFor, NumThreads) {
  ContextImpl context;
  context.EnsureMinimumThreads(/*num_threads=*/2);

  const int size = 16;
  std::vector<int> expected_results(size, 0);
  for (int i = 0; i < size; ++i) {
    expected_results[i] = std::sqrt(i);
  }

  std::vector<int> costs, cumulative_costs;
  for (int i = 1; i <= size; ++i) {
    int cost = i * i;
    costs.push_back(cost);
    if (i == 1) {
      cumulative_costs.push_back(cost);
    } else {
      cumulative_costs.push_back(cost + cumulative_costs.back());
    }
  }

  for (int num_threads = 1; num_threads <= 8; ++num_threads) {
    std::vector<int> values(size, 0);
    ParallelFor(
        &context,
        0,
        size,
        num_threads,
        [&values](int i) { values[i] = std::sqrt(i); },
        cumulative_costs.data(),
        [](const int v) { return v; });
    EXPECT_THAT(values, ElementsAreArray(expected_results));
  }
}

TEST(ParallelAssign, D2MulX) {
  const int kVectorSize = 1024 * 1024;
  const int kMaxNumThreads = 8;
  const double kEpsilon = 1e-16;

  const Vector D_full = Vector::Random(kVectorSize * 2);
  const ConstVectorRef D(D_full.data() + kVectorSize, kVectorSize);
  const Vector x = Vector::Random(kVectorSize);
  const Vector y_expected = D.array().square() * x.array();
  ContextImpl context;
  context.EnsureMinimumThreads(kMaxNumThreads);

  for (int num_threads = 1; num_threads <= kMaxNumThreads; ++num_threads) {
    SCOPED_TRACE(absl::StrFormat("%d threads", num_threads));
    Vector y_observed(kVectorSize);
    ParallelAssign(
        &context, num_threads, y_observed, D.array().square() * x.array());

    // We might get non-bit-exact result due to different precision in scalar
    // and vector code. For example, in x86 mode mingw might emit x87
    // instructions for scalar code, thus making bit-exact check fail
    EXPECT_THAT(y_observed, RelativeNormNear(y_expected, std::sqrt(kEpsilon)));
  }
}

TEST(ParallelAssign, SetZero) {
  const int kVectorSize = 1024 * 1024;
  const int kMaxNumThreads = 8;

  ContextImpl context;
  context.EnsureMinimumThreads(kMaxNumThreads);

  for (int num_threads = 1; num_threads <= kMaxNumThreads; ++num_threads) {
    Vector x = Vector::Random(kVectorSize);
    ParallelSetZero(&context, num_threads, x);

    ASSERT_THAT(absl::MakeConstSpan(x), Each(0.0)) << num_threads << " threads";
  }
}

TEST(ParallelFor, RvalueFunctorDestroyedBeforeReturn) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);

  // Regression test: ParallelForRunner must not take ownership of an rvalue
  // callable inside the runner, otherwise ~F() can execute on a tardy worker
  // after ParallelFor has returned and caller state is gone.
  struct GuardedFunctor {
    int* destroy_count;
    std::vector<int>* out;
    ~GuardedFunctor() { ++(*destroy_count); }
    void operator()(int i) const { (*out)[i] = i; }
  };

  for (int iter = 0; iter < 200; ++iter) {
    int destroy_count = 0;
    std::vector<int> out(16, -1);
    ParallelFor(&context, 0, 16, 4, GuardedFunctor{&destroy_count, &out});
    ASSERT_EQ(destroy_count, 1);
    for (int i = 0; i < 16; ++i) {
      EXPECT_EQ(out[i], i);
    }
  }
}

TEST(ParallelFor, NonMovableRvalueFunctor) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);

  struct NonMovableFunctor {
    std::vector<int>* out;
    explicit NonMovableFunctor(std::vector<int>* out) : out(out) {}
    NonMovableFunctor(const NonMovableFunctor&) = delete;
    NonMovableFunctor(NonMovableFunctor&&) = delete;
    void operator()(int i) const { (*out)[i] = i * 2; }
  };

  std::vector<int> out(32, -1);
  ParallelFor(&context, 0, 32, 4, NonMovableFunctor(&out));
  for (int i = 0; i < 32; ++i) {
    EXPECT_EQ(out[i], i * 2);
  }
}

TEST(ParallelFor, LazyResizeAndOversubscribedPool) {
  // Single-threaded ParallelFor on a fresh ContextImpl must not spawn workers.
  {
    ContextImpl context;
    ASSERT_EQ(context.thread_pool.Size(), 0);
    std::vector<int> out(32, 0);
    ParallelFor(&context, 0, 32, 1, [&](int thread_id, int i) {
      EXPECT_EQ(thread_id, 0);
      out[i] = i + 1;
    });
    EXPECT_EQ(context.thread_pool.Size(), 0);
    for (int i = 0; i < 32; ++i) {
      EXPECT_EQ(out[i], i + 1);
    }

    // Multi-threaded ParallelFor on a fresh ContextImpl grows the pool on
    // demand to min(num_threads - 1, max(0, MaxThreads() - 1)).
    std::fill(out.begin(), out.end(), 0);
    ParallelFor(&context, 0, 32, 4, [&](int thread_id, int i) {
      EXPECT_GE(thread_id, 0);
      EXPECT_LT(thread_id, 4);
      out[i] = i + 2;
    });
    EXPECT_EQ(context.thread_pool.Size(),
              std::min(3, std::max(0, context.thread_pool.MaxThreads() - 1)));
    for (int i = 0; i < 32; ++i) {
      EXPECT_EQ(out[i], i + 2);
    }
  }

  // EnsureMinimumThreads(num_threads) sizes the worker pool to
  // min(num_threads - 1, max(0, MaxThreads() - 1)) because the calling thread
  // participates.
  {
    ContextImpl context;
    context.EnsureMinimumThreads(1);
    EXPECT_EQ(context.thread_pool.Size(), 0);
    context.EnsureMinimumThreads(4);
    EXPECT_EQ(context.thread_pool.Size(),
              std::min(3, std::max(0, context.thread_pool.MaxThreads() - 1)));
  }

  // Requesting more threads than hardware concurrency + 1 must clamp cleanly
  // without hanging or violating thread_id bounds.
  {
    ContextImpl context;
    const int oversubscribed =
        std::min(64, context.thread_pool.MaxThreads()) + 8;
    for (int iter = 0; iter < 50; ++iter) {
      std::vector<int> hits(64, 0);
      ParallelFor(&context, 0, 64, oversubscribed, [&](int thread_id, int i) {
        EXPECT_GE(thread_id, 0);
        EXPECT_LT(thread_id, oversubscribed);
        hits[i] += 1;
      });
      EXPECT_THAT(hits, testing::Each(1));
    }
  }
}

TEST(ParallelFor, EdgeRangesAndExactOnceVisitation) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);

  // Empty and inverted ranges must never invoke the callback.
  for (int num_threads : {1, 4}) {
    std::atomic<int> called{0};
    ParallelFor(&context, 5, 5, num_threads, [&](int) {
      called.fetch_add(1, std::memory_order_relaxed);
    });
    ParallelFor(&context, 10, 3, num_threads, [&](int) {
      called.fetch_add(1, std::memory_order_relaxed);
    });
    ParallelForRange(&context, 5, 5, num_threads, [&](int, int) {
      called.fetch_add(1, std::memory_order_relaxed);
    });
    ParallelForRange(&context, 10, 3, num_threads, [&](int, int, int) {
      called.fetch_add(1, std::memory_order_relaxed);
    });
    EXPECT_EQ(called.load(std::memory_order_relaxed), 0);
  }

  // Single-element, non-zero start, and negative start ranges across all four
  // callback signatures.
  const std::vector<std::pair<int, int>> ranges = {
      {0, 1}, {7, 8}, {10, 57}, {-17, 19}};
  for (const auto& range : ranges) {
    const int start = range.first;
    const int end = range.second;
    const int size = end - start;
    for (int num_threads : {1, 2, 4, 8}) {
      // ParallelFor: (int index)
      {
        std::vector<int> hits(size, 0);
        ParallelFor(&context, start, end, num_threads, [&](int i) {
          ASSERT_GE(i, start);
          ASSERT_LT(i, end);
          hits[i - start] += 1;
        });
        EXPECT_THAT(hits, testing::Each(1));
      }
      // ParallelFor: (int thread_id, int index)
      {
        std::vector<int> hits(size, 0);
        ParallelFor(
            &context, start, end, num_threads, [&](int thread_id, int i) {
              EXPECT_GE(thread_id, 0);
              EXPECT_LT(thread_id, num_threads);
              ASSERT_GE(i, start);
              ASSERT_LT(i, end);
              hits[i - start] += 1;
            });
        EXPECT_THAT(hits, testing::Each(1));
      }
      // ParallelForRange: (int seg_start, int seg_end)
      {
        std::vector<int> hits(size, 0);
        ParallelForRange(
            &context, start, end, num_threads, [&](int seg_start, int seg_end) {
              EXPECT_LT(seg_start, seg_end);
              for (int i = seg_start; i < seg_end; ++i) {
                ASSERT_GE(i, start);
                ASSERT_LT(i, end);
                hits[i - start] += 1;
              }
            });
        EXPECT_THAT(hits, testing::Each(1));
      }
      // ParallelForRange: (int thread_id, int seg_start, int seg_end)
      {
        std::vector<int> hits(size, 0);
        ParallelForRange(&context,
                         start,
                         end,
                         num_threads,
                         [&](int thread_id, int seg_start, int seg_end) {
                           EXPECT_GE(thread_id, 0);
                           EXPECT_LT(thread_id, num_threads);
                           EXPECT_LT(seg_start, seg_end);
                           for (int i = seg_start; i < seg_end; ++i) {
                             ASSERT_GE(i, start);
                             ASSERT_LT(i, end);
                             hits[i - start] += 1;
                           }
                         });
        EXPECT_THAT(hits, testing::Each(1));
      }
    }
  }
}

TEST(ParallelForWithRange, MinBlockSizeBoundaries) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);
  constexpr int kMinBlockSize = 8;

  for (int size : {1, 7, 8, 15, 16, 17, 63, 64, 65}) {
    std::vector<int> hits(size, 0);
    std::atomic<bool> block_too_small{false};
    ParallelForRange(
        &context,
        0,
        size,
        4,
        [&](int thread_id, int start, int end) {
          EXPECT_GE(thread_id, 0);
          EXPECT_LT(thread_id, 4);
          if (size >= kMinBlockSize && end - start < kMinBlockSize) {
            block_too_small.store(true, std::memory_order_relaxed);
          }
          for (int i = start; i < end; ++i) {
            hits[i] += 1;
          }
        },
        kMinBlockSize);
    EXPECT_FALSE(block_too_small.load(std::memory_order_relaxed));
    EXPECT_THAT(hits, testing::Each(1));
  }
}

TEST(ParallelFor, DeepNestedParallelForSaturation) {
  // With num_threads = 4, the pool grows to at most 3 workers, so the outer
  // loop alone can occupy every worker while nested loops still complete
  // without deadlocking.
  ContextImpl context;

  constexpr int kDim = 4;
  std::vector<int> grid(kDim * kDim * kDim, 0);
  ParallelFor(&context, 0, kDim, 4, [&](int i) {
    ParallelFor(&context, 0, kDim, 4, [&](int j) {
      ParallelFor(&context, 0, kDim, 4, [&](int k) {
        grid[(i * kDim + j) * kDim + k] += 1;
      });
    });
  });
  EXPECT_THAT(grid, testing::Each(1));
}

TEST(ParallelFor, ConcurrentCallersSharedContext) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);

  constexpr int kNumCallers = 4;
  constexpr int kIters = 100;
  constexpr int kSize = 64;

  std::vector<std::thread> callers;
  callers.reserve(kNumCallers);
  for (int c = 0; c < kNumCallers; ++c) {
    callers.emplace_back([&, c]() {
      for (int iter = 0; iter < kIters; ++iter) {
        std::vector<int> values(kSize, 0);
        ParallelFor(&context, 0, kSize, 4, [&](int thread_id, int i) {
          EXPECT_GE(thread_id, 0);
          EXPECT_LT(thread_id, 4);
          values[i] = c * 1000 + iter + i;
        });
        for (int i = 0; i < kSize; ++i) {
          ASSERT_EQ(values[i], c * 1000 + iter + i);
        }
      }
    });
  }

  for (std::thread& caller : callers) {
    caller.join();
  }
}

TEST(GuidedParallelFor, ExplicitPartitionsEdgeCases) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);

  // Empty partitions fall back to unpartitioned ParallelFor.
  {
    const std::vector<int> empty_partitions;
    for (int num_threads : {1, 4}) {
      std::vector<int> hits(20, 0);
      ParallelFor(
          &context,
          10,
          30,
          num_threads,
          [&](int thread_id, int i) {
            EXPECT_GE(thread_id, 0);
            EXPECT_LT(thread_id, num_threads);
            hits[i - 10] += 1;
          },
          empty_partitions);
      EXPECT_THAT(hits, testing::Each(1));
    }
  }

  // Single partition {start, end} with non-zero start.
  {
    const std::vector<int> partitions = {10, 30};
    std::vector<int> hits(20, 0);
    ParallelFor(
        &context,
        10,
        30,
        4,
        [&](int thread_id, int i) {
          EXPECT_GE(thread_id, 0);
          EXPECT_LT(thread_id, 4);
          hits[i - 10] += 1;
        },
        partitions);
    EXPECT_THAT(hits, testing::Each(1));
  }

  // Fewer partitions than threads, with non-zero start, for both ParallelFor
  // callback signatures.
  {
    const std::vector<int> partitions = {5, 12, 25};
    std::vector<int> hits(20, 0);
    ParallelFor(
        &context, 5, 25, 8, [&](int i) { hits[i - 5] += 1; }, partitions);
    EXPECT_THAT(hits, testing::Each(1));

    std::fill(hits.begin(), hits.end(), 0);
    ParallelFor(
        &context,
        5,
        25,
        8,
        [&](int thread_id, int i) {
          EXPECT_GE(thread_id, 0);
          EXPECT_LT(thread_id, 8);
          hits[i - 5] += 1;
        },
        partitions);
    EXPECT_THAT(hits, testing::Each(1));
  }

  // Cost-guided ParallelFor with non-zero start exercises reading
  // cumulative_cost_data[start - 1] for the prefix cost offset end-to-end.
  {
    constexpr int kTotal = 30;
    constexpr int kStart = 5;
    constexpr int kEnd = 25;
    std::vector<int> cumulative_costs(kTotal);
    int running = 0;
    for (int i = 0; i < kTotal; ++i) {
      running += (i + 1) * (i + 1);
      cumulative_costs[i] = running;
    }
    for (int num_threads : {1, 2, 4, 8}) {
      std::vector<int> hits(kEnd - kStart, 0);
      ParallelFor(
          &context,
          kStart,
          kEnd,
          num_threads,
          [&](int thread_id, int i) {
            EXPECT_GE(thread_id, 0);
            EXPECT_LT(thread_id, num_threads);
            ASSERT_GE(i, kStart);
            ASSERT_LT(i, kEnd);
            hits[i - kStart] += 1;
          },
          cumulative_costs.data(),
          [](int v) { return v; });
      EXPECT_THAT(hits, testing::Each(1));
    }
  }
}

TEST(ParallelVectorOps, ThresholdBoundariesAndEigenOps) {
  ContextImpl context;
  context.EnsureMinimumThreads(4);

  // Raw-pointer ParallelSetZero tolerates (nullptr, 0) safely.
  ParallelSetZero(&context, 1, static_cast<double*>(nullptr), 0);
  ParallelSetZero(&context, 4, static_cast<double*>(nullptr), 0);

  const int kThreshold = kMinBlockSizeParallelVectorOps * 2;
  const std::vector<int> sizes = {
      0, 1, 17, kThreshold - 1, kThreshold, kThreshold + 1};

  for (int size : sizes) {
    const Vector x = Vector::Random(size);
    const Vector y = Vector::Random(size);
    const Vector expected_sum = 2.5 * x - 1.5 * y;
    const double expected_norm = x.norm();
    const double expected_dot = x.dot(y);

    for (int num_threads : {1, 2, 4}) {
      Vector out(size);
      ParallelAssign(&context, num_threads, out, 2.5 * x - 1.5 * y);
      EXPECT_NEAR((out - expected_sum).squaredNorm(),
                  0.0,
                  1e-24 * (1.0 + expected_sum.squaredNorm()))
          << "size=" << size << " threads=" << num_threads;

      ParallelSetZero(&context, num_threads, out);
      EXPECT_EQ(out.squaredNorm(), 0.0)
          << "size=" << size << " threads=" << num_threads;

      if (size > 0) {
        out.setConstant(3.0);
        ParallelSetZero(&context, num_threads, out.data(), size);
        EXPECT_EQ(out.squaredNorm(), 0.0)
            << "size=" << size << " threads=" << num_threads;
      }

      const double actual_norm = Norm(x, &context, num_threads);
      EXPECT_NEAR(actual_norm, expected_norm, 1e-12 * (1.0 + expected_norm))
          << "size=" << size << " threads=" << num_threads;

      const double actual_dot = Dot(x, y, &context, num_threads);
      EXPECT_NEAR(
          actual_dot, expected_dot, 1e-11 * (1.0 + expected_norm * y.norm()))
          << "size=" << size << " threads=" << num_threads;
    }
  }
}

}  // namespace ceres::internal
