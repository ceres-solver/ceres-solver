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
// Authors: vitus@google.com (Michael Vitus),
//          dmitriy.korchemkin@gmail.com (Dmitriy Korchemkin)

#ifndef CERES_INTERNAL_PARALLEL_FOR_H_
#define CERES_INTERNAL_PARALLEL_FOR_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/synchronization/blocking_counter.h"
#include "ceres/context_impl.h"
#include "ceres/eigen.h"
#include "ceres/internal/export.h"
#include "ceres/partition_range_for_parallel_for.h"

namespace ceres::internal {

// InvokeWithThreadId handles passing thread_id to the function
template <typename F, typename... Args>
void InvokeWithThreadId(int thread_id, F&& function, Args&&... args) {
  constexpr bool kPassThreadId = std::is_invocable_v<F, int, Args...>;

  if constexpr (kPassThreadId) {
    function(thread_id, std::forward<Args>(args)...);
  } else {
    function(std::forward<Args>(args)...);
  }
}

// InvokeOnSegment either runs a loop over segment indices or passes it to the
// function
template <typename F>
void InvokeOnSegment(int thread_id, std::tuple<int, int> range, F&& function) {
  constexpr bool kExplicitLoop =
      std::is_invocable_v<F, int> || std::is_invocable_v<F, int, int>;

  if constexpr (kExplicitLoop) {
    const auto [start, end] = range;
    for (int i = start; i != end; ++i) {
      InvokeWithThreadId(thread_id, std::forward<F>(function), i);
    }
  } else {
    InvokeWithThreadId(thread_id, std::forward<F>(function), range);
  }
}

// Coordinates and executes a single parallel loop invocation.
//
// Splits [start, end) into `num_work_blocks` contiguous disjoint blocks whose
// sizes differ by at most 1. Worker threads and the calling thread call Run()
// to claim and execute blocks until all blocks are finished.
template <typename F>
class ParallelForRunner {
 public:
  ParallelForRunner(int start, int end, int num_work_blocks, F* function)
      : start_(start),
        end_(end),
        num_work_blocks_(num_work_blocks),
        function_(function),
        next_block_id_(0),
        next_thread_id_(0),
        remaining_blocks_(num_work_blocks) {}

  // Returns true once all work blocks have been claimed by workers.
  bool AllBlocksClaimed() const {
    return next_block_id_.load(std::memory_order_relaxed) >= num_work_blocks_;
  }

  // Claims and executes work blocks until none remain. Safe to call
  // concurrently from worker threads and the calling thread.
  void Run() {
    // Fast exit for tardy workers when all blocks are already claimed.
    if (AllBlocksClaimed()) {
      return;
    }

    const int thread_id =
        next_thread_id_.fetch_add(1, std::memory_order_relaxed);

    while (true) {
      const int block_id =
          next_block_id_.fetch_add(1, std::memory_order_relaxed);
      if (block_id >= num_work_blocks_) {
        break;
      }

      InvokeOnSegment(thread_id, BlockRange(block_id), *function_);
      remaining_blocks_.DecrementCount();
    }
  }

  // Blocks until every work block has finished executing.
  void Wait() { remaining_blocks_.Wait(); }

 private:
  // Returns the [curr_start, curr_end) subrange for `block` in
  // [0, num_work_blocks_). Partitioning via floor(b * N / K) produces
  // contiguous, disjoint blocks covering [start_, end_) whose sizes differ by
  // at most 1.
  std::tuple<int, int> BlockRange(int block) const {
    const int64_t num_items = int64_t{end_} - start_;
    const int curr_start =
        start_ + static_cast<int>((int64_t{block} * num_items) /
                                  num_work_blocks_);
    const int curr_end =
        start_ + static_cast<int>((int64_t{block + 1} * num_items) /
                                  num_work_blocks_);
    return {curr_start, curr_end};
  }

  const int start_;
  const int end_;
  const int num_work_blocks_;
  F* const function_;

  std::atomic<int> next_block_id_;
  std::atomic<int> next_thread_id_;
  absl::BlockingCounter remaining_blocks_;
};

// Grows `context->thread_pool` for up to `num_threads` total threads and
// returns the effective concurrency (active workers plus the calling thread).
inline int EnsureEffectiveNumThreads(ContextImpl* context, int num_threads) {
  CHECK(context != nullptr);
  context->EnsureMinimumThreads(num_threads);
  return std::min(num_threads, context->thread_pool.Size() + 1);
}

// Splits [start, end) into up to num_threads * kWorkBlocksPerThread blocks
// (each of size at least min_block_size), enqueues at most num_threads - 1
// worker tasks, runs the same work-stealing loop on the calling thread, and
// waits until all blocks finish.
template <typename F>
void ParallelInvoke(ContextImpl* context,
                    int start,
                    int end,
                    int num_threads,
                    F&& function,
                    int min_block_size) {
  CHECK(context != nullptr);

  constexpr int kWorkBlocksPerThread = 4;
  const int num_work_blocks = std::min((end - start) / min_block_size,
                                       num_threads * kWorkBlocksPerThread);

  // Allocate the runner on the heap because this function returns as soon as
  // runner->Wait() finishes, even if some queued worker tasks have not yet been
  // popped from the thread pool. Tardy workers see AllBlocksClaimed() and exit
  // without dereferencing `function`.
  using Fn = std::remove_reference_t<F>;
  auto runner = std::make_shared<ParallelForRunner<Fn>>(
      start, end, num_work_blocks, std::addressof(function));

  // Enqueue at most min(num_threads, num_work_blocks) - 1 worker tasks; the
  // calling thread acts as the final worker via runner->Run() below. Each task
  // captures only the 16-byte std::shared_ptr so absl::AnyInvocable stores it
  // inline without heap allocation.
  const int num_worker_tasks = std::min(num_threads, num_work_blocks) - 1;
  for (int i = 0; i < num_worker_tasks; ++i) {
    if (runner->AllBlocksClaimed()) {
      break;
    }
    context->thread_pool.AddTask([runner]() { runner->Run(); });
  }

  runner->Run();
  runner->Wait();
}

// Execute the function for every element in the range [start, end) with at most
// num_threads. It will execute all the work on the calling thread if
// num_threads or (end - start) is equal to 1.
// Depending on function signature, it will be supplied with either loop index
// or a range of loop indices; function can also be supplied with thread_id.
// The following function signatures are supported:
//  - Functions accepting a single loop index:
//     - [](int index) { ... }
//     - [](int thread_id, int index) { ... }
//  - Functions accepting a range of loop index:
//     - [](std::tuple<int, int> index) { ... }
//     - [](int thread_id, std::tuple<int, int> index) { ... }
//
// When distributing workload between threads, it is assumed that each loop
// iteration takes approximately equal time to complete.
template <typename F>
void ParallelFor(ContextImpl* context,
                 int start,
                 int end,
                 int num_threads,
                 F&& function,
                 int min_block_size = 1) {
  CHECK_GT(num_threads, 0);
  if (start >= end) {
    return;
  }

  if (num_threads == 1 || end - start < min_block_size * 2) {
    InvokeOnSegment(0, std::make_tuple(start, end), std::forward<F>(function));
    return;
  }

  CHECK(context != nullptr);
  const int effective_num_threads =
      EnsureEffectiveNumThreads(context, num_threads);
  if (effective_num_threads == 1) {
    InvokeOnSegment(0, std::make_tuple(start, end), std::forward<F>(function));
    return;
  }

  ParallelInvoke(context,
                 start,
                 end,
                 effective_num_threads,
                 std::forward<F>(function),
                 min_block_size);
}

// Execute function for every element in the range [start, end) with at most
// num_threads, using user-provided partitions array.
// When distributing workload between threads, it is assumed that each segment
// bounded by adjacent elements of partitions array takes approximately equal
// time to process.
template <typename F>
void ParallelFor(ContextImpl* context,
                 int start,
                 int end,
                 int num_threads,
                 F&& function,
                 const std::vector<int>& partitions) {
  CHECK_GT(num_threads, 0);
  if (start >= end) {
    return;
  }
  CHECK_EQ(partitions.front(), start);
  CHECK_EQ(partitions.back(), end);
  if (num_threads == 1 || end - start <= num_threads) {
    ParallelFor(context, start, end, num_threads, std::forward<F>(function));
    return;
  }
  CHECK_GT(partitions.size(), 1);
  const int num_partitions = partitions.size() - 1;
  ParallelFor(context,
              0,
              num_partitions,
              num_threads,
              [&function, &partitions](int thread_id,
                                       std::tuple<int, int> partition_ids) {
                // partition_ids is a range of partition indices
                const auto [partition_start, partition_end] = partition_ids;
                // Execution over several adjacent segments is equivalent
                // to execution over union of those segments (which is also a
                // contiguous segment)
                const int range_start = partitions[partition_start];
                const int range_end = partitions[partition_end];
                // Range of original loop indices
                const auto range = std::make_tuple(range_start, range_end);
                InvokeOnSegment(thread_id, range, function);
              });
}

// Execute function for every element in the range [start, end) with at most
// num_threads, taking into account user-provided integer cumulative costs of
// iterations. Cumulative costs of iteration for indices in range [0, end) are
// stored in objects from cumulative_cost_data. User-provided
// cumulative_cost_fun returns non-decreasing integer values corresponding to
// inclusive cumulative cost of loop iterations, provided with a reference to
// user-defined object. Only indices from [start, end) will be referenced. This
// routine assumes that cumulative_cost_fun is non-decreasing (in other words,
// all costs are non-negative);
// When distributing workload between threads, input range of loop indices will
// be partitioned into disjoint contiguous intervals, with the maximal cost
// being minimized.
// For example, with iteration costs of [1, 1, 5, 3, 1, 4] cumulative_cost_fun
// should return [1, 2, 7, 10, 11, 15], and with num_threads = 4 this range
// will be split into segments [0, 2) [2, 3) [3, 5) [5, 6) with costs
// [2, 5, 4, 4].
template <typename F, typename CumulativeCostData, typename CumulativeCostFun>
void ParallelFor(ContextImpl* context,
                 int start,
                 int end,
                 int num_threads,
                 F&& function,
                 const CumulativeCostData* cumulative_cost_data,
                 CumulativeCostFun&& cumulative_cost_fun) {
  CHECK_GT(num_threads, 0);
  if (start >= end) {
    return;
  }
  if (num_threads == 1 || end - start <= num_threads) {
    ParallelFor(context, start, end, num_threads, std::forward<F>(function));
    return;
  }
  const int effective_num_threads =
      EnsureEffectiveNumThreads(context, num_threads);
  if (effective_num_threads == 1) {
    ParallelFor(context, start, end, 1, std::forward<F>(function));
    return;
  }
  // Creating several partitions allows us to tolerate imperfections of
  // partitioning and user-supplied iteration costs up to a certain extent
  constexpr int kNumPartitionsPerThread = 4;
  const int max_partitions = static_cast<int>(std::min<int64_t>(
      int64_t{effective_num_threads} * kNumPartitionsPerThread, end - start));
  const auto& partitions = PartitionRangeForParallelFor(
      start,
      end,
      max_partitions,
      cumulative_cost_data,
      std::forward<CumulativeCostFun>(cumulative_cost_fun));
  CHECK_GT(partitions.size(), 1);
  ParallelFor(context,
              start,
              end,
              effective_num_threads,
              std::forward<F>(function),
              partitions);
}
}  // namespace ceres::internal

#endif  // CERES_INTERNAL_PARALLEL_FOR_H_
