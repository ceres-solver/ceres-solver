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
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/synchronization/blocking_counter.h"
#include "ceres/context_impl.h"
#include "ceres/partition_range_for_parallel_for.h"

namespace ceres::internal {

// Parallel loop primitives over [start, end):
//
//   ParallelFor       invokes a per-index callback for each `i` in [start, end):
//                       [](int i) or [](int thread_id, int i)
//   ParallelForRange  invokes a callback over contiguous, disjoint subranges
//                     [seg_start, seg_end) covering [start, end):
//                       [](int start, int end) or
//                       [](int thread_id, int start, int end)
//
// Work runs on `context->thread_pool` plus the calling thread, growing the pool
// on demand up to hardware concurrency. Because the calling thread executes
// blocks itself and waits on completed blocks rather than queued tasks, calling
// ParallelFor or ParallelForRange from inside another callback on the same
// `context` will not deadlock even if all pool workers are busy.
//
// Caller requirements: `num_threads > 0`; `context != nullptr` whenever
// `num_threads > 1` (may be null when `num_threads == 1` or `start >= end`);
// and `function` must be const-callable, thread-safe, and non-throwing. If
// `start >= end`, the call returns immediately. `thread_id` is unique among
// concurrently active workers in [0, num_threads), though `thread_id == 0` is
// not guaranteed to be the calling thread.

// Target number of work blocks per thread. Multiple blocks per thread let
// faster workers steal remaining work from stragglers while keeping atomic
// claiming overhead low.
inline constexpr int kWorkBlocksPerThread = 4;

// Invokes `function(thread_id, args...)` if const-callable with a leading
// `thread_id`, or `function(args...)` otherwise.
template <typename F, typename... Args>
void InvokeWithThreadId(int thread_id, const F& function, Args... args) {
  constexpr bool kTakesThreadId = std::is_invocable_v<const F&, int, Args...>;
  constexpr bool kTakesArgsOnly = std::is_invocable_v<const F&, Args...>;
  static_assert(kTakesThreadId || kTakesArgsOnly,
                "Callback must be const-callable with the expected arguments "
                "(with or without a leading int thread_id).");
  if constexpr (kTakesThreadId) {
    function(thread_id, args...);
  } else if constexpr (kTakesArgsOnly) {
    function(args...);
  }
}

// Grows `context->thread_pool` for up to `num_threads` total threads and
// returns the effective concurrency (active workers plus the calling thread).
inline int EnsureEffectiveNumThreads(ContextImpl* context, int num_threads) {
  CHECK(context != nullptr);
  context->EnsureMinimumThreads(num_threads);
  return std::min(num_threads, context->thread_pool.Size() + 1);
}

// Coordinates and executes a single ParallelForRange invocation.
//
// Worker threads and the calling thread call Run() to claim and execute blocks
// from [start, end) until all `num_work_blocks` blocks are finished.
// `remaining_blocks_` counts completed blocks rather than queued tasks so
// nested parallel loops cannot deadlock when the thread pool is saturated.
template <typename F>
class ParallelForRunner {
 public:
  ParallelForRunner(int start,
                    int end,
                    int num_work_blocks,
                    int num_threads,
                    const F* function)
      : start_(start),
        end_(end),
        num_work_blocks_(num_work_blocks),
        num_threads_(num_threads),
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
    DCHECK_LT(thread_id, num_threads_);

    while (true) {
      const int block_id =
          next_block_id_.fetch_add(1, std::memory_order_relaxed);
      if (block_id >= num_work_blocks_) {
        break;
      }

      const auto [curr_start, curr_end] = BlockRange(block_id);
      InvokeWithThreadId(thread_id, *function_, curr_start, curr_end);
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
  std::pair<int, int> BlockRange(int block) const {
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
  const int num_threads_;
  const F* const function_;

  std::atomic<int> next_block_id_;
  std::atomic<int> next_thread_id_;
  absl::BlockingCounter remaining_blocks_;
};

// Executes `function` over contiguous, disjoint subranges covering [start, end)
// using at most `num_threads` threads. Runs inline on the calling thread if
// `num_threads == 1` or `(end - start) / 2 < min_block_size`; otherwise each
// subrange has size at least `min_block_size` (which must be positive).
template <typename F>
void ParallelForRange(ContextImpl* context,
                      int start,
                      int end,
                      int num_threads,
                      const F& function,
                      int min_block_size = 1) {
  CHECK_GT(num_threads, 0);
  CHECK_GT(min_block_size, 0);
  if (start >= end) {
    return;
  }
  if (num_threads > 1) {
    CHECK(context != nullptr);
  }

  const int effective_num_threads =
      (num_threads == 1 || (end - start) / 2 < min_block_size)
          ? 1
          : EnsureEffectiveNumThreads(context, num_threads);
  if (effective_num_threads == 1) {
    InvokeWithThreadId(0, function, start, end);
    return;
  }

  const int num_work_blocks = static_cast<int>(
      std::min<int64_t>((end - start) / min_block_size,
                        int64_t{effective_num_threads} * kWorkBlocksPerThread));

  // Allocate the runner on the heap because ParallelForRange returns as soon as
  // runner->Wait() finishes, even if some queued worker tasks have not yet been
  // popped from the thread pool. Tardy workers see AllBlocksClaimed() and exit
  // without dereferencing `function_`.
  const int num_active_threads =
      std::min(effective_num_threads, num_work_blocks);
  auto runner = std::make_shared<ParallelForRunner<F>>(
      start, end, num_work_blocks, num_active_threads, std::addressof(function));

  // Enqueue at most num_active_threads - 1 worker tasks; the calling thread
  // acts as the final worker via runner->Run() below.
  const int num_worker_tasks = num_active_threads - 1;
  for (int i = 0; i < num_worker_tasks; ++i) {
    if (runner->AllBlocksClaimed()) {
      break;
    }
    context->thread_pool.AddTask([runner]() { runner->Run(); });
  }

  runner->Run();
  runner->Wait();
}

// Executes `function` for every index in [start, end) using at most
// `num_threads` threads. Assumes each iteration takes approximately equal time;
// for uneven costs, use the partitioned or cumulative-cost overloads below.
template <typename F>
void ParallelFor(ContextImpl* context,
                 int start,
                 int end,
                 int num_threads,
                 const F& function) {
  ParallelForRange(context,
                   start,
                   end,
                   num_threads,
                   [&function](int thread_id, int seg_start, int seg_end) {
                     for (int i = seg_start; i < seg_end; ++i) {
                       InvokeWithThreadId(thread_id, function, i);
                     }
                   });
}

// Executes `function` for every index in [start, end), splitting work along
// precomputed `partitions` boundaries (for example, from
// PartitionRangeForParallelFor()) under the assumption that each segment
// [partitions[k], partitions[k + 1]) takes roughly equal time. If `partitions`
// is empty, falls back to unpartitioned `ParallelFor`; otherwise `partitions`
// must be strictly increasing with size > 1, `partitions.front() == start`, and
// `partitions.back() == end`.
template <typename F>
void ParallelFor(ContextImpl* context,
                 int start,
                 int end,
                 int num_threads,
                 const F& function,
                 const std::vector<int>& partitions) {
  CHECK_GT(num_threads, 0);
  if (start >= end) {
    return;
  }
  if (partitions.empty()) {
    ParallelFor(context, start, end, num_threads, function);
    return;
  }
  CHECK_GT(partitions.size(), 1);
  CHECK_EQ(partitions.front(), start);
  CHECK_EQ(partitions.back(), end);
  if (num_threads == 1 || end - start <= num_threads) {
    ParallelFor(context, start, end, num_threads, function);
    return;
  }

  const int num_partitions = static_cast<int>(partitions.size()) - 1;
  ParallelForRange(
      context,
      0,
      num_partitions,
      num_threads,
      [&function, &partitions](
          int thread_id, int partition_start, int partition_end) {
        const int seg_start = partitions[partition_start];
        const int seg_end = partitions[partition_end];
        DCHECK_LT(seg_start, seg_end);
        for (int i = seg_start; i < seg_end; ++i) {
          InvokeWithThreadId(thread_id, function, i);
        }
      });
}

// Executes `function` for every index in [start, end) (with `start >= 0`),
// partitioning the range into roughly equal-cost segments before scheduling.
//
// `cumulative_cost_data` is an array of length at least `end`;
// `cumulative_cost_fun(cumulative_cost_data[i])` must return a non-decreasing
// integer equal to the inclusive cumulative cost of iterations [0, i] (for
// example, for per-iteration costs [1, 1, 5, 3, 1, 4], it returns
// [1, 2, 7, 10, 11, 15]). Entries in [max(0, start - 1), end) may be read.
template <typename F, typename CumulativeCostData, typename CumulativeCostFun>
void ParallelFor(ContextImpl* context,
                 int start,
                 int end,
                 int num_threads,
                 const F& function,
                 const CumulativeCostData* cumulative_cost_data,
                 CumulativeCostFun&& cumulative_cost_fun) {
  CHECK_GT(num_threads, 0);
  if (start >= end) {
    return;
  }
  CHECK_GE(start, 0);
  CHECK(cumulative_cost_data != nullptr);
  const int effective_num_threads =
      num_threads == 1 ? 1 : EnsureEffectiveNumThreads(context, num_threads);
  if (effective_num_threads == 1 || end - start <= effective_num_threads) {
    ParallelFor(context, start, end, effective_num_threads, function);
    return;
  }

  const int max_partitions = static_cast<int>(std::min<int64_t>(
      int64_t{effective_num_threads} * kWorkBlocksPerThread, end - start));
  const std::vector<int> partitions = PartitionRangeForParallelFor(
      start,
      end,
      max_partitions,
      cumulative_cost_data,
      std::forward<CumulativeCostFun>(cumulative_cost_fun));
  CHECK_GT(partitions.size(), 1);
  ParallelFor(context, start, end, effective_num_threads, function, partitions);
}

}  // namespace ceres::internal

#endif  // CERES_INTERNAL_PARALLEL_FOR_H_
