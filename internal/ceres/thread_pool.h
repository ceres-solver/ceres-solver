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

#ifndef CERES_INTERNAL_THREAD_POOL_H_
#define CERES_INTERNAL_THREAD_POOL_H_

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/synchronization/mutex.h"
#include "ceres/concurrent_queue.h"
#include "ceres/internal/export.h"

namespace ceres::internal {

// A thread-safe worker pool with an unbounded FIFO task queue.
//
// The pool starts with zero worker threads (so single-threaded Ceres pays no
// thread-creation cost) and grows on demand via Resize() up to MaxThreads();
// it never shrinks. Tasks added while Size() == 0 remain queued until Resize()
// spawns workers, or are discarded if the pool is destroyed first.
//
// Resize() is safe to call concurrently with AddTask() and from running tasks
// (it becomes a no-op once destruction begins). ~ThreadPool() drains all queued
// tasks on active workers and joins them. Tasks passed to AddTask() must be
// non-null and must not throw exceptions.
class CERES_NO_EXPORT ThreadPool {
 public:
  // Returns std::thread::hardware_concurrency(), or INT_MAX if unknown.
  static int MaxNumThreadsAvailable();

  // Creates a pool with zero workers.
  ThreadPool();

  // Creates a pool with num_threads workers, clamped to [0, MaxThreads()].
  explicit ThreadPool(int num_threads);

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Drains queued tasks on active workers and joins them.
  ~ThreadPool() ABSL_LOCKS_EXCLUDED(thread_pool_mutex_);

  // Grows the pool to num_threads workers, clamped to [0, MaxThreads()];
  // never shrinks.
  void Resize(int num_threads) ABSL_LOCKS_EXCLUDED(thread_pool_mutex_) {
    const int target = std::clamp(num_threads, 0, max_threads_);
    if (target <= num_threads_.load(std::memory_order_relaxed)) {
      return;
    }
    ResizeImpl(target);
  }

  // Enqueues a non-null, non-throwing task to run on a worker thread.
  void AddTask(absl::AnyInvocable<void() &&> func);

  // Returns the current number of active worker threads (0 during shutdown).
  int Size() const { return num_threads_.load(std::memory_order_relaxed); }

  // Returns the upper bound on worker count.
  int MaxThreads() const { return max_threads_; }

 private:
  void ResizeImpl(int target) ABSL_LOCKS_EXCLUDED(thread_pool_mutex_);

  // Worker entry point: pops and runs tasks until task_queue_.WaitAndPop()
  // returns std::nullopt after Close() has drained the queue.
  void WorkerLoop();

  // Cached once at construction so hot-path Resize() checks avoid calling
  // std::thread::hardware_concurrency() (which may invoke a syscall).
  const int max_threads_;

  // Member order invariant: task_queue_ is declared before thread_pool_ so it
  // is constructed before any worker can start and outlives all worker threads
  // (which are explicitly joined in ~ThreadPool()).
  ConcurrentQueue<absl::AnyInvocable<void() &&>> task_queue_;

  absl::Mutex thread_pool_mutex_;
  std::vector<std::thread> thread_pool_ ABSL_GUARDED_BY(thread_pool_mutex_);
  bool stopped_ ABSL_GUARDED_BY(thread_pool_mutex_){false};
  std::atomic<int> num_threads_{0};
};

}  // namespace ceres::internal

#endif  // CERES_INTERNAL_THREAD_POOL_H_
