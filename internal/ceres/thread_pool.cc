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

#include "ceres/thread_pool.h"

#include <atomic>
#include <limits>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/synchronization/mutex.h"

namespace ceres::internal {

int ThreadPool::MaxNumThreadsAvailable() {
  const int num_hardware_threads =
      static_cast<int>(std::thread::hardware_concurrency());
  // hardware_concurrency() can return 0 if the value is not well defined or not
  // computable.
  return num_hardware_threads == 0 ? std::numeric_limits<int>::max()
                                   : num_hardware_threads;
}

ThreadPool::ThreadPool() : max_threads_(MaxNumThreadsAvailable()) {}

ThreadPool::ThreadPool(int num_threads)
    : max_threads_(MaxNumThreadsAvailable()) {
  Resize(num_threads);
}

ThreadPool::~ThreadPool() {
  std::vector<std::thread> threads = [this] {
    absl::MutexLock lock(thread_pool_mutex_);
    stopped_ = true;
    num_threads_.store(0, std::memory_order_relaxed);
    return std::exchange(thread_pool_, {});
  }();
  // Release thread_pool_mutex_ before closing the queue and joining workers so
  // a running task calling Resize() sees stopped_ == true and returns instead
  // of deadlocking against join().
  task_queue_.Close();
  for (std::thread& thread : threads) {
    thread.join();
  }
}

void ThreadPool::ResizeLocked(int target) {
  absl::MutexLock lock(thread_pool_mutex_);
  if (stopped_) {
    return;
  }

  const int num_current_threads = static_cast<int>(thread_pool_.size());
  if (num_current_threads >= target) {
    return;
  }

  for (int i = num_current_threads; i < target; ++i) {
    thread_pool_.emplace_back(&ThreadPool::WorkerLoop, this);
  }
  num_threads_.store(static_cast<int>(thread_pool_.size()),
                     std::memory_order_relaxed);
}

void ThreadPool::AddTask(absl::AnyInvocable<void() &&> func) {
  DCHECK(func != nullptr);
  task_queue_.Push(std::move(func));
}

void ThreadPool::WorkerLoop() {
  while (auto task = task_queue_.WaitAndPop()) {
    std::move(*task)();
  }
}

}  // namespace ceres::internal
