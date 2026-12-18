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

#ifndef CERES_INTERNAL_CONCURRENT_QUEUE_H_
#define CERES_INTERNAL_CONCURRENT_QUEUE_H_

#include <optional>
#include <queue>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/synchronization/mutex.h"

namespace ceres::internal {

// A thread-safe multi-producer, multi-consumer FIFO queue.
//
// Producers enqueue items with Push(). Consumers pop items with WaitAndPop(),
// which blocks while the queue is empty until an item arrives or Close() is
// called. Once Close() is called, WaitAndPop() drains any remaining items in
// FIFO order and then returns std::nullopt. Close() is one-way and idempotent.
//
// Typical usage:
//
//   ConcurrentQueue<Task> queue;
//
//   // Worker threads:
//   while (std::optional<Task> task = queue.WaitAndPop()) {
//     ...
//   }
//
//   // Producer thread:
//   queue.Push(std::move(task));
//   ...
//   queue.Close();
template <typename T>
class ConcurrentQueue {
 public:
  ConcurrentQueue() = default;
  ConcurrentQueue(const ConcurrentQueue&) = delete;
  ConcurrentQueue& operator=(const ConcurrentQueue&) = delete;

  // Enqueues `value` and wakes a thread blocked in WaitAndPop(), if any.
  void Push(T value) ABSL_LOCKS_EXCLUDED(mutex_) {
    absl::MutexLock lock(mutex_);
    queue_.push(std::move(value));
  }

  // Removes and returns the next item. Blocks while the queue is empty until
  // an item is pushed or Close() is called. Returns std::nullopt only when the
  // queue is empty after Close().
  std::optional<T> WaitAndPop() ABSL_LOCKS_EXCLUDED(mutex_) {
    // Use a static function paired with `this` rather than a stack-local
    // lambda so all waiting threads pass an identical (fn, arg) pair to
    // absl::Condition, allowing absl::Mutex to deduplicate predicate checks
    // on unlock.
    absl::MutexLock lock(mutex_, absl::Condition(&HasWorkOrClosed, this));
    if (queue_.empty()) {
      return std::nullopt;
    }

    std::optional<T> value(std::move(queue_.front()));
    queue_.pop();
    return value;
  }

  // Closes the queue and wakes all threads blocked in WaitAndPop() so they exit
  // once remaining items are drained. Idempotent and irreversible.
  void Close() ABSL_LOCKS_EXCLUDED(mutex_) {
    absl::MutexLock lock(mutex_);
    closed_ = true;
  }

 private:
  static bool HasWorkOrClosed(const ConcurrentQueue* queue)
      ABSL_SHARED_LOCKS_REQUIRED(queue->mutex_) {
    return queue->closed_ || !queue->queue_.empty();
  }

  absl::Mutex mutex_;
  std::queue<T> queue_ ABSL_GUARDED_BY(mutex_);
  bool closed_ ABSL_GUARDED_BY(mutex_){false};
};

}  // namespace ceres::internal

#endif  // CERES_INTERNAL_CONCURRENT_QUEUE_H_
