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
#include <chrono>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "gtest/gtest.h"

namespace ceres::internal {

// Adds a number of tasks to the thread pool and ensures they all run.
TEST(ThreadPool, AddTask) {
  int value = 0;
  const int num_tasks = 100;
  {
    ThreadPool thread_pool(2);

    absl::Mutex mutex;

    for (int i = 0; i < num_tasks; ++i) {
      thread_pool.AddTask([&]() {
        absl::MutexLock lock(mutex);
        ++value;
      });
    }

    const auto all_done = [&]() { return value == num_tasks; };
    absl::MutexLock lock(mutex, absl::Condition(&all_done));
  }

  EXPECT_EQ(num_tasks, value);
}

// Adds a number of tasks to the queue and resizes the thread pool while the
// threads are executing their work.
TEST(ThreadPool, ResizingDuringExecution) {
  int value = 0;

  const int num_tasks = 100;

  // Run this test in a scope to delete the thread pool and all of the threads
  // are stopped.
  {
    ThreadPool thread_pool(/*num_threads=*/2);

    absl::Mutex mutex;

    // Acquire a lock on the mutex to prevent the threads from finishing their
    // execution so we can test resizing the thread pool while the workers are
    // executing a task.
    absl::MutexLock lock(mutex);

    // The same task for all of the workers to execute.
    auto task = [&]() {
      // This will block until the mutex is released inside Await.
      absl::MutexLock task_lock(mutex);
      ++value;
    };

    // Add the initial set of tasks to run.
    for (int i = 0; i < num_tasks / 2; ++i) {
      thread_pool.AddTask(task);
    }

    // Resize the thread pool while tasks are executing.
    thread_pool.Resize(/*num_threads=*/3);

    // Add more tasks to the thread pool to guarantee these are also completed.
    for (int i = 0; i < num_tasks / 2; ++i) {
      thread_pool.AddTask(task);
    }

    // Unlock the mutex to unblock all of the threads and wait until all of the
    // tasks are completed.
    const auto all_done = [&]() { return value == num_tasks; };
    mutex.Await(absl::Condition(&all_done));
  }

  EXPECT_EQ(num_tasks, value);
}

// Tests the destructor will wait until all running tasks are finished before
// destructing the thread pool.
TEST(ThreadPool, Destructor) {
  // Ensure the hardware supports more than 1 thread to ensure the test will
  // pass.
  const int num_hardware_threads = ThreadPool::MaxNumThreadsAvailable();
  if (num_hardware_threads <= 1) {
    GTEST_SKIP() << "Requires more than 1 hardware thread.";
  }

  absl::Mutex mutex;
  // Lock the mutex to ensure the tasks are blocked.
  mutex.lock();
  int value = 0;
  absl::Notification entering_destructor;

  // Create a thread that will instantiate and delete the thread pool.  This is
  // required because we need to block on the thread pool being deleted and
  // signal the tasks to finish.
  std::thread thread([&]() {
    ThreadPool thread_pool(/*num_threads=*/2);

    for (int i = 0; i < 100; ++i) {
      thread_pool.AddTask([&]() {
        // This will block until the mutex is released.
        absl::MutexLock lock(mutex);
        ++value;
      });
    }
    entering_destructor.Notify();
    // The thread pool should be deleted.
  });

  entering_destructor.WaitForNotification();
  // Give the destructor time to enter join() before unlocking the tasks.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  // Unlock the tasks.
  mutex.unlock();

  // Wait for the thread to complete.
  thread.join();

  EXPECT_EQ(100, value);
}

TEST(ThreadPool, Resize) {
  // Ensure the hardware supports more than 1 thread to ensure the test will
  // pass.
  const int num_hardware_threads = ThreadPool::MaxNumThreadsAvailable();
  if (num_hardware_threads <= 1) {
    GTEST_SKIP() << "Requires more than 1 hardware thread.";
  }

  ThreadPool thread_pool(1);

  EXPECT_EQ(1, thread_pool.Size());

  thread_pool.Resize(2);

  EXPECT_EQ(2, thread_pool.Size());

  // Try reducing the thread pool size and verify it stays the same size.
  thread_pool.Resize(1);
  EXPECT_EQ(2, thread_pool.Size());
}

TEST(ThreadPool, MoveOnlyTask) {
  int result = 0;
  {
    ThreadPool thread_pool(2);
    absl::Mutex mutex;
    bool done = false;
    auto payload = std::make_unique<int>(1234);

    thread_pool.AddTask([&, ptr = std::move(payload)]() {
      absl::MutexLock lock(mutex);
      result = *ptr;
      done = true;
    });

    absl::MutexLock lock(mutex, absl::Condition(&done));
  }
  EXPECT_EQ(result, 1234);
}

TEST(ThreadPool, ZeroThreadPoolLifecycle) {
  // Pending tasks added to a zero-thread pool run once Resize() spawns workers.
  {
    ThreadPool pool;
    EXPECT_EQ(pool.Size(), 0);

    absl::BlockingCounter done(4);
    std::atomic<int> count{0};
    for (int i = 0; i < 4; ++i) {
      pool.AddTask([&]() {
        count.fetch_add(1, std::memory_order_relaxed);
        done.DecrementCount();
      });
    }
    EXPECT_EQ(count.load(std::memory_order_relaxed), 0);
    pool.Resize(2);
    done.Wait();
    EXPECT_EQ(count.load(std::memory_order_relaxed), 4);
  }

  // Destroying a zero-thread pool with pending tasks destroys the tasks cleanly
  // without hanging.
  std::weak_ptr<int> weak_token;
  {
    ThreadPool pool;
    auto token = std::make_shared<int>(7);
    weak_token = token;
    pool.AddTask([token = std::move(token)]() {});
    EXPECT_FALSE(weak_token.expired());
  }
  EXPECT_TRUE(weak_token.expired());
}

TEST(ThreadPool, ResizeEdgeCases) {
  ThreadPool pool;
  EXPECT_EQ(pool.MaxThreads(), ThreadPool::MaxNumThreadsAvailable());
  pool.Resize(0);
  EXPECT_EQ(pool.Size(), 0);
  pool.Resize(-5);
  EXPECT_EQ(pool.Size(), 0);

  const int max_threads = ThreadPool::MaxNumThreadsAvailable();
  if (max_threads <= 64) {
    pool.Resize(max_threads + 4);
    EXPECT_EQ(pool.Size(), max_threads);
    // Repeated Resize() at or above MaxThreads() takes the lock-free fast path
    // without changing Size().
    pool.Resize(max_threads + 8);
    EXPECT_EQ(pool.Size(), max_threads);
  }
}

TEST(ThreadPool, CaptureDestroyedPromptlyAfterTask) {
  ThreadPool pool(/*num_threads=*/1);
  auto token = std::make_shared<int>(42);
  std::weak_ptr<int> weak_token = token;
  absl::Notification ran;

  pool.AddTask([token = std::move(token), &ran]() { ran.Notify(); });
  ran.WaitForNotification();

  // Wait for ThreadMainLoop to execute `task = nullptr;` while the worker
  // stays alive and returns to waiting on the empty queue.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!weak_token.expired() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_TRUE(weak_token.expired());
}

TEST(ThreadPool, TaskCallsResizeAndSizeDuringDestruction) {
  absl::Notification entering_destructor;
  std::atomic<bool> task_finished{false};

  {
    ThreadPool pool(/*num_threads=*/1);
    pool.AddTask([&]() {
      entering_destructor.WaitForNotification();
      // ~ThreadPool() sets Size() to 0 before joining workers, so waiting for
      // Size() == 0 deterministically places Resize() inside ~ThreadPool().
      while (pool.Size() != 0) {
        std::this_thread::yield();
      }
      pool.Resize(4);
      EXPECT_EQ(pool.Size(), 0);
      task_finished.store(true, std::memory_order_release);
    });
    entering_destructor.Notify();
  }

  EXPECT_TRUE(task_finished.load(std::memory_order_acquire));
}

TEST(ThreadPool, TaskAndDestructorEnqueueTasks) {
  struct EnqueueOnDestroy {
    ThreadPool* pool;
    absl::BlockingCounter* done;
    ~EnqueueOnDestroy() {
      if (pool != nullptr) {
        pool->AddTask([done = this->done]() { done->DecrementCount(); });
      }
    }
    EnqueueOnDestroy(ThreadPool* p, absl::BlockingCounter* d)
        : pool(p), done(d) {}
    EnqueueOnDestroy(EnqueueOnDestroy&& other) noexcept
        : pool(std::exchange(other.pool, nullptr)), done(other.done) {}
    EnqueueOnDestroy(const EnqueueOnDestroy&) = delete;
    EnqueueOnDestroy& operator=(const EnqueueOnDestroy&) = delete;
  };

  ThreadPool pool(/*num_threads=*/2);
  absl::BlockingCounter done(3);
  EnqueueOnDestroy guard(&pool, &done);
  pool.AddTask([&pool, &done, g = std::move(guard)]() {
    pool.AddTask([&done]() { done.DecrementCount(); });
    done.DecrementCount();
  });
  done.Wait();
}

TEST(ThreadPool, ConcurrentAddTaskAndResize) {
  constexpr int kNumCallers = 4;
  constexpr int kTasksPerCaller = 1000;
  constexpr int kTotalTasks = kNumCallers * kTasksPerCaller;

  ThreadPool pool(/*num_threads=*/1);
  absl::BlockingCounter done(kTotalTasks);
  std::atomic<int> sum{0};

  std::vector<std::thread> callers;
  callers.reserve(kNumCallers);
  for (int c = 0; c < kNumCallers; ++c) {
    callers.emplace_back([&, c]() {
      pool.Resize(c + 2);
      for (int i = 0; i < kTasksPerCaller; ++i) {
        pool.AddTask([&]() {
          sum.fetch_add(1, std::memory_order_relaxed);
          done.DecrementCount();
        });
      }
    });
  }

  for (std::thread& caller : callers) {
    caller.join();
  }
  done.Wait();
  EXPECT_EQ(sum.load(std::memory_order_relaxed), kTotalTasks);
}

}  // namespace ceres::internal
