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

#include "ceres/concurrent_queue.h"

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "gtest/gtest.h"

namespace ceres::internal {

TEST(ConcurrentQueue, PushWaitAndPopFifoOrder) {
  ConcurrentQueue<int> queue;

  constexpr int kNumItems = 10;
  for (int i = 0; i < kNumItems; ++i) {
    queue.Push(i);
  }

  for (int i = 0; i < kNumItems; ++i) {
    EXPECT_EQ(queue.WaitAndPop(), i);
  }
}

TEST(ConcurrentQueue, WaitAndPopAfterClose) {
  ConcurrentQueue<int> queue;

  queue.Push(13456);
  EXPECT_EQ(queue.WaitAndPop(), 13456);

  queue.Close();

  // WaitAndPop returns std::nullopt once empty and closed.
  EXPECT_EQ(queue.WaitAndPop(), std::nullopt);
  EXPECT_EQ(queue.WaitAndPop(), std::nullopt);

  // Calling Close multiple times is idempotent.
  queue.Close();
  EXPECT_EQ(queue.WaitAndPop(), std::nullopt);

  // Items pushed after Close are still returned in FIFO order before WaitAndPop
  // returns std::nullopt again.
  queue.Push(989);
  queue.Push(789);
  EXPECT_EQ(queue.WaitAndPop(), 989);
  EXPECT_EQ(queue.WaitAndPop(), 789);
  EXPECT_EQ(queue.WaitAndPop(), std::nullopt);
}

TEST(ConcurrentQueue, WaitAndPopBlocksUntilPush) {
  ConcurrentQueue<int> queue;

  std::optional<int> value;
  bool waiting = false;
  absl::Mutex mutex;
  absl::Notification started;

  std::thread thread([&]() {
    {
      absl::MutexLock lock(mutex);
      waiting = true;
    }
    started.Notify();

    std::optional<int> element = queue.WaitAndPop();

    {
      absl::MutexLock lock(mutex);
      waiting = false;
      value = element;
    }
  });

  started.WaitForNotification();
  // Give the thread time to enter WaitAndPop() and verify it remains blocked.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  {
    absl::MutexLock lock(mutex);
    EXPECT_TRUE(waiting);
    EXPECT_EQ(value, std::nullopt);
  }

  queue.Push(13456);
  thread.join();

  EXPECT_EQ(value, 13456);
}

TEST(ConcurrentQueue, MoveOnlyElements) {
  ConcurrentQueue<std::unique_ptr<int>> queue;
  queue.Push(std::make_unique<int>(42));
  queue.Push(std::make_unique<int>(99));

  std::optional<std::unique_ptr<int>> first = queue.WaitAndPop();
  ASSERT_TRUE(first.has_value());
  ASSERT_NE(*first, nullptr);
  EXPECT_EQ(**first, 42);

  std::optional<std::unique_ptr<int>> second = queue.WaitAndPop();
  ASSERT_TRUE(second.has_value());
  ASSERT_NE(*second, nullptr);
  EXPECT_EQ(**second, 99);
}

TEST(ConcurrentQueue, MultipleWaitersUnblockedByClose) {
  constexpr int kNumWaiters = 8;
  ConcurrentQueue<int> queue;
  absl::BlockingCounter started(kNumWaiters);
  std::atomic<int> exited_without_value{0};

  std::vector<std::thread> threads;
  threads.reserve(kNumWaiters);
  for (int i = 0; i < kNumWaiters; ++i) {
    threads.emplace_back([&]() {
      started.DecrementCount();
      if (!queue.WaitAndPop().has_value()) {
        exited_without_value.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  started.Wait();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  queue.Close();

  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(exited_without_value.load(std::memory_order_relaxed), kNumWaiters);
}

TEST(ConcurrentQueue, CloseDrainsRemainingItems) {
  constexpr int kNumItems = 1000;
  constexpr int kNumConsumers = 8;
  ConcurrentQueue<int> queue;
  for (int i = 0; i < kNumItems; ++i) {
    queue.Push(i);
  }
  queue.Close();

  std::vector<std::atomic<int>> seen(kNumItems);
  for (auto& count : seen) {
    count.store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> consumers;
  consumers.reserve(kNumConsumers);
  for (int i = 0; i < kNumConsumers; ++i) {
    consumers.emplace_back([&]() {
      while (std::optional<int> value = queue.WaitAndPop()) {
        ASSERT_GE(*value, 0);
        ASSERT_LT(*value, kNumItems);
        seen[*value].fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  for (std::thread& consumer : consumers) {
    consumer.join();
  }
  for (int i = 0; i < kNumItems; ++i) {
    EXPECT_EQ(seen[i].load(std::memory_order_relaxed), 1) << "item " << i;
  }
}

TEST(ConcurrentQueue, MultiProducerMultiConsumerStress) {
  constexpr int kNumProducers = 4;
  constexpr int kNumConsumers = 4;
  constexpr int kItemsPerProducer = 2500;
  constexpr int kTotalItems = kNumProducers * kItemsPerProducer;

  ConcurrentQueue<int> queue;
  std::vector<std::atomic<int>> seen(kTotalItems);
  for (auto& count : seen) {
    count.store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> consumers;
  consumers.reserve(kNumConsumers);
  for (int c = 0; c < kNumConsumers; ++c) {
    consumers.emplace_back([&]() {
      while (std::optional<int> value = queue.WaitAndPop()) {
        ASSERT_GE(*value, 0);
        ASSERT_LT(*value, kTotalItems);
        seen[*value].fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  std::vector<std::thread> producers;
  producers.reserve(kNumProducers);
  for (int p = 0; p < kNumProducers; ++p) {
    producers.emplace_back([&, p]() {
      const int base = p * kItemsPerProducer;
      for (int i = 0; i < kItemsPerProducer; ++i) {
        queue.Push(base + i);
      }
    });
  }

  for (std::thread& producer : producers) {
    producer.join();
  }
  queue.Close();
  for (std::thread& consumer : consumers) {
    consumer.join();
  }

  for (int i = 0; i < kTotalItems; ++i) {
    EXPECT_EQ(seen[i].load(std::memory_order_relaxed), 1) << "item " << i;
  }
}

}  // namespace ceres::internal
