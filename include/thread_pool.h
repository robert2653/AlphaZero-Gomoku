#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// Pool of threads that are created on first use and then reused by every call
// to Run, so that later work runs on threads that already exist. Idle threads
// sleep on a condition variable.
class ThreadPool {
 public:
  using Body = std::function<void(int)>;

  // Returns the pool shared by the whole process.
  static ThreadPool& Shared();

  ThreadPool() = default;
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ~ThreadPool();

  // Runs `body(i)` on pooled thread `i` for every `i` in [0, count) while the
  // calling thread runs `caller`, and returns once all of them have finished.
  // Pooled thread `i` is the same thread in every call. Concurrent calls run
  // one after another. `body` must not throw.
  void Run(int count, const Body& body, const std::function<void()>& caller);

 private:
  void Loop(int index);

  // Held for the whole of Run.
  std::mutex run_mutex_;

  // Guards the fields below.
  std::mutex mutex_;
  std::condition_variable work_ready_;
  std::condition_variable work_done_;
  const Body* body_ = nullptr;
  int count_ = 0;
  int running_ = 0;
  std::uint64_t run_ = 0;
  bool stopping_ = false;

  std::vector<std::thread> threads_;
};
