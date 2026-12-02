#include "thread_pool.h"

ThreadPool& ThreadPool::Shared() {
  static ThreadPool pool;
  return pool;
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  work_ready_.notify_all();

  for (std::thread& thread : threads_) thread.join();
}

void ThreadPool::Run(int count, const Body& body,
                     const std::function<void()>& caller) {
  std::lock_guard run_lock(run_mutex_);

  {
    std::lock_guard lock(mutex_);
    while (static_cast<int>(threads_.size()) < count) {
      const int index = static_cast<int>(threads_.size());
      threads_.emplace_back([this, index] { Loop(index); });
    }

    body_ = &body;
    count_ = count;
    running_ = count;
    ++run_;
  }
  work_ready_.notify_all();

  // Waits for the pooled threads, also when `caller` throws.
  struct Join {
    ThreadPool& pool;

    ~Join() {
      std::unique_lock lock(pool.mutex_);
      pool.work_done_.wait(lock, [&] { return pool.running_ == 0; });
      pool.body_ = nullptr;
    }
  } join{*this};

  caller();
}

// Runs the body of every Run call that includes pooled thread `index`.
void ThreadPool::Loop(int index) {
  std::uint64_t seen_run = 0;
  std::unique_lock lock(mutex_);

  while (true) {
    work_ready_.wait(lock, [&] {
      return stopping_ || (run_ != seen_run && index < count_);
    });
    if (stopping_) return;

    seen_run = run_;
    const Body& body = *body_;

    lock.unlock();
    body(index);
    lock.lock();

    if (--running_ == 0) work_done_.notify_all();
  }
}
