#include "inference_queue.h"

#include <algorithm>
#include <cassert>

#include "spin_wait.h"

struct InferenceQueue::Request {
  GamePosition position;
  Evaluation result;
  std::chrono::steady_clock::time_point enqueued;

  // Set under the queue mutex and polled by the waiting client.
  std::atomic<bool> done{false};
};

// ---------------------------------------------------------------------------
// Lifecycle and client requests
// ---------------------------------------------------------------------------

InferenceQueue::InferenceQueue(PolicyValueEvaluator& evaluator, int batch_size,
                               std::chrono::microseconds timeout)
    : evaluator_(evaluator),
      batch_size_(static_cast<size_t>(batch_size)),
      timeout_(timeout),
      evaluator_thread_([this] { Run(); }) {}

InferenceQueue::~InferenceQueue() {
  {
    std::lock_guard lock(mutex_);
    assert(clients_ == 0 && pending_.empty());
    closing_ = true;
    ++events_;
  }

  evaluator_thread_.join();
}

InferenceQueue::Client InferenceQueue::Connect() {
  std::lock_guard lock(mutex_);
  ++clients_;
  return Client(this);
}

InferenceQueue::Stats InferenceQueue::stats() const {
  std::lock_guard lock(mutex_);
  return stats_;
}

Evaluation InferenceQueue::Evaluate(const GamePosition& position) {
  Request request{position, {}, std::chrono::steady_clock::now()};
  {
    std::lock_guard lock(mutex_);
    if (error_) std::rethrow_exception(error_);

    pending_.push_back(&request);
    ++events_;
  }

  // Poll until the evaluator thread has published this request's result.
  SpinWait wait;
  while (!request.done.load()) wait.Pause();

  // The evaluator sets `done` while holding the mutex, so taking the mutex
  // here waits until it has stopped touching the request.
  std::lock_guard lock(mutex_);
  if (error_) std::rethrow_exception(error_);
  return request.result;
}

void InferenceQueue::Disconnect() {
  std::lock_guard lock(mutex_);
  --clients_;
  ++events_;
}

// ---------------------------------------------------------------------------
// Batch evaluation loop
// ---------------------------------------------------------------------------

bool InferenceQueue::IsBatchReady() const {
  return pending_.size() >= batch_size_ ||
         static_cast<int>(pending_.size()) >= clients_;
}

void InferenceQueue::Run() {
  std::vector<Request*> batch;
  while (WaitForBatch(batch)) EvaluateBatch(batch);
}

// Fills `batch` with up to `batch_size_` requests once a batch is ready or the
// oldest request has timed out. Returns false when the queue is shutting down.
bool InferenceQueue::WaitForBatch(std::vector<Request*>& batch) {
  using Clock = std::chrono::steady_clock;
  batch.clear();

  SpinWait wait;
  std::int64_t seen_events = -1;
  Clock::time_point deadline = Clock::time_point::max();

  while (true) {
    // Take the mutex only when the queue changed or the timeout expired.
    const std::int64_t events = events_.load();
    if (events != seen_events || Clock::now() >= deadline) {
      seen_events = events;

      std::lock_guard lock(mutex_);
      if (pending_.empty()) {
        if (closing_) return false;
        deadline = Clock::time_point::max();
      } else {
        deadline = pending_.front()->enqueued + timeout_;
        if (IsBatchReady() || Clock::now() >= deadline) {
          const size_t count = std::min(batch_size_, pending_.size());
          batch.assign(pending_.begin(), pending_.begin() + count);
          pending_.erase(pending_.begin(), pending_.begin() + count);
          return true;
        }
      }
    }

    wait.Pause();
  }
}

// Runs one model call for `batch` and publishes the results to its clients.
void InferenceQueue::EvaluateBatch(const std::vector<Request*>& batch) {
  // Run model inference without holding the queue mutex. The requests stay
  // valid and unchanged because their clients are blocked until `done` is set.
  std::vector<GamePosition> positions;
  positions.reserve(batch.size());
  for (const Request* request : batch) {
    positions.push_back(request->position);
  }

  std::vector<Evaluation> results;
  std::exception_ptr error;
  const auto start = std::chrono::steady_clock::now();
  try {
    results = evaluator_.EvaluateBatch(positions);
    assert(results.size() == positions.size());
  } catch (...) {
    error = std::current_exception();
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;

  // Update statistics and release waiting clients.
  std::lock_guard lock(mutex_);
  stats_.inference_ms +=
      std::chrono::duration<double, std::milli>(elapsed).count();
  ++stats_.batches;
  stats_.batched_positions += static_cast<std::int64_t>(positions.size());

  if (error && !error_) error_ = error;

  for (size_t i = 0; i < batch.size(); ++i) {
    if (!error) batch[i]->result = results[i];
    batch[i]->done.store(true);
  }

  if (error_) {
    for (Request* request : pending_) request->done.store(true);
    pending_.clear();
  }
}
