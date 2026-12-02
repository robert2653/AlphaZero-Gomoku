#pragma once

#include <atomic>
#include <vector>

#include <ATen/Parallel.h>

#include "policy_value_network.h"

// Runs every evaluation with a chosen number of LibTorch intra-op threads.
//
// LibTorch reads at::set_num_threads into a thread only once, at that
// thread's first parallel call, and keeps it from then on. Search threads
// that live across searches (a thread pool) therefore ignore a later
// at::set_num_threads made on another thread. This wrapper sets the count on
// the thread that evaluates, right before it evaluates, and only when that
// thread's count differs, so the setting follows each configuration.
class IntraOpEvaluator final : public PolicyValueEvaluator {
 public:
  // threads = 0 leaves LibTorch's setting alone.
  IntraOpEvaluator(PolicyValueEvaluator& inner, int threads)
      : inner_(inner), threads_(threads) {}

  void set_threads(int threads) { threads_.store(threads); }

  Evaluation Evaluate(const GamePosition& position) override {
    Apply();
    return inner_.Evaluate(position);
  }

  std::vector<Evaluation> EvaluateBatch(
      const std::vector<GamePosition>& positions) override {
    Apply();
    return inner_.EvaluateBatch(positions);
  }

 private:
  void Apply() const {
    const int threads = threads_.load();
    if (threads > 0 && at::get_num_threads() != threads) {
      at::set_num_threads(threads);
    }
  }

  PolicyValueEvaluator& inner_;
  std::atomic<int> threads_;
};
