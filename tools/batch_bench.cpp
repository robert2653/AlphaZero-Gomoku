// Times one network call (PolicyValueNetwork::EvaluateBatch) for batch sizes
// 1..32, 48 and 64, with no search around it. Each call includes what the
// search pays per batch: encoding, copy to the device, forward pass, copy
// back. Rounds visit the batch sizes in a different random order each time.
// Usage: batch_bench <model.pt> <cuda|cpu> <rounds> <calls> <csv>
//                    [cpu_threads] [batches]
//   cpu_threads: LibTorch intra-op threads for cpu (default 1)
//   batches:     comma-separated batch sizes (default 1..32,48,64)
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <ATen/Parallel.h>

#include "policy_value_network.h"

namespace {

// `count` different positions: a short opening plus one extra legal move.
std::vector<GamePosition> Positions(int count) {
  GamePosition base;
  for (Action a : {ToAction(7, 7), ToAction(7, 8), ToAction(8, 7),
                   ToAction(6, 7)}) {
    base.PlayMove(a);
  }
  std::vector<GamePosition> positions;
  for (Action a = 0; static_cast<int>(positions.size()) < count; ++a) {
    if (!base.IsLegalMove(a % kActionCount)) continue;
    GamePosition p = base;
    p.PlayMove(a % kActionCount);
    positions.push_back(p);
  }
  return positions;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "usage: batch_bench <model.pt> <cuda|cpu> <rounds> <calls> "
                 "<csv>\n";
    return 2;
  }
  const std::string device_name = argv[2];
  const int rounds = std::atoi(argv[3]);
  const int calls = std::atoi(argv[4]);
  const auto device = device_name == "cpu" ? PolicyValueNetwork::Device::kCpu
                                           : PolicyValueNetwork::Device::kCuda;
  const int cpu_threads = argc > 6 ? std::atoi(argv[6]) : 1;
  if (device_name == "cpu") at::set_num_threads(cpu_threads);
  PolicyValueNetwork network(argv[1], device);

  std::vector<int> sizes;
  if (argc > 7) {
    std::stringstream list(argv[7]);
    for (std::string item; std::getline(list, item, ',');) {
      sizes.push_back(std::atoi(item.c_str()));
    }
  } else {
    for (int b = 1; b <= 32; ++b) sizes.push_back(b);
    sizes.push_back(48);
    sizes.push_back(64);
  }
  const std::vector<GamePosition> all = Positions(64);

  // Warm up every shape once before timing.
  for (int b : sizes) {
    std::vector<GamePosition> batch(all.begin(), all.begin() + b);
    for (int i = 0; i < 20; ++i) network.EvaluateBatch(batch);
  }

  std::ofstream csv(argv[5]);
  csv << "round,device,torch_threads,batch,calls,ms_per_call,ms_per_position\n";
  std::mt19937 rng(20261204);
  for (int r = 0; r < rounds; ++r) {
    std::vector<int> order = sizes;
    std::shuffle(order.begin(), order.end(), rng);
    for (int b : order) {
      std::vector<GamePosition> batch(all.begin(), all.begin() + b);
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < calls; ++i) network.EvaluateBatch(batch);
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count() /
                        calls;
      csv << r << ',' << device_name << ',' << at::get_num_threads() << ','
          << b << ',' << calls << ',' << ms << ',' << ms / b << '\n';
    }
    std::cerr << "round " << r + 1 << "/" << rounds << " done\n";
  }
  return 0;
}
