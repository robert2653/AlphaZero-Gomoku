// Times MCTS::Search on one fixed position for a few K x B settings, so the
// same program can be built against several branches and compared.
// Usage: kb_bench <build-name> <rounds> <playouts> <csv>
// Build with -DHAS_SEQUENTIAL on branches that have BatchSource::kSequential.
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <ATen/Parallel.h>

#include "mcts.h"
#include "policy_value_network.h"

namespace {

struct Config {
  std::string name;
  SearchOptions options;
};

Config Workers(int threads, int batch, int playouts) {
  Config c{"workers " + std::to_string(threads) + "/" + std::to_string(batch),
           {}};
  c.options.num_threads = threads;
  c.options.batch_size = batch;
  c.options.num_playouts = playouts;
  c.options.parallel_mode = ParallelMode::kWuPuct;
  return c;
}

#ifdef HAS_SEQUENTIAL
Config Sequential(int batch, int playouts) {
  Config c{"sequential 1/" + std::to_string(batch), {}};
  c.options.batch_size = batch;
  c.options.num_playouts = playouts;
  c.options.parallel_mode = ParallelMode::kWuPuct;
  c.options.batch_source = BatchSource::kSequential;
  return c;
}
#endif

GamePosition Opening() {
  GamePosition position;
  for (Action a : {ToAction(7, 7), ToAction(7, 8), ToAction(8, 7),
                   ToAction(6, 7)}) {
    position.PlayMove(a);
  }
  return position;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: kb_bench <build> <rounds> <playouts> <csv>\n";
    return 2;
  }
  const std::string build = argv[1];
  const int rounds = std::atoi(argv[2]);
  const int playouts = std::atoi(argv[3]);
  at::set_num_threads(1);

  std::vector<Config> configs = {
      Workers(1, 1, playouts),  Workers(16, 1, playouts),
      Workers(4, 4, playouts),  Workers(8, 8, playouts),
      Workers(16, 16, playouts),
#ifdef HAS_SEQUENTIAL
      Sequential(4, playouts),  Sequential(8, playouts),
      Sequential(16, playouts),
#endif
  };

  PolicyValueNetwork network("model/alpha-zero.pt",
                             PolicyValueNetwork::Device::kCuda);
  const GamePosition position = Opening();
  for (int warm = 0; warm < 2; ++warm) {
    for (const Config& c : configs) {
      MCTS mcts(c.options);
      mcts.Search(position, network);
    }
  }

  std::ofstream csv(argv[4], std::ios::app);
  for (int round = 0; round < rounds; ++round) {
    for (const Config& c : configs) {
      MCTS mcts(c.options);
      SearchTiming timing;
      const auto start = std::chrono::steady_clock::now();
      mcts.Search(position, network, &timing);
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
      csv << build << "," << round << "," << c.name << "," << ms << ","
          << timing.inference_ms << "," << timing.batches << ","
          << timing.batched_positions << "," << timing.collisions << "\n";
    }
  }
  return 0;
}
