// Repeats search timings to tell small differences from noise.
//
// Runs every configuration once per round, for `rounds` rounds, so slow
// drift (clock boost, heat, background load) hits all of them alike. Prints
// mean, standard deviation and a 95% confidence interval per configuration,
// then paired comparisons: within each round, time(a) / time(b), and how many
// rounds `b` was faster. Every run is also written to a CSV file.
//
// Usage: search_stats [rounds] [playouts] [csv]
//                     [compare|grid|cpu|balance-cpu|balance-gpu]
//   compare: the workers vs one-thread batching comparisons (default)
//   grid:    every K (threads) x B (batch size) in {1, 2, 4, 8, 16} with
//            B <= K, plus one thread filling each B, printed as a table
//   cpu:     runs the model on the CPU and compares two ways to spend the
//            same cores: MCTS workers that each evaluate on one core
//            (BatchSource::kDirect, LibTorch limited to one thread), against
//            one MCTS thread whose every evaluation LibTorch spreads over
//            the cores (intra-op threads)
//   balance-cpu, balance-gpu: load balance. Times 8 and 12 MCTS workers
//            that each evaluate on one CPU core (direct), or the serial
//            search and 16 workers x batch 16 on the GPU, and also writes
//            every worker's own playout count and phase times to
//            <csv minus .csv>_workers.csv
// compare, grid and balance-gpu use model/alpha-zero.pt on CUDA.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include <ATen/Parallel.h>

#include "intra_op_evaluator.h"
#include "mcts.h"
#include "policy_value_network.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Config {
  std::string name;
  SearchOptions options;
  // LibTorch intra-op threads for this configuration; 0 leaves it unchanged.
  int torch_threads = 0;
};

struct Stats {
  double mean = 0.0;
  double sd = 0.0;
  double half_ci = 0.0;  // 95% confidence half-width of the mean.
};

// Two-sided 95% t quantile for n - 1 degrees of freedom (n >= 2).
double TQuantile(size_t n) {
  static const double kTable[] = {12.706, 4.303, 3.182, 2.776, 2.571, 2.447,
                                  2.365,  2.306, 2.262, 2.228, 2.201, 2.179,
                                  2.160,  2.145, 2.131, 2.120, 2.110, 2.101,
                                  2.093,  2.086, 2.080, 2.074, 2.069, 2.064,
                                  2.060,  2.056, 2.052, 2.048, 2.045};
  const size_t df = n - 1;
  return df <= std::size(kTable) ? kTable[df - 1] : 1.96;
}

Stats Summarize(const std::vector<double>& values) {
  Stats stats;
  const double n = static_cast<double>(values.size());
  for (double v : values) stats.mean += v / n;
  double squares = 0.0;
  for (double v : values) squares += (v - stats.mean) * (v - stats.mean);
  stats.sd = values.size() > 1 ? std::sqrt(squares / (n - 1.0)) : 0.0;
  stats.half_ci =
      values.size() > 1 ? TQuantile(values.size()) * stats.sd / std::sqrt(n)
                        : 0.0;
  return stats;
}

Config Workers(int threads, int batch, int playouts) {
  Config config{"workers " + std::to_string(threads) + "/" +
                    std::to_string(batch),
                {}};
  config.options.num_threads = threads;
  config.options.batch_size = batch;
  config.options.num_playouts = playouts;
  config.options.parallel_mode = ParallelMode::kWuPuct;
  return config;
}

Config Sequential(int batch, int playouts) {
  Config config{"sequential 1/" + std::to_string(batch), {}};
  config.options.batch_size = batch;
  config.options.num_playouts = playouts;
  config.options.parallel_mode = ParallelMode::kWuPuct;
  config.options.batch_source = BatchSource::kSequential;
  return config;
}

// CPU: `threads` MCTS workers, each evaluating on one core by itself.
Config Direct(int threads, int playouts) {
  Config config{"mcts " + std::to_string(threads) + " threads", {}, 1};
  config.options.num_threads = threads;
  config.options.num_playouts = playouts;
  config.options.parallel_mode = ParallelMode::kWuPuct;
  config.options.batch_source = BatchSource::kDirect;
  return config;
}

// CPU: one MCTS thread; LibTorch spreads each evaluation over `cores`.
Config IntraOp(int cores, int playouts) {
  Config config{"torch " + std::to_string(cores) + " cores", {}, cores};
  config.options.num_playouts = playouts;
  config.options.parallel_mode = ParallelMode::kWuPuct;
  // Same call path as Direct: the worker calls the model itself, no queue.
  config.options.batch_source = BatchSource::kDirect;
  return config;
}

GamePosition Opening() {
  GamePosition position;
  for (Action action : {ToAction(7, 7), ToAction(7, 8), ToAction(8, 7),
                        ToAction(6, 7)}) {
    position.PlayMove(action);
  }
  return position;
}

}  // namespace

int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 30;
  const int playouts = argc > 2 ? std::atoi(argv[2]) : 800;
  const std::string csv_path = argc > 3 ? argv[3] : "search_stats.csv";
  const std::string mode = argc > 4 ? argv[4] : "compare";
  const bool grid = mode == "grid";
  const bool balance_cpu = mode == "balance-cpu";
  const bool balance_gpu = mode == "balance-gpu";
  const bool balance = balance_cpu || balance_gpu;
  const bool cpu_grid = mode == "cpu";
  const bool cpu = cpu_grid || balance_cpu;

  std::vector<Config> configs;
  // Paired comparisons: {a, b} reports time(a) / time(b).
  std::vector<std::pair<int, int>> pairs;
  // grid_index[k][b] is the config index for K = kSizes[k], B = kSizes[b].
  constexpr int kSizes[] = {1, 2, 4, 8, 16};
  constexpr int kNumSizes = std::size(kSizes);
  int grid_index[kNumSizes][kNumSizes];
  int sequential_index[kNumSizes];
  // cpu: direct_index[i] / intra_index[i] for kCores[i] cores; intra_index[0]
  // is the same run as direct_index[0] (one thread, one core).
  constexpr int kCores[] = {1, 2, 4, 6, 8, 10, 12, 16, 20};
  constexpr int kNumCores = std::size(kCores);
  int direct_index[kNumCores];
  int intra_index[kNumCores];

  if (balance_cpu) {
    configs = {Direct(8, playouts), Direct(12, playouts)};
  } else if (balance_gpu) {
    configs = {Workers(1, 1, playouts), Workers(16, 16, playouts)};
  } else if (cpu) {
    for (int i = 0; i < kNumCores; ++i) {
      direct_index[i] = static_cast<int>(configs.size());
      configs.push_back(Direct(kCores[i], playouts));
    }
    intra_index[0] = direct_index[0];
    for (int i = 1; i < kNumCores; ++i) {
      intra_index[i] = static_cast<int>(configs.size());
      configs.push_back(IntraOp(kCores[i], playouts));
      pairs.push_back({intra_index[i], direct_index[i]});
    }
  } else if (grid) {
    for (int k = 0; k < kNumSizes; ++k) {
      for (int b = 0; b <= k; ++b) {
        grid_index[k][b] = static_cast<int>(configs.size());
        configs.push_back(Workers(kSizes[k], kSizes[b], playouts));
      }
    }
    sequential_index[0] = grid_index[0][0];  // One thread, batch 1.
    for (int b = 1; b < kNumSizes; ++b) {
      sequential_index[b] = static_cast<int>(configs.size());
      configs.push_back(Sequential(kSizes[b], playouts));
      pairs.push_back({grid_index[b][b], sequential_index[b]});
    }
  } else {
    configs = {
        Workers(1, 1, playouts),   Workers(2, 1, playouts),
        Workers(4, 1, playouts),   Workers(8, 1, playouts),
        Workers(8, 8, playouts),   Sequential(8, playouts),
        Workers(16, 16, playouts), Sequential(16, playouts),
        Workers(32, 32, playouts), Sequential(32, playouts),
        Workers(32, 32, playouts),  // Patched below: long batch timeout.
    };
    // Same as workers 32/32, but the queue waits up to 100 ms for a full
    // batch instead of 1 ms, to test whether the timeout splits the batches.
    configs.back().name = "workers 32/32 t100ms";
    configs.back().options.batch_timeout_us = 100'000;
    pairs = {{0, 1}, {0, 2}, {0, 3}, {4, 5}, {6, 7}, {8, 9}, {8, 10}, {10, 9}};
  }

  try {
    PolicyValueNetwork network("model/alpha-zero.pt",
                               cpu ? PolicyValueNetwork::Device::kCpu
                                   : PolicyValueNetwork::Device::kCuda);
    // Evaluations go through `evaluator`, which applies each configuration's
    // LibTorch thread count on the thread that evaluates (see
    // intra_op_evaluator.h: pooled search threads ignore a count set here).
    IntraOpEvaluator evaluator(network, 0);
    const GamePosition position = Opening();
    const auto use_torch_threads = [&](const Config& config) {
      if (config.torch_threads > 0) at::set_num_threads(config.torch_threads);
      evaluator.set_threads(config.torch_threads);
    };

    // Warm-up so one-time initialization is not timed.
    for (const Config& config : configs) {
      use_torch_threads(config);
      MCTS mcts(config.options);
      mcts.Search(position, evaluator);
    }

    std::ofstream csv(csv_path);
    csv << "round,config,threads,batch,source,ms,mean_batch,collisions,"
           "selection_ms,expansion_ms,evaluation_ms,inference_ms,backup_ms,"
           "torch_threads\n";

    // balance modes: one row per worker per search. "ms" is the wall time of
    // the whole search; a worker's busy time is the sum of its phases.
    std::ofstream workers_csv;
    if (balance) {
      std::string path = csv_path;
      if (path.size() > 4 && path.substr(path.size() - 4) == ".csv") {
        path.resize(path.size() - 4);
      }
      workers_csv.open(path + "_workers.csv");
      workers_csv << "round,config,worker,ms,playouts,collisions,selection_ms,"
                     "expansion_ms,evaluation_ms,backup_ms\n";
    }

    std::vector<std::vector<double>> times(configs.size());
    std::vector<SearchTiming> totals(configs.size());
    for (int round = 0; round < rounds; ++round) {
      for (size_t c = 0; c < configs.size(); ++c) {
        const SearchOptions& options = configs[c].options;
        use_torch_threads(configs[c]);
        MCTS mcts(options);
        SearchTiming timing;
        std::vector<SearchTiming> worker_timings;
        const Clock::time_point start = Clock::now();
        mcts.Search(position, evaluator, &timing,
                    balance ? &worker_timings : nullptr);
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count();
        for (size_t w = 0; w < worker_timings.size(); ++w) {
          const SearchTiming& t = worker_timings[w];
          workers_csv << round << ",\"" << configs[c].name << "\"," << w
                      << "," << ms << "," << t.playouts << ","
                      << t.collisions << "," << t.selection_ms << ","
                      << t.expansion_ms << "," << t.evaluation_ms << ","
                      << t.backup_ms << "\n";
        }
        times[c].push_back(ms);
        totals[c] += timing;
        csv << round << ",\"" << configs[c].name << "\","
            << options.num_threads << "," << options.batch_size << ","
            << kBatchSourceNames[static_cast<int>(options.batch_source)]
            << "," << ms << ","
            << static_cast<double>(timing.batched_positions) /
                   std::max<std::int64_t>(timing.batches, 1)
            << "," << timing.collisions << "," << timing.selection_ms << ","
            << timing.expansion_ms << "," << timing.evaluation_ms << ","
            << timing.inference_ms << "," << timing.backup_ms << ","
            << at::get_num_threads() << "\n";
      }
      std::cerr << "round " << round + 1 << "/" << rounds << "\r";
    }
    std::cerr << "\n";

    std::cout << std::fixed << (cpu ? "LibTorch CPU, " : "LibTorch CUDA, ")
              << playouts
              << " playouts, WU-PUCT, " << rounds << " interleaved rounds\n\n"
              << std::left << std::setw(20) << "config" << std::right
              << std::setw(10) << "mean ms" << std::setw(9) << "sd"
              << std::setw(16) << "95% CI\n";
    for (size_t c = 0; c < configs.size(); ++c) {
      const Stats s = Summarize(times[c]);
      std::cout << std::left << std::setw(20) << configs[c].name << std::right
                << std::setprecision(1) << std::setw(10) << s.mean
                << std::setw(9) << s.sd << "   [" << s.mean - s.half_ci
                << ", " << s.mean + s.half_ci << "]\n";
    }

    // Phase times are summed over all workers, so with several threads they
    // are CPU time and can exceed the wall time. "wait" is the time workers
    // spend waiting for their evaluation; "model" is time inside the model.
    std::cout << "\nper search, mean over rounds (ms; phases summed over "
                 "workers)\n"
              << std::left << std::setw(20) << "config" << std::right
              << std::setw(8) << "batches" << std::setw(9) << "collide"
              << std::setw(9) << "select" << std::setw(9) << "expand"
              << std::setw(9) << "backup" << std::setw(10) << "wait"
              << std::setw(9) << "model\n";
    for (size_t c = 0; c < configs.size(); ++c) {
      const SearchTiming& t = totals[c];
      const double n = rounds;
      std::cout << std::left << std::setw(20) << configs[c].name << std::right
                << std::setprecision(1) << std::setw(8) << t.batches / n
                << std::setw(9) << t.collisions / n << std::setw(9)
                << t.selection_ms / n << std::setw(9) << t.expansion_ms / n
                << std::setw(9) << t.backup_ms / n << std::setw(10)
                << t.evaluation_ms / n << std::setw(9) << t.inference_ms / n
                << "\n";
    }

    std::cout << "\npaired, per round: time(a) / time(b); > 1 means b is "
                 "faster\n"
              << std::left << std::setw(42) << "a vs b" << std::right
              << std::setw(8) << "mean" << std::setw(20) << "95% CI"
              << std::setw(14) << "b faster in\n";
    for (const auto& [a, b] : pairs) {
      std::vector<double> ratios;
      int b_faster = 0;
      for (int r = 0; r < rounds; ++r) {
        ratios.push_back(times[a][r] / times[b][r]);
        if (times[b][r] < times[a][r]) ++b_faster;
      }
      const Stats s = Summarize(ratios);
      std::cout << std::left << std::setw(42)
                << configs[a].name + " vs " + configs[b].name << std::right
                << std::setprecision(3) << std::setw(8) << s.mean << "   ["
                << s.mean - s.half_ci << ", " << s.mean + s.half_ci << "]"
                << std::setw(6) << b_faster << "/" << rounds << "\n";
    }
    if (grid) {
      const double serial = Summarize(times[grid_index[0][0]]).mean;
      const auto cell = [&](int index) {
        const Stats s = Summarize(times[index]);
        std::ostringstream text;
        text << std::fixed << std::setprecision(1) << s.mean << " ("
             << std::setprecision(2) << serial / s.mean << "x)";
        return text.str();
      };
      std::cout << "\nmean ms (speedup over K=1, B=1); rows K threads, "
                   "columns B batch size\n"
                << std::left << std::setw(14) << "K \\ B";
      for (int size : kSizes) std::cout << std::setw(17) << size;
      std::cout << "\n";
      for (int k = 0; k < kNumSizes; ++k) {
        std::cout << std::setw(14) << kSizes[k];
        for (int b = 0; b < kNumSizes; ++b) {
          std::cout << std::setw(17) << (b <= k ? cell(grid_index[k][b]) : "-");
        }
        std::cout << "\n";
      }
      std::cout << std::setw(14) << "1 (seq)";
      for (int b = 0; b < kNumSizes; ++b) {
        std::cout << std::setw(17) << cell(sequential_index[b]);
      }
      std::cout << std::right << "\n";
    }
    if (cpu_grid) {
      // Speedup over one thread on one core, and efficiency = speedup / cores.
      const double serial = Summarize(times[direct_index[0]]).mean;
      std::cout << "\nsame cores, two ways: speedup over 1 core "
                   "(efficiency = speedup / cores)\n"
                << std::setw(6) << "cores" << std::setw(24)
                << "MCTS threads (ours)" << std::setw(24)
                << "LibTorch intra-op\n";
      for (int i = 0; i < kNumCores; ++i) {
        const auto cell = [&](int index) {
          const double speedup = serial / Summarize(times[index]).mean;
          std::ostringstream text;
          text << std::fixed << std::setprecision(2) << speedup << "x ("
               << speedup / kCores[i] << ")";
          return text.str();
        };
        std::cout << std::setw(6) << kCores[i] << std::setw(24)
                  << cell(direct_index[i]) << std::setw(24)
                  << cell(intra_index[i]) << "\n";
      }
    }
    std::cout << "\nraw runs: " << csv_path << "\n";
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
