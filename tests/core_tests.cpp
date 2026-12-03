#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ai_player.h"
#include "file_manager.h"
#include "game.h"
#include "inference_queue.h"
#include "match.h"
#include "policy_value_network.h"
#include "replay_controller.h"
#include "test_support.h"
#include "thread_pool.h"

namespace {

using test::CheckThrows;
using test::DrawMoves;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

bool Near(float a, float b) { return std::abs(a - b) < 1e-5f; }

class FakeEvaluator : public PolicyValueEvaluator {
 public:
  int calls = 0;
  Evaluation output;
  std::function<Evaluation(const GamePosition&)> evaluate;

  FakeEvaluator() { output.policy.fill(1.f / kActionCount); }

  Evaluation Evaluate(const GamePosition& position) override {
    CHECK(!position.is_terminal());
    ++calls;
    return evaluate ? evaluate(position) : output;
  }
};

GamePosition PositionBeforeWin(Player player) {
  GamePosition position;
  if (player == Player::kWhite) position.PlayMove(ToAction(14, 14));
  for (int col = 0; col < 4; ++col) {
    position.PlayMove(ToAction(7, col));
    position.PlayMove(ToAction(0, col));
  }
  CHECK(position.current_player() == player);
  return position;
}

struct ScopedTempDir {
  std::filesystem::path original;
  std::filesystem::path directory;

  explicit ScopedTempDir(const std::string& prefix)
      : original(std::filesystem::current_path()),
        directory(original /
                  (prefix + "-" +
                   std::to_string(std::chrono::steady_clock::now()
                                      .time_since_epoch()
                                      .count()))) {
    std::filesystem::create_directories(directory);
    std::filesystem::current_path(directory);
  }

  ~ScopedTempDir() {
    std::filesystem::current_path(original);
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  }
};

// ---------------------------------------------------------------------------
// Board and position rules
// ---------------------------------------------------------------------------

void BoardRules() {
  Board board;
  CHECK(board.stone_count() == 0);
  CHECK(board.LegalActions().size() == kActionCount);

  for (const auto& cell : std::vector<std::pair<int, int>>{
           {-1, 0}, {0, -1}, {kBoardSize, 0}, {0, kBoardSize}}) {
    CHECK(!IsValidCell(cell.first, cell.second));
  }

  CHECK(!board.IsLegalMove(-1));
  CHECK(!board.IsLegalMove(kActionCount));
  board.PlaceStone(ToAction(0, 1), Player::kBlack);
  CHECK(!board.IsLegalMove(ToAction(0, 1)));
  CHECK(board.stone_count() == 1);
  CHECK(board.GetCell(ToAction(0, 1)) == Cell::kBlack);

  const int directions[][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
  for (const auto& direction : directions) {
    board.Reset();
    const int start_col = direction[1] < 0 ? kBoardSize - 1 : 0;
    for (int i = 0; i < 6; ++i) {
      const int row = i * direction[0];
      const int col = start_col + i * direction[1];
      const Action action = ToAction(row, col);
      board.PlaceStone(action, Player::kWhite);
      CHECK(board.CheckWin(action, Player::kWhite) == (i >= 4));
      CHECK(!board.CheckWin(action, Player::kBlack));
    }
    CHECK(!board.CheckWin(
        ToAction(6 * direction[0], start_col + 6 * direction[1]),
        Player::kWhite));
  }

  board.Reset();
  for (Action action = 0; action < kActionCount; ++action) {
    board.PlaceStone(action, Player::kBlack);
  }
  CHECK(board.IsFull());
  CHECK(board.LegalActions().empty());

  board.Reset();
  CHECK(!board.IsFull());
  CHECK(board.stone_count() == 0);
}

void PositionRules() {
  GamePosition position;
  CHECK(position.current_player() == Player::kBlack);
  CHECK(!position.last_move());
  CHECK(!position.is_terminal());

  position.PlayMove(ToAction(0, 1));
  CHECK(position.current_player() == Player::kWhite);
  CHECK(position.last_move() == ToAction(0, 1));
  CHECK(!position.IsLegalMove(ToAction(0, 1)));

  auto copy = position;
  copy.PlayMove(ToAction(14, 12));
  CHECK(position.board().GetCell(ToAction(14, 12)) == Cell::kEmpty);

  for (Player player : {Player::kBlack, Player::kWhite}) {
    auto win = PositionBeforeWin(player);
    win.PlayMove(ToAction(7, 4));
    CHECK(win.is_terminal());
    CHECK(win.winner() == player);
    CHECK(win.current_player() == Opponent(player));
    CHECK(win.LegalActions().empty());
    CHECK(!win.IsLegalMove(ToAction(10, 10)));
  }

  GamePosition draw;
  for (Action action : DrawMoves()) {
    CHECK(!draw.is_terminal());
    draw.PlayMove(action);
  }
  CHECK(draw.result() == PositionResult::kDraw);
  CHECK(!draw.winner());
}

void FeatureContract() {
  GamePosition position;
  auto features = PolicyValueNetwork::EncodeFeatures(position);
  CHECK(std::all_of(features.begin(), features.end(),
                    [](float x) { return x == 0.f; }));

  position.PlayMove(ToAction(0, 1));
  PolicyValueNetwork::Features expected{};
  expected[kActionCount + ToAction(0, 1)] = 1.f;
  expected[2 * kActionCount + ToAction(0, 1)] = 1.f;
  CHECK(PolicyValueNetwork::EncodeFeatures(position) == expected);

  position.PlayMove(ToAction(14, 12));
  expected.fill(0.f);
  expected[ToAction(0, 1)] = 1.f;
  expected[kActionCount + ToAction(14, 12)] = 1.f;
  expected[2 * kActionCount + ToAction(14, 12)] = 1.f;
  CHECK(PolicyValueNetwork::EncodeFeatures(position) == expected);

  position.PlayMove(ToAction(4, 6));
  expected.fill(0.f);
  expected[ToAction(14, 12)] = 1.f;
  expected[kActionCount + ToAction(0, 1)] = 1.f;
  expected[kActionCount + ToAction(4, 6)] = 1.f;
  expected[2 * kActionCount + ToAction(4, 6)] = 1.f;
  CHECK(PolicyValueNetwork::EncodeFeatures(position) == expected);
}

// ---------------------------------------------------------------------------
// Game flow, modes, and timers
// ---------------------------------------------------------------------------

void GameUndoAndReplay() {
  Configuration config;
  config.set_undo_enabled(true);
  config.set_time_limit_enabled(false);

  Game game(config);
  game.Start();
  CHECK(!game.TryPlaceStone(-1));
  CHECK(!game.TryPlaceStone(kActionCount));
  CHECK(game.record().size() == 0);
  CHECK(game.TryPlaceStone(ToAction(0, 1)));
  CHECK(!game.TryPlaceStone(ToAction(0, 1)));
  CHECK(game.TryPlaceStone(ToAction(14, 12)));

  const auto before = PolicyValueNetwork::EncodeFeatures(game.position());
  CHECK(game.TryPlaceStone(ToAction(4, 6)));
  CHECK(game.TryPlaceStone(ToAction(9, 8)));

  game.Undo();
  CHECK(PolicyValueNetwork::EncodeFeatures(game.position()) == before);
  CHECK(game.current_player() == Player::kBlack);
  CHECK(game.next_move_number() == 3);
  CHECK(game.record().size() == 2);
  CHECK(game.position().last_move() == ToAction(14, 12));
  CHECK(GamePosition::Rebuild(game.record().moves(), 2).has_value());

  game.Undo();
  CHECK(!game.position().last_move());
  CHECK(game.next_move_number() == 1);

  game.Undo();
  CHECK(game.board().stone_count() == 0);

  for (int col = 0; col < 4; ++col) {
    CHECK(game.TryPlaceStone(ToAction(7, col)));
    CHECK(game.TryPlaceStone(ToAction(0, col)));
  }
  CHECK(game.TryPlaceStone(ToAction(7, 4)));
  CHECK(game.state() == Game::State::kWin);
  CHECK(game.winner() == Player::kBlack);
  CHECK(!game.TryPlaceStone(ToAction(10, 10)));

  auto moves = game.record().moves();
  CHECK(GamePosition::Rebuild(moves, static_cast<int>(moves.size()))->winner() ==
        Player::kBlack);
  moves.push_back({10, Player::kWhite, 10, 10});
  CHECK(!GamePosition::Rebuild(moves, static_cast<int>(moves.size())));

  moves = game.record().moves();
  moves[0].player = Player::kWhite;
  CHECK(!GamePosition::Rebuild(moves, 1));
  moves[0] = {1, Player::kBlack, -1, 0};
  CHECK(!GamePosition::Rebuild(moves, 1));
  CHECK(!GamePosition::Rebuild(moves, -1));

  game.Start();
  CHECK(game.TryPlaceStone(ToAction(7, 7)));
  game.Forfeit();
  CHECK(game.state() == Game::State::kForfeit);
  CHECK(game.winner() == Player::kBlack);
  CHECK(game.FinalizeRecord().metadata().winner == Player::kBlack);

  game.Start();
  CHECK(!game.position().last_move());
  CHECK(!game.winner());

  config.set_time_limit_enabled(true);
  config.set_time_limit_seconds(0);
  Game timeout_game(config);
  CHECK(!timeout_game.TryPlaceStone(ToAction(0, 0)));
  CHECK(timeout_game.state() == Game::State::kTimeout);
  CHECK(timeout_game.winner() == Player::kWhite);
  CHECK(timeout_game.board().stone_count() == 0);
}

void GameModesAndTimers() {
  Configuration config;
  config.set_time_limit_enabled(true);
  config.set_time_limit_seconds(60);
  config.set_undo_enabled(true);

  Game human(config);
  CHECK(human.mode() == Game::Mode::kPlayerVsPlayer);
  CHECK(!human.IsAIPlayer(Player::kBlack));
  CHECK(!human.IsAIPlayer(Player::kWhite));
  CHECK(DefaultSeats(Game::Mode::kPlayerVsPlayer) == Seats{});
  CHECK(human.GetSecondsRemaining() > 0.0f);
  CHECK(human.TryPlaceStone(ToAction(7, 7)));
  CHECK(human.GetSecondsRemaining() > 0.0f);

  Game mixed(config, Game::Mode::kPlayerVsAI);
  CHECK(!mixed.IsAIPlayer(Player::kBlack));
  CHECK(mixed.IsAIPlayer(Player::kWhite));
  CHECK((DefaultSeats(Game::Mode::kPlayerVsAI) ==
         Seats{std::nullopt, AIPlayerId::kPlayer1}));
  CHECK(mixed.GetSecondsRemaining() > 0.0f);
  CHECK(mixed.TryPlaceStone(ToAction(7, 7)));
  CHECK(mixed.GetSecondsRemaining() == -1.0f);
  mixed.Update();
  CHECK(mixed.state() == Game::State::kPlaying);
  CHECK(mixed.TryPlaceStone(ToAction(7, 8)));
  CHECK(mixed.GetSecondsRemaining() > 59.0f);
  mixed.Undo();
  CHECK(mixed.board().stone_count() == 0);
  CHECK(mixed.GetSecondsRemaining() > 59.0f);
  mixed.Forfeit();
  CHECK(mixed.FinalizeRecord().metadata().time_limit_enabled);

  config.set_time_limit_seconds(0);
  Game zero_time_human(config, Game::Mode::kPlayerVsAI);
  zero_time_human.Update();
  CHECK(zero_time_human.state() == Game::State::kTimeout);
  CHECK(zero_time_human.winner() == Player::kWhite);

  Game self_play(config, Game::Mode::kAIvsAI);
  CHECK(self_play.IsAIPlayer(Player::kBlack));
  CHECK(self_play.IsAIPlayer(Player::kWhite));
  CHECK((DefaultSeats(Game::Mode::kAIvsAI) ==
         Seats{AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}));

  for (int col = 0; col < 4; ++col) {
    CHECK(self_play.GetSecondsRemaining() == -1.0f);
    self_play.Update();
    CHECK(self_play.state() == Game::State::kPlaying);
    CHECK(self_play.TryPlaceStone(ToAction(7, col)));
    CHECK(self_play.TryPlaceStone(ToAction(0, col)));
  }

  self_play.Undo();
  CHECK(self_play.record().size() == 8);
  CHECK(self_play.TryPlaceStone(ToAction(7, 4)));
  CHECK(self_play.state() == Game::State::kWin);

  const auto record = self_play.FinalizeRecord();
  CHECK(!record.metadata().time_limit_enabled);
  CHECK(!record.metadata().undo_enabled);
  CHECK(config.time_limit_enabled());
  CHECK(config.undo_enabled());

  self_play.Start();
  CHECK(self_play.mode() == Game::Mode::kAIvsAI);
  CHECK(self_play.GetSecondsRemaining() == -1.0f);
  CHECK(self_play.record().size() == 0);
}

// ---------------------------------------------------------------------------
// Configuration and file persistence
// ---------------------------------------------------------------------------

void AIConfiguration() {
  ScopedTempDir temp_dir("test-ai-config");

  Configuration defaults;
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    CHECK(defaults.ai_options(player).num_playouts == 400);
    CHECK(Near(defaults.ai_options(player).c_puct, 5.0f));
    CHECK(defaults.ai_options(player).temperature == 1.0f);
    CHECK(defaults.ai_options(player).num_sampling_moves == 30);
  }

  {
    std::ofstream("gomoku.cfg")
        << "undo_enabled = true\ntime_limit_seconds = 30\n"
        << "black_ai_num_playouts = 17\nwhite_ai_c_puct = 2.5\n";
  }

  Configuration partial;
  CHECK(partial.undo_enabled());
  CHECK(partial.time_limit_seconds() == 30);
  CHECK(partial.ai_options(AIPlayerId::kPlayer1).num_playouts == 400);
  CHECK(Near(partial.ai_options(AIPlayerId::kPlayer2).c_puct, 5.0f));
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    CHECK(partial.ai_options(player).temperature == 1.0f);
    CHECK(partial.ai_options(player).num_sampling_moves == 30);
  }

  partial.set_ai_options(AIPlayerId::kPlayer1, {1.2345678f, 7, 0.12345678f, 7});
  partial.set_ai_options(AIPlayerId::kPlayer2,
                         {8.7654321f, 19, 2.5f, kActionCount});
  partial.Save();

  {
    std::ifstream file("gomoku.cfg");
    const std::string saved{std::istreambuf_iterator<char>(file),
                            std::istreambuf_iterator<char>()};
    CHECK(saved.find("ai_player_1_num_playouts = 7\n") != std::string::npos);
    CHECK(saved.find("ai_player_2_num_playouts = 19\n") != std::string::npos);
    CHECK(saved.find("black_ai_") == std::string::npos);
    CHECK(saved.find("white_ai_") == std::string::npos);
  }

  Configuration restored;
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    CHECK(restored.ai_options(player).num_playouts ==
          partial.ai_options(player).num_playouts);
    CHECK(restored.ai_options(player).c_puct ==
          partial.ai_options(player).c_puct);
    CHECK(restored.ai_options(player).temperature ==
          partial.ai_options(player).temperature);
    CHECK(restored.ai_options(player).num_sampling_moves ==
          partial.ai_options(player).num_sampling_moves);
  }
  CHECK(restored.undo_enabled());
  CHECK(restored.time_limit_seconds() == 30);

  for (SearchOptions invalid :
       {SearchOptions{0.0f, 1}, SearchOptions{-1.0f, 1}, SearchOptions{5.0f, 0},
        SearchOptions{5.0f, -1},
        SearchOptions{std::numeric_limits<float>::infinity(), 1},
        SearchOptions{std::numeric_limits<float>::quiet_NaN(), 1},
        SearchOptions{5.0f, 1, -1.0f, 30},
        SearchOptions{5.0f, 1, std::numeric_limits<float>::infinity(), 30},
        SearchOptions{5.0f, 1, std::numeric_limits<float>::quiet_NaN(), 30},
        SearchOptions{5.0f, 1, 1.0f, -1},
        SearchOptions{5.0f, 1, 1.0f, kActionCount + 1}}) {
    CHECK(!invalid.IsValid());
    CheckThrows<std::invalid_argument>([&] { MCTS search(invalid); });
    CHECK(restored.ai_options(AIPlayerId::kPlayer1).num_playouts == 7);
    CHECK(restored.ai_options(AIPlayerId::kPlayer1).c_puct == 1.2345678f);
    CHECK(restored.ai_options(AIPlayerId::kPlayer1).temperature == 0.12345678f);
    CHECK(restored.ai_options(AIPlayerId::kPlayer1).num_sampling_moves == 7);
  }

  for (const char* value :
       {"0", "-2", "nan", "inf", "1e9999", "oops", "2junk"}) {
    {
      std::ofstream file("gomoku.cfg");
      file << "ai_player_1_num_playouts = " << value << "\n"
           << "ai_player_2_c_puct = " << value << "\n"
           << "ai_player_1_c_puct = 2.5\nai_player_2_num_playouts = 17\n";
    }
    Configuration invalid;
    CHECK(invalid.ai_options(AIPlayerId::kPlayer1).num_playouts == 400);
    CHECK(invalid.ai_options(AIPlayerId::kPlayer1).c_puct == 2.5f);
    CHECK(invalid.ai_options(AIPlayerId::kPlayer2).num_playouts == 17);
    CHECK(invalid.ai_options(AIPlayerId::kPlayer2).c_puct == 5.0f);
  }
}

void MoveSamplingConfiguration() {
  ScopedTempDir temp_dir("test-sampling-config");

  for (const char* value :
       {"-2", "nan", "inf", "-inf", "1e9999", "1e-100", "oops", "2junk"}) {
    {
      std::ofstream file("gomoku.cfg");
      file << "ai_player_1_temperature = 0.5\n"
           << "ai_player_1_temperature = " << value << "\n"
           << "ai_player_2_num_sampling_moves = 12\n"
           << "ai_player_2_num_sampling_moves = " << value << "\n"
           << "ai_player_2_temperature = 2\n"
           << "ai_player_1_num_sampling_moves = 9\n";
    }
    Configuration config;
    CHECK(config.ai_options(AIPlayerId::kPlayer1).temperature == 1.0f);
    CHECK(config.ai_options(AIPlayerId::kPlayer1).num_sampling_moves == 9);
    CHECK(config.ai_options(AIPlayerId::kPlayer2).temperature == 2.0f);
    CHECK(config.ai_options(AIPlayerId::kPlayer2).num_sampling_moves == 30);
  }

  {
    std::ofstream file("gomoku.cfg");
    file << "ai_player_1_temperature = 0\nai_player_1_num_sampling_moves = 0\n"
         << "ai_player_2_temperature = 226\n"
         << "ai_player_2_num_sampling_moves = 226\n";
  }

  Configuration config;
  CHECK(config.ai_options(AIPlayerId::kPlayer1).IsValid());
  CHECK(config.ai_options(AIPlayerId::kPlayer1).temperature == 0.0f);
  CHECK(config.ai_options(AIPlayerId::kPlayer1).num_sampling_moves == 0);
  CHECK(config.ai_options(AIPlayerId::kPlayer2).temperature == 226.0f);
  CHECK(config.ai_options(AIPlayerId::kPlayer2).num_sampling_moves == 30);
  config.Save();

  Configuration restored;
  CHECK(restored.ai_options(AIPlayerId::kPlayer1).temperature == 0.0f);
  CHECK(restored.ai_options(AIPlayerId::kPlayer1).num_sampling_moves == 0);

  for (float temperature :
       {std::numeric_limits<float>::denorm_min(),
        std::numeric_limits<float>::min(), std::numeric_limits<float>::max()}) {
    restored.set_ai_options(AIPlayerId::kPlayer1, {5.0f, 11, temperature, 30});
    restored.Save();
    Configuration reloaded;
    CHECK(reloaded.ai_options(AIPlayerId::kPlayer1).temperature == temperature);
  }
}

void ParallelSearchConfiguration() {
  ScopedTempDir temp_dir("test-parallel-config");

  Configuration defaults;
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    const SearchOptions& options = defaults.ai_options(player);
    CHECK(options.search_limit == SearchLimit::kPlayouts);
    CHECK(options.think_time_ms == 1000);
    CHECK(options.parallel_mode == ParallelMode::kNone);
    CHECK(options.virtual_loss == 1.0f);
    CHECK(options.num_threads == 1);
    CHECK(options.batch_size == 1);
    CHECK(options.batch_timeout_us == 1000);
  }

  SearchOptions first;
  first.search_limit = SearchLimit::kThinkTime;
  first.think_time_ms = 2500;
  first.parallel_mode = ParallelMode::kVirtualLoss;
  first.virtual_loss = 0.375f;
  first.num_threads = 8;
  first.batch_size = 8;
  first.batch_timeout_us = 250;

  SearchOptions second;
  second.parallel_mode = ParallelMode::kWuPuct;
  second.num_threads = SearchOptions::kMaxThreads;
  second.batch_size = 4;
  second.think_time_ms = 120'000;
  second.batch_timeout_us = 2'000'000;

  defaults.set_ai_options(AIPlayerId::kPlayer1, first);
  defaults.set_ai_options(AIPlayerId::kPlayer2, second);
  defaults.Save();

  {
    std::ifstream file("gomoku.cfg");
    const std::string saved{std::istreambuf_iterator<char>(file),
                            std::istreambuf_iterator<char>()};
    CHECK(saved.find("ai_player_1_search_limit = think_time\n") !=
          std::string::npos);
    CHECK(saved.find("ai_player_1_parallel_mode = virtual_loss\n") !=
          std::string::npos);
    CHECK(saved.find("ai_player_2_parallel_mode = wu_puct\n") !=
          std::string::npos);
    CHECK(saved.find("ai_player_2_search_limit = playouts\n") !=
          std::string::npos);
  }

  Configuration restored;
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    const SearchOptions& expected =
        player == AIPlayerId::kPlayer1 ? first : second;
    const SearchOptions& actual = restored.ai_options(player);
    CHECK(actual.search_limit == expected.search_limit);
    CHECK(actual.think_time_ms == expected.think_time_ms);
    CHECK(actual.parallel_mode == expected.parallel_mode);
    CHECK(actual.virtual_loss == expected.virtual_loss);
    CHECK(actual.num_threads == expected.num_threads);
    CHECK(actual.batch_size == expected.batch_size);
    CHECK(actual.batch_timeout_us == expected.batch_timeout_us);
    CHECK(actual.batch_source == BatchSource::kWorkers);
  }

  // The batch source round-trips, including the single-thread sources.
  {
    SearchOptions sequential;
    sequential.parallel_mode = ParallelMode::kWuPuct;
    sequential.batch_size = 16;
    sequential.batch_source = BatchSource::kSequential;
    SearchOptions direct;
    direct.num_threads = 8;
    direct.batch_source = BatchSource::kDirect;

    Configuration config;
    config.set_ai_options(AIPlayerId::kPlayer1, sequential);
    config.set_ai_options(AIPlayerId::kPlayer2, direct);
    config.Save();

    Configuration loaded;
    CHECK(loaded.ai_options(AIPlayerId::kPlayer1).batch_source ==
          BatchSource::kSequential);
    CHECK(loaded.ai_options(AIPlayerId::kPlayer1).batch_size == 16);
    CHECK(loaded.ai_options(AIPlayerId::kPlayer2).batch_source ==
          BatchSource::kDirect);
    CHECK(loaded.ai_options(AIPlayerId::kPlayer2).num_threads == 8);
  }

  // Invalid or unknown values fall back to field defaults.
  {
    std::ofstream file("gomoku.cfg");
    file << "ai_player_1_parallel_mode = virtual-loss\n"
         << "ai_player_1_search_limit = time\n"
         << "ai_player_1_num_threads = 65\n"
         << "ai_player_1_think_time_ms = -5\n"
         << "ai_player_1_batch_timeout_us = 0\n"
         << "ai_player_1_virtual_loss = 0\n"
         << "ai_player_2_virtual_loss = nan\n"
         << "ai_player_2_think_time_ms = 0\n"
         << "ai_player_2_num_threads = 0\n"
         << "ai_player_2_batch_size = -1\n";
  }

  Configuration invalid;
  for (AIPlayerId player : {AIPlayerId::kPlayer1, AIPlayerId::kPlayer2}) {
    const SearchOptions& options = invalid.ai_options(player);
    CHECK(options.parallel_mode == ParallelMode::kNone);
    CHECK(options.search_limit == SearchLimit::kPlayouts);
    CHECK(options.num_threads == 1);
    CHECK(options.batch_size == 1);
    CHECK(options.think_time_ms == 1000);
    CHECK(options.batch_timeout_us == 1000);
    CHECK(options.virtual_loss == 1.0f);
  }

  // Cross-field batch_size <= num_threads validation.
  {
    std::ofstream file("gomoku.cfg");
    file << "ai_player_1_batch_size = 4\nai_player_1_num_threads = 4\n"
         << "ai_player_2_num_threads = 2\nai_player_2_batch_size = 3\n";
  }

  Configuration ordered;
  CHECK(ordered.ai_options(AIPlayerId::kPlayer1).num_threads == 4);
  CHECK(ordered.ai_options(AIPlayerId::kPlayer1).batch_size == 4);
  CHECK(ordered.ai_options(AIPlayerId::kPlayer2).num_threads == 2);
  CHECK(ordered.ai_options(AIPlayerId::kPlayer2).batch_size == 1);

  SearchOptions too_large_batch;
  too_large_batch.num_threads = 2;
  too_large_batch.batch_size = 3;
  CHECK(too_large_batch.Validate() ==
        std::vector<std::string>({"batch_size must be in 1..num_threads"}));
  CheckThrows<std::invalid_argument>([&] { MCTS search(too_large_batch); });
}

void SearchOptionsValidation() {
  CHECK(SearchOptions{}.Validate().empty());

  SearchOptions invalid;
  invalid.num_playouts = 0;
  invalid.c_puct = std::numeric_limits<float>::quiet_NaN();
  invalid.num_threads = SearchOptions::kMaxThreads + 1;
  invalid.batch_size = SearchOptions::kMaxThreads + 2;
  invalid.batch_timeout_us = 0;

  CHECK(invalid.Validate() ==
        std::vector<std::string>({"num_playouts must be > 0",
                                  "c_puct must be > 0",
                                  "num_threads must be in 1..64",
                                  "batch_timeout_us must be > 0",
                                  "batch_size must be in 1..num_threads"}));

  // Sanitized() resets only the invalid fields.
  invalid.temperature = 0.5f;
  const SearchOptions sanitized = invalid.Sanitized();
  CHECK(sanitized.IsValid());
  CHECK(sanitized.num_playouts == 400);
  CHECK(Near(sanitized.c_puct, 5.0f));
  CHECK(sanitized.num_threads == 1);
  CHECK(sanitized.batch_size == 1);
  CHECK(sanitized.batch_timeout_us == 1000);
  CHECK(Near(sanitized.temperature, 0.5f));

  SearchOptions valid_batch;
  valid_batch.num_threads = 4;
  valid_batch.batch_size = 4;
  CHECK(valid_batch.Sanitized().batch_size == 4);
}

void SavedGameFiles() {
  ScopedTempDir temp_dir("test-saved-games");
  auto paths = FileManager::ListGameFiles("saves");
  CHECK(paths && paths->empty());

  std::filesystem::create_directory("saves");
  paths = FileManager::ListGameFiles("saves");
  CHECK(paths && paths->empty());

  GameRecord record;
  record.AddMove({1, Player::kBlack, 7, 7});
  GameMetadata metadata;
  metadata.total_moves = 1;
  record.Finalize(metadata);

  CHECK(FileManager::Save(record, "saves/b.gom"));
  CHECK(FileManager::Save(record, "saves/a game.gom"));
  std::ofstream("saves/notes.txt");
  std::ofstream("saves/upper.GOM");
  std::filesystem::create_directory("saves/nested.gom");
  CHECK(FileManager::Save(record, "saves/nested.gom/hidden.gom"));

  paths = FileManager::ListGameFiles("saves");
  CHECK(paths ==
        std::vector<std::string>({"saves/a game.gom", "saves/b.gom"}));

  ReplayController replay;
  for (const auto& path : *paths) {
    CHECK(replay.Load(path));
    CHECK(replay.total_moves() == 1);
    CHECK(replay.position().board().stone_count() == 0);
    replay.Seek(1);
    CHECK(replay.position().board().GetCell(ToAction(7, 7)) == Cell::kBlack);
  }

  CHECK(FileManager::Save(record, "saves/c.gom"));
  std::filesystem::remove("saves/b.gom");
  paths = FileManager::ListGameFiles("saves");
  CHECK(paths ==
        std::vector<std::string>({"saves/a game.gom", "saves/c.gom"}));
  CHECK(!FileManager::ListGameFiles("saves/notes.txt"));
}

void FileValidation() {
  const auto path = std::filesystem::current_path() / "test-record.gom";
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } cleanup{path};

  GameRecord record;
  record.AddMove({1, Player::kBlack, 0, 1});
  record.AddMove({2, Player::kWhite, 14, 12});
  GameMetadata metadata;
  metadata.total_moves = 2;
  record.Finalize(metadata);
  CHECK(FileManager::Save(record, path.string()));

  ReplayController replay;
  CHECK(replay.Load(path.string()));
  CHECK(replay.step() == 0);
  CHECK(replay.position().board().stone_count() == 0);
  CHECK(!replay.position().last_move().has_value());

  replay.Seek(1);
  CHECK(replay.position().board().GetCell(ToAction(0, 1)) == Cell::kBlack);
  CHECK(replay.position().last_move() == ToAction(0, 1));

  replay.Seek(2);
  CHECK(replay.position().board().GetCell(ToAction(14, 12)) == Cell::kWhite);
  CHECK(replay.position().last_move() == ToAction(14, 12));

  replay.Seek(99);
  CHECK(replay.step() == 2 && replay.position().board().stone_count() == 2);
  replay.Seek(-1);
  CHECK(replay.step() == 0 && replay.position().board().stone_count() == 0);

  for (const auto& bad_moves : std::vector<std::vector<MoveRecord>>{
           {{1, Player::kBlack, 0, 0}, {2, Player::kWhite, 0, 0}},
           {{1, Player::kWhite, 0, 0}},
           {{1, Player::kBlack, 15, 0}},
           {{3, Player::kBlack, 0, 0}}}) {
    GameRecord bad;
    for (const auto& move : bad_moves) bad.AddMove(move);
    metadata.total_moves = bad.size();
    bad.Finalize(metadata);
    CHECK(FileManager::Save(bad, path.string()));
    CHECK(!replay.Load(path.string()));
    CHECK(replay.total_moves() == 2);
  }

  {
    std::ofstream file(path);
    file << "[metadata]\ntotal_moves = invalid\n[moves]\n";
  }
  CHECK(!replay.Load(path.string()));
}

// ---------------------------------------------------------------------------
// MCTS and AI move selection
// ---------------------------------------------------------------------------

void SearchPriorsAndOptions() {
  for (const auto& options : std::vector<SearchOptions>{
           {0.f, 1}, {-1.f, 1}, {5.f, 0}, {5.f, -1},
           {std::numeric_limits<float>::infinity(), 1}}) {
    CheckThrows<std::invalid_argument>([&] { MCTS search(options); });
  }

  GamePosition position;
  position.PlayMove(0);

  FakeEvaluator evaluator;
  evaluator.output.policy.fill(0.f);
  evaluator.output.policy[0] = 0.99f;
  evaluator.output.policy[1] = 0.002f;
  evaluator.output.policy[2] = 0.008f;

  MCTS search({5.f, 1});
  auto moves = search.Search(position, evaluator);
  CHECK(moves.size() == kActionCount - 1);
  CHECK(moves.front().action == 1);
  CHECK(Near(moves[0].prior, 0.2f));
  CHECK(Near(moves[1].prior, 0.8f));
  CHECK(Near(std::accumulate(moves.begin(), moves.end(), 0.f,
                             [](float sum, const MoveVisits& move) {
                               return sum + move.prior;
                             }),
             1.f));

  search.Reset();
  evaluator.output.policy.fill(0.f);
  evaluator.output.policy[0] = 1.f;
  moves = search.Search(position, evaluator);
  for (const auto& move : moves) CHECK(Near(move.prior, 1.f / 224));
}

void SearchValuePerspective() {
  for (Player player : {Player::kBlack, Player::kWhite}) {
    auto position = PositionBeforeWin(player);
    FakeEvaluator evaluator;
    evaluator.output.policy.fill(0.f);
    evaluator.output.policy[ToAction(7, 4)] = 1.f;

    MCTS search({5.f, 2});
    auto moves = search.Search(position, evaluator);
    auto win = std::find_if(
        moves.begin(), moves.end(),
        [](const MoveVisits& move) { return move.action == ToAction(7, 4); });
    CHECK(win != moves.end());
    CHECK(win->visits == 1);
    CHECK(Near(win->value, 1.f));
    CHECK(evaluator.calls == 1);

    position.PlayMove(ToAction(7, 4));
    CHECK(search.Search(position, evaluator).empty());
    CHECK(evaluator.calls == 1);
  }

  FakeEvaluator evaluator;
  evaluator.output.policy.fill(0.f);
  evaluator.output.policy[17] = 1.f;
  evaluator.output.value = 0.75f;

  MCTS search({5.f, 2});
  auto moves = search.Search(GamePosition(), evaluator);
  CHECK(Near(moves[17].value, -0.75f));

  GamePosition draw;
  const auto actions = DrawMoves();
  for (size_t i = 0; i + 1 < actions.size(); ++i) draw.PlayMove(actions[i]);
  evaluator.calls = 0;
  evaluator.output.policy.fill(1.f);

  search.Reset();
  moves = search.Search(draw, evaluator);
  CHECK(moves.size() == 1);
  CHECK(Near(moves[0].value, 0.f));
  CHECK(evaluator.calls == 1);

  draw.PlayMove(actions.back());
  CHECK(search.Search(draw, evaluator).empty());
}

void TreeLifecycleAndAI() {
  auto evaluator = std::make_unique<FakeEvaluator>();
  auto* fake = evaluator.get();
  fake->output.policy.fill(0.f);
  fake->output.policy[19] = 0.8f;
  fake->output.policy[20] = 0.2f;

  AIPlayer player(std::move(evaluator), {5.f, 1});
  GamePosition position;
  CHECK(player.PickMove(position) == 19);
  CHECK(player.PickMove(position) == 19);
  CHECK(position.board().stone_count() == 0);

  position.PlayMove(19);
  player.ObserveMove(19);
  auto next = player.PickMove(position);
  CHECK(next.has_value());
  CHECK(position.IsLegalMove(*next));

  position.PlayMove(*next);
  player.ObserveMove(*next);
  CHECK(player.PickMove(position).has_value());

  player.Reset();
  CHECK(player.PickMove(GamePosition()) == 19);

  auto terminal = PositionBeforeWin(Player::kBlack);
  terminal.PlayMove(ToAction(7, 4));
  const int calls = fake->calls;
  CHECK(!player.PickMove(terminal));
  CHECK(fake->calls == calls);

  MCTS search({5.f, 3});
  FakeEvaluator reuse;
  reuse.output.policy.fill(0.f);
  reuse.output.policy[0] = 1.f;
  reuse.output.policy[1] = 0.5f;
  auto stats = search.Search(GamePosition(), reuse);
  CHECK(stats[0].visits == 2);

  search.ObserveMove(0);
  GamePosition after;
  after.PlayMove(0);
  const int previous_calls = reuse.calls;
  stats = search.Search(after, reuse);
  CHECK(reuse.calls == previous_calls + 3);
  CHECK(std::accumulate(stats.begin(), stats.end(), 0,
                        [](int sum, const MoveVisits& move) {
                          return sum + move.visits;
                        }) == 4);

  search.Reset();
  stats = search.Search(GamePosition(), reuse);
  CHECK(stats[0].visits == 2);

  auto throwing = std::make_unique<FakeEvaluator>();
  throwing->evaluate = [](const GamePosition&) -> Evaluation {
    throw std::runtime_error("model failed");
  };
  AIPlayer failing(std::move(throwing), {5.f, 1});
  auto result = std::async(std::launch::async,
                           [&] { return failing.PickMove(GamePosition()); });
  CheckThrows<std::runtime_error>([&] { result.get(); });
  CHECK(!result.valid());
  failing.Reset();
  CheckThrows<std::invalid_argument>([] { AIPlayer no_model(nullptr); });
}

// ---------------------------------------------------------------------------
// Parallel search and inference queue
// ---------------------------------------------------------------------------

// Test evaluator that records batch sizes and supports artificial delay/failure.
class BatchRecorder : public PolicyValueEvaluator {
 public:
  std::vector<std::vector<GamePosition>> batches;
  std::chrono::microseconds delay{0};
  std::array<float, kActionCount> policy{};
  bool fail = false;

  BatchRecorder() { policy.fill(1.f / kActionCount); }

  Evaluation Evaluate(const GamePosition& position) override {
    return EvaluateBatch({position}).front();
  }

  std::vector<Evaluation> EvaluateBatch(
      const std::vector<GamePosition>& positions) override {
    if (fail) throw std::runtime_error("model failed");

    batches.push_back(positions);
    if (delay.count() > 0) std::this_thread::sleep_for(delay);

    std::vector<Evaluation> results(positions.size());
    for (Evaluation& result : results) {
      result.policy = policy;
      result.value = 0.1f;
    }
    return results;
  }

  size_t positions() const {
    size_t total = 0;
    for (const auto& batch : batches) total += batch.size();
    return total;
  }
};

SearchOptions ParallelOptions(ParallelMode mode, int threads, int batch,
                              int playouts) {
  SearchOptions options;
  options.parallel_mode = mode;
  options.num_threads = threads;
  options.batch_size = batch;
  options.num_playouts = playouts;
  return options;
}

int TotalVisits(const std::vector<MoveVisits>& moves) {
  return std::accumulate(
      moves.begin(), moves.end(), 0,
      [](int sum, const MoveVisits& move) { return sum + move.visits; });
}

constexpr ParallelMode kParallelModes[] = {
    ParallelMode::kNone, ParallelMode::kVirtualLoss, ParallelMode::kWuPuct};

void SingleWorkerModesAgree() {
  FakeEvaluator evaluator;
  evaluator.evaluate = [](const GamePosition& position) {
    Evaluation evaluation;
    for (Action action = 0; action < kActionCount; ++action) {
      evaluation.policy[action] = 1.f + static_cast<float>(action % 7);
    }

    const float sum = std::accumulate(evaluation.policy.begin(),
                                      evaluation.policy.end(), 0.f);
    for (float& prior : evaluation.policy) prior /= sum;

    evaluation.value =
        static_cast<float>(position.board().stone_count() % 5) / 5.f - 0.4f;
    return evaluation;
  };

  std::vector<std::vector<MoveVisits>> results;
  for (ParallelMode mode : kParallelModes) {
    MCTS search(ParallelOptions(mode, 1, 1, 300));
    results.push_back(search.Search(GamePosition(), evaluator));
  }

  for (size_t i = 1; i < results.size(); ++i) {
    CHECK(results[i].size() == results[0].size());
    for (size_t j = 0; j < results[0].size(); ++j) {
      CHECK(results[i][j].visits == results[0][j].visits);
      CHECK(Near(results[i][j].value, results[0][j].value));
    }
  }
}

void ParallelSearchInvariants() {
  for (ParallelMode mode : kParallelModes) {
    for (int threads : {2, 4, 8}) {
      for (int batch : {1, threads}) {
        BatchRecorder evaluator;
        MCTS search(ParallelOptions(mode, threads, batch, 200));
        GamePosition position;

        for (int move = 0; move < 3; ++move) {
          const auto moves = search.Search(position, evaluator);
          CHECK(search.CountInFlight() == 0);
          CHECK(TotalVisits(moves) <= (move == 0 ? 200 : 200 + 200));
          CHECK(TotalVisits(moves) >= 200 - threads);

          for (const auto& recorded : evaluator.batches) {
            CHECK(!recorded.empty());
            CHECK(recorded.size() <= static_cast<size_t>(batch));
          }

          const auto best = std::max_element(
              moves.begin(), moves.end(),
              [](const MoveVisits& a, const MoveVisits& b) {
                return a.visits < b.visits;
              });
          position.PlayMove(best->action);
          search.ObserveMove(best->action);
        }
      }
    }
  }
}

void ParallelSearchSpreadsWorkers() {
  for (ParallelMode mode : kParallelModes) {
    SearchOptions options = ParallelOptions(mode, 8, 8, 16);
    options.batch_timeout_us = 1'000'000;
    MCTS search(options);
    BatchRecorder evaluator;

    SearchTiming timing;
    std::vector<SearchTiming> worker_timings;
    const auto start = std::chrono::steady_clock::now();
    search.Search(GamePosition(), evaluator, &timing, &worker_timings);
    const auto elapsed = std::chrono::steady_clock::now() - start;

    CHECK(elapsed < std::chrono::milliseconds(500));
    CHECK(search.CountInFlight() == 0);

    CHECK(timing.playouts == 16);
    // Per-worker counts split the same total.
    CHECK(worker_timings.size() == 8);
    std::int64_t worker_playouts = 0;
    for (const SearchTiming& worker : worker_timings) {
      worker_playouts += worker.playouts;
    }
    CHECK(worker_playouts == 16);
    CHECK(timing.batches == static_cast<int>(evaluator.batches.size()));
    CHECK(timing.batched_positions == static_cast<int>(evaluator.positions()));
    CHECK(timing.collisions == (mode == ParallelMode::kNone ? 14 : 7));
    CHECK(timing.inference_ms >= 0.0);

    CHECK(evaluator.batches.size() >= 2);
    CHECK(evaluator.batches[0].size() == 8);
    for (const GamePosition& root : evaluator.batches[0]) {
      CHECK(root.board().stone_count() == 0);
    }

    // Virtual loss and WU-PUCT spread workers across distinct children.
    const auto& batch = evaluator.batches[1];
    CHECK(batch.size() == 8);
    std::vector<Action> leaves;
    for (const GamePosition& leaf : batch) {
      leaves.push_back(*leaf.last_move());
    }
    std::sort(leaves.begin(), leaves.end());
    const auto distinct = static_cast<size_t>(
        std::unique(leaves.begin(), leaves.end()) - leaves.begin());
    CHECK(distinct == (mode == ParallelMode::kNone ? 1u : 8u));
  }
}

SearchOptions SequentialOptions(ParallelMode mode, int batch, int playouts) {
  SearchOptions options = ParallelOptions(mode, 1, batch, playouts);
  options.batch_source = BatchSource::kSequential;
  return options;
}

void SequentialBatchSearch() {
  // Batch size 1 is the serial search.
  FakeEvaluator serial_evaluator;
  serial_evaluator.evaluate = [](const GamePosition& position) {
    Evaluation evaluation;
    for (Action action = 0; action < kActionCount; ++action) {
      evaluation.policy[action] = 1.f + static_cast<float>(action % 5);
    }
    const float sum = std::accumulate(evaluation.policy.begin(),
                                      evaluation.policy.end(), 0.f);
    for (float& prior : evaluation.policy) prior /= sum;
    evaluation.value =
        static_cast<float>(position.board().stone_count() % 3) / 3.f - 0.3f;
    return evaluation;
  };
  MCTS serial(ParallelOptions(ParallelMode::kWuPuct, 1, 1, 200));
  MCTS sequential(SequentialOptions(ParallelMode::kWuPuct, 1, 200));
  const auto expected = serial.Search(GamePosition(), serial_evaluator);
  const auto actual = sequential.Search(GamePosition(), serial_evaluator);
  CHECK(actual.size() == expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    CHECK(actual[i].visits == expected[i].visits);
    CHECK(Near(actual[i].value, expected[i].value));
  }

  // One thread fills each batch the way eight workers would.
  for (ParallelMode mode : kParallelModes) {
    MCTS search(SequentialOptions(mode, 8, 16));
    BatchRecorder evaluator;
    SearchTiming timing;
    search.Search(GamePosition(), evaluator, &timing);

    CHECK(search.CountInFlight() == 0);
    CHECK(timing.playouts == 16);
    CHECK(timing.batches == static_cast<int>(evaluator.batches.size()));
    CHECK(timing.batched_positions == static_cast<int>(evaluator.positions()));
    CHECK(timing.collisions == (mode == ParallelMode::kNone ? 14 : 7));

    CHECK(evaluator.batches.size() == 2);
    CHECK(evaluator.batches[0].size() == 8);
    std::vector<Action> leaves;
    for (const GamePosition& leaf : evaluator.batches[1]) {
      leaves.push_back(*leaf.last_move());
    }
    std::sort(leaves.begin(), leaves.end());
    const auto distinct = static_cast<size_t>(
        std::unique(leaves.begin(), leaves.end()) - leaves.begin());
    CHECK(distinct == (mode == ParallelMode::kNone ? 1u : 8u));
  }

  // The last batch takes what is left of the playout budget, across moves.
  for (int batch : {3, 8, 64}) {
    MCTS search(SequentialOptions(ParallelMode::kVirtualLoss, batch, 50));
    BatchRecorder evaluator;
    GamePosition position;
    for (int move = 0; move < 3; ++move) {
      SearchTiming timing;
      const auto moves = search.Search(position, evaluator, &timing);
      CHECK(timing.playouts == 50);
      CHECK(search.CountInFlight() == 0);
      for (const auto& recorded : evaluator.batches) {
        CHECK(!recorded.empty());
        CHECK(recorded.size() <= static_cast<size_t>(batch));
      }
      const auto best = std::max_element(
          moves.begin(), moves.end(),
          [](const MoveVisits& a, const MoveVisits& b) {
            return a.visits < b.visits;
          });
      position.PlayMove(best->action);
      search.ObserveMove(best->action);
    }
  }

  // Terminal leaves are backed up without an evaluation.
  {
    MCTS search(SequentialOptions(ParallelMode::kWuPuct, 4, 40));
    BatchRecorder evaluator;
    evaluator.policy.fill(0.f);
    evaluator.policy[ToAction(7, 4)] = 1.f;  // The winning move.
    SearchTiming timing;
    search.Search(PositionBeforeWin(Player::kBlack), evaluator, &timing);
    CHECK(timing.playouts == 40);
    CHECK(timing.batched_positions < 40);
    CHECK(search.CountInFlight() == 0);
  }

  // An evaluator failure resets the tree and is reported.
  {
    BatchRecorder evaluator;
    evaluator.fail = true;
    MCTS search(SequentialOptions(ParallelMode::kVirtualLoss, 4, 20));
    CheckThrows<std::runtime_error>(
        [&] { search.Search(GamePosition(), evaluator); });
    CHECK(search.CountInFlight() == 0);
  }

  // Validation: one thread only, and the batch is not tied to num_threads.
  SearchOptions valid = SequentialOptions(ParallelMode::kWuPuct, 32, 100);
  CHECK(valid.IsValid());
  SearchOptions two_threads = valid;
  two_threads.num_threads = 2;
  CHECK(two_threads.Validate() ==
        std::vector<std::string>(
            {"sequential batching requires num_threads = 1"}));
  SearchOptions too_large = valid;
  too_large.batch_size = SearchOptions::kMaxThreads + 1;
  CHECK(too_large.Validate() ==
        std::vector<std::string>({"sequential batch_size must be in 1..64"}));
}

// Thread-safe evaluator that records how many calls overlap.
class ConcurrentRecorder : public PolicyValueEvaluator {
 public:
  std::chrono::microseconds delay{0};
  std::atomic<int> calls{0};
  std::atomic<int> active{0};
  std::atomic<int> max_active{0};

  Evaluation Evaluate(const GamePosition& position) override {
    CHECK(!position.is_terminal());
    ++calls;
    const int now = ++active;
    int seen = max_active.load();
    while (now > seen && !max_active.compare_exchange_weak(seen, now)) {
    }
    if (delay.count() > 0) std::this_thread::sleep_for(delay);
    --active;

    Evaluation evaluation;
    evaluation.policy.fill(1.f / kActionCount);
    evaluation.value = 0.1f;
    return evaluation;
  }

  std::vector<Evaluation> EvaluateBatch(
      const std::vector<GamePosition>&) override {
    throw std::runtime_error("direct evaluation must not batch");
  }
};

SearchOptions DirectOptions(ParallelMode mode, int threads, int playouts) {
  SearchOptions options = ParallelOptions(mode, threads, 1, playouts);
  options.batch_source = BatchSource::kDirect;
  return options;
}

void DirectEvaluationSearch() {
  // One direct worker is the serial search.
  FakeEvaluator evaluator;
  evaluator.evaluate = [](const GamePosition& position) {
    Evaluation evaluation;
    for (Action action = 0; action < kActionCount; ++action) {
      evaluation.policy[action] = 1.f + static_cast<float>(action % 3);
    }
    const float sum = std::accumulate(evaluation.policy.begin(),
                                      evaluation.policy.end(), 0.f);
    for (float& prior : evaluation.policy) prior /= sum;
    evaluation.value =
        static_cast<float>(position.board().stone_count() % 4) / 4.f - 0.3f;
    return evaluation;
  };
  MCTS serial(ParallelOptions(ParallelMode::kWuPuct, 1, 1, 200));
  MCTS direct(DirectOptions(ParallelMode::kWuPuct, 1, 200));
  const auto expected = serial.Search(GamePosition(), evaluator);
  const auto actual = direct.Search(GamePosition(), evaluator);
  CHECK(actual.size() == expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    CHECK(actual[i].visits == expected[i].visits);
    CHECK(Near(actual[i].value, expected[i].value));
  }

  // Workers call the evaluator themselves, at the same time, across moves.
  for (ParallelMode mode : kParallelModes) {
    for (int threads : {2, 4, 8}) {
      ConcurrentRecorder recorder;
      recorder.delay = std::chrono::microseconds(300);
      MCTS search(DirectOptions(mode, threads, 120));
      GamePosition position;
      for (int move = 0; move < 2; ++move) {
        SearchTiming timing;
        const auto moves = search.Search(position, recorder, &timing);
        CHECK(search.CountInFlight() == 0);
        CHECK(timing.playouts == 120);
        CHECK(timing.batches == timing.batched_positions);
        CHECK(TotalVisits(moves) >= 120 - threads);

        const auto best = std::max_element(
            moves.begin(), moves.end(),
            [](const MoveVisits& a, const MoveVisits& b) {
              return a.visits < b.visits;
            });
        position.PlayMove(best->action);
        search.ObserveMove(best->action);
      }
      CHECK(recorder.max_active.load() > 1);
      CHECK(recorder.max_active.load() <= threads);
    }
  }

  // An evaluator failure stops every worker and resets the tree.
  {
    BatchRecorder failing;
    failing.fail = true;
    MCTS search(DirectOptions(ParallelMode::kVirtualLoss, 4, 50));
    CheckThrows<std::runtime_error>(
        [&] { search.Search(GamePosition(), failing); });
    CHECK(search.CountInFlight() == 0);
  }

  // Validation: direct calls never batch, but any thread count is allowed.
  CHECK(DirectOptions(ParallelMode::kWuPuct, 16, 100).IsValid());
  SearchOptions batched = DirectOptions(ParallelMode::kWuPuct, 4, 100);
  batched.batch_size = 2;
  CHECK(batched.Validate() ==
        std::vector<std::string>({"direct evaluation requires batch_size = 1"}));
}

void ThinkTimeLimit() {
  BatchRecorder evaluator;
  evaluator.delay = std::chrono::microseconds(200);

  SearchOptions options = ParallelOptions(ParallelMode::kWuPuct, 4, 2, 1);
  options.search_limit = SearchLimit::kThinkTime;
  options.think_time_ms = 60;
  MCTS search(options);

  const auto start = std::chrono::steady_clock::now();
  const auto moves = search.Search(GamePosition(), evaluator);
  const auto elapsed = std::chrono::steady_clock::now() - start;

  CHECK(elapsed >= std::chrono::milliseconds(60));
  CHECK(elapsed < std::chrono::milliseconds(300));
  CHECK(TotalVisits(moves) > 10);
  CHECK(search.CountInFlight() == 0);
}

void ParallelSearchErrors() {
  BatchRecorder evaluator;
  MCTS search(ParallelOptions(ParallelMode::kVirtualLoss, 4, 2, 100));
  search.Search(GamePosition(), evaluator);

  evaluator.fail = true;
  CheckThrows<std::runtime_error>(
      [&] { search.Search(GamePosition(), evaluator); });
  CHECK(search.CountInFlight() == 0);

  evaluator.fail = false;
  const auto moves = search.Search(GamePosition(), evaluator);
  CHECK(TotalVisits(moves) >= 100 - 4);
  CHECK(search.CountInFlight() == 0);
}

void ParallelSearchEvaluatesOnCallingThread() {
  // Records which threads call the model.
  class ThreadRecorder : public BatchRecorder {
   public:
    std::vector<std::thread::id> callers;

    std::vector<Evaluation> EvaluateBatch(
        const std::vector<GamePosition>& positions) override {
      callers.push_back(std::this_thread::get_id());
      return BatchRecorder::EvaluateBatch(positions);
    }
  };

  ThreadRecorder evaluator;
  MCTS search(ParallelOptions(ParallelMode::kWuPuct, 4, 2, 50));
  search.Search(GamePosition(), evaluator);
  search.Search(GamePosition(), evaluator);

  CHECK(!evaluator.callers.empty());
  for (const std::thread::id caller : evaluator.callers) {
    CHECK(caller == std::this_thread::get_id());
  }
}

void ThreadPoolReusesThreads() {
  ThreadPool pool;
  std::atomic<int> calls{0};

  std::vector<std::thread::id> first(4);
  bool caller_ran = false;
  pool.Run(
      4,
      [&](int index) {
        first[index] = std::this_thread::get_id();
        ++calls;
      },
      [&] { caller_ran = true; });
  CHECK(caller_ran && calls == 4);

  for (size_t i = 0; i < first.size(); ++i) {
    CHECK(first[i] != std::this_thread::get_id());
    for (size_t j = 0; j < i; ++j) CHECK(first[i] != first[j]);
  }

  // A later, smaller run uses the same threads under the same indices.
  std::vector<std::thread::id> second(2);
  pool.Run(
      2,
      [&](int index) {
        second[index] = std::this_thread::get_id();
        ++calls;
      },
      [] {});
  CHECK(calls == 6);
  CHECK(second[0] == first[0] && second[1] == first[1]);

  // The pooled threads are waited for even when the caller throws.
  CheckThrows<std::runtime_error>([&] {
    pool.Run(
        3,
        [&](int) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          ++calls;
        },
        [] { throw std::runtime_error("caller failed"); });
  });
  CHECK(calls == 9);
}

using ClientBody = std::function<void(InferenceQueue::Client&)>;

// Runs `queue` on the calling thread while every body runs on a thread of its
// own with its own client and then disconnects.
void RunQueueTeam(InferenceQueue& queue,
                  const std::vector<ClientBody>& bodies) {
  std::vector<InferenceQueue::Client> clients;
  for (size_t i = 0; i < bodies.size(); ++i) clients.push_back(queue.Connect());

  std::mutex error_mutex;
  std::exception_ptr error;

  std::vector<std::thread> threads;
  for (size_t i = 0; i < bodies.size(); ++i) {
    threads.emplace_back([&, i] {
      InferenceQueue::Client client = std::move(clients[i]);
      try {
        bodies[i](client);
      } catch (...) {
        std::lock_guard lock(error_mutex);
        if (!error) error = std::current_exception();
      }
    });
  }

  queue.Run();
  for (std::thread& thread : threads) thread.join();

  if (error) std::rethrow_exception(error);
}

// Polls until `flag` reaches `target`.
void WaitUntil(const std::atomic<int>& flag, int target) {
  while (flag.load() != target) std::this_thread::yield();
}

void InferenceQueueBatching() {
  using Clock = std::chrono::steady_clock;
  BatchRecorder evaluator;

  // Full batches and all-clients-waiting batches flush immediately.
  {
    InferenceQueue queue(evaluator, 2, std::chrono::seconds(1));
    std::atomic<int> finished{0};

    const ClientBody evaluate_once = [&](InferenceQueue::Client& client) {
      const float value = client.Evaluate(GamePosition()).value;
      ++finished;
      CHECK(Near(value, 0.1f));
    };

    // Evaluates alone after the first two clients have got their batch.
    const ClientBody evaluate_last = [&](InferenceQueue::Client& client) {
      WaitUntil(finished, 2);
      client.Evaluate(GamePosition());
    };

    const auto start = Clock::now();
    RunQueueTeam(queue, {evaluate_once, evaluate_once, evaluate_last});

    CHECK(Clock::now() - start < std::chrono::milliseconds(500));
    CHECK(evaluator.batches.size() == 2);
    CHECK(evaluator.batches[0].size() == 2 && evaluator.batches[1].size() == 1);

    const InferenceQueue::Stats stats = queue.stats();
    CHECK(stats.batches == 2 && stats.batched_positions == 3);
    CHECK(stats.inference_ms >= 0.0);
  }

  // Partial batches flush once the batch timeout expires.
  evaluator.batches.clear();
  InferenceQueue queue(evaluator, 4, std::chrono::milliseconds(30));
  std::atomic<int> finished{0};
  Clock::duration waited{};

  const ClientBody waiting = [&](InferenceQueue::Client& client) {
    const auto start = Clock::now();
    client.Evaluate(GamePosition());
    waited = Clock::now() - start;
    finished = 1;
  };

  // Stays connected without submitting anything.
  const ClientBody idle = [&](InferenceQueue::Client&) {
    WaitUntil(finished, 1);
  };

  RunQueueTeam(queue, {waiting, idle});
  CHECK(waited >= std::chrono::milliseconds(30));
  CHECK(evaluator.batches.size() == 1 && evaluator.batches[0].size() == 1);
}

void InferenceQueueErrors() {
  BatchRecorder evaluator;
  evaluator.fail = true;

  InferenceQueue queue(evaluator, 1, std::chrono::milliseconds(1));
  RunQueueTeam(queue, {[&](InferenceQueue::Client& client) {
                 CheckThrows<std::runtime_error>(
                     [&] { client.Evaluate(GamePosition()); });

                 evaluator.fail = false;
                 CheckThrows<std::runtime_error>(
                     [&] { client.Evaluate(GamePosition()); });
               }});
  CHECK(evaluator.batches.empty());
}

// ---------------------------------------------------------------------------
// Move sampling
// ---------------------------------------------------------------------------

std::shared_ptr<FakeEvaluator> SamplingEvaluator(const GamePosition& position) {
  const auto actions = position.LegalActions();
  CHECK(actions.size() >= 3);
  auto evaluator = std::make_shared<FakeEvaluator>();
  evaluator->output.policy.fill(0.0f);
  evaluator->output.policy[actions[0]] = 0.6f;
  evaluator->output.policy[actions[1]] = 0.3f;
  evaluator->output.policy[actions[2]] = 0.1f;
  return evaluator;
}

void MoveSamplingDistribution() {
  GamePosition position;
  const auto draw_moves = DrawMoves();
  for (int i = 0; i < kActionCount - 3; ++i) position.PlayMove(draw_moves[i]);

  const auto actions = position.LegalActions();
  auto evaluator = SamplingEvaluator(position);
  const std::array<int, 3> visits = {6, 3, 1};

  MCTS reference({5.0f, 11});
  const auto candidates = reference.Search(position, *evaluator);
  CHECK(candidates.size() == visits.size());
  for (size_t i = 0; i < visits.size(); ++i) {
    CHECK(candidates[i].action == actions[i]);
    CHECK(candidates[i].visits == visits[i]);
  }

  constexpr int kSamples = 10000;
  for (float temperature : {0.5f, 1.0f, 2.0f}) {
    const SearchOptions options{5.0f, 11, temperature, kActionCount};
    AIPlayer player(evaluator, options, 12345);
    AIPlayer identical(evaluator, options, 12345);
    std::array<int, 3> counts{};

    for (int i = 0; i < kSamples; ++i) {
      player.Reset();
      identical.Reset();
      const auto action = player.PickMove(position);
      CHECK(action.has_value());
      CHECK(action == identical.PickMove(position));
      const auto found = std::find(actions.begin(), actions.end(), *action);
      CHECK(found != actions.end());
      ++counts[static_cast<size_t>(found - actions.begin())];
    }

    double total_weight = 0.0;
    for (int count : visits) {
      total_weight += std::pow(count, 1.0 / temperature);
    }
    for (size_t i = 0; i < visits.size(); ++i) {
      const double expected =
          std::pow(visits[i], 1.0 / temperature) / total_weight;
      const double actual = static_cast<double>(counts[i]) / kSamples;
      CHECK(std::abs(actual - expected) < 0.03);
    }
  }
}

void MoveSamplingBoundaries() {
  auto evaluator = SamplingEvaluator(GamePosition());
  AIPlayer player(evaluator, {5.0f, 11, 1.0f, 4}, 12345);

  const auto count_alternatives = [&](const GamePosition& position,
                                      AIPlayer& ai) {
    evaluator->output = SamplingEvaluator(position)->output;
    const Action greedy = position.LegalActions().front();
    int alternatives = 0;
    for (int i = 0; i < 64; ++i) {
      ai.Reset();
      const auto action = ai.PickMove(position);
      CHECK(action.has_value());
      CHECK(position.IsLegalMove(*action));
      if (*action != greedy) ++alternatives;
    }
    return alternatives;
  };

  Configuration config;
  config.set_undo_enabled(true);
  config.set_time_limit_enabled(false);
  Game game(config, Game::Mode::kPlayerVsAI);
  CHECK(count_alternatives(game.position(), player) > 0);

  for (int col = 14; col > 11; --col) {
    CHECK(game.TryPlaceStone(ToAction(14, col)));
  }
  CHECK(game.board().stone_count() == 3);
  CHECK(count_alternatives(game.position(), player) > 0);

  CHECK(game.TryPlaceStone(ToAction(14, 11)));
  CHECK(game.board().stone_count() == 4);
  CHECK(count_alternatives(game.position(), player) == 0);

  game.Undo();
  CHECK(game.board().stone_count() == 2);
  CHECK(count_alternatives(game.position(), player) > 0);

  game.Start();
  CHECK(count_alternatives(game.position(), player) > 0);

  AIPlayer zero_temperature(evaluator, {5.0f, 11, 0.0f, 30}, 12345);
  CHECK(count_alternatives(game.position(), zero_temperature) == 0);
  AIPlayer zero_moves(evaluator, {5.0f, 11, 1.0f, 0}, 12345);
  CHECK(count_alternatives(game.position(), zero_moves) == 0);
}

void MoveSamplingEdgeCases() {
  GamePosition position;
  auto evaluator = SamplingEvaluator(position);
  AIPlayer unvisited(evaluator, {5.0f, 1}, 12345);
  CHECK(unvisited.PickMove(position) == 0);

  evaluator->output.policy[0] = 0.3f;
  CHECK(unvisited.PickMove(position) == 0);
  unvisited.Reset();
  CHECK(unvisited.PickMove(position) == 0);

  evaluator = SamplingEvaluator(position);
  AIPlayer one_visited(evaluator,
                       {5.0f, 2, std::numeric_limits<float>::max(), 30}, 12345);
  AIPlayer cold(evaluator,
                {5.0f, 11, std::numeric_limits<float>::denorm_min(), 30},
                12345);
  for (int i = 0; i < 64; ++i) {
    one_visited.Reset();
    CHECK(one_visited.PickMove(position) == 0);
    cold.Reset();
    CHECK(cold.PickMove(position) == 0);
  }

  const auto moves = DrawMoves();
  for (int i = 0; i < kActionCount - 1; ++i) position.PlayMove(moves[i]);

  AIPlayer last_move(evaluator, {5.0f, 2, 1.0f, kActionCount}, 12345);
  CHECK(last_move.PickMove(position) == moves.back());
  CHECK(position.board().stone_count() == kActionCount - 1);

  position.PlayMove(moves.back());
  last_move.ObserveMove(moves.back());
  const int calls = evaluator->calls;
  CHECK(!last_move.PickMove(position));
  CHECK(evaluator->calls == calls);
}

// ---------------------------------------------------------------------------
// Match coordination and full-game integration
// ---------------------------------------------------------------------------

void IndependentAIPlayers() {
  auto evaluator = std::make_shared<FakeEvaluator>();
  std::vector<int> evaluated_stones;
  evaluator->evaluate = [&](const GamePosition& position) {
    evaluated_stones.push_back(position.board().stone_count());
    return evaluator->output;
  };

  AIPlayer black(evaluator, {0.5f, 1});
  AIPlayer white(evaluator, {9.0f, 3});
  GamePosition empty;
  CHECK(black.PickMove(empty).has_value());
  CHECK(evaluator->calls == 1);
  CHECK(white.PickMove(empty).has_value());
  CHECK(evaluator->calls == 4);

  black.Reset();
  evaluated_stones.clear();
  CHECK(white.PickMove(empty).has_value());
  CHECK(evaluated_stones.front() > 0);

  Configuration config;
  config.set_time_limit_enabled(true);
  config.set_time_limit_seconds(0);
  config.set_ai_options(AIPlayerId::kPlayer1, {0.5f, 1});
  config.set_ai_options(AIPlayerId::kPlayer2, {9.0f, 3});

  Match match(config, Game::Mode::kAIvsAI, evaluator);
  const Game& game = match.game();
  for (int round = 0; round < 2; ++round) {
    match.Restart();
    while (game.state() == Game::State::kPlaying) {
      CHECK(match.IsAITurn());
      auto result =
          std::async(std::launch::async, [&] { return match.Think(); });
      const auto action = result.get();
      CHECK(action.has_value());
      CHECK(match.Play(*action));
      CHECK(game.record().size() <= kActionCount);
    }

    CHECK(game.position().is_terminal());
    CHECK(!match.Think());
    const auto record = match.FinalizeRecord();
    CHECK(!record.metadata().time_limit_enabled);
    CHECK(GamePosition::Rebuild(record.moves(), record.size())->result() ==
          game.position().result());

    const auto path = std::filesystem::current_path() / "test-self-play.gom";
    struct Cleanup {
      std::filesystem::path path;
      ~Cleanup() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
      }
    } cleanup{path};

    CHECK(FileManager::Save(record, path.string()));
    ReplayController replay;
    CHECK(replay.Load(path.string()));
    CHECK(replay.total_moves() == record.size());
    replay.Seek(record.size());
    CHECK(replay.position().board().stone_count() == record.size());
  }
}

void MatchTurnsAndUndo() {
  Configuration config;
  config.set_time_limit_enabled(false);
  config.set_undo_enabled(true);
  config.set_ai_options(AIPlayerId::kPlayer1, {5.f, 8, 0.f, 0});

  Match human(config, Game::Mode::kPlayerVsPlayer);
  CHECK(!human.IsAITurn());
  CHECK(human.Play(ToAction(7, 7)));
  CHECK(!human.Play(ToAction(7, 7)));
  CHECK(!human.IsAITurn());
  CheckThrows<std::invalid_argument>(
      [&] { Match no_model(config, Game::Mode::kPlayerVsAI); });

  auto evaluator = std::make_shared<FakeEvaluator>();
  Match match(config, Game::Mode::kPlayerVsAI, evaluator);
  const Game& game = match.game();
  CHECK(!match.seat(Player::kBlack));
  CHECK(match.seat(Player::kWhite) == AIPlayerId::kPlayer1);

  for (int turn = 0; turn < 4; ++turn) {
    CHECK(!match.IsAITurn());
    CHECK(match.Play(ToAction(14, turn)));
    CHECK(match.IsAITurn());
    const Action reply = match.PlayAIMove();
    CHECK(game.position().last_move() == reply);
  }
  CHECK(game.record().size() == 8);

  match.Undo();
  CHECK(game.record().size() == 6);
  CHECK(!match.IsAITurn());
  CHECK(match.Play(ToAction(14, 10)));
  match.PlayAIMove();
  CHECK(game.record().size() == 8);

  match.Restart();
  CHECK(game.record().size() == 0);
  CHECK(match.Play(ToAction(7, 7)));
  match.PlayAIMove();
  CHECK(game.board().stone_count() == 2);
}

void FullGameWithUndo() {
  Configuration config;
  config.set_time_limit_enabled(false);
  config.set_undo_enabled(true);

  Game game(config);
  game.Start();
  AIPlayer player(std::make_unique<FakeEvaluator>(), {5.f, 8});
  bool undone = false;

  while (game.state() == Game::State::kPlaying) {
    const auto action = player.PickMove(game.position());
    CHECK(action.has_value());
    CHECK(game.TryPlaceStone(*action));
    player.ObserveMove(*action);

    if (!undone && game.record().size() == 8) {
      game.Undo();
      player.Reset();
      undone = true;
      CHECK(game.record().size() == 6);
    }
    CHECK(game.record().size() <= kActionCount);
  }

  CHECK(undone);
  CHECK(game.position().is_terminal());
  CHECK(!player.PickMove(game.position()));

  const auto record = game.FinalizeRecord();
  CHECK(GamePosition::Rebuild(record.moves(), record.size())->result() ==
        game.position().result());
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> tests[] = {
      {"board rules", BoardRules},
      {"position rules", PositionRules},
      {"training feature contract", FeatureContract},
      {"game, undo, replay and timeout", GameUndoAndReplay},
      {"game modes and human-only timers", GameModesAndTimers},
      {"per-player AI configuration", AIConfiguration},
      {"move sampling configuration", MoveSamplingConfiguration},
      {"parallel search configuration", ParallelSearchConfiguration},
      {"search options validation", SearchOptionsValidation},
      {"saved-game discovery", SavedGameFiles},
      {"save/load validation", FileValidation},
      {"search priors and options", SearchPriorsAndOptions},
      {"search value perspective", SearchValuePerspective},
      {"tree lifecycle and AI", TreeLifecycleAndAI},
      {"single-worker parallel modes agree", SingleWorkerModesAgree},
      {"parallel search invariants", ParallelSearchInvariants},
      {"parallel search spreads workers", ParallelSearchSpreadsWorkers},
      {"sequential batch search", SequentialBatchSearch},
      {"direct evaluation search", DirectEvaluationSearch},
      {"think-time search limit", ThinkTimeLimit},
      {"parallel search errors", ParallelSearchErrors},
      {"parallel search evaluates on calling thread",
       ParallelSearchEvaluatesOnCallingThread},
      {"thread pool reuses threads", ThreadPoolReusesThreads},
      {"inference queue batching", InferenceQueueBatching},
      {"inference queue errors", InferenceQueueErrors},
      {"move sampling distribution", MoveSamplingDistribution},
      {"move sampling boundaries and undo", MoveSamplingBoundaries},
      {"move sampling edge cases", MoveSamplingEdgeCases},
      {"independent AI self-play and replay", IndependentAIPlayers},
      {"match turns, tree sync and undo", MatchTurnsAndUndo},
      {"full game with undo", FullGameWithUndo},
  };
  int failures = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception& error) {
      ++failures;
      std::cerr << "FAIL " << name << ": " << error.what() << '\n';
    }
  }
  return failures == 0 ? 0 : 1;
}
