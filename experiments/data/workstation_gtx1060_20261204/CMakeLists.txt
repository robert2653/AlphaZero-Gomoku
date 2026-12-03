# Workstation-only build: benchmarks only, against the DL_HW conda PyTorch.
cmake_minimum_required(VERSION 3.20)
project(gomoku_bench CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
find_package(Torch REQUIRED)
set(R ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_library(gomoku_core STATIC
  ${R}/src/ai_player.cpp ${R}/src/board.cpp ${R}/src/configuration.cpp
  ${R}/src/file_manager.cpp ${R}/src/game.cpp ${R}/src/game_position.cpp
  ${R}/src/game_record.cpp ${R}/src/inference_queue.cpp ${R}/src/match.cpp
  ${R}/src/mcts.cpp ${R}/src/replay_controller.cpp ${R}/src/simulation.cpp
  ${R}/src/thread_pool.cpp)
target_include_directories(gomoku_core PUBLIC ${R}/include)
add_library(gomoku_nn STATIC ${R}/src/policy_value_network.cpp)
target_link_libraries(gomoku_nn PUBLIC gomoku_core PRIVATE "${TORCH_LIBRARIES}")
foreach(t batch_bench kb_bench)
  add_executable(${t} ${R}/tools/${t}.cpp)
  target_link_libraries(${t} PRIVATE gomoku_nn "${TORCH_LIBRARIES}")
endforeach()
target_compile_definitions(kb_bench PRIVATE HAS_SEQUENTIAL)
