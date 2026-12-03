# 實驗重現說明

這份文件說明我們做過的 6 個實驗：每個實驗要回答什麼問題、怎麼量、怎麼重跑、原本量到什麼。
所有實驗都用 `experiments/run.sh` 一行指令重跑，輸出放在 `experiments/out/<時間>-<實驗名>/`，不會蓋掉舊結果。

### 兩個版本

| 版本 | `workers` 模式是誰的程式 | 第 3 節的哪些結果 |
|---|---|---|
| 標籤 `lab-results-20261202` | 原本的 thread 版：每次搜尋建立新的 std::thread，用 condition variable 等待 | 標「原版」的結果（2026-11-16～12-03） |
| `experiments` 分支（2026-12-03 起） | 馬奎爾的 thread pool：thread 重複使用、等待時一直檢查、由呼叫搜尋的 thread 自己湊批 | 標「pool 版」的結果 |

`sequential`、`direct` 和所有工具在兩個版本都一樣。要重現原版的結果：`git switch --detach lab-results-20261202`，再照第 1 節編譯、執行。

---

## 1. 先準備

### 硬體和軟體

| 項目 | 原本量的機器（lab） | 必要條件 |
|---|---|---|
| CPU | Intel i7-12700：8 個大核（有超執行緒）＋4 個小核，共 20 個邏輯核心 | CPU 實驗的 thread 數是照這顆 CPU 選的，見第 4 節 |
| GPU | RTX 2060 6 GB，驅動 595.99 | NVIDIA GPU，驅動支援 CUDA 13.0 |
| CUDA toolkit | 13.0 | 13.0（CMake 會檢查） |
| LibTorch | 2.11.0+cu130（CMake 自動下載） | 同左 |
| 編譯器 | g++ 11.4 | C++17 |
| CMake | 3.31 | ≥ 3.28 |
| OS | Ubuntu 22.04 | Linux |
| Python | 3.10 | 3.8 以上，不需要額外套件 |
| 模型 | `model/alpha-zero.pt`，md5 `6476a8e7f266b79e665ac3114d0e256b` | 已在 git 裡 |

### 取得程式

```bash
git clone https://github.com/robert2653/AlphaZero-Gomoku.git
cd AlphaZero-Gomoku
git switch experiments
git submodule update --init --recursive
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build          # 6 項都要通過
```

`pool` 實驗還需要 `verify-spin`、`verify-pool`、`verify-openmp` 三個分支（第 3.6 節），`git fetch` 之後腳本會自己找到，不用切換。

### 先用 `--quick` 確認每個實驗都跑得起來

```bash
experiments/run.sh gpu-grid --quick      # 約 30 秒（含重編）
experiments/run.sh cpu-speed --quick     # 約 1 分鐘
experiments/run.sh gpu-paired --quick    # 約 1 分鐘
experiments/run.sh cpu-paired --quick    # 約 40 秒
experiments/run.sh gpu-matches --quick   # 約 2 分鐘
experiments/run.sh pool --quick          # 第一次要建 4 個 worktree 並編譯，約 2～3 分鐘
experiments/run.sh balance --quick       # 約 1 分鐘
experiments/run.sh gpu-paired-fixed --quick   # 約 30 秒
```

`--quick` 只跑幾輪或幾盤，數字不能拿來比，只用來確認程式能跑。

---

## 2. 量測規則（每個實驗都適用）

1. **每次量之前從頭重編。** `run.sh` 預設會做 `--clean-first`。以前被舊的執行檔騙過一次。已經確定剛編好時，可以用 `SKIP_BUILD=1` 跳過。
2. **量的時候機器上不要跑別的東西**（編譯、其他實驗、別人的程式）。`run.sh` 會把開始前後的 load average 和 GPU 使用率記在 `env.txt`，開始前 load average 大於 1 會警告。連續跑兩個實驗時，中間等 1～2 分鐘，讓 load average 降下來再開始。
3. **交錯量**：每一輪把所有設定各跑一次，總共跑很多輪，不是同一個設定連跑完再換下一個。這樣 CPU 升頻、溫度、背景負載的變化會平均落在每個設定上。
4. **每個數字都要寫清楚**：哪台機器、哪個 commit、GPU 推論還是 CPU 推論。`run.sh` 會自動寫進 `env.txt`。
5. **換一台機器，毫秒數一定會不同。** 要檢查的是第 3 節每個實驗的「要確認的結論」還成不成立。

### 名詞

| 名詞 | 意思 |
|---|---|
| playout | MCTS 的一次模擬：從根往下選到葉子 → 神經網路評估 → 展開 → 把結果往回傳 |
| K | 搜尋用的 thread 數 |
| B | 一次送給神經網路的盤面數（batch size） |
| `workers` | K 個 thread 各自走樹，把葉子放進佇列，由佇列湊滿 B 個再一起推論（實作見上面「兩個版本」） |
| `sequential` | 只有 1 個 thread：自己連續選 B 片葉子，一次推論，再依序展開、回傳 |
| `direct` | K 個 thread 各自直接呼叫神經網路，不經過佇列（CPU 推論用） |
| WU-PUCT | 避免多個 thread 選到同一片葉子的機制。所有實驗都用它，除非特別寫 |
| 碰撞（collision） | 一個 thread 選到別人正在評估的葉子，這次 playout 白做 |

各模式的程式在 `src/mcts.cpp`，設定在 `include/mcts.h` 的 `SearchOptions`（`batch_source`）。

---

## 3. 實驗

| # | 名稱 | 問題 | 推論 | 實際時間（lab） |
|---|---|---|---|---|
| 1 | `gpu-grid` | K 和 B 各自對速度有多少影響？ | GPU | 約 3 分鐘 |
| 2 | `gpu-paired` | 平行版在同樣思考時間下有沒有比較強？ | GPU | 約 80 分鐘 |
| 3 | `gpu-matches` | 平行化會不會讓同樣 playout 數下的決策變差？ | GPU | 約 85 分鐘 |
| 4 | `cpu-speed` | 同樣的核心數，給 MCTS thread 用，還是給 LibTorch 內部平行？ | CPU | 約 15 分鐘 |
| 5 | `cpu-paired` | 實驗 4 比較快的那種，棋有沒有比較強？ | CPU | 約 2 小時 |
| 6 | `pool` | thread pool／OpenMP 版本比原本的 thread 版快多少？跟 1 thread 湊批比呢？ | GPU | 約 10 分鐘（另加編譯約 2 分鐘） |
| 7 | `pool32` | 32 個 thread 時，4 個版本在相同的等待時間設定下各是多少？ | GPU | 約 3 分鐘（另加編譯約 1 分鐘） |
| 8 | `balance` | thread 之間的工作分得平不平均？ | CPU＋GPU | 約 2 分鐘（另加編譯） |
| 9 | `gpu-paired-fixed` | 固定 playout 數時，有沒有避讓機制差多少？（用 3.2 的方法重做 3.3） | GPU | 300 個開局約 2.3 小時 |

---

### 3.1 `gpu-grid`：K × B 速度表

**指令：** `experiments/run.sh gpu-grid`

**怎麼量**（程式 `tools/search_stats.cpp`，`grid` 模式）：
- 固定一個盤面（開局 4 手：(7,7)、(7,8)、(8,7)、(6,7)），每次新建一棵樹，搜尋 800 playouts，計時一次 `Search`。
- 設定：K、B ∈ {1, 2, 4, 8, 16} 且 B ≤ K（`workers`，共 15 種），加上 1 個 thread 自己湊 B（`sequential`，B = 2、4、8、16）。
- 先每個設定暖身一次，再交錯跑 20 輪。
- 輸出：`grid.csv`（每次搜尋一列，含各階段時間、平均 batch、碰撞數）、`summary.txt`（平均、標準差、95% CI、K × B 表）。

**lab 結果，原版**（2026-11-16，RTX 2060，平均 ms，括號是比 K=1、B=1 快幾倍）：

| K＼B | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 | 545.2 (1.00×) | | | | |
| 2 | 515.5 (1.06×) | 426.3 (1.28×) | | | |
| 4 | 519.8 (1.05×) | 406.2 (1.34×) | 312.4 (1.75×) | | |
| 8 | 531.2 (1.03×) | 414.1 (1.32×) | 295.8 (1.84×) | 280.2 (1.95×) | |
| 16 | 537.4 (1.01×) | 417.5 (1.31×) | 298.2 (1.83×) | 266.1 (2.05×) | 169.1 (3.22×) |
| 1 thread 自己湊 B | 545.2 | 406.0 (1.34×) | 290.5 (1.88×) | 264.6 (2.06×) | 159.3 (3.42×) |

原始數據：`data/lab/gpu_grid_20261116.csv`

**lab 結果，pool 版**（2026-12-03，commit 020954a，RTX 2060，20 輪）：

| K＼B | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 | 512.4 (1.00×) | | | | |
| 2 | 509.5 (1.01×) | 402.7 (1.27×) | | | |
| 4 | 514.2 (1.00×) | 403.1 (1.27×) | 290.0 (1.77×) | | |
| 8 | 540.2 (0.95×) | 410.6 (1.25×) | 292.7 (1.75×) | 262.1 (1.96×) | |
| 16 | 535.5 (0.96×) | 414.3 (1.24×) | 295.8 (1.73×) | 262.5 (1.95×) | 158.7 (3.23×) |
| 1 thread 自己湊 B | 512.4 | 405.3 (1.26×) | 290.7 (1.76×) | 263.8 (1.94×) | 159.0 (3.22×) |

- K = B 時，`workers` 比 1 thread 自己湊快 0.2～0.7%（20 輪配對），原版是慢 5～7.5%。
- K=1、B=1 從 545 變 512 ms：原版即使只有 1 個 worker，每次推論也要在 thread 之間交接一次。
- 不湊批時（B=1），8、16 個 thread 比 1 個慢（540、535 vs 512 ms）：等待中的 thread 一直檢查，佔用 CPU。

原始數據：`data/lab/gpu_grid_pool_20261203.csv`（環境 `gpu_grid_pool_20261203_env.txt`）

**要確認的結論：**
- 同一欄（B 固定）往下，K 變大，時間幾乎不變 → GPU 推論時，加速來自 B（湊批），不是 K。
- 最後一列（1 個 thread 自己湊）跟同樣 B 的 `workers` 一樣快或更快。
- 1 個 thread、B=16 時，GPU 推論約佔總時間的 98%（看 `summary.txt` 的 model 欄 ÷ 總時間）。

---

### 3.2 `gpu-paired`：同開局交換顏色比棋力

**指令：** `experiments/run.sh gpu-paired`

**為什麼要交換顏色：** 同實力時執黑方贏約 85～90%（自由規則，五子以上贏）。只輪流執黑，大部分盤的勝負由顏色決定，看不出實力差別。

**怎麼量**（程式 `tools/pair_match.cpp`，由 `tools/run_matches.py --paired` 呼叫）：
- 開局：用神經網路的 policy 抽樣 6 手，seed 固定 2026，所有對戰組合用同一批 300 個開局。
- 每個開局下兩盤：A 執黑一盤、A 執白一盤。開局之後雙方都下 visit 最多的那步（不抽樣）。
- 每步固定思考 100 ms（`search_limit = think_time`）。
- 計分：每個開局 A 得 1（兩盤都贏）、0.5（各贏一盤）、0（兩盤都輸），平均後用 t 分佈算 95% CI。
- 設定：serial＝1 thread、B=1；wu16＝`workers` K=16、B=16；seq16＝`sequential` B=16。

**lab 結果，原版**（2026-11-21，RTX 2060）：

| A vs B | A 的分數 | A 兩盤都贏 / 各一盤 / B 兩盤都贏 |
|---|---|---|
| serial vs serial（對照組） | 49.5% ± 0.6% | 0 / 297 / 3 |
| wu16 vs serial | **54.7% ± 1.9%** | 32 / 264 / 4 |
| seq16 vs serial | **53.8% ± 1.7%** | 26 / 271 / 3 |
| wu16 vs seq16 | 48.8% ± 1.4% | 6 / 281 / 13 |

原始數據：`data/lab/gpu_paired_20261121/`

**lab 結果，pool 版**（2026-12-03，commit 34a0ea1，RTX 2060，同一批 300 個開局）：

| A vs B | A 的分數 | A 兩盤都贏 / 各一盤 / B 兩盤都贏 |
|---|---|---|
| serial vs serial（對照組） | 49.8% ± 0.3% | 0 / 299 / 1 |
| wu16 vs serial | **54.5% ± 1.7%** | 29 / 269 / 2 |
| seq16 vs serial | **53.3% ± 1.6%** | 23 / 274 / 3 |
| wu16 vs seq16 | 50.0% ± 1.5% | 10 / 280 / 10 |

原始數據：`data/lab/gpu_paired_pool_20261203/`（`env.txt` 是機器和版本）

兩個版本的每一列都在彼此的 CI 內，結論相同。pool 版 wu16 vs seq16 剛好 50%，原版是 48.8%：pool 讓 `workers` 在 K=B=16 時稍微快一點（見 3.1），但這個差距小到下棋看不出來。

**要確認的結論：**
- 對照組在 50% 附近 → 計分方法沒有偏差。
- wu16 和 seq16 都顯著贏 serial（CI 不含 50%）。
- wu16 vs seq16 分不出差別。

---

### 3.3 `gpu-matches`：輪流執黑，固定 playout 數和固定思考時間

**指令：** `experiments/run.sh gpu-matches`

這是 3.2 之前的版本，100 盤、只輪流執黑，所以 CI 很寬（約 ±10%）。「固定 playout 數」的 none16、vl16、wu16 已經用 3.2 的方法重做（3.9），簡報用 3.9 的數字；seq16 的固定 playout 數只在這裡有。

**怎麼量**（`tools/run_matches.py`，呼叫 `gomoku --simulation`）：
- 每組 100 盤，黑白輪流；前 8 手依 visit 數抽樣，增加變化。
- 固定 800 playouts：wu16、vl16（virtual loss）、none16（沒有避讓機制）、seq16，各對 serial。
- 固定每步 300 ms：wu16 vs serial、seq16 vs serial、wu16 vs seq16。

**lab 結果**（2026-11-16～17，RTX 2060）：

| 對戰 | 勝率 ± 95% CI | 執黑時 | 執白時 |
|---|---|---|---|
| 固定 800：wu16 vs serial | 47% ± 9.8 | 84% | 10% |
| 固定 800：vl16 vs serial | 47% ± 9.8 | 86% | 8% |
| 固定 800：none16 vs serial | **24% ± 8.4** | 48% | 0% |
| 固定 800：seq16 vs serial | 49% ± 9.8 | 88% | 10% |
| 固定 300 ms：wu16 vs serial | 56% ± 9.7 | 98% | 14% |
| 固定 300 ms：seq16 vs serial | 57% ± 9.7 | 96% | 18% |
| 固定 300 ms：wu16 vs seq16 | 46% ± 9.8 | 84% | 8% |

原始數據：`data/lab/gpu_matches_20261116/`

**要確認的結論：**
- 固定 playout 數時，wu16、vl16、seq16 跟 serial 沒有顯著差別 → 平行化沒有讓決策變差。
- none16 顯著輸 → 沒有避讓機制，16 個 thread 會擠在同一條路上。

---

### 3.4 `cpu-speed`：同樣核心數，兩種用法

**指令：** `experiments/run.sh cpu-speed`

**問題：** LibTorch 本身就能把一次推論分給多個核心（intra-op）。我們的 MCTS 多 thread 有沒有比「直接交給 LibTorch」更好？

**怎麼量**（`tools/search_stats.cpp`，`cpu` 模式）：
- 神經網路在 CPU 上跑。同一個盤面、400 playouts、WU-PUCT。
- 「mcts N threads」：N 個 MCTS thread，各自直接呼叫網路（`direct`），LibTorch 限制成 1 核（`at::set_num_threads(1)`）。
- 「torch N cores」：1 個 MCTS thread，LibTorch 用 N 核。呼叫路徑跟上面一樣（也是 `direct`），只差在核心給誰用。
- N ∈ {1, 2, 4, 6, 8, 10, 12, 16, 20}，交錯 30 輪。

**lab 結果，原版**（2026-11-30，i7-12700，比 1 thread 1 核（5381.6 ms）快幾倍）：

| 核心數 | 2 | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| MCTS thread | 1.94× | 3.71× | 5.22× | 6.21× | 6.46× | 6.59× | **6.66×** | 6.44× |
| LibTorch intra-op | 1.85× | 3.33× | 4.39× | **5.35×** | 2.65× | 2.88× | 3.48× | 3.89× |

- 每種核心數都是 MCTS thread 比較快，30 輪裡每一輪都是。
- 12 個 MCTS thread 時，每次搜尋約 72 次碰撞（400 playouts 裡）。

原始數據：`data/lab/cpu_speed_20261130.csv`

**lab 結果，pool 版**（2026-12-03，commit e90cea4，i7-12700，30 輪，1 thread 1 核 5383.0 ms）：

| 核心數 | 2 | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| MCTS thread | 1.95× | 3.71× | 5.17× | 6.21× | 6.54× | **6.72×** | 6.64× | 6.42× |
| LibTorch intra-op | 1.86× | 3.35× | 4.45× | **5.42×** | 2.81× | 3.04× | 3.56× | 3.90× |

跟原版一樣：每種核心數都是 MCTS thread 比較快（30/30 輪）。

**注意（pool 版才有的量測陷阱）：** LibTorch 每個 thread 只在第一次推論時讀一次 `at::set_num_threads`。pool 的 thread 一直重複使用，在主 thread 改核心數對它們無效，intra-op 會全部變成 1 核（1.00×）。工具已經改成在推論的 thread 上設定（`tools/intra_op_evaluator.h`，commit e90cea4）；更早的 commit 在 pool 版上量 intra-op 是錯的。

原始數據：`data/lab/cpu_speed_pool_20261203.csv`（環境 `cpu_speed_pool_20261203_env.txt`）

**要確認的結論：** 同樣核心數下，MCTS thread 比 LibTorch intra-op 快。

---

### 3.5 `cpu-paired`：CPU 推論比棋力

**指令：** `experiments/run.sh cpu-paired`

**怎麼量：** 跟 3.2 一樣（300 個開局、交換顏色），但神經網路在 CPU 上跑，每步 300 ms。
- mcts12：12 個 MCTS thread，每次推論 1 核。
- serial：1 個 MCTS thread，每次推論 1 核。
- torch8：1 個 MCTS thread，每次推論 8 核（3.4 裡 LibTorch 最快的核心數）。

**lab 結果**（2026-11-30～12-01，i7-12700）：

| A vs B | A 的分數 | A 兩盤都贏 / 各一盤 / B 兩盤都贏 |
|---|---|---|
| mcts12 vs serial | **54.7% ± 1.7%** | 29 / 270 / 1 |
| mcts12 vs torch8 | 49.8% ± 0.9% | 3 / 293 / 4 |

原始數據：`data/lab/cpu_paired_20261130/`

**換機器時要改：** 12 和 8 是照 i7-12700 選的。如果 CPU 不同，先跑 3.4，把 `tools/run_matches.py` 裡 `MCTS12` 的 `num_threads` 改成 MCTS 夠快、又不超過實體核心數的值，把 `cpu_mcts12_vs_torch8` 的 8 改成 LibTorch 最快的核心數，並在結果裡註明改了什麼。

**要確認的結論：** mcts12 顯著贏 serial；跟 torch8 一樣強。

---

### 3.6 `pool`：thread pool／OpenMP 版本的速度

**指令：** `experiments/run.sh pool`

**比較的 4 個版本：**

| 名稱 | 分支 | 內容 |
|---|---|---|
| base | 標籤 `lab-results-20261202` | 原本的 thread 版（`workers`）＋我們的 `sequential`、`direct` |
| spin | `verify-spin` | base 合併馬奎爾的 `thread-spin`：等待時不睡覺，一直檢查旗標 |
| pool | `verify-pool` | base 合併馬奎爾的 `thread-pool`：在 spin 之上，再加上 thread 重複使用、由呼叫搜尋的 thread 自己湊批（= 現在的 `experiments`） |
| openmp | `verify-openmp` | 馬奎爾的 `openmp`（7f95561）原樣，沒有 `sequential` |

4 個分支都加了同一支計時程式 `tools/kb_bench.cpp`。

**怎麼量：**
- 腳本在 `experiments/work/` 為每個版本建一個 worktree，各自重編 `kb_bench`。
- 同一個盤面、800 playouts、WU-PUCT、GPU 推論，LibTorch 限制 1 核。
- 設定：`workers` 1/1、16/1、4/4、8/8、16/16，`sequential` 1/4、1/8、1/16（openmp 沒有 sequential）。
- 4 個版本輪流跑，每次 10 輪，重複 3 次，每個設定共 30 輪。
- `kb_summary.py` 會算出：每個設定的平均、「K thread 湊 K」減「1 thread 湊 K」的配對差、版本之間的配對差。

**lab 結果**（2026-12-02，RTX 2060，平均 ms；原始 CSV 裡 pool 的名稱是 `verify`）：

| 設定 | base | spin | pool | openmp |
|---|---:|---:|---:|---:|
| 1 thread、不湊批（1/1） | 547.3 | 518.2 | 515.3 | 516.1 |
| 16 thread、不湊批（16/1） | 537.6 | 634.4 | 535.3 | 540.6 |
| 4 thread 湊 4 | 308.9 | 294.9 | 291.9 | 292.9 |
| 8 thread 湊 8 | 281.8 | 269.6 | 263.3 | 263.7 |
| 16 thread 湊 16 | 170.6 | 165.4 | **159.2** | **159.8** |
| 1 thread 自己湊 4 | 292.2 | 292.8 | 292.7 | — |
| 1 thread 自己湊 8 | 266.9 | 267.1 | 264.8 | — |
| 1 thread 自己湊 16 | 160.8 | 160.9 | **159.4** | — |

「16 thread 湊 16」減「1 thread 湊 16」（同一個版本，30 輪配對）：base +9.78 ms（慢 6.1%）、spin +4.46 ms（慢 2.8%）、pool −0.19 ± 0.18 ms（快 0.12%）。

原始數據：`data/lab/pool_20261202.csv`。重新算表：`python3 experiments/kb_summary.py experiments/data/lab/pool_20261202.csv`

**要確認的結論：**
- pool 和 openmp 比 base 快約 6～7%（湊批的設定）。
- pool 的「K thread 湊 K」跟「1 thread 湊 K」差不到 1%。

### 3.7 `pool32`：32 個 thread，兩種等待時間

**指令：** `experiments/run.sh pool32`

**問題：** 佇列送出一批的條件有三個：①湊滿 B 個；②所有 worker 都在等；③最早的請求已經等了 `batch_timeout_us`（預設 1000 µs＝1 ms）。4 個版本的這三個條件和預設值都一樣。K = B = 32 時，4 個版本是不是都湊得滿 32 個？

**怎麼量：** 跟 3.6 一樣（同一支 `kb_bench`、同樣 4 個版本、交錯 3 × 10 輪），用 `k32` 模式：
- `workers` 16/16、32/32，等待時間 1 ms（預設）和 100 ms，4 個版本都量。
- `sequential` 1/16、1/32（openmp 沒有）。

**lab 結果**（2026-12-03，RTX 2060，平均 ms；括號是平均每次推論幾個盤面）：

| 設定 | base | spin | pool | openmp |
|---|---:|---:|---:|---:|
| 16 thread 湊 16，等 1 ms | 169.5 (16.0) | 164.2 (16.0) | 159.2 (16.0) | 159.9 (16.0) |
| 16 thread 湊 16，等 100 ms | 169.2 (16.0) | 163.0 (16.0) | 159.2 (16.0) | 159.7 (16.0) |
| **32 thread 湊 32，等 1 ms** | **211.6 (16.0)** | **217.2 (16.6)** | 146.3 (31.9) | 147.8 (31.9) |
| 32 thread 湊 32，等 100 ms | 154.9 (32.0) | 151.2 (32.0) | 145.9 (32.0) | 147.7 (32.0) |
| 1 thread 自己湊 16 | 160.1 | 160.2 | 159.6 | — |
| 1 thread 自己湊 32 | 146.3 | 146.5 | 146.0 | — |

原始數據：`data/lab/pool32_20261203.csv`（量測環境 `pool32_20261203_env.txt`；開始時 load average 5.5，因為前一個測試剛結束）。

**要確認的結論：**
- base 和 spin 在 32 thread、等 1 ms 時，每次推論只有約 16 個盤面，比等 100 ms 慢約 27～30%。
- pool 和 openmp 在等 1 ms 時就湊得滿 32 個，改成 100 ms 沒有差別。
- spin 和 pool 的等待方式一樣（都是一直檢查），差在 pool 重複使用 thread。所以「湊不滿」跟 thread 是不是每次搜尋重新建立有關，跟等待方式無關。

### 3.8 `balance`：thread 之間的工作分得平不平均（load balancing）

**指令：** `experiments/run.sh balance`

**問題：** 多個 thread 共用一個 playout 計數器（做完一次就搶下一次）。每個 thread 實際做了幾次？有沒有 thread 早早做完在閒著？

**怎麼量**（`tools/search_stats.cpp` 的 `balance-cpu`、`balance-gpu` 模式）：
- `MCTS::Search` 多一個可選的輸出參數，回傳每個 thread 自己的 `SearchTiming`（playout 數、選路／展開／推論／回傳時間）。只是把原本就在記的每個 thread 的數字留下來，不改搜尋行為。
- CPU：`direct`，8 個和 12 個 thread，每次推論 1 核，400 playouts。GPU：serial（1/1）和 `workers` 16 thread 湊 16，800 playouts。同一個盤面，交錯 20 輪。
- 每次搜尋的每個 thread 寫一列到 `*_workers.csv`；`experiments/balance_summary.py` 算 playout 數的範圍、「最多 ÷ 平均」、每個 thread 忙碌的比例（選路＋展開＋推論＋回傳 ÷ 整次搜尋的時間）。

**lab 結果，pool 版**（2026-12-03，commit b688bd1，i7-12700＋RTX 2060，20 次搜尋）：

| 設定 | 整次搜尋 | 每個 thread 的 playout 數 | 最多 ÷ 平均（平均／最差） | 最閒的 thread 忙碌比例 |
|---|---:|---|---|---:|
| CPU 8 thread | 874.1 ms | 49～51 | 1.005 ／ 1.020 | 98.3% |
| CPU 12 thread | 804.2 ms | **17～42** | 1.244 ／ 1.260 | 96.5% |
| GPU 16 thread 湊 16 | 158.3 ms | 每個都是 50 | 1.000 ／ 1.000 | — |

- CPU 12 thread：每次搜尋都分成兩群。8 個 thread 每次推論平均 19.3 ms、各做約 41 次；4 個 thread 每次推論平均 44.4 ms、各做約 18 次。最可能是那 4 個 thread 跑在 4 個小核上（沒有綁核心驗證）。8 thread 時沒有這種分群（每次推論 16.6～17.8 ms，49～51 次）。
- 共用計數器讓慢的 thread 少做，所以沒有 thread 在閒著：每個 thread 忙碌的時間都佔整次搜尋的 96.5% 以上。如果改成每個 thread 固定 400 ÷ 12 ≈ 33 次，整次搜尋要等慢的做完，約 33 × 44.4 ≈ 1480 ms（估算，沒有實際量），現在是 804 ms。
- GPU 16 thread 湊 16：每一批都要每個 thread 交一個盤面，所以每個 thread 剛好 50 次。每個 thread 在樹上的時間只有 0.6 ms，其餘約 157.6 ms 都在等推論結果；瓶頸是 GPU。
- 同一次也量了 serial（GPU，1/1）：507.8 ms，其中推論 504.5 ms（99.3%）、選路 1.3、展開 1.2、回傳 0.1 ms。

原始數據：`data/lab/balance_20261203/`（`cpu.csv`、`gpu.csv` 每次搜尋一列；`cpu_workers.csv`、`gpu_workers.csv` 每個 thread 一列；`summary.txt`；`env.txt`）。開始前 load average 1.37（前一個 `--quick` 測試剛結束），量測前重新編譯過。

**要確認的結論：**
- CPU 8 thread（都在大核）時各 thread 的 playout 數幾乎一樣。
- CPU 12 thread 時 playout 數差很多，但每個 thread 忙碌比例都在 95% 以上。
- GPU `workers` K = B 時每個 thread 的 playout 數完全一樣。

### 3.9 `gpu-paired-fixed`：避讓機制，同開局交換顏色、固定 800 playouts

**指令：** `PAIRS=300 experiments/run.sh gpu-paired-fixed`（預設 150 個開局）

**為什麼要重做：** 3.3 的「固定 800 playouts」那 4 組是 100 盤黑白輪流，CI 約 ±10%，跟 3.2 說的問題一樣。這裡改用 3.2 的方法（同一批開局，每個開局雙方各執黑一次），只是每步改成固定 800 playouts，所以只比決策品質，不比速度。

**怎麼量**（`tools/run_matches.py --paired-fixed`，呼叫 `pair_match`）：
- 開局、計分、CI 都跟 3.2 一樣（seed 2026，前 300 個開局，用 t 分佈算 95% CI）。
- A＝`workers` 16 thread 湊 16，三種避讓：none16（不避讓）、vl16（virtual loss）、wu16（WU-PUCT）。B＝serial（1 thread、B=1）。雙方每步都是 800 playouts。

**lab 結果，pool 版**（2026-12-03，commit b688bd1，RTX 2060，300 個開局，每組約 45 分鐘，共 2.3 小時）：

| A vs serial | A 的分數 | A 兩盤都贏 / 各一盤 / serial 兩盤都贏 |
|---|---|---|
| none16（不避讓） | **41.3% ± 2.1%** | 0 / 248 / 52 |
| vl16（virtual loss） | 49.0% ± 1.4% | 6 / 282 / 12 |
| wu16（WU-PUCT） | **46.8% ± 1.6%** | 3 / 275 / 22 |

- 不避讓時明顯比 serial 差（CI 不含 50%）。
- 有避讓時差距縮小：virtual loss 跟 serial 分不出差別；WU-PUCT 還是比 serial 稍差（CI 上限 48.4%，不含 50%）。推測原因（沒有另外驗證）：同樣的 playout 數下，16 個盤面一起送去推論，選後面那些葉子時看不到前面還沒回來的結果，所以會比一個一個做稍微差一點。
- 3.3 的舊結果（原版，100 盤）是 none16 24%、vl16 47%、wu16 47%，CI ±8～10%，分不出 vl16 和 wu16 的差別，none16 的落差也被放大了。
- 固定思考時間時（3.2），wu16 一樣時間內做的 playout 多約 3 倍，所以反過來贏 serial（54.5%）。

原始數據：`data/lab/gpu_paired_fixed_20261203/`（每組一個 CSV、`.cfg`、`summary.csv`、`paired.log`、`env.txt`）。

**要確認的結論：**
- none16 顯著輸 serial。
- vl16、wu16 比 none16 好很多，跟 serial 的差距在幾個百分點以內。

---

## 4. 換機器時要注意

- **GPU 不同：** B=8 → 16 的大跳躍，可能是 cuDNN 在 batch 16 換了演算法（沒有驗證），別張 GPU 不一定在同一個 B 發生。
- **CPU 不同：** 3.4 的核心數列表固定是 1～20。核心數比 20 少也能跑，但超過實體核心數的部分會互相搶。3.5 的 12 和 8 要照第 3.5 節調整。
- **一律在結果旁邊附上 `env.txt`。**

## 5. 輸出資料夾裡有什麼

```
experiments/out/20261203-101500-gpu-grid/
├── command.txt   ← 跑的指令
├── env.txt       ← 機器、commit、有沒有未 commit 的修改、版本、開始前後的負載
├── build.log     ← 編譯輸出
├── summary.txt   ← 工具印出的統計表
├── grid.csv      ← 原始數據（每個實驗的檔名不同）
└── run/          ← 執行時的工作目錄（gomoku.cfg、對戰紀錄、logs/）
```

`experiments/out/` 和 `experiments/work/` 不會進 git。要保存的結果，請把整個資料夾複製到 `experiments/data/<機器名>/`。
