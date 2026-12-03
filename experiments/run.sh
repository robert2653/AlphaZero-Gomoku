#!/usr/bin/env bash
# Reruns one experiment from experiments/README.md and keeps everything it
# produced, plus the machine and code it ran on, in experiments/out/.
#
# Usage: experiments/run.sh <experiment> [--quick]
#   gpu-grid     K threads x B batch timing table, GPU inference
#   gpu-paired   paired-opening matches, GPU inference, 100 ms per move
#   gpu-paired-fixed  paired-opening matches, GPU inference, 800 playouts per
#                move: 16 workers with no / virtual-loss / WU-PUCT steering vs
#                serial (PAIRS=n sets the number of openings, default 150)
#   gpu-matches  alternating-color matches (fixed playouts and fixed time)
#   cpu-speed    same cores two ways: MCTS threads vs LibTorch intra-op
#   cpu-paired   paired-opening matches, CPU inference, 300 ms per move
#   pool         four branches timed against each other (thread pool check)
#   pool32       the same four branches at 16 and 32 threads, batch timeout
#                1 ms (default) and 100 ms
#   balance      load balance: playouts and busy time per worker thread, CPU
#                (8 and 12 threads, direct, 400 playouts), GPU (16 x 16, 800)
#   env          only record the machine and code
# --quick runs a few rounds or games, to check that everything works; its
# numbers are not meant to be compared.
#
# Run from anywhere inside the repository. Nothing else should run on the
# machine while it times (no builds, no other experiments).

set -euo pipefail

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
EXPERIMENT=${1:-}
QUICK=0
[[ ${2:-} == --quick ]] && QUICK=1
export PATH=/snap/bin:/usr/local/cuda-13.0/bin:$PATH

case $EXPERIMENT in
  gpu-grid|gpu-paired|gpu-paired-fixed|gpu-matches|cpu-speed|cpu-paired|pool|pool32|balance|env) ;;
  *) sed -n '2,22p' "$0"; exit 2 ;;
esac

STAMP=$(date +%Y%m%d-%H%M%S)
SUFFIX=$([[ $QUICK == 1 ]] && echo -quick || true)
OUT=$REPO/experiments/out/$STAMP-$EXPERIMENT$SUFFIX
mkdir -p "$OUT"
echo "output: $OUT"
echo "$0 $*" > "$OUT/command.txt"

# --------------------------------------------------------------------------
# Machine and code
# --------------------------------------------------------------------------
record_env() {
  {
    echo "date: $(date '+%F %T %Z (UTC%z)')"
    echo "host: $(hostname)"
    echo "commit: $(git -C "$REPO" rev-parse HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
    local dirty
    dirty=$(git -C "$REPO" status --porcelain --untracked-files=no)
    echo "uncommitted changes: ${dirty:-none}"
    echo "cpu: $(lscpu | sed -n 's/^Model name: *//p')"
    echo "logical cpus: $(nproc)"
    lscpu | grep -E '^(Thread|Core|Socket)' || true
    echo "memory: $(free -g | awk '/^Mem/ {print $2 " GB"}')"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo none)"
    echo "cuda: $(nvcc --version 2>/dev/null | tail -1 || echo none)"
    echo "libtorch: $(cat "$REPO"/build/_deps/libtorch-src/build-version 2>/dev/null || echo unknown)"
    echo "compiler: $(c++ --version | head -1)"
    echo "cmake: $(cmake --version | head -1)"
    echo "os: $(lsb_release -ds 2>/dev/null || uname -sr)"
    echo "model md5: $(md5sum "$REPO"/model/alpha-zero.pt | cut -d' ' -f1)"
    echo "load average before: $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "gpu utilization before: $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null || echo n/a)"
  } > "$OUT/env.txt"
  cat "$OUT/env.txt"
}

warn_if_busy() {
  local load
  load=$(cut -d' ' -f1 /proc/loadavg)
  if awk -v l="$load" 'BEGIN {exit !(l > 1.0)}'; then
    echo "warning: load average is $load; something else is running." >&2
  fi
}

# Builds from scratch: timings from a stale build have misled us before.
build_repo() {
  if [[ ${SKIP_BUILD:-0} == 1 ]]; then
    echo "SKIP_BUILD=1: using the existing build/" | tee -a "$OUT/env.txt"
    return
  fi
  cmake -S "$REPO" -B "$REPO/build" -DCMAKE_BUILD_TYPE=Release > "$OUT/build.log"
  cmake --build "$REPO/build" --clean-first -j"$(nproc)" >> "$OUT/build.log"
}

# A directory to run in, so the tools' relative paths (gomoku.cfg, results/,
# logs/) land in the output folder instead of the repository.
make_rundir() {
  mkdir -p "$OUT/run"
  ln -s "$REPO/build" "$OUT/run/build"
  ln -s "$REPO/model" "$OUT/run/model"
  cd "$OUT/run"
}

record_env
warn_if_busy

# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
case $EXPERIMENT in
  env) ;;

  gpu-grid)
    build_repo
    make_rundir
    rounds=$([[ $QUICK == 1 ]] && echo 2 || echo 20)
    ./build/search_stats "$rounds" 800 "$OUT/grid.csv" grid | tee "$OUT/summary.txt"
    ;;

  gpu-paired)
    build_repo
    make_rundir
    pairs=$([[ $QUICK == 1 ]] && echo 3 || echo 300)
    python3 "$REPO/tools/run_matches.py" --paired "$pairs" | tee "$OUT/summary.txt"
    ;;

  gpu-paired-fixed)
    build_repo
    make_rundir
    pairs=$([[ $QUICK == 1 ]] && echo 2 || echo "${PAIRS:-150}")
    python3 "$REPO/tools/run_matches.py" --paired-fixed "$pairs" | tee "$OUT/summary.txt"
    ;;

  balance)
    build_repo
    make_rundir
    rounds=$([[ $QUICK == 1 ]] && echo 2 || echo 20)
    ./build/search_stats "$rounds" 400 "$OUT/cpu.csv" balance-cpu | tee "$OUT/summary.txt"
    ./build/search_stats "$rounds" 800 "$OUT/gpu.csv" balance-gpu | tee -a "$OUT/summary.txt"
    python3 "$REPO/experiments/balance_summary.py" "$OUT/cpu_workers.csv" "$OUT/gpu_workers.csv" | tee -a "$OUT/summary.txt"
    ;;

  gpu-matches)
    build_repo
    make_rundir
    games=$([[ $QUICK == 1 ]] && echo 2 || echo 100)
    python3 "$REPO/tools/run_matches.py" "$games" | tee "$OUT/summary.txt"
    ;;

  cpu-speed)
    build_repo
    make_rundir
    rounds=$([[ $QUICK == 1 ]] && echo 1 || echo 30)
    ./build/search_stats "$rounds" 400 "$OUT/cpu.csv" cpu | tee "$OUT/summary.txt"
    ;;

  cpu-paired)
    build_repo
    make_rundir
    pairs=$([[ $QUICK == 1 ]] && echo 2 || echo 300)
    python3 "$REPO/tools/run_matches.py" --paired-cpu "$pairs" | tee "$OUT/summary.txt"
    ;;

  pool|pool32)
    # Each build gets its own worktree under experiments/work/ (kept between
    # runs). The refs can be overridden, e.g. POOL_REF=origin/verify-pool.
    resolve() {
      local name=$1 ref
      for ref in "$name" $(git -C "$REPO" for-each-ref --format='%(refname:short)' "refs/remotes/*/$name"); do
        if git -C "$REPO" rev-parse --verify -q "$ref^{commit}" > /dev/null; then
          echo "$ref"; return
        fi
      done
      echo "cannot find branch $name; fetch it or set the *_REF variable" >&2
      exit 1
    }
    declare -A REF=(
      [base]=${BASE_REF:-$(resolve lab-results-20261202)}
      [spin]=${SPIN_REF:-$(resolve verify-spin)}
      [pool]=${POOL_REF:-$(resolve verify-pool)}
      [openmp]=${OPENMP_REF:-$(resolve verify-openmp)}
    )
    BUILDS=(base spin pool openmp)
    KB_MODE=$([[ $EXPERIMENT == pool32 ]] && echo k32 || true)
    WORK=$REPO/experiments/work
    LIBTORCH=$REPO/build/_deps/libtorch-src
    for name in "${BUILDS[@]}"; do
      wt=$WORK/$name
      commit=$(git -C "$REPO" rev-parse "${REF[$name]}^{commit}")
      echo "$name: ${REF[$name]} = $commit" | tee -a "$OUT/env.txt"
      if [[ ! -d $wt ]]; then
        git -C "$REPO" worktree add --detach "$wt" "$commit"
      else
        git -C "$wt" checkout -q --detach "$commit"
      fi
      git -C "$wt" submodule update --init --recursive -q
      if [[ ${SKIP_BUILD:-0} != 1 ]]; then
        extra=()
        [[ -d $LIBTORCH ]] && extra=(-DFETCHCONTENT_SOURCE_DIR_LIBTORCH="$LIBTORCH")
        cmake -S "$wt" -B "$wt/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
          "${extra[@]}" >> "$OUT/build.log"
        cmake --build "$wt/build" --clean-first --target kb_bench -j"$(nproc)" >> "$OUT/build.log"
      fi
    done
    warn_if_busy
    blocks=$([[ $QUICK == 1 ]] && echo 1 || echo 3)
    rounds=$([[ $QUICK == 1 ]] && echo 2 || echo 10)
    csv=$OUT/kb.csv
    echo "build,round,config,ms,inference_ms,batches,batched_positions,collisions" > "$csv"
    # Builds take turns in blocks, so slow drift hits all of them alike.
    for block in $(seq "$blocks"); do
      for name in "${BUILDS[@]}"; do
        (cd "$WORK/$name" && ./build/kb_bench "$name" "$rounds" 800 "$csv" $KB_MODE)
      done
      echo "block $block/$blocks done $(date +%T)"
    done
    python3 "$REPO/experiments/kb_summary.py" "$csv" | tee "$OUT/summary.txt"
    ;;
esac

echo "load average after: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/env.txt"
echo "done: $OUT"
