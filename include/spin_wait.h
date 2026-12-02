#pragma once

#include <sched.h>

// Backoff for polling loops: spins briefly, then yields the time slice. A
// polling thread never sleeps, so it reacts without wake-up latency but keeps
// its core busy.
class SpinWait {
 public:
  void Pause() {
    if (spins_ < kSpinsBeforeYield) {
      ++spins_;
      CpuRelax();
    } else {
      sched_yield();
    }
  }

 private:
  static constexpr int kSpinsBeforeYield = 128;

  static void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
  }

  int spins_ = 0;
};
