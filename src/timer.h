#pragma once
#include <cuda_runtime.h>
#include <chrono>

// Stage timer using CUDA events (measures device work) + host wall clock.
struct StageTimer {
  cudaEvent_t start, stop;
  StageTimer() {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
  }
  ~StageTimer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }
  void begin() { cudaEventRecord(start); }
  // returns elapsed milliseconds since begin (synchronizes)
  float end() {
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
  }
};

// Host wall-clock timer.
struct HostTimer {
  std::chrono::steady_clock::time_point t0;
  void begin() { t0 = std::chrono::steady_clock::now(); }
  double end() {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
};
