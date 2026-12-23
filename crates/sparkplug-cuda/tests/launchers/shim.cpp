#include "../../shim/rt.cpp"

int cudaStreamSynchronize(int) { return 0; }

extern "C" void fail_launch_in(int calls) { launch_fails_in = calls; }
/* The kernel of the oldest launch that has not been asked for; null if there is none left. */
extern "C" const char* next_launch() {
  if (launches.empty()) return nullptr;
  const char* const kernel = launches.front();
  launches.pop_front();
  return kernel;
}
