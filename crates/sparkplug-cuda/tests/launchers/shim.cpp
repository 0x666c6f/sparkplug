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
extern "C" void hand_bad_layout_in(int launches_from_now) { bad_layout_in = launches_from_now; }
/* The record layout of the oldest launch of K10's prefill that has not been asked for; 0 if there is none left. */
extern "C" int next_layout(uint32_t* floats, uint32_t* y) {
  if (layouts.empty()) return 0;
  *floats = layouts.front().floats, *y = layouts.front().y;
  layouts.pop_front();
  return 1;
}
/* The window of the oldest launch of a kernel of K03 that has not been asked for: x, y, rows; 0 if there is none left. */
extern "C" int next_window(uint64_t* window) {
  if (windows.empty()) return 0;
  window[0] = windows.front().x, window[1] = windows.front().y, window[2] = windows.front().rows;
  windows.pop_front();
  return 1;
}
