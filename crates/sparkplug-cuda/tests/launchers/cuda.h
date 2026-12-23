// The driver API as `shim/vmm.h` asks for it, for the launcher tests: the stand-in driver of the capture tests.
// No launcher allocates memory on demand; the header only has to be there for `shim/rt.cpp`.
#pragma once
#include "../capture/cuda.h"
