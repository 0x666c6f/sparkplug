/* k08_prefill_emu.cpp — production's own answer to which K08 calls its blocked GEMM (k08_prefill.cu) takes. The emulator
 * does not model that kernel: k08_emu.cpp refuses such a call, and must know it exactly as the device does. */
#include "k08_emu_common.h"

/* The launcher is compiled, for the source is included whole, but nothing calls it: k08_emu.cpp's stands in its place. */
SpkStatus k08_emu_expert_reduce_launch(SpkRt* rt, const SpkExpertArgs* a, uint32_t k_lat);
#define spk_mxfp4_prefill k08_emu_prefill_not_modelled
#define spk_expert_reduce_launch k08_emu_expert_reduce_launch
#include "../../../kernels/k08_prefill.cu"
