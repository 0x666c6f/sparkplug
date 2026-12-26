/* k08_emu.cpp — production's k06_experts.cu (MXFP4 K08 line, general, and reduce kernels) and
 * k08_batch.cu (W1 batch kernel for 2..=32 rows) on the CPU, beside k08_columns_emu.cpp. */
#include "k08_emu_common.h"

/* Keep p1_emu.cpp's spk_expert_reduce_launch untouched while K08 runs production's k_expert_reduce. */
SpkStatus k08_emu_expert_reduce_launch(SpkRt* rt, const SpkExpertArgs* a, uint32_t k_lat);
#define spk_expert_reduce_launch k08_emu_expert_reduce_launch

#include "../../../kernels/k06_experts.cu"
#include "../../../kernels/k08_batch.cu"

/* Dispatch targets of k06_experts.cu that are not modelled. Each call production gives to one is refused, and never
 * runs by another kernel instead: spk_mxfp4_prefill_takes is production's (k08_prefill_emu.cpp), spk_s2_takes says yes
 * to every call with packed scales. K08's formats never reach the W25 kernels. */
bool spk_expert_batch_takes(const SpkExpertArgs*) { return false; }
SpkStatus spk_expert_batch(SpkRt* rt, const SpkExpertArgs*) { return spk_fail(rt, SPK_E_UNSUPPORTED, "W25 batch kernels are not in k08_emu"); }
SpkStatus spk_expert_ring(SpkRt* rt, const SpkExpertArgs*, void*) { return spk_fail(rt, SPK_E_UNSUPPORTED, "W25 ring kernel is not in k08_emu"); }
SpkStatus spk_mxfp4_prefill(SpkRt* rt, const SpkExpertArgs*) { return spk_fail(rt, SPK_E_UNSUPPORTED, "K08 prefill GEMM is not in k08_emu"); }
bool spk_s2_takes(const SpkExpertArgs* a) { return a->experts.format == SPK_FMT_MXFP4_S2 || a->experts.aux > SPK_AUX_W2_CROWDED; }
SpkStatus spk_s2_experts(SpkRt* rt, const SpkExpertArgs*, uint32_t) { return spk_fail(rt, SPK_E_UNSUPPORTED, "K08 S2 kernels are not in k08_emu"); }

extern "C" {

SpkStatus k08_emu_moe(SpkRt* rt, const SpkExpertArgs* a) {
  if (a) emu::weights(a->experts.dev, a->experts.bytes);
  return spk_k_mxfp4_moe(rt, a);
}

/* Forces k_expert_line for W1 (and W2, or k_w2_columns O_LINE when stored by column), even for
 * rows >= 2 where spk_k_mxfp4_moe dispatches k_expert_batch_mxfp4, for bit-for-bit parity checks. */
SpkStatus k08_emu_line(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K08 line");
  emu::weights(a->experts.dev, a->experts.bytes);
  ExpP p1, p2;
  SPK_TRY(expert_stages<X_MXFP4>(rt, a, "K08 line", p1, p2));
  SPK_REQUIRE(rt, lines_fit<X_MXFP4>(p1, p2), "K08 line: experts do not fit k_expert_line");
  SpkStatus s = launch_line<X_MXFP4, 1>(rt, p1);
  if (s == SPK_OK) s = spk_by_column(a->experts) ? spk_columns_w2(rt, a, true, true) : launch_line<X_MXFP4, 2>(rt, p2);
  if (s != SPK_OK) {
    (void)cudaMemsetAsync(p1.next, 0, 2u * SPK_EXPERT_NEXT_BYTES, spk_stream(rt));
    return s;
  }
  return k08_emu_expert_reduce_launch(rt, a, p1.k);
}

/* Runs k08_batch.cu W1 alone and resets the stage queue afterward so standalone W1 checks stay clean. */
SpkStatus k08_emu_batch_w1(SpkRt* rt, const SpkExpertArgs* a) {
  SPK_ARGS(rt, a, "K08 batch W1");
  emu::weights(a->experts.dev, a->experts.bytes);
  SPK_REQUIRE(rt, spk_mxfp4_batch_takes(a), "K08 batch W1: call not eligible for k_expert_batch_mxfp4");
  const SpkStatus s = spk_mxfp4_batch_w1(rt, a);
  memset(rt->expert_next, 0, 4u * SPK_EXPERT_NEXT_BYTES);
  return s;
}

void k08_emu_decode_pair(uint32_t byte, uint32_t* out_fp4_pair, uint32_t* out_code_pair) {
  *out_fp4_pair = fp4_pair(byte & 255u);
  *out_code_pair = code_pair(byte & 255u);
}

void k08_emu_e8m0_bits(uint32_t e, uint32_t* out_k06, uint32_t* out_batch) {
  *out_k06 = __float_as_uint(e8m0_value(e & 255u));
  *out_batch = __float_as_uint(scale_of(e & 255u));
}
}
