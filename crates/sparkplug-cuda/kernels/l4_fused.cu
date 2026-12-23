/* l4_fused.cu — lever L4, the fused entry points of sparkplug_m2.h (ROADMAP.md §5 item 10).
 *
 * Each entry point stands for a run of launchers the step program emits back to back and is,
 * today, that run called from one C function in the same order (src/levers/l4_fusion.rs `expand`
 * is the same list for the CPU oracle):
 *
 *   spk_m2_router_latent      K05 router_topk, K03 latent_down
 *   spk_m2_dsa_select         K11 dsa_append, K03 wq_b, K11 dsa_index_topk
 *   spk_m2_experts_latent_up  K06 (W25) or K08 (MXFP4) with reduction and norm, K03 latent_up
 *
 * The result is the run's by construction and the step makes fewer launcher calls; the device
 * still executes as many kernels, because the kernel bodies live in anonymous namespaces of
 * k03_linear.cu, k05_router.cu, k06_experts.cu and k11_dsa.cu. Merging them into one kernel per
 * run is a change inside those files (docs/M2_STEPGRAPH_NOTES.md §6). Nothing here synchronises,
 * allocates or reads device memory, so the calls capture like the launchers they wrap.
 */
#include "common.cuh"

#include "sparkplug_m2.h"

extern "C" SpkStatus spk_m2_router_latent(SpkRt* rt, const SpkRouterArgs* r, const SpkLinearArgs* l) {
  SPK_ARGS(rt, r, "router_latent");
  SPK_ARGS(rt, l, "router_latent");
  SPK_REQUIRE(rt, r->logits_in == nullptr, "router_latent: the router must compute its gate from x");
  SPK_REQUIRE(rt, l->x == r->x && l->rows == r->rows && l->row_sel == r->row_sel, "router_latent: latent_down must read the router's input rows");
  SPK_TRY(spk_k_router_topk(rt, r));
  return spk_k_linear_decode(rt, l);
}

extern "C" SpkStatus spk_m2_dsa_select(SpkRt* rt, const SpkDsaIndexArgs* a, const SpkLinearArgs* l) {
  SPK_ARGS(rt, a, "dsa_select");
  SPK_ARGS(rt, l, "dsa_select");
  SPK_REQUIRE(rt, a->ops == (uint32_t)(SPK_DSA_APPEND | SPK_DSA_TOPK), "dsa_select: ops must be APPEND | TOPK (%u)", a->ops);
  SPK_REQUIRE(rt, l->x == a->x_ln && l->y == a->q_idx, "dsa_select: wq_b must read x_ln and write q_idx");
  SpkDsaIndexArgs part = *a;
  part.ops = SPK_DSA_APPEND;
  SPK_TRY(spk_k_dsa_index(rt, &part));
  SPK_TRY(spk_k_linear_decode(rt, l));
  part.ops = SPK_DSA_TOPK;
  return spk_k_dsa_index(rt, &part);
}

extern "C" SpkStatus spk_m2_experts_latent_up(SpkRt* rt, const SpkExpertArgs* e, const SpkLinearArgs* l) {
  SPK_ARGS(rt, e, "experts_latent_up");
  SPK_ARGS(rt, l, "experts_latent_up");
  SPK_REQUIRE(rt, (e->flags & 1u) == 0u && e->out != nullptr, "experts_latent_up: the experts must reduce into out");
  SPK_REQUIRE(rt, e->experts.format != SPK_M2_FMT_MXFP4_W2T, "experts_latent_up: the sparse-W2 copy has its own entry point");
  SPK_REQUIRE(rt, l->x == e->out, "experts_latent_up: latent_up must read the reduced experts");
  const bool mxfp4 = e->experts.format == SPK_FMT_MXFP4 || e->experts.format == SPK_FMT_MXFP4_S2;
  SPK_TRY(mxfp4 ? spk_k_mxfp4_moe(rt, e) : spk_k_w25_decode(rt, e));
  return spk_k_linear_decode(rt, l);
}
