/* groups.cuh — routes grouped by expert and padded to the tile width of the GEMM.
 *
 * PROTOTYPE, not part of the build. See ../README.md.
 *
 * K05 writes a Groups record whose routes are packed: group i's entries start where those of group
 * i − 1 end, so a kernel needs a prefix sum over the counts before it can find any of them, and an
 * expert's routes are not cut to a tile. Here every group has W lanes (16, or 32 for a tile of two
 * warps of columns) and group g owns lanes W·g … W·g + W − 1:
 *
 *   expert[g]            an expert with c routes has ceil(c / W) consecutive groups
 *   count[g]             its live lanes, 1 … W; they come first
 *   token, slot, weight  of lane W·g + l; −1, −1, 0 in a dead lane
 *
 * Experts keep their order (increasing id) and routes theirs (token, slot). It is the group_tokens /
 * group_experts / group_limits layout of NVIDIA's MoE kernel (cuda-rust, nvfp4_moe.rs, Apache-2.0) in
 * the arrays of a Groups record. Its fourth table, expanded_to_permuted, is not needed: a lane
 * stores its results at token · top_k + slot, where the slot reduction reads them.
 *
 * A record's capacity already allows for it (geometry::GroupsLayout, spk_groups_view): with E experts
 * and R = rows · top_k routes there are at most E + R / W groups <= limit = E + ceil(R / 16), and
 * W · (E + R / W) <= slots = 32 E + R lanes, for W <= 32. */
#ifndef SPARKPLUG_P1_GROUPS_CUH
#define SPARKPLUG_P1_GROUPS_CUH

#include "mxf4.cuh"

namespace p1 {

/* What precedes input group i: pre[2i] padded groups, pre[2i + 1] entries. `size` + 1 pairs. A count
 * is taken as zero when negative, and cut where the record's arrays end. Returns the padded groups. */
P1_HD uint32_t pad_prefix(const int32_t* count, uint32_t size, uint32_t slots, uint32_t w, uint32_t* pre) {
  uint32_t groups = 0, entries = 0;
  for (uint32_t i = 0; i < size; i++) {
    pre[2u * i] = groups;
    pre[2u * i + 1u] = entries;
    uint32_t c = count[i] > 0 ? (uint32_t)count[i] : 0u;
    if (c > slots - entries) c = slots - entries;
    groups += (c + w - 1u) / w;
    entries += c;
  }
  pre[2u * size] = groups;
  pre[2u * size + 1u] = entries;
  return groups;
}

struct PadLane {
  uint32_t from;  /* the input group */
  uint32_t entry; /* the lane's entry in the packed arrays, if live */
  uint32_t count; /* live lanes of the padded group */
  bool live;
};

/* Lane l of padded group g < pre[2 · size]. */
P1_HD PadLane pad_lane(const uint32_t* pre, uint32_t size, uint32_t w, uint32_t g, uint32_t l) {
  uint32_t lo = 0, hi = size; /* pre[2·lo] <= g < pre[2·hi] */
  while (hi - lo > 1u) {
    const uint32_t mid = (lo + hi) / 2u;
    if (pre[2u * mid] <= g) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const uint32_t first = (g - pre[2u * lo]) * w, routes = pre[2u * lo + 3u] - pre[2u * lo + 1u];
  PadLane r;
  r.from = lo;
  r.entry = pre[2u * lo + 1u] + first + l;
  r.count = routes - first < w ? routes - first : w;
  r.live = l < r.count;
  return r;
}

}  // namespace p1

#endif
