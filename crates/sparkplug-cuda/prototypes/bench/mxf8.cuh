/* mxf8.cuh — proto_bench's commands for ../p1_mxf8. Included by bench.cu, inside its namespace, after its helpers. */

/* ---- tiles on the host --------------------------------------------------------------------------- */

constexpr uint32_t kInt4 = SPK_FMT_INT4G32_T16, kMx8 = SPK_FMT_MXFP8_T16;

uint64_t tile_stride(uint32_t fmt, uint32_t k) { return ((uint64_t)(k / 32u) * (fmt == kInt4 ? 296u : 528u) + 127u) / 128u * 128u; }

/* A matrix [n, k] of a tiled format as FP32 (WEIGHT_FORMAT.md §6.2 to §6.4). */
std::vector<float> decode_tiles(uint32_t fmt, const uint8_t* w, uint64_t stride, uint32_t n, uint32_t k) {
  const uint32_t G = k / 32u;
  std::vector<float> out((size_t)n * k);
  for (uint32_t t = 0; t < n / 16u; t++) {
    const uint8_t* tile = w + t * stride;
    for (uint32_t g = 0; g < G; g++)
      for (uint32_t s = 0; s < 2u; s++)
        for (uint32_t l = 0; l < 32u; l++)
          for (uint32_t e = 0; e < 8u; e++) {
            const uint32_t row = p8::tile_row(l, e), col = 32u * g + p8::tile_col(l, s, e);
            float v;
            if (fmt == kInt4) {
              uint32_t word, zp_lo, zp_hi;
              uint16_t sc;
              memcpy(&word, tile + ((2u * g + s) * 32u + l) * 4u, 4);
              memcpy(&sc, tile + (uint64_t)G * 256u + (g * 16u + row) * 2u, 2);
              memcpy(&zp_lo, tile + (uint64_t)G * 288u + g * 8u, 4);
              memcpy(&zp_hi, tile + (uint64_t)G * 288u + g * 8u + 4u, 4);
              const uint32_t zp = ((row < 8u ? zp_lo : zp_hi) >> (4u * (row & 7u))) & 15u;
              v = (float)((int)((word >> (4u * e)) & 15u) - (int)zp) * of_bf16(sc);
            } else {
              v = (float)ldexp((double)p8::e4m3_decode(tile[((2u * g + s) * 32u + l) * 8u + e]), (int)tile[(uint64_t)G * 512u + g * 16u + row] - 127);
            }
            out[(size_t)(16u * t + row) * k + col] = v;
          }
  }
  return out;
}

/* FP32 [n, k] as MXFP8_T16 by the rule of the checkpoint's latent matrices (WEIGHT_FORMAT.md §6.4): per row and
 * 32 columns the least power of two that brings the largest magnitude to 448 or less, codes to nearest. */
std::vector<uint8_t> encode_mxfp8(const std::vector<float>& w, uint32_t n, uint32_t k) {
  const uint32_t G = k / 32u;
  const uint64_t stride = tile_stride(kMx8, k);
  std::vector<uint8_t> out((size_t)(n / 16u) * stride, 0);
  for (uint32_t t = 0; t < n / 16u; t++) {
    uint8_t* tile = out.data() + t * stride;
    for (uint32_t g = 0; g < G; g++) {
      int ex[16];
      for (uint32_t row = 0; row < 16u; row++) {
        float amax = 0;
        for (uint32_t c = 0; c < 32u; c++) amax = std::max(amax, fabsf(w[(size_t)(16u * t + row) * k + 32u * g + c]));
        ex[row] = amax > 0 ? std::min(127, std::max(-126, (int)ceil(log2((double)amax / 448.0)))) : -126;
        tile[(uint64_t)G * 512u + g * 16u + row] = (uint8_t)(ex[row] + 127);
      }
      for (uint32_t s = 0; s < 2u; s++)
        for (uint32_t l = 0; l < 32u; l++)
          for (uint32_t e = 0; e < 8u; e++) {
            const uint32_t row = p8::tile_row(l, e), col = 32u * g + p8::tile_col(l, s, e);
            tile[((2u * g + s) * 32u + l) * 8u + e] = (uint8_t)p8::e4m3_encode((float)ldexp((double)w[(size_t)(16u * t + row) * k + col], -ex[row]));
          }
    }
  }
  return out;
}

/* Random tiles: every code and zero point, scales of a trained matrix's size. Times do not depend on them. */
std::vector<uint8_t> random_tiles(uint32_t fmt, uint32_t n, uint32_t k, uint64_t seed) {
  const uint32_t G = k / 32u;
  const uint64_t stride = tile_stride(fmt, k);
  std::vector<uint8_t> w((size_t)(n / 16u) * stride);
  for (size_t i = 0; i < w.size(); i++) {
    const uint64_t h = mix(i ^ seed), at = i % stride;
    if (fmt == kInt4) {
      w[i] = at < (uint64_t)G * 256u || at >= (uint64_t)G * 288u ? (uint8_t)h : 0;
    } else {
      w[i] = at < (uint64_t)G * 512u ? ((h & 0x7Fu) == 0x7Fu ? 0x3Cu : (uint8_t)h) : at < (uint64_t)G * 528u ? (uint8_t)(113u + h % 4u) : 0;
    }
  }
  if (fmt == kInt4) {
    for (uint32_t t = 0; t < n / 16u; t++)
      for (uint32_t i = 0; i < G * 16u; i++) {
        const uint16_t sc = to_bf16(0.002f + 0.004f * (float)(mix(seed + ((uint64_t)t << 20) + i) % 1000u) / 1000.0f);
        memcpy(w.data() + t * stride + (uint64_t)G * 256u + i * 2u, &sc, 2);
      }
  }
  return w;
}

/* ---- activations ----------------------------------------------------------------------------------- */

/* A standard normal from a counter (Box and Muller). */
float normal(uint64_t i) {
  const double u = ((double)(mix(2u * i) >> 11) + 1.0) / 9007199254740993.0, v = (double)(mix(2u * i + 1u) >> 11) / 9007199254740992.0;
  return (float)(sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v));
}

/* The synthetic activations, BF16 [rows, k]. No hidden state of the model is read.
 *   gauss   independent N(0, 1): what a matrix behind an RMSNorm of unit gains sees
 *   gains   N(0, 1) times a gain per column, log-normal with sigma 0.5: an RMSNorm with learned gains
 *   relu2   (16 tanh(max(g, 0) / 16))^2 of g ~ N(0, 1): half zeros and a long tail, the input of mlp.w2 */
std::vector<uint16_t> activations(const std::string& dist, uint32_t rows, uint32_t k, uint64_t seed) {
  std::vector<uint16_t> x((size_t)rows * k);
  std::vector<float> gain(k, 1.0f);
  if (dist == "gains")
    for (uint32_t c = 0; c < k; c++) gain[c] = expf(0.5f * normal(seed * 7919u + c));
  par_for(rows, [&](uint32_t m) {
    for (uint32_t c = 0; c < k; c++) {
      float g = normal(seed + (uint64_t)m * k + c) * gain[c];
      if (dist == "relu2") {
        const float r = 16.0f * tanhf(std::max(g, 0.0f) / 16.0f);
        g = r * r;
      }
      x[(size_t)m * k + c] = to_bf16(g);
    }
  });
  return x;
}

/* What k_mxf8_quant has to write for x, byte for byte; a row with a NaN or an infinity has its scale only. */
std::vector<uint8_t> quant_host(const std::vector<uint16_t>& x, uint32_t rows, uint32_t k) {
  const size_t stride = p8::act_stride(k);
  std::vector<uint8_t> q(rows * stride, 0);
  for (uint32_t m = 0; m < rows; m++) {
    uint32_t top = 0;
    for (uint32_t c = 0; c < k; c++) top = std::max(top, (uint32_t)x[(size_t)m * k + c] & 0x7FFFu);
    const uint32_t s = p8::act_scale(top), fb = p8::act_unscale_bits(s);
    float f;
    memcpy(&f, &fb, 4);
    q[m * stride + k] = (uint8_t)s;
    if (s == 255u) continue;
    for (uint32_t g = 0; g < k / 32u; g++)
      for (uint32_t i = 0; i < 32u; i++)
        q[m * stride + g * 32u + ((i >> 2) & 3u) * 8u + (i >> 4) * 4u + (i & 3u)] = (uint8_t)p8::e4m3_encode(of_bf16(x[(size_t)m * k + g * 32u + p8::k_col(i)]) * f);
  }
  return q;
}

/* The activations the operands stand for, FP32 [rows, k]. */
std::vector<float> dequant_host(const std::vector<uint8_t>& q, uint32_t rows, uint32_t k) {
  const size_t stride = p8::act_stride(k);
  std::vector<float> x((size_t)rows * k);
  for (uint32_t m = 0; m < rows; m++)
    for (uint32_t g = 0; g < k / 32u; g++)
      for (uint32_t i = 0; i < 32u; i++)
        x[(size_t)m * k + g * 32u + p8::k_col(i)] = (float)ldexp((double)p8::e4m3_decode(q[m * stride + g * 32u + ((i >> 2) & 3u) * 8u + (i >> 4) * 4u + (i & 3u)]), (int)q[m * stride + k] - 127);
  return x;
}

/* y[m][n] = Σ_k w[n][k] · x[m][k] in FP64. */
std::vector<double> product(const std::vector<float>& w, const std::vector<float>& x, uint32_t rows, uint32_t n, uint32_t k) {
  std::vector<double> y((size_t)rows * n);
  par_for(rows, [&](uint32_t m) {
    const float* xr = x.data() + (size_t)m * k;
    for (uint32_t i = 0; i < n; i++) {
      const float* wr = w.data() + (size_t)i * k;
      double s = 0;
      for (uint32_t c = 0; c < k; c++) s += (double)wr[c] * (double)xr[c];
      y[(size_t)m * n + i] = s;
    }
  });
  return y;
}

struct Err {
  double rel, most, peak; /* relative L2, largest absolute difference, largest magnitude of the reference */
};
template <class T>
Err err(const std::vector<T>& got, const std::vector<double>& want) {
  double d = 0, n = 0, most = 0, peak = 0;
  for (size_t i = 0; i < want.size(); i++) {
    const double e = (double)got[i] - want[i];
    d += e * e, n += want[i] * want[i], most = std::max(most, fabs(e)), peak = std::max(peak, fabs(want[i]));
  }
  return {sqrt(d / n), most, peak};
}

/* ---- check ------------------------------------------------------------------------------------------- */

/* One MMA a block, a lane's operands as given: a[4], b[2], scale A, scale B. */
template <uint32_t BA, uint32_t TA, uint32_t BB, uint32_t TB>
__global__ void k_probe8(const uint32_t* in, float* out) {
  const uint32_t* v = in + ((uint64_t)blockIdx.x * 32u + threadIdx.x) * 8u;
  float c[4] = {0, 0, 0, 0};
  const uint32_t a[4] = {v[0], v[1], v[2], v[3]}, b[2] = {v[4], v[5]};
  p8::mma_mxf8_sel<BA, TA, BB, TB>(c, a, b, v[6], v[7]);
  for (uint32_t r = 0; r < 4u; r++) out[((uint64_t)blockIdx.x * 32u + threadIdx.x) * 4u + r] = c[r];
}

__global__ void k_probe_cvt(const float* in, uint16_t* out, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (uint16_t)p8::pack_e4m3(in[2u * i], in[2u * i + 1u]);
}

/* Random operands through the instruction with the selectors {BA, TA}, {BB, TB}: the maps and selectors of mxf8.cuh
 * against the sums they predict. Every scale byte the selectors do not name is another scale. */
template <uint32_t BA, uint32_t TA, uint32_t BB, uint32_t TB>
size_t check8_mma(uint32_t cases) {
  std::vector<uint32_t> in((size_t)cases * 32u * 8u, 0);
  std::vector<double> want((size_t)cases * 128u), size((size_t)cases * 128u);
  auto code = [](uint64_t h) { return (uint32_t)((h & 0x7Fu) == 0x7Fu ? 0x3Cu : h & 255u); };
  for (uint32_t cs = 0; cs < cases; cs++) {
    uint32_t a[16][32], b[32][8], ea[16], eb[8];
    const uint64_t h0 = (uint64_t)cs << 32 ^ (BA * 64u + TA * 16u + BB * 4u + TB);
    for (uint32_t m = 0; m < 16u; m++) {
      ea[m] = 117u + (uint32_t)(mix(h0 + 5000u + m) % 21u);
      for (uint32_t i = 0; i < 32u; i++) a[m][i] = code(mix(h0 + m * 32u + i));
    }
    for (uint32_t n = 0; n < 8u; n++) {
      eb[n] = 117u + (uint32_t)(mix(h0 + 6000u + n) % 21u);
      for (uint32_t i = 0; i < 32u; i++) b[i][n] = code(mix(h0 + 1000u + n * 32u + i));
    }
    for (uint32_t l = 0; l < 32u; l++) {
      uint32_t* v = in.data() + ((size_t)cs * 32u + l) * 8u;
      const uint32_t g = l / 4u, t = l % 4u;
      for (uint32_t r = 0; r < 4u; r++)
        for (uint32_t j = 0; j < 4u; j++) v[r] |= a[g + 8u * (r % 2u)][16u * (r / 2u) + 4u * t + j] << (8u * j);
      for (uint32_t r = 0; r < 2u; r++)
        for (uint32_t j = 0; j < 4u; j++) v[4u + r] |= b[16u * r + 4u * t + j][g] << (8u * j);
      for (uint32_t j = 0; j < 4u; j++) {
        v[6] |= (j == BA && t / 2u == TA ? ea[g + 8u * (t % 2u)] : 90u + (uint32_t)(mix(h0 + 7000u + l * 4u + j) % 20u)) << (8u * j);
        v[7] |= (j == BB && t == TB ? eb[g] : 90u + (uint32_t)(mix(h0 + 8000u + l * 4u + j) % 20u)) << (8u * j);
      }
    }
    for (uint32_t m = 0; m < 16u; m++)
      for (uint32_t n = 0; n < 8u; n++) {
        double s = 0, abs = 0;
        for (uint32_t i = 0; i < 32u; i++) {
          const double p = (double)p8::e4m3_decode(a[m][i]) * (double)p8::e4m3_decode(b[i][n]);
          s += p, abs += fabs(p);
        }
        const double unit = ldexp(1.0, (int)(ea[m] + eb[n]) - 254);
        want[(size_t)cs * 128u + m * 8u + n] = s * unit, size[(size_t)cs * 128u + m * 8u + n] = abs * unit;
      }
  }
  const uint32_t* din = upload(in);
  float* dout = device<float>((uint64_t)cases * 128u * 4u);
  k_probe8<BA, TA, BB, TB><<<cases, 32, 0, rt->stream>>>(din, dout);
  ok(spk_launched(rt, "probe8"));
  const std::vector<float> got = download<float>(dout, (size_t)cases * 128u);
  size_t bad = 0;
  for (uint32_t cs = 0; cs < cases; cs++)
    for (uint32_t l = 0; l < 32u; l++)
      for (uint32_t r = 0; r < 4u; r++) {
        const size_t at = (size_t)cs * 128u + (l / 4u + 8u * (r / 2u)) * 8u + 2u * (l % 4u) + r % 2u;
        bad += !(fabs((double)got[((size_t)cs * 32u + l) * 4u + r] - want[at]) <= 4e-7 * size[at]);
      }
  return bad;
}

/* The conversion of pack_e4m3 against e4m3_encode: every code, every tie between two codes and its neighbours, the
 * ends of the range, and values spread over twelve binades around it. */
size_t check8_cvt() {
  std::vector<float> v;
  for (uint32_t c = 0; c < 127u; c++) {
    const float lo = p8::e4m3_decode(c), hi = c == 126u ? 512.0f : p8::e4m3_decode(c + 1u), mid = 0.5f * (lo + hi);
    for (float x : {lo, mid, nextafterf(mid, 0.0f), nextafterf(mid, 1e9f), nextafterf(lo, 0.0f), nextafterf(lo, 1e9f)}) v.push_back(x), v.push_back(-x);
  }
  for (float x : {0.0f, 448.0f, 449.0f, 1e4f, 1e30f, 1e-10f, 1e-30f}) v.push_back(x), v.push_back(-x);
  for (uint32_t i = 0; i < 100000u; i++) v.push_back((float)ldexp((double)(mix(i) % 2000001u) / 1e6 - 1.0, (int)(mix(i ^ 0xE4ull) % 24u) - 13));
  if (v.size() % 2u) v.push_back(0.0f);
  const float* din = upload(v);
  const uint32_t n = (uint32_t)(v.size() / 2u);
  uint16_t* dout = device<uint16_t>((uint64_t)n * 2u);
  k_probe_cvt<<<(n + 255u) / 256u, 256, 0, rt->stream>>>(din, dout, n);
  ok(spk_launched(rt, "probe cvt"));
  const std::vector<uint16_t> got = download<uint16_t>(dout, n);
  size_t bad = 0;
  for (uint32_t i = 0; i < n; i++) bad += got[i] != (p8::e4m3_encode(v[2u * i]) | (p8::e4m3_encode(v[2u * i + 1u]) << 8));
  return bad;
}

/* k_mxf8_quant against quant_host: rows whose largest value is anywhere from 2^-30 to 2^12, their blocks of 32 columns
 * anywhere below it, some of zeros; a row of zeros, one with an infinity and one with a NaN. */
size_t check8_quant() {
  const uint32_t rows = 96, k = 448;
  std::vector<uint16_t> x((size_t)rows * k);
  for (size_t i = 0; i < x.size(); i++) {
    const uint64_t m = i / k, hr = mix(m ^ 0x70FFull), hb = mix(i / 32u ^ 0xB10Cull);
    const int top = (int)(hr % 43u) - 30, below = m % 3u == 0 ? 0 : (int)(hb % 24u);
    x[i] = hb % 16u == 0 || m == 7u ? 0 : to_bf16((float)ldexp((double)normal(i), top - below));
  }
  x[5u * k + 7u] = 0x7F80u, x[9u * k + 430u] = 0x7FC1u;
  uint8_t* dq = device<uint8_t>(p8::act_bytes(rows, k));
  ok(spk_p1_mxf8_quant(rt, upload(x), rows, k, dq));
  const std::vector<uint8_t> got = download<uint8_t>(dq, p8::act_bytes(rows, k)), want = quant_host(x, rows, k);
  const size_t stride = p8::act_stride(k);
  size_t bad = 0;
  for (size_t i = 0; i < got.size(); i++) bad += (i % stride >= k || want[i / stride * stride + k] != 255u) && got[i] != want[i];
  return bad;
}

/* The GEMM against the sums of its own operands in FP64: a matrix whose last tile group and last lines of scales
 * (and zero points) are not whole, rows that end inside a block and inside a batch. BF16 outputs must be the FP32
 * ones, rounded. INT4 tiles are the stored format, every code against every zero point: no copy is made. */
size_t check8_gemm(uint32_t fmt, uint32_t profile, double* rel) {
  const uint32_t n = 272, k = 448, rows = 205;
  const std::vector<uint8_t> w = random_tiles(fmt, n, k, 0x6E44ull + profile);
  const std::vector<uint16_t> x = activations("gains", rows, k, 77u + profile);
  SpkLinearArgs a = {};
  a.w.dev = upload(w), a.w.bytes = w.size(), a.w.format = fmt, a.w.n = n, a.w.k = k, a.w.stride_bytes = tile_stride(fmt, k);
  a.x = upload(x), a.rows = rows;
  uint8_t* dq = device<uint8_t>(p8::act_bytes(rows, k));
  float* y32 = device<float>((uint64_t)rows * n * 4u);
  uint16_t* y16 = device<uint16_t>((uint64_t)rows * n * 2u);
  ok(spk_p1_mxf8_quant(rt, a.x, rows, k, dq));
  a.y = y32, a.epilogue = SPK_EPI_F32;
  ok(spk_p1_mxf8_linear(rt, &a, dq, profile));
  a.y = y16, a.epilogue = SPK_EPI_NONE;
  ok(spk_p1_mxf8_linear(rt, &a, dq, profile));
  const std::vector<float> got = download<float>(y32, (size_t)rows * n);
  const std::vector<uint16_t> got16 = download<uint16_t>(y16, (size_t)rows * n);
  const std::vector<double> want = product(decode_tiles(fmt, w.data(), a.w.stride_bytes, n, k), dequant_host(download<uint8_t>(dq, p8::act_bytes(rows, k)), rows, k), rows, n, k);
  const Err e = err(got, want);
  *rel = e.rel;
  size_t bad = !(e.rel <= 2e-6) + !(e.most <= 2e-5 * e.peak);
  for (size_t i = 0; i < got.size(); i++) bad += got16[i] != to_bf16(got[i]);
  return bad;
}

size_t check8(const std::function<void(const char*, size_t, bool)>& line) {
  size_t bad = 0;
  auto take = [&](const char* what, size_t n) { line(what, n, true), bad += n; };
  take("mxf8: operand maps and scales, selectors {0,0} {0,0} (the kernel's)", check8_mma<0, 0, 0, 0>(512));
  take("mxf8: selectors {1,1} {2,3}", check8_mma<1, 1, 2, 3>(64));
  take("mxf8: selectors {3,0} {1,2}", check8_mma<3, 0, 1, 2>(64));
  take("mxf8: selectors {2,1} {3,1}", check8_mma<2, 1, 3, 1>(64));
  take("mxf8: FP32 to E4M3, every code and every tie", check8_cvt());
  take("mxf8: activations as operands, against the host", check8_quant());
  static const char* const names[SPK_P8_PROFILES] = {"18 batches, 2 windows of 128", "18 batches, 2 windows of 256", "24 batches, 2 windows of 128", "12 batches, 2 windows of 128"};
  for (uint32_t f = 0; f < 2u; f++)
    for (uint32_t p = 0; p < SPK_P8_PROFILES; p++) {
      double rel = 0;
      const size_t n = check8_gemm(f ? kInt4 : kMx8, p, &rel);
      char what[160];
      snprintf(what, sizeof what, "mxf8: GEMM [272 x 448] over 205 rows, %s, %s: rel %.1e", f ? "INT4G32_T16 as stored" : "MXFP8_T16", names[p], rel);
      take(what, n);
    }
  return bad;
}

/* ---- linear: times ------------------------------------------------------------------------------------ */

struct Shape {
  const char* name;
  uint32_t n, k, fmt; /* the format the artifact stores it in */
  uint32_t count;     /* matrices of the kind in the trunk */
};
constexpr Shape kShapes[] = {
    {"gdp.o_proj", 3072, 1536, kInt4, 32},   {"mlp.w1", 12288, 3072, kInt4, 4},        {"mlp.w2", 3072, 12288, kInt4, 4},        {"dsa.qkv_proj", 4608, 3072, kMx8, 8},
    {"dsa.o_proj", 3072, 4096, kMx8, 8},     {"gdp.wqkv_gate", 18432, 3072, kInt4, 32}, {"moe.shared.w1", 4096, 3072, kInt4, 28}, {"moe.shared.w2", 3072, 4096, kInt4, 28},
    {"moe.latent_down", 768, 3072, kMx8, 28}, {"moe.latent_up", 3072, 768, kMx8, 28},   {"dsa.wq_b", 512, 3072, kMx8, 8},
};

struct LinOpt {
  uint32_t rows = 5960;
  int profile = -1, passes = 7;
  bool warm = false, copy = false;
  std::string shape, dist = "gauss", slice;
};

/* The passes of the things timed take turns, so that what else the machine does (its memory is the host's)
 * falls on all of them alike. Of each: the median, and the fastest pass, which is the nearest to a machine alone.
 *
 * The FP8 GEMM reads the matrix as the artifact stores it: an MXFP8_T16 matrix as it is, an INT4G32_T16 matrix as
 * it is too (its codes less their zero points are the operand, mxf8.cuh). `--copy` times, in the same turns, the
 * other way for an INT4 matrix: an MXFP8_T16 copy of it, which costs its bytes and rounds its weights. */
int cmd_linear(const LinOpt& o) {
  spin(0.5);
  printf("%u rows, activations %s; ms, median (fastest) of %d passes in turns, each from %s; T = 1e12 multiply-adds a second (TFLOP/s is twice that)\n", o.rows, o.dist.c_str(), o.passes,
         o.warm ? "the state the pass before left" : "an L2 that holds none of its data");
  printf("x K04: the median over the turns of K04's time by that of quant + gemm of the same turn (lowest and highest turn behind it). tensor: BF16 instructions a ns and SM, before and after the row (0.62 at 2,490 MHz)\n");
  printf("%-14s %-9s | %-21s %5s | %-15s | %-21s %5s | %-21s | %-18s | %-23s | %s\n", "matrix", "cut", "K04 ms", "T", "quant ms", "gemm ms", "T", "quant + gemm ms", "x K04 (low-high)", "MXFP8 copy: ms, x K04", "tensor");
  static const char* const cuts[SPK_P8_CUTS] = {"18/128x2", "18/256x2", "24/128x2", "12/128x2", "diag:noW", "diag:noX", "diag:none"};
  for (const Shape& s : kShapes) {
    if (!o.shape.empty() && o.shape != s.name) continue;
    const double mac = (double)o.rows * s.n * s.k / 1e12;
    const std::vector<uint16_t> x = activations(o.dist, o.rows, s.k, 1u);
    SpkLinearArgs a = {};
    a.x = upload(x), a.rows = o.rows, a.epilogue = SPK_EPI_NONE, a.clamp = 16.0f;
    a.y = device((uint64_t)o.rows * s.n * 2u);
    a.w.n = s.n, a.w.k = s.k;
    {
      const std::vector<uint8_t> w = random_tiles(s.fmt, s.n, s.k, 3u);
      a.w.dev = upload(w), a.w.bytes = w.size(), a.w.format = s.fmt, a.w.stride_bytes = tile_stride(s.fmt, s.k);
    }
    const bool copy = o.copy && s.fmt == kInt4;
    SpkLinearArgs b = a; /* the MXFP8_T16 copy of an INT4 matrix that Stage 1 timed */
    if (copy) {
      const std::vector<uint8_t> w = random_tiles(kMx8, s.n, s.k, 4u);
      b.w.dev = upload(w), b.w.bytes = w.size(), b.w.format = kMx8, b.w.stride_bytes = tile_stride(kMx8, s.k);
    }
    void* q = device(p8::act_bytes(o.rows, s.k));
    for (uint32_t p = 0; p < SPK_P8_CUTS; p++) {
      if (o.profile >= 0 ? o.profile != (int)p : p >= SPK_P8_PROFILES) continue;
      std::vector<double> t[5], gain, gain_copy;
      spin(0.05);
      const double before = tensor_now();
      for (int i = 0; i <= o.passes; i++) {
        double v[5] = {once(o.warm, [&] { ok(spk_k_linear_prefill(rt, &a)); }), once(o.warm, [&] { ok(spk_p1_mxf8_quant(rt, a.x, o.rows, s.k, q)); }),
                       once(o.warm, [&] { ok(spk_p1_mxf8_linear(rt, &a, q, p)); }), once(o.warm, [&] {
                         ok(spk_p1_mxf8_quant(rt, a.x, o.rows, s.k, q));
                         ok(spk_p1_mxf8_linear(rt, &a, q, p));
                       }),
                       0.0};
        if (copy)
          v[4] = once(o.warm, [&] {
            ok(spk_p1_mxf8_quant(rt, a.x, o.rows, s.k, q));
            ok(spk_p1_mxf8_linear(rt, &b, q, p));
          });
        for (int j = 0; j < 5 && i; j++) t[j].push_back(v[j]);
        if (i) gain.push_back(v[0] / v[3]);
        if (i && copy) gain_copy.push_back(v[0] / v[4]);
      }
      const double after = tensor_now();
      double med[5], fast[5];
      for (int j = 0; j < 5; j++) med[j] = median(t[j]), fast[j] = fastest;
      const double g = median(gain), glo = fastest, ghi = slowest;
      char other[64] = "-";
      if (copy) snprintf(other, sizeof other, "%7.3f (%7.3f) %5.2f", med[4], fast[4], median(gain_copy));
      printf("%-14s %-9s | %7.3f (%7.3f) %-4s %5.1f | %6.3f (%6.3f) | %7.3f (%7.3f) %5.1f | %7.3f (%7.3f) | %5.2f (%4.2f-%4.2f) | %-23s | %.2f %.2f\n", s.name, cuts[p], med[0], fast[0],
             s.fmt == kInt4 ? "int4" : "mx8", mac / med[0] * 1e3, med[1], fast[1], med[2], fast[2], mac / med[2] * 1e3, med[3], fast[3], g, glo, ghi, other, before, after);
      fflush(stdout);
    }
    release();
  }
  return 0;
}

/* ---- linear: errors on a slice of the artifact ------------------------------------------------------- */

struct Slice {
  char magic[8];
  uint32_t format, n, k, count; /* count tiles of 16 rows, or count expert records of [n, k] */
  uint64_t stride, sub[4], bytes;
  char name[56];
};
static_assert(sizeof(Slice) == 128, "the header of splug_slice.py");

std::vector<uint8_t> read_slice(const std::string& path, Slice* h) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f || fread(h, sizeof *h, 1, f) != 1 || memcmp(h->magic, "SPKSLICE", 8) != 0) fprintf(stderr, "%s: not a slice of splug_slice.py\n", path.c_str()), exit(2);
  std::vector<uint8_t> data(h->bytes);
  if (fread(data.data(), 1, data.size(), f) != data.size()) fprintf(stderr, "%s: short\n", path.c_str()), exit(2);
  fclose(f);
  h->name[sizeof h->name - 1] = 0;
  return data;
}

/* The first tiles of a stored matrix, real weights, over synthetic activations: K04 and the FP8 path against the
 * product of the stored weights and the BF16 activations in FP64. The FP8 path reads the stored tiles. For an INT4
 * matrix that is exact in the weights; the MXFP8 copy of it that Stage 1 measured is the second path. */
int cmd_accuracy(const LinOpt& o) {
  Slice h;
  const std::vector<uint8_t> stored = read_slice(o.slice, &h);
  if (h.format != kInt4 && h.format != kMx8) return fprintf(stderr, "%s: format %u is not a tiled matrix\n", o.slice.c_str(), h.format), 2;
  const uint32_t n = h.n, k = h.k, rows = o.rows, profile = o.profile < 0 ? 0u : (uint32_t)o.profile;
  const bool i4 = h.format == kInt4;
  const std::vector<float> w = decode_tiles(h.format, stored.data(), h.stride, n, k);
  const std::vector<uint16_t> x = activations(o.dist, rows, k, 11u);
  const std::vector<float> xf = widen(x);

  SpkLinearArgs a = {};
  a.w.dev = upload(stored), a.w.bytes = stored.size(), a.w.format = h.format, a.w.n = n, a.w.k = k, a.w.stride_bytes = h.stride;
  a.x = upload(x), a.rows = rows, a.epilogue = SPK_EPI_F32, a.clamp = 16.0f;
  a.y = device((uint64_t)rows * n * 4u);
  ok(spk_k_linear_prefill(rt, &a));
  const std::vector<float> y04 = download<float>(a.y, (size_t)rows * n);
  uint8_t* dq = device<uint8_t>(p8::act_bytes(rows, k));
  ok(spk_p1_mxf8_quant(rt, a.x, rows, k, dq));
  ok(spk_p1_mxf8_linear(rt, &a, dq, profile));
  const std::vector<float> y8 = download<float>(a.y, (size_t)rows * n);
  const std::vector<float> xq = dequant_host(download<uint8_t>(dq, p8::act_bytes(rows, k)), rows, k);

  const std::vector<double> ref = product(w, xf, rows, n, k);
  double xd = 0, xn = 0;
  for (size_t i = 0; i < xf.size(); i++) xd += ((double)xq[i] - xf[i]) * ((double)xq[i] - xf[i]), xn += (double)xf[i] * xf[i];
  const Err e04 = err(y04, ref), e8 = err(y8, ref), em = err(y8, product(w, xq, rows, n, k));
  printf("%s: its first %u rows, K = %u, stored as %s; %u rows of activations, %s; the largest |y| is %.4g\n", h.name, n, k, i4 ? "INT4G32_T16" : "MXFP8_T16", rows, o.dist.c_str(), e04.peak);
  printf("  %-76s %10s %12s\n", "against stored weights times BF16 activations in FP64", "rel L2", "max abs");
  printf("  %-76s %10.2e %12.3e\n", "K04 on the stored bytes", e04.rel, e04.most);
  printf("  %-76s %10.2e %12.3e\n", i4 ? "FP8 path, no copy: the stored codes less zero points, activations to E4M3" : "FP8 path: the stored weights, activations to E4M3", e8.rel, e8.most);
  printf("  %-76s %10.2e %12.3e\n", "  the kernel against the FP64 product of its own operands", em.rel, em.most);
  printf("  operands: weights off by 0 (the stored matrix), activations by %.2e (relative L2)\n", sqrt(xd / xn));
  if (i4) {
    const std::vector<uint8_t> w8 = encode_mxfp8(w, n, k);
    const uint64_t stride8 = tile_stride(kMx8, k);
    const std::vector<float> wq = decode_tiles(kMx8, w8.data(), stride8, n, k);
    SpkLinearArgs b = a;
    b.w.dev = upload(w8), b.w.bytes = w8.size(), b.w.format = kMx8, b.w.stride_bytes = stride8;
    ok(spk_p1_mxf8_linear(rt, &b, dq, profile));
    const std::vector<float> yc = download<float>(b.y, (size_t)rows * n);
    double wd = 0, wn = 0;
    for (size_t i = 0; i < w.size(); i++) wd += ((double)wq[i] - w[i]) * ((double)wq[i] - w[i]), wn += (double)w[i] * w[i];
    const Err ec = err(yc, ref), ew = err(product(wq, xf, rows, n, k), ref);
    printf("  %-76s %10.2e %12.3e\n", "FP8 path with an MXFP8 copy (Stage 1): weights requantised, activations to E4M3", ec.rel, ec.most);
    printf("  %-76s %10.2e %12.3e\n", "  of which the copy's weights alone (FP64, BF16 activations)", ew.rel, ew.most);
    printf("  operands of the copy: weights off by %.2e (relative L2)\n", sqrt(wd / wn));
  }
  return 0;
}
