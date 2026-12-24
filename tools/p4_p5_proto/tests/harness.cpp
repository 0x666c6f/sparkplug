#include "harness.h"

#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

/* rt.cpp's two functions the launchers call. */
SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) {
  if (rt) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(rt->err, sizeof rt->err, fmt, ap);
    va_end(ap);
  }
  return st;
}
SpkStatus spk_launched(SpkRt*, const char*) { return SPK_OK; }
/* k08_columns.cu's one, which no tree has: k06_experts.cu calls it for experts whose W2 is stored by column. */
SpkStatus spk_columns_w2(SpkRt* rt, const SpkExpertArgs*, bool, bool) { return spk_fail(rt, SPK_E_UNSUPPORTED, "no kernels for W2 by column here"); }
/* k08_batch.cu's, which no tree has either: a step's W1 stays with k_expert_line. */
bool spk_mxfp4_batch_takes(const SpkExpertArgs*) { return false; }
SpkStatus spk_mxfp4_batch_w1(SpkRt* rt, const SpkExpertArgs*) { return spk_fail(rt, SPK_E_UNSUPPORTED, "no k08_batch.cu here"); }

void ok(const char* fmt, ...) {
  char line[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(line, sizeof line, fmt, ap);
  va_end(ap);
  printf("ok  %s\n", line);
  fflush(stdout);
}

std::vector<bool> options(int argc, char** argv, const std::vector<const char*>& known) {
  std::vector<bool> has(known.size());
  for (int i = 1; i < argc; i++) {
    const auto at = std::find_if(known.begin(), known.end(), [&](const char* k) { return strcmp(k, argv[i]) == 0; });
    CHECK(at != known.end(), "what is `%s`?", argv[i]);
    has[(size_t)(at - known.begin())] = true;
  }
  return has;
}

/* With SIGCHLD ignored, which a process inherits, wait() knows of no child and of no failure. */
static void hear_of_children() { CHECK(signal(SIGCHLD, SIG_DFL) != SIG_ERR, "signal: %s", strerror(errno)); }

End end_of(const std::function<void()>& body) {
  int out[2];
  hear_of_children();
  CHECK(pipe(out) == 0, "pipe: %s", strerror(errno));
  fflush(stdout);
  const pid_t child = fork();
  CHECK(child >= 0, "fork: %s", strerror(errno));
  if (child == 0) {
    if (dup2(out[1], 1) < 0 || dup2(out[1], 2) < 0) _exit(126);
    close(out[0]), close(out[1]);
    body();
    fflush(stdout);
    _exit(0);
  }
  close(out[1]);
  End end = {0, ""};
  char part[512];
  for (ssize_t n; (n = read(out[0], part, sizeof part)) > 0;) end.said.append(part, (size_t)n);
  close(out[0]);
  CHECK(waitpid(child, &end.status, 0) == child, "waitpid: %s", strerror(errno));
  return end;
}

void parallel(const std::vector<std::function<void()>>& parts) {
  hear_of_children();
  const char* const jobs = getenv("P4P5_JOBS");
  size_t room = jobs ? (size_t)max(atoi(jobs), 1) : 4, next = 0, running = 0;
  bool failed = false;
  fflush(stdout);
  while (next < parts.size() || running) {
    if (next < parts.size() && running < room) {
      const pid_t child = fork();
      CHECK(child >= 0, "fork: %s", strerror(errno));
      if (child == 0) {
        const rlimit cpu = {600, 610}; /* SIGXCPU, which says what it is, and SIGKILL behind it */
        setrlimit(RLIMIT_CPU, &cpu);
        parts[next]();
        fflush(stdout);
        _exit(0);
      }
      next++, running++;
    } else {
      int status = 0;
      CHECK(wait(&status) > 0, "wait: %s", strerror(errno));
      if (WIFSIGNALED(status)) printf("FAILED: a part ended with signal %d (%s)\n", WTERMSIG(status), strsignal(WTERMSIG(status)));
      fflush(stdout); /* or the parts to come would say it again */
      failed = failed || !WIFEXITED(status) || WEXITSTATUS(status) != 0;
      running--;
    }
  }
  if (failed) exit(1);
}

void run(Runtime& rt, Launcher launch, Call& c, const char* what) {
  const SpkStatus st = launch(&rt.rt, &c.args);
  CHECK(st == SPK_OK, "%s: status %d, %s", what, (int)st, rt.rt.err);
  /* W2 sets W1's queue back; its own is left to the next call's W1. The other lane's two are not touched. The
   * ring's state is zero between calls. */
  for (size_t i = 0; i < rt.next.bytes(); i++) CHECK(i / SPK_EXPERT_NEXT_BYTES == 1 || rt.next.as()[i] == 0, "%s left byte %zu of the queues at another value than zero", what, i);
  /* Two calls that write nothing would agree. The garbage of `scribble` is -6,304 as BF16; a normed row has nothing near
   * it. Smaller experts have shorter rows, and the buffer has room behind them. */
  const uint16_t* const out = c.out.as<uint16_t>();
  const size_t n = (size_t)c.rows * c.args.experts.k, room = c.out.bytes() / 2;
  CHECK(n <= room, "%s: %u rows of %u numbers, and out has %zu", what, c.rows, c.args.experts.k, room);
  const size_t left = (size_t)std::count(out, out + n, 0xC5C5), behind = room - n - (size_t)std::count(out + n, out + room, 0xC5C5);
  CHECK(left == 0 && behind == 0, "%s left %zu of its %zu numbers of out as they were, and wrote %zu behind them", what, left, n, behind);
}

void refused(Runtime& rt, Launcher launch, Call& c, const char* what, const char* why) {
  c.scribble();
  const SpkStatus s = launch(&rt.rt, &c.args);
  CHECK(s != SPK_OK, "%s: taken, with room in h for %u of %u rows", what, c.args.chunk_rows, c.args.rows);
  CHECK(strstr(rt.rt.err, why), "%s: refused for another reason than \"%s\": %s", what, why, rt.rt.err);
  for (const Memory* m : {&c.h, &c.y, &c.out})
    for (size_t i = 0; i < m->bytes(); i++) CHECK(m->as()[i] == 0xC5, "%s: refused after something was written", what);
}

bool same(const Memory& a, const Memory& b, size_t bytes, const char* what) {
  if (memcmp(a.as(), b.as(), bytes) == 0) return true;
  size_t n = 0, first = bytes;
  for (size_t i = bytes; i-- > 0;)
    if (a.as()[i] != b.as()[i]) n++, first = i;
  printf("    %s: %zu of %zu bytes differ, the first at %zu\n", what, n, bytes, first);
  return false;
}

Groups::Groups(std::vector<Route> r, uint32_t n_exp, uint32_t rows_, uint32_t k)
    : routes(std::move(r)), rows(rows_), top_k(k), n_experts(n_exp), mem(4ull * (1 + 2ull * (n_exp + (rows_ * k + 15) / 16) + 3ull * (n_exp * 32 + rows_ * k))) {
  std::sort(routes.begin(), routes.end(), [](const Route& a, const Route& b) { return std::tie(a.expert, a.token, a.slot) < std::tie(b.expert, b.token, b.slot); });
  const uint32_t limit = n_experts + (rows * top_k + 15) / 16, slots = n_experts * 32 + rows * top_k;
  int32_t* const rec = mem.as<int32_t>();
  int32_t *expert = rec + 1, *count = expert + limit, *token = count + limit, *slot = token + slots;
  float* const weight = (float*)(slot + slots);
  for (size_t i = 0; i < routes.size(); i++) {
    if (i == 0 || routes[i].expert != routes[i - 1].expert) {
      expert[groups] = (int32_t)routes[i].expert;
      count[groups++] = 0;
    }
    most = max(most, (uint32_t)++count[groups - 1]);
    token[i] = (int32_t)routes[i].token, slot[i] = (int32_t)routes[i].slot, weight[i] = routes[i].weight;
  }
  rec[0] = (int32_t)groups;
}

void Groups::too_many() const {
  const uint32_t limit = n_experts + (rows * top_k + 15) / 16, slots = n_experts * 32 + rows * top_k, n = (uint32_t)routes.size();
  int32_t* const rec = mem.as<int32_t>();
  int32_t *expert = rec + 1, *count = expert + limit, *token = count + limit, *slot = token + slots;
  rec[0] = INT32_MAX;
  expert[groups] = 0, count[groups] = -1;
  token[n] = 0, slot[n] = 0, ((float*)(slot + slots))[n] = 0.5f;
}

std::vector<Route> random_routes(Rng& rng, uint32_t rows, uint32_t top_k, uint32_t pool, uint32_t least, uint32_t most, bool scattered) {
  CHECK(least <= most && min(most, pool) <= top_k, "%u to %u of %u experts for %u slots", least, most, pool, top_k);
  std::vector<Route> r;
  for (uint32_t t = 0; t < rows; t++) {
    const uint32_t n = min(least + rng.below(most - least + 1), pool);
    std::vector<uint32_t> experts, slots(top_k);
    while (experts.size() < n) {
      const uint32_t e = rng.below(pool);
      if (std::find(experts.begin(), experts.end(), e) == experts.end()) experts.push_back(e);
    }
    for (uint32_t s = 0; s < top_k; s++) slots[s] = s;
    if (scattered)
      for (uint32_t s = top_k; s > 1; s--) std::swap(slots[s - 1], slots[rng.below(s)]);
    for (uint32_t i = 0; i < n; i++) r.push_back({t, experts[i], slots[i], 0.02f + 0.3f * (float)rng.unit()});
  }
  return r;
}

void add_strays(std::vector<Route>& routes, uint32_t rows, uint32_t top_k, uint32_t n_experts) {
  for (const Route& r : routes) CHECK(r.expert < n_experts - 3, "expert %u of %u has a route", r.expert, n_experts);
  routes.insert(routes.end(), {{rows, 0, 0, 0.5f}, {0xFFFFFFF0u, 1, 1, 0.5f}, {0, 2, top_k, 0.5f}, {0, n_experts, top_k - 1, 0.5f}, {rows - 1, 0xFFFFFFFFu, 0, 0.5f}});
}

static uint16_t f16(float v) { return emu::bits<uint16_t>((half)v); }

void random_exponents(Rng& rng, uint8_t* row, uint32_t groups, const Spread& s) {
  uint32_t lo = 116 + rng.below(6), span = rng.below(4);
  if (rng.unit() < s.far) span = 4 + rng.below(5);
  if (s.odd && rng.unit() < 0.2) {
    const uint32_t kind = rng.below(6);
    lo = kind == 0 ? 255 : kind == 1 ? 252 : kind == 2 ? 0 : kind == 3 ? 254 : kind == 4 ? 251 : 0;
    span = kind == 0 ? 0 : kind == 1 ? 3 : kind == 2 ? 3 : kind == 3 ? 1 : kind == 4 ? 4 : 255;
  }
  for (uint32_t g = 0; g < groups; g++) row[g] = (uint8_t)(lo + rng.below(span + 1));
  row[rng.below(groups)] = (uint8_t)lo; /* the span is what was asked for */
  const uint32_t at = rng.below(groups);
  if (span) row[(row[at] == lo ? at + 1 : at) % groups] = (uint8_t)(lo + span);
}

Experts::Experts(Format f, uint32_t n_, Rng& rng, Spread spread) : format(f), n(n_), mem(n_ * kRecord[f]) {
  for (uint64_t i = 0; i < mem.bytes() / 8; i++) mem.as<uint64_t>()[i] = rng.next();
  for (uint32_t e = 0; e < n; e++)
    for (int m = 1; m <= 2; m++) {
      const uint32_t rows = m == 1 ? kMid : kLat, cols = m == 1 ? kLat : kMid;
      if (f == MXFP4) {
        for (uint32_t r = 0; r < rows; r++) random_exponents(rng, scales(e, m) + r * (cols / 32), cols / 32, spread);
      } else {
        for (uint32_t i = 0; i < rows * (cols / 64); i++) ((uint16_t*)scales(e, m))[i] = f16((0.01f + 0.06f * (float)rng.unit()) * (rng.below(2) ? 1.0f : -1.0f));
      }
    }
}
uint8_t* Experts::scales(uint32_t e, int matrix) const {
  const uint64_t codes = (uint64_t)kMid * kLat / (format == W25 ? 4 : 2), s = kRecord[format] / 2 - codes;
  return mem.as() + e * kRecord[format] + (matrix == 1 ? codes : 2 * codes + s);
}
SpkWeight Experts::weight() const {
  SpkWeight w;
  memset(&w, 0, sizeof w);
  w.dev = mem.as();
  w.bytes = mem.bytes();
  w.format = format == W25 ? SPK_FMT_W25Q2 : SPK_FMT_MXFP4;
  w.n = kMid, w.k = kLat;
  w.stride_bytes = kRecord[format];
  w.aux = format == W25 ? kSignMask : 0;
  return w;
}

Call::Call(const Experts& e, const Groups& g, Rng& rng, bool wide)
    : rows(g.rows), top_k(g.top_k), a(rows * kLat * 2ull), h(rows * top_k * kMid * 2ull), y(rows * top_k * kLat * 4ull), out(rows * kLat * 2ull), norm(kLat * 2ull) {
  for (uint32_t i = 0; i < rows * kLat; i++) {
    const float v = 4.0f * (float)rng.unit() - 2.0f;
    a.as<uint16_t>()[i] = f16(wide ? v * exp2f(2.0f - (float)rng.below(18)) : v);
  }
  for (uint32_t i = 0; i < kLat; i++) norm.as<uint16_t>()[i] = (uint16_t)(emu::bits<uint32_t>(0.8f + (float)(i % 7) * 0.05f) >> 16);
  memset(&args, 0, sizeof args);
  args.experts = e.weight();
  args.a = a.as(), args.groups = g.mem.as(), args.h = h.as(), args.y = y.as(), args.out = out.as(), args.latent_norm_weight = norm.as();
  args.eps = 1e-5f, args.clamp = 16.0f, args.rows = rows, args.chunk_rows = rows, args.top_k = top_k;
}
Call::Call(const Call& o) : rows(o.rows), top_k(o.top_k), a(o.a.bytes()), h(o.h.bytes()), y(o.y.bytes()), out(o.out.bytes()), norm(o.norm.bytes()), args(o.args) {
  memcpy(a.as(), o.a.as(), a.bytes());
  memcpy(norm.as(), o.norm.as(), norm.bytes());
  args.a = a.as(), args.h = h.as(), args.y = y.as(), args.out = out.as(), args.latent_norm_weight = norm.as();
}

/* ---- the definition: sparkplug-core/src/reference/k06.rs ------------------------------------------ */

static std::vector<float> matrix(const Experts& x, uint32_t e, int m) {
  const uint32_t rows = m == 1 ? kMid : kLat, cols = m == 1 ? kLat : kMid;
  const uint8_t* const codes = x.mem.as() + e * kRecord[x.format] + (m == 1 ? 0 : kRecord[x.format] / 2);
  std::vector<float> w((size_t)rows * cols);
  /* WEIGHT_FORMAT.md §6.5 and §6.3. */
  static const float w25[4] = {-1.5107422f, -0.45288086f, 0.45288086f, 1.5107422f};
  static const float fp4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  for (uint32_t r = 0; r < rows; r++)
    for (uint32_t c = 0; c < cols; c++) {
      const uint64_t at = (uint64_t)r * cols + c;
      if (x.format == W25) {
        /* A word: bytes of columns 0 2 4 6, 1 3 5 7, 8 10 12 14, 9 11 13 15. */
        const uint32_t word = ((const uint32_t*)codes)[at / 16], i = c % 16, byte = i / 8 * 2 + i % 2;
        w[at] = w25[(word >> (8 * byte + i % 8 / 2 * 2)) & 3] * __half2float(__ushort_as_half(((const uint16_t*)x.scales(e, m))[at / 64]));
      } else {
        const uint32_t s = x.scales(e, m)[at / 32];
        w[at] = fp4[(codes[at / 2] >> (4 * (c % 2))) & 15] * (s == 255 ? NAN : exp2f((float)s - 127.0f));
      }
    }
  return w;
}

void reference(const Experts& e, const Groups& g, const Call& c, std::vector<float>& y, std::vector<float>& out) {
  y.assign((size_t)c.rows * c.top_k * kLat, 0.0f);
  out.assign((size_t)c.rows * kLat, 0.0f);
  std::vector<float> w1, w2, h(kMid);
  uint32_t have = ~0u;
  for (size_t i = 0; i < g.routes.size(); i++) {
    const Route& r = g.routes[i];
    if (r.expert != have) w1 = matrix(e, have = r.expert, 1), w2 = matrix(e, r.expert, 2);
    const uint16_t* const x = c.a.as<uint16_t>() + r.token * kLat;
    for (uint32_t n = 0; n < kMid; n++) {
      float s = 0;
      for (uint32_t k = 0; k < kLat; k++) s += w1[(size_t)n * kLat + k] * __half2float(__ushort_as_half(x[k]));
      const float v = fmaxf(16.0f * tanhf(s / 16.0f), 0.0f);
      h[n] = v * v * 0.25f;
    }
    if (e.format == W25)
      for (uint32_t b = 0; b < kMid; b += 64) {
        float t[64];
        for (uint32_t o = 0; o < 64; o++) {
          t[o] = 0;
          for (uint32_t k = 0; k < 64; k++) t[o] += ((kSignMask >> k & 1) ^ (__popc(k & o) & 1)) ? -h[b + k] : h[b + k];
        }
        for (uint32_t o = 0; o < 64; o++) h[b + o] = t[o] * 0.125f;
      }
    float* const to = &y[(size_t)g.slot_of(i) * kLat];
    for (uint32_t n = 0; n < kLat; n++) {
      float s = 0;
      for (uint32_t k = 0; k < kMid; k++) s += w2[(size_t)n * kMid + k] * (float)(half)h[k];
      to[n] = s * r.weight * 4.0f;
    }
  }
  for (uint32_t t = 0; t < c.rows; t++) {
    double sq = 0;
    for (uint32_t n = 0; n < kLat; n++) {
      float s = 0;
      for (uint32_t k = 0; k < c.top_k; k++) s += y[((size_t)t * c.top_k + k) * kLat + n];
      out[t * kLat + n] = s;
      sq += (double)s * s;
    }
    for (uint32_t n = 0; n < kLat; n++) out[t * kLat + n] *= (float)(1.0 / sqrt(sq / kLat + c.args.eps)) * emu::bits<float>((uint32_t)c.norm.as<uint16_t>()[n] << 16);
  }
}

std::vector<float> values(const Memory& bf16, size_t n) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; i++) v[i] = emu::bits<float>((uint32_t)bf16.as<uint16_t>()[i] << 16);
  return v;
}

double kl_of_outputs(const Memory& p, const Memory& q, uint32_t rows) {
  constexpr uint32_t V = 512;
  static std::vector<float> head;
  if (head.empty()) {
    Rng rng(99);
    head.resize((size_t)V * kLat);
    for (float& v : head) v = (float)(rng.unit() + rng.unit() + rng.unit() - 1.5) * 0.1f;
  }
  double kl = 0;
  for (uint32_t t = 0; t < rows; t++) {
    double dist[2][V];
    for (int s = 0; s < 2; s++) {
      const uint16_t* const x = (s ? q : p).as<uint16_t>() + t * kLat;
      double most = -INFINITY, z = 0;
      for (uint32_t v = 0; v < V; v++) {
        double l = 0;
        for (uint32_t k = 0; k < kLat; k++) l += (double)head[(size_t)v * kLat + k] * emu::bits<float>((uint32_t)x[k] << 16);
        dist[s][v] = l, most = max(most, l);
      }
      for (double& l : dist[s]) z += l = exp(l - most);
      for (double& l : dist[s]) l /= z;
    }
    for (uint32_t v = 0; v < V; v++) kl += dist[0][v] * log(dist[0][v] / dist[1][v]);
  }
  return kl / rows;
}
