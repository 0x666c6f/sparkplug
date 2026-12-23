/* p4_order — the protocol of kernels/k07_ring.cu on a machine with weak memory.
 *
 * The emulator runs one thread at a time over one memory: a missing fence changes nothing there, and a test on the
 * device cannot be trusted to show it either (docs/M2_NOTES.md §14). This program goes through *every* order in which
 * the blocks of a small ring can run on a machine that is worse than the device:
 *
 *   - a thread's writes, and its adds whose result nobody takes, reach memory whenever they like and in any order
 *     (two to one address in theirs);
 *   - a read gives any value the cell has had since the thread's last fence, as a line left in the L1 would; to a
 *     block that comes in late, any value it ever had;
 *   - only some of the grid's blocks are resident, and the next one comes in when one has left.
 *
 * A fence lets all of a thread's writes out and forgets the past values. Two threads stand for a block: thread 0, which
 * counts, and one of the others. Every W1 item writes a cell of h with each of them, every W2 item reads all cells of
 * its chunk with each and then writes y.
 *
 * It fails when a W2 item can read anything but its chunk, when a sum in y is overwritten, when the counters are not
 * zero at the end, and when no block can go on.
 *
 *   p4_order [--quick] [announce=all|zero|none] [await=0|1] [exit=0|1] [w1=0|1] [w2=0|1] [marks=0|1] [early=0|1]
 *
 * The options say which fences and waits there are. proto.py reads them out of the kernel's text, and refuses a kernel
 * without the fence between the last sign-out and the zeros. That one has no option: here a sign-out reaches memory at
 * once, so nothing would come of its absence, while PTX orders the other blocks' counts before the zeros by it alone. */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

struct Protocol {
  int announce = 2;      /* before a count goes up: 2 every thread fences, 1 thread 0 alone, 0 nobody */
  bool await = true;     /* a fence behind every wait */
  bool exit = true;      /* a fence before a block signs out */
  bool w1 = true;        /* W1 waits until its place has been read */
  bool w2 = true;        /* W2 waits until its chunk is written */
  bool marks = true;     /* W2 of the first lap waits until y is marked */
  bool early = false;    /* W2 of a chunk comes a step too early in the queue */
};

struct Shape {
  int blocks, resident, ring, lag, items1, items2, marks, chunks;
};

constexpr int kBlocks = 3, kRing = 2, kItems1 = 2, kItems2 = 2, kChunks = 5, kPending = 10;
constexpr int kH = kRing * kItems1 * 2, kY = kChunks * kItems2 * 2;
/* Addresses: the counters, then h by place, item and thread, then y by chunk, item and thread. */
enum { NEXT, MARKED, LEFT, FULL, FREE = FULL + kRing, H = FREE + kRing, Y = H + kH, WORDS = Y + kY };
constexpr uint8_t kAdd = 0xFF; /* a pending add of one; anything else is a value to be written */

enum Pc : uint8_t { OUTSIDE, TAKE, NOTHING, W1_TAKE, W1_AWAIT, W2_MARKS, W2_AWAIT, READ, W2_TAKE, MARK_TAKE, FENCE_AWAIT, ANNOUNCE, SIGN_OUT, DONE };

struct Pending {
  uint8_t at, what;
};
struct Thread {
  uint8_t n;
  Pending p[kPending]; /* by address, those of one address in their order */
  uint8_t past[kH];    /* the values each cell of h may show it, a bit each */
};
struct Block {
  uint8_t pc, item, next, step; /* `step`: the thread whose turn it is in a fence or a read */
  uint8_t back;                 /* where a fence behind a wait goes on */
  uint8_t count;                /* the counter an announcement raises */
  Thread t[2];
};
struct State {
  uint8_t mem[WORDS];
  uint8_t ever[kH];
  uint8_t started, inside;
  Block b[kBlocks];
};

struct Model {
  Protocol o;
  Shape s;
  std::string wrong;

  int total() const { return s.marks + (s.chunks + s.lag) * (s.items1 + s.items2); }

  static void write(State& x, int at, uint8_t what) {
    x.mem[at] = what == kAdd ? x.mem[at] + 1 : what;
    if (at >= H && at < Y) {
      const uint8_t bit = 1u << x.mem[at];
      x.ever[at - H] |= bit;
      for (Block& b : x.b)
        for (Thread& t : b.t) t.past[at - H] |= bit;
    }
  }
  void push(Thread& t, int at, uint8_t what) {
    if (t.n == kPending) {
      wrong = "the model has too little room for pending writes";
      return;
    }
    int i = t.n++;
    for (; i > 0 && t.p[i - 1].at > at; i--) t.p[i] = t.p[i - 1];
    t.p[i] = {(uint8_t)at, what};
  }
  static void drain(State& x, Thread& t, int i) {
    const Pending p = t.p[i];
    t.n--;
    for (int j = i; j < t.n; j++) t.p[j] = t.p[j + 1];
    t.p[t.n] = {0, 0};
    write(x, p.at, p.what);
  }
  static void fence(State& x, Thread& t) {
    while (t.n) drain(x, t, 0);
    for (int c = 0; c < kH; c++) t.past[c] = 1u << x.mem[H + c];
  }
  /* A counter as thread 0 of the block reads it: with its own adds. */
  static int count(const State& x, const Block& b, int at) {
    int v = x.mem[at];
    for (int i = 0; i < b.t[0].n; i++) v += b.t[0].p[i].at == at;
    return v;
  }

  struct Item {
    bool mark, first, real;
    int chunk, sub, place, lap;
  };
  Item item(int i) const {
    Item r{};
    if (i < s.marks) return r.mark = true, r.sub = i, r;
    const int step = s.items1 + s.items2, j = (i - s.marks) / step, q = (i - s.marks) % step;
    r.first = q < s.items1;
    r.chunk = r.first ? j : j - s.lag + o.early;
    r.sub = r.first ? q : q - s.items1;
    r.real = r.chunk >= 0 && r.chunk < s.chunks;
    if (r.real) r.place = r.chunk % s.ring, r.lap = r.chunk / s.ring;
    return r;
  }

  void announce(Block& b, int at) {
    b.pc = ANNOUNCE;
    b.step = 0;
    b.count = at;
  }
  void after_wait(Block& b, Pc back) {
    b.back = back;
    b.step = 0;
    b.pc = FENCE_AWAIT;
  }
  /* The block begins its item: what it does before anybody else can notice. */
  void begin(Block& b) {
    if (b.item >= total()) {
      b.pc = SIGN_OUT;
      return;
    }
    const Item i = item(b.item);
    if (i.mark) { /* the threads stamp each other's cells of y */
      for (int c = 0; c < s.chunks * s.items2 * 2; c++)
        if (c / 2 % s.marks == i.sub) push(b.t[(c + 1) % 2], Y + c, 1);
      announce(b, MARKED);
    } else if (!i.real) {
      b.pc = NOTHING;
    } else if (i.first) {
      b.pc = W1_TAKE;
    } else {
      b.pc = i.lap == 0 && o.marks ? W2_MARKS : W2_AWAIT;
    }
  }
  /* Behind the wait: W1 writes h, W2 reads it. */
  void go_on(Block& b) {
    const Item i = item(b.item);
    if (b.back == W2_AWAIT) {
      b.pc = W2_AWAIT;
    } else if (i.first) {
      for (int t = 0; t < 2; t++) push(b.t[t], H + (i.place * kItems1 + i.sub) * 2 + t, i.chunk + 1);
      announce(b, FULL + i.place);
    } else {
      b.pc = READ;
      b.step = 0;
    }
  }

  /* The block's next step; false if it has to wait. */
  bool step(State& x, int n) {
    Block& b = x.b[n];
    switch (b.pc) {
      case OUTSIDE:
        if (n != x.started || x.inside == s.resident) return false;
        x.started++, x.inside++;
        for (Thread& t : b.t) memcpy(t.past, x.ever, kH);
        b.pc = TAKE;
        return true;
      case TAKE:
        b.item = x.mem[NEXT]++;
        begin(b);
        return true;
      case NOTHING:
      case MARK_TAKE:
        b.item = x.mem[NEXT]++;
        begin(b);
        return true;
      case W1_TAKE:
        b.next = x.mem[NEXT]++;
        b.pc = W1_AWAIT;
        return true;
      case W1_AWAIT: {
        const Item i = item(b.item);
        if (o.w1 && count(x, b, FREE + i.place) < s.items2 * i.lap) return false;
        after_wait(b, W1_AWAIT);
        return true;
      }
      case W2_MARKS:
        if (count(x, b, MARKED) < s.marks) return false;
        after_wait(b, W2_AWAIT);
        return true;
      case W2_AWAIT: {
        const Item i = item(b.item);
        if (o.w2 && count(x, b, FULL + i.place) < s.items1 * (i.lap + 1)) return false;
        after_wait(b, READ);
        return true;
      }
      case FENCE_AWAIT:
        if (o.await) fence(x, b.t[b.step]);
        if (++b.step == 2 || !o.await) go_on(b);
        return true;
      case READ: {
        const Item i = item(b.item);
        Thread& t = b.t[b.step];
        for (int c = 0; c < s.items1 * 2; c++) {
          const int cell = i.place * kItems1 * 2 + c;
          uint8_t may = t.past[cell];
          for (int q = 0; q < t.n; q++)
            if (t.p[q].at == H + cell) may = 1u << t.p[q].what; /* its own write */
          if (may != 1u << (i.chunk + 1)) wrong = "W2 of chunk " + std::to_string(i.chunk) + " can read what is not its chunk's";
        }
        if (++b.step == 2) b.pc = W2_TAKE;
        return true;
      }
      case W2_TAKE: {
        const Item i = item(b.item);
        b.next = x.mem[NEXT]++;
        for (int t = 0; t < 2; t++) push(b.t[t], Y + (i.chunk * s.items2 + i.sub) * 2 + t, 2);
        announce(b, FREE + i.place);
        return true;
      }
      case ANNOUNCE:
        if (b.step < o.announce) fence(x, b.t[b.step]);
        if (++b.step < o.announce) return true;
        push(b.t[0], b.count, kAdd);
        if (b.count == MARKED) {
          b.pc = MARK_TAKE;
        } else {
          b.item = b.next;
          begin(b);
        }
        return true;
      case SIGN_OUT:
        if (o.exit) fence(x, b.t[0]);
        if (++x.mem[LEFT] == s.blocks)
          for (int a = NEXT; a < H; a++) push(b.t[0], a, 0);
        b.pc = DONE;
        x.inside--;
        return true;
    }
    return false;
  }

  /* At rest: what the next launch and the reduction find. */
  void finished(const State& x) {
    for (int a = NEXT; a < H; a++)
      if (x.mem[a]) wrong = "a counter is not zero for the next launch";
    for (int c = 0; c < s.chunks * s.items2 * 2; c++)
      if (x.mem[Y + c] != 2) wrong = "a sum in y is lost under a mark";
  }
};

struct Print {
  uint64_t a, b;
  bool operator==(const Print& o) const { return a == o.a && b == o.b; }
};
struct First {
  size_t operator()(const Print& p) const { return p.a; }
};
Print print(const State& x) {
  uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full, w;
  const uint8_t* p = (const uint8_t*)&x;
  for (size_t i = 0; i < sizeof x; i += 8) {
    w = 0;
    memcpy(&w, p + i, sizeof x - i < 8 ? sizeof x - i : 8);
    a = (a ^ w) * 0xff51afd7ed558ccdull, a ^= a >> 32;
    b = (b + w) * 0xc4ceb9fe1a85ec53ull, b ^= b >> 29;
  }
  return {a, b};
}

/* Every state that can be reached. Returns how many, or 0 after a failure. */
size_t walk(const Protocol& o, const Shape& s) {
  Model m{o, s, {}};
  State first;
  memset(&first, 0, sizeof first);
  for (int c = 0; c < kH; c++) first.ever[c] = 1;
  for (int b = s.blocks; b < kBlocks; b++) first.b[b].pc = DONE;
  std::unordered_set<Print, First> seen{print(first)};
  std::vector<State> todo{first};
  while (!todo.empty()) {
    const State x = todo.back();
    todo.pop_back();
    bool moved = false;
    auto to = [&](const State& y) {
      moved = true;
      if (seen.insert(print(y)).second) todo.push_back(y);
    };
    for (int b = 0; b < s.blocks && m.wrong.empty(); b++) {
      State y = x;
      if (m.step(y, b)) to(y);
      for (int t = 0; t < 2; t++)
        for (int i = 0; i < x.b[b].t[t].n; i++) {
          if (i && x.b[b].t[t].p[i - 1].at == x.b[b].t[t].p[i].at) continue; /* behind another to the same address */
          y = x;
          Model::drain(y, y.b[b].t[t], i);
          to(y);
        }
    }
    if (!moved && m.wrong.empty()) {
      for (int b = 0; b < s.blocks; b++)
        if (x.b[b].pc != DONE) m.wrong = "no block can go on";
      if (m.wrong.empty()) m.finished(x);
    }
    if (!m.wrong.empty()) {
      printf("FAILED with %d of %d blocks resident, %d places, %d + %d items a chunk, %d chunks: %s\n", s.resident, s.blocks, s.ring, s.items1, s.items2, s.chunks, m.wrong.c_str());
      return 0;
    }
  }
  return seen.size();
}

}  // namespace

int main(int argc, char** argv) {
  Protocol o;
  bool quick = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    const std::string key = a.substr(0, a.find('=')), v = a.find('=') == a.npos ? "" : a.substr(a.find('=') + 1);
    if (a == "--quick") quick = true;
    else if (key == "announce" && (v == "all" || v == "zero" || v == "none")) o.announce = v == "all" ? 2 : v == "zero";
    else if ((v == "0" || v == "1") && key == "await") o.await = v == "1";
    else if ((v == "0" || v == "1") && key == "exit") o.exit = v == "1";
    else if ((v == "0" || v == "1") && key == "w1") o.w1 = v == "1";
    else if ((v == "0" || v == "1") && key == "w2") o.w2 = v == "1";
    else if ((v == "0" || v == "1") && key == "marks") o.marks = v == "1";
    else if ((v == "0" || v == "1") && key == "early") o.early = v == "1";
    else return printf("FAILED: what is `%s`?\n", argv[i]), 2;
  }
  /* blocks, resident, ring, lag, items of W1, items of W2, marks, chunks */
  const Shape shapes[] = {
      {1, 1, 1, 0, 1, 1, 1, 3}, {2, 1, 1, 0, 1, 1, 1, 3}, {2, 2, 1, 0, 1, 1, 1, 3}, {2, 2, 2, 1, 1, 1, 1, 3},
      {2, 2, 1, 0, 2, 1, 1, 2}, {3, 2, 1, 0, 1, 1, 1, 2},
      {2, 2, 2, 1, 2, 1, 1, 4}, {2, 2, 1, 0, 2, 2, 2, 3}, {3, 2, 2, 1, 1, 1, 1, 3}, {3, 3, 1, 0, 1, 1, 1, 3},
  };
  size_t states = 0, n = 0;
  for (const Shape& s : shapes) {
    if (quick && n == 6) break;
    const size_t k = walk(o, s);
    if (!k) return 1;
    printf("%d of %d blocks resident, %d places, %d + %d items a chunk, %d chunks: %zu states\n", s.resident, s.blocks, s.ring, s.items1, s.items2, s.chunks, k);
    fflush(stdout);
    states += k, n++;
  }
  printf("%zu small rings, %zu states: every order of steps, writes and stale reads ends with the right y and the counters at zero\n", n, states);
  return 0;
}
