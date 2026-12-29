#!/usr/bin/env python3
"""Tests of emu/transpile.py: what it rewrites, what it leaves alone, what it refuses; and every rule at work."""
import contextlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "emu"))
import transpile  # noqa: E402

CRATE = HERE.parents[1] / "crates/sparkplug-cuda/kernels"
KERNELS = ["common.cuh", "spk_l2hint.cuh", "k06_experts.cuh", "k06_experts.cu", "k06_batch.cu", "k07_ring.cu", "k08_prefill.cu", "k08_s2.cuh", "k08_s2.cu"]
WAIT = 'asm volatile("cp.async.wait_group %0;" : : "n"(N));'

# Every rule once, in a kernel that counts what does not come out as it should.
EVERY_RULE = r"""
#include <cuda_runtime.h>
#include <stdlib.h>

static void expect(uint32_t* bad, bool good) { atomicAdd(bad, good ? 0u : 1u); }

__global__ void __launch_bounds__(32, 1) k_every_rule(const uint32_t* words, uint32_t* bad) {
  extern __shared__ uint32_t smem[];
  const uint32_t lane = threadIdx.x;
  const uint32_t* const mine = words + 4u * lane;
  asm volatile("griddepcontrol.wait;" : : : "memory");
  asm volatile("prefetch.global.L2 [%0];" : : "l"(mine));
  uint64_t policy = 1, policy_last = 1;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy_last));
  expect(bad, policy == 0 && policy_last == 0);

  uint32_t a = 0, b = 0;
  uint64_t c = 0, d = 0;
  uint4 e = {}, f = {};
  const uint64_t lo64 = (uint64_t)mine[1] << 32 | mine[0], hi64 = (uint64_t)mine[3] << 32 | mine[2];
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(a) : "l"(mine + 1));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;" : "=r"(b) : "l"(mine + 3), "l"(policy));
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.b64 %0, [%1];" : "=l"(c) : "l"((const uint64_t*)mine));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b64 %0, [%1], %2;" : "=l"(d) : "l"((const uint64_t*)mine + 1), "l"(policy));
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "l"((const uint4*)mine));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w)
               : "l"((const uint4*)mine), "l"(policy));
  expect(bad, a == mine[1] && b == mine[3] && c == lo64 && d == hi64);
  expect(bad, e.x == mine[0] && e.y == mine[1] && e.z == mine[2] && e.w == mine[3] && f.x == e.x && f.y == e.y && f.z == e.z && f.w == e.w);

  a = 0; c = 0; e = {};
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(a) : "l"(mine + 1), "l"(policy));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b64 %0, [%1], %2;" : "=l"(c) : "l"(mine), "l"(policy));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "l"(mine), "l"(policy));
  expect(bad, a == mine[1] && c == lo64 && e.x == mine[0] && e.y == mine[1] && e.z == mine[2] && e.w == mine[3]);

  a = 0; b = 0; c = 0; d = 0; e = {}; f = {};
  asm volatile("ld.global.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(a) : "l"(mine + 1));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;" : "=r"(b) : "l"(mine + 3), "l"(policy));
  asm volatile("ld.global.L1::no_allocate.L2::256B.b64 %0, [%1];" : "=l"(c) : "l"(mine));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.b64 %0, [%1], %2;" : "=l"(d) : "l"(mine + 2), "l"(policy));
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "l"(mine));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "l"(mine), "l"(policy));
  expect(bad, a == mine[1] && b == mine[3] && c == lo64 && d == hi64);
  expect(bad, e.x == mine[0] && e.y == mine[1] && e.z == mine[2] && e.w == mine[3] && f.x == e.x && f.y == e.y && f.z == e.z && f.w == e.w);

  a = 0; c = 0; e = {};
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(a) : "l"(mine + 1), "l"(policy));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b64 %0, [%1], %2;" : "=l"(c) : "l"(mine), "l"(policy));
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(e.x), "=r"(e.y), "=r"(e.z), "=r"(e.w) : "l"(mine), "l"(policy));
  expect(bad, a == mine[1] && c == lo64 && e.x == mine[0] && e.y == mine[1] && e.z == mine[2] && e.w == mine[3]);

  uint32_t v8[8] = {};
  const uint32_t* const mine8 = words + 8u * (lane & 15u);
  asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v8[0]), "=r"(v8[1]), "=r"(v8[2]), "=r"(v8[3]), "=r"(v8[4]), "=r"(v8[5]), "=r"(v8[6]), "=r"(v8[7])
               : "l"(mine8));
  for (uint32_t i = 0; i < 8u; i++) expect(bad, v8[i] == mine8[i]);
  /* A rule of two statements behind an `if` is one. */
  if (lane > 31u)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;" : "=r"(a) : "l"((const uint32_t*)nullptr), "l"(policy = 1));
  expect(bad, policy == 0);

  /* Ten words a lane: two whole pieces, and two that end in zeros. */
  uint32_t* const to = smem + 16u * lane;
  const uint32_t at = __cvta_generic_to_shared(to), eight = 8, none = 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(at), "l"(mine) : "memory");
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" : : "r"(at + 16u), "l"(mine), "r"(eight) : "memory");
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" : : "r"(at + 32u), "l"(mine), "l"(policy) : "memory");
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(at + 48u), "l"(mine + 1) : "memory");
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" : : "r"(at + 52u), "l"(mine + 1), "r"(none) : "memory");
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" : : "r"(at + 56u), "l"(mine + 2) : "memory");
  asm volatile("cp.async.commit_group;\n" ::: "memory");
  asm volatile("cp.async.wait_group %0;\n" ::"n"(1) : "memory");
  for (uint32_t i = 0; i < 12u; i++) expect(bad, to[i] == (i == 6u || i == 7u ? 0u : mine[i % 4u]));
  expect(bad, to[12] != mine[1]);
  asm volatile("cp.async.wait_group %0;\n" ::"n"(0) : "memory");
  expect(bad, to[12] == mine[1] && to[13] == 0u && to[14] == mine[2] && to[15] == mine[3]);

  __syncthreads();
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "r"(at));
  expect(bad, a == words[lane] && b == words[lane + 32u]);
  asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(a) : "r"(0xABF1u));
  expect(bad, a == 0xC6003800u);

  /* 16 products of one, on top of what was there. */
  const uint32_t ones = 0x3C003C00u;
  float s[4] = {(float)lane, 1.0f, 2.0f, 3.0f}, t[4];
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
               : "r"(ones), "r"(ones), "r"(ones), "r"(ones), "r"(ones), "r"(ones));
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
               : "=f"(t[0]), "=f"(t[1]), "=f"(t[2]), "=f"(t[3])
               : "r"(ones), "r"(ones), "r"(ones), "r"(ones), "r"(ones), "r"(ones), "f"(0.5f));
  expect(bad, s[0] == 16.0f + (float)lane && s[1] == 17.0f && s[2] == 18.0f && s[3] == 19.0f);
  expect(bad, t[0] == 16.5f && t[1] == 16.5f && t[2] == 16.5f && t[3] == 16.5f);

  float p2 = 0, inv = 0, root = 0;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(p2) : "f"(3.0f));
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(p2));
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(16.0f));
  expect(bad, p2 == 8.0f && inv == 0.125f && root == 0.25f);
  /* Pairs: the first operand is the upper half, and a tie goes to the even neighbour. */
  asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(a) : "f"(-2.0f), "f"(0x1.002p0f));
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b) : "f"(0x1.03p0f), "f"(-2.0f));
  expect(bad, a == 0xC0003C00u && b == 0x3F82C000u);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

/* A load of so many bytes, from half as many past a boundary. */
__global__ void k_off_its_boundary(const uint32_t* words, uint32_t bytes, uint32_t* got) {
  const char* const at = (const char*)words + bytes / 2u;
  unsigned long long two = 0;
  if (bytes == 4u) asm volatile("ld.global.nc.L1::no_allocate.L2::256B.b32 %0, [%1];" : "=r"(got[0]) : "l"(at));
  if (bytes == 8u) asm volatile("ld.global.nc.L1::no_allocate.L2::256B.b64 %0, [%1];" : "=l"(two) : "l"(at));
  if (bytes == 16u)
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(got[0]), "=r"(got[1]), "=r"(got[2]), "=r"(got[3]) : "l"(at));
  if (bytes == 32u)
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(got[0]), "=r"(got[1]), "=r"(got[2]), "=r"(got[3]), "=r"(got[4]), "=r"(got[5]), "=r"(got[6]), "=r"(got[7])
                 : "l"(at));
  got[0] += (uint32_t)two;
}

/* rules [threads | BYTES]: every rule in blocks of 32 threads; in blocks of 64; a load off its boundary. */
int main(int argc, char** argv) {
  alignas(32) static uint32_t words[128];
  for (uint32_t i = 0; i < 128; i++) words[i] = 0x01010101u * (i + 1u);
  uint32_t bad = 0, got[8];
  const uint32_t bytes = argc > 1 ? (uint32_t)strtoul(argv[1], nullptr, 10) : 0u;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(3), c.blockDim = dim3(argc > 1 ? 64 : 32), c.dynamicSmemBytes = 32 * 16 * 4;
  const cudaError_t e = bytes ? cudaLaunchKernelEx(&c, k_off_its_boundary, (const uint32_t*)words, bytes, (uint32_t*)got) : cudaLaunchKernelEx(&c, k_every_rule, (const uint32_t*)words, &bad);
  return e != cudaSuccess || bad != 0;
}
"""


def rewritten(text, name="x.cu"):
    return transpile.transpile(text, name)[0]


def run(*args):
    """(exit status, standard output, standard error)"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = transpile.main([str(a) for a in args]) or 0
        except SystemExit as e:
            status = e.code
    return status, out.getvalue(), err.getvalue()


class Statements(unittest.TestCase):
    def test_operands_take_the_place_of_the_text(self):
        for text, want in [
            (WAIT, "emu::cp_wait(N);"),
            ('asm("cp.async.commit_group;");', "emu::cp_commit();"),
            ('asm volatile ("cp.async.commit_group;" ::: "memory") ;', "emu::cp_commit();"),
            ('__asm__ __volatile__("cp.async.commit_group;");', "emu::cp_commit();"),
            ('__asm("cp.async.commit_group;");', "emu::cp_commit();"),
            ('asm volatile inline("cp.async.commit_group;");', "emu::cp_commit();"),
            ('asm /* now */ volatile /* ) */ ("cp.async" /* ; */ ".commit_group;");', "emu::cp_commit();"),
            (r'asm("cp.async.commit_group;\n\t");', "emu::cp_commit();"),
            ('asm("cp.async.wait_group %0;" :: [n] "n"(f(1, (2)) + a[g(3, 4)]));', "emu::cp_wait(f(1, (2)) + a[g(3, 4)]);"),
            ('asm("cp.async.wait_group %0;" :: "n"(p ? 1 : 2));', "emu::cp_wait(p ? 1 : 2);"),
            ('asm("cp.async.wait_group %0;" :: "n"(1 /* ) not here */));', "emu::cp_wait(1 );"),
            ("asm(\"cp.async.wait_group %0;\" :: \"n\"(')' - '(' + 10'000));", "emu::cp_wait(')' - '(' + 10'000);"),
            ('if (hint) asm("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(h)); else x();', "if (hint) { v = emu::load((const uint32_t*)(p)); (void)(h); } else x();"),
        ]:
            with self.subTest(text):
                self.assertEqual(rewritten(text), want)

    def test_what_only_looks_like_code_stays(self):
        for text in [
            '// asm("nop;");',
            "/* asm volatile(\"nop;\"); __shared__ int x; __launch_bounds__(1) */",
            'const char* s = "asm(\\"nop;\\") __shared__"; // "',
            "const char q = '\"'; int asm_count = 1; plasm(\"nop;\");",
            "const char* u = \"http://x\"; const char p = '('; // it's (",
        ]:
            with self.subTest(text):
                self.assertEqual(rewritten(text), text)

    def test_lines_stay_where_they_are(self):
        text = 'a;\nasm volatile("cp.async.wait_group "\n             "%0;\\n"\n             : /* none */\n             : "n"(1 +\n                   2)); b;\nc;\n'
        self.assertEqual(rewritten(text), "a;\nemu::cp_wait(1 + 2);\n\n\n\n b;\nc;\n")
        macro = '#define WAIT(n) \\\n  asm volatile("cp.async.wait_group %0;" \\\n               :: "n"(n)); \\\n  x()\ny;\n'
        self.assertEqual(rewritten(macro), "#define WAIT(n) \\\n  emu::cp_wait(n);\\\n \\\n  x()\ny;\n")

    def test_shared_arrays(self):
        self.assertEqual(rewritten("  extern __shared__ uint32_t smem[];"), "  uint32_t* const smem = (uint32_t*)emu::smem();")
        self.assertEqual(rewritten("extern  __shared__\nunsigned int\n x [ ];y"), "unsigned int* const x = (unsigned int*)emu::smem();\n\ny")

    def test_launch_bounds_are_checked_in_the_first_line(self):
        for text, want in [
            ("__global__ void __launch_bounds__(128) k(P p) {\n  f();\n}", "__global__ void __launch_bounds__(128) k(P p) { emu::launch_bounds(128);\n  f();\n}"),
            ("void __launch_bounds__(kW * 32, 1) k(P (*p)(int), int b) { }", "void __launch_bounds__(kW * 32, 1) k(P (*p)(int), int b) { emu::launch_bounds(kW * 32); }"),
            ("void __launch_bounds__(f(1, 2)) k(){}", "void __launch_bounds__(f(1, 2)) k(){ emu::launch_bounds(f(1, 2));}"),
            ("void __launch_bounds__(128) k(P p);", "void __launch_bounds__(128) k(P p);"),
        ]:
            with self.subTest(text):
                self.assertEqual(rewritten(text), want)

    def test_errors_say_where(self):
        for text, says in [
            ('asm("nop;");', "x.cu:1: no rule for the inline PTX `nop;`"),
            ('\n\nint a; __asm__ __volatile__("cp.async.wait_all;");', "x.cu:3: no rule for the inline PTX `cp.async.wait_all;`"),
            ('/* asm */\nasm("" : : : "memory");', "x.cu:2: no rule for the inline PTX ``"),
            ('asm("cp.async.commit_group;"', "x.cu:1: an asm statement that does not end where it should"),
            ('asm("cp.async.commit_group;")\nx();', "x.cu:1: an asm statement that does not end where it should"),
            ('asm goto("cp.async.commit_group;" :::: there);', "x.cu:1: asm goto"),
            ('asm(COMMIT);', "x.cu:1: an asm statement whose text is not only strings"),
            ('asm("cp.async.commit_group;" SUFFIX);', "x.cu:1: an asm statement whose text is not only strings"),
            ('asm("cp.async.wait_group %0;");', "x.cu:1: 0 operands for the inline PTX `cp.async.wait_group %0;`"),
            ('asm("cp.async.wait_group %0;" :: "n"(1), "n"(2));', "x.cu:1: 2 operands"),
            ('asm("cp.async.commit_group;" :: "r"(x));', "x.cu:1: 1 operands"),
            ('asm("cp.async.wait_group %0;" ::\n  1);', 'x.cu:2: an operand that is not "constraint"(expression): `1`'),
            ("int a;\n__shared__ int x;", "x.cu:2: a shared variable that is not `extern … [];`"),
            ("extern __shared__ int x[4];", "x.cu:1: a shared variable"),
            ("extern __shared__ int x[], y[];", "x.cu:1: a shared variable"),
            ("int a;\nvoid __launch_bounds__(128) ;", "x.cu:2: launch bounds that no kernel follows"),
            ("void __launch_bounds__(128", "x.cu:1: launch bounds that no kernel follows"),
            ("void __launch_bounds__(128) k(P p", "x.cu:1: launch bounds that no kernel follows"),
        ]:
            with self.subTest(text), self.assertRaises(SystemExit) as e:
                rewritten(text)
            self.assertTrue(str(e.exception).startswith(says), e.exception)


class Kernels(unittest.TestCase):
    def test_the_crates_kernels_keep_their_lines(self):
        """Only the lines of an asm statement, a shared array or a kernel's head change, and none moves."""
        for name in KERNELS:
            with self.subTest(name):
                text = (CRATE / name).read_text(encoding="utf-8")
                new, asms, shared, bounds = transpile.transpile(text, name)
                before, after = text.split("\n"), new.split("\n")
                self.assertEqual(len(before), len(after))
                bare = transpile.masks(text)[1]
                self.assertEqual((asms, shared), (len(re.findall(r"\basm\b", bare)), len(re.findall(r"\b__shared__\b", bare))))
                self.assertEqual(bounds, len(re.findall(r"\b__launch_bounds__\b", bare)))
                touched = {i for m in re.finditer(r"\basm\b[^;]*;|\bextern\s+__shared__[^;]*;|\b__launch_bounds__\b[^{;]*[{;]", bare) for i in range(bare.count("\n", 0, m.start()), bare.count("\n", 0, m.end()) + 1)}
                self.assertEqual({i for i, (b, a) in enumerate(zip(before, after)) if b != a} - touched, set())
                self.assertNotRegex(transpile.masks(new)[1], r"\basm\b|\b__shared__\b")


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = Path(folder.name)
        (self.at / "in").mkdir()
        self.good, self.bad = self.at / "in/good.cu", self.at / "in/bad.cu"
        self.good.write_text(f"// µ\n{WAIT}\n", encoding="utf-8")
        self.bad.write_text('asm("nop;");\n', encoding="utf-8")

    def test_files_are_written_by_name(self):
        self.assertEqual(run(self.at / "new/out", self.good), (0, "good.cu: 1 asm statements, 0 shared arrays, 0 kernels with launch bounds\n", ""))
        self.assertEqual((self.at / "new/out/good.cu").read_text(encoding="utf-8"), "// µ\nemu::cp_wait(N);\n")

    def test_nothing_is_written_if_one_file_is_refused(self):
        self.assertEqual(run(self.at / "out", self.good, self.bad)[0], "bad.cu:1: no rule for the inline PTX `nop;`")
        self.assertFalse((self.at / "out").exists())

    def test_a_source_is_never_overwritten(self):
        before = self.good.read_bytes()
        (self.at / "link").symlink_to(self.at / "in")
        for out in self.at / "in", self.at / "link", self.at / "in/../in":
            with self.subTest(out):
                status, _, err = run(out, self.good)
                self.assertEqual((status, self.good.read_bytes()), (2, before))
                self.assertIn("would be overwritten", err)

    def test_two_files_of_one_name(self):
        (self.at / "good.cu").write_text("", encoding="utf-8")
        status, _, err = run(self.at / "out", self.good, self.at / "good.cu")
        self.assertEqual((status, (self.at / "out").exists()), (2, False))
        self.assertIn("more than one file of the name good.cu", err)

    def test_files_that_cannot_be_read(self):
        self.bad.write_bytes(b"\xff")
        for file in self.bad, self.at / "in/none.cu", self.at / "in":
            with self.subTest(file):
                self.assertTrue(str(run(self.at / "out", file)[0]).startswith(f"{file}: "))
        self.assertEqual(run(self.at / "out")[0], 2)


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class Emulated(unittest.TestCase):
    def test_every_rule_does_what_its_instruction_does(self):
        used = {" ".join(re.sub(r"\\n", " ", m).split()) for m in re.findall(r'asm volatile\("(.*?)"', EVERY_RULE)}
        self.assertEqual(used, set(transpile.RULES))
        with tempfile.TemporaryDirectory() as folder:
            at = Path(folder)
            (at / "rules.cu").write_text(EVERY_RULE, encoding="utf-8")
            self.assertEqual(run(at / "out", at / "rules.cu")[0], 0)
            flags = ["-std=c++17", "-O1", "-Wall", "-Werror", "-Wno-unused-function", "-ffp-contract=off", f"-I{HERE}/emu/include", f"-I{HERE}/emu"]
            made = [subprocess.Popen(["g++", *flags, "-x", "c++", "-c", src, "-o", at / obj], stderr=subprocess.PIPE, text=True) for src, obj in ((at / "out/rules.cu", "rules.o"), (HERE / "emu/emu.cpp", "emu.o"))]
            for p in made:
                said = p.communicate()[1]
                self.assertEqual((p.returncode, said), (0, ""))
            subprocess.run(["g++", at / "rules.o", at / "emu.o", "-o", at / "rules"], check=True)
            r = subprocess.run([at / "rules"], capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            for what, says in [("threads", r"64 threads a block, and __launch_bounds__\(32\)"), *((str(n), rf"a load of {n} bytes at 0x[0-9a-f]+") for n in (4, 8, 16, 32))]:
                with self.subTest(what):
                    r = subprocess.run([at / "rules", what], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 70)
                    self.assertRegex(r.stderr, rf"^emulator: block \d: thread \d+: {says}\n$")


if __name__ == "__main__":
    unittest.main()
