#!/usr/bin/env python3
"""Tests of the L2 hints in the decode kernels (ADR-013 §5, spk_l2hint.cuh). No GPU needed.

`KvRows` compiles the two functions of k11_dsa.cu that copy K12's KV rows into shared memory with g++, and compares
what they leave there. `MachineCode` compiles the kernels with nvcc and looks at their loads: which hint each has, how
many policies a kernel makes, and on which side of the launch's wait the loads are. Without g++ or nvcc the one or the
other is skipped. What a hint is worth in time takes a device (gate G-L2).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import CUDA_CRATE, kernel_name, wait_until_quiet_flag_clears  # noqa: E402
from report import MAX_JOBS, CannotMeasure, Toolchain  # noqa: E402

KERNELS = CUDA_CRATE / "kernels"

RUNNER = r"""
// Runs kv_rows_by_sector and kv_rows_by_line for the 256 threads of a block, one after another.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define __device__
#define __forceinline__ inline
struct uint4 { uint32_t x, y, z, w; };
uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

constexpr uint32_t kPositions = 64, kRows = 32;
alignas(128) uint8_t memory[128 + kPositions * 528 + 128];
std::vector<int> loaded(sizeof memory / 16);  // how often each 16 bytes of it were
uint4 spk_ld_gather16(const void* at, uint64_t) {
  const uintptr_t o = (uintptr_t)at - (uintptr_t)memory;
  if (o % 16 || o >= sizeof memory) printf("a load at byte %ld\n", (long)o), exit(1);
  loaded[o / 16]++;
  uint4 v;
  memcpy(&v, at, 16);
  return v;
}

@SOURCE@

int main() {
  std::mt19937 rng(12);
  for (uint8_t& b : memory) b = (uint8_t)rng();
  int blocks = 0;
  for (uint32_t hd = 32; hd <= 256; hd += 32) {
    const uint32_t kvb = 2 * hd + 8 * ((hd + 127) / 128);
    for (uint32_t base = 0; base < 128; base += 4) {
      const uint8_t* kv = memory + base;
      int32_t spos[kRows];  // positions that ascend, some of them not selected
      for (uint32_t i = 0; i < kRows; i++) spos[i] = rng() % 4 ? (int32_t)(2 * i + rng() % 2) : -1;
      std::vector<uint32_t> want(kRows * kvb / 4), poison(want.size(), 0xDEADBEEF);
      std::vector<int> pieces(loaded.size());
      for (uint32_t i = 0; i < kRows; i++)
        if (spos[i] >= 0) {
          const uint32_t from = base + spos[i] * kvb;
          memcpy(&want[i * kvb / 4], memory + from, kvb);
          for (uint32_t at = from / 16; at <= (from + kvb - 1) / 16; at++) pieces[at]++;
        }
      // In two orders: a word that two threads store differently is wrong in one of them.
      for (int back = 0; back < 2; back++) {
        std::vector<uint32_t> sector = poison, line = poison;
        std::fill(loaded.begin(), loaded.end(), 0);
        for (uint32_t i = 0; i < 256; i++) {
          const uint32_t tid = back ? 255 - i : i;
          kv_rows_by_sector(sector.data(), spos, kv, kvb, tid >> 5, tid & 31, 0);
          kv_rows_by_line(line.data(), spos, kv, kvb, tid >> 5, tid & 31);
        }
        const char* wrong = sector != want ? "by the sector: another row" : line != want ? "by the line: another row" : loaded != pieces ? "other loads than the rows' 16-byte pieces, once each" : nullptr;
        if (wrong) return printf("%s: head_dim %u, the first row at %u mod 128\n", wrong, hd, base), 1;
      }
      blocks++;
    }
  }
  printf("%d blocks\n", blocks);
}
"""


@unittest.skipUnless(shutil.which("g++"), "no g++")
class KvRows(unittest.TestCase):
    def test_the_copies_are_the_rows(self):
        """Every head_dim that k_smqa_tc takes, the rows at every multiple of 4 bytes: both functions copy the rows, and
        the one with the hint loads each 16-byte piece of a selected row once and nothing else."""
        text = (KERNELS / "k11_dsa.cu").read_text()
        source = text[text.index("__device__ __forceinline__ void kv_rows_by_sector") : text.index("/* 16-byte async copy into shared memory")]
        with tempfile.TemporaryDirectory() as tmp:
            program = Path(tmp, "run")
            made = subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wno-unknown-pragmas", "-fsanitize=undefined", "-fno-sanitize-recover", "-x", "c++", "-", "-o", program],
                                  input=RUNNER.replace("@SOURCE@", source), capture_output=True, text=True)
            self.assertEqual(made.returncode, 0, made.stderr[:4000])
            ran = subprocess.run([program], capture_output=True, text=True)
        self.assertEqual((ran.returncode, ran.stdout), (0, f"{8 * 32} blocks\n"), ran.stderr)


# Kernel → the forms of its hinted loads, how many eviction policies it makes, and how many of the loads are in front
# of the launch's wait. LTC256B: the 256-byte block. CONSTANT: `ld.global.nc`. No kernel but these has a hint.
WORD, PAIR, LINE = ("LDG.E.NA.LTC256B" + width + ".CONSTANT" for width in ("", ".64", ".128"))
EARLY, SECTORS = "LDG.E.NA.LTC256B.128", "LDG.E.NA.128"
HINTED = {
    r"k_linear_u4(_rows<.>|_batch<.*>)?": ({WORD}, 1, 4),
    r"k_linear_decode<[02]>": ({WORD}, 4, 0),
    r"k_linear_decode<1>": ({PAIR}, 4, 0),
    r"k_linear_fp16_batch<0,.*>": ({WORD}, 1, 0),
    r"k_linear_fp16_batch<1,.*>": ({PAIR}, 1, 0),
    r"k_router_gate<[13],12>": ({EARLY, LINE}, 1, 12),
    r"k_router_gate<8,6>": ({EARLY, LINE}, 1, 6),
    r"k_router_gate_rows": ({LINE}, 0, 0),
    r"k_expert_(line<.*>|batch_(w[12]|mxfp4))": ({WORD}, 1, 0),
    r"k_s2_line<.*>": ({WORD}, 1, 0),
    r"k_smqa_tc": ({SECTORS}, 1, 0),
    r"k_head_screen<.>": ({EARLY, LINE}, 1, 3),
    r"k_head_screen_rows<8,.*>": ({EARLY, LINE}, 1, 6),
}
SOURCES = ("k03_linear", "k03_batch", "k05_router", "k06_experts", "k06_batch", "k08_batch", "k08_s2", "k11_dsa", "k13_screen")


class MachineCode(unittest.TestCase):
    def machine_code(self, *flags):
        """{kernel: its instructions}, compiled for sm_121a with build.rs's flags and `flags`."""
        nvcc = Toolchain({**os.environ, "SPARKPLUG_CUDA_ARCH": "sm_121a", "SPARKPLUG_NVCC_FLAGS": " ".join(flags)})
        dump = Path(nvcc.nvcc).with_name("cuobjdump")
        if not Path(nvcc.nvcc).is_file() or not dump.is_file():
            self.skipTest(f"no {nvcc.nvcc} or cuobjdump")
        wait_until_quiet_flag_clears()

        def one(stem):
            out = Path(tmp, stem + ".cubin")
            nvcc.compile(KERNELS / f"{stem}.cu", out, "-cubin")
            return subprocess.run([dump, "-sass", out], capture_output=True, text=True, check=True).stdout

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(MAX_JOBS) as pool:
            try:
                parts = re.split(r"Function : (\S+)", "".join(pool.map(one, SOURCES)))[1:]
            except CannotMeasure as e:
                self.fail(str(e))
        names = map(kernel_name, nvcc.demangle(parts[::2]))
        return {name: re.findall(r"^\s+/\*[0-9a-f]{4,}\*/\s+(.*?) *;", code, re.M) for name, code in zip(names, parts[1::2])}

    @staticmethod
    def hints(instructions):
        """The forms of the hinted loads, the number of policies, and of loads in front of the wait. 0x120 is in the
        upper half of an evict-first policy; ACQBULK is griddepcontrol.wait."""
        loads = [(at, m.group()) for at, i in enumerate(instructions) if (m := re.search(r"\bLDG\.E\.NA\S*", i))]
        wait = next((at for at, i in enumerate(instructions) if "ACQBULK" in i), 0)
        policies = sum(bool(re.search(r"\bUMOV UR\d+, 0x120$", i)) for i in instructions)
        return {form for _, form in loads}, policies, sum(at < wait for at, _ in loads)

    def test_every_kernel_has_its_hint(self):
        seen = Counter()
        for name, instructions in self.machine_code().items():
            pattern = next((p for p in HINTED if re.fullmatch(p, name)), None)
            seen[pattern] += 1
            with self.subTest(name):
                self.assertEqual(self.hints(instructions), HINTED.get(pattern, (set(), 0, 0)))
        self.assertLessEqual(HINTED.keys(), seen.keys())

    def test_the_switch_turns_all_of_them_off(self):
        for name, instructions in self.machine_code("-DSPK_L2_HINTS=0").items():
            with self.subTest(name):
                self.assertEqual(self.hints(instructions), (set(), 0, 0))


if __name__ == "__main__":
    unittest.main()
