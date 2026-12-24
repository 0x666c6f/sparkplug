# Prototypes for P4 and P5

Kernels, patches and CPU tests for [docs/P4_P5_SPECS.md](../../docs/P4_P5_SPECS.md): the experts' scratch (P4) and
packed MXFP4 scales (P5). Nothing here changes a file of the crates, and nothing runs a CUDA binary. Needed: Python 3,
g++ 13, nvcc 13.0 for `compile`, rustc for that and for one comparison of `test`.

```sh
./proto.py test                  # every CPU test, in full
./proto.py test --quick          # the same tests, smaller
./proto.py test p4_ring s2_exhaustive   # some of them
./proto.py mutants               # 32 kernels with a bug put in, one at a time: a test must fail for each
./proto.py mutants p4_order      # those of one test
./proto.py compile --log FILE    # nvcc -c for sm_121a: registers, stack, spills, and build.rs's lint of the SASS
./savings.py                     # the byte tables of the document
./savings.py --check ../../docs/P4_P5_SPECS.md
python3 -m unittest discover     # the scripts themselves, in a few seconds: test_*.py
```

`proto.py` waits for the GPU lane (`/tmp/sparkplug-quiet` younger than 30 minutes) before every step that loads the
machine, and runs at nice 15, six processes at a time (`P4P5_JOBS`). It works in `build/` (`P4P5_BUILD`), deletes what
it finds there, and so refuses a folder that holds anything it did not make. Two runs at once need two such folders; the
second in one is refused.

It ends with status 0 only if everything passed. A test that cannot be built has failed, and the others still run. What
could not be compared for want of rustc is `SKIPPED`, and the last line says so. `compile` fails on a hazard that the
lint finds, on a kernel whose figures ptxas does not give, and if `SPK_K06_COMPACT=0` does not leave `main`'s machine
code.

| Path | What |
|---|---|
| `kernels/k07_ring.cu` | P4: W1 and W2 of a prefill pass in one grid, the hidden activations in a ring that fits L2 |
| `kernels/k08_s2.cu`, `k08_s2.cuh`, `sparkplug_s2.h` | P5: K08 for packed scales, packing them on the device, the layout, the C interface |
| `patches/p4-ring-hook.patch`, `patches/p5-hook.patch` | how `k06_experts.cu` calls them, what it knows of format 22, and where the runtime keeps the ring's state. The crate has both; `proto.py` takes them out of its copy, `p4-ring-hook` first (`p5-hook` does not come out of a file that still has the other), to have the kernels without them, `main` in the tests |
| `patches/p4-compact.patch` | P4 by entry, behind `SPK_K06_COMPACT`: tested, not recommended. It applies to the crate as it is and to the copy without the hooks |
| `patches/s2-prefill-grid.patch` | for use with `crates/sparkplug-cuda/prototypes/patches/k08-prefill-grid.patch`: the same grid with packed scales. Tested, in no crate |
| `emu/` | runs the kernels on the CPU: `transpile.py` makes C++ of a `.cu`, `cuda_emu.h` and `emu.cpp` run its threads as fibers |
| `tests/` | the tests, one program each |

The kernels are the same files as in `crates/sparkplug-cuda`, where `--expert-ring` and `--packed-scales` use them; a
unit test compares them, and `proto.py test` names one that is not. The patches have to apply without fuzz: one that no
longer finds its surroundings as they were is an error, not a hunk in another place.

## The tests

| Test | Compares | Proves |
|---|---|---|
| `s2_exhaustive` | the packing with its definition: all 32,896 pairs of a least and a greatest exponent, every delta of every group at every base; and byte for byte with the Rust code of ADR-013 | every exponent reads back, or its row is marked as far |
| `s2_kernels` | K08 with packed scales, made at load or stored in the artifact (format 22), with `main`'s K08, 1 to 24 rows and prefill, with the bytes of packed rows overwritten | `h`, `y` and `out` have the same bits; KL exactly 0. A call whose `h` has too little room is refused, and so are records that are not of format 22 but say so, and planes off a line or for experts of another shape. Routes of rows, slots and experts there are not are left out, as `main` leaves them out. A packing that does not read back is not usable, and is not installed |
| `s2_grid` | the same for more rows than a step has, with `s2-prefill-grid.patch` | the same bits, in no more blocks than the SMs hold at once |
| `p4_layouts` | four layouts of `y` over 240 random routings (no kernels) | one sum for all layouts; another for another order of adding |
| `p4_compact` | `main`'s step kernels with those of `p4-compact.patch` | the same `out`, and each entry's `h` and `y`; the same `out` with routes of rows, slots and experts there are not, and nothing written past `h` and `y` when a record has more routes than slots |
| `p4_ring`, `p4_ring3`, `p4_ring1` | `k_expert_ring` with 24, 3 and 1 places with `main`'s `k_expert_gemm` | the same `y` and `out`, whatever order the blocks come in, also with routes of rows, slots and experts there are not. K06, K07 and K08 refuse a call whose `h` has too little room, and the ring records off 16 bytes |
| `p4_order` | nothing: it goes through every order in which small rings can run on a machine with weak memory, with the waits, counts and fences it finds in `k07_ring.cu` (no kernels) | no order gives a wrong `h`, `y` or counter, or a deadlock. A kernel in which a count does not go up through `announce`, or which lacks the fence between the last sign-out and the zeros, is refused: the model has no option for either |
| `emulator` | kernels with known bugs; `main`'s kernels with the plain definition of an expert | the emulator sees diverged warps, writes outside shared memory, loads off their boundary, data used before it is there, a missing barrier, a stack that overflows, and launches that the device would refuse: too many threads, more than `__launch_bounds__` says, more shared memory than there is or than `cudaFuncSetAttribute` allowed. Each is stopped for its own reason: a crash does not count. A thread is one of a block of one dimension: `threadIdx.y` and `.z` are 0. And the harness sees a write up to a row of `h` past a buffer, a part of a test that fails or is killed, and a launcher that writes less or more of `out` than its rows |

What the emulator does not have: time, caches, the order in which one block's writes become visible to another (memory
is sequentially consistent; `p4_order` is there for that), and the rounding of the tensor core. It has three rounding
rules instead; the comparisons hold under each.

**A test must be able to fail.** `mutants` puts one bug at a time into a kernel or a patch, such as a wait that is
missing, a far row read as a packed one, or windows added in another order, and runs the test that is meant to see it.
A bug that no test sees is printed as `SURVIVED`, one whose test could not run as `NOT RUN`, and the command fails. The
tests run without a bug first: one that fails then says nothing about a bug.
