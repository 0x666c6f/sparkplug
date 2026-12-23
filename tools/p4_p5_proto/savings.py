#!/usr/bin/env python3
"""The byte tables of docs/P4_P5_SPECS.md: arithmetic, no device and no model.

    savings.py                 print the tables
    savings.py --check FILE    exit 1 unless FILE has every table as it is printed here, row for row; 2 if it cannot be read

Bytes are what the layouts say. How many different experts of a layer a step reads was counted on real text for
1 × 3 and 8 × 2 rows [MEASURED: docs/KERNEL_LAB.md §3.4]. For other steps it is that section's fit
[ESTIMATE]: a row picks 8.46 of the 512, the rows of one text from 55 equally likely ones, and those of all texts lie
among 112. Milliseconds are bytes at 225 GB/s [ROOFLINE].
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

MID, LAT, EXPERTS, LAYERS, TOP_K = 4096, 768, 512, 28, 10  # trunk layers with experts; the drafter has one more
MEAN_ROUTES, LIKELY, POOL = 8.46, 55, 112
COUNTED = {(1, 3): 19.3, (8, 2): 75.2}  # (streams, rows) → different experts a layer
BANDWIDTH = 225e9

WEIGHTS = 2 * MID * LAT  # of an expert: W1 [4096, 768] and W2 [768, 4096]
S2_W1 = 8 * MID  # a word a row
S2_W2 = LAT + LAT * MID // 32 // 4  # a base a row, two bits a group
# format → bytes of an expert's codes, and of the scales a kernel reads
FORMATS = {
    "W25": (WEIGHTS // 4, WEIGHTS // 64 * 2),  # 2 bits; FP16 per 64
    "MXFP4": (WEIGHTS // 2, WEIGHTS // 32),  # E2M1; E8M0 per 32
    "MXFP4-S2": (WEIGHTS // 2, S2_W1 + S2_W2),  # the same scales, packed; no far row
    "NVFP4": (WEIGHTS // 2, WEIGHTS // 16),  # E2M1; E4M3 per 16
}
SAVED = sum(FORMATS["MXFP4"]) - sum(FORMATS["MXFP4-S2"])
assert (sum(FORMATS["W25"]), sum(FORMATS["MXFP4"]), sum(FORMATS["MXFP4-S2"])) == (1_769_472, 3_342_336, 3_203_840)
assert (S2_W1 + S2_W2, SAVED) == (58_112, 138_496)


def experts_read(texts, rows):
    """Different experts of a layer for `texts` streams of `rows` rows each, by the fit."""
    hit = LIKELY / POOL * (1 - math.exp(-rows * MEAN_ROUTES / LIKELY))
    return POOL * (1 - (1 - hit) ** texts)


def table(header, rows, left=1):
    """A Markdown table; the first `left` columns are text."""
    rule = "|" + "---|" * left + "---:|" * (len(header) - left)
    head, *body = ("| " + " | ".join(line) + " |" for line in [header, *rows])
    return "\n".join([head, rule, *body])


def formats():
    rows = []
    mx = sum(FORMATS["MXFP4"])
    for name, (codes, scales) in FORMATS.items():
        whole = codes + scales
        rows.append([name, f"{codes:,}", f"{scales:,}", f"{whole:,}", f"{8 * whole / WEIGHTS:.3f}", "" if name == "MXFP4" else f"{whole - mx:+,} ({(whole - mx) / mx:+.2%})".replace("-", "−")])
    return table(["Format", "Codes, B", "Scales read, B", "Expert, B", "Bits a weight", "Against MXFP4"], rows)


def steps():
    rows = []
    for name, texts, n in [
        ("c1, K = 2: 1 × 3", 1, 3),
        ("c4, K = 1: 4 × 2", 4, 2),
        ("c8, K = 1: 8 × 2, and each of c16's two programs", 8, 2),
        ("c8, `--mtp-full-batch 8`: 8 × 3", 8, 3),
        ("a prefill pass that needs every expert", None, None),
    ]:
        counted = COUNTED.get((texts, n))
        read = EXPERTS if texts is None else counted or experts_read(texts, n)
        mb = {f: read * LAYERS * sum(b) / 1e6 for f, b in FORMATS.items()}
        saved = read * LAYERS * SAVED
        rows.append([name, f"{read:.0f}" if texts is None else f"{read:.1f} {'counted' if counted else 'fit'}", *(f"{v:,.0f}" for v in mb.values()), f"{saved / 1e6:,.1f}", f"{saved / BANDWIDTH * 1e3:.2f}"])
    return table(["Step: streams × rows", "Experts a layer", *(f"{f}, MB" for f in FORMATS), "S2 saves, MB", "ms at 225 GB/s"], rows)


def scratch():
    rows = []
    for name, n, mr in [("the reference's largest step", 4, 4), ("c4", 8, 8), ("c8, and each of c16's two programs", 16, 16), ("c8, `--mtp-full-batch 8`", 24, 24)]:
        routes = n * TOP_K
        sparse, compact, hidden = min(routes, EXPERTS) * mr * LAT * 4, routes * LAT * 4, routes * MID * 2
        rows.append([name, f"{n}", f"{routes}", f"{sparse:,}", f"{compact:,}", f"{sparse - compact:,}", f"{sparse // compact} ×", f"{compact * MEAN_ROUTES / TOP_K:,.0f}", f"{hidden:,}"])
    return table(["Step", "Rows", "Slots", "`y` by expert and row, B", "`y` by slot, B (`main`)", "Saved, B", "Smaller", "… by entry (variant A), B", "`h`, B"], rows)


RING = 24 * 96 * MID * 2  # places × routes


def ring():
    rows = []
    for tokens in (5960, 8139, 8192):
        routes = tokens * MEAN_ROUTES
        one = routes * MID * 2
        rows.append([f"{tokens:,}", f"{tokens * TOP_K * MID * 2:,}", f"{RING:,}", f"{one / 1e6:,.0f}", f"{2 * one * LAYERS / 1e9:.1f}", f"{2 * one * LAYERS / BANDWIDTH * 1e3:.0f}"])
    return table(["Rows of the pass", "`h` with a slot a route, B", "`h` through the ring, B", "`h` written a layer, MB", "Written and read a pass, GB", "ms at 225 GB/s"], rows, left=0)


TABLES = {"Bytes of an expert": formats, "Expert bytes of a step or pass, 28 layers": steps, "Scratch of a step's experts, a layer": scratch, "Scratch of a prefill pass": ring}


def difference(want, tables):
    """Where the Markdown tables `tables` of a file differ from `want`, or None. A table is known by its header, and
    every one that has it must be the same to its last row: one that has a row more says something that is not so."""
    want = want.splitlines()
    mine = [t for t in tables if t[0] == want[0]]
    if not mine:
        return f"no table begins with {want[0]}"
    for have in mine:
        for n, (w, h) in enumerate(itertools.zip_longest(want, have)):
            if h is None:
                return f"line {n + 1} is missing, {w}"
            if w is None:
                return f"it has a line too many, {h}"
            if w != h:
                return f"line {n + 1} is {h}\n  and not {w}"
    return None


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, metavar="FILE")
    a = ap.parse_args(argv)
    if not a.check:
        print("\n\n".join(f"{name}\n\n{make()}" for name, make in TABLES.items()))
        return 0
    try:
        lines = a.check.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        ap.error(f"cannot read {a.check}: {e}")
    tables = [list(rows) for is_table, rows in itertools.groupby(lines, lambda line: line.startswith("|")) if is_table]
    wrong = {name: said for name, make in TABLES.items() if (said := difference(make(), tables))}
    for name, said in wrong.items():
        print(f"{a.check}: the table '{name}' is not the one savings.py prints: {said}")
    print(f"{len(TABLES) - len(wrong)} of {len(TABLES)} tables agree")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
