#!/usr/bin/env python3
"""SPK3TAPS shards of `sparkplug export-taps --raw-taps` -> the .e3hs shards that train_hass.py reads.

  python3 convert_taps.py --input taps/ --output shards/train --val-output shards/val --val-every 20 \\
      --manifest taps_input.jsonl.manifest.jsonl

What becomes of a row:

  tokens   the same ids. Token i is what the trunk read at row i, in both formats.
  taps     tap 0 and tap 1 become u(x) = bf16(x / sqrt(mean(x^2) + eps)), bit for bit the engine's unit_rms_bf16, which is
           how the drafter is given them. Tap 2, the readout, stays as the trunk left it, bit for bit: the drafter adds it
           to its fusion as it is, and norms it itself.
  teacher  the same ids and logits, in the same row: in both formats the logits of row i are for token i + 1. BF16 logits
           are written as FP16, which has every BF16 value up to 65504 and down to 2**-14. -inf stays -inf.

So the taps have to be raw. A file that export-taps wrote without --raw-taps has all three taps normed, the readout too,
and what the trunk left there cannot be had back from it: such a file is refused.

The rows go through a block at a time, so no more than --block-rows of them are in memory, and a file is mapped only
while it is read. A new .e3hs shard begins when the next sequence would take the shard beyond --shard-tokens. A sequence
is never split, so one that is longer than that is a shard of its own.

Everything is written into a directory beside its place and moved there when all of it is written and read back: a
damaged input, a full disk or a crash leaves nothing in the output directories. What is refused, each with the file,
the sequence and the row: all that taps.py refuses (a header that is none, a file that is cut off or too long, lengths
that do not add up, ids outside the vocabulary, NaN logits, taps that are not finite, rows that are not best first), a
logit that FP16 does not have, files of different trunks or settings in one run, and a shard that the trainer would
refuse (MmapShard.check_teacher). SPK3TAPS has no checksum, so a changed bit that leaves a number is not seen.

With --manifest, the file that taps_input.py wrote beside the input of export-taps, every sequence is held against its
line there, by its length and the SHA-256 of its ids, and the shards are of version 2: they say where each prompt ends,
and the trainer leaves the rows of the prompts out of the loss. Without it they are of version 1 and every row counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from dataset import MmapShard, write_shard_in_blocks
from files import atomic_write
from model import bf16_u16_to_f32, f32_to_bf16_u16, unit_rms_bf16_np
from taps import TapHeader, TapSequence, TapShardReader, TapsError
from taps_input import ManifestEntry, read_manifest

SUMMARY = "convert_taps.json"  # written last into each output directory: what is there, and from what


class ConvertError(ValueError):
    """Why nothing was converted."""


def unit_rms_taps(bits: np.ndarray, eps: float) -> np.ndarray:
    """uint16 [rows, 3, d] of raw BF16 taps -> the taps of an .e3hs row: u() of the first two, and the third as it is."""
    out = np.array(bits, dtype=np.uint16)
    out[:, :2] = f32_to_bf16_u16(unit_rms_bf16_np(bf16_u16_to_f32(out[:, :2]), eps))
    return out


def logits_as_f16(seq: TapSequence, start: int, stop: int) -> np.ndarray:
    """float16 [rows, K] of the teacher's logits. A TapsError for one that FP16 does not have."""
    logits = seq.teacher_logits(start, stop)
    with np.errstate(over="ignore"):
        halves = logits.astype(np.float16)
    beyond = np.flatnonzero((halves == np.inf).any(axis=1))
    if len(beyond):
        row = int(beyond[0])
        raise TapsError(f"{seq.path}: sequence {seq.index}, row {start + row}: a teacher logit of {float(logits[row].max())} is beyond FP16, which .e3hs has them in")
    return halves


@dataclass(frozen=True)
class _Source:
    """One sequence of the input."""

    reader: TapShardReader
    index: int  # in its file
    number: int  # among all sequences, from 0
    length: int
    entry: Optional[ManifestEntry]


def input_files(inputs: Sequence[Path]) -> List[Path]:
    """The .spk3taps files of a run, in the order that export-taps wrote their sequences in: the arguments as they are
    given, and the files of a directory by name."""
    files: List[Path] = []
    for path in inputs:
        if path.is_dir():
            found = sorted(path.glob("*.spk3taps"))
            if not found:
                raise ConvertError(f"{path}: no *.spk3taps file in this directory")
            files += found
        elif path.is_file():
            files.append(path)
        else:
            raise ConvertError(f"{path}: no such file or directory")
    if len({os.path.realpath(f) for f in files}) != len(files):
        raise ConvertError("a .spk3taps file is named twice: its sequences would be in the shards twice")
    return files


def plan_shards(lengths: Sequence[int], shard_tokens: int) -> List[List[int]]:
    """Which sequences go into which shard, in order: a shard is full when the next sequence would take it beyond
    shard_tokens. A longer sequence is a shard of its own."""
    shards: List[List[int]] = []
    tokens = 0
    for i, length in enumerate(lengths):
        if not shards or tokens + length > shard_tokens:
            shards.append([])
            tokens = 0
        shards[-1].append(i)
        tokens += length
    return shards


class _Rows:
    """The blocks of rows of some sequences, with one input file mapped at a time."""

    def __init__(self, sources: Sequence[_Source], block_rows: int) -> None:
        self.sources, self.block_rows = sources, block_rows

    def _blocks(self) -> Iterator[Tuple[_Source, TapSequence, int, int]]:
        mapped: Optional[TapShardReader] = None
        try:
            for source in self.sources:
                if mapped is not source.reader:
                    if mapped is not None:
                        mapped.close()
                    mapped = source.reader
                seq = source.reader[source.index]
                for start in range(0, source.length, self.block_rows):
                    yield source, seq, start, min(start + self.block_rows, source.length)
        finally:
            if mapped is not None:
                mapped.close()

    def tokens(self) -> Iterator[np.ndarray]:
        """And each sequence is the one that its line of the manifest says."""
        digest = hashlib.sha256()
        for source, seq, start, stop in self._blocks():
            block = seq.tokens(start, stop)
            yield block
            if source.entry is not None:
                digest.update(block.astype("<u4").tobytes())
                if stop == source.length:
                    if digest.hexdigest() != source.entry.sha256:
                        raise ConvertError(
                            f"{seq.path}: sequence {seq.index}, number {source.number + 1} of the run, does not have the token ids of line "
                            f"{source.number + 1} of the manifest ({source.entry.id or 'without an id'}): the manifest is of another input"
                        )
                    digest = hashlib.sha256()

    def taps(self, eps: float) -> Iterator[np.ndarray]:
        return (unit_rms_taps(seq.taps_bits(start, stop), eps) for _, seq, start, stop in self._blocks())

    def teacher_ids(self) -> Iterator[np.ndarray]:
        return (seq.teacher_ids(start, stop) for _, seq, start, stop in self._blocks())

    def teacher_logits(self) -> Iterator[np.ndarray]:
        return (logits_as_f16(seq, start, stop) for _, seq, start, stop in self._blocks())


def _open_inputs(files: Sequence[Path]) -> Tuple[List[TapShardReader], TapHeader]:
    readers = [TapShardReader(path) for path in files]
    first = readers[0].header
    for reader in readers:
        h = reader.header
        if h.unit_rms:
            raise ConvertError(
                f"{reader.path}: its taps are normed to unit RMS, all three of them. The drafter is given the readout as the trunk "
                "left it, and that cannot be had back from this file. Export it again with `sparkplug export-taps --raw-taps`"
            )
        same = replace(h, num_sequences=0, total_tokens=0, f16_logits=False) == replace(first, num_sequences=0, total_tokens=0, f16_logits=False)
        if not same:
            raise ConvertError(
                f"{reader.path}: tap layers {h.layers}, hidden size {h.hidden_size}, top_k {h.top_k} and a vocabulary of {h.vocab_size}, and "
                f"{readers[0].path} has {first.layers}, {first.hidden_size}, {first.top_k} and {first.vocab_size}: these are not files of one export"
            )
    return readers, first


def _free_for_shards(directory: Path) -> None:
    if directory.exists() and not directory.is_dir():
        raise ConvertError(f"{directory} is not a directory")
    there = sorted(p.name for p in directory.glob("*.e3hs")) + [SUMMARY] * (directory / SUMMARY).exists() if directory.is_dir() else []
    if there:
        raise ConvertError(f"{directory} has shards already ({there[0]}{' and others' if len(there) > 1 else ''}): a set of two conversions is none that one run made")


def convert(
    inputs: Sequence[Path],
    output: Path,
    val_output: Optional[Path] = None,
    val_every: int = 0,
    manifest: Optional[Path] = None,
    shard_tokens: int = 262144,
    eps: float = 1e-5,
    block_rows: int = 1024,
    log: Callable[[str], None] = print,
) -> Dict[str, object]:
    """Converts the files, and returns what the summary in the output directory says. A ConvertError or a TapsError when
    nothing was converted, and then nothing was written."""
    if shard_tokens < 1 or block_rows < 1:
        raise ConvertError(f"--shard-tokens and --block-rows must be 1 or more, not {shard_tokens} and {block_rows}")
    if not (math.isfinite(eps) and eps > 0 and np.float32(eps) > 0):
        raise ConvertError(f"--eps must be a positive number that FP32 has, not {eps}")
    if (val_output is None) != (val_every == 0) or val_every < 0 or val_every == 1:
        raise ConvertError("--val-output and --val-every go together, and --val-every is 2 or more: every Nth sequence is for validation")
    outputs = [output] + ([val_output] if val_output is not None else [])
    if len({os.path.realpath(p) for p in outputs}) != len(outputs):
        raise ConvertError("--output and --val-output are two directories")
    for directory in outputs:
        _free_for_shards(directory)

    readers, header = _open_inputs(input_files(inputs))
    entries = read_manifest(manifest) if manifest is not None else None
    sources: List[_Source] = []
    for reader in readers:
        for index, length in enumerate(reader.lengths):
            number = len(sources)
            entry = entries[number] if entries is not None and number < len(entries) else None
            if entry is not None and entry.tokens != length:
                raise ConvertError(
                    f"{reader.path}: sequence {index}, number {number + 1} of the run, has {length} tokens, and line {number + 1} of {manifest} "
                    f"has {entry.tokens}: the manifest is of another input"
                )
            sources.append(_Source(reader, index, number, length, entry))
    if not sources:
        raise ConvertError(f"no sequence in {len(readers)} files, the first of them {readers[0].path}")
    if entries is not None and len(entries) != len(sources):
        raise ConvertError(
            f"{manifest} has {len(entries)} sequences, and the .spk3taps files {len(sources)}: an export that stopped early, or files that are "
            f"missing. For the first {len(sources)} of an export that was told to stop there, cut the manifest to its first {len(sources)} lines"
            if len(entries) > len(sources)
            else f"{manifest} has {len(entries)} sequences, and the .spk3taps files {len(sources)}: the manifest is of another input"
        )

    parts = {output: [s for s in sources if val_every == 0 or s.number % val_every != val_every - 1]}
    if val_output is not None:
        parts[val_output] = [s for s in sources if s.number % val_every == val_every - 1]
    for directory, part in parts.items():
        if not part:
            raise ConvertError(f"no sequence for {directory}: there are {len(sources)}, and every {val_every}th is for validation")

    # What is not there yet, the directories above the outputs too: a refusal takes them away again.
    made: List[Tuple[Path, List[Path]]] = [(d, [p for p in (d, *d.parents) if not p.exists()]) for d in outputs]
    staging: Dict[Path, Path] = {}
    try:
        summaries: Dict[Path, Dict[str, object]] = {}
        for directory, part in parts.items():
            directory.mkdir(parents=True, exist_ok=True)
            staging[directory] = directory / f".convert_taps.{secrets.token_hex(4)}.tmp"
            staging[directory].mkdir()
            shards = []
            for at, group in enumerate(plan_shards([s.length for s in part], shard_tokens)):
                rows = _Rows([part[i] for i in group], block_rows)
                name = f"shard_{at:06d}.e3hs"
                written = write_shard_in_blocks(
                    staging[directory] / name,
                    header.hidden_size,
                    header.top_k,
                    header.layers,
                    [s.length for s in rows.sources],
                    [s.entry.prompt_tokens for s in rows.sources] if entries is not None else None,  # type: ignore[union-attr]
                    rows.tokens(),
                    rows.taps(eps),
                    rows.teacher_ids(),
                    rows.teacher_logits(),
                )
                try:  # as the trainer will
                    with MmapShard(written) as shard:
                        shard.check_teacher(header.vocab_size)
                except ValueError as exc:
                    raise ConvertError(f"the trainer would refuse {name} of {directory}, sequences {rows.sources[0].number + 1} to {rows.sources[-1].number + 1} of the run: {exc}") from None
                tokens = sum(s.length for s in rows.sources)
                shards.append({"file": name, "sequences": len(rows.sources), "tokens": tokens, "bytes": written.stat().st_size})
                log(f"[convert] {directory / name}: {len(rows.sources)} sequences, {tokens} tokens")
            summaries[directory] = {
                "sequences": len(part),
                "tokens": sum(s.length for s in part),
                "prompt_tokens": sum(s.entry.prompt_tokens for s in part) if entries is not None else None,  # type: ignore[union-attr]
                "shards": shards,
            }
        about = {
            "tap_layers": list(header.layers),
            "d_model": header.hidden_size,
            "top_k": header.top_k,
            "vocab_size": header.vocab_size,
            "eps": eps,
            "taps": "u(x) of layers 0 and 1 of the list, and the readout as it was",
            "shard_version": 2 if entries is not None else 1,
            "val_every": val_every,
            "inputs": [{"file": r.path.name, "bytes": r.path.stat().st_size, "sequences": len(r), "tokens": r.header.total_tokens} for r in readers],
        }
        for directory in outputs:
            for shard in summaries[directory]["shards"]:  # type: ignore[union-attr]
                os.replace(staging[directory] / shard["file"], directory / shard["file"])
            with atomic_write(directory / SUMMARY) as f:
                f.write(json.dumps({**about, **summaries[directory]}, indent=1).encode("utf-8") + b"\n")
            staging.pop(directory).rmdir()
    except BaseException:
        for directory, new in made:
            for left in [*directory.glob("*.e3hs"), directory / SUMMARY]:  # of this run: there was none before
                left.unlink(missing_ok=True)
            if directory in staging:
                shutil.rmtree(staging[directory], ignore_errors=True)
            for path in new:  # the deepest first
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
        raise
    finally:
        for reader in readers:
            reader.close()
    return {**about, "outputs": {str(d): summaries[d] for d in outputs}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Convert the SPK3TAPS shards of `sparkplug export-taps --raw-taps` to .e3hs shards for train_hass.py.")
    ap.add_argument("--input", type=Path, nargs="+", required=True, help=".spk3taps files, or directories of them, in the order of the export")
    ap.add_argument("--output", type=Path, required=True, help="directory for the .e3hs shards, which has none yet")
    ap.add_argument("--val-output", type=Path, default=None, help="directory for the shards of every --val-every'th sequence")
    ap.add_argument("--val-every", type=int, default=0, help="with --val-output: sequence N, 2N, ... of the run is for validation")
    ap.add_argument("--manifest", type=Path, default=None, help="the manifest of taps_input.py: the shards then say where each prompt ends")
    ap.add_argument("--shard-tokens", type=int, default=262144, help="begin another shard when a sequence would take one beyond so many tokens")
    ap.add_argument("--eps", type=float, default=1e-5, help="the norm_eps of the trunk, which u() adds to the mean square")
    ap.add_argument("--block-rows", type=int, default=1024, help="rows in memory at a time")
    args = ap.parse_args(argv)
    try:
        said = convert(args.input, args.output, args.val_output, args.val_every, args.manifest, args.shard_tokens, args.eps, args.block_rows)
    except (OSError, ValueError) as exc:  # a ConvertError and a TapsError are among them
        print(f"convert_taps: {exc}", file=sys.stderr)
        return 1
    if args.manifest is None:
        print("[convert] without --manifest the shards do not say where their prompts end: the rows of the prompts will count in the loss like the others", file=sys.stderr)
    for directory, part in said["outputs"].items():  # type: ignore[union-attr]
        print(f"{directory}: {part['sequences']} sequences, {part['tokens']} tokens in {len(part['shards'])} shards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
