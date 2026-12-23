#!/usr/bin/env python3
"""What a public repository has to have, and what must not be in it (stdlib only).

Usage:
    python3 -IB tools/ci/hygiene.py [ROOT]

Reads the files that git tracks in ROOT (this repository unless named) as they are in the working tree, and
fails when
  * one of the documents of an open-source project (REQUIRED) is missing or empty;
  * NOTICE names a file that does not exist, or has no longer the licence of spark.cu;
  * a file derived from spark.cu does not say so at its head, with the copyright line. Those are the files
    that NOTICE lists under spark.cu, and every other kernel with code that only they have (DERIVED);
  * a file holds the path of somebody's home directory, or an address or a name in a Tailscale network; its
    name must not have one of the latter either. Examples and tests take the people of NOBODY.

It says where, and not what it found: the log of a CI run is public too.
"""
import codecs
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ("CHANGELOG.md", "CODE_OF_CONDUCT.md", "CONTRIBUTING.md", "LICENSE", "NOTICE", "README.md", "SECURITY.md")

SPDX = "SPDX-License-Identifier: Apache-2.0 AND MIT"
COPYRIGHT = "Copyright (c) 2026 André Ginja"
LICENCE = ("MIT License", COPYRIGHT, "Permission is hereby granted, free of charge", 'THE SOFTWARE IS PROVIDED "AS IS"')
# The notice of a file stands within this many lines.
HEAD = 8
KERNELS = (".cu", ".cuh", ".h", ".hpp")  # and what they include
# W25's codebook, the lookup in it and the signs of its rotation; the packed scales of MXFP4.
DERIVED = re.compile(r"(?i:0xB73FBE0B|0x22u *\+ *0x1010u)|wht_mask *>>|\bkFarBase\b")

# As in a path or, percent-encoded, in the query of a URL.
SEPARATOR = r"(?:[\\/]|%(?i:2F|5C))"
HOME = re.compile(rf"{SEPARATOR}(?:home|Users){SEPARATOR}+([\w.-]+)")
# In lower case.
NOBODY = {
    *("ada", "ada.old", "adam", "eve", "me", "somebody", "user", "username", "x"),
    *("linuxbrew", "public", "runner", "shared", "ubuntu"),  # what a system or a hosted machine comes with
    "",  # what is left of an ellipsis
}
# In 100.64.0.0/10 or fd7a:115c:a1e0::/48.
TAILSCALE = re.compile(
    r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?!\.?\d)"
    r"|\bfd7a:115c:a1e0:[\da-f:]*[\da-f]"
    r"|[\w-]\.ts\.net\b",
    re.I,
)
# The same in every network: the ends of the range, and the resolver. A document may name them.
EVERYBODYS = {"100.64.0.0", "100.127.255.255", "100.100.100.100", "fd7a:115c:a1e0::53"}


def decoded(data):
    """The text of a file. Windows writes UTF-16 too, and begins it with a mark that says so."""
    return data.decode("utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8", "replace")


def tracked(root):
    """The files that git tracks in `root`, path to text; without one that was deleted. A link's text is its target."""
    names = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], stdout=subprocess.PIPE, check=True).stdout
    files = {}
    for name in filter(None, os.fsdecode(names).split("\0")):
        path = root / name
        if path.is_symlink():
            files[name] = os.readlink(path)
        elif path.is_file():
            files[name] = decoded(path.read_bytes())
    return files


def named(notice):
    """The files and directories in a notice: each has a line of its own."""
    return re.findall(r"^[ \t]+((?:[\w.-]+/)+[\w.-]*)[ \t\r]*$", notice, re.M)


def entry(notice):
    """What a notice says of spark.cu."""
    return "".join(re.findall(r"^spark\.cu .*(?:\n(?!\S).*)*", notice, re.M))


def in_network(text):
    """Where a text has an address or a name in somebody's Tailscale network."""
    return [m.start() for m in TAILSCALE.finditer(text) if m[0].lower() not in EVERYBODYS]


def shown(path):
    """The path of a file as this may print it."""
    return "/".join("…" if in_network(part) else part for part in path.split("/"))


def licences(files):
    """What is wrong with NOTICE and with the heads of the files derived from spark.cu."""
    notice = files.get("NOTICE", "")
    for path in named(notice):
        if not any(name == path or path.endswith("/") and name.startswith(path) for name in files):
            yield f"NOTICE: there is no {shown(path)}"
    for part in LICENCE:
        if part not in entry(notice):
            yield f"NOTICE: the entry of spark.cu has no {part!r}"
    listed = set(named(entry(notice)))
    for name, text in files.items():
        head = "\n".join(text.splitlines()[:HEAD])
        derived = COPYRIGHT in head or name.endswith(KERNELS) and DERIVED.search(text)
        if derived and name not in listed:
            yield f"{shown(name)}: derived from spark.cu, and NOTICE does not list it"
        if derived or name in listed:
            for line in (SPDX, COPYRIGHT):
                if line not in head:
                    yield f"{shown(name)}: derived from spark.cu, and its first {HEAD} lines have no {line!r}"


def private(files):
    """Where a file holds what belongs to one person or one network."""
    network = "an address or a name in a Tailscale network"
    for name, text in files.items():
        if in_network(name):
            yield f"{shown(name)}: {network}, in the name of the file"
        found = [(m.start(), "a home directory") for m in HOME.finditer(text) if m[1].rstrip(".-").lower() not in NOBODY]
        found += [(at, network) for at in in_network(text)]
        for at, what in sorted(found):
            yield f"{shown(name)}:{text.count(chr(10), 0, at) + 1}: {what}"


def problems(files):
    """What is wrong with a repository of these files."""
    missing = [f"{name}: missing or empty" for name in REQUIRED if not files.get(name, "").strip()]
    return [*missing, *licences(files), *private(files)]


def main(argv):
    if len(argv) > 1 or argv and argv[0].startswith("-"):
        sys.exit(__doc__)
    files = tracked(Path(argv[0]).resolve() if argv else ROOT)
    found = problems(files)
    for problem in found:
        print(problem)
    print(f"hygiene: {len(files)} files, {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    # A file's name need not be UTF-8, nor the terminal.
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main(sys.argv[1:]))
