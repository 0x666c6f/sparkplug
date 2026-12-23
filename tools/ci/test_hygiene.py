#!/usr/bin/env python3
"""Tests of hygiene.py, on a small repository with one thing wrong at a time.

What it has to find is put together here piece by piece: this file is one of those that it reads.

Usage:
    python3 -IB tools/ci/test_hygiene.py
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hygiene import COPYRIGHT, DERIVED, HEAD, KERNELS, LICENCE, REQUIRED, ROOT, SPDX, entry, named, problems, tracked  # noqa: E402

KERNEL = "crates/sparkplug-cuda/kernels/k06_experts.cuh"
CODEBOOK = "return __byte_perm(0xB73FBE0Bu, 0x3FBE0BB7u, two_codes);\n"
NOTICE = f"""sparkplug
Copyright 2026 0x666c6f

This product is licensed under the Apache License, Version 2.0 (see LICENSE).

-------------------------------------------------------------------------------
Third-party notices
-------------------------------------------------------------------------------

spark.cu (https://github.com/andginja/spark.cu)
  W25 experts
    {KERNEL}

    {LICENCE[0]}
    {COPYRIGHT}

    {LICENCE[2]}, to any person

    {LICENCE[3]}

Results of other projects
  tokenizers (https://github.com/huggingface/tokenizers)
    crates/sparkplug-format/src/
"""
CLEAN = {name: "text\n" for name in REQUIRED} | {
    "NOTICE": NOTICE,
    KERNEL: f"/* {SPDX}\n * {COPYRIGHT} */\n\n{CODEBOOK}",
    "crates/sparkplug-cuda/kernels/k01_embed.cu": "/* k01_embed.cu */\n",
    "crates/sparkplug-format/src/lib.rs": "//! The format.\n",
}
HOME, USERS = "/" + "home/", "/" + "Users/"
PRIVATE_HOME, PRIVATE_NETWORK = "a home directory", "an address or a name in a Tailscale network"


def without(*names):
    return {name: text for name, text in CLEAN.items() if name not in names}


class Hygiene(unittest.TestCase):
    def unlicensed(self, name, *lines):
        return [f"{name}: derived from spark.cu, and its first {HEAD} lines have no {line!r}" for line in lines]

    def unlisted(self, name):
        return [f"{name}: derived from spark.cu, and NOTICE does not list it"]

    def test_a_complete_repository_passes(self):
        self.assertEqual(problems(CLEAN), [])

    def test_the_documents_have_to_be_there(self):
        for name in REQUIRED:
            for files in (without(name), CLEAN | {name: " \n"}):
                self.assertIn(f"{name}: missing or empty", problems(files))

    def test_a_kernel_without_its_notice_fails(self):
        spdx, copyright_line = f"/* {SPDX} */\n", f"/* {COPYRIGHT} */\n"
        for head, missing in (
            ("", [SPDX, COPYRIGHT]),
            (spdx, [COPYRIGHT]),
            (copyright_line, [SPDX]),
            ("\n" * HEAD + spdx + copyright_line, [SPDX, COPYRIGHT]),
        ):
            self.assertEqual(problems(CLEAN | {KERNEL: head + CODEBOOK}), self.unlicensed(KERNEL, *missing))
        # NOTICE lists it: what is in it does not matter.
        self.assertEqual(problems(CLEAN | {KERNEL: "/* rewritten */\n"}), self.unlicensed(KERNEL, SPDX, COPYRIGHT))

    def test_a_new_kernel_with_derived_code_is_known_by_it(self):
        for new in ("crates/sparkplug-cuda/kernels/k99.cu", "tools/prototype/k99.cuh", "crates/sparkplug-cuda/include/k99.h", "k99.hpp"):
            # The same constants as somebody else writes them.
            for code in (CODEBOOK, CODEBOOK.lower(), "sel = bits * 0x22u + 0x1010u;\n", "sel = bits*0x22U+0x1010U;\n"):
                self.assertEqual(problems(CLEAN | {new: code}), self.unlisted(new) + self.unlicensed(new, SPDX, COPYRIGHT))
            self.assertEqual(problems(CLEAN | {new: CLEAN[KERNEL]}), self.unlisted(new))
        self.assertEqual(problems(CLEAN | {"src/scales.rs": f"// {SPDX}\n// {COPYRIGHT}\n"}), self.unlisted("src/scales.rs"))
        self.assertEqual(problems(CLEAN | {"docs/KERNELS.md": CODEBOOK}), [])

    def test_the_derived_kernels_of_this_repository_are_known_by_their_code(self):
        files = tracked(ROOT)
        kernels = [name for name in named(entry(files.get("NOTICE", ""))) if name.endswith(KERNELS) and name in files]
        self.assertTrue(kernels)
        self.assertEqual([name for name in kernels if not DERIVED.search(files[name])], [])

    def test_notice_has_the_licence_and_names_what_exists(self):
        for part in LICENCE:
            # In another entry it is the licence of something else.
            notice = NOTICE.replace(part, "") + f"    {part}\n"
            self.assertEqual(problems(CLEAN | {"NOTICE": notice}), [f"NOTICE: the entry of spark.cu has no {part!r}"])
        # And a file that another entry lists owes spark.cu nothing.
        self.assertEqual(problems(CLEAN | {"NOTICE": NOTICE + "    crates/sparkplug-format/src/lib.rs\n"}), [])
        self.assertEqual(problems(without(KERNEL)), [f"NOTICE: there is no {KERNEL}"])
        self.assertEqual(problems(without("crates/sparkplug-format/src/lib.rs")), ["NOTICE: there is no crates/sparkplug-format/src/"])

    def test_a_name_in_notice_is_read_however_its_line_begins_and_ends(self):
        for line in ("\tcrates/gone.rs\n", "    crates/gone.rs \n", "  crates/gone.rs\t\r\n"):
            with self.subTest(line=line):
                self.assertEqual(problems(CLEAN | {"NOTICE": NOTICE + line}), ["NOTICE: there is no crates/gone.rs"])
        windows = {"NOTICE": NOTICE.replace("\n", "\r\n")}
        self.assertEqual(problems(CLEAN | windows), [])
        self.assertEqual(problems(without(KERNEL) | windows), [f"NOTICE: there is no {KERNEL}"])

    def test_the_home_directory_of_somebody_fails(self):
        for path in (
            f"{HOME}jdoe",
            f"{HOME}jdoe/models/x.splug",
            f"file://{HOME}j.doe-2/x",
            f"{USERS}jdoe/x",
            f"/var{HOME}jdoe/x",
            f"{HOME}ada-2/x",
            f"{HOME}jdoe/x".replace("/", "\\/"),
            f"C:{USERS}jdoe".replace("/", "\\"),
            f"?file={HOME}jdoe/x".replace("/", "%2F"),
            f"?file=C:{USERS}jdoe/x".replace("/", "%5c"),
        ):
            with self.subTest(path=path):
                self.assertEqual(problems(CLEAN | {"README.md": f"text\n\nsee {path}\n"}), [f"README.md:3: {PRIVATE_HOME}"])

    def test_the_home_directory_of_nobody_passes(self):
        for name in ("ada/x", "ada.", "me", "$USER/x", "USER/x", "username", "<name>/x", "{user}/x", ".../x", "", '", "', "runner/work", "ubuntu", "linuxbrew/.linuxbrew/bin"):
            with self.subTest(name=name):
                self.assertEqual(problems(CLEAN | {"README.md": f"see {HOME}{name}\n"}), [])
        for path in (f"{USERS}Shared/x", f"C:{USERS}Public\\x".replace("/", "\\")):
            with self.subTest(path=path):
                self.assertEqual(problems(CLEAN | {"README.md": f"see {path}\n"}), [])
        self.assertEqual(problems(CLEAN | {"README.md": "the home/office network, crates/home.rs\n"}), [])

    def test_an_address_or_a_name_in_a_tailscale_network_fails(self):
        for address in (
            "100." + "64.0.1",
            "100." + "101.102.103",
            "100." + "127.255.254",
            "100." + "100.100.101",
            "http://100." + "99.1.2:8080/v1",
            "fd7a:115c:a1e0:" + ":1",
            "fd7a:115c:a1e0:" + ":53ab",
            "[FD7A:115C:A1E0:" + "AB12:4843:CD96:6258:B240]:8080",
            "spark.tail1234" + ".ts.net",
        ):
            with self.subTest(address=address):
                self.assertEqual(problems(CLEAN | {"README.md": f"see {address}.\n"}), [f"README.md:1: {PRIVATE_NETWORK}"])

    def test_other_addresses_and_numbers_pass(self):
        for text in ("100.64.0.0/10", "fd7a:115c:a1e0::/48", "100.63.1.2", "100.128.1.2", "10.100.64.1", "1.100.100.1.2", "100.100.1", "127.0.0.1"):
            with self.subTest(text=text):
                self.assertEqual(problems(CLEAN | {"README.md": f"see {text}.\n"}), [])

    def test_what_is_the_same_in_every_tailscale_network_passes(self):
        for text in ("100.64.0.0-100.127.255.255", "nameserver 100.100.100.100", "[fd7a:115c:a1e0::53]:53", "FD7A:115C:A1E0::53"):
            with self.subTest(text=text):
                self.assertEqual(problems(CLEAN | {"README.md": f"see {text}.\n"}), [])

    def test_each_place_is_named_and_what_is_there_is_not(self):
        text = f"{HOME}jdoe and 100." + f"101.102.103\n\n{USERS}jdoe\n"
        want = [f"src/a.rs:1: {PRIVATE_HOME}", f"src/a.rs:1: {PRIVATE_NETWORK}", f"src/a.rs:3: {PRIVATE_HOME}"]
        self.assertEqual(problems(CLEAN | {"src/a.rs": text}), want)

    def test_a_file_named_after_a_machine_is_found_and_its_name_is_not_printed(self):
        address, machine = "100." + "101.102.103", "spark.tail1234" + ".ts.net"
        for name, seen in ((f"logs/{address}.txt", "logs/…"), (f"logs/{machine}/gpu.csv", "logs/…/gpu.csv")):
            with self.subTest(seen):
                want = [f"{seen}: {PRIVATE_NETWORK}, in the name of the file", f"{seen}:2: {PRIVATE_HOME}"]
                self.assertEqual(problems(CLEAN | {name: f"text\n{HOME}jdoe\n"}), want)
        new, seen = f"kernels/{address}/k99.cu", "kernels/…/k99.cu"
        want = [*self.unlisted(seen), *self.unlicensed(seen, SPDX, COPYRIGHT), f"{seen}: {PRIVATE_NETWORK}, in the name of the file"]
        self.assertEqual(problems(CLEAN | {new: CODEBOOK}), want)

    def test_the_command_reads_what_git_tracks(self):
        with tempfile.TemporaryDirectory() as root:
            # Not the repository of a hook that runs this, and not what its user has git ignore.
            env = {name: value for name, value in os.environ.items() if not name.startswith(("GIT_", "XDG_"))} | {"HOME": root}

            def git(*args):
                subprocess.run(["git", "-C", root, *args], env=env, check=True)

            def check():
                command = [sys.executable, "-IB", str(ROOT / "tools/ci/hygiene.py"), root]
                done = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
                return done.returncode, done.stdout.splitlines()

            for name, text in CLEAN.items():
                (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(root) / name).write_text(text, encoding="utf-8")
            git("init", "-q")
            git("add", ".")
            self.assertEqual(check(), (0, [f"hygiene: {len(CLEAN)} files, 0 problems"]))

            (Path(root) / "notes.md").write_text(f"{HOME}jdoe\n")
            os.symlink(f"{HOME}jdoe/model", Path(root) / "model")
            (Path(root) / "blob").write_bytes(b"\xff\0\n" + f"{HOME}jdoe".encode())
            self.assertEqual(check()[0], 0, "not tracked")
            git("add", ".")
            found = [f"blob:2: {PRIVATE_HOME}", f"model:1: {PRIVATE_HOME}", f"notes.md:1: {PRIVATE_HOME}"]
            self.assertEqual(check(), (1, [*found, f"hygiene: {len(CLEAN) + 3} files, 3 problems"]))

            # From Windows, and from a system whose names were in Latin-1.
            (Path(root) / "blob").write_bytes(f"text\r\n{HOME}jdoe\r\n".encode("utf-16"))
            Path(root, os.fsdecode(b"caf\xe9.md")).write_text(f"{HOME}jdoe\n")
            git("add", ".")
            found.insert(1, f"caf\\udce9.md:1: {PRIVATE_HOME}")
            self.assertEqual(check(), (1, [*found, f"hygiene: {len(CLEAN) + 4} files, 4 problems"]))
            git("rm", "-qf", "caf*.md")

            for name in ("notes.md", "model", "blob", KERNEL):
                (Path(root) / name).unlink()
            self.assertEqual(check(), (1, [f"NOTICE: there is no {KERNEL}", f"hygiene: {len(CLEAN) - 1} files, 1 problems"]))


if __name__ == "__main__":
    unittest.main()
