#!/usr/bin/python3 -I
"""Single-host GPU queue. Only the dispatcher starts processes."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import closing

CLASSES = ("gate", "bench", "frontier", "dev")
LOCK = Path("/tmp/sp-gpu.lock")
POLL = 0.1
GRACE = 5
PR_SET_CHILD_SUBREAPER = 36  # linux/prctl.h


def choose(pending, active, limit, aging, now):
    """Promote one level per aging interval. At gate priority the oldest ID wins."""
    if not pending or len(active) >= limit or any(job["solo"] for job in active):
        return None

    def rank(job):
        levels = max(0, now - job["submitted"]) // aging
        return max(0, CLASSES.index(job["class"]) - levels), job["id"]

    head = min(pending, key=rank)
    # Drain for a winning exclusive job, even if a smaller job would fit.
    return None if active and head["solo"] else head


class Queue:
    def __init__(self, root):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("queue directory must be private and owned by the current user")
        self.root = root
        self.db = sqlite3.connect(root / "queue.sqlite3", timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, class TEXT NOT NULL,
                owner TEXT NOT NULL, name TEXT NOT NULL, solo INTEGER NOT NULL,
                cwd TEXT NOT NULL, argv TEXT NOT NULL, state TEXT NOT NULL,
                submitted REAL NOT NULL, started REAL, finished REAL,
                exit_code INTEGER, wait_seconds REAL, run_seconds REAL
            );
            CREATE INDEX IF NOT EXISTS by_state ON jobs(state);
        """)

    def close(self):
        self.db.close()

    def job(self, jid):
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        if row is None:
            raise ValueError(f"unknown job {jid}")
        return row

    def submit(self, kind, owner, name, exclusive, argv):
        with self.db:
            while True:
                jid = self.db.execute("""
                    INSERT INTO jobs(class,owner,name,solo,cwd,argv,state,submitted)
                    VALUES (?,?,?,?,?,?,'queued',?)
                """, (kind, owner, name, exclusive or kind == "bench", os.getcwd(),
                      json.dumps(argv), time.time())).lastrowid
                directory = self.root / str(jid)
                try:
                    directory.mkdir(mode=0o700)
                    break
                except FileExistsError:
                    # A crash can leave a directory without a committed row.
                    # Drop only our uncommitted insert. AUTOINCREMENT advances.
                    self.db.execute("DELETE FROM jobs WHERE id=?", (jid,))
            (directory / "output.log").touch(mode=0o600)
        return jid

    def pending(self):
        return self.db.execute("SELECT * FROM jobs WHERE state='queued'").fetchall()

    def claim(self, active, limit, aging):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            now = time.time()
            row = choose(self.pending(), active, limit, aging, now)
            if row:
                self.db.execute("""UPDATE jobs SET state='running', started=?,
                                   wait_seconds=max(0, ?-submitted) WHERE id=?""",
                                (now, now, row["id"]))
            return row

    def _finish(self, jid, state, code):
        # Caller holds the write transaction. Publish the result before wait can return.
        now = time.time()
        self.db.execute("""UPDATE jobs SET state=?, exit_code=?, finished=?,
                           wait_seconds=coalesce(wait_seconds,max(0,?-submitted)),
                           run_seconds=max(0,?-coalesce(started,?)) WHERE id=?""",
                        (state, code, now, now, now, now, jid))
        result = dict(self.job(jid))
        del result["argv"], result["cwd"]
        directory = self.root / str(jid)
        tmp = directory / "status.tmp"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(directory / "status.json")

    def cancel(self, jid):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            state = self.job(jid)["state"]
            if state == "queued":
                self._finish(jid, "cancelled", 130)
            elif state == "running":
                self.db.execute("UPDATE jobs SET state='cancelling' WHERE id=?", (jid,))

    def finish(self, jid, code, interrupted=False):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.job(jid)["state"] == "cancelling":
                self._finish(jid, "cancelled", 130)
            elif interrupted:
                self._finish(jid, "interrupted", 125)
            else:
                self._finish(jid, "failed" if code else "done", code)

    def recover(self):
        # systemd clears the old control group. Never replay a possibly executed command.
        for row in self.db.execute("SELECT id FROM jobs WHERE state IN ('running','cancelling')").fetchall():
            self.finish(row["id"], 125, interrupted=True)


def gpu_lock(path):
    """Open the existing inode read-only. Missing or unsafe lock paths fail closed."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("GPU lock must be a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


class Child:
    def __init__(self, process):
        self.process = process
        self.deadline = None

    def poll(self, stop):
        # Wait for the process group too. A shell can exit before its workers.
        code = self.process.poll()
        if code is not None:
            # Only after Popen has collected the leader's status. A zombie
            # still answers killpg(0), so collect adopted workers in this
            # group without taking another job's exit status.
            try:
                while os.waitpid(-self.process.pid, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                pass
        sig = 0
        if stop:
            if self.deadline is None:
                self.deadline = time.monotonic() + GRACE
                sig = signal.SIGTERM
            elif time.monotonic() >= self.deadline:
                sig = signal.SIGKILL
        try:
            os.killpg(self.process.pid, sig)
        except ProcessLookupError:
            if code is not None:
                return code if code >= 0 else 128 - code
        return None


class Dispatcher:
    def __init__(self, queue, lock=LOCK, limit=2, aging=300):
        # Adopt orphaned workers instead of relying on PID 1 to reap them.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        self.queue = queue
        self.path = lock
        self.limit = limit
        self.aging = aging
        self.active = {}
        self.fd = None

    def launch(self, job):
        jid = job["id"]
        with (self.queue.root / str(jid) / "output.log").open("ab") as log:
            try:
                process = subprocess.Popen(
                    json.loads(job["argv"]), cwd=job["cwd"], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=(self.fd,))
            except OSError as error:
                log.write(f"gpuq: {error}\n".encode())
                log.flush()
                self.queue.finish(jid, 127 if isinstance(error, FileNotFoundError) else 126)
            else:
                self.active[jid] = Child(process)

    def tick(self, stopping=False):
        live = []
        for jid, child in list(self.active.items()):
            row = self.queue.job(jid)
            code = child.poll(stopping or row["state"] == "cancelling")
            if code is None:
                live.append(row)
            else:
                self.queue.finish(jid, code, interrupted=stopping)
                del self.active[jid]

        # A single open file description excludes legacy users across the cohort.
        # Close, never LOCK_UN, so inherited descriptors still protect workers.
        if not live and self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if stopping or not choose(self.queue.pending(), live, self.limit, self.aging, time.time()):
            return
        if self.fd is None:
            try:
                self.fd = gpu_lock(self.path)
            except BlockingIOError:
                return
        while len(live) < self.limit:
            job = self.queue.claim(live, self.limit, self.aging)
            if job is None:
                break
            self.launch(job)
            if job["id"] in self.active:
                live.append(job)


def serve(queue, limit, aging):
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    with (queue.root / "dispatcher.lock").open("a") as singleton:
        fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        queue.recover()
        dispatcher = Dispatcher(queue, limit=limit, aging=aging)
        while not stopping or dispatcher.active:
            dispatcher.tick(stopping)
            time.sleep(POLL)


def wait(queue, jid, stream=False):
    offset = 0
    while True:
        job = queue.job(jid)
        if stream:
            with (queue.root / str(jid) / "output.log").open("rb") as log:
                log.seek(offset)
                shutil.copyfileobj(log, sys.stdout.buffer)
                sys.stdout.buffer.flush()
                offset = log.tell()
        if job["exit_code"] is not None:
            return job["exit_code"]
        time.sleep(POLL)


def positive(value):
    number = int(value)
    if not 0 < number <= 2**63 - 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(prog="gpuq", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("submit", "run"):
        sub = commands.add_parser(action)
        sub.add_argument("--class", dest="kind", choices=CLASSES, required=True)
        sub.add_argument("--owner", required=True)
        sub.add_argument("--name")
        sub.add_argument("--exclusive", action="store_true")
        sub.add_argument("command", nargs=argparse.REMAINDER)
    commands.add_parser("status")
    for action in ("wait", "logs", "cancel"):
        commands.add_parser(action).add_argument("id", type=positive)
    daemon = commands.add_parser("daemon")
    daemon.add_argument("--concurrency", type=positive, default=2)
    daemon.add_argument("--aging-seconds", type=positive, default=300)
    args = parser.parse_args()
    os.umask(0o077)
    with closing(Queue(Path.home() / "OpenBot" / "Shared" / "gpuq")) as queue:
        if args.action == "daemon":
            serve(queue, args.concurrency, args.aging_seconds)
        elif args.action == "status":
            print("ID\tSTATE\tCLASS\tSOLO\tEXIT\tOWNER\tNAME")
            for row in queue.db.execute("SELECT * FROM jobs ORDER BY id"):
                print(*(row[k] if row[k] is not None else "-" for k in
                        ("id", "state", "class", "solo", "exit_code", "owner", "name")), sep="\t")
        elif args.action in ("submit", "run"):
            cmd = args.command
            if len(cmd) < 2 or cmd[0] != "--" or not cmd[1]:
                parser.error("expected -- COMMAND [ARG ...]")
            name = args.name or Path(cmd[1]).name
            if any(not s.strip() or not s.isprintable() for s in (name, args.owner)):
                parser.error("expected a printable owner and name")
            jid = queue.submit(args.kind, args.owner, name, args.exclusive, cmd[1:])
            if args.action == "submit":
                print(jid)
            else:
                print(f"gpuq: job {jid}", file=sys.stderr, flush=True)
                try:
                    return wait(queue, jid, stream=True)
                except KeyboardInterrupt:
                    queue.cancel(jid)
                    return wait(queue, jid)
        elif args.action == "cancel":
            queue.cancel(args.id)
        elif args.action == "wait":
            return wait(queue, args.id)
        else:
            queue.job(args.id)
            with (queue.root / str(args.id) / "output.log").open("rb") as log:
                shutil.copyfileobj(log, sys.stdout.buffer)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, sqlite3.Error, ValueError) as error:
        sys.exit(f"gpuq: {error}")
