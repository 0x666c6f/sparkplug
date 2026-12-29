# gpuq

A local SQLite queue for one shared Linux GPU. A single systemd service runs
trusted commands as `openbot`. Use the same account for the CLI. The owner
label is for reporting only. Anyone with write access to this queue can run
commands as that account. Keep the queue on local storage in a trusted parent
directory. Never submit untrusted code or put secrets in arguments or output.

## Install on the development host

From a reviewed checkout, with Python 3.10+ and its standard SQLite module,
check that the existing shared lock is a regular file readable by the service
account. Keep that inode in place. Provision it once at boot if the host
clears temporary files. Never replace a live lock.

```sh
sudo -u openbot test -f /tmp/sp-gpu.lock
sudo -u openbot test -r /tmp/sp-gpu.lock
sudo install -m 0755 tools/gpuq/gpuq.py /usr/local/bin/gpuq
sudo install -m 0644 tools/gpuq/gpuq.service /etc/systemd/system/gpuq.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpuq.service
systemctl is-active gpuq.service
```

The service and CLI use `$HOME/OpenBot/Shared/gpuq` under the service
account's home. They create the queue directory with mode 0700. Use the same
home for both. Keep the host's temporary directory visible to the unit.
To change the default two slots or the 300-second promotion interval,
override `ExecStart` with `systemctl edit gpuq.service`, clearing it first
with an empty `ExecStart=` line. Set `--concurrency` and `--aging-seconds`
to positive integers on the replacement command. Restarting interrupts active
jobs. Queued work persists, even if submitted while the service was down.

## Run a command

```sh
id=$(gpuq submit --class bench --owner evaluation --name baseline -- ./measure)
gpuq status
gpuq logs "$id"
gpuq wait "$id"
gpuq run --class gate --owner ci --exclusive -- ./verify
gpuq cancel "$id"
```

Submit returns a numeric ID. Arguments after `--` are passed literally,
with the submitting working directory, the service environment and closed
standard input. Keep the directory and programs available until completion.
Use absolute executables or a wrapper if a job needs a particular toolchain.
`run` prints its ID to stderr, streams combined output to stdout and returns
the job's exit code. Ctrl-C during the wait requests cancellation. `wait`
returns the same code silently. `logs` prints the output so far.

Each ID has `output.log` and, on completion, `status.json` with state,
exit code, timestamps in Unix seconds, queue wait and run time in seconds.
The database retains the working directory and argument vector. There is
no automatic deletion. Signals return 128 plus the signal number. Launch
errors return 126 or 127. Cancellation returns 130, including for queued jobs.
Running jobs get SIGTERM as a process group, then SIGKILL after five seconds
if needed. Leave workers in that group and wait for them. Detached processes
and interactive jobs are unsupported. On restart after a service failure,
unfinished running jobs are marked interrupted (125) and never replayed.

## Scheduling and migration

The dispatcher checks for work every 100 ms. It fills free slots in order
`gate`, `bench`, `frontier`, `dev`, breaking ties by submission ID.
Every full aging interval promotes a waiting job one level, up to gate.
A dev job therefore reaches gate after three intervals and precedes newer
gates. Jobs already running are never preempted. When a benchmark or
`--exclusive` job leads the queue, spare slots stay empty until the GPU
drains. It then runs alone. Use exclusive mode for clean measurements and
any check requiring full isolation. No windows or resource thresholds apply.

The dispatcher takes one exclusive flock on the existing `/tmp/sp-gpu.lock`
for the whole active group. Commands inherit the descriptor. Legacy scripts
can continue taking that lock independently outside gpuq. Submit the payload
directly, without an outer `flock` or a self-locking launcher such as
`run_gpu.sh`. Taking the same lock again would deadlock. Missing, unreadable
or invalid locks stop dispatch. Check `journalctl -u gpuq.service` for errors.

## CPU checks

`python3 -IB tools/test_gpuq.py` drives individual scheduling cycles and
CLI clients in temporary directories, using disposable locks and CPU
commands. The tools stage includes this suite. No device or service is needed.
