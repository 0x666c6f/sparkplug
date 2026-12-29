#!/bin/bash
# run_gpu.sh COMMAND [ARGS]: one run on the GPU, the way a machine that is shared needs it.
#   - under the lock every GPU user of the machine takes (P1_LOCK, /tmp/sp-gpu.lock), so two runs never time each other. The
#     file must exist and be readable: without the lock nothing starts, and the exit status is 75. The command inherits the
#     lock, so it stays taken until the last process of the command is gone. Do not call this with the lock already taken;
#   - only with P1_MIN_GIB (60) GiB of memory available: the device's memory is the host's;
#   - at most P1_SECONDS (60) seconds;
#   - with the device's clock sampled while it runs: a time means little without it. The lines go to stderr.
set -uo pipefail
lock=${P1_LOCK:-/tmp/sp-gpu.lock} need=${P1_MIN_GIB:-60} limit=${P1_SECONDS:-60}
[ $# -ge 1 ] || { echo "usage: run_gpu.sh COMMAND [ARGS]" >&2; exit 2; }
# Open for reading only: Linux may refuse to open another user's file in /tmp for writing. After a failed `exec` the shell
# goes on, and descriptor 9 may be one of the caller's: `flock` would lock that file instead.
[ -f "$lock" ] || { echo "run_gpu: $lock is not an existing file: not run" >&2; exit 75; }
exec 9<"$lock" || { echo "run_gpu: cannot open $lock: not run" >&2; exit 75; }
flock 9 || { echo "run_gpu: cannot lock $lock: not run" >&2; exit 75; }
free=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
if [ "$free" -lt "$need" ]; then echo "run_gpu: $free GiB available, $need needed: not run" >&2; exit 75; fi
sampler='' samples=$(mktemp)
trap 'kill $sampler 2>/dev/null; rm -f "$samples"' EXIT
# Without the lock: a sampler that outlives this script must not keep it.
nvidia-smi --query-gpu=clocks.current.graphics,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 200 > "$samples" 2>/dev/null 9<&- &
sampler=$!
timeout "$limit" "$@"
status=$?
kill "$sampler" 2>/dev/null
wait "$sampler" 2>/dev/null
sampler=
# The median and the range of the clock over the samples of a busy device (above half of the largest).
awk -F', *' -v free="$free" '$1 + 0 > 0 { c[n++] = $1 + 0; if ($2 + 0 > t) t = $2 + 0; if ($3 + 0 > w) w = $3 + 0 }
  END { m = 0; for (i = 0; i < n; i++) if (c[i] > m) m = c[i];
        k = 0; for (i = 0; i < n; i++) if (c[i] * 2 > m) b[k++] = c[i];
        for (i = 0; i < k; i++) for (j = i + 1; j < k; j++) if (b[j] < b[i]) { x = b[i]; b[i] = b[j]; b[j] = x }
        if (k) printf "run_gpu: SM clock %d MHz (median of %d busy samples, %d to %d), at most %d C and %.0f W; %d GiB were available\n", b[int(k / 2)], k, b[0], b[k - 1], t, w, free
        else printf "run_gpu: no sample of the clock; %d GiB were available\n", free }' "$samples" >&2
[ "$status" = 124 ] && echo "run_gpu: stopped after $limit seconds" >&2
exit "$status"
