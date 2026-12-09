#!/bin/bash
# Calibrates a device in one command: runs the benchmarks, extracts the logs, checks the counts, and writes the two
# calibration files.
#
# Usage:
#   tools/calibrate.sh <device>               # the whole run matrix, with the portability table
#   tools/calibrate.sh <device> reference     # only the reference workload. The grind constant then has one sample
#                                             # and can be far off
#   tools/calibrate.sh <device> collected     # runs no benchmark: tools/run_matrix.sh wrote the logs on another
#                                             # machine, and they were copied with machine.json to
#                                             # .build/runs/<device>/
#
# The environment variable THREADS sets the thread count (default: one thread per physical core). Use another device
# name for another thread count, for example m3pro-1t.
# Requires: LEANVM_MEASURE (default: the repository that holds this script) is a leanVM tree with probe/count.patch
# applied and leanvm-bench built.
# Writes: the logs and the run.json files under .build/runs/<device>/, calib/<device>-stable.json and
# calib/<device>-experimental.json.
set -eu
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEVICE="${1:?usage: calibrate.sh <device> [reference|collected]}"
MODE="${2:-all}"
RUNS="$HERE/.build/runs/$DEVICE"
cd "$HERE"

[ "$MODE" = collected ] || tools/run_matrix.sh "$DEVICE" "$MODE"

echo "== extract the logs and check the anchors"
ls "$RUNS"/raw/stable-*.log >/dev/null 2>&1 || { echo "no log in $RUNS/raw" >&2; exit 1; }
failed=0
for log in "$RUNS"/raw/stable-*.log "$RUNS"/raw/experimental-*.log; do
    name="$(basename "$log" .log)"
    if ! python3 extract.py --log "$log" --out "$RUNS/$name.json" 2>"$RUNS/$name.anchors"; then
        failed=1; echo "an anchor fails: $name"; grep FAIL "$RUNS/$name.anchors" || true
    fi
    rm -f "$RUNS/$name.anchors"
done
[ "$failed" -eq 0 ] || { echo "an anchor fails in some run: stopping" >&2; exit 1; }

echo "== check the counts of the stable runs"
for run in "$RUNS"/stable-*.json; do
    if ! python3 verify.py --run "$run" >"$RUNS/verify.out"; then
        echo "the counts differ: $(basename "$run")"; cat "$RUNS/verify.out"; rm -f "$RUNS/verify.out"; exit 1
    fi
done
rm -f "$RUNS/verify.out"
echo "all equal"

echo "== calibrate"
if [ "${THREADS:-0}" = 0 ]; then
    threads="default: one thread per physical core"
elif [ "$THREADS" = 1 ]; then
    threads="1 thread"
else
    threads="$THREADS threads"
fi
python3 calib.py --prover stable --device "$DEVICE" --threads "$threads"
python3 calib.py --prover experimental --device "$DEVICE" --threads "$threads"
