#!/bin/bash
# Runs the run matrix: starts the benchmark several times for each configuration and each prover, each start a
# process of its own, and keeps the raw output in .build/runs/<device>/raw/.
#
# Usage:
#   tools/run_matrix.sh <device>               # the whole matrix, 5 starts per configuration and prover
#   tools/run_matrix.sh <device> reference     # only the reference workload (1400 leanXMSS, log_inv_rate 2)
#   REPEATS=3 tools/run_matrix.sh <device>     # another number of starts
#
# <device> is a short name, for example m3pro. The logs go to .build/runs/<device>/raw/.
#
# Environment:
#   LEANVM_MEASURE  a leanVM tree with probe/count.patch applied and leanvm-bench built. Default: the repository
#                   that holds this script
#   REPEATS         the starts per configuration and prover, default 5
#   PROVERS         default "stable experimental"
#   THREADS         the thread count, default 0, which is one thread per physical core
#   PIN             on Linux, the CPU list to pin the benchmark to, passed to taskset -c, for example 0-3. Default:
#                   not pinned
#   BIN             the path of the benchmark binary, default $LEANVM_MEASURE/target/release/leanvm-bench
#
# The script needs only bash. To measure a remote machine, copy the tools/ directory there, run this script, then
# copy .build/runs/<device>/ back to extract and calibrate. The script first writes the machine, the thread count and
# the leanVM commit to .build/runs/<device>/machine.json, which the provenance of a calibration file is read from.
#
# A run whose complete log exists is skipped, so after an interruption the same command resumes. One benchmark runs
# at a time.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MEASURE="${LEANVM_MEASURE:-$HERE/../..}"
BIN="${BIN:-$MEASURE/target/release/leanvm-bench}"
DEVICE="${1:?usage: run_matrix.sh <device> [reference]}"
RAW="$HERE/.build/runs/$DEVICE/raw"
REPEATS="${REPEATS:-5}"
PROVERS="${PROVERS:-stable experimental}"
THREADS="${THREADS:-0}"
PIN="${PIN:-}"
MODE="${2:-all}"

[ -x "$BIN" ] || { echo "benchmark binary $BIN not found: apply probe/count.patch and build leanvm-bench first" >&2; exit 2; }
mkdir -p "$RAW"

# The command prefix: it keeps macOS awake, or on Linux pins the benchmark to PIN.
PREFIX=()
command -v caffeinate >/dev/null 2>&1 && PREFIX=(caffeinate -i)
if [ -n "$PIN" ]; then
    command -v taskset >/dev/null 2>&1 || { echo "PIN is set but taskset is missing" >&2; exit 2; }
    PREFIX=(taskset -c "$PIN")
fi

# The description of the machine, written once.
json_escape() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }
if [ "$(uname)" = Darwin ]; then
    CPU="$(sysctl -n machdep.cpu.brand_string)"; CORES="$(sysctl -n hw.physicalcpu)"
else
    CPU="$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')"; CORES="$(nproc)"
fi
cat >"$HERE/.build/runs/$DEVICE/machine.json" <<JSON
{
  "device": "$(json_escape "$DEVICE")",
  "cpu": "$(json_escape "$CPU")",
  "cores": $CORES,
  "arch": "$(uname -m)",
  "os": "$(json_escape "$(uname -sr)")",
  "threads": $THREADS,
  "pin": "$(json_escape "$PIN")",
  "leanvm_commit": "$(cd "$MEASURE" 2>/dev/null && git rev-parse --short=10 HEAD 2>/dev/null)",
  "rustc": "$(json_escape "${RUSTC_VERSION:-$(cd "$MEASURE" 2>/dev/null && rustc --version 2>/dev/null)}")",
  "date": "$(date '+%Y-%m-%d')"
}
JSON

# tag|log_inv_rate|subcommand and size. The first line is the reference workload.
CONFIGS='xmss1400-r2|2|aggregate --xmss 1400
xmss350-r2|2|aggregate --xmss 350
xmss700-r2|2|aggregate --xmss 700
xmss1300-r2|2|aggregate --xmss 1300
xmss1400-r1|1|aggregate --xmss 1400
xmss1400-r3|3|aggregate --xmss 1400
xmss1400-r4|4|aggregate --xmss 1400
sphincs125-r1|1|aggregate --sphincs 125
sphincs250-r1|1|aggregate --sphincs 250
sphincs500-r1|1|aggregate --sphincs 500
blobs8-r1|1|aggregate --blobs 8
blobs16-r1|1|aggregate --blobs 16
blobs32-r1|1|aggregate --blobs 32
recursion2x1300-r1|1|recursion --n 2 --xmss-per-leaf 1300 --leaf-log-inv-rate 2
recursion16x1300-r1|1|recursion --n 16 --xmss-per-leaf 1300 --leaf-log-inv-rate 2
fib2m-r1|1|fibonacci --n 2000000'
[ "$MODE" = reference ] && CONFIGS="$(echo "$CONFIGS" | head -1)"

run_one() {  # prover tag log_inv_rate index subcommand...
    local prover="$1" tag="$2" rate="$3" n="$4"; shift 4
    local log="$RAW/$prover-$tag-$n.log"
    if [ -f "$log" ] && grep -q "verifying" "$log"; then return 0; fi
    if pgrep -x leanvm-bench >/dev/null; then
        echo "a benchmark is already running: stopping" >&2; exit 3
    fi
    echo "$(date '+%H:%M:%S') $prover $tag #$n"
    # shellcheck disable=SC2086
    (cd "$MEASURE" && "${PREFIX[@]}" "$BIN" --prover "$prover" --tracing --repeat 1 --threads "$THREADS" \
        --log-inv-rate "$rate" "$@") \
        >"$log.tmp" 2>&1 </dev/null
    local status=$?
    if [ $status -eq 0 ] && grep -q "verifying" "$log.tmp"; then
        mv "$log.tmp" "$log"
    else
        mv "$log.tmp" "$log.failed"
        echo "  failed (exit status $status), the output is in $log.failed" >&2
        FAILED=$((FAILED + 1))
    fi
}

each_config() {  # for each configuration, calls: callback tag log_inv_rate subcommand...
    local callback="$1"
    while IFS='|' read -r tag rate command; do
        # shellcheck disable=SC2086
        "$callback" "$tag" "$rate" $command
    done <<< "$CONFIGS"
}

first_pass() {   # one stable run of each configuration first: the count check needs it, the earlier the better
    local tag="$1" rate="$2"; shift 2
    run_one stable "$tag" "$rate" 1 "$@"
}

all_passes() {
    local tag="$1" rate="$2"; shift 2
    local n prover
    for n in $(seq 1 "$REPEATS"); do
        for prover in $PROVERS; do
            run_one "$prover" "$tag" "$rate" "$n" "$@"
        done
    done
}

FAILED=0
# Every run of the reference workload comes first, then the first stable run of each configuration, then the rest.
reference="$(echo "$CONFIGS" | head -1)"
CONFIGS_ALL="$CONFIGS"
CONFIGS="$reference"; each_config all_passes
CONFIGS="$CONFIGS_ALL"; each_config first_pass
each_config all_passes
echo "$(date '+%H:%M:%S') done, $FAILED failed"
[ "$FAILED" -eq 0 ]
