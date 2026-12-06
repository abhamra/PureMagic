#!/usr/bin/bash
# Compares per-segment weight selection (transpile --auto_segments, DP selector) against the
# global weights, on predicted depth and on scheduled lcycles.
#
# Usage: eval_segment_weights.sh OUT_DIR CIRCUIT.cliffordt.qasm...
# Env:   BIN        binaries (default ../target/release)
#        SEEDS      puremagic seeds for validation (default 101..110); keep them disjoint
#                   from PLAN_SEED, which the DP plans against
#        PLAN_SEED  DP failure-sample seed (default 29)
#        MS         DP failure-sample counts to sweep (default "0 1 4 8 16"; 0: no failures)
#        BEAMS      DP beams to sweep (default "8 32")
#        WINDOW_TS  T gates per DP window (default 200)
#        MAGIC      DP magic-supply models to sweep (default "on off"): "on" plans T gates
#                   waiting on cultivated magic states, as puremagic's defaults have it;
#                   "off" plans without (config suffix -nomagic)
#        JOBS       parallel puremagic runs (default 4)
#        PLAN_JOBS  parallel transpile runs (default JOBS)
#        TIMEOUT    wall-clock limit per transpile or puremagic run (default none; e.g. 4h)
#        MEM_KB     address-space limit per run, in KB (default none), so one oversized
#                   schedule fails alone instead of exhausting the machine's memory
#
# A run that times out or fails leaves its lcycles and volume empty in the CSV. Rerunning
# into the same OUT_DIR skips circuit and configuration pairs that already have every row.
#
# For each circuit and configuration it writes OUT_DIR/<stem>.<config>.trans, schedules it
# once without T failures (-F) and once per seed with them, and appends one CSV row per
# schedule to OUT_DIR/results.csv:
#   circuit,config,seed,planning_s,predicted_depth,predicted_with_failures,lcycles,volume
# seed is "noF" for the -F run. Predicted depths come from circuit_stats (its own failure
# seeds), so every configuration is measured the same way. planning_s is the transpile wall
# time. Summarise with summarize_segment_weights.py.

set -euo pipefail

out=${1:?usage: $0 OUT_DIR CIRCUIT.cliffordt.qasm...}
shift
here=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:-$here/../target/release}
seeds=${SEEDS:-$(seq -s ' ' 101 110)}
plan_seed=${PLAN_SEED:-29}
ms=${MS:-"0 1 4 8 16"}
beams=${BEAMS:-"8 32"}
window_ts=${WINDOW_TS:-200}
magic=${MAGIC:-"on off"}
jobs=${JOBS:-4}
plan_jobs=${PLAN_JOBS:-$jobs}
limit=${TIMEOUT:+timeout $TIMEOUT}
mem_kb=${MEM_KB:-unlimited}
mkdir -p "$out"
out=$(cd "$out" && pwd) # schedule() cds into it
csv=$out/results.csv
[[ -f $csv ]] ||
    echo "circuit,config,seed,planning_s,predicted_depth,predicted_with_failures,lcycles,volume" > "$csv"

# config name -> transpile options
declare -A configs=(
    [w1]="-m 1"
    [w0]="-m 0"
    [w1-defer]="-m 1 --defer_trailing"
    [w0-defer]="-m 0 --defer_trailing"
    [auto]="--auto"
)
for m in $ms; do
    for k in $beams; do
        for mg in $magic; do
            dp="--auto_segments --window_ts $window_ts --fail_samples $m --beam $k --plan_seed $plan_seed"
            name=dp-M$m-K$k
            if [[ $mg == off ]]; then
                dp+=" --magic_lambda 0"
                name+=-nomagic
            elif [[ $m == 0 ]]; then
                continue # magic supply is modelled per failure sample: M0 has none
            fi
            configs[$name]="$dp"
            configs[$name-defer]="$dp --defer_trailing"
        done
    done
done

schedule() { # trans seed -> "lcycles,volume"
    local trans=$1 seed=$2 dir log
    dir=$(dirname "$trans")
    log=$trans.$seed.log
    [[ -s $trans ]] || return 0
    local opt=(-r "$seed")
    [[ $seed == noF ]] && opt=(-F)
    # shellcheck disable=SC2086
    (cd "$dir" && ulimit -v "$mem_kb" &&
        $limit "$bin/puremagic" -c "$(basename "$trans")" "${opt[@]}" > "$log" 2>&1) || true
    sed -nE 's/^Scheduled [0-9]+ in ([0-9]+) logical cycles, volume ([0-9]+).*/\1,\2/p' "$log"
}
export -f schedule
export bin limit mem_kb

# Plans one circuit and configuration, unless the CSV has all its rows already, then
# prints one schedule job per seed. Options come with spaces as '+'.
prepare() { # qasm config options
    local qasm=$1 config=$2 opts=${3//+/ } stem trans start planning stats done_rows
    stem=$(basename "$qasm" .cliffordt.qasm)
    done_rows=$(grep -c "^$stem,$config," "$csv" || true)
    ((done_rows >= n_runs)) && return 0
    trans=$out/$stem.$config.trans
    start=$(date +%s.%N)
    # shellcheck disable=SC2086
    if ! (ulimit -v "$mem_kb" && $limit "$bin/transpile" -i "$qasm" $opts -o "$trans") \
        > "$trans.transpile.log" 2>&1; then
        echo "transpile failed or timed out: $stem $config" >&2
        rm -f "$trans"
    fi
    planning=$(echo "$(date +%s.%N) - $start" | bc)
    stats=,
    if [[ -s $trans ]]; then
        stats=$( (ulimit -v "$mem_kb" && $limit "$bin/circuit_stats" -c "$trans" \
            --failure-seeds 3) 2>&1 |
            sed -nE 's/^Predicted depth: ([0-9]+) without failures, ([0-9.]+) with failures/\1,\2/p')
        stats=${stats:-,}
    fi
    for seed in noF $seeds; do
        echo "$trans $seed $stem $config $planning,$stats"
    done
}
n_runs=$(( $(wc -w <<< "$seeds") + 1 ))
export -f prepare
export out csv seeds n_runs

# Plans run PLAN_JOBS at a time and each schedules as soon as its plan is done, so a slow
# plan holds up only its own schedules. A rerun skips configurations already complete.
for qasm in "$@"; do
    for config in "${!configs[@]}"; do
        opts=${configs[$config]}
        echo "$qasm $config ${opts// /+}"
    done
done | xargs -P "$plan_jobs" -L 1 bash -c 'prepare "$0" "$1" "$2"' |
    xargs -P "$jobs" -L 1 bash -c '
    r=$(schedule "$0" "$1"); echo "$2,$3,$1,$4,$r"' >> "$csv"

echo "wrote $csv"
