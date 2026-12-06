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
#        JOBS       parallel puremagic runs (default 4)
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
jobs=${JOBS:-4}
mkdir -p "$out"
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
        dp="--auto_segments --window_ts $window_ts --fail_samples $m --beam $k --plan_seed $plan_seed"
        configs[dp-M$m-K$k]="$dp"
        configs[dp-M$m-K$k-defer]="$dp --defer_trailing"
    done
done

schedule() { # trans seed -> "lcycles,volume"
    local trans=$1 seed=$2 dir log
    dir=$(dirname "$trans")
    log=$trans.$seed.log
    if [[ $seed == noF ]]; then
        (cd "$dir" && "$bin/puremagic" -c "$(basename "$trans")" -F > "$log" 2>&1)
    else
        (cd "$dir" && "$bin/puremagic" -c "$(basename "$trans")" -r "$seed" > "$log" 2>&1)
    fi
    sed -nE 's/^Scheduled [0-9]+ in ([0-9]+) logical cycles, volume ([0-9]+).*/\1,\2/p' "$log"
}
export -f schedule
export bin

for qasm in "$@"; do
    stem=$(basename "$qasm" .cliffordt.qasm)
    for config in "${!configs[@]}"; do
        trans=$out/$stem.$config.trans
        start=$(date +%s.%N)
        # shellcheck disable=SC2086
        "$bin/transpile" -i "$qasm" ${configs[$config]} -o "$trans" > "$trans.transpile.log"
        planning=$(echo "$(date +%s.%N) - $start" | bc)
        stats=$("$bin/circuit_stats" -c "$trans" --failure-seeds 3 2>&1 |
            sed -nE 's/^Predicted depth: ([0-9]+) without failures, ([0-9.]+) with failures/\1,\2/p')
        for seed in noF $seeds; do
            echo "$trans $seed $stem $config $planning,$stats"
        done
    done
done | xargs -P "$jobs" -L 1 bash -c '
    r=$(schedule "$0" "$1"); echo "$2,$3,$1,$4,$r"' >> "$csv"

echo "wrote $csv"
