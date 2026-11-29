#!/bin/bash
# CPU (GAP delta-stepping) vs GPU (Near-Far) SSSP baselines.
#
# For each graph and device: sweep delta with a few sources, then run the best
# delta from 16 sources with GAP's verifier on. Delta is tuned per graph and
# per device, since the best value differs a lot between them.
#
# Usage (from the repo root, after `make`):
#   experiments/bench.sh                  all graphs
#   ONLY="kron20 road" experiments/bench.sh
# Env: GRAPH_DIR (default /projects/graphs), THREADS (default 64),
#      SWEEP_N (default 4), FINAL_N (default 16).
# Output: experiments/results/<timestamp>/{results.csv,sweep.log,env.txt}

set -u
cd "$(dirname "$0")/.."
GRAPH_DIR=${GRAPH_DIR:-/projects/graphs}
export OMP_NUM_THREADS=${THREADS:-64} OMP_PROC_BIND=close
SWEEP_N=${SWEEP_N:-4}; FINAL_N=${FINAL_N:-16}
CPU=${CPU:-bin/sssp}; GPU=${GPU:-bin/sssp_gpu}

# name | GAP graph args | CPU deltas | GPU deltas
GRAPHS=(
  "kron20|-g 20|1 4 16 64|1 2 4 8 16"
  "urand20|-u 20|1 4 16 64|4 16 64 256"
  "kron23|-g 23|1 4 16 64|1 2 4 16"
  "road|-f $GRAPH_DIR/usa-road.wsg|12500 25000 50000 100000|200000 400000 800000 1600000"
)

OUT=experiments/results/$(date +%Y-%m-%d_%H%M)
mkdir -p "$OUT"
{ echo "git: $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
  echo "host: $(hostname)  threads: $OMP_NUM_THREADS  bind: $OMP_PROC_BIND"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
  nvcc --version 2>/dev/null | tail -1; } > "$OUT/env.txt"
echo "label,graph,delta,vertices,edges,avg_s,verified,gpu_upload_s" > "$OUT/results.csv"

avg() { "$@" 2>&1 | awk '/Average Time/{print $3}'; }

best_delta() {  # best_delta <binary> <graph args> <deltas...>  -> prints best delta
  local bin=$1 g=$2; shift 2; local bd= bt= t
  for d in "$@"; do
    t=$(avg $bin $g -d $d -n $SWEEP_N)
    printf "  %-14s %-40s d=%-8s %s s\n" "$bin" "$g" "$d" "${t:-FAILED}" | tee -a "$OUT/sweep.log" >&2
    if [ -n "$t" ] && { [ -z "$bt" ] || awk "BEGIN{exit !($t < $bt)}"; }; then bt=$t; bd=$d; fi
  done
  echo "$bd"
}

final() {       # final <label> <binary> <graph args> <delta>
  local out sz t pass up
  out=$($2 $3 -d $4 -n $FINAL_N -v 2>&1)
  sz=$(echo "$out" | awk '/Graph has/{print $3","$6}')
  t=$(echo "$out" | awk '/Average Time/{print $3}')
  pass=$(echo "$out" | grep -c "Verification:.*PASS")
  up=$(echo "$out" | awk '/GPU Upload Time/{print $4}')
  echo "$1,$3,$4,$sz,$t,$pass/$FINAL_N,$up" | tee -a "$OUT/results.csv"
}

for spec in "${GRAPHS[@]}"; do
  IFS='|' read -r name args cpu_d gpu_d <<< "$spec"
  [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]] && continue
  echo "== $name: delta sweep ($SWEEP_N sources)" | tee -a "$OUT/sweep.log"
  dc=$(best_delta $CPU "$args" $cpu_d)
  dg=$(best_delta $GPU "$args" $gpu_d)
  echo "== $name: final runs ($FINAL_N sources, verified)"
  [ -n "$dc" ] && final "cpu-$name" $CPU "$args" $dc
  [ -n "$dg" ] && final "gpu-$name" $GPU "$args" $dg
done
echo "results in $OUT"
