#!/bin/sh
# run_benchmark.sh — board-side benchmark harness for cviruntime_runner.
#
# STATUS: board-only helper. Not executed in the course build environment.
#
# Usage:
#   ./run_benchmark.sh <runner> <model.cvimodel> <input.bin> [runs] [warmup] [log]
#
# Defaults: 300 timed runs after 20 warm-up runs, log written to
# benchmark_log.txt. The runner itself prints one RUN line per inference; this
# script only fixes the arguments and tees the output into a log file.
#
# Example on the board:
#   chmod +x cviruntime_runner run_benchmark.sh
#   ./run_benchmark.sh ./cviruntime_runner tinycnn_cv181x_int8.cvimodel \
#       sample_inputs/frame_000.bin 300 20 benchmark_log.txt

set -eu

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <runner> <model.cvimodel> <input.bin> [runs] [warmup] [log]" >&2
    exit 2
fi

RUNNER="$1"
MODEL="$2"
INPUT="$3"
RUNS="${4:-300}"
WARMUP="${5:-20}"
LOG="${6:-benchmark_log.txt}"

if [ ! -x "$RUNNER" ]; then
    echo "runner is not executable: $RUNNER" >&2
    echo "try: chmod +x $RUNNER" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "model file not found: $MODEL" >&2
    exit 1
fi
if [ ! -f "$INPUT" ]; then
    echo "input file not found: $INPUT" >&2
    exit 1
fi

echo "# benchmark started: runs=$RUNS warmup=$WARMUP" > "$LOG"
"$RUNNER" "$MODEL" "$INPUT" --runs "$RUNS" --warmup "$WARMUP" >> "$LOG"
echo "# benchmark finished; log saved to $LOG"
