#!/bin/sh
# run_subset.sh — run cviruntime_runner over a manifest of inputs.
#
# STATUS: board-only helper. Not executed in the course build environment.
#
# Usage:
#   ./run_subset.sh <runner> <model.cvimodel> <manifest.txt> [out.log] [input_dir]
#
# manifest.txt has one "<file> <label>" pair per line (see sample_inputs/
# manifest.txt, produced by make_inputs.py on the host). If input_dir is given,
# file names are resolved relative to it; otherwise the current directory is
# used.
#
# Example on the board:
#   ./run_subset.sh ./cviruntime_runner tinycnn_cv181x_int8.cvimodel \
#       sample_inputs/manifest.txt predictions.log sample_inputs
#
# The script keeps MODEL, INPUT, OUTPUT, PRED, and CLEANUP lines so that the
# log contains the input/output contract and one prediction per sample.

set -eu

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <runner> <model.cvimodel> <manifest.txt> [out.log] [input_dir]" >&2
    exit 2
fi

RUNNER="$1"
MODEL="$2"
MANIFEST="$3"
OUT="${4:-predictions.log}"
INPUT_DIR="${5:-.}"

if [ ! -x "$RUNNER" ]; then
    echo "runner is not executable: $RUNNER" >&2
    exit 1
fi
if [ ! -f "$MANIFEST" ]; then
    echo "manifest not found: $MANIFEST" >&2
    exit 1
fi

: > "$OUT"
i=0
while read -r bin label; do
    [ -z "$bin" ] && continue
    case "$bin" in
        \#*) continue ;;
    esac
    if [ ! -f "$INPUT_DIR/$bin" ]; then
        echo "missing input file: $INPUT_DIR/$bin" >&2
        exit 1
    fi
    "$RUNNER" "$MODEL" "$INPUT_DIR/$bin" --label "$label" --sample "$i" \
        | grep -E '^(MODEL|INPUT|OUTPUT|PRED|CLEANUP) ' >> "$OUT"
    i=$((i + 1))
done < "$MANIFEST"

echo "# wrote $OUT"
