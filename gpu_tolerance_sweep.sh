#!/usr/bin/env bash
set -euo pipefail
# Machine-wide shared admission for diagnostic GPU queries; no performance claims.
gpu_run() (
    case "${1:-}" in
        shared) mode=-s ;;
        exclusive) mode=-x ;;
        *) echo 'Usage: gpu_run shared|exclusive COMMAND [ARGS...]' >&2; exit 2 ;;
    esac
    shift
    if [ "$#" -eq 0 ]; then
        echo 'gpu_run: missing command' >&2
        exit 2
    fi
    exec 9>>/home/horde/.gpu-admission.lock || exit 1
    exec 8>>/home/horde/.gpu-usage.lock || exit 1
    flock -x -w 60 -E 75 9 || exit "$?"
    flock "$mode" -w 60 -E 75 8 || exit "$?"
    flock -u 9 || exit "$?"
    exec 9>&-
    "$@"
)
if [ "${1:-}" = --test ]; then
    shift
    gpu_run shared uv run --no-sync python -m unittest test_warp_tolerance_query "$@"
else
    gpu_run shared uv run --no-sync python sweep_warp_tolerances.py "$@"
fi
