#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if (( $# != 2 )); then echo 'Usage: bash sh/start_train_attention.sh {synapse|acdc} {2d|3d}'; exit 2; fi
exec bash "$HERE/run_attention_queue.sh" "$1" "$2" "${SEED:-1234}"
